"""
Iteration 7 (v7) — Unified Zero-Crutch Trainer Supporting BOTH:
  - Arm 1 (`pure_pgpe`): Pure Zero-Prior RTX 5080 Batched `torch.no_grad()` PGPE-ClipUp (`mu = 0`)
  - Arm 2 (`staged_ba`): Fast Pure-External BPTT Warm-Start (Stage B) -> RTX 5080 PGPE Polish (Stage A)
  - Arm 3 (`pure_pgpe` with `--pop 256`): Scaled Pure PGPE control!

Across ALL 5 Local-Optimizer DNA Scales:
  `1kb (1.04 KB) -> 2kb (2.03 KB) -> 4kb (4.02 KB) -> 8kb (8.01 KB) -> 16kb (15.98 KB)`.

STRICT FITNESS PURITY (verified automatically by tests/test_anti_crutch_v7.py):
  - ZERO internal-state peeking (`.u[`, `.h[`, proxies) in BOTH Stage B BPTT AND Stage A PGPE!
  - Optimizes STRICTLY external observable outcomes across 4 core regimes + physical metabolic ATP:
      1. Zero-Peripheral 256-Way Raw WikiText-2 Bytes (`D_0 = 256` exact 1-hot -> breaking 6.0 BPB wall!)
      2. Held-out WikiText-2 64D Isotropic Concepts (`C64`)
      3. High-Load 4-Domain Continual Conflict (`2a`) + Real Continuous 2-Doc Wiki (`2b`)
      4. Shallow-Unsolvable Multi-Timescale Context-Switching (`B1`) at `L = 3` and `L = 4`
         (forcing simultaneous fast local tracking + delayed 4-way context disambiguation -> true `td_gain > 0`!)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["HF_HOME"] = str(ROOT / ".cache" / "hf")
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")
os.environ["TMPDIR"] = str(ROOT / ".tmp")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from core.continuous_brain_v7 import ContinuousBrainV7, DigitalDNAv7, PopDNAV7
from data.benchmarks_v2 import make_high_load_continual_episode
from data.benchmarks_v7 import DeterministicByteBasisV7, make_multitimescale_context_v7
from data.concept_peripheral_v4 import WikiConceptCorpusV4
from data.language_streams import WikiCorpus

CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def cos_sim(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pn = pred / (torch.sqrt((pred * pred).sum(dim=-1, keepdim=True) + 1e-6))
    tn = target / (torch.sqrt((target * target).sum(dim=-1, keepdim=True) + 1e-6))
    return (pn * tn).sum(dim=-1)


def simplex_nll_256(x_hat: torch.Tensor, u8_targ: torch.Tensor, eps: float = 0.10) -> torch.Tensor:
    """Differentiable scale-free 256-way simplex NLL (exact external BPB proxy, ZERO Softmax inside brain!)."""
    r = F.relu(x_hat)
    rsum = r.sum(dim=-1, keepdim=True)
    norm = torch.where(rsum > 1e-6, r / (rsum + 1e-6), torch.full_like(r, 1.0 / 256.0))
    p = (1.0 - eps) * norm + (eps / 256.0)
    pt = p.gather(-1, u8_targ.long().unsqueeze(-1)).squeeze(-1)
    return -torch.log(pt + 1e-8) / math.log(2.0)


# ============================================================================
# Stage B: Fast Pure-External Vectorized BPTT Warm-Start (ZERO Internal Peeking!)
# ============================================================================
def train_stage_b_bptt(
    dna: DigitalDNAv7,
    mode: str,
    n_steps: int,
    lr: float,
    seed: int,
    concept_corpus: WikiConceptCorpusV4,
    wiki_corpus: WikiCorpus,
    basis: DeterministicByteBasisV7,
    device: torch.device,
) -> Dict:
    t0 = time.time()
    rng = np.random.default_rng(seed * 7100 + (11 if mode == "full" else 29))
    opt = torch.optim.AdamW(dna.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=lr * 0.1)

    b256 = ContinuousBrainV7([256, 64, 64], 16, device)
    b64 = ContinuousBrainV7([64, 64, 64], 16, device)
    b32 = {
        3: ContinuousBrainV7([32, 64, 64], 16, device),
        4: ContinuousBrainV7([32, 64, 64, 64], 16, device),
    }

    last_loss = 0.0
    for step in range(1, n_steps + 1):
        opt.zero_grad(set_to_none=True)
        rg = torch.Generator(device=device).manual_seed(step * 43 + seed)

        # 1. Zero-Peripheral 256-Way Raw WikiText-2 Bytes (pure external simplex BPB + MSE!)
        u8_b = torch.from_numpy(basis.sample_u8_batch(wiki_corpus, "train", 3, 64, rng)).to(device)
        xb = basis.encode_u8(u8_b)
        stb = b256.init_state(3, seed=step * 11 + seed)
        pb, sab = [], []
        for t in range(63):
            stb, _, xh, _, sa = b256.step(dna, stb, xb[:, t], learn=True, mode=mode, rng=rg)
            pb.append(xh); sab.append(sa)
        Pb = torch.stack(pb, dim=1)
        l_byte = (
            0.35 * simplex_nll_256(Pb[:, 16:], u8_b[:, 17:]).mean()
            + 256.0 * ((Pb[:, 16:] - xb[:, 17:]) ** 2).mean()
            + 0.4 * (1.0 - cos_sim(Pb[:, 16:], xb[:, 17:]).mean())
        )
        (1.6 * l_byte).backward()

        # 2. 64D Isotropic WikiText-2 Concepts
        seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("train", 3, 28, rng)).to(device)
        stc = b64.init_state(3, seed=step * 13 + seed)
        pc, sac = [], []
        for t in range(27):
            stc, _, xh, _, sa = b64.step(dna, stc, seq_c[:, t], learn=True, mode=mode, rng=rg)
            pc.append(xh); sac.append(sa)
        Pc = torch.stack(pc, dim=1)
        l_c64 = 64.0 * ((Pc[:, 7:] - seq_c[:, 8:]) ** 2).mean() + 0.6 * (1.0 - cos_sim(Pc[:, 7:], seq_c[:, 8:]).mean())
        (1.3 * l_c64).backward()

        # 3a. High-Load Continual Conflict
        if step % 2 == 1:
            ep_hl = make_high_load_continual_episode(2, 32, 2, 7, 3, 0.85, rng)
        else:
            ep_hl = make_high_load_continual_episode(2, 32, 4, 5, 2, 0.68, rng)
        st_hl = b32[3].init_state(2, seed=step * 17 + seed)
        for s_np, lm in zip(ep_hl["streams"], ep_hl["learn_masks"]):
            st_t = torch.from_numpy(s_np).to(device)
            for t, dl in enumerate(lm):
                st_hl, _, _, _, _ = b32[3].step(dna, st_hl, st_t[:, t], learn=dl, mode=mode, rng=rg)
        c_all = torch.stack([torch.from_numpy(c).to(device) for c in ep_hl["cues"]], dim=1)
        v_all = torch.stack([torch.from_numpy(v).to(device) for v in ep_hl["vals"]], dim=1)
        B_h, n_d, n_q, D_h = c_all.shape
        _, _, xh_hl, _, _ = b32[3].step(dna, st_hl.wipe_activations(q_mult=n_d * n_q), c_all.reshape(B_h * n_d * n_q, D_h), learn=False, mode=mode, rng=rg)
        xh_hl = xh_hl.view(B_h, n_d, n_q, D_h)
        loss_dom = float(D_h) * ((xh_hl - v_all) ** 2).mean(dim=(0, 2, 3)) + 0.9 * (1.0 - cos_sim(xh_hl, v_all)).mean(dim=(0, 2))
        l_hl = 0.60 * loss_dom.mean() + 0.40 * loss_dom.max()
        (2.0 * l_hl).backward()

        # 3b. Real Continuous 2-Doc Wiki
        d2 = torch.from_numpy(concept_corpus.sample_multidoc_batch("train", 2, 2, 10, rng)).to(device)
        stw = b64.init_state(2, seed=step * 23 + seed)
        for di in range(2):
            for _ in range(2):
                for t in range(10):
                    stw, _, _, _, _ = b64.step(dna, stw, d2[:, di, t], learn=True, mode=mode, rng=rg)
        sq = stw.wipe_activations(q_mult=2)
        df = d2.reshape(4, 10, 64)
        pw = []
        for t in range(9):
            sq, _, xh, _, _ = b64.step(dna, sq, df[:, t], learn=False, mode=mode, rng=rg)
            pw.append(xh)
        Pw = torch.stack(pw, dim=1).view(2, 2, 9, 64)
        l_w2 = 64.0 * ((Pw - d2[:, :, 1:]) ** 2).mean() + 0.9 * (1.0 - cos_sim(Pw, d2[:, :, 1:])).mean()
        (1.8 * l_w2).backward()

        # 4. Shallow-Unsolvable Multi-Timescale Context-Switching (B1, L in {3, 4}, pure external target!)
        # Pure external difficulty curriculum: gap 3 -> 6 -> 10 (ZERO internal-state peeking!)
        L_m = 3 if (step % 2 == 1) else 4
        gap_m = 3 if step <= n_steps // 3 else (6 if step <= (2 * n_steps) // 3 else 10)
        ep_m = make_multitimescale_context_v7(2, 32, 4, 4, gap_len=gap_m, reps=3, rng=rng)
        sm = torch.from_numpy(ep_m["stream"]).to(device)
        bm = b32[L_m]
        stm = bm.init_state(2, seed=step * 29 + seed)
        sam = []
        for t, dl in enumerate(ep_m["learn_mask"]):
            stm, _, _, _, sa = bm.step(dna, stm, sm[:, t], learn=dl, mode=mode, rng=rg)
            sam.append(sa)
        q_seqs = torch.from_numpy(ep_m["q_seqs"]).to(device)  # [2, 4, Q_len, 32]
        q_loc_n = torch.from_numpy(ep_m["q_local_next_idx"]).to(device)
        loc_v = torch.from_numpy(ep_m["local_vecs"]).to(device)  # [2, 4, 32]
        ctx_t = torch.from_numpy(ep_m["ctx_targets"]).to(device) # [2, 4, 32]
        Q_len = q_seqs.shape[2]
        stq = stm.wipe_activations(q_mult=4)
        qf = q_seqs.reshape(8, Q_len, 32)
        fast_loss = torch.tensor(0.0, device=device)
        n_fl = 0
        xh_m = torch.zeros(8, 32, device=device)
        for t in range(Q_len):
            stq, _, xh_m, _, _ = bm.step(dna, stq, qf[:, t], learn=False, mode=mode, rng=rg)
            if 1 <= t <= Q_len - 3:
                xv = xh_m.view(2, 4, 32)
                idx_t = q_loc_n[:, :, t - 1]  # [2, 4]
                yt_loc = loc_v.gather(1, idx_t.unsqueeze(-1).expand(-1, -1, 32))
                fast_loss = fast_loss + (1.0 - cos_sim(xv, yt_loc)).mean()
                n_fl += 1
        xc = xh_m.view(2, 4, 32)
        c_pos = cos_sim(xc, ctx_t)
        c_all_ctx = cos_sim(xc.unsqueeze(2), ctx_t.unsqueeze(1))  # [2, 4, 4]
        eye4 = torch.eye(4, device=device, dtype=torch.bool).unsqueeze(0)
        c_neg = c_all_ctx.masked_fill(eye4, -2.0).max(dim=-1).values
        ctx_loss = 32.0 * ((xc - ctx_t) ** 2).mean() + 1.4 * (1.0 - c_pos).mean() + 1.8 * F.relu(c_neg - c_pos + 0.50).mean()
        act_m = torch.stack(sam).mean()
        # Pure excess-activity heat cap ONLY (never reward starving layers to zero!)
        atp_l = F.relu(act_m - 0.30) ** 2
        l_mt = (fast_loss / float(max(1, n_fl))) + 2.0 * ctx_loss + 0.5 * atp_l
        (2.4 * l_mt).backward()

        torch.nn.utils.clip_grad_norm_(dna.parameters(), max_norm=2.5)
        opt.step()
        sched.step()
        last_loss = float((1.6 * l_byte + 1.3 * l_c64 + 2.0 * l_hl + 1.8 * l_w2 + 2.0 * l_mt).item())
        if step == 1 or step % 25 == 0 or step == n_steps:
            print(
                f"  [v7 Stage-B BPTT {dna.scale:4s} {mode:4s} s={seed}] step {step:3d}/{n_steps} loss={last_loss:.2f} "
                f"(byte={l_byte.item():.2f}, c64={l_c64.item():.2f}, hl={l_hl.item():.2f}, w2={l_w2.item():.2f}, mt={l_mt.item():.2f}) ({time.time()-t0:.1f}s)",
                flush=True,
            )

    return {"stage_b_steps": n_steps, "stage_b_sec": round(time.time() - t0, 2), "stage_b_final_loss": round(last_loss, 3)}


# ============================================================================
# Stage A: RTX 5080 Batched `torch.no_grad()` PGPE-ClipUp (ZERO Internal Peeking!)
# ============================================================================
@torch.no_grad()
def eval_pop_fitness_v7(
    pop_dna: PopDNAV7,
    b256: Dict[int, ContinuousBrainV7],
    b64: ContinuousBrainV7,
    b32: Dict[int, ContinuousBrainV7],
    concept_corpus: WikiConceptCorpusV4,
    wiki_corpus: WikiCorpus,
    basis: DeterministicByteBasisV7,
    mode: str,
    gen_idx: int,
    n_gens: int,
    seed: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    P = pop_dna.P
    act_acc = torch.zeros(P, device=device)
    act_n = 0

    # --- 1. Zero-Peripheral 256-Way Raw WikiText-2 Bytes (L in {3, 4}, pure external simplex BPB!) ---
    L_b = 3 if (gen_idx % 2 == 1) else 4
    br_b = b256[L_b]
    u8_b = torch.from_numpy(basis.sample_u8_batch(wiki_corpus, "train", 2, 64, rng)).to(device)
    xb = basis.encode_u8(u8_b)
    rg1 = torch.Generator(device=device).manual_seed(gen_idx * 17 + seed + 101)
    stb = br_b.init_pop_state(P, 2, seed=gen_idx * 11 + seed)
    pb = []
    for t in range(63):
        stb, _, xh, _, af = br_b.step_pop(pop_dna, stb, xb[:, t], learn=True, mode=mode, rng=rg1)
        pb.append(xh)
        act_acc = act_acc + af
        act_n += 1
    Pb = torch.stack(pb, dim=2)  # [P, 2, 63, 256]
    # Pure external 256-way simplex BPB on last 47 bytes (online adaptation!) + exact byte hit
    sl_b = slice(16, None)
    bpb_pop = simplex_nll_256(Pb[:, :, sl_b], u8_b[:, 17:].unsqueeze(0).expand(P, -1, -1), eps=0.08).mean(dim=(1, 2))
    bpb_q4 = simplex_nll_256(Pb[:, :, 39:], u8_b[:, 40:].unsqueeze(0).expand(P, -1, -1), eps=0.08).mean(dim=(1, 2))
    byte_hit = (Pb[:, :, sl_b].argmax(dim=-1) == u8_b[:, 17:].unsqueeze(0)).float().mean(dim=(1, 2))
    r_byte = 0.65 * (8.0 - bpb_pop).clamp(-1.0, 6.0) + 0.35 * (8.0 - bpb_q4).clamp(-1.0, 6.0) + 3.5 * byte_hit

    # --- 2. 64D Isotropic WikiText-2 Concepts ---
    seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("train", 2, 24, rng)).to(device)
    rg2 = torch.Generator(device=device).manual_seed(gen_idx * 19 + seed + 202)
    stc = b64.init_pop_state(P, 2, seed=gen_idx * 13 + seed)
    pc = []
    for t in range(23):
        stc, _, xh, _, af = b64.step_pop(pop_dna, stc, seq_c[:, t], learn=True, mode=mode, rng=rg2)
        pc.append(xh)
        act_acc = act_acc + af
        act_n += 1
    Pc = torch.stack(pc, dim=2)
    Yc = seq_c[:, 1:].unsqueeze(0)
    r_c64 = 3.0 * cos_sim(Pc[:, :, 6:], Yc[:, :, 6:]).mean(dim=(1, 2))

    # --- 3a. High-Load Continual Conflict ---
    if gen_idx % 2 == 1:
        ep_hl = make_high_load_continual_episode(2, 32, 2, 7, 3, 0.85, rng)
    else:
        ep_hl = make_high_load_continual_episode(2, 32, 4, 5, 2, 0.68, rng)
    rg3 = torch.Generator(device=device).manual_seed(gen_idx * 23 + seed + 303)
    st_hl = b32[3].init_pop_state(P, 2, seed=gen_idx * 17 + seed)
    for s_np, lm in zip(ep_hl["streams"], ep_hl["learn_masks"]):
        s_t = torch.from_numpy(s_np).to(device)
        for t, dl in enumerate(lm):
            st_hl, _, _, _, af = b32[3].step_pop(pop_dna, st_hl, s_t[:, t], learn=dl, mode=mode, rng=rg3)
            act_acc = act_acc + af
            act_n += 1
    c_all = torch.stack([torch.from_numpy(c).to(device) for c in ep_hl["cues"]], dim=1)
    v_all = torch.stack([torch.from_numpy(v).to(device) for v in ep_hl["vals"]], dim=1)
    B_h, n_d, n_q, D_h = c_all.shape
    _, _, xh_hl, _, _ = b32[3].step_pop(pop_dna, st_hl.wipe_activations(q_mult=n_d * n_q), c_all.reshape(B_h * n_d * n_q, D_h), learn=False, mode=mode, rng=rg3)
    xh_hl = xh_hl.view(P, B_h, n_d, n_q, D_h)
    cos_dom = cos_sim(xh_hl, v_all.unsqueeze(0)).mean(dim=(1, 3))
    r_hl = 1.6 * cos_dom.mean(dim=-1) + 2.0 * cos_dom.min(dim=-1).values + 0.8 * cos_dom[:, 0]

    # --- 3b. Real Continuous 2-Doc Wiki ---
    d2 = torch.from_numpy(concept_corpus.sample_multidoc_batch("train", 2, 2, 10, rng)).to(device)
    rg4 = torch.Generator(device=device).manual_seed(gen_idx * 29 + seed + 404)
    stw = b64.init_pop_state(P, 2, seed=gen_idx * 29 + seed)
    for di in range(2):
        for _ in range(2):
            for t in range(10):
                stw, _, _, _, af = b64.step_pop(pop_dna, stw, d2[:, di, t], learn=True, mode=mode, rng=rg4)
                act_acc = act_acc + af
                act_n += 1
    sq = stw.wipe_activations(q_mult=2)
    df = d2.reshape(4, 10, 64)
    pw = []
    for t in range(9):
        sq, _, xh, _, _ = b64.step_pop(pop_dna, sq, df[:, t], learn=False, mode=mode, rng=rg4)
        pw.append(xh)
    Pw = torch.stack(pw, dim=2).view(P, 2, 2, 9, 64)
    cos_w2 = cos_sim(Pw, d2[:, :, 1:].unsqueeze(0)).mean(dim=(1, 3))
    r_w2 = 1.4 * cos_w2.mean(dim=-1) + 1.4 * cos_w2.min(dim=-1).values

    # --- 4. Shallow-Unsolvable Multi-Timescale Context-Switching (B1, L in {3, 4}!) ---
    # Pure external task-difficulty gap progression (4 -> 8 -> 12 -> 16 ticks of active local tracking!)
    L_m = 3 if (gen_idx % 2 == 1) else 4
    prog = float(gen_idx) / float(max(1, n_gens))
    gap_m = 4 if prog < 0.22 else (8 if prog < 0.45 else (12 if prog < 0.72 else 16))
    bm = b32[L_m]
    ep_m = make_multitimescale_context_v7(2, 32, 4, 4, gap_len=gap_m, reps=3, rng=rng)
    sm = torch.from_numpy(ep_m["stream"]).to(device)
    rg5 = torch.Generator(device=device).manual_seed(gen_idx * 31 + seed + 505)
    stm = bm.init_pop_state(P, 2, seed=gen_idx * 31 + seed)
    for t, dl in enumerate(ep_m["learn_mask"]):
        stm, _, _, _, af = bm.step_pop(pop_dna, stm, sm[:, t], learn=dl, mode=mode, rng=rg5)
        act_acc = act_acc + af
        act_n += 1

    q_seqs = torch.from_numpy(ep_m["q_seqs"]).to(device)          # [2, 4, Q_len, 32]
    q_loc_n = torch.from_numpy(ep_m["q_local_next_idx"]).to(device)
    loc_v = torch.from_numpy(ep_m["local_vecs"]).to(device)       # [2, 4, 32]
    ctx_t = torch.from_numpy(ep_m["ctx_targets"]).to(device)      # [2, 4, 32]
    Q_len = q_seqs.shape[2]
    stq = stm.wipe_activations(q_mult=4)
    qf = q_seqs.reshape(8, Q_len, 32)
    fast_hits = torch.zeros(P, device=device)
    n_fh = 0
    xh_m = torch.zeros(P, 8, 32, device=device)
    for t in range(Q_len):
        stq, _, xh_m, _, _ = bm.step_pop(pop_dna, stq, qf[:, t], learn=False, mode=mode, rng=rg5)
        if 1 <= t <= Q_len - 3:
            xv = xh_m.view(P, 2, 4, 32)
            xv = xv / (xv.norm(dim=-1, keepdim=True) + 1e-8)
            p_loc = torch.einsum("pbcd,bld->pbcl", xv, loc_v).argmax(dim=-1)
            fast_hits = fast_hits + (p_loc == q_loc_n[:, :, t - 1].unsqueeze(0)).float().mean(dim=(1, 2))
            n_fh += 1
    fast_acc = fast_hits / float(max(1, n_fh))
    xc = xh_m.view(P, 2, 4, 32)
    xc_n = xc / (xc.norm(dim=-1, keepdim=True) + 1e-8)
    p_ctx = torch.einsum("pbcd,bkd->pbck", xc_n, ctx_t).argmax(dim=-1)
    ctx_acc = (p_ctx == torch.arange(4, device=device).view(1, 1, 4)).float().mean(dim=(1, 2))
    c_pos = cos_sim(xc, ctx_t.unsqueeze(0))
    c_all_ctx = cos_sim(xc.unsqueeze(3), ctx_t.unsqueeze(0).unsqueeze(2))  # [P, 2, 4, 4]
    eye4 = torch.eye(4, device=device, dtype=torch.bool).view(1, 1, 4, 4)
    c_neg = c_all_ctx.masked_fill(eye4, -2.0).max(dim=-1).values
    joint_mt = torch.sqrt((fast_acc * ctx_acc).clamp(min=1e-6))
    r_mt = 4.2 * joint_mt + 3.0 * ctx_acc + 1.2 * fast_acc + 2.4 * (c_pos - c_neg).mean(dim=(1, 2))

    # --- Unconditional Physical Metabolic ATP (excess-activity cap ONLY, zero sub-threshold kill-reward!) ---
    act_frac = act_acc / float(max(1, act_n))
    r_atp = -1.5 * (act_frac - 0.30).clamp(min=0.0)
    r_alive = -4.0 * (0.06 - act_frac).clamp(min=0.0)

    total_fit = (
        2.4 * r_byte
        + 1.0 * r_c64
        + 1.3 * r_hl
        + 1.3 * r_w2
        + 1.6 * r_mt
        + r_atp
        + r_alive
    )
    total_fit = torch.where(torch.isfinite(total_fit), total_fit, torch.full_like(total_fit, -10.0))
    bi = int(total_fit.argmax().item())
    return total_fit, {
        "fit_mean": float(total_fit.mean().item()),
        "fit_max": float(total_fit[bi].item()),
        "best_bpb": float(bpb_pop[bi].item()),
        "best_byte": float(byte_hit[bi].item()),
        "best_mt_fast": float(fast_acc[bi].item()),
        "best_mt_ctx": float(ctx_acc[bi].item()),
        "best_mt_joint": float(joint_mt[bi].item()),
    }


@torch.no_grad()
def quick_validate_v7(
    dna: DigitalDNAv7,
    mode: str,
    concept_corpus: WikiConceptCorpusV4,
    wiki_corpus: WikiCorpus,
    basis: DeterministicByteBasisV7,
    device: torch.device,
    val_seed: int = 7700,
) -> Tuple[float, Dict[str, float]]:
    rng = np.random.default_rng(val_seed)
    rg = torch.Generator(device=device).manual_seed(val_seed + 4)

    # 1. Zero-Peripheral 256-Way Raw Bytes on wiki_validation (T = 512)
    b256 = ContinuousBrainV7([256, 128, 128], 16, device)
    u8_v1 = torch.from_numpy(basis.sample_u8_batch(wiki_corpus, "validation", 4, 512, np.random.default_rng(val_seed + 10))).to(device)
    u8_v2 = torch.from_numpy(basis.sample_u8_batch(wiki_corpus, "validation", 4, 512, np.random.default_rng(val_seed + 11))).to(device)
    x1, x2 = basis.encode_u8(u8_v1), basis.encode_u8(u8_v2)
    st1 = b256.init_state(4, val_seed + 10); p1 = []
    for t in range(511):
        st1, _, xh, _, _ = b256.step(dna, st1, x1[:, t], learn=True, mode=mode, rng=rg)
        p1.append(xh)
    st2 = b256.init_state(4, val_seed + 11); p2 = []
    for t in range(511):
        st2, _, xh, _, _ = b256.step(dna, st2, x2[:, t], learn=True, mode=mode, rng=rg)
        p2.append(xh)
    rb = basis.calibrate_and_eval_bpb(torch.stack(p1, 1), u8_v1[:, 1:], torch.stack(p2, 1), u8_v2[:, 1:])

    # 2. 64D Concepts + Continual 2a + Real 2-Doc Wiki
    b64 = ContinuousBrainV7([64, 128, 128], 16, device)
    seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("validation", 6, 48, rng)).to(device)
    stc = b64.init_state(6, val_seed + 1); pc = []
    for t in range(47):
        stc, _, xh, _, _ = b64.step(dna, stc, seq_c[:, t], learn=True, mode=mode, track_stats=True, rng=rg)
        pc.append(xh)
    c64 = float(cos_sim(torch.stack(pc, 1)[:, 12:], seq_c[:, 13:]).mean().item())
    skip = 1.0 - float(stc.active_blocks_sum) / float(max(1, stc.total_blocks_sum))

    ep_hl = make_high_load_continual_episode(4, 64, 4, 12, 3, 0.65, rng)
    st_hl = b64.init_state(4, val_seed + 2)
    for s_np, lm in zip(ep_hl["streams"], ep_hl["learn_masks"]):
        s_t = torch.from_numpy(s_np).to(device)
        for t, dl in enumerate(lm):
            st_hl, _, _, _, _ = b64.step(dna, st_hl, s_t[:, t], learn=dl, mode=mode, rng=rg)
    c_ad = torch.cat([torch.from_numpy(ep_hl["cues"][0]).to(device), torch.from_numpy(ep_hl["cues"][-1]).to(device)], dim=1)
    v_ad = torch.cat([torch.from_numpy(ep_hl["vals"][0]).to(device), torch.from_numpy(ep_hl["vals"][-1]).to(device)], dim=1)
    _, _, xh_ad, _, _ = b64.step(dna, st_hl.wipe_activations(q_mult=24), c_ad.reshape(96, 64), learn=False, mode=mode, rng=rg)
    xh_ad = xh_ad.view(4, 24, 64)
    hl_a = float(cos_sim(xh_ad[:, :12], v_ad[:, :12]).mean().item())
    hl_d = float(cos_sim(xh_ad[:, 12:], v_ad[:, 12:]).mean().item())

    d2 = torch.from_numpy(concept_corpus.sample_multidoc_batch("validation", 4, 2, 16, rng)).to(device)
    stw = b64.init_state(4, val_seed + 22)
    for di in range(2):
        for _ in range(2):
            for t in range(16):
                stw, _, _, _, _ = b64.step(dna, stw, d2[:, di, t], learn=True, mode=mode, rng=rg)
    sq = stw.wipe_activations(q_mult=2); df = d2.reshape(8, 16, 64); pw = []
    for t in range(15):
        sq, _, xh, _, _ = b64.step(dna, sq, df[:, t], learn=False, mode=mode, rng=rg)
        pw.append(xh)
    w2 = float(cos_sim(torch.stack(pw, 1).view(4, 2, 15, 64), d2[:, :, 1:]).mean().item())

    # 3. Shallow-Unsolvable Multi-Timescale Context-Switching (L=3 Full vs No-TD, gap=16!)
    ep_m = make_multitimescale_context_v7(8, 32, 4, 4, gap_len=16, reps=3, rng=rng)
    sm = torch.from_numpy(ep_m["stream"]).to(device)
    q_seqs = torch.from_numpy(ep_m["q_seqs"]).to(device)
    q_loc_n = torch.from_numpy(ep_m["q_local_next_idx"]).to(device)
    loc_v = torch.from_numpy(ep_m["local_vecs"]).to(device)
    ctx_t = torch.from_numpy(ep_m["ctx_targets"]).to(device)
    Q_len = q_seqs.shape[2]

    def eval_mt(dims_m: List[int], notd: bool) -> Tuple[float, float, float]:
        bm = ContinuousBrainV7(dims_m, 16, device)
        stm = bm.init_state(8, val_seed + 3)
        for t, dl in enumerate(ep_m["learn_mask"]):
            stm, _, _, _, _ = bm.step(dna, stm, sm[:, t], learn=dl, mode=mode, disable_td=notd, rng=rg)
        stq = stm.wipe_activations(q_mult=4)
        qf = q_seqs.reshape(32, Q_len, 32)
        fhs = []
        xh = torch.zeros(32, 32, device=device)
        for t in range(Q_len):
            stq, _, xh, _, _ = bm.step(dna, stq, qf[:, t], learn=False, mode=mode, disable_td=notd, rng=rg)
            if 1 <= t <= Q_len - 3:
                xv = xh.view(8, 4, 32); xv = xv / (xv.norm(dim=-1, keepdim=True) + 1e-8)
                p_loc = torch.einsum("bcd,bld->bcl", xv, loc_v).argmax(dim=-1)
                fhs.append((p_loc == q_loc_n[:, :, t - 1]).float().mean().item())
        xc = xh.view(8, 4, 32); xc = xc / (xc.norm(dim=-1, keepdim=True) + 1e-8)
        p_ctx = torch.einsum("bcd,bkd->bck", xc, ctx_t).argmax(dim=-1)
        c_acc = float((p_ctx == torch.arange(4, device=device).unsqueeze(0)).float().mean().item())
        f_acc = float(np.mean(fhs))
        return f_acc, c_acc, math.sqrt(max(0.0, f_acc * c_acc))

    f3, c3, j3 = eval_mt([32, 128, 128], False)
    _, c3n, j3n = eval_mt([32, 128, 128], True)
    f4, c4, j4 = eval_mt([32, 128, 128, 128], False)

    score = (
        1.5 * (8.0 - rb["bpb"])
        + 2.5 * rb["exact_byte_acc"]
        + 1.6 * c64
        + 1.5 * (0.5 * (hl_a + hl_d) + min(hl_a, hl_d))
        + 1.8 * w2
        + 2.6 * j3
        + 2.2 * j4
        + 1.4 * (j3 - j3n)
        + 0.25 * min(skip, 0.85)
    )
    return score, {
        "val_bpb": rb["bpb"], "val_bpb_q4": rb["bpb_q4"], "val_byte": rb["exact_byte_acc"],
        "val_c64": c64, "val_skip": skip, "val_hl_a": hl_a, "val_hl_d": hl_d, "val_w2": w2,
        "val_mt_l3_fast": f3, "val_mt_l3_ctx": c3, "val_mt_l3_joint": j3, "val_mt_l3_td_gain": j3 - j3n,
        "val_mt_l4_joint": j4,
    }


def train_one_seed_v7(
    seed: int,
    scale: str,
    mode: str,
    opt_arm: str,
    bptt_steps: int,
    bptt_lr: float,
    pgpe_gens: int,
    pop_size: int,
    lr_mu: float,
    lr_sigma: float,
    sigma_init: float,
    tag_prefix: str,
    concept_corpus: WikiConceptCorpusV4,
    wiki_corpus: WikiCorpus,
    basis: DeterministicByteBasisV7,
    device: torch.device,
) -> Dict:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    scale_off = {"1kb": 100, "2kb": 200, "4kb": 300, "8kb": 400, "16kb": 500}[scale]
    rng = np.random.default_rng(seed * 7000 + scale_off + (37 if mode == "full" else 53))

    dna = DigitalDNAv7(seed=seed, scale=scale).to(device)
    dim_g = dna.num_floats()

    stage_b_info = {}
    if opt_arm == "staged_ba":
        bptt_dev = torch.device("cpu")
        dna_cpu = dna.to(bptt_dev)
        basis_cpu = DeterministicByteBasisV7(bptt_dev)
        stage_b_info = train_stage_b_bptt(dna_cpu, mode, bptt_steps, bptt_lr, seed, concept_corpus, wiki_corpus, basis_cpu, bptt_dev)
        dna = dna_cpu.to(device)
        mu = dna.to_flat_tensor().detach().clone().to(device)
    elif opt_arm == "pure_pgpe":
        mu = torch.zeros(dim_g, dtype=torch.float32, device=device)
    else:
        raise ValueError(f"Unknown opt_arm '{opt_arm}'")

    # Stage A: RTX 5080 Batched `torch.no_grad()` PGPE-ClipUp
    with torch.no_grad():
        assert pop_size % 2 == 0
        half = pop_size // 2
        sigma = torch.full((dim_g,), float(sigma_init), dtype=torch.float32, device=device)
        vel = torch.zeros(dim_g, dtype=torch.float32, device=device)
        alpha_base = lr_mu * math.sqrt(float(dim_g) / 520.0)
        max_speed_base = 2.0 * alpha_base
        momentum = 0.90

        b256 = {
            3: ContinuousBrainV7([256, 64, 64], 16, device),
            4: ContinuousBrainV7([256, 64, 64, 64], 16, device),
        }
        b64 = ContinuousBrainV7([64, 64, 64], 16, device)
        b32 = {
            3: ContinuousBrainV7([32, 64, 64], 16, device),
            4: ContinuousBrainV7([32, 64, 64, 64], 16, device),
        }

        dna.load_flat_numpy(mu.detach().cpu().numpy())
        best_val_score, init_vi = quick_validate_v7(dna, mode, concept_corpus, wiki_corpus, basis, device, val_seed=7700 + seed)
        best_flat = mu.detach().cpu().numpy().copy()
        history = [{"gen": 0, "val_score": best_val_score, **init_vi}]
        print(
            f"[v7 {opt_arm:9s} {scale:4s} {mode:4s} s={seed}] gen   0/{pgpe_gens} | "
            f"BPB={init_vi['val_bpb']:.3f}(Q4={init_vi['val_bpb_q4']:.2f},b={init_vi['val_byte']*100:4.1f}%) "
            f"C64={init_vi['val_c64']:.3f} HL({init_vi['val_hl_a']:.2f},{init_vi['val_hl_d']:.2f}) W2={init_vi['val_w2']:.2f} "
            f"MT(L3 j={init_vi['val_mt_l3_joint']*100:4.1f}%,f={init_vi['val_mt_l3_fast']*100:4.0f}%,c={init_vi['val_mt_l3_ctx']*100:4.0f}%,TD={init_vi['val_mt_l3_td_gain']*100:+4.1f}pp,L4={init_vi['val_mt_l4_joint']*100:4.1f}%) "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )

        gen_pgpe = torch.Generator(device="cpu").manual_seed(seed * 997 + scale_off)
        for gen in range(1, pgpe_gens + 1):
            eps = torch.randn((half, dim_g), generator=gen_pgpe, dtype=torch.float32, device="cpu").to(device)
            delta = eps * sigma.unsqueeze(0)
            theta_pop = torch.cat([mu.unsqueeze(0) + delta, mu.unsqueeze(0) - delta], dim=0)
            pop_dna = PopDNAV7.from_flat(theta_pop, scale=scale)

            fits, st_g = eval_pop_fitness_v7(
                pop_dna, b256, b64, b32, concept_corpus, wiki_corpus, basis, mode, gen, pgpe_gens, seed, rng, device
            )
            ranks = torch.argsort(torch.argsort(fits)).float()
            u = (ranks / float(pop_size - 1)) - 0.5
            u_plus, u_minus = u[:half], u[half:]

            g_mu = ((u_plus - u_minus).unsqueeze(-1) * eps).mean(dim=0)
            g_norm = g_mu.norm() + 1e-8
            prog = float(gen - 1) / float(max(1, pgpe_gens - 1))
            cool = 1.0 if prog < 0.60 else 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * (prog - 0.60) / 0.40))
            alpha = alpha_base * cool
            max_speed = max_speed_base * cool

            vel = momentum * vel + alpha * (g_mu / g_norm)
            v_norm = vel.norm()
            if v_norm > max_speed:
                vel = vel * (max_speed / (v_norm + 1e-8))
            mu = (mu + vel).clamp(-6.0, 6.0)

            r_pair = 0.5 * (u_plus + u_minus)
            g_sig = (r_pair.unsqueeze(-1) * (eps * eps - 1.0)).mean(dim=0)
            sigma = (sigma * torch.exp((lr_sigma * g_sig).clamp(-0.15, 0.15))).clamp(0.02, 0.60)

            if gen % 40 == 0 or gen == pgpe_gens:
                dna.load_flat_numpy(mu.detach().cpu().numpy())
                val_score, vi = quick_validate_v7(dna, mode, concept_corpus, wiki_corpus, basis, device, val_seed=7700 + seed)
                if val_score > best_val_score:
                    best_val_score = val_score
                    best_flat = mu.detach().cpu().numpy().copy()
                history.append({"gen": gen, "val_score": val_score, "sigma_mean": float(sigma.mean().item()), **st_g, **vi})
                print(
                    f"[v7 {opt_arm:9s} {scale:4s} {mode:4s} s={seed}] gen {gen:3d}/{pgpe_gens} fit={st_g['fit_mean']:+.2f}/{st_g['fit_max']:+.2f} | "
                    f"BPB={vi['val_bpb']:.3f}(Q4={vi['val_bpb_q4']:.2f},b={vi['val_byte']*100:4.1f}%) "
                    f"C64={vi['val_c64']:.3f} HL({vi['val_hl_a']:.2f},{vi['val_hl_d']:.2f}) W2={vi['val_w2']:.2f} "
                    f"MT(L3 j={vi['val_mt_l3_joint']*100:4.1f}%,f={vi['val_mt_l3_fast']*100:4.0f}%,c={vi['val_mt_l3_ctx']*100:4.0f}%,TD={vi['val_mt_l3_td_gain']*100:+4.1f}pp,L4={vi['val_mt_l4_joint']*100:4.1f}%) "
                    f"({time.time()-t0:.1f}s)",
                    flush=True,
                )

    dna.load_flat_numpy(best_flat)
    tag = f"{tag_prefix}v7_{scale}_dna_{mode}_seed{seed}"
    bin_path = CKPT_DIR / f"{tag}.bin"
    n_bytes = dna.save_bin(bin_path)
    return {
        "seed": seed, "scale": scale, "mode": mode, "opt_arm": opt_arm,
        "bptt_steps": bptt_steps if opt_arm == "staged_ba" else 0,
        "pgpe_gens": pgpe_gens, "pop_size": pop_size,
        "bin_path": str(bin_path), "dna_bytes": n_bytes,
        "best_val_score": best_val_score, "elapsed_sec": round(time.time() - t0, 2),
        "stage_b": stage_b_info, "history": history,
    }


def bench_speed_v7(concept_corpus: WikiConceptCorpusV4, wiki_corpus: WikiCorpus, basis: DeterministicByteBasisV7, device: torch.device) -> Dict:
    print(f"=== v7 Speed Benchmark on {device} (1kb / 4kb / 8kb / 16kb) ===")
    out = {}
    for sc in ("2kb", "4kb", "8kb", "16kb"):
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        dna = DigitalDNAv7(101, sc).to(device)
        # 3 BPTT steps
        t_b0 = time.time()
        train_stage_b_bptt(dna, "full", 3, 7e-3, 101, concept_corpus, wiki_corpus, basis, device)
        sec_bptt = (time.time() - t_b0) / 3.0
        # 3 PGPE gens (pop=128)
        b256 = {3: ContinuousBrainV7([256, 64, 64], 16, device), 4: ContinuousBrainV7([256, 64, 64, 64], 16, device)}
        b64 = ContinuousBrainV7([64, 64, 64], 16, device)
        b32 = {3: ContinuousBrainV7([32, 64, 64], 16, device), 4: ContinuousBrainV7([32, 64, 64, 64], 16, device)}
        rng = np.random.default_rng(777)
        with torch.no_grad():
            th = torch.randn(128, dna.num_floats(), device=device) * 0.2
            pd = PopDNAV7.from_flat(th, scale=sc)
            eval_pop_fitness_v7(pd, b256, b64, b32, concept_corpus, wiki_corpus, basis, "full", 1, 200, 101, rng, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_p0 = time.time()
            for g in range(2, 5):
                eval_pop_fitness_v7(pd, b256, b64, b32, concept_corpus, wiki_corpus, basis, "full", g, 200, 101, rng, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            sec_pgpe = (time.time() - t_p0) / 3.0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        est_staged_min = (60.0 * sec_bptt + 180.0 * sec_pgpe) / 60.0
        out[sc] = {
            "dna_bytes": dna.num_bytes(),
            "bptt_sec_per_step": round(sec_bptt, 3),
            "pgpe128_sec_per_gen": round(sec_pgpe, 3),
            "est_staged_60b_180p_min": round(est_staged_min, 1),
            "peak_vram_mb": round(peak_mb, 1),
        }
        print(
            f"  [BENCH {sc:4s} {dna.num_bytes():5d} B] BPTT={sec_bptt:.2f}s/step | PGPE(128)={sec_pgpe:.2f}s/gen | "
            f"Est Staged(60+180) ~ {est_staged_min:.1f} min | Peak VRAM={peak_mb:.1f} MB"
        )
    (RES_DIR / "v7_speed_benchmark.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=str, default="2kb", choices=["1kb", "2kb", "4kb", "8kb", "16kb"])
    ap.add_argument("--mode", type=str, default="full", choices=["full", "no_m"])
    ap.add_argument("--opt", type=str, default="staged_ba", choices=["pure_pgpe", "staged_ba"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--bptt-steps", type=int, default=60)
    ap.add_argument("--bptt-lr", type=float, default=6.5e-3)
    ap.add_argument("--pgpe-gens", type=int, default=200)
    ap.add_argument("--pop", type=int, default=128)
    ap.add_argument("--lr-mu", type=float, default=0.14)
    ap.add_argument("--lr-sigma", type=float, default=0.30)
    ap.add_argument("--sigma-init", type=float, default=0.14)
    ap.add_argument("--tag-prefix", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--bench-speed", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    concept_corpus = WikiConceptCorpusV4()
    wiki_corpus = WikiCorpus()
    basis = DeterministicByteBasisV7(device)

    if args.bench_speed:
        bench_speed_v7(concept_corpus, wiki_corpus, basis, device)
        return

    for sd in args.seeds:
        info = train_one_seed_v7(
            seed=sd, scale=args.scale, mode=args.mode, opt_arm=args.opt,
            bptt_steps=args.bptt_steps, bptt_lr=args.bptt_lr,
            pgpe_gens=args.pgpe_gens, pop_size=args.pop,
            lr_mu=args.lr_mu, lr_sigma=args.lr_sigma, sigma_init=args.sigma_init,
            tag_prefix=args.tag_prefix, concept_corpus=concept_corpus,
            wiki_corpus=wiki_corpus, basis=basis, device=device,
        )
        tag = f"{args.tag_prefix}v7_{args.scale}_train_{args.mode}_seed{sd}"
        (RES_DIR / f"{tag}.json").write_text(json.dumps(info, indent=2))
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[PASS] v7 ({args.opt} {args.scale} {args.mode}) complete. Peak GPU VRAM: {peak_mb:.1f} MB")


if __name__ == "__main__":
    main()
