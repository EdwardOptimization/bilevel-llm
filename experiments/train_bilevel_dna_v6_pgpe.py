"""
Iteration 6 (v6) — Zero-Crutch Pure Outer PGPE-ClipUp Evolution on RTX 5080
("Scaling Local Optimizers Up": Pure External-Only Evolution vs v5 BPTT).

STRICT FITNESS PURITY (verified automatically by tests/test_anti_crutch_lm.py):
  - ZERO autograd / ZERO backprop anywhere during outer evolution (`torch.no_grad()` end-to-end!).
  - ZERO internal-state peeking (`hold_l`, `sil_l`, `l1_fast`, `.u[`, `.h[` inside ANY fitness function!).
  - Evaluates P = 128..256 antithetic genomes simultaneously on RTX 5080 Tensor Cores via `PopDNAV6`.
  - Pure external observable outcomes across ALL 5 regimes + unconditional physical metabolic ATP:
      1. Held-out wiki_train 64D Isotropic Concepts + 8D Raw Bytes
      2. High-Load 4-Domain Conflict + Real Continuous 2-Doc Wiki (zero silence gaps)
      3. Non-Markov gap=5..6 Hierarchy at L=3 and L=4 (external target accuracy & contrastive margin ONLY!)
      4. Natural Continuous-Time 2-Tick Multimodal Settling (`[Cue, Mode_j, Mode_j]`, ZERO core crutch!):
         deterministic 1-mode vs ambiguous 2-way self-timed emission, sharpness, 2-draw coverage,
         pre-emission g_out == 0 silence, and mild physical per-tick ATP cost!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["HF_HOME"] = str(ROOT / ".cache" / "hf")
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")
os.environ["TMPDIR"] = str(ROOT / ".tmp")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from core.continuous_brain_v6 import ContinuousBrainV6, DigitalDNAv6, PopDNAV6
from data.benchmarks_v2 import make_high_load_continual_episode
from data.benchmarks_v3 import make_non_markov_hierarchy_v3
from data.concept_peripheral_v4 import WikiConceptCorpusV4
from data.language_streams import RawByteInterface, WikiCorpus

CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def cos_sim(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pn = pred / (torch.sqrt((pred * pred).sum(dim=-1, keepdim=True) + 1e-6))
    tn = target / (torch.sqrt((target * target).sum(dim=-1, keepdim=True) + 1e-6))
    return (pn * tn).sum(dim=-1)


def make_sustained_det_amb_episode(
    batch_size: int,
    dim: int,
    n_det: int = 3,
    n_amb: int = 3,
    n_modes: int = 2,
    reps: int = 3,
    sustain_ticks: int = 2,
    rng: Optional[np.random.Generator] = None,
) -> Dict:
    """
    Natural Continuous-Time Multimodal Episode (ZERO core crutch!):
    Each concept transition is presented as `[Cue, Mode_j, Mode_j, 0, 0]` (`sustain_ticks=2`),
    reflecting real physical sensory persistence where concepts span >= 2 cortical ticks.
    Standard single-pass temporal `W_td` naturally learns BOTH `Cue -> (m0, m1)` AND
    self-sustaining mode attractors `m0 -> m0`, `m1 -> m1`!
    """
    if rng is None:
        rng = np.random.default_rng(6060)
    n_total_cues = n_det + n_amb
    n_total_targs = n_det + n_amb * n_modes

    det_cues = np.zeros((batch_size, n_det, dim), dtype=np.float32)
    det_targs = np.zeros((batch_size, n_det, dim), dtype=np.float32)
    amb_cues = np.zeros((batch_size, n_amb, dim), dtype=np.float32)
    amb_modes = np.zeros((batch_size, n_amb, n_modes, dim), dtype=np.float32)
    all_targets_flat = np.zeros((batch_size, n_total_targs, dim), dtype=np.float32)

    events: List[Tuple[str, int, int]] = []
    for _ in range(reps):
        for i in range(n_det):
            for _ in range(n_modes):
                events.append(("det", i, 0))
        for j in range(n_amb):
            for m in range(n_modes):
                events.append(("amb", j, m))

    stride = 1 + sustain_ticks + 2  # Cue + sustain_ticks * Mode + 2 silence ticks
    T = len(events) * stride
    stream = np.zeros((batch_size, T, dim), dtype=np.float32)
    learn_mask = [False] * T

    for b in range(batch_size):
        raw = rng.standard_normal((n_total_cues + n_total_targs, dim)).astype(np.float32)
        if n_total_cues + n_total_targs <= dim:
            q, _ = np.linalg.qr(raw.T)
            vecs = q.T[: n_total_cues + n_total_targs].astype(np.float32)
        else:
            vecs = raw / (np.linalg.norm(raw, axis=-1, keepdims=True) + 1e-8)

        dc = vecs[:n_det]
        ac = vecs[n_det : n_total_cues]
        ts = vecs[n_total_cues:]
        det_cues[b] = dc
        amb_cues[b] = ac
        all_targets_flat[b] = ts
        det_targs[b] = ts[:n_det]
        for j in range(n_amb):
            amb_modes[b, j] = ts[n_det + j * n_modes : n_det + (j + 1) * n_modes]

        ev_b = list(events)
        rng.shuffle(ev_b)
        pos = 0
        for kind, idx, m in ev_b:
            targ = det_targs[b, idx] if kind == "det" else amb_modes[b, idx, m]
            stream[b, pos] = dc[idx] if kind == "det" else ac[idx]
            for s_k in range(sustain_ticks):
                stream[b, pos + 1 + s_k] = targ
                if b == 0:
                    learn_mask[pos + 1 + s_k] = True
            pos += stride

    return {
        "stream": stream,
        "learn_mask": learn_mask,
        "det_cues": det_cues,
        "det_targs": det_targs,
        "amb_cues": amb_cues,
        "amb_modes": amb_modes,
        "all_targets_flat": all_targets_flat,
    }


# ============================================================================
# Pure External-Only Population Fitness Evaluation (Strictly torch.no_grad()!)
# ============================================================================
@torch.no_grad()
def eval_pop_fitness(
    pop_dna: PopDNAV6,
    brains_64: Dict[int, ContinuousBrainV6],
    brains_32: Dict[int, ContinuousBrainV6],
    brains_8: Dict[int, ContinuousBrainV6],
    concept_corpus: WikiConceptCorpusV4,
    wiki_corpus: WikiCorpus,
    mode: str,
    gen_idx: int,
    seed: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Evaluates ALL `P` genomes in parallel on RTX 5080 under `torch.no_grad()`.
    Strictly external observable outcomes + unconditional physical metabolic ATP burn.
    """
    P = pop_dna.P
    act_accum = torch.zeros(P, device=device)
    act_cnt = 0

    # --- 1. Streaming WikiText-2 64D Isotropic Concepts + 8D Raw Bytes ---
    seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("train", batch_size=2, seq_len=24, rng=rng)).to(device)
    bc = brains_64[3]
    rg1 = torch.Generator(device=device).manual_seed(gen_idx * 17 + seed + 101)
    st = bc.init_pop_state(P, 2, seed=gen_idx * 11 + seed)
    preds_c = []
    for t in range(seq_c.shape[1] - 1):
        st, _, xh, _, af = bc.step_pop(pop_dna, st, seq_c[:, t], learn=True, mode=mode, rng=rg1)
        preds_c.append(xh)
        act_accum = act_accum + af
        act_cnt += 1
    Pc = torch.stack(preds_c, dim=2)  # [P, B, T-1, 64]
    Yc = seq_c[:, 1:].unsqueeze(0)
    sl = slice(6, None)
    r_c64 = cos_sim(Pc[:, :, sl], Yc[:, :, sl]).mean(dim=(1, 2)) - 0.35 * (64.0 * ((Pc[:, :, sl] - Yc[:, :, sl]) ** 2).mean(dim=(1, 2, 3))).clamp(max=4.0)

    seq_a = torch.from_numpy(wiki_corpus.sample_byte_batch("train", batch_size=2, seq_len=24, rng=rng)).to(device)
    ba = brains_8[3]
    rg2 = torch.Generator(device=device).manual_seed(gen_idx * 19 + seed + 202)
    sta = ba.init_pop_state(P, 2, seed=gen_idx * 13 + seed)
    preds_a = []
    for t in range(seq_a.shape[1] - 1):
        sta, _, xh, _, af = ba.step_pop(pop_dna, sta, seq_a[:, t], learn=True, mode=mode, rng=rg2)
        preds_a.append(xh)
        act_accum = act_accum + af
        act_cnt += 1
    Pa = torch.stack(preds_a, dim=2)
    Ya = seq_a[:, 1:].unsqueeze(0)
    bit_acc_a = ((Pa[:, :, sl] >= 0.0) == (Ya[:, :, sl] >= 0.0)).float().mean(dim=(1, 2, 3))
    mse_a = ((Pa[:, :, sl] - Ya[:, :, sl]) ** 2).mean(dim=(1, 2, 3)).clamp(max=4.0)
    r_a8 = 1.6 * bit_acc_a - 0.85 * mse_a

    # --- 2a. High-Load Continual Conflict (2-Domain High-Conflict / 4-Domain Alternating) ---
    if gen_idx % 2 == 1:
        ep_hl = make_high_load_continual_episode(batch_size=2, dim=32, n_domains=2, pairs_per_domain=7, reps=3, conflict_frac=0.85, rng=rng)
    else:
        ep_hl = make_high_load_continual_episode(batch_size=2, dim=32, n_domains=4, pairs_per_domain=5, reps=2, conflict_frac=0.68, rng=rng)
    b32 = brains_32[3]
    rg3 = torch.Generator(device=device).manual_seed(gen_idx * 23 + seed + 303)
    st_hl = b32.init_pop_state(P, 2, seed=gen_idx * 17 + seed)
    n_dom = len(ep_hl["streams"])
    for d_idx in range(n_dom):
        s_t = torch.from_numpy(ep_hl["streams"][d_idx]).to(device)
        for t, dl in enumerate(ep_hl["learn_masks"][d_idx]):
            st_hl, _, _, _, af = b32.step_pop(pop_dna, st_hl, s_t[:, t], learn=dl, mode=mode, rng=rg3)
            act_accum = act_accum + af
            act_cnt += 1
    cues_all = torch.stack([torch.from_numpy(c).to(device) for c in ep_hl["cues"]], dim=1)  # [B, n_dom, n_q, 32]
    vals_all = torch.stack([torch.from_numpy(v).to(device) for v in ep_hl["vals"]], dim=1)
    B_hl, _, n_q, D_hl = cues_all.shape
    M_hl = n_dom * n_q
    st_hl_q = st_hl.wipe_activations(q_mult=M_hl)
    _, _, xh_hl, _, _ = b32.step_pop(pop_dna, st_hl_q, cues_all.reshape(B_hl * M_hl, D_hl), learn=False, mode=mode, rng=rg3)
    xo_hl = xh_hl.view(P, B_hl, n_dom, n_q, D_hl)
    cos_dom = cos_sim(xo_hl, vals_all.unsqueeze(0)).mean(dim=(1, 3))  # [P, n_dom]
    mse_dom = (float(D_hl) * ((xo_hl - vals_all.unsqueeze(0)) ** 2).mean(dim=(1, 3, 4))).clamp(max=4.0)
    r_hl = 1.5 * cos_dom.mean(dim=-1) + 2.0 * cos_dom.min(dim=-1).values + 0.6 * cos_dom[:, 0] + 0.9 * cos_dom[:, -1] - 0.25 * mse_dom.mean(dim=-1)

    # --- 2b. Real Continuous 2-Doc WikiText-2 Continual (ZERO silence gaps!) ---
    d2_tr = torch.from_numpy(concept_corpus.sample_multidoc_batch("train", batch_size=2, n_docs=2, doc_len=10, rng=rng)).to(device)
    rg4 = torch.Generator(device=device).manual_seed(gen_idx * 29 + seed + 404)
    st_w2 = bc.init_pop_state(P, 2, seed=gen_idx * 29 + seed)
    for d_idx in range(2):
        for _ in range(2):
            for t in range(10):
                st_w2, _, _, _, af = bc.step_pop(pop_dna, st_w2, d2_tr[:, d_idx, t], learn=True, mode=mode, rng=rg4)
                act_accum = act_accum + af
                act_cnt += 1
    st_w2_q = st_w2.wipe_activations(q_mult=2)
    df_w2 = d2_tr.reshape(4, 10, 64)
    pw2 = []
    for t in range(9):
        st_w2_q, _, xh, _, _ = bc.step_pop(pop_dna, st_w2_q, df_w2[:, t], learn=False, mode=mode, rng=rg4)
        pw2.append(xh)
    Pw2 = torch.stack(pw2, dim=2).view(P, 2, 2, 9, 64)
    cos_w2 = cos_sim(Pw2, d2_tr[:, :, 1:].unsqueeze(0)).mean(dim=(1, 3))  # [P, 2]
    r_w2 = 1.1 * cos_w2.mean(dim=-1) + 1.1 * cos_w2.min(dim=-1).values

    # --- 3. Non-Markov Hierarchy at L=3 & L=4 (PURE External Target Prediction ONLY!) ---
    # Pure external task-difficulty curriculum (gap=2 -> gap=4 -> gap=6, ZERO internal proxies!)
    L_h = 3 if (gen_idx % 2 == 1) else 4
    if gen_idx <= 80:
        gap_h = 2
    elif gen_idx <= 160:
        gap_h = 4
    else:
        gap_h = 6
    bh = brains_32[L_h]
    ep_h = make_non_markov_hierarchy_v3(batch_size=3, dim=32, n_rules=2, n_probes=2, n_distractors=6, gap_len=gap_h, reps=2, rng=rng)
    sh = torch.from_numpy(ep_h["stream"]).to(device)
    all_th = torch.from_numpy(ep_h["all_targets"]).to(device)  # [3, 4, 32]
    rg5 = torch.Generator(device=device).manual_seed(gen_idx * 31 + seed + 505)
    st_h = bh.init_pop_state(P, 3, seed=gen_idx * 19 + seed)
    for t, dl in enumerate(ep_h["learn_mask"]):
        st_h, _, _, _, af = bh.step_pop(pop_dna, st_h, sh[:, t], learn=dl, mode=mode, rng=rg5)
        act_accum = act_accum + af
        act_cnt += 1
    qs = ep_h["queries"]
    n_qh = len(qs)
    seq_h = torch.stack([torch.from_numpy(q["seq"]).to(device) for q in qs], dim=1)       # [3, 4, Q_T, 32]
    targs_h = torch.stack([torch.from_numpy(q["target"]).to(device) for q in qs], dim=1)  # [3, 4, 32]
    t_idx_h = torch.tensor([q["target_flat_idx"] for q in qs], device=device).view(1, 1, n_qh)
    Q_T = seq_h.shape[2]
    st_hq = st_h.wipe_activations(q_mult=n_qh)
    seq_hf = seq_h.reshape(3 * n_qh, Q_T, 32)
    xo_h = torch.zeros(P, 3 * n_qh, 32, device=device)
    for t in range(Q_T):
        st_hq, _, xo_h, _, _ = bh.step_pop(pop_dna, st_hq, seq_hf[:, t], learn=False, mode=mode, rng=rg5)
    xo_h = xo_h.view(P, 3, n_qh, 32)
    c_pos_h = cos_sim(xo_h, targs_h.unsqueeze(0))
    wrong_h = torch.cat([targs_h[:, 2:], targs_h[:, :2]], dim=1).unsqueeze(0)
    c_neg_h = cos_sim(xo_h, wrong_h)
    xh_n = xo_h / (xo_h.norm(dim=-1, keepdim=True) + 1e-8)
    preds_hi = torch.einsum("pbqd,bkd->pbqk", xh_n, all_th).argmax(dim=-1)
    top1_h = (preds_hi == t_idx_h).float().mean(dim=(1, 2))
    r_hier = 2.6 * top1_h + 1.4 * c_pos_h.mean(dim=(1, 2)) + 1.8 * (c_pos_h - c_neg_h).mean(dim=(1, 2))

    # --- 4. Natural Continuous-Time 2-Tick Multimodal Self-Timed Settling (ZERO core crutch!) ---
    ep_s = make_sustained_det_amb_episode(batch_size=2, dim=32, n_det=2, n_amb=2, n_modes=2, reps=3, sustain_ticks=2, rng=rng)
    ss = torch.from_numpy(ep_s["stream"]).to(device)
    det_c = torch.from_numpy(ep_s["det_cues"]).to(device)      # [2, 2, 32]
    det_t = torch.from_numpy(ep_s["det_targs"]).to(device)     # [2, 2, 32]
    amb_c = torch.from_numpy(ep_s["amb_cues"]).to(device)      # [2, 2, 32]
    amb_m = torch.from_numpy(ep_s["amb_modes"]).to(device)     # [2, 2, 2, 32]
    all_tf = torch.from_numpy(ep_s["all_targets_flat"]).to(device)  # [2, 6, 32]
    rg6 = torch.Generator(device=device).manual_seed(gen_idx * 37 + seed + 606)
    st_s = b32.init_pop_state(P, 2, seed=gen_idx * 23 + seed)
    for t, dl in enumerate(ep_s["learn_mask"]):
        st_s, _, _, _, af = b32.step_pop(pop_dna, st_s, ss[:, t], learn=dl, mode=mode, rng=rg6)
        act_accum = act_accum + af
        act_cnt += 1

    # Shared-weight wiped queries: 2 det + 2 independent draws x 2 amb = 6 queries per batch element
    M_s = 6
    cues_cat = torch.cat([det_c, amb_c, amb_c], dim=1)  # [2, 6, 32]
    st_sq = st_s.wipe_activations(q_mult=M_s)
    st_sc, _, _, _, _ = b32.step_pop(pop_dna, st_sq, cues_cat.reshape(2 * M_s, 32), learn=False, mode=mode, rng=rg6)
    max_tk = 8
    _, e_hat, e_ticks, g_tr, _, _ = b32.think_and_emit_pop(pop_dna, st_sc, max_ticks=max_tk, emit_th=0.15, rng=rg6)
    e_hat = e_hat.view(P, 2, M_s, 32)
    e_ticks = e_ticks.view(P, 2, M_s)
    g_all = torch.stack(g_tr, dim=-1).view(P, 2, M_s, max_tk)

    # Deterministic cues (slots 0..1): sharp + fast emission under ATP cost
    det_cos = cos_sim(e_hat[:, :, :2], det_t.unsqueeze(0)).mean(dim=(1, 2))
    t_det = e_ticks[:, :, :2].mean(dim=(1, 2))

    # Ambiguous 2-way cues (draw 0: slots 2..3, draw 1: slots 4..5)
    h_a0, h_a1 = e_hat[:, :, 2:4], e_hat[:, :, 4:6]
    mid = amb_m.mean(dim=2)
    mid = mid / (mid.norm(dim=-1, keepdim=True) + 1e-8)

    c00 = cos_sim(h_a0, amb_m[:, :, 0].unsqueeze(0))
    c01 = cos_sim(h_a0, amb_m[:, :, 1].unsqueeze(0))
    c10 = cos_sim(h_a1, amb_m[:, :, 0].unsqueeze(0))
    c11 = cos_sim(h_a1, amb_m[:, :, 1].unsqueeze(0))
    c0_best = torch.maximum(c00, c01)
    c1_best = torch.maximum(c10, c11)
    c0_mid = cos_sim(h_a0, mid.unsqueeze(0))
    c1_mid = cos_sim(h_a1, mid.unsqueeze(0))

    # Sharpness & valid-mode hit
    ha_both = torch.stack([h_a0, h_a1], dim=3)  # [P, 2, 2, 2, 32]
    ha_n = ha_both / (ha_both.norm(dim=-1, keepdim=True) + 1e-8)
    pidx = torch.einsum("pbijd,bkd->pbijk", ha_n, all_tf).argmax(dim=-1)
    valid_lo = (2 + torch.arange(2, device=device) * 2).view(1, 1, 2, 1)
    is_valid = (pidx >= valid_lo) & (pidx < valid_lo + 2)
    best_both = torch.stack([c0_best, c1_best], dim=-1)
    mid_both = torch.stack([c0_mid, c1_mid], dim=-1)
    sharp_hit = (is_valid & (best_both > mid_both + 0.05)).float().mean(dim=(1, 2, 3))
    sharp_margin = (best_both - mid_both).clamp(-0.5, 0.5).mean(dim=(1, 2, 3))
    amb_cos = best_both.mean(dim=(1, 2, 3))

    # 2-draw mode coverage (rewards covering BOTH mode 0 and mode 1 across the 2 independent draws!)
    cov_cos = 0.5 * (torch.maximum(c00, c10).mean(dim=(1, 2)) + torch.maximum(c01, c11).mean(dim=(1, 2)))
    pick0 = (c01 > c00)
    pick1 = (c11 > c10)
    both_modes = (pick0 != pick1).float().mean(dim=(1, 2))

    # Pre-emission silence on ambiguous cues + emergent adaptive timing via physical ATP cost
    t_amb = e_ticks[:, :, 2:].mean(dim=(1, 2))
    tk_grid = torch.arange(1, max_tk + 1, device=device).view(1, 1, 1, max_tk)
    pre_m = (tk_grid < e_ticks[:, :, 2:].unsqueeze(-1)).float()
    pre_sil_mean = (g_all[:, :, 2:] * pre_m).sum(dim=(1, 2, 3)) / (pre_m.sum(dim=(1, 2, 3)) + 1.0)
    # Penalize never emitting (hitting safety cap without opening G_omega)
    did_emit_det = (g_all[:, :, :2].max(dim=-1).values > 0.15).float().mean(dim=(1, 2))
    did_emit_amb = (g_all[:, :, 2:].max(dim=-1).values > 0.15).float().mean(dim=(1, 2))

    # Pure external anti-mode-collapse reward + autonomous silence on blurry ticks!
    c_tick = 0.040
    # Reward emitting fast on sharp DET (t_det ~ 1) while staying silent on blurry AMB tick 1 and thinking longer (t_amb > t_det)!
    blur_t1_amb = (g_all[:, :, 2:, 0]).mean(dim=(1, 2))
    open_t1_det = (g_all[:, :, :2, 0] > 0.15).float().mean(dim=(1, 2))
    r_think = (
        1.5 * det_cos
        + 1.0 * amb_cos
        + 1.8 * sharp_hit
        + 1.6 * sharp_margin
        + 3.6 * cov_cos
        + 3.6 * both_modes
        + 2.4 * (sharp_hit * both_modes)
        + 0.8 * open_t1_det
        + 0.5 * did_emit_amb
        - 1.6 * blur_t1_amb
        - c_tick * (t_det + t_amb)
        - 2.5 * pre_sil_mean
    )

    # --- Unconditional Physical Metabolic ATP Cost ---
    act_frac = act_accum / float(max(1, act_cnt))
    r_atp = -1.2 * (act_frac - 0.25).clamp(min=0.0) - 0.15 * act_frac
    # Penalize dead-brain collapse (zero activity!)
    r_alive = -4.0 * (0.04 - act_frac).clamp(min=0.0)

    total_fit = (
        1.4 * r_c64
        + 1.0 * r_a8
        + 1.5 * r_hl
        + 2.4 * r_w2
        + 2.6 * r_hier
        + 1.5 * r_think
        + r_atp
        + r_alive
    )
    total_fit = torch.where(torch.isfinite(total_fit), total_fit, torch.full_like(total_fit, -10.0))

    best_i = int(total_fit.argmax().item())
    stats = {
        "fit_mean": float(total_fit.mean().item()),
        "fit_max": float(total_fit[best_i].item()),
        "best_c64": float(cos_sim(Pc[best_i, :, sl], Yc[0, :, sl]).mean().item()),
        "best_a8": float(bit_acc_a[best_i].item()),
        "best_hl_min": float(cos_dom[best_i].min().item()),
        "best_w2": float(cos_w2[best_i].mean().item()),
        "best_hier": float(top1_h[best_i].item()),
        "best_t_det": float(t_det[best_i].item()),
        "best_t_amb": float(t_amb[best_i].item()),
        "best_sh": float(sharp_hit[best_i].item()),
        "best_cov": float(both_modes[best_i].item()),
        "best_skip": float(1.0 - act_frac[best_i].item()),
    }
    return total_fit, stats


@torch.no_grad()
def quick_validate_v6(
    dna: DigitalDNAv6,
    mode: str,
    concept_corpus: WikiConceptCorpusV4,
    wiki_corpus: WikiCorpus,
    device: torch.device,
    val_seed: int = 7600,
) -> Tuple[float, Dict[str, float]]:
    rng = np.random.default_rng(val_seed)
    rg = torch.Generator(device="cpu").manual_seed(val_seed + 4)

    # 1. Held-out wiki_validation 64D Concepts + 8D Raw Bytes
    b_c = ContinuousBrainV6(dims=[64, 128, 128], block_size=16, device=device)
    seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("validation", batch_size=6, seq_len=48, rng=rng)).to(device)
    st = b_c.init_state(6, seed=val_seed + 1)
    preds = []
    for t in range(seq_c.shape[1] - 1):
        st, _, xh, _, _ = b_c.step(dna, st, seq_c[:, t], learn=True, mode=mode, track_stats=True, rng=rg)
        preds.append(xh)
    c_cos = float(cos_sim(torch.stack(preds, dim=1)[:, 12:], seq_c[:, 13:]).mean().item())
    skip_rate = 1.0 - float(st.active_blocks_sum) / float(max(1, st.total_blocks_sum))

    b_a = ContinuousBrainV6(dims=[8, 128, 128], block_size=16, device=device)
    seq_a = torch.from_numpy(wiki_corpus.sample_byte_batch("validation", batch_size=6, seq_len=120, rng=rng)).to(device)
    sta = b_a.init_state(6, seed=val_seed + 11)
    pa = []
    for t in range(seq_a.shape[1] - 1):
        sta, _, xh, _, _ = b_a.step(dna, sta, seq_a[:, t], learn=True, mode=mode, rng=rg)
        pa.append(xh)
    ma = RawByteInterface.metrics(torch.stack(pa, dim=1)[:, 30:], seq_a[:, 31:])

    # 2a. High-Load 4-Domain Conflict
    ep_hl = make_high_load_continual_episode(batch_size=4, dim=64, n_domains=4, pairs_per_domain=12, reps=3, conflict_frac=0.65, rng=rng)
    st_hl = b_c.init_state(4, seed=val_seed + 2)
    for d_idx in range(4):
        s_t = torch.from_numpy(ep_hl["streams"][d_idx]).to(device)
        for t, dl in enumerate(ep_hl["learn_masks"][d_idx]):
            st_hl, _, _, _, _ = b_c.step(dna, st_hl, s_t[:, t], learn=dl, mode=mode, rng=rg)
    c_ad = torch.cat([torch.from_numpy(ep_hl["cues"][0]).to(device), torch.from_numpy(ep_hl["cues"][-1]).to(device)], dim=1)
    v_ad = torch.cat([torch.from_numpy(ep_hl["vals"][0]).to(device), torch.from_numpy(ep_hl["vals"][-1]).to(device)], dim=1)
    _, _, xh_ad, _, _ = b_c.step(dna, st_hl.wipe_activations(q_mult=24), c_ad.reshape(96, 64), learn=False, mode=mode, rng=rg)
    xo_ad = xh_ad.view(4, 24, 64)
    hl_a = float(cos_sim(xo_ad[:, :12], v_ad[:, :12]).mean().item())
    hl_d = float(cos_sim(xo_ad[:, 12:], v_ad[:, 12:]).mean().item())

    # 2b. Real 2-Doc Wiki
    d2_val = torch.from_numpy(concept_corpus.sample_multidoc_batch("validation", batch_size=4, n_docs=2, doc_len=16, rng=rng)).to(device)
    st_w2 = b_c.init_state(4, seed=val_seed + 22)
    for d_idx in range(2):
        for _ in range(2):
            for t in range(16):
                st_w2, _, _, _, _ = b_c.step(dna, st_w2, d2_val[:, d_idx, t], learn=True, mode=mode, rng=rg)
    sq_w = st_w2.wipe_activations(q_mult=2)
    df_w = d2_val.reshape(8, 16, 64)
    ps_w = []
    for t in range(15):
        sq_w, _, xh, _, _ = b_c.step(dna, sq_w, df_w[:, t], learn=False, mode=mode, rng=rg)
        ps_w.append(xh)
    wiki2_mean = float(cos_sim(torch.stack(ps_w, dim=1).view(4, 2, 15, 64), d2_val[:, :, 1:]).mean().item())

    # 3. Non-Markov Hierarchy at L=3 & L=4 (gap=6)
    ep_h = make_non_markov_hierarchy_v3(batch_size=8, dim=32, n_rules=2, n_probes=3, gap_len=6, reps=4, rng=rng)
    sh = torch.from_numpy(ep_h["stream"]).to(device)
    all_t = torch.from_numpy(ep_h["all_targets"]).to(device)
    qs = ep_h["queries"]
    n_q = len(qs)
    seq_all = torch.stack([torch.from_numpy(q["seq"]).to(device) for q in qs], dim=1)
    t_idx = torch.tensor([q["target_flat_idx"] for q in qs], device=device).view(1, n_q)

    def eval_h(dims_h: List[int], notd: bool = False) -> float:
        bh = ContinuousBrainV6(dims=dims_h, block_size=16, device=device)
        sth = bh.init_state(8, seed=val_seed + 3)
        for t, dl in enumerate(ep_h["learn_mask"]):
            sth, _, _, _, _ = bh.step(dna, sth, sh[:, t], learn=dl, mode=mode, disable_td=notd, rng=rg)
        stq = sth.wipe_activations(q_mult=n_q)
        sf = seq_all.reshape(8 * n_q, seq_all.shape[2], 32)
        xo = torch.zeros((8 * n_q, 32), device=device)
        for t in range(seq_all.shape[2]):
            stq, _, xo, _, _ = bh.step(dna, stq, sf[:, t], learn=False, mode=mode, disable_td=notd, rng=rg)
        xn = xo.view(8, n_q, 32)
        xn = xn / (xn.norm(dim=-1, keepdim=True) + 1e-8)
        preds_i = torch.einsum("bqd,bkd->bqk", xn, all_t).argmax(dim=-1)
        return float((preds_i == t_idx).float().mean().item())

    hier_l3 = eval_h([32, 128, 128])
    hier_l4 = eval_h([32, 128, 128, 128])
    hier_notd = eval_h([32, 128, 128], notd=True)

    # 4. Sustained-Concept Self-Timed Multimodal Settling
    b_s = ContinuousBrainV6(dims=[32, 128, 128], block_size=16, device=device)
    ep_s = make_sustained_det_amb_episode(batch_size=6, dim=32, n_det=3, n_amb=3, n_modes=2, reps=4, sustain_ticks=2, rng=rng)
    ss_t = torch.from_numpy(ep_s["stream"]).to(device)
    st_s = b_s.init_state(6, seed=val_seed + 4)
    for t, dl in enumerate(ep_s["learn_mask"]):
        st_s, _, _, _, _ = b_s.step(dna, st_s, ss_t[:, t], learn=dl, mode=mode, rng=rg)
    dc_t = torch.from_numpy(ep_s["det_cues"]).to(device)
    dt_t = torch.from_numpy(ep_s["det_targs"]).to(device)
    ac_t = torch.from_numpy(ep_s["amb_cues"]).to(device)
    am_t = torch.from_numpy(ep_s["amb_modes"]).to(device)
    all_tf = torch.from_numpy(ep_s["all_targets_flat"]).to(device)

    cues_cat = torch.cat([dc_t, ac_t.repeat_interleave(6, dim=1)], dim=1)  # [6, 21, 32]
    st_c, _, _, _, _ = b_s.step(dna, st_s.wipe_activations(q_mult=21), cues_cat.reshape(6 * 21, 32), learn=False, mode=mode, rng=rg)
    _, e_hat, e_ticks, g_tr, _, _ = b_s.think_and_emit(dna, st_c, max_ticks=12, emit_th=0.15, rng=rg)
    e_hat = e_hat.view(6, 21, 32)
    e_ticks = e_ticks.view(6, 21)
    g_all = torch.stack(g_tr, dim=-1).view(6, 21, 12)

    t_det = float(e_ticks[:, :3].mean().item())
    t_amb = float(e_ticks[:, 3:].mean().item())
    det_cos = float(cos_sim(e_hat[:, :3], dt_t).mean().item())
    tk_idx = torch.arange(1, 13, device=device).view(1, 1, 12)
    pre_mask = tk_idx < e_ticks[:, 3:].unsqueeze(-1)
    pre_sil_max = float(g_all[:, 3:][pre_mask].max().item()) if pre_mask.any() else 0.0

    ah = e_hat[:, 3:].view(6, 3, 6, 32)
    ah_n = ah / (ah.norm(dim=-1, keepdim=True) + 1e-8)
    mid = am_t.mean(dim=2)
    mid = mid / (mid.norm(dim=-1, keepdim=True) + 1e-8)
    sims_v = torch.einsum("bijd,bimd->bijm", ah_n, am_t)
    best_c, best_m = sims_v.max(dim=-1)
    mid_c = (ah_n * mid.unsqueeze(2)).sum(dim=-1)
    pidx = torch.einsum("bijd,bkd->bijk", ah_n, all_tf).argmax(dim=-1)
    valid_lo = (3 + torch.arange(3, device=device) * 2).view(1, 3, 1)
    is_v = (pidx >= valid_lo) & (pidx < valid_lo + 2)
    amb_sharp = float((is_v & (best_c > mid_c + 0.05)).float().mean().item())
    amb_cos = float(best_c.mean().item())
    ch = best_m.cpu().numpy()
    cov = float(np.mean([(np.bincount(ch[b, a], minlength=2) > 0).mean() for b in range(6) for a in range(3)]))

    hl_bal = 1.4 * 0.5 * (hl_a + hl_d) + 2.2 * min(hl_a, hl_d)
    byte_pen = max(0.0, ma["mse"] - 1.0)
    adapt_bonus = 0.5 * min(max(0.0, t_amb - t_det), 3.0)
    score = (
        1.4 * c_cos
        + 1.0 * ma["bit_acc"]
        - 1.5 * byte_pen
        + hl_bal
        + 1.6 * wiki2_mean
        + 2.0 * hier_l3
        + 2.0 * hier_l4
        + 0.8 * det_cos
        + 1.2 * amb_cos
        + 1.8 * amb_sharp
        + 1.4 * cov
        + adapt_bonus
        + 0.25 * min(skip_rate, 0.85)
        - 3.0 * pre_sil_max
    )
    return score, {
        "val_c64": c_cos,
        "val_a_bit": ma["bit_acc"],
        "val_a_mse": ma["mse"],
        "val_skip": skip_rate,
        "val_hl_a": hl_a,
        "val_hl_d": hl_d,
        "val_wiki2": wiki2_mean,
        "val_hier_l3": hier_l3,
        "val_hier_l4": hier_l4,
        "val_hier_notd": hier_notd,
        "val_t_det": t_det,
        "val_t_amb": t_amb,
        "val_det_cos": det_cos,
        "val_amb_cos": amb_cos,
        "val_amb_sharp": amb_sharp,
        "val_amb_cov": cov,
        "val_pre_sil": pre_sil_max,
    }


# ============================================================================
# PGPE-ClipUp Outer Evolution Loop (Pure torch.no_grad() on RTX 5080!)
# ============================================================================
@torch.no_grad()
def train_one_seed_pgpe_v6(
    seed: int,
    scale: str,
    mode: str,
    n_gens: int,
    pop_size: int,
    lr_mu: float,
    lr_sigma: float,
    sigma_init: float,
    init_mode: str,
    concept_corpus: WikiConceptCorpusV4,
    wiki_corpus: WikiCorpus,
    device: torch.device,
    tag_prefix: str = "",
) -> Dict:
    t0 = time.time()
    assert pop_size % 2 == 0, "pop_size must be even for antithetic PGPE"
    half = pop_size // 2

    torch.manual_seed(seed)
    np.random.seed(seed)
    scale_off = {"small": 100, "base": 200, "large": 300}[scale]
    rng = np.random.default_rng(seed * 6000 + scale_off + (37 if mode == "full" else 53))

    dna_eval = DigitalDNAv6(seed=seed, scale=scale).to(device)
    dim_g = dna_eval.num_floats()

    if init_mode == "zero":
        mu = torch.zeros(dim_g, dtype=torch.float32, device=device)
    elif init_mode == "warm_v5":
        v5_path = CKPT_DIR / (f"v5_{scale}_dna_{mode}_seed{seed}.bin" if scale != "base" else f"v5_dna_{mode}_seed{seed}.bin")
        arr = np.frombuffer(v5_path.read_bytes(), dtype=np.float32).copy()
        mu = torch.from_numpy(arr).to(device)
    else:
        mu = dna_eval.to_flat_tensor().detach().clone().to(device)

    sigma = torch.full((dim_g,), float(sigma_init), dtype=torch.float32, device=device)
    vel = torch.zeros(dim_g, dtype=torch.float32, device=device)

    # ClipUp step scaling invariant across DNA scales (small 265 / base 520 / large 1030)
    alpha_base = lr_mu * math.sqrt(float(dim_g) / 520.0)
    max_speed_base = 2.0 * alpha_base
    momentum = 0.90

    brains_64 = {3: ContinuousBrainV6([64, 64, 64], 16, device)}
    brains_32 = {
        3: ContinuousBrainV6([32, 64, 64], 16, device),
        4: ContinuousBrainV6([32, 64, 64, 64], 16, device),
    }
    brains_8 = {3: ContinuousBrainV6([8, 64, 64], 16, device)}

    best_val_score = -1e9
    best_flat = mu.detach().cpu().numpy().copy()
    history = []

    gen_pgpe = torch.Generator(device="cpu").manual_seed(seed * 991 + scale_off)

    for gen in range(1, n_gens + 1):
        eps = torch.randn((half, dim_g), generator=gen_pgpe, dtype=torch.float32, device="cpu").to(device)
        delta = eps * sigma.unsqueeze(0)
        theta_pop = torch.cat([mu.unsqueeze(0) + delta, mu.unsqueeze(0) - delta], dim=0)
        pop_dna = PopDNAV6.from_flat(theta_pop, scale=scale)

        fits, st_g = eval_pop_fitness(
            pop_dna, brains_64, brains_32, brains_8, concept_corpus, wiki_corpus, mode, gen, seed, rng, device
        )

        # Centered rank utility in [-0.5, +0.5] (outlier-proof)
        ranks = torch.argsort(torch.argsort(fits)).float()
        u = (ranks / float(pop_size - 1)) - 0.5
        u_plus, u_minus = u[:half], u[half:]

        # PGPE center gradient + ClipUp Euclidean trust-region update
        g_mu = ((u_plus - u_minus).unsqueeze(-1) * eps).mean(dim=0)
        g_norm = g_mu.norm() + 1e-8
        # Gentle cosine anneal over last 40% of evolution
        prog = float(gen - 1) / float(max(1, n_gens - 1))
        cool = 1.0 if prog < 0.60 else 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * (prog - 0.60) / 0.40))
        alpha = alpha_base * cool
        max_speed = max_speed_base * cool

        vel = momentum * vel + alpha * (g_mu / g_norm)
        v_norm = vel.norm()
        if v_norm > max_speed:
            vel = vel * (max_speed / (v_norm + 1e-8))
        mu = (mu + vel).clamp(-6.0, 6.0)

        # Adaptive per-dimension sigma update in log-space
        r_pair = 0.5 * (u_plus + u_minus)
        g_sig = (r_pair.unsqueeze(-1) * (eps * eps - 1.0)).mean(dim=0)
        sigma = (sigma * torch.exp((lr_sigma * g_sig).clamp(-0.15, 0.15))).clamp(0.025, 0.65)

        if gen == 1 or gen % 40 == 0 or gen == n_gens:
            dna_eval.load_flat_numpy(mu.detach().cpu().numpy())
            val_score, vi = quick_validate_v6(dna_eval, mode, concept_corpus, wiki_corpus, device, val_seed=7600 + seed)
            if val_score > best_val_score:
                best_val_score = val_score
                best_flat = mu.detach().cpu().numpy().copy()
            history.append({"gen": gen, "val_score": val_score, "sigma_mean": float(sigma.mean().item()), **st_g, **vi})
            print(
                f"[v6-PGPE {scale:5s} {mode:4s} {init_mode:4s} s={seed}] gen {gen:3d}/{n_gens} fit={st_g['fit_mean']:+.2f}/{st_g['fit_max']:+.2f} sig={sigma.mean().item():.3f} | "
                f"C64={vi['val_c64']:.3f} A8={vi['val_a_bit']*100:4.1f}%(m={vi['val_a_mse']:.2f}) "
                f"HL(A={vi['val_hl_a']:.3f},D={vi['val_hl_d']:.3f}) W2={vi['val_wiki2']:.3f} "
                f"Hier(L3={vi['val_hier_l3']*100:4.1f}%,L4={vi['val_hier_l4']*100:4.1f}%,NoTD={vi['val_hier_notd']*100:4.1f}%) "
                f"Think(det={vi['val_t_det']:.2f},amb={vi['val_t_amb']:.2f},sh={vi['val_amb_sharp']*100:4.1f}%,cov={vi['val_amb_cov']*100:4.1f}%,sil={vi['val_pre_sil']:.3f}) "
                f"skip={vi['val_skip']*100:4.1f}% ({time.time()-t0:.1f}s)",
                flush=True,
            )

    dna_eval.load_flat_numpy(best_flat)
    base_tag = f"v6_{scale}_dna_{mode}_seed{seed}" if scale != "base" else f"v6_dna_{mode}_seed{seed}"
    tag = f"{tag_prefix}{base_tag}"
    bin_path = CKPT_DIR / f"{tag}.bin"
    n_bytes = dna_eval.save_bin(bin_path)
    return {
        "seed": seed,
        "scale": scale,
        "mode": mode,
        "init_mode": init_mode,
        "pop_size": pop_size,
        "n_gens": n_gens,
        "bin_path": str(bin_path),
        "dna_bytes": n_bytes,
        "best_val_score": best_val_score,
        "elapsed_sec": time.time() - t0,
        "history": history,
    }


@torch.no_grad()
def bench_speed_v6(concept_corpus: WikiConceptCorpusV4, wiki_corpus: WikiCorpus, device: torch.device) -> Dict:
    print(f"=== Stage 2 Mandatory RTX 5080 Batched PGPE Speed Benchmark ({device}) ===")
    results = {}
    for pop_size in (128, 256):
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        dna0 = DigitalDNAv6(seed=101, scale="base").to(device)
        dim_g = dna0.num_floats()
        brains_64 = {3: ContinuousBrainV6([64, 64, 64], 16, device)}
        brains_32 = {3: ContinuousBrainV6([32, 64, 64], 16, device), 4: ContinuousBrainV6([32, 64, 64, 64], 16, device)}
        brains_8 = {3: ContinuousBrainV6([8, 64, 64], 16, device)}
        rng = np.random.default_rng(202606)

        def one_gen(g: int) -> None:
            th = torch.randn(pop_size, dim_g, device=device) * 0.25
            pd = PopDNAV6.from_flat(th, scale="base")
            eval_pop_fitness(pd, brains_64, brains_32, brains_8, concept_corpus, wiki_corpus, "full", g, 101, rng, device)

        one_gen(0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for g in range(1, 6):
            one_gen(g)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        sec_per_gen = dt / 5.0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        est_400_min = (400.0 * sec_per_gen + 30.0) / 60.0
        results[f"pop={pop_size}"] = {
            "pop_size": pop_size,
            "sec_per_gen": round(sec_per_gen, 3),
            "5gen_total_sec": round(dt, 3),
            "est_400gen_seed_min": round(est_400_min, 1),
            "peak_vram_mb": round(peak_mb, 1),
        }
        print(
            f"  [BENCH pop={pop_size:3d}] {sec_per_gen:.3f} sec/gen (5 gens in {dt:.2f}s) | "
            f"Est 400-gen seed ~ {est_400_min:.1f} min | Peak VRAM = {peak_mb:.1f} MB"
        )
    out = {"device": str(device), "benchmarks": results}
    (RES_DIR / "v6_speed_benchmark.json").write_text(json.dumps(out, indent=2))
    return out


@torch.no_grad()
def tune_delta_lr_v6(concept_corpus: WikiConceptCorpusV4, device: torch.device) -> Dict:
    dna_ref = DigitalDNAv6(seed=101, scale="base").to(device)
    p = CKPT_DIR / "v6_dna_full_seed101.bin"
    if p.exists():
        dna_ref.load_bin(p)

    best_lr, best_sc = 0.12, -1e9
    sweep = {}
    b_c = ContinuousBrainV6(dims=[64, 128, 128], block_size=16, device=device)

    for cand_lr in [0.005, 0.01, 0.02, 0.035, 0.05, 0.08, 0.12, 0.20, 0.35]:
        rng = np.random.default_rng(8896)
        rg = torch.Generator(device="cpu").manual_seed(8896)
        seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("validation", batch_size=6, seq_len=48, rng=rng)).to(device)
        st = b_c.init_state(6, seed=88)
        preds = []
        for t in range(seq_c.shape[1] - 1):
            st, _, xh, _, _ = b_c.step(dna_ref, st, seq_c[:, t], learn=True, mode="delta", delta_lr=cand_lr, rng=rg)
            preds.append(xh)
        c_cos = float(cos_sim(torch.stack(preds, dim=1)[:, 12:], seq_c[:, 13:]).mean().item())

        ep_hl = make_high_load_continual_episode(batch_size=4, dim=64, n_domains=4, pairs_per_domain=12, reps=3, conflict_frac=0.65, rng=rng)
        st_hl = b_c.init_state(4, seed=89)
        for s_np, lm in zip(ep_hl["streams"], ep_hl["learn_masks"]):
            s_t = torch.from_numpy(s_np).to(device)
            for t, dl in enumerate(lm):
                st_hl, _, _, _, _ = b_c.step(dna_ref, st_hl, s_t[:, t], learn=dl, mode="delta", delta_lr=cand_lr, rng=rg)
        c_ad = torch.cat([torch.from_numpy(ep_hl["cues"][0]).to(device), torch.from_numpy(ep_hl["cues"][-1]).to(device)], dim=1)
        v_ad = torch.cat([torch.from_numpy(ep_hl["vals"][0]).to(device), torch.from_numpy(ep_hl["vals"][-1]).to(device)], dim=1)
        _, _, xh_ad, _, _ = b_c.step(dna_ref, st_hl.wipe_activations(q_mult=24), c_ad.reshape(96, 64), learn=False, mode="delta", rng=rg)
        xo_ad = xh_ad.view(4, 24, 64)
        hl_a = float(cos_sim(xo_ad[:, :12], v_ad[:, :12]).mean().item())
        hl_d = float(cos_sim(xo_ad[:, 12:], v_ad[:, 12:]).mean().item())

        d2_val = torch.from_numpy(concept_corpus.sample_multidoc_batch("validation", batch_size=4, n_docs=2, doc_len=16, rng=rng)).to(device)
        st_w2 = b_c.init_state(4, seed=90)
        for d_idx in range(2):
            for _ in range(2):
                for t in range(16):
                    st_w2, _, _, _, _ = b_c.step(dna_ref, st_w2, d2_val[:, d_idx, t], learn=True, mode="delta", delta_lr=cand_lr, rng=rg)
        sq_w = st_w2.wipe_activations(q_mult=2)
        df_w = d2_val.reshape(8, 16, 64)
        ps_w = []
        for t in range(15):
            sq_w, _, xh, _, _ = b_c.step(dna_ref, sq_w, df_w[:, t], learn=False, mode="delta", rng=rg)
            ps_w.append(xh)
        w2_mean = float(cos_sim(torch.stack(ps_w, dim=1).view(4, 2, 15, 64), d2_val[:, :, 1:]).mean().item())

        sc = 1.5 * c_cos + 1.6 * 0.5 * (hl_a + hl_d) + 2.4 * min(hl_a, hl_d) + 1.6 * w2_mean
        sweep[str(cand_lr)] = {"concept_cos": c_cos, "hl_a": hl_a, "hl_d": hl_d, "wiki2_cos": w2_mean, "score": sc}
        if sc > best_sc:
            best_sc, best_lr = sc, cand_lr
    print(f"[INFO] Tuned v6 Hand-Coded Delta lr={best_lr} (val score={best_sc:.3f})")
    return {"best_delta_lr": best_lr, "sweep": sweep}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=400)
    ap.add_argument("--pop", type=int, default=128)
    ap.add_argument("--lr-mu", type=float, default=0.16)
    ap.add_argument("--lr-sigma", type=float, default=0.12)
    ap.add_argument("--sigma-init", type=float, default=0.28)
    ap.add_argument("--init", type=str, default="zero", choices=["zero", "fanin", "warm_v5"])
    ap.add_argument("--scale", type=str, default="base", choices=["small", "base", "large"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--modes", type=str, nargs="+", default=["full", "no_m"])
    ap.add_argument("--device", type=str, default="cuda", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--tag-prefix", type=str, default="")
    ap.add_argument("--skip-delta-tune", action="store_true")
    ap.add_argument("--bench-speed", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    concept_corpus = WikiConceptCorpusV4()
    wiki_corpus = WikiCorpus()

    if args.bench_speed:
        bench_speed_v6(concept_corpus, wiki_corpus, device)
        return

    for mode in args.modes:
        for sd in args.seeds:
            info = train_one_seed_pgpe_v6(
                seed=sd,
                scale=args.scale,
                mode=mode,
                n_gens=args.gens,
                pop_size=args.pop,
                lr_mu=args.lr_mu,
                lr_sigma=args.lr_sigma,
                sigma_init=args.sigma_init,
                init_mode=args.init,
                concept_corpus=concept_corpus,
                wiki_corpus=wiki_corpus,
                device=device,
                tag_prefix=args.tag_prefix,
            )
            tag = f"{args.tag_prefix}v6_{args.scale}_train_{mode}_seed{sd}" if args.scale != "base" else f"{args.tag_prefix}v6_train_{mode}_seed{sd}"
            (RES_DIR / f"{tag}.json").write_text(json.dumps(info, indent=2))

    if not args.skip_delta_tune and args.scale == "base" and not args.tag_prefix:
        di = tune_delta_lr_v6(concept_corpus, device)
        (RES_DIR / "v6_delta_tuning.json").write_text(json.dumps(di, indent=2))

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[PASS] v6-PGPE ({args.scale}) complete ({device}). Peak GPU VRAM: {peak_mb:.1f} MB")


if __name__ == "__main__":
    main()
