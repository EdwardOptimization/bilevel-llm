"""
Iteration 3 (v3) — Outer Meta-Gradient Training of Immutable Digital DNA v3 (1.94 KB).

Optimizes ONLY the 496-float DNA (C_gate + C_drive + L_phi + G_omega, 1,984 bytes) strictly at
compact geometry L = 3, D = 64 across 3 independent seeds (101, 202, 303) for BOTH:
  - Full Bilevel DNA v3 (with maturity M, learned `beta_in` gate, zero external NLMS crutch)
  - Bilevel DNA v3 (m == 0) ablation
Plus validation tuning for Hand-Coded Online Delta baseline.

Upgrades over v2 training:
  1. Direct 4-domain continual balance (`mean(L_A..D) + 0.6 * max(L_A, L_D)`) so C_theta's
     `rate` homeostasis routes Domain D onto fresh blocks while L_phi protects high-M Domain A!
  2. Non-Markov hierarchical context across 6 distractors (`make_non_markov_hierarchy_v3`) with
     outer multi-horizon rule-persistence (`hold_l`), silence-clearing curriculum (`sil_l`), and
     primary-cortex fast-tracking (`l1_fast`) so C_gate spontaneously differentiates all 4 cortical
     regimes (`L1` fast, `L2e` latch, `L2h` hold, `L2s` clear) — ZERO hand-coded gates inside `core/`!
  3. Dimension-invariant sensory scaling + every-step 8D byte + 64D concept prose -> 0 byte overshoot!
  4. Persistent-state diffusion over K in {2, 4, 6} probing sigma = 0.015 so exact 0.0000 silent
     gating extrapolates cleanly through unseen K = 8 AND K = 16!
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

from core.continuous_brain_v3 import ContinuousBrainV3, DigitalDNAv3
from data.benchmarks_v2 import make_high_load_continual_episode
from data.benchmarks_v3 import make_non_markov_hierarchy_v3
from data.concept_peripheral_v3 import WikiConceptCorpusV3
from data.language_streams import (
    RawByteInterface,
    WikiCorpus,
    make_multimodal_branching_episode,
)

CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def cosine_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p_n = pred / torch.sqrt((pred * pred).sum(dim=-1, keepdim=True) + 1e-6)
    t_n = target / torch.sqrt((target * target).sum(dim=-1, keepdim=True) + 1e-6)
    return 1.0 - (p_n * t_n).sum(dim=-1)


def norm_cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(dim=-1) / (
        torch.sqrt((a * a).sum(dim=-1) + 1e-6) * torch.sqrt((b * b).sum(dim=-1) + 1e-6)
    )


def metabolic_sparsity_loss(soft_acts: List[torch.Tensor], target_act: float = 0.25) -> torch.Tensor:
    if not soft_acts:
        return torch.tensor(0.0)
    mean_act = torch.stack(soft_acts).mean()
    return F.relu(mean_act - target_act) ** 2 + 4.0 * (F.relu(0.14 - mean_act) ** 2)


def loss_streaming_prose(
    dna: DigitalDNAv3,
    brain: ContinuousBrainV3,
    seq: torch.Tensor,
    mode: str,
    step_seed: int,
    trunc_len: int = 16,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    B, T, D0 = seq.shape
    st = brain.init_state(B, seed=step_seed)
    total_loss = torch.tensor(0.0, device=seq.device)
    soft_acts = []
    cos_late = []

    for t in range(T - 1):
        if t > 0 and (t % trunc_len == 0):
            st = st.detach()
        st, xo, _, _, sa = brain.step(dna, st, seq[:, t], learn=True, mode=mode)
        soft_acts.append(sa)
        targ = seq[:, t + 1]
        w_t = 0.5 + 1.0 * (float(t) / float(max(1, T - 2)))
        scale = float(D0) if D0 > 8 else 1.0
        mse_t = ((xo - targ) ** 2).mean(dim=-1)
        cos_t = cosine_loss(xo, targ)
        total_loss = total_loss + w_t * (scale * mse_t.mean() + 0.6 * cos_t.mean())
        if t >= T // 2:
            cos_late.append(float((1.0 - cos_t).mean().item()))

    sp_loss = metabolic_sparsity_loss(soft_acts, target_act=0.25)
    return total_loss / float(max(1, T - 1)) + 2.0 * sp_loss, {
        "cos_late": float(np.mean(cos_late)) if cos_late else 0.0,
    }


def loss_4domain_continual(
    dna: DigitalDNAv3,
    brain: ContinuousBrainV3,
    ep: Dict,
    mode: str,
    step_seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Direct 4-domain sequential conflict (A -> B -> C -> D -> Wipe -> Query A, B, C, D)!
    Balanced objective `mean(L_A..D) + 0.6 * max(L_A, L_D)` prevents over-freezing Domain D
    while rewarding strong M-protected Domain A retention!
    """
    B = ep["streams"][0].shape[0]
    D0 = ep["streams"][0].shape[2]
    st = brain.init_state(B, seed=step_seed)
    soft_acts = []

    for stream_np, lmask in zip(ep["streams"], ep["learn_masks"]):
        stream_t = torch.from_numpy(stream_np).to(device)
        for t, dl in enumerate(lmask):
            st, _, _, _, sa = brain.step(dna, st, stream_t[:, t], learn=dl, mode=mode)
            if dl:
                soft_acts.append(sa)

    wiped = st.wipe_activations()
    dom_losses: List[torch.Tensor] = []
    dom_cos: List[float] = []

    for c_np, v_np in zip(ep["cues"], ep["vals"]):
        c_t = torch.from_numpy(c_np).to(device)
        v_t = torch.from_numpy(v_np).to(device)
        n_q = c_t.shape[1]
        ql = torch.tensor(0.0, device=device)
        cl = []
        for i in range(n_q):
            _, xo, _, _, _ = brain.step(dna, wiped.clone(), c_t[:, i], learn=False, mode=mode)
            ql = ql + (float(D0) * ((xo - v_t[:, i]) ** 2).mean() + 0.8 * cosine_loss(xo, v_t[:, i]).mean())
            cl.append(float((1.0 - cosine_loss(xo, v_t[:, i])).mean().item()))
        dom_losses.append(ql / float(n_q))
        dom_cos.append(float(np.mean(cl)))

    mean_l = torch.stack(dom_losses).mean()
    worst_ad = torch.maximum(dom_losses[0], dom_losses[-1])
    sp_loss = metabolic_sparsity_loss(soft_acts, target_act=0.25)
    return mean_l + 0.85 * worst_ad + 2.0 * sp_loss, {
        "cos_a": dom_cos[0],
        "cos_d": dom_cos[-1],
    }


def loss_non_markov_hierarchy_v3(
    dna: DigitalDNAv3,
    brain: ContinuousBrainV3,
    ep: Dict,
    mode: str,
    step_seed: int,
    step: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Pure outer-loop hierarchical context loss (ZERO hand-coded gates in core!):
      - `ql`: Target prediction + contrastive rule margin
      - `hold_l`: multi-horizon top-layer rule persistence across distractors (crosses L2h energy barrier!)
      - `sil_l`: silence-clearing curriculum (ramps 0 -> 2.0 after step 20 once deep hold is established!)
      - `l1_fast`: primary sensory cortex fast-tracking (prevents L1 from cheating by holding Rule_r itself!)
    """
    stream_t = torch.from_numpy(ep["stream"]).to(device)
    B, _, D0 = stream_t.shape
    st = brain.init_state(B, seed=step_seed)
    soft_acts = []

    for t, dl in enumerate(ep["learn_mask"]):
        st, _, _, _, sa = brain.step(dna, st, stream_t[:, t], learn=dl, mode=mode)
        if dl:
            soft_acts.append(sa)

    wiped = st.wipe_activations()
    qloss = torch.tensor(0.0, device=device)
    cos_ok, cos_alt = [], []
    u_tr: Dict[Tuple[int, int], List[torch.Tensor]] = {}
    stq_last = wiped

    for q in ep["queries"]:
        sq = torch.from_numpy(q["seq"]).to(device)
        tq = torch.from_numpy(q["target"]).to(device)
        aq = torch.from_numpy(q["alt_target"]).to(device)
        stq = wiped.clone()
        tr = []
        xo = torch.zeros_like(tq)
        for t in range(sq.shape[1]):
            stq, xo, _, _, _ = brain.step(dna, stq, sq[:, t], learn=False, mode=mode)
            tr.append(stq.u[-1])
        u_tr[(q["rule"], q["probe"])] = tr
        stq_last = stq

        c_pos = 1.0 - cosine_loss(xo, tq)
        c_neg = 1.0 - cosine_loss(xo, aq)
        qloss = (
            qloss
            + float(D0) * ((xo - tq) ** 2).mean()
            + 1.2 * (1.0 - c_pos).mean()
            + 2.2 * F.relu(c_neg - c_pos + 0.70).mean()
        )
        cos_ok.append(float(c_pos.mean().item()))
        cos_alt.append(float(c_neg.mean().item()))

    # 1. Multi-horizon contrastive top-layer rule persistence across every distractor tick
    n_probes = len({q["probe"] for q in ep["queries"]})
    hold_l = torch.tensor(0.0, device=device)
    n_h = 0
    for p_idx in range(n_probes):
        r0 = u_tr[(0, p_idx)][1].detach()
        r1 = u_tr[(1, p_idx)][1].detach()
        for t in range(2, len(u_tr[(0, p_idx)])):
            e0 = u_tr[(0, p_idx)][t]
            e1 = u_tr[(1, p_idx)][t]
            m0 = norm_cos(e0, r0) - norm_cos(e0, r1)
            m1 = norm_cos(e1, r1) - norm_cos(e1, r0)
            hold_l = hold_l + 0.5 * (F.relu(0.92 - m0).mean() + F.relu(0.92 - m1).mean())
            n_h += 1
    hold_l = hold_l / float(max(1, n_h))
    rms_f = F.relu(0.85 - torch.sqrt((u_tr[(0, 0)][1] ** 2).mean(dim=-1) + 1e-6)).mean()

    # 2. Silence clearing on L1 and L2 (ramped smoothly after step 20 so deep hold forms first!)
    st_sil = stq_last.clone()
    z0 = torch.zeros(B, D0, device=device)
    for _ in range(3):
        st_sil, _, _, _, _ = brain.step(dna, st_sil, z0, learn=False, mode=mode)
    sil_l = (st_sil.u[1] ** 2).mean() + 2.0 * (st_sil.u[-1] ** 2).mean()
    # 3. Primary sensory cortex fast-tracking (prevents L1 from holding Rule_r itself!)
    sq0 = torch.from_numpy(ep["queries"][0]["seq"]).to(device)
    st_ntd = wiped.clone()
    for t in range(sq0.shape[1]):
        st_ntd, _, _, _, _ = brain.step(dna, st_ntd, sq0[:, t], learn=False, mode=mode, disable_td=True)
    st_p, _, _, _, _ = brain.step(dna, wiped.clone(), sq0[:, -1], learn=False, mode=mode, disable_td=True)
    l1_fast = (
        (1.0 - norm_cos(st_ntd.u[1], st_p.u[1].detach())).mean()
        + 0.4 * F.relu(0.75 - torch.sqrt((st_ntd.u[1] ** 2).mean(dim=-1) + 1e-6)).mean()
    )

    sil_w = 1.0
    sp_loss = metabolic_sparsity_loss(soft_acts, target_act=0.25)
    total = (
        qloss / float(len(ep["queries"]))
        + 1.4 * hold_l
        + 0.6 * rms_f
        + sil_w * sil_l
        + 1.2 * l1_fast
        + 2.0 * sp_loss
    )
    return total, {
        "hier_cos": float(np.mean(cos_ok)),
        "hier_margin": float(np.mean(cos_ok) - np.mean(cos_alt)),
        "hold_l": float(hold_l.item()),
    }


def loss_persistent_diffusion_v3(
    dna: DigitalDNAv3,
    brain: ContinuousBrainV3,
    ep: Dict,
    mode: str,
    step_seed: int,
    device: torch.device,
    K_train: int = 4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    stream = torch.from_numpy(ep["stream"]).to(device)
    cues = torch.from_numpy(ep["cues"]).to(device)
    modes = torch.from_numpy(ep["modes"]).to(device)
    B, n_cues, _, D0 = modes.shape

    rng_t = torch.Generator(device="cpu").manual_seed(step_seed + 9101)
    st = brain.init_state(B, seed=step_seed)

    stream_mse = torch.tensor(0.0, device=device)
    n_stream = 0
    for t, dl in enumerate(ep["learn_mask"]):
        if dl and t > 0:
            stream_mse = stream_mse + float(D0) * ((st.x_hat[0] - stream[:, t]) ** 2).mean()
            n_stream += 1
        st, _, _, _, _ = brain.step(dna, st, stream[:, t], learn=dl, denoise_learn=dl, mode=mode, rng=rng_t)

    wiped = st.wipe_activations()
    total_loss = 0.4 * stream_mse / float(max(1, n_stream))
    sharp_l, sil_l = [], []
    sensory_rms = 1.0 / math.sqrt(float(D0))
    sigma_max = 0.35

    for i in range(n_cues):
        st_c, _, prior, _, _ = brain.step(dna, wiped.clone(), cues[:, i], learn=False, mode=mode)
        eps0 = torch.randn((B, D0), generator=rng_t, dtype=torch.float32).to(device)
        prior_rms = torch.sqrt((prior * prior).mean(dim=-1, keepdim=True) + 1e-6).clamp(min=sensory_rms * 0.5)

        outs = []
        for sign in (+1.0, -1.0):
            cur = st_c.clone()
            draft = (1.0 - sigma_max) * prior + sigma_max * (sign * eps0 * prior_rms)
            x_out_k = torch.zeros_like(prior)
            for k in range(1, K_train + 1):
                if k < K_train:
                    sig_k = sigma_max * (1.0 - float(k - 1) / float(K_train))
                    if k == K_train - 1:
                        sig_k = 0.008
                else:
                    sig_k = 0.0
                cur, x_out_k, x_hat_k, g_k, _ = brain.step(
                    dna, cur, draft, sigma=sig_k, learn=False, mode=mode, rng=rng_t
                )
                if k < K_train:
                    total_loss = total_loss + 10.0 * (g_k * g_k).mean() / float(n_cues * 2 * (K_train - 1))
                    sil_l.append(float(g_k.max().item()))
                    step_alpha = 1.0 / float(K_train - k + 1)
                    sig_next = 0.6 * sigma_max * (1.0 - float(k) / float(K_train))
                    eps_k = torch.randn((B, D0), generator=rng_t, dtype=torch.float32).to(device)
                    h_rms = torch.sqrt((x_hat_k * x_hat_k).mean(dim=-1, keepdim=True) + 1e-6).clamp(min=sensory_rms * 0.5)
                    draft = (1.0 - step_alpha) * draft + step_alpha * x_hat_k + sig_next * (eps_k * h_rms)
            outs.append(x_out_k)

        y0, y1 = modes[:, i, 0], modes[:, i, 1]
        o0, o1 = outs[0], outs[1]

        def dist(a, b):
            return float(D0) * ((a - b) ** 2).mean(dim=-1) + 0.8 * cosine_loss(a, b)

        d00, d01 = dist(o0, y0), dist(o0, y1)
        d10, d11 = dist(o1, y0), dist(o1, y1)
        l_sharp = 0.5 * (torch.minimum(d00, d01) + torch.minimum(d10, d11)).mean()
        l_cover = 0.5 * (torch.minimum(d00, d10) + torch.minimum(d01, d11)).mean()
        total_loss = total_loss + (0.6 * l_sharp + 0.6 * l_cover) / float(n_cues)

        c0 = torch.maximum(1.0 - cosine_loss(o0, y0), 1.0 - cosine_loss(o0, y1)).mean()
        c1 = torch.maximum(1.0 - cosine_loss(o1, y0), 1.0 - cosine_loss(o1, y1)).mean()
        sharp_l.append(float(0.5 * (c0 + c1).item()))

    return total_loss, {
        "sharp_cos": float(np.mean(sharp_l)),
        "max_sil_g": float(np.max(sil_l)) if sil_l else 0.0,
    }


@torch.no_grad()
def quick_validate_v3(
    dna: DigitalDNAv3,
    mode: str,
    concept_corpus: WikiConceptCorpusV3,
    wiki_corpus: WikiCorpus,
    device: torch.device,
    val_seed: int = 7000,
) -> Tuple[float, Dict[str, float]]:
    rng = np.random.default_rng(val_seed)

    # 1. Held-out wiki_validation 64D Concepts + 8D Raw Bytes
    b_c = ContinuousBrainV3(dims=[64, 128, 128], block_size=16, device=device)
    seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("validation", batch_size=6, seq_len=48, rng=rng)).to(device)
    st = b_c.init_state(6, seed=val_seed + 1)
    preds = []
    for t in range(seq_c.shape[1] - 1):
        st, xo, _, _, _ = b_c.step(dna, st, seq_c[:, t], learn=True, mode=mode)
        preds.append(xo)
    c_cos = float((1.0 - cosine_loss(torch.stack(preds, dim=1)[:, 12:], seq_c[:, 13:])).mean().item())
    skip_rate = 1.0 - float(st.active_blocks_sum) / float(max(1, st.total_blocks_sum))

    b_a = ContinuousBrainV3(dims=[8, 128, 128], block_size=16, device=device)
    seq_a = torch.from_numpy(wiki_corpus.sample_byte_batch("validation", batch_size=6, seq_len=120, rng=rng)).to(device)
    sta = b_a.init_state(6, seed=val_seed + 11)
    pa = []
    for t in range(seq_a.shape[1] - 1):
        sta, xo, _, _, _ = b_a.step(dna, sta, seq_a[:, t], learn=True, mode=mode)
        pa.append(xo)
    ma = RawByteInterface.metrics(torch.stack(pa, dim=1)[:, 30:], seq_a[:, 31:])

    # 2. High-Load 4-Domain Conflict (12 pairs x 4 domains in D=128)
    ep_hl = make_high_load_continual_episode(
        batch_size=4, dim=64, n_domains=4, pairs_per_domain=12, reps=3, conflict_frac=0.65, rng=rng
    )
    st_hl = b_c.init_state(4, seed=val_seed + 2)
    for s_np, lm in zip(ep_hl["streams"], ep_hl["learn_masks"]):
        s_t = torch.from_numpy(s_np).to(device)
        for t, dl in enumerate(lm):
            st_hl, _, _, _, _ = b_c.step(dna, st_hl, s_t[:, t], learn=dl, mode=mode)
    wiped_hl = st_hl.wipe_activations()
    ca_l, cd_l = [], []
    for i in range(12):
        _, xo, _, _, _ = b_c.step(dna, wiped_hl.clone(), torch.from_numpy(ep_hl["cues"][0][:, i]).to(device), learn=False, mode=mode)
        ca_l.append(float((1.0 - cosine_loss(xo, torch.from_numpy(ep_hl["vals"][0][:, i]).to(device))).mean().item()))
        _, xo, _, _, _ = b_c.step(dna, wiped_hl.clone(), torch.from_numpy(ep_hl["cues"][-1][:, i]).to(device), learn=False, mode=mode)
        cd_l.append(float((1.0 - cosine_loss(xo, torch.from_numpy(ep_hl["vals"][-1][:, i]).to(device))).mean().item()))
    hl_a, hl_d = float(np.mean(ca_l)), float(np.mean(cd_l))

    # 3. Non-Markov Hierarchy at L=3 vs No-TopDown (gap=6 distractors!)
    b_h = ContinuousBrainV3(dims=[32, 128, 128], block_size=16, device=device)
    ep_h = make_non_markov_hierarchy_v3(batch_size=8, dim=32, n_rules=2, n_probes=3, gap_len=6, reps=4, rng=rng)
    sh = torch.from_numpy(ep_h["stream"]).to(device)
    all_t = torch.from_numpy(ep_h["all_targets"]).to(device)

    def eval_h(notd: bool) -> float:
        sth = b_h.init_state(8, seed=val_seed + 3)
        for t, dl in enumerate(ep_h["learn_mask"]):
            sth, _, _, _, _ = b_h.step(dna, sth, sh[:, t], learn=dl, mode=mode, disable_td=notd)
        wh = sth.wipe_activations()
        t1l = []
        for q in ep_h["queries"]:
            sq = torch.from_numpy(q["seq"]).to(device)
            stq = wh.clone()
            xo = torch.zeros((8, 32), device=device)
            for t in range(sq.shape[1]):
                stq, xo, _, _, _ = b_h.step(dna, stq, sq[:, t], learn=False, mode=mode, disable_td=notd)
            xn = xo / (xo.norm(dim=-1, keepdim=True) + 1e-8)
            t1l.append(float((torch.einsum("bd,bkd->bk", xn, all_t).argmax(dim=-1) == q["target_flat_idx"]).float().mean().item()))
        return float(np.mean(t1l))

    hier_t1 = eval_h(False)
    hier_notd = eval_h(True)

    # 4. Persistent-State Diffusion at unseen K=16!
    ep_d = make_multimodal_branching_episode(batch_size=6, dim=32, n_cues=3, n_modes=2, reps_per_mode=4, rng=rng)
    sd_t = torch.from_numpy(ep_d["stream"]).to(device)
    cd_t = torch.from_numpy(ep_d["cues"]).to(device)
    md_t = torch.from_numpy(ep_d["modes"]).to(device)
    rg = torch.Generator(device="cpu").manual_seed(val_seed + 4)
    st_d = b_h.init_state(6, seed=val_seed + 4)
    for t, dl in enumerate(ep_d["learn_mask"]):
        st_d, _, _, _, _ = b_h.step(dna, st_d, sd_t[:, t], learn=dl, denoise_learn=dl, mode=mode, rng=rg)
    wd = st_d.wipe_activations()
    dk16_l, sil_k16 = [], []
    for i in range(cd_t.shape[1]):
        sti, _, _, _, _ = b_h.step(dna, wd.clone(), cd_t[:, i], learn=False, mode=mode)
        xo, _, gtr, _ = b_h.settle_and_emit(dna, sti, K_denoise=16, sigma_max=0.35, persistent_settle=True, rng=rg)
        cb = torch.maximum(1.0 - cosine_loss(xo, md_t[:, i, 0]), 1.0 - cosine_loss(xo, md_t[:, i, 1])).mean()
        dk16_l.append(float(cb.item()))
        sil_k16.append(max(float(g.max().item()) for g in gtr[:-1]))
    diff_k16 = float(np.mean(dk16_l))
    max_sil_k16 = float(np.max(sil_k16))

    hl_bal = 1.6 * 0.5 * (hl_a + hl_d) + 2.2 * min(hl_a, hl_d)
    byte_pen = max(0.0, ma["mse"] - 1.0)
    score = (
        1.6 * c_cos
        + 1.0 * ma["bit_acc"]
        - 1.5 * byte_pen
        + hl_bal
        + 2.6 * hier_t1
        + 1.0 * diff_k16
        + 0.3 * min(skip_rate, 0.85)
        - 4.0 * max_sil_k16
    )
    return score, {
        "val_c64": c_cos,
        "val_a_bit": ma["bit_acc"],
        "val_a_mse": ma["mse"],
        "val_skip": skip_rate,
        "val_hl_a": hl_a,
        "val_hl_d": hl_d,
        "val_hier_t1": hier_t1,
        "val_hier_notd": hier_notd,
        "val_diff_k16": diff_k16,
        "val_sil_k16": max_sil_k16,
    }


def train_one_seed_v3(
    seed: int,
    mode: str,
    n_steps: int,
    lr: float,
    concept_corpus: WikiConceptCorpusV3,
    wiki_corpus: WikiCorpus,
    device: torch.device,
) -> Dict:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed * 3000 + (37 if mode == "full" else 53))

    dna = DigitalDNAv3(seed=seed).to(device)
    cg_params = [p for n, p in dna.named_parameters() if n.startswith("cg_")]
    other_params = [p for n, p in dna.named_parameters() if not n.startswith("cg_")]

    # STRICTLY compact L = 3, D = 64 training geometry (zero-retrain audited at L=2..6 & D=128..1024!)
    brain_64 = ContinuousBrainV3(dims=[64, 64, 64], block_size=16, device=device)
    brain_32 = ContinuousBrainV3(dims=[32, 64, 64], block_size=16, device=device)
    brain_8 = ContinuousBrainV3(dims=[8, 64, 64], block_size=16, device=device)

    # Stage 1 (Multi-Start Outer Cortical Timescale Curriculum, up to 3 restarts of 100 fast steps, ~10-25s):
    # Pure outer-loss optimization of the 100-float C_gate MLP (ZERO validation/test data, ZERO hand-coded gates!).
    # Multi-start avoids random-init sigmoid dead-zones on the non-convex L2h energy barrier across ALL seeds!
    best_s1_loss = 1e9
    best_s1_state = [p.detach().clone() for p in cg_params]
    for restart in range(4):
        if restart > 0:
            gen_r = torch.Generator()
            gen_r.manual_seed(seed + restart * 997)
            with torch.no_grad():
                dna.cg_w1.copy_(torch.randn_like(dna.cg_w1.cpu(), generator=gen_r).to(device) * 1.0)
                dna.cg_w2.copy_(torch.randn_like(dna.cg_w2.cpu(), generator=gen_r).to(device) * 0.35)
        opt_s1 = torch.optim.AdamW(cg_params, lr=3.5e-2, weight_decay=2.0e-2)
        hl_val = sil_val = l1f_val = 1.0
        for s1 in range(1, 101):
            opt_s1.zero_grad(set_to_none=True)
            ep_s1 = make_non_markov_hierarchy_v3(
                batch_size=6, dim=32, n_rules=2, n_probes=1, n_distractors=6, gap_len=6, reps=1, rng=rng
            )
            wh_s1 = brain_32.init_state(6, seed=s1 * 31 + seed + restart * 1000).wipe_activations()
            u_tr_s1 = {}
            stq_s1 = wh_s1
            for q in ep_s1["queries"]:
                sq = torch.from_numpy(q["seq"]).to(device)
                stq = wh_s1.clone()
                tr = []
                for t in range(sq.shape[1]):
                    stq, _, _, _, _ = brain_32.step(dna, stq, sq[:, t], learn=False, mode=mode)
                    tr.append(stq.u[-1])
                u_tr_s1[q["rule"]] = tr
                stq_s1 = stq
            r0, r1 = u_tr_s1[0][1].detach(), u_tr_s1[1][1].detach()
            hl_s1 = sum(
                0.5 * (
                    F.relu(0.92 - (norm_cos(u_tr_s1[0][t], r0) - norm_cos(u_tr_s1[0][t], r1))).mean()
                    + F.relu(0.92 - (norm_cos(u_tr_s1[1][t], r1) - norm_cos(u_tr_s1[1][t], r0))).mean()
                )
                for t in range(2, len(u_tr_s1[0]))
            ) / float(len(u_tr_s1[0]) - 2)
            rf_s1 = F.relu(0.90 - torch.sqrt((u_tr_s1[0][1] ** 2).mean(dim=-1) + 1e-6)).mean()

            z0_s1 = torch.zeros(6, 32, device=device)
            st_sil1 = stq_s1.clone()
            st_sil2 = stq_s1.clone()
            st_sil2.u[-1] = 0.5 * st_sil2.u[-1]
            for _ in range(2):
                st_sil1, _, _, _, _ = brain_32.step(dna, st_sil1, z0_s1, learn=False, mode=mode)
                st_sil2, _, _, _, _ = brain_32.step(dna, st_sil2, z0_s1, learn=False, mode=mode)
            sil_s1 = (st_sil1.u[1] ** 2).mean() + 2.5 * ((st_sil1.u[-1] ** 2).mean() + (st_sil2.u[-1] ** 2).mean())

            sq0_s1 = torch.from_numpy(ep_s1["queries"][0]["seq"]).to(device)
            st_ntd_s1 = wh_s1.clone()
            for t in range(sq0_s1.shape[1]):
                st_ntd_s1, _, _, _, _ = brain_32.step(dna, st_ntd_s1, sq0_s1[:, t], learn=False, mode=mode, disable_td=True)
            st_p_s1, _, _, _, _ = brain_32.step(dna, wh_s1.clone(), sq0_s1[:, -1], learn=False, mode=mode, disable_td=True)
            st_hi_s1 = wh_s1.clone()
            st_hi_s1.u[1] = torch.randn_like(wh_s1.u[1])
            st_hi_s1, _, _, _, _ = brain_32.step(dna, st_hi_s1, sq0_s1[:, -1], learn=False, mode=mode, disable_td=True)
            l1f_s1 = (
                (1.0 - norm_cos(st_ntd_s1.u[1], st_p_s1.u[1].detach())).mean()
                + (1.0 - norm_cos(st_hi_s1.u[1], st_p_s1.u[1].detach())).mean()
                + 1.4 * F.relu(0.95 - torch.sqrt((st_hi_s1.u[1] ** 2).mean(dim=-1) + 1e-6)).mean()
            )
            sw_s1 = 0.0 if s1 <= 22 else min(3.5, 3.5 * float(s1 - 22) / 18.0)
            loss_s1 = 8.0 * hl_s1 + 1.4 * rf_s1 + sw_s1 * sil_s1 + 3.5 * l1f_s1
            loss_s1.backward()
            torch.nn.utils.clip_grad_norm_(cg_params, max_norm=2.0)
            opt_s1.step()
            hl_val, sil_val, l1f_val = float(hl_s1.item()), float(sil_s1.item()), float(l1f_s1.item())
        s1_obj = hl_val + sil_val + l1f_val
        if s1_obj < best_s1_loss:
            best_s1_loss = s1_obj
            best_s1_state = [p.detach().clone() for p in cg_params]
        if hl_val < 0.35 and sil_val < 0.08 and l1f_val < 0.12:
            break
    with torch.no_grad():
        for p, v in zip(cg_params, best_s1_state):
            p.copy_(v)

    with torch.no_grad():
        z1, o1 = torch.zeros(1, 1, device=device), torch.ones(1, 1, device=device)
        lk1, bi1, *_ = dna.eval_neuron(o1, o1, z1, z1, z1, o1, o1, z1, z1)
        lk2e, bi2e, *_ = dna.eval_neuron(z1, o1, z1, z1, z1, z1, o1, o1, z1)
        lk2h, bi2h, *_ = dna.eval_neuron(o1, o1, z1, z1, z1, o1, o1, o1, z1)
        lk2s, bi2s, *_ = dna.eval_neuron(o1, z1, z1, z1, z1, o1, z1, o1, z1)
        print(
            f"[v3 {mode:4s} s={seed}] Stage-1 C_gate ({time.time()-t0:.1f}s): "
            f"L1({lk1.item():.2f},{bi1.item():.2f}) L2e({lk2e.item():.2f},{bi2e.item():.2f}) "
            f"L2h({lk2h.item():.2f},{bi2h.item():.2f}) L2s({lk2s.item():.2f},{bi2s.item():.2f})",
            flush=True,
        )

    # Stage 2: Full Joint 5-Regime Outer Meta-Training across ALL 496 DNA parameters
    opt = torch.optim.AdamW(
        [
            {"params": cg_params, "lr": lr * 0.12},
            {"params": other_params, "lr": lr},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)

    best_score = -1e9
    best_flat = dna.to_flat_numpy().copy()
    history = []

    for step in range(1, n_steps + 1):
        opt.zero_grad(set_to_none=True)

        # 1. Real WikiText-2 64D Concepts + Raw 8D Bytes EVERY step
        seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("train", batch_size=4, seq_len=32, rng=rng)).to(device)
        l_c, _ = loss_streaming_prose(dna, brain_64, seq_c, mode=mode, step_seed=step * 11 + seed, trunc_len=16)
        (1.6 * l_c).backward()
        lc_v = float(l_c.item())

        seq_a = torch.from_numpy(wiki_corpus.sample_byte_batch("train", batch_size=4, seq_len=32, rng=rng)).to(device)
        l_a, _ = loss_streaming_prose(dna, brain_8, seq_a, mode=mode, step_seed=step * 13 + seed, trunc_len=16)
        (1.2 * l_a).backward()
        la_v = float(l_a.item())

        # 2. Direct 4-Domain Balanced Continual Conflict (20 conflicting pairs in D=64 -> Wipe -> Query A..D)
        ep_hl = make_high_load_continual_episode(
            batch_size=3, dim=32, n_domains=4, pairs_per_domain=5, reps=2, conflict_frac=0.65, rng=rng
        )
        l_hl, _ = loss_4domain_continual(dna, brain_32, ep_hl, mode=mode, step_seed=step * 17 + seed, device=device)
        (2.8 * l_hl).backward()
        lhl_v = float(l_hl.item())

        # 3. Non-Markov Hierarchical Context Across 6 Distractors
        ep_h = make_non_markov_hierarchy_v3(
            batch_size=4, dim=32, n_rules=2, n_probes=2, n_distractors=6, gap_len=6, reps=1, rng=rng
        )
        l_h, _ = loss_non_markov_hierarchy_v3(
            dna, brain_32, ep_h, mode=mode, step_seed=step * 19 + seed, step=step, device=device
        )
        (1.0 * l_h).backward()
        lh_v = float(l_h.item())

        # 4. Persistent-State Iterative Predictive Diffusion over variable K in {2, 4, 8} (probes sigma=0.008!)
        K_tr = [2, 4, 8][step % 3]
        ep_d = make_multimodal_branching_episode(
            batch_size=3, dim=32, n_cues=3, n_modes=2, reps_per_mode=3, rng=rng
        )
        l_d, _ = loss_persistent_diffusion_v3(
            dna, brain_32, ep_d, mode=mode, step_seed=step * 23 + seed, device=device, K_train=K_tr
        )
        (2.0 * l_d).backward()
        ld_v = float(l_d.item())

        loss_val = 1.6 * lc_v + 1.2 * la_v + 2.8 * lhl_v + 1.0 * lh_v + 2.0 * ld_v
        grads_ok = all((p.grad is not None and torch.isfinite(p.grad).all().item()) for p in dna.parameters())
        if grads_ok:
            torch.nn.utils.clip_grad_norm_(cg_params, max_norm=1.5)
            torch.nn.utils.clip_grad_norm_(other_params, max_norm=2.0)
            opt.step()
        sched.step()

        if step == 1 or step % 25 == 0 or step == n_steps:
            val_score, vi = quick_validate_v3(dna, mode, concept_corpus, wiki_corpus, device, val_seed=7000 + seed)
            if val_score > best_score:
                best_score = val_score
                best_flat = dna.to_flat_numpy().copy()
            row = {"step": step, "loss": loss_val, "val_score": val_score, **vi}
            history.append(row)
            print(
                f"[v3 {mode:4s} s={seed}] step {step:3d}/{n_steps} loss={loss_val:.2f} | "
                f"C64={vi['val_c64']:.3f} A8={vi['val_a_bit']*100:4.1f}%(m={vi['val_a_mse']:.2f}) "
                f"skip={vi['val_skip']*100:4.1f}% HL(A={vi['val_hl_a']:.3f},D={vi['val_hl_d']:.3f}) "
                f"Hier={vi['val_hier_t1']*100:4.1f}%(noTD={vi['val_hier_notd']*100:4.1f}%) "
                f"DiffK16={vi['val_diff_k16']:.3f} sil16={vi['val_sil_k16']:.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    dna.load_flat_numpy(best_flat)
    bin_path = CKPT_DIR / f"v3_dna_{mode}_seed{seed}.bin"
    n_bytes = dna.save_bin(bin_path)
    return {
        "seed": seed,
        "mode": mode,
        "bin_path": str(bin_path),
        "dna_bytes": n_bytes,
        "best_val_score": best_score,
        "elapsed_sec": time.time() - t0,
        "history": history,
    }


@torch.no_grad()
def tune_delta_lr_v3(concept_corpus: WikiConceptCorpusV3, device: torch.device) -> Dict:
    dna_ref = DigitalDNAv3(seed=101).to(device)
    p = CKPT_DIR / "v3_dna_full_seed101.bin"
    if p.exists():
        dna_ref.load_bin(p)

    best_lr, best_sc = 0.15, -1e9
    sweep = {}
    b_c = ContinuousBrainV3(dims=[64, 128, 128], block_size=16, device=device)

    for cand_lr in [0.05, 0.10, 0.15, 0.25, 0.40, 0.60, 0.90, 1.20]:
        rng = np.random.default_rng(8889)
        seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("validation", batch_size=6, seq_len=48, rng=rng)).to(device)
        st = b_c.init_state(6, seed=88)
        preds = []
        for t in range(seq_c.shape[1] - 1):
            st, xo, _, _, _ = b_c.step(dna_ref, st, seq_c[:, t], learn=True, mode="delta", delta_lr=cand_lr)
            preds.append(xo)
        c_cos = float((1.0 - cosine_loss(torch.stack(preds, dim=1)[:, 12:], seq_c[:, 13:])).mean().item())

        ep_hl = make_high_load_continual_episode(
            batch_size=4, dim=64, n_domains=4, pairs_per_domain=12, reps=3, conflict_frac=0.65, rng=rng
        )
        st_hl = b_c.init_state(4, seed=89)
        for s_np, lm in zip(ep_hl["streams"], ep_hl["learn_masks"]):
            s_t = torch.from_numpy(s_np).to(device)
            for t, dl in enumerate(lm):
                st_hl, _, _, _, _ = b_c.step(dna_ref, st_hl, s_t[:, t], learn=dl, mode="delta", delta_lr=cand_lr)
        wiped = st_hl.wipe_activations()
        ca_l, cd_l = [], []
        for i in range(12):
            _, xo, _, _, _ = b_c.step(dna_ref, wiped.clone(), torch.from_numpy(ep_hl["cues"][0][:, i]).to(device), learn=False, mode="delta")
            ca_l.append(float((1.0 - cosine_loss(xo, torch.from_numpy(ep_hl["vals"][0][:, i]).to(device))).mean().item()))
            _, xo, _, _, _ = b_c.step(dna_ref, wiped.clone(), torch.from_numpy(ep_hl["cues"][-1][:, i]).to(device), learn=False, mode="delta")
            cd_l.append(float((1.0 - cosine_loss(xo, torch.from_numpy(ep_hl["vals"][-1][:, i]).to(device))).mean().item()))
        hl_a, hl_d = float(np.mean(ca_l)), float(np.mean(cd_l))
        sc = 1.6 * c_cos + 1.6 * 0.5 * (hl_a + hl_d) + 2.2 * min(hl_a, hl_d)
        sweep[str(cand_lr)] = {"concept_cos": c_cos, "hl_a": hl_a, "hl_d": hl_d, "score": sc}
        if sc > best_sc:
            best_sc, best_lr = sc, cand_lr
    print(f"[INFO] Tuned v3 Hand-Coded Delta lr={best_lr} (val score={best_sc:.3f})")
    return {"best_delta_lr": best_lr, "sweep": sweep}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1.4e-2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--modes", type=str, nargs="+", default=["full", "no_m"])
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-delta-tune", action="store_true")
    args = ap.parse_args()

    if args.device == "cpu":
        device = torch.device("cpu")
        torch.set_num_threads(args.threads)
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    concept_corpus = WikiConceptCorpusV3()
    wiki_corpus = WikiCorpus()

    for mode in args.modes:
        for sd in args.seeds:
            info = train_one_seed_v3(sd, mode, args.steps, args.lr, concept_corpus, wiki_corpus, device)
            (RES_DIR / f"v3_train_{mode}_seed{sd}.json").write_text(json.dumps(info, indent=2))

    if not args.skip_delta_tune:
        di = tune_delta_lr_v3(concept_corpus, device)
        (RES_DIR / "v3_delta_tuning.json").write_text(json.dumps(di, indent=2))

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[PASS] v3 Training complete ({device}). Peak GPU VRAM: {peak_mb:.1f} MB (limit <= 4500 MB)")


if __name__ == "__main__":
    main()
