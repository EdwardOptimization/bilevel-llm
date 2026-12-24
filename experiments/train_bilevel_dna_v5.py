"""
Iteration 5 (v5) — Fully Vectorized, Pure External-Only Outer Meta-Training
under Strict Zero-Crutch Bitter-Lesson Constitution ("Scaling Local Optimizers Up").

STRICT FITNESS PURITY:
  - ZERO Stage-1a or Stage-1b proxy curricula!
  - ZERO internal-state peeking (`hold_l`, `sil_l`, `l1_fast`, `.u[`, `.h[` inside ANY loss function)!
  - Outer meta-gradients optimize STRICTLY external observable outcomes (`x0_out` / `x_hat[0]` & `g_out`)
    + unconditional physical metabolic ATP cost (`c_atp * soft_act_frac + c_tick * expected_emit_ticks`).
  - Vectorized single-launch batch queries via `BrainStateV5.expand_batch` -> ~6x faster than v4!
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

from core.continuous_brain_v5 import ContinuousBrainV5, DigitalDNAv5
from data.benchmarks_v2 import make_high_load_continual_episode
from data.benchmarks_v3 import make_non_markov_hierarchy_v3
from data.concept_peripheral_v4 import WikiConceptCorpusV4
from data.language_streams import RawByteInterface, WikiCorpus

CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def cosine_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pn = pred / (torch.sqrt((pred * pred).sum(dim=-1, keepdim=True) + 1e-6))
    tn = target / (torch.sqrt((target * target).sum(dim=-1, keepdim=True) + 1e-6))
    return 1.0 - (pn * tn).sum(dim=-1)


def physical_atp_loss(soft_acts: List[torch.Tensor], target_act: float = 0.22) -> torch.Tensor:
    """Unconditional physical metabolic ATP cost (encourages sparse neural firing)."""
    if not soft_acts:
        return torch.tensor(0.0)
    mean_act = torch.stack(soft_acts).mean()
    return F.relu(mean_act - target_act) ** 2 + 0.12 * mean_act


def make_mixed_det_amb_episode(
    batch_size: int,
    dim: int,
    n_det: int = 3,
    n_amb: int = 3,
    n_modes: int = 2,
    reps: int = 3,
    rng: np.random.Generator | None = None,
) -> Dict:
    """
    Mixed Deterministic (1-mode) + Ambiguous (n_modes-way) episode for emergent self-timed thinking.
    Each deterministic cue gets `reps * n_modes` presentations (equal total exposure as ambiguous cues!).
    """
    if rng is None:
        rng = np.random.default_rng(5050)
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

    T = len(events) * 4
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
            if kind == "det":
                stream[b, pos] = dc[idx]
                stream[b, pos + 1] = det_targs[b, idx]
            else:
                stream[b, pos] = ac[idx]
                stream[b, pos + 1] = amb_modes[b, idx, m]
            if b == 0:
                learn_mask[pos + 1] = True
            pos += 4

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
# Pure External-Only Vectorized Outer Losses (ZERO Internal State Peeking!)
# ============================================================================
def loss_streaming_prose_vec(
    dna: DigitalDNAv5,
    brain: ContinuousBrainV5,
    seq: torch.Tensor,
    mode: str,
    step_seed: int,
) -> torch.Tensor:
    B, T, D0 = seq.shape
    st = brain.init_state(B, seed=step_seed)
    rg = torch.Generator(device="cpu").manual_seed(step_seed + 101)
    preds, soft_acts = [], []
    for t in range(T - 1):
        st, xo, _, _, sa = brain.step(dna, st, seq[:, t], learn=True, mode=mode, rng=rg)
        preds.append(xo)
        soft_acts.append(sa)
    P = torch.stack(preds, dim=1)
    Y = seq[:, 1:]
    sl = slice(T // 4, None)
    mse = ((P[:, sl] - Y[:, sl]) ** 2).mean()
    if D0 > 8:
        mse = mse * float(D0)
    cos_l = cosine_loss(P[:, sl], Y[:, sl]).mean()
    return mse + 0.55 * cos_l + 0.8 * physical_atp_loss(soft_acts, target_act=0.22)


def loss_continual_vec(
    dna: DigitalDNAv5,
    brain: ContinuousBrainV5,
    ep: Dict,
    mode: str,
    step_seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    streams = ep["streams"]
    learn_masks = ep["learn_masks"]
    cues_l = [torch.from_numpy(c).to(device) for c in ep["cues"]]
    vals_l = [torch.from_numpy(v).to(device) for v in ep["vals"]]
    B, n_q, D0 = cues_l[0].shape
    n_dom = len(streams)
    rg = torch.Generator(device="cpu").manual_seed(step_seed + 202)

    st = brain.init_state(B, seed=step_seed)
    soft_acts = []
    for d_idx in range(n_dom):
        s_t = torch.from_numpy(streams[d_idx]).to(device)
        for t, dl in enumerate(learn_masks[d_idx]):
            st, _, _, _, sa = brain.step(dna, st, s_t[:, t], learn=dl, mode=mode, rng=rg)
            soft_acts.append(sa)

    wiped = st.wipe_activations()
    all_cues = torch.stack(cues_l, dim=1)  # [B, n_dom, n_q, D0]
    all_vals = torch.stack(vals_l, dim=1)  # [B, n_dom, n_q, D0]
    M_tot = n_dom * n_q
    st_q = wiped.expand_batch(M_tot)
    _, xo_q, _, _, _ = brain.step(dna, st_q, all_cues.reshape(B * M_tot, D0), learn=False, mode=mode, rng=rg)
    xo_q = xo_q.view(B, n_dom, n_q, D0)

    mse_dom = float(D0) * ((xo_q - all_vals) ** 2).mean(dim=(0, 2, 3))  # [n_dom]
    cos_dom = cosine_loss(xo_q, all_vals).mean(dim=(0, 2))               # [n_dom]
    loss_dom = mse_dom + 0.9 * cos_dom

    w_dom = torch.ones(n_dom, device=device)
    w_dom[0] = 1.40
    w_dom[-1] = 1.90
    loss_mean = (loss_dom * w_dom).sum() / w_dom.sum()
    loss_worst = loss_dom.max()
    cos_a = 1.0 - cos_dom[0].detach()
    cos_d = 1.0 - cos_dom[-1].detach()
    return 0.60 * loss_mean + 0.40 * loss_worst + 0.6 * physical_atp_loss(soft_acts, target_act=0.22), cos_a, cos_d


def loss_2doc_wiki_vec(
    dna: DigitalDNAv5,
    brain: ContinuousBrainV5,
    docs_2: torch.Tensor,
    mode: str,
    step_seed: int,
) -> torch.Tensor:
    B, n_d, T, D0 = docs_2.shape
    st = brain.init_state(B, seed=step_seed)
    rg = torch.Generator(device="cpu").manual_seed(step_seed + 303)
    soft_acts = []
    for d_idx in range(n_d):
        for _ in range(2):
            for t in range(T):
                st, _, _, _, sa = brain.step(dna, st, docs_2[:, d_idx, t], learn=True, mode=mode, rng=rg)
                soft_acts.append(sa)

    st_q = st.wipe_activations().expand_batch(n_d)
    docs_flat = docs_2.reshape(B * n_d, T, D0)
    preds = []
    for t in range(T - 1):
        st_q, xo, _, _, _ = brain.step(dna, st_q, docs_flat[:, t], learn=False, mode=mode, rng=rg)
        preds.append(xo)
    P = torch.stack(preds, dim=1).view(B, n_d, T - 1, D0)
    Y = docs_2[:, :, 1:, :]
    mse_d = float(D0) * ((P - Y) ** 2).mean(dim=(0, 2, 3))
    cos_d = cosine_loss(P, Y).mean(dim=(0, 2))
    loss_d = mse_d + 0.9 * cos_d
    return 0.50 * loss_d[0] + 0.50 * loss_d[1] + 0.5 * physical_atp_loss(soft_acts, target_act=0.22)


def loss_hierarchy_vec(
    dna: DigitalDNAv5,
    brain: ContinuousBrainV5,
    ep: Dict,
    mode: str,
    step_seed: int,
    device: torch.device,
) -> torch.Tensor:
    """
    100% External-Only Non-Markov Hierarchy Loss!
    ZERO internal-state peeking (no `.u[...]`, no `.h[...]`, no hold_l/sil_l/l1_fast proxies!).
    Optimizes ONLY external target prediction `x0_out` at the end of (Rule -> Distractors -> Probe -> Target)
    plus unconditional physical metabolic ATP cost.
    """
    stream = torch.from_numpy(ep["stream"]).to(device)
    B, T, D0 = stream.shape
    rg = torch.Generator(device="cpu").manual_seed(step_seed + 404)
    st = brain.init_state(B, seed=step_seed)
    soft_acts = []
    for t, dl in enumerate(ep["learn_mask"]):
        st, _, _, _, sa = brain.step(dna, st, stream[:, t], learn=dl, mode=mode, rng=rg)
        soft_acts.append(sa)

    wiped = st.wipe_activations()
    qs = ep["queries"]
    n_q = len(qs)
    seq_all = torch.stack([torch.from_numpy(q["seq"]).to(device) for q in qs], dim=1)       # [B, n_q, Q_T, D0]
    targs_all = torch.stack([torch.from_numpy(q["target"]).to(device) for q in qs], dim=1)  # [B, n_q, D0]
    Q_T = seq_all.shape[2]

    stq = wiped.expand_batch(n_q)
    seq_flat = seq_all.reshape(B * n_q, Q_T, D0)
    xo_q = torch.zeros((B * n_q, D0), device=device)
    for t in range(Q_T):
        stq, xo_q, _, _, _ = brain.step(dna, stq, seq_flat[:, t], learn=False, mode=mode, rng=rg)
    xo_q = xo_q.view(B, n_q, D0)

    # Pure external target prediction + external contrastive margin against wrong-rule target!
    qloss = float(D0) * ((xo_q - targs_all) ** 2).mean() + 1.2 * cosine_loss(xo_q, targs_all).mean()
    # External contrast against same-probe wrong-rule target (pairs of rules share probes)
    n_probes = n_q // 2
    if n_probes > 0 and n_q == 2 * n_probes:
        wrong_t = torch.cat([targs_all[:, n_probes:], targs_all[:, :n_probes]], dim=1)
        c_pos = 1.0 - cosine_loss(xo_q, targs_all)
        c_neg = 1.0 - cosine_loss(xo_q, wrong_t)
        qloss = qloss + 1.2 * F.relu(c_neg - c_pos + 0.50).mean()

    return qloss + 0.8 * physical_atp_loss(soft_acts, target_act=0.22)


def loss_self_timed_settling_vec(
    dna: DigitalDNAv5,
    brain: ContinuousBrainV5,
    ep: Dict,
    mode: str,
    step_seed: int,
    device: torch.device,
    max_ticks: int = 8,
    c_tick: float = 0.06,
) -> torch.Tensor:
    """
    Pure External-Only Self-Timed Autonomous Settling Loss — ZERO External K/sigma_k & ZERO Internal Peeking!
    Uses differentiable first-emission hazard distribution `P` from `G_omega`'s `g_t` across autonomous
    silent ticks (`x0_ext = 0, ext_mask = 0`), plus physical per-tick ATP cost `c_tick * E[T]`.
    """
    stream = torch.from_numpy(ep["stream"]).to(device)
    det_cues = torch.from_numpy(ep["det_cues"]).to(device)
    det_targs = torch.from_numpy(ep["det_targs"]).to(device)
    amb_cues = torch.from_numpy(ep["amb_cues"]).to(device)
    amb_modes = torch.from_numpy(ep["amb_modes"]).to(device)
    B, n_det, D0 = det_cues.shape
    n_amb = amb_cues.shape[1]

    rng_t = torch.Generator(device="cpu").manual_seed(step_seed + 9511)
    st = brain.init_state(B, seed=step_seed)
    stream_mse = torch.tensor(0.0, device=device)
    n_st = 0
    soft_acts = []
    xh_prev = torch.zeros(B, D0, device=device)
    for t, dl in enumerate(ep["learn_mask"]):
        if dl and t > 0:
            stream_mse = stream_mse + float(D0) * ((xh_prev - stream[:, t]) ** 2).mean()
            n_st += 1
        st, _, xh_prev, _, sa = brain.step(dna, st, stream[:, t], learn=dl, mode=mode, rng=rng_t)
        soft_acts.append(sa)

    wiped = st.wipe_activations()

    M_tot = n_det + 2 * n_amb
    cues_cat = torch.cat([det_cues, amb_cues, amb_cues], dim=1)
    cues_flat = cues_cat.reshape(B * M_tot, D0)

    st_c, _, _, _, _ = brain.step(dna, wiped.expand_batch(M_tot), cues_flat, learn=False, mode=mode, rng=rng_t)
    _, _, _, g_trace, hat_trace, _ = brain.think_and_emit(dna, st_c, max_ticks=max_ticks, rng=rng_t)

    G = torch.stack(g_trace, dim=-1).view(B, M_tot, max_ticks)
    H = torch.stack(hat_trace, dim=1).view(B, M_tot, max_ticks, D0)

    p_list = []
    rem = torch.ones(B, M_tot, device=device)
    for t in range(max_ticks - 1):
        h_t = G[:, :, t].clamp(0.0, 0.999)
        p_list.append(rem * h_t)
        rem = rem * (1.0 - h_t)
    p_list.append(rem)
    P = torch.stack(p_list, dim=-1)
    ticks_grid = torch.arange(1, max_ticks + 1, dtype=torch.float32, device=device).view(1, 1, max_ticks)
    exp_ticks = (P * ticks_grid).sum(dim=-1)

    # 1. Deterministic 1-mode cues: sharp immediately -> ATP drives fast ~1-2 tick emission
    H_det = H[:, :n_det]
    P_det = P[:, :n_det]
    G_det = G[:, :n_det]
    y_det = det_targs.unsqueeze(2)
    l_det_t = float(D0) * ((H_det - y_det) ** 2).mean(dim=-1) + 0.8 * cosine_loss(H_det, y_det)
    loss_det = (P_det * l_det_t).sum(dim=-1).mean() + c_tick * exp_ticks[:, :n_det].mean() + 1.2 * F.relu(0.70 - G_det[:, :, 0]).mean()

    # 2. Ambiguous 2-way cues: two independent noise draws
    H_a0 = H[:, n_det : n_det + n_amb]
    H_a1 = H[:, n_det + n_amb :]
    P_a0 = P[:, n_det : n_det + n_amb]
    P_a1 = P[:, n_det + n_amb :]
    G_a0 = G[:, n_det : n_det + n_amb]
    G_a1 = G[:, n_det + n_amb :]

    y0 = amb_modes[:, :, 0].unsqueeze(2)
    y1 = amb_modes[:, :, 1].unsqueeze(2)
    mid = y0 + y1
    mid = mid / (mid.norm(dim=-1, keepdim=True) + 1e-6)

    def pair_dist(h_seq, y):
        return float(D0) * ((h_seq - y) ** 2).mean(dim=-1) + 0.8 * cosine_loss(h_seq, y)

    d00, d01 = pair_dist(H_a0, y0), pair_dist(H_a0, y1)
    d10, d11 = pair_dist(H_a1, y0), pair_dist(H_a1, y1)

    c0_best = torch.maximum(1.0 - cosine_loss(H_a0, y0), 1.0 - cosine_loss(H_a0, y1))
    c1_best = torch.maximum(1.0 - cosine_loss(H_a1, y0), 1.0 - cosine_loss(H_a1, y1))
    c0_mid = 1.0 - cosine_loss(H_a0, mid)
    c1_mid = 1.0 - cosine_loss(H_a1, mid)

    m0_t = F.relu(c0_mid - c0_best + 0.22)
    m1_t = F.relu(c1_mid - c1_best + 0.22)
    l_amb0_t = torch.minimum(d00, d01) + 1.2 * m0_t
    l_amb1_t = torch.minimum(d10, d11) + 1.2 * m1_t

    loss_amb_emit = 0.5 * ((P_a0 * l_amb0_t).sum(dim=-1).mean() + (P_a1 * l_amb1_t).sum(dim=-1).mean())
    loss_amb_atp = c_tick * 0.5 * (exp_ticks[:, n_det : n_det + n_amb].mean() + exp_ticks[:, n_det + n_amb :].mean())

    o0_exp = (P_a0.unsqueeze(-1) * H_a0).sum(dim=2)
    o1_exp = (P_a1.unsqueeze(-1) * H_a1).sum(dim=2)
    dc00 = float(D0) * ((o0_exp - amb_modes[:, :, 0]) ** 2).mean(dim=-1) + 0.8 * cosine_loss(o0_exp, amb_modes[:, :, 0])
    dc01 = float(D0) * ((o0_exp - amb_modes[:, :, 1]) ** 2).mean(dim=-1) + 0.8 * cosine_loss(o0_exp, amb_modes[:, :, 1])
    dc10 = float(D0) * ((o1_exp - amb_modes[:, :, 0]) ** 2).mean(dim=-1) + 0.8 * cosine_loss(o1_exp, amb_modes[:, :, 0])
    dc11 = float(D0) * ((o1_exp - amb_modes[:, :, 1]) ** 2).mean(dim=-1) + 0.8 * cosine_loss(o1_exp, amb_modes[:, :, 1])
    loss_cover = 0.5 * (torch.minimum(dc00, dc10).mean() + torch.minimum(dc01, dc11).mean())

    # Balanced external emission gate calibration (smooth, avoids dead-ReLU!)
    blur0 = ((c0_best - c0_mid) < 0.08).float().detach()
    blur1 = ((c1_best - c1_mid) < 0.08).float().detach()
    sharp0 = ((c0_best - c0_mid) > 0.14).float().detach()
    sharp1 = ((c1_best - c1_mid) > 0.14).float().detach()
    loss_silent_blur = 2.5 * 0.5 * ((blur0 * (G_a0 ** 2)).mean() + (blur1 * (G_a1 ** 2)).mean())
    loss_open_sharp = 1.4 * 0.5 * ((sharp0 * F.relu(0.70 - G_a0)).mean() + (sharp1 * F.relu(0.70 - G_a1)).mean())
    loss_settle = 0.8 * 0.5 * (l_amb0_t[:, :, 1:].mean() + l_amb1_t[:, :, 1:].mean())

    o0_s = H_a0[:, :, -1]
    o1_s = H_a1[:, :, -1]
    ds00 = float(D0) * ((o0_s - amb_modes[:, :, 0]) ** 2).mean(dim=-1) + 0.8 * cosine_loss(o0_s, amb_modes[:, :, 0])
    ds01 = float(D0) * ((o0_s - amb_modes[:, :, 1]) ** 2).mean(dim=-1) + 0.8 * cosine_loss(o0_s, amb_modes[:, :, 1])
    ds10 = float(D0) * ((o1_s - amb_modes[:, :, 0]) ** 2).mean(dim=-1) + 0.8 * cosine_loss(o1_s, amb_modes[:, :, 0])
    ds11 = float(D0) * ((o1_s - amb_modes[:, :, 1]) ** 2).mean(dim=-1) + 0.8 * cosine_loss(o1_s, amb_modes[:, :, 1])
    loss_cover_direct = 0.5 * (torch.minimum(ds00, ds10).mean() + torch.minimum(ds01, ds11).mean())

    return (
        0.35 * stream_mse / float(max(1, n_st))
        + 1.0 * loss_det
        + 1.3 * loss_amb_emit
        + loss_amb_atp
        + 0.6 * loss_cover
        + 0.7 * loss_cover_direct
        + loss_silent_blur
        + loss_open_sharp
        + loss_settle
        + 0.4 * physical_atp_loss(soft_acts, target_act=0.22)
    )


@torch.no_grad()
def quick_validate_v5(
    dna: DigitalDNAv5,
    mode: str,
    concept_corpus: WikiConceptCorpusV4,
    wiki_corpus: WikiCorpus,
    device: torch.device,
    val_seed: int = 7500,
) -> Tuple[float, Dict[str, float]]:
    rng = np.random.default_rng(val_seed)
    rg = torch.Generator(device="cpu").manual_seed(val_seed + 4)

    # 1. Held-out wiki_validation 64D Concepts + 8D Raw Bytes
    b_c = ContinuousBrainV5(dims=[64, 128, 128], block_size=16, device=device)
    seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("validation", batch_size=6, seq_len=48, rng=rng)).to(device)
    st = b_c.init_state(6, seed=val_seed + 1)
    preds = []
    for t in range(seq_c.shape[1] - 1):
        st, xo, _, _, _ = b_c.step(dna, st, seq_c[:, t], learn=True, mode=mode, track_stats=True, rng=rg)
        preds.append(xo)
    c_cos = float((1.0 - cosine_loss(torch.stack(preds, dim=1)[:, 12:], seq_c[:, 13:])).mean().item())
    skip_rate = 1.0 - float(st.active_blocks_sum) / float(max(1, st.total_blocks_sum))

    b_a = ContinuousBrainV5(dims=[8, 128, 128], block_size=16, device=device)
    seq_a = torch.from_numpy(wiki_corpus.sample_byte_batch("validation", batch_size=6, seq_len=120, rng=rng)).to(device)
    sta = b_a.init_state(6, seed=val_seed + 11)
    pa = []
    for t in range(seq_a.shape[1] - 1):
        sta, xo, _, _, _ = b_a.step(dna, sta, seq_a[:, t], learn=True, mode=mode, rng=rg)
        pa.append(xo)
    ma = RawByteInterface.metrics(torch.stack(pa, dim=1)[:, 30:], seq_a[:, 31:])

    # 2a. High-Load 4-Domain Conflict + M drift diagnostic (read-only validation diagnostic)
    ep_hl = make_high_load_continual_episode(batch_size=4, dim=64, n_domains=4, pairs_per_domain=12, reps=3, conflict_frac=0.65, rng=rng)
    st_hl = b_c.init_state(4, seed=val_seed + 2)
    s0 = torch.from_numpy(ep_hl["streams"][0]).to(device)
    for t, dl in enumerate(ep_hl["learn_masks"][0]):
        st_hl, _, _, _, _ = b_c.step(dna, st_hl, s0[:, t], learn=dl, mode=mode, rng=rg)
    w_a, m_a = st_hl.W_td[0].clone(), st_hl.M_td[0].clone()
    for d_idx in range(1, 4):
        s_t = torch.from_numpy(ep_hl["streams"][d_idx]).to(device)
        for t, dl in enumerate(ep_hl["learn_masks"][d_idx]):
            st_hl, _, _, _, _ = b_c.step(dna, st_hl, s_t[:, t], learn=dl, mode=mode, rng=rg)
    drift = (st_hl.W_td[0] - w_a).abs()
    hi_m, lo_m = (m_a > 0.45), ((m_a <= 0.10) & (drift > 1e-6))
    m_ratio = float(drift[lo_m].mean().item() / (drift[hi_m].mean().item() + 1e-8)) if (hi_m.any() and lo_m.any()) else 1.0

    wh_hl = st_hl.wipe_activations()
    c_ad = torch.cat([torch.from_numpy(ep_hl["cues"][0]).to(device), torch.from_numpy(ep_hl["cues"][-1]).to(device)], dim=1)
    v_ad = torch.cat([torch.from_numpy(ep_hl["vals"][0]).to(device), torch.from_numpy(ep_hl["vals"][-1]).to(device)], dim=1)
    _, xo_ad, _, _, _ = b_c.step(dna, wh_hl.expand_batch(24), c_ad.reshape(4 * 24, 64), learn=False, mode=mode, rng=rg)
    xo_ad = xo_ad.view(4, 24, 64)
    hl_a = float((1.0 - cosine_loss(xo_ad[:, :12], v_ad[:, :12])).mean().item())
    hl_d = float((1.0 - cosine_loss(xo_ad[:, 12:], v_ad[:, 12:])).mean().item())

    # 2b. Real 2-Doc Continuous WikiText-2 Continual
    d2_val = torch.from_numpy(concept_corpus.sample_multidoc_batch("validation", batch_size=4, n_docs=2, doc_len=16, rng=rng)).to(device)
    st_w2 = b_c.init_state(4, seed=val_seed + 22)
    for d_idx in range(2):
        for _ in range(2):
            for t in range(16):
                st_w2, _, _, _, _ = b_c.step(dna, st_w2, d2_val[:, d_idx, t], learn=True, mode=mode, rng=rg)
    sq_w = st_w2.wipe_activations().expand_batch(2)
    df_w = d2_val.reshape(8, 16, 64)
    ps_w = []
    for t in range(15):
        sq_w, xo, _, _, _ = b_c.step(dna, sq_w, df_w[:, t], learn=False, mode=mode, rng=rg)
        ps_w.append(xo)
    wiki2_mean = float((1.0 - cosine_loss(torch.stack(ps_w, dim=1).view(4, 2, 15, 64), d2_val[:, :, 1:])).mean().item())

    # 3. Non-Markov Hierarchy at L=3 & L=4
    ep_h = make_non_markov_hierarchy_v3(batch_size=8, dim=32, n_rules=2, n_probes=3, gap_len=6, reps=4, rng=rng)
    sh = torch.from_numpy(ep_h["stream"]).to(device)
    all_t = torch.from_numpy(ep_h["all_targets"]).to(device)
    qs = ep_h["queries"]
    n_q = len(qs)
    seq_all = torch.stack([torch.from_numpy(q["seq"]).to(device) for q in qs], dim=1)
    t_idx = torch.tensor([q["target_flat_idx"] for q in qs], device=device).view(1, n_q)

    def eval_h(dims_h: List[int]) -> float:
        bh = ContinuousBrainV5(dims=dims_h, block_size=16, device=device)
        sth = bh.init_state(8, seed=val_seed + 3)
        for t, dl in enumerate(ep_h["learn_mask"]):
            sth, _, _, _, _ = bh.step(dna, sth, sh[:, t], learn=dl, mode=mode, rng=rg)
        stq = sth.wipe_activations().expand_batch(n_q)
        sf = seq_all.reshape(8 * n_q, seq_all.shape[2], 32)
        xo = torch.zeros((8 * n_q, 32), device=device)
        for t in range(seq_all.shape[2]):
            stq, xo, _, _, _ = bh.step(dna, stq, sf[:, t], learn=False, mode=mode, rng=rg)
        xn = xo.view(8, n_q, 32)
        xn = xn / (xn.norm(dim=-1, keepdim=True) + 1e-8)
        preds_i = torch.einsum("bqd,bkd->bqk", xn, all_t).argmax(dim=-1)
        return float((preds_i == t_idx).float().mean().item())

    hier_l3 = eval_h([32, 128, 128])
    hier_l4 = eval_h([32, 128, 128, 128])

    # 4. Self-Timed Autonomous Settling
    b_s = ContinuousBrainV5(dims=[32, 128, 128], block_size=16, device=device)
    ep_s = make_mixed_det_amb_episode(batch_size=6, dim=32, n_det=3, n_amb=3, n_modes=2, reps=4, rng=rng)
    ss_t = torch.from_numpy(ep_s["stream"]).to(device)
    st_s = b_s.init_state(6, seed=val_seed + 4)
    for t, dl in enumerate(ep_s["learn_mask"]):
        st_s, _, _, _, _ = b_s.step(dna, st_s, ss_t[:, t], learn=dl, mode=mode, rng=rg)
    ws = st_s.wipe_activations()

    dc_t = torch.from_numpy(ep_s["det_cues"]).to(device)
    dt_t = torch.from_numpy(ep_s["det_targs"]).to(device)
    ac_t = torch.from_numpy(ep_s["amb_cues"]).to(device)
    am_t = torch.from_numpy(ep_s["amb_modes"]).to(device)
    all_tf = torch.from_numpy(ep_s["all_targets_flat"]).to(device)

    cues_cat = torch.cat([dc_t, ac_t.repeat_interleave(4, dim=1)], dim=1)
    st_c, _, _, _, _ = b_s.step(dna, ws.expand_batch(15), cues_cat.reshape(90, 32), learn=False, mode=mode, rng=rg)
    _, e_hat, e_ticks, g_tr, _, _ = b_s.think_and_emit(dna, st_c, max_ticks=12, emit_th=0.15, rng=rg)
    e_hat = e_hat.view(6, 15, 32)
    e_ticks = e_ticks.view(6, 15)
    g_all = torch.stack(g_tr, dim=-1).view(6, 15, 12)

    t_det = float(e_ticks[:, :3].mean().item())
    t_amb = float(e_ticks[:, 3:].mean().item())
    det_cos = float((1.0 - cosine_loss(e_hat[:, :3], dt_t)).mean().item())
    tk_idx = torch.arange(1, 13, device=device).view(1, 1, 12)
    pre_mask = tk_idx < e_ticks[:, 3:].unsqueeze(-1)
    pre_sil_max = float(g_all[:, 3:][pre_mask].max().item()) if pre_mask.any() else 0.0

    ah = e_hat[:, 3:].view(6, 3, 4, 32)
    ah_n = ah / (ah.norm(dim=-1, keepdim=True) + 1e-8)
    mid = am_t.mean(dim=2)
    mid = mid / (mid.norm(dim=-1, keepdim=True) + 1e-8)
    sims_v = torch.einsum("bijd,bimd->bijm", ah_n, am_t)
    best_c, _ = sims_v.max(dim=-1)
    mid_c = (ah_n * mid.unsqueeze(2)).sum(dim=-1)
    pidx = torch.einsum("bijd,bkd->bijk", ah_n, all_tf).argmax(dim=-1)
    valid_lo = (3 + torch.arange(3, device=device) * 2).view(1, 3, 1)
    is_v = (pidx >= valid_lo) & (pidx < valid_lo + 2)
    amb_sharp = float((is_v & (best_c > mid_c + 0.05)).float().mean().item())
    amb_cos = float(best_c.mean().item())

    hl_bal = 1.6 * 0.5 * (hl_a + hl_d) + 2.4 * min(hl_a, hl_d)
    byte_pen = max(0.0, ma["mse"] - 1.0)
    adapt_bonus = 0.4 * min(max(0.0, t_amb - t_det), 3.0)
    score = (
        1.4 * c_cos
        + 1.0 * ma["bit_acc"]
        - 1.5 * byte_pen
        + hl_bal
        + 1.6 * wiki2_mean
        + 1.5 * hier_l3
        + 1.5 * hier_l4
        + 0.8 * det_cos
        + 1.2 * amb_cos
        + 1.6 * amb_sharp
        + adapt_bonus
        + 0.3 * min(skip_rate, 0.85)
        - 3.0 * pre_sil_max
    )
    return score, {
        "val_c64": c_cos,
        "val_a_bit": ma["bit_acc"],
        "val_a_mse": ma["mse"],
        "val_skip": skip_rate,
        "val_hl_a": hl_a,
        "val_hl_d": hl_d,
        "val_m_ratio": m_ratio,
        "val_wiki2": wiki2_mean,
        "val_hier_l3": hier_l3,
        "val_hier_l4": hier_l4,
        "val_t_det": t_det,
        "val_t_amb": t_amb,
        "val_amb_cos": amb_cos,
        "val_amb_sharp": amb_sharp,
        "val_pre_sil": pre_sil_max,
    }


def train_one_seed_v5(
    seed: int,
    scale: str,
    mode: str,
    n_steps: int,
    lr: float,
    concept_corpus: WikiConceptCorpusV4,
    wiki_corpus: WikiCorpus,
    device: torch.device,
) -> Dict:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    scale_off = {"small": 100, "base": 200, "large": 300}[scale]
    rng = np.random.default_rng(seed * 5000 + scale_off + (37 if mode == "full" else 53))

    dna = DigitalDNAv5(seed=seed, scale=scale).to(device)
    c_params = [p for n, p in dna.named_parameters() if n.startswith("c_")]
    l_params = [p for n, p in dna.named_parameters() if n.startswith("l_")]
    g_params = [p for n, p in dna.named_parameters() if n.startswith("g_")]

    brains_64 = {
        3: ContinuousBrainV5(dims=[64, 64, 64], block_size=16, device=device),
        4: ContinuousBrainV5(dims=[64, 64, 64, 64], block_size=16, device=device),
    }
    brains_32 = {
        3: ContinuousBrainV5(dims=[32, 64, 64], block_size=16, device=device),
        4: ContinuousBrainV5(dims=[32, 64, 64, 64], block_size=16, device=device),
    }
    brains_8 = {3: ContinuousBrainV5(dims=[8, 64, 64], block_size=16, device=device)}

    # Pure Single-Stage End-to-End External-Only Outer Meta-Training (ZERO Stage-1a/1b proxy losses!)
    opt = torch.optim.AdamW(
        [
            {"params": c_params, "lr": lr * 1.00},
            {"params": l_params, "lr": lr * 1.25},
            {"params": g_params, "lr": lr * 1.00},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)

    best_score = -1e9
    best_flat = dna.to_flat_numpy().copy()
    history = []

    for step in range(1, n_steps + 1):
        opt.zero_grad(set_to_none=True)
        L_step = int(rng.choice([3, 4]))

        seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("train", batch_size=4, seq_len=32, rng=rng)).to(device)
        l_c = loss_streaming_prose_vec(dna, brains_64[L_step], seq_c, mode=mode, step_seed=step * 11 + seed)
        (1.6 * l_c).backward()

        seq_a = torch.from_numpy(wiki_corpus.sample_byte_batch("train", batch_size=4, seq_len=32, rng=rng)).to(device)
        l_a = loss_streaming_prose_vec(dna, brains_8[3], seq_a, mode=mode, step_seed=step * 13 + seed)
        (1.2 * l_a).backward()

        if step % 2 == 1:
            ep_hl = make_high_load_continual_episode(batch_size=3, dim=32, n_domains=2, pairs_per_domain=7, reps=4, conflict_frac=0.85, rng=rng)
        else:
            ep_hl = make_high_load_continual_episode(batch_size=3, dim=32, n_domains=4, pairs_per_domain=5, reps=2, conflict_frac=0.68, rng=rng)
        l_hl, _, _ = loss_continual_vec(dna, brains_32[3], ep_hl, mode=mode, step_seed=step * 17 + seed, device=device)
        (2.8 * l_hl).backward()

        d2_tr = torch.from_numpy(concept_corpus.sample_multidoc_batch("train", batch_size=3, n_docs=2, doc_len=12, rng=rng)).to(device)
        l_w2 = loss_2doc_wiki_vec(dna, brains_64[3], d2_tr, mode=mode, step_seed=step * 29 + seed)
        (2.0 * l_w2).backward()

        gap_step = int(rng.choice([5, 7]))
        ep_h = make_non_markov_hierarchy_v3(batch_size=4, dim=32, n_rules=2, n_probes=2, n_distractors=6, gap_len=gap_step, reps=2, rng=rng)
        l_h = loss_hierarchy_vec(dna, brains_32[L_step], ep_h, mode=mode, step_seed=step * 19 + seed, device=device)
        (1.8 * l_h).backward()

        ep_s = make_mixed_det_amb_episode(batch_size=3, dim=32, n_det=3, n_amb=3, n_modes=2, reps=3, rng=rng)
        l_s = loss_self_timed_settling_vec(dna, brains_32[3], ep_s, mode=mode, step_seed=step * 23 + seed, device=device, max_ticks=8)
        (2.8 * l_s).backward()

        torch.nn.utils.clip_grad_norm_(c_params, max_norm=2.0)
        torch.nn.utils.clip_grad_norm_(l_params, max_norm=2.5)
        torch.nn.utils.clip_grad_norm_(g_params, max_norm=1.2)
        opt.step()
        sched.step()

        if step == 1 or step % 20 == 0 or step == n_steps:
            loss_val = float((1.6 * l_c + 1.2 * l_a + 2.8 * l_hl + 2.0 * l_w2 + 1.8 * l_h + 2.8 * l_s).item())
            val_score, vi = quick_validate_v5(dna, mode, concept_corpus, wiki_corpus, device, val_seed=7500 + seed)
            if val_score > best_score:
                best_score = val_score
                best_flat = dna.to_flat_numpy().copy()
            history.append({"step": step, "loss": loss_val, "val_score": val_score, **vi})
            print(
                f"[v5 {scale:5s} {mode:4s} s={seed}] step {step:3d}/{n_steps} loss={loss_val:.2f} | "
                f"C64={vi['val_c64']:.3f} A8={vi['val_a_bit']*100:4.1f}%(m={vi['val_a_mse']:.2f}) "
                f"HL(A={vi['val_hl_a']:.3f},D={vi['val_hl_d']:.3f},M={vi['val_m_ratio']:.2f}x) "
                f"W2={vi['val_wiki2']:.3f} Hier(L3={vi['val_hier_l3']*100:4.1f}%,L4={vi['val_hier_l4']*100:4.1f}%) "
                f"Think(det={vi['val_t_det']:.2f},amb={vi['val_t_amb']:.2f},sh={vi['val_amb_sharp']*100:4.1f}%,sil={vi['val_pre_sil']:.4f}) "
                f"skip={vi['val_skip']*100:4.1f}% ({time.time()-t0:.1f}s)",
                flush=True,
            )

    dna.load_flat_numpy(best_flat)
    tag = f"v5_{scale}_dna_{mode}_seed{seed}" if scale != "base" else f"v5_dna_{mode}_seed{seed}"
    bin_path = CKPT_DIR / f"{tag}.bin"
    n_bytes = dna.save_bin(bin_path)
    return {
        "seed": seed,
        "scale": scale,
        "mode": mode,
        "bin_path": str(bin_path),
        "dna_bytes": n_bytes,
        "best_val_score": best_score,
        "elapsed_sec": time.time() - t0,
        "history": history,
    }


def bench_speed_v5(concept_corpus: WikiConceptCorpusV4, wiki_corpus: WikiCorpus, device: torch.device) -> Dict:
    print(f"=== Stage 2 Speed Benchmark: Zero-Crutch Vectorized v5 on {device} ===")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    dna = DigitalDNAv5(seed=101, scale="base").to(device)
    opt = torch.optim.AdamW(dna.parameters(), lr=9.0e-3)
    rng = np.random.default_rng(202605)

    brains_64 = {3: ContinuousBrainV5([64, 64, 64], 16, device), 4: ContinuousBrainV5([64, 64, 64, 64], 16, device)}
    brains_32 = {3: ContinuousBrainV5([32, 64, 64], 16, device), 4: ContinuousBrainV5([32, 64, 64, 64], 16, device)}
    brains_8 = {3: ContinuousBrainV5([8, 64, 64], 16, device)}

    def one_step(step: int) -> None:
        opt.zero_grad(set_to_none=True)
        L_step = 3 if (step % 2 == 1) else 4
        seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("train", 4, 32, rng)).to(device)
        (1.6 * loss_streaming_prose_vec(dna, brains_64[L_step], seq_c, "full", step * 11)).backward()
        seq_a = torch.from_numpy(wiki_corpus.sample_byte_batch("train", 4, 32, rng)).to(device)
        (1.2 * loss_streaming_prose_vec(dna, brains_8[3], seq_a, "full", step * 13)).backward()
        if step % 2 == 1:
            ep_hl = make_high_load_continual_episode(3, 32, 2, 7, 4, 0.85, rng)
        else:
            ep_hl = make_high_load_continual_episode(3, 32, 4, 5, 2, 0.68, rng)
        l_hl, _, _ = loss_continual_vec(dna, brains_32[3], ep_hl, "full", step * 17, device)
        (2.8 * l_hl).backward()
        d2 = torch.from_numpy(concept_corpus.sample_multidoc_batch("train", 3, 2, 12, rng)).to(device)
        (2.0 * loss_2doc_wiki_vec(dna, brains_64[3], d2, "full", step * 29)).backward()
        ep_h = make_non_markov_hierarchy_v3(4, 32, 2, 2, 6, 5, 2, rng)
        (1.6 * loss_hierarchy_vec(dna, brains_32[L_step], ep_h, "full", step * 19, device)).backward()
        ep_s = make_mixed_det_amb_episode(3, 32, 3, 3, 2, 3, rng)
        (2.2 * loss_self_timed_settling_vec(dna, brains_32[3], ep_s, "full", step * 23, device, max_ticks=8)).backward()
        opt.step()

    one_step(0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for s in range(1, 6):
        one_step(s)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    sec_per_step = dt / 5.0
    speedup = 15.0 / sec_per_step
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    est_180_min = (180.0 * sec_per_step) / 60.0
    out = {
        "device": str(device),
        "v5_5step_total_sec": round(dt, 3),
        "v5_sec_per_step": round(sec_per_step, 3),
        "v4_ref_sec_per_step": 15.0,
        "speedup_vs_v4_15s": round(speedup, 2),
        "est_180step_seed_min": round(est_180_min, 1),
        "peak_vram_mb": round(peak_mb, 1),
    }
    print(
        f"[BENCH] Zero-Crutch v5 = {sec_per_step:.2f} sec/step (5 steps in {dt:.2f}s) | "
        f"Speedup vs v4 (15.0s/step) = {speedup:.2f}x | Est 180-step seed ~ {est_180_min:.1f} min | Peak VRAM = {peak_mb:.1f} MB"
    )
    (RES_DIR / "v5_speed_benchmark.json").write_text(json.dumps(out, indent=2))
    return out


@torch.no_grad()
def tune_delta_lr_v5(concept_corpus: WikiConceptCorpusV4, device: torch.device) -> Dict:
    dna_ref = DigitalDNAv5(seed=101, scale="base").to(device)
    p = CKPT_DIR / "v5_dna_full_seed101.bin"
    if p.exists():
        dna_ref.load_bin(p)

    best_lr, best_sc = 0.02, -1e9
    sweep = {}
    b_c = ContinuousBrainV5(dims=[64, 128, 128], block_size=16, device=device)

    for cand_lr in [0.005, 0.01, 0.02, 0.035, 0.05, 0.08, 0.12, 0.20, 0.35]:
        rng = np.random.default_rng(8895)
        rg = torch.Generator(device="cpu").manual_seed(8895)
        seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("validation", batch_size=6, seq_len=48, rng=rng)).to(device)
        st = b_c.init_state(6, seed=88)
        preds = []
        for t in range(seq_c.shape[1] - 1):
            st, xo, _, _, _ = b_c.step(dna_ref, st, seq_c[:, t], learn=True, mode="delta", delta_lr=cand_lr, rng=rg)
            preds.append(xo)
        c_cos = float((1.0 - cosine_loss(torch.stack(preds, dim=1)[:, 12:], seq_c[:, 13:])).mean().item())

        ep_hl = make_high_load_continual_episode(batch_size=4, dim=64, n_domains=4, pairs_per_domain=12, reps=3, conflict_frac=0.65, rng=rng)
        st_hl = b_c.init_state(4, seed=89)
        for s_np, lm in zip(ep_hl["streams"], ep_hl["learn_masks"]):
            s_t = torch.from_numpy(s_np).to(device)
            for t, dl in enumerate(lm):
                st_hl, _, _, _, _ = b_c.step(dna_ref, st_hl, s_t[:, t], learn=dl, mode="delta", delta_lr=cand_lr, rng=rg)
        wh = st_hl.wipe_activations()
        c_ad = torch.cat([torch.from_numpy(ep_hl["cues"][0]).to(device), torch.from_numpy(ep_hl["cues"][-1]).to(device)], dim=1)
        v_ad = torch.cat([torch.from_numpy(ep_hl["vals"][0]).to(device), torch.from_numpy(ep_hl["vals"][-1]).to(device)], dim=1)
        _, xo_ad, _, _, _ = b_c.step(dna_ref, wh.expand_batch(24), c_ad.reshape(96, 64), learn=False, mode="delta", rng=rg)
        xo_ad = xo_ad.view(4, 24, 64)
        hl_a = float((1.0 - cosine_loss(xo_ad[:, :12], v_ad[:, :12])).mean().item())
        hl_d = float((1.0 - cosine_loss(xo_ad[:, 12:], v_ad[:, 12:])).mean().item())

        d2_val = torch.from_numpy(concept_corpus.sample_multidoc_batch("validation", batch_size=4, n_docs=2, doc_len=16, rng=rng)).to(device)
        st_w2 = b_c.init_state(4, seed=90)
        for d_idx in range(2):
            for _ in range(2):
                for t in range(16):
                    st_w2, _, _, _, _ = b_c.step(dna_ref, st_w2, d2_val[:, d_idx, t], learn=True, mode="delta", delta_lr=cand_lr, rng=rg)
        sq_w = st_w2.wipe_activations().expand_batch(2)
        df_w = d2_val.reshape(8, 16, 64)
        ps_w = []
        for t in range(15):
            sq_w, xo, _, _, _ = b_c.step(dna_ref, sq_w, df_w[:, t], learn=False, mode="delta", rng=rg)
            ps_w.append(xo)
        w2_mean = float((1.0 - cosine_loss(torch.stack(ps_w, dim=1).view(4, 2, 15, 64), d2_val[:, :, 1:])).mean().item())

        sc = 1.5 * c_cos + 1.6 * 0.5 * (hl_a + hl_d) + 2.4 * min(hl_a, hl_d) + 1.6 * w2_mean
        sweep[str(cand_lr)] = {"concept_cos": c_cos, "hl_a": hl_a, "hl_d": hl_d, "wiki2_cos": w2_mean, "score": sc}
        if sc > best_sc:
            best_sc, best_lr = sc, cand_lr
    print(f"[INFO] Tuned v5 Hand-Coded Delta lr={best_lr} (val score={best_sc:.3f})")
    return {"best_delta_lr": best_lr, "sweep": sweep}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--lr", type=float, default=9.0e-3)
    ap.add_argument("--scale", type=str, default="base", choices=["small", "base", "large"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--modes", type=str, nargs="+", default=["full", "no_m"])
    ap.add_argument("--device", type=str, default="cpu", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip-delta-tune", action="store_true")
    ap.add_argument("--bench-speed", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    elif device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    concept_corpus = WikiConceptCorpusV4()
    wiki_corpus = WikiCorpus()

    if args.bench_speed:
        bench_speed_v5(concept_corpus, wiki_corpus, device)
        return

    for mode in args.modes:
        for sd in args.seeds:
            info = train_one_seed_v5(sd, args.scale, mode, args.steps, args.lr, concept_corpus, wiki_corpus, device)
            tag = f"v5_{args.scale}_train_{mode}_seed{sd}" if args.scale != "base" else f"v5_train_{mode}_seed{sd}"
            (RES_DIR / f"{tag}.json").write_text(json.dumps(info, indent=2))

    if not args.skip_delta_tune and args.scale == "base":
        di = tune_delta_lr_v5(concept_corpus, device)
        (RES_DIR / "v5_delta_tuning.json").write_text(json.dumps(di, indent=2))

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[PASS] v5 ({args.scale}) Training complete ({device}). Peak GPU VRAM: {peak_mb:.1f} MB")


if __name__ == "__main__":
    main()
