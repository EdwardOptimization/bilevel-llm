"""
StreamLM v36 — Zero-Knob Native-Stream 1st-Order Metabolic Gradient Germination (`experiments/meta_warmup_v36.py`).
  * STRICT ZERO-BABYSITTING CONTRACT:
    - ZERO `generate_micro_batch`: every training batch is sampled 100% directly from
      `SymbolicEcologyGeneratorV36.generate_batch("train", ...)` (`4` native `stage=0` [K=6, nursery_rounds=1]
      + `4` native `stage=1` [K=6, max_seq_len=2] streams of length `T=180`).
    - ZERO `toxin_scale` schedule & ZERO `atp_scale` schedule: hard-locked to `1.0` from Step 1 to Step 120
      (100% immutable Attwell-Laughlin event-driven cortical ATP `c_hid_maint=0.0` + v36 Actuator Bus Power
      Conservation + Linear 1.0-Slot Impulse Settlement + P0-1 Terminal Window Settlement).
    - ONLY general numerical conditioning: two-timescale backward spectral damping (`gamma_fast=0.92`,
      `gamma_syn=0.995`, `0.000e+00` forward drift) + standard float32->int8 STE `q_alpha` schedule
      (`Steps 1..30: 0.0`, `Steps 31..85: 0->1`, `Steps 86..120: 1.0` = 35 full exact C++17 hard int8 steps).
    - Founder checkpoint selected strictly at `step >= 86` (`q_alpha == 1.0`) by pure dual-scale C++17
      `Stage 1` survival fitness: `0.50 * Fit(S1, N=256) + 0.50 * Fit(S1, N=1024)`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["TMPDIR"] = "/tmp"
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor_cache")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.streamlm_harness import (  # noqa: E402
    align_batch_size_to_sm_waves,
    decode_morphogenesis,
    dna_float_count,
    init_decrutched_dna,
    query_gpu_sm_count,
    summarize_rollout_res,
)
from data.symbolic_ecology_v36 import (  # noqa: E402
    ACT_BYTES,
    MAX_SEQ_LEN,
    STAGE_LEGACY_V16,
    WIN_FLOW_2HOP,
    WIN_FLOW_2HOP_LATE,
    WIN_FLOW_3HOP,
    WIN_FLOW_3HOP_LATE,
    WIN_NURSERY,
    SymbolicEcologyGeneratorV36,
    compile_streamlm_v36_libs,
    eval_pop_on_batch_v36,
)

N_BND = 64
N_COCH = 48
OFF_PHON = 48
N_PHON = 8
OFF_SPK = 56
N_SPK = 4
OFF_PROP = 60
N_PROP = 3
IDX_GLOT = 63

Q_SCALE = 31.75
Q_INV = 4.0 / 127.0


def _quant_int8_torch(v: torch.Tensor) -> torch.Tensor:
    q = torch.round(v.clamp(-4.0, 4.0) * Q_SCALE).clamp(-127.0, 127.0)
    return q * Q_INV


def _mix64_np(z: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = np.asarray(z, dtype=np.uint64)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _stream_seed_np(base_seed: int, stream_indices: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        s = (stream_indices.astype(np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
        return _mix64_np(np.uint64(base_seed) ^ s)


def _hash_u01_np(k1: np.ndarray, k2: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        a = _mix64_np(k1 ^ (k2 * np.uint64(0x9E3779B97F4A7C15)))
        return ((a >> np.uint64(40)).astype(np.float64) * (1.0 / 16777216.0)).astype(np.float32)


def _hash_normal_np(k1: np.ndarray, k2: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        a = _mix64_np(k1 ^ (k2 * np.uint64(0x9E3779B97F4A7C15)))
        b = _mix64_np(a + np.uint64(0x9E3779B97F4A7C15))
        u1 = (a >> np.uint64(40)).astype(np.float64) * (1.0 / 16777216.0)
        u2 = (b >> np.uint64(40)).astype(np.float64) * (1.0 / 16777216.0)
        u1 = np.maximum(u1, 1e-6)
        return (np.sqrt(-2.0 * np.log(u1)) * np.cos(6.28318530718 * u2)).astype(np.float32)


def _build_sensory_luts() -> Tuple[np.ndarray, np.ndarray]:
    coch = np.zeros((256, N_COCH), dtype=np.float32)
    act_coch = np.zeros((N_PHON, N_COCH), dtype=np.float32)
    act_map = {int(b): a for a, b in enumerate(ACT_BYTES)}
    with np.errstate(over="ignore"):
        for u8 in range(1, 256):
            h = _mix64_np(np.uint64(u8) * np.uint64(0x9E3779B97F4A7C15) ^ np.uint64(0x517CC1B727220A95))
            for b in range(4):
                hb = _mix64_np(h + np.uint64(b) * np.uint64(0xBF58476D1CE4E5B9))
                idx = b * 12 + int(hb % np.uint64(12))
                coch[u8, idx] = 1.0
            if u8 in act_map:
                act_coch[act_map[u8]] = coch[u8]
    return coch, act_coch


COCH_LUT_NP, ACT_COCH_LUT_NP = _build_sensory_luts()
ACT_BYTE_TO_IDX = np.full(256, -1, dtype=np.int64)
for _ai, _ab in enumerate(ACT_BYTES):
    ACT_BYTE_TO_IDX[int(_ab)] = _ai


PLASTIC_BND_IDX = np.array([48, 49, 50, 51, 52, 53, 54, 55, 63], dtype=np.int64)


def build_birth_raw_np(B: int, N: int, T: int, base_seed: int) -> Dict[str, np.ndarray]:
    """Deterministic per-cell / per-edge hash traits matching StreamLMBrainV36::init_birth."""
    b_idx = np.arange(B, dtype=np.uint64)
    lseeds = _stream_seed_np(base_seed, b_idx)
    bseeds = np.where(lseeds == np.uint64(0), np.uint64(0x123456789ABCDEF1), lseeds)
    n_idx = np.arange(N, dtype=np.uint64) + np.uint64(1)
    with np.errstate(over="ignore"):
        uid = _mix64_np(bseeds[:, None] ^ (n_idx[None, :] * np.uint64(0x9E3779B97F4A7C15)))

    n_hid = max(0, N - N_BND)
    n_pb = len(PLASTIC_BND_IDX)
    z_cell = np.zeros((B, n_hid), dtype=np.float32)
    g_coch = np.zeros((B, N_COCH, n_hid), dtype=np.float32)
    g_spk = np.zeros((B, N_SPK, n_hid), dtype=np.float32)
    u_cc = np.ones((B, n_hid, n_hid), dtype=np.float32)
    g_cc = np.zeros((B, n_hid, n_hid), dtype=np.float32)
    u_cm = np.ones((B, n_hid, n_pb), dtype=np.float32)
    g_cm = np.zeros((B, n_hid, n_pb), dtype=np.float32)

    if n_hid > 0:
        uid_h = uid[:, N_BND:]
        with np.errstate(over="ignore"):
            z_cell = _hash_normal_np(uid_h, np.full_like(uid_h, np.uint64(0x5E45)))
            uid_i = uid_h[:, None, :]
            g_coch = _hash_normal_np(uid_i, uid[:, :N_COCH, None])
            g_spk = _hash_normal_np(uid_i, uid[:, OFF_SPK:OFF_SPK + N_SPK, None])
            uid_j = uid_h[:, :, None]
            u_cc = _hash_u01_np(uid_i, uid_j ^ np.uint64(0xCC01))
            g_cc = _hash_normal_np(uid_i ^ np.uint64(0x99), uid_j)
            diag_idx = np.arange(n_hid)
            u_cc[:, diag_idx, diag_idx] = 2.0
            g_cc[:, diag_idx, diag_idx] = 0.0
            uid_pb = uid[:, PLASTIC_BND_IDX][:, None, :]
            u_cm = _hash_u01_np(uid_pb, uid_j ^ np.uint64(0xCC01))
            g_cm = _hash_normal_np(uid_pb ^ np.uint64(0x99), uid_j)

    t_idx = np.arange(1, T + 1, dtype=np.uint64)
    eps = _hash_normal_np(uid[:, None, :], t_idx[None, :, None])
    return {
        "z_cell": z_cell,
        "g_coch": g_coch,
        "g_spk": g_spk,
        "u_cc": u_cc,
        "g_cc": g_cc,
        "u_cm": u_cm,
        "g_cm": g_cm,
        "eps": eps,
    }


def stage_energy_params_py(stage: int, ramp: float = 1.0) -> Dict[str, float]:
    _ = ramp  # v36: 100% constant biological physiology from Generation 0 (zero ATP/ramp discounts)
    c_basal = 0.052 if stage == STAGE_LEGACY_V16 else (0.095 if stage == 0 else 0.105)
    cfg = dict(
        E_init=100.0, E_cap=300.0, E_export=140.0,
        E_food=26.0, E_food_2hop=52.0, E_food_3hop=84.0,
        E_toxin=12.0, C_basal=c_basal, C_speak_ATP=0.18,
        speak_th=0.24,
        c_hid_maint=(0.012 if stage == STAGE_LEGACY_V16 else 0.0),
        c_spike_atp=0.040,
        c_vesicle_atp=0.025,
        c_plast_atp=0.004,
    )
    if stage == STAGE_LEGACY_V16:
        cfg["E_food"] = 36.0
        cfg["E_food_2hop"] = 36.0
        cfg["E_food_3hop"] = 36.0
        cfg["E_toxin"] = 12.0
    elif stage == 0:
        cfg["E_food"] = 36.0
        cfg["E_food_2hop"] = 36.0
        cfg["E_food_3hop"] = 36.0
        cfg["E_toxin"] = 9.5
    elif stage == 1:
        cfg["E_food"] = 36.0
        cfg["E_food_2hop"] = 36.0
        cfg["E_food_3hop"] = 36.0
        cfg["E_toxin"] = 12.0
    elif stage == 2:
        cfg["E_food"] = 28.0
        cfg["E_food_2hop"] = 28.0
        cfg["E_food_3hop"] = 28.0
        cfg["E_toxin"] = 22.0
    elif stage == 3:
        cfg["E_food"] = 14.0
        cfg["E_food_2hop"] = 52.0
        cfg["E_food_3hop"] = 84.0
        cfg["E_toxin"] = 14.0
    elif stage == 4:
        cfg["E_cap"] = 520.0
        cfg["E_food"] = 24.0
        cfg["E_food_2hop"] = 24.0
        cfg["E_food_3hop"] = 24.0
        cfg["E_toxin"] = 32.0
    else:
        cfg["E_food"] = 26.0
        cfg["E_food_2hop"] = 52.0
        cfg["E_food_3hop"] = 84.0
        cfg["E_toxin"] = 12.0
    return cfg


def _food_for_cat_py(cfg: Dict[str, float], cat: int) -> float:
    if cat == WIN_NURSERY:
        return 1.5
    if cat in (WIN_FLOW_2HOP, WIN_FLOW_2HOP_LATE):
        return cfg["E_food_2hop"]
    if cat in (WIN_FLOW_3HOP, WIN_FLOW_3HOP_LATE):
        return cfg["E_food_3hop"]
    return cfg["E_food"]


def _seq_terminal_food_py(e_base: float, L: int) -> float:
    if L <= 1:
        return e_base
    if L == 2:
        return 3.2 * e_base
    return 6.0 * e_base


def _attempt_cost_py(cfg: Dict[str, float], cat: int, L: int, stage: int) -> float:
    _ = stage
    if cat == WIN_NURSERY:
        return 0.0
    if L == 1 and cat in (WIN_FLOW_2HOP, WIN_FLOW_2HOP_LATE):
        return 7.8
    if L == 1 and cat in (WIN_FLOW_3HOP, WIN_FLOW_3HOP_LATE):
        return 12.2
    return float(cfg["E_toxin"])


def _precompute_window_physics_v36(
    batch: Dict[str, np.ndarray],
    stages_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map native `generate_batch` window metadata (`win_cat`, `win_len`) to exact physical
    per-window calories (`wfood_b`, `wcatt_b`, `wcrib_b`) matching `symbolic_ecology_v36.hpp`."""
    wcat_b = batch["win_cat"]
    wlen_b = batch["win_len"]
    B, max_wins = wcat_b.shape
    wfood_b = np.zeros((B, max_wins), dtype=np.float32)
    wcatt_b = np.zeros((B, max_wins), dtype=np.float32)
    wcrib_b = np.zeros((B, max_wins), dtype=np.bool_)
    nw_b = batch["num_wins"] if "num_wins" in batch else np.full(B, max_wins, dtype=np.int32)
    for b in range(B):
        stg = int(stages_b[b])
        cfg = stage_energy_params_py(stg, 1.0)
        nw = min(int(nw_b[b]), max_wins)
        for w in range(nw):
            cat = int(wcat_b[b, w])
            L = int(wlen_b[b, w])
            wfood_b[b, w] = _food_for_cat_py(cfg, cat)
            wcatt_b[b, w] = _attempt_cost_py(cfg, cat, L, stg)
            wcrib_b[b, w] = (cat == WIN_NURSERY)
    return wfood_b, wcatt_b, wcrib_b


def sample_native_stream_batch_v36(
    gen: SymbolicEcologyGeneratorV36,
    arm: str,
    seed: int,
    B: int = 8,
    T: int = 180,
) -> Dict[str, np.ndarray]:
    """100% unified native-stream batch constructed directly from `SymbolicEcologyGeneratorV36.generate_batch`:
    concatenates `B // 2` native `stage=0` streams (`K=6, nursery_rounds=1`) + `B - B // 2` native `stage=1`
    streams (`K=6, max_seq_len=2`) with ZERO hand-crafted toy micro-streams."""
    b_s0 = B // 2
    b_s1 = B - b_s0
    parts: List[Dict[str, np.ndarray]] = []
    stage_vals: List[int] = []
    if b_s0 > 0:
        parts.append(
            gen.generate_batch(
                "train", B=b_s0, T=T, stage=0, arm=arm, seed=seed, K=6, nursery_rounds=1,
            )
        )
        stage_vals.extend([0] * b_s0)
    if b_s1 > 0:
        parts.append(
            gen.generate_batch(
                "train", B=b_s1, T=T, stage=1, arm=arm, seed=seed + 1009, K=6, max_seq_len=2,
            )
        )
        stage_vals.extend([1] * b_s1)
    keys = ("u8", "spk", "win_id", "win_start", "win_tgt", "win_len", "win_trap", "win_cat", "perm_phon", "num_wins")
    out: Dict[str, np.ndarray] = {
        k: np.ascontiguousarray(np.concatenate([p[k] for p in parts], axis=0))
        for k in keys
    }
    out["stages"] = np.array(stage_vals, dtype=np.int32)
    return out


def _ste_blend(soft: torch.Tensor, hard: torch.Tensor, q_alpha: torch.Tensor, grad_src: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Pure-tensor zero-graph-break STE blend matching hard forward values bit-for-bit at `q_alpha >= 1.0`."""
    fwd = torch.where(q_alpha >= 1.0, hard, (1.0 - q_alpha) * soft + q_alpha * hard)
    src = soft if grad_src is None else grad_src
    return src + (fwd - src).detach()


def _forward_step_ste_core(
    c_w1: torch.Tensor,
    c_w2: torch.Tensor,
    l_w1: torch.Tensor,
    l_w2: torch.Tensor,
    pv_p: torch.Tensor,
    W_T: torch.Tensor,
    S1_T: torch.Tensor,
    S2_T: torch.Tensor,
    u: torch.Tensor,
    h: torch.Tensor,
    elig: torch.Tensor,
    elig_post: torch.Tensor,
    ca_dec: torch.Tensor,
    rate: torch.Tensor,
    g_inh: torch.Tensor,
    x_in: torch.Tensor,
    blood_dE: torch.Tensor,
    blood_E: torch.Tensor,
    eps_t: torch.Tensor,
    is_cort_mask: torch.Tensor,
    plastic_pair_mask: torch.Tensor,
    q_alpha: torch.Tensor,
    beta_hn: torch.Tensor,
    post_ca_cut: torch.Tensor,
) -> Tuple[torch.Tensor, ...]:
    """Compiled pure-tensor unified STE per-tick step (`q_alpha: 0.0 -> 1.0`).
    At `q_alpha = 1.0, post_ca_cut = 0.16`, forward values match C++17 hard physics 100% exactly!"""
    B, N = h.shape
    K = u.shape[-1]

    h_prev = h
    e_pre = (h_prev * h_prev).sum(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(e_pre + 1.0)

    el_raw = (ca_dec * elig + h_prev).clamp(0.0, 2.5)
    el_fwd = torch.where(el_raw < 0.04, torch.zeros_like(el_raw), el_raw)
    el_soft = el_raw * torch.sigmoid(25.0 * (el_raw - 0.04))
    elig_new = _ste_blend(el_soft, el_fwd, q_alpha)

    cur = torch.bmm(h_prev.unsqueeze(1), W_T).squeeze(1) * inv_rms

    ones = torch.ones_like(h)
    x_rest = torch.stack([
        cur, x_in, h_prev, rate,
        blood_dE.unsqueeze(1).expand(B, N),
        blood_E.unsqueeze(1).expand(B, N),
        ones,
    ], dim=-1)
    x_c = torch.cat([u, x_rest], dim=-1)
    a_c = F.silu(torch.matmul(x_c, c_w1.t()))
    o_c = torch.matmul(a_c, c_w2.t())

    leak_v = torch.sigmoid(o_c[..., :K])
    drv_v = o_c[..., K:2 * K]
    ob = 2 * K
    th = F.softplus(o_c[..., ob + 0])
    ns = torch.sigmoid(o_c[..., ob + 1])
    namp = 0.08 * ns * ns
    rdec = torch.sigmoid(o_c[..., ob + 2])
    dn = torch.tanh(o_c[..., ob + 4])
    cdec = 0.90 * torch.sigmoid(o_c[..., ob + 5])

    u0_raw = (1.0 - leak_v[..., 0]) * u[..., 0] + cur + x_in + drv_v[..., 0] + namp * eps_t
    if K > 1:
        uk_raw = (1.0 - leak_v[..., 1:]) * u[..., 1:] + drv_v[..., 1:]
        u_raw = torch.cat([u0_raw.unsqueeze(-1), uk_raw], dim=-1)
    else:
        u_raw = u0_raw.unsqueeze(-1)
    u_clamped = u_raw.clamp(-5.0, 5.0)
    u_new = u_raw + (u_clamped - u_raw).detach()
    un = u_new[..., 0]

    th_eff = torch.where(is_cort_mask, th + g_inh.unsqueeze(1), th)
    cort_gain = torch.where(is_cort_mask, 1.0 + g_inh.unsqueeze(1), torch.ones_like(th))
    hn_fwd = torch.where(un > th_eff, torch.tanh((un - th_eff) * cort_gain), torch.zeros_like(un))
    hn_soft = torch.tanh((F.softplus(beta_hn * (un - th_eff)) / beta_hn) * cort_gain)
    hn_leak = 5e-3 * (un - th_eff).clamp(max=0.0)
    hn = _ste_blend(hn_soft, hn_fwd, q_alpha, grad_src=hn_soft + hn_leak)

    n_hid_fire_hard = (hn_fwd[:, N_BND:] != 0.0).float().sum(dim=-1)
    n_hid_fire_soft = torch.sigmoid(beta_hn * (un[:, N_BND:] - th_eff[:, N_BND:])).sum(dim=-1)
    n_hid_fire_ste = _ste_blend(n_hid_fire_soft, n_hid_fire_hard, q_alpha)
    pv_k_star = 16.0 * torch.exp(pv_p[0].clamp(-4.0, 4.0))
    pv_eta = 0.12 * torch.sigmoid(pv_p[1])
    dg_inh = (pv_eta * torch.log((n_hid_fire_ste + 0.25 * pv_k_star) / (1.25 * pv_k_star))).clamp(-0.02, 0.35)
    g_inh_cand = (g_inh + dg_inh).clamp(0.0, 8.0)
    g_inh_new = torch.where(e_pre.squeeze(-1) > 0.0, g_inh_cand, g_inh)

    th_ca = th_eff * torch.sigmoid(-2.0 * dn)
    un_ex = un.abs() - th_ca
    pca_fwd = torch.where(un_ex > 0.0, torch.copysign(torch.tanh(un_ex.clamp(min=0.0)), un), torch.zeros_like(un))
    pca_pos = torch.tanh(F.softplus(beta_hn * (un - th_ca)) / beta_hn)
    pca_neg = torch.tanh(F.softplus(beta_hn * (-un - th_ca)) / beta_hn)
    pca_soft = pca_pos - pca_neg
    post_ca = _ste_blend(pca_soft, pca_fwd, q_alpha)

    ep_raw = (cdec * elig_post + post_ca).clamp(-2.5, 2.5)
    ep_abs = ep_raw.abs()
    ep_fwd = torch.where(ep_abs < post_ca_cut, torch.zeros_like(ep_raw), ep_raw)
    ep_soft = ep_raw * torch.sigmoid(25.0 * (ep_abs - post_ca_cut))
    ep_new = _ste_blend(ep_soft, ep_fwd, q_alpha)

    rate_new = rdec * rate + (1.0 - rdec) * hn

    e_elig_pre = (elig_new * elig_new).sum(dim=-1, keepdim=True)
    mup_dw_scale = torch.rsqrt(e_elig_pre + 1.0).unsqueeze(-1)

    pair_f = plastic_pair_mask.to(W_T.dtype)
    ep_scale = torch.tanh(2.5 * elig_new)
    coact_gate = (ep_scale.unsqueeze(2) * torch.tanh(2.5 * ep_new.abs().unsqueeze(1))) * pair_f
    tag_gate = torch.tanh(2.5 * S1_T.abs()) * pair_f
    active_gate = (coact_gate + tag_gate).clamp(0.0, 1.0)

    eval_mask_hard = (((elig_new.unsqueeze(2) > 1e-6) & (ep_new.abs().unsqueeze(1) > 1e-6)) | (S1_T.abs() > 1e-6)) & plastic_pair_mask
    plast_load_hard = eval_mask_hard.to(W_T.dtype).sum(dim=(1, 2)) / float(N)
    plast_load_soft = active_gate.sum(dim=(1, 2)) / float(N)
    plast_load = _ste_blend(plast_load_soft, plast_load_hard, q_alpha)

    x_pre = torch.stack([h_prev, elig_new], dim=-1)
    z_pre = torch.matmul(x_pre, l_w1[:, 0:2].t())
    x_post_dyn = torch.stack([hn, ep_new, un, cur, dn], dim=-1)
    z_post_dyn = torch.matmul(x_post_dyn, l_w1[:, 2:7].t())
    z_bde = (blood_dE.unsqueeze(-1) * l_w1[:, 10].unsqueeze(0)).unsqueeze(1).unsqueeze(2)

    w_e = l_w1[:, 7:10]
    b_e = l_w1[:, 11]
    zr = (
        W_T.unsqueeze(-1) * w_e[:, 0]
        + S1_T.unsqueeze(-1) * w_e[:, 1]
        + S2_T.unsqueeze(-1) * w_e[:, 2]
        + b_e
    )
    z = (
        zr
        + z_pre.unsqueeze(2)
        + ep_scale.unsqueeze(2).unsqueeze(-1) * z_post_dyn.unsqueeze(1)
        + z_bde
    )
    da = F.silu(z) - F.silu(zr)
    o_e = torch.matmul(da, l_w2.t())

    dw = active_gate * 4.0 * torch.tanh(o_e[..., 0])
    ds1 = coact_gate * 1.2 * torch.tanh(o_e[..., 1])
    ds2 = active_gate * 0.8 * torch.tanh(o_e[..., 2])

    W_raw = W_T + mup_dw_scale * dw
    W_clamped = W_raw.clamp(-4.0, 4.0)
    W_q = _quant_int8_torch(W_raw)
    W_new = _ste_blend(W_clamped, W_q, q_alpha, grad_src=W_raw)

    s1_raw = (0.965 * S1_T + ds1).clamp(-4.0, 4.0)
    s1_fwd = torch.where(s1_raw.abs() < 0.04, torch.zeros_like(s1_raw), s1_raw)
    s1_soft = s1_raw * torch.sigmoid(25.0 * (s1_raw.abs() - 0.04))
    S1_new = _ste_blend(s1_soft, s1_fwd, q_alpha)

    S2_raw = S2_T + ds2
    S2_clamped = S2_raw.clamp(-4.0, 4.0)
    S2_q = _quant_int8_torch(S2_raw)
    S2_new = _ste_blend(S2_clamped, S2_q, q_alpha, grad_src=S2_raw)

    mean_spk = hn.abs().mean(dim=-1)
    fire_frac_hard = (h_prev.abs() > 1e-6).float().sum(dim=-1) / float(N)
    fire_frac_soft = torch.tanh(10.0 * h_prev.abs()).sum(dim=-1) / float(N)
    fire_frac = _ste_blend(fire_frac_soft, fire_frac_hard, q_alpha)

    return (
        W_new, S1_new, S2_new, u_new, hn, elig_new, ep_new, cdec, rate_new,
        g_inh_new, cur, mean_spk, fire_frac, plast_load,
    )


_COMPILED_STEP_STE = torch.compile(_forward_step_ste_core, dynamic=False)


def _full_ecology_tick_core(
    c_w1: torch.Tensor,
    c_w2: torch.Tensor,
    l_w1: torch.Tensor,
    l_w2: torch.Tensor,
    pv_p: torch.Tensor,
    W_T: torch.Tensor,
    S1_T: torch.Tensor,
    S2_T: torch.Tensor,
    u: torch.Tensor,
    h: torch.Tensor,
    elig: torch.Tensor,
    elig_post: torch.Tensor,
    ca_dec: torch.Tensor,
    rate: torch.Tensor,
    g_inh: torch.Tensor,
    prev_a_in: torch.Tensor,
    pdE_in: torch.Tensor,
    E_loc: torch.Tensor,
    pwid_loc: torch.Tensor,
    curr_win_step: torch.Tensor,
    step_prog: torch.Tensor,
    step_intel: torch.Tensor,
    win_pending_gain: torch.Tensor,
    win_pending_loss: torch.Tensor,
    wid_now: torch.Tensor,
    in_win: torch.Tensor,
    safe_wid_now: torch.Tensor,
    L_now: torch.Tensor,
    is_unk: torch.Tensor,
    is_l1: torch.Tensor,
    is_crib: torch.Tensor,
    is_adult_l1: torch.Tensor,
    is_seq: torch.Tensor,
    tgt_m0_safe: torch.Tensor,
    E_food_now: torch.Tensor,
    c_att_now: torch.Tensor,
    is_win_end: torch.Tensor,
    x_base_t_step: torch.Tensor,
    u8_zero_step: torch.Tensor,
    eps_t_step: torch.Tensor,
    perm_coch_t: torch.Tensor,
    cos_m_t: torch.Tensor,
    sin_m_t: torch.Tensor,
    wtgt_m_all: torch.Tensor,
    b_arange: torch.Tensor,
    C_basal_t: torch.Tensor,
    C_spk_t: torch.Tensor,
    speak_th_t: torch.Tensor,
    c_hid_t: torch.Tensor,
    c_spk_t: torch.Tensor,
    c_ves_t: torch.Tensor,
    c_plt_t: torch.Tensor,
    is_cort_mask: torch.Tensor,
    plastic_pair_mask: torch.Tensor,
    q_alpha_t: torch.Tensor,
    beta_hn_t: torch.Tensor,
    post_ca_cut_t: torch.Tensor,
    hf_t: torch.Tensor,
    enable_self_hear: bool,
) -> Tuple[torch.Tensor, ...]:
    zeros_b = torch.zeros_like(step_prog)
    ones_b = torch.ones_like(step_prog)
    zeros_l = torch.zeros_like(curr_win_step)

    entered_new = in_win & (wid_now != pwid_loc)
    curr_win_step = torch.where(entered_new, zeros_l, curr_win_step)
    step_prog = torch.where(entered_new, zeros_b, step_prog)
    step_intel = torch.where(entered_new, zeros_b, step_intel)
    win_pending_gain = torch.where(entered_new, zeros_b, win_pending_gain)
    win_pending_loss = torch.where(entered_new, zeros_b, win_pending_loss)

    a_sum_prev = prev_a_in.sum(dim=-1)
    prop_0 = 0.35 * torch.tanh(a_sum_prev)
    prop_1 = 0.35 * (prev_a_in * cos_m_t).sum(dim=-1)
    prop_2 = 0.35 * (prev_a_in * sin_m_t).sum(dim=-1)
    prop_vec = torch.stack([prop_0, prop_1, prop_2], dim=-1)

    if enable_self_hear:
        y_air = torch.bmm(prev_a_in.unsqueeze(1), perm_coch_t).squeeze(1).clamp(max=1.5)
        coch_in = torch.where(u8_zero_step, y_air, x_base_t_step[:, :N_COCH])
    else:
        coch_in = x_base_t_step[:, :N_COCH]

    x_t = torch.cat([
        coch_in,
        x_base_t_step[:, OFF_PHON:OFF_PROP],
        prop_vec,
        x_base_t_step[:, IDX_GLOT:],
    ], dim=-1)

    bde_t = torch.tanh(pdE_in * 0.1)
    be_raw = (E_loc - 100.0) / 100.0
    be_t = be_raw + (be_raw.clamp(-1.0, 2.0) - be_raw).detach()

    (W_T, S1_T, S2_T, u, h, elig, elig_post, ca_dec, rate,
     g_inh, _cur_t, mspk, ffrac, pload) = _forward_step_ste_core(
        c_w1, c_w2, l_w1, l_w2, pv_p,
        W_T, S1_T, S2_T, u, h, elig, elig_post, ca_dec, rate, g_inh,
        x_t, bde_t, be_t, eps_t_step, is_cort_mask, plastic_pair_mask,
        q_alpha_t, beta_hn_t, post_ca_cut_t,
    )

    can_speak_t = u8_zero_step | in_win.unsqueeze(1)
    u_phon = u[:, OFF_PHON:OFF_PHON + N_PHON, 0]
    glot_gain = F.relu(1.0 + h[:, IDX_GLOT:IDX_GLOT + 1])
    u_ex_soft = F.softplus(beta_hn_t * (u_phon - speak_th_t)) / beta_hn_t
    a_soft = torch.tanh(u_ex_soft * glot_gain)
    a_leak = 5e-3 * (u_phon - speak_th_t).clamp(max=0.0)
    a_hard = torch.where(
        u_phon > speak_th_t,
        torch.tanh((u_phon - speak_th_t) * glot_gain),
        torch.zeros_like(u_phon),
    )
    a_raw = _ste_blend(a_soft, a_hard, q_alpha_t, grad_src=a_soft + a_leak)
    raw_a_chord = torch.where(can_speak_t, a_raw, torch.zeros_like(a_raw))
    raw_a_sum = raw_a_chord.sum(dim=-1)
    bus_scale = torch.where(raw_a_sum > 1.0, 1.0 / raw_a_sum.clamp(min=1.0), ones_b)
    a_chord = raw_a_chord * bus_scale.unsqueeze(-1)
    a_sum = raw_a_sum * bus_scale

    step_atp = c_hid_t * hf_t + c_spk_t * mspk + c_ves_t * ffrac + c_plt_t * pload

    rem = (1.0 - step_prog).clamp(min=0.0)
    rem_open = rem > 1e-6
    has_act = a_sum > 1e-8
    safe_a_sum = a_sum.clamp(min=1e-8)
    du_any = torch.where(rem_open & has_act, torch.minimum(rem, a_sum), zeros_b)

    loss_unk = torch.where(
        rem_open,
        c_att_now * du_any,
        torch.where(a_sum > 0.0, 0.25 * c_att_now * a_sum, zeros_b),
    )
    step_prog_unk = torch.where(rem_open & has_act, step_prog + du_any, step_prog)

    a_hit_1 = torch.where(is_l1, a_chord[b_arange, tgt_m0_safe], zeros_b)
    du_hit_1 = torch.where(rem_open & has_act, du_any * (a_hit_1 / safe_a_sum), zeros_b)
    du_off_1 = du_any - du_hit_1
    gain_1 = torch.where(is_l1 & rem_open, E_food_now * du_hit_1, zeros_b)
    loss_1_adult = torch.where(
        rem_open,
        c_att_now * du_off_1,
        torch.where(a_sum > 0.0, 0.25 * c_att_now * a_sum, zeros_b),
    )
    loss_1 = torch.where(is_crib, zeros_b, loss_1_adult)
    step_prog_1 = torch.where(rem_open & has_act, step_prog + du_any, step_prog)
    step_intel_1 = torch.where(rem_open & has_act, step_intel + du_hit_1, step_intel)

    seq_open = is_seq & (curr_win_step < L_now)
    tgt_s = wtgt_m_all[b_arange, safe_wid_now, curr_win_step.clamp(min=0, max=MAX_SEQ_LEN - 1)]
    a_hit_s = torch.where(seq_open & (tgt_s >= 0), a_chord[b_arange, tgt_s.clamp(min=0)], zeros_b)
    du_s = torch.where(seq_open & rem_open & has_act, du_any, zeros_b)
    du_hit_s = torch.where(seq_open & rem_open & has_act, du_s * (a_hit_s / safe_a_sum), zeros_b)
    du_off_s = du_s - du_hit_s
    prog_after_s = step_prog + du_s
    intel_after_s = step_intel + du_hit_s
    slot_filled = seq_open & rem_open & has_act & (prog_after_s >= 1.0 - 1e-6)
    step_pass = slot_filled & (intel_after_s >= 0.50)
    step_fail = slot_filled & (~step_pass)
    next_win_step = torch.where(step_pass, curr_win_step + 1, curr_win_step)
    step_prog_seq_after = torch.where(
        step_pass,
        zeros_b,
        torch.where(step_fail, ones_b, torch.where(seq_open & rem_open & has_act, prog_after_s, step_prog)),
    )
    step_intel_seq_after = torch.where(
        step_pass,
        zeros_b,
        torch.where(seq_open & rem_open & has_act, intel_after_s, step_intel),
    )
    seq_total_food = torch.where(L_now == 2, 3.2 * E_food_now, 6.0 * E_food_now)
    hard_seq_gain = torch.where(step_pass & (next_win_step == L_now), seq_total_food, zeros_b)
    soft_seq_gain = torch.where(seq_open & rem_open, (seq_total_food / L_now.float().clamp(min=1.0)) * du_hit_s, zeros_b)
    seq_tick_gain = _ste_blend(soft_seq_gain, hard_seq_gain, q_alpha_t)
    seq_tick_loss = torch.where(
        seq_open & rem_open,
        c_att_now * du_off_s,
        torch.where(a_sum > 0.0, 0.25 * c_att_now * a_sum, zeros_b),
    )

    tick_gain = torch.where(is_l1, gain_1, torch.where(is_seq, seq_tick_gain, zeros_b))
    tick_loss = torch.where(
        is_l1, loss_1, torch.where(is_seq, seq_tick_loss, torch.where(is_unk, loss_unk, zeros_b))
    )
    step_prog = torch.where(
        is_l1, step_prog_1, torch.where(is_seq, step_prog_seq_after, torch.where(is_unk, step_prog_unk, step_prog))
    )
    step_intel = torch.where(
        is_l1, step_intel_1, torch.where(is_seq, step_intel_seq_after, step_intel)
    )
    curr_win_step = torch.where(is_seq, next_win_step, curr_win_step)

    win_pending_gain = torch.where(in_win, win_pending_gain + tick_gain, win_pending_gain)
    win_pending_loss = torch.where(in_win, win_pending_loss + tick_loss, win_pending_loss)
    R_gain_settled = torch.where(is_win_end, win_pending_gain, zeros_b)
    R_loss_settled = torch.where(is_win_end, win_pending_loss, zeros_b)
    win_pending_gain = torch.where(is_win_end, zeros_b, win_pending_gain)
    win_pending_loss = torch.where(is_win_end, zeros_b, win_pending_loss)

    spk_cost = C_spk_t * raw_a_sum
    dE = R_gain_settled - R_loss_settled - C_basal_t - step_atp - spk_cost
    E_raw = E_loc + dE
    E_next = E_raw + (E_raw.clamp(min=0.0, max=300.0) - E_raw).detach()

    is_adult_eval = is_adult_l1 | seq_open
    a_hit_eval = torch.where(is_adult_l1, a_hit_1, torch.where(seq_open, a_hit_s, zeros_b)).detach()
    a_tot_eval = torch.where(is_adult_eval, a_sum, zeros_b).detach()

    return (
        W_T, S1_T, S2_T, u, h, elig, elig_post, ca_dec, rate, g_inh,
        a_chord, dE, E_next, curr_win_step, step_prog, step_intel,
        win_pending_gain, win_pending_loss, a_hit_eval.sum(), a_tot_eval.sum(),
    )


_COMPILED_FULL_TICK_V36 = torch.compile(_full_ecology_tick_core, dynamic=False)


class Pure2CellDNAv36(nn.Module):
    def __init__(self, hc: int = 16, hl: int = 16, init_flat: Optional[np.ndarray] = None, u_dim: int = 4):
        super().__init__()
        self.hc = int(hc)
        self.hl = int(hl)
        self.u_dim = int(u_dim)
        self.c_in = 7 + self.u_dim
        self.c_out = 6 + 2 * self.u_dim
        if init_flat is None:
            init_flat = init_decrutched_dna(hc, hl, np.random.default_rng(101), u_dim=self.u_dim)
        self.c_w1 = nn.Parameter(torch.empty(hc, self.c_in))
        self.c_w2 = nn.Parameter(torch.empty(self.c_out, hc))
        self.l_w1 = nn.Parameter(torch.empty(hl, 12))
        self.l_w2 = nn.Parameter(torch.empty(3, hl))
        self.pv_p = nn.Parameter(torch.empty(2))
        self.dev_p = nn.Parameter(torch.empty(4))
        self.load_flat_np(init_flat)

    @torch.no_grad()
    def load_flat_np(self, raw: np.ndarray) -> None:
        raw = np.asarray(raw, dtype=np.float32).reshape(-1)
        hc, hl = self.hc, self.hl
        off = 0
        self.c_w1.copy_(torch.from_numpy(raw[off:off + hc * self.c_in].reshape(hc, self.c_in)))
        off += hc * self.c_in
        self.c_w2.copy_(torch.from_numpy(raw[off:off + self.c_out * hc].reshape(self.c_out, hc)))
        off += self.c_out * hc
        self.l_w1.copy_(torch.from_numpy(raw[off:off + hl * 12].reshape(hl, 12)))
        off += hl * 12
        self.l_w2.copy_(torch.from_numpy(raw[off:off + 3 * hl].reshape(3, hl)))
        off += 3 * hl
        self.pv_p.copy_(torch.from_numpy(raw[off:off + 2]))
        off += 2
        self.dev_p.copy_(torch.from_numpy(raw[off:off + 4]))

    @torch.no_grad()
    def export_flat_np(self) -> np.ndarray:
        return np.concatenate([
            self.c_w1.detach().cpu().numpy().reshape(-1),
            self.c_w2.detach().cpu().numpy().reshape(-1),
            self.l_w1.detach().cpu().numpy().reshape(-1),
            self.l_w2.detach().cpu().numpy().reshape(-1),
            self.pv_p.detach().cpu().numpy().reshape(-1),
            self.dev_p.detach().cpu().numpy().reshape(-1),
        ]).astype(np.float32)

    def build_birth_tensors_torch(
        self,
        raw_traits: Dict[str, np.ndarray],
        N: int,
        device: torch.device,
        use_ste: bool = True,
        q_alpha: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable evolved morphogenesis birth wiring (exact int8 parity at q_alpha=1.0)."""
        z_cell = torch.from_numpy(raw_traits["z_cell"]).to(device)
        g_coch = torch.from_numpy(raw_traits["g_coch"]).to(device)
        g_spk = torch.from_numpy(raw_traits["g_spk"]).to(device)
        u_cc = torch.from_numpy(raw_traits["u_cc"]).to(device)
        g_cc = torch.from_numpy(raw_traits["g_cc"]).to(device)
        u_cm = torch.from_numpy(raw_traits["u_cm"]).to(device)
        g_cm = torch.from_numpy(raw_traits["g_cm"]).to(device)

        B, n_hid = z_cell.shape
        W0 = torch.zeros((B, N, N), device=device, dtype=torch.float32)
        S2_0 = torch.zeros((B, N, N), device=device, dtype=torch.float32)
        if n_hid <= 0:
            return W0, S2_0

        sens_th = self.dev_p[0].clamp(-3.0, 3.0)
        if use_ste:
            sens_th = self.dev_p[0] + (sens_th - self.dev_p[0]).detach()
        sens_sig = F.softplus(self.dev_p[1])
        sens_s2 = torch.sigmoid(self.dev_p[1])
        cc_p = 0.20 * torch.sigmoid(-self.dev_p[2])
        cc_sig = 0.5 * torch.sigmoid(self.dev_p[3])

        m_sens_hard = (z_cell > sens_th).to(torch.float32)
        m_cc_hard = (u_cc < cc_p).to(torch.float32)
        m_cm_hard = (u_cm < cc_p).to(torch.float32)
        pb_t = torch.tensor(PLASTIC_BND_IDX, device=device, dtype=torch.long)

        if use_ste:
            m_sens_soft = torch.sigmoid(4.0 * (z_cell - sens_th))
            m_sens = (1.0 - q_alpha) * m_sens_soft + q_alpha * (m_sens_soft + (m_sens_hard - m_sens_soft).detach())
            m_cc_soft = torch.sigmoid(18.0 * (cc_p - u_cc)) * (u_cc < 1.5).to(torch.float32)
            m_cc = (1.0 - q_alpha) * m_cc_soft + q_alpha * (m_cc_soft + (m_cc_hard - m_cc_soft).detach())
            m_cm_soft = torch.sigmoid(18.0 * (cc_p - u_cm)) * (u_cm < 1.5).to(torch.float32)
            m_cm = (1.0 - q_alpha) * m_cm_soft + q_alpha * (m_cm_soft + (m_cm_hard - m_cm_soft).detach())

            w_coch_raw = sens_sig * g_coch * m_sens.unsqueeze(1)
            w_spk_raw = sens_sig * g_spk * m_sens.unsqueeze(1)
            w_cc_raw = cc_sig * g_cc * m_cc
            w_cm_raw = cc_sig * g_cm * m_cm
            s2_sens_raw = sens_s2 * m_sens.unsqueeze(1)

            def _qat(x: torch.Tensor) -> torch.Tensor:
                xq = _quant_int8_torch(x)
                xc = x.clamp(-4.0, 4.0)
                return (1.0 - q_alpha) * (x + (xc - x).detach()) + q_alpha * (x + (xq - x).detach())

            W0 = W0.clone()
            S2_0 = S2_0.clone()
            W0[:, :N_COCH, N_BND:] = _qat(w_coch_raw)
            W0[:, OFF_SPK:OFF_SPK + N_SPK, N_BND:] = _qat(w_spk_raw)
            W0[:, N_BND:, N_BND:] = _qat(w_cc_raw)
            W0[:, N_BND:, pb_t] = _qat(w_cm_raw)
            S2_0[:, :N_COCH, N_BND:] = _qat(s2_sens_raw.expand(B, N_COCH, n_hid))
            S2_0[:, OFF_SPK:OFF_SPK + N_SPK, N_BND:] = _qat(s2_sens_raw.expand(B, N_SPK, n_hid))
        else:
            W0[:, :N_COCH, N_BND:] = _quant_int8_torch(sens_sig * g_coch) * m_sens_hard.unsqueeze(1)
            W0[:, OFF_SPK:OFF_SPK + N_SPK, N_BND:] = _quant_int8_torch(sens_sig * g_spk) * m_sens_hard.unsqueeze(1)
            W0[:, N_BND:, N_BND:] = _quant_int8_torch(cc_sig * g_cc) * m_cc_hard
            W0[:, N_BND:, pb_t] = _quant_int8_torch(cc_sig * g_cm) * m_cm_hard
            s2_q = _quant_int8_torch(sens_s2) * m_sens_hard.unsqueeze(1)
            S2_0[:, :N_COCH, N_BND:] = s2_q.expand(B, N_COCH, n_hid)
            S2_0[:, OFF_SPK:OFF_SPK + N_SPK, N_BND:] = s2_q.expand(B, N_SPK, n_hid)

        return W0, S2_0


class _StateGradClip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, max_norm: float, gamma: float = 1.0):
        ctx.max_norm = float(max_norm)
        ctx.gamma = float(gamma)
        return x

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        if g is None:
            return None, None, None
        g = torch.nan_to_num(g, nan=0.0, posinf=ctx.max_norm, neginf=-ctx.max_norm)
        if ctx.gamma < 1.0:
            g = g * ctx.gamma
        if g.ndim >= 2:
            g_flat = g.reshape(g.shape[0], -1)
            gn = g_flat.norm(dim=1).view([-1] + [1] * (g.ndim - 1))
        else:
            gn = g.abs()
        scale = torch.clamp(ctx.max_norm / (gn + 1e-8), max=1.0)
        return g * scale, None, None


def _clip_state_grad(x: torch.Tensor, max_norm: float = 0.65, gamma: float = 0.92) -> torch.Tensor:
    return _StateGradClip.apply(x, max_norm, gamma)


def make_plastic_pair_mask(N: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(N, device=device)
    is_plast_post = (idx >= OFF_PHON) & ~((idx >= OFF_SPK) & (idx < IDX_GLOT))
    not_diag = ~torch.eye(N, dtype=torch.bool, device=device)
    return (is_plast_post[None, :] & not_diag).unsqueeze(0)


def make_is_cort_mask(N: int, device: torch.device) -> torch.Tensor:
    return (torch.arange(N, device=device) >= N_BND).unsqueeze(0)


def rollout_exact_parity_torch(
    dna_np: np.ndarray,
    hc: int,
    hl: int,
    n_max: int,
    n_init_hid: int,
    stage: int,
    base_seed: int,
    batch: Dict[str, np.ndarray],
    device: torch.device,
    ramp: float = 1.0,
    u_dim: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    assert n_init_hid == n_max - N_BND, "Parity rollout assumes all N_max nodes awake"
    B, T = batch["u8"].shape
    N = n_max
    cfg = stage_energy_params_py(stage, ramp)
    traits = build_birth_raw_np(B, N, T, base_seed)

    model = Pure2CellDNAv36(hc, hl, init_flat=dna_np, u_dim=u_dim).to(device)
    with torch.no_grad():
        W_T, S2_T = model.build_birth_tensors_torch(traits, N, device, use_ste=True, q_alpha=1.0)
    W_init = W_T.clone()
    S1_T = torch.zeros_like(W_T)
    u = torch.zeros(B, N, u_dim, device=device)
    h = torch.zeros(B, N, device=device)
    elig = torch.zeros(B, N, device=device)
    elig_post = torch.zeros(B, N, device=device)
    ca_dec = torch.full((B, N), 0.45, device=device)
    rate = torch.zeros(B, N, device=device)
    g_inh = torch.zeros(B, device=device)

    is_cort_mask = make_is_cort_mask(N, device)
    pair_mask = make_plastic_pair_mask(N, device)

    u8_b = batch["u8"]
    spk_b = batch["spk"]
    wid_b = batch["win_id"]
    wtgt_b = batch["win_tgt"]
    wlen_b = batch["win_len"]
    wcat_b = batch["win_cat"]
    perm_b = batch["perm_phon"]
    nw_b = batch["num_wins"]

    inv_perm_b = np.zeros((B, N_PHON), dtype=np.int32)
    for b in range(B):
        for m in range(N_PHON):
            inv_perm_b[b, int(perm_b[b, m])] = m

    cos_m = np.cos(0.7853981633974483 * np.arange(N_PHON, dtype=np.float64))
    sin_m = np.sin(0.7853981633974483 * np.arange(N_PHON, dtype=np.float64))
    E = np.full(B, cfg["E_init"], dtype=np.float64)
    cum_net_E = np.zeros(B, dtype=np.float64)
    repro = np.zeros(B, dtype=np.int32)
    ticks_alive = np.zeros(B, dtype=np.int32)
    alive_org = np.ones(B, dtype=bool)
    prev_dE = np.zeros(B, dtype=np.float64)
    prev_a = np.zeros((B, N_PHON), dtype=np.float64)
    last_seen_win = np.full(B, -1, dtype=np.int32)
    curr_win_step = np.zeros(B, dtype=np.int32)
    step_prog = np.zeros(B, dtype=np.float64)
    step_intel = np.zeros(B, dtype=np.float64)
    win_pending_gain = np.zeros(B, dtype=np.float64)
    win_pending_loss = np.zeros(B, dtype=np.float64)

    eps_t_all = torch.from_numpy(traits["eps"]).to(device)
    q_one_t = torch.tensor(1.0, device=device, dtype=torch.float32)
    beta_ref_t = torch.tensor(8.0, device=device, dtype=torch.float32)
    cut_ref_t = torch.tensor(0.16, device=device, dtype=torch.float32)
    hf = 1.0 if (N - N_BND) > 0 else 0.0

    with torch.no_grad():
        for t in range(T):
            if not np.any(alive_org):
                break
            x_np = np.zeros((B, N), dtype=np.float32)
            for b in range(B):
                if not alive_org[b]:
                    continue
                wid = int(wid_b[b, t])
                in_win = (0 <= wid < int(nw_b[b]))
                if wid != last_seen_win[b]:
                    if in_win:
                        curr_win_step[b] = 0
                        step_prog[b] = 0.0
                        step_intel[b] = 0.0
                        win_pending_gain[b] = 0.0
                        win_pending_loss[b] = 0.0
                    last_seen_win[b] = wid
                u8_val = int(u8_b[b, t])
                if u8_val != 0:
                    x_np[b, :N_COCH] = COCH_LUT_NP[u8_val]
                else:
                    y_air = np.zeros(N_COCH, dtype=np.float64)
                    for m in range(N_PHON):
                        am = prev_a[b, m]
                        if am > 0.0:
                            y_air += am * ACT_COCH_LUT_NP[int(perm_b[b, m])]
                    x_np[b, :N_COCH] = np.minimum(1.5, y_air).astype(np.float32)
                if (not in_win) and u8_val != 0:
                    act_in = int(ACT_BYTE_TO_IDX[u8_val])
                    if act_in >= 0:
                        x_np[b, OFF_PHON + int(inv_perm_b[b, act_in])] = 1.0
                x_np[b, OFF_SPK:OFF_SPK + N_SPK] = spk_b[b, t, :]
                a_sum_p = float(prev_a[b].sum())
                x_np[b, OFF_PROP + 0] = 0.35 * math.tanh(a_sum_p)
                x_np[b, OFF_PROP + 1] = 0.35 * float(np.dot(prev_a[b], cos_m))
                x_np[b, OFF_PROP + 2] = 0.35 * float(np.dot(prev_a[b], sin_m))

            bde_t = torch.from_numpy(np.tanh(prev_dE * 0.1).astype(np.float32)).to(device)
            be_t = torch.from_numpy(np.clip((E - cfg["E_init"]) / cfg["E_init"], -1.0, 2.0).astype(np.float32)).to(device)
            x_t = torch.from_numpy(x_np).to(device)

            (W_new, S1_new, S2_new, u_n, h_n, el_n, ep_n, cd_n, rt_n,
             ginh_n, cur_t, mspk, ffrac, pload) = _COMPILED_STEP_STE(
                model.c_w1, model.c_w2, model.l_w1, model.l_w2, model.pv_p,
                W_T, S1_T, S2_T, u, h, elig, elig_post, ca_dec, rate, g_inh,
                x_t, bde_t, be_t, eps_t_all[:, t, :], is_cort_mask, pair_mask,
                q_one_t, beta_ref_t, cut_ref_t,
            )

            amask = torch.from_numpy(alive_org).to(device)
            W_T = torch.where(amask[:, None, None], W_new, W_T)
            S1_T = torch.where(amask[:, None, None], S1_new, S1_T)
            S2_T = torch.where(amask[:, None, None], S2_new, S2_T)
            u = torch.where(amask[:, None, None], u_n, u)
            h = torch.where(amask[:, None], h_n, h)
            elig = torch.where(amask[:, None], el_n, elig)
            elig_post = torch.where(amask[:, None], ep_n, elig_post)
            ca_dec = torch.where(amask[:, None], cd_n, ca_dec)
            rate = torch.where(amask[:, None], rt_n, rate)
            g_inh = torch.where(amask, ginh_n, g_inh)

            glot = np.maximum(0.0, 1.0 + h[:, IDX_GLOT].cpu().numpy().astype(np.float64))
            u_phon = u[:, OFF_PHON:OFF_PHON + N_PHON, 0].cpu().numpy().astype(np.float64)
            speak_th = float(cfg["speak_th"])
            in_win_now = (wid_b[:, t] >= 0) & (wid_b[:, t] < nw_b)
            can_spk_now = (u8_b[:, t] == 0) | in_win_now
            a_raw_np = np.where(u_phon > speak_th, np.tanh((u_phon - speak_th) * glot[:, None]), 0.0)
            raw_a_now = np.where(can_spk_now[:, None], a_raw_np, 0.0)
            raw_a_sum_now = raw_a_now.sum(axis=1)
            bus_scale_now = np.where(
                (stage != STAGE_LEGACY_V16) & (raw_a_sum_now > 1.0),
                1.0 / np.maximum(1.0, raw_a_sum_now),
                1.0,
            )
            a_now = raw_a_now * bus_scale_now[:, None]
            a_sum_now = raw_a_sum_now * bus_scale_now
            mspk_np = mspk.cpu().numpy()
            ffrac_np = ffrac.cpu().numpy()
            pload_np = pload.cpu().numpy()

            for b in range(B):
                if not alive_org[b]:
                    continue
                prev_a[b] = a_now[b]
                raw_a_sum = float(raw_a_sum_now[b])
                a_sum = float(a_sum_now[b])
                wid = int(wid_b[b, t])
                in_win = (0 <= wid < int(nw_b[b]))
                R_gain = 0.0
                R_loss = 0.0
                if in_win:
                    L = int(wlen_b[b, wid])
                    cat = int(wcat_b[b, wid])
                    tick_gain = 0.0
                    tick_loss = 0.0
                    c_att = _attempt_cost_py(cfg, cat, L, stage)
                    if L == 0:
                        rem = 1.0 - step_prog[b]
                        if rem > 1e-6:
                            if a_sum > 1e-8:
                                du = min(rem, a_sum)
                                step_prog[b] += du
                                tick_loss = c_att * du
                        elif a_sum > 0.0:
                            tick_loss = 0.25 * c_att * a_sum
                    elif L == 1:
                        tgt_g = int(wtgt_b[b, wid, 0])
                        m_star = int(inv_perm_b[b, tgt_g]) if 0 <= tgt_g < N_PHON else -1
                        a_hit = float(a_now[b, m_star]) if m_star >= 0 else 0.0
                        e_win = _food_for_cat_py(cfg, cat)
                        rem = 1.0 - step_prog[b]
                        if rem > 1e-6:
                            if a_sum > 1e-8:
                                du = min(rem, a_sum)
                                step_prog[b] += du
                                du_hit = du * (a_hit / a_sum)
                                du_off = du - du_hit
                                step_intel[b] += du_hit
                                if cat == WIN_NURSERY:
                                    tick_gain = e_win * du_hit
                                    tick_loss = 0.0
                                else:
                                    tick_gain = e_win * du_hit
                                    tick_loss = c_att * du_off
                        elif a_sum > 0.0:
                            tick_loss = 0.0 if (cat == WIN_NURSERY) else (0.25 * c_att * a_sum)
                    else:
                        e_win = _food_for_cat_py(cfg, cat)
                        if curr_win_step[b] < L:
                            tgt_g = int(wtgt_b[b, wid, curr_win_step[b]])
                            m_star = int(inv_perm_b[b, tgt_g]) if 0 <= tgt_g < N_PHON else -1
                            a_hit = float(a_now[b, m_star]) if m_star >= 0 else 0.0
                            rem = 1.0 - step_prog[b]
                            if rem > 1e-6:
                                if a_sum > 1e-8:
                                    du = min(rem, a_sum)
                                    step_prog[b] += du
                                    du_hit = du * (a_hit / a_sum)
                                    du_off = du - du_hit
                                    step_intel[b] += du_hit
                                    tick_loss = c_att * du_off
                                    if step_prog[b] >= 1.0 - 1e-6:
                                        if step_intel[b] >= 0.50:
                                            curr_win_step[b] += 1
                                            step_prog[b] = 0.0
                                            step_intel[b] = 0.0
                                            if curr_win_step[b] == L:
                                                tick_gain = _seq_terminal_food_py(e_win, L)
                                        else:
                                            step_prog[b] = 1.0
                            elif a_sum > 0.0:
                                tick_loss = 0.25 * c_att * a_sum
                        elif a_sum > 0.0:
                            tick_loss = 0.25 * c_att * a_sum

                    win_pending_gain[b] += tick_gain
                    win_pending_loss[b] += tick_loss
                    is_win_end = (t + 1 == T) or (int(wid_b[b, t + 1]) != wid)
                    if is_win_end:
                        R_gain = win_pending_gain[b]
                        R_loss = win_pending_loss[b]
                        win_pending_gain[b] = 0.0
                        win_pending_loss[b] = 0.0

                step_atp = (
                    cfg["c_hid_maint"] * hf
                    + cfg["c_spike_atp"] * float(mspk_np[b])
                    + cfg["c_vesicle_atp"] * float(ffrac_np[b])
                    + cfg["c_plast_atp"] * float(pload_np[b])
                )
                spk_cost = cfg["C_speak_ATP"] * raw_a_sum
                dE = R_gain - R_loss - cfg["C_basal"] - step_atp - spk_cost
                E[b] += dE
                cum_net_E[b] += dE
                prev_dE[b] = dE
                ticks_alive[b] += 1
                while E[b] >= cfg["E_cap"]:
                    E[b] -= cfg["E_export"]
                    repro[b] += 1
                if E[b] <= 0.0:
                    E[b] = 0.0
                    alive_org[b] = False

    fitness = (cum_net_E + 25.0 * repro + 0.005 * ticks_alive).astype(np.float32)
    wl1 = (W_T - W_init).abs().sum(dim=(1, 2)).cpu().numpy().astype(np.float32)
    return fitness, wl1


def metabolic_meta_bptt_loss(
    model: Pure2CellDNAv36,
    batch: Dict[str, np.ndarray],
    N: int,
    base_seed: int,
    device: torch.device,
    q_alpha: float = 1.0,
    beta_hn: float = 8.0,
    post_ca_cut: float = 0.16,
    enable_self_hear: bool = True,
    stage: int = 1,
    toxin_scale: float = 1.0,
    atp_scale: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Zero-Knob Native-Stream Metabolic Meta-BPTT consuming `SymbolicEcologyGeneratorV36.generate_batch`
    keys directly (`u8, spk, win_id, win_tgt, win_len, win_cat, perm_phon`) with hard-locked
    `toxin_scale == 1.0` and `atp_scale == 1.0` (100% immutable v36 Actuator Bus Power Conservation,
    Attwell-Laughlin `c_hid_maint = 0.0`, Linear 1.0-Slot Impulse Settlement, and P0-1 Terminal Window
    Settlement). At `q_alpha = 1.0, post_ca_cut = 0.16`, forward energy matches C++17 `dfit < 1e-3`!"""
    if float(toxin_scale) != 1.0 or float(atp_scale) != 1.0:
        raise ValueError(
            f"StreamLM v36 Zero-Knob Contract violated: toxin_scale={toxin_scale}, atp_scale={atp_scale} (must be 1.0!)"
        )

    B, T = batch["u8"].shape
    traits = build_birth_raw_np(B, N, T, base_seed)
    W_T, S2_T = model.build_birth_tensors_torch(traits, N, device, use_ste=True, q_alpha=q_alpha)
    S1_T = torch.zeros_like(W_T)
    u = torch.zeros(B, N, model.u_dim, device=device)
    h = torch.zeros(B, N, device=device)
    elig = torch.zeros(B, N, device=device)
    elig_post = torch.zeros(B, N, device=device)
    ca_dec = torch.full((B, N), 0.45, device=device)
    rate = torch.zeros(B, N, device=device)
    g_inh = torch.zeros(B, device=device)

    z0 = 0.0 * model.c_w1[0, 0]
    if torch.is_grad_enabled():
        W_T = W_T + z0
        S1_T = S1_T + z0
        S2_T = S2_T + z0
        u = u + z0
        h = h + z0
        elig = elig + z0
        elig_post = elig_post + z0
        ca_dec = ca_dec + z0
        rate = rate + z0
        g_inh = g_inh + z0

    is_cort_mask = make_is_cort_mask(N, device)
    pair_mask = make_plastic_pair_mask(N, device)

    u8_b = batch["u8"]
    spk_b = batch["spk"]
    wid_b = batch["win_id"]
    wtgt_b = batch["win_tgt"]
    wlen_b = batch["win_len"]
    perm_b = batch["perm_phon"]
    stages_b = (
        np.asarray(batch["stages"], dtype=np.int32)
        if "stages" in batch
        else np.full(B, int(stage), dtype=np.int32)
    )
    wfood_b, wcatt_b, wcrib_b = _precompute_window_physics_v36(batch, stages_b)

    inv_perm_np = np.zeros((B, N_PHON), dtype=np.int64)
    for b in range(B):
        for m in range(N_PHON):
            inv_perm_np[b, int(perm_b[b, m])] = m
    wtgt_m_np = np.full((B, wtgt_b.shape[1], MAX_SEQ_LEN), -1, dtype=np.int64)
    for b in range(B):
        for w in range(wtgt_b.shape[1]):
            for s_i in range(MAX_SEQ_LEN):
                g = int(wtgt_b[b, w, s_i])
                if 0 <= g < N_PHON:
                    wtgt_m_np[b, w, s_i] = inv_perm_np[b, g]

    perm_coch_np = ACT_COCH_LUT_NP[perm_b.astype(np.int64)]  # [B, 8, 48]
    perm_coch_t = torch.from_numpy(perm_coch_np).to(device)

    # Reversible listening rehearsal ONLY outside open response windows (!in_win && u8 != 0);
    # strictly 0.0 motor clamp inside all open query-response windows and silence!
    x_base_np = np.zeros((B, T, N), dtype=np.float32)
    x_base_np[:, :, :N_COCH] = COCH_LUT_NP[u8_b]
    act_idx_b = ACT_BYTE_TO_IDX[u8_b]
    for b in range(B):
        for t_i in range(T):
            if wid_b[b, t_i] < 0 and act_idx_b[b, t_i] >= 0:
                x_base_np[b, t_i, OFF_PHON + inv_perm_np[b, act_idx_b[b, t_i]]] = 1.0
    x_base_np[:, :, OFF_SPK:OFF_SPK + N_SPK] = spk_b
    x_base_t = torch.from_numpy(x_base_np).to(device)
    u8_zero_t = torch.from_numpy(u8_b == 0).to(device)
    eps_all_t = torch.from_numpy(traits["eps"]).to(device)

    C_basal_v = np.zeros(B, dtype=np.float32)
    C_spk_v = np.zeros(B, dtype=np.float32)
    speak_th_v = np.zeros(B, dtype=np.float32)
    c_hid_v = np.zeros(B, dtype=np.float32)
    c_spk_v = np.zeros(B, dtype=np.float32)
    c_ves_v = np.zeros(B, dtype=np.float32)
    c_plt_v = np.zeros(B, dtype=np.float32)
    for b in range(B):
        c = stage_energy_params_py(int(stages_b[b]), 1.0)
        C_basal_v[b] = c["C_basal"]
        C_spk_v[b] = c["C_speak_ATP"]
        speak_th_v[b] = c["speak_th"]
        c_hid_v[b] = c["c_hid_maint"]
        c_spk_v[b] = c["c_spike_atp"]
        c_ves_v[b] = c["c_vesicle_atp"]
        c_plt_v[b] = c["c_plast_atp"]

    C_basal_t = torch.from_numpy(C_basal_v).to(device)
    C_spk_t = torch.from_numpy(C_spk_v).to(device)
    speak_th_t = torch.from_numpy(speak_th_v).to(device).unsqueeze(-1)
    c_hid_t = torch.from_numpy(c_hid_v).to(device)
    c_spk_t = torch.from_numpy(c_spk_v).to(device)
    c_ves_t = torch.from_numpy(c_ves_v).to(device)
    c_plt_t = torch.from_numpy(c_plt_v).to(device)

    wid_t_all = torch.from_numpy(wid_b.astype(np.int64)).to(device)
    wtgt_m_all = torch.from_numpy(wtgt_m_np).to(device)  # [B, max_wins, 3]
    wlen_t_all = torch.from_numpy(wlen_b.astype(np.int64)).to(device)  # [B, max_wins]
    wfood_t_all = torch.from_numpy(wfood_b.astype(np.float32)).to(device)
    wcatt_t_all = torch.from_numpy(wcatt_b.astype(np.float32)).to(device)
    wcrib_t_all = torch.from_numpy(wcrib_b).to(device)
    b_arange = torch.arange(B, device=device)

    ang = torch.arange(N_PHON, device=device, dtype=torch.float32) * 0.7853981633974483
    cos_m_t = torch.cos(ang)
    sin_m_t = torch.sin(ang)

    E_loc = torch.full((B,), 100.0, device=device) + z0
    pdE_loc = torch.zeros(B, device=device) + z0
    prev_a = torch.zeros(B, N_PHON, device=device) + z0
    pwid_loc = torch.full((B,), -1, dtype=torch.long, device=device)
    curr_win_step = torch.zeros(B, dtype=torch.long, device=device)
    step_prog = torch.zeros(B, device=device)
    step_intel = torch.zeros(B, device=device)
    win_pending_gain = torch.zeros(B, device=device)
    win_pending_loss = torch.zeros(B, device=device)

    total_surr_energy = torch.zeros(B, device=device)
    adult_hit_sum_t = torch.zeros((), device=device, dtype=torch.float32)
    adult_tot_sum_t = torch.zeros((), device=device, dtype=torch.float32)

    q_alpha_t = torch.tensor(float(q_alpha), device=device, dtype=torch.float32)
    beta_hn_t = torch.tensor(float(beta_hn), device=device, dtype=torch.float32)
    post_ca_cut_t = torch.tensor(float(post_ca_cut), device=device, dtype=torch.float32)
    hf_t = torch.tensor(1.0 if (N - N_BND) > 0 else 0.0, device=device, dtype=torch.float32)

    # Precompute static per-tick window metadata tensors once before the T-step loop (0 per-tick syncs!)
    in_win_all = wid_t_all >= 0
    safe_wid_all = wid_t_all.clamp(min=0)
    b_idx_2d = b_arange.unsqueeze(1).expand(B, T)
    L_t_all = torch.where(in_win_all, wlen_t_all[b_idx_2d, safe_wid_all], torch.zeros_like(wid_t_all))
    is_unk_all = in_win_all & (L_t_all == 0)
    is_l1_all = in_win_all & (L_t_all == 1)
    is_crib_all = is_l1_all & wcrib_t_all[b_idx_2d, safe_wid_all]
    is_adult_l1_all = is_l1_all & (~is_crib_all)
    is_seq_all = in_win_all & (L_t_all >= 2)
    tgt_m0_safe_all = wtgt_m_all[b_idx_2d, safe_wid_all, 0].clamp(min=0)
    E_food_t_all = wfood_t_all[b_idx_2d, safe_wid_all]
    c_att_t_all = wcatt_t_all[b_idx_2d, safe_wid_all]
    is_win_end_all = torch.empty_like(in_win_all)
    if T > 1:
        is_win_end_all[:, :-1] = in_win_all[:, :-1] & (wid_t_all[:, 1:] != wid_t_all[:, :-1])
    is_win_end_all[:, -1] = in_win_all[:, -1]

    for t in range(T):
        # Two-timescale backward spectral damping (0.000e+00 forward drift):
        #   - Slow synaptic/energy states (gamma_syn = 0.995)
        #   - Fast recurrent/vocal states (gamma_fast = 0.92, max_norm = 0.65)
        W_T = _clip_state_grad(W_T, 0.12, 0.995)
        S1_T = _clip_state_grad(S1_T, 0.20, 0.995)
        S2_T = _clip_state_grad(S2_T, 0.20, 0.995)
        u = _clip_state_grad(u, 0.65, 0.92)
        h = _clip_state_grad(h, 0.65, 0.92)
        elig = _clip_state_grad(elig, 0.65, 0.92)
        elig_post = _clip_state_grad(elig_post, 0.65, 0.92)
        ca_dec = _clip_state_grad(ca_dec, 0.65, 0.92)
        rate = _clip_state_grad(rate, 0.65, 0.92)
        g_inh = _clip_state_grad(g_inh, 0.65, 0.92)
        prev_a_in = _clip_state_grad(prev_a, 0.65, 0.92)
        pdE_in = _clip_state_grad(pdE_loc, 0.65, 0.92)

        (W_T, S1_T, S2_T, u, h, elig, elig_post, ca_dec, rate, g_inh,
         prev_a, dE, E_next, curr_win_step, step_prog, step_intel,
         win_pending_gain, win_pending_loss, hit_t, tot_t) = _COMPILED_FULL_TICK_V36(
            model.c_w1, model.c_w2, model.l_w1, model.l_w2, model.pv_p,
            W_T, S1_T, S2_T, u, h, elig, elig_post, ca_dec, rate, g_inh,
            prev_a_in, pdE_in, E_loc, pwid_loc, curr_win_step, step_prog, step_intel,
            win_pending_gain, win_pending_loss,
            wid_t_all[:, t], in_win_all[:, t], safe_wid_all[:, t], L_t_all[:, t],
            is_unk_all[:, t], is_l1_all[:, t], is_crib_all[:, t], is_adult_l1_all[:, t],
            is_seq_all[:, t], tgt_m0_safe_all[:, t], E_food_t_all[:, t], c_att_t_all[:, t],
            is_win_end_all[:, t], x_base_t[:, t, :], u8_zero_t[:, t:t + 1], eps_all_t[:, t, :],
            perm_coch_t, cos_m_t, sin_m_t, wtgt_m_all, b_arange,
            C_basal_t, C_spk_t, speak_th_t, c_hid_t, c_spk_t, c_ves_t, c_plt_t,
            is_cort_mask, pair_mask, q_alpha_t, beta_hn_t, post_ca_cut_t, hf_t,
            enable_self_hear,
        )
        pwid_loc = wid_t_all[:, t]
        total_surr_energy = total_surr_energy + dE
        pdE_loc = dE
        E_loc = _clip_state_grad(E_next, 1.0, 0.995)
        adult_hit_sum_t = adult_hit_sum_t + hit_t
        adult_tot_sum_t = adult_tot_sum_t + tot_t

    mean_ret = total_surr_energy.mean()
    loss = -mean_ret / 100.0
    adult_hit_sum = float(adult_hit_sum_t.item())
    adult_tot_sum = float(adult_tot_sum_t.item())
    info: Dict[str, Any] = {
        "surr_E_all": float(mean_ret.detach().item()),
        "cum_net_energy_per_stream": total_surr_energy.detach().cpu().numpy().astype(np.float32),
        "chord_dom": float(adult_hit_sum / max(1e-6, adult_tot_sum)),
    }
    return loss, info


def verify_torch_vs_cpp_parity(
    libs: Dict[str, Any],
    gen: SymbolicEcologyGeneratorV36,
    hc: int = 16,
    hl: int = 16,
    device: Optional[torch.device] = None,
    u_dim: int = 4,
) -> Dict[str, float]:
    """Verify BOTH `_COMPILED_STEP_STE(q_alpha=1.0)` AND `metabolic_meta_bptt_loss(q_alpha=1.0,
    toxin_scale=1.0, atp_scale=1.0)` directly on `SymbolicEcologyGeneratorV36.generate_batch` against C++17!"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(772522)
    dna = init_decrutched_dna(hc, hl, rng, weight_std=0.22, u_dim=u_dim)
    batch_l0 = gen.generate_batch("validation", B=4, T=400, stage=0, arm="C", seed=772530, K=16)
    batch_l1 = gen.generate_batch("validation", B=4, T=400, stage=1, arm="C", seed=772531, K=16)
    batch_l5 = gen.generate_batch("validation", B=4, T=400, stage=5, arm="C", seed=772535, K=16)
    found_active = False
    for _ in range(64):
        r_test = eval_pop_on_batch_v36(libs["cpu32"], dna, hc, hl, 128, 64, 5, 552522, batch_l5, mitosis_on=False)
        if 15.0 <= float(r_test["weight_l1_delta"].mean()) <= 5000.0:
            found_active = True
            break
        dna = init_decrutched_dna(hc, hl, rng, weight_std=0.22, u_dim=u_dim)
    if not found_active:
        raise RuntimeError("Could not find an active Gaussian parity probe with 15 <= mean_wL1 <= 5000")

    max_df32, max_dw32, max_df64, max_dw64, max_c32_64_dw, mean_wl1 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for stg, b_use in [(0, batch_l0), (1, batch_l1), (5, batch_l5)]:
        r32 = eval_pop_on_batch_v36(libs["cpu32"], dna, hc, hl, 128, 64, stg, 552522 + stg, b_use, mitosis_on=False)
        r64 = eval_pop_on_batch_v36(libs["cpu64"], dna, hc, hl, 128, 64, stg, 552522 + stg, b_use, mitosis_on=False)
        fit_pt, wl1_pt = rollout_exact_parity_torch(
            dna, hc, hl, 128, 64, stg, 552522 + stg, b_use, device=device, u_dim=u_dim
        )
        max_df32 = max(max_df32, float(np.max(np.abs(fit_pt - r32["fitness"][0]))))
        max_dw32 = max(max_dw32, float(np.max(np.abs(wl1_pt - r32["weight_l1_delta"][0])) / max(1.0, float(r32["weight_l1_delta"][0].max()))))
        max_df64 = max(max_df64, float(np.max(np.abs(fit_pt - r64["fitness"][0]))))
        max_dw64 = max(max_dw64, float(np.max(np.abs(wl1_pt - r64["weight_l1_delta"][0])) / max(1.0, float(r64["weight_l1_delta"][0].max()))))
        max_c32_64_dw = max(max_c32_64_dw, float(np.max(np.abs(r32["weight_l1_delta"][0] - r64["weight_l1_delta"][0])) / max(1.0, float(r64["weight_l1_delta"][0].max()))))
        mean_wl1 = max(mean_wl1, float(wl1_pt.mean()))

    # Direct verification of `metabolic_meta_bptt_loss(q_alpha=1.0, toxin_scale=1.0, atp_scale=1.0)` on native `generate_batch` (T=180)
    model_chk = Pure2CellDNAv36(hc, hl, init_flat=dna, u_dim=u_dim).to(device)
    loss_df32, loss_df64 = 0.0, 0.0
    for stg_l in (0, 1):
        b_nat = gen.generate_batch("validation", B=4, T=180, stage=stg_l, arm="C", seed=773400 + stg_l, K=6,
                                   max_seq_len=(1 if stg_l == 0 else 2))
        r32_n = eval_pop_on_batch_v36(libs["cpu32"], dna, hc, hl, 128, 64, stg_l, 553400 + stg_l, b_nat, mitosis_on=False)
        r64_n = eval_pop_on_batch_v36(libs["cpu64"], dna, hc, hl, 128, 64, stg_l, 553400 + stg_l, b_nat, mitosis_on=False)
        with torch.no_grad():
            _, info_l = metabolic_meta_bptt_loss(
                model_chk, b_nat, N=128, base_seed=553400 + stg_l, device=device,
                q_alpha=1.0, beta_hn=8.0, post_ca_cut=0.16, enable_self_hear=True,
                stage=stg_l, toxin_scale=1.0, atp_scale=1.0,
            )
        fit_loss = info_l["cum_net_energy_per_stream"] + 0.005 * 180.0
        loss_df32 = max(loss_df32, float(np.max(np.abs(fit_loss - r32_n["fitness"][0]))))
        loss_df64 = max(loss_df64, float(np.max(np.abs(fit_loss - r64_n["fitness"][0]))))

    return {
        "mean_wL1": mean_wl1,
        "torch_vs_cpu32_max_dfit": max_df32,
        "torch_vs_cpu32_rel_dw": max_dw32,
        "torch_vs_cpu64_max_dfit": max_df64,
        "torch_vs_cpu64_rel_dw": max_dw64,
        "cpu32_vs_cpu64_rel_dw": max_c32_64_dw,
        "loss_fn_vs_cpu32_max_dfit": loss_df32,
        "loss_fn_vs_cpu64_max_dfit": loss_df64,
    }


def eval_cpp_multistage_val(
    lib_eval: Any,
    dna_np: np.ndarray,
    hc: int,
    hl: int,
    val_batches: Dict[int, Dict[str, np.ndarray]],
    seed: int,
    n_max: int = 256,
    n_init_hid: int = 160,
    use_gpu: bool = True,
    val_1k: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Select Stage-A founder strictly by pure dual-scale C++17 Stage 1 survival fitness:
    `0.50 * Fit(S1, N=256) + 0.50 * Fit(S1, N=1024)` (ZERO composite magic weights, ZERO accuracy peeking!)."""
    out: Dict[str, Any] = {}
    for stg in (0, 1):
        if stg not in val_batches:
            continue
        r = eval_pop_on_batch_v36(
            lib_eval, dna_np, hc, hl, n_max, n_init_hid, stg, 600000 + seed * 31 + stg,
            val_batches[stg], use_gpu=use_gpu, plasticity_on=True, mitosis_on=True, num_threads=8,
        )
        sr = summarize_rollout_res(r[0])
        sr["nursery_dom"] = float(r[0]["nursery_dom_sum"].sum()) / max(1.0, float(r[0]["nursery_tot"].sum()))
        sr["known_1hop_dom"] = float(r[0]["known_1hop_dom_sum"].sum()) / max(1.0, float(r[0]["known_1hop_tot"].sum()))
        sr["speak_atp_mean"] = float(r[0]["total_speak_atp"].mean())
        out[f"L{stg}"] = sr

    if val_1k is not None:
        r1k = eval_pop_on_batch_v36(
            lib_eval, dna_np, hc, hl, 1024, 960, 1, 601024 + seed * 31,
            val_1k, use_gpu=use_gpu, plasticity_on=True, mitosis_on=True, num_threads=8,
        )
        out["L1_1k"] = summarize_rollout_res(r1k[0])
        score = 0.50 * out["L1"]["fitness_mean"] + 0.50 * out["L1_1k"]["fitness_mean"]
    else:
        score = float(out["L1"]["fitness_mean"])
    out["composite_score"] = float(score)
    return out


def _run_zygote_warmup(
    model: Pure2CellDNAv36,
    cand_dna: np.ndarray,
    screen_mbs: List[Dict[str, np.ndarray]],
    n_max: int,
    seed_base: int,
    lr: float,
    device: torch.device,
) -> Tuple[float, np.ndarray, Dict[str, Any]]:
    """Run compiled soft-STE steps (default 5) on a single clean i.i.d. zygote directly on native
    `generate_batch` streams with HARD-LOCKED `toxin_scale=1.0, atp_scale=1.0`."""
    model.load_flat_np(cand_dna)
    opt_z = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    last_e = -1e18
    n_scr = max(1.0, float(len(screen_mbs) - 1))
    for ks in range(len(screen_mbs)):
        frac = ks / n_scr
        opt_z.zero_grad(set_to_none=True)
        l_z, info_z = metabolic_meta_bptt_loss(
            model, screen_mbs[ks], N=n_max, base_seed=seed_base + ks * 31,
            device=device, q_alpha=0.0,
            beta_hn=5.5 + 0.5 * frac,
            post_ca_cut=0.04, enable_self_hear=True,
            toxin_scale=1.0, atp_scale=1.0,
        )
        l_z.backward()
        gn_z = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if math.isfinite(gn_z) and torch.isfinite(l_z):
            opt_z.step()
        last_e = float(info_z["surr_E_all"])
    return last_e, model.export_flat_np().copy(), copy.deepcopy(opt_z.state_dict())


def _run_single_stage_a_restart(
    restart_idx: int,
    model: Pure2CellDNAv36,
    gen: SymbolicEcologyGeneratorV36,
    lib_val: Any,
    val_batches: Dict[int, Dict[str, np.ndarray]],
    val_1k: Dict[str, np.ndarray],
    arm: str,
    seed: int,
    hc: int,
    hl: int,
    u_dim: int,
    steps: int,
    batch_size: int,
    micro_len: int,
    n_max: int,
    n_init_hid: int,
    lr: float,
    zygotes: int,
    zygote_steps: int,
    device: torch.device,
    use_gpu_val: bool,
) -> Dict[str, Any]:
    """Single isolated Zero-Knob Stage-A restart (512-genome GPU Stage-1 soup -> 4 zygotes x 5 steps
    -> 120 native-stream steps with hard-locked toxin_scale=1.0, atp_scale=1.0; only general q_alpha:
    Steps 1..30: 0.0, Steps 31..85: 0->1, Steps 86..120: 1.0)."""
    r_seed = seed * 1009 + restart_idx * 104729 + ord(arm[0])
    torch.manual_seed(r_seed)
    rng = np.random.default_rng(seed * 7919 + restart_idx * 104729 + ord(arm[0]))
    t_r0 = time.time()

    # 1. 512-genome C++ GPU Stage 1 (100% constant physiology, ramp=1.0) primordial soup -> 3 top + 1 fresh i.i.d.
    n_fresh = 1 if zygotes >= 2 else 0
    n_top = max(1, zygotes - n_fresh)
    soup = np.stack(
        [init_decrutched_dna(hc, hl, rng, weight_std=0.22, u_dim=u_dim) for _ in range(512)],
        axis=0,
    )
    soup_b = gen.generate_batch(
        "train", B=8, T=2200, stage=1, arm=arm,
        seed=seed * 7717 + restart_idx * 3571 + ord(arm[0]), K=16,
    )
    soup_r = eval_pop_on_batch_v36(
        lib_val, soup, hc, hl, n_max, n_init_hid, 1,
        seed * 7723 + restart_idx * 3571, soup_b, use_gpu=use_gpu_val, ramp=1.0,
    )
    soup_fit = soup_r["fitness"].mean(axis=1)
    top_idx = np.argsort(-soup_fit)[:n_top]
    shortlist: List[np.ndarray] = [soup[int(i)].copy() for i in top_idx] + [
        init_decrutched_dna(hc, hl, rng, weight_std=0.22, u_dim=u_dim)
        for _ in range(n_fresh)
    ]
    print(f"  [Restart {restart_idx+1} GPU Soup v36] 512 i.i.d. genomes on C++ Stage-1(B=8, T=2200) in {time.time()-t_r0:.2f}s | "
          f"top1={float(soup_fit[top_idx[0]]):+.2f} | top{n_top}_min={float(soup_fit[top_idx[-1]]):+.2f} | "
          f"median={float(np.median(soup_fit)):+.2f}", flush=True)

    # 2. Zygote screen (4 zygotes x 5 steps on native generate_batch streams, toxin=1.0, atp=1.0)
    screen_mbs = [
        sample_native_stream_batch_v36(
            gen, arm=arm, seed=seed * 300007 + restart_idx * 50021 + k * 4099 + ord(arm[0]) * 71,
            B=batch_size, T=micro_len,
        )
        for k in range(zygote_steps)
    ]
    best_scr_E, init_dna, best_opt_state = -1e18, shortlist[0].copy(), None
    for z_idx, cand_z in enumerate(shortlist):
        last_e, out_z, opt_state_z = _run_zygote_warmup(
            model, cand_z, screen_mbs, n_max=n_max,
            seed_base=seed * 300007 + restart_idx * 50021 + z_idx, lr=lr, device=device,
        )
        if math.isfinite(last_e) and last_e > best_scr_E:
            best_scr_E, init_dna, best_opt_state = last_e, out_z, opt_state_z

    model.load_flat_np(init_dna)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    if best_opt_state is not None:
        opt.load_state_dict(best_opt_state)
    m_scr = decode_morphogenesis(init_dna)
    print(f"  [Restart {restart_idx+1} Zygote Screen v36] {len(shortlist)} zygotes x {zygote_steps} native steps in {time.time()-t_r0:.1f}s | "
          f"best_E={best_scr_E:+.2f} | deep={m_scr['deep_interior_frac_phi']:.1%} | ccP={m_scr['cc_density']:.1%}",
          flush=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)

    # 3. Main 120-step Zero-Knob Native-Stream Gradient Germination:
    #    - Steps 1..30:  q_alpha = 0.0,     post_ca_cut = 0.04,       toxin_scale = 1.0, atp_scale = 1.0
    #    - Steps 31..85: q_alpha: 0.0->1.0, post_ca_cut: 0.04->0.16,  toxin_scale = 1.0, atp_scale = 1.0
    #    - Steps 86..120 (35 full steps): q_alpha = 1.0, post_ca_cut = 0.16 (100% exact C++17 hard int8!)
    q_start = max(1, int(round(steps * (30.0 / 120.0))))
    q_end = max(q_start + 1, int(round(steps * (85.0 / 120.0))))
    hard_sel_step = q_end + 1  # step >= 86 -> q_alpha == 1.0!
    B = batch_size

    step_seeds = [
        (step, seed * 200003 + restart_idx * 700001 + step * 9173 + ord(arm[0]) * 131)
        for step in range(1, steps + 1)
    ]

    best_hard_score, best_hard_dna, best_hard_val = -1e18, None, {}
    history: List[Dict[str, Any]] = []
    gnorms_all: List[float] = []
    opt_steps_done = 0
    skipped_nonfinite = 0
    t0 = time.time()

    val_steps = {q_start, 60, hard_sel_step, 96, 106, 114, steps}
    val_steps = {s for s in val_steps if 1 <= s <= steps} | {steps}

    with ThreadPoolExecutor(max_workers=2) as mb_pool:
        mb_futs = [
            mb_pool.submit(sample_native_stream_batch_v36, gen, arm, b_seed, B, micro_len)
            for (_, b_seed) in step_seeds
        ]
        for idx_s, (step, b_seed) in enumerate(step_seeds):
            if step <= q_start:
                q_alpha = 0.0
            elif step <= q_end:
                q_alpha = float(step - q_start) / float(max(1, q_end - q_start))
            else:
                q_alpha = 1.0
            post_ca_cut = 0.04 + 0.12 * q_alpha
            beta_hn = 5.5 + 3.0 * ((step - 1) / max(1.0, steps - 1))

            mbatch = mb_futs[idx_s].result()
            mb_futs[idx_s] = None  # type: ignore[assignment]

            opt.zero_grad(set_to_none=True)
            loss, info = metabolic_meta_bptt_loss(
                model, mbatch, N=n_max, base_seed=b_seed + 17,
                device=device, q_alpha=q_alpha,
                beta_hn=beta_hn, post_ca_cut=post_ca_cut, enable_self_hear=True,
                toxin_scale=1.0, atp_scale=1.0,
            )
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            if math.isfinite(gnorm):
                gnorms_all.append(gnorm)
            if (not math.isfinite(gnorm)) or (not torch.isfinite(loss)):
                skipped_nonfinite += 1
            else:
                opt.step()
                sched.step()
                opt_steps_done += 1

            if step == 1 or step % 20 == 0 or step == steps:
                m_st = decode_morphogenesis(model.export_flat_np())
                print(f"  [Meta v36 R{restart_idx+1} step {step:3d}/{steps}] qa={q_alpha:.2f} cut={post_ca_cut:.2f} "
                      f"(tox=1.0, atp=1.0) | ad={info['chord_dom']:.1%} | "
                      f"E_all={info['surr_E_all']:+7.1f} | deep={m_st['deep_interior_frac_phi']:.1%} | "
                      f"ccP={m_st['cc_density']:.1%} | gn={gnorm:.2f} | opt={opt_steps_done}/{step} (nf={skipped_nonfinite}) | {time.time()-t0:.1f}s",
                      flush=True)

            if step in val_steps:
                cand_dna = model.export_flat_np()
                vrep = eval_cpp_multistage_val(
                    lib_val, cand_dna, hc, hl, val_batches, seed,
                    n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu_val,
                    val_1k=val_1k,
                )
                l0, l1, l1k = vrep["L0"], vrep["L1"], vrep["L1_1k"]
                print(f"  ==> [GPU Metabolic Val R{restart_idx+1} step {step:3d} qa={q_alpha:.2f}] "
                      f"S0={l0['fitness_mean']:+7.1f} (nDom={l0['nursery_dom']:.1%}) | "
                      f"S1_256={l1['fitness_mean']:+7.1f} (1hDom={l1['known_1hop_dom']:.1%}, awake={l1['awake_final']:.0f}, apop={l1['apoptosis_total']:.0f}) | "
                      f"S1_1k={l1k['fitness_mean']:+7.1f} (gInh1k={l1k['g_inh_final']:.2f}, actH1k={l1k['mean_active_hid']:.1f}) | "
                      f"deep={l1['deep_interior_frac']:.1%} | actH={l1['mean_active_hid']:.1f} | "
                      f"dualS1={vrep['composite_score']:+.1f}",
                      flush=True)
                history.append({
                    "step": step,
                    "q_alpha": q_alpha,
                    "gnorm": gnorm,
                    "S0_fit": l0["fitness_mean"],
                    "S1_256_fit": l1["fitness_mean"],
                    "S1_1k_fit": l1k["fitness_mean"],
                    "S1_1hDom": l1["known_1hop_dom"],
                    "S1_awake_final": l1["awake_final"],
                    "S1_apoptosis_total": l1["apoptosis_total"],
                    "dual_S1_score": vrep["composite_score"],
                    "surr_E_all": info["surr_E_all"],
                    "chord_dom": info["chord_dom"],
                })
                if q_alpha >= 1.0 and step >= hard_sel_step and vrep["composite_score"] > best_hard_score:
                    best_hard_score = vrep["composite_score"]
                    best_hard_dna = cand_dna.copy()
                    best_hard_val = vrep

    if best_hard_dna is None:
        best_hard_dna = model.export_flat_np().copy()
        best_hard_val = eval_cpp_multistage_val(
            lib_val, best_hard_dna, hc, hl, val_batches, seed,
            n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu_val, val_1k=val_1k,
        )
        best_hard_score = best_hard_val["composite_score"]

    return {
        "restart_idx": restart_idx,
        "elapsed_sec": round(time.time() - t_r0, 1),
        "opt_steps_done": opt_steps_done,
        "total_steps": steps,
        "skipped_nonfinite": skipped_nonfinite,
        "gn_max": float(max(gnorms_all)) if gnorms_all else float("nan"),
        "gn_median": float(np.median(gnorms_all)) if gnorms_all else float("nan"),
        "best_hard_score": float(best_hard_score),
        "best_hard_dna": best_hard_dna,
        "best_hard_val": best_hard_val,
        "history": history,
    }


def benchmark_stage_a_step_ms(
    gen: SymbolicEcologyGeneratorV36,
    hc: int = 16,
    hl: int = 16,
    u_dim: int = 4,
    n_max: int = 256,
    B: int = 8,
    T: int = 180,
    n_warmup: int = 3,
    n_bench: int = 6,
) -> float:
    """Measure steady-state compiled Stage-A Meta-BPTT wall time (ms/step) including native batch supply,
    backward & AdamW at T=180, B=8, N=256."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(330888)
    dna0 = init_decrutched_dna(hc, hl, rng, weight_std=0.22, u_dim=u_dim)
    model = Pure2CellDNAv36(hc, hl, init_flat=dna0, u_dim=u_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    mbs = [
        sample_native_stream_batch_v36(gen, arm="C", seed=330900 + i * 97, B=B, T=T)
        for i in range(n_warmup + n_bench)
    ]
    for i in range(n_warmup):
        opt.zero_grad(set_to_none=True)
        loss, _ = metabolic_meta_bptt_loss(
            model, mbs[i], N=n_max, base_seed=330950 + i,
            device=device, q_alpha=0.5,
            beta_hn=7.5, post_ca_cut=0.10, enable_self_hear=True,
            toxin_scale=1.0, atp_scale=1.0,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(n_bench):
        opt.zero_grad(set_to_none=True)
        loss, _ = metabolic_meta_bptt_loss(
            model, mbs[n_warmup + i], N=n_max, base_seed=331000 + i,
            device=device, q_alpha=0.5,
            beta_hn=7.5, post_ca_cut=0.10, enable_self_hear=True,
            toxin_scale=1.0, atp_scale=1.0,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / float(n_bench)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=str, default="C", choices=["A", "B", "C"])
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--hc", type=int, default=16)
    ap.add_argument("--hl", type=int, default=16)
    ap.add_argument("--u-dim", type=int, default=4)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--zygotes", type=int, default=4)
    ap.add_argument("--zygote-steps", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--micro-len", type=int, default=180)
    ap.add_argument("--n-max", type=int, default=256)
    ap.add_argument("--n-init-hid", type=int, default=160)
    ap.add_argument("--lr", type=float, default=2.2e-3)
    ap.add_argument("--out-dir", type=str, default="results/streamlm_v36")
    ap.add_argument("--verify-parity-only", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_gpu_val = torch.cuda.is_available()
    u_dim = int(args.u_dim)
    libs = compile_streamlm_v36_libs(ROOT, build_gpu=use_gpu_val, u_dim=u_dim)
    gen = SymbolicEcologyGeneratorV36()

    p_rep = verify_torch_vs_cpp_parity(libs, gen, hc=args.hc, hl=args.hl, device=device, u_dim=u_dim)
    print(f"[Meta-BPTT v36 Parity] mean_wL1={p_rep['mean_wL1']:.1f} | "
          f"stepSTE_vs_cpu32=(dfit={p_rep['torch_vs_cpu32_max_dfit']:.3e}, dw={p_rep['torch_vs_cpu32_rel_dw']:.3e}) | "
          f"stepSTE_vs_cpu64=(dfit={p_rep['torch_vs_cpu64_max_dfit']:.3e}, dw={p_rep['torch_vs_cpu64_rel_dw']:.3e}) | "
          f"lossFn_vs_cpu=(32:{p_rep['loss_fn_vs_cpu32_max_dfit']:.3e}, 64:{p_rep['loss_fn_vs_cpu64_max_dfit']:.3e})",
          flush=True)
    if (
        p_rep["mean_wL1"] < 15.0
        or p_rep["torch_vs_cpu64_max_dfit"] > 1e-3
        or p_rep["torch_vs_cpu64_rel_dw"] > 1e-4
        or p_rep["loss_fn_vs_cpu32_max_dfit"] > 1e-3
        or p_rep["loss_fn_vs_cpu64_max_dfit"] > 1e-3
    ):
        raise RuntimeError(f"PyTorch vs C++17 parity failed: {p_rep}")
    if args.verify_parity_only:
        return

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_val = libs["gpu"] if use_gpu_val else libs["cpu64"]

    n_sm = query_gpu_sm_count(default_sm=84, probe_device=use_gpu_val)
    b_val_1k = align_batch_size_to_sm_waves(12, 8, n_sm=n_sm)
    val_batches = {
        stg: gen.generate_batch("validation", B=16, T=2200, stage=stg, arm=args.arm,
                                seed=700000 + args.seed * 37 + stg * 19, K=16)
        for stg in (0, 1)
    }
    val_1k = gen.generate_batch("validation", B=b_val_1k, T=2200, stage=1, arm=args.arm,
                                seed=701024 + args.seed * 37, K=32)

    dna_bytes = dna_float_count(args.hc, args.hl, u_dim=u_dim) * 4
    model = Pure2CellDNAv36(args.hc, args.hl, u_dim=u_dim).to(device)
    t0 = time.time()
    print(f"[Stage-A Zero-Knob Native-Stream v36] Arm-{args.arm} seed={args.seed} H={args.hc} u_dim={u_dim} ({dna_bytes} B) "
          f"N={args.n_max} restarts={args.restarts} x ({args.zygotes}x{args.zygote_steps} + {args.steps}) "
          f"B={args.batch_size} T={args.micro_len} lr={args.lr:.1e} (val1k B={b_val_1k}) on {device}", flush=True)

    restart_reports: List[Dict[str, Any]] = []
    best_restart_idx = 0
    best_score = -1e18
    best_dna: Optional[np.ndarray] = None
    best_val: Dict[str, Any] = {}

    for r_idx in range(int(args.restarts)):
        rep = _run_single_stage_a_restart(
            restart_idx=r_idx,
            model=model,
            gen=gen,
            lib_val=lib_val,
            val_batches=val_batches,
            val_1k=val_1k,
            arm=args.arm,
            seed=args.seed,
            hc=args.hc,
            hl=args.hl,
            u_dim=u_dim,
            steps=args.steps,
            batch_size=args.batch_size,
            micro_len=args.micro_len,
            n_max=args.n_max,
            n_init_hid=args.n_init_hid,
            lr=args.lr,
            zygotes=args.zygotes,
            zygote_steps=args.zygote_steps,
            device=device,
            use_gpu_val=use_gpu_val,
        )
        r_score = rep["best_hard_score"]
        r_dna = rep["best_hard_dna"]
        r_val = rep["best_hard_val"]
        l1_f = float(r_val.get("L1", {}).get("fitness_mean", float("nan")))
        l1k_f = float(r_val.get("L1_1k", {}).get("fitness_mean", float("nan")))
        l1_dom = float(r_val.get("L1", {}).get("known_1hop_dom", float("nan")))
        print(f"  [Restart {r_idx+1} Summary v36] dualS1={r_score:+.2f} "
              f"(S1_256={l1_f:+.2f}, S1_1k={l1k_f:+.2f}, 1hDom={l1_dom:.1%}) | "
              f"gn_med={rep['gn_median']:.2f}, gn_max={rep['gn_max']:.2f} | "
              f"opt={rep['opt_steps_done']}/{rep['total_steps']} (nf={rep['skipped_nonfinite']}) | {rep['elapsed_sec']:.1f}s",
              flush=True)
        restart_reports.append({
            "restart_idx": r_idx,
            "elapsed_sec": rep["elapsed_sec"],
            "opt_steps_done": rep["opt_steps_done"],
            "total_steps": rep["total_steps"],
            "skipped_nonfinite": rep["skipped_nonfinite"],
            "gn_median": rep["gn_median"],
            "gn_max": rep["gn_max"],
            "best_hard_score": rep["best_hard_score"],
            "best_val": r_val,
            "history": rep["history"],
        })
        if r_dna is not None and r_score > best_score:
            best_score = r_score
            best_dna = r_dna.copy()
            best_val = r_val
            best_restart_idx = r_idx

    assert best_dna is not None
    out_bin = out_dir / f"meta_v36_arm{args.arm}_seed{args.seed}_H{args.hc}.bin"
    out_bin.write_bytes(best_dna.tobytes())
    sha = hashlib.sha256(best_dna.tobytes()).hexdigest()
    meta_json = {
        "version": "v36_stageA_zeroknob_nativestream_2restart_2584B",
        "arm": args.arm,
        "seed": args.seed,
        "hc": args.hc,
        "hl": args.hl,
        "n_max": args.n_max,
        "n_init_hid": args.n_init_hid,
        "restarts_count": int(args.restarts),
        "selected_restart_idx": best_restart_idx,
        "total_bptt_steps": int(args.restarts) * (int(args.zygotes) * int(args.zygote_steps) + int(args.steps)),
        "bytes": int(best_dna.size * 4),
        "file": out_bin.name,
        "sha256": sha,
        "elapsed_sec": round(time.time() - t0, 1),
        "morphogenesis": decode_morphogenesis(best_dna),
        "parity": p_rep,
        "best_dual_S1_score": best_score,
        "best_val": best_val,
        "restarts": restart_reports,
        "history": restart_reports[best_restart_idx]["history"],
    }
    out_j = out_dir / f"meta_v36_arm{args.arm}_seed{args.seed}.json"
    out_j.write_text(json.dumps(meta_json, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage-A v36 Done] Selected R{best_restart_idx+1} -> Saved {out_bin.name} ({best_dna.size*4} B, sha256={sha[:12]}) in {time.time()-t0:.1f}s | dualS1={best_score:+.1f}", flush=True)


if __name__ == "__main__":
    main()
