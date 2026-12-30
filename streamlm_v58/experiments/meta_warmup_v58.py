"""
StreamLM v58 — Zero-Knob Native-Stream 1st-Order Metabolic Gradient Germination (`experiments/meta_warmup_v58.py`).
  * STRICT ZERO-BABYSITTING CONTRACT:
    - ZERO `generate_micro_batch`: every training batch is sampled 100% directly from
      `SymbolicEcologyGeneratorV58.generate_batch("train", ...)` (`4` native `stage=0` [K=6, quiet_birth_ticks=36]
      + `4` native `stage=1` [K=6, max_seq_len=2] streams of length `T=180`).
    - ZERO `toxin_scale` schedule & ZERO `atp_scale` schedule: hard-locked to `1.0` from Step 1 to Step 120
      (100% immutable Attwell-Laughlin event-driven cortical ATP `c_hid_maint=0.0` + v58 Actuator Bus Power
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
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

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
from data.symbolic_ecology_v58 import (  # noqa: E402
    MAX_SEQ_LEN,
    STAGE_LEGACY_V16,
    WIN_CONTACT_ECHO,
    WIN_FLOW_2HOP,
    WIN_FLOW_2HOP_LATE,
    WIN_FLOW_3HOP,
    WIN_FLOW_3HOP_LATE,
    WIN_UNKNOWN,
    SymbolicEcologyGeneratorV58,
    compile_streamlm_v58_libs,
    eval_pop_on_batch_v58,
)

N_BND = 48
WAVE_DIM = 8
N_COCH = 16
OFF_PHON = 16
N_PHON = 16
OFF_SPK = 32
N_SPK = 4
INV_SQRT8 = 0.35355339059327373

W_BOUND = 4.0
ELIG_CAP = W_BOUND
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


def _build_byte_wave_lut() -> np.ndarray:
    lut = np.zeros((256, WAVE_DIM), dtype=np.float32)
    for u8 in range(1, 256):
        for k in range(WAVE_DIM):
            lut[u8, k] = INV_SQRT8 if ((u8 >> k) & 1) else -INV_SQRT8
    return lut


BYTE_WAVE_LUT_NP = _build_byte_wave_lut()


def build_birth_raw_np(B: int, N: int, T: int, base_seed: int) -> Dict[str, np.ndarray]:
    """Deterministic per-cell / per-edge hash traits matching StreamLMBrainV58::init_birth."""
    b_idx = np.arange(B, dtype=np.uint64)
    lseeds = _stream_seed_np(base_seed, b_idx)
    bseeds = np.where(lseeds == np.uint64(0), np.uint64(0x123456789ABCDEF1), lseeds)
    n_idx = np.arange(N, dtype=np.uint64) + np.uint64(1)
    with np.errstate(over="ignore"):
        uid = _mix64_np(bseeds[:, None] ^ (n_idx[None, :] * np.uint64(0x9E3779B97F4A7C15)))

    n_hid = max(0, N - N_BND)
    z_cell = np.zeros((B, n_hid), dtype=np.float32)
    g_coch = np.zeros((B, N_COCH, n_hid), dtype=np.float32)
    g_spk = np.zeros((B, N_SPK, n_hid), dtype=np.float32)
    u_cc = np.ones((B, n_hid, n_hid), dtype=np.float32)
    g_cc = np.zeros((B, n_hid, n_hid), dtype=np.float32)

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

    t_idx = np.arange(1, T + 1, dtype=np.uint64)
    eps = _hash_normal_np(uid[:, None, :], t_idx[None, :, None])
    return {
        "z_cell": z_cell,
        "g_coch": g_coch,
        "g_spk": g_spk,
        "u_cc": u_cc,
        "g_cc": g_cc,
        "eps": eps,
    }


def stage_energy_params_py(stage: int, ramp: float = 1.0) -> Dict[str, float]:
    _ = ramp
    if stage == STAGE_LEGACY_V16:
        return dict(
            E_init=100.0, E_cap=300.0, E_export=140.0,
            E_food=36.0, E_food_2hop=36.0, E_food_3hop=36.0,
            E_toxin=12.0, C_basal=0.052, C_speak_ATP=0.18,
            c_hid_maint=0.012, c_spike_atp=0.040, c_vesicle_atp=0.025, c_plast_atp=0.004,
        )
    return dict(
        E_init=100.0, E_cap=300.0, E_export=140.0,
        E_food=36.0, E_food_2hop=52.0, E_food_3hop=84.0,
        E_toxin=12.0, C_basal=0.064, C_speak_ATP=0.030,
        c_hid_maint=0.0, c_spike_atp=0.0010, c_vesicle_atp=0.0006, c_plast_atp=0.0005,
    )


def _food_for_cat_py(cfg: Dict[str, float], stage: int, cat: int) -> float:
    _ = stage
    if cat == WIN_CONTACT_ECHO:
        return 8.0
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
    _ = L
    if stage == 0:
        if cat == WIN_CONTACT_ECHO:
            return 0.0
        if cat == WIN_UNKNOWN:
            return 6.0
        return 3.0
    if cat == WIN_CONTACT_ECHO:
        return 3.0
    return float(cfg["E_toxin"])


def _precompute_window_physics_v58(
    batch: Dict[str, np.ndarray],
    stages_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    wcat_b = batch["win_cat"]
    wlen_b = batch["win_len"]
    B, max_wins = wcat_b.shape
    wfood_b = np.zeros((B, max_wins), dtype=np.float32)
    wcatt_b = np.zeros((B, max_wins), dtype=np.float32)
    nw_b = batch["num_wins"] if "num_wins" in batch else np.full(B, max_wins, dtype=np.int32)
    for b in range(B):
        stg = int(stages_b[b])
        cfg = stage_energy_params_py(stg, 1.0)
        nw = min(int(nw_b[b]), max_wins)
        for w in range(nw):
            cat = int(wcat_b[b, w])
            L = int(wlen_b[b, w])
            wfood_b[b, w] = _food_for_cat_py(cfg, stg, cat)
            wcatt_b[b, w] = _attempt_cost_py(cfg, cat, L, stg)
    return wfood_b, wcatt_b


def sample_native_stream_batch_v58(
    gen: SymbolicEcologyGeneratorV58,
    arm: str,
    seed: int,
    B: int = 8,
    T: int = 200,
    quiet_birth_ticks: int = 36,
    s0_frac: float = 0.50,
) -> Dict[str, np.ndarray]:
    """100% native-stream batch constructed directly from `SymbolicEcologyGeneratorV58.generate_batch`
    mixing Biome-0 contact-echo streams and Stage-1 symbolic foraging streams."""
    b_s0 = int(round(B * float(s0_frac)))
    b_s1 = B - b_s0
    parts: List[Dict[str, np.ndarray]] = []
    stage_vals: List[int] = []
    if b_s0 > 0:
        parts.append(
            gen.generate_batch(
                "train", B=b_s0, T=T, stage=0, arm=arm, seed=seed, K=6,
                quiet_birth_ticks=quiet_birth_ticks, max_seq_len=1,
            )
        )
        stage_vals.extend([0] * b_s0)
    if b_s1 > 0:
        parts.append(
            gen.generate_batch(
                "train", B=b_s1, T=T, stage=1, arm=arm, seed=seed + 1009, K=6,
                quiet_birth_ticks=quiet_birth_ticks, max_seq_len=1,
            )
        )
        stage_vals.extend([1] * b_s1)
    keys = ("u8", "spk", "win_id", "win_start", "win_tgt", "win_len", "win_trap", "win_cat", "q_ear", "q_mouth", "num_wins")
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
    s1_p: torch.Tensor,
    pv_p: torch.Tensor,
    W_T: torch.Tensor,
    S1_T: torch.Tensor,
    u: torch.Tensor,
    h: torch.Tensor,
    h1: torch.Tensor,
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
    """Compiled pure-tensor unified STE per-tick step (`q_alpha: 0.0 -> 1.0`) with Dale dual cotransmission."""
    B, N = h.shape
    K = u.shape[-1]

    h_prev = h
    h_prev_1 = h1
    h_prev_0 = h_prev - h_prev_1
    e_pre = (h_prev * h_prev).sum(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(e_pre + 1.0)

    el_raw = (ca_dec * elig + h_prev.abs()).clamp(0.0, ELIG_CAP)
    el_fwd = torch.where(el_raw < Q_INV, torch.zeros_like(el_raw), el_raw)
    el_soft = el_raw * torch.sigmoid(25.0 * (el_raw - Q_INV))
    elig_new = _ste_blend(el_soft, el_fwd, q_alpha)

    cur_0 = torch.bmm(h_prev_0.unsqueeze(1), W_T).squeeze(1) * inv_rms
    cur_1 = torch.bmm(h_prev_1.unsqueeze(1), W_T).squeeze(1) * inv_rms
    I_0 = cur_0
    I_1 = cur_1 + x_in

    ones = torch.ones_like(h)
    x_rest = torch.stack([
        I_0, I_1, h_prev, rate,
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
    namp = ns * ns
    rdec = torch.sigmoid(o_c[..., ob + 2])
    tx = torch.sigmoid(o_c[..., ob + 3])
    dn = torch.tanh(o_c[..., ob + 5])
    cdec = torch.sigmoid(o_c[..., ob + 6])

    u0_raw = (1.0 - leak_v[..., 0]) * u[..., 0] + (I_0 + I_1) + drv_v[..., 0] + namp * eps_t
    if K > 1:
        uk_raw = (1.0 - leak_v[..., 1:]) * u[..., 1:] + drv_v[..., 1:]
        u_raw = torch.cat([u0_raw.unsqueeze(-1), uk_raw], dim=-1)
    else:
        u_raw = u0_raw.unsqueeze(-1)
    u_clamped = u_raw.clamp(-5.0, 5.0)
    u_new = u_raw + (u_clamped - u_raw).detach()
    un = u_new[..., 0]

    pv_alpha = Q_INV * torch.exp(pv_p[0].clamp(-4.0, 4.0))
    pv_base = torch.sigmoid(pv_p[1].clamp(-16.0, 16.0)) * g_inh
    dn_cort = dn[:, N_BND:]
    u_cort = un[:, N_BND:]
    v_cort_d = (torch.where(dn_cort > 0.0, u_cort + dn_cort, u_cort) - th[:, N_BND:]).detach()
    pv_a_d = pv_alpha.detach()
    pv_b_d = pv_base.detach()
    has_cand = (v_cort_d > pv_b_d.unsqueeze(1)).any(dim=-1)
    five = torch.full_like(pv_b_d, 5.0)
    g_lo = pv_b_d
    g_hi = torch.where(has_cand & (pv_b_d < 5.0), five, pv_b_d)
    for _ in range(14):
        g_mid = (g_lo + g_hi) * 0.5
        k_mid = (v_cort_d > g_mid.unsqueeze(1)).to(pv_b_d.dtype).sum(dim=-1)
        cond = torch.addcmul(pv_b_d, pv_a_d, k_mid) > g_mid
        g_lo = torch.where(cond, g_mid, g_lo)
        g_hi = torch.where(cond, g_hi, g_mid)
    g_inh_new = g_hi + 0.0 * pv_base

    is_plast_post = plastic_pair_mask.any(dim=1)
    th_eff = torch.where(is_cort_mask, th + g_inh_new.unsqueeze(1), th)
    cort_gain = torch.where(is_cort_mask, 1.0 + g_inh_new.unsqueeze(1), torch.ones_like(th))
    hn_fwd_p = torch.where(un > th_eff, torch.tanh((un - th_eff) * cort_gain), torch.zeros_like(un))
    hn_soft_p = torch.tanh((F.softplus(beta_hn * (un - th_eff)) / beta_hn) * cort_gain)
    hn_leak_p = 5e-3 * (un - th_eff).clamp(max=0.0)
    hn_p = _ste_blend(hn_soft_p, hn_fwd_p, q_alpha, grad_src=hn_soft_p + hn_leak_p)
    hn = torch.where(is_plast_post, hn_p, x_in)
    h1_new = torch.where(is_plast_post, tx * hn, hn)

    un_ex = (un + dn) - th_eff
    pca_fwd = torch.where(is_plast_post & (un_ex > 0.0), torch.tanh(un_ex.clamp(min=0.0)), torch.zeros_like(un))
    pca_soft = torch.where(is_plast_post, torch.tanh(F.softplus(beta_hn * un_ex) / beta_hn), torch.zeros_like(un))
    post_ca = _ste_blend(pca_soft, pca_fwd, q_alpha)

    ep_raw = (cdec * elig_post + post_ca).clamp(0.0, ELIG_CAP)
    ep_fwd = torch.where(ep_raw < post_ca_cut, torch.zeros_like(ep_raw), ep_raw)
    ep_soft = ep_raw * torch.sigmoid(25.0 * (ep_raw - post_ca_cut))
    ep_new = _ste_blend(ep_soft, ep_fwd, q_alpha)

    rate_new = rdec * rate + (1.0 - rdec) * hn.abs()

    e_elig_pre = (elig_new * elig_new).sum(dim=-1, keepdim=True)
    mup_dw_scale = torch.rsqrt(e_elig_pre + 1.0).unsqueeze(-1)

    pair_f = plastic_pair_mask.to(W_T.dtype)
    ep_scale = torch.tanh(ELIG_CAP * elig_new)
    coact_gate = (ep_scale.unsqueeze(2) * torch.tanh(ELIG_CAP * ep_new.unsqueeze(1))) * pair_f
    tag_gate = torch.tanh(ELIG_CAP * S1_T.abs()) * pair_f
    active_gate = (coact_gate + tag_gate).clamp(0.0, 1.0)

    eval_mask_hard = (((elig_new.unsqueeze(2) > 1e-6) & (ep_new.unsqueeze(1) > 1e-6)) | (S1_T.abs() > 1e-6)) & plastic_pair_mask
    plast_cnt_hard = eval_mask_hard.to(W_T.dtype).sum(dim=(1, 2))
    plast_cnt_soft = active_gate.sum(dim=(1, 2))
    plast_cnt = _ste_blend(plast_cnt_soft, plast_cnt_hard, q_alpha)

    x_pre = torch.stack([h_prev, elig_new], dim=-1)
    z_pre = torch.matmul(x_pre, l_w1[:, 0:2].t())
    x_post_dyn = torch.stack([hn, ep_new, un, cur_0, cur_1, dn], dim=-1)
    z_post_dyn = torch.matmul(x_post_dyn, l_w1[:, 2:8].t())
    z_bde = (blood_dE.unsqueeze(-1) * l_w1[:, 10].unsqueeze(0)).unsqueeze(1).unsqueeze(2)

    w_e = l_w1[:, 8:10]
    b_e = l_w1[:, 11]
    z = (
        W_T.unsqueeze(-1) * w_e[:, 0]
        + S1_T.unsqueeze(-1) * w_e[:, 1]
        + b_e
        + z_pre.unsqueeze(2)
        + z_post_dyn.unsqueeze(1)
        + z_bde
    )
    a_e = F.silu(z)
    o_e = torch.matmul(a_e, l_w2.t())

    dw = active_gate * W_BOUND * torch.tanh(o_e[..., 0])
    ds1 = coact_gate * torch.tanh(o_e[..., 1])
    s1_dec = torch.sigmoid((s1_p[0] + o_e[..., 2]).clamp(-16.0, 16.0))

    W_raw = W_T + mup_dw_scale * dw
    W_clamped = W_raw.clamp(-4.0, 4.0)
    W_q = _quant_int8_torch(W_raw)
    W_new = _ste_blend(W_clamped, W_q, q_alpha, grad_src=W_raw)

    s1_raw = (s1_dec * S1_T + ds1).clamp(-4.0, 4.0)
    s1_fwd = torch.where(s1_raw.abs() < Q_INV, torch.zeros_like(s1_raw), s1_raw)
    s1_soft = s1_raw * torch.sigmoid(25.0 * (s1_raw.abs() - Q_INV))
    S1_new = _ste_blend(s1_soft, s1_fwd, q_alpha)

    spike_sum = hn.abs().sum(dim=-1)
    fire_cnt_hard = (h_prev.abs() > 1e-6).float().sum(dim=-1)
    fire_cnt_soft = torch.tanh(10.0 * h_prev.abs()).sum(dim=-1)
    fire_cnt = _ste_blend(fire_cnt_soft, fire_cnt_hard, q_alpha)

    return (
        W_new, S1_new, u_new, hn, h1_new, elig_new, ep_new, cdec, rate_new,
        g_inh_new, cur_0, cur_1, spike_sum, fire_cnt, plast_cnt,
    )


_COMPILED_STEP_STE = torch.compile(_forward_step_ste_core, dynamic=False)


def _full_ecology_tick_core(
    c_w1: torch.Tensor,
    c_w2: torch.Tensor,
    l_w1: torch.Tensor,
    l_w2: torch.Tensor,
    s1_p: torch.Tensor,
    pv_p: torch.Tensor,
    W_T: torch.Tensor,
    S1_T: torch.Tensor,
    u: torch.Tensor,
    h: torch.Tensor,
    h1: torch.Tensor,
    elig: torch.Tensor,
    elig_post: torch.Tensor,
    ca_dec: torch.Tensor,
    rate: torch.Tensor,
    g_inh: torch.Tensor,
    agc_var: torch.Tensor,
    prev_w_self_in: torch.Tensor,
    prev_a_mag_in: torch.Tensor,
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
    is_seq: torch.Tensor,
    w_tgt0_now: torch.Tensor,
    E_food_now: torch.Tensor,
    c_att_now: torch.Tensor,
    is_win_end: torch.Tensor,
    w_ext_t_step: torch.Tensor,
    x_rest_t_step: torch.Tensor,
    eps_t_step: torch.Tensor,
    q_ear_t: torch.Tensor,
    q_mouth_t: torch.Tensor,
    wtgt_w_all: torch.Tensor,
    b_arange: torch.Tensor,
    C_basal_t: torch.Tensor,
    C_spk_t: torch.Tensor,
    c_hid_t: torch.Tensor,
    c_spk_t: torch.Tensor,
    c_ves_t: torch.Tensor,
    c_plt_t: torch.Tensor,
    atp_denom_t: torch.Tensor,
    is_cort_mask: torch.Tensor,
    plastic_pair_mask: torch.Tensor,
    q_alpha_t: torch.Tensor,
    beta_hn_t: torch.Tensor,
    post_ca_cut_t: torch.Tensor,
    hf_t: torch.Tensor,
    enable_self_hear: bool,
) -> Tuple[torch.Tensor, ...]:
    B = step_prog.shape[0]
    zeros_b = torch.zeros_like(step_prog)
    ones_b = torch.ones_like(step_prog)
    zeros_l = torch.zeros_like(curr_win_step)

    entered_new = in_win & (wid_now != pwid_loc)
    curr_win_step = torch.where(entered_new, zeros_l, curr_win_step)
    step_prog = torch.where(entered_new, zeros_b, step_prog)
    step_intel = torch.where(entered_new, zeros_b, step_intel)
    win_pending_gain = torch.where(entered_new, zeros_b, win_pending_gain)
    win_pending_loss = torch.where(entered_new, zeros_b, win_pending_loss)

    ext_atten = 1.0 / (1.0 + 4.0 * prev_a_mag_in)
    if enable_self_hear:
        w_air = prev_w_self_in + ext_atten.unsqueeze(-1) * w_ext_t_step
    else:
        w_air = ext_atten.unsqueeze(-1) * w_ext_t_step
    r_ear = torch.bmm(q_ear_t, w_air.unsqueeze(-1)).squeeze(-1)

    agc_var = 0.98 * agc_var + 0.02 * (r_ear * r_ear)
    moc_atten = 1.0 / (1.0 + 1.25 * prev_a_mag_in)
    s_ear = moc_atten.unsqueeze(-1) * (1.5 * torch.tanh(r_ear / torch.sqrt(agc_var + 0.04)))
    coch_in = torch.stack([s_ear, -s_ear], dim=-1).reshape(B, N_COCH)

    x_t = torch.cat([coch_in, x_rest_t_step], dim=-1)

    bde_t = torch.tanh(pdE_in * 0.1)
    be_raw = (E_loc - 100.0) / 100.0
    be_t = be_raw + (be_raw.clamp(-1.0, 2.0) - be_raw).detach()

    (W_T, S1_T, u, h, h1, elig, elig_post, ca_dec, rate,
     g_inh, _cur0_t, _cur1_t, spk_sum, fcnt, pcnt) = _forward_step_ste_core(
        c_w1, c_w2, l_w1, l_w2, s1_p, pv_p,
        W_T, S1_T, u, h, h1, elig, elig_post, ca_dec, rate, g_inh,
        x_t, bde_t, be_t, eps_t_step, is_cort_mask, plastic_pair_mask,
        q_alpha_t, beta_hn_t, post_ca_cut_t,
    )

    h_m = h[:, OFF_PHON:OFF_PHON + N_PHON].reshape(B, WAVE_DIM, 2)
    ap = h_m[..., 0]
    am = h_m[..., 1]
    raw_effort = (ap + am).sum(dim=-1)
    a_raw = ap - am
    a_sq = (a_raw * a_raw).sum(dim=-1)
    a_norm_safe = torch.sqrt(a_sq + 1e-12)
    a_norm_hard = torch.where(a_sq > 0.0, torch.sqrt(a_sq.clamp(min=1e-24)), zeros_b)
    a_norm = _ste_blend(a_norm_safe, a_norm_hard, q_alpha_t, grad_src=a_norm_safe)
    bus_scale = torch.where(a_norm > 1.0, 1.0 / a_norm.clamp(min=1.0), ones_b)
    a_mag = a_norm * bus_scale
    a_tilde = a_raw * bus_scale.unsqueeze(-1)
    w_self = torch.bmm(q_mouth_t, a_tilde.unsqueeze(-1)).squeeze(-1)

    step_atp = (
        c_hid_t * hf_t
        + c_spk_t * (spk_sum / atp_denom_t)
        + c_ves_t * (fcnt / atp_denom_t)
        + c_plt_t * (pcnt / atp_denom_t)
    )

    rem = (1.0 - step_prog).clamp(min=0.0)
    rem_open = rem > 1e-6
    has_act = a_mag > 1e-8
    safe_a_mag = a_mag.clamp(min=1e-8)
    du_any = torch.where(rem_open & has_act, torch.minimum(rem, a_mag), zeros_b)

    loss_unk = torch.where(
        rem_open,
        c_att_now * du_any,
        torch.where(a_mag > 0.0, 0.25 * c_att_now * a_mag, zeros_b),
    )
    step_prog_unk = torch.where(rem_open & has_act, step_prog + du_any, step_prog)

    dot_1 = (w_self * w_tgt0_now).sum(dim=-1)
    cos_1 = (dot_1 / safe_a_mag).clamp(-1.0, 1.0)
    p_par_1 = torch.where(is_l1 & has_act & (cos_1 > 0.0), cos_1 * cos_1, zeros_b)
    a_hit_1 = a_mag * p_par_1
    du_hit_1 = torch.where(rem_open & has_act, du_any * p_par_1, zeros_b)
    du_off_1 = du_any - du_hit_1
    gain_1 = torch.where(is_l1 & rem_open, E_food_now * du_hit_1, zeros_b)
    loss_1 = torch.where(
        rem_open,
        c_att_now * du_off_1,
        torch.where(a_mag > 0.0, 0.25 * c_att_now * a_mag, zeros_b),
    )
    step_prog_1 = torch.where(rem_open & has_act, step_prog + du_any, step_prog)
    step_intel_1 = torch.where(rem_open & has_act, step_intel + du_hit_1, step_intel)

    seq_open = is_seq & (curr_win_step < L_now)
    w_tgt_s = wtgt_w_all[b_arange, safe_wid_now, curr_win_step.clamp(min=0, max=MAX_SEQ_LEN - 1)]
    dot_s = (w_self * w_tgt_s).sum(dim=-1)
    cos_s = (dot_s / safe_a_mag).clamp(-1.0, 1.0)
    p_par_s = torch.where(seq_open & has_act & (cos_s > 0.0), cos_s * cos_s, zeros_b)
    a_hit_s = a_mag * p_par_s
    du_s = torch.where(seq_open & rem_open & has_act, du_any, zeros_b)
    du_hit_s = torch.where(seq_open & rem_open & has_act, du_s * p_par_s, zeros_b)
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
        torch.where(a_mag > 0.0, 0.25 * c_att_now * a_mag, zeros_b),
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

    spk_cost = C_spk_t * raw_effort
    dE = R_gain_settled - R_loss_settled - C_basal_t - step_atp - spk_cost
    E_raw = E_loc + dE
    E_next = E_raw + (E_raw.clamp(min=0.0, max=300.0) - E_raw).detach()

    is_adult_eval = is_l1 | seq_open
    a_hit_eval = torch.where(is_l1, a_hit_1, torch.where(seq_open, a_hit_s, zeros_b)).detach()
    a_tot_eval = torch.where(is_adult_eval, a_mag, zeros_b).detach()

    return (
        W_T, S1_T, u, h, h1, elig, elig_post, ca_dec, rate, g_inh,
        agc_var,
        w_self, a_mag, dE, E_next, curr_win_step, step_prog, step_intel,
        win_pending_gain, win_pending_loss, a_hit_eval.sum(), a_tot_eval.sum(),
        R_gain_settled, R_loss_settled, step_atp, spk_cost,
    )


_COMPILED_FULL_TICK_V58 = torch.compile(_full_ecology_tick_core, dynamic=False)


class Pure2CellDNAv58(nn.Module):
    def __init__(self, hc: int = 16, hl: int = 16, init_flat: Optional[np.ndarray] = None, u_dim: int = 4):
        super().__init__()
        self.hc = int(hc)
        self.hl = int(hl)
        self.u_dim = int(u_dim)
        self.c_in = 7 + self.u_dim
        self.c_out = 7 + 2 * self.u_dim
        if init_flat is None:
            init_flat = init_decrutched_dna(
                hc, hl, np.random.default_rng(101), u_dim=self.u_dim,
                c_base_in=7, c_base_out=7, l_in=12, l_out=3, n_tail=7,
            )
        self.c_w1 = nn.Parameter(torch.empty(hc, self.c_in))
        self.c_w2 = nn.Parameter(torch.empty(self.c_out, hc))
        self.l_w1 = nn.Parameter(torch.empty(hl, 12))
        self.l_w2 = nn.Parameter(torch.empty(3, hl))
        self.s1_p = nn.Parameter(torch.empty(1))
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
        self.s1_p.copy_(torch.from_numpy(raw[off:off + 1]))
        off += 1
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
            self.s1_p.detach().cpu().numpy().reshape(-1),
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
    ) -> torch.Tensor:
        """Differentiable evolved morphogenesis with tabula-rasa motor birth (W0[:, :, :N_BND] === 0.0, exact int8 parity at q_alpha=1.0)."""
        z_cell = torch.from_numpy(raw_traits["z_cell"]).to(device)
        g_coch = torch.from_numpy(raw_traits["g_coch"]).to(device)
        g_spk = torch.from_numpy(raw_traits["g_spk"]).to(device)
        u_cc = torch.from_numpy(raw_traits["u_cc"]).to(device)
        g_cc = torch.from_numpy(raw_traits["g_cc"]).to(device)

        B, n_hid = z_cell.shape
        W0 = torch.zeros((B, N, N), device=device, dtype=torch.float32)
        if n_hid <= 0:
            return W0

        sens_th = self.dev_p[0].clamp(-3.0, 3.0)
        if use_ste:
            sens_th = self.dev_p[0] + (sens_th - self.dev_p[0]).detach()
        sens_sig = F.softplus(self.dev_p[1])
        cc_p = 0.20 * torch.sigmoid(-self.dev_p[2])
        cc_sig = 0.5 * torch.sigmoid(self.dev_p[3])

        m_sens_hard = (z_cell > sens_th).to(torch.float32)
        m_cc_hard = (u_cc < cc_p).to(torch.float32)

        if use_ste:
            m_sens_soft = torch.sigmoid(4.0 * (z_cell - sens_th))
            m_sens = (1.0 - q_alpha) * m_sens_soft + q_alpha * (m_sens_soft + (m_sens_hard - m_sens_soft).detach())
            m_cc_soft = torch.sigmoid(18.0 * (cc_p - u_cc)) * (u_cc < 1.5).to(torch.float32)
            m_cc = (1.0 - q_alpha) * m_cc_soft + q_alpha * (m_cc_soft + (m_cc_hard - m_cc_soft).detach())

            w_coch_raw = sens_sig * g_coch * m_sens.unsqueeze(1)
            w_spk_raw = sens_sig * g_spk * m_sens.unsqueeze(1)
            w_cc_raw = cc_sig * g_cc * m_cc

            def _qat(x: torch.Tensor) -> torch.Tensor:
                xq = _quant_int8_torch(x)
                xc = x.clamp(-4.0, 4.0)
                return (1.0 - q_alpha) * (x + (xc - x).detach()) + q_alpha * (x + (xq - x).detach())

            W0 = W0.clone()
            W0[:, :N_COCH, N_BND:] = _qat(w_coch_raw)
            W0[:, OFF_SPK:OFF_SPK + N_SPK, N_BND:] = _qat(w_spk_raw)
            W0[:, N_BND:, N_BND:] = _qat(w_cc_raw)
        else:
            W0[:, :N_COCH, N_BND:] = _quant_int8_torch(sens_sig * g_coch) * m_sens_hard.unsqueeze(1)
            W0[:, OFF_SPK:OFF_SPK + N_SPK, N_BND:] = _quant_int8_torch(sens_sig * g_spk) * m_sens_hard.unsqueeze(1)
            W0[:, N_BND:, N_BND:] = _quant_int8_torch(cc_sig * g_cc) * m_cc_hard

        return W0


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
    is_plast_post = ((idx >= OFF_PHON) & (idx < OFF_SPK)) | (idx >= N_BND)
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

    model = Pure2CellDNAv58(hc, hl, init_flat=dna_np, u_dim=u_dim).to(device)
    with torch.no_grad():
        W_T = model.build_birth_tensors_torch(traits, N, device, use_ste=True, q_alpha=1.0)
    W_init = W_T.clone()
    S1_T = torch.zeros_like(W_T)
    u = torch.zeros(B, N, u_dim, device=device)
    h = torch.zeros(B, N, device=device)
    h1 = torch.zeros(B, N, device=device)
    elig = torch.zeros(B, N, device=device)
    elig_post = torch.zeros(B, N, device=device)
    ca_dec = torch.zeros(B, N, device=device)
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
    q_ear_b = batch["q_ear"].reshape(B, WAVE_DIM, WAVE_DIM).astype(np.float32)
    q_mouth_b = batch["q_mouth"].reshape(B, WAVE_DIM, WAVE_DIM).astype(np.float32)
    nw_b = batch["num_wins"]

    E = np.full(B, cfg["E_init"], dtype=np.float64)
    cum_net_E = np.zeros(B, dtype=np.float64)
    food_gain = np.zeros(B, dtype=np.float64)
    toxin_loss = np.zeros(B, dtype=np.float64)
    brain_atp = np.zeros(B, dtype=np.float64)
    speak_atp = np.zeros(B, dtype=np.float64)
    repro = np.zeros(B, dtype=np.int32)
    ticks_alive = np.zeros(B, dtype=np.int32)
    alive_org = np.ones(B, dtype=bool)
    prev_dE = np.zeros(B, dtype=np.float64)
    prev_w_self = np.zeros((B, WAVE_DIM), dtype=np.float32)
    prev_a_mag = np.zeros(B, dtype=np.float32)
    agc_var = np.zeros((B, WAVE_DIM), dtype=np.float32)
    w_p = np.zeros((B, WAVE_DIM), dtype=np.float64)
    w_Q = np.zeros((B, WAVE_DIM, WAVE_DIM), dtype=np.float64)
    last_seen_win = np.full(B, -1, dtype=np.int32)
    curr_win_step = np.zeros(B, dtype=np.int32)
    step_prog = np.zeros(B, dtype=np.float64)
    step_intel = np.zeros(B, dtype=np.float64)
    win_pending_gain = np.zeros(B, dtype=np.float64)
    win_pending_loss = np.zeros(B, dtype=np.float64)

    eps_t_all = torch.from_numpy(traits["eps"]).to(device)
    q_one_t = torch.tensor(1.0, device=device, dtype=torch.float32)
    beta_ref_t = torch.tensor(8.0, device=device, dtype=torch.float32)
    cut_ref_t = torch.tensor(Q_INV, device=device, dtype=torch.float32)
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
                w_ext = BYTE_WAVE_LUT_NP[u8_val]
                ext_atten = np.float32(1.0 / (1.0 + 4.0 * float(prev_a_mag[b])))
                w_air = prev_w_self[b] + ext_atten * w_ext
                r_ear = q_ear_b[b] @ w_air
                agc_var[b] = np.float32(0.98) * agc_var[b] + np.float32(0.02) * (r_ear * r_ear)
                moc_atten = np.float32(1.0 / (1.0 + 1.25 * float(prev_a_mag[b])))
                s_ear = moc_atten * (np.float32(1.5) * np.tanh(r_ear / np.sqrt(agc_var[b] + np.float32(0.04))))
                x_np[b, 0:N_COCH:2] = s_ear
                x_np[b, 1:N_COCH:2] = -s_ear
                # Permanent Zero Vocal Clamp: x_np[b, OFF_PHON:OFF_PHON + N_PHON] === 0.0 unconditionally!
                x_np[b, OFF_SPK:OFF_SPK + N_SPK] = spk_b[b, t, :]

            bde_t = torch.from_numpy(np.tanh(prev_dE * 0.1).astype(np.float32)).to(device)
            be_t = torch.from_numpy(np.clip((E - cfg["E_init"]) / cfg["E_init"], -1.0, 2.0).astype(np.float32)).to(device)
            x_t = torch.from_numpy(x_np).to(device)

            (W_new, S1_new, u_n, h_n, h1_n, el_n, ep_n, cd_n, rt_n,
             ginh_n, cur0_t, cur1_t, spk_sum_t, fcnt_t, pcnt_t) = _COMPILED_STEP_STE(
                model.c_w1, model.c_w2, model.l_w1, model.l_w2, model.s1_p, model.pv_p,
                W_T, S1_T, u, h, h1, elig, elig_post, ca_dec, rate, g_inh,
                x_t, bde_t, be_t, eps_t_all[:, t, :], is_cort_mask, pair_mask,
                q_one_t, beta_ref_t, cut_ref_t,
            )

            amask = torch.from_numpy(alive_org).to(device)
            W_T = torch.where(amask[:, None, None], W_new, W_T)
            S1_T = torch.where(amask[:, None, None], S1_new, S1_T)
            u = torch.where(amask[:, None, None], u_n, u)
            h = torch.where(amask[:, None], h_n, h)
            h1 = torch.where(amask[:, None], h1_n, h1)
            elig = torch.where(amask[:, None], el_n, elig)
            elig_post = torch.where(amask[:, None], ep_n, elig_post)
            ca_dec = torch.where(amask[:, None], cd_n, ca_dec)
            rate = torch.where(amask[:, None], rt_n, rate)
            g_inh = torch.where(amask, ginh_n, g_inh)

            h_phon = h[:, OFF_PHON:OFF_PHON + N_PHON].cpu().numpy().astype(np.float64).reshape(B, WAVE_DIM, 2)
            ap_now = h_phon[:, :, 0]
            am_now = h_phon[:, :, 1]
            raw_effort_now = (ap_now + am_now).sum(axis=1)
            a_raw_now = ap_now - am_now
            a_norm_now = np.sqrt((a_raw_now * a_raw_now).sum(axis=1))
            bus_scale_now = np.where(a_norm_now > 1.0, 1.0 / np.maximum(1.0, a_norm_now), 1.0)
            a_mag_now = a_norm_now * bus_scale_now
            a_tilde_now = a_raw_now * bus_scale_now[:, None]
            w_self_now = np.einsum("bij,bj->bi", q_mouth_b.astype(np.float64), a_tilde_now)

            atp_denom = float(N) if cfg["c_hid_maint"] > 0.0 else float(N_BND)
            mspk_np = spk_sum_t.cpu().numpy() / atp_denom
            ffrac_np = fcnt_t.cpu().numpy() / atp_denom
            pload_np = pcnt_t.cpu().numpy() / atp_denom

            for b in range(B):
                if not alive_org[b]:
                    continue
                prev_w_self[b] = w_self_now[b].astype(np.float32)
                prev_a_mag[b] = np.float32(a_mag_now[b])
                raw_eff = float(raw_effort_now[b])
                a_mag = float(a_mag_now[b])
                w_p[b] += a_mag * w_self_now[b]
                w_Q[b] += np.outer(w_self_now[b], w_self_now[b])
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
                            if a_mag > 1e-8:
                                du = min(rem, a_mag)
                                step_prog[b] += du
                                tick_loss = c_att * du
                        elif a_mag > 0.0:
                            tick_loss = 0.25 * c_att * a_mag
                    elif L == 1:
                        tgt_u8 = int(wtgt_b[b, wid, 0])
                        if tgt_u8 != 0 and a_mag > 1e-8:
                            cos_h = min(1.0, float(np.dot(w_self_now[b], BYTE_WAVE_LUT_NP[tgt_u8].astype(np.float64))) / a_mag)
                            p_par = cos_h * cos_h if cos_h > 0.0 else 0.0
                        else:
                            p_par = 0.0
                        e_win = _food_for_cat_py(cfg, stage, cat)
                        rem = 1.0 - step_prog[b]
                        if rem > 1e-6:
                            if a_mag > 1e-8:
                                du = min(rem, a_mag)
                                step_prog[b] += du
                                du_hit = du * p_par
                                du_off = du - du_hit
                                step_intel[b] += du_hit
                                tick_gain = e_win * du_hit
                                tick_loss = c_att * du_off
                        elif a_mag > 0.0:
                            tick_loss = 0.25 * c_att * a_mag
                    else:
                        e_win = _food_for_cat_py(cfg, stage, cat)
                        if curr_win_step[b] < L:
                            tgt_u8 = int(wtgt_b[b, wid, curr_win_step[b]])
                            if tgt_u8 != 0 and a_mag > 1e-8:
                                cos_h = min(1.0, float(np.dot(w_self_now[b], BYTE_WAVE_LUT_NP[tgt_u8].astype(np.float64))) / a_mag)
                                p_par = cos_h * cos_h if cos_h > 0.0 else 0.0
                            else:
                                p_par = 0.0
                            rem = 1.0 - step_prog[b]
                            if rem > 1e-6:
                                if a_mag > 1e-8:
                                    du = min(rem, a_mag)
                                    step_prog[b] += du
                                    du_hit = du * p_par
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
                            elif a_mag > 0.0:
                                tick_loss = 0.25 * c_att * a_mag
                        elif a_mag > 0.0:
                            tick_loss = 0.25 * c_att * a_mag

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
                spk_cost = cfg["C_speak_ATP"] * (raw_eff * INV_SQRT8 if stage == STAGE_LEGACY_V16 else raw_eff)
                dE = R_gain - R_loss - cfg["C_basal"] - step_atp - spk_cost
                E[b] += dE
                cum_net_E[b] += dE
                food_gain[b] += R_gain
                toxin_loss[b] += R_loss
                brain_atp[b] += step_atp
                speak_atp[b] += spk_cost
                prev_dE[b] = dE
                ticks_alive[b] += 1
                while E[b] >= cfg["E_cap"]:
                    E[b] -= cfg["E_export"]
                    repro[b] += 1
                if E[b] <= 0.0:
                    E[b] = 0.0
                    alive_org[b] = False

    rho_vocal = np.zeros(B, dtype=np.float64)
    for b in range(B):
        Z_b = float(np.trace(w_Q[b]))
        if Z_b > 1e-8:
            inv_Z = 1.0 / Z_b
            mu_b = w_p[b] * inv_Z
            sig_b = w_Q[b] * inv_Z - np.outer(mu_b, mu_b)
            tr_sig = float(np.trace(sig_b))
            if tr_sig > 1e-12:
                frob_sq = float(np.sum(sig_b * sig_b))
                d_eff = (tr_sig * tr_sig) / (frob_sq + 1e-12)
                iso = min(1.0, max(0.0, (d_eff - 1.0) / 3.5))
                rho_vocal[b] = iso * math.tanh(0.5 * Z_b)

    if stage == STAGE_LEGACY_V16:
        fitness = (cum_net_E + 25.0 * repro + 0.005 * ticks_alive).astype(np.float32)
    else:
        net_h = food_gain - toxin_loss
        act_atp = brain_atp + speak_atp
        fitness = np.where(
            net_h > 0.0,
            rho_vocal * (net_h / (1.0 + 0.06 * act_atp) + 25.0 * repro),
            net_h - 0.05 * act_atp,
        ).astype(np.float32)
    wl1 = (W_T - W_init).abs().sum(dim=(1, 2)).cpu().numpy().astype(np.float32)
    return fitness, wl1


def metabolic_meta_bptt_loss(
    model: Pure2CellDNAv58,
    batch: Dict[str, np.ndarray],
    N: int,
    base_seed: int,
    device: torch.device,
    q_alpha: float = 1.0,
    beta_hn: float = 8.0,
    post_ca_cut: float = Q_INV,
    enable_self_hear: bool = True,
    stage: int = 1,
    toxin_scale: float = 1.0,
    atp_scale: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Zero-Knob Native-Stream Metabolic Meta-BPTT consuming `SymbolicEcologyGeneratorV58.generate_batch`
    keys directly (`u8, spk, win_id, win_tgt, win_len, win_cat, perm_phon`) with hard-locked
    `toxin_scale == 1.0` and `atp_scale == 1.0` (100% immutable v58 Actuator Bus Power Conservation,
    Attwell-Laughlin `c_hid_maint = 0.0`, Linear 1.0-Slot Impulse Settlement, and P0-1 Terminal Window
    Settlement). At `q_alpha = 1.0, post_ca_cut = Q_INV`, forward energy matches C++17 `dfit < 1e-3`!"""
    if float(toxin_scale) != 1.0 or float(atp_scale) != 1.0:
        raise ValueError(
            f"StreamLM v58 Zero-Knob Contract violated: toxin_scale={toxin_scale}, atp_scale={atp_scale} (must be 1.0!)"
        )

    B, T = batch["u8"].shape
    traits = build_birth_raw_np(B, N, T, base_seed)
    W_T = model.build_birth_tensors_torch(traits, N, device, use_ste=True, q_alpha=q_alpha)
    S1_T = torch.zeros_like(W_T)
    u = torch.zeros(B, N, model.u_dim, device=device)
    h = torch.zeros(B, N, device=device)
    h1 = torch.zeros(B, N, device=device)
    elig = torch.zeros(B, N, device=device)
    elig_post = torch.zeros(B, N, device=device)
    ca_dec = torch.zeros(B, N, device=device)
    rate = torch.zeros(B, N, device=device)
    g_inh = torch.zeros(B, device=device)

    z0 = 0.0 * model.c_w1[0, 0]
    if torch.is_grad_enabled():
        W_T = W_T + z0
        S1_T = S1_T + z0
        u = u + z0
        h = h + z0
        h1 = h1 + z0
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
    q_ear_t = torch.from_numpy(batch["q_ear"].reshape(B, WAVE_DIM, WAVE_DIM).astype(np.float32)).to(device)
    q_mouth_t = torch.from_numpy(batch["q_mouth"].reshape(B, WAVE_DIM, WAVE_DIM).astype(np.float32)).to(device)
    stages_b = (
        np.asarray(batch["stages"], dtype=np.int32)
        if "stages" in batch
        else np.full(B, int(stage), dtype=np.int32)
    )
    wfood_b, wcatt_b = _precompute_window_physics_v58(batch, stages_b)

    wtgt_w_all = torch.from_numpy(BYTE_WAVE_LUT_NP[wtgt_b]).to(device)  # [B, max_wins, 3, 8]
    w_ext_all_t = torch.from_numpy(BYTE_WAVE_LUT_NP[u8_b]).to(device)   # [B, T, 8]

    # Permanent Zero Vocal Clamp: x_rest_np[..., 0:N_PHON] === 0.0 on EVERY tick 0..T-1!
    x_rest_np = np.zeros((B, T, N - N_COCH), dtype=np.float32)
    x_rest_np[:, :, (OFF_SPK - N_COCH):(OFF_SPK - N_COCH + N_SPK)] = spk_b
    x_rest_all_t = torch.from_numpy(x_rest_np).to(device)
    eps_all_t = torch.from_numpy(traits["eps"]).to(device)

    C_basal_v = np.zeros(B, dtype=np.float32)
    C_spk_v = np.zeros(B, dtype=np.float32)
    c_hid_v = np.zeros(B, dtype=np.float32)
    c_spk_v = np.zeros(B, dtype=np.float32)
    c_ves_v = np.zeros(B, dtype=np.float32)
    c_plt_v = np.zeros(B, dtype=np.float32)
    atp_denom_v = np.zeros(B, dtype=np.float32)
    for b in range(B):
        stg_b = int(stages_b[b])
        c = stage_energy_params_py(stg_b, 1.0)
        C_basal_v[b] = c["C_basal"]
        C_spk_v[b] = c["C_speak_ATP"] * (INV_SQRT8 if stg_b == STAGE_LEGACY_V16 else 1.0)
        c_hid_v[b] = c["c_hid_maint"]
        c_spk_v[b] = c["c_spike_atp"]
        c_ves_v[b] = c["c_vesicle_atp"]
        c_plt_v[b] = c["c_plast_atp"]
        atp_denom_v[b] = float(N) if c["c_hid_maint"] > 0.0 else float(N_BND)

    C_basal_t = torch.from_numpy(C_basal_v).to(device)
    C_spk_t = torch.from_numpy(C_spk_v).to(device)
    c_hid_t = torch.from_numpy(c_hid_v).to(device)
    c_spk_t = torch.from_numpy(c_spk_v).to(device)
    c_ves_t = torch.from_numpy(c_ves_v).to(device)
    c_plt_t = torch.from_numpy(c_plt_v).to(device)
    atp_denom_t = torch.from_numpy(atp_denom_v).to(device)

    wid_t_all = torch.from_numpy(wid_b.astype(np.int64)).to(device)
    wlen_t_all = torch.from_numpy(wlen_b.astype(np.int64)).to(device)
    wfood_t_all = torch.from_numpy(wfood_b.astype(np.float32)).to(device)
    wcatt_t_all = torch.from_numpy(wcatt_b.astype(np.float32)).to(device)
    b_arange = torch.arange(B, device=device)

    E_loc = torch.full((B,), 100.0, device=device) + z0
    pdE_loc = torch.zeros(B, device=device) + z0
    prev_w_self = torch.zeros(B, WAVE_DIM, device=device) + z0
    prev_a_mag = torch.zeros(B, device=device) + z0
    agc_var_t = torch.zeros(B, WAVE_DIM, device=device) + z0
    pwid_loc = torch.full((B,), -1, dtype=torch.long, device=device)
    curr_win_step = torch.zeros(B, dtype=torch.long, device=device)
    step_prog = torch.zeros(B, device=device)
    step_intel = torch.zeros(B, device=device)
    win_pending_gain = torch.zeros(B, device=device)
    win_pending_loss = torch.zeros(B, device=device)

    total_surr_energy = torch.zeros(B, device=device)
    total_food_gain = torch.zeros(B, device=device)
    total_toxin_loss = torch.zeros(B, device=device)
    total_brain_atp = torch.zeros(B, device=device)
    total_speak_atp = torch.zeros(B, device=device)
    w_p = torch.zeros(B, WAVE_DIM, device=device) + z0
    w_Q = torch.zeros(B, WAVE_DIM, WAVE_DIM, device=device) + z0
    adult_hit_sum_t = torch.zeros((), device=device, dtype=torch.float32)
    adult_tot_sum_t = torch.zeros((), device=device, dtype=torch.float32)

    q_alpha_t = torch.tensor(float(q_alpha), device=device, dtype=torch.float32)
    beta_hn_t = torch.tensor(float(beta_hn), device=device, dtype=torch.float32)
    post_ca_cut_t = torch.tensor(float(post_ca_cut), device=device, dtype=torch.float32)
    hf_t = torch.tensor(1.0 if (N - N_BND) > 0 else 0.0, device=device, dtype=torch.float32)

    in_win_all = wid_t_all >= 0
    safe_wid_all = wid_t_all.clamp(min=0)
    b_idx_2d = b_arange.unsqueeze(1).expand(B, T)
    L_t_all = torch.where(in_win_all, wlen_t_all[b_idx_2d, safe_wid_all], torch.zeros_like(wid_t_all))
    is_unk_all = in_win_all & (L_t_all == 0)
    is_l1_all = in_win_all & (L_t_all == 1)
    is_seq_all = in_win_all & (L_t_all >= 2)
    w_tgt0_all = wtgt_w_all[b_idx_2d, safe_wid_all, 0]  # [B, T, 8]
    E_food_t_all = wfood_t_all[b_idx_2d, safe_wid_all]
    c_att_t_all = wcatt_t_all[b_idx_2d, safe_wid_all]
    is_win_end_all = torch.empty_like(in_win_all)
    if T > 1:
        is_win_end_all[:, :-1] = in_win_all[:, :-1] & (wid_t_all[:, 1:] != wid_t_all[:, :-1])
    is_win_end_all[:, -1] = in_win_all[:, -1]

    def _run_ticks_chunk(
        t_start: int,
        t_end: int,
        c_w1_p: torch.Tensor,
        c_w2_p: torch.Tensor,
        l_w1_p: torch.Tensor,
        l_w2_p: torch.Tensor,
        s1_p_p: torch.Tensor,
        pv_p_p: torch.Tensor,
        W_c: torch.Tensor,
        S1_c: torch.Tensor,
        u_c: torch.Tensor,
        h_c: torch.Tensor,
        h1_c: torch.Tensor,
        elig_c: torch.Tensor,
        epost_c: torch.Tensor,
        cadec_c: torch.Tensor,
        rate_c: torch.Tensor,
        ginh_c: torch.Tensor,
        agc_c: torch.Tensor,
        pw_c: torch.Tensor,
        pam_c: torch.Tensor,
        pde_c: torch.Tensor,
        e_c: torch.Tensor,
        pwid_c: torch.Tensor,
        cws_c: torch.Tensor,
        sprog_c: torch.Tensor,
        sintel_c: torch.Tensor,
        wpg_c: torch.Tensor,
        wpl_c: torch.Tensor,
        tsurr_c: torch.Tensor,
        tfood_c: torch.Tensor,
        ttox_c: torch.Tensor,
        tbatp_c: torch.Tensor,
        tsatp_c: torch.Tensor,
        wp_c: torch.Tensor,
        wq_c: torch.Tensor,
        ahit_c: torch.Tensor,
        atot_c: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        for t in range(t_start, t_end):
            W_c = _clip_state_grad(W_c, 0.12, 0.995)
            S1_c = _clip_state_grad(S1_c, 0.20, 0.995)
            u_c = _clip_state_grad(u_c, 0.65, 0.92)
            h_c = _clip_state_grad(h_c, 0.65, 0.92)
            h1_c = _clip_state_grad(h1_c, 0.65, 0.92)
            elig_c = _clip_state_grad(elig_c, 0.65, 0.92)
            epost_c = _clip_state_grad(epost_c, 0.65, 0.92)
            cadec_c = _clip_state_grad(cadec_c, 0.65, 0.92)
            rate_c = _clip_state_grad(rate_c, 0.65, 0.92)
            ginh_c = _clip_state_grad(ginh_c, 0.65, 0.92)
            pw_in = _clip_state_grad(pw_c, 0.65, 0.92)
            pam_in = _clip_state_grad(pam_c, 0.65, 0.92)
            pde_in = _clip_state_grad(pde_c, 0.65, 0.92)
            agc_in = _clip_state_grad(agc_c, 0.65, 0.92)

            (W_c, S1_c, u_c, h_c, h1_c, elig_c, epost_c, cadec_c, rate_c, ginh_c,
             agc_c,
             pw_c, pam_c, dE, E_next, cws_c, sprog_c, sintel_c,
             wpg_c, wpl_c, hit_t, tot_t,
             r_gain_t, r_loss_t, batp_t, satp_t) = _COMPILED_FULL_TICK_V58(
                c_w1_p, c_w2_p, l_w1_p, l_w2_p, s1_p_p, pv_p_p,
                W_c, S1_c, u_c, h_c, h1_c, elig_c, epost_c, cadec_c, rate_c, ginh_c,
                agc_in,
                pw_in, pam_in, pde_in, e_c, pwid_c, cws_c, sprog_c, sintel_c,
                wpg_c, wpl_c,
                wid_t_all[:, t], in_win_all[:, t], safe_wid_all[:, t], L_t_all[:, t],
                is_unk_all[:, t], is_l1_all[:, t],
                is_seq_all[:, t], w_tgt0_all[:, t, :], E_food_t_all[:, t], c_att_t_all[:, t],
                is_win_end_all[:, t], w_ext_all_t[:, t, :], x_rest_all_t[:, t, :],
                eps_all_t[:, t, :],
                q_ear_t, q_mouth_t, wtgt_w_all, b_arange,
                C_basal_t, C_spk_t, c_hid_t, c_spk_t, c_ves_t, c_plt_t, atp_denom_t,
                is_cort_mask, pair_mask, q_alpha_t, beta_hn_t, post_ca_cut_t, hf_t,
                enable_self_hear,
            )
            pwid_c = wid_t_all[:, t]
            tsurr_c = tsurr_c + dE
            tfood_c = tfood_c + r_gain_t
            ttox_c = ttox_c + r_loss_t
            tbatp_c = tbatp_c + batp_t
            tsatp_c = tsatp_c + satp_t
            wp_c = wp_c + pam_c.unsqueeze(-1) * pw_c
            wq_c = wq_c + pw_c.unsqueeze(-1) * pw_c.unsqueeze(-2)
            pde_c = dE
            e_c = _clip_state_grad(E_next, 1.0, 0.995)
            ahit_c = ahit_c + hit_t
            atot_c = atot_c + tot_t
        return (
            W_c, S1_c, u_c, h_c, h1_c, elig_c, epost_c, cadec_c, rate_c, ginh_c,
            agc_c, pw_c, pam_c, pde_c, e_c, pwid_c, cws_c, sprog_c, sintel_c,
            wpg_c, wpl_c, tsurr_c, tfood_c, ttox_c, tbatp_c, tsatp_c, wp_c, wq_c,
            ahit_c, atot_c,
        )

    use_ckpt = bool(torch.is_grad_enabled() and N >= 256)
    chunk_sz = 10 if N >= 512 else 20
    if use_ckpt:
        for t0_c in range(0, T, chunk_sz):
            t1_c = min(T, t0_c + chunk_sz)
            (W_T, S1_T, u, h, h1, elig, elig_post, ca_dec, rate, g_inh,
             agc_var_t, prev_w_self, prev_a_mag, pdE_loc, E_loc, pwid_loc,
             curr_win_step, step_prog, step_intel, win_pending_gain, win_pending_loss,
             total_surr_energy, total_food_gain, total_toxin_loss, total_brain_atp,
             total_speak_atp, w_p, w_Q, adult_hit_sum_t, adult_tot_sum_t) = _torch_checkpoint(
                lambda *a, _t0=t0_c, _t1=t1_c: _run_ticks_chunk(_t0, _t1, *a),
                model.c_w1, model.c_w2, model.l_w1, model.l_w2, model.s1_p, model.pv_p,
                W_T, S1_T, u, h, h1, elig, elig_post, ca_dec, rate, g_inh,
                agc_var_t, prev_w_self, prev_a_mag, pdE_loc, E_loc, pwid_loc,
                curr_win_step, step_prog, step_intel, win_pending_gain, win_pending_loss,
                total_surr_energy, total_food_gain, total_toxin_loss, total_brain_atp,
                total_speak_atp, w_p, w_Q, adult_hit_sum_t, adult_tot_sum_t,
                use_reentrant=False,
            )
    else:
        (W_T, S1_T, u, h, h1, elig, elig_post, ca_dec, rate, g_inh,
         agc_var_t, prev_w_self, prev_a_mag, pdE_loc, E_loc, pwid_loc,
         curr_win_step, step_prog, step_intel, win_pending_gain, win_pending_loss,
         total_surr_energy, total_food_gain, total_toxin_loss, total_brain_atp,
         total_speak_atp, w_p, w_Q, adult_hit_sum_t, adult_tot_sum_t) = _run_ticks_chunk(
            0, T,
            model.c_w1, model.c_w2, model.l_w1, model.l_w2, model.s1_p, model.pv_p,
            W_T, S1_T, u, h, h1, elig, elig_post, ca_dec, rate, g_inh,
            agc_var_t, prev_w_self, prev_a_mag, pdE_loc, E_loc, pwid_loc,
            curr_win_step, step_prog, step_intel, win_pending_gain, win_pending_loss,
            total_surr_energy, total_food_gain, total_toxin_loss, total_brain_atp,
            total_speak_atp, w_p, w_Q, adult_hit_sum_t, adult_tot_sum_t,
        )

    Z = torch.diagonal(w_Q, dim1=-2, dim2=-1).sum(dim=-1)
    inv_Z = torch.where(Z > 1e-8, 1.0 / Z.clamp(min=1e-8), torch.zeros_like(Z))
    mu = w_p * inv_Z.unsqueeze(-1)
    sig = w_Q * inv_Z.view(-1, 1, 1) - mu.unsqueeze(-1) * mu.unsqueeze(-2)
    tr_sig = torch.diagonal(sig, dim1=-2, dim2=-1).sum(dim=-1).clamp(min=0.0)
    frob_sq = (sig * sig).sum(dim=(-2, -1))
    d_eff = (tr_sig * tr_sig) / (frob_sq + 1e-12)
    iso = ((d_eff - 1.0) / 3.5).clamp(0.0, 1.0)
    rho_vocal = torch.where((Z > 1e-8) & (tr_sig > 1e-12), iso * torch.tanh(0.5 * Z), torch.zeros_like(Z))

    net_harvest = total_food_gain - total_toxin_loss
    active_atp = total_brain_atp + total_speak_atp
    is_leg_t = torch.from_numpy(stages_b == STAGE_LEGACY_V16).to(device)
    fit_darwin = torch.where(
        net_harvest > 0.0,
        rho_vocal * (net_harvest / (1.0 + 0.06 * active_atp)),
        net_harvest - 0.05 * active_atp,
    )
    fit_leg = total_surr_energy + 0.005 * float(T)
    fit_per_stream = torch.where(is_leg_t, fit_leg, fit_darwin)
    mean_ret = fit_per_stream.mean()
    loss = -mean_ret / 100.0
    adult_hit_sum = float(adult_hit_sum_t.item())
    adult_tot_sum = float(adult_tot_sum_t.item())
    info: Dict[str, Any] = {
        "surr_E_all": float(mean_ret.detach().item()),
        "cum_net_energy_per_stream": total_surr_energy.detach().cpu().numpy().astype(np.float32),
        "fitness_per_stream": fit_per_stream.detach().cpu().numpy().astype(np.float32),
        "chord_dom": float(adult_hit_sum / max(1e-6, adult_tot_sum)),
        "rho_vocal_mean": float(rho_vocal.detach().mean().item()),
    }
    return loss, info


def verify_torch_vs_cpp_parity(
    libs: Dict[str, Any],
    gen: SymbolicEcologyGeneratorV58,
    hc: int = 16,
    hl: int = 16,
    device: Optional[torch.device] = None,
    u_dim: int = 4,
) -> Dict[str, float]:
    """Verify BOTH `_COMPILED_STEP_STE(q_alpha=1.0)` AND `metabolic_meta_bptt_loss(q_alpha=1.0,
    toxin_scale=1.0, atp_scale=1.0)` directly on `SymbolicEcologyGeneratorV58.generate_batch` against C++17!"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(774100)
    dna = init_decrutched_dna(hc, hl, rng, weight_std=0.22, u_dim=u_dim, c_base_in=7, c_base_out=7, l_in=12, l_out=3, n_tail=7)
    batch_l0 = gen.generate_batch("validation", B=4, T=400, stage=0, arm="C", seed=772530, K=16, max_seq_len=1)
    batch_l1 = gen.generate_batch("validation", B=4, T=400, stage=1, arm="C", seed=772531, K=16)
    batch_l2 = gen.generate_batch("validation", B=4, T=400, stage=2, arm="C", seed=772532, K=16)
    batch_l5 = gen.generate_batch("validation", B=4, T=400, stage=5, arm="C", seed=772535, K=16)
    found_active = False
    for _ in range(64):
        r_test = eval_pop_on_batch_v58(libs["cpu32"], dna, hc, hl, 128, 80, 5, 552522, batch_l5, mitosis_on=False)
        if 15.0 <= float(r_test["weight_l1_delta"].mean()) <= 300.0:
            found_active = True
            break
        dna = init_decrutched_dna(hc, hl, rng, weight_std=0.22, u_dim=u_dim, c_base_in=7, c_base_out=7, l_in=12, l_out=3, n_tail=7)
    if not found_active:
        raise RuntimeError("Could not find an active Gaussian parity probe with 15 <= mean_wL1 <= 1500")

    max_df32, max_dw32, max_df64, max_dw64, max_c32_64_df, max_c32_64_dw, mean_wl1 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for stg, b_use in [(0, batch_l0), (1, batch_l1), (2, batch_l2), (5, batch_l5)]:
        r32 = eval_pop_on_batch_v58(libs["cpu32"], dna, hc, hl, 128, 80, stg, 552522 + stg, b_use, mitosis_on=False)
        r64 = eval_pop_on_batch_v58(libs["cpu64"], dna, hc, hl, 128, 80, stg, 552522 + stg, b_use, mitosis_on=False)
        fit_pt, wl1_pt = rollout_exact_parity_torch(
            dna, hc, hl, 128, 80, stg, 552522 + stg, b_use, device=device, u_dim=u_dim
        )
        max_df32 = max(max_df32, float(np.max(np.abs(fit_pt - r32["fitness"][0]))))
        max_dw32 = max(max_dw32, float(np.max(np.abs(wl1_pt - r32["weight_l1_delta"][0])) / max(1.0, float(r32["weight_l1_delta"][0].max()))))
        max_df64 = max(max_df64, float(np.max(np.abs(fit_pt - r64["fitness"][0]))))
        max_dw64 = max(max_dw64, float(np.max(np.abs(wl1_pt - r64["weight_l1_delta"][0])) / max(1.0, float(r64["weight_l1_delta"][0].max()))))
        max_c32_64_df = max(max_c32_64_df, float(np.max(np.abs(r32["fitness"][0] - r64["fitness"][0]))))
        max_c32_64_dw = max(max_c32_64_dw, float(np.max(np.abs(r32["weight_l1_delta"][0] - r64["weight_l1_delta"][0])) / max(1.0, float(r64["weight_l1_delta"][0].max()))))
        mean_wl1 = max(mean_wl1, float(wl1_pt.mean()))

    # Direct verification of `metabolic_meta_bptt_loss(q_alpha=1.0, toxin_scale=1.0, atp_scale=1.0)` on native `generate_batch` (T=180)
    model_chk = Pure2CellDNAv58(hc, hl, init_flat=dna, u_dim=u_dim).to(device)
    loss_df32, loss_df64 = 0.0, 0.0
    for stg_l in (0, 1, 2, 5):
        b_nat = gen.generate_batch("validation", B=4, T=180, stage=stg_l, arm="C", seed=773400 + stg_l, K=6,
                                   max_seq_len=(1 if stg_l <= 1 else 2))
        r32_n = eval_pop_on_batch_v58(libs["cpu32"], dna, hc, hl, 128, 80, stg_l, 553400 + stg_l, b_nat, mitosis_on=False)
        r64_n = eval_pop_on_batch_v58(libs["cpu64"], dna, hc, hl, 128, 80, stg_l, 553400 + stg_l, b_nat, mitosis_on=False)
        with torch.no_grad():
            _, info_l = metabolic_meta_bptt_loss(
                model_chk, b_nat, N=128, base_seed=553400 + stg_l, device=device,
                q_alpha=1.0, beta_hn=8.0, post_ca_cut=Q_INV, enable_self_hear=True,
                stage=stg_l, toxin_scale=1.0, atp_scale=1.0,
            )
        fit_loss = info_l["fitness_per_stream"]
        loss_df32 = max(loss_df32, float(np.max(np.abs(fit_loss - r32_n["fitness"][0]))))
        loss_df64 = max(loss_df64, float(np.max(np.abs(fit_loss - r64_n["fitness"][0]))))

    return {
        "mean_wL1": mean_wl1,
        "torch_vs_cpu32_max_dfit": max_df32,
        "torch_vs_cpu32_rel_dw": max_dw32,
        "torch_vs_cpu64_max_dfit": max_df64,
        "torch_vs_cpu64_rel_dw": max_dw64,
        "cpu32_vs_cpu64_max_dfit": max_c32_64_df,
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
    for stg in (1,):
        if stg not in val_batches:
            continue
        r = eval_pop_on_batch_v58(
            lib_eval, dna_np, hc, hl, n_max, n_init_hid, stg, 600000 + seed * 31 + stg,
            val_batches[stg], use_gpu=use_gpu, plasticity_on=True, mitosis_on=True, num_threads=8,
        )
        sr = summarize_rollout_res(r[0])
        sr["known_1hop_dom"] = float(r[0]["known_1hop_dom_sum"].sum()) / max(1.0, float(r[0]["known_1hop_tot"].sum()))
        sr["speak_atp_mean"] = float(r[0]["total_speak_atp"].mean())
        out[f"L{stg}"] = sr

    if val_1k is not None:
        r1k = eval_pop_on_batch_v58(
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
    model: Pure2CellDNAv58,
    cand_dna: np.ndarray,
    screen_mbs: List[Dict[str, np.ndarray]],
    n_max: int,
    seed_base: int,
    lr: float,
    device: torch.device,
    grad_clip: float = 1.0,
    max_gn: float = 1e9,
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
            post_ca_cut=Q_INV, enable_self_hear=True,
            toxin_scale=1.0, atp_scale=1.0,
        )
        l_z.backward()
        gn_z = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
        if math.isfinite(gn_z) and gn_z <= max_gn and torch.isfinite(l_z):
            opt_z.step()
        last_e = float(info_z["surr_E_all"])
    return last_e, model.export_flat_np().copy(), copy.deepcopy(opt_z.state_dict())


def _run_single_stage_a_restart(
    restart_idx: int,
    model: Pure2CellDNAv58,
    gen: SymbolicEcologyGeneratorV58,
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
        [init_decrutched_dna(hc, hl, rng, weight_std=0.22, u_dim=u_dim, c_base_in=7, c_base_out=7, l_in=12, l_out=3, n_tail=7) for _ in range(512)],
        axis=0,
    )
    soup_b = gen.generate_batch(
        "train", B=8, T=2200, stage=1, arm=arm,
        seed=seed * 7717 + restart_idx * 3571 + ord(arm[0]), K=16,
    )
    soup_r = eval_pop_on_batch_v58(
        lib_val, soup, hc, hl, n_max, n_init_hid, 1,
        seed * 7723 + restart_idx * 3571, soup_b, use_gpu=use_gpu_val, ramp=1.0,
    )
    soup_fit = soup_r["fitness"].mean(axis=1)
    top_idx = np.argsort(-soup_fit)[:n_top]
    shortlist: List[np.ndarray] = [soup[int(i)].copy() for i in top_idx] + [
        init_decrutched_dna(hc, hl, rng, weight_std=0.22, u_dim=u_dim, c_base_in=7, c_base_out=7, l_in=12, l_out=3, n_tail=7)
        for _ in range(n_fresh)
    ]
    print(f"  [Restart {restart_idx+1} GPU Soup v58] 512 i.i.d. genomes on C++ Stage-1(B=8, T=2200) in {time.time()-t_r0:.2f}s | "
          f"top1={float(soup_fit[top_idx[0]]):+.2f} | top{n_top}_min={float(soup_fit[top_idx[-1]]):+.2f} | "
          f"median={float(np.median(soup_fit)):+.2f}", flush=True)

    # 2. Zygote screen (4 zygotes x 5 steps on native generate_batch streams, toxin=1.0, atp=1.0)
    screen_mbs = [
        sample_native_stream_batch_v58(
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
    print(f"  [Restart {restart_idx+1} Zygote Screen v58] {len(shortlist)} zygotes x {zygote_steps} native steps in {time.time()-t_r0:.1f}s | "
          f"best_E={best_scr_E:+.2f} | deep={m_scr['deep_interior_frac_phi']:.1%} | ccP={m_scr['cc_density']:.1%}",
          flush=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)

    # 3. Main 120-step Zero-Knob Native-Stream Gradient Germination:
    #    - Steps 1..30:  q_alpha = 0.0,     post_ca_cut = Q_INV, toxin_scale = 1.0, atp_scale = 1.0
    #    - Steps 31..85: q_alpha: 0.0->1.0, post_ca_cut = Q_INV, toxin_scale = 1.0, atp_scale = 1.0
    #    - Steps 86..120 (35 full steps): q_alpha = 1.0, post_ca_cut = Q_INV (100% exact C++17 hard int8!)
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
            mb_pool.submit(sample_native_stream_batch_v58, gen, arm, b_seed, B, micro_len)
            for (_, b_seed) in step_seeds
        ]
        for idx_s, (step, b_seed) in enumerate(step_seeds):
            if step <= q_start:
                q_alpha = 0.0
            elif step <= q_end:
                q_alpha = float(step - q_start) / float(max(1, q_end - q_start))
            else:
                q_alpha = 1.0
            post_ca_cut = Q_INV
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
                print(f"  [Meta v58 R{restart_idx+1} step {step:3d}/{steps}] qa={q_alpha:.2f} cut={post_ca_cut:.2f} "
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
                l1, l1k = vrep["L1"], vrep["L1_1k"]
                print(f"  ==> [GPU Metabolic Val R{restart_idx+1} step {step:3d} qa={q_alpha:.2f}] "
                      f"S1_256={l1['fitness_mean']:+7.1f} (1hDom={l1['known_1hop_dom']:.1%}, awake={l1['awake_final']:.0f}, apop={l1['apoptosis_total']:.0f}) | "
                      f"S1_1k={l1k['fitness_mean']:+7.1f} (gInh1k={l1k['g_inh_final']:.2f}, actH1k={l1k['mean_active_hid']:.1f}) | "
                      f"deep={l1['deep_interior_frac']:.1%} | actH={l1['mean_active_hid']:.1f} | "
                      f"dualS1={vrep['composite_score']:+.1f}",
                      flush=True)
                history.append({
                    "step": step,
                    "q_alpha": q_alpha,
                    "gnorm": gnorm,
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
    gen: SymbolicEcologyGeneratorV58,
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
    dna0 = init_decrutched_dna(hc, hl, rng, weight_std=0.22, u_dim=u_dim, c_base_in=7, c_base_out=7, l_in=12, l_out=3, n_tail=7)
    model = Pure2CellDNAv58(hc, hl, init_flat=dna0, u_dim=u_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    mbs = [
        sample_native_stream_batch_v58(gen, arm="C", seed=330900 + i * 97, B=B, T=T)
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


def run_fast_stage_a_arm2_v58(
    libs: Dict[str, Any],
    gen: SymbolicEcologyGeneratorV58,
    seed: int = 101,
    arm: str = "C",
    hc: int = 16,
    hl: int = 16,
    u_dim: int = 4,
    steps: int = 88,
    zygotes: int = 6,
    zygote_steps: int = 6,
    batch_size: int = 6,
    micro_len: int = 340,
    n_max: int = 512,
    n_init_hid: int = 464,
    lr: float = 5.0e-4,
    init_dna: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Clean supercritical N=512 pure-metabolic compiled STE Stage-A germination 100% on Quiet-Room Stage 0
    (s0_frac=1.0, weight_std=0.20, lr=5.0e-4, clip=0.5, gn<=25.0, 0 label/diagnostic peeking, toxin=1.0, atp=1.0):
      * Screen: 6 random zygotes (weight_std=0.20) x 6 steps on stage=0, T=340, qb=64, N=512 (q_alpha=0.0)
      * Steps 1..36:  s0_frac=1.0, T=340, qb=64, N=512, q_alpha=0.0
      * Steps 37..68: s0_frac=1.0, T=340, qb=64, N=512, q_alpha linear 0.0->1.0
      * Steps 69..88: s0_frac=1.0, T=340, qb=64, N=512, hard q_alpha=1.0 (20 full int8 steps)
      * Checkpoint selected strictly at q_alpha == 1.0 (step >= 69) by dual-scale C++ GPU Stage 0
        0.5 * Fit(S0, 512) + 0.5 * Fit(S0, 1024) at T=1,100, qb=140 (val_s1 logged read-only)."""
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_gpu = torch.cuda.is_available()
    lib_val = libs["gpu"] if use_gpu else libs["cpu64"]
    torch.manual_seed(seed * 1009 + 5802)
    rng = np.random.default_rng(seed * 7919 + 5802)
    qb_now = 64 if micro_len >= 240 else 36

    shortlist: List[np.ndarray] = []
    if init_dna is not None:
        shortlist.append(np.asarray(init_dna, dtype=np.float32).copy())
    while len(shortlist) < max(1, int(zygotes)):
        shortlist.append(
            init_decrutched_dna(
                hc, hl, rng, weight_std=0.20, u_dim=u_dim,
                c_base_in=7, c_base_out=7, l_in=12, l_out=3, n_tail=7,
            )
        )

    model = Pure2CellDNAv58(hc, hl, init_flat=shortlist[0], u_dim=u_dim).to(device)
    screen_mbs = [
        sample_native_stream_batch_v58(
            gen, arm=arm, seed=seed * 300007 + 5802 + k * 4099,
            B=batch_size, T=micro_len, quiet_birth_ticks=qb_now, s0_frac=1.0,
        )
        for k in range(int(zygote_steps))
    ]
    best_scr_E, win_dna, best_opt_state = -1e18, shortlist[0].copy(), None
    for z_idx, cand_z in enumerate(shortlist):
        last_e, out_z, opt_state_z = _run_zygote_warmup(
            model, cand_z, screen_mbs, n_max=n_max,
            seed_base=seed * 300007 + 5802 + z_idx * 131, lr=lr, device=device,
            grad_clip=0.5, max_gn=25.0,
        )
        if math.isfinite(last_e) and last_e > best_scr_E:
            best_scr_E, win_dna, best_opt_state = last_e, out_z, opt_state_z

    model.load_flat_np(win_dna)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    if best_opt_state is not None:
        opt.load_state_dict(best_opt_state)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    print(
        f"  [Arm2 Stage-A Zygote Screen v58] {len(shortlist)}x{zygote_steps} on S0(T={micro_len}, qb={qb_now}, N={n_max}, lr={lr:.1e}) "
        f"in {time.time()-t0:.1f}s | best_E={best_scr_E:+.2f}",
        flush=True,
    )

    val_s0_512 = gen.generate_batch("validation", B=14, T=1100, stage=0, arm=arm, seed=700100 + seed, K=25, max_seq_len=1)
    val_s0_1k = gen.generate_batch("validation", B=14, T=1100, stage=0, arm=arm, seed=700100 + seed + 1024, K=25, max_seq_len=1)
    val_s1 = gen.generate_batch("validation", B=14, T=2200, stage=1, arm=arm, seed=700200 + seed, K=36, max_seq_len=1)

    q_start = 36 if steps == 88 else max(1, int(round(steps * (36.0 / 88.0))))
    q_end = 68 if steps == 88 else max(q_start + 1, int(round(steps * (68.0 / 88.0))))
    hard_sel_step = q_end + 1  # step >= 69 (20 full hard-int8 steps at steps=88)
    best_score = -1e18
    best_dna: Optional[np.ndarray] = None
    best_s0_512 = -1e9
    best_s0_1k = -1e9
    best_s1_ro = -1e9
    opt_done = 0
    skipped_spikes = 0

    for step in range(1, steps + 1):
        if step <= q_start:
            q_alpha = 0.0
        elif step <= q_end:
            q_alpha = float(step - q_start) / float(max(1, q_end - q_start))
        else:
            q_alpha = 1.0
        beta_hn = 5.5 + 3.0 * ((step - 1) / max(1.0, steps - 1))
        s0_frac_now = 1.0
        mb = sample_native_stream_batch_v58(
            gen, arm=arm, seed=seed * 200003 + step * 9173 + 5802,
            B=batch_size, T=micro_len, quiet_birth_ticks=qb_now, s0_frac=s0_frac_now,
        )
        opt.zero_grad(set_to_none=True)
        loss, info = metabolic_meta_bptt_loss(
            model, mb, N=n_max, base_seed=seed * 200003 + step * 9173 + 17,
            device=device, q_alpha=q_alpha, beta_hn=beta_hn, post_ca_cut=Q_INV,
            enable_self_hear=True, toxin_scale=1.0, atp_scale=1.0,
        )
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5).item())
        if (not math.isfinite(gn)) or gn > 25.0 or (not torch.isfinite(loss)):
            skipped_spikes += 1
        else:
            opt.step()
            sched.step()
            opt_done += 1

        if q_alpha >= 1.0 and step >= hard_sel_step and (step == hard_sel_step or step % 4 == 0 or step == steps):
            cand = model.export_flat_np()
            r0_512 = eval_pop_on_batch_v58(lib_val, cand, hc, hl, 512, 400, 0, 600100 + seed, val_s0_512, use_gpu=use_gpu)
            r0_1k = eval_pop_on_batch_v58(lib_val, cand, hc, hl, 1024, 896, 0, 600100 + seed + 1024, val_s0_1k, use_gpu=use_gpu)
            r1 = eval_pop_on_batch_v58(lib_val, cand, hc, hl, 512, 400, 1, 600200 + seed, val_s1, use_gpu=use_gpu)
            f0_512 = float(r0_512["fitness"].mean())
            f0_1k = float(r0_1k["fitness"].mean())
            f1_ro = float(r1["fitness"].mean())
            sc = 0.50 * f0_512 + 0.50 * f0_1k
            if sc > best_score:
                best_score = sc
                best_dna = cand.copy()
                best_s0_512 = f0_512
                best_s0_1k = f0_1k
                best_s1_ro = f1_ro
        if step == 1 or step == q_start or step == q_end or step == hard_sel_step or step % 16 == 0 or step == steps:
            print(
                f"  [Arm2 Stage-A step {step:2d}/{steps}] s0f={s0_frac_now:.2f} qa={q_alpha:.2f} | E_all={info['surr_E_all']:+6.1f} | "
                f"rho={info['rho_vocal_mean']:.3f} | dom={info['chord_dom']:.1%} | gn={gn:.2f} (skip={skipped_spikes}) | "
                f"best_hard=(S0_512:{best_s0_512:+.1f}, S0_1k:{best_s0_1k:+.1f}, dualS0:{best_score:+.1f}, ro_S1:{best_s1_ro:+.1f}) | {time.time()-t0:.1f}s",
                flush=True,
            )

    if best_dna is None:
        best_dna = model.export_flat_np().copy()

    return best_dna, {
        "steps": int(steps),
        "zygotes": int(len(shortlist)),
        "zygote_steps": int(zygote_steps),
        "total_bptt_steps": int(len(shortlist) * int(zygote_steps) + int(steps)),
        "n_max": int(n_max),
        "micro_len": int(micro_len),
        "lr": float(lr),
        "s0_frac": 1.0,
        "opt_steps_done": opt_done,
        "skipped_spikes": skipped_spikes,
        "best_val_s0_512": round(best_s0_512, 2),
        "best_val_s0_1k": round(best_s0_1k, 2),
        "best_val_s0_dual": round(best_score, 2),
        "val_s1_readonly": round(best_s1_ro, 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }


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
    ap.add_argument("--out-dir", type=str, default="results/streamlm_v58")
    ap.add_argument("--verify-parity-only", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_gpu_val = torch.cuda.is_available()
    u_dim = int(args.u_dim)
    libs = compile_streamlm_v58_libs(ROOT, build_gpu=use_gpu_val, u_dim=u_dim)
    gen = SymbolicEcologyGeneratorV58()

    p_rep = verify_torch_vs_cpp_parity(libs, gen, hc=args.hc, hl=args.hl, device=device, u_dim=u_dim)
    print(f"[Meta-BPTT v58 Parity] mean_wL1={p_rep['mean_wL1']:.1f} | "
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
        1: gen.generate_batch("validation", B=16, T=2200, stage=1, arm=args.arm,
                              seed=700000 + args.seed * 37 + 19, K=36, max_seq_len=1)
    }
    val_1k = gen.generate_batch("validation", B=b_val_1k, T=2200, stage=1, arm=args.arm,
                                seed=701024 + args.seed * 37, K=32)

    dna_bytes = dna_float_count(args.hc, args.hl, u_dim=u_dim, c_base_in=7, c_base_out=7, l_in=12, l_out=3, n_tail=7) * 4
    model = Pure2CellDNAv58(args.hc, args.hl, u_dim=u_dim).to(device)
    t0 = time.time()
    print(f"[Stage-A Zero-Knob Native-Stream v58] Arm-{args.arm} seed={args.seed} H={args.hc} u_dim={u_dim} ({dna_bytes} B) "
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
        print(f"  [Restart {r_idx+1} Summary v58] dualS1={r_score:+.2f} "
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
    out_bin = out_dir / f"meta_v58_arm{args.arm}_seed{args.seed}_H{args.hc}.bin"
    out_bin.write_bytes(best_dna.tobytes())
    sha = hashlib.sha256(best_dna.tobytes()).hexdigest()
    meta_json = {
        "version": "v58_stageA_zeroknob_nativestream_2restart_2584B",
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
    out_j = out_dir / f"meta_v58_arm{args.arm}_seed{args.seed}.json"
    out_j.write_text(json.dumps(meta_json, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage-A v58 Done] Selected R{best_restart_idx+1} -> Saved {out_bin.name} ({best_dna.size*4} B, sha256={sha[:12]}) in {time.time()-t0:.1f}s | dualS1={best_score:+.1f}", flush=True)


if __name__ == "__main__":
    main()
