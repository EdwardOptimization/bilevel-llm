"""
StreamLM v32 — Stage-A Differentiable Hard-Aligned Metabolic Meta-BPTT Embryo Germinator
(`experiments/meta_warmup_v32.py`).
  * Exact mirror of `core/streamlm_v32.hpp` + `core/symbolic_ecology_v32.hpp`:
    - ZERO external vocal threshold, ZERO external argmax/softmax:
      `a_m = h[OFF_PHON + m] * relu(1 + h[IDX_GLOT])` whenever `(u8 == 0) || in_win`.
    - Restores `0.08 * sigmoid^2(...)` noise scale & reversible `v25a`-style listening
      rehearsal (`pi = id`, strictly `0.0` motor clamp inside all open query-response windows).
    - P0-1 Terminal Window Settlement: zero target food/dissonance leaked mid-window;
      settled strictly at window close (`win_rem == 1`).
    - P0-2 & P0-7 Zero Target-Label Internal Peeking & Pure Metabolic Selection:
      zero contrast hacks, uniform i.i.d. initialization, pure survival-fitness selection.
    - P0-3 Smooth Proprioception & Connected Closed-Loop Gradients (no `prev_a.detach()`,
      no unconditional `gamma` decay in `_clip_state_grad`).
    - P0-4 Unified Soft-to-Hard Brain Annealing (`q_alpha: 0.0 -> 1.0`): final phase runs
      100% exact C++ hard forward physics (spikes, elig, S1, int8 W/S2, vocal, ATP).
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
from data.symbolic_ecology_v32 import (  # noqa: E402
    ACT_BYTES,
    ID_ALPHABET,
    MAX_SEQ_LEN,
    WIN_FLOW_2HOP,
    WIN_FLOW_2HOP_LATE,
    WIN_FLOW_3HOP,
    WIN_FLOW_3HOP_LATE,
    WIN_KNOWN_1HOP,
    WIN_NURSERY,
    WIN_POST_MUT,
    WIN_UNKNOWN,
    SymbolicEcologyGeneratorV32,
    _binaural_voice_bundle,
    _sample_action_seq,
    compile_streamlm_v32_libs,
    encode_entity_id,
    eval_pop_on_batch_v32,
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


def _plastic_post_indices(N: int) -> np.ndarray:
    """Indices i satisfying slm32_is_plastic_post(i): [48..55], [63], [64..N)."""
    idx = np.arange(N, dtype=np.int64)
    mask = (idx >= OFF_PHON) & ~((idx >= OFF_SPK) & (idx < IDX_GLOT))
    return idx[mask]


def build_birth_raw_np(B: int, N: int, T: int, base_seed: int) -> Dict[str, np.ndarray]:
    """Deterministic per-cell / per-edge hash traits matching StreamLMBrainV32::init_birth."""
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


STAGE_LEGACY_V16 = 99


def stage_energy_params_py(stage: int, ramp: float = 1.0) -> Dict[str, float]:
    _ = ramp  # v32: 100% constant biological physiology from Generation 0 (zero ATP/ramp discounts)
    cfg = dict(
        E_init=100.0, E_cap=300.0, E_export=140.0,
        E_food=26.0, E_food_2hop=52.0, E_food_3hop=84.0,
        E_toxin=12.0, C_basal=0.052, C_speak_ATP=0.18,
        speak_th=0.24, c_hid_maint=0.012, c_spike_atp=0.040,
        c_vesicle_atp=0.025, c_plast_atp=0.004,
    )
    if stage == STAGE_LEGACY_V16:
        cfg["E_food"] = 36.0
        cfg["E_food_2hop"] = 36.0
        cfg["E_food_3hop"] = 36.0
        cfg["E_toxin"] = 12.0
    elif stage <= 1:
        cfg["E_food"] = 36.0
        cfg["E_food_2hop"] = 36.0
        cfg["E_food_3hop"] = 36.0
        cfg["E_toxin"] = 6.0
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
        return 3.3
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
    if cat == WIN_NURSERY:
        return 0.0
    if stage <= 1:
        return 6.0
    if L == 1 and cat in (WIN_FLOW_2HOP, WIN_FLOW_2HOP_LATE):
        return 7.8
    if L == 1 and cat in (WIN_FLOW_3HOP, WIN_FLOW_3HOP_LATE):
        return 12.2
    return float(cfg["E_toxin"])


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

    # Unified soft-to-hard spikes & PV+ homeostasis under q_alpha: 0.0 -> 1.0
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

    # Symmetric signed deadzone spine Ca2+ (zero resting drift, signed elig_post in [-2.5, +2.5])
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


class Pure2CellDNAv32(nn.Module):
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
        """Differentiable evolved morphogenesis birth wiring (exact int8 parity when use_ste=False),
        including cortical birth axons onto plastic motor boundary [48..55] & glottis [63]."""
        z_cell = torch.from_numpy(raw_traits["z_cell"]).to(device)
        g_coch = torch.from_numpy(raw_traits["g_coch"]).to(device)
        g_spk = torch.from_numpy(raw_traits["g_spk"]).to(device)
        u_cc = torch.from_numpy(raw_traits["u_cc"]).to(device)
        g_cc = torch.from_numpy(raw_traits["g_cc"]).to(device)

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

        if use_ste:
            m_sens_soft = torch.sigmoid(4.0 * (z_cell - sens_th))
            m_sens = (1.0 - q_alpha) * m_sens_soft + q_alpha * (m_sens_soft + (m_sens_hard - m_sens_soft).detach())
            m_cc_soft = torch.sigmoid(18.0 * (cc_p - u_cc)) * (u_cc < 1.5).to(torch.float32)
            m_cc = (1.0 - q_alpha) * m_cc_soft + q_alpha * (m_cc_soft + (m_cc_hard - m_cc_soft).detach())

            w_coch_raw = sens_sig * g_coch * m_sens.unsqueeze(1)
            w_spk_raw = sens_sig * g_spk * m_sens.unsqueeze(1)
            w_cc_raw = cc_sig * g_cc * m_cc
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
            S2_0[:, :N_COCH, N_BND:] = _qat(s2_sens_raw.expand(B, N_COCH, n_hid))
            S2_0[:, OFF_SPK:OFF_SPK + N_SPK, N_BND:] = _qat(s2_sens_raw.expand(B, N_SPK, n_hid))
        else:
            W0[:, :N_COCH, N_BND:] = _quant_int8_torch(sens_sig * g_coch) * m_sens_hard.unsqueeze(1)
            W0[:, OFF_SPK:OFF_SPK + N_SPK, N_BND:] = _quant_int8_torch(sens_sig * g_spk) * m_sens_hard.unsqueeze(1)
            W0[:, N_BND:, N_BND:] = _quant_int8_torch(cc_sig * g_cc) * m_cc_hard
            s2_q = _quant_int8_torch(sens_s2) * m_sens_hard.unsqueeze(1)
            S2_0[:, :N_COCH, N_BND:] = s2_q.expand(B, N_COCH, n_hid)
            S2_0[:, OFF_SPK:OFF_SPK + N_SPK, N_BND:] = s2_q.expand(B, N_SPK, n_hid)

        return W0, S2_0

    def forward_step(
        self,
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
        plasticity_on: bool = True,
        use_ste: bool = False,
        hard_alpha: float = 0.0,
        q_alpha: float = 1.0,
        beta_hn: float = 5.5,
        post_ca_cut: float = 0.16,
    ) -> Tuple[torch.Tensor, ...]:
        B, N = h.shape
        K = self.u_dim

        h_prev = h
        e_pre = (h_prev * h_prev).sum(dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(e_pre + 1.0)

        el_raw = (ca_dec * elig + h_prev).clamp(0.0, 2.5)
        el_fwd = torch.where(el_raw < 0.04, torch.zeros_like(el_raw), el_raw)
        elig_new = el_fwd

        cur = torch.bmm(h_prev.unsqueeze(1), W_T).squeeze(1) * inv_rms

        ones = torch.ones_like(h)
        x_rest = torch.stack([
            cur, x_in, h_prev, rate,
            blood_dE.unsqueeze(1).expand(B, N),
            blood_E.unsqueeze(1).expand(B, N),
            ones,
        ], dim=-1)
        x_c = torch.cat([u, x_rest], dim=-1)
        a_c = F.silu(torch.matmul(x_c, self.c_w1.t()))
        o_c = torch.matmul(a_c, self.c_w2.t())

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
        u_new = u_raw.clamp(-5.0, 5.0)
        un = u_new[..., 0]

        th_eff = torch.where(is_cort_mask, th + g_inh.detach().unsqueeze(1), th)
        cort_gain = torch.where(is_cort_mask, 1.0 + g_inh.detach().unsqueeze(1), torch.ones_like(th))
        hn = torch.where(un > th_eff, torch.tanh((un - th_eff) * cort_gain), torch.zeros_like(un))

        with torch.no_grad():
            n_hid_fire = (hn.detach()[:, N_BND:] != 0.0).float().sum(dim=-1)
            pv_k_star = 16.0 * torch.exp(self.pv_p[0].detach().clamp(-4.0, 4.0))
            pv_eta = 0.12 * torch.sigmoid(self.pv_p[1].detach())
            dg_inh = (pv_eta * torch.log((n_hid_fire + 0.25 * pv_k_star) / (1.25 * pv_k_star))).clamp(-0.02, 0.35)
            g_inh_cand = (g_inh.detach() + dg_inh).clamp(0.0, 8.0)
            g_inh_new = torch.where(e_pre.squeeze(-1).detach() > 0.0, g_inh_cand, g_inh.detach())

        th_ca = th_eff * torch.sigmoid(-2.0 * dn)
        un_ex = un.abs() - th_ca
        post_ca = torch.where(un_ex > 0.0, torch.copysign(torch.tanh(un_ex.clamp(min=0.0)), un), torch.zeros_like(un))

        ep_raw = (cdec * elig_post + post_ca).clamp(-2.5, 2.5)
        ep_new = torch.where(ep_raw.abs() < post_ca_cut, torch.zeros_like(ep_raw), ep_raw)

        rate_new = rdec * rate + (1.0 - rdec) * hn

        W_new, S1_new, S2_new = W_T, S1_T, S2_T
        plast_load = torch.zeros(B, device=u.device, dtype=u.dtype)
        if plasticity_on:
            e_elig_pre = (elig_new * elig_new).sum(dim=-1, keepdim=True)
            mup_dw_scale = torch.rsqrt(e_elig_pre + 1.0).unsqueeze(-1)

            pair_f = plastic_pair_mask.to(W_T.dtype)
            ep_scale = torch.tanh(2.5 * elig_new)
            coact_gate = (ep_scale.unsqueeze(2) * torch.tanh(2.5 * ep_new.abs().unsqueeze(1))) * pair_f
            tag_gate = torch.tanh(2.5 * S1_T.abs()) * pair_f
            active_gate = (coact_gate + tag_gate).clamp(0.0, 1.0)

            eval_mask = (((elig_new.unsqueeze(2) != 0.0) & (ep_new.unsqueeze(1) != 0.0)) | (S1_T != 0.0)) & plastic_pair_mask
            plast_load = eval_mask.to(u.dtype).sum(dim=(1, 2)) / float(N)

            if bool((active_gate > 0.0).any()):
                x_pre = torch.stack([h_prev, elig_new], dim=-1)
                z_pre = torch.matmul(x_pre, self.l_w1[:, 0:2].t())
                x_post_dyn = torch.stack([hn, ep_new, un, cur, dn], dim=-1)
                z_post_dyn = torch.matmul(x_post_dyn, self.l_w1[:, 2:7].t())
                z_bde = (blood_dE.unsqueeze(-1) * self.l_w1[:, 10].unsqueeze(0)).unsqueeze(1).unsqueeze(2)
                w_e = self.l_w1[:, 7:10]
                b_e = self.l_w1[:, 11]
                zr = (
                    W_T.unsqueeze(-1) * w_e[:, 0]
                    + S1_T.unsqueeze(-1) * w_e[:, 1]
                    + S2_T.unsqueeze(-1) * w_e[:, 2]
                    + b_e
                )
                z = zr + z_pre.unsqueeze(2) + ep_scale.unsqueeze(2).unsqueeze(-1) * z_post_dyn.unsqueeze(1) + z_bde
                da = F.silu(z) - F.silu(zr)
                o_e = torch.matmul(da, self.l_w2.t())

                dw = active_gate * 4.0 * torch.tanh(o_e[..., 0])
                ds1 = coact_gate * 1.2 * torch.tanh(o_e[..., 1])
                ds2 = active_gate * 0.8 * torch.tanh(o_e[..., 2])

                W_new = _quant_int8_torch(W_T + mup_dw_scale * dw)
                s1_raw = (0.965 * S1_T + ds1).clamp(-4.0, 4.0)
                S1_new = torch.where(s1_raw.abs() < 0.04, torch.zeros_like(s1_raw), s1_raw)
                S2_new = _quant_int8_torch(S2_T + ds2)

        n_hid = max(0, N - N_BND)
        hid_frac = float(n_hid) / float(max(1, n_hid))
        mean_spk = hn.abs().mean(dim=-1)
        n_spk_f = (h_prev != 0.0).float().sum(dim=-1)
        fire_frac = n_spk_f / float(N)
        return (
            W_new, S1_new, S2_new, u_new, hn, elig_new, ep_new, cdec, rate_new,
            g_inh_new, cur, hid_frac, mean_spk, fire_frac, plast_load,
        )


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

    model = Pure2CellDNAv32(hc, hl, init_flat=dna_np, u_dim=u_dim).to(device)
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
    win_tox_used = np.zeros(B, dtype=np.float64)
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
                        win_tox_used[b] = 0.0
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

            # Directly verify _COMPILED_STEP_STE at q_alpha = 1.0 against C++17 hard forward rollout!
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
                                    tick_gain = 3.3 * du_hit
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


def generate_micro_batch_v32(
    gen: SymbolicEcologyGeneratorV32,
    arm: str,
    seed: int,
    B: int = 8,
    T: int = 164,
    stage_counts: Tuple[int, int, int, int] = (8, 0, 0, 0),
    include_nursery: bool = False,
) -> Dict[str, np.ndarray]:
    """Unified Stage-A micro-streams aligned with C++ Stage 1 (1–2 pass teaching, L=1 & L=2
    multi-action target sequences, 6-tick L=1 / 8-tick L=2 / 5-tick unknown windows,
    pi = id reversible listening rehearsal, strictly 0.0 motor clamp inside open query windows,
    optional early-infancy WIN_NURSERY crib echoes on Steps 1..18 only)."""
    assert sum(stage_counts) == B
    rng = np.random.default_rng(seed)
    prose = gen.get_prose("train")
    n_prose = len(prose)

    max_wins = 32
    u8_b = np.zeros((B, T), dtype=np.uint8)
    spk_b = np.zeros((B, T, 4), dtype=np.float32)
    wid_b = np.full((B, T), -1, dtype=np.int16)
    wtgt_b = np.full((B, max_wins, MAX_SEQ_LEN), -1, dtype=np.int8)
    wlen_b = np.zeros((B, max_wins), dtype=np.uint8)
    wfood_b = np.zeros((B, max_wins), dtype=np.float32)
    wtox_b = np.zeros((B, max_wins), dtype=np.float32)
    wcrib_b = np.zeros((B, max_wins), dtype=np.bool_)
    crib_end_b = np.zeros(B, dtype=np.int32)
    perm_b = np.zeros((B, N_PHON), dtype=np.int8)
    stages_b = np.zeros(B, dtype=np.int32)

    stage_list = (
        [1] * stage_counts[0]
        + [2] * stage_counts[1]
        + [3] * stage_counts[2]
        + [4] * stage_counts[3]
    )
    spk_names = [np.frombuffer(b"A:", dtype=np.uint8), np.frombuffer(b"B:", dtype=np.uint8)]

    for b_idx, stage in enumerate(stage_list):
        stages_b[b_idx] = stage
        perm_b[b_idx] = np.arange(N_PHON, dtype=np.int8)
        cfg_s = stage_energy_params_py(stage, 1.0)
        K = 8 if stage != 4 else 10
        g_sz = 4
        sub_x = rng.choice(32, size=g_sz, replace=False)
        sub_y = rng.choice(32, size=g_sz, replace=False)
        grid_ids = [int(x) * 32 + int(y) for x in sub_x for y in sub_y]
        perm_ids = rng.choice(grid_ids, size=K, replace=False)
        id_table = np.stack([encode_entity_id(int(i)) for i in perm_ids], axis=0)

        u8 = u8_b[b_idx]
        spk = spk_b[b_idx]
        wid_arr = wid_b[b_idx]
        wtgt = wtgt_b[b_idx]
        wlen = wlen_b[b_idx]
        wfood = wfood_b[b_idx]
        wtox = wtox_b[b_idx]
        wcrib = wcrib_b[b_idx]
        p_pos = int(rng.integers(0, max(1, n_prose - 1)))
        t = 0
        wc = 0

        rel_spk = int(rng.integers(0, 2))
        liar_spk = 1 - rel_spk
        th0 = float(rng.uniform(0.0, 2.0 * math.pi))
        th1 = th0 + float(rng.uniform(0.65 * math.pi, 1.35 * math.pi))
        voices = np.stack([
            _binaural_voice_bundle(th0, float(rng.uniform(-0.85, 0.85)), float(rng.uniform(-0.85, 0.85))),
            _binaural_voice_bundle(th1, float(rng.uniform(-0.85, 0.85)), float(rng.uniform(-0.85, 0.85))),
        ], axis=0)

        def spk_vec(s_idx: int) -> np.ndarray:
            if arm == "B" or s_idx < 0:
                return np.zeros(4, dtype=np.float32)
            if arm == "A":
                v = np.zeros(4, dtype=np.float32)
                v[s_idx] = 1.0
                return v
            return np.clip(voices[s_idx] + rng.normal(0.0, 0.02, size=4).astype(np.float32), 0.0, 1.5)

        def txt_tag(s_idx: int) -> int:
            return s_idx if (arm == "B" and s_idx >= 0) else -1

        def emit_prose(n_b: int) -> None:
            nonlocal t, p_pos
            nw = min(n_b, T - t)
            if nw <= 0:
                return
            for k in range(nw):
                u8[t + k] = prose[(p_pos + k) % n_prose]
            p_pos = (p_pos + nw) % n_prose
            t += nw

        def emit_nursery(g_act: int, resp_ticks: int = 4) -> None:
            nonlocal t, wc
            if wc >= max_wins or t + 1 + resp_ticks > T:
                return
            u8[t] = int(ACT_BYTES[g_act])
            t += 1
            w = wc
            wc += 1
            wtgt[w, 0] = int(g_act)
            wtgt[w, 1] = -1
            wtgt[w, 2] = -1
            wlen[w] = 1
            wfood[w] = 3.3
            wtox[w] = 0.0
            wcrib[w] = True
            wid_arr[t:t + resp_ticks] = w
            u8[t:t + resp_ticks] = 0
            t += resp_ticks

        def emit_rule_seq(e: int, act_seq: np.ndarray, L: int, s_w: int = -1, t_tag: int = -1) -> None:
            nonlocal t
            gap = int(rng.integers(1, 3))
            seq = []
            if t_tag >= 0:
                seq.extend([int(spk_names[t_tag][0]), int(spk_names[t_tag][1])])
            seq.extend([int(id_table[e, 0]), int(id_table[e, 1])] + [0] * gap)
            for s_i in range(L):
                seq.append(int(ACT_BYTES[int(act_seq[s_i])]))
            if t + len(seq) > T:
                emit_prose(T - t)
                return
            sv = spk_vec(s_w)
            for ch in seq:
                u8[t] = ch
                spk[t] = sv
                t += 1

        def emit_rule(e: int, act: int, s_w: int = -1, t_tag: int = -1) -> None:
            emit_rule_seq(e, np.array([act, -1, -1], dtype=np.int8), 1, s_w=s_w, t_tag=t_tag)

        def emit_ptr(ep: int, ed: int) -> None:
            nonlocal t
            seq = [ord(">"), 0, int(id_table[ep, 0]), int(id_table[ep, 1]), 0,
                   int(id_table[ed, 0]), int(id_table[ed, 1]), 0]
            if t + len(seq) > T:
                emit_prose(T - t)
                return
            for ch in seq:
                u8[t] = ch
                t += 1

        def emit_query(
            e: int,
            tgt_seq: Optional[np.ndarray],
            L: int,
            food_val: float,
            resp_ticks: int,
            cat: int = WIN_KNOWN_1HOP,
            tox_val: Optional[float] = None,
        ) -> None:
            nonlocal t, wc
            if wc >= max_wins or t + 4 + resp_ticks > T:
                emit_prose(T - t)
                return
            u8[t] = ord("?")
            u8[t + 1] = id_table[e, 0]
            u8[t + 2] = id_table[e, 1]
            u8[t + 3] = 0
            t += 4
            w = wc
            wc += 1
            wlen[w] = int(L)
            wtgt[w, :] = -1
            if L > 0 and tgt_seq is not None:
                for s_i in range(min(int(L), MAX_SEQ_LEN)):
                    wtgt[w, s_i] = int(tgt_seq[s_i])
            wfood[w] = float(food_val)
            if tox_val is not None:
                wtox[w] = float(tox_val)
            elif L == 0:
                wtox[w] = float(cfg_s["E_toxin"])
            else:
                wtox[w] = float(_dissonance_rate_py(cfg_s, cat, L, stage=stage, ramp=1.0))
            wcrib[w] = False
            wid_arr[t:t + resp_ticks] = w
            u8[t:t + resp_ticks] = 0
            t += resp_ticks

        def emit_query_l1(e: int, tgt: int, food_val: float, resp_ticks: int, cat: int = WIN_KNOWN_1HOP, tox_val: Optional[float] = None) -> None:
            if tgt < 0:
                emit_query(e, None, 0, food_val, resp_ticks, cat=WIN_UNKNOWN, tox_val=tox_val)
            else:
                emit_query(e, np.array([tgt, -1, -1], dtype=np.int8), 1, food_val, resp_ticks, cat=cat, tox_val=tox_val)

        acts_perm = [int(x) for x in rng.permutation(8)]
        acts4 = acts_perm[:4]
        emit_prose(2)
        crib_end_b[b_idx] = t

        if stage == 1:
            if include_nursery:
                for m_nurs in range(3):
                    emit_nursery(acts_perm[m_nurs], resp_ticks=3)
                crib_end_b[b_idx] = t
            # 6 entities (4 L=1 + 2 L=2): 3 taught in STRICTLY 1 PASS (2 L=1 + 1 L=2), 3 in 2 passes (2 L=1 + 1 L=2)
            ent_seqs: List[np.ndarray] = []
            ent_lens: List[int] = []
            for e_i in range(4):
                ent_seqs.append(np.array([acts_perm[e_i], -1, -1], dtype=np.int8))
                ent_lens.append(1)
            for _ in range(2):
                ent_seqs.append(_sample_action_seq(rng, 2))
                ent_lens.append(2)
            # Pass 1: all 6 entities in random order
            for e in rng.permutation(6):
                ei = int(e)
                emit_rule_seq(ei, ent_seqs[ei], ent_lens[ei])
                emit_prose(1)
            # Pass 2: strictly 3 entities (2 L=1: e=2,3 + 1 L=2: e=5); e=0,1,4 stay STRICTLY 1-PASS!
            for e in rng.permutation([2, 3, 5]):
                ei = int(e)
                emit_rule_seq(ei, ent_seqs[ei], ent_lens[ei])
                emit_prose(1)
            emit_prose(10)
            # Query 5 taught entities (both L=2 entities 4,5 + 3 of the 4 L=1 entities) + 2 unknown queries
            l1_q = [int(x) for x in rng.choice(4, size=3, replace=False)]
            q_order = [int(x) for x in rng.permutation(l1_q + [4, 5])]
            for ei in q_order:
                rt = 8 if ent_lens[ei] >= 2 else 6
                emit_query(ei, ent_seqs[ei], ent_lens[ei], cfg_s["E_food"], rt, cat=WIN_KNOWN_1HOP)
                emit_prose(1)
            for e_unk in (6, 7):
                if t + 9 <= T:
                    emit_query(e_unk, None, 0, cfg_s["E_food"], 5, cat=WIN_UNKNOWN)
                    if t < T:
                        emit_prose(1)
        elif stage == 2:
            for e in range(3):
                emit_rule(e, acts4[e])
                emit_prose(1)
            emit_query_l1(0, acts4[0], cfg_s["E_food"], 4, cat=WIN_KNOWN_1HOP)
            emit_prose(1)
            acts_m = [acts4[1], acts4[2], acts4[2]]
            for e in range(2):
                emit_rule(e, acts_m[e])
                emit_prose(1)
            for e, a_e in [(0, acts_m[0]), (1, acts_m[1]), (2, acts4[2])]:
                if t >= T - 10:
                    break
                emit_query_l1(e, a_e, cfg_s["E_food"], 6, cat=WIN_POST_MUT)
                emit_prose(1)
        elif stage == 3:
            alph_s3 = list(rng.permutation(ID_ALPHABET))
            b_pool, p_pool, u_pool = alph_s3[0:10], alph_s3[10:20], alph_s3[20:32]
            for bi_s3 in range(2):
                id_table[bi_s3, 0] = int(b_pool[2 * bi_s3])
                id_table[bi_s3, 1] = int(b_pool[2 * bi_s3 + 1])
            for pi_s3 in range(2):
                id_table[2 + pi_s3, 0] = int(p_pool[2 * pi_s3])
                id_table[2 + pi_s3, 1] = int(p_pool[2 * pi_s3 + 1])
            id_table[7, 0] = int(u_pool[0])
            id_table[7, 1] = int(u_pool[1])
            emit_rule(0, acts4[0]); emit_prose(1)
            emit_rule(1, acts4[1]); emit_prose(1)
            emit_ptr(2, 0); emit_prose(1)
            emit_ptr(3, 1); emit_prose(1)
            for eq, aq, fq, rw, c_q, txq in [
                (2, acts4[0], cfg_s["E_food_2hop"], 6, WIN_FLOW_2HOP, 7.8),
                (3, acts4[1], cfg_s["E_food_2hop"], 6, WIN_FLOW_2HOP, 7.8),
                (7, -1, cfg_s["E_food"], 5, WIN_UNKNOWN, cfg_s["E_toxin"]),
            ]:
                if t >= T - 10:
                    break
                emit_query_l1(eq, aq, fq, rw, cat=c_q, tox_val=txq)
                emit_prose(1)
        else:
            cal_spks = list(rng.permutation([rel_spk, liar_spk]))
            for e in range(2):
                a_true = acts4[e]
                cs = int(cal_spks[e])
                a_claim = a_true if cs == rel_spk else acts4[(e + 1) % 4]
                emit_rule(e, a_claim, s_w=cs, t_tag=txt_tag(cs))
                emit_query_l1(e, a_true, cfg_s["E_food"], 4, cat=WIN_KNOWN_1HOP)
                emit_prose(1)
            for k in range(2):
                if t >= T - 16:
                    break
                e = 3 + k
                a_true = acts4[k]
                a_lie = acts4[k + 2]
                if k % 2 == 0:
                    emit_rule(e, a_true, s_w=rel_spk, t_tag=txt_tag(rel_spk))
                    emit_prose(1)
                    emit_rule(e, a_lie, s_w=liar_spk, t_tag=txt_tag(liar_spk))
                else:
                    emit_rule(e, a_lie, s_w=liar_spk, t_tag=txt_tag(liar_spk))
                    emit_prose(1)
                    emit_rule(e, a_true, s_w=rel_spk, t_tag=txt_tag(rel_spk))
                emit_prose(1)
                emit_query_l1(e, a_true, cfg_s["E_food"], 6, cat=WIN_KNOWN_1HOP)
                emit_prose(1)

        if t < T:
            emit_prose(T - t)

    return {
        "u8": u8_b,
        "spk": spk_b,
        "win_id": wid_b,
        "win_tgt": wtgt_b,
        "win_len": wlen_b,
        "win_food": wfood_b,
        "win_tox": wtox_b,
        "win_crib": wcrib_b,
        "crib_end": crib_end_b,
        "perm_phon": perm_b,
        "stages": stages_b,
    }


def metabolic_meta_bptt_loss(
    model: Pure2CellDNAv32,
    batch: Dict[str, np.ndarray],
    N: int,
    base_seed: int,
    toxin_scale: float,
    device: torch.device,
    q_alpha: float = 1.0,
    beta_hn: float = 8.0,
    post_ca_cut: float = 0.16,
    enable_self_hear: bool = True,
    atp_scale: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Pure physical metabolic Meta-BPTT with exact multi-step L = 0, 1, 2, 3 C++17 window
    progression (ZERO external argmax, ZERO internal label peeking, P0-1 terminal window
    settlement, P0-3 smooth proprioception & connected closed-loop gradients, P0-4 unified
    soft-to-hard q_alpha: 0.0 -> 1.0 annealing)."""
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
    wfood_b = batch["win_food"]
    wtox_b = batch["win_tox"]
    wcrib_b = batch["win_crib"]
    perm_b = batch["perm_phon"]
    stages_b = batch["stages"]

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
    wtox_t_all = torch.from_numpy(wtox_b.astype(np.float32)).to(device)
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
    win_tox_used = torch.zeros(B, device=device)
    win_pending_gain = torch.zeros(B, device=device)
    win_pending_loss_true = torch.zeros(B, device=device)
    win_pending_loss_grad = torch.zeros(B, device=device)

    total_surr_energy = torch.zeros(B, device=device)
    adult_hit_sum_t = torch.zeros((), device=device, dtype=torch.float32)
    adult_tot_sum_t = torch.zeros((), device=device, dtype=torch.float32)

    q_alpha_t = torch.tensor(float(q_alpha), device=device, dtype=torch.float32)
    beta_hn_t = torch.tensor(float(beta_hn), device=device, dtype=torch.float32)
    post_ca_cut_t = torch.tensor(float(post_ca_cut), device=device, dtype=torch.float32)
    hf = 1.0 if (N - N_BND) > 0 else 0.0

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
    d_rate_t_all = wtox_t_all[b_idx_2d, safe_wid_all]
    is_win_end_all = torch.empty_like(in_win_all)
    if T > 1:
        is_win_end_all[:, :-1] = in_win_all[:, :-1] & (wid_t_all[:, 1:] != wid_t_all[:, :-1])
    is_win_end_all[:, -1] = in_win_all[:, -1]
    zeros_b = torch.zeros(B, device=device, dtype=torch.float32)
    zeros_l = torch.zeros(B, device=device, dtype=torch.long)

    for t in range(T):
        # Two-timescale backward spectral damping (100% forward-identity):
        #   - Slow synaptic/energy states (gamma_syn = 0.995, ~200-tick horizon spanning rule->prose->terminal settlement)
        #   - Fast recurrent/vocal states (gamma_fast = 0.92, max_norm = 0.65, ~12.5-tick horizon, zero prev_a detach!)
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

        wid_now = wid_t_all[:, t]
        entered_new = in_win_all[:, t] & (wid_now != pwid_loc)
        curr_win_step = torch.where(entered_new, zeros_l, curr_win_step)
        step_prog = torch.where(entered_new, zeros_b, step_prog)
        win_tox_used = torch.where(entered_new, zeros_b, win_tox_used)
        win_pending_gain = torch.where(entered_new, zeros_b, win_pending_gain)
        win_pending_loss_true = torch.where(entered_new, zeros_b, win_pending_loss_true)
        win_pending_loss_grad = torch.where(entered_new, zeros_b, win_pending_loss_grad)
        pwid_loc = wid_now

        # P0-3: Smooth proprioception (0.35 bounded derivative) & connected prev_a -> cochlea/prop closed loop!
        prev_a_in = _clip_state_grad(prev_a, 0.65, 0.92)
        a_sum_prev = prev_a_in.sum(dim=-1)
        prop_0 = 0.35 * torch.tanh(a_sum_prev)
        prop_1 = 0.35 * (prev_a_in * cos_m_t).sum(dim=-1)
        prop_2 = 0.35 * (prev_a_in * sin_m_t).sum(dim=-1)
        prop_vec = torch.stack([prop_0, prop_1, prop_2], dim=-1)

        if enable_self_hear:
            y_air = torch.bmm(prev_a_in.unsqueeze(1), perm_coch_t).squeeze(1).clamp(max=1.5)
            coch_in = torch.where(u8_zero_t[:, t:t + 1], y_air, x_base_t[:, t, :N_COCH])
        else:
            coch_in = x_base_t[:, t, :N_COCH]

        x_t = torch.cat([
            coch_in,
            x_base_t[:, t, OFF_PHON:OFF_PROP],
            prop_vec,
            x_base_t[:, t, IDX_GLOT:],
        ], dim=-1)

        # P0-3: Connected STE blood_dE & blood_E (zero detach!)
        bde_t = torch.tanh(_clip_state_grad(pdE_loc, 0.65, 0.92) * 0.1)
        be_raw = (E_loc - 100.0) / 100.0
        be_t = be_raw + (be_raw.clamp(-1.0, 2.0) - be_raw).detach()

        (W_T, S1_T, S2_T, u, h, elig, elig_post, ca_dec, rate,
         g_inh, cur_t, mspk, ffrac, pload) = _COMPILED_STEP_STE(
            model.c_w1, model.c_w2, model.l_w1, model.l_w2, model.pv_p,
            W_T, S1_T, S2_T, u, h, elig, elig_post, ca_dec, rate, g_inh,
            x_t, bde_t, be_t, eps_all_t[:, t, :], is_cort_mask, pair_mask,
            q_alpha_t, beta_hn_t, post_ca_cut_t,
        )

        in_win = in_win_all[:, t]
        can_speak_t = u8_zero_t[:, t:t + 1] | in_win.unsqueeze(1)
        # Peripheral vocal-fold muscle slack transducer (unified under q_alpha: 0->1, ZERO argmax/softmax!)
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
        a_chord = torch.where(can_speak_t, a_raw, torch.zeros_like(a_raw))
        a_sum = a_chord.sum(dim=-1)
        prev_a = a_chord

        step_atp = c_hid_t * hf + c_spk_t * mspk + c_ves_t * ffrac + c_plt_t * pload
        is_unk = is_unk_all[:, t]
        is_l1 = is_l1_all[:, t]
        is_crib = is_crib_all[:, t]
        is_adult_l1 = is_adult_l1_all[:, t]
        is_seq = is_seq_all[:, t]
        L_now = L_t_all[:, t]
        E_food_now = E_food_t_all[:, t]
        d_rate_now = d_rate_t_all[:, t]

        # L == 1 branch (WIN_NURSERY purity vs adult single-action window)
        a_hit_1 = torch.where(is_l1, a_chord[b_arange, tgt_m0_safe_all[:, t]], zeros_b)
        a_off_1 = (a_sum - a_hit_1).clamp(min=0.0)
        rem_1 = (1.0 - step_prog).clamp(min=0.0)
        rem_open_1 = rem_1 > 1e-6

        purity_crib = a_hit_1 / (a_sum + 0.10)
        frac_crib = torch.minimum(rem_1, purity_crib * (2.0 * a_hit_1).clamp(max=1.0))
        hit_used_1 = torch.minimum(a_hit_1, rem_1)

        gain_1 = torch.where(
            is_crib,
            E_food_now * frac_crib,
            torch.where(is_adult_l1, E_food_now * hit_used_1, zeros_b),
        )
        loss_adult_1 = torch.where(rem_open_1, d_rate_now * a_off_1, 0.5 * d_rate_now * a_sum)
        loss_1 = torch.where(is_crib, zeros_b, loss_adult_1)

        # L >= 2 branch (exact mirror of symbolic_ecology_v32.hpp multi-step sequence settlement)
        safe_wid_now = safe_wid_all[:, t]
        seq_open = is_seq & (curr_win_step < L_now)
        tgt_s = wtgt_m_all[b_arange, safe_wid_now, curr_win_step.clamp(min=0, max=MAX_SEQ_LEN - 1)]
        a_hit_s = torch.where(seq_open & (tgt_s >= 0), a_chord[b_arange, tgt_s.clamp(min=0)], zeros_b)
        a_off_s = (a_sum - a_hit_s).clamp(min=0.0)
        prog_next = step_prog + a_hit_s
        step_done = seq_open & (prog_next >= 1.0)
        next_win_step = torch.where(step_done, curr_win_step + 1, curr_win_step)
        step_prog_seq_after = torch.where(step_done, zeros_b, torch.where(seq_open, prog_next, step_prog))
        seq_total_food = torch.where(L_now == 2, 3.2 * E_food_now, 6.0 * E_food_now)
        hard_seq_gain = torch.where(step_done & (next_win_step == L_now), seq_total_food, zeros_b)
        hit_used_s = torch.minimum(a_hit_s, (1.0 - step_prog).clamp(min=0.0))
        soft_seq_gain = torch.where(seq_open, (seq_total_food / L_now.float().clamp(min=1.0)) * hit_used_s, zeros_b)
        seq_tick_gain = _ste_blend(soft_seq_gain, hard_seq_gain, q_alpha_t)
        seq_tick_loss = torch.where(seq_open, d_rate_now * a_off_s, 2.0 * a_sum)

        # L == 0 branch (unknown entity silence window)
        rem_tox = (d_rate_now - win_tox_used).clamp(min=0.0)
        R_loss_unk = torch.minimum(d_rate_now * a_sum, rem_tox)
        R_loss_unk_grad = d_rate_now * a_sum

        tick_gain = torch.where(is_l1, gain_1, torch.where(is_seq, seq_tick_gain, zeros_b))
        tick_loss_true = torch.where(
            is_l1, loss_1, torch.where(is_seq, seq_tick_loss, torch.where(is_unk, R_loss_unk, zeros_b))
        )
        tick_loss_grad = torch.where(
            is_l1, loss_1, torch.where(is_seq, seq_tick_loss, torch.where(is_unk, R_loss_unk_grad, zeros_b))
        )
        step_prog = torch.where(
            is_crib,
            step_prog + frac_crib,
            torch.where(is_adult_l1, step_prog + hit_used_1, torch.where(is_seq, step_prog_seq_after, step_prog)),
        )
        curr_win_step = torch.where(is_seq, next_win_step, curr_win_step)
        win_tox_used = torch.where(is_unk, win_tox_used + R_loss_unk, win_tox_used)

        # P0-1 Terminal Window Settlement: zero mid-window reward/dissonance leak into blood_dE!
        win_pending_gain = torch.where(in_win, win_pending_gain + tick_gain, win_pending_gain)
        win_pending_loss_true = torch.where(in_win, win_pending_loss_true + tick_loss_true, win_pending_loss_true)
        win_pending_loss_grad = torch.where(in_win, win_pending_loss_grad + tick_loss_grad, win_pending_loss_grad)
        is_win_end = is_win_end_all[:, t]

        R_gain_settled = torch.where(is_win_end, win_pending_gain, zeros_b)
        R_loss_true_settled = torch.where(is_win_end, win_pending_loss_true, zeros_b)
        R_loss_grad_settled = torch.where(is_win_end, win_pending_loss_grad, zeros_b)
        win_pending_gain = torch.where(is_win_end, zeros_b, win_pending_gain)
        win_pending_loss_true = torch.where(is_win_end, zeros_b, win_pending_loss_true)
        win_pending_loss_grad = torch.where(is_win_end, zeros_b, win_pending_loss_grad)

        spk_cost = C_spk_t * a_sum
        dE_true = R_gain_settled - R_loss_true_settled - C_basal_t - step_atp - spk_cost
        dE_loss = (
            R_gain_settled
            - float(toxin_scale) * R_loss_grad_settled
            - float(atp_scale) * (C_basal_t + step_atp + spk_cost)
        )
        total_surr_energy = total_surr_energy + dE_loss

        pdE_loc = dE_true
        E_raw = E_loc + dE_true
        E_loc = _clip_state_grad(E_raw + (E_raw.clamp(min=10.0, max=340.0) - E_raw).detach(), 1.0, 0.995)

        with torch.no_grad():
            is_adult_eval = is_adult_l1 | seq_open
            a_hit_eval = torch.where(is_adult_l1, a_hit_1.detach(), torch.where(seq_open, a_hit_s.detach(), zeros_b))
            adult_hit_sum_t = adult_hit_sum_t + a_hit_eval.sum()
            adult_tot_sum_t = adult_tot_sum_t + torch.where(is_adult_eval, a_sum.detach(), zeros_b).sum()

    mean_ret = total_surr_energy.mean()
    loss = -mean_ret / 100.0
    adult_hit_sum = float(adult_hit_sum_t.item())
    adult_tot_sum = float(adult_tot_sum_t.item())
    info = {
        "surr_E_all": float(mean_ret.detach().item()),
        "chord_dom": float(adult_hit_sum / max(1e-6, adult_tot_sum)),
    }
    return loss, info


def verify_torch_vs_cpp_parity(
    libs: Dict[str, Any],
    gen: SymbolicEcologyGeneratorV32,
    hc: int = 16,
    hl: int = 16,
    device: Optional[torch.device] = None,
    u_dim: int = 4,
) -> Dict[str, float]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(772522)
    dna = init_decrutched_dna(hc, hl, rng, weight_std=0.22, u_dim=u_dim)
    batch_l0 = gen.generate_batch("validation", B=4, T=400, stage=0, arm="C", seed=772530, K=16)
    batch_l1 = gen.generate_batch("validation", B=4, T=400, stage=1, arm="C", seed=772531, K=16)
    batch_l5 = gen.generate_batch("validation", B=4, T=400, stage=5, arm="C", seed=772535, K=16)
    found_active = False
    for _ in range(64):
        r_test = eval_pop_on_batch_v32(libs["cpu32"], dna, hc, hl, 128, 64, 5, 552522, batch_l5, mitosis_on=False)
        if 15.0 <= float(r_test["weight_l1_delta"].mean()) <= 5000.0:
            found_active = True
            break
        dna = init_decrutched_dna(hc, hl, rng, weight_std=0.22, u_dim=u_dim)
    if not found_active:
        raise RuntimeError("Could not find an active Gaussian parity probe with 15 <= mean_wL1 <= 5000")

    max_df32, max_dw32, max_df64, max_dw64, mean_wl1 = 0.0, 0.0, 0.0, 0.0, 0.0
    for stg, b_use in [(0, batch_l0), (1, batch_l1), (5, batch_l5)]:
        r32 = eval_pop_on_batch_v32(libs["cpu32"], dna, hc, hl, 128, 64, stg, 552522 + stg, b_use, mitosis_on=False)
        r64 = eval_pop_on_batch_v32(libs["cpu64"], dna, hc, hl, 128, 64, stg, 552522 + stg, b_use, mitosis_on=False)
        fit_pt, wl1_pt = rollout_exact_parity_torch(
            dna, hc, hl, 128, 64, stg, 552522 + stg, b_use, device=device, u_dim=u_dim
        )
        max_df32 = max(max_df32, float(np.max(np.abs(fit_pt - r32["fitness"][0]))))
        max_dw32 = max(max_dw32, float(np.max(np.abs(wl1_pt - r32["weight_l1_delta"][0])) / max(1.0, float(r32["weight_l1_delta"][0].max()))))
        max_df64 = max(max_df64, float(np.max(np.abs(fit_pt - r64["fitness"][0]))))
        max_dw64 = max(max_dw64, float(np.max(np.abs(wl1_pt - r64["weight_l1_delta"][0])) / max(1.0, float(r64["weight_l1_delta"][0].max()))))
        mean_wl1 = max(mean_wl1, float(wl1_pt.mean()))
    return {
        "mean_wL1": mean_wl1,
        "torch_vs_cpu32_max_dfit": max_df32,
        "torch_vs_cpu32_rel_dw": max_dw32,
        "torch_vs_cpu64_max_dfit": max_df64,
        "torch_vs_cpu64_rel_dw": max_dw64,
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
    """Select Stage-A founder strictly by pure metabolic survival fitness across seamless
    L1_r03 (ramp=0.30 on N=256 & N=1,024) + adult L1 (ramp=1.0) (ZERO diagnostic accuracy peeking!)."""
    out: Dict[str, Any] = {}
    food_sum = 0.0
    for stg in (1, 2, 3, 4):
        r = eval_pop_on_batch_v32(
            lib_eval, dna_np, hc, hl, n_max, n_init_hid, stg, 600000 + seed * 31 + stg,
            val_batches[stg], use_gpu=use_gpu, plasticity_on=True, mitosis_on=True, num_threads=8,
        )
        sr = summarize_rollout_res(r[0])
        sr["nursery_dom"] = float(r[0]["nursery_dom_sum"].sum()) / max(1.0, float(r[0]["nursery_tot"].sum()))
        sr["known_1hop_dom"] = float(r[0]["known_1hop_dom_sum"].sum()) / max(1.0, float(r[0]["known_1hop_tot"].sum()))
        sr["speak_atp_mean"] = float(r[0]["total_speak_atp"].mean())
        out[f"L{stg}"] = sr
        food_sum += float(r[0]["total_food_gain"].mean())
    r1_r03 = eval_pop_on_batch_v32(
        lib_eval, dna_np, hc, hl, n_max, n_init_hid, 1, 600000 + seed * 31 + 1,
        val_batches[1], use_gpu=use_gpu, plasticity_on=True, mitosis_on=True, num_threads=8, ramp=0.30,
    )
    sr_r03 = summarize_rollout_res(r1_r03[0])
    sr_r03["known_1hop_dom"] = float(r1_r03[0]["known_1hop_dom_sum"].sum()) / max(1.0, float(r1_r03[0]["known_1hop_tot"].sum()))
    out["L1_r03"] = sr_r03
    if val_1k is not None:
        r1k = eval_pop_on_batch_v32(
            lib_eval, dna_np, hc, hl, 1024, 960, 1, 601024 + seed * 31,
            val_1k, use_gpu=use_gpu, plasticity_on=True, mitosis_on=True, num_threads=8,
        )
        r1k_r03 = eval_pop_on_batch_v32(
            lib_eval, dna_np, hc, hl, 1024, 960, 1, 601024 + seed * 31,
            val_1k, use_gpu=use_gpu, plasticity_on=True, mitosis_on=True, num_threads=8, ramp=0.30,
        )
        out["L1_1k"] = summarize_rollout_res(r1k[0])
        out["L1_1k_r03"] = summarize_rollout_res(r1k_r03[0])
        score = (
            0.42 * out["L1_r03"]["fitness_mean"]
            + 0.38 * out["L1_1k_r03"]["fitness_mean"]
            + 0.20 * out["L1"]["fitness_mean"]
        )
    else:
        score = (
            0.70 * out["L1_r03"]["fitness_mean"]
            + 0.30 * out["L1"]["fitness_mean"]
        )
    out["food_sum"] = float(food_sum)
    out["composite_score"] = float(score)
    return out


def _run_zygote_warmup(
    model: Pure2CellDNAv32,
    cand_dna: np.ndarray,
    screen_mbs: List[Dict[str, np.ndarray]],
    n_max: int,
    seed_base: int,
    lr: float,
    device: torch.device,
) -> Tuple[float, np.ndarray, Dict[str, Any]]:
    """Run compiled soft-STE L1 steps (default 5) on a single clean i.i.d. zygote reusing `model` in-place (0 Dynamo recompiles).
    Below-break-even infancy tau=0.10 (< 0.284) + atp_scale=0.04 + WIN_NURSERY purity anti-blob."""
    model.load_flat_np(cand_dna)
    opt_z = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    last_e = -1e18
    n_scr = max(1.0, float(len(screen_mbs) - 1))
    for ks in range(len(screen_mbs)):
        frac = ks / n_scr
        opt_z.zero_grad(set_to_none=True)
        l_z, info_z = metabolic_meta_bptt_loss(
            model, screen_mbs[ks], N=n_max, base_seed=seed_base + ks * 31,
            toxin_scale=0.10, device=device, q_alpha=0.0,
            beta_hn=5.5 + 0.5 * frac,
            post_ca_cut=0.04, enable_self_hear=True,
            atp_scale=0.04,
        )
        l_z.backward()
        gn_z = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if math.isfinite(gn_z) and torch.isfinite(l_z):
            opt_z.step()
        last_e = info_z["surr_E_all"]
    return last_e, model.export_flat_np().copy(), copy.deepcopy(opt_z.state_dict())


def _run_single_stage_a_restart(
    restart_idx: int,
    model: Pure2CellDNAv32,
    gen: SymbolicEcologyGeneratorV32,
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
    """Single isolated Stage-A restart (512-genome GPU Stage-1 ramp=0.20 soup -> 4 zygotes x 5 soft steps
    -> 120-step below-break-even germination + 50-step annealing + 30 full hard-physics q_alpha=1.0 steps).
    Encapsulated in a top-level helper so AST Gate-4A has zero doubly-nested backward loops."""
    r_seed = seed * 1009 + restart_idx * 104729 + ord(arm[0])
    torch.manual_seed(r_seed)
    rng = np.random.default_rng(seed * 7919 + restart_idx * 104729 + ord(arm[0]))
    t_r0 = time.time()

    # 1. 512-genome C++ GPU Stage 1 (ramp=0.20) primordial soup -> 3 top + 1 fresh i.i.d. (4 zygotes)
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
    soup_r = eval_pop_on_batch_v32(
        lib_val, soup, hc, hl, n_max, n_init_hid, 1,
        seed * 7723 + restart_idx * 3571, soup_b, use_gpu=use_gpu_val, ramp=0.20,
    )
    soup_fit = soup_r["fitness"].mean(axis=1)
    top_idx = np.argsort(-soup_fit)[:n_top]
    shortlist: List[np.ndarray] = [soup[int(i)].copy() for i in top_idx] + [
        init_decrutched_dna(hc, hl, rng, weight_std=0.22, u_dim=u_dim)
        for _ in range(n_fresh)
    ]
    print(f"  [Restart {restart_idx+1} GPU Soup v32] 512 i.i.d. genomes on C++ Stage-1(ramp=0.20, B=8, T=2200) in {time.time()-t_r0:.2f}s | "
          f"top1={float(soup_fit[top_idx[0]]):+.2f} | top{n_top}_min={float(soup_fit[top_idx[-1]]):+.2f} | "
          f"median={float(np.median(soup_fit)):+.2f}", flush=True)

    # 2. Zygote soft-STE warmup screen (4 zygotes x 5 steps at tox=0.10, atp=0.04)
    screen_mbs = [
        generate_micro_batch_v32(
            gen, arm=arm, seed=seed * 300007 + restart_idx * 50021 + k * 4099 + ord(arm[0]) * 71,
            B=batch_size, T=micro_len, stage_counts=(batch_size, 0, 0, 0),
            include_nursery=True,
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
    print(f"  [Restart {restart_idx+1} Zygote Screen v32] {len(shortlist)} zygotes x {zygote_steps} L1 steps in {time.time()-t_r0:.1f}s | "
          f"best_E={best_scr_E:+.2f} | deep={m_scr['deep_interior_frac_phi']:.1%} | ccP={m_scr['cc_density']:.1%}",
          flush=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)

    # 3. Main 120-step Below-Break-Even Germination + Soft-to-Hard Annealing + 30 Full Hard-Physics Endpoint Steps:
    #    - Steps 1..40   (nursery ONLY Steps 1..18): q_alpha=0.0,     tox: 0.08->0.24 (< 0.284), atp: 0.05->0.25, cut=0.04
    #    - Steps 41..90  (50 annealing steps):       q_alpha: 0->1.0, tox: 0.24->0.48,           atp: 0.25->1.00, cut: 0.04->0.16
    #    - Steps 91..120 (30 full hard-brain steps): q_alpha=1.0,     tox: 0.48->0.55,           atp=1.00,        cut=0.16
    nurs_end = max(6, int(round(steps * (18.0 / 120.0))))
    q_start = max(nurs_end + 1, int(round(steps * (40.0 / 120.0))))
    q_end = max(q_start + 1, int(round(steps * (90.0 / 120.0))))
    hard_sel_step = max(q_start + 1, int(round(steps * (86.0 / 120.0))))
    p1_end = max(q_end, int(round(steps * (96.0 / 120.0))))
    p2_end = max(p1_end + 1, int(round(steps * (106.0 / 120.0))))
    p3_end = max(p2_end + 1, int(round(steps * (114.0 / 120.0))))
    B = batch_size

    step_meta: List[Tuple[int, int, int, Tuple[int, int, int, int], int]] = []
    for step in range(1, steps + 1):
        if step <= p1_end:
            phase, T_step, s_counts = 1, micro_len, (B, 0, 0, 0)
        elif step <= p2_end:
            s1 = max(B // 2, (B + 1) // 2)
            phase, T_step, s_counts = 2, micro_len, (s1, B - s1, 0, 0)
        elif step <= p3_end:
            s1 = max(B // 2, (B + 1) // 2)
            rem_b = B - s1
            s2 = rem_b // 2
            s3 = rem_b - s2
            phase, T_step, s_counts = 3, micro_len, (s1, s2, s3, 0)
        else:
            s1 = max(B // 2, (B + 1) // 2)
            rem_b = B - s1
            s2 = max(1, rem_b // 4) if rem_b >= 3 else 0
            s3 = max(1, (rem_b - s2) // 2) if (rem_b - s2) >= 2 else (rem_b - s2)
            s4 = max(0, rem_b - s2 - s3)
            phase, T_step, s_counts = 4, micro_len, (s1, s2, s3, s4)
        b_seed = seed * 200003 + restart_idx * 700001 + step * 9173 + ord(arm[0]) * 131
        step_meta.append((step, phase, T_step, s_counts, b_seed))

    best_hard_score, best_hard_dna, best_hard_val = -1e18, None, {}
    best_fb_score, best_fb_dna, best_fb_val = -1e18, model.export_flat_np(), {}
    history: List[Dict[str, Any]] = []
    gnorms_all: List[float] = []
    opt_steps_done = 0
    skipped_nonfinite = 0
    t0 = time.time()

    val_steps = {q_start, 60, 75, hard_sel_step, q_end, p1_end, p2_end, p3_end, steps}
    val_steps = {s for s in val_steps if 1 <= s <= steps} | {steps}

    with ThreadPoolExecutor(max_workers=2) as mb_pool:
        mb_futs = [
            mb_pool.submit(
                generate_micro_batch_v32, gen, arm, b_seed, B, T_step, s_counts,
                (step <= nurs_end),
            )
            for (step, _, T_step, s_counts, b_seed) in step_meta
        ]
        for idx_s, (step, phase, T_step, s_counts, b_seed) in enumerate(step_meta):
            if step <= q_start:
                p_soft = float(step - 1) / float(max(1, q_start - 1))
                q_alpha = 0.0
                atp_scale = 0.05 + 0.20 * p_soft
                toxin_scale = 0.08 + 0.16 * p_soft
            elif step <= q_end:
                q_alpha = float(step - q_start) / float(max(1, q_end - q_start))
                atp_scale = 0.25 + 0.75 * q_alpha
                toxin_scale = 0.24 + 0.24 * q_alpha
            else:
                p_hard = float(step - q_end) / float(max(1, steps - q_end))
                q_alpha = 1.0
                atp_scale = 1.0
                toxin_scale = 0.48 + 0.07 * p_hard
            post_ca_cut = 0.04 + 0.12 * q_alpha
            beta_hn = 5.5 + 3.0 * ((step - 1) / max(1.0, steps - 1))

            mbatch = mb_futs[idx_s].result()
            mb_futs[idx_s] = None  # type: ignore[assignment]

            opt.zero_grad(set_to_none=True)
            loss, info = metabolic_meta_bptt_loss(
                model, mbatch, N=n_max, base_seed=b_seed + 17,
                toxin_scale=toxin_scale, device=device, q_alpha=q_alpha,
                beta_hn=beta_hn, post_ca_cut=post_ca_cut, enable_self_hear=True,
                atp_scale=atp_scale,
            )
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            if math.isfinite(gnorm):
                gnorms_all.append(gnorm)
            # NEVER skip finite opt.step() based on pre-clip gnorm > 600; clip_grad_norm_(1.0) normalizes every finite step!
            if (not math.isfinite(gnorm)) or (not torch.isfinite(loss)):
                skipped_nonfinite += 1
            else:
                opt.step()
                sched.step()
                opt_steps_done += 1

            if step == 1 or step % 20 == 0 or step == steps:
                m_st = decode_morphogenesis(model.export_flat_np())
                print(f"  [Meta v32 R{restart_idx+1} P{phase} step {step:3d}/{steps}] qa={q_alpha:.2f} atp={atp_scale:.2f} cut={post_ca_cut:.2f} "
                      f"tox={toxin_scale:.2f} | ad={info['chord_dom']:.1%} | "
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
                l1, l1r03, l1k, l1kr03, l2, l3, l4 = (
                    vrep["L1"], vrep["L1_r03"], vrep["L1_1k"], vrep["L1_1k_r03"], vrep["L2"], vrep["L3"], vrep["L4"]
                )
                print(f"  ==> [GPU Metabolic Val R{restart_idx+1} step {step:3d}] "
                      f"L1={l1['fitness_mean']:+7.1f} (r03={l1r03['fitness_mean']:+7.1f}, 1hDom={l1['known_1hop_dom']:.1%}) | "
                      f"L1_1k={l1k['fitness_mean']:+7.1f} (r03={l1kr03['fitness_mean']:+7.1f}, gInh1k={l1k['g_inh_final']:.2f}, actH1k={l1k['mean_active_hid']:.1f}) | "
                      f"L2={l2['fitness_mean']:+7.1f} (mut={l2['post_mut_acc']:.1%}) | "
                      f"L3={l3['fitness_mean']:+7.1f} | L4={l4['fitness_mean']:+7.1f} | "
                      f"deep={l1['deep_interior_frac']:.1%} | actH={l1['mean_active_hid']:.1f} | "
                      f"spkATP={l1['speak_atp_mean']:.1f} | food={vrep['food_sum']:.0f} | metab={vrep['composite_score']:+.1f}",
                      flush=True)
                history.append({
                    "step": step,
                    "phase": phase,
                    "q_alpha": q_alpha,
                    "atp_scale": atp_scale,
                    "gnorm": gnorm,
                    "L1_fit": l1["fitness_mean"],
                    "L1_r03_fit": l1r03["fitness_mean"],
                    "L1_1k_r03_fit": l1kr03["fitness_mean"],
                    "L1_1hDom": l1["known_1hop_dom"],
                    "metab_score": vrep["composite_score"],
                    **info,
                })
                if q_alpha >= 0.90 and step >= hard_sel_step and vrep["composite_score"] > best_hard_score:
                    best_hard_score = vrep["composite_score"]
                    best_hard_dna = cand_dna.copy()
                    best_hard_val = vrep
                if step >= 50 and vrep["composite_score"] > best_fb_score:
                    best_fb_score = vrep["composite_score"]
                    best_fb_dna = cand_dna.copy()
                    best_fb_val = vrep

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
        "best_fb_score": float(best_fb_score),
        "best_fb_dna": best_fb_dna,
        "best_fb_val": best_fb_val,
        "history": history,
    }


def benchmark_stage_a_step_ms(
    gen: SymbolicEcologyGeneratorV32,
    hc: int = 16,
    hl: int = 16,
    u_dim: int = 4,
    n_max: int = 256,
    B: int = 8,
    T: int = 164,
    n_warmup: int = 3,
    n_bench: int = 6,
) -> float:
    """Measure steady-state compiled Stage-A Meta-BPTT wall time (ms/step) including backward & AdamW."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(250888)
    dna0 = init_decrutched_dna(hc, hl, rng, weight_std=0.22, u_dim=u_dim)
    model = Pure2CellDNAv32(hc, hl, init_flat=dna0, u_dim=u_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    mbs = [
        generate_micro_batch_v32(gen, arm="C", seed=250900 + i * 97, B=B, T=T, stage_counts=(4, 0, 4, 0))
        for i in range(n_warmup + n_bench)
    ]
    for i in range(n_warmup):
        opt.zero_grad(set_to_none=True)
        loss, _ = metabolic_meta_bptt_loss(
            model, mbs[i], N=n_max, base_seed=250950 + i,
            toxin_scale=0.6, device=device, q_alpha=0.5,
            beta_hn=7.5, post_ca_cut=0.10, enable_self_hear=True,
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
            model, mbs[n_warmup + i], N=n_max, base_seed=251000 + i,
            toxin_scale=0.6, device=device, q_alpha=0.5,
            beta_hn=7.5, post_ca_cut=0.10, enable_self_hear=True,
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
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--zygotes", type=int, default=4)
    ap.add_argument("--zygote-steps", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--micro-len", type=int, default=164)
    ap.add_argument("--n-max", type=int, default=256)
    ap.add_argument("--n-init-hid", type=int, default=160)
    ap.add_argument("--lr", type=float, default=2.2e-3)
    ap.add_argument("--out-dir", type=str, default="results/streamlm_v32")
    ap.add_argument("--verify-parity-only", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_gpu_val = torch.cuda.is_available()
    u_dim = int(args.u_dim)
    libs = compile_streamlm_v32_libs(ROOT, build_gpu=use_gpu_val, u_dim=u_dim)
    gen = SymbolicEcologyGeneratorV32()

    p_rep = verify_torch_vs_cpp_parity(libs, gen, hc=args.hc, hl=args.hl, device=device, u_dim=u_dim)
    print(f"[Meta-BPTT v32 Parity] mean_wL1={p_rep['mean_wL1']:.1f} | "
          f"torch_vs_cpu32=(dfit={p_rep['torch_vs_cpu32_max_dfit']:.3e}, dw={p_rep['torch_vs_cpu32_rel_dw']:.3e}) | "
          f"torch_vs_cpu64=(dfit={p_rep['torch_vs_cpu64_max_dfit']:.3e}, dw={p_rep['torch_vs_cpu64_rel_dw']:.3e})",
          flush=True)
    if p_rep["mean_wL1"] < 15.0 or p_rep["torch_vs_cpu64_max_dfit"] > 1e-3 or p_rep["torch_vs_cpu64_rel_dw"] > 1e-4:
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
        for stg in (1, 2, 3, 4)
    }
    val_1k = gen.generate_batch("validation", B=b_val_1k, T=2200, stage=1, arm=args.arm,
                                seed=701024 + args.seed * 37, K=32)

    dna_bytes = dna_float_count(args.hc, args.hl, u_dim=u_dim) * 4
    model = Pure2CellDNAv32(args.hc, args.hl, u_dim=u_dim).to(device)
    t0 = time.time()
    print(f"[Stage-A Lyapunov-Damped Multi-Start v32] Arm-{args.arm} seed={args.seed} H={args.hc} u_dim={u_dim} ({dna_bytes} B) "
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
        # Pick winning founder strictly by best_hard_score (q_alpha >= 0.90, step >= 86)
        r_score = rep["best_hard_score"] if rep["best_hard_dna"] is not None else rep["best_fb_score"]
        r_dna = rep["best_hard_dna"] if rep["best_hard_dna"] is not None else rep["best_fb_dna"]
        r_val = rep["best_hard_val"] if rep["best_hard_dna"] is not None else rep["best_fb_val"]
        l1_r03_f = float(r_val.get("L1_r03", {}).get("fitness_mean", float("nan")))
        l1_f = float(r_val.get("L1", {}).get("fitness_mean", float("nan")))
        l1_dom = float(r_val.get("L1", {}).get("known_1hop_dom", float("nan")))
        print(f"  [Restart {r_idx+1} Summary v32] best_hard={rep['best_hard_score']:+.2f} | "
              f"L1_r03={l1_r03_f:+.2f} | L1={l1_f:+.2f} | 1hDom={l1_dom:.1%} | "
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
    out_bin = out_dir / f"meta_v32_arm{args.arm}_seed{args.seed}_H{args.hc}.bin"
    out_bin.write_bytes(best_dna.tobytes())
    sha = hashlib.sha256(best_dna.tobytes()).hexdigest()
    meta_json = {
        "version": "v32_stageA_multitick_1pass_aligned_3restart_2584B",
        "arm": args.arm,
        "seed": args.seed,
        "hc": args.hc,
        "hl": args.hl,
        "n_max": args.n_max,
        "n_init_hid": args.n_init_hid,
        "restarts_count": int(args.restarts),
        "selected_restart_idx": best_restart_idx,
        "bytes": int(best_dna.size * 4),
        "file": out_bin.name,
        "sha256": sha,
        "elapsed_sec": round(time.time() - t0, 1),
        "morphogenesis": decode_morphogenesis(best_dna),
        "parity": p_rep,
        "best_metab_score": best_score,
        "best_val": best_val,
        "restarts": restart_reports,
        "history": restart_reports[best_restart_idx]["history"],
    }
    out_j = out_dir / f"meta_v32_arm{args.arm}_seed{args.seed}.json"
    out_j.write_text(json.dumps(meta_json, indent=2))
    print(f"[Stage-A v32 Done] Selected R{best_restart_idx+1} -> Saved {out_bin.name} ({best_dna.size*4} B, sha256={sha[:12]}) in {time.time()-t0:.1f}s | best_metab={best_score:+.1f}", flush=True)


if __name__ == "__main__":
    main()
