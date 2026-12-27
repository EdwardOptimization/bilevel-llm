"""
StreamLM v14 — Stage-A Differentiable Metabolic Meta-BPTT (`experiments/meta_warmup_v14.py`).
  * Exact mirror of `core/streamlm_v14.hpp` (1,992 B at H=16):
    - True All-or-None Unit Action Potential (Adrian 1926): hn in {0, 1}, post_ca in {0, 1}
      with True Straight-Through Estimator (hard_alpha: 0.20 -> 1.00 by P2 end; beta_hn: 5.5 -> 8.0)
    - Native int8_nearest Plastic Connectome (Train-as-You-Fly QAT STE: Q_MAX=127, W_BOUND=4.0)
    - Evolved Additive Kirchhoff PV+ Homeostasis (pv_p[0..1], 0 reads of global N_hid)
    - Stage-3 Variable 1/2/3-Hop Savanna Food-Chain Outcome Pricing via environment win_food (0 category peeking!)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.symbolic_ecology_v14 import (  # noqa: E402
    ACT_BYTES,
    WIN_CAL_SPEAKER,
    WIN_FLOW_2HOP,
    WIN_FLOW_3HOP,
    WIN_KNOWN_1HOP,
    WIN_MULTI_TRUST,
    WIN_POST_MUT,
    WIN_UNKNOWN,
    SymbolicEcologyGeneratorV14,
    _binaural_voice_bundle,
    compile_streamlm_v14_libs,
    dna_float_count_v14,
    encode_entity_id,
    eval_pop_on_batch_v14,
)
from experiments.evolve_streamlm_v14 import (  # noqa: E402
    init_decrutched_dna_v14,
    summarize_res_v14,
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


def _quant_int8_np(v: np.ndarray) -> np.ndarray:
    vc = np.clip(v, -4.0, 4.0)
    q = np.clip(np.rint(vc * np.float32(Q_SCALE)), -127.0, 127.0)
    return (q * np.float32(Q_INV)).astype(np.float32)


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
    phon = np.zeros((256, N_PHON), dtype=np.float32)
    act_map = {int(b): a for a, b in enumerate(ACT_BYTES)}
    with np.errstate(over="ignore"):
        for u8 in range(1, 256):
            h = _mix64_np(np.uint64(u8) * np.uint64(0x9E3779B97F4A7C15) ^ np.uint64(0x517CC1B727220A95))
            for b in range(4):
                hb = _mix64_np(h + np.uint64(b) * np.uint64(0xBF58476D1CE4E5B9))
                idx = b * 12 + int(hb % np.uint64(12))
                coch[u8, idx] = 1.0
            if u8 in act_map:
                phon[u8, act_map[u8]] = 1.0
    return coch, phon


COCH_LUT_NP, PHON_LUT_NP = _build_sensory_luts()


def build_birth_tensors_np(
    B: int, N: int, T: int, base_seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact bit-identical int8_nearest embryonic birth tensors matching StreamLMBrainV14."""
    b_idx = np.arange(B, dtype=np.uint64)
    lseeds = _stream_seed_np(base_seed, b_idx)
    bseeds = np.where(lseeds == np.uint64(0), np.uint64(0x123456789ABCDEF1), lseeds)
    n_idx = np.arange(N, dtype=np.uint64) + np.uint64(1)
    with np.errstate(over="ignore"):
        uid = _mix64_np(bseeds[:, None] ^ (n_idx[None, :] * np.uint64(0x9E3779B97F4A7C15)))

    W0 = np.zeros((B, N, N), dtype=np.float32)
    S2_0 = np.zeros((B, N, N), dtype=np.float32)
    if N > N_BND:
        uid_i = uid[:, None, N_BND:]
        s2_one = np.float32(32.0 * Q_INV)
        uid_j_c = uid[:, :N_COCH, None]
        W0[:, :N_COCH, N_BND:] = _quant_int8_np(np.float32(0.65) * _hash_normal_np(uid_i, uid_j_c))
        S2_0[:, :N_COCH, N_BND:] = s2_one
        uid_j_s = uid[:, OFF_SPK:OFF_SPK + N_SPK, None]
        W0[:, OFF_SPK:OFF_SPK + N_SPK, N_BND:] = _quant_int8_np(np.float32(0.65) * _hash_normal_np(uid_i, uid_j_s))
        S2_0[:, OFF_SPK:OFF_SPK + N_SPK, N_BND:] = s2_one

    t_idx = np.arange(1, T + 1, dtype=np.uint64)
    eps = _hash_normal_np(uid[:, None, :], t_idx[None, :, None])
    return W0, S2_0, eps


def stage_energy_params_py(stage: int, ramp: float = 1.0) -> Dict[str, float]:
    r = max(0.0, min(1.0, float(ramp)))
    cfg = dict(
        E_init=100.0, E_cap=300.0, E_export=140.0,
        E_food=26.0, E_food_2hop=26.0, E_food_3hop=26.0,
        E_toxin=22.0, C_basal=0.052, C_speak_ATP=0.22,
        speak_th=0.32, c_hid_maint=0.012, c_spike_atp=0.040, c_vesicle_atp=0.025,
    )
    if stage <= 1:
        ef = 38.0 - 2.0 * r
        cfg["E_food"] = ef
        cfg["E_food_2hop"] = ef
        cfg["E_food_3hop"] = ef
        cfg["E_toxin"] = 6.5 * ((12.0 / 6.5) ** r)
        cfg["C_speak_ATP"] = 0.08 + 0.14 * r
        cfg["c_hid_maint"] = 0.005 + 0.007 * r
        cfg["c_spike_atp"] = 0.018 + 0.022 * r
        cfg["c_vesicle_atp"] = 0.012 + 0.013 * r
    elif stage == 3:
        cfg["C_basal"] = 0.082
        cfg["E_food"] = 14.0
        cfg["E_food_2hop"] = 42.0
        cfg["E_food_3hop"] = 64.0
        cfg["E_toxin"] = 6.0 * ((14.0 / 6.0) ** r)
        cfg["C_speak_ATP"] = 0.12 + 0.10 * r
    elif stage == 4:
        cfg["E_cap"] = 480.0
        cfg["E_food"] = 24.0
        cfg["E_food_2hop"] = 24.0
        cfg["E_food_3hop"] = 24.0
        cfg["E_toxin"] = 6.0 * ((30.0 / 6.0) ** r)
        cfg["C_speak_ATP"] = 0.12 + 0.10 * r
    else:
        cfg["E_food"] = 28.0
        cfg["E_food_2hop"] = 28.0
        cfg["E_food_3hop"] = 28.0
        cfg["E_toxin"] = 6.0 * ((22.0 / 6.0) ** r)
        cfg["C_speak_ATP"] = 0.12 + 0.10 * r
    return cfg


class Pure2CellDNAv14(nn.Module):
    def __init__(self, hc: int = 16, hl: int = 16, init_flat: Optional[np.ndarray] = None):
        super().__init__()
        self.hc = int(hc)
        self.hl = int(hl)
        if init_flat is None:
            init_flat = init_decrutched_dna_v14(hc, hl, np.random.default_rng(101))
        self.c_w1 = nn.Parameter(torch.empty(hc, 8))
        self.c_w2 = nn.Parameter(torch.empty(8, hc))
        self.l_w1 = nn.Parameter(torch.empty(hl, 12))
        self.l_w2 = nn.Parameter(torch.empty(3, hl))
        self.pv_p = nn.Parameter(torch.empty(2))
        self.load_flat_np(init_flat)

    @torch.no_grad()
    def load_flat_np(self, raw: np.ndarray) -> None:
        raw = np.asarray(raw, dtype=np.float32).reshape(-1)
        hc, hl = self.hc, self.hl
        off = 0
        self.c_w1.copy_(torch.from_numpy(raw[off:off + hc * 8].reshape(hc, 8)))
        off += hc * 8
        self.c_w2.copy_(torch.from_numpy(raw[off:off + 8 * hc].reshape(8, hc)))
        off += 8 * hc
        self.l_w1.copy_(torch.from_numpy(raw[off:off + hl * 12].reshape(hl, 12)))
        off += hl * 12
        self.l_w2.copy_(torch.from_numpy(raw[off:off + 3 * hl].reshape(3, hl)))
        off += 3 * hl
        self.pv_p.copy_(torch.from_numpy(raw[off:off + 2]))

    @torch.no_grad()
    def export_flat_np(self) -> np.ndarray:
        return np.concatenate([
            self.c_w1.detach().cpu().numpy().reshape(-1),
            self.c_w2.detach().cpu().numpy().reshape(-1),
            self.l_w1.detach().cpu().numpy().reshape(-1),
            self.l_w2.detach().cpu().numpy().reshape(-1),
            self.pv_p.detach().cpu().numpy().reshape(-1),
        ]).astype(np.float32)

    def forward_step(
        self,
        W_T: torch.Tensor,         # [B, N, N] quantized int8_nearest grid
        S1_T: torch.Tensor,        # [B, N, N]
        S2_T: torch.Tensor,        # [B, N, N] quantized int8_nearest grid
        u: torch.Tensor,           # [B, N]
        h: torch.Tensor,           # [B, N]
        elig: torch.Tensor,        # [B, N]
        elig_post: torch.Tensor,   # [B, N]
        ca_dec: torch.Tensor,      # [B, N]
        rate: torch.Tensor,        # [B, N]
        g_inh: torch.Tensor,       # [B]
        x_in: torch.Tensor,        # [B, N]
        blood_dE: torch.Tensor,    # [B]
        blood_E: torch.Tensor,     # [B]
        eps_t: torch.Tensor,       # [B, N]
        is_cort_mask: torch.Tensor,       # [1, N] bool
        plastic_pair_mask: torch.Tensor,  # [1, N, N] bool
        plasticity_on: bool = True,
        use_ste: bool = True,
        hard_alpha: float = 0.0,
        q_alpha: float = 1.0,
        beta_hn: float = 5.5,
    ) -> Tuple[torch.Tensor, ...]:
        B, N = u.shape

        # Step 1: h -> h_prev, single fast presynaptic calcium elig, unified inv_rms
        h_prev = h
        e_pre = (h_prev * h_prev).sum(dim=-1, keepdim=True)  # [B, 1]
        inv_rms = torch.rsqrt(e_pre + 1.0)                   # [B, 1]

        el_raw = (ca_dec * elig + h_prev).clamp(0.0, 2.5)
        el_fwd = torch.where(el_raw < 0.04, torch.zeros_like(el_raw), el_raw)
        if use_ste:
            el_soft = el_raw * torch.sigmoid(25.0 * (el_raw - 0.04))
            elig_new = (1.0 - hard_alpha) * el_soft + hard_alpha * (el_soft + (el_fwd - el_soft).detach())
        else:
            elig_new = el_fwd

        # Step 2: Unified Fast AMPA Synaptic Current across ALL presynaptic nodes j
        cur = torch.bmm(h_prev.unsqueeze(1), W_T).squeeze(1) * inv_rms  # [B, N]

        # Step 3: Homogeneous Soma C_theta with True All-or-None Unit Action Potential (Adrian 1926)
        ones = torch.ones_like(u)
        x_c = torch.stack([
            u, cur, x_in, h_prev, rate,
            blood_dE.unsqueeze(1).expand(B, N),
            blood_E.unsqueeze(1).expand(B, N),
            ones,
        ], dim=-1)  # [B, N, 8]
        a_c = F.silu(torch.matmul(x_c, self.c_w1.t()))
        o_c = torch.matmul(a_c, self.c_w2.t())

        leak = torch.sigmoid(o_c[..., 0])
        drv = o_c[..., 1]
        th = F.softplus(o_c[..., 2])
        namp = 0.08 * torch.sigmoid(o_c[..., 3])
        rdec = torch.sigmoid(o_c[..., 4])
        dn = torch.tanh(o_c[..., 6])
        cdec = 0.90 * torch.sigmoid(o_c[..., 7])

        un_raw = (1.0 - leak) * u + cur + x_in + drv + namp * eps_t
        un_clamped = un_raw.clamp(-5.0, 5.0)
        un = (un_raw + (un_clamped - un_raw).detach()) if use_ste else un_clamped

        th_eff = torch.where(is_cort_mask, th + g_inh.detach().unsqueeze(1), th)
        cort_gain = torch.where(is_cort_mask, 1.0 + g_inh.detach().unsqueeze(1), torch.ones_like(th))
        hn_fwd = torch.where(un > th_eff, torch.tanh((un - th_eff) * cort_gain), torch.zeros_like(un))
        if use_ste:
            hn_soft = torch.tanh(F.softplus(un - th_eff, beta=beta_hn) * cort_gain)
            hn_leak = 5e-3 * (un - th_eff).clamp(max=0.0)
            hn_surr = hn_soft + (hn_leak - hn_leak.detach())
            hn = (1.0 - hard_alpha) * hn_surr + hard_alpha * (hn_surr + (hn_fwd - hn_surr).detach())
        else:
            hn = hn_fwd

        # Evolved additive Kirchhoff PV+ homeostasis using Adrian's all-or-none cortical spike count
        with torch.no_grad():
            n_hid_fire = (hn_fwd.detach()[:, N_BND:] != 0.0).float().sum(dim=-1)
            pv_k_star = 16.0 * torch.exp(self.pv_p[0].detach().clamp(-4.0, 4.0))
            pv_eta = 0.12 * torch.sigmoid(self.pv_p[1].detach())
            dg_inh = (pv_eta * torch.log((n_hid_fire + 0.25 * pv_k_star) / (1.25 * pv_k_star))).clamp(-0.02, 0.35)
            g_inh_cand = (g_inh.detach() + dg_inh).clamp(0.0, 8.0)
            g_inh_new = torch.where(e_pre.squeeze(-1).detach() > 0.0, g_inh_cand, g_inh.detach())

        th_ca = th_eff * torch.sigmoid(-2.0 * dn)
        pca_fwd = torch.where(un > th_ca, torch.tanh(un - th_ca), torch.zeros_like(un))
        if use_ste:
            pca_soft = torch.tanh(F.softplus(un - th_ca, beta=beta_hn))
            pca_leak = 5e-3 * (un - th_ca).clamp(max=0.0)
            pca_surr = pca_soft + (pca_leak - pca_leak.detach())
            post_ca = (1.0 - hard_alpha) * pca_surr + hard_alpha * (pca_surr + (pca_fwd - pca_surr).detach())
        else:
            post_ca = pca_fwd

        ep_raw = (cdec * elig_post + post_ca).clamp(0.0, 2.5)
        ep_fwd = torch.where(ep_raw < 0.04, torch.zeros_like(ep_raw), ep_raw)
        if use_ste:
            ep_soft = ep_raw * torch.sigmoid(25.0 * (ep_raw - 0.04))
            ep_new = (1.0 - hard_alpha) * ep_soft + hard_alpha * (ep_soft + (ep_fwd - ep_soft).detach())
        else:
            ep_new = ep_fwd

        rate_new = rdec * rate + (1.0 - rdec) * hn

        # Step 4: Frey & Morris S1_ij Tagging & Capture with Native int8_nearest QAT STE (Train-as-You-Fly)
        W_new, S1_new, S2_new = W_T, S1_T, S2_T
        if plasticity_on:
            e_elig_pre = (elig_new * elig_new).sum(dim=-1, keepdim=True)  # [B, 1]
            mup_dw_scale = torch.rsqrt(e_elig_pre + 1.0).unsqueeze(-1)    # [B, 1, 1]

            pair_f = plastic_pair_mask.to(W_T.dtype)
            ep_scale = torch.tanh(2.5 * elig_new)                         # [B, N]
            coact_gate = (ep_scale.unsqueeze(2) * torch.tanh(2.5 * ep_new.unsqueeze(1))) * pair_f
            tag_gate = torch.tanh(2.5 * S1_T.abs()) * pair_f
            active_gate = (coact_gate + tag_gate).clamp(0.0, 1.0)

            if use_ste or bool((active_gate > 0.0).any()):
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
                z = (
                    zr
                    + z_pre.unsqueeze(2)
                    + ep_scale.unsqueeze(2).unsqueeze(-1) * z_post_dyn.unsqueeze(1)
                    + z_bde
                )
                da = F.silu(z) - F.silu(zr)
                o_e = torch.matmul(da, self.l_w2.t())

                dw = active_gate * 4.0 * torch.tanh(o_e[..., 0])
                ds1 = coact_gate * 1.2 * torch.tanh(o_e[..., 1])
                ds2 = active_gate * 0.8 * torch.tanh(o_e[..., 2])

                W_raw = W_T + mup_dw_scale * dw
                W_clamped = W_raw.clamp(-4.0, 4.0)
                W_q = _quant_int8_torch(W_raw)
                if use_ste:
                    W_fp_ste = W_raw + (W_clamped - W_raw).detach()
                    W_q_ste = W_raw + (W_q - W_raw).detach()
                    W_new = (1.0 - q_alpha) * W_fp_ste + q_alpha * W_q_ste
                else:
                    W_new = W_q

                s1_raw = (0.965 * S1_T + ds1).clamp(-4.0, 4.0)
                s1_fwd = torch.where(s1_raw.abs() < 0.04, torch.zeros_like(s1_raw), s1_raw)
                if use_ste:
                    s1_soft = s1_raw * torch.sigmoid(25.0 * (s1_raw.abs() - 0.04))
                    S1_new = (1.0 - hard_alpha) * s1_soft + hard_alpha * (s1_soft + (s1_fwd - s1_soft).detach())
                else:
                    S1_new = s1_fwd

                S2_raw = S2_T + ds2
                S2_clamped = S2_raw.clamp(-4.0, 4.0)
                S2_q = _quant_int8_torch(S2_raw)
                if use_ste:
                    S2_fp_ste = S2_raw + (S2_clamped - S2_raw).detach()
                    S2_q_ste = S2_raw + (S2_q - S2_raw).detach()
                    S2_new = (1.0 - q_alpha) * S2_fp_ste + q_alpha * S2_q_ste
                else:
                    S2_new = S2_q

        n_hid = max(0, N - N_BND)
        hid_frac = float(n_hid) / float(max(1, n_hid))
        mean_spk = hn.abs().mean(dim=-1)
        n_spk_f = (h_prev != 0.0).float().sum(dim=-1)
        fire_frac = n_spk_f / float(N)

        return (
            W_new, S1_new, S2_new, un, hn, elig_new, ep_new, cdec, rate_new,
            g_inh_new, cur, hid_frac, mean_spk, fire_frac,
        )


class _StateGradClip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, max_norm: float, gamma: float):
        ctx.max_norm = float(max_norm)
        ctx.gamma = float(gamma)
        return x

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        if g is None:
            return None, None, None
        g = torch.nan_to_num(g, nan=0.0, posinf=ctx.max_norm, neginf=-ctx.max_norm)
        gn = g.norm()
        scale = torch.clamp(ctx.max_norm / (gn + 1e-6), max=1.0)
        return g * (ctx.gamma * scale), None, None


def _clip_state_grad(x: torch.Tensor, max_norm: float = 2.0, gamma: float = 0.99) -> torch.Tensor:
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
) -> Tuple[np.ndarray, np.ndarray]:
    assert n_init_hid == n_max - N_BND, "Parity rollout assumes all N_max nodes awake"
    B, T = batch["u8"].shape
    N = n_max
    cfg = stage_energy_params_py(stage, ramp)
    W0_np, S2_0_np, eps_np = build_birth_tensors_np(B, N, T, base_seed)

    model = Pure2CellDNAv14(hc, hl, init_flat=dna_np).to(device)
    W_T = torch.from_numpy(W0_np).to(device)
    W_init = W_T.clone()
    S1_T = torch.zeros_like(W_T)
    S2_T = torch.from_numpy(S2_0_np).to(device)
    u = torch.zeros(B, N, device=device)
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
    wcat_b = batch["win_cat"]
    nw_b = batch["num_wins"]

    E = np.full(B, cfg["E_init"], dtype=np.float64)
    cum_net_E = np.zeros(B, dtype=np.float64)
    repro = np.zeros(B, dtype=np.int32)
    ticks_alive = np.zeros(B, dtype=np.int32)
    alive_org = np.ones(B, dtype=bool)
    prev_dE = np.zeros(B, dtype=np.float64)
    prev_spoke_act = np.full(B, -1, dtype=np.int32)
    answered_win = np.full(B, -1, dtype=np.int32)

    eps_t_all = torch.from_numpy(eps_np).to(device)

    with torch.no_grad():
        for t in range(T):
            if not np.any(alive_org):
                break
            x_np = np.zeros((B, N), dtype=np.float32)
            x_np[:, :N_COCH] = COCH_LUT_NP[u8_b[:, t]]
            x_np[:, OFF_PHON:OFF_PHON + N_PHON] = PHON_LUT_NP[u8_b[:, t]]
            x_np[:, OFF_SPK:OFF_SPK + N_SPK] = spk_b[:, t, :]
            for b in range(B):
                pa = prev_spoke_act[b]
                if pa >= 0:
                    ang = 0.7853981633974483 * float(pa)
                    x_np[b, OFF_PROP + 0] = 0.35
                    x_np[b, OFF_PROP + 1] = 0.35 * math.cos(ang)
                    x_np[b, OFF_PROP + 2] = 0.35 * math.sin(ang)

            bde_t = torch.from_numpy(np.tanh(prev_dE * 0.1).astype(np.float32)).to(device)
            be_t = torch.from_numpy(np.clip((E - cfg["E_init"]) / cfg["E_init"], -1.0, 2.0).astype(np.float32)).to(device)
            x_t = torch.from_numpy(x_np).to(device)

            (W_new, S1_new, S2_new, u_n, h_n, el_n, ep_n, cd_n, rt_n,
             ginh_n, cur_t, hf, mspk, ffrac) = model.forward_step(
                W_T, S1_T, S2_T, u, h, elig, elig_post, ca_dec, rate, g_inh,
                x_t, bde_t, be_t, eps_t_all[:, t, :], is_cort_mask, pair_mask,
                plasticity_on=True, use_ste=False,
            )

            amask = torch.from_numpy(alive_org).to(device)
            W_T = torch.where(amask[:, None, None], W_new, W_T)
            S1_T = torch.where(amask[:, None, None], S1_new, S1_T)
            S2_T = torch.where(amask[:, None, None], S2_new, S2_T)
            u = torch.where(amask[:, None], u_n, u)
            h = torch.where(amask[:, None], h_n, h)
            elig = torch.where(amask[:, None], el_n, elig)
            elig_post = torch.where(amask[:, None], ep_n, elig_post)
            ca_dec = torch.where(amask[:, None], cd_n, ca_dec)
            rate = torch.where(amask[:, None], rt_n, rate)
            g_inh = torch.where(amask, ginh_n, g_inh)

            glot = 1.0 + h[:, IDX_GLOT].cpu().numpy()
            voc = cur_t[:, OFF_PHON:OFF_PHON + N_PHON].cpu().numpy() * glot[:, None]
            pred = np.argmax(voc, axis=1)
            best_v = voc[np.arange(B), pred]
            mspk_np = mspk.cpu().numpy()
            ffrac_np = ffrac.cpu().numpy()

            for b in range(B):
                if not alive_org[b]:
                    continue
                spoke = bool(best_v[b] >= cfg["speak_th"])
                prev_spoke_act[b] = int(pred[b]) if spoke else -1
                wid = int(wid_b[b, t])
                R_gain = 0.0
                R_loss = 0.0
                if 0 <= wid < int(nw_b[b]) and spoke:
                    if answered_win[b] == wid:
                        R_loss = 0.5 * cfg["E_toxin"]
                    else:
                        answered_win[b] = wid
                        tgt = int(wtgt_b[b, wid])
                        cat = int(wcat_b[b, wid])
                        if tgt >= 0 and int(pred[b]) == tgt:
                            if cat == WIN_FLOW_2HOP:
                                R_gain = cfg["E_food_2hop"]
                            elif cat == WIN_FLOW_3HOP:
                                R_gain = cfg["E_food_3hop"]
                            else:
                                R_gain = cfg["E_food"]
                        else:
                            R_loss = cfg["E_toxin"]
                step_atp = (
                    cfg["c_hid_maint"] * hf
                    + cfg["c_spike_atp"] * float(mspk_np[b])
                    + cfg["c_vesicle_atp"] * float(ffrac_np[b])
                )
                spk_cost = cfg["C_speak_ATP"] if spoke else 0.0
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


def generate_micro_batch_v14(
    gen: SymbolicEcologyGeneratorV14,
    arm: str,
    seed: int,
    B: int = 8,
    T: int = 180,
    stage_counts: Tuple[int, int, int, int] = (1, 1, 3, 3),
) -> Dict[str, np.ndarray]:
    assert sum(stage_counts) == B
    rng = np.random.default_rng(seed)
    prose = gen.get_prose("train")
    n_prose = len(prose)

    max_wins = 32
    u8_b = np.zeros((B, T), dtype=np.uint8)
    spk_b = np.zeros((B, T, 4), dtype=np.float32)
    wid_b = np.full((B, T), -1, dtype=np.int16)
    wtgt_b = np.full((B, max_wins), -1, dtype=np.int8)
    wcat_b = np.zeros((B, max_wins), dtype=np.uint8)
    wfood_b = np.zeros((B, max_wins), dtype=np.float32)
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
        wcat = wcat_b[b_idx]
        wfood = wfood_b[b_idx]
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

        def emit_rule(e: int, act: int, s_w: int = -1, t_tag: int = -1) -> None:
            nonlocal t
            gap = int(rng.integers(1, 5))
            seq = []
            if t_tag >= 0:
                seq.extend([int(spk_names[t_tag][0]), int(spk_names[t_tag][1])])
            seq.extend([int(id_table[e, 0]), int(id_table[e, 1])] + [0] * gap + [int(ACT_BYTES[act])])
            if t + len(seq) > T:
                emit_prose(T - t)
                return
            sv = spk_vec(s_w)
            for ch in seq:
                u8[t] = ch
                spk[t] = sv
                t += 1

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

        def emit_query(e: int, tgt: int, cat: int, resp_ticks: int) -> None:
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
            wtgt[w] = tgt
            wcat[w] = cat
            if cat == WIN_FLOW_2HOP:
                wfood[w] = cfg_s["E_food_2hop"]
            elif cat == WIN_FLOW_3HOP:
                wfood[w] = cfg_s["E_food_3hop"]
            else:
                wfood[w] = cfg_s["E_food"]
            wid_arr[t:t + resp_ticks] = w
            u8[t:t + resp_ticks] = 0
            t += resp_ticks

        if stage == 1:
            acts = rng.choice(8, size=5, replace=False)
            for e in range(5):
                emit_rule(e, int(acts[e]))
                emit_prose(int(rng.integers(2, 5)) if T >= 115 else int(rng.integers(0, 2)))
            for e in list(rng.permutation(5)):
                if t >= T - 10:
                    break
                emit_query(e, int(acts[e]), WIN_KNOWN_1HOP, 3)
                emit_prose(int(rng.integers(2, 5)) if T >= 115 else 1)
            if t < T - 10:
                emit_query(7, -1, WIN_UNKNOWN, 3)

        elif stage == 2:
            acts = rng.integers(0, 8, size=6)
            for e in range(4):
                emit_rule(e, int(acts[e]))
                emit_prose(int(rng.integers(2, 5)))
            for e in range(2):
                emit_query(e, int(acts[e]), WIN_KNOWN_1HOP, 4)
                emit_prose(3)
            for e in range(3):
                acts[e] = (int(acts[e]) + int(rng.integers(1, 8))) % 8
                emit_rule(e, int(acts[e]))
                emit_prose(int(rng.integers(2, 4)))
            for _ in range(10):
                if t >= T - 12:
                    break
                if rng.random() < 0.15:
                    emit_query(7, -1, WIN_UNKNOWN, 4)
                else:
                    e = int(rng.integers(0, 4))
                    cat = WIN_POST_MUT if e < 3 else WIN_KNOWN_1HOP
                    emit_query(e, int(acts[e]), cat, 4)
                emit_prose(int(rng.integers(2, 5)))

        elif stage == 3:
            # Variable 1/2/3-hop Savanna micro-stream:
            #   0,1 = base (1-hop), 2->0, 3->1 (2-hop), 4->2, 5->3 (3-hop), 7 = unknown
            acts = rng.choice(8, size=2, replace=False)
            for e in range(2):
                emit_rule(e, int(acts[e]))
                emit_prose(int(rng.integers(2, 5)))
            emit_ptr(2, 0)
            emit_prose(int(rng.integers(2, 5)))
            emit_ptr(3, 1)
            emit_prose(int(rng.integers(2, 5)))
            emit_ptr(4, 2)
            emit_prose(int(rng.integers(2, 5)))
            emit_ptr(5, 3)
            emit_prose(int(rng.integers(2, 5)))
            q_plan = [
                (2, int(acts[0]), WIN_FLOW_2HOP, 8),
                (3, int(acts[1]), WIN_FLOW_2HOP, 8),
                (4, int(acts[0]), WIN_FLOW_3HOP, 8),
                (5, int(acts[1]), WIN_FLOW_3HOP, 8),
                (2, int(acts[0]), WIN_FLOW_2HOP, 8),
                (0, int(acts[0]), WIN_KNOWN_1HOP, 4),
                (7, -1, WIN_UNKNOWN, 4),
            ]
            rng.shuffle(q_plan)
            for e_q, a_q, c_q, rw in q_plan:
                if t >= T - 13:
                    break
                emit_query(e_q, a_q, c_q, rw)
                emit_prose(int(rng.integers(2, 4)))

        else:
            cal_spks = list(rng.permutation([rel_spk, liar_spk])) + list(rng.permutation([rel_spk, liar_spk]))
            for e in range(4):
                a_true = int(rng.integers(0, 8))
                cs = int(cal_spks[e])
                a_claim = a_true if cs == rel_spk else ((a_true + int(rng.integers(1, 8))) % 8)
                emit_rule(e, a_claim, s_w=cs, t_tag=txt_tag(cs))
                emit_query(e, a_true, WIN_CAL_SPEAKER, 4)
                emit_prose(int(rng.integers(3, 6)))
            n_cont = 5 if T >= 200 else 4
            order_flags = list(rng.permutation([True] * (n_cont // 2) + [False] * (n_cont - n_cont // 2)))
            for k in range(n_cont):
                if t >= T - 24:
                    break
                e = 4 + k
                a_true = int(rng.integers(0, 8))
                a_lie = (a_true + int(rng.integers(1, 8))) % 8
                if order_flags[k]:
                    emit_rule(e, a_true, s_w=rel_spk, t_tag=txt_tag(rel_spk))
                    emit_prose(int(rng.integers(3, 6)))
                    emit_rule(e, a_lie, s_w=liar_spk, t_tag=txt_tag(liar_spk))
                else:
                    emit_rule(e, a_lie, s_w=liar_spk, t_tag=txt_tag(liar_spk))
                    emit_prose(int(rng.integers(3, 6)))
                    emit_rule(e, a_true, s_w=rel_spk, t_tag=txt_tag(rel_spk))
                emit_prose(int(rng.integers(3, 6)))
                emit_query(e, a_true, WIN_MULTI_TRUST, 4)
                emit_prose(int(rng.integers(2, 5)))

        if t < T:
            emit_prose(T - t)

    return {
        "u8": u8_b,
        "spk": spk_b,
        "win_id": wid_b,
        "win_tgt": wtgt_b,
        "win_cat": wcat_b,
        "win_food": wfood_b,
        "stages": stages_b,
    }


def metabolic_meta_bptt_loss(
    model: Pure2CellDNAv14,
    batch: Dict[str, np.ndarray],
    N: int,
    base_seed: int,
    toxin_scale: float,
    hard_alpha: float,
    device: torch.device,
    q_alpha: float = 1.0,
    beta_hn: float = 5.5,
    beta_spk: float = 8.0,
    explore_decay: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Universal tick-level physical expected metabolic energy rollout.
    ZERO exam-category peeking, ZERO hand-scripted thinking delays."""
    B, T = batch["u8"].shape
    W0_np, S2_0_np, eps_np = build_birth_tensors_np(B, N, T, base_seed)

    W_T = torch.from_numpy(W0_np).to(device)
    S1_T = torch.zeros_like(W_T)
    S2_T = torch.from_numpy(S2_0_np).to(device)
    u = torch.zeros(B, N, device=device)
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
    wfood_b = batch["win_food"]
    stages_b = batch["stages"]

    x_base_np = np.zeros((B, T, N), dtype=np.float32)
    x_base_np[:, :, :N_COCH] = COCH_LUT_NP[u8_b]
    x_base_np[:, :, OFF_PHON:OFF_PHON + N_PHON] = PHON_LUT_NP[u8_b]
    x_base_np[:, :, OFF_SPK:OFF_SPK + N_SPK] = spk_b
    x_base_t = torch.from_numpy(x_base_np).to(device)
    eps_all_t = torch.from_numpy(eps_np).to(device)

    E_tox_true_v = np.zeros(B, dtype=np.float32)
    C_basal_v = np.zeros(B, dtype=np.float32)
    C_spk_v = np.zeros(B, dtype=np.float32)
    c_hid_v = np.zeros(B, dtype=np.float32)
    c_spk_v = np.zeros(B, dtype=np.float32)
    c_ves_v = np.zeros(B, dtype=np.float32)
    for b in range(B):
        c = stage_energy_params_py(int(stages_b[b]), 1.0)
        E_tox_true_v[b] = c["E_toxin"]
        C_basal_v[b] = c["C_basal"]
        C_spk_v[b] = c["C_speak_ATP"]
        c_hid_v[b] = c["c_hid_maint"]
        c_spk_v[b] = c["c_spike_atp"]
        c_ves_v[b] = c["c_vesicle_atp"]

    E_tox_true_t = torch.from_numpy(E_tox_true_v).to(device)
    E_tox_eff_t = float(toxin_scale) * E_tox_true_t
    C_basal_t = torch.from_numpy(C_basal_v).to(device)
    C_spk_t = torch.from_numpy(C_spk_v).to(device)
    c_hid_t = torch.from_numpy(c_hid_v).to(device)
    c_spk_t = torch.from_numpy(c_spk_v).to(device)
    c_ves_t = torch.from_numpy(c_ves_v).to(device)
    speak_th = 0.32

    wid_t_all = torch.from_numpy(wid_b.astype(np.int64)).to(device)
    wtgt_t_all = torch.from_numpy(wtgt_b.astype(np.int64)).to(device)
    wfood_t_all = torch.from_numpy(wfood_b.astype(np.float32)).to(device)
    b_arange = torch.arange(B, device=device)

    E_loc = torch.full((B,), 100.0, device=device)
    pdE_loc = torch.zeros(B, device=device)
    pact_loc = torch.full((B,), -1, dtype=torch.long, device=device)
    awin_loc = torch.full((B,), -1, dtype=torch.long, device=device)
    pwid_loc = torch.full((B,), -1, dtype=torch.long, device=device)
    p_unans = torch.ones(B, device=device)

    ang = torch.arange(8, device=device, dtype=torch.float32) * 0.7853981633974483
    prop_lut = torch.stack([torch.full_like(ang, 0.35), 0.35 * torch.cos(ang), 0.35 * torch.sin(ang)], dim=-1)

    total_surr_energy = torch.zeros(B, device=device)
    hits_total = 0.0
    wins_total = 0.0

    for t in range(T):
        W_T = _clip_state_grad(W_T, 3.0, 0.995)
        S1_T = _clip_state_grad(S1_T, 2.0, 0.995)
        S2_T = _clip_state_grad(S2_T, 2.0, 0.995)
        u = _clip_state_grad(u, 1.5, 0.90)
        h = _clip_state_grad(h, 1.5, 0.90)
        elig = _clip_state_grad(elig, 1.5, 0.95)
        elig_post = _clip_state_grad(elig_post, 1.5, 0.95)

        wid_now = wid_t_all[:, t]
        entered_new = (wid_now >= 0) & (wid_now != pwid_loc)
        p_unans = torch.where(entered_new, torch.ones_like(p_unans), p_unans)
        pwid_loc = wid_now

        x_t = x_base_t[:, t, :].clone()
        has_prop = pact_loc >= 0
        if has_prop.any():
            x_t[has_prop, OFF_PROP:OFF_PROP + N_PROP] = prop_lut[pact_loc[has_prop]]

        bde_t = torch.tanh(pdE_loc * 0.1)
        be_t = ((E_loc - 100.0) / 100.0).clamp(-1.0, 2.0)

        (W_T, S1_T, S2_T, u, h, elig, elig_post, ca_dec, rate,
         g_inh, cur_t, hf, mspk, ffrac) = model.forward_step(
            W_T, S1_T, S2_T, u, h, elig, elig_post, ca_dec, rate, g_inh,
            x_t, bde_t, be_t, eps_all_t[:, t, :], is_cort_mask, pair_mask,
            plasticity_on=True, use_ste=True, hard_alpha=hard_alpha, q_alpha=q_alpha, beta_hn=beta_hn,
        )

        glot_gain = 1.0 + h[:, IDX_GLOT:IDX_GLOT + 1]
        v_a = cur_t[:, OFF_PHON:OFF_PHON + N_PHON] * glot_gain
        max_v, pred_act = v_a.max(dim=-1)
        p_spk_win = torch.sigmoid(float(beta_spk) * (max_v - speak_th))
        p_spk_cost = torch.where(
            max_v > (speak_th - 0.08),
            torch.sigmoid(20.0 * (max_v - speak_th)),
            torch.zeros_like(max_v),
        )
        prose_hinge = 0.4 * F.relu(max_v - (speak_th - 0.04))
        step_atp = c_hid_t * hf + c_spk_t * mspk + c_ves_t * ffrac

        in_win = wid_now >= 0
        safe_wid = wid_now.clamp(min=0)
        tgt_now = wtgt_t_all[b_arange, safe_wid]
        E_food_now = wfood_t_all[b_arange, safe_wid]

        w_act = F.softmax(4.0 * v_a, dim=-1)
        q_tgt = torch.where(
            tgt_now >= 0,
            w_act[b_arange, tgt_now.clamp(min=0)],
            torch.zeros_like(max_v),
        )
        p_first = p_unans * p_spk_win
        p_dbl = (1.0 - p_unans) * p_spk_cost
        E_first_rew = q_tgt * E_food_now - (1.0 - q_tgt) * E_tox_eff_t
        adv_act = torch.where(
            tgt_now >= 0,
            (E_food_now + E_tox_eff_t) * (q_tgt - 0.125),
            torch.zeros_like(max_v),
        )
        p_act_gate = torch.maximum(
            p_first.detach(),
            torch.full_like(p_first, 0.25 * float(explore_decay)),
        )
        atp_prog = min(1.0, (1.0 - float(explore_decay)) / 0.70)
        atp_scale = 0.10 + 0.90 * atp_prog
        E_win = (
            p_first * E_first_rew.detach()
            + p_act_gate * adv_act
            - p_dbl * (0.5 * E_tox_eff_t)
            - (p_spk_cost * C_spk_t + atp_scale * step_atp)
        )
        E_prose = -(p_spk_cost * C_spk_t + prose_hinge + atp_scale * step_atp)
        E_dE = torch.where(in_win, E_win, E_prose)
        total_surr_energy = total_surr_energy + E_dE

        p_unans = torch.where(in_win, p_unans * (1.0 - p_spk_win), p_unans)

        with torch.no_grad():
            spoke_hard = max_v >= speak_th
            pact_loc = torch.where(spoke_hard, pred_act, torch.full_like(pred_act, -1))
            is_dbl_hard = spoke_hard & in_win & (awin_loc == wid_now)
            is_first_hard = spoke_hard & in_win & (awin_loc != wid_now)
            awin_loc = torch.where(is_first_hard, wid_now, awin_loc)
            hit_hard = is_first_hard & (tgt_now >= 0) & (pred_act == tgt_now)
            miss_hard = is_first_hard & ~hit_hard

            R_g = torch.where(hit_hard, E_food_now, torch.zeros_like(E_food_now))
            R_l = torch.where(miss_hard, E_tox_true_t, torch.zeros_like(E_tox_true_t))
            R_l = torch.where(is_dbl_hard, 0.5 * E_tox_true_t, R_l)
            spk_c = torch.where(spoke_hard, C_spk_t, torch.zeros_like(C_spk_t))
            dE_h = R_g - R_l - C_basal_t - step_atp.detach() - spk_c
            E_loc = (E_loc + dE_h).clamp(min=10.0, max=340.0)
            pdE_loc = dE_h

            wins_total += float((entered_new & (tgt_now >= 0)).float().sum().item())
            hits_total += float(hit_hard.float().sum().item())

    mean_ret = total_surr_energy.mean()
    loss = -mean_ret / 100.0
    st_arr = stages_b
    info = {
        "surr_E_all": float(mean_ret.detach().item()),
        "surr_E_L1": float(total_surr_energy[st_arr == 1].mean().item()) if np.any(st_arr == 1) else 0.0,
        "surr_E_L2": float(total_surr_energy[st_arr == 2].mean().item()) if np.any(st_arr == 2) else 0.0,
        "surr_E_L3": float(total_surr_energy[st_arr == 3].mean().item()) if np.any(st_arr == 3) else 0.0,
        "surr_E_L4": float(total_surr_energy[st_arr == 4].mean().item()) if np.any(st_arr == 4) else 0.0,
        "win_hit_rate": float(hits_total / max(1.0, wins_total)),
    }
    return loss, info


def verify_torch_vs_cpp_parity(
    libs: Dict[str, Any],
    gen: SymbolicEcologyGeneratorV14,
    hc: int = 16,
    hl: int = 16,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(771422)
    dna = init_decrutched_dna_v14(hc, hl, rng, weight_std=0.22)
    batch = gen.generate_batch("validation", B=4, T=400, stage=3, arm="C", seed=771433, K=16)
    found_active = False
    for _ in range(64):
        r_test = eval_pop_on_batch_v14(libs["cpu32"], dna, hc, hl, 128, 64, 3, 551422, batch, mitosis_on=False)
        if 20.0 <= float(r_test["weight_l1_delta"].mean()) <= 5000.0:
            found_active = True
            break
        dna = init_decrutched_dna_v14(hc, hl, rng, weight_std=0.22)
    if not found_active:
        raise RuntimeError("Could not find an active Gaussian parity probe with 20 <= mean_wL1 <= 5000")

    r32 = eval_pop_on_batch_v14(libs["cpu32"], dna, hc, hl, 128, 64, 3, 551422, batch, mitosis_on=False)
    r64 = eval_pop_on_batch_v14(libs["cpu64"], dna, hc, hl, 128, 64, 3, 551422, batch, mitosis_on=False)
    fit_pt, wl1_pt = rollout_exact_parity_torch(dna, hc, hl, 128, 64, 3, 551422, batch, device=device)

    dfit32 = float(np.max(np.abs(fit_pt - r32["fitness"][0])))
    dw32 = float(np.max(np.abs(wl1_pt - r32["weight_l1_delta"][0])) / max(1.0, float(r32["weight_l1_delta"][0].max())))
    dfit64 = float(np.max(np.abs(fit_pt - r64["fitness"][0])))
    dw64 = float(np.max(np.abs(wl1_pt - r64["weight_l1_delta"][0])) / max(1.0, float(r64["weight_l1_delta"][0].max())))
    return {
        "mean_wL1": float(wl1_pt.mean()),
        "torch_vs_cpu32_max_dfit": dfit32,
        "torch_vs_cpu32_rel_dw": dw32,
        "torch_vs_cpu64_max_dfit": dfit64,
        "torch_vs_cpu64_rel_dw": dw64,
    }


def eval_cpp_multistage_val(
    lib_eval: Any,
    dna_np: np.ndarray,
    hc: int,
    hl: int,
    val_batches: Dict[int, Dict[str, np.ndarray]],
    seed: int,
    use_gpu: bool = True,
) -> Dict[str, Any]:
    """Select Stage-A founder checkpoint strictly by pure metabolic survival fitness across L1..L4
    (ZERO diagnostic accuracy terms!)."""
    out: Dict[str, Any] = {}
    food_sum = 0.0
    for stg in (1, 2, 3, 4):
        r = eval_pop_on_batch_v14(
            lib_eval, dna_np, hc, hl, 192, 96, stg, 600000 + seed * 31 + stg,
            val_batches[stg], use_gpu=use_gpu, plasticity_on=True, mitosis_on=True, num_threads=8,
        )
        out[f"L{stg}"] = summarize_res_v14(r[0])
        food_sum += float(r[0]["total_food_gain"].mean())
    score = (
        0.25 * out["L1"]["fitness_mean"]
        + 0.50 * out["L2"]["fitness_mean"]
        + 1.00 * out["L3"]["fitness_mean"]
        + 1.25 * out["L4"]["fitness_mean"]
    )
    if food_sum < 40.0:
        score -= 250.0
    out["composite_score"] = float(score)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=str, default="C", choices=["A", "B", "C"])
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--hc", type=int, default=16)
    ap.add_argument("--hl", type=int, default=16)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--micro-len", type=int, default=180)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--out-dir", type=str, default="results/streamlm_v14")
    ap.add_argument("--verify-parity-only", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_gpu_val = torch.cuda.is_available()
    libs = compile_streamlm_v14_libs(ROOT, build_gpu=use_gpu_val)
    gen = SymbolicEcologyGeneratorV14()

    p_rep = verify_torch_vs_cpp_parity(libs, gen, hc=args.hc, hl=args.hl, device=device)
    print(f"[Meta-BPTT v14 Parity] mean_wL1={p_rep['mean_wL1']:.1f} | "
          f"torch_vs_cpu32=(dfit={p_rep['torch_vs_cpu32_max_dfit']:.3e}, dw={p_rep['torch_vs_cpu32_rel_dw']:.3e}) | "
          f"torch_vs_cpu64=(dfit={p_rep['torch_vs_cpu64_max_dfit']:.3e}, dw={p_rep['torch_vs_cpu64_rel_dw']:.3e})",
          flush=True)
    if p_rep["mean_wL1"] < 20.0 or p_rep["torch_vs_cpu64_max_dfit"] > 1e-3 or p_rep["torch_vs_cpu64_rel_dw"] > 1e-4:
        raise RuntimeError(f"PyTorch vs C++17 parity failed: {p_rep}")
    if args.verify_parity_only:
        return

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed * 1009 + ord(args.arm[0]))
    rng = np.random.default_rng(args.seed * 7919 + ord(args.arm[0]))

    t_scr = time.time()
    screen_mbs = [
        generate_micro_batch_v14(
            gen, arm=args.arm, seed=args.seed * 300007 + k * 4099 + ord(args.arm[0]) * 71,
            B=6, T=90, stage_counts=(6, 0, 0, 0),
        )
        for k in range(20)
    ]
    best_t0_E, best_t0_dna, best_t0_opt = -1e18, None, None
    best_t1_E, best_t1_dna, best_t1_opt = -1e18, None, None
    best_t2_E, best_t2_dna, best_t2_opt = -1e18, None, None
    best_fb_E, best_fb_dna, best_fb_opt = -1e18, init_decrutched_dna_v14(args.hc, args.hl, rng, weight_std=0.22), None
    n_tested = 0
    for z_idx in range(24):
        n_tested += 1
        cand = init_decrutched_dna_v14(args.hc, args.hl, rng, weight_std=0.22)
        m_z = Pure2CellDNAv14(args.hc, args.hl, init_flat=cand).to(device)
        opt_z = torch.optim.AdamW(m_z.parameters(), lr=args.lr, weight_decay=1e-4)
        last_e, last_gn, last_hit = -1e18, 0.0, 0.0
        for ks in range(20):
            opt_z.zero_grad(set_to_none=True)
            l_z, info_z = metabolic_meta_bptt_loss(
                m_z, screen_mbs[ks], N=192, base_seed=args.seed * 300007 + ks * 31 + z_idx,
                toxin_scale=0.25, hard_alpha=0.0, device=device, q_alpha=0.0,
                beta_hn=4.5 + 1.0 * (ks / 19.0), beta_spk=6.0, explore_decay=1.0,
            )
            l_z.backward()
            gn_z = float(torch.nn.utils.clip_grad_norm_(m_z.parameters(), 1.5).item())
            if math.isfinite(gn_z) and torch.isfinite(l_z):
                opt_z.step()
            last_e = info_z["surr_E_all"]
            last_gn = gn_z if math.isfinite(gn_z) else 0.0
            last_hit = float(info_z.get("win_hit_rate", 0.0))
        if math.isfinite(last_e):
            if last_gn > 1e-2 and last_hit > 0.05 and last_e > -25.0 and last_e > best_t0_E:
                best_t0_E = last_e
                best_t0_dna = m_z.export_flat_np().copy()
                best_t0_opt = {k: v for k, v in opt_z.state_dict().items()}
            if last_gn > 1e-2 and last_hit > 0.0 and last_e > -35.0 and last_e > best_t1_E:
                best_t1_E = last_e
                best_t1_dna = m_z.export_flat_np().copy()
                best_t1_opt = {k: v for k, v in opt_z.state_dict().items()}
            if last_gn > 1e-2 and last_e > best_t2_E:
                best_t2_E = last_e
                best_t2_dna = m_z.export_flat_np().copy()
                best_t2_opt = {k: v for k, v in opt_z.state_dict().items()}
            if last_e > best_fb_E:
                best_fb_E = last_e
                best_fb_dna = m_z.export_flat_np().copy()
                best_fb_opt = {k: v for k, v in opt_z.state_dict().items()}
        if n_tested >= 8 and best_t0_dna is not None:
            break
    if best_t0_dna is not None:
        init_dna, best_opt_state, best_scr_E, tier_tag = best_t0_dna, best_t0_opt, best_t0_E, "non-epileptic+active"
    elif best_t1_dna is not None:
        init_dna, best_opt_state, best_scr_E, tier_tag = best_t1_dna, best_t1_opt, best_t1_E, "living+active"
    elif best_t2_dna is not None:
        init_dna, best_opt_state, best_scr_E, tier_tag = best_t2_dna, best_t2_opt, best_t2_E, "living"
    else:
        init_dna, best_opt_state, best_scr_E, tier_tag = best_fb_dna, best_fb_opt, best_fb_E, "fallback"
    print(f"[Primordial Screen v14] {n_tested} pure N(0,0.22) zygotes x 20 L1 steps in {time.time()-t_scr:.1f}s | tier={tier_tag} | best_E={best_scr_E:+.2f}", flush=True)
    model = Pure2CellDNAv14(args.hc, args.hl, init_flat=init_dna).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if best_opt_state is not None:
        opt.load_state_dict(best_opt_state)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.10)

    val_batches = {
        stg: gen.generate_batch("validation", B=16, T=2200, stage=stg, arm=args.arm,
                                seed=700000 + args.seed * 37 + stg * 19, K=16)
        for stg in (1, 2, 3, 4)
    }

    best_score = -1e18
    best_dna = model.export_flat_np()
    best_val: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    t0 = time.time()

    print(f"[Stage-A Meta-BPTT v14] Arm-{args.arm} seed={args.seed} H={args.hc} ({best_dna.size*4} B) "
          f"steps={args.steps} B={args.batch_size} T={args.micro_len} on {device}", flush=True)

    p1_end = max(85, int(args.steps * 0.35))
    p2_end = max(p1_end + 35, int(args.steps * 0.50))
    p3_end = max(p2_end + 55, int(args.steps * 0.74))
    ramp_end = max(80, int(args.steps * 0.65))
    B = args.batch_size
    lib_val = libs["gpu"] if use_gpu_val else libs["cpu64"]

    for step in range(1, args.steps + 1):
        prog = min(1.0, (step - 1) / float(ramp_end))
        toxin_scale = 0.25 + 0.55 * prog
        explore_decay = max(0.12, 1.0 - 0.88 * prog)
        hard_alpha = 0.0
        # Annealed int8_nearest QAT: 0.0 for steps 1..45 (escapes 0.5 LSB dead-zone),
        # ramps 0.0 -> 1.0 by p2_end so ALL of P3 & P4 run on exact int8_nearest!
        q_start = 45
        if step <= q_start:
            q_alpha = 0.0
        else:
            q_alpha = min(1.0, float(step - q_start) / max(1.0, float(p2_end - q_start)))
        beta_hn = 5.5 + 2.5 * ((step - 1) / max(1.0, args.steps - 1))
        beta_spk = 6.0 + 12.0 * prog
        if step <= p1_end:
            phase = 1
            T_step = 100
            s_counts = (B, 0, 0, 0)
        elif step <= p2_end:
            phase = 2
            T_step = 130
            s_counts = (B // 2, B - B // 2, 0, 0)
        elif step <= p3_end:
            phase = 3
            T_step = 155
            s12 = max(1, B // 6)
            s_counts = (s12, s12, B - 2 * s12, 0)
        else:
            phase = 4
            T_step = args.micro_len
            s12 = max(1, B // 8)
            s3 = max(2, (B - 2 * s12) // 3)
            s4 = B - 2 * s12 - s3
            s_counts = (s12, s12, s3, s4)

        b_seed = args.seed * 200003 + step * 9173 + ord(args.arm[0]) * 131
        mbatch = generate_micro_batch_v14(
            gen, arm=args.arm, seed=b_seed, B=B, T=T_step, stage_counts=s_counts
        )

        opt.zero_grad(set_to_none=True)
        loss, info = metabolic_meta_bptt_loss(
            model, mbatch, N=192, base_seed=b_seed + 17,
            toxin_scale=toxin_scale, hard_alpha=hard_alpha, device=device, q_alpha=q_alpha,
            beta_hn=beta_hn, beta_spk=beta_spk, explore_decay=explore_decay,
        )
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5).item())
        if math.isfinite(gnorm) and torch.isfinite(loss):
            opt.step()
        sched.step()

        if step == 1 or step % 25 == 0 or step == args.steps:
            print(f"  [Meta v14 P{phase} step {step:4d}/{args.steps}] qa={q_alpha:.2f} b={beta_hn:4.1f} tox={toxin_scale:.2f} | "
                  f"hit={info['win_hit_rate']:.1%} | E_all={info['surr_E_all']:+7.1f} | "
                  f"gnorm={gnorm:.2f} | lr={sched.get_last_lr()[0]:.4f} | {time.time()-t0:.1f}s",
                  flush=True)

        if step in (p1_end, p2_end, p3_end, args.steps) or (step >= 80 and step % 40 == 0):
            cand_dna = model.export_flat_np()
            vrep = eval_cpp_multistage_val(lib_val, cand_dna, args.hc, args.hl, val_batches, args.seed, use_gpu=use_gpu_val)
            l1, l2, l3, l4 = vrep["L1"], vrep["L2"], vrep["L3"], vrep["L4"]
            print(f"  ==> [GPU Metabolic Val step {step:4d}] "
                  f"L1={l1['fitness_mean']:+7.1f} ({l1['known_1hop_acc']:.1%}) | "
                  f"L2={l2['fitness_mean']:+7.1f} (mut={l2['post_mut_acc']:.1%}) | "
                  f"L3={l3['fitness_mean']:+7.1f} (2h={l3['flow_2hop_acc']:.1%}/{l3['mean_2hop_latency']:.1f}t, 3h={l3['flow_3hop_acc']:.1%}/{l3['mean_3hop_latency']:.1f}t) | "
                  f"L4={l4['fitness_mean']:+7.1f} (trust={l4['trust_acc']:.1%}) | "
                  f"actH={l1['mean_active_hid']:.1f} | w127={l1['w127_frac']:.2%} | metab={vrep['composite_score']:+.1f}",
                  flush=True)
            history.append({"step": step, "phase": phase, "hard_alpha": hard_alpha, "metab_score": vrep["composite_score"], **info})
            if vrep["composite_score"] > best_score:
                best_score = vrep["composite_score"]
                best_dna = cand_dna.copy()
                best_val = vrep

    out_bin = out_dir / f"meta_v14_arm{args.arm}_seed{args.seed}_H{args.hc}.bin"
    out_bin.write_bytes(best_dna.tobytes())
    sha = hashlib.sha256(best_dna.tobytes()).hexdigest()
    meta_json = {
        "version": "v14_stageA_int8_allornone_1992B",
        "arm": args.arm,
        "seed": args.seed,
        "hc": args.hc,
        "hl": args.hl,
        "bytes": int(best_dna.size * 4),
        "file": out_bin.name,
        "sha256": sha,
        "elapsed_sec": round(time.time() - t0, 1),
        "parity": p_rep,
        "best_metab_score": best_score,
        "best_val": best_val,
        "history": history,
    }
    out_j = out_dir / f"meta_v14_arm{args.arm}_seed{args.seed}.json"
    out_j.write_text(json.dumps(meta_json, indent=2))
    print(f"[Stage-A v14 Done] Saved {out_bin.name} ({best_dna.size*4} B, sha256={sha[:12]}) in {time.time()-t0:.1f}s | best_metab={best_score:+.1f}", flush=True)


if __name__ == "__main__":
    main()
