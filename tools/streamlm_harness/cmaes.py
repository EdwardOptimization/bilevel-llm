"""
Shared Genome Initialization, Neutral Duplication, Morphogenesis Decoding & Sep-CMA-ES
(`tools/streamlm_harness/cmaes.py`).

Eliminates copy-pasting `SepCMAES` and genome layout helpers across `streamlm_v25+`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np


def dna_float_count(
    hc: int,
    hl: int,
    u_dim: int = 4,
    c_base_in: int = 7,
    c_base_out: int = 6,
    l_in: int = 12,
    l_out: int = 3,
    n_tail: int = 6,
) -> int:
    c_in = int(c_base_in) + int(u_dim)
    c_out = int(c_base_out) + 2 * int(u_dim)
    return int(hc) * (c_in + c_out) + int(hl) * (int(l_in) + int(l_out)) + int(n_tail)


def init_decrutched_dna(
    hc: int,
    hl: int,
    rng: np.random.Generator,
    weight_std: float = 0.22,
    u_dim: int = 4,
    c_base_in: int = 7,
    c_base_out: int = 6,
    l_in: int = 12,
    l_out: int = 3,
    n_tail: int = 6,
) -> np.ndarray:
    """100% pure i.i.d. zero-mean Gaussian cold-start genome with exact fan-in muP."""
    c_in = int(c_base_in) + int(u_dim)
    c_out = int(c_base_out) + 2 * int(u_dim)
    cw1_std = weight_std * math.sqrt(8.0 / float(c_in))
    lw1_std = weight_std * 0.85 * math.sqrt(12.0 / float(l_in))
    cw1 = rng.normal(0.0, cw1_std, size=(hc, c_in)).astype(np.float32)
    cw2 = rng.normal(0.0, weight_std * 0.65, size=(c_out, hc)).astype(np.float32)
    lw1 = rng.normal(0.0, lw1_std, size=(hl, int(l_in))).astype(np.float32)
    lw2 = rng.normal(0.0, weight_std * 0.65, size=(int(l_out), hl)).astype(np.float32)
    extra_tail = int(n_tail) - 6
    if extra_tail < 0:
        raise ValueError(f"n_tail must be >= 6, got {n_tail}")
    if extra_tail > 0:
        s1p = rng.normal(0.0, weight_std * math.sqrt(float(hl)), size=(extra_tail,)).astype(np.float32)
        pvp = rng.normal(0.0, weight_std, size=(2,)).astype(np.float32)
        devp = rng.normal(0.0, weight_std, size=(4,)).astype(np.float32)
        return np.concatenate([cw1.reshape(-1), cw2.reshape(-1), lw1.reshape(-1), lw2.reshape(-1), s1p, pvp, devp])
    pvp = rng.normal(0.0, weight_std, size=(2,)).astype(np.float32)
    devp = rng.normal(0.0, weight_std, size=(4,)).astype(np.float32)
    return np.concatenate([cw1.reshape(-1), cw2.reshape(-1), lw1.reshape(-1), lw2.reshape(-1), pvp, devp])


def duplicate_dna_jitter(
    src: np.ndarray,
    hc: int,
    hl: int,
    jitter_eps: float,
    rng: np.random.Generator,
    u_dim: int = 4,
    c_base_in: int = 7,
    c_base_out: int = 6,
    l_in: int = 12,
    l_out: int = 3,
    n_tail: int = 6,
    jitter_tail: bool = True,
) -> np.ndarray:
    """Exact function-preserving neutral 2x genome duplication (`jitter_eps == 0 -> max|dfit| == 0`;
    when `jitter_tail=False`, keeps `tail_new = tail` so even non-zero `jitter_eps` has 0.00 parent loss!)."""
    c_in = int(c_base_in) + int(u_dim)
    c_out = int(c_base_out) + 2 * int(u_dim)
    li, lo, nt = int(l_in), int(l_out), int(n_tail)
    hc2, hl2 = hc * 2, hl * 2
    dst = np.zeros(
        dna_float_count(hc2, hl2, u_dim=u_dim, c_base_in=c_base_in, c_base_out=c_base_out, l_in=li, l_out=lo, n_tail=nt),
        dtype=np.float32,
    )
    s_cw1 = 0
    s_cw2 = s_cw1 + hc * c_in
    s_lw1 = s_cw2 + c_out * hc
    s_lw2 = s_lw1 + hl * li
    s_tail = s_lw2 + lo * hl

    d_cw1 = 0
    d_cw2 = d_cw1 + hc2 * c_in
    d_lw1 = d_cw2 + c_out * hc2
    d_lw2 = d_lw1 + hl2 * li
    d_tail = d_lw2 + lo * hl2

    cw1 = src[s_cw1:s_cw2].reshape(hc, c_in)
    cw2 = src[s_cw2:s_lw1].reshape(c_out, hc)
    lw1 = src[s_lw1:s_lw2].reshape(hl, li)
    lw2 = src[s_lw2:s_tail].reshape(lo, hl)
    tail = src[s_tail : s_tail + nt]

    jit_c = rng.normal(0.0, jitter_eps, size=cw1.shape).astype(np.float32) if jitter_eps > 0.0 else np.zeros_like(cw1)
    jit_l = rng.normal(0.0, jitter_eps, size=lw1.shape).astype(np.float32) if jitter_eps > 0.0 else np.zeros_like(lw1)
    jit_t = rng.normal(0.0, jitter_eps, size=(nt,)).astype(np.float32) if (jitter_tail and jitter_eps > 0.0) else np.zeros((nt,), dtype=np.float32)

    dst[d_cw1:d_cw2] = np.vstack([cw1, cw1 + jit_c]).reshape(-1)
    dst_cw2 = np.zeros((c_out, hc2), dtype=np.float32)
    dst_cw2[:, :hc] = cw2
    dst[d_cw2:d_lw1] = dst_cw2.reshape(-1)

    dst[d_lw1:d_lw2] = np.vstack([lw1, lw1 + jit_l]).reshape(-1)
    dst_lw2 = np.zeros((lo, hl2), dtype=np.float32)
    dst_lw2[:, :hl] = lw2
    dst[d_lw2:d_tail] = dst_lw2.reshape(-1)
    dst[d_tail : d_tail + nt] = tail + jit_t
    return dst


def decode_morphogenesis(dna_raw: np.ndarray) -> Dict[str, float]:
    raw = np.asarray(dna_raw, dtype=np.float64).reshape(-1)
    pv0, pv1 = float(raw[-6]), float(raw[-5])
    d0, d1, d2, d3 = float(raw[-4]), float(raw[-3]), float(raw[-2]), float(raw[-1])
    sens_th = max(-3.0, min(3.0, d0))
    deep_frac_theory = 0.5 * (1.0 + math.erf(sens_th / math.sqrt(2.0)))
    sens_sig = d1 if d1 > 16.0 else (math.exp(d1) if d1 < -16.0 else math.log1p(math.exp(d1)))
    cc_p = 0.20 / (1.0 + math.exp(max(-16.0, min(16.0, d2))))
    cc_sig = 0.5 / (1.0 + math.exp(-max(-16.0, min(16.0, d3))))
    pv_k_star = 16.0 * math.exp(max(-4.0, min(4.0, pv0)))
    pv_eta = 0.12 / (1.0 + math.exp(-max(-16.0, min(16.0, pv1))))
    return {
        "pv_p0": pv0,
        "pv_p1": pv1,
        "pv_k_star": pv_k_star,
        "pv_eta": pv_eta,
        "dev_p0_sens_th": d0,
        "dev_p1_sens_scale": d1,
        "dev_p2_cc_sparsity": d2,
        "dev_p3_cc_scale": d3,
        "deep_interior_frac_phi": deep_frac_theory,
        "sens_sigma": sens_sig,
        "cc_density": cc_p,
        "cc_sigma": cc_sig,
    }


class SepCMAES:
    """Antithetic Separable CMA-ES shared across StreamLM outer-loop evolution."""

    def __init__(
        self,
        mean_init: np.ndarray,
        sigma_init: float = 0.075,
        popsize: int = 96,
        sigma_max: float = 0.25,
        sigma_min: float = 0.015,
    ) -> None:
        self.mean = mean_init.astype(np.float64).copy()
        self.N = int(self.mean.size)
        self.lam = int(popsize)
        self.mu = max(6, self.lam // 6)
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = w / np.sum(w)
        self.mueff = 1.0 / float(np.sum(self.weights ** 2))

        self.sigma = float(sigma_init)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.cc = 4.0 / (self.N + 4.0)
        self.cs = (self.mueff + 2.0) / (self.N + self.mueff + 3.0)
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mueff - 1.0) / (self.N + 1.0)) - 1.0) + self.cs
        self.ccov = min(
            1.0,
            (2.0 / (self.N + 1.41) ** 2) * (1.0 / self.mueff)
            + (1.0 - 1.0 / self.mueff) * min(1.0, (2.0 * self.mueff - 1.0) / ((self.N + 2.0) ** 2 + self.mueff)),
        )
        self.chiN = math.sqrt(self.N) * (1.0 - 1.0 / (4.0 * self.N) + 1.0 / (21.0 * self.N * self.N))

        self.ps = np.zeros(self.N, dtype=np.float64)
        self.pc = np.zeros(self.N, dtype=np.float64)
        self.diagD = np.ones(self.N, dtype=np.float64)
        self.diagC = np.ones(self.N, dtype=np.float64)

    def ask(self, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        half = self.lam // 2
        z_half = rng.standard_normal((half, self.N))
        z = np.vstack([z_half, -z_half])
        pop = self.mean[None, :] + self.sigma * (z * self.diagD[None, :])
        return pop.astype(np.float32), z

    def tell(self, pop: np.ndarray, z: np.ndarray, fitnesses: np.ndarray) -> None:
        order = np.argsort(-fitnesses)[: self.mu]
        pop_sel = pop[order].astype(np.float64)
        z_sel = z[order]

        old_mean = self.mean.copy()
        self.mean = np.sum(self.weights[:, None] * pop_sel, axis=0)
        z_mean = np.sum(self.weights[:, None] * z_sel, axis=0)

        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * z_mean
        norm_ps = float(np.linalg.norm(self.ps))
        hsig = 1.0 if (norm_ps / math.sqrt(1.0 - (1.0 - self.cs) ** 2)) < (1.4 + 2.0 / (self.N + 1.0)) * self.chiN else 0.0

        y_w = (self.mean - old_mean) / max(1e-12, self.sigma)
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * y_w

        z_sq = np.sum(self.weights[:, None] * ((z_sel * self.diagD[None, :]) ** 2), axis=0)
        self.diagC = (
            (1.0 - self.ccov) * self.diagC
            + (self.ccov / self.mueff) * (self.pc ** 2)
            + self.ccov * (1.0 - 1.0 / self.mueff) * z_sq
        )
        self.diagC = np.clip(self.diagC, 1e-4, 250.0)
        self.diagD = np.sqrt(self.diagC)

        self.sigma *= math.exp(min(0.25, max(-0.25, (self.cs / self.damps) * (norm_ps / self.chiN - 1.0))))
        self.sigma = float(np.clip(self.sigma, self.sigma_min, self.sigma_max))


def summarize_rollout_res(res: np.ndarray) -> Dict[str, Any]:
    def safe_div(a: int, b: int) -> float:
        return float(a) / float(b) if b > 0 else 0.0

    names = set(res.dtype.names or ())
    out: Dict[str, Any] = {
        "fitness_mean": float(res["fitness"].mean()),
        "fitness_std": float(res["fitness"].std(ddof=1)) if res.size > 1 else 0.0,
        "cum_net_energy": float(res["cum_net_energy"].mean()),
        "repro_mean": float(res["repro_count"].mean()),
        "ticks_alive": float(res["ticks_alive"].mean()),
        "awake_final": float(res["awake_final"].mean()),
        "mitosis_total": float(res["mitosis_total"].mean()),
        "apoptosis_total": float(res["apoptosis_total"].mean()),
        "tile_skip_fwd_ratio": float(res["tile_skip_fwd_ratio"].mean()),
        "tile_skip_plast_ratio": float(res["tile_skip_plast_ratio"].mean()),
        "mean_active_hid": float(res["mean_active_hid"].mean()),
        "g_inh_final": float(res["g_inh_final"].mean()),
        "w127_frac": float(res["w127_frac"].mean()),
        "s2_127_frac": float(res["s2_127_frac"].mean()),
        "deep_interior_frac": float(res["deep_interior_frac"].mean()),
        "mean_flow_latency": float(res["mean_flow_latency"].mean()),
        "mean_2hop_latency": float(res["mean_2hop_latency"].mean()),
        "mean_3hop_latency": float(res["mean_3hop_latency"].mean()),
        "mean_2hop_late_latency": float(res["mean_2hop_late_latency"].mean()),
        "mean_3hop_late_latency": float(res["mean_3hop_late_latency"].mean()),
        "max_energy_err": float(res["max_energy_balance_err"].max()),
        "prose_silence": safe_div(int(res["prose_silent_ticks"].sum()), int(res["prose_ticks"].sum())),
        "known_1hop_acc": safe_div(int(res["known_1hop_ok"].sum()), int(res["known_1hop_tot"].sum())),
        "known_1hop_tot": int(res["known_1hop_tot"].sum()),
        "unknown_silence": safe_div(int(res["unknown_silent"].sum()), int(res["unknown_tot"].sum())),
        "post_mut_acc": safe_div(int(res["post_mut_ok"].sum()), int(res["post_mut_tot"].sum())),
        "post_mut_stale_rate": safe_div(int(res["post_mut_stale"].sum()), int(res["post_mut_tot"].sum())),
        "flow_2hop_acc": safe_div(int(res["flow_2hop_ok"].sum()), int(res["flow_2hop_tot"].sum())),
        "flow_2hop_tot": int(res["flow_2hop_tot"].sum()),
        "flow_3hop_acc": safe_div(int(res["flow_3hop_ok"].sum()), int(res["flow_3hop_tot"].sum())),
        "flow_3hop_tot": int(res["flow_3hop_tot"].sum()),
        "flow_2hop_late_acc": safe_div(int(res["flow_2hop_late_ok"].sum()), int(res["flow_2hop_late_tot"].sum())),
        "flow_2hop_late_tot": int(res["flow_2hop_late_tot"].sum()),
        "flow_3hop_late_acc": safe_div(int(res["flow_3hop_late_ok"].sum()), int(res["flow_3hop_late_tot"].sum())),
        "flow_3hop_late_tot": int(res["flow_3hop_late_tot"].sum()),
        "seq_l1_acc": safe_div(int(res["seq_l1_ok"].sum()), int(res["seq_l1_tot"].sum())),
        "seq_l2_acc": safe_div(int(res["seq_l2_ok"].sum()), int(res["seq_l2_tot"].sum())),
        "seq_l3_acc": safe_div(int(res["seq_l3_ok"].sum()), int(res["seq_l3_tot"].sum())),
        "trust_acc": safe_div(int(res["trust_ok"].sum()), int(res["trust_tot"].sum())),
        "trust_liar_trap_rate": safe_div(int(res["trust_liar_trap"].sum()), int(res["trust_tot"].sum())),
    }
    if "comp_ok" in names and "comp_tot" in names:
        out["comp_zeroshot_acc"] = safe_div(int(res["comp_ok"].sum()), int(res["comp_tot"].sum()))
        out["comp_tot"] = int(res["comp_tot"].sum())
    return out
