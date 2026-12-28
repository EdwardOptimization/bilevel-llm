"""
StreamLM v23 — De-Crutched 4-Stage Phylogenetic Sep-CMA-ES Evolution (`experiments/evolve_streamlm_v23.py`).
  * Pure-2-Cell (`C_theta: 8->H_c->8`, `L_phi: 12->H_l->3`) + 2 evolved PV+ + 4 evolved Morphogenesis floats
    = 502 floats = 2,008 B at H=16 (3,992 B at H=32).
  * 100% Naturally-Evolved Surface/Deep Cortical Hierarchy (`dev_p[0..3]`, 0 hardcoded percentages).
  * 128-Thread 2D Coalesced CUDA Kernel (`sm_120`) + Attwell-Laughlin `c_plast_atp`.
  * Default `--n-max 256 --n-init-hid 160` (`~80 + 80` surface/deep cortex at cold start).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.symbolic_ecology_v23 import (  # noqa: E402
    SymbolicEcologyGeneratorV23,
    compile_streamlm_v23_libs,
    decode_morphogenesis_v23,
    dna_float_count_v23,
    eval_pop_on_batch_v23,
)


def init_decrutched_dna_v23(
    hc: int,
    hl: int,
    rng: np.random.Generator,
    weight_std: float = 0.22,
    u_dim: int = 4,
) -> np.ndarray:
    """Strict Bitter-Lesson 100% pure i.i.d. zero-mean Gaussian cold-start genome with exact fan-in muP."""
    c_in = 7 + int(u_dim)
    c_out = 6 + 2 * int(u_dim)
    cw1_std = weight_std * math.sqrt(8.0 / float(c_in))
    cw1 = rng.normal(0.0, cw1_std, size=(hc, c_in)).astype(np.float32)
    cw2 = rng.normal(0.0, weight_std * 0.65, size=(c_out, hc)).astype(np.float32)
    lw1 = rng.normal(0.0, weight_std * 0.85, size=(hl, 12)).astype(np.float32)
    lw2 = rng.normal(0.0, weight_std * 0.65, size=(3, hl)).astype(np.float32)
    pvp = rng.normal(0.0, weight_std, size=(2,)).astype(np.float32)
    devp = rng.normal(0.0, weight_std, size=(4,)).astype(np.float32)
    return np.concatenate([cw1.reshape(-1), cw2.reshape(-1), lw1.reshape(-1), lw2.reshape(-1), pvp, devp])


def duplicate_dna_jitter_v23(
    src: np.ndarray,
    hc: int,
    hl: int,
    jitter_eps: float,
    rng: np.random.Generator,
    u_dim: int = 4,
) -> np.ndarray:
    c_in = 7 + int(u_dim)
    c_out = 6 + 2 * int(u_dim)
    hc2, hl2 = hc * 2, hl * 2
    dst = np.zeros(dna_float_count_v23(hc2, hl2, u_dim=u_dim), dtype=np.float32)
    s_cw1 = 0
    s_cw2 = s_cw1 + hc * c_in
    s_lw1 = s_cw2 + c_out * hc
    s_lw2 = s_lw1 + hl * 12
    s_tail = s_lw2 + 3 * hl

    d_cw1 = 0
    d_cw2 = d_cw1 + hc2 * c_in
    d_lw1 = d_cw2 + c_out * hc2
    d_lw2 = d_lw1 + hl2 * 12
    d_tail = d_lw2 + 3 * hl2

    cw1 = src[s_cw1:s_cw2].reshape(hc, c_in)
    cw2 = src[s_cw2:s_lw1].reshape(c_out, hc)
    lw1 = src[s_lw1:s_lw2].reshape(hl, 12)
    lw2 = src[s_lw2:s_tail].reshape(3, hl)
    tail = src[s_tail:s_tail + 6]

    jit_c = rng.normal(0.0, jitter_eps, size=cw1.shape).astype(np.float32) if jitter_eps > 0.0 else np.zeros_like(cw1)
    jit_l = rng.normal(0.0, jitter_eps, size=lw1.shape).astype(np.float32) if jitter_eps > 0.0 else np.zeros_like(lw1)
    jit_t = rng.normal(0.0, jitter_eps, size=(6,)).astype(np.float32) if jitter_eps > 0.0 else np.zeros((6,), dtype=np.float32)

    dst[d_cw1:d_cw2] = np.vstack([cw1, cw1 + jit_c]).reshape(-1)
    dst_cw2 = np.zeros((c_out, hc2), dtype=np.float32)
    dst_cw2[:, :hc] = cw2
    dst[d_cw2:d_lw1] = dst_cw2.reshape(-1)

    dst[d_lw1:d_lw2] = np.vstack([lw1, lw1 + jit_l]).reshape(-1)
    dst_lw2 = np.zeros((3, hl2), dtype=np.float32)
    dst_lw2[:, :hl] = lw2
    dst[d_lw2:d_tail] = dst_lw2.reshape(-1)
    dst[d_tail:d_tail + 6] = tail + jit_t
    return dst


class SepCMAES:
    def __init__(self, mean_init: np.ndarray, sigma_init: float = 0.075, popsize: int = 96, sigma_max: float = 0.25):
        self.mean = mean_init.astype(np.float64).copy()
        self.N = int(self.mean.size)
        self.lam = int(popsize)
        self.mu = max(6, self.lam // 6)
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = w / np.sum(w)
        self.mueff = 1.0 / float(np.sum(self.weights ** 2))

        self.sigma = float(sigma_init)
        self.sigma_max = float(sigma_max)
        self.cc = 4.0 / (self.N + 4.0)
        self.cs = (self.mueff + 2.0) / (self.N + self.mueff + 3.0)
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mueff - 1.0) / (self.N + 1.0)) - 1.0) + self.cs
        self.ccov = min(1.0, (2.0 / (self.N + 1.41) ** 2) * (1.0 / self.mueff)
                        + (1.0 - 1.0 / self.mueff) * min(1.0, (2.0 * self.mueff - 1.0) / ((self.N + 2.0) ** 2 + self.mueff)))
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
        self.diagC = ((1.0 - self.ccov) * self.diagC
                      + (self.ccov / self.mueff) * (self.pc ** 2)
                      + self.ccov * (1.0 - 1.0 / self.mueff) * z_sq)
        self.diagC = np.clip(self.diagC, 1e-4, 250.0)
        self.diagD = np.sqrt(self.diagC)

        self.sigma *= math.exp(min(0.25, max(-0.25, (self.cs / self.damps) * (norm_ps / self.chiN - 1.0))))
        self.sigma = float(np.clip(self.sigma, 0.015, self.sigma_max))


def verify_cuda_parity_v23(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV23,
    u_dim: int = 4,
) -> Dict[str, Any]:
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]
    libgpu = libs["gpu"]

    fixtures = [
        ("F1_L1_H16_N256_armC",  1, "C", 16,  256, 160, False, 81601),
        ("F2_L2_H16_N256_armB",  2, "B", 16,  256, 160, True,  81602),
        ("F3_L3_H32_N256_armC",  3, "C", 32,  256, 160, True,  81603),
        ("F4_L4_H16_N192_armA",  4, "A", 16,  192, 128, True,  81604),
        ("F5_L4_H32_N256_armC",  4, "C", 32,  256, 160, True,  81605),
        ("F6_L3_H64_N256_armC",  3, "C", 64,  256, 160, True,  81606),
        ("F7_L1_H16_N1024_armC", 1, "C", 16, 1024, 960, False, 81607),
    ]
    report: List[Dict[str, Any]] = []
    for name, stg, arm, h, nm, nh, bmix, fseed in fixtures:
        rng = np.random.default_rng(fseed)
        scale = 0.20 / math.sqrt(h / 16.0)
        b_fix = 4 if nm > 256 else 8
        t_fix = 600 if nm > 256 else 900
        k_fix = 32 if nm > 256 else 16
        thr_fix = 8 if nm > 256 else 4
        n_pop_fix = 2 if nm > 256 else 4
        batch = gen.generate_batch("validation", B=b_fix, T=t_fix, stage=stg, arm=arm, seed=fseed, K=k_fix, backward_mix=bmix)
        cands = []
        for _ in range(48):
            cand = init_decrutched_dna_v23(h, h, rng, weight_std=scale, u_dim=u_dim)
            r_probe = eval_pop_on_batch_v23(libgpu if nm > 256 else lib32, cand, h, h, nm, nh, stg, fseed + 99, batch,
                                            use_gpu=(nm > 256), num_threads=thr_fix)
            wl = float(r_probe["weight_l1_delta"].mean())
            if 10.0 <= wl <= (120000.0 if nm > 256 else 25000.0):
                cands.append(cand)
                if len(cands) == n_pop_fix:
                    break
        while len(cands) < n_pop_fix:
            cands.append(init_decrutched_dna_v23(h, h, rng, weight_std=scale, u_dim=u_dim))
        pop = np.stack(cands, axis=0)

        batch_short = gen.generate_batch("validation", B=b_fix, T=100, stage=stg, arm=arm, seed=fseed, K=k_fix, backward_mix=bmix)
        rg_s = eval_pop_on_batch_v23(libgpu, pop, h, h, nm, nh, stg, fseed + 99, batch_short, use_gpu=True)
        rc_s = eval_pop_on_batch_v23(lib32,  pop, h, h, nm, nh, stg, fseed + 99, batch_short, use_gpu=False, num_threads=thr_fix)
        df_s = float(np.max(np.abs(rg_s["fitness"] - rc_s["fitness"])))
        dw_s = float(np.max(np.abs(rg_s["weight_l1_delta"] - rc_s["weight_l1_delta"])) / max(1.0, float(np.max(rc_s["weight_l1_delta"]))))
        dd_s = float(np.max(np.abs(rg_s["deep_interior_frac"] - rc_s["deep_interior_frac"])))

        r_gpu = eval_pop_on_batch_v23(libgpu, pop, h, h, nm, nh, stg, fseed + 99, batch, use_gpu=True)
        r_c32 = eval_pop_on_batch_v23(lib32,  pop, h, h, nm, nh, stg, fseed + 99, batch, use_gpu=False, num_threads=thr_fix)
        r_c64 = eval_pop_on_batch_v23(lib64,  pop, h, h, nm, nh, stg, fseed + 99, batch, use_gpu=False, num_threads=thr_fix)

        max_wl1 = float(np.max(r_c32["weight_l1_delta"]))
        df_32_mean = float(np.mean(np.abs(r_gpu["fitness"] - r_c32["fitness"])))
        dw_32_mean = float(np.mean(np.abs(r_gpu["weight_l1_delta"] - r_c32["weight_l1_delta"])) / max(1.0, float(np.mean(r_c32["weight_l1_delta"]))))
        df_32 = float(np.max(np.abs(r_gpu["fitness"] - r_c32["fitness"])))
        dw_32 = float(np.max(np.abs(r_gpu["weight_l1_delta"] - r_c32["weight_l1_delta"])) / max(1.0, max_wl1))
        df_64 = float(np.max(np.abs(r_gpu["fitness"] - r_c64["fitness"])))
        dw_64 = float(np.max(np.abs(r_gpu["weight_l1_delta"] - r_c64["weight_l1_delta"])) / max(1.0, float(np.max(r_c64["weight_l1_delta"]))))
        dp_32 = float(np.max(np.abs(r_gpu["tile_skip_plast_ratio"] - r_c32["tile_skip_plast_ratio"])))

        row = {
            "fixture": name,
            "max_weight_l1": max_wl1,
            "T100_gpu_vs_cpu32_max_dfit": df_s,
            "T100_gpu_vs_cpu32_rel_dw": dw_s,
            "T100_max_ddeep": dd_s,
            "gpu_vs_cpu32_mean_dfit": df_32_mean,
            "gpu_vs_cpu32_mean_rel_dw": dw_32_mean,
            "gpu_vs_cpu32_max_dfit": df_32,
            "gpu_vs_cpu32_rel_dw": dw_32,
            "gpu_vs_cpu32_max_dskipP": dp_32,
            "gpu_vs_cpu64_max_dfit": df_64,
            "gpu_vs_cpu64_rel_dw": dw_64,
        }
        print(f"  [Parity {name}] max_wL1={max_wl1:.1f} | T100=(df={df_s:.2e}, dw={dw_s:.2e}, dDeep={dd_s:.1e}) | "
              f"T900_g32_mean=(df={df_32_mean:.2e}, dw={dw_32_mean:.2e}) | T900_g64_max=(df={df_64:.2e}, dw={dw_64:.2e})")
        if max_wl1 < 5.0:
            raise RuntimeError(f"Parity fixture {name} did not exercise plasticity: max_wL1={max_wl1}")
        if df_s > 1e-2 or dw_s > 1e-2 or dd_s > 1e-5:
            raise RuntimeError(f"Exact T=100 CUDA FP32 vs CPU FP32 parity mismatch on {name}: {row}")
        if df_32_mean > 2.0 or dw_32_mean > 3.5e-2 or dp_32 > 2.0e-2:
            raise RuntimeError(f"CUDA FP32 vs CPU FP32 parity mismatch on {name}: {row}")
        if df_64 > 90.0 or dw_64 > 0.35:
            raise RuntimeError(f"CUDA FP32 vs CPU FP64 drift on {name}: {row}")
        report.append(row)
    return {"passed": True, "fixtures": report}


def bench_gpu_speed_v23(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV23,
    n_max: int = 256,
    n_init_hid: int = 160,
    popsize: int = 96,
    T: int = 2200,
    u_dim: int = 4,
) -> Dict[str, float]:
    """Measure exact per-generation dual-scale GPU wall time:
    screen (pop=96x8 @ N=256) + conf256 (top12x12 @ N=256) + conf1024 (top12x8 @ N=1,024)."""
    rng = np.random.default_rng(160999)
    pop = np.stack([init_decrutched_dna_v23(16, 16, rng, weight_std=0.22, u_dim=u_dim) for _ in range(popsize)], axis=0)
    tr_b = gen.generate_batch("train", B=8, T=T, stage=1, arm="C", seed=161001, K=16, backward_mix=False)
    cf256_b = gen.generate_batch("train", B=12, T=T, stage=1, arm="C", seed=161002, K=16, backward_mix=False)
    cf1k_b = gen.generate_batch("train", B=8, T=T, stage=1, arm="C", seed=161003, K=32, backward_mix=False)

    # Warmup both dual GPU arenas (256 + 1024)
    eval_pop_on_batch_v23(libs["gpu"], pop, 16, 16, n_max, n_init_hid, 1, 161010, tr_b, use_gpu=True)
    eval_pop_on_batch_v23(libs["gpu"], pop[:12], 16, 16, n_max, n_init_hid, 1, 161011, cf256_b, use_gpu=True)
    eval_pop_on_batch_v23(libs["gpu"], pop[:12], 16, 16, 1024, 960, 1, 161012, cf1k_b, use_gpu=True)

    n_rep = 3
    t_scr, t_c256, t_c1k = 0.0, 0.0, 0.0
    for k in range(n_rep):
        t0 = time.perf_counter()
        eval_pop_on_batch_v23(libs["gpu"], pop, 16, 16, n_max, n_init_hid, 1, 161020 + k, tr_b, use_gpu=True)
        t1 = time.perf_counter()
        eval_pop_on_batch_v23(libs["gpu"], pop[:12], 16, 16, n_max, n_init_hid, 1, 161030 + k, cf256_b, use_gpu=True)
        t2 = time.perf_counter()
        eval_pop_on_batch_v23(libs["gpu"], pop[:12], 16, 16, 1024, 960, 1, 161040 + k, cf1k_b, use_gpu=True)
        t3 = time.perf_counter()
        t_scr += (t1 - t0)
        t_c256 += (t2 - t1)
        t_c1k += (t3 - t2)
    ms_scr = 1000.0 * t_scr / n_rep
    ms_c256 = 1000.0 * t_c256 / n_rep
    ms_c1k = 1000.0 * t_c1k / n_rep
    ms_gen = ms_scr + ms_c256 + ms_c1k
    rep = {
        "n_max": n_max,
        "n_init_hid": n_init_hid,
        "n_max_1k": 1024,
        "n_init_hid_1k": 960,
        "popsize": popsize,
        "T": T,
        "screen_ms": round(ms_scr, 1),
        "conf256_ms": round(ms_c256, 1),
        "conf1024_ms": round(ms_c1k, 1),
        "total_ms_per_gen": round(ms_gen, 1),
        "speedup_vs_v15_9400ms": round(9400.0 / max(1.0, ms_gen), 2),
    }
    print(f"  [GPU Dual-Scale Speed v23 pop={popsize} T={T}] screen(96x8@256)={ms_scr:.1f}ms + "
          f"conf256(12x12)={ms_c256:.1f}ms + conf1k(12x8@1024)={ms_c1k:.1f}ms "
          f"= {ms_gen:.1f} ms/gen ({rep['speedup_vs_v15_9400ms']:.2f}x vs v15's 9,400 ms/gen)", flush=True)
    return rep


def summarize_res_v23(res: np.ndarray) -> Dict[str, float]:
    def safe_div(a: int, b: int) -> float:
        return float(a) / float(b) if b > 0 else 0.0

    return {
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
        "comp_zeroshot_acc": safe_div(int(res["comp_ok"].sum()), int(res["comp_tot"].sum())),
        "comp_tot": int(res["comp_tot"].sum()),
    }


def evolve_stage_v23(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV23,
    stage: int,
    arm: str,
    seed: int,
    init_dna: np.ndarray,
    hc: int,
    hl: int,
    gens: int,
    popsize: int,
    T: int,
    n_max: int,
    n_init_hid: int,
    use_gpu: bool,
    sigma_s1: float = 0.025,
    sigma_later: float = 0.035,
    from_meta_founder: bool = False,
    u_dim: int = 4,
) -> Tuple[np.ndarray, int, int, Dict[str, Any]]:
    lib_ev = libs["gpu"] if use_gpu else libs["cpu32"]
    lib64 = libs["cpu64"]
    rng = np.random.default_rng(seed * 1009 + stage * 97 + ord(arm[0]))

    bmix = (stage >= 2)
    n_max_1k = 1024
    n_init_hid_1k = 960
    k_1k = 32 if stage == 1 else 24

    val_hold_256 = gen.generate_batch("validation", B=24, T=T, stage=stage, arm=arm,
                                      seed=seed * 31 + stage * 701, K=16, backward_mix=False)
    val_hold_1k = gen.generate_batch("validation", B=8, T=T, stage=stage, arm=arm,
                                     seed=seed * 31 + stage * 701 + 1024, K=k_1k, backward_mix=False)

    def eval_multiscale_hof(dna_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r256 = eval_pop_on_batch_v23(lib_ev, dna_arr, hc, hl, n_max, n_init_hid, stage,
                                     seed * 71 + stage * 19, val_hold_256, use_gpu=use_gpu, ramp=1.0)
        r1k = eval_pop_on_batch_v23(lib_ev, dna_arr, hc, hl, n_max_1k, n_init_hid_1k, stage,
                                    seed * 71 + stage * 19 + 1024, val_hold_1k, use_gpu=use_gpu, ramp=1.0)
        f256 = r256["fitness"].mean(axis=1)
        f1k = r1k["fitness"].mean(axis=1)
        g1k = r1k["g_inh_final"].mean(axis=1)
        return 0.50 * f256 + 0.50 * f1k, f256, f1k, g1k, r256["total_food_gain"].mean(axis=1)

    hof_j0, hof_256_0, hof_1k_0, hof_g1k_0, food0_arr = eval_multiscale_hof(init_dna)
    hof_fit = float(hof_j0[0])
    hof_val256 = float(hof_256_0[0])
    hof_val1k = float(hof_1k_0[0])
    hof_ginh1k = float(hof_g1k_0[0])
    food0 = float(food0_arr[0])

    if stage == 1 and (not from_meta_founder or (hof_fit < -90.0 and food0 < 1.0)):
        soup_b = gen.generate_batch("train", B=8, T=T, stage=1, arm=arm, seed=seed * 7717 + ord(arm[0]), K=16)
        cands_top: List[Tuple[float, np.ndarray]] = []
        for _ in range(8):
            soup = np.stack([init_decrutched_dna_v23(hc, hl, rng, weight_std=0.28, u_dim=u_dim) for _ in range(512)], axis=0)
            soup_r = eval_pop_on_batch_v23(lib_ev, soup, hc, hl, n_max, n_init_hid, 1, seed * 7723, soup_b, use_gpu=use_gpu, ramp=0.0)
            soup_f = soup_r["fitness"].mean(axis=1)
            soup_fd = soup_r["total_food_gain"].mean(axis=1)
            soup_wl = soup_r["weight_l1_delta"].mean(axis=1)
            soup_prs = soup_r["prose_silent_ticks"].sum(axis=1) / np.maximum(1.0, soup_r["prose_ticks"].sum(axis=1))
            alive_mask = (soup_fd >= 15.0) & (soup_wl >= 5.0) & (soup_prs >= 0.75)
            score_s = np.where(alive_mask, soup_f, soup_f - 500.0)
            for idx_s in np.argsort(-score_s)[:8]:
                cands_top.append((float(score_s[idx_s]), soup[idx_s].copy()))
        cands_top.sort(key=lambda x: -x[0])
        top16 = np.stack([x[1] for x in cands_top[:16]], axis=0)
        soup_b2 = gen.generate_batch("train", B=16, T=T, stage=1, arm=arm, seed=seed * 7753 + ord(arm[0]), K=16)
        soup_r2 = eval_pop_on_batch_v23(lib_ev, top16, hc, hl, n_max, n_init_hid, 1, seed * 7757, soup_b2, use_gpu=use_gpu, ramp=0.0)
        prs2 = soup_r2["prose_silent_ticks"].sum(axis=1) / np.maximum(1.0, soup_r2["prose_ticks"].sum(axis=1))
        f2 = np.where((soup_r2["total_food_gain"].mean(axis=1) >= 15.0) & (prs2 >= 0.75),
                      soup_r2["fitness"].mean(axis=1),
                      soup_r2["fitness"].mean(axis=1) - 500.0)
        best_s = int(np.argmax(f2))
        init_dna = top16[best_s].copy()
        hof_j0, hof_256_0, hof_1k_0, hof_g1k_0, food0_arr = eval_multiscale_hof(init_dna)
        hof_fit = float(hof_j0[0])
        hof_val256 = float(hof_256_0[0])
        hof_val1k = float(hof_1k_0[0])
        hof_ginh1k = float(hof_g1k_0[0])
        print(f"    [Primordial Soup v23 Arm-{arm} seed={seed} H={hc}] best_founder_train16={float(f2[best_s]):+.1f} | "
              f"food0={float(food0_arr[0]):.1f} | val_HoF={hof_fit:+.1f} (256={hof_val256:+.1f}, 1k={hof_val1k:+.1f})", flush=True)

    es = SepCMAES(init_dna, sigma_init=sigma_s1 if stage == 1 else sigma_later, popsize=popsize)
    hof_dna = init_dna.copy()

    plateau_cnt = 0
    t0 = time.time()

    for g in range(gens):
        g_seed = seed * 100003 + stage * 10007 + g * 9173
        pop, z = es.ask(rng)
        ramp_g = min(1.0, 0.25 + 0.75 * (g / max(1.0, 0.65 * gens))) if stage in (3, 4) else 1.0
        tr_batch = gen.generate_batch("train", B=8, T=T, stage=stage, arm=arm,
                                      seed=g_seed, K=16, backward_mix=bmix)
        res_tr = eval_pop_on_batch_v23(lib_ev, pop, hc, hl, n_max, n_init_hid, stage,
                                       g_seed + 17, tr_batch, use_gpu=use_gpu, ramp=ramp_g)
        fit_screen = res_tr["fitness"].mean(axis=1)

        top_k = np.argsort(-fit_screen)[:12]
        conf_batch_256 = gen.generate_batch("train", B=12, T=T, stage=stage, arm=arm,
                                            seed=g_seed + 5003, K=16, backward_mix=bmix)
        res_conf_256 = eval_pop_on_batch_v23(lib_ev, pop[top_k], hc, hl, n_max, n_init_hid, stage,
                                             g_seed + 5021, conf_batch_256, use_gpu=use_gpu, ramp=ramp_g)
        fit_conf_256 = res_conf_256["fitness"].mean(axis=1)

        conf_batch_1k = gen.generate_batch("train", B=8, T=T, stage=stage, arm=arm,
                                           seed=g_seed + 6007, K=k_1k, backward_mix=bmix)
        res_conf_1k = eval_pop_on_batch_v23(lib_ev, pop[top_k], hc, hl, n_max_1k, n_init_hid_1k, stage,
                                            g_seed + 6029, conf_batch_1k, use_gpu=use_gpu, ramp=ramp_g)
        fit_conf_1k = res_conf_1k["fitness"].mean(axis=1)

        fit_conf_joint = 0.50 * fit_conf_256 + 0.50 * fit_conf_1k
        fit_rank = fit_screen.copy()
        best_top_idx = top_k[int(np.argmax(fit_conf_joint))]
        for rank_i, cand_idx in enumerate(top_k):
            fit_rank[cand_idx] = 0.20 * fit_screen[cand_idx] + 0.80 * fit_conf_joint[rank_i]
        es.tell(pop, z, fit_rank)

        if (g % 5 == 0) or (g == gens - 1) or (float(fit_conf_joint.max()) > hof_fit + 10.0):
            cand_check = np.vstack([pop[best_top_idx][None, :], es.mean.astype(np.float32)[None, :]])
            f_vals, f_256s, f_1ks, g_1ks, _ = eval_multiscale_hof(cand_check)
            j_best = int(np.argmax(f_vals))
            if float(f_vals[j_best]) > hof_fit + 0.5:
                hof_fit = float(f_vals[j_best])
                hof_val256 = float(f_256s[j_best])
                hof_val1k = float(f_1ks[j_best])
                hof_ginh1k = float(g_1ks[j_best])
                hof_dna = cand_check[j_best].copy()
                plateau_cnt = 0
            else:
                plateau_cnt += 1

        if (g % 15 == 0) or (g == gens - 1):
            m_now = decode_morphogenesis_v23(hof_dna)
            print(f"    [v23 S{stage} Arm-{arm} seed={seed} H={hc}] gen={g:3d}/{gens} | screen={fit_screen.max():+7.1f} | "
                  f"c256={fit_conf_256.max():+7.1f} | c1k={fit_conf_1k.max():+7.1f} | "
                  f"val_HoF={hof_fit:+7.1f} (256={hof_val256:+6.1f}, 1k={hof_val1k:+6.1f}, g1k={hof_ginh1k:.2f}) | "
                  f"deep={m_now['deep_interior_frac_phi']:.1%} | ccP={m_now['cc_density']:.1%} | sig={es.sigma:.3f} | {time.time()-t0:.1f}s",
                  flush=True)

    dup_info: Dict[str, Any] = {"attempted": False, "accepted": False}
    if hc < 48 and plateau_cnt >= 2:
        dup_info["attempted"] = True
        hc2, hl2 = hc * 2, hl * 2
        dup_init = duplicate_dna_jitter_v23(hof_dna, hc, hl, jitter_eps=0.015, rng=rng, u_dim=u_dim)
        es_dup = SepCMAES(dup_init, sigma_init=0.045, popsize=max(48, popsize // 2))
        for gd in range(20):
            ds = seed * 300007 + stage * 907 + gd * 9173
            p_d, z_d = es_dup.ask(rng)
            b_d = gen.generate_batch("train", B=8, T=T, stage=stage, arm=arm, seed=ds, K=16, backward_mix=bmix)
            r_d = eval_pop_on_batch_v23(lib_ev, p_d, hc2, hl2, n_max, n_init_hid, stage, ds + 13, b_d, use_gpu=use_gpu, ramp=1.0)
            es_dup.tell(p_d, z_d, r_d["fitness"].mean(axis=1))

        cand_dup = es_dup.mean.astype(np.float32)
        pair_batch = gen.generate_batch("validation", B=128, T=T, stage=stage, arm=arm,
                                        seed=seed * 901 + stage * 43, K=16, backward_mix=bmix)
        r_base128 = eval_pop_on_batch_v23(lib_ev, hof_dna, hc, hl, n_max, n_init_hid, stage,
                                          seed * 911 + stage, pair_batch, use_gpu=use_gpu, ramp=1.0)
        r_dup128 = eval_pop_on_batch_v23(lib_ev, cand_dup, hc2, hl2, n_max, n_init_hid, stage,
                                         seed * 911 + stage, pair_batch, use_gpu=use_gpu, ramp=1.0)
        pair_batch_1k = gen.generate_batch("validation", B=16, T=T, stage=stage, arm=arm,
                                           seed=seed * 901 + stage * 43 + 1024, K=k_1k, backward_mix=bmix)
        r_base1k = eval_pop_on_batch_v23(lib_ev, hof_dna, hc, hl, n_max_1k, n_init_hid_1k, stage,
                                         seed * 911 + stage + 1024, pair_batch_1k, use_gpu=use_gpu, ramp=1.0)
        r_dup1k = eval_pop_on_batch_v23(lib_ev, cand_dup, hc2, hl2, n_max_1k, n_init_hid_1k, stage,
                                        seed * 911 + stage + 1024, pair_batch_1k, use_gpu=use_gpu, ramp=1.0)
        diffs = r_dup128["fitness"][0] - r_base128["fitness"][0]
        m_diff = float(diffs.mean())
        se_diff = float(diffs.std(ddof=1)) / math.sqrt(128.0)
        lcb90 = m_diff - 1.645 * se_diff
        m_diff_1k = float((r_dup1k["fitness"][0] - r_base1k["fitness"][0]).mean())
        food_base = float(r_base128["total_food_gain"].mean())
        food_dup = float(r_dup128["total_food_gain"].mean())
        dup_info.update({"mean_diff_128": m_diff, "lcb90_128": lcb90, "mean_diff_1k": m_diff_1k,
                         "food_base_128": food_base, "food_dup_128": food_dup,
                         "from_bytes": dna_float_count_v23(hc, hl, u_dim=u_dim) * 4, "to_bytes": dna_float_count_v23(hc2, hl2, u_dim=u_dim) * 4})
        print(f"    [DupCheck v23 S{stage} Arm-{arm} seed={seed}] {hc}->{hc2}: paired_128 diff={m_diff:+.2f}, LCB90={lcb90:+.2f}, diff_1k={m_diff_1k:+.2f}, food={food_base:.1f}->{food_dup:.1f}",
              flush=True)
        if m_diff > 2.0 and lcb90 > 0.0 and m_diff_1k >= -2.0 and food_dup >= food_base:
            hof_dna = cand_dup
            hc, hl = hc2, hl2
            dup_info["accepted"] = True

    blind_batch = gen.generate_batch("test", B=64, T=T, stage=stage, arm=arm,
                                     seed=900000 + seed * 131 + stage * 17, K=16, backward_mix=False)
    res_blind = eval_pop_on_batch_v23(lib64, hof_dna, hc, hl, n_max, n_init_hid, stage,
                                      800000 + seed * 131 + stage, blind_batch, use_gpu=False, plasticity_on=True, num_threads=12, ramp=1.0)
    res_noplast = eval_pop_on_batch_v23(lib64, hof_dna, hc, hl, n_max, n_init_hid, stage,
                                        800000 + seed * 131 + stage, blind_batch, use_gpu=False, plasticity_on=False, num_threads=12, ramp=1.0)

    st_blind = summarize_res_v23(res_blind[0])
    st_np = summarize_res_v23(res_noplast[0])
    st_blind["no_plast_fitness"] = st_np["fitness_mean"]
    st_blind["delta_L_phi"] = st_blind["fitness_mean"] - st_np["fitness_mean"]
    st_blind["dna_bytes"] = int(dna_float_count_v23(hc, hl, u_dim=u_dim) * 4)
    st_blind["hc"] = hc
    st_blind["hl"] = hl
    st_blind["val_256_hof"] = hof_val256
    st_blind["val_1k_hof"] = hof_val1k
    st_blind["g_inh_1k_hof"] = hof_ginh1k
    st_blind["morphogenesis"] = decode_morphogenesis_v23(hof_dna)
    st_blind["duplication"] = dup_info
    st_blind["wall_sec"] = round(time.time() - t0, 2)
    print(f"  ==> [BLIND FP64 v23 S{stage} Arm-{arm} seed={seed} ({st_blind['dna_bytes']} B)] "
          f"Fit={st_blind['fitness_mean']:+.2f} | [NO_PLAST]={st_blind['no_plast_fitness']:+.2f} | "
          f"dL_phi={st_blind['delta_L_phi']:+.2f} | Repro={st_blind['repro_mean']:.2f} | "
          f"L1/2/3=({st_blind['seq_l1_acc']:.0%}/{st_blind['seq_l2_acc']:.0%}/{st_blind['seq_l3_acc']:.0%}) | "
          f"mut={st_blind['post_mut_acc']:.1%} | "
          f"2hF/L=({st_blind['flow_2hop_acc']:.1%}/{st_blind['flow_2hop_late_acc']:.1%}) | "
          f"3hF/L=({st_blind['flow_3hop_acc']:.1%}/{st_blind['flow_3hop_late_acc']:.1%}) | "
          f"trust={st_blind['trust_acc']:.1%} | deep={st_blind['deep_interior_frac']:.1%} | "
          f"actH={st_blind['mean_active_hid']:.1f} (gInh={st_blind['g_inh_final']:.2f}) | "
          f"w127={st_blind['w127_frac']:.2%} | prS={st_blind['prose_silence']:.1%}",
          flush=True)
    return hof_dna, hc, hl, st_blind


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=str, default="C", choices=["A", "B", "C"])
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--gens", type=int, default=75)
    ap.add_argument("--popsize", type=int, default=96)
    ap.add_argument("--hc", type=int, default=16)
    ap.add_argument("--hl", type=int, default=16)
    ap.add_argument("--u-dim", type=int, default=4)
    ap.add_argument("--sigma-s1", type=float, default=0.025)
    ap.add_argument("--sigma-later", type=float, default=0.035)
    ap.add_argument("--init-dna", type=str, default="")
    ap.add_argument("--seq-len", type=int, default=2200)
    ap.add_argument("--n-max", type=int, default=256)
    ap.add_argument("--n-init-hid", type=int, default=160)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--no-dendrite", action="store_true")
    ap.add_argument("--verify-parity-only", action="store_true")
    ap.add_argument("--bench-gpu-speed", action="store_true")
    ap.add_argument("--out-dir", type=str, default="results/streamlm_v23")
    args = ap.parse_args()

    use_gpu = not args.cpu_only
    u_dim = int(args.u_dim)
    libs = compile_streamlm_v23_libs(ROOT, build_gpu=use_gpu, no_dendrite=args.no_dendrite, u_dim=u_dim)
    gen = SymbolicEcologyGeneratorV23()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if use_gpu:
        parity = verify_cuda_parity_v23(libs, gen, u_dim=u_dim)
        if args.bench_gpu_speed or args.verify_parity_only:
            speed = bench_gpu_speed_v23(libs, gen, n_max=args.n_max, n_init_hid=args.n_init_hid,
                                        popsize=args.popsize, T=args.seq_len, u_dim=u_dim)
            parity["gpu_speed_benchmark"] = speed
        (out_dir / "parity_v23_5080.json").write_text(json.dumps(parity, indent=2))
        if args.verify_parity_only:
            print("[Parity] 7/7 StreamLM v23 RTX 5080 Coalesced CUDA (N=256 + N=1,024) <-> CPU parity & speed verified!")
            return

    rng0 = np.random.default_rng(args.seed * 7919 + ord(args.arm[0]))
    hc, hl = int(args.hc), int(args.hl)
    from_meta_founder = False
    if args.init_dna:
        p_init = Path(args.init_dna)
        if not p_init.is_absolute():
            p_init = ROOT / p_init
        raw_init = np.frombuffer(p_init.read_bytes(), dtype=np.float32).copy()
        exp_f = dna_float_count_v23(hc, hl, u_dim=u_dim)
        if raw_init.size != exp_f:
            raise ValueError(f"--init-dna float count {raw_init.size} != expected {exp_f} for H=({hc},{hl}), u_dim={u_dim}")
        curr_dna = raw_init
        from_meta_founder = True
        print(f"[Stage-B Darwinian Init] Loaded Stage-A Meta-BPTT founder: {p_init.name} ({raw_init.size*4} B, H={hc}, u_dim={u_dim})", flush=True)
    else:
        curr_dna = init_decrutched_dna_v23(hc, hl, rng0, u_dim=u_dim)

    tag_dend = "nodend" if args.no_dendrite else "dend"
    lineage_log: Dict[str, Any] = {
        "version": "v23",
        "arm": args.arm,
        "seed": args.seed,
        "u_dim": u_dim,
        "dendrite": not args.no_dendrite,
        "n_max": args.n_max,
        "n_init_hid": args.n_init_hid,
        "init_hc": hc,
        "init_hl": hl,
        "stages": {},
        "champions": {},
    }

    for stg in (1, 2, 3, 4):
        if stg == 4:
            stg_gens = max(120, int(args.gens * 1.5))
        elif stg in (1, 3):
            stg_gens = args.gens
        else:
            stg_gens = max(55, int(args.gens * 0.80))
        curr_dna, hc, hl, st_rep = evolve_stage_v23(
            libs=libs, gen=gen, stage=stg, arm=args.arm, seed=args.seed,
            init_dna=curr_dna, hc=hc, hl=hl, gens=stg_gens, popsize=args.popsize,
            T=args.seq_len, n_max=args.n_max, n_init_hid=args.n_init_hid, use_gpu=use_gpu,
            sigma_s1=args.sigma_s1, sigma_later=args.sigma_later,
            from_meta_founder=from_meta_founder, u_dim=u_dim,
        )
        bin_name = f"v23_{tag_dend}_arm{args.arm}_s{stg}_seed{args.seed}_H{hc}.bin"
        bin_path = out_dir / bin_name
        raw_bytes = curr_dna.astype(np.float32).tobytes()
        bin_path.write_bytes(raw_bytes)
        lineage_log["stages"][f"L{stg}"] = st_rep
        lineage_log["champions"][f"L{stg}"] = {
            "file": bin_name,
            "bytes": len(raw_bytes),
            "hc": hc,
            "hl": hl,
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        }

    out_json = out_dir / f"lineage_v23_{tag_dend}_arm{args.arm}_seed{args.seed}.json"
    out_json.write_text(json.dumps(lineage_log, indent=2))
    print(f"[Done] Saved {out_json.name}")


if __name__ == "__main__":
    main()
