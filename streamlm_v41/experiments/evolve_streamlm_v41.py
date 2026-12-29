"""
StreamLM v41 — Supercritical Multi-Scale Pure Darwinian Zero-BPTT:
  * 0 functional diff on core/streamlm_v41.hpp & core/symbolic_ecology_v41.hpp vs v39 (d905e0d):
    Pure-2-Cell (`C_theta: 11->H_c->14`, `L_phi: 12->H_l->3`) + 2 evolved PV+ + 4 evolved Morphogenesis
    = 646 floats = 2,584 B at H=16, u_dim=4 (`branches=77 [-2 vs v16]`, `floats=62 [-4 vs v16]`).
  * Removes sub-critical N_screen=256 and (N=1,024, K=36) mismatch in favor of supercritical
    N_evol = [512 (n_init_hid=400), 1,024 (n_init_hid=896)] on matched K=25 (Z_5) while keeping
    blind_extrapolation_rungs = [2048, 4096, 8192, 16384] 100% strictly unseen during evolution.
  * Exact Blackwell 84-SM Wave Alignment: popsize=84, B_screen=4 (336 blocks = 4.00 waves),
    dual 12x14@512 || 12x14@1024 (168+168 blocks = 2.00+2.00 waves), 32,768 multi-temp soup
    (0.24, 0.34, 0.46, 0.60) in 504-genome chunks (2,016 blocks = 24 waves), 340-gen 5-phase Sep-CMA-ES.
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.streamlm_harness import (  # noqa: E402
    AsyncBatchPrefetcher,
    GpuPowerSampler,
    SepCMAES,
    align_batch_size_to_sm_waves,
    decode_morphogenesis,
    dna_float_count,
    duplicate_dna_jitter,
    init_decrutched_dna,
    query_gpu_power_watts,
    query_gpu_sm_count,
    record_and_verify_perf_receipt,
)
from data.symbolic_ecology_v41 import (  # noqa: E402
    SymbolicEcologyGeneratorV41,
    compile_streamlm_v41_libs,
    eval_dual_pop_on_batch_gpu_v41,
    eval_pop_on_batch_v41,
)
from experiments.audit_streamlm_v41 import (  # noqa: E402
    eval_champion_blind_battery_v41,
    eval_champion_quick_s0_s1_v41,
)


def init_decrutched_dna_v41(
    hc: int,
    hl: int,
    rng: np.random.Generator,
    weight_std: float = 0.22,
    u_dim: int = 4,
) -> np.ndarray:
    return init_decrutched_dna(hc, hl, rng, weight_std=weight_std, u_dim=u_dim, c_base_in=6)


def duplicate_dna_jitter_v41(
    src: np.ndarray,
    hc: int,
    hl: int,
    jitter_eps: float,
    rng: np.random.Generator,
    u_dim: int = 4,
    jitter_tail: bool = False,
) -> np.ndarray:
    return duplicate_dna_jitter(src, hc, hl, jitter_eps=jitter_eps, rng=rng, u_dim=u_dim, c_base_in=6, jitter_tail=jitter_tail)


def verify_cuda_parity_v41(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV41,
    u_dim: int = 4,
) -> Dict[str, Any]:
    """10/10 sm_120 CUDA <-> CPU FP32/FP64 parity across ALL stages 0..5, H=16/32/64,
    N=192/256/512/1024, AND concurrent dual-stream (512, 1024) parity."""
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]
    libgpu = libs["gpu"]

    fixtures = [
        ("F1_S0_H16_N256_armC",  0, "C", 16,  256, 160, False, 83901),
        ("F2_S1_H16_N256_armC",  1, "C", 16,  256, 160, False, 83902),
        ("F3_S2_H16_N256_armB",  2, "B", 16,  256, 160, False, 83903),
        ("F4_S3_H32_N256_armC",  3, "C", 32,  256, 160, False, 83904),
        ("F5_S4_H16_N192_armA",  4, "A", 16,  192, 128, False, 83905),
        ("F6_S4_H32_N256_armC",  4, "C", 32,  256, 160, False, 83906),
        ("F7_S5_H16_N256_armC",  5, "C", 16,  256, 160, False, 83907),
        ("F8_S5_H16_N1024_armC", 5, "C", 16, 1024, 896, False, 83908),
        ("F9_S3_H64_N256_armC",  3, "C", 64,  256, 160, False, 83909),
    ]
    report: List[Dict[str, Any]] = []
    for name, stg, arm, h, nm, nh, bmix, fseed in fixtures:
        rng = np.random.default_rng(fseed)
        scale = 0.22 / math.sqrt(h / 16.0)
        b_fix = 4 if nm > 256 else 8
        t_fix = 600 if nm > 256 else 900
        k_fix = 24 if nm > 256 else 16
        thr_fix = 8 if nm > 256 else 4
        n_pop_fix = 2 if nm > 256 else 4
        batch = gen.generate_batch("validation", B=b_fix, T=t_fix, stage=stg, arm=arm, seed=fseed, K=k_fix, backward_mix=bmix)
        cands = []
        for _ in range(48):
            cand = init_decrutched_dna_v41(h, h, rng, weight_std=scale, u_dim=u_dim)
            r_probe = eval_pop_on_batch_v41(
                libgpu if nm > 256 else lib32, cand, h, h, nm, nh, stg, fseed + 99, batch,
                use_gpu=(nm > 256), num_threads=thr_fix,
            )
            wl = float(r_probe["weight_l1_delta"].mean())
            if 10.0 <= wl <= (120000.0 if nm > 256 else 25000.0):
                cands.append(cand)
                if len(cands) == n_pop_fix:
                    break
        while len(cands) < n_pop_fix:
            cands.append(init_decrutched_dna_v41(h, h, rng, weight_std=scale, u_dim=u_dim))
        pop = np.stack(cands, axis=0)

        batch_short = gen.generate_batch("validation", B=b_fix, T=100, stage=stg, arm=arm, seed=fseed, K=k_fix, backward_mix=bmix)
        rg_s = eval_pop_on_batch_v41(libgpu, pop, h, h, nm, nh, stg, fseed + 99, batch_short, use_gpu=True)
        rc_s = eval_pop_on_batch_v41(lib32,  pop, h, h, nm, nh, stg, fseed + 99, batch_short, use_gpu=False, num_threads=thr_fix)
        df_s = float(np.max(np.abs(rg_s["fitness"] - rc_s["fitness"])))
        dw_s = float(np.max(np.abs(rg_s["weight_l1_delta"] - rc_s["weight_l1_delta"])) / max(1.0, float(np.max(rc_s["weight_l1_delta"]))))
        dd_s = float(np.max(np.abs(rg_s["deep_interior_frac"] - rc_s["deep_interior_frac"])))
        dp_s = float(np.max(np.abs(rg_s["tile_skip_plast_ratio"] - rc_s["tile_skip_plast_ratio"])))

        r_gpu = eval_pop_on_batch_v41(libgpu, pop, h, h, nm, nh, stg, fseed + 99, batch, use_gpu=True)
        r_c32 = eval_pop_on_batch_v41(lib32,  pop, h, h, nm, nh, stg, fseed + 99, batch, use_gpu=False, num_threads=thr_fix)
        r_c64 = eval_pop_on_batch_v41(lib64,  pop, h, h, nm, nh, stg, fseed + 99, batch, use_gpu=False, num_threads=thr_fix)

        max_clamp = float(max(r_gpu["max_abs_listen_motor_clamp"].max(), r_c32["max_abs_listen_motor_clamp"].max()))
        max_wl1 = float(np.max(r_c32["weight_l1_delta"]))
        df_32_med = float(np.median(np.abs(r_gpu["fitness"] - r_c32["fitness"])))
        dw_32_per = np.abs(r_gpu["weight_l1_delta"] - r_c32["weight_l1_delta"]) / np.maximum(1.0, r_c32["weight_l1_delta"])
        dw_32_mean = float(np.mean(dw_32_per))
        dw_32_med = float(np.median(dw_32_per))
        df_64_med = float(np.median(np.abs(r_gpu["fitness"] - r_c64["fitness"])))
        dw_64_per = np.abs(r_gpu["weight_l1_delta"] - r_c64["weight_l1_delta"]) / np.maximum(1.0, r_c64["weight_l1_delta"])
        dw_64_mean = float(np.mean(dw_64_per))
        dw_64_med = float(np.median(dw_64_per))
        dp_32_med = float(np.median(np.abs(r_gpu["tile_skip_plast_ratio"] - r_c32["tile_skip_plast_ratio"])))

        row = {
            "fixture": name,
            "stage": stg,
            "max_weight_l1": max_wl1,
            "max_abs_listen_motor_clamp": max_clamp,
            "T100_gpu_vs_cpu32_max_dfit": df_s,
            "T100_gpu_vs_cpu32_rel_dw": dw_s,
            "T100_max_ddeep": dd_s,
            "T100_max_dskipP": dp_s,
            "gpu_vs_cpu32_med_dfit": df_32_med,
            "gpu_vs_cpu32_mean_rel_dw": dw_32_mean,
            "gpu_vs_cpu32_med_rel_dw": dw_32_med,
            "gpu_vs_cpu32_med_dskipP": dp_32_med,
            "gpu_vs_cpu64_med_dfit": df_64_med,
            "gpu_vs_cpu64_mean_rel_dw": dw_64_mean,
            "gpu_vs_cpu64_med_rel_dw": dw_64_med,
        }
        print(
            f"  [Parity {name}] max_wL1={max_wl1:.1f} | clamp={max_clamp:.1e} | T100=(df={df_s:.2e}, dw={dw_s:.2e}, dDeep={dd_s:.1e}, dSkp={dp_s:.2e}) | "
            f"g32=(med_df={df_32_med:.2e}, mean_dw={dw_32_mean:.2e}, med_dw={dw_32_med:.2e}, med_dSkp={dp_32_med:.2e}) | "
            f"g64=(med_df={df_64_med:.2e}, mean_dw={dw_64_mean:.2e}, med_dw={dw_64_med:.2e})",
            flush=True,
        )
        if max_clamp != 0.0:
            raise RuntimeError(f"Parity fixture {name} detected non-zero query motor clamp: {max_clamp}")
        if max_wl1 < 5.0:
            raise RuntimeError(f"Parity fixture {name} did not exercise plasticity: max_wL1={max_wl1}")
        if df_s > 1e-2 or dw_s > 1e-2 or dd_s > 1e-5 or dp_s > 2.0e-3:
            raise RuntimeError(f"Exact T=100 CUDA FP32 vs CPU FP32 parity mismatch on {name}: {row}")
        if df_32_med > 1e-2 or dw_32_mean > 3.5e-2 or dw_32_med > 1e-3 or dp_32_med > 2.0e-3:
            raise RuntimeError(f"CUDA FP32 vs CPU FP32 parity mismatch on {name}: {row}")
        if df_64_med > 1.0 or dw_64_med > 1e-3 or dw_64_mean > 0.10:
            raise RuntimeError(f"CUDA FP32 vs CPU FP64 drift on {name}: {row}")
        report.append(row)

    # F10: Supercritical N=512 single-stream + concurrent Dual-Stream (512, 1024) parity vs CPU32/CPU64!
    f10_name = "F10_S1_H16_N512_dual1k_armC"
    f10_seed = 84010
    rng10 = np.random.default_rng(f10_seed)
    b512 = gen.generate_batch("validation", B=4, T=600, stage=1, arm="C", seed=f10_seed, K=25, backward_mix=False)
    b1k  = gen.generate_batch("validation", B=4, T=600, stage=1, arm="C", seed=f10_seed + 1024, K=25, backward_mix=False)
    b512_s = gen.generate_batch("validation", B=4, T=100, stage=1, arm="C", seed=f10_seed, K=25, backward_mix=False)
    b1k_s  = gen.generate_batch("validation", B=4, T=100, stage=1, arm="C", seed=f10_seed + 1024, K=25, backward_mix=False)
    cands10 = []
    for _ in range(48):
        cand = init_decrutched_dna_v41(16, 16, rng10, weight_std=0.22, u_dim=u_dim)
        r_p = eval_pop_on_batch_v41(libgpu, cand, 16, 16, 512, 400, 1, f10_seed + 99, b512, use_gpu=True)
        wl = float(r_p["weight_l1_delta"].mean())
        if 10.0 <= wl <= 60000.0:
            cands10.append(cand)
            if len(cands10) == 2:
                break
    while len(cands10) < 2:
        cands10.append(init_decrutched_dna_v41(16, 16, rng10, weight_std=0.22, u_dim=u_dim))
    pop10 = np.stack(cands10, axis=0)

    rg512_s, rg1k_s = eval_dual_pop_on_batch_gpu_v41(
        libgpu, pop10, 16, 16, 1,
        512, 400, f10_seed + 99, b512_s,
        1024, 896, f10_seed + 199, b1k_s,
    )
    rc512_s = eval_pop_on_batch_v41(lib32, pop10, 16, 16, 512, 400, 1, f10_seed + 99, b512_s, use_gpu=False, num_threads=8)
    rc1k_s  = eval_pop_on_batch_v41(lib32, pop10, 16, 16, 1024, 896, 1, f10_seed + 199, b1k_s, use_gpu=False, num_threads=8)
    df_s10 = float(max(np.max(np.abs(rg512_s["fitness"] - rc512_s["fitness"])),
                       np.max(np.abs(rg1k_s["fitness"] - rc1k_s["fitness"]))))
    dw_s10 = float(max(
        np.max(np.abs(rg512_s["weight_l1_delta"] - rc512_s["weight_l1_delta"])) / max(1.0, float(np.max(rc512_s["weight_l1_delta"]))),
        np.max(np.abs(rg1k_s["weight_l1_delta"] - rc1k_s["weight_l1_delta"])) / max(1.0, float(np.max(rc1k_s["weight_l1_delta"]))),
    ))
    dd_s10 = float(max(np.max(np.abs(rg512_s["deep_interior_frac"] - rc512_s["deep_interior_frac"])),
                       np.max(np.abs(rg1k_s["deep_interior_frac"] - rc1k_s["deep_interior_frac"]))))
    dp_s10 = float(max(np.max(np.abs(rg512_s["tile_skip_plast_ratio"] - rc512_s["tile_skip_plast_ratio"])),
                       np.max(np.abs(rg1k_s["tile_skip_plast_ratio"] - rc1k_s["tile_skip_plast_ratio"]))))

    # Full T=600 single-512 vs dual-(512, 1024) exact bit parity + CPU32/CPU64 parity
    rg512_single = eval_pop_on_batch_v41(libgpu, pop10, 16, 16, 512, 400, 1, f10_seed + 99, b512, use_gpu=True)
    rg512_dual, rg1k_dual = eval_dual_pop_on_batch_gpu_v41(
        libgpu, pop10, 16, 16, 1,
        512, 400, f10_seed + 99, b512,
        1024, 896, f10_seed + 199, b1k,
    )
    single_vs_dual_df = float(np.max(np.abs(rg512_single["fitness"] - rg512_dual["fitness"])))
    single_vs_dual_dw = float(np.max(np.abs(rg512_single["weight_l1_delta"] - rg512_dual["weight_l1_delta"])))
    rc512_32 = eval_pop_on_batch_v41(lib32, pop10, 16, 16, 512, 400, 1, f10_seed + 99, b512, use_gpu=False, num_threads=8)
    rc1k_32  = eval_pop_on_batch_v41(lib32, pop10, 16, 16, 1024, 896, 1, f10_seed + 199, b1k, use_gpu=False, num_threads=8)
    rc512_64 = eval_pop_on_batch_v41(lib64, pop10, 16, 16, 512, 400, 1, f10_seed + 99, b512, use_gpu=False, num_threads=8)
    rc1k_64  = eval_pop_on_batch_v41(lib64, pop10, 16, 16, 1024, 896, 1, f10_seed + 199, b1k, use_gpu=False, num_threads=8)

    max_clamp10 = float(max(rg512_dual["max_abs_listen_motor_clamp"].max(), rg1k_dual["max_abs_listen_motor_clamp"].max()))
    max_wl1_512 = float(np.max(rc512_32["weight_l1_delta"]))
    max_wl1_1k  = float(np.max(rc1k_32["weight_l1_delta"]))
    df32_10 = float(max(np.median(np.abs(rg512_dual["fitness"] - rc512_32["fitness"])),
                        np.median(np.abs(rg1k_dual["fitness"] - rc1k_32["fitness"]))))
    dw32_512_per = np.abs(rg512_dual["weight_l1_delta"] - rc512_32["weight_l1_delta"]) / np.maximum(1.0, rc512_32["weight_l1_delta"])
    dw32_1k_per  = np.abs(rg1k_dual["weight_l1_delta"] - rc1k_32["weight_l1_delta"]) / np.maximum(1.0, rc1k_32["weight_l1_delta"])
    dw32_mean10 = float(max(np.mean(dw32_512_per), np.mean(dw32_1k_per)))
    dw32_med10  = float(max(np.median(dw32_512_per), np.median(dw32_1k_per)))
    df64_10 = float(max(np.median(np.abs(rg512_dual["fitness"] - rc512_64["fitness"])),
                        np.median(np.abs(rg1k_dual["fitness"] - rc1k_64["fitness"]))))
    dw64_512_per = np.abs(rg512_dual["weight_l1_delta"] - rc512_64["weight_l1_delta"]) / np.maximum(1.0, rc512_64["weight_l1_delta"])
    dw64_1k_per  = np.abs(rg1k_dual["weight_l1_delta"] - rc1k_64["weight_l1_delta"]) / np.maximum(1.0, rc1k_64["weight_l1_delta"])
    dw64_mean10 = float(max(np.mean(dw64_512_per), np.mean(dw64_1k_per)))
    dw64_med10  = float(max(np.median(dw64_512_per), np.median(dw64_1k_per)))
    dp32_10 = float(max(np.median(np.abs(rg512_dual["tile_skip_plast_ratio"] - rc512_32["tile_skip_plast_ratio"])),
                        np.median(np.abs(rg1k_dual["tile_skip_plast_ratio"] - rc1k_32["tile_skip_plast_ratio"]))))

    row10 = {
        "fixture": f10_name,
        "stage": 1,
        "max_weight_l1_512": max_wl1_512,
        "max_weight_l1_1k": max_wl1_1k,
        "single512_vs_dual512_max_dfit": single_vs_dual_df,
        "single512_vs_dual512_max_dw": single_vs_dual_dw,
        "max_abs_listen_motor_clamp": max_clamp10,
        "T100_gpu_vs_cpu32_max_dfit": df_s10,
        "T100_gpu_vs_cpu32_rel_dw": dw_s10,
        "T100_max_ddeep": dd_s10,
        "T100_max_dskipP": dp_s10,
        "gpu_vs_cpu32_med_dfit": df32_10,
        "gpu_vs_cpu32_mean_rel_dw": dw32_mean10,
        "gpu_vs_cpu32_med_rel_dw": dw32_med10,
        "gpu_vs_cpu32_med_dskipP": dp32_10,
        "gpu_vs_cpu64_med_dfit": df64_10,
        "gpu_vs_cpu64_mean_rel_dw": dw64_mean10,
        "gpu_vs_cpu64_med_rel_dw": dw64_med10,
    }
    print(
        f"  [Parity {f10_name}] wL1=(512:{max_wl1_512:.1f}, 1k:{max_wl1_1k:.1f}) | single==dual=({single_vs_dual_df:.1e},{single_vs_dual_dw:.1e}) | "
        f"T100=(df={df_s10:.2e}, dw={dw_s10:.2e}) | g32=(med_df={df32_10:.2e}, mean_dw={dw32_mean10:.2e}, med_dw={dw32_med10:.2e}) | "
        f"g64=(med_df={df64_10:.2e}, mean_dw={dw64_mean10:.2e}, med_dw={dw64_med10:.2e})",
        flush=True,
    )
    if max_clamp10 != 0.0:
        raise RuntimeError(f"Parity fixture {f10_name} detected non-zero query motor clamp: {max_clamp10}")
    if single_vs_dual_df != 0.0 or single_vs_dual_dw != 0.0:
        raise RuntimeError(f"Dual-stream N=512 diverged from single-stream N=512: df={single_vs_dual_df}, dw={single_vs_dual_dw}")
    if max_wl1_512 < 5.0 or max_wl1_1k < 5.0:
        raise RuntimeError(f"Parity fixture {f10_name} did not exercise plasticity: 512={max_wl1_512}, 1k={max_wl1_1k}")
    if df_s10 > 1e-2 or dw_s10 > 1e-2 or dd_s10 > 1e-5 or dp_s10 > 2.0e-3:
        raise RuntimeError(f"Exact T=100 dual (512, 1024) parity mismatch: {row10}")
    if df32_10 > 1e-2 or dw32_mean10 > 3.5e-2 or dw32_med10 > 1e-3 or dp32_10 > 2.0e-3:
        raise RuntimeError(f"Dual (512, 1024) CUDA FP32 vs CPU FP32 parity mismatch: {row10}")
    if df64_10 > 1.0 or dw64_med10 > 1e-3 or dw64_mean10 > 0.10:
        raise RuntimeError(f"Dual (512, 1024) CUDA FP32 vs CPU FP64 drift: {row10}")
    report.append(row10)

    return {"passed": True, "n_fixtures": len(report), "fixtures": report}


def _build_stressed_straggler_pop_v41(
    hc: int, hl: int, u_dim: int, popsize: int, rng: np.random.Generator,
) -> np.ndarray:
    exp_f = dna_float_count(hc, hl, u_dim=u_dim, c_base_in=6)
    c_in = 6 + int(u_dim)
    c_out = 6 + 2 * int(u_dim)
    cands: List[np.ndarray] = []
    for idx in range(popsize):
        wstd = (0.36, 0.48, 0.62)[idx % 3]
        g = init_decrutched_dna_v41(hc, hl, rng, weight_std=wstd, u_dim=u_dim)
        # Ensure hot high-plasticity stragglers (stressed_max_wL1_1k >= 15,000) under unified I_tot
        if idx % 3 == 0:
            cw1_end = hc * c_in
            cw2_end = cw1_end + c_out * hc
            g[cw1_end + (2 * u_dim) * hc : cw1_end + (2 * u_dim + 1) * hc] -= 0.35
            g[cw2_end : exp_f - 6] *= 1.35
        cands.append(g.astype(np.float32))
    return np.stack(cands, axis=0)


def bench_gpu_speed_v41(
    libs: Dict[str, ctypes.CDLL],
    n_max: int = 512,
    n_init_hid: int = 400,
    popsize: int = 84,
    T: int = 2200,
    u_dim: int = 4,
    n_sm: int = 84,
    idle_watts_before: Optional[float] = None,
) -> Dict[str, float]:
    """Measure exact end-to-end per-generation supercritical (512, 1024) wave-aligned GPU wall time
    WITH AsyncBatchPrefetcher across Stages 0, 1, 5 + stressed high-plasticity stragglers + live `nvidia-smi` power.
    Exact live loop geometry: screen popsize=84 x B=4 (336 blocks = 4.00 waves @ N=512) +
    dual confirm 12x14@512 (168 blocks = 2.00 waves) || 12x14@1024 (168 blocks = 2.00 waves)."""
    b_screen = 4
    n_max_1k = 1024
    n_init_hid_1k = 896
    b_512 = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)
    b_1k = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)
    rng = np.random.default_rng(400999)
    pop_cold = np.stack([init_decrutched_dna_v41(16, 16, rng, weight_std=0.26, u_dim=u_dim) for _ in range(popsize)], axis=0)
    pop_stress = _build_stressed_straggler_pop_v41(16, 16, u_dim, popsize, rng)

    n_warm = 2
    n_rep = 6
    n_stress = 8
    stages_cycle = (0, 1, 5)
    gen_specs = []
    for k in range(n_warm + n_rep + n_stress):
        stg = stages_cycle[k % len(stages_cycle)]
        k_512 = 16 if stg == 4 else 25
        k_1k = 24 if stg == 4 else 25
        s0 = 401000 + k * 10007
        gen_specs.append((
            k,
            dict(split="train", B=b_screen, T=T, stage=stg, arm="C", seed=s0, K=k_512, backward_mix=False),
            dict(split="train", B=b_512, T=T, stage=stg, arm="C", seed=s0 + 5003, K=k_512, backward_mix=False),
            dict(split="train", B=b_1k, T=T, stage=stg, arm="C", seed=s0 + 6007, K=k_1k, backward_mix=False),
        ))

    idle_w = float(idle_watts_before) if idle_watts_before is not None else (query_gpu_power_watts() or 50.0)
    t_scr, t_dual, t_wall = 0.0, 0.0, 0.0
    t_stress_gpu, t_stress_wall = 0.0, 0.0
    stressed_max_wl1_1k = 0.0

    with AsyncBatchPrefetcher(
        ROOT / "data" / "symbolic_ecology_v41.py",
        "SymbolicEcologyGeneratorV41",
        repo_root=REPO_ROOT,
    ) as prefetcher:
        it = prefetcher.iter_generation_triplets(gen_specs)
        for k in range(n_warm):
            _, tr_b, cf512_b, cf1k_b = next(it)
            stg = stages_cycle[k % len(stages_cycle)]
            r_w = eval_pop_on_batch_v41(libs["gpu"], pop_cold, 16, 16, n_max, n_init_hid, stg, 401010 + k, tr_b, use_gpu=True)
            top_w = np.argsort(-r_w["fitness"].mean(axis=1))[:12]
            eval_dual_pop_on_batch_gpu_v41(
                libs["gpu"], pop_cold[top_w], 16, 16, stg,
                n_max, n_init_hid, 401020 + k, cf512_b,
                n_max_1k, n_init_hid_1k, 401030 + k, cf1k_b,
            )

        with GpuPowerSampler(interval_sec=0.10, idle_watts_before=idle_w) as pwr:
            tw0 = time.perf_counter()
            for k in range(n_warm, n_warm + n_rep):
                _, tr_b, cf512_b, cf1k_b = next(it)
                stg = stages_cycle[k % len(stages_cycle)]
                t0 = time.perf_counter()
                r_tr = eval_pop_on_batch_v41(libs["gpu"], pop_cold, 16, 16, n_max, n_init_hid, stg, 401110 + k, tr_b, use_gpu=True)
                t1 = time.perf_counter()
                top_k = np.argsort(-r_tr["fitness"].mean(axis=1))[:12]
                eval_dual_pop_on_batch_gpu_v41(
                    libs["gpu"], pop_cold[top_k], 16, 16, stg,
                    n_max, n_init_hid, 401120 + k, cf512_b,
                    n_max_1k, n_init_hid_1k, 401130 + k, cf1k_b,
                )
                t2 = time.perf_counter()
                t_scr += (t1 - t0)
                t_dual += (t2 - t1)
            t_wall = time.perf_counter() - tw0

            ts0 = time.perf_counter()
            for k in range(n_warm + n_rep, n_warm + n_rep + n_stress):
                _, tr_b, cf512_b, cf1k_b = next(it)
                stg = stages_cycle[k % len(stages_cycle)]
                g0 = time.perf_counter()
                r_tr = eval_pop_on_batch_v41(libs["gpu"], pop_stress, 16, 16, n_max, n_init_hid, stg, 401210 + k, tr_b, use_gpu=True)
                fit_s = r_tr["fitness"].mean(axis=1)
                wl_s = r_tr["weight_l1_delta"].mean(axis=1)
                top_fit = list(np.argsort(-fit_s)[:8])
                top_hot = [int(i) for i in np.argsort(-wl_s) if int(i) not in top_fit][:4]
                top_k = np.array(top_fit + top_hot, dtype=np.int64)
                _, r_1k_s = eval_dual_pop_on_batch_gpu_v41(
                    libs["gpu"], pop_stress[top_k], 16, 16, stg,
                    n_max, n_init_hid, 401220 + k, cf512_b,
                    n_max_1k, n_init_hid_1k, 401230 + k, cf1k_b,
                )
                t_stress_gpu += (time.perf_counter() - g0)
                stressed_max_wl1_1k = max(stressed_max_wl1_1k, float(np.max(r_1k_s["weight_l1_delta"])))
            t_stress_wall = time.perf_counter() - ts0

    ms_scr = 1000.0 * t_scr / n_rep
    ms_dual = 1000.0 * t_dual / n_rep
    ms_gpu = ms_scr + ms_dual
    ms_wall = 1000.0 * t_wall / n_rep
    ms_stress_wall = 1000.0 * t_stress_wall / n_stress
    ms_stress_gpu = 1000.0 * t_stress_gpu / n_stress
    duty = ms_gpu / max(1e-3, ms_wall)
    stress_duty = ms_stress_gpu / max(1e-3, ms_stress_wall)
    rep = {
        "n_max": n_max, "n_init_hid": n_init_hid, "n_max_1k": n_max_1k, "n_init_hid_1k": n_init_hid_1k,
        "b_screen": b_screen, "b_512": b_512, "b_1k": b_1k, "n_sm": n_sm, "popsize": popsize, "T": T,
        "screen_ms": round(ms_scr, 1),
        "dual_conf_ms": round(ms_dual, 1),
        "gpu_kernel_ms_per_gen": round(ms_gpu, 1),
        "total_ms_per_gen": round(ms_wall, 1),
        "stressed_gpu_kernel_ms_per_gen": round(ms_stress_gpu, 1),
        "stressed_total_ms_per_gen": round(ms_stress_wall, 1),
        "stressed_duty_cycle": round(stress_duty, 4),
        "stressed_max_wL1_1k": round(stressed_max_wl1_1k, 1),
        "idle_gpu_power_watts": round(idle_w, 2),
        "mean_gpu_power_watts": round(pwr.mean_watts, 2),
        "max_gpu_power_watts": round(pwr.max_watts, 2),
        "gpu_duty_cycle": round(duty, 4),
        "speedup_vs_v15_9400ms": round(9400.0 / max(1.0, ms_stress_wall), 2),
    }
    print(
        f"  [GPU Supercritical Dual-Stream Speed v41 pop={popsize}x{b_screen}@{n_max} T={T} SM={n_sm}] "
        f"cold: screen={ms_scr:.1f}ms + dual_conf(12x{b_512}@{n_max} || 12x{b_1k}@1k)={ms_dual:.1f}ms = {ms_wall:.1f}ms (duty={duty:.1%}) | "
        f"STRESSED(max_wL1_1k={stressed_max_wl1_1k:.0f}): {ms_stress_wall:.1f}ms/gen (duty={stress_duty:.1%}, "
        f"power={pwr.mean_watts:.1f}W avg / {pwr.max_watts:.1f}W peak vs {idle_w:.1f}W idle)",
        flush=True,
    )
    return rep


def screen_primordial_soup_v41(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV41,
    stage: int,
    arm: str,
    seed: int,
    hc: int,
    hl: int,
    u_dim: int,
    T: int,
    n_max: int,
    n_init_hid: int,
    use_gpu: bool,
    n_sm: int = 84,
    soup_size: int = 32768,
    soup_stds: Tuple[float, ...] = (0.20, 0.25, 0.32, 0.42),
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Supercritical multi-temperature 32,768-genome pure zero-mean Gaussian primordial soup
    at N=512 (n_init_hid=400), stratified equally across 4 variance strata (0.24, 0.34, 0.46, 0.60),
    screened in wave-aligned chunks of 504 (6x84) with B=4 (2,016 blocks = 24 exact SM waves/chunk)
    rotating across 4 Stage-0 train batches -> top 64 dual-scale (N=512, N=1,024) K=25 confirmation."""
    t0 = time.time()
    lib_ev = libs["gpu"] if use_gpu else libs["cpu32"]
    n_max_1k = 1024
    n_init_hid_1k = 896
    b_512 = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)
    b_1k = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)
    k_512 = 16 if stage == 4 else 25
    k_1k = 24 if stage == 4 else 25

    rng_soup = np.random.default_rng(seed * 7717 + 4000)
    n_strata = len(soup_stds)
    assert soup_size % n_strata == 0, "soup_size must divide evenly by strata"
    per_stratum = soup_size // n_strata
    chunk_sz = 504  # 6 x 84 SMs -> 504 * 4 = 2,016 blocks = 24 exact SM waves per chunk

    # 4 fixed Stage-0 train soup batches (unrolled list: no sync generate_batch inside a loop per Gate-4A)
    soup_batches = [
        gen.generate_batch("train", B=4, T=T, stage=stage, arm=arm, seed=seed * 7717 + stage * 37 + 0 * 101 + ord(arm[0]), K=k_512),
        gen.generate_batch("train", B=4, T=T, stage=stage, arm=arm, seed=seed * 7717 + stage * 37 + 1 * 101 + ord(arm[0]), K=k_512),
        gen.generate_batch("train", B=4, T=T, stage=stage, arm=arm, seed=seed * 7717 + stage * 37 + 2 * 101 + ord(arm[0]), K=k_512),
        gen.generate_batch("train", B=4, T=T, stage=stage, arm=arm, seed=seed * 7717 + stage * 37 + 3 * 101 + ord(arm[0]), K=k_512),
    ]
    soup_cf512 = gen.generate_batch("train", B=b_512, T=T, stage=stage, arm=arm, seed=seed * 7753 + stage * 37 + ord(arm[0]), K=k_512)
    soup_cf1k = gen.generate_batch("train", B=b_1k, T=T, stage=stage, arm=arm, seed=seed * 7753 + stage * 37 + 1024 + ord(arm[0]), K=k_1k)

    cands_top: List[Tuple[float, np.ndarray, float]] = []
    n_above_stone = 0
    per_stratum_stats: Dict[str, Dict[str, Any]] = {}
    for wstd in soup_stds:
        s_above = 0
        s_best = -1e9
        done_s = 0
        c_idx = 0
        while done_s < per_stratum:
            cur_sz = min(chunk_sz, per_stratum - done_s)
            b_idx = c_idx % 4
            chunk = np.stack(
                [init_decrutched_dna_v41(hc, hl, rng_soup, weight_std=float(wstd), u_dim=u_dim) for _ in range(cur_sz)],
                axis=0,
            )
            r_ch = eval_pop_on_batch_v41(
                lib_ev, chunk, hc, hl, n_max, n_init_hid, stage,
                seed * 7723 + stage + b_idx, soup_batches[b_idx], use_gpu=use_gpu,
            )
            sc = r_ch["fitness"].mean(axis=1)
            above_ch = int(np.sum(sc > -90.0))
            s_above += above_ch
            n_above_stone += above_ch
            if float(sc.max()) > s_best:
                s_best = float(sc.max())
            for idx_s in np.argsort(-sc)[:4]:
                cands_top.append((float(sc[idx_s]), chunk[idx_s].copy(), float(wstd)))
            done_s += cur_sz
            c_idx += 1
        per_stratum_stats[f"{wstd:.2f}"] = {
            "weight_std": float(wstd),
            "n_genomes": int(per_stratum),
            "n_above_stone": int(s_above),
            "best_screen_fit": float(s_best),
        }

    cands_top.sort(key=lambda x: -x[0])
    top64_items = cands_top[:64]
    top64 = np.stack([x[1] for x in top64_items], axis=0)
    cand_stds = [float(x[2]) for x in top64_items]
    top64_hist = {f"{w:.2f}": int(sum(1 for cs in cand_stds if abs(cs - w) < 1e-6)) for w in soup_stds}

    # Confirm top 64 in 4 chunks of 16 across supercritical (N=512, N=1,024)
    f512_chunks: List[np.ndarray] = []
    f1k_chunks: List[np.ndarray] = []
    for c_off in range(0, len(top64), 16):
        sub = top64[c_off : c_off + 16]
        if use_gpu:
            r512, r1k = eval_dual_pop_on_batch_gpu_v41(
                lib_ev, sub, hc, hl, stage,
                n_max, n_init_hid, seed * 7757 + stage, soup_cf512,
                n_max_1k, n_init_hid_1k, seed * 7757 + stage + 1024, soup_cf1k,
            )
        else:
            r512 = eval_pop_on_batch_v41(lib_ev, sub, hc, hl, n_max, n_init_hid, stage, seed * 7757 + stage, soup_cf512, use_gpu=False)
            r1k = eval_pop_on_batch_v41(lib_ev, sub, hc, hl, n_max_1k, n_init_hid_1k, stage, seed * 7757 + stage + 1024, soup_cf1k, use_gpu=False)
        f512_chunks.append(r512["fitness"].mean(axis=1))
        f1k_chunks.append(r1k["fitness"].mean(axis=1))

    f512 = np.concatenate(f512_chunks, axis=0)
    f1k = np.concatenate(f1k_chunks, axis=0)
    f_joint = 0.50 * f512 + 0.50 * f1k
    best_i = int(np.argmax(f_joint))
    winning_std = float(cand_stds[best_i])
    wall = round(time.time() - t0, 2)
    info: Dict[str, Any] = {
        "soup_stage": stage,
        "soup_size": soup_size,
        "soup_n_max": int(n_max),
        "soup_n_init_hid": int(n_init_hid),
        "soup_chunk_size": int(chunk_sz),
        "soup_b_screen": 4,
        "soup_stds": [float(w) for w in soup_stds],
        "n_rotating_batches": 4,
        "top_k_confirmed": int(len(top64)),
        "per_stratum": per_stratum_stats,
        "top64_stratum_hist": top64_hist,
        "winning_soup_std": winning_std,
        "n_above_stone_screen": int(n_above_stone),
        "n_above_stone_conf": int(np.sum(f_joint > -90.0)),
        "best_screen_fit": float(cands_top[0][0]),
        "best_conf_joint": float(f_joint[best_i]),
        "best_conf_512": float(f512[best_i]),
        "best_conf_1k": float(f1k[best_i]),
        "wall_sec": wall,
    }
    strat_str = ", ".join(
        f"std={k}:{v['n_above_stone']}(max={v['best_screen_fit']:+.1f},t64={top64_hist[k]})"
        for k, v in per_stratum_stats.items()
    )
    print(
        f"  [32k-Supercritical-Soup v41 N={n_max} S{stage} seed={seed}] win_std={winning_std:.2f} | "
        f"above(-90)=(scr={n_above_stone}, conf={info['n_above_stone_conf']}/64) | "
        f"screen_max={info['best_screen_fit']:+.2f} | conf_joint={info['best_conf_joint']:+.2f} "
        f"(512={info['best_conf_512']:+.2f}, 1k={info['best_conf_1k']:+.2f}) | {wall:.1f}s\n"
        f"    strata: {strat_str}",
        flush=True,
    )
    return top64[best_i].copy(), info


def evolve_phase_v41(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV41,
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
    sigma_init: float,
    u_dim: int = 4,
    prefetcher: Optional[AsyncBatchPrefetcher] = None,
    n_sm: int = 84,
    phase_tag: str = "",
    seed_offset: int = 0,
    backward_mix: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run `gens` generations of exact wave-aligned supercritical (512, 1024) GPU Sep-CMA-ES
    on matched K=25 (Z_5) with pure metabolic 0.50*fit_512 + 0.50*fit_1k fitness."""
    lib_ev = libs["gpu"] if use_gpu else libs["cpu32"]
    rng = np.random.default_rng(seed * 1009 + stage * 97 + seed_offset + ord(arm[0]))

    b_screen = 4
    n_max_1k = 1024
    n_init_hid_1k = 896
    k_512 = 16 if stage == 4 else 25
    k_1k = 24 if stage == 4 else 25
    b_512 = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)
    b_1k = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)

    val_hold_512 = gen.generate_batch("validation", B=b_512, T=T, stage=stage, arm=arm,
                                      seed=seed * 31 + stage * 701, K=k_512, backward_mix=False)
    val_hold_1k = gen.generate_batch("validation", B=b_1k, T=T, stage=stage, arm=arm,
                                     seed=seed * 31 + stage * 701 + 1024, K=k_1k, backward_mix=False)

    def eval_multiscale_hof(dna_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if use_gpu:
            r512, r1k = eval_dual_pop_on_batch_gpu_v41(
                lib_ev, dna_arr, hc, hl, stage,
                n_max, n_init_hid, seed * 71 + stage * 19, val_hold_512,
                n_max_1k, n_init_hid_1k, seed * 71 + stage * 19 + 1024, val_hold_1k,
            )
        else:
            r512 = eval_pop_on_batch_v41(lib_ev, dna_arr, hc, hl, n_max, n_init_hid, stage,
                                         seed * 71 + stage * 19, val_hold_512, use_gpu=False)
            r1k = eval_pop_on_batch_v41(lib_ev, dna_arr, hc, hl, n_max_1k, n_init_hid_1k, stage,
                                        seed * 71 + stage * 19 + 1024, val_hold_1k, use_gpu=False)
        f512 = r512["fitness"].mean(axis=1)
        f1k = r1k["fitness"].mean(axis=1)
        g1k = r1k["g_inh_final"].mean(axis=1)
        ndom = r1k["nursery_dom_sum"].sum(axis=1) / np.maximum(1.0, r1k["nursery_tot"].sum(axis=1))
        kdom = r1k["known_1hop_dom_sum"].sum(axis=1) / np.maximum(1.0, r1k["known_1hop_tot"].sum(axis=1))
        awk = r1k["awake_final"].mean(axis=1)
        apop = r1k["apoptosis_total"].mean(axis=1)
        return 0.50 * f512 + 0.50 * f1k, f512, f1k, g1k, ndom, kdom, awk, apop

    hof_j0, hof_512_0, hof_1k_0, hof_g1k_0, ndom0, kdom0, awk0, apop0 = eval_multiscale_hof(init_dna)
    hof_fit = float(hof_j0[0])
    hof_val512 = float(hof_512_0[0])
    hof_val1k = float(hof_1k_0[0])
    hof_ginh1k = float(hof_g1k_0[0])
    hof_ndom = float(ndom0[0])
    hof_kdom = float(kdom0[0])
    hof_awk = float(awk0[0])
    hof_apop = float(apop0[0])
    hof_dna = init_dna.copy()

    es = SepCMAES(init_dna, sigma_init=sigma_init, popsize=popsize)
    t0 = time.time()
    history: List[Dict[str, float]] = []
    stall_stone_gens = 0
    reanchors = 0

    own_prefetcher = prefetcher is None
    if own_prefetcher:
        prefetcher = AsyncBatchPrefetcher(
            ROOT / "data" / "symbolic_ecology_v41.py",
            "SymbolicEcologyGeneratorV41",
            repo_root=REPO_ROOT,
        )

    try:
        gen_specs = []
        for g in range(gens):
            g_seed = seed * 100003 + stage * 10007 + seed_offset * 1009 + g * 9173
            gen_specs.append((
                g,
                dict(split="train", B=b_screen, T=T, stage=stage, arm=arm, seed=g_seed, K=k_512, backward_mix=backward_mix),
                dict(split="train", B=b_512, T=T, stage=stage, arm=arm, seed=g_seed + 5003, K=k_512, backward_mix=backward_mix),
                dict(split="train", B=b_1k, T=T, stage=stage, arm=arm, seed=g_seed + 6007, K=k_1k, backward_mix=backward_mix),
            ))

        for g, tr_batch, conf_batch_512, conf_batch_1k in prefetcher.iter_generation_triplets(gen_specs):
            g_seed = seed * 100003 + stage * 10007 + seed_offset * 1009 + g * 9173
            pop, z = es.ask(rng)
            res_tr = eval_pop_on_batch_v41(lib_ev, pop, hc, hl, n_max, n_init_hid, stage, g_seed + 17, tr_batch, use_gpu=use_gpu)
            fit_screen = res_tr["fitness"].mean(axis=1)

            top_k = np.argsort(-fit_screen)[:12]
            if use_gpu:
                res_conf_512, res_conf_1k = eval_dual_pop_on_batch_gpu_v41(
                    lib_ev, pop[top_k], hc, hl, stage,
                    n_max, n_init_hid, g_seed + 5021, conf_batch_512,
                    n_max_1k, n_init_hid_1k, g_seed + 6029, conf_batch_1k,
                )
            else:
                res_conf_512 = eval_pop_on_batch_v41(lib_ev, pop[top_k], hc, hl, n_max, n_init_hid, stage, g_seed + 5021, conf_batch_512, use_gpu=False)
                res_conf_1k = eval_pop_on_batch_v41(lib_ev, pop[top_k], hc, hl, n_max_1k, n_init_hid_1k, stage, g_seed + 6029, conf_batch_1k, use_gpu=False)

            fit_conf_512 = res_conf_512["fitness"].mean(axis=1)
            fit_conf_1k = res_conf_1k["fitness"].mean(axis=1)
            fit_conf_joint = 0.50 * fit_conf_512 + 0.50 * fit_conf_1k

            fit_rank = fit_screen.copy()
            top5_conf = top_k[np.argsort(-fit_conf_joint)[:5]]
            raw_top = 0.20 * fit_screen[top_k] + 0.80 * fit_conf_joint
            non_top_mask = np.ones(popsize, dtype=bool)
            non_top_mask[top_k] = False
            ceil_rest = float(np.max(fit_screen[non_top_mask])) if np.any(non_top_mask) else -1e9
            med_scr = float(np.median(fit_screen))
            healthy = fit_conf_joint >= (med_scr - 35.0)
            shift = max(0.0, (ceil_rest + 0.5) - float(np.min(raw_top[healthy]))) if np.any(healthy) else 0.0
            for rank_i, cand_idx in enumerate(top_k):
                fit_rank[cand_idx] = float(raw_top[rank_i] + (shift if healthy[rank_i] else 0.0))
            es.tell(pop, z, fit_rank)

            if (g % 5 == 0) or (g == gens - 1) or (float(fit_conf_joint.max()) > hof_fit + 10.0):
                cand_check = np.vstack([pop[top5_conf], es.mean.astype(np.float32)[None, :]])
                f_vals, f_512s, f_1ks, g_1ks, ndoms, kdoms, awks, apops = eval_multiscale_hof(cand_check)
                j_best = int(np.argmax(f_vals))
                if float(f_vals[j_best]) > hof_fit + 0.5:
                    hof_fit = float(f_vals[j_best])
                    hof_val512 = float(f_512s[j_best])
                    hof_val1k = float(f_1ks[j_best])
                    hof_ginh1k = float(g_1ks[j_best])
                    hof_ndom = float(ndoms[j_best])
                    hof_kdom = float(kdoms[j_best])
                    hof_awk = float(awks[j_best])
                    hof_apop = float(apops[j_best])
                    hof_dna = cand_check[j_best].copy()

            # Pure-Metabolic Trust-Region Elitist Re-Anchoring
            stone_thresh = -90.0 if stage == 0 else -91.8
            if hof_fit > stone_thresh and (int(np.sum(fit_screen > (stone_thresh - 0.15))) < 4 or float(np.max(fit_screen)) < hof_fit - 6.0):
                stall_stone_gens += 1
            else:
                stall_stone_gens = 0
            if stall_stone_gens >= 4:
                es.mean = hof_dna.astype(np.float64).copy()
                es.sigma = max(0.016, float(es.sigma) * 0.82)
                stall_stone_gens = 0
                reanchors += 1

            if (g % 20 == 0) or (g == gens - 1):
                m_now = decode_morphogenesis(hof_dna)
                history.append({
                    "gen": g, "screen_max": round(float(fit_screen.max()), 2),
                    "val_hof": round(hof_fit, 2), "val_512": round(hof_val512, 2),
                    "val_1k": round(hof_val1k, 2), "k1_dom": round(hof_kdom, 4),
                    "awake_final_1k": round(hof_awk, 1), "apoptosis_total_1k": round(hof_apop, 1),
                    "sigma": round(float(es.sigma), 4), "reanchors": int(reanchors),
                })
                print(
                    f"    [v41 {phase_tag} S{stage} seed={seed}] gen={g:3d}/{gens} | "
                    f"scr512={fit_screen.max():+7.1f} | c512={fit_conf_512.max():+7.1f} | c1k={fit_conf_1k.max():+7.1f} | "
                    f"HoF={hof_fit:+7.1f} (512={hof_val512:+6.1f}, 1k={hof_val1k:+6.1f}, g1k={hof_ginh1k:.2f}) | "
                    f"1h_dom={hof_kdom:.1%} | awk1k={hof_awk:.0f}(apop={hof_apop:.0f}) | "
                    f"deep={m_now['deep_interior_frac_phi']:.1%} | sig={es.sigma:.3f} | re={reanchors} | {time.time()-t0:.1f}s",
                    flush=True,
                )
    finally:
        if own_prefetcher and prefetcher is not None:
            prefetcher.close()

    info = {
        "stage": stage, "gens": gens, "sigma_init": sigma_init, "backward_mix": backward_mix,
        "val_hof": hof_fit, "val_512_hof": hof_val512, "val_1k_hof": hof_val1k,
        "g_inh_1k_hof": hof_ginh1k, "val_nursery_chord_dom": hof_ndom,
        "val_known_1hop_chord_dom": hof_kdom,
        "val_awake_final_1k": hof_awk, "val_apoptosis_total_1k": hof_apop,
        "reanchors": int(reanchors),
        "morphogenesis": decode_morphogenesis(hof_dna),
        "wall_sec": round(time.time() - t0, 2),
        "history": history,
    }
    return hof_dna, info


def run_evolution_v41(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV41,
    seed: int,
    arm: str,
    hc: int,
    hl: int,
    u_dim: int,
    popsize: int,
    T: int,
    n_max: int,
    n_init_hid: int,
    use_gpu: bool,
    n_sm: int,
    out_dir: Path,
) -> Dict[str, Any]:
    """Execute 100% Pure Darwinian Zero-BPTT Supercritical v41:
    32,768-genome multi-temp soup @ N=512 (n_init_hid=400) -> 340-gen 5-phase Sep-CMA-ES
    (80 S0 -> 120 S1 -> 45 S2 -> 50 S3 -> 45 S5) at supercritical N_evol=[512, 1024] on K=25."""
    t_run0 = time.time()

    init_dna, soup_info = screen_primordial_soup_v41(
        libs=libs, gen=gen, stage=0, arm=arm, seed=seed,
        hc=hc, hl=hl, u_dim=u_dim, T=T, n_max=n_max, n_init_hid=n_init_hid,
        use_gpu=use_gpu, n_sm=n_sm, soup_size=32768, soup_stds=(0.20, 0.25, 0.32, 0.42),
    )

    winning_soup_std = float(soup_info["winning_soup_std"])
    s_scale = max(1.0, min(1.6, winning_soup_std / 0.35))
    phase_plan = [
        ("phase1_S0", 0,  90, 0.045 * s_scale, 100, False),
        ("phase2_S1", 1, 120, 0.035 * s_scale, 200, False),
        ("phase3_S2", 2,  40, 0.028,           300, True),
        ("phase4_S3", 3,  45, 0.025,           400, True),
        ("phase5_S5", 5,  45, 0.022,           500, False),
    ]

    phases_log: Dict[str, Any] = {}
    checkpoints: Dict[str, Any] = {}
    curr_dna = init_dna.copy()
    phase1_s0_dna: Optional[np.ndarray] = None
    phase2_s1_dna: Optional[np.ndarray] = None

    with AsyncBatchPrefetcher(
        ROOT / "data" / "symbolic_ecology_v41.py",
        "SymbolicEcologyGeneratorV41",
        repo_root=REPO_ROOT,
    ) as prefetcher:
        for pname, stg, pgens, psig, soff, bmix in phase_plan:
            curr_dna, pinfo = evolve_phase_v41(
                libs=libs, gen=gen, stage=stg, arm=arm, seed=seed,
                init_dna=curr_dna, hc=hc, hl=hl, gens=pgens, popsize=popsize,
                T=T, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
                sigma_init=psig, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
                phase_tag=pname, seed_offset=soff, backward_mix=bmix,
            )
            phases_log[pname] = pinfo
            bname = f"v41_seed{seed}_{pname}_H{hc}.bin"
            raw_b = curr_dna.astype(np.float32).tobytes()
            (out_dir / bname).write_bytes(raw_b)
            checkpoints[pname] = {
                "file": bname, "bytes": len(raw_b), "hc": hc, "hl": hl,
                "sha256": hashlib.sha256(raw_b).hexdigest(),
            }
            if pname == "phase1_S0":
                phase1_s0_dna = curr_dna.copy()
            elif pname == "phase2_S1":
                phase2_s1_dna = curr_dna.copy()

    final_name = f"v41_seed{seed}_final_H{hc}.bin"
    raw_final = curr_dna.astype(np.float32).tobytes()
    (out_dir / final_name).write_bytes(raw_final)

    assert phase1_s0_dna is not None and phase2_s1_dna is not None
    print(f"  === Running Quick Blind FP64 (B=32, N=512 & N=1024 S0/S1 + zc + diag) on phase1_S0 (seed={seed}) ===", flush=True)
    blind_quick_s0 = eval_champion_quick_s0_s1_v41(
        libs=libs, gen=gen, dna=phase1_s0_dna, hc=hc, hl=hl, seed=seed, arm=arm,
        n_max=n_max, n_init_hid=n_init_hid, T=T, n_streams=32, threads=12,
        tag="phase1_S0",
    )

    print(f"  === Running Full Supercritical Blind FP64 Battery (N=512 & N=1024 + K=25 Sweep) on phase2_S1 (seed={seed}) ===", flush=True)
    blind_bat_s1 = eval_champion_blind_battery_v41(
        libs=libs, gen=gen, dna=phase2_s1_dna, hc=hc, hl=hl, seed=seed, arm=arm,
        n_max=n_max, n_init_hid=n_init_hid, T=T, n_streams=64, threads=12,
        tag="phase2_S1",
    )

    print(f"  === Running Full Supercritical Blind FP64 Battery (N=512 & N=1024 + K=25 Sweep) on phase5_S5 (seed={seed}) ===", flush=True)
    blind_bat_s5 = eval_champion_blind_battery_v41(
        libs=libs, gen=gen, dna=curr_dna, hc=hc, hl=hl, seed=seed, arm=arm,
        n_max=n_max, n_init_hid=n_init_hid, T=T, n_streams=64, threads=12,
        tag="phase5_S5",
    )

    def _check_germ_1k(bat: Dict[str, Any]) -> bool:
        s1_1k = bat["stages_1k"]["S1"]
        diag_1k = bat["diagnostics_1k"]
        return bool(
            float(s1_1k["apoptosis_total"]) <= 64.0
            and float(diag_1k["w_cort_motor_l1"]) > 1.0
            and float(s1_1k["mean_active_hid"]) >= 0.50
            and float(s1_1k["delta_cortex_S1_1k"]) > 10.0
        )

    germ_s1 = _check_germ_1k(blind_bat_s1)
    germ_s5 = _check_germ_1k(blind_bat_s5)

    rep = {
        "version": "StreamLM v41",
        "seed": seed,
        "arm": arm,
        "u_dim": u_dim,
        "n_evol_rungs": [int(n_max), 1024],
        "n_init_hid_rungs": [int(n_init_hid), 896],
        "total_gens": sum(p[2] for p in phase_plan),
        "popsize": popsize,
        "stage_a_steps": 0,
        "init_source": soup_info,
        "phases": phases_log,
        "checkpoints": checkpoints,
        "phase1_S0_champion": checkpoints["phase1_S0"],
        "phase2_S1_champion": checkpoints["phase2_S1"],
        "final_champion": {
            "file": final_name, "bytes": len(raw_final), "hc": hc, "hl": hl,
            "sha256": hashlib.sha256(raw_final).hexdigest(),
        },
        "blind_quick_phase1_S0": blind_quick_s0,
        "blind_battery_phase2_S1": blind_bat_s1,
        "blind_battery": blind_bat_s5,
        "germination": {
            "phase2_S1_germinated": germ_s1,
            "phase5_S5_germinated": germ_s5,
            "either_germinated": bool(germ_s1 or germ_s5),
        },
        "total_wall_sec": round(time.time() - t_run0, 2),
    }
    rep_path = out_dir / f"seed{seed}_report.json"
    rep_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        f"[StreamLM v41 seed={seed} COMPLETE in {rep['total_wall_sec']:.1f}s] "
        f"germinated_1k=(S1:{germ_s1}, S5:{germ_s5}) | takeoff=(S1:{blind_bat_s1['takeoff_passed']}, S5:{blind_bat_s5['takeoff_passed']}) | "
        f"saved {rep_path.name}",
        flush=True,
    )
    return rep


def _write_v41_perf_receipt(
    speed: Dict[str, float],
    n_sm: int,
    stage_a_steps_per_seed: int = 0,
    stage_b_gens_per_seed: int = 340,
) -> Dict[str, Any]:
    return record_and_verify_perf_receipt(
        ROOT,
        stage_a_step_ms=0.0,
        stage_b_gen_wall_ms=speed["total_ms_per_gen"],
        stage_b_gpu_kernel_ms=speed["gpu_kernel_ms_per_gen"],
        conf1k_blocks=12 * int(speed["b_1k"]),
        gpu_sm_count=n_sm,
        stressed_stage_b_gen_wall_ms=speed["stressed_total_ms_per_gen"],
        stressed_max_wL1_1k=speed["stressed_max_wL1_1k"],
        mean_gpu_power_watts=speed["mean_gpu_power_watts"],
        idle_gpu_power_watts=speed["idle_gpu_power_watts"],
        seeds_count=3,
        stage_a_steps_per_seed=int(stage_a_steps_per_seed),
        stage_b_gens_per_seed=int(stage_b_gens_per_seed),
        audit_overhead_min=4.0,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-evolve", action="store_true")
    ap.add_argument("--arm", type=str, default="C", choices=["A", "B", "C"])
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--popsize", type=int, default=84)
    ap.add_argument("--hc", type=int, default=16)
    ap.add_argument("--hl", type=int, default=16)
    ap.add_argument("--u-dim", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=2200)
    ap.add_argument("--n-max", type=int, default=512)
    ap.add_argument("--n-init-hid", type=int, default=400)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--no-dendrite", action="store_true")
    ap.add_argument("--verify-parity-only", action="store_true")
    ap.add_argument("--bench-gpu-speed", action="store_true")
    ap.add_argument("--write-perf-receipt", action="store_true")
    ap.add_argument("--record-perf-receipt", type=str, default="")
    ap.add_argument("--stage-a-steps", type=int, default=0)
    ap.add_argument("--total-gens", type=int, default=340)
    ap.add_argument("--out-dir", type=str, default="results/streamlm_v41")
    args = ap.parse_args()

    use_gpu = not args.cpu_only
    u_dim = int(args.u_dim)
    idle_w_initial = query_gpu_power_watts() or 50.0
    n_sm = query_gpu_sm_count(default_sm=84, probe_device=use_gpu)
    libs = compile_streamlm_v41_libs(ROOT, build_gpu=use_gpu, no_dendrite=args.no_dendrite, u_dim=u_dim)
    gen = SymbolicEcologyGeneratorV41()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.write_perf_receipt or args.record_perf_receipt:
        speed = bench_gpu_speed_v41(
            libs, n_max=args.n_max, n_init_hid=args.n_init_hid,
            popsize=args.popsize, T=args.seq_len, u_dim=u_dim, n_sm=n_sm,
            idle_watts_before=idle_w_initial,
        )
        receipt = _write_v41_perf_receipt(
            speed, n_sm=n_sm,
            stage_a_steps_per_seed=args.stage_a_steps,
            stage_b_gens_per_seed=args.total_gens,
        )
        if args.record_perf_receipt:
            dst = Path(args.record_perf_receipt)
            if not dst.is_absolute():
                dst = REPO_ROOT / dst
            if dst.resolve() != (ROOT / "PERF_RECEIPT.json").resolve():
                dst.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print("[Gate-4B PERF_RECEIPT.json PASS]", json.dumps(receipt, indent=2), flush=True)
        return

    if args.verify_parity_only:
        parity = verify_cuda_parity_v41(libs, gen, u_dim=u_dim)
        (out_dir / "parity_v41_5080.json").write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")
        print("[Parity] 10/10 StreamLM v41 RTX 5080 Coalesced CUDA (S0..S5, N=192/256/512/1024 + dual(512,1024)) <-> CPU parity verified!")
        return

    if args.bench_gpu_speed:
        speed = bench_gpu_speed_v41(
            libs, n_max=args.n_max, n_init_hid=args.n_init_hid,
            popsize=args.popsize, T=args.seq_len, u_dim=u_dim, n_sm=n_sm,
            idle_watts_before=idle_w_initial,
        )
        receipt = _write_v41_perf_receipt(
            speed, n_sm=n_sm,
            stage_a_steps_per_seed=args.stage_a_steps,
            stage_b_gens_per_seed=args.total_gens,
        )
        print("[Gate-4B PERF_RECEIPT.json PASS]", json.dumps(receipt, indent=2), flush=True)
        return

    if args.run_evolve:
        run_evolution_v41(
            libs=libs, gen=gen, seed=args.seed, arm=args.arm,
            hc=args.hc, hl=args.hl, u_dim=u_dim, popsize=args.popsize,
            T=args.seq_len, n_max=args.n_max, n_init_hid=args.n_init_hid,
            use_gpu=use_gpu, n_sm=n_sm, out_dir=out_dir,
        )
        return

    raise SystemExit("Specify --verify-parity-only, --write-perf-receipt, or --run-evolve")


if __name__ == "__main__":
    main()
