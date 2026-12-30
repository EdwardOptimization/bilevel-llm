"""
StreamLM v58 — Zero-Nursery-Constant Coupled `clamp = 0` Speech Leap:
  * Permanent Zero Vocal Clamp (`x_ext[OFF_PHON + m] === 0` on EVERY tick 0..T-1 across ALL stages 0..5 & 99)
    + ZERO nursery scaffolds (0 milk constants, 0 caregiver vocal mirroring)
    + per-life random S_8 `perm_phon` + continuous physical bone conduction + 180-tick pure quiet newborn air.
  * Neuron-level O(N) spike-conserving Dale dual cotransmission `(cur_0, cur_1)` over 1-byte/synapse `W_T`
    (`SLM58_C_IN = 7 + U_DIM`, `SLM58_C_OUT = 7 + 2*U_DIM`, `SLM58_L_IN = 12`, `SLM58_L_OUT = 3`,
    `663` floats = `2,652 B` @ H=16, u_dim=4; `floats == 37 <= 66`, `branches == 72 <= 77`).
  * Anti-Cherry-Picker Closed Latin-Square `S0/S1` (`include_staples = False`, encounter scarcity).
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
    dna_float_count,
    duplicate_dna_jitter,
    init_decrutched_dna,
    query_gpu_power_watts,
    query_gpu_sm_count,
    record_and_verify_perf_receipt,
)
from data.symbolic_ecology_v58 import (  # noqa: E402
    STAGE_LEGACY_V16,
    SymbolicEcologyGeneratorV58,
    compile_streamlm_v58_libs,
    decode_morphogenesis_v58,
    eval_dual_pop_on_batch_gpu_v58,
    eval_pop_on_batch_v58,
    probe_v58_diagnostics_cpu,
    probe_word_teaching_trace_cpu_v58,
)
from experiments.audit_streamlm_v58 import (  # noqa: E402
    eval_champion_blind_battery_v58,
    eval_champion_quick_s1_l1_v58,
    summarize_res_v58,
)


def init_decrutched_dna_v58(
    hc: int,
    hl: int,
    rng: np.random.Generator,
    weight_std: float = 0.22,
    u_dim: int = 4,
) -> np.ndarray:
    return init_decrutched_dna(
        hc, hl, rng, weight_std=weight_std, u_dim=u_dim,
        c_base_in=7, c_base_out=7, l_in=12, l_out=3, n_tail=7,
    )


def duplicate_dna_jitter_v58(
    src: np.ndarray,
    hc: int,
    hl: int,
    jitter_eps: float,
    rng: np.random.Generator,
    u_dim: int = 4,
    jitter_tail: bool = False,
) -> np.ndarray:
    return duplicate_dna_jitter(
        src, hc, hl, jitter_eps=jitter_eps, rng=rng, u_dim=u_dim,
        c_base_in=7, c_base_out=7, l_in=12, l_out=3, n_tail=7, jitter_tail=jitter_tail,
    )


def verify_cuda_parity_v58(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV58,
    u_dim: int = 4,
) -> Dict[str, Any]:
    """10/10 sm_120 CUDA <-> CPU FP32/FP64 parity across ALL live stages 1..5 & STAGE_LEGACY_V16,
    H=16/32/64, N=192/256/512/1024, T=1200 contact-echo + Receptor-AGC + full-duplex,
    AND concurrent dual-stream (512, 1024) parity."""
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]
    libgpu = libs["gpu"]

    fixtures = [
        ("F1_S1_T1200_H16_N256_armC", 1,                "C", 16,  256, 160, False, 83901, 1200),
        ("F2_S1_H16_N256_armC",       1,                "C", 16,  256, 160, False, 83902, 900),
        ("F3_S2_H16_N256_armB",       2,                "B", 16,  256, 160, True,  83903, 900),
        ("F4_S3_H32_N256_armC",       3,                "C", 32,  256, 160, True,  83904, 900),
        ("F5_S4_H16_N192_armA",       4,                "A", 16,  192, 128, False, 83905, 900),
        ("F6_LEG16_H32_N256_armC",    STAGE_LEGACY_V16, "C", 32,  256, 160, False, 83906, 900),
        ("F7_S5_H16_N256_armC",       5,                "C", 16,  256, 160, False, 83907, 1200),
        ("F8_S5_H16_N1024_armC",      5,                "C", 16, 1024, 896, False, 83908, 600),
        ("F9_S3_H64_N256_armC",       3,                "C", 64,  256, 160, False, 83909, 900),
    ]
    report: List[Dict[str, Any]] = []
    for name, stg, arm, h, nm, nh, bmix, fseed, t_fix in fixtures:
        rng = np.random.default_rng(fseed)
        scale = 0.22 / math.sqrt(h / 16.0)
        b_fix = 4 if nm > 256 else 8
        k_fix = 24 if nm > 256 else 16
        thr_fix = 8 if nm > 256 else 4
        n_pop_fix = 2 if nm > 256 else 4
        batch = gen.generate_batch("validation", B=b_fix, T=t_fix, stage=stg, arm=arm, seed=fseed, K=k_fix, backward_mix=bmix)
        cands = []
        for _ in range(48):
            cand = init_decrutched_dna_v58(h, h, rng, weight_std=scale, u_dim=u_dim)
            r_probe = eval_pop_on_batch_v58(
                libgpu if nm > 256 else lib32, cand, h, h, nm, nh, stg, fseed + 99, batch,
                use_gpu=(nm > 256), num_threads=thr_fix,
            )
            wl = float(r_probe["weight_l1_delta"].mean())
            if 10.0 <= wl <= (120000.0 if nm > 256 else 25000.0):
                cands.append(cand)
                if len(cands) == n_pop_fix:
                    break
        while len(cands) < n_pop_fix:
            cands.append(init_decrutched_dna_v58(h, h, rng, weight_std=scale, u_dim=u_dim))
        pop = np.stack(cands, axis=0)

        batch_short = gen.generate_batch("validation", B=b_fix, T=100, stage=stg, arm=arm, seed=fseed, K=k_fix, backward_mix=bmix)
        rg_s = eval_pop_on_batch_v58(libgpu, pop, h, h, nm, nh, stg, fseed + 99, batch_short, use_gpu=True)
        rc_s = eval_pop_on_batch_v58(lib32,  pop, h, h, nm, nh, stg, fseed + 99, batch_short, use_gpu=False, num_threads=thr_fix)
        rc64_s = eval_pop_on_batch_v58(lib64, pop, h, h, nm, nh, stg, fseed + 99, batch_short, use_gpu=False, num_threads=thr_fix)
        df_s = float(np.max(np.abs(rg_s["fitness"] - rc_s["fitness"])))
        df_s_med = float(np.median(np.abs(rg_s["fitness"] - rc_s["fitness"])))
        dw_s = float(np.max(np.abs(rg_s["weight_l1_delta"] - rc_s["weight_l1_delta"])) / max(1.0, float(np.max(rc_s["weight_l1_delta"]))))
        dd_s = float(np.max(np.abs(rg_s["deep_interior_frac"] - rc_s["deep_interior_frac"])))
        dd_s_med = float(np.median(np.abs(rg_s["deep_interior_frac"] - rc_s["deep_interior_frac"])))
        dd_s_3264 = float(np.max(np.abs(rc_s["deep_interior_frac"] - rc64_s["deep_interior_frac"])))
        dp_s = float(np.max(np.abs(rg_s["tile_skip_plast_ratio"] - rc_s["tile_skip_plast_ratio"])))
        df_nm = df_s
        if dd_s > 1e-5 or df_s > 2.5e-2:
            rg_nm = eval_pop_on_batch_v58(libgpu, pop, h, h, nm, nh, stg, fseed + 99, batch_short, use_gpu=True, mitosis_on=False)
            rc_nm = eval_pop_on_batch_v58(lib32,  pop, h, h, nm, nh, stg, fseed + 99, batch_short, use_gpu=False, mitosis_on=False, num_threads=thr_fix)
            dd_nm = float(np.max(np.abs(rg_nm["deep_interior_frac"] - rc_nm["deep_interior_frac"])))
            df_nm = float(np.max(np.abs(rg_nm["fitness"] - rc_nm["fitness"])))
            if dd_nm != 0.0:
                raise RuntimeError(f"Non-mitosis deep_interior_frac mismatch on {name}: {dd_nm}")
            if df_nm > 1e-3:
                raise RuntimeError(f"Non-mitosis T=100 fitness mismatch on {name}: df_nm={df_nm:.4e}")

        r_gpu = eval_pop_on_batch_v58(libgpu, pop, h, h, nm, nh, stg, fseed + 99, batch, use_gpu=True)
        r_c32 = eval_pop_on_batch_v58(lib32,  pop, h, h, nm, nh, stg, fseed + 99, batch, use_gpu=False, num_threads=thr_fix)
        r_c64 = eval_pop_on_batch_v58(lib64,  pop, h, h, nm, nh, stg, fseed + 99, batch, use_gpu=False, num_threads=thr_fix)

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
            "T100_gpu_vs_cpu32_med_dfit": df_s_med,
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
            f"  [Parity {name}] max_wL1={max_wl1:.1f} | clamp={max_clamp:.1e} | T100=(df={df_s:.2e}, med={df_s_med:.2e}, dw={dw_s:.2e}, dDeep={dd_s:.1e}, dSkp={dp_s:.2e}) | "
            f"g32=(med_df={df_32_med:.2e}, mean_dw={dw_32_mean:.2e}, med_dw={dw_32_med:.2e}, med_dSkp={dp_32_med:.2e}) | "
            f"g64=(med_df={df_64_med:.2e}, mean_dw={dw_64_mean:.2e}, med_dw={dw_64_med:.2e})",
            flush=True,
        )
        if max_clamp != 0.0:
            raise RuntimeError(f"Parity fixture {name} detected non-zero query motor clamp: {max_clamp}")
        if max_wl1 < 5.0:
            raise RuntimeError(f"Parity fixture {name} did not exercise plasticity: max_wL1={max_wl1}")
        if df_s_med > 1e-3 or (df_s > 2.5e-2 and df_nm > 1e-3) or dw_s > 1e-2 or dd_s_med > 1e-5 or dd_s > max(1e-5, 2.0 * dd_s_3264 + 2.5 / max(1, nm - 48)) or dd_s > 0.015 or dp_s > 2.0e-3:
            raise RuntimeError(f"Exact T=100 CUDA FP32 vs CPU FP32 parity mismatch on {name}: {row} (dd_3264={dd_s_3264:.4e})")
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
        cand = init_decrutched_dna_v58(16, 16, rng10, weight_std=0.22, u_dim=u_dim)
        r_p = eval_pop_on_batch_v58(libgpu, cand, 16, 16, 512, 400, 1, f10_seed + 99, b512, use_gpu=True)
        wl = float(r_p["weight_l1_delta"].mean())
        if 10.0 <= wl <= 60000.0:
            cands10.append(cand)
            if len(cands10) == 2:
                break
    while len(cands10) < 2:
        cands10.append(init_decrutched_dna_v58(16, 16, rng10, weight_std=0.22, u_dim=u_dim))
    pop10 = np.stack(cands10, axis=0)

    rg512_s, rg1k_s = eval_dual_pop_on_batch_gpu_v58(
        libgpu, pop10, 16, 16, 1,
        512, 400, f10_seed + 99, b512_s,
        1024, 896, f10_seed + 199, b1k_s,
    )
    rc512_s = eval_pop_on_batch_v58(lib32, pop10, 16, 16, 512, 400, 1, f10_seed + 99, b512_s, use_gpu=False, num_threads=8)
    rc1k_s  = eval_pop_on_batch_v58(lib32, pop10, 16, 16, 1024, 896, 1, f10_seed + 199, b1k_s, use_gpu=False, num_threads=8)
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
    rg512_single = eval_pop_on_batch_v58(libgpu, pop10, 16, 16, 512, 400, 1, f10_seed + 99, b512, use_gpu=True)
    rg512_dual, rg1k_dual = eval_dual_pop_on_batch_gpu_v58(
        libgpu, pop10, 16, 16, 1,
        512, 400, f10_seed + 99, b512,
        1024, 896, f10_seed + 199, b1k,
    )
    single_vs_dual_df = float(np.max(np.abs(rg512_single["fitness"] - rg512_dual["fitness"])))
    single_vs_dual_dw = float(np.max(np.abs(rg512_single["weight_l1_delta"] - rg512_dual["weight_l1_delta"])))
    rc512_32 = eval_pop_on_batch_v58(lib32, pop10, 16, 16, 512, 400, 1, f10_seed + 99, b512, use_gpu=False, num_threads=8)
    rc1k_32  = eval_pop_on_batch_v58(lib32, pop10, 16, 16, 1024, 896, 1, f10_seed + 199, b1k, use_gpu=False, num_threads=8)
    rc512_64 = eval_pop_on_batch_v58(lib64, pop10, 16, 16, 512, 400, 1, f10_seed + 99, b512, use_gpu=False, num_threads=8)
    rc1k_64  = eval_pop_on_batch_v58(lib64, pop10, 16, 16, 1024, 896, 1, f10_seed + 199, b1k, use_gpu=False, num_threads=8)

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


def _build_stressed_straggler_pop_v58(
    hc: int, hl: int, u_dim: int, popsize: int, rng: np.random.Generator,
) -> np.ndarray:
    exp_f = dna_float_count(hc, hl, u_dim=u_dim, c_base_in=7, c_base_out=7, l_in=12, l_out=3, n_tail=7)
    c_in = 7 + int(u_dim)
    c_out = 7 + 2 * int(u_dim)
    cands: List[np.ndarray] = []
    for idx in range(popsize):
        wstd = (0.36, 0.48, 0.62)[idx % 3]
        g = init_decrutched_dna_v58(hc, hl, rng, weight_std=wstd, u_dim=u_dim)
        # Ensure hot high-plasticity stragglers (stressed_max_wL1_1k >= 15,000) under Dale dual channels
        if idx % 3 == 0:
            cw1_end = hc * c_in
            cw2_end = cw1_end + c_out * hc
            g[cw1_end + (2 * u_dim) * hc : cw1_end + (2 * u_dim + 1) * hc] -= 0.35
            g[cw2_end : exp_f - 7] *= 1.35
        cands.append(g.astype(np.float32))
    return np.stack(cands, axis=0)


def bench_gpu_speed_v58(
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
    pop_cold = np.stack([init_decrutched_dna_v58(16, 16, rng, weight_std=0.26, u_dim=u_dim) for _ in range(popsize)], axis=0)
    pop_stress = _build_stressed_straggler_pop_v58(16, 16, u_dim, popsize, rng)

    n_warm = 2
    n_rep = 6
    n_stress = 8
    stages_cycle = (1, 2, 5)
    gen_specs = []
    for k in range(n_warm + n_rep + n_stress):
        stg = stages_cycle[k % len(stages_cycle)]
        k_512 = 36 if stg == 1 else (16 if stg == 4 else 25)
        k_1k = 36 if stg == 1 else (24 if stg == 4 else 25)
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
        ROOT / "data" / "symbolic_ecology_v58.py",
        "SymbolicEcologyGeneratorV58",
        repo_root=REPO_ROOT,
    ) as prefetcher:
        it = prefetcher.iter_generation_triplets(gen_specs)
        for k in range(n_warm):
            _, tr_b, cf512_b, cf1k_b = next(it)
            stg = stages_cycle[k % len(stages_cycle)]
            r_w = eval_pop_on_batch_v58(libs["gpu"], pop_cold, 16, 16, n_max, n_init_hid, stg, 401010 + k, tr_b, use_gpu=True)
            top_w = np.argsort(-r_w["fitness"].mean(axis=1))[:12]
            eval_dual_pop_on_batch_gpu_v58(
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
                r_tr = eval_pop_on_batch_v58(libs["gpu"], pop_cold, 16, 16, n_max, n_init_hid, stg, 401110 + k, tr_b, use_gpu=True)
                t1 = time.perf_counter()
                top_k = np.argsort(-r_tr["fitness"].mean(axis=1))[:12]
                eval_dual_pop_on_batch_gpu_v58(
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
                r_tr = eval_pop_on_batch_v58(libs["gpu"], pop_stress, 16, 16, n_max, n_init_hid, stg, 401210 + k, tr_b, use_gpu=True)
                fit_s = r_tr["fitness"].mean(axis=1)
                wl_s = r_tr["weight_l1_delta"].mean(axis=1)
                top_fit = list(np.argsort(-fit_s)[:8])
                top_hot = [int(i) for i in np.argsort(-wl_s) if int(i) not in top_fit][:4]
                top_k = np.array(top_fit + top_hot, dtype=np.int64)
                _, r_1k_s = eval_dual_pop_on_batch_gpu_v58(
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
        f"  [GPU Supercritical Dual-Stream Speed v58 pop={popsize}x{b_screen}@{n_max} T={T} SM={n_sm}] "
        f"cold: screen={ms_scr:.1f}ms + dual_conf(12x{b_512}@{n_max} || 12x{b_1k}@1k)={ms_dual:.1f}ms = {ms_wall:.1f}ms (duty={duty:.1%}) | "
        f"STRESSED(max_wL1_1k={stressed_max_wl1_1k:.0f}): {ms_stress_wall:.1f}ms/gen (duty={stress_duty:.1%}, "
        f"power={pwr.mean_watts:.1f}W avg / {pwr.max_watts:.1f}W peak vs {idle_w:.1f}W idle)",
        flush=True,
    )
    return rep


def screen_primordial_soup_v58(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV58,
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
    soup_stds: Tuple[float, ...] = (0.20, 0.28, 0.36, 0.44),
    n_founders: int = 3,
    min_screen_food_gain: float = 3.0,
    min_conf_food_gain: float = 2.5,
    min_founder_l2: float = 1.5,
    min_active_hid: float = 2.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Stratified Active-Eating & Active-Cortex 32,768-genome pure zero-mean Gaussian primordial soup
    at N=512 (n_init_hid=400) on unified Stage 1 (L=1, K=36, T=2,200), stratified across 4 variance strata."""
    t0 = time.time()
    lib_ev = libs["gpu"] if use_gpu else libs["cpu32"]
    n_max_1k = 1024
    n_init_hid_1k = 896
    b_512 = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)
    b_1k = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)
    k_512 = 36 if stage == 1 else (16 if stage == 4 else 25)
    k_1k = 36 if stage == 1 else (24 if stage == 4 else 25)
    if stage == STAGE_LEGACY_V16:
        c_basal_s = 0.052
        t_alive_stone = min(T, int(math.ceil(100.0 / c_basal_s)))
        cum_net_stone = max(-100.0, -c_basal_s * float(T))
        stone_fit = cum_net_stone + 0.005 * float(t_alive_stone)
    else:
        stone_fit = 0.0
    above_stone_thr = stone_fit + 1.0

    rng_soup = np.random.default_rng(seed * 7717 + 4200)
    n_strata = len(soup_stds)
    assert soup_size % n_strata == 0, "soup_size must divide evenly by strata"
    per_stratum = soup_size // n_strata
    per_stratum_conf = 64 // n_strata
    assert per_stratum_conf * n_strata == 64, "64 confirmation slots must divide evenly by strata"
    chunk_sz = 504  # 6 x 84 SMs -> 504 * 4 = 2,016 blocks = 24 exact SM waves per chunk

    # Unrolled train soup & 4 rotating dual-scale confirmation batches
    soup_batches = [
        gen.generate_batch("train", B=4, T=T, stage=stage, arm=arm, seed=seed * 7717 + stage * 37 + 0 * 101 + ord(arm[0]), K=k_512, max_seq_len=1),
        gen.generate_batch("train", B=4, T=T, stage=stage, arm=arm, seed=seed * 7717 + stage * 37 + 1 * 101 + ord(arm[0]), K=k_512, max_seq_len=1),
        gen.generate_batch("train", B=4, T=T, stage=stage, arm=arm, seed=seed * 7717 + stage * 37 + 2 * 101 + ord(arm[0]), K=k_512, max_seq_len=1),
        gen.generate_batch("train", B=4, T=T, stage=stage, arm=arm, seed=seed * 7717 + stage * 37 + 3 * 101 + ord(arm[0]), K=k_512, max_seq_len=1),
    ]
    soup_cf512_list = [
        gen.generate_batch("train", B=b_512, T=T, stage=stage, arm=arm, seed=seed * 7753 + stage * 37 + 0 * 109 + ord(arm[0]), K=k_512, max_seq_len=1),
        gen.generate_batch("train", B=b_512, T=T, stage=stage, arm=arm, seed=seed * 7753 + stage * 37 + 1 * 109 + ord(arm[0]), K=k_512, max_seq_len=1),
        gen.generate_batch("train", B=b_512, T=T, stage=stage, arm=arm, seed=seed * 7753 + stage * 37 + 2 * 109 + ord(arm[0]), K=k_512, max_seq_len=1),
        gen.generate_batch("train", B=b_512, T=T, stage=stage, arm=arm, seed=seed * 7753 + stage * 37 + 3 * 109 + ord(arm[0]), K=k_512, max_seq_len=1),
    ]
    soup_cf1k_list = [
        gen.generate_batch("train", B=b_1k, T=T, stage=stage, arm=arm, seed=seed * 7753 + stage * 37 + 1024 + 0 * 109 + ord(arm[0]), K=k_1k, max_seq_len=1),
        gen.generate_batch("train", B=b_1k, T=T, stage=stage, arm=arm, seed=seed * 7753 + stage * 37 + 1024 + 1 * 109 + ord(arm[0]), K=k_1k, max_seq_len=1),
        gen.generate_batch("train", B=b_1k, T=T, stage=stage, arm=arm, seed=seed * 7753 + stage * 37 + 1024 + 2 * 109 + ord(arm[0]), K=k_1k, max_seq_len=1),
        gen.generate_batch("train", B=b_1k, T=T, stage=stage, arm=arm, seed=seed * 7753 + stage * 37 + 1024 + 3 * 109 + ord(arm[0]), K=k_1k, max_seq_len=1),
    ]

    top64_items: List[Tuple[float, float, np.ndarray, float]] = []
    n_above_stone = 0
    n_eating_screen_total = 0
    per_stratum_stats: Dict[str, Dict[str, Any]] = {}
    best_screen_overall = -1e9
    best_eating_screen_overall = -1e9

    for wstd in soup_stds:
        s_above = 0
        s_eating = 0
        s_best = -1e9
        s_best_eat = -1e9
        eat_cort_pool: List[Tuple[float, float, int, np.ndarray]] = []
        eat_pool: List[Tuple[float, float, int, np.ndarray]] = []
        all_pool: List[Tuple[float, float, int, np.ndarray]] = []
        done_s = 0
        c_idx = 0
        while done_s < per_stratum:
            cur_sz = min(chunk_sz, per_stratum - done_s)
            b_idx = c_idx % 4
            chunk = np.stack(
                [init_decrutched_dna_v58(hc, hl, rng_soup, weight_std=float(wstd), u_dim=u_dim) for _ in range(cur_sz)],
                axis=0,
            )
            r_ch = eval_pop_on_batch_v58(
                lib_ev, chunk, hc, hl, n_max, n_init_hid, stage,
                seed * 7723 + stage + b_idx, soup_batches[b_idx], use_gpu=use_gpu,
            )
            sc = r_ch["fitness"].mean(axis=1)
            fg = r_ch["total_food_gain"].mean(axis=1)
            ah = r_ch["mean_active_hid"].mean(axis=1)

            above_ch = int(np.sum(sc > above_stone_thr))
            eat_mask = fg >= min_screen_food_gain
            eat_cort_mask = eat_mask & (ah >= min_active_hid)
            eat_ch = int(np.sum(eat_mask))
            s_above += above_ch
            s_eating += eat_ch
            n_above_stone += above_ch
            n_eating_screen_total += eat_ch
            if float(sc.max()) > s_best:
                s_best = float(sc.max())
            if np.any(eat_cort_mask):
                ec_idx = np.where(eat_cort_mask)[0]
                ec_ord = ec_idx[np.argsort(-sc[ec_idx])[:per_stratum_conf]]
                for loc_i in ec_ord:
                    uid_local = done_s + int(loc_i)
                    eat_cort_pool.append((float(sc[loc_i]), float(fg[loc_i]), uid_local, chunk[loc_i].copy()))
            if eat_ch > 0:
                eat_idx = np.where(eat_mask)[0]
                eat_ord = eat_idx[np.argsort(-sc[eat_idx])[:per_stratum_conf]]
                if float(sc[eat_ord[0]]) > s_best_eat:
                    s_best_eat = float(sc[eat_ord[0]])
                for loc_i in eat_ord:
                    uid_local = done_s + int(loc_i)
                    eat_pool.append((float(sc[loc_i]), float(fg[loc_i]), uid_local, chunk[loc_i].copy()))
            for loc_i in np.argsort(-sc)[:per_stratum_conf]:
                uid_local = done_s + int(loc_i)
                all_pool.append((float(sc[loc_i]), float(fg[loc_i]), uid_local, chunk[loc_i].copy()))
            done_s += cur_sz
            c_idx += 1

        eat_cort_pool.sort(key=lambda x: -x[0])
        eat_pool.sort(key=lambda x: -x[0])
        all_pool.sort(key=lambda x: -x[0])
        chosen_s: List[Tuple[float, float, int, np.ndarray]] = list(eat_cort_pool[:per_stratum_conf])
        used_uids = {x[2] for x in chosen_s}
        for pool_fb in (eat_pool, all_pool):
            if len(chosen_s) >= per_stratum_conf:
                break
            for item in pool_fb:
                if item[2] not in used_uids:
                    chosen_s.append(item)
                    used_uids.add(item[2])
                    if len(chosen_s) == per_stratum_conf:
                        break
        n_eat_selected = int(sum(1 for x in chosen_s if x[1] >= min_screen_food_gain))
        for fit_v, fg_v, _, dna_v in chosen_s:
            top64_items.append((fit_v, fg_v, dna_v, float(wstd)))

        best_screen_overall = max(best_screen_overall, s_best)
        if s_best_eat > best_eating_screen_overall:
            best_eating_screen_overall = s_best_eat
        per_stratum_stats[f"{wstd:.2f}"] = {
            "weight_std": float(wstd),
            "n_genomes": int(per_stratum),
            "n_above_stone": int(s_above),
            "n_eating_screen": int(s_eating),
            "n_eating_selected_for_conf": int(n_eat_selected),
            "best_screen_fit": float(s_best),
            "best_eating_screen_fit": float(s_best_eat) if s_eating > 0 else None,
        }

    top64 = np.stack([x[2] for x in top64_items], axis=0)
    cand_scr_fits = [float(x[0]) for x in top64_items]
    cand_scr_fgs = [float(x[1]) for x in top64_items]
    cand_stds = [float(x[3]) for x in top64_items]
    top64_hist = {f"{w:.2f}": int(sum(1 for cs in cand_stds if abs(cs - w) < 1e-6)) for w in soup_stds}

    # Confirm all 64 (16x4) across 4 rotating dual-scale (N=512, N=1,024) B=14 batches (56 streams/scale)
    n_cands = len(top64)
    f512 = np.zeros(n_cands, dtype=np.float64)
    f1k = np.zeros(n_cands, dtype=np.float64)
    fg512 = np.zeros(n_cands, dtype=np.float64)
    fg1k = np.zeros(n_cands, dtype=np.float64)
    ah1k = np.zeros(n_cands, dtype=np.float64)
    n_rot = len(soup_cf512_list)

    for c_off in range(0, n_cands, 16):
        c_end = min(n_cands, c_off + 16)
        sub = top64[c_off:c_end]
        for r_idx in range(n_rot):
            if use_gpu:
                r512, r1k = eval_dual_pop_on_batch_gpu_v58(
                    lib_ev, sub, hc, hl, stage,
                    n_max, n_init_hid, seed * 7757 + stage + r_idx * 17, soup_cf512_list[r_idx],
                    n_max_1k, n_init_hid_1k, seed * 7757 + stage + 1024 + r_idx * 17, soup_cf1k_list[r_idx],
                )
            else:
                r512 = eval_pop_on_batch_v58(lib_ev, sub, hc, hl, n_max, n_init_hid, stage, seed * 7757 + stage + r_idx * 17, soup_cf512_list[r_idx], use_gpu=False)
                r1k = eval_pop_on_batch_v58(lib_ev, sub, hc, hl, n_max_1k, n_init_hid_1k, stage, seed * 7757 + stage + 1024 + r_idx * 17, soup_cf1k_list[r_idx], use_gpu=False)
            f512[c_off:c_end] += r512["fitness"].mean(axis=1) / float(n_rot)
            f1k[c_off:c_end] += r1k["fitness"].mean(axis=1) / float(n_rot)
            fg512[c_off:c_end] += r512["total_food_gain"].mean(axis=1) / float(n_rot)
            fg1k[c_off:c_end] += r1k["total_food_gain"].mean(axis=1) / float(n_rot)
            ah1k[c_off:c_end] += r1k["mean_active_hid"].mean(axis=1) / float(n_rot)

    f_joint = 0.50 * f512 + 0.50 * f1k
    fg_joint = 0.50 * fg512 + 0.50 * fg1k
    rank_score = f_joint

    # Select top `n_founders` confirmed eating + active-cortex founders (`fg_joint >= min_conf_food_gain` & `ah1k >= min_active_hid`,
    # preferring strictly positive `f_joint > 0.5` where uncalibrated chatterers score < 0)
    order_all = list(np.argsort(-rank_score))
    pos_eating_cort_order = [
        int(i) for i in order_all
        if f_joint[i] > 0.5 and fg_joint[i] >= min_conf_food_gain and ah1k[i] >= min_active_hid
    ]
    eating_cort_order = list(pos_eating_cort_order) + [
        int(i) for i in order_all
        if fg_joint[i] >= min_conf_food_gain and ah1k[i] >= min_active_hid and int(i) not in pos_eating_cort_order
    ]
    eating_order = list(eating_cort_order) + [
        int(i) for i in order_all if fg_joint[i] >= min_conf_food_gain and int(i) not in eating_cort_order
    ]
    if len(eating_order) < n_founders:
        rem = [int(i) for i in np.argsort(-fg_joint) if int(i) not in eating_order]
        eating_order.extend(rem[: n_founders - len(eating_order)])

    sel_indices: List[int] = [eating_order[0]]
    used_strata = {round(cand_stds[sel_indices[0]], 4)}
    while len(sel_indices) < n_founders:
        chosen_idx: Optional[int] = None
        for cand_i in eating_order:
            if cand_i in sel_indices:
                continue
            if round(cand_stds[cand_i], 4) in used_strata:
                continue
            min_d = min(float(np.linalg.norm(top64[cand_i] - top64[s])) for s in sel_indices)
            if min_d >= min_founder_l2:
                chosen_idx = cand_i
                break
        if chosen_idx is None:
            for cand_i in eating_order:
                if cand_i in sel_indices:
                    continue
                min_d = min(float(np.linalg.norm(top64[cand_i] - top64[s])) for s in sel_indices)
                if min_d >= min_founder_l2:
                    chosen_idx = cand_i
                    break
        if chosen_idx is None:
            for cand_i in eating_order:
                if cand_i not in sel_indices:
                    chosen_idx = cand_i
                    break
        if chosen_idx is None:
            break
        sel_indices.append(chosen_idx)
        used_strata.add(round(cand_stds[chosen_idx], 4))

    founders: List[Dict[str, Any]] = []
    founders_meta: List[Dict[str, Any]] = []
    for f_rank, idx_c in enumerate(sel_indices):
        min_l2 = (
            min(float(np.linalg.norm(top64[idx_c] - top64[sel_indices[j]])) for j in range(f_rank))
            if f_rank > 0 else 0.0
        )
        meta = {
            "founder_rank": int(f_rank),
            "conf_index": int(idx_c),
            "weight_std": float(cand_stds[idx_c]),
            "screen_fit": float(cand_scr_fits[idx_c]),
            "screen_food_gain": float(cand_scr_fgs[idx_c]),
            "conf_joint": float(f_joint[idx_c]),
            "conf_512": float(f512[idx_c]),
            "conf_1k": float(f1k[idx_c]),
            "conf_actH_1k": float(ah1k[idx_c]),
            "conf_food_gain": float(fg_joint[idx_c]),
            "conf_food_gain_512": float(fg512[idx_c]),
            "conf_food_gain_1k": float(fg1k[idx_c]),
            "min_l2_to_prev": round(min_l2, 3),
        }
        founders_meta.append(meta)
        founders.append({"dna": top64[idx_c].copy(), **meta})

    best_i = sel_indices[0]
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
        "min_screen_food_gain": float(min_screen_food_gain),
        "min_conf_food_gain": float(min_conf_food_gain),
        "min_active_hid": float(min_active_hid),
        "n_rotating_screen_batches": 4,
        "n_rotating_conf_batches": int(n_rot),
        "conf_streams_per_scale": int(n_rot * b_512),
        "top_k_confirmed": int(n_cands),
        "per_stratum": per_stratum_stats,
        "top64_stratum_hist": top64_hist,
        "n_eating_screen_total": int(n_eating_screen_total),
        "n_eating_conf": int(np.sum(fg_joint >= min_conf_food_gain)),
        "winning_soup_std": winning_std,
        "stone_fit": float(stone_fit),
        "above_stone_thr": float(above_stone_thr),
        "n_above_stone_screen": int(n_above_stone),
        "n_above_stone_conf": int(np.sum(f_joint > above_stone_thr)),
        "best_screen_fit": float(best_screen_overall),
        "best_eating_screen_fit": float(best_eating_screen_overall) if n_eating_screen_total > 0 else None,
        "best_conf_joint": float(f_joint[best_i]),
        "best_conf_512": float(f512[best_i]),
        "best_conf_1k": float(f1k[best_i]),
        "best_conf_food_gain": float(fg_joint[best_i]),
        "selected_founders": founders_meta,
        "wall_sec": wall,
    }
    strat_str = ", ".join(
        f"std={k}:eat={v['n_eating_screen']}(sel={v['n_eating_selected_for_conf']},max={v['best_screen_fit']:+.1f})"
        for k, v in per_stratum_stats.items()
    )
    f_str = " | ".join(
        f"F{m['founder_rank']}(std={m['weight_std']:.2f},j={m['conf_joint']:+.1f},fg={m['conf_food_gain']:.1f},actH={m['conf_actH_1k']:.1f},L2={m['min_l2_to_prev']:.2f})"
        for m in founders_meta
    )
    print(
        f"  [{soup_size//1024}k-Stratified-Eating-Soup v58 N={n_max} S{stage} T={T} seed={seed}] "
        f"eat=(scr={n_eating_screen_total}, conf={info['n_eating_conf']}/64) | "
        f"above({above_stone_thr:+.1f})=(scr={n_above_stone}, conf={info['n_above_stone_conf']}/64) | "
        f"conf56x2 top1={info['best_conf_joint']:+.2f}(fg={info['best_conf_food_gain']:.1f}) | {wall:.1f}s\n"
        f"    strata: {strat_str}\n"
        f"    founders: {f_str}",
        flush=True,
    )
    return founders, info


def evolve_phase_v58(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV58,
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
    max_seq_len: int = 3,
    gen_start: int = 0,
    total_gens_display: Optional[int] = None,
    val_every: int = 5,
    log_every_gen: bool = False,
    shared_val_hold: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None,
    resume_state: Optional[Dict[str, Any]] = None,
    return_state: bool = False,
    min_phase_gens: Optional[int] = None,
    mastery_hof: Optional[float] = None,
) -> Any:
    """Run up to `gens` generations of exact wave-aligned supercritical (512, 1024) GPU Sep-CMA-ES
    on matched K=36 (S0) / K=25 (S1..S5) with pure metabolic 0.50*fit_512 + 0.50*fit_1k fitness."""
    lib_ev = libs["gpu"] if use_gpu else libs["cpu32"]
    disp_total = int(total_gens_display) if total_gens_display is not None else (gen_start + gens)

    b_screen = 4
    n_max_1k = 1024
    n_init_hid_1k = 896
    k_512 = 36 if stage == 1 else (16 if stage == 4 else 25)
    k_1k = 36 if stage == 1 else (24 if stage == 4 else 25)
    b_512 = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)
    b_1k = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)

    if resume_state is not None:
        val_hold_512 = resume_state["val_hold_512"]
        val_hold_1k = resume_state["val_hold_1k"]
    elif shared_val_hold is not None:
        val_hold_512, val_hold_1k = shared_val_hold
    else:
        val_hold_512 = gen.generate_batch(
            "validation", B=b_512, T=T, stage=stage, arm=arm,
            seed=seed * 31 + stage * 701 + max_seq_len * 13, K=k_512,
            backward_mix=False, max_seq_len=max_seq_len,
        )
        val_hold_1k = gen.generate_batch(
            "validation", B=b_1k, T=T, stage=stage, arm=arm,
            seed=seed * 31 + stage * 701 + max_seq_len * 13 + 1024, K=k_1k,
            backward_mix=False, max_seq_len=max_seq_len,
        )

    def eval_multiscale_hof(dna_arr: np.ndarray):
        if use_gpu:
            r512, r1k = eval_dual_pop_on_batch_gpu_v58(
                lib_ev, dna_arr, hc, hl, stage,
                n_max, n_init_hid, seed * 71 + stage * 19, val_hold_512,
                n_max_1k, n_init_hid_1k, seed * 71 + stage * 19 + 1024, val_hold_1k,
            )
        else:
            r512 = eval_pop_on_batch_v58(lib_ev, dna_arr, hc, hl, n_max, n_init_hid, stage,
                                         seed * 71 + stage * 19, val_hold_512, use_gpu=False)
            r1k = eval_pop_on_batch_v58(lib_ev, dna_arr, hc, hl, n_max_1k, n_init_hid_1k, stage,
                                        seed * 71 + stage * 19 + 1024, val_hold_1k, use_gpu=False)
        f512 = r512["fitness"].mean(axis=1)
        f1k = r1k["fitness"].mean(axis=1)
        g1k = r1k["g_inh_final"].mean(axis=1)
        kdom = r1k["known_1hop_dom_sum"].sum(axis=1) / np.maximum(1.0, r1k["known_1hop_tot"].sum(axis=1))
        kacc = r1k["known_1hop_ok"].sum(axis=1) / np.maximum(1.0, r1k["known_1hop_tot"].sum(axis=1))
        ceacc = r1k["contact_echo_ok"].sum(axis=1) / np.maximum(1.0, r1k["contact_echo_tot"].sum(axis=1))
        awk = r1k["awake_final"].mean(axis=1)
        apop = r1k["apoptosis_total"].mean(axis=1)
        rho = r1k["rho_vocal"].mean(axis=1)
        masks_1k = r1k["active_muscles_mask"]
        actm = np.array([
            np.mean([bin(int(m) & 0xFF).count("1") for m in masks_1k[pi]])
            for pi in range(masks_1k.shape[0])
        ], dtype=np.float64)
        base_joint = 0.50 * f512 + 0.50 * f1k
        return base_joint, f512, f1k, g1k, actm, kdom, kacc, ceacc, awk, apop, rho

    if resume_state is not None:
        rng = resume_state["rng"]
        es = resume_state["es"]
        hof_fit = float(resume_state["hof_fit"])
        hof_val512 = float(resume_state["hof_val512"])
        hof_val1k = float(resume_state["hof_val1k"])
        hof_ginh1k = float(resume_state["hof_ginh1k"])
        hof_actm = float(resume_state.get("hof_actm", 0.0))
        hof_kdom = float(resume_state["hof_kdom"])
        hof_kacc = float(resume_state.get("hof_kacc", 0.0))
        hof_ceacc = float(resume_state.get("hof_ceacc", 0.0))
        hof_awk = float(resume_state["hof_awk"])
        hof_apop = float(resume_state["hof_apop"])
        hof_rho = float(resume_state.get("hof_rho", 0.0))
        hof_dna = resume_state["hof_dna"].copy()
        stall_stone_gens = int(resume_state["stall_stone_gens"])
        reanchors = int(resume_state["reanchors"])
        history: List[Dict[str, float]] = list(resume_state["history"])
    else:
        rng = np.random.default_rng(seed * 1009 + stage * 97 + seed_offset + ord(arm[0]))
        hof_j0, hof_512_0, hof_1k_0, hof_g1k_0, actm0, kdom0, kacc0, ceacc0, awk0, apop0, rho0 = eval_multiscale_hof(init_dna)
        hof_fit = float(hof_j0[0])
        hof_val512 = float(hof_512_0[0])
        hof_val1k = float(hof_1k_0[0])
        hof_ginh1k = float(hof_g1k_0[0])
        hof_actm = float(actm0[0])
        hof_kdom = float(kdom0[0])
        hof_kacc = float(kacc0[0])
        hof_ceacc = float(ceacc0[0])
        hof_awk = float(awk0[0])
        hof_apop = float(apop0[0])
        hof_rho = float(rho0[0])
        hof_dna = init_dna.copy()
        es = SepCMAES(init_dna, sigma_init=sigma_init, popsize=popsize)
        stall_stone_gens = 0
        reanchors = 0
        history = []

    t0 = time.time()
    own_prefetcher = prefetcher is None
    if own_prefetcher:
        prefetcher = AsyncBatchPrefetcher(
            ROOT / "data" / "symbolic_ecology_v58.py",
            "SymbolicEcologyGeneratorV58",
            repo_root=REPO_ROOT,
        )

    gens_executed_call = 0
    graduated_early = False
    mastery_achieved = False

    try:
        gen_specs = []
        for g_loc in range(gens):
            g = gen_start + g_loc
            g_seed = seed * 100003 + stage * 10007 + seed_offset * 1009 + g * 9173
            gen_specs.append((
                g,
                dict(split="train", B=b_screen, T=T, stage=stage, arm=arm, seed=g_seed, K=k_512, backward_mix=backward_mix, max_seq_len=max_seq_len),
                dict(split="train", B=b_512, T=T, stage=stage, arm=arm, seed=g_seed + 5003, K=k_512, backward_mix=backward_mix, max_seq_len=max_seq_len),
                dict(split="train", B=b_1k, T=T, stage=stage, arm=arm, seed=g_seed + 6007, K=k_1k, backward_mix=backward_mix, max_seq_len=max_seq_len),
            ))

        last_g = gen_start + gens - 1
        it_trip = prefetcher.iter_generation_triplets(gen_specs)
        try:
            for g, tr_batch, conf_batch_512, conf_batch_1k in it_trip:
                g_seed = seed * 100003 + stage * 10007 + seed_offset * 1009 + g * 9173
                pop, z = es.ask(rng)
                res_tr = eval_pop_on_batch_v58(lib_ev, pop, hc, hl, n_max, n_init_hid, stage, g_seed + 17, tr_batch, use_gpu=use_gpu)
                fit_screen = res_tr["fitness"].mean(axis=1)

                top_k = np.argsort(-fit_screen)[:12]
                if use_gpu:
                    res_conf_512, res_conf_1k = eval_dual_pop_on_batch_gpu_v58(
                        lib_ev, pop[top_k], hc, hl, stage,
                        n_max, n_init_hid, g_seed + 5021, conf_batch_512,
                        n_max_1k, n_init_hid_1k, g_seed + 6029, conf_batch_1k,
                    )
                else:
                    res_conf_512 = eval_pop_on_batch_v58(lib_ev, pop[top_k], hc, hl, n_max, n_init_hid, stage, g_seed + 5021, conf_batch_512, use_gpu=False)
                    res_conf_1k = eval_pop_on_batch_v58(lib_ev, pop[top_k], hc, hl, n_max_1k, n_init_hid_1k, stage, g_seed + 6029, conf_batch_1k, use_gpu=False)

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

                is_floor_check = (min_phase_gens is not None and g == (min_phase_gens - 1))
                if (g % val_every == 0) or (g == last_g) or is_floor_check or (float(fit_conf_joint.max()) > hof_fit + 10.0):
                    cand_check = np.vstack([pop[top5_conf], es.mean.astype(np.float32)[None, :]])
                    f_vals, f_512s, f_1ks, g_1ks, actms, kdoms, kaccs, ceaccs, awks, apops, rhos = eval_multiscale_hof(cand_check)
                    j_best = int(np.argmax(f_vals))
                    if float(f_vals[j_best]) > hof_fit + 0.5:
                        hof_fit = float(f_vals[j_best])
                        hof_val512 = float(f_512s[j_best])
                        hof_val1k = float(f_1ks[j_best])
                        hof_ginh1k = float(g_1ks[j_best])
                        hof_actm = float(actms[j_best])
                        hof_kdom = float(kdoms[j_best])
                        hof_kacc = float(kaccs[j_best])
                        hof_ceacc = float(ceaccs[j_best])
                        hof_awk = float(awks[j_best])
                        hof_apop = float(apops[j_best])
                        hof_rho = float(rhos[j_best])
                        hof_dna = cand_check[j_best].copy()

                # Pure-Metabolic Trust-Region Elitist Re-Anchoring (exact analytical SilentStone threshold)
                if stage == STAGE_LEGACY_V16:
                    c_basal_p = 0.052
                    t_alive_st = min(T, int(math.ceil(100.0 / c_basal_p)))
                    stone_fit_p = max(-100.0, -c_basal_p * float(T)) + 0.005 * float(t_alive_st)
                else:
                    stone_fit_p = 0.0
                stone_thresh = stone_fit_p + 0.4
                if hof_fit > stone_thresh and (int(np.sum(fit_screen > (stone_thresh - 0.15))) < 4 or float(np.max(fit_screen)) < hof_fit - 6.0):
                    stall_stone_gens += 1
                else:
                    stall_stone_gens = 0
                if stall_stone_gens >= 4:
                    es.mean = hof_dna.astype(np.float64).copy()
                    es.sigma = max(0.015, float(es.sigma) * 0.85)
                    stall_stone_gens = 0
                    reanchors += 1

                gens_executed_call += 1

                # Pure-Metabolic Mastery-Gated Early Graduation (hof_fit > mastery_hof ONLY; zero diagnostic feedback!)
                grad_hof = bool(mastery_hof is not None and hof_fit > float(mastery_hof))
                grad_now = bool(
                    min_phase_gens is not None
                    and g >= (min_phase_gens - 1)
                    and grad_hof
                )
                if grad_now:
                    mastery_achieved = True
                    if g < last_g:
                        graduated_early = True

                if log_every_gen or (g % 20 == 0) or (g == last_g) or grad_now:
                    history.append({
                        "gen": g, "screen_max": round(float(fit_screen.max()), 2),
                        "val_hof": round(hof_fit, 2), "val_512": round(hof_val512, 2),
                        "val_1k": round(hof_val1k, 2), "rho": round(hof_rho, 4),
                        "actm": round(hof_actm, 2), "ce_acc": round(hof_ceacc, 4),
                        "k1_dom": round(hof_kdom, 4), "k1_acc": round(hof_kacc, 4),
                        "awake_final_1k": round(hof_awk, 1), "apoptosis_total_1k": round(hof_apop, 1),
                        "sigma": round(float(es.sigma), 4), "reanchors": int(reanchors),
                    })
                if (g % 20 == 0) or (g == last_g) or grad_now or (log_every_gen and g in (0, 5, 10, 17)):
                    m_now = decode_morphogenesis_v58(hof_dna)
                    grad_lbl = f"{mastery_hof:+.1f}" if mastery_hof is not None else ""
                    grad_str = f" [GRADUATED EARLY {grad_lbl}]" if graduated_early else (
                        f" [MASTERY {grad_lbl}]" if grad_now else ""
                    )
                    print(
                        f"    [v58 {phase_tag} S{stage}(L<={max_seq_len}) seed={seed}] gen={g:3d}/{disp_total} | "
                        f"scr512={fit_screen.max():+7.1f} | c512={fit_conf_512.max():+7.1f} | c1k={fit_conf_1k.max():+7.1f} | "
                        f"HoF={hof_fit:+7.1f} (512={hof_val512:+6.1f}, 1k={hof_val1k:+6.1f}, rho={hof_rho:.3f}, g1k={hof_ginh1k:.2f}) | "
                        f"ce={hof_ceacc:.1%} | 1h_acc={hof_kacc:.1%}(dom={hof_kdom:.1%}) | awk1k={hof_awk:.0f}(apop={hof_apop:.0f}) | "
                        f"deep={m_now['deep_interior_frac_phi']:.1%} | sig={es.sigma:.3f} | re={reanchors} | {time.time()-t0:.1f}s{grad_str}",
                        flush=True,
                    )
                if grad_now:
                    break
        finally:
            it_trip.close()
    finally:
        if own_prefetcher and prefetcher is not None:
            prefetcher.close()

    total_phase_gens_exec = int(gen_start + gens_executed_call)
    info = {
        "stage": stage, "max_seq_len": int(max_seq_len),
        "gens": total_phase_gens_exec,
        "gens_executed": total_phase_gens_exec,
        "gens_executed_this_call": int(gens_executed_call),
        "min_phase_gens": int(min_phase_gens) if min_phase_gens is not None else None,
        "max_phase_gens": int(disp_total),
        "mastery_hof_target": float(mastery_hof) if mastery_hof is not None else None,
        "mastery_achieved": bool(
            mastery_achieved or (
                mastery_hof is not None and hof_fit > float(mastery_hof)
            )
        ),
        "graduated_early": bool(graduated_early),
        "skipped_unmastered_prereq": False,
        "sigma_init": float(sigma_init), "final_sigma": float(es.sigma), "backward_mix": backward_mix,
        "val_hof": hof_fit, "val_512_hof": hof_val512, "val_1k_hof": hof_val1k,
        "val_rho_vocal": hof_rho,
        "g_inh_1k_hof": hof_ginh1k,
        "val_active_muscles": hof_actm,
        "val_contact_echo_acc": hof_ceacc,
        "val_known_1hop_chord_dom": hof_kdom,
        "val_known_1hop_acc": hof_kacc,
        "val_awake_final_1k": hof_awk, "val_apoptosis_total_1k": hof_apop,
        "reanchors": int(reanchors),
        "morphogenesis": decode_morphogenesis_v58(hof_dna),
        "wall_sec": round(time.time() - t0, 2),
        "history": history,
    }
    if return_state:
        state = {
            "rng": rng,
            "es": es,
            "hof_dna": hof_dna.copy(),
            "hof_fit": hof_fit,
            "hof_val512": hof_val512,
            "hof_val1k": hof_val1k,
            "hof_ginh1k": hof_ginh1k,
            "hof_actm": hof_actm,
            "hof_ceacc": hof_ceacc,
            "hof_kdom": hof_kdom,
            "hof_kacc": hof_kacc,
            "hof_awk": hof_awk,
            "hof_apop": hof_apop,
            "hof_rho": hof_rho,
            "stall_stone_gens": stall_stone_gens,
            "reanchors": reanchors,
            "val_hold_512": val_hold_512,
            "val_hold_1k": val_hold_1k,
            "history": history,
            "wall_sec_prev": info["wall_sec"],
        }
        return hof_dna, info, state
    return hof_dna, info


def run_evolution_v58(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV58,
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
    """Execute 100% Pure Darwinian Zero-BPTT Supercritical v58 (Step A Unified Constant-Physics,
    Receptor-AGC, Full-Duplex, Backward-Inclusive Matched-Budget Graduation):
      1) Stratified Active-Eating + Active-Cortex 32,768-genome soup on unified Stage 1 (L=1, K=36, T=2,200)
      2) 3-Island x 18-gen Stage 1 (L=1) Sep-CMA-ES tournament (36 non-winning island gens)
      3) Matched-budget (exactly 375 main gens + 36 non-winning island gens = 411 total gens/seed):
         phase1_S1_L1 (<=115g) -> phase2a_S1_L2 (<=55g) -> phase2_S1 (<=65g) ->
         phase3_S2 (<=55g, backward_mix=True) -> phase4_S3 (<=45g, backward_mix=True) -> phase5_S5 (>=40g)."""
    t_run0 = time.time()
    TOTAL_MAIN_GENS = 375

    def _save_ckpt(ckpt_key: str, dna_arr: np.ndarray) -> None:
        bname = f"v58_seed{seed}_{ckpt_key}_H{hc}.bin"
        raw_b = dna_arr.astype(np.float32).tobytes()
        (out_dir / bname).write_bytes(raw_b)
        checkpoints[ckpt_key] = {
            "file": bname, "bytes": len(raw_b), "hc": hc, "hl": hl,
            "sha256": hashlib.sha256(raw_b).hexdigest(),
        }

    def _make_skipped_phase_log(
        stg: int, mseq: int, mastery_tgt: Optional[float],
        prereq_phase: str, prereq_val: float, prereq_thresh: float,
        carried_val: float, carried_from_stone: bool = False,
    ) -> Dict[str, Any]:
        return {
            "stage": int(stg),
            "max_seq_len": int(mseq),
            "gens": 0,
            "gens_executed": 0,
            "min_phase_gens": None,
            "max_phase_gens": 0,
            "mastery_hof_target": float(mastery_tgt) if mastery_tgt is not None else None,
            "mastery_achieved": False,
            "graduated_early": False,
            "skipped_unmastered_prereq": True,
            "prereq_failed_phase": prereq_phase,
            "prereq_val_hof": float(prereq_val),
            "prereq_threshold": float(prereq_thresh),
            "carried_phase2_S1_from_s2_stone_collapse": bool(carried_from_stone),
            "val_hof": float(carried_val),
            "wall_sec": 0.0,
            "history": [],
        }

    T_s0 = 1100
    founders, soup_info = screen_primordial_soup_v58(
        libs=libs, gen=gen, stage=0, arm=arm, seed=seed,
        hc=hc, hl=hl, u_dim=u_dim, T=T_s0, n_max=n_max, n_init_hid=n_init_hid,
        use_gpu=use_gpu, n_sm=n_sm, soup_size=32768, soup_stds=(0.20, 0.28, 0.36, 0.44),
        n_founders=3, min_screen_food_gain=3.0, min_conf_food_gain=2.5, min_founder_l2=1.5,
        min_active_hid=1.0,
    )

    b_512 = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)
    b_1k = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)
    s0_val_512 = gen.generate_batch(
        "validation", B=b_512, T=T_s0, stage=0, arm=arm,
        seed=seed * 31 + 0 * 701 + 1 * 13, K=25, backward_mix=False, max_seq_len=1,
    )
    s0_val_1k = gen.generate_batch(
        "validation", B=b_1k, T=T_s0, stage=0, arm=arm,
        seed=seed * 31 + 0 * 701 + 1 * 13 + 1024, K=25, backward_mix=False, max_seq_len=1,
    )

    phases_log: Dict[str, Any] = {}
    checkpoints: Dict[str, Any] = {}
    phase1_s1_l1_dna: Optional[np.ndarray] = None
    phase2_s1_dna: Optional[np.ndarray] = None

    with AsyncBatchPrefetcher(
        ROOT / "data" / "symbolic_ecology_v58.py",
        "SymbolicEcologyGeneratorV58",
        repo_root=REPO_ROOT,
    ) as prefetcher:
        # 3-Island x 18-Gen Biome-0 (stage=0, T=680) Tournament under constant physics
        island_gens = 18
        island_results: List[Dict[str, Any]] = []
        island_states: List[Dict[str, Any]] = []
        island_offsets: List[int] = []
        t_tourney0 = time.time()
        for isl_idx, f_item in enumerate(founders):
            isl_soff = 100 + isl_idx * 17
            isl_dna, isl_info, isl_state = evolve_phase_v58(
                libs=libs, gen=gen, stage=0, arm=arm, seed=seed,
                init_dna=f_item["dna"], hc=hc, hl=hl, gens=island_gens, popsize=popsize,
                T=T_s0, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
                sigma_init=0.13, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
                phase_tag=f"island{isl_idx}_S0a", seed_offset=isl_soff,
                backward_mix=False, max_seq_len=1,
                gen_start=0, total_gens_display=island_gens,
                val_every=1, log_every_gen=True,
                shared_val_hold=(s0_val_512, s0_val_1k),
                return_state=True,
            )
            island_states.append(isl_state)
            island_offsets.append(isl_soff)
            island_results.append({
                "island": int(isl_idx),
                "founder_std": float(f_item["weight_std"]),
                "founder_conf_joint": float(f_item["conf_joint"]),
                "founder_conf_food_gain": float(f_item["conf_food_gain"]),
                "final_val_hof": float(isl_info["val_hof"]),
                "val_512_hof": float(isl_info["val_512_hof"]),
                "val_1k_hof": float(isl_info["val_1k_hof"]),
                "val_contact_echo_acc": float(isl_info["val_contact_echo_acc"]),
                "val_known_1hop_acc": float(isl_info["val_known_1hop_acc"]),
                "val_active_muscles": float(isl_info["val_active_muscles"]),
                "final_sigma": float(isl_info["final_sigma"]),
                "reanchors": int(isl_info["reanchors"]),
                "wall_sec": float(isl_info["wall_sec"]),
                "val_hof_by_gen": [float(h["val_hof"]) for h in isl_info["history"]],
            })

        win_idx = int(np.argmax([r["final_val_hof"] for r in island_results]))
        win_state = island_states[win_idx]
        win_soff = island_offsets[win_idx]
        soup_info["island_tournament"] = {
            "n_islands": len(island_results),
            "gens_per_island": int(island_gens),
            "extra_non_winning_gens": int((len(island_results) - 1) * island_gens),
            "winner_island": int(win_idx),
            "winner_founder_std": float(island_results[win_idx]["founder_std"]),
            "winner_val_hof": float(island_results[win_idx]["final_val_hof"]),
            "wall_sec": round(time.time() - t_tourney0, 2),
            "islands": island_results,
        }
        isl_summary = " | ".join(
            f"isl{r['island']}(std={r['founder_std']:.2f},ce={r['val_contact_echo_acc']:.0%}):HoF={r['final_val_hof']:+.1f}"
            for r in island_results
        )
        print(
            f"  [3-Island Biome-0 (S0, T=680) Tournament v58 seed={seed}] WINNER=island{win_idx} "
            f"(HoF={island_results[win_idx]['final_val_hof']:+.2f}, sig={island_results[win_idx]['final_sigma']:.3f}) | "
            f"{isl_summary} | {soup_info['island_tournament']['wall_sec']:.1f}s",
            flush=True,
        )

        # Phase 0a (Biome 0 Coarse, stage=0, T=680, sigma_init=0.13): Continue winning island up to 50g total
        p0a_min_gens = 30
        p0a_max_gens = 50
        curr_dna, p0a_info = evolve_phase_v58(
            libs=libs, gen=gen, stage=0, arm=arm, seed=seed,
            init_dna=win_state["hof_dna"], hc=hc, hl=hl, gens=p0a_max_gens - island_gens, popsize=popsize,
            T=T_s0, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
            sigma_init=0.13, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
            phase_tag="phase0a_S0_coarse", seed_offset=win_soff,
            backward_mix=False, max_seq_len=1,
            gen_start=island_gens, total_gens_display=p0a_max_gens,
            val_every=5, min_phase_gens=p0a_min_gens, mastery_hof=140.0,
            resume_state=win_state, return_state=False,
        )
        p0a_info["wall_sec"] = round(float(p0a_info["wall_sec"]) + float(win_state["wall_sec_prev"]), 2)
        p0a_info["winner_island"] = int(win_idx)
        phases_log["phase0a_S0_coarse"] = p0a_info
        main_gens_used = int(p0a_info["gens_executed"])
        _save_ckpt("phase0a_S0_coarse", curr_dna)

        # Phase 0b (Biome 0 Fine, stage=0, T=680, sigma_init=0.04): Sharpen lateral inhibition & flip unrewarded dw>0
        p0b_min_gens = 30
        p0b_max_gens = 50
        rem_p0b = TOTAL_MAIN_GENS - main_gens_used
        p0b_alloc = max(p0b_min_gens, min(p0b_max_gens, rem_p0b - (50 + 30 + 30 + 30 + 25 + 35)))
        curr_dna, p0b_info = evolve_phase_v58(
            libs=libs, gen=gen, stage=0, arm=arm, seed=seed,
            init_dna=curr_dna, hc=hc, hl=hl, gens=p0b_alloc, popsize=popsize,
            T=T_s0, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
            sigma_init=0.04, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
            phase_tag="phase0b_S0_fine", seed_offset=160,
            backward_mix=False, max_seq_len=1,
            val_every=5, min_phase_gens=p0b_min_gens, mastery_hof=215.0,
            shared_val_hold=(s0_val_512, s0_val_1k),
            return_state=False,
        )
        p0b_info["budget_rem_before"] = int(rem_p0b)
        p0b_info["budget_alloc_max"] = int(p0b_alloc)
        phases_log["phase0b_S0_fine"] = p0b_info
        main_gens_used += int(p0b_info["gens_executed"])
        _save_ckpt("phase0b_S0_fine", curr_dna)
        _save_ckpt("phase0_S0", curr_dna)

        # Phase 1 (Stage 1 L=1, K=36, T=2200, backward_mix=True [25% S0 + 75% S1], sigma_init=0.035):
        p1_min_gens = 50
        p1_max_gens = 85
        rem_p1 = TOTAL_MAIN_GENS - main_gens_used
        p1_alloc = max(p1_min_gens, min(p1_max_gens, rem_p1 - (30 + 30 + 30 + 25 + 35)))
        curr_dna, p1_info = evolve_phase_v58(
            libs=libs, gen=gen, stage=1, arm=arm, seed=seed,
            init_dna=curr_dna, hc=hc, hl=hl, gens=p1_alloc, popsize=popsize,
            T=T, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
            sigma_init=0.035, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
            phase_tag="phase1_S1_L1", seed_offset=200,
            backward_mix=True, max_seq_len=1,
            val_every=5, min_phase_gens=p1_min_gens, mastery_hof=180.0,
            return_state=False,
        )
        p1_info["budget_rem_before"] = int(rem_p1)
        p1_info["budget_alloc_max"] = int(p1_alloc)
        phases_log["phase1_S1_L1"] = p1_info
        main_gens_used += int(p1_info["gens_executed"])
        _save_ckpt("phase1_S1_L1", curr_dna)
        _save_ckpt("phase1_S0", curr_dna)
        phase1_s1_l1_dna = curr_dna.copy()

        # Downstream Curriculum Ladder (F_Darwin scale; total_main_gens_used == 375 exact!):
        s1_ladder = [
            ("phase2a_S1_L2", "phase2a_S1_L2", 1, 2, 30, 50, 260.0, 0.024, 220, True, 30 + 30 + 25 + 35),
            ("phase2c_S1",    "phase2_S1",     1, 3, 30, 60, 240.0, 0.022, 230, True, 30 + 25 + 35),
        ]
        s1_state: Optional[Dict[str, Any]] = None
        p2_info: Optional[Dict[str, Any]] = None
        for pname, ckpt_key, stg, mseq, min_g, max_g, m_hof, psig, soff, bmix, ds_floor in s1_ladder:
            rem_main = TOTAL_MAIN_GENS - main_gens_used
            alloc_max = max(min_g, min(max_g, rem_main - ds_floor))
            need_state = (pname == "phase2c_S1")
            res_p = evolve_phase_v58(
                libs=libs, gen=gen, stage=stg, arm=arm, seed=seed,
                init_dna=curr_dna, hc=hc, hl=hl, gens=alloc_max, popsize=popsize,
                T=T, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
                sigma_init=psig, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
                phase_tag=pname, seed_offset=soff, backward_mix=bmix, max_seq_len=mseq,
                val_every=5, min_phase_gens=min_g, mastery_hof=m_hof,
                return_state=need_state,
            )
            if need_state:
                curr_dna, pinfo, s1_state = res_p
                p2_info = pinfo
            else:
                curr_dna, pinfo = res_p
            pinfo["budget_rem_before"] = int(rem_main)
            pinfo["budget_alloc_max"] = int(alloc_max)
            phases_log[pname] = pinfo
            main_gens_used += int(pinfo["gens_executed"])
            _save_ckpt(ckpt_key, curr_dna)
            if ckpt_key == "phase2_S1":
                phase2_s1_dna = curr_dna.copy()

        assert p2_info is not None and s1_state is not None and phase2_s1_dna is not None

        # Prerequisite Survival Gate 1 (phase2_S1 -> phase3_S2): require phase2_S1 val_hof >= +110.0 (F_Darwin)
        S2_PREREQ_HOF = 110.0
        S3_PREREQ_HOF = 60.0
        S2_STONE_FLOOR = 1.0

        if float(p2_info["val_hof"]) < S2_PREREQ_HOF:
            rem_main = TOTAL_MAIN_GENS - main_gens_used
            p2_init_gens = int(p2_info["gens_executed"])
            p2_init_hof = float(p2_info["val_hof"])
            print(
                f"  [Prereq Survival Gate v58 seed={seed}] phase2_S1 val_hof={p2_init_hof:+.2f} < {S2_PREREQ_HOF:+.1f} -> "
                f"allocating remaining {rem_main} main gens to continuing phase2_S1 mastery (skipping S2/S3/S5 suicide)!",
                flush=True,
            )
            if rem_main > 0:
                curr_dna, p2_cont = evolve_phase_v58(
                    libs=libs, gen=gen, stage=1, arm=arm, seed=seed,
                    init_dna=curr_dna, hc=hc, hl=hl, gens=rem_main, popsize=popsize,
                    T=T, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
                    sigma_init=0.018, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
                    phase_tag="phase2c_S1_cont", seed_offset=230, backward_mix=True, max_seq_len=3,
                    gen_start=p2_init_gens, total_gens_display=p2_init_gens + rem_main,
                    val_every=5, resume_state=s1_state, return_state=False,
                    min_phase_gens=None, mastery_hof=None,
                )
                p2_cont["wall_sec"] = round(float(p2_cont["wall_sec"]) + float(s1_state["wall_sec_prev"]), 2)
                p2_cont["mastery_hof_target"] = 240.0
                p2_cont["mastery_achieved"] = bool(float(p2_cont["val_hof"]) >= 240.0)
                p2_cont["graduated_early"] = False
                p2_cont["continued_on_unmastered_prereq"] = True
                p2_cont["initial_gens_before_prereq_cont"] = p2_init_gens
                p2_cont["initial_val_hof_before_prereq_cont"] = p2_init_hof
                p2_cont["extra_prereq_gens"] = int(p2_cont["gens_executed_this_call"])
                p2_cont["prereq_threshold_for_S2"] = S2_PREREQ_HOF
                main_gens_used += int(p2_cont["gens_executed_this_call"])
                phases_log["phase2c_S1"] = p2_cont
                _save_ckpt("phase2_S1", curr_dna)
                phase2_s1_dna = curr_dna.copy()

            carried_val = float(phases_log["phase2c_S1"]["val_hof"])
            for sp_name, sp_ckpt, sp_stg, sp_mseq, sp_mtgt in (
                ("phase3_S2", "phase3_S2", 2, 2, 120.0),
                ("phase4_S3", "phase4_S3", 3, 2, 160.0),
                ("phase5_S5", "phase5_S5", 5, 3, None),
            ):
                _save_ckpt(sp_ckpt, curr_dna)
                phases_log[sp_name] = _make_skipped_phase_log(
                    sp_stg, sp_mseq, sp_mtgt, "phase2_S1", p2_init_hof, S2_PREREQ_HOF, carried_val,
                )
        else:
            # Enter phase3_S2 (min=30, max=50, mastery=+20.0, sig=0.022, bmix=True)
            rem_main = TOTAL_MAIN_GENS - main_gens_used
            s2_alloc_max = max(30, min(50, rem_main - (25 + 35)))
            curr_dna, p3_info, s2_state = evolve_phase_v58(
                libs=libs, gen=gen, stage=2, arm=arm, seed=seed,
                init_dna=curr_dna, hc=hc, hl=hl, gens=s2_alloc_max, popsize=popsize,
                T=T, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
                sigma_init=0.022, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
                phase_tag="phase3_S2", seed_offset=300, backward_mix=True, max_seq_len=2,
                val_every=5, min_phase_gens=30, mastery_hof=120.0,
                return_state=True,
            )
            p3_info["budget_rem_before"] = int(rem_main)
            p3_info["budget_alloc_max"] = int(s2_alloc_max)
            phases_log["phase3_S2"] = p3_info
            main_gens_used += int(p3_info["gens_executed"])
            _save_ckpt("phase3_S2", curr_dna)

            # Prerequisite Survival Gate 2 (phase3_S2 -> phase4_S3): require phase3_S2 val_hof >= -45.0
            p3_init_hof = float(p3_info["val_hof"])
            if p3_init_hof <= S2_STONE_FLOOR:
                rem_main = TOTAL_MAIN_GENS - main_gens_used
                print(
                    f"  [Prereq Survival Gate v58 seed={seed}] phase3_S2 collapsed to Silent Stone ({p3_init_hof:+.2f} <= {S2_STONE_FLOOR:+.1f}) -> "
                    f"carrying phase2_S1 live champion and spending remaining {rem_main} main gens on S1 refinement!",
                    flush=True,
                )
                phases_log["phase3_S2"]["collapsed_to_silent_stone"] = True
                phases_log["phase3_S2"]["carried_phase2_S1_champion"] = True
                curr_dna = phase2_s1_dna.copy()
                if rem_main > 0:
                    p2_used_prev = int(phases_log["phase2c_S1"]["gens_executed"])
                    curr_dna, p3_fb = evolve_phase_v58(
                        libs=libs, gen=gen, stage=1, arm=arm, seed=seed,
                        init_dna=curr_dna, hc=hc, hl=hl, gens=rem_main, popsize=popsize,
                        T=T, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
                        sigma_init=0.018, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
                        phase_tag="phase3_S2_stone_fallback_S1", seed_offset=230, backward_mix=True, max_seq_len=3,
                        gen_start=p2_used_prev, total_gens_display=p2_used_prev + rem_main,
                        val_every=5, resume_state=s1_state, return_state=False,
                        min_phase_gens=None, mastery_hof=None,
                    )
                    p3_fb["gens_executed"] = int(p3_fb["gens_executed_this_call"])
                    p3_fb["gens"] = int(p3_fb["gens_executed_this_call"])
                    p3_fb["carried_phase2_S1_from_s2_stone_collapse"] = True
                    main_gens_used += int(p3_fb["gens_executed_this_call"])
                    phases_log["phase3_S2_stone_fallback_S1"] = p3_fb
                    carried_val = float(p3_fb["val_hof"])
                else:
                    carried_val = float(phases_log["phase2c_S1"]["val_hof"])
                for sp_name, sp_ckpt, sp_stg, sp_mseq, sp_mtgt in (
                    ("phase4_S3", "phase4_S3", 3, 2, 60.0),
                    ("phase5_S5", "phase5_S5", 5, 3, None),
                ):
                    _save_ckpt(sp_ckpt, curr_dna)
                    phases_log[sp_name] = _make_skipped_phase_log(
                        sp_stg, sp_mseq, sp_mtgt, "phase3_S2", p3_init_hof, S3_PREREQ_HOF,
                        carried_val, carried_from_stone=True,
                    )
            elif p3_init_hof < S3_PREREQ_HOF:
                rem_main = TOTAL_MAIN_GENS - main_gens_used
                p3_init_gens = int(p3_info["gens_executed"])
                print(
                    f"  [Prereq Survival Gate v58 seed={seed}] phase3_S2 val_hof={p3_init_hof:+.2f} < {S3_PREREQ_HOF:+.1f} (alive) -> "
                    f"allocating remaining {rem_main} main gens to finishing phase3_S2 (skipping S3/S5)!",
                    flush=True,
                )
                carried_stone = False
                if rem_main > 0:
                    curr_dna, p3_cont = evolve_phase_v58(
                        libs=libs, gen=gen, stage=2, arm=arm, seed=seed,
                        init_dna=curr_dna, hc=hc, hl=hl, gens=rem_main, popsize=popsize,
                        T=T, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
                        sigma_init=0.016, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
                        phase_tag="phase3_S2_cont", seed_offset=300, backward_mix=True, max_seq_len=2,
                        gen_start=p3_init_gens, total_gens_display=p3_init_gens + rem_main,
                        val_every=5, resume_state=s2_state, return_state=False,
                        min_phase_gens=None, mastery_hof=None,
                    )
                    p3_cont["wall_sec"] = round(float(p3_cont["wall_sec"]) + float(s2_state["wall_sec_prev"]), 2)
                    p3_cont["mastery_hof_target"] = 120.0
                    p3_cont["mastery_achieved"] = bool(float(p3_cont["val_hof"]) >= 120.0)
                    p3_cont["graduated_early"] = False
                    p3_cont["continued_on_unmastered_prereq"] = True
                    p3_cont["initial_gens_before_prereq_cont"] = p3_init_gens
                    p3_cont["initial_val_hof_before_prereq_cont"] = p3_init_hof
                    p3_cont["extra_prereq_gens"] = int(p3_cont["gens_executed_this_call"])
                    p3_cont["prereq_threshold_for_S3"] = S3_PREREQ_HOF
                    main_gens_used += int(p3_cont["gens_executed_this_call"])
                    if float(p3_cont["val_hof"]) <= S2_STONE_FLOOR:
                        curr_dna = phase2_s1_dna.copy()
                        p3_cont["collapsed_to_silent_stone"] = True
                        p3_cont["carried_phase2_S1_champion"] = True
                        carried_stone = True
                    phases_log["phase3_S2"] = p3_cont
                    _save_ckpt("phase3_S2", curr_dna)

                carried_val = float(phases_log["phase3_S2"]["val_hof"])
                for sp_name, sp_ckpt, sp_stg, sp_mseq, sp_mtgt in (
                    ("phase4_S3", "phase4_S3", 3, 2, 60.0),
                    ("phase5_S5", "phase5_S5", 5, 3, None),
                ):
                    _save_ckpt(sp_ckpt, curr_dna)
                    phases_log[sp_name] = _make_skipped_phase_log(
                        sp_stg, sp_mseq, sp_mtgt, "phase3_S2", p3_init_hof, S3_PREREQ_HOF,
                        carried_val, carried_from_stone=carried_stone,
                    )
            else:
                # Enter phase4_S3 (min=25, max=40, mastery=+60.0, sig=0.018, bmix=True)
                rem_main = TOTAL_MAIN_GENS - main_gens_used
                s3_alloc_max = max(25, min(40, rem_main - 35))
                curr_dna, p4_info = evolve_phase_v58(
                    libs=libs, gen=gen, stage=3, arm=arm, seed=seed,
                    init_dna=curr_dna, hc=hc, hl=hl, gens=s3_alloc_max, popsize=popsize,
                    T=T, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
                    sigma_init=0.018, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
                    phase_tag="phase4_S3", seed_offset=400, backward_mix=True, max_seq_len=2,
                    val_every=5, min_phase_gens=25, mastery_hof=160.0,
                    return_state=False,
                )
                p4_info["budget_rem_before"] = int(rem_main)
                p4_info["budget_alloc_max"] = int(s3_alloc_max)
                phases_log["phase4_S3"] = p4_info
                main_gens_used += int(p4_info["gens_executed"])
                _save_ckpt("phase4_S3", curr_dna)

                # Enter phase5_S5 (runs ALL remaining gens >= 40 so total_main_gens_used == 375 exactly)
                rem_s5 = TOTAL_MAIN_GENS - main_gens_used
                assert rem_s5 >= 1, f"No remaining main gens for phase5_S5 (used={main_gens_used})"
                curr_dna, p5_info = evolve_phase_v58(
                    libs=libs, gen=gen, stage=5, arm=arm, seed=seed,
                    init_dna=curr_dna, hc=hc, hl=hl, gens=rem_s5, popsize=popsize,
                    T=T, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
                    sigma_init=0.018, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
                    phase_tag="phase5_S5", seed_offset=500, backward_mix=False, max_seq_len=3,
                    val_every=5, min_phase_gens=None, mastery_hof=None,
                    return_state=False,
                )
                p5_info["budget_rem_before"] = int(rem_s5)
                p5_info["budget_alloc_max"] = int(rem_s5)
                phases_log["phase5_S5"] = p5_info
                main_gens_used += int(p5_info["gens_executed"])
                _save_ckpt("phase5_S5", curr_dna)

    sum_phase_gens = sum(int(p["gens_executed"]) for p in phases_log.values())
    assert main_gens_used == TOTAL_MAIN_GENS, f"total_main_gens_used={main_gens_used} != {TOTAL_MAIN_GENS}"
    assert sum_phase_gens == TOTAL_MAIN_GENS, f"sum(phase.gens_executed)={sum_phase_gens} != {TOTAL_MAIN_GENS}"

    budget_summary = " | ".join(
        f"{k}:{v['gens_executed']}g"
        + ("*" if v.get("graduated_early") else "")
        + ("(skip)" if v.get("skipped_unmastered_prereq") else "")
        for k, v in phases_log.items()
    )
    print(
        f"  [Matched-Budget Graduation Summary v58 seed={seed}] total_main_gens_used={main_gens_used}/{TOTAL_MAIN_GENS} | {budget_summary}",
        flush=True,
    )

    final_name = f"v58_seed{seed}_final_H{hc}.bin"
    raw_final = curr_dna.astype(np.float32).tobytes()
    (out_dir / final_name).write_bytes(raw_final)

    assert phase1_s1_l1_dna is not None and phase2_s1_dna is not None
    print(f"  === Running Blind FP64 (B=64, N=512 & N=1024 S1_L1 & S1_full + zc + diag + width) on phase1_S1_L1 (seed={seed}) ===", flush=True)
    blind_quick_s1_l1 = eval_champion_quick_s1_l1_v58(
        libs=libs, gen=gen, dna=phase1_s1_l1_dna, hc=hc, hl=hl, seed=seed, arm=arm,
        n_max=n_max, n_init_hid=n_init_hid, T=T, n_streams=64, threads=12,
        tag="phase1_S1_L1",
    )

    print(f"  === Running Full Supercritical Blind FP64 Battery (B=64, N=512 & N=1024 + K=25 Sweep) on phase2_S1 (seed={seed}) ===", flush=True)
    blind_bat_s1 = eval_champion_blind_battery_v58(
        libs=libs, gen=gen, dna=phase2_s1_dna, hc=hc, hl=hl, seed=seed, arm=arm,
        n_max=n_max, n_init_hid=n_init_hid, T=T, n_streams=64, threads=12,
        tag="phase2_S1",
    )

    print(f"  === Running Full Supercritical Blind FP64 Battery (B=64, N=512 & N=1024 + K=25 Sweep) on phase5_S5 (seed={seed}) ===", flush=True)
    blind_bat_s5 = eval_champion_blind_battery_v58(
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
    main_gens = int(main_gens_used)
    assert main_gens == TOTAL_MAIN_GENS, f"total_main_gens_used={main_gens} != {TOTAL_MAIN_GENS}"
    extra_island_gens = int(soup_info["island_tournament"]["extra_non_winning_gens"])

    rep = {
        "version": "StreamLM v58",
        "seed": seed,
        "arm": arm,
        "u_dim": u_dim,
        "n_evol_rungs": [int(n_max), 1024],
        "n_init_hid_rungs": [int(n_init_hid), 896],
        "main_gens": int(main_gens),
        "total_main_gens_used": int(main_gens),
        "extra_island_gens": int(extra_island_gens),
        "total_gens": int(main_gens + extra_island_gens),
        "popsize": popsize,
        "stage_a_steps": 0,
        "init_source": soup_info,
        "phases": phases_log,
        "checkpoints": checkpoints,
        "phase1_S1_L1_champion": checkpoints["phase1_S1_L1"],
        "phase2_S1_champion": checkpoints["phase2_S1"],
        "final_champion": {
            "file": final_name, "bytes": len(raw_final), "hc": hc, "hl": hl,
            "sha256": hashlib.sha256(raw_final).hexdigest(),
        },
        "blind_quick_phase1_S1_L1": blind_quick_s1_l1,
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
        f"[StreamLM v58 seed={seed} COMPLETE in {rep['total_wall_sec']:.1f}s] "
        f"germinated_1k=(S1:{germ_s1}, S5:{germ_s5}) | takeoff=(S1:{blind_bat_s1['takeoff_passed']}, S5:{blind_bat_s5['takeoff_passed']}) | "
        f"saved {rep_path.name}",
        flush=True,
    )
    return rep


def _write_v58_perf_receipt(
    speed: Dict[str, float],
    n_sm: int,
    stage_a_steps_per_seed: int = 0,
    stage_b_gens_per_seed: int = 411,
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


def run_step0_unclamped_probe_v58(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV58,
    seed: int = 101,
    arm: str = "C",
    hc: int = 16,
    hl: int = 16,
    u_dim: int = 4,
    popsize: int = 84,
    n_max: int = 512,
    n_init_hid: int = 400,
    use_gpu: bool = True,
    n_sm: int = 84,
) -> Dict[str, Any]:
    """Step-0 2-Arm Strong-Inference Probe (Arm 1 Zero-BPTT vs Arm 2 Supercritical N=512 Pure-S0 Compiled STE Stage-A):
      * Arm 1: 32k soup on Quiet-Room S0(T=1,100, qb=140) -> 60g S0a_coarse(sig=0.13) -> 60g S0b_fine(sig=0.04)
               -> 85g S1_forage(L=1, T=2200, bmix=True, sig=0.035) -> blind FP64 (N=48, 512, 1024)
      * Arm 2: Supercritical N=512 Pure-S0 Compiled STE Stage-A (6x6 zygote screen + 88 steps 100% S0 on T=340, qb=64, N=512, lr=5.0e-4)
               -> 60g S0a_refine(T=1,100, sig=0.045) -> 60g S0b_fine(T=1,100, sig=0.022)
               -> 85g S1_forage(L=1, T=2200, bmix=True, sig=0.024)
               -> blind FP64 (N=48, 512, 1024) + tick-level O(8) trace (t=140 quiet air vs T)."""
    from experiments.meta_warmup_v58 import run_fast_stage_a_arm2_v58

    t0 = time.time()
    T_s0 = 1100
    print(
        f"[Step-0 2-Arm Strong-Inference v58] seed={seed} | Arm 1 (Zero-BPTT: 32k soup S0 T={T_s0} qb=140 -> 60g+60g -> 85g S1) "
        f"vs Arm 2 (Supercritical N=512 Pure-S0 STE Stage-A 6x6+88 T=340 qb=64 lr=5.0e-4 -> 60g S0a -> 60g S0b -> 85g S1) -> blind FP64 (N=48, 512, 1024)",
        flush=True,
    )
    lib64 = libs["cpu64"]
    b_s0 = gen.generate_batch("test", B=32, T=T_s0, stage=0, arm=arm, seed=918000 + seed, K=25, backward_mix=False, max_seq_len=1)
    b_t140 = gen.generate_batch("test", B=8, T=140, stage=0, arm=arm, seed=918000 + seed, K=25, quiet_birth_ticks=140, backward_mix=False, max_seq_len=1)
    b_s1 = gen.generate_batch("test", B=32, T=2200, stage=1, arm=arm, seed=919000 + seed, K=36, backward_mix=False, max_seq_len=1)
    b_v16 = gen.generate_batch("test", B=16, T=3200, stage=STAGE_LEGACY_V16, arm=arm, seed=962500 + seed, K=48, backward_mix=False, max_seq_len=1)

    def _eval_blind_tri(dna_arr: np.ndarray, stg_e: int, batch_e: Dict[str, Any], bseed_e: int) -> Dict[str, Any]:
        r48 = eval_pop_on_batch_v58(lib64, dna_arr, hc, hl, 48, 0, stg_e, bseed_e, batch_e, use_gpu=False, plasticity_on=True, mitosis_on=False, num_threads=12)
        r512 = eval_pop_on_batch_v58(lib64, dna_arr, hc, hl, 512, 464, stg_e, bseed_e, batch_e, use_gpu=False, plasticity_on=True, mitosis_on=True, num_threads=12)
        r1k = eval_pop_on_batch_v58(lib64, dna_arr, hc, hl, 1024, 976, stg_e, bseed_e, batch_e, use_gpu=False, plasticity_on=True, mitosis_on=True, num_threads=12)
        s48 = summarize_res_v58(r48[0])
        s512 = summarize_res_v58(r512[0])
        s1k = summarize_res_v58(r1k[0])
        return {
            "N48_H0": {
                "fitness": s48["fitness_mean"],
                "rho_vocal": s48["rho_vocal"],
                "contact_echo_acc": s48["contact_echo_acc"],
                "known_1hop_acc": s48["known_1hop_acc"],
                "prose_silence": s48["prose_silence"],
                "repro": s48["repro_mean"],
            },
            "N512": {
                "fitness": s512["fitness_mean"],
                "rho_vocal": s512["rho_vocal"],
                "dCort_512": float(s512["fitness_mean"] - s48["fitness_mean"]),
                "contact_echo_acc": s512["contact_echo_acc"],
                "known_1hop_acc": s512["known_1hop_acc"],
                "prose_silence": s512["prose_silence"],
                "actH": s512["mean_active_hid"],
                "repro": s512["repro_mean"],
            },
            "N1024": {
                "fitness": s1k["fitness_mean"],
                "rho_vocal": s1k["rho_vocal"],
                "dCort_1k": float(s1k["fitness_mean"] - s48["fitness_mean"]),
                "active_muscles": s1k["active_muscles_count"],
                "contact_echo_acc": s1k["contact_echo_acc"],
                "known_1hop_acc": s1k["known_1hop_acc"],
                "known_1hop_dom": s1k["known_1hop_chord_dom"],
                "prose_silence": s1k["prose_silence"],
                "actH": s1k["mean_active_hid"],
                "apop": s1k["apoptosis_total"],
                "clamp": s1k["max_abs_listen_motor_clamp"],
                "repro": s1k["repro_mean"],
            },
        }

    def _audit_arm(arm_name: str, s0a_dna_a: np.ndarray, s0b_dna_a: np.ndarray, s1_dna_a: np.ndarray, extra: Dict[str, Any]) -> Dict[str, Any]:
        blind_s0_after_a = _eval_blind_tri(s0a_dna_a, 0, b_s0, 818000 + seed)
        diag_t140_after_a = probe_v58_diagnostics_cpu(lib64, s0a_dna_a, hc, hl, 1024, 976, 0, 818000 + seed, b_t140, n_streams=8)
        blind_s0_after_b = _eval_blind_tri(s0b_dna_a, 0, b_s0, 818000 + seed)
        diag_t140_after_b = probe_v58_diagnostics_cpu(lib64, s0b_dna_a, hc, hl, 1024, 976, 0, 818000 + seed, b_t140, n_streams=8)
        trace_s0_after_b = probe_word_teaching_trace_cpu_v58(lib64, s0b_dna_a, hc, hl, 1024, 976, 0, 818000 + seed, b_s0, n_streams=8)
        blind_s0_fin = _eval_blind_tri(s1_dna_a, 0, b_s0, 818000 + seed)
        blind_s1_a = _eval_blind_tri(s1_dna_a, 1, b_s1, 819000 + seed)
        blind_v16_a = _eval_blind_tri(s1_dna_a, STAGE_LEGACY_V16, b_v16, 862500 + seed)
        diag_t140_fin = probe_v58_diagnostics_cpu(lib64, s1_dna_a, hc, hl, 1024, 976, 0, 818000 + seed, b_t140, n_streams=8)
        diag_s0_fin = probe_v58_diagnostics_cpu(lib64, s1_dna_a, hc, hl, 1024, 976, 0, 818000 + seed, b_s0, n_streams=8)
        diag_s1_fin = probe_v58_diagnostics_cpu(lib64, s1_dna_a, hc, hl, 1024, 976, 1, 819000 + seed, b_s1, n_streams=8)
        trace_s1_fin = probe_word_teaching_trace_cpu_v58(lib64, s1_dna_a, hc, hl, 1024, 976, 1, 819000 + seed, b_s1, n_streams=8)

        s1_h0 = blind_s1_a["N48_H0"]
        s1_1k = blind_s1_a["N1024"]
        checks = {
            "W_coch_diag_gt_0.05_and_1.5x_off": bool(
                diag_s1_fin["w_coch_motor_diag"] > 0.05
                and diag_s1_fin["w_coch_motor_diag"] > 1.5 * diag_s1_fin["w_coch_motor_offdiag"]
            ),
            "known_1hop_acc_1k_ge_0.22": bool(s1_1k["known_1hop_acc"] >= 0.22),
            "reproH0_eq_0": bool(s1_h0["repro"] == 0.0),
            "dCort_1k_gt_50": bool(s1_1k["dCort_1k"] > 50.0),
            "prose_silence_1k_ge_0.85": bool(s1_1k["prose_silence"] >= 0.85),
            "dw_cort_to_tgt_gt_0": bool(trace_s1_fin["dw_cort_to_tgt_mean"] > 0.0),
            "clamp_eq_0": bool(s1_1k["clamp"] == 0.0),
        }
        return {
            "arm": arm_name,
            "go": all(checks.values()),
            "go_checks": checks,
            **extra,
            "blind_S0_T1100_after_S0a_or_StageA": blind_s0_after_a,
            "diag_t140_after_S0a_or_StageA_1k": diag_t140_after_a,
            "blind_S0_T1100_after_S0b_fine": blind_s0_after_b,
            "diag_t140_after_S0b_1k": diag_t140_after_b,
            "word_teaching_trace_S0_after_S0b_1k": trace_s0_after_b,
            "blind_S0_T1100_final": blind_s0_fin,
            "blind_S1_L1_pure": blind_s1_a,
            "blind_LEGACY_V16_K48_T3200": blind_v16_a,
            "diag_t140_pre_contact_1k": diag_t140_fin,
            "diagnostics_S0_1k": diag_s0_fin,
            "diagnostics_S1_1k": diag_s1_fin,
            "word_teaching_trace_S1_1k": trace_s1_fin,
        }

    b_512 = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)
    b_1k = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)
    s0_val_512 = gen.generate_batch("validation", B=b_512, T=T_s0, stage=0, arm=arm, seed=seed * 31 + 13, K=25, backward_mix=False, max_seq_len=1)
    s0_val_1k = gen.generate_batch("validation", B=b_1k, T=T_s0, stage=0, arm=arm, seed=seed * 31 + 13 + 1024, K=25, backward_mix=False, max_seq_len=1)

    # --- Arm 1: 100% Zero-BPTT Pure Darwinian (32k soup -> 60g S0a -> 60g S0b -> 85g S1) ---
    t_a1 = time.time()
    founders, soup_info = screen_primordial_soup_v58(
        libs=libs, gen=gen, stage=0, arm=arm, seed=seed,
        hc=hc, hl=hl, u_dim=u_dim, T=T_s0, n_max=n_max, n_init_hid=n_init_hid,
        use_gpu=use_gpu, n_sm=n_sm, soup_size=32768, soup_stds=(0.20, 0.28, 0.36, 0.44),
        n_founders=1, min_screen_food_gain=3.0, min_conf_food_gain=2.5, min_founder_l2=1.5,
        min_active_hid=1.0,
    )

    with AsyncBatchPrefetcher(
        ROOT / "data" / "symbolic_ecology_v58.py",
        "SymbolicEcologyGeneratorV58",
        repo_root=REPO_ROOT,
    ) as prefetcher:
        s0a_dna, s0a_info = evolve_phase_v58(
            libs=libs, gen=gen, stage=0, arm=arm, seed=seed,
            init_dna=founders[0]["dna"], hc=hc, hl=hl, gens=60, popsize=popsize,
            T=T_s0, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
            sigma_init=0.13, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
            phase_tag="arm1_S0a_coarse", seed_offset=100, backward_mix=False, max_seq_len=1,
            val_every=5, min_phase_gens=60, mastery_hof=None,
            shared_val_hold=(s0_val_512, s0_val_1k),
        )
        s0b_dna, s0b_info = evolve_phase_v58(
            libs=libs, gen=gen, stage=0, arm=arm, seed=seed,
            init_dna=s0a_dna, hc=hc, hl=hl, gens=60, popsize=popsize,
            T=T_s0, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
            sigma_init=0.04, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
            phase_tag="arm1_S0b_fine", seed_offset=160, backward_mix=False, max_seq_len=1,
            val_every=5, min_phase_gens=60, mastery_hof=None,
            shared_val_hold=(s0_val_512, s0_val_1k),
        )
        s1_dna, s1_info = evolve_phase_v58(
            libs=libs, gen=gen, stage=1, arm=arm, seed=seed,
            init_dna=s0b_dna, hc=hc, hl=hl, gens=85, popsize=popsize,
            T=2200, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
            sigma_init=0.035, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
            phase_tag="arm1_S1_forage", seed_offset=200, backward_mix=True, max_seq_len=1,
            val_every=5, min_phase_gens=85, mastery_hof=None,
        )
        t_a1_evol = round(time.time() - t_a1, 1)

        # --- Arm 2: Supercritical N=512 Pure-S0 Compiled STE Stage-A -> 60g S0a_refine -> 60g S0b_fine -> 85g S1 ---
        t_a2 = time.time()
        a2_stage_a_dna, a2_stage_a_info = run_fast_stage_a_arm2_v58(
            libs=libs, gen=gen, seed=seed, arm=arm, hc=hc, hl=hl, u_dim=u_dim,
            steps=88, zygotes=6, zygote_steps=6, batch_size=6, micro_len=340,
            n_max=512, n_init_hid=464, lr=5.0e-4,
        )
        a2_s0a_dna, a2_s0a_info = evolve_phase_v58(
            libs=libs, gen=gen, stage=0, arm=arm, seed=seed,
            init_dna=a2_stage_a_dna, hc=hc, hl=hl, gens=60, popsize=popsize,
            T=T_s0, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
            sigma_init=0.045, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
            phase_tag="arm2_S0a_refine", seed_offset=340, backward_mix=False, max_seq_len=1,
            val_every=5, min_phase_gens=60, mastery_hof=None,
            shared_val_hold=(s0_val_512, s0_val_1k),
        )
        a2_s0b_dna, a2_s0b_info = evolve_phase_v58(
            libs=libs, gen=gen, stage=0, arm=arm, seed=seed,
            init_dna=a2_s0a_dna, hc=hc, hl=hl, gens=60, popsize=popsize,
            T=T_s0, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
            sigma_init=0.022, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
            phase_tag="arm2_S0b_fine", seed_offset=360, backward_mix=False, max_seq_len=1,
            val_every=5, min_phase_gens=60, mastery_hof=None,
            shared_val_hold=(s0_val_512, s0_val_1k),
        )
        a2_s1_dna, a2_s1_info = evolve_phase_v58(
            libs=libs, gen=gen, stage=1, arm=arm, seed=seed,
            init_dna=a2_s0b_dna, hc=hc, hl=hl, gens=85, popsize=popsize,
            T=2200, n_max=n_max, n_init_hid=n_init_hid, use_gpu=use_gpu,
            sigma_init=0.024, u_dim=u_dim, prefetcher=prefetcher, n_sm=n_sm,
            phase_tag="arm2_S1_forage", seed_offset=400, backward_mix=True, max_seq_len=1,
            val_every=5, min_phase_gens=85, mastery_hof=None,
        )
        t_a2_evol = round(time.time() - t_a2, 1)

    arm1_rep = _audit_arm(
        "Arm1_ZeroBPTT_FDarwin_UncappedNoise_O8",
        s0a_dna, s0b_dna, s1_dna,
        {
            "elapsed_sec": t_a1_evol,
            "soup_info": {
                "stage": 0, "T": T_s0,
                "stone_fit": soup_info["stone_fit"],
                "above_stone_thr": soup_info["above_stone_thr"],
                "n_above_stone_screen": soup_info["n_above_stone_screen"],
                "n_eating_screen": soup_info["n_eating_screen_total"],
                "n_eating_conf": soup_info["n_eating_conf"],
                "best_conf_joint": soup_info["best_conf_joint"],
                "best_conf_food_gain": soup_info["best_conf_food_gain"],
            },
            "s0a_coarse_phase": {
                "gens": s0a_info["gens_executed"],
                "val_hof": s0a_info["val_hof"],
                "val_actm": s0a_info["val_active_muscles"],
                "val_ce_acc": s0a_info["val_contact_echo_acc"],
                "final_sigma": s0a_info["final_sigma"],
            },
            "s0b_fine_phase": {
                "gens": s0b_info["gens_executed"],
                "val_hof": s0b_info["val_hof"],
                "val_actm": s0b_info["val_active_muscles"],
                "val_ce_acc": s0b_info["val_contact_echo_acc"],
                "final_sigma": s0b_info["final_sigma"],
            },
            "s1_forage_phase": {
                "gens": s1_info["gens_executed"],
                "val_hof": s1_info["val_hof"],
                "val_actm": s1_info["val_active_muscles"],
                "val_ce_acc": s1_info["val_contact_echo_acc"],
                "val_1h_acc": s1_info["val_known_1hop_acc"],
                "val_1h_dom": s1_info["val_known_1hop_chord_dom"],
                "final_sigma": s1_info["final_sigma"],
            },
        },
    )

    a2_stage_a_blind_s0 = _eval_blind_tri(a2_stage_a_dna, 0, b_s0, 818000 + seed)
    a2_stage_a_diag_t140 = probe_v58_diagnostics_cpu(lib64, a2_stage_a_dna, hc, hl, 1024, 976, 0, 818000 + seed, b_t140, n_streams=8)
    arm2_rep = _audit_arm(
        "Arm2_PureS0_STE_StageA_O8",
        a2_s0a_dna, a2_s0b_dna, a2_s1_dna,
        {
            "elapsed_sec": t_a2_evol,
            "stage_a_info": a2_stage_a_info,
            "blind_S0_T1100_after_StageA": a2_stage_a_blind_s0,
            "diag_t140_after_StageA_1k": a2_stage_a_diag_t140,
            "s0a_refine_phase": {
                "gens": a2_s0a_info["gens_executed"],
                "val_hof": a2_s0a_info["val_hof"],
                "val_actm": a2_s0a_info["val_active_muscles"],
                "val_ce_acc": a2_s0a_info["val_contact_echo_acc"],
                "final_sigma": a2_s0a_info["final_sigma"],
            },
            "s0b_fine_phase": {
                "gens": a2_s0b_info["gens_executed"],
                "val_hof": a2_s0b_info["val_hof"],
                "val_actm": a2_s0b_info["val_active_muscles"],
                "val_ce_acc": a2_s0b_info["val_contact_echo_acc"],
                "final_sigma": a2_s0b_info["final_sigma"],
            },
            "s1_forage_phase": {
                "gens": a2_s1_info["gens_executed"],
                "val_hof": a2_s1_info["val_hof"],
                "val_actm": a2_s1_info["val_active_muscles"],
                "val_ce_acc": a2_s1_info["val_contact_echo_acc"],
                "val_1h_acc": a2_s1_info["val_known_1hop_acc"],
                "val_1h_dom": a2_s1_info["val_known_1hop_chord_dom"],
                "final_sigma": a2_s1_info["final_sigma"],
            },
        },
    )

    arm1_go = bool(arm1_rep["go"])
    arm2_go = bool(arm2_rep["go"])
    go_ok = bool(arm1_go or arm2_go)
    winning_arm = "arm1" if arm1_go else ("arm2" if arm2_go else "none")
    rep = {
        "go": go_ok,
        "winning_arm": winning_arm,
        "total_elapsed_sec": round(time.time() - t0, 1),
        "arm1": arm1_rep,
        "arm2": arm2_rep,
    }
    print(f"\n[Step-0 Universal 8D O(8) v58 VERDICT: {'GO (' + winning_arm + ')' if go_ok else 'STOP'} in {rep['total_elapsed_sec']:.1f}s]", flush=True)
    print(json.dumps(rep, indent=2), flush=True)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-evolve", action="store_true")
    ap.add_argument("--step0-probe", action="store_true")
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
    ap.add_argument("--total-gens", type=int, default=411)
    ap.add_argument("--out-dir", type=str, default="results/streamlm_v58")
    args = ap.parse_args()

    use_gpu = not args.cpu_only
    u_dim = int(args.u_dim)
    idle_w_initial = query_gpu_power_watts() or 50.0
    n_sm = query_gpu_sm_count(default_sm=84, probe_device=use_gpu)
    libs = compile_streamlm_v58_libs(ROOT, build_gpu=use_gpu, no_dendrite=args.no_dendrite, u_dim=u_dim)
    gen = SymbolicEcologyGeneratorV58()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.step0_probe:
        run_step0_unclamped_probe_v58(
            libs=libs, gen=gen, seed=args.seed, arm=args.arm,
            hc=args.hc, hl=args.hl, u_dim=u_dim, popsize=args.popsize,
            n_max=args.n_max, n_init_hid=args.n_init_hid,
            use_gpu=use_gpu, n_sm=n_sm,
        )
        return

    if args.write_perf_receipt or args.record_perf_receipt:
        speed = bench_gpu_speed_v58(
            libs, n_max=args.n_max, n_init_hid=args.n_init_hid,
            popsize=args.popsize, T=args.seq_len, u_dim=u_dim, n_sm=n_sm,
            idle_watts_before=idle_w_initial,
        )
        receipt = _write_v58_perf_receipt(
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
        parity = verify_cuda_parity_v58(libs, gen, u_dim=u_dim)
        (out_dir / "parity_v58_5080.json").write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")
        print("[Parity] 10/10 StreamLM v58 RTX 5080 Coalesced CUDA (S0..S5, N=192/256/512/1024 + dual(512,1024)) <-> CPU parity verified!")
        return

    if args.bench_gpu_speed:
        speed = bench_gpu_speed_v58(
            libs, n_max=args.n_max, n_init_hid=args.n_init_hid,
            popsize=args.popsize, T=args.seq_len, u_dim=u_dim, n_sm=n_sm,
            idle_watts_before=idle_w_initial,
        )
        receipt = _write_v58_perf_receipt(
            speed, n_sm=n_sm,
            stage_a_steps_per_seed=args.stage_a_steps,
            stage_b_gens_per_seed=args.total_gens,
        )
        print("[Gate-4B PERF_RECEIPT.json PASS]", json.dumps(receipt, indent=2), flush=True)
        return

    if args.run_evolve:
        run_evolution_v58(
            libs=libs, gen=gen, seed=args.seed, arm=args.arm,
            hc=args.hc, hl=args.hl, u_dim=u_dim, popsize=args.popsize,
            T=args.seq_len, n_max=args.n_max, n_init_hid=args.n_init_hid,
            use_gpu=use_gpu, n_sm=n_sm, out_dir=out_dir,
        )
        return

    raise SystemExit("Specify --verify-parity-only, --write-perf-receipt, or --run-evolve")


if __name__ == "__main__":
    main()
