"""
StreamLM v28 — Zero-Argmax Continuous Physical Chord Vocalization Evolution (`experiments/evolve_streamlm_v28.py`).
  * Pure-2-Cell (`C_theta: 11->H_c->14`, `L_phi: 12->H_l->3`) + 2 evolved PV+ + 4 evolved Morphogenesis floats
    = 646 floats = 2,584 B at H=16, u_dim=4 (502 floats = 2,008 B at u_dim=1).
  * Continuous physical chord vocalization (zero external discrete selector, zero listening motor clamp `x_ext[48..55] === 0.0`).
  * Symmetric signed deadzone `elig_post` + generalized cortico-motor birth axons (`branches <= 77, floats <= 66`).
  * Dual-stream 2-wave (168 blocks @ N=1,024) bitset-compacted CUDA kernel (`sm_120`) + `tools.streamlm_harness`.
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
    summarize_rollout_res,
)
from data.symbolic_ecology_v28 import (  # noqa: E402
    SymbolicEcologyGeneratorV28,
    compile_streamlm_v28_libs,
    eval_dual_pop_on_batch_gpu_v28,
    eval_pop_on_batch_v28,
    probe_v28_diagnostics_cpu,
)


def init_decrutched_dna_v28(
    hc: int,
    hl: int,
    rng: np.random.Generator,
    weight_std: float = 0.22,
    u_dim: int = 4,
) -> np.ndarray:
    return init_decrutched_dna(hc, hl, rng, weight_std=weight_std, u_dim=u_dim)


def duplicate_dna_jitter_v28(
    src: np.ndarray,
    hc: int,
    hl: int,
    jitter_eps: float,
    rng: np.random.Generator,
    u_dim: int = 4,
    jitter_tail: bool = False,
) -> np.ndarray:
    return duplicate_dna_jitter(src, hc, hl, jitter_eps=jitter_eps, rng=rng, u_dim=u_dim, jitter_tail=jitter_tail)


def summarize_res_v28(res: np.ndarray) -> Dict[str, float]:
    out = summarize_rollout_res(res)
    n_tot = int(res["nursery_tot"].sum())
    n_ok = int(res["nursery_ok"].sum())
    k1_tot = int(res["known_1hop_tot"].sum())
    out["nursery_acc"] = float(n_ok) / max(1, n_tot)
    out["nursery_chord_dom"] = float(res["nursery_dom_sum"].sum()) / max(1, n_tot)
    out["known_1hop_chord_dom"] = float(res["known_1hop_dom_sum"].sum()) / max(1, k1_tot)
    out["max_abs_listen_motor_clamp"] = float(res["max_abs_listen_motor_clamp"].max())
    out["max_abs_query_motor_clamp"] = out["max_abs_listen_motor_clamp"]
    out["win_vocalizable_ticks"] = int(res["win_vocalizable_ticks"].sum())
    return out


def verify_cuda_parity_v28(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV28,
    u_dim: int = 4,
) -> Dict[str, Any]:
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]
    libgpu = libs["gpu"]

    fixtures = [
        ("F0_S0_H16_N256_armC",  0, "C", 16,  256, 160, False, 82800, 0.7),
        ("F1_L1_H16_N256_armC",  1, "C", 16,  256, 160, False, 82601, 1.0),
        ("F2_L2_H16_N256_armB",  2, "B", 16,  256, 160, True,  82602, 1.0),
        ("F3_L3_H32_N256_armC",  3, "C", 32,  256, 160, True,  82603, 1.0),
        ("F4_L4_H16_N192_armA",  4, "A", 16,  192, 128, True,  82604, 1.0),
        ("F5_L4_H32_N256_armC",  4, "C", 32,  256, 160, True,  82605, 1.0),
        ("F6_L3_H64_N256_armC",  3, "C", 64,  256, 160, True,  82606, 1.0),
        ("F7_L1_H16_N1024_armC", 1, "C", 16, 1024, 960, False, 82607, 1.0),
    ]
    report: List[Dict[str, Any]] = []
    for name, stg, arm, h, nm, nh, bmix, fseed, ramp_fix in fixtures:
        rng = np.random.default_rng(fseed)
        scale = 0.22 / math.sqrt(h / 16.0)
        b_fix = 4 if nm > 256 else 8
        t_fix = 600 if nm > 256 else 900
        k_fix = 8 if stg == 0 else (32 if nm > 256 else 16)
        thr_fix = 8 if nm > 256 else 4
        n_pop_fix = 2 if nm > 256 else 4
        batch = gen.generate_batch("validation", B=b_fix, T=t_fix, stage=stg, arm=arm, seed=fseed, K=k_fix, backward_mix=bmix)
        cands = []
        for _ in range(48):
            cand = init_decrutched_dna_v28(h, h, rng, weight_std=scale, u_dim=u_dim)
            r_probe = eval_pop_on_batch_v28(libgpu if nm > 256 else lib32, cand, h, h, nm, nh, stg, fseed + 99, batch,
                                            use_gpu=(nm > 256), num_threads=thr_fix, ramp=ramp_fix)
            wl = float(r_probe["weight_l1_delta"].mean())
            if 10.0 <= wl <= (120000.0 if nm > 256 else 25000.0):
                cands.append(cand)
                if len(cands) == n_pop_fix:
                    break
        while len(cands) < n_pop_fix:
            cands.append(init_decrutched_dna_v28(h, h, rng, weight_std=scale, u_dim=u_dim))
        pop = np.stack(cands, axis=0)

        batch_short = gen.generate_batch("validation", B=b_fix, T=100, stage=stg, arm=arm, seed=fseed, K=k_fix, backward_mix=bmix)
        rg_s = eval_pop_on_batch_v28(libgpu, pop, h, h, nm, nh, stg, fseed + 99, batch_short, use_gpu=True, ramp=ramp_fix)
        rc_s = eval_pop_on_batch_v28(lib32,  pop, h, h, nm, nh, stg, fseed + 99, batch_short, use_gpu=False, num_threads=thr_fix, ramp=ramp_fix)
        df_s = float(np.max(np.abs(rg_s["fitness"] - rc_s["fitness"])))
        dw_s = float(np.max(np.abs(rg_s["weight_l1_delta"] - rc_s["weight_l1_delta"])) / max(1.0, float(np.max(rc_s["weight_l1_delta"]))))
        dd_s = float(np.max(np.abs(rg_s["deep_interior_frac"] - rc_s["deep_interior_frac"])))

        r_gpu = eval_pop_on_batch_v28(libgpu, pop, h, h, nm, nh, stg, fseed + 99, batch, use_gpu=True, ramp=ramp_fix)
        r_c32 = eval_pop_on_batch_v28(lib32,  pop, h, h, nm, nh, stg, fseed + 99, batch, use_gpu=False, num_threads=thr_fix, ramp=ramp_fix)
        r_c64 = eval_pop_on_batch_v28(lib64,  pop, h, h, nm, nh, stg, fseed + 99, batch, use_gpu=False, num_threads=thr_fix, ramp=ramp_fix)

        max_clamp = float(max(r_gpu["max_abs_listen_motor_clamp"].max(), r_c32["max_abs_listen_motor_clamp"].max()))
        max_wl1 = float(np.max(r_c32["weight_l1_delta"]))
        df_32_mean = float(np.mean(np.abs(r_gpu["fitness"] - r_c32["fitness"])))
        df_32_med = float(np.median(np.abs(r_gpu["fitness"] - r_c32["fitness"])))
        dw_32_per = np.abs(r_gpu["weight_l1_delta"] - r_c32["weight_l1_delta"]) / np.maximum(1.0, r_c32["weight_l1_delta"])
        dw_32_mean = float(np.mean(dw_32_per))
        dw_32_med = float(np.median(dw_32_per))
        df_32 = float(np.max(np.abs(r_gpu["fitness"] - r_c32["fitness"])))
        dw_32 = float(np.max(np.abs(r_gpu["weight_l1_delta"] - r_c32["weight_l1_delta"])) / max(1.0, max_wl1))
        df_64_med = float(np.median(np.abs(r_gpu["fitness"] - r_c64["fitness"])))
        df_64_mean = float(np.mean(np.abs(r_gpu["fitness"] - r_c64["fitness"])))
        dw_64_per = np.abs(r_gpu["weight_l1_delta"] - r_c64["weight_l1_delta"]) / np.maximum(1.0, r_c64["weight_l1_delta"])
        dw_64_mean = float(np.mean(dw_64_per))
        dw_64_med = float(np.median(dw_64_per))
        df_64 = float(np.max(np.abs(r_gpu["fitness"] - r_c64["fitness"])))
        dw_64 = float(np.max(np.abs(r_gpu["weight_l1_delta"] - r_c64["weight_l1_delta"])) / max(1.0, float(np.max(r_c64["weight_l1_delta"]))))
        dp_32 = float(np.max(np.abs(r_gpu["tile_skip_plast_ratio"] - r_c32["tile_skip_plast_ratio"])))

        row = {
            "fixture": name,
            "max_weight_l1": max_wl1,
            "max_abs_listen_motor_clamp": max_clamp,
            "T100_gpu_vs_cpu32_max_dfit": df_s,
            "T100_gpu_vs_cpu32_rel_dw": dw_s,
            "T100_max_ddeep": dd_s,
            "gpu_vs_cpu32_med_dfit": df_32_med,
            "gpu_vs_cpu32_mean_dfit": df_32_mean,
            "gpu_vs_cpu32_mean_rel_dw": dw_32_mean,
            "gpu_vs_cpu32_med_rel_dw": dw_32_med,
            "gpu_vs_cpu32_max_dfit": df_32,
            "gpu_vs_cpu32_rel_dw": dw_32,
            "gpu_vs_cpu32_max_dskipP": dp_32,
            "gpu_vs_cpu64_med_dfit": df_64_med,
            "gpu_vs_cpu64_mean_dfit": df_64_mean,
            "gpu_vs_cpu64_mean_rel_dw": dw_64_mean,
            "gpu_vs_cpu64_med_rel_dw": dw_64_med,
            "gpu_vs_cpu64_max_dfit": df_64,
            "gpu_vs_cpu64_rel_dw": dw_64,
        }
        print(f"  [Parity {name}] max_wL1={max_wl1:.1f} | clamp={max_clamp:.1e} | T100=(df={df_s:.2e}, dw={dw_s:.2e}, dDeep={dd_s:.1e}) | "
              f"T900_g32=(med_df={df_32_med:.2e}, mean_dw={dw_32_mean:.2e}, med_dw={dw_32_med:.2e}) | T900_g64=(med_df={df_64_med:.2e}, mean_dw={dw_64_mean:.2e}, med_dw={dw_64_med:.2e})")
        if max_clamp != 0.0:
            raise RuntimeError(f"Parity fixture {name} detected non-zero query motor clamp: {max_clamp}")
        if max_wl1 < 5.0:
            raise RuntimeError(f"Parity fixture {name} did not exercise plasticity: max_wL1={max_wl1}")
        if df_s > 1e-2 or dw_s > 1e-2 or dd_s > 1e-5:
            raise RuntimeError(f"Exact T=100 CUDA FP32 vs CPU FP32 parity mismatch on {name}: {row}")
        if df_32_med > 1e-2 or dw_32_mean > 3.5e-2 or dw_32_med > 1e-3 or dp_32 > 2.0e-2:
            raise RuntimeError(f"CUDA FP32 vs CPU FP32 parity mismatch on {name}: {row}")
        if df_64_med > 1.0 or dw_64_med > 1e-3 or dw_64_mean > 0.10:
            raise RuntimeError(f"CUDA FP32 vs CPU FP64 drift on {name}: {row}")
        report.append(row)
    return {"passed": True, "fixtures": report}


def _build_stressed_straggler_pop_v28(
    hc: int,
    hl: int,
    u_dim: int,
    popsize: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build a realistic evolved high-plasticity straggler population mixing sealed v24/v23 champions
    and hot std=0.46 mutants so `Gate-4B` exercises worst-case N=1,024 plastic work queues."""
    exp_f = dna_float_count(hc, hl, u_dim=u_dim)
    seeds_dna: List[np.ndarray] = []
    for ver in ("v24", "v23"):
        res_dir = REPO_ROOT / f"streamlm_{ver}" / "results" / f"streamlm_{ver}"
        if res_dir.is_dir():
            for bpath in sorted(res_dir.glob(f"{ver}_dend_armC_s*_seed*_H16.bin")):
                arr = np.frombuffer(bpath.read_bytes(), dtype=np.float32).copy()
                if arr.size == exp_f:
                    seeds_dna.append(arr)
    cands: List[np.ndarray] = []
    for idx in range(popsize):
        if seeds_dna and (idx % 3 != 2):
            base = seeds_dna[idx % len(seeds_dna)]
            jit = (0.04 if (idx % 3 == 0) else 0.18) * rng.standard_normal(exp_f).astype(np.float32)
            cands.append((base + jit).astype(np.float32))
        else:
            cands.append(init_decrutched_dna_v28(hc, hl, rng, weight_std=0.46, u_dim=u_dim))
    return np.stack(cands, axis=0)


def bench_gpu_speed_v28(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV28,
    n_max: int = 256,
    n_init_hid: int = 160,
    popsize: int = 96,
    T: int = 2200,
    u_dim: int = 4,
    n_sm: int = 84,
    idle_watts_before: Optional[float] = None,
) -> Dict[str, float]:
    """Measure exact end-to-end per-generation dual-stream 2-wave GPU wall time WITH AsyncBatchPrefetcher
    AND stressed high-plasticity straggler + live `nvidia-smi` board power telemetry."""
    b_256 = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)
    b_1k = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)
    rng = np.random.default_rng(250999)
    pop_cold = np.stack([init_decrutched_dna_v28(16, 16, rng, weight_std=0.22, u_dim=u_dim) for _ in range(popsize)], axis=0)
    pop_stress = _build_stressed_straggler_pop_v28(16, 16, u_dim, popsize, rng)

    n_warm = 2
    n_rep = 6
    n_stress = 8
    gen_specs = []
    for k in range(n_warm + n_rep + n_stress):
        stg = 1 if (k % 2 == 0) else 3
        k_1k = 32 if stg == 1 else 24
        bmix = (stg >= 2)
        s0 = 251000 + k * 10007
        gen_specs.append((
            k,
            dict(split="train", B=8, T=T, stage=stg, arm="C", seed=s0, K=16, backward_mix=bmix),
            dict(split="train", B=b_256, T=T, stage=stg, arm="C", seed=s0 + 5003, K=16, backward_mix=bmix),
            dict(split="train", B=b_1k, T=T, stage=stg, arm="C", seed=s0 + 6007, K=k_1k, backward_mix=bmix),
        ))

    idle_w = float(idle_watts_before) if idle_watts_before is not None else (query_gpu_power_watts() or 50.0)
    t_scr, t_dual, t_wall = 0.0, 0.0, 0.0
    t_stress_gpu, t_stress_wall = 0.0, 0.0
    stressed_max_wl1_1k = 0.0

    with AsyncBatchPrefetcher(
        ROOT / "data" / "symbolic_ecology_v28.py",
        "SymbolicEcologyGeneratorV28",
        repo_root=REPO_ROOT,
    ) as prefetcher:
        it = prefetcher.iter_generation_triplets(gen_specs)
        for k in range(n_warm):
            _, tr_b, cf256_b, cf1k_b = next(it)
            stg = 1 if (k % 2 == 0) else 3
            r_w = eval_pop_on_batch_v28(libs["gpu"], pop_cold, 16, 16, n_max, n_init_hid, stg, 251010 + k, tr_b, use_gpu=True)
            top_w = np.argsort(-r_w["fitness"].mean(axis=1))[:12]
            eval_dual_pop_on_batch_gpu_v28(
                libs["gpu"], pop_cold[top_w], 16, 16, stg,
                n_max, n_init_hid, 251020 + k, cf256_b,
                1024, 960, 251030 + k, cf1k_b,
            )

        with GpuPowerSampler(interval_sec=0.10, idle_watts_before=idle_w) as pwr:
            tw0 = time.perf_counter()
            for k in range(n_warm, n_warm + n_rep):
                _, tr_b, cf256_b, cf1k_b = next(it)
                stg = 1 if (k % 2 == 0) else 3
                t0 = time.perf_counter()
                r_tr = eval_pop_on_batch_v28(libs["gpu"], pop_cold, 16, 16, n_max, n_init_hid, stg, 251110 + k, tr_b, use_gpu=True)
                t1 = time.perf_counter()
                top_k = np.argsort(-r_tr["fitness"].mean(axis=1))[:12]
                eval_dual_pop_on_batch_gpu_v28(
                    libs["gpu"], pop_cold[top_k], 16, 16, stg,
                    n_max, n_init_hid, 251120 + k, cf256_b,
                    1024, 960, 251130 + k, cf1k_b,
                )
                t2 = time.perf_counter()
                t_scr += (t1 - t0)
                t_dual += (t2 - t1)
            t_wall = time.perf_counter() - tw0

            ts0 = time.perf_counter()
            for k in range(n_warm + n_rep, n_warm + n_rep + n_stress):
                _, tr_b, cf256_b, cf1k_b = next(it)
                stg = 1 if (k % 2 == 0) else 3
                g0 = time.perf_counter()
                r_tr = eval_pop_on_batch_v28(libs["gpu"], pop_stress, 16, 16, n_max, n_init_hid, stg, 251210 + k, tr_b, use_gpu=True)
                fit_s = r_tr["fitness"].mean(axis=1)
                wl_s = r_tr["weight_l1_delta"].mean(axis=1)
                top_fit = list(np.argsort(-fit_s)[:8])
                top_hot = [int(i) for i in np.argsort(-wl_s) if int(i) not in top_fit][:4]
                top_k = np.array(top_fit + top_hot, dtype=np.int64)
                _, r_1k_s = eval_dual_pop_on_batch_gpu_v28(
                    libs["gpu"], pop_stress[top_k], 16, 16, stg,
                    n_max, n_init_hid, 251220 + k, cf256_b,
                    1024, 960, 251230 + k, cf1k_b,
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
        "n_max": n_max,
        "n_init_hid": n_init_hid,
        "n_max_1k": 1024,
        "n_init_hid_1k": 960,
        "b_256": b_256,
        "b_1k": b_1k,
        "n_sm": n_sm,
        "popsize": popsize,
        "T": T,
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
        f"  [GPU Dual-Stream 2-Wave Speed v28 pop={popsize} T={T} SM={n_sm}] "
        f"cold: screen={ms_scr:.1f}ms + dual_conf(12x{b_256}@256 || 12x{b_1k}@1k)={ms_dual:.1f}ms = {ms_wall:.1f}ms (duty={duty:.1%}) | "
        f"STRESSED(max_wL1_1k={stressed_max_wl1_1k:.0f}): {ms_stress_wall:.1f}ms/gen (duty={stress_duty:.1%}, "
        f"power={pwr.mean_watts:.1f}W avg / {pwr.max_watts:.1f}W peak vs {idle_w:.1f}W idle, {rep['speedup_vs_v15_9400ms']:.2f}x vs v15)",
        flush=True,
    )
    return rep


def evolve_stage_v28(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV28,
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
    sigma_s0: float = 0.065,
    sigma_s1: float = 0.030,
    sigma_later: float = 0.035,
    from_meta_founder: bool = False,
    u_dim: int = 4,
    prefetcher: Optional[AsyncBatchPrefetcher] = None,
    n_sm: int = 84,
    allow_dup: bool = True,
) -> Tuple[np.ndarray, int, int, Dict[str, Any]]:
    lib_ev = libs["gpu"] if use_gpu else libs["cpu32"]
    lib64 = libs["cpu64"]
    rng = np.random.default_rng(seed * 1009 + (stage + 1) * 97 + ord(arm[0]))

    bmix = (stage >= 2)
    n_max_1k = 1024
    n_init_hid_1k = 960
    k_256 = 8 if stage == 0 else 16
    k_1k = 16 if stage == 0 else (32 if stage == 1 else 24)
    b_256 = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)
    b_1k = align_batch_size_to_sm_waves(12, 14, n_sm=n_sm)

    val_hold_256 = gen.generate_batch("validation", B=24, T=T, stage=stage, arm=arm,
                                      seed=seed * 31 + (stage + 1) * 701, K=k_256, backward_mix=False)
    val_hold_1k = gen.generate_batch("validation", B=b_1k, T=T, stage=stage, arm=arm,
                                     seed=seed * 31 + (stage + 1) * 701 + 1024, K=k_1k, backward_mix=False)

    def eval_multiscale_hof(dna_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if use_gpu:
            r256, r1k = eval_dual_pop_on_batch_gpu_v28(
                lib_ev, dna_arr, hc, hl, stage,
                n_max, n_init_hid, seed * 71 + (stage + 1) * 19, val_hold_256,
                n_max_1k, n_init_hid_1k, seed * 71 + (stage + 1) * 19 + 1024, val_hold_1k,
                ramp=1.0,
            )
        else:
            r256 = eval_pop_on_batch_v28(lib_ev, dna_arr, hc, hl, n_max, n_init_hid, stage,
                                         seed * 71 + (stage + 1) * 19, val_hold_256, use_gpu=False, ramp=1.0)
            r1k = eval_pop_on_batch_v28(lib_ev, dna_arr, hc, hl, n_max_1k, n_init_hid_1k, stage,
                                        seed * 71 + (stage + 1) * 19 + 1024, val_hold_1k, use_gpu=False, ramp=1.0)
        f256 = r256["fitness"].mean(axis=1)
        f1k = r1k["fitness"].mean(axis=1)
        g1k = r1k["g_inh_final"].mean(axis=1)
        ndom = r256["nursery_dom_sum"].sum(axis=1) / np.maximum(1.0, r256["nursery_tot"].sum(axis=1))
        kdom = r256["known_1hop_dom_sum"].sum(axis=1) / np.maximum(1.0, r256["known_1hop_tot"].sum(axis=1))
        return 0.50 * f256 + 0.50 * f1k, f256, f1k, g1k, r256["total_food_gain"].mean(axis=1), ndom, kdom

    hof_j0, hof_256_0, hof_1k_0, hof_g1k_0, food0_arr, ndom0_arr, kdom0_arr = eval_multiscale_hof(init_dna)
    hof_fit = float(hof_j0[0])
    hof_val256 = float(hof_256_0[0])
    hof_val1k = float(hof_1k_0[0])
    hof_ginh1k = float(hof_g1k_0[0])
    food0 = float(food0_arr[0])
    hof_ndom = float(ndom0_arr[0])
    hof_kdom = float(kdom0_arr[0])

    if stage == 0 and (not from_meta_founder):
        t_soup0 = time.perf_counter()
        soup_b = gen.generate_batch("train", B=8, T=T, stage=0, arm=arm, seed=seed * 7717 + ord(arm[0]), K=8)
        soup_b256 = gen.generate_batch("train", B=b_256, T=T, stage=0, arm=arm, seed=seed * 7753 + ord(arm[0]), K=8)
        soup_b1k = gen.generate_batch("train", B=b_1k, T=T, stage=0, arm=arm, seed=seed * 7759 + ord(arm[0]), K=16)
        cands_top: List[Tuple[float, np.ndarray]] = []
        for _ in range(8):
            soup = np.stack(
                [init_decrutched_dna_v28(hc, hl, rng, weight_std=0.22, u_dim=u_dim) for _ in range(512)],
                axis=0,
            )
            soup_r = eval_pop_on_batch_v28(lib_ev, soup, hc, hl, n_max, n_init_hid, 0, seed * 7723, soup_b, use_gpu=use_gpu, ramp=0.0)
            score_s = soup_r["fitness"].mean(axis=1)
            for idx_s in np.argsort(-score_s)[:8]:
                cands_top.append((float(score_s[idx_s]), soup[idx_s].copy()))
        cands_top.sort(key=lambda x: -x[0])
        top12 = np.stack([x[1] for x in cands_top[:12]], axis=0)
        if use_gpu:
            sr_256, sr_1k = eval_dual_pop_on_batch_gpu_v28(
                lib_ev, top12, hc, hl, 0,
                n_max, n_init_hid, seed * 7757, soup_b256,
                n_max_1k, n_init_hid_1k, seed * 7763, soup_b1k,
                ramp=0.0,
            )
        else:
            sr_256 = eval_pop_on_batch_v28(lib_ev, top12, hc, hl, n_max, n_init_hid, 0, seed * 7757, soup_b256, use_gpu=False, ramp=0.0)
            sr_1k = eval_pop_on_batch_v28(lib_ev, top12, hc, hl, n_max_1k, n_init_hid_1k, 0, seed * 7763, soup_b1k, use_gpu=False, ramp=0.0)
        f2_256 = sr_256["fitness"].mean(axis=1)
        f2_1k = sr_1k["fitness"].mean(axis=1)
        f2_joint = 0.50 * f2_256 + 0.50 * f2_1k
        best_s = int(np.argmax(f2_joint))
        init_dna = top12[best_s].copy()
        hof_j0, hof_256_0, hof_1k_0, hof_g1k_0, food0_arr, ndom0_arr, kdom0_arr = eval_multiscale_hof(init_dna)
        hof_fit = float(hof_j0[0])
        hof_val256 = float(hof_256_0[0])
        hof_val1k = float(hof_1k_0[0])
        hof_ginh1k = float(hof_g1k_0[0])
        food0 = float(food0_arr[0])
        hof_ndom = float(ndom0_arr[0])
        hof_kdom = float(kdom0_arr[0])
        print(f"    [Primordial Soup v28 S0 Arm-{arm} seed={seed} H={hc} (4,096->12 dual-scale, {time.perf_counter()-t_soup0:.2f}s)] "
              f"best_founder_r0={float(f2_joint[best_s]):+.1f} (256={float(f2_256[best_s]):+.1f}, 1k={float(f2_1k[best_s]):+.1f}) | "
              f"food0={float(food0_arr[0]):.1f} | val_HoF(r=1)={hof_fit:+.1f} (256={hof_val256:+.1f}, 1k={hof_val1k:+.1f}) | "
              f"1h_dom={hof_kdom:.1%}", flush=True)

    sig_init = sigma_s0 if stage == 0 else (sigma_s1 if stage == 1 else sigma_later)
    es = SepCMAES(init_dna, sigma_init=sig_init, popsize=popsize)
    hof_dna = init_dna.copy()

    plateau_cnt = 0
    hof_reset_done = False
    t0 = time.time()

    own_prefetcher = prefetcher is None
    if own_prefetcher:
        prefetcher = AsyncBatchPrefetcher(
            ROOT / "data" / "symbolic_ecology_v28.py",
            "SymbolicEcologyGeneratorV28",
            repo_root=REPO_ROOT,
        )

    try:
        gen_specs = []
        for g in range(gens):
            g_seed = seed * 100003 + (stage + 1) * 10007 + g * 9173
            gen_specs.append((
                g,
                dict(split="train", B=8, T=T, stage=stage, arm=arm, seed=g_seed, K=k_256, backward_mix=bmix),
                dict(split="train", B=b_256, T=T, stage=stage, arm=arm, seed=g_seed + 5003, K=k_256, backward_mix=bmix),
                dict(split="train", B=b_1k, T=T, stage=stage, arm=arm, seed=g_seed + 6007, K=k_1k, backward_mix=bmix),
            ))

        for g, tr_batch, conf_batch_256, conf_batch_1k in prefetcher.iter_generation_triplets(gen_specs):
            g_seed = seed * 100003 + (stage + 1) * 10007 + g * 9173
            pop, z = es.ask(rng)
            if stage == 0:
                ramp_g = min(1.0, float(g) / max(1.0, 0.85 * float(gens)))
            elif stage == 1:
                ramp_g = min(1.0, 0.35 + 0.65 * (float(g) / max(1.0, 0.60 * float(gens))))
            elif stage in (3, 4):
                ramp_g = min(1.0, 0.25 + 0.75 * (g / max(1.0, 0.65 * gens)))
            else:
                ramp_g = 1.0
            res_tr = eval_pop_on_batch_v28(lib_ev, pop, hc, hl, n_max, n_init_hid, stage,
                                           g_seed + 17, tr_batch, use_gpu=use_gpu, ramp=ramp_g)
            fit_screen = res_tr["fitness"].mean(axis=1)

            top_k = np.argsort(-fit_screen)[:12]
            if use_gpu:
                res_conf_256, res_conf_1k = eval_dual_pop_on_batch_gpu_v28(
                    lib_ev, pop[top_k], hc, hl, stage,
                    n_max, n_init_hid, g_seed + 5021, conf_batch_256,
                    n_max_1k, n_init_hid_1k, g_seed + 6029, conf_batch_1k,
                    ramp=ramp_g,
                )
            else:
                res_conf_256 = eval_pop_on_batch_v28(lib_ev, pop[top_k], hc, hl, n_max, n_init_hid, stage,
                                                     g_seed + 5021, conf_batch_256, use_gpu=False, ramp=ramp_g)
                res_conf_1k = eval_pop_on_batch_v28(lib_ev, pop[top_k], hc, hl, n_max_1k, n_init_hid_1k, stage,
                                                    g_seed + 6029, conf_batch_1k, use_gpu=False, ramp=ramp_g)
            fit_conf_256 = res_conf_256["fitness"].mean(axis=1)
            fit_conf_1k = res_conf_1k["fitness"].mean(axis=1)

            fit_conf_joint = 0.50 * fit_conf_256 + 0.50 * fit_conf_1k
            fit_rank = fit_screen.copy()
            top5_conf = top_k[np.argsort(-fit_conf_joint)[:5]]
            raw_top = 0.20 * fit_screen[top_k] + 0.80 * fit_conf_joint
            non_top_mask = np.ones(popsize, dtype=bool)
            non_top_mask[top_k] = False
            ceil_rest = float(np.max(fit_screen[non_top_mask])) if np.any(non_top_mask) else -1e9
            med_scr = float(np.median(fit_screen))
            healthy = fit_conf_joint >= (med_scr - 35.0)
            if np.any(healthy):
                shift = max(0.0, (ceil_rest + 0.5) - float(np.min(raw_top[healthy])))
            else:
                shift = 0.0
            for rank_i, cand_idx in enumerate(top_k):
                fit_rank[cand_idx] = float(raw_top[rank_i] + (shift if healthy[rank_i] else 0.0))
            es.tell(pop, z, fit_rank)

            hof_start = int(0.60 * gens) if stage == 0 else (int(0.50 * gens) if stage == 1 else 0)
            hof_ready = (g >= hof_start)
            if hof_ready and ((g % 5 == 0) or (g == gens - 1) or (g == hof_start) or (float(fit_conf_joint.max()) > hof_fit + 10.0)):
                cand_check = np.vstack([pop[top5_conf], es.mean.astype(np.float32)[None, :]])
                f_vals, f_256s, f_1ks, g_1ks, food_vals, ndoms, kdoms = eval_multiscale_hof(cand_check)
                if stage == 1 and food0 >= 20.0:
                    valid_idx = np.where(food_vals >= 10.0)[0]
                else:
                    valid_idx = np.arange(len(f_vals))
                if len(valid_idx) > 0:
                    if (stage in (0, 1)) and (not hof_reset_done):
                        hof_fit = -1e9
                        hof_reset_done = True
                    j_best = int(valid_idx[int(np.argmax(f_vals[valid_idx]))])
                    if float(f_vals[j_best]) > hof_fit + 0.5:
                        hof_fit = float(f_vals[j_best])
                        hof_val256 = float(f_256s[j_best])
                        hof_val1k = float(f_1ks[j_best])
                        hof_ginh1k = float(g_1ks[j_best])
                        hof_ndom = float(ndoms[j_best])
                        hof_kdom = float(kdoms[j_best])
                        hof_dna = cand_check[j_best].copy()
                        plateau_cnt = 0
                    else:
                        plateau_cnt += 1
                else:
                    plateau_cnt += 1

            if (g % 5 == 0 and gens <= 25) or (g % 10 == 0 and gens <= 50) or (g % 15 == 0) or (g == gens - 1):
                m_now = decode_morphogenesis(hof_dna)
                print(f"    [v28 S{stage} Arm-{arm} seed={seed} H={hc}] gen={g:3d}/{gens} (r={ramp_g:.2f}) | screen={fit_screen.max():+7.1f} | "
                      f"c256={fit_conf_256.max():+7.1f} | c1k={fit_conf_1k.max():+7.1f} | "
                      f"val_HoF={hof_fit:+7.1f} (256={hof_val256:+6.1f}, 1k={hof_val1k:+6.1f}, g1k={hof_ginh1k:.2f}) | "
                      f"1h_dom={hof_kdom:.1%} | deep={m_now['deep_interior_frac_phi']:.1%} | sig={es.sigma:.3f} | {time.time()-t0:.1f}s",
                      flush=True)

        dup_info: Dict[str, Any] = {"attempted": False, "accepted": False}
        if allow_dup and stage >= 1 and hc < 48 and plateau_cnt >= 2:
            # P0-6: Non-Destructive DupCheck (zero tail jitter, 0.00-loss neutral HoF seed,
            # dual-scale 256+1k evaluation, conservative sigma_init=0.010, no food_dup veto!)
            dup_info["attempted"] = True
            hc2, hl2 = hc * 2, hl * 2
            dup_init = duplicate_dna_jitter_v28(
                hof_dna, hc, hl, jitter_eps=0.015, rng=rng, u_dim=u_dim, jitter_tail=False
            )
            dup_hof_dna = duplicate_dna_jitter_v28(
                hof_dna, hc, hl, jitter_eps=0.0, rng=rng, u_dim=u_dim, jitter_tail=False
            )

            def eval_multiscale_hof_dup(dna_arr: np.ndarray) -> np.ndarray:
                if use_gpu:
                    r256_d, r1k_d = eval_dual_pop_on_batch_gpu_v28(
                        lib_ev, dna_arr, hc2, hl2, stage,
                        n_max, n_init_hid, seed * 71 + (stage + 1) * 19, val_hold_256,
                        n_max_1k, n_init_hid_1k, seed * 71 + (stage + 1) * 19 + 1024, val_hold_1k,
                        ramp=1.0,
                    )
                else:
                    r256_d = eval_pop_on_batch_v28(lib_ev, dna_arr, hc2, hl2, n_max, n_init_hid, stage,
                                                   seed * 71 + (stage + 1) * 19, val_hold_256, use_gpu=False, ramp=1.0)
                    r1k_d = eval_pop_on_batch_v28(lib_ev, dna_arr, hc2, hl2, n_max_1k, n_init_hid_1k, stage,
                                                  seed * 71 + (stage + 1) * 19 + 1024, val_hold_1k, use_gpu=False, ramp=1.0)
                return 0.50 * r256_d["fitness"].mean(axis=1) + 0.50 * r1k_d["fitness"].mean(axis=1)

            dup_hof_fit = float(eval_multiscale_hof_dup(dup_hof_dna)[0])
            es_dup = SepCMAES(dup_init, sigma_init=0.010, sigma_min=0.005, popsize=max(48, popsize // 2))
            dup_specs = []
            for gd in range(20):
                ds = seed * 300007 + stage * 907 + gd * 9173
                dup_specs.append((
                    gd,
                    dict(split="train", B=8, T=T, stage=stage, arm=arm, seed=ds, K=16, backward_mix=bmix),
                    dict(split="train", B=b_256, T=T, stage=stage, arm=arm, seed=ds + 5003, K=16, backward_mix=bmix),
                    dict(split="train", B=b_1k, T=T, stage=stage, arm=arm, seed=ds + 6007, K=k_1k, backward_mix=bmix),
                ))
            for gd, b_d, cf256_d, cf1k_d in prefetcher.iter_generation_triplets(dup_specs):
                ds = seed * 300007 + stage * 907 + gd * 9173
                p_d, z_d = es_dup.ask(rng)
                r_d = eval_pop_on_batch_v28(lib_ev, p_d, hc2, hl2, n_max, n_init_hid, stage, ds + 13, b_d, use_gpu=use_gpu, ramp=1.0)
                f_scr_d = r_d["fitness"].mean(axis=1)
                top_kd = np.argsort(-f_scr_d)[:12]
                if use_gpu:
                    rc256_d, rc1k_d = eval_dual_pop_on_batch_gpu_v28(
                        lib_ev, p_d[top_kd], hc2, hl2, stage,
                        n_max, n_init_hid, ds + 5021, cf256_d,
                        n_max_1k, n_init_hid_1k, ds + 6029, cf1k_d,
                        ramp=1.0,
                    )
                else:
                    rc256_d = eval_pop_on_batch_v28(lib_ev, p_d[top_kd], hc2, hl2, n_max, n_init_hid, stage,
                                                    ds + 5021, cf256_d, use_gpu=False, ramp=1.0)
                    rc1k_d = eval_pop_on_batch_v28(lib_ev, p_d[top_kd], hc2, hl2, n_max_1k, n_init_hid_1k, stage,
                                                   ds + 6029, cf1k_d, use_gpu=False, ramp=1.0)
                f_conf_d = 0.50 * rc256_d["fitness"].mean(axis=1) + 0.50 * rc1k_d["fitness"].mean(axis=1)
                f_rank_d = f_scr_d.copy()
                raw_top_d = 0.20 * f_scr_d[top_kd] + 0.80 * f_conf_d
                non_top_d = np.ones(len(f_scr_d), dtype=bool)
                non_top_d[top_kd] = False
                ceil_rest_d = float(np.max(f_scr_d[non_top_d])) if np.any(non_top_d) else -1e9
                med_scr_d = float(np.median(f_scr_d))
                healthy_d = f_conf_d >= (med_scr_d - 35.0)
                shift_d = max(0.0, (ceil_rest_d + 0.5) - float(np.min(raw_top_d[healthy_d]))) if np.any(healthy_d) else 0.0
                for ri_d, ci_d in enumerate(top_kd):
                    f_rank_d[ci_d] = float(raw_top_d[ri_d] + (shift_d if healthy_d[ri_d] else 0.0))
                es_dup.tell(p_d, z_d, f_rank_d)
                if (gd % 5 == 0) or (gd == 19) or (float(f_conf_d.max()) > dup_hof_fit + 5.0):
                    top3_d = top_kd[np.argsort(-f_conf_d)[:3]]
                    chk_d = np.vstack([p_d[top3_d], es_dup.mean.astype(np.float32)[None, :]])
                    fv_d = eval_multiscale_hof_dup(chk_d)
                    jb_d = int(np.argmax(fv_d))
                    if float(fv_d[jb_d]) > dup_hof_fit + 0.5:
                        dup_hof_fit = float(fv_d[jb_d])
                        dup_hof_dna = chk_d[jb_d].copy()

            cand_dup = dup_hof_dna
            pair_batch = gen.generate_batch("validation", B=128, T=T, stage=stage, arm=arm,
                                            seed=seed * 901 + stage * 43, K=16, backward_mix=bmix)
            r_base128 = eval_pop_on_batch_v28(lib_ev, hof_dna, hc, hl, n_max, n_init_hid, stage,
                                              seed * 911 + stage, pair_batch, use_gpu=use_gpu, ramp=1.0)
            r_dup128 = eval_pop_on_batch_v28(lib_ev, cand_dup, hc2, hl2, n_max, n_init_hid, stage,
                                             seed * 911 + stage, pair_batch, use_gpu=use_gpu, ramp=1.0)
            pair_batch_1k = gen.generate_batch("validation", B=16, T=T, stage=stage, arm=arm,
                                               seed=seed * 901 + stage * 43 + 1024, K=k_1k, backward_mix=bmix)
            r_base1k = eval_pop_on_batch_v28(lib_ev, hof_dna, hc, hl, n_max_1k, n_init_hid_1k, stage,
                                             seed * 911 + stage + 1024, pair_batch_1k, use_gpu=use_gpu, ramp=1.0)
            r_dup1k = eval_pop_on_batch_v28(lib_ev, cand_dup, hc2, hl2, n_max_1k, n_init_hid_1k, stage,
                                            seed * 911 + stage + 1024, pair_batch_1k, use_gpu=use_gpu, ramp=1.0)
            diffs = r_dup128["fitness"][0] - r_base128["fitness"][0]
            m_diff = float(diffs.mean())
            se_diff = float(diffs.std(ddof=1)) / math.sqrt(128.0)
            lcb90 = m_diff - 1.645 * se_diff
            m_diff_1k = float((r_dup1k["fitness"][0] - r_base1k["fitness"][0]).mean())
            dup_info.update({"mean_diff_128": m_diff, "lcb90_128": lcb90, "mean_diff_1k": m_diff_1k,
                             "from_bytes": dna_float_count(hc, hl, u_dim=u_dim) * 4, "to_bytes": dna_float_count(hc2, hl2, u_dim=u_dim) * 4})
            print(f"    [DupCheck v28 S{stage} Arm-{arm} seed={seed}] {hc}->{hc2}: paired_128 diff={m_diff:+.2f}, LCB90={lcb90:+.2f}, diff_1k={m_diff_1k:+.2f}",
                  flush=True)
            if m_diff > 2.0 and lcb90 > 0.0 and m_diff_1k >= -2.0:
                hof_dna = cand_dup
                hc, hl = hc2, hl2
                dup_info["accepted"] = True
    finally:
        if own_prefetcher and prefetcher is not None:
            prefetcher.close()

    blind_batch = gen.generate_batch("test", B=64, T=T, stage=stage, arm=arm,
                                     seed=900000 + seed * 131 + (stage + 1) * 17, K=k_256, backward_mix=False)
    res_blind = eval_pop_on_batch_v28(lib64, hof_dna, hc, hl, n_max, n_init_hid, stage,
                                      800000 + seed * 131 + (stage + 1), blind_batch, use_gpu=False, plasticity_on=True, num_threads=12, ramp=1.0)
    res_noplast = eval_pop_on_batch_v28(lib64, hof_dna, hc, hl, n_max, n_init_hid, stage,
                                        800000 + seed * 131 + (stage + 1), blind_batch, use_gpu=False, plasticity_on=False, num_threads=12, ramp=1.0)

    st_blind = summarize_res_v28(res_blind[0])
    st_np = summarize_res_v28(res_noplast[0])
    st_blind["no_plast_fitness"] = st_np["fitness_mean"]
    st_blind["delta_L_phi"] = st_blind["fitness_mean"] - st_np["fitness_mean"]
    st_blind["dna_bytes"] = int(dna_float_count(hc, hl, u_dim=u_dim) * 4)
    st_blind["hc"] = hc
    st_blind["hl"] = hl
    st_blind["val_hof"] = hof_fit
    st_blind["val_256_hof"] = hof_val256
    st_blind["val_1k_hof"] = hof_val1k
    st_blind["g_inh_1k_hof"] = hof_ginh1k
    st_blind["val_nursery_chord_dom"] = hof_ndom
    st_blind["val_known_1hop_chord_dom"] = hof_kdom
    st_blind["morphogenesis"] = decode_morphogenesis(hof_dna)
    st_blind["duplication"] = dup_info
    st_blind["wall_sec"] = round(time.time() - t0, 2)
    print(f"  ==> [BLIND FP64 v28 S{stage} Arm-{arm} seed={seed} ({st_blind['dna_bytes']} B)] "
          f"Fit={st_blind['fitness_mean']:+.2f} | [NO_PLAST]={st_blind['no_plast_fitness']:+.2f} | "
          f"dL_phi={st_blind['delta_L_phi']:+.2f} | Repro={st_blind['repro_mean']:.2f} | "
          f"nurs=({st_blind['nursery_acc']:.1%}, dom={st_blind['nursery_chord_dom']:.1%}) | "
          f"1h_dom={st_blind['known_1hop_chord_dom']:.1%} | "
          f"L1/2/3=({st_blind['seq_l1_acc']:.0%}/{st_blind['seq_l2_acc']:.0%}/{st_blind['seq_l3_acc']:.0%}) | "
          f"mut={st_blind['post_mut_acc']:.1%} | "
          f"2hF/L=({st_blind['flow_2hop_acc']:.1%}/{st_blind['flow_2hop_late_acc']:.1%}) | "
          f"trust={st_blind['trust_acc']:.1%} | clamp={st_blind['max_abs_listen_motor_clamp']:.1e} | "
          f"actH={st_blind['mean_active_hid']:.1f} (gInh={st_blind['g_inh_final']:.2f}) | prS={st_blind['prose_silence']:.1%}",
          flush=True)
    return hof_dna, hc, hl, st_blind


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=str, default="C", choices=["A", "B", "C"])
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--gens", type=int, default=75)
    ap.add_argument("--gens-s0", type=int, default=80)
    ap.add_argument("--gens-s1", type=int, default=90)
    ap.add_argument("--popsize", type=int, default=96)
    ap.add_argument("--hc", type=int, default=16)
    ap.add_argument("--hl", type=int, default=16)
    ap.add_argument("--u-dim", type=int, default=4)
    ap.add_argument("--sigma-s0", type=float, default=0.065)
    ap.add_argument("--sigma-s1", type=float, default=0.030)
    ap.add_argument("--sigma-later", type=float, default=0.035)
    ap.add_argument("--init-dna", type=str, default="")
    ap.add_argument("--seq-len", type=int, default=2200)
    ap.add_argument("--n-max", type=int, default=256)
    ap.add_argument("--n-init-hid", type=int, default=160)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--no-dendrite", action="store_true")
    ap.add_argument("--verify-parity-only", action="store_true")
    ap.add_argument("--bench-gpu-speed", action="store_true")
    ap.add_argument("--write-perf-receipt", action="store_true")
    ap.add_argument("--phase0-probe", action="store_true")
    ap.add_argument("--out-dir", type=str, default="results/streamlm_v28")
    args = ap.parse_args()

    use_gpu = not args.cpu_only
    u_dim = int(args.u_dim)
    n_sm = query_gpu_sm_count(default_sm=84, probe_device=use_gpu)
    libs = compile_streamlm_v28_libs(ROOT, build_gpu=use_gpu, no_dendrite=args.no_dendrite, u_dim=u_dim)
    gen = SymbolicEcologyGeneratorV28()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.write_perf_receipt:
        idle_w = query_gpu_power_watts() or 50.0
        from experiments.meta_warmup_v28 import benchmark_stage_a_step_ms
        stage_a_ms = benchmark_stage_a_step_ms(
            gen, hc=args.hc, hl=args.hl, u_dim=u_dim, n_max=args.n_max, B=8, T=148,
        )
        print(f"  [Perf Receipt Stage-A] compiled Meta-BPTT steady-state: {stage_a_ms:.1f} ms/step (idle_power={idle_w:.1f}W)", flush=True)
        speed = bench_gpu_speed_v28(
            libs, gen, n_max=args.n_max, n_init_hid=args.n_init_hid,
            popsize=args.popsize, T=args.seq_len, u_dim=u_dim, n_sm=n_sm,
            idle_watts_before=idle_w,
        )
        receipt = record_and_verify_perf_receipt(
            ROOT,
            stage_a_step_ms=stage_a_ms,
            stage_b_gen_wall_ms=speed["total_ms_per_gen"],
            stage_b_gpu_kernel_ms=speed["gpu_kernel_ms_per_gen"],
            conf1k_blocks=12 * int(speed["b_1k"]),
            gpu_sm_count=n_sm,
            stressed_stage_b_gen_wall_ms=speed["stressed_total_ms_per_gen"],
            stressed_max_wL1_1k=speed["stressed_max_wL1_1k"],
            mean_gpu_power_watts=speed["mean_gpu_power_watts"],
            idle_gpu_power_watts=speed["idle_gpu_power_watts"],
            seeds_count=3,
            stage_a_steps_per_seed=0,
            stage_b_gens_per_seed=395,
        )
        print("[Gate-4B PERF_RECEIPT.json PASS]", json.dumps(receipt, indent=2), flush=True)
        return

    if use_gpu and (not args.phase0_probe):
        parity = verify_cuda_parity_v28(libs, gen, u_dim=u_dim)
        if args.bench_gpu_speed or args.verify_parity_only:
            speed = bench_gpu_speed_v28(libs, gen, n_max=args.n_max, n_init_hid=args.n_init_hid,
                                        popsize=args.popsize, T=args.seq_len, u_dim=u_dim, n_sm=n_sm)
            parity["gpu_speed_benchmark"] = speed
        (out_dir / "parity_v28_5080.json").write_text(json.dumps(parity, indent=2))
        if args.verify_parity_only:
            print("[Parity] 8/8 StreamLM v28 RTX 5080 Coalesced CUDA (Stage 0 + N=256 + N=1,024) <-> CPU parity & speed verified!")
            return

    rng0 = np.random.default_rng(args.seed * 7919 + ord(args.arm[0]))
    hc, hl = int(args.hc), int(args.hl)
    from_meta_founder = False
    if args.init_dna:
        p_init = Path(args.init_dna)
        if not p_init.is_absolute():
            p_init = ROOT / p_init
        raw_init = np.frombuffer(p_init.read_bytes(), dtype=np.float32).copy()
        exp_f = dna_float_count(hc, hl, u_dim=u_dim)
        if raw_init.size != exp_f:
            raise ValueError(f"--init-dna float count {raw_init.size} != expected {exp_f} for H=({hc},{hl}), u_dim={u_dim}")
        curr_dna = raw_init
        from_meta_founder = True
        print(f"[Stage-B Darwinian Init] Loaded Stage-A Meta-BPTT founder: {p_init.name} ({raw_init.size*4} B, H={hc}, u_dim={u_dim})", flush=True)
    else:
        curr_dna = init_decrutched_dna_v28(hc, hl, rng0, u_dim=u_dim)

    tag_dend = "nodend" if args.no_dendrite else "dend"

    if args.phase0_probe:
        with AsyncBatchPrefetcher(
            ROOT / "data" / "symbolic_ecology_v28.py",
            "SymbolicEcologyGeneratorV28",
            repo_root=REPO_ROOT,
        ) as prefetcher:
            s0_dna, hc, hl, st0_rep = evolve_stage_v28(
                libs=libs, gen=gen, stage=0, arm=args.arm, seed=args.seed,
                init_dna=curr_dna, hc=hc, hl=hl, gens=args.gens_s0, popsize=args.popsize,
                T=args.seq_len, n_max=args.n_max, n_init_hid=args.n_init_hid, use_gpu=use_gpu,
                sigma_s0=args.sigma_s0, sigma_s1=args.sigma_s1, sigma_later=args.sigma_later,
                from_meta_founder=from_meta_founder, u_dim=u_dim,
                prefetcher=prefetcher, n_sm=n_sm, allow_dup=False,
            )
            (out_dir / f"phase0_v28_arm{args.arm}_s0_seed{args.seed}_H{hc}.bin").write_bytes(s0_dna.astype(np.float32).tobytes())
            curr_dna, hc, hl, st_rep = evolve_stage_v28(
                libs=libs, gen=gen, stage=1, arm=args.arm, seed=args.seed,
                init_dna=s0_dna, hc=hc, hl=hl, gens=args.gens_s1, popsize=args.popsize,
                T=args.seq_len, n_max=args.n_max, n_init_hid=args.n_init_hid, use_gpu=use_gpu,
                sigma_s0=args.sigma_s0, sigma_s1=args.sigma_s1, sigma_later=args.sigma_later,
                from_meta_founder=True, u_dim=u_dim,
                prefetcher=prefetcher, n_sm=n_sm, allow_dup=False,
            )
            (out_dir / f"phase0_v28_arm{args.arm}_s1_seed{args.seed}_H{hc}.bin").write_bytes(curr_dna.astype(np.float32).tobytes())
        p0_batch = gen.generate_batch("test", B=16, T=args.seq_len, stage=1, arm=args.arm,
                                      seed=900000 + args.seed * 131 + 34, K=16, backward_mix=False)
        diag = probe_v28_diagnostics_cpu(
            libs["cpu64"], curr_dna, hc, hl, args.n_max, args.n_init_hid, 1,
            800000 + args.seed * 131 + 2, p0_batch, n_streams=8,
        )
        st_rep["stage0"] = st0_rep
        st_rep["v28_diagnostics"] = diag
        p0_json = out_dir / f"phase0_v28_arm{args.arm}_seed{args.seed}.json"
        p0_json.write_text(json.dumps(st_rep, indent=2))
        print(f"[Phase-0 Probe v28 Done] Saved {p0_json.name} | "
              f"S0(val_HoF={st0_rep['val_hof']:+.2f}, blind_Fit={st0_rep['fitness_mean']:+.2f}, 1h_dom={st0_rep['known_1hop_chord_dom']:.1%}, dL={st0_rep['delta_L_phi']:+.2f}) -> "
              f"S1_adult(val_HoF={st_rep['val_hof']:+.2f}, blind_Fit={st_rep['fitness_mean']:+.2f}, 1h_dom={st_rep['known_1hop_chord_dom']:.1%}, dL={st_rep['delta_L_phi']:+.2f}) | "
              f"clamp={st_rep['max_abs_listen_motor_clamp']:.1e} | "
              f"th_m={diag['th_motor']:.3f} th_c={diag['th_cort_eff']:.3f} "
              f"W_coch(diag={diag['w_coch_motor_diag']:+.3f}, off={diag['w_coch_motor_offdiag']:+.3f}) "
              f"W_cortM_L1={diag['w_cort_motor_l1']:.1f}", flush=True)
        return

    lineage_log: Dict[str, Any] = {
        "version": "v28",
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

    stage_gens_map = {
        0: int(args.gens_s0),
        1: int(args.gens_s1),
        2: int(args.gens),
        3: int(args.gens),
        4: int(args.gens),
    }

    with AsyncBatchPrefetcher(
        ROOT / "data" / "symbolic_ecology_v28.py",
        "SymbolicEcologyGeneratorV28",
        repo_root=REPO_ROOT,
    ) as prefetcher:
        for stg in (0, 1, 2, 3, 4):
            stg_gens = stage_gens_map[stg]
            curr_dna, hc, hl, st_rep = evolve_stage_v28(
                libs=libs, gen=gen, stage=stg, arm=args.arm, seed=args.seed,
                init_dna=curr_dna, hc=hc, hl=hl, gens=stg_gens, popsize=args.popsize,
                T=args.seq_len, n_max=args.n_max, n_init_hid=args.n_init_hid, use_gpu=use_gpu,
                sigma_s0=args.sigma_s0, sigma_s1=args.sigma_s1, sigma_later=args.sigma_later,
                from_meta_founder=(from_meta_founder or stg > 0), u_dim=u_dim,
                prefetcher=prefetcher, n_sm=n_sm, allow_dup=(stg >= 1),
            )
            bin_name = f"v28_{tag_dend}_arm{args.arm}_s{stg}_seed{args.seed}_H{hc}.bin"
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

    out_json = out_dir / f"lineage_v28_{tag_dend}_arm{args.arm}_seed{args.seed}.json"
    out_json.write_text(json.dumps(lineage_log, indent=2))
    print(f"[Done] Saved {out_json.name}")


if __name__ == "__main__":
    main()
