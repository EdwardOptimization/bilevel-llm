"""
StreamLM v61 — Supercritical Native C++17 FP64 Blind Battery (N=512 & N=1,024 + Paired Zero-Cortex),
Iso-Task K=25 Blind Width Sweep (N=64..4,096 per seed & N=64..16,384 full audit), Locked [BL-Gate-3]
9-Rung L1(K=48) Dual-Ruler Scaling Audit, Deterministic 2-Seed Supercritical N=1,024 Germination Gate,
and 100k Non-Senescent Marathon (`experiments/audit_streamlm_v61.py`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.streamlm_harness import summarize_rollout_res  # noqa: E402
from data.symbolic_ecology_v61 import (  # noqa: E402
    STAGE_LEGACY_V16,
    SymbolicEcologyGeneratorV61,
    compile_streamlm_v61_libs,
    decode_morphogenesis_v61,
    eval_marathon_cpu_v61,
    eval_pop_on_batch_v61,
    probe_v61_diagnostics_cpu,
)


def summarize_res_v61(res: np.ndarray) -> Dict[str, float]:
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


def mean_sd(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()) if arr.size else 0.0,
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "per_seed": [float(x) for x in vals],
    }


def _bind_probe_n_elig_post(lib: ctypes.CDLL) -> None:
    if getattr(lib, "_slm61_elig_bound", False):
        return
    lib.slm61_probe_n_elig_post.restype = ctypes.c_int
    lib.slm61_probe_n_elig_post.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib._slm61_elig_bound = True  # type: ignore[attr-defined]


def probe_n_elig_post_cpu_v61(
    lib: ctypes.CDLL,
    dna_raw: np.ndarray,
    hc: int,
    hl: int,
    n_max: int,
    n_init_hid: int,
    stage: int,
    base_seed: int,
    batch: Dict[str, Any],
    n_streams: int = 4,
) -> Dict[str, float]:
    """Measure exact mean/max active postsynaptic eligibility count n_elig_post(N) on CPU."""
    _bind_probe_n_elig_post(lib)
    dna_c = np.ascontiguousarray(dna_raw.reshape(-1), dtype=np.float32)
    B = min(int(n_streams), int(batch["u8"].shape[0]))
    T = int(batch["u8"].shape[1])
    m_list, x_list, ah_list, g_list = [], [], [], []
    for b in range(B):
        m_ep, x_ep, m_ah, g_f = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        life_seed = (int(base_seed) ^ ((b + 1) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
        rc = lib.slm61_probe_n_elig_post(
            dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hc, hl, n_max, n_init_hid, stage, ctypes.c_uint64(life_seed), T,
            batch["u8"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["spk"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            batch["win_id"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            batch["win_start"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            batch["win_tgt"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["win_len"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["win_trap"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["win_cat"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["perm_phon"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(batch["num_wins"][b]),
            ctypes.byref(m_ep), ctypes.byref(x_ep), ctypes.byref(m_ah), ctypes.byref(g_f),
        )
        if rc != 0:
            raise RuntimeError(f"slm61_probe_n_elig_post failed rc={rc} at N={n_max}")
        m_list.append(float(m_ep.value))
        x_list.append(float(x_ep.value))
        ah_list.append(float(m_ah.value))
        g_list.append(float(g_f.value))
    return {
        "mean_n_elig_post": float(np.mean(m_list)) if m_list else 0.0,
        "max_n_elig_post": float(np.max(x_list)) if x_list else 0.0,
        "mean_active_hid": float(np.mean(ah_list)) if ah_list else 0.0,
        "g_inh_final": float(np.mean(g_list)) if g_list else 0.0,
    }


def _slice_batch(batch: Dict[str, Any], n: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1:
            out[k] = np.ascontiguousarray(v[:n])
        else:
            out[k] = v
    return out


def eval_champion_quick_s0_s1_v61(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV61,
    dna: np.ndarray,
    hc: int,
    hl: int,
    seed: int,
    arm: str = "C",
    n_max: int = 512,
    n_init_hid: int = 400,
    T: int = 2200,
    n_streams: int = 32,
    threads: int = 12,
    tag: str = "phase1_S0",
) -> Dict[str, Any]:
    """Fast B=32 FP64 (S0, S1) at BOTH N=512 (H=400) and N=1,024 (H=896) + paired zero_cortex + diagnostics."""
    lib64 = libs["cpu64"]
    stages_512: Dict[str, Any] = {}
    stages_1k: Dict[str, Any] = {}
    zc_s0, dc_s0_512, dc_s0_1k = 0.0, 0.0, 0.0
    zc_s1, dc_s1_512, dc_s1_1k = 0.0, 0.0, 0.0
    for stg in (0, 1):
        k_stg = 36 if stg == 0 else 25
        b_test = gen.generate_batch(
            "test", B=n_streams, T=T, stage=stg, arm=arm,
            seed=905000 + seed * 131 + stg * 17, K=k_stg, backward_mix=False,
        )
        r_512 = eval_pop_on_batch_v61(
            lib64, dna, hc, hl, n_max, n_init_hid, stg,
            805000 + seed * 131 + stg, b_test, use_gpu=False, plasticity_on=True, num_threads=threads,
        )
        r_np512 = eval_pop_on_batch_v61(
            lib64, dna, hc, hl, n_max, n_init_hid, stg,
            805000 + seed * 131 + stg, b_test, use_gpu=False, plasticity_on=False, num_threads=threads,
        )
        r_1k = eval_pop_on_batch_v61(
            lib64, dna, hc, hl, 1024, 896, stg,
            805000 + seed * 131 + stg, b_test, use_gpu=False, plasticity_on=True, num_threads=threads,
        )
        r_np1k = eval_pop_on_batch_v61(
            lib64, dna, hc, hl, 1024, 896, stg,
            805000 + seed * 131 + stg, b_test, use_gpu=False, plasticity_on=False, num_threads=threads,
        )
        r_zc = eval_pop_on_batch_v61(
            lib64, dna, hc, hl, 64, 0, stg,
            805000 + seed * 131 + stg, b_test, use_gpu=False,
            plasticity_on=True, mitosis_on=False, num_threads=threads,
        )
        st512 = summarize_res_v61(r_512[0])
        st512_np = summarize_res_v61(r_np512[0])
        st1k = summarize_res_v61(r_1k[0])
        st1k_np = summarize_res_v61(r_np1k[0])
        st_zc = summarize_res_v61(r_zc[0])

        zc_fit = st_zc["fitness_mean"]
        st512["no_plast_fitness"] = st512_np["fitness_mean"]
        st512["delta_L_phi"] = st512["fitness_mean"] - st512_np["fitness_mean"]
        st512[f"zero_cortex_S{stg}_fit"] = zc_fit
        st512[f"delta_cortex_S{stg}"] = st512["fitness_mean"] - zc_fit

        st1k["no_plast_fitness"] = st1k_np["fitness_mean"]
        st1k["delta_L_phi"] = st1k["fitness_mean"] - st1k_np["fitness_mean"]
        st1k[f"zero_cortex_S{stg}_fit"] = zc_fit
        st1k[f"delta_cortex_S{stg}_1k"] = st1k["fitness_mean"] - zc_fit

        if stg == 0:
            zc_s0, dc_s0_512, dc_s0_1k = zc_fit, st512["delta_cortex_S0"], st1k["delta_cortex_S0_1k"]
        else:
            zc_s1, dc_s1_512, dc_s1_1k = zc_fit, st512["delta_cortex_S1"], st1k["delta_cortex_S1_1k"]
        stages_512[f"S{stg}"] = st512
        stages_1k[f"S{stg}"] = st1k
        print(
            f"    [QUICK FP64 {tag} S{stg} seed={seed}] zc={zc_fit:+6.2f} | "
            f"N512={st512['fitness_mean']:+7.2f}(dCort={st512[f'delta_cortex_S{stg}']:+6.2f}, dL={st512['delta_L_phi']:+6.2f}, actH={st512['mean_active_hid']:.1f}) | "
            f"N1k={st1k['fitness_mean']:+7.2f}(dCort={st1k[f'delta_cortex_S{stg}_1k']:+6.2f}, dL={st1k['delta_L_phi']:+6.2f}, actH={st1k['mean_active_hid']:.1f}, gInh={st1k['g_inh_final']:.2f})",
            flush=True,
        )
    b_diag_s0 = gen.generate_batch("test", B=16, T=T, stage=0, arm=arm, seed=905000 + seed * 131, K=36, backward_mix=False)
    b_diag_s1 = gen.generate_batch("test", B=16, T=T, stage=1, arm=arm, seed=905000 + seed * 131 + 17, K=25, backward_mix=False)
    diag_s0_512 = probe_v61_diagnostics_cpu(lib64, dna, hc, hl, n_max, n_init_hid, 0, 805000 + seed * 131, b_diag_s0, n_streams=8)
    diag_s1_512 = probe_v61_diagnostics_cpu(lib64, dna, hc, hl, n_max, n_init_hid, 1, 805000 + seed * 131 + 1, b_diag_s1, n_streams=8)
    diag_s0_1k = probe_v61_diagnostics_cpu(lib64, dna, hc, hl, 1024, 896, 0, 805000 + seed * 131, b_diag_s0, n_streams=8)
    diag_s1_1k = probe_v61_diagnostics_cpu(lib64, dna, hc, hl, 1024, 896, 1, 805000 + seed * 131 + 1, b_diag_s1, n_streams=8)
    ep_s0_512 = probe_n_elig_post_cpu_v61(lib64, dna, hc, hl, n_max, n_init_hid, 0, 805000 + seed * 131, b_diag_s0, n_streams=4)
    ep_s0_1k = probe_n_elig_post_cpu_v61(lib64, dna, hc, hl, 1024, 896, 0, 805000 + seed * 131, b_diag_s0, n_streams=4)
    diag_s0_512["mean_n_elig_post"] = ep_s0_512["mean_n_elig_post"]
    diag_s0_1k["mean_n_elig_post"] = ep_s0_1k["mean_n_elig_post"]
    print(
        f"    [Diag {tag} seed={seed}] N512 W_cortM_L1=(S0:{diag_s0_512['w_cort_motor_l1']:.2f}, S1:{diag_s1_512['w_cort_motor_l1']:.2f}, nEligP={ep_s0_512['mean_n_elig_post']:.1f}) | "
        f"N1k W_cortM_L1=(S0:{diag_s0_1k['w_cort_motor_l1']:.2f}, S1:{diag_s1_1k['w_cort_motor_l1']:.2f}, nEligP={ep_s0_1k['mean_n_elig_post']:.1f}) | "
        f"th_m={diag_s1_1k['th_motor']:.3f}, th_c1k={diag_s1_1k['th_cort_eff']:.3f}",
        flush=True,
    )

    # Exact Blind FP64 Width Scaling on phase1_S0 champion across N in [64, 512, 1024, 2048, 4096]:
    # S0 + S1_L1 + exact mean_n_elig_post(N) for direct paired comparison vs v41/v42!
    phase1_width_fp64: Dict[str, Any] = {}
    b_s0_w = gen.generate_batch("test", B=16, T=T, stage=0, arm=arm, seed=905500 + seed * 131, K=36, backward_mix=False, max_seq_len=1)
    b_s1l1_w = gen.generate_batch("test", B=16, T=T, stage=1, arm=arm, seed=905500 + seed * 131 + 17, K=25, backward_mix=False, max_seq_len=1)
    for nm_w, nh_w, b_cnt_w, thr_w in [
        (64,   0,    16, threads),
        (512,  448,  16, threads),
        (1024, 960,  16, threads),
        (2048, 1984, 8,  min(threads, 8)),
        (4096, 4032, 8,  min(threads, 8)),
    ]:
        bs0_u = b_s0_w if b_cnt_w == 16 else _slice_batch(b_s0_w, b_cnt_w)
        bs1_u = b_s1l1_w if b_cnt_w == 16 else _slice_batch(b_s1l1_w, b_cnt_w)
        r_s0_w = eval_pop_on_batch_v61(
            lib64, dna, hc, hl, nm_w, nh_w, 0, 805500 + seed * 131, bs0_u,
            use_gpu=False, plasticity_on=True, mitosis_on=(nm_w > 64), num_threads=thr_w,
        )
        r_s1_w = eval_pop_on_batch_v61(
            lib64, dna, hc, hl, nm_w, nh_w, 1, 805500 + seed * 131 + 1, bs1_u,
            use_gpu=False, plasticity_on=True, mitosis_on=(nm_w > 64), num_threads=thr_w,
        )
        sr_s0_w = summarize_res_v61(r_s0_w[0])
        sr_s1_w = summarize_res_v61(r_s1_w[0])
        ep_s0_w = probe_n_elig_post_cpu_v61(lib64, dna, hc, hl, nm_w, nh_w, 0, 805500 + seed * 131, bs0_u, n_streams=2)
        ep_s1_w = probe_n_elig_post_cpu_v61(lib64, dna, hc, hl, nm_w, nh_w, 1, 805500 + seed * 131 + 1, bs1_u, n_streams=2)
        phase1_width_fp64[f"N{nm_w}_H{nh_w}"] = {
            "n_max": nm_w, "n_hid": nh_w, "b_streams": b_cnt_w,
            "S0_fitness": sr_s0_w["fitness_mean"],
            "S0_known_acc": sr_s0_w["known_1hop_acc"],
            "S0_1h_dom": sr_s0_w["known_1hop_chord_dom"],
            "S0_actH": sr_s0_w["mean_active_hid"],
            "S0_g_inh": sr_s0_w["g_inh_final"],
            "S0_deep": sr_s0_w["deep_interior_frac"],
            "S0_mean_n_elig_post": ep_s0_w["mean_n_elig_post"],
            "S0_max_n_elig_post": ep_s0_w["max_n_elig_post"],
            "S1_L1_fitness": sr_s1_w["fitness_mean"],
            "S1_L1_known_acc": sr_s1_w["known_1hop_acc"],
            "S1_L1_1h_dom": sr_s1_w["known_1hop_chord_dom"],
            "S1_L1_actH": sr_s1_w["mean_active_hid"],
            "S1_L1_g_inh": sr_s1_w["g_inh_final"],
            "S1_L1_mean_n_elig_post": ep_s1_w["mean_n_elig_post"],
            "S1_L1_max_n_elig_post": ep_s1_w["max_n_elig_post"],
        }
    w_s0_str = " | ".join(
        f"N{v['n_max']}={v['S0_fitness']:+.1f}(ep={v['S0_mean_n_elig_post']:.1f},actH={v['S0_actH']:.1f},g={v['S0_g_inh']:.2f})"
        for v in phase1_width_fp64.values()
    )
    w_s1_str = " | ".join(
        f"N{v['n_max']}={v['S1_L1_fitness']:+.1f}(ep={v['S1_L1_mean_n_elig_post']:.1f},acc={v['S1_L1_known_acc']:.1%})"
        for v in phase1_width_fp64.values()
    )
    print(f"    [FP64 Width Scale {tag} S0    seed={seed}] {w_s0_str}", flush=True)
    print(f"    [FP64 Width Scale {tag} S1_L1 seed={seed}] {w_s1_str}", flush=True)

    return {
        "n_streams": n_streams,
        "stages": stages_512,
        "stages_1k": stages_1k,
        "zero_cortex_S0_fit": zc_s0,
        "delta_cortex_S0": dc_s0_512,
        "delta_cortex_S0_1k": dc_s0_1k,
        "zero_cortex_S1_fit": zc_s1,
        "delta_cortex_S1": dc_s1_512,
        "delta_cortex_S1_1k": dc_s1_1k,
        "diagnostics_S0_512": diag_s0_512,
        "diagnostics_S1_512": diag_s1_512,
        "diagnostics_S0_1k": diag_s0_1k,
        "diagnostics_S1_1k": diag_s1_1k,
        "phase1_S0_width_scaling_fp64": phase1_width_fp64,
        "morphogenesis": decode_morphogenesis_v61(dna),
    }


def eval_champion_quick_s1_l1_v61(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV61,
    dna: np.ndarray,
    hc: int,
    hl: int,
    seed: int,
    arm: str = "C",
    n_max: int = 512,
    n_init_hid: int = 400,
    T: int = 2200,
    n_streams: int = 64,
    threads: int = 12,
    tag: str = "phase2a_S1_L1",
) -> Dict[str, Any]:
    """Blind FP64 (B=64, N=512 & N=1,024 + paired zero_cortex + diagnostics) on Stage 1 L=1 AND Stage 1 full (L=1..3)."""
    lib64 = libs["cpu64"]
    out_512: Dict[str, Any] = {}
    out_1k: Dict[str, Any] = {}
    for label, mseq in (("S1_L1", 1), ("S1_full", 3)):
        b_test = gen.generate_batch(
            "test", B=n_streams, T=T, stage=1, arm=arm,
            seed=906000 + seed * 131 + mseq * 17, K=25, backward_mix=False, max_seq_len=mseq,
        )
        r_512 = eval_pop_on_batch_v61(
            lib64, dna, hc, hl, n_max, n_init_hid, 1,
            806000 + seed * 131 + mseq, b_test, use_gpu=False, plasticity_on=True, num_threads=threads,
        )
        r_np512 = eval_pop_on_batch_v61(
            lib64, dna, hc, hl, n_max, n_init_hid, 1,
            806000 + seed * 131 + mseq, b_test, use_gpu=False, plasticity_on=False, num_threads=threads,
        )
        r_1k = eval_pop_on_batch_v61(
            lib64, dna, hc, hl, 1024, 896, 1,
            806000 + seed * 131 + mseq, b_test, use_gpu=False, plasticity_on=True, num_threads=threads,
        )
        r_np1k = eval_pop_on_batch_v61(
            lib64, dna, hc, hl, 1024, 896, 1,
            806000 + seed * 131 + mseq, b_test, use_gpu=False, plasticity_on=False, num_threads=threads,
        )
        r_zc = eval_pop_on_batch_v61(
            lib64, dna, hc, hl, 64, 0, 1,
            806000 + seed * 131 + mseq, b_test, use_gpu=False,
            plasticity_on=True, mitosis_on=False, num_threads=threads,
        )
        st512 = summarize_res_v61(r_512[0])
        st512_np = summarize_res_v61(r_np512[0])
        st1k = summarize_res_v61(r_1k[0])
        st1k_np = summarize_res_v61(r_np1k[0])
        st_zc = summarize_res_v61(r_zc[0])
        zc_fit = st_zc["fitness_mean"]

        st512["no_plast_fitness"] = st512_np["fitness_mean"]
        st512["delta_L_phi"] = st512["fitness_mean"] - st512_np["fitness_mean"]
        st512["zero_cortex_fit"] = zc_fit
        st512["delta_cortex"] = st512["fitness_mean"] - zc_fit

        st1k["no_plast_fitness"] = st1k_np["fitness_mean"]
        st1k["delta_L_phi"] = st1k["fitness_mean"] - st1k_np["fitness_mean"]
        st1k["zero_cortex_fit"] = zc_fit
        st1k["delta_cortex_1k"] = st1k["fitness_mean"] - zc_fit

        out_512[label] = st512
        out_1k[label] = st1k
        print(
            f"    [BLIND FP64 {tag} {label} seed={seed}] zc={zc_fit:+6.2f} | "
            f"N512={st512['fitness_mean']:+7.2f}(dCort={st512['delta_cortex']:+6.2f}, dL={st512['delta_L_phi']:+6.2f}, acc={st512['known_1hop_acc']:.1%}, actH={st512['mean_active_hid']:.1f}) | "
            f"N1k={st1k['fitness_mean']:+7.2f}(dCort={st1k['delta_cortex_1k']:+6.2f}, dL={st1k['delta_L_phi']:+6.2f}, acc={st1k['known_1hop_acc']:.1%}, actH={st1k['mean_active_hid']:.1f}, apop={st1k['apoptosis_total']:.0f})",
            flush=True,
        )
    b_diag = gen.generate_batch("test", B=16, T=T, stage=1, arm=arm, seed=906000 + seed * 131 + 17, K=25, backward_mix=False, max_seq_len=1)
    diag_512 = probe_v61_diagnostics_cpu(lib64, dna, hc, hl, n_max, n_init_hid, 1, 806000 + seed * 131 + 1, b_diag, n_streams=8)
    diag_1k = probe_v61_diagnostics_cpu(lib64, dna, hc, hl, 1024, 896, 1, 806000 + seed * 131 + 1, b_diag, n_streams=8)
    print(
        f"    [Diag {tag} seed={seed}] N512 W_cortM_L1={diag_512['w_cort_motor_l1']:.2f} | "
        f"N1k W_cortM_L1={diag_1k['w_cort_motor_l1']:.2f} | th_m={diag_1k['th_motor']:.3f}, th_c1k={diag_1k['th_cort_eff']:.3f}",
        flush=True,
    )
    return {
        "n_streams": n_streams,
        "stages": out_512,
        "stages_1k": out_1k,
        "diagnostics_512": diag_512,
        "diagnostics_1k": diag_1k,
        "morphogenesis": decode_morphogenesis_v61(dna),
    }


def eval_champion_blind_battery_v61(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV61,
    dna: np.ndarray,
    hc: int,
    hl: int,
    seed: int,
    arm: str = "C",
    n_max: int = 512,
    n_init_hid: int = 400,
    T: int = 2200,
    n_streams: int = 64,
    threads: int = 12,
    tag: str = "",
) -> Dict[str, Any]:
    """Full blind FP64 evaluation at BOTH N=512 (H=400) and N=1,024 (H=896) with paired zero_cortex (N=64, H=0),
    mechanistic diagnostics at N=512 & N=1,024, Iso-Task Stage 1 (K=25) blind width sweep across
    N in [64, 256, 512, 1024, 2048, 4096], and locked L1(K=48) dual-ruler scaling."""
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]

    stages_512: Dict[str, Any] = {}
    stages_1k: Dict[str, Any] = {}
    zero_cortex_s0_fit = 0.0
    delta_cortex_s0_512 = 0.0
    delta_cortex_s0_1k = 0.0
    zero_cortex_s1_fit = 0.0
    delta_cortex_s1_512 = 0.0
    delta_cortex_s1_1k = 0.0
    b_1k_eval = n_streams

    for stg in (0, 1, 2, 3, 4, 5):
        k_stg = 36 if stg == 0 else (16 if stg == 4 else 25)
        b_test = gen.generate_batch(
            "test", B=n_streams, T=T, stage=stg, arm=arm,
            seed=900000 + seed * 131 + stg * 17, K=k_stg, backward_mix=False,
        )
        r_pl = eval_pop_on_batch_v61(
            lib64, dna, hc, hl, n_max, n_init_hid, stg,
            800000 + seed * 131 + stg, b_test, use_gpu=False, plasticity_on=True, num_threads=threads,
        )
        r_np = eval_pop_on_batch_v61(
            lib64, dna, hc, hl, n_max, n_init_hid, stg,
            800000 + seed * 131 + stg, b_test, use_gpu=False, plasticity_on=False, num_threads=threads,
        )
        st = summarize_res_v61(r_pl[0])
        st_np = summarize_res_v61(r_np[0])
        st["no_plast_fitness"] = st_np["fitness_mean"]
        st["delta_L_phi"] = st["fitness_mean"] - st_np["fitness_mean"]
        zc_str = ""
        if stg in (0, 1):
            r_zc = eval_pop_on_batch_v61(
                lib64, dna, hc, hl, 64, 0, stg,
                800000 + seed * 131 + stg, b_test, use_gpu=False,
                plasticity_on=True, mitosis_on=False, num_threads=threads,
            )
            st_zc = summarize_res_v61(r_zc[0])
            zc_fit = st_zc["fitness_mean"]
            dc_fit = st["fitness_mean"] - zc_fit
            st[f"zero_cortex_S{stg}_fit"] = zc_fit
            st[f"delta_cortex_S{stg}"] = dc_fit

            # Exact paired N=1,024 (H=896) blind FP64 evaluation on first b_1k_eval streams of b_test
            b_sub = _slice_batch(b_test, b_1k_eval)
            r_1k = eval_pop_on_batch_v61(
                lib64, dna, hc, hl, 1024, 896, stg,
                800000 + seed * 131 + stg, b_sub, use_gpu=False, plasticity_on=True, num_threads=threads,
            )
            r_np1k = eval_pop_on_batch_v61(
                lib64, dna, hc, hl, 1024, 896, stg,
                800000 + seed * 131 + stg, b_sub, use_gpu=False, plasticity_on=False, num_threads=threads,
            )
            st1k = summarize_res_v61(r_1k[0])
            st1k_np = summarize_res_v61(r_np1k[0])
            st_zc_sub = summarize_res_v61(r_zc[0, :b_1k_eval])
            zc_fit_1k = st_zc_sub["fitness_mean"]
            dc_fit_1k = st1k["fitness_mean"] - zc_fit_1k
            st1k["no_plast_fitness"] = st1k_np["fitness_mean"]
            st1k["delta_L_phi"] = st1k["fitness_mean"] - st1k_np["fitness_mean"]
            st1k[f"zero_cortex_S{stg}_fit"] = zc_fit_1k
            st1k[f"delta_cortex_S{stg}_1k"] = dc_fit_1k
            stages_1k[f"S{stg}"] = st1k

            if stg == 0:
                zero_cortex_s0_fit = zc_fit
                delta_cortex_s0_512 = dc_fit
                delta_cortex_s0_1k = dc_fit_1k
            else:
                zero_cortex_s1_fit = zc_fit
                delta_cortex_s1_512 = dc_fit
                delta_cortex_s1_1k = dc_fit_1k
            zc_str = (
                f" | zc={zc_fit:+6.2f}, dCort512={dc_fit:+6.2f} || "
                f"N1k={st1k['fitness_mean']:+7.2f}(dCort1k={dc_fit_1k:+6.2f}, dL1k={st1k['delta_L_phi']:+6.2f}, "
                f"actH1k={st1k['mean_active_hid']:.1f}, awk1k={st1k['awake_final']:.0f}, apop1k={st1k['apoptosis_total']:.0f})"
            )
        stages_512[f"S{stg}"] = st
        print(
            f"    [BLIND FP64 {tag} S{stg} N=512 seed={seed}] Fit={st['fitness_mean']:+7.2f} "
            f"(noP={st['no_plast_fitness']:+6.2f}, dL={st['delta_L_phi']:+6.2f}{zc_str}) | "
            f"Repro={st['repro_mean']:.2f} | 1h_dom={st['known_1hop_chord_dom']:.1%} (acc={st['known_1hop_acc']:.1%}) | "
            f"mut={st['post_mut_acc']:.1%} | 2h={st['flow_2hop_acc']:.1%}/{st['flow_2hop_late_acc']:.1%} | "
            f"trust={st['trust_acc']:.1%} | awk512={st['awake_final']:.0f} actH512={st['mean_active_hid']:.1f}",
            flush=True,
        )

    b_diag = gen.generate_batch(
        "test", B=16, T=T, stage=1, arm=arm,
        seed=900000 + seed * 131 + 17, K=25, backward_mix=False,
    )
    diag_512 = probe_v61_diagnostics_cpu(
        lib64, dna, hc, hl, n_max, n_init_hid, 1,
        800000 + seed * 131 + 1, b_diag, n_streams=8,
    )
    diag_1k = probe_v61_diagnostics_cpu(
        lib64, dna, hc, hl, 1024, 896, 1,
        800000 + seed * 131 + 1, b_diag, n_streams=8,
    )
    ep_d512 = probe_n_elig_post_cpu_v61(lib64, dna, hc, hl, n_max, n_init_hid, 1, 800000 + seed * 131 + 1, b_diag, n_streams=4)
    ep_d1k = probe_n_elig_post_cpu_v61(lib64, dna, hc, hl, 1024, 896, 1, 800000 + seed * 131 + 1, b_diag, n_streams=4)
    diag_512["mean_n_elig_post"] = ep_d512["mean_n_elig_post"]
    diag_512["max_n_elig_post"] = ep_d512["max_n_elig_post"]
    diag_1k["mean_n_elig_post"] = ep_d1k["mean_n_elig_post"]
    diag_1k["max_n_elig_post"] = ep_d1k["max_n_elig_post"]
    print(
        f"    [Diag {tag} S1 seed={seed}] N512 W_cortM_L1={diag_512['w_cort_motor_l1']:.2f} (nEligP={ep_d512['mean_n_elig_post']:.1f}) | "
        f"N1k W_cortM_L1={diag_1k['w_cort_motor_l1']:.2f} (nEligP={ep_d1k['mean_n_elig_post']:.1f}) | "
        f"W_coch_margin1k={diag_1k['w_coch_motor_margin']:+.4f} | th_m={diag_1k['th_motor']:.3f}, th_c1k={diag_1k['th_cort_eff']:.3f}",
        flush=True,
    )

    # Blind Iso-Task Stage 1 (K=25) Width Sweep across N in [64, 256, 512, 1024, 2048, 4096]
    isotask_k25: Dict[str, Any] = {}
    b_iso16 = gen.generate_batch("test", B=16, T=T, stage=1, arm=arm, seed=962525 + seed, K=25, backward_mix=False)
    for nm, nh, b_cnt, n_thr in [
        (64, 0, 16, threads),
        (256, 192, 16, threads),
        (512, 448, 16, threads),
        (1024, 960, 16, threads),
        (2048, 1984, 8, min(threads, 8)),
        (4096, 4032, 8, min(threads, 8)),
    ]:
        lib_sc = lib64 if nm <= 1024 else lib32
        b_use = b_iso16 if b_cnt == 16 else _slice_batch(b_iso16, b_cnt)
        r_iso = eval_pop_on_batch_v61(
            lib_sc, dna, hc, hl, nm, nh, 1, 862525 + seed, b_use,
            plasticity_on=True, mitosis_on=(nm > 64), num_threads=n_thr,
        )
        sr_iso = summarize_res_v61(r_iso[0])
        ep_iso = probe_n_elig_post_cpu_v61(lib_sc, dna, hc, hl, nm, nh, 1, 862525 + seed, b_use, n_streams=2)
        isotask_k25[f"N{nm}_H{nh}"] = {
            "n_max": nm,
            "n_hid": nh,
            "fitness": sr_iso["fitness_mean"],
            "known_acc": sr_iso["known_1hop_acc"],
            "known_1hop_chord_dom": sr_iso["known_1hop_chord_dom"],
            "repro": sr_iso["repro_mean"],
            "actH": sr_iso["mean_active_hid"],
            "awake": sr_iso["awake_final"],
            "apop": sr_iso["apoptosis_total"],
            "g_inh": sr_iso["g_inh_final"],
            "deep": sr_iso["deep_interior_frac"],
            "mean_n_elig_post": ep_iso["mean_n_elig_post"],
            "max_n_elig_post": ep_iso["max_n_elig_post"],
        }
    iso_str = " | ".join(
        f"N{k.split('_')[0][1:]}={v['fitness']:+.1f}(acc={v['known_acc']:.1%},g={v['g_inh']:.2f},ep={v['mean_n_elig_post']:.1f})"
        for k, v in isotask_k25.items()
    )
    print(f"    [Iso-Task K=25 Sweep {tag} seed={seed}] {iso_str}", flush=True)

    # Locked [BL-Gate-3] L1(K=48) Dual-Ruler Scaling (v61 bus AND exact legacy v16 ruler)
    scaling_dual: Dict[str, Any] = {}
    for nm, nh, b_cnt, n_thr in [
        (256, 192, 16, threads),
        (512, 448, 16, threads),
        (1024, 960, 16, threads),
        (4096, 4032, 8, min(threads, 8)),
    ]:
        lib_sc = lib64 if nm <= 1024 else lib32
        b_v61 = gen.generate_batch("test", B=b_cnt, T=3200, stage=1, arm=arm, seed=962500 + seed, K=48, max_seq_len=1)
        r_v61 = eval_pop_on_batch_v61(lib_sc, dna, hc, hl, nm, nh, 1, 862500 + seed, b_v61,
                                      plasticity_on=True, mitosis_on=True, num_threads=n_thr)
        sr_v61 = summarize_res_v61(r_v61[0])

        b_v16 = gen.generate_batch("test", B=b_cnt, T=3200, stage=STAGE_LEGACY_V16, arm=arm, seed=962500 + seed, K=48, max_seq_len=1)
        r_v16 = eval_pop_on_batch_v61(lib_sc, dna, hc, hl, nm, nh, STAGE_LEGACY_V16, 862500 + seed, b_v16,
                                      plasticity_on=True, mitosis_on=True, num_threads=n_thr)
        sr_v16 = summarize_res_v61(r_v16[0])

        scaling_dual[f"N{nm}_H{nh}"] = {
            "n_max": nm,
            "n_hid": nh,
            "v61_fitness": sr_v61["fitness_mean"],
            "v61_known_acc": sr_v61["known_1hop_acc"],
            "v61_1h_dom": sr_v61["known_1hop_chord_dom"],
            "v61_actH": sr_v61["mean_active_hid"],
            "v61_awake": sr_v61["awake_final"],
            "v61_apop": sr_v61["apoptosis_total"],
            "v61_g_inh": sr_v61["g_inh_final"],
            "v61_deep": sr_v61["deep_interior_frac"],
            "legacy_v16_fitness": sr_v16["fitness_mean"],
            "legacy_v16_known_acc": sr_v16["known_1hop_acc"],
            "legacy_v16_1h_dom": sr_v16["known_1hop_chord_dom"],
            "legacy_v16_actH": sr_v16["mean_active_hid"],
        }
        print(
            f"    [Scale {tag} N={nm:4d} K=48] v61_Fit={sr_v61['fitness_mean']:+7.1f} "
            f"(acc={sr_v61['known_1hop_acc']:.1%}, dom={sr_v61['known_1hop_chord_dom']:.1%}) | "
            f"legacy_v16_Fit={sr_v16['fitness_mean']:+7.1f} (acc={sr_v16['known_1hop_acc']:.1%}) | "
            f"actH={sr_v61['mean_active_hid']:.1f} awake={sr_v61['awake_final']:.0f} deep={sr_v61['deep_interior_frac']:.1%}",
            flush=True,
        )

    s1_1k = stages_1k["S1"]
    takeoff = bool((s1_1k["fitness_mean"] > 10.0) and (s1_1k["known_1hop_chord_dom"] >= 0.25))
    return {
        "stages": stages_512,
        "stages_1k": stages_1k,
        "zero_cortex_S0_fit": zero_cortex_s0_fit,
        "delta_cortex_S0": delta_cortex_s0_512,
        "delta_cortex_S0_1k": delta_cortex_s0_1k,
        "zero_cortex_S1_fit": zero_cortex_s1_fit,
        "delta_cortex_S1": delta_cortex_s1_512,
        "delta_cortex_S1_1k": delta_cortex_s1_1k,
        "isotask_K25_width_sweep": isotask_k25,
        "scaling_L1_K48_dual": scaling_dual,
        "diagnostics_512": diag_512,
        "diagnostics_1k": diag_1k,
        "diagnostics": diag_1k,
        "morphogenesis": decode_morphogenesis_v61(dna),
        "takeoff_passed": takeoff,
    }


def _battery_germinated_1k(bat: Dict[str, Any]) -> Dict[str, Any]:
    s0_512 = bat.get("stages", {}).get("S0", {})
    s1_512 = bat.get("stages", {}).get("S1", {})
    s0_1k = bat.get("stages_1k", {}).get("S0", {})
    s1_1k = bat.get("stages_1k", {}).get("S1", {})
    diag_1k = bat.get("diagnostics_1k", bat.get("diagnostics", {}))
    diag_512 = bat.get("diagnostics_512", {})
    iso = bat.get("isotask_K25_width_sweep", {})
    sc = bat.get("scaling_L1_K48_dual", {})

    apop_1k = float(s1_1k.get("apoptosis_total", 999.0))
    awake_1k = float(s1_1k.get("awake_final", 0.0))
    surv_ok = (apop_1k <= 64.0)
    wcort_1k = float(diag_1k.get("w_cort_motor_l1", 0.0))
    wcort_512 = float(diag_512.get("w_cort_motor_l1", 0.0))
    acth_1k = float(s1_1k.get("mean_active_hid", 0.0))
    dc_s0_1k = float(s0_1k.get("delta_cortex_S0_1k", bat.get("delta_cortex_S0_1k", 0.0)))
    dc_s1_1k = float(s1_1k.get("delta_cortex_S1_1k", bat.get("delta_cortex_S1_1k", 0.0)))
    dc_s1_512 = float(s1_512.get("delta_cortex_S1", bat.get("delta_cortex_S1", 0.0)))

    iso_512 = float(iso.get("N512_H448", {}).get("fitness", -1e9))
    iso_1k = float(iso.get("N1024_H960", {}).get("fitness", -1e9))
    iso_4k = float(iso.get("N4096_H4032", {}).get("fitness", -1e9))
    f512_v61 = float(sc.get("N512_H448", {}).get("v61_fitness", -1e9))
    f1k_v61 = float(sc.get("N1024_H960", {}).get("v61_fitness", -1e9))
    f4k_v61 = float(sc.get("N4096_H4032", {}).get("v61_fitness", -1e9))
    f512_v16 = float(sc.get("N512_H448", {}).get("legacy_v16_fitness", -1e9))
    f1k_v16 = float(sc.get("N1024_H960", {}).get("legacy_v16_fitness", -1e9))
    f4k_v16 = float(sc.get("N4096_H4032", {}).get("legacy_v16_fitness", -1e9))

    pos_slope = bool(
        (iso_4k > iso_1k > iso_512)
        or (f4k_v61 > f1k_v61 > f512_v61)
        or (f4k_v16 > f1k_v16 > f512_v16)
    )
    ok = bool(surv_ok and (wcort_1k > 1.0) and (acth_1k >= 0.50) and (dc_s1_1k > 10.0))
    return {
        "germinated": ok,
        "surv_ok_1k": surv_ok,
        "apoptosis_total_1k": apop_1k,
        "awake_final_1k": awake_1k,
        "w_cort_motor_l1_1k": wcort_1k,
        "w_cort_motor_l1_512": wcort_512,
        "S0_fit_512": float(s0_512.get("fitness_mean", -1e9)),
        "S0_fit_1k": float(s0_1k.get("fitness_mean", -1e9)),
        "delta_cortex_S0_1k": dc_s0_1k,
        "S1_fit_512": float(s1_512.get("fitness_mean", -1e9)),
        "S1_fit_1k": float(s1_1k.get("fitness_mean", -1e9)),
        "S1_dL_phi_1k": float(s1_1k.get("delta_L_phi", 0.0)),
        "zero_cortex_S1_fit": float(s1_1k.get("zero_cortex_S1_fit", bat.get("zero_cortex_S1_fit", 0.0))),
        "delta_cortex_S1_512": dc_s1_512,
        "delta_cortex_S1_1k": dc_s1_1k,
        "S1_actH_1k": acth_1k,
        "S1_known_1hop_acc_1k": float(s1_1k.get("known_1hop_acc", 0.0)),
        "S1_1h_dom_1k": float(s1_1k.get("known_1hop_chord_dom", 0.0)),
        "iso_K25_512": iso_512,
        "iso_K25_1k": iso_1k,
        "iso_K25_4k": iso_4k,
        "N512_v61_fit": f512_v61,
        "N1024_v61_fit": f1k_v61,
        "N4096_v61_fit": f4k_v61,
        "pos_scaling_slope": pos_slope,
    }


def check_2seed_germination(res_dir: Path, seeds: List[int]) -> Dict[str, Any]:
    """Deterministic v61 supercritical N=1,024 cortical germination gate across seeds (default [101, 202]):
    At N=1,024 (B=64 blind FP64 S1 full L=1..3, 0 staples):
      apoptosis_total_1k <= 64 AND w_cort_motor_l1_1k > 1.0 AND S1_actH_1k >= 0.50 AND delta_cortex_S1_1k > 10.0
    on either phase2_S1 or phase5_S5. Passes strictly iff 2/2 seeds pass."""
    per_seed: Dict[str, Any] = {}
    passes: List[bool] = []
    for sd in seeds:
        rp = res_dir / f"seed{sd}_report.json"
        if not rp.is_file():
            passes.append(False)
            per_seed[str(sd)] = {"missing": True, "germinated": False}
            continue
        obj = json.loads(rp.read_text(encoding="utf-8"))
        g_s1 = _battery_germinated_1k(obj.get("blind_battery_phase2_S1", {}))
        g_s5 = _battery_germinated_1k(obj.get("blind_battery", {}))
        q_l1 = obj.get("blind_quick_phase2a_S1_L1", {})
        ok = bool(g_s1["germinated"] or g_s5["germinated"])
        best_dc = max(g_s1["delta_cortex_S1_1k"], g_s5["delta_cortex_S1_1k"])
        passes.append(ok)
        per_seed[str(sd)] = {
            "germinated": ok,
            "best_delta_cortex_S1_1k": best_dc,
            "soup_init": obj.get("init_source", {}),
            "phase2a_S1_L1_1k": {
                "S1_L1_fit": float(q_l1.get("stages_1k", {}).get("S1_L1", {}).get("fitness_mean", -1e9)),
                "S1_L1_delta_cortex": float(q_l1.get("stages_1k", {}).get("S1_L1", {}).get("delta_cortex_1k", 0.0)),
                "S1_full_fit": float(q_l1.get("stages_1k", {}).get("S1_full", {}).get("fitness_mean", -1e9)),
                "S1_full_delta_cortex": float(q_l1.get("stages_1k", {}).get("S1_full", {}).get("delta_cortex_1k", 0.0)),
                "w_cort_motor_l1_1k": float(q_l1.get("diagnostics_1k", {}).get("w_cort_motor_l1", 0.0)),
            },
            "phase2_S1": g_s1,
            "phase5_S5": g_s5,
        }
    passed_all = bool(len(passes) >= 2 and all(passes))
    return {
        "seeds": seeds,
        "passed_all": passed_all,
        "passed_via_2of2": passed_all,
        "n_germinated": int(sum(1 for x in passes if x)),
        "per_seed": per_seed,
    }


def _aggregate_batteries(per_seed: Dict[str, Any], bat_key: str) -> Dict[str, Any]:
    present_seeds = sorted(per_seed.keys(), key=int)
    stage_agg: Dict[str, Any] = {}
    stage_1k_agg: Dict[str, Any] = {}
    iso_agg: Dict[str, Any] = {}
    scale_agg: Dict[str, Any] = {}
    diag_agg: Dict[str, Any] = {}
    for stg_k in ("S0", "S1", "S2", "S3", "S4", "S5"):
        if not present_seeds:
            continue
        stage_agg[stg_k] = {
            "fitness": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["fitness_mean"] for s in present_seeds]),
            "delta_L_phi": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["delta_L_phi"] for s in present_seeds]),
            "repro": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["repro_mean"] for s in present_seeds]),
            "known_1hop_acc": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["known_1hop_acc"] for s in present_seeds]),
            "known_1hop_chord_dom": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["known_1hop_chord_dom"] for s in present_seeds]),
            "post_mut_acc": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["post_mut_acc"] for s in present_seeds]),
            "flow_2hop_acc": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["flow_2hop_acc"] for s in present_seeds]),
            "flow_2hop_late_acc": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["flow_2hop_late_acc"] for s in present_seeds]),
            "trust_acc": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["trust_acc"] for s in present_seeds]),
            "awake_final": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["awake_final"] for s in present_seeds]),
            "apoptosis_total": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["apoptosis_total"] for s in present_seeds]),
            "mean_active_hid": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["mean_active_hid"] for s in present_seeds]),
        }
        if stg_k in ("S0", "S1"):
            stage_agg[stg_k][f"zero_cortex_{stg_k}_fit"] = mean_sd([per_seed[s][bat_key]["stages"][stg_k][f"zero_cortex_{stg_k}_fit"] for s in present_seeds])
            stage_agg[stg_k][f"delta_cortex_{stg_k}"] = mean_sd([per_seed[s][bat_key]["stages"][stg_k][f"delta_cortex_{stg_k}"] for s in present_seeds])
            stage_1k_agg[stg_k] = {
                "fitness": mean_sd([per_seed[s][bat_key]["stages_1k"][stg_k]["fitness_mean"] for s in present_seeds]),
                "delta_L_phi": mean_sd([per_seed[s][bat_key]["stages_1k"][stg_k]["delta_L_phi"] for s in present_seeds]),
                "zero_cortex_fit": mean_sd([per_seed[s][bat_key]["stages_1k"][stg_k][f"zero_cortex_{stg_k}_fit"] for s in present_seeds]),
                f"delta_cortex_{stg_k}_1k": mean_sd([per_seed[s][bat_key]["stages_1k"][stg_k][f"delta_cortex_{stg_k}_1k"] for s in present_seeds]),
                "known_1hop_acc": mean_sd([per_seed[s][bat_key]["stages_1k"][stg_k]["known_1hop_acc"] for s in present_seeds]),
                "known_1hop_chord_dom": mean_sd([per_seed[s][bat_key]["stages_1k"][stg_k]["known_1hop_chord_dom"] for s in present_seeds]),
                "awake_final": mean_sd([per_seed[s][bat_key]["stages_1k"][stg_k]["awake_final"] for s in present_seeds]),
                "apoptosis_total": mean_sd([per_seed[s][bat_key]["stages_1k"][stg_k]["apoptosis_total"] for s in present_seeds]),
                "mean_active_hid": mean_sd([per_seed[s][bat_key]["stages_1k"][stg_k]["mean_active_hid"] for s in present_seeds]),
            }
    for ik in ("N64_H0", "N256_H192", "N512_H448", "N1024_H960", "N2048_H1984", "N4096_H4032"):
        if not present_seeds:
            continue
        iso_agg[ik] = {
            "fitness": mean_sd([per_seed[s][bat_key]["isotask_K25_width_sweep"][ik]["fitness"] for s in present_seeds]),
            "known_acc": mean_sd([per_seed[s][bat_key]["isotask_K25_width_sweep"][ik]["known_acc"] for s in present_seeds]),
            "actH": mean_sd([per_seed[s][bat_key]["isotask_K25_width_sweep"][ik]["actH"] for s in present_seeds]),
            "g_inh": mean_sd([per_seed[s][bat_key]["isotask_K25_width_sweep"][ik]["g_inh"] for s in present_seeds]),
            "mean_n_elig_post": mean_sd([per_seed[s][bat_key]["isotask_K25_width_sweep"][ik].get("mean_n_elig_post", 0.0) for s in present_seeds]),
        }
    for rk in ("N256_H192", "N512_H448", "N1024_H960", "N4096_H4032"):
        if not present_seeds:
            continue
        scale_agg[rk] = {
            "v61_fitness": mean_sd([per_seed[s][bat_key]["scaling_L1_K48_dual"][rk]["v61_fitness"] for s in present_seeds]),
            "v61_known_acc": mean_sd([per_seed[s][bat_key]["scaling_L1_K48_dual"][rk]["v61_known_acc"] for s in present_seeds]),
            "v61_1h_dom": mean_sd([per_seed[s][bat_key]["scaling_L1_K48_dual"][rk]["v61_1h_dom"] for s in present_seeds]),
            "legacy_v16_fitness": mean_sd([per_seed[s][bat_key]["scaling_L1_K48_dual"][rk]["legacy_v16_fitness"] for s in present_seeds]),
            "legacy_v16_known_acc": mean_sd([per_seed[s][bat_key]["scaling_L1_K48_dual"][rk]["legacy_v16_known_acc"] for s in present_seeds]),
        }
    if present_seeds:
        for dk in ("w_cort_motor_l1", "w_coch_motor_diag", "w_coch_motor_offdiag", "w_coch_motor_margin", "th_motor", "th_cort_eff", "mean_n_elig_post"):
            diag_agg[f"{dk}_1k"] = mean_sd([per_seed[s][bat_key]["diagnostics_1k"].get(dk, 0.0) for s in present_seeds])
            diag_agg[f"{dk}_512"] = mean_sd([per_seed[s][bat_key]["diagnostics_512"].get(dk, 0.0) for s in present_seeds])
    return {
        "n_seeds": len(present_seeds),
        "stages_512_agg": stage_agg,
        "stages_1k_agg": stage_1k_agg,
        "isotask_K25_width_sweep_agg": iso_agg,
        "scaling_L1_K48_dual_agg": scale_agg,
        "diagnostics_agg": diag_agg,
    }


def build_seeds_summary_v61(res_dir: Path, seeds: List[int], write_as_main_summary: bool = False) -> Dict[str, Any]:
    per_seed: Dict[str, Any] = {}
    for sd in seeds:
        rp = res_dir / f"seed{sd}_report.json"
        if rp.is_file():
            per_seed[str(sd)] = json.loads(rp.read_text(encoding="utf-8"))
    comp: Dict[str, Any] = {
        "version": "StreamLM v61",
        "seeds": seeds,
        "anchor_baseline": "v16",
        "n_evol_rungs": [512, 1024],
        "blind_extrapolation_rungs": [2048, 4096, 8192, 16384],
        "soup_telemetry_per_seed": {s: per_seed[s].get("init_source", {}) for s in sorted(per_seed.keys(), key=int)},
        "phase1_S0_width_scaling_fp64_per_seed": {
            s: per_seed[s].get("blind_quick_phase1_S0", {}).get("phase1_S0_width_scaling_fp64", {})
            for s in sorted(per_seed.keys(), key=int)
        },
        "germination_gate": check_2seed_germination(res_dir, seeds[:2] if len(seeds) >= 2 else seeds),
        "phase2_S1_agg": _aggregate_batteries(per_seed, "blind_battery_phase2_S1"),
        "phase5_S5_agg": _aggregate_batteries(per_seed, "blind_battery"),
    }
    (res_dir / "seeds_comparison_v61.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    if write_as_main_summary:
        (res_dir / "summary_streamlm_v61.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    return comp


def run_full_scaling_audit_v61(
    res_dir: Path,
    seeds: List[int],
    arm: str = "C",
    u_dim: int = 4,
    threads: int = 16,
) -> Dict[str, Any]:
    """Full 16-core FP64/FP32 blind scaling audit:
      1) Locked [BL-Gate-3] 9-rung L1(K=48) dual-ruler (N=80..16,384, v61 bus AND legacy v16 ruler)
      2) Additional Iso-Task Stage 1 (K=25) blind scaling curve across N=64..16,384
      3) 100k non-senescent marathon -> writes summary_streamlm_v61.json."""
    libs = compile_streamlm_v61_libs(ROOT, build_gpu=False, u_dim=u_dim)
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]
    gen = SymbolicEcologyGeneratorV61()
    lib64.slm61_reset_alloc_counter()

    comp = build_seeds_summary_v61(res_dir, seeds, write_as_main_summary=False)

    scale_points = [
        (80,    16,    16, threads),
        (128,   64,    16, threads),
        (256,   192,   16, threads),
        (512,   448,   16, threads),
        (1024,  960,   16, threads),
        (2048,  1984,  12, min(threads, 12)),
        (4096,  4032,  8,  min(threads, 8)),
        (8192,  8128,  4,  min(threads, 4)),
        (16384, 16320, 4,  min(threads, 4)),
    ]

    summary: Dict[str, Any] = {
        "version": "v61",
        "seeds": seeds,
        "anchor_baseline": "v16",
        "primary_scaling_checkpoint": "phase2_S1",
        "n_evol_rungs": [512, 1024],
        "blind_extrapolation_rungs": [2048, 4096, 8192, 16384],
        "soup_telemetry_per_seed": comp.get("soup_telemetry_per_seed", {}),
        "phase1_S0_width_scaling_fp64_per_seed": comp.get("phase1_S0_width_scaling_fp64_per_seed", {}),
        "germination_gate": comp["germination_gate"],
        "phase2_S1_agg": comp["phase2_S1_agg"],
        "phase5_S5_agg": comp["phase5_S5_agg"],
        "zero_retrain_scaling_armC": {},
        "zero_retrain_scaling_v61_bus_armC": {},
        "isotask_K25_scaling_armC": {},
        "zero_retrain_scaling_phase5_S5_v16": {},
        "zero_retrain_scaling_phase5_S5_v61": {},
        "marathon_100k_non_senescent": {},
        "max_energy_balance_err": 0.0,
        "max_abs_listen_motor_clamp": 0.0,
        "runtime_heap_allocs": 0,
    }
    max_e_err = 0.0
    max_clamp = 0.0

    # 1) Primary 9-rung L1(K=48) scaling on phase2_S1
    for nm, nh, b_cnt, n_thr in scale_points:
        v61_fits, v61_accs, v61_doms, v61_acth, v61_ginh, v61_deep = [], [], [], [], [], []
        v16_fits, v16_accs, v16_doms = [], [], []
        lib_sc = lib64 if nm <= 1024 else lib32
        for sd in seeds:
            rep = json.loads((res_dir / f"seed{sd}_report.json").read_text(encoding="utf-8"))
            ckpt = rep["phase2_S1_champion"]
            dna = np.frombuffer((res_dir / ckpt["file"]).read_bytes(), dtype=np.float32).copy()
            hc, hl = int(ckpt["hc"]), int(ckpt["hl"])

            b_v61 = gen.generate_batch("test", B=b_cnt, T=3200, stage=1, arm=arm, seed=962500 + sd, K=48, max_seq_len=1)
            r_v61 = eval_pop_on_batch_v61(lib_sc, dna, hc, hl, nm, nh, 1, 862500 + sd, b_v61,
                                          plasticity_on=True, mitosis_on=True, num_threads=n_thr)
            sr_v61 = summarize_res_v61(r_v61[0])

            b_v16 = gen.generate_batch("test", B=b_cnt, T=3200, stage=STAGE_LEGACY_V16, arm=arm, seed=962500 + sd, K=48, max_seq_len=1)
            r_v16 = eval_pop_on_batch_v61(lib_sc, dna, hc, hl, nm, nh, STAGE_LEGACY_V16, 862500 + sd, b_v16,
                                          plasticity_on=True, mitosis_on=True, num_threads=n_thr)
            sr_v16 = summarize_res_v61(r_v16[0])

            if nm <= 1024:
                max_e_err = max(max_e_err, sr_v61["max_energy_err"], sr_v16["max_energy_err"])
            max_clamp = max(max_clamp, sr_v61["max_abs_listen_motor_clamp"], sr_v16["max_abs_listen_motor_clamp"])

            v61_fits.append(sr_v61["fitness_mean"])
            v61_accs.append(sr_v61["known_1hop_acc"])
            v61_doms.append(sr_v61["known_1hop_chord_dom"])
            v61_acth.append(sr_v61["mean_active_hid"])
            v61_ginh.append(sr_v61["g_inh_final"])
            v61_deep.append(sr_v61["deep_interior_frac"])

            v16_fits.append(sr_v16["fitness_mean"])
            v16_accs.append(sr_v16["known_1hop_acc"])
            v16_doms.append(sr_v16["known_1hop_chord_dom"])

        summary["zero_retrain_scaling_armC"][f"N{nm}_H{nh}"] = {
            "n_max": nm, "n_hid": nh, "synapses_total": nm * nm,
            "fitness": mean_sd(v16_fits),
            "known_acc_K48": mean_sd(v16_accs),
            "known_1hop_chord_dom": mean_sd(v16_doms),
            "mean_active_hid": mean_sd(v61_acth),
            "g_inh_final": mean_sd(v61_ginh),
            "deep_interior_frac": mean_sd(v61_deep),
        }
        summary["zero_retrain_scaling_v61_bus_armC"][f"N{nm}_H{nh}"] = {
            "n_max": nm, "n_hid": nh, "synapses_total": nm * nm,
            "fitness": mean_sd(v61_fits),
            "known_acc_K48": mean_sd(v61_accs),
            "known_1hop_chord_dom": mean_sd(v61_doms),
            "mean_active_hid": mean_sd(v61_acth),
            "g_inh_final": mean_sd(v61_ginh),
            "deep_interior_frac": mean_sd(v61_deep),
        }
        print(
            f"  [Full Scale v61 phase2_S1 K=48 N={nm:5d}] v61_Fit={np.mean(v61_fits):+7.1f} (acc={np.mean(v61_accs):.1%}) | "
            f"legacy_v16_Fit={np.mean(v16_fits):+7.1f} (acc={np.mean(v16_accs):.1%}) | "
            f"actH={np.mean(v61_acth):5.1f} (gInh={np.mean(v61_ginh):.2f}) | deep={np.mean(v61_deep):.1%}",
            flush=True,
        )

    # 2) Additional Iso-Task K=25 blind scaling curve across N = 64 .. 16,384
    iso_points = [
        (64,    0,     16, threads),
        (128,   64,    16, threads),
        (256,   192,   16, threads),
        (512,   448,   16, threads),
        (1024,  960,   16, threads),
        (2048,  1984,  12, min(threads, 12)),
        (4096,  4032,  8,  min(threads, 8)),
        (8192,  8128,  4,  min(threads, 4)),
        (16384, 16320, 4,  min(threads, 4)),
    ]
    for nm, nh, b_cnt, n_thr in iso_points:
        iso_fits, iso_accs, iso_doms, iso_acth, iso_ginh, iso_deep, iso_ep = [], [], [], [], [], [], []
        lib_sc = lib64 if nm <= 1024 else lib32
        for sd in seeds:
            rep = json.loads((res_dir / f"seed{sd}_report.json").read_text(encoding="utf-8"))
            ckpt = rep["phase2_S1_champion"]
            dna = np.frombuffer((res_dir / ckpt["file"]).read_bytes(), dtype=np.float32).copy()
            hc, hl = int(ckpt["hc"]), int(ckpt["hl"])
            b_iso = gen.generate_batch("test", B=b_cnt, T=2200, stage=1, arm=arm, seed=962525 + sd, K=25, backward_mix=False)
            r_iso = eval_pop_on_batch_v61(
                lib_sc, dna, hc, hl, nm, nh, 1, 862525 + sd, b_iso,
                plasticity_on=True, mitosis_on=(nm > 64), num_threads=n_thr,
            )
            sr_iso = summarize_res_v61(r_iso[0])
            ep_iso = probe_n_elig_post_cpu_v61(lib_sc, dna, hc, hl, nm, nh, 1, 862525 + sd, b_iso, n_streams=1)
            iso_fits.append(sr_iso["fitness_mean"])
            iso_accs.append(sr_iso["known_1hop_acc"])
            iso_doms.append(sr_iso["known_1hop_chord_dom"])
            iso_acth.append(sr_iso["mean_active_hid"])
            iso_ginh.append(sr_iso["g_inh_final"])
            iso_deep.append(sr_iso["deep_interior_frac"])
            iso_ep.append(ep_iso["mean_n_elig_post"])
        summary["isotask_K25_scaling_armC"][f"N{nm}_H{nh}"] = {
            "n_max": nm, "n_hid": nh, "synapses_total": nm * nm,
            "fitness": mean_sd(iso_fits),
            "known_acc_K25": mean_sd(iso_accs),
            "known_1hop_chord_dom": mean_sd(iso_doms),
            "mean_active_hid": mean_sd(iso_acth),
            "g_inh_final": mean_sd(iso_ginh),
            "deep_interior_frac": mean_sd(iso_deep),
            "mean_n_elig_post": mean_sd(iso_ep),
        }
        print(
            f"  [Full Iso-Task K=25 phase2_S1 N={nm:5d}] Fit={np.mean(iso_fits):+7.1f} (acc={np.mean(iso_accs):.1%}) | "
            f"actH={np.mean(iso_acth):5.1f} (gInh={np.mean(iso_ginh):.2f}) | nEligP={np.mean(iso_ep):5.1f} | deep={np.mean(iso_deep):.1%}",
            flush=True,
        )

    # 3) Secondary 4-rung scaling on phase5_S5 graduate champion (N=512, 1024, 4096, 16384)
    s5_scale_points = [
        (512,   448,   16, threads),
        (1024,  960,   16, threads),
        (4096,  4032,  8,  min(threads, 8)),
        (16384, 16320, 4,  min(threads, 4)),
    ]
    for nm, nh, b_cnt, n_thr in s5_scale_points:
        s5_v61_fits, s5_v61_accs, s5_v61_doms, s5_v61_acth, s5_v61_ginh, s5_v61_deep = [], [], [], [], [], []
        s5_v16_fits, s5_v16_accs, s5_v16_doms = [], [], []
        lib_sc = lib64 if nm <= 1024 else lib32
        for sd in seeds:
            rep = json.loads((res_dir / f"seed{sd}_report.json").read_text(encoding="utf-8"))
            ckpt = rep["final_champion"]
            dna = np.frombuffer((res_dir / ckpt["file"]).read_bytes(), dtype=np.float32).copy()
            hc, hl = int(ckpt["hc"]), int(ckpt["hl"])

            b_v61 = gen.generate_batch("test", B=b_cnt, T=3200, stage=1, arm=arm, seed=962500 + sd, K=48, max_seq_len=1)
            r_v61 = eval_pop_on_batch_v61(lib_sc, dna, hc, hl, nm, nh, 1, 862500 + sd, b_v61,
                                          plasticity_on=True, mitosis_on=True, num_threads=n_thr)
            sr_v61 = summarize_res_v61(r_v61[0])

            b_v16 = gen.generate_batch("test", B=b_cnt, T=3200, stage=STAGE_LEGACY_V16, arm=arm, seed=962500 + sd, K=48, max_seq_len=1)
            r_v16 = eval_pop_on_batch_v61(lib_sc, dna, hc, hl, nm, nh, STAGE_LEGACY_V16, 862500 + sd, b_v16,
                                          plasticity_on=True, mitosis_on=True, num_threads=n_thr)
            sr_v16 = summarize_res_v61(r_v16[0])

            s5_v61_fits.append(sr_v61["fitness_mean"])
            s5_v61_accs.append(sr_v61["known_1hop_acc"])
            s5_v61_doms.append(sr_v61["known_1hop_chord_dom"])
            s5_v61_acth.append(sr_v61["mean_active_hid"])
            s5_v61_ginh.append(sr_v61["g_inh_final"])
            s5_v61_deep.append(sr_v61["deep_interior_frac"])

            s5_v16_fits.append(sr_v16["fitness_mean"])
            s5_v16_accs.append(sr_v16["known_1hop_acc"])
            s5_v16_doms.append(sr_v16["known_1hop_chord_dom"])

        summary["zero_retrain_scaling_phase5_S5_v16"][f"N{nm}_H{nh}"] = {
            "n_max": nm, "n_hid": nh, "synapses_total": nm * nm,
            "fitness": mean_sd(s5_v16_fits),
            "known_acc_K48": mean_sd(s5_v16_accs),
            "known_1hop_chord_dom": mean_sd(s5_v16_doms),
            "mean_active_hid": mean_sd(s5_v61_acth),
            "g_inh_final": mean_sd(s5_v61_ginh),
            "deep_interior_frac": mean_sd(s5_v61_deep),
        }
        summary["zero_retrain_scaling_phase5_S5_v61"][f"N{nm}_H{nh}"] = {
            "n_max": nm, "n_hid": nh, "synapses_total": nm * nm,
            "fitness": mean_sd(s5_v61_fits),
            "known_acc_K48": mean_sd(s5_v61_accs),
            "known_1hop_chord_dom": mean_sd(s5_v61_doms),
            "mean_active_hid": mean_sd(s5_v61_acth),
            "g_inh_final": mean_sd(s5_v61_ginh),
            "deep_interior_frac": mean_sd(s5_v61_deep),
        }
        print(
            f"  [Full Scale v61 phase5_S5 N={nm:5d}] v61_Fit={np.mean(s5_v61_fits):+7.1f} (acc={np.mean(s5_v61_accs):.1%}) | "
            f"legacy_v16_Fit={np.mean(s5_v16_fits):+7.1f} (acc={np.mean(s5_v16_accs):.1%}) | "
            f"actH={np.mean(s5_v61_acth):5.1f} (gInh={np.mean(s5_v61_ginh):.2f}) | deep={np.mean(s5_v61_deep):.1%}",
            flush=True,
        )

    marathon_stream = gen.generate_marathon_stream("test", T=100000, chapter_len=5000, stage=1, arm=arm, seed=982500, K=25, max_seq_len=1)
    for sd in seeds:
        rep = json.loads((res_dir / f"seed{sd}_report.json").read_text(encoding="utf-8"))
        ckpt = rep["phase2_S1_champion"]
        dna = np.frombuffer((res_dir / ckpt["file"]).read_bytes(), dtype=np.float32).copy()
        hc, hl = int(ckpt["hc"]), int(ckpt["hl"])
        mrep = eval_marathon_cpu_v61(lib32, dna, hc, hl, 1024, 960, 1, 882500 + sd, marathon_stream, chunk_len=10000, keep_alive_clamp=True)
        c0, c_end = mrep["chunks"][0], mrep["chunks"][-1]
        summary["marathon_100k_non_senescent"][f"seed{sd}"] = {
            "bytes_per_sec": round(mrep["bytes_per_sec"], 1),
            "chunk0_acc": c0["cur_acc"], "chunk_end_acc": c_end["cur_acc"],
            "chunk0_actH": c0["mean_active_hid"], "chunk_end_actH": c_end["mean_active_hid"],
            "final_w127_frac": c_end["w127_frac"], "final_s2_127_frac": c_end["s2_127_frac"],
            "repro_cum": c_end["repro_cum"],
        }

    summary["max_energy_balance_err"] = max_e_err
    summary["max_abs_listen_motor_clamp"] = max_clamp
    summary["runtime_heap_allocs"] = int(lib64.slm61_get_alloc_counter())
    out_json = res_dir / "summary_streamlm_v61.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    bl_v = subprocess.run(
        [sys.executable, "-IB", str(REPO_ROOT / "tools" / "bitter_lesson_gate.py"),
         "--mode", "audit-verdict", "--summary", str(out_json)],
        capture_output=True, text=True, check=False,
    )
    verdict_txt = (bl_v.stdout or bl_v.stderr).strip()
    summary["bitter_lesson_verdict"] = {
        "returncode": int(bl_v.returncode),
        "passed": bool(bl_v.returncode == 0),
        "message": verdict_txt,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[BL-Gate-3 Verdict (legacy v16 ruler)] {verdict_txt}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res-dir", type=str, default="results/streamlm_v61")
    ap.add_argument("--seeds", type=str, default="101,202")
    ap.add_argument("--mode", type=str, default="seeds-summary", choices=["check-germination", "seeds-summary", "2seed-final", "full-scaling"])
    ap.add_argument("--u-dim", type=int, default=4)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    res_dir = ROOT / args.res_dir
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    if args.mode == "check-germination":
        rep = check_2seed_germination(res_dir, seeds)
        print(json.dumps(rep, indent=2))
        sys.exit(0 if rep["passed_all"] else 2)
    elif args.mode == "seeds-summary":
        comp = build_seeds_summary_v61(res_dir, seeds, write_as_main_summary=False)
        print(json.dumps(comp, indent=2))
    elif args.mode == "2seed-final":
        comp = build_seeds_summary_v61(res_dir, seeds, write_as_main_summary=True)
        print(json.dumps(comp, indent=2))
    elif args.mode == "full-scaling":
        run_full_scaling_audit_v61(res_dir, seeds, u_dim=args.u_dim, threads=args.threads)


if __name__ == "__main__":
    main()
