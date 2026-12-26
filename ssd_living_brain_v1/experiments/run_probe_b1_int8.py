#!/usr/bin/env python3
"""
Probe B1: Zero-Retrain int8 Stochastic-Rounding Connectome & 1,024x Scaling Stress Test
(N = 192 -> 1,024 -> 4,096 -> 16,384 [268.4M synapses])
Loads frozen StreamLM v11 1,984 B Pure SiLU champions ZERO-RETRAIN and compares:
  - FP32 reference (verified exact parity against StreamLM v11 native engine)
  - int8_nearest (deterministic round-to-nearest — tests sub-0.5-LSB underflow)
  - int8_stochastic (unbiased SplitMix64 hash-PRNG stochastic rounding, 2 B/synapse + sparse RAM S1)
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROBE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROBE_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "streamlm_v11" / "data"))
sys.path.insert(0, str(REPO_ROOT / "streamlm_v11" / "experiments"))

from symbolic_ecology_v11 import (
    SymbolicEcologyGeneratorV11,
    compile_streamlm_v11_libs,
    eval_pop_on_batch_v11,
)


class ProbeB1Result(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float),
        ("repro_count", ctypes.c_float),
        ("known_1hop_acc", ctypes.c_float),
        ("flow_2hop_acc", ctypes.c_float),
        ("mean_2hop_latency", ctypes.c_float),
        ("prose_silence", ctypes.c_float),
        ("unknown_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float),
        ("mean_cur_rms", ctypes.c_float),
        ("mean_elig_pre", ctypes.c_float),
        ("frac_sub_half_lsb", ctypes.c_float),
        ("mean_abs_w_drift", ctypes.c_float),
        ("peak_s1_density", ctypes.c_float),
        ("ram_mb_connectome", ctypes.c_float),
        ("bytes_per_sec", ctypes.c_float),
        ("skip_plast_ratio", ctypes.c_float),
        ("ticks_alive", ctypes.c_int32),
        ("known_1hop_tot", ctypes.c_int32),
        ("flow_2hop_tot", ctypes.c_int32),
    ]


def compile_probe_b1() -> ctypes.CDLL:
    so_dir = Path(os.environ.get("SLB1_SO_DIR", "/tmp/ssd_living_brain_v1_so"))
    so_dir.mkdir(parents=True, exist_ok=True)
    src = PROBE_ROOT / "engine" / "probe_b1_int8_cpu.cpp"
    hdr = PROBE_ROOT / "core" / "int8_connectome_v1.hpp"
    so = so_dir / "libprobe_b1_int8.so"
    if not so.exists() or max(src.stat().st_mtime, hdr.stat().st_mtime) > so.stat().st_mtime:
        cmd = [
            "g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC",
            "-fopenmp", "-Wall", "-Wextra", str(src), "-o", str(so),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so))
    lib.slb1_eval_batch.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ProbeB1Result),
    ]
    lib.slb1_eval_batch.restype = ctypes.c_int
    return lib


def run_b1_eval(
    lib: ctypes.CDLL,
    dna: np.ndarray,
    n_max: int,
    quant_mode: int,
    stage: int,
    base_seed: int,
    batch: Dict[str, np.ndarray],
    threads: int = 32,
) -> Dict[str, Any]:
    dna = np.ascontiguousarray(dna, dtype=np.float32)
    u8 = np.ascontiguousarray(batch["u8"], dtype=np.uint8)
    spk = np.ascontiguousarray(batch["spk"], dtype=np.float32)
    wid = np.ascontiguousarray(batch["win_id"], dtype=np.int16)
    wst = np.ascontiguousarray(batch["win_start"], dtype=np.int16)
    wtgt = np.ascontiguousarray(batch["win_tgt"], dtype=np.int8)
    wcat = np.ascontiguousarray(batch["win_cat"], dtype=np.uint8)
    nw = np.ascontiguousarray(batch["num_wins"], dtype=np.int32)
    B, T = u8.shape
    max_wins = wst.shape[1]
    out = (ProbeB1Result * B)()
    rc = lib.slb1_eval_batch(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 16, 16,
        int(n_max), int(quant_mode), int(stage),
        ctypes.c_uint64(base_seed), int(B), int(T), int(max_wins), int(threads),
        u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        spk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wst.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        nw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out,
    )
    if rc != 0:
        raise RuntimeError(f"slb1_eval_batch failed rc={rc}")

    fields = [f[0] for f in ProbeB1Result._fields_]
    agg: Dict[str, Any] = {"B": int(B), "T": int(T), "n_max": int(n_max), "synapses": int(n_max * n_max)}
    for k in fields:
        vals = [float(getattr(out[i], k)) for i in range(B)]
        arr = np.asarray(vals, dtype=np.float64)
        agg[k] = {
            "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)) if B > 1 else 0.0,
            "per_stream": [round(v, 5) for v in vals],
        }
    return agg


def main() -> None:
    t_start = time.time()
    lib_b1 = compile_probe_b1()
    libs_v11 = compile_streamlm_v11_libs(REPO_ROOT / "streamlm_v11", build_gpu=False)
    gen = SymbolicEcologyGeneratorV11()

    v11_res = REPO_ROOT / "streamlm_v11" / "results" / "streamlm_v11"
    s1_champions = {
        "armC_s1_seed303": np.frombuffer((v11_res / "v11_dend_armC_s1_seed303_H16.bin").read_bytes(), dtype=np.float32).copy(),
        "armC_s1_seed101": np.frombuffer((v11_res / "v11_dend_armC_s1_seed101_H16.bin").read_bytes(), dtype=np.float32).copy(),
    }
    s3_champion = np.frombuffer((v11_res / "v11_dend_armC_s3_seed303_H16.bin").read_bytes(), dtype=np.float32).copy()

    # Step 0: Exact Physics Parity Gate (Probe B1 FP32 vs StreamLM v11 native C++ FP32 at N=192 and N=1024)
    parity_checks: Dict[str, float] = {}
    for n_par in (192, 1024):
        b_par = gen.generate_batch("test", B=4, T=1200, stage=1, arm="C", seed=77000 + n_par, K=24)
        r_v11 = eval_pop_on_batch_v11(
            libs_v11["cpu32"], s1_champions["armC_s1_seed303"][None, :], 16, 16,
            n_par, n_par - 64, 1, 77000 + n_par, b_par, use_gpu=False, mitosis_on=False,
        )
        r_b1 = run_b1_eval(lib_b1, s1_champions["armC_s1_seed303"], n_par, 0, 1, 77000 + n_par, b_par, threads=16)
        dfit = float(np.max(np.abs(r_v11["fitness"][0] - np.array(r_b1["fitness"]["per_stream"]))))
        parity_checks[f"N{n_par}_max_dfit"] = dfit
        print(f"[Parity Gate N={n_par}] max|dfit| vs StreamLM v11 FP32 = {dfit:.3e}", flush=True)
        if dfit > 1e-2:
            raise RuntimeError(f"Parity gate failed at N={n_par}: dfit={dfit}")

    modes = [(0, "FP32"), (1, "int8_nearest"), (2, "int8_stochastic")]
    n_grid = [192, 1024, 4096, 16384]

    results: Dict[str, Any] = {
        "probe": "B1_int8_stochastic_connectome_scaling",
        "v11_dna_bytes": 1984,
        "parity_vs_v11_fp32": parity_checks,
        "L1_K64_T4096": {},
        "L3_K16_T2200": {},
    }

    # Step 1: High-Capacity L1 (K=64, T=4,096) across N = 192 -> 1,024 -> 4,096 -> 16,384 (268.4M synapses)
    print("\n=== Probe B1: L1 High-Capacity (K=64, T=4,096) Zero-Retrain Scaling ===", flush=True)
    for cname, dna in s1_champions.items():
        results["L1_K64_T4096"][cname] = {}
        print(f"\n-- Champion: {cname} (1,984 B Pure SiLU, zero-retrain) --", flush=True)
        for n_max in n_grid:
            B_eval = 8 if n_max <= 4096 else 4
            batch = gen.generate_batch("test", B=B_eval, T=4096, stage=1, arm="C", seed=911001, K=64)
            results["L1_K64_T4096"][cname][f"N{n_max}"] = {}
            for m_id, m_name in modes:
                t0 = time.time()
                rep = run_b1_eval(lib_b1, dna, n_max, m_id, 1, 911001, batch, threads=32)
                rep["wall_sec"] = round(time.time() - t0, 2)
                results["L1_K64_T4096"][cname][f"N{n_max}"][m_name] = rep
                print(
                    f"  N={n_max:5d} ({n_max*n_max/1e6:6.2f}M syn) | {m_name:15s} | "
                    f"Fit={rep['fitness']['mean']:+8.1f} +/- {rep['fitness']['sd']:5.1f} | "
                    f"1hop={rep['known_1hop_acc']['mean']:.1%} | Repro={rep['repro_count']['mean']:.2f} | "
                    f"actH={rep['mean_active_hid']['mean']:5.1f} | curRMS={rep['mean_cur_rms']['mean']:.3f} | "
                    f"subHalfLSB={rep['frac_sub_half_lsb']['mean']:.1%} | wDrift={rep['mean_abs_w_drift']['mean']:.4f} | "
                    f"RAM={rep['ram_mb_connectome']['mean']:6.1f}MB | {rep['bytes_per_sec']['mean']:7.1f} B/s ({rep['wall_sec']:.1f}s)",
                    flush=True,
                )

    # Step 2: L3 (K=16, T=2,200) across N = 192 -> 1,024 -> 4,096 -> 16,384
    print("\n=== Probe B1: L3 Multi-Hop (K=16, T=2,200) Zero-Retrain Scaling ===", flush=True)
    for n_max in n_grid:
        B_eval = 8 if n_max <= 4096 else 4
        batch = gen.generate_batch("test", B=B_eval, T=2200, stage=3, arm="C", seed=933001, K=16)
        results["L3_K16_T2200"][f"N{n_max}"] = {}
        for m_id, m_name in modes:
            t0 = time.time()
            rep = run_b1_eval(lib_b1, s3_champion, n_max, m_id, 3, 933001, batch, threads=32)
            rep["wall_sec"] = round(time.time() - t0, 2)
            results["L3_K16_T2200"][f"N{n_max}"][m_name] = rep
            print(
                f"  L3 N={n_max:5d} | {m_name:15s} | Fit={rep['fitness']['mean']:+7.1f} | "
                f"1hop={rep['known_1hop_acc']['mean']:.1%} | 2hop={rep['flow_2hop_acc']['mean']:.1%} "
                f"(lat={rep['mean_2hop_latency']['mean']:.2f}t) | actH={rep['mean_active_hid']['mean']:5.1f} | "
                f"subHalfLSB={rep['frac_sub_half_lsb']['mean']:.1%} | {rep['wall_sec']:.1f}s",
                flush=True,
            )

    results["elapsed_sec"] = round(time.time() - t_start, 1)
    out_dir = PROBE_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "probe_b1_int8.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[Probe B1 Complete] Saved {out_path} in {results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
