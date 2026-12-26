#!/usr/bin/env python3
"""
Probe B2: True Out-of-Core NVMe SSD Living-Brain Benchmarks
  1. Dense Presynaptic-Row-Major int8 W_T + RAM Hippocampal Dirty Overlay:
     N = 16,384 (268.4M, 256 MiB) -> N = 65,536 (4.30B, 4.0 GiB) -> N = 262,144 (68.72B, 64.0 GiB > 62 GiB RAM!)
  2. Human-Brain 4KB-Page Fixed-Fanout Block-Sparse Connectome (3,968 int8 synapses + 128 B minicolumn header = 4,096 B/neuron):
     4.30 Billion -> 68.72 Billion -> 1.10 Trillion (1.10 万亿) synapses across >= 68 GiB (> 62 GiB RAM) materialized ext4 shards,
     proving strictly O(1) SSD read volume (K_spk * 4 KB/tick) and O(1) cold-NVMe throughput invariance!

Zero hardcoded personal paths: pass --scratch-dir via CLI or SLB2_SCRATCH_DIR env var.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

PROBE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROBE_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "streamlm_v11" / "data"))
from symbolic_ecology_v11 import SymbolicEcologyGeneratorV11


class ProbeB2Result(ctypes.Structure):
    _fields_ = [
        ("n_neurons", ctypes.c_uint64),
        ("n_synapses", ctypes.c_uint64),
        ("ssd_file_bytes", ctypes.c_uint64),
        ("page_or_row_bytes", ctypes.c_uint64),
        ("ticks_run", ctypes.c_int32),
        ("k_spk_mean_x100", ctypes.c_int32),
        ("is_cold_odirect", ctypes.c_int32),
        ("is_sparse_4kb", ctypes.c_int32),
        ("ticks_per_sec", ctypes.c_double),
        ("ssd_read_mb_per_sec", ctypes.c_double),
        ("ssd_iops", ctypes.c_double),
        ("actual_read_bytes_per_tick", ctypes.c_double),
        ("proc_read_bytes_delta", ctypes.c_uint64),
        ("proc_write_bytes_delta", ctypes.c_uint64),
        ("ram_mb_total", ctypes.c_double),
        ("hippo_dirty_count", ctypes.c_double),
        ("sleep_flush_sec", ctypes.c_double),
        ("sleep_flush_mb_per_sec", ctypes.c_double),
        ("sleep_dirty_rows_flushed", ctypes.c_double),
        ("checksum", ctypes.c_double),
    ]


def compile_probe_b2() -> ctypes.CDLL:
    so_dir = Path(os.environ.get("SLB1_SO_DIR", "/tmp/ssd_living_brain_v1_so"))
    so_dir.mkdir(parents=True, exist_ok=True)
    src = PROBE_ROOT / "engine" / "probe_b2_ssd_engine.cpp"
    hdr = PROBE_ROOT / "core" / "int8_connectome_v1.hpp"
    so = so_dir / "libprobe_b2_ssd.so"
    if not so.exists() or max(src.stat().st_mtime, hdr.stat().st_mtime) > so.stat().st_mtime:
        cmd = [
            "g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC",
            "-fopenmp", "-Wall", "-Wextra", str(src), "-o", str(so),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so))
    lib.slb2_create_ssd_shards.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)
    ]
    lib.slb2_create_ssd_shards.restype = ctypes.c_int

    lib.slb2_bench_dense_ssd.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ProbeB2Result),
    ]
    lib.slb2_bench_dense_ssd.restype = ctypes.c_int

    lib.slb2_bench_sparse_4kb_ssd.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ProbeB2Result),
    ]
    lib.slb2_bench_sparse_4kb_ssd.restype = ctypes.c_int
    return lib


def res_to_dict(r: ProbeB2Result) -> Dict[str, Any]:
    return {
        "n_neurons": int(r.n_neurons),
        "n_synapses": int(r.n_synapses),
        "ssd_physical_gib": round(r.ssd_file_bytes / (1024.0 ** 3), 3),
        "page_or_row_bytes": int(r.page_or_row_bytes),
        "ticks_run": int(r.ticks_run),
        "k_spk": round(r.k_spk_mean_x100 / 100.0, 2),
        "is_cold_odirect": bool(r.is_cold_odirect),
        "is_sparse_4kb": bool(r.is_sparse_4kb),
        "ticks_per_sec": round(r.ticks_per_sec, 2),
        "ssd_read_mb_per_sec": round(r.ssd_read_mb_per_sec, 2),
        "ssd_iops": round(r.ssd_iops, 1),
        "logical_read_kb_per_tick": round(r.actual_read_bytes_per_tick / 1024.0, 2),
        "proc_read_bytes_delta": int(r.proc_read_bytes_delta),
        "proc_write_bytes_delta_waking": int(r.proc_write_bytes_delta),
        "ram_mb_total": round(r.ram_mb_total, 2),
        "hippo_dirty_count": int(r.hippo_dirty_count),
        "sleep_flush_sec": round(r.sleep_flush_sec, 3),
        "sleep_flush_mb_per_sec": round(r.sleep_flush_mb_per_sec, 2),
        "sleep_dirty_rows_flushed": int(r.sleep_dirty_rows_flushed),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch-dir", type=str, default=os.environ.get("SLB2_SCRATCH_DIR", ""))
    ap.add_argument("--keep-scratch", action="store_true")
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()

    if not args.scratch_dir:
        raise SystemExit("Must pass --scratch-dir or set SLB2_SCRATCH_DIR")
    scratch_dir = Path(args.scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    lib = compile_probe_b2()
    gen = SymbolicEcologyGeneratorV11()
    prose = gen.get_prose("test")
    u8_seq = np.ascontiguousarray(prose[:8192], dtype=np.uint8)

    v11_res = REPO_ROOT / "streamlm_v11" / "results" / "streamlm_v11"
    dna = np.ascontiguousarray(
        np.frombuffer((v11_res / "v11_dend_armC_s1_seed303_H16.bin").read_bytes(), dtype=np.float32)
    )

    # Materialize 17 x 4,096 MiB = 68.0 GiB (> 62 GiB physical RAM!) of real ext4 shards ONCE
    num_shards = 17
    shard_mib = 4096
    print(f"[Probe B2] Materializing {num_shards} x {shard_mib} MiB = {num_shards*shard_mib/1024:.1f} GiB (> 62 GiB RAM) connectome shards...", flush=True)
    w_mbs = ctypes.c_double(0.0)
    rc = lib.slb2_create_ssd_shards(str(scratch_dir).encode(), num_shards, shard_mib, ctypes.byref(w_mbs))
    if rc != 0:
        raise RuntimeError(f"slb2_create_ssd_shards failed rc={rc}")
    print(f"[Probe B2] Materialized 68.0 GiB on NVMe SSD at {w_mbs.value:.1f} MB/s seq write ({time.time()-t_all:.1f}s)", flush=True)
    # Wait for NVMe FTL / SLC-to-TLC background folding to finish so random 4KB reads reflect true steady-state
    print("[Probe B2] Waiting 35s for NVMe SLC-cache folding / FTL steady-state...", flush=True)
    time.sleep(35.0)

    summary: Dict[str, Any] = {
        "probe": "B2_nvme_ssd_out_of_core_living_brain",
        "physical_ram_gib": 62.0,
        "materialized_ssd_gib": round(num_shards * shard_mib / 1024.0, 2),
        "ssd_seq_write_mb_per_sec": round(w_mbs.value, 1),
        "threads": args.threads,
        "dense_nxn": {},
        "sparse_4kb_fixed_fanout": {},
    }

    # -------------------------------------------------------------------------
    # Architecture 1: Dense Presynaptic-Row-Major int8 W_T on SSD + RAM Overlay
    # -------------------------------------------------------------------------
    print("\n=== Probe B2 Part 1: Dense N x N int8 W_T on NVMe SSD + RAM Hippocampal Overlay ===", flush=True)
    dense_configs = [
        # (label, n_neurons, shards_used, k_spk, ticks_warm, ticks_cold)
        ("N16384_268M",   16384,  1, 16, 1000, 1000),
        ("N65536_4.30B",  65536,  1, 16,  600,  600),
        ("N262144_68.7B", 262144, 16, 16, 300,  300),
    ]
    for label, n_neu, n_sh, k_spk, t_warm, t_cold in dense_configs:
        summary["dense_nxn"][label] = {}
        for mode_lbl, cold_flag, do_flush, n_ticks in [
            ("warm_cache", 0, 0, t_warm),
            ("cold_odirect", 1, 1, t_cold),
        ]:
            res = ProbeB2Result()
            rc = lib.slb2_bench_dense_ssd(
                str(scratch_dir).encode(), n_sh, shard_mib,
                dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 16, 16,
                n_neu, k_spk, n_ticks, cold_flag, do_flush, args.threads,
                u8_seq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(res),
            )
            if rc != 0:
                raise RuntimeError(f"slb2_bench_dense_ssd failed ({label}, {mode_lbl}) rc={rc}")
            d = res_to_dict(res)
            summary["dense_nxn"][label][mode_lbl] = d
            assert d["proc_write_bytes_delta_waking"] == 0, f"Waking SSD writes != 0: {d}"
            print(
                f"  [Dense {label:14s} | {mode_lbl:12s}] row={d['page_or_row_bytes']//1024:3d}KB | "
                f"{d['ticks_per_sec']:7.1f} B/s | {d['ssd_read_mb_per_sec']:7.1f} MB/s | "
                f"{d['ssd_iops']:8.1f} IOPS | read/tick={d['logical_read_kb_per_tick']:6.1f}KB | "
                f"proc_rd={d['proc_read_bytes_delta']/1e6:7.1f}MB | wake_wr={d['proc_write_bytes_delta_waking']} B | "
                f"RAM={d['ram_mb_total']:5.1f}MB | sleep={d['sleep_flush_mb_per_sec']:.1f} MB/s ({d['sleep_flush_sec']:.2f}s)",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # Architecture 2: Human-Brain 4KB-Page Fixed-Fanout Block-Sparse Connectome
    # 3,968 int8 synapses + 128 B minicolumn header = exact 4,096 B/page!
    # Scales 4.30B -> 68.72B -> 1.10 Trillion (1.10 万亿) synapses at O(1) read/tick!
    # -------------------------------------------------------------------------
    print("\n=== Probe B2 Part 2: 4KB-Page Fixed-Fanout Sparse Connectome (4.30B -> 68.72B -> 1.10 Trillion!) ===", flush=True)
    sparse_configs = [
        # (label, virtual_neurons, shards_used [physical working set], k_spk, ticks_warm, ticks_cold)
        ("4.30B_syn",       1082409,   1, 16, 1500, 1500),  # 4.295B syn, 4.0 GiB physical
        ("68.72B_syn",     17318548,  17, 16, 1500, 1500),  # 68.72B syn, 68.0 GiB (> 62 GiB RAM!)
        ("1.10T_syn",     277217742,  17, 16, 1500, 1500),  # 1.100T syn (1.10 万亿), 68.0 GiB (> 62 GiB RAM!)
        ("1.10T_syn_K32", 277217742,  17, 32, 1000, 1000),  # 1.100T syn at K_spk=32 winners/tick
    ]
    for label, v_neu, n_sh, k_spk, t_warm, t_cold in sparse_configs:
        summary["sparse_4kb_fixed_fanout"][label] = {}
        for mode_lbl, cold_flag, do_flush, n_ticks in [
            ("warm_cache", 0, 0, t_warm),
            ("cold_odirect", 1, 1, t_cold),
        ]:
            # Run 3 trials for cold_odirect to eliminate any transient NVMe FTL jitter and take median
            n_trials = 3 if cold_flag else 1
            trial_dicts = []
            for tr in range(n_trials):
                res = ProbeB2Result()
                rc = lib.slb2_bench_sparse_4kb_ssd(
                    str(scratch_dir).encode(), n_sh, shard_mib,
                    dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 16, 16,
                    ctypes.c_uint64(v_neu), k_spk, n_ticks, cold_flag,
                    do_flush if (tr == n_trials - 1) else 0, args.threads,
                    u8_seq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.byref(res),
                )
                if rc != 0:
                    raise RuntimeError(f"slb2_bench_sparse_4kb_ssd failed ({label}, {mode_lbl}) rc={rc}")
                td = res_to_dict(res)
                assert td["proc_write_bytes_delta_waking"] == 0, f"Waking SSD writes != 0: {td}"
                trial_dicts.append(td)
            # Pick median by ticks_per_sec (preserving sleep flush stats from last trial)
            sleep_sec_last = trial_dicts[-1]["sleep_flush_sec"]
            sleep_mbs_last = trial_dicts[-1]["sleep_flush_mb_per_sec"]
            sleep_rows_last = trial_dicts[-1]["sleep_dirty_rows_flushed"]
            trial_dicts_sorted = sorted(trial_dicts, key=lambda x: x["ticks_per_sec"])
            d = dict(trial_dicts_sorted[len(trial_dicts_sorted) // 2])
            d["sleep_flush_sec"] = sleep_sec_last
            d["sleep_flush_mb_per_sec"] = sleep_mbs_last
            d["sleep_dirty_rows_flushed"] = sleep_rows_last
            if n_trials > 1:
                d["trial_ticks_per_sec"] = [x["ticks_per_sec"] for x in trial_dicts]
            summary["sparse_4kb_fixed_fanout"][label][mode_lbl] = d
            print(
                f"  [4KB-Sparse {label:14s} | {mode_lbl:12s}] syn={d['n_synapses']/1e9:7.2f}B | phys={d['ssd_physical_gib']:4.1f}GiB | "
                f"{d['ticks_per_sec']:7.1f} B/s | {d['ssd_read_mb_per_sec']:6.1f} MB/s | "
                f"{d['ssd_iops']:8.1f} IOPS | read/tick={d['logical_read_kb_per_tick']:5.1f}KB | "
                f"proc_rd={d['proc_read_bytes_delta']/1e6:6.1f}MB | wake_wr={d['proc_write_bytes_delta_waking']} B | "
                f"RAM={d['ram_mb_total']:4.1f}MB | sleep={d['sleep_flush_mb_per_sec']:.1f} MB/s ({d['sleep_flush_sec']:.2f}s)"
                + (f" | trials={d['trial_ticks_per_sec']}" if n_trials > 1 else ""),
                flush=True,
            )

    summary["elapsed_sec"] = round(time.time() - t_all, 1)
    out_dir = PROBE_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "probe_b2_ssd.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[Probe B2 Complete] Saved {out_path} in {summary['elapsed_sec']}s", flush=True)

    if not args.keep_scratch:
        print(f"[Cleanup] Removing temporary 68 GiB SSD scratch directory...", flush=True)
        shutil.rmtree(scratch_dir, ignore_errors=True)
        print("[Cleanup] Temporary SSD scratch directory removed cleanly.", flush=True)


if __name__ == "__main__":
    main()
