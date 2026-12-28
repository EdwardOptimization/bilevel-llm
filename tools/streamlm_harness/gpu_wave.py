"""
GPU Streaming Multiprocessor (SM) Wave-Quantization Math (`tools/streamlm_harness/gpu_wave.py`).

Prevents tail-wave GPU under-utilization (e.g., launching `12 x 8 = 96` heavy `N=1,024`
blocks on RTX 5080's `84` SMs, which splits into `84 + 12` waves with 85.7% of SMs idle
during wave 2 -> 57.1% overall wave efficiency).
"""

from __future__ import annotations

import ctypes
import math
from typing import Any, Dict


def query_gpu_sm_count(default_sm: int = 84, probe_device: bool = False) -> int:
    """Return GPU SM count without allocating a PyTorch CUDA context when `probe_device` is True."""
    if not probe_device:
        return int(default_sm)
    # Use libcudart `cudaDeviceGetAttribute(attr=16 [MultiProcessorCount], dev=0)` -> 0 B VRAM
    for soname in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"):
        try:
            cudart = ctypes.CDLL(soname)
            val = ctypes.c_int(0)
            rc = cudart.cudaDeviceGetAttribute(ctypes.byref(val), ctypes.c_int(16), ctypes.c_int(0))
            if rc == 0 and val.value > 0:
                return int(val.value)
        except Exception:
            continue
    return int(default_sm)


def compute_sm_wave_metrics(
    total_blocks: int,
    n_sm: int = 84,
    min_efficiency: float = 0.75,
) -> Dict[str, Any]:
    """Compute full-wave occupancy efficiency assuming 1 heavy resident block per SM.

    `wave_efficiency = total_blocks / (ceil(total_blocks / n_sm) * n_sm)`.
    Example (`n_sm = 84` on RTX 5080):
      * `96` blocks (`12 x 8`): `2` waves (`168` slots) -> `57.1%` efficiency (FAIL < 75%)
      * `84` blocks (`12 x 7`): `1` wave  (`84` slots)  -> `100.0%` efficiency (PASS)
      * `144` blocks (`12 x 12`): `2` waves (`168` slots) -> `85.7%` efficiency (PASS)
      * `768` blocks (`96 x 8`): `10` waves (`840` slots) -> `91.4%` efficiency (PASS)
    """
    blocks = max(1, int(total_blocks))
    sms = max(1, int(n_sm))
    n_waves = int(math.ceil(blocks / float(sms)))
    wave_slots = n_waves * sms
    tail_blocks = blocks - (n_waves - 1) * sms
    wave_eff = float(blocks) / float(wave_slots)
    tail_eff = float(tail_blocks) / float(sms)
    return {
        "total_blocks": blocks,
        "n_sm": sms,
        "n_waves": n_waves,
        "tail_blocks": tail_blocks,
        "tail_wave_util": round(tail_eff, 4),
        "wave_efficiency": round(wave_eff, 4),
        "min_efficiency_required": round(float(min_efficiency), 4),
        "ok": bool(wave_eff + 1e-9 >= float(min_efficiency)),
    }


def align_batch_size_to_sm_waves(
    pop_count: int,
    target_b: int,
    n_sm: int = 84,
    min_b: int = 4,
    max_b: int = 32,
    min_efficiency: float = 0.75,
) -> int:
    """Choose `B` nearest `target_b` so `pop_count * B` satisfies `wave_efficiency >= min_efficiency`."""
    pop = max(1, int(pop_count))
    tgt = max(min_b, min(max_b, int(target_b)))
    if compute_sm_wave_metrics(pop * tgt, n_sm=n_sm, min_efficiency=min_efficiency)["ok"]:
        return tgt

    best_b = tgt
    best_score = (-1.0, -9999)
    for cand_b in range(min_b, max_b + 1):
        m = compute_sm_wave_metrics(pop * cand_b, n_sm=n_sm, min_efficiency=min_efficiency)
        eff = float(m["wave_efficiency"])
        dist = abs(cand_b - tgt)
        if m["ok"]:
            # Prefer closest to target_b, breaking ties by higher wave efficiency
            score = (100.0 - float(dist), int(round(eff * 10000)))
        else:
            score = (eff, -dist)
        if score > best_score:
            best_score = score
            best_b = cand_b
    return best_b
