"""
Shared StreamLM Outer-Loop & Gate-0 Harness (`tools/streamlm_harness`).

Single source of truth for `streamlm_v25+` outer-loop infrastructure so new
versions never copy-paste 9,000+ lines of boilerplate or regress GPU utilization:
  * `gpu_wave`: SM wave-quantization efficiency math & batch alignment.
  * `prefetch`: Spawn-safe multi-process deterministic ring-buffer batch prefetcher.
  * `cmaes`: Shared `SepCMAES`, cold-start muP genome init, neutral 2x duplication,
    morphogenesis decoder, and rollout summary reducer.
  * `gates`: Shared static Gate-0 checks (Check 0 / 0b / 0c) and end-to-end
    duty-cycle `PERF_RECEIPT.json` writer/verifier enforced by `bitter_lesson_gate.py`.
"""

from .cmaes import (
    SepCMAES,
    decode_morphogenesis,
    dna_float_count,
    duplicate_dna_jitter,
    init_decrutched_dna,
    summarize_rollout_res,
)
from .gates import (
    DIAGNOSTIC_IDENTIFIERS,
    GpuPowerSampler,
    PERF_THRESHOLDS,
    compute_version_code_sha256,
    query_gpu_power_watts,
    record_and_verify_perf_receipt,
    run_common_static_gates,
    verify_absorbing_death_and_solvency,
    verify_diagnostic_randomization_invariance,
    verify_ecological_bridge_viability,
    verify_existing_perf_receipt,
)
from .gpu_wave import (
    align_batch_size_to_sm_waves,
    compute_sm_wave_metrics,
    query_gpu_sm_count,
)
from .prefetch import AsyncBatchPrefetcher

__all__ = [
    "AsyncBatchPrefetcher",
    "DIAGNOSTIC_IDENTIFIERS",
    "GpuPowerSampler",
    "PERF_THRESHOLDS",
    "SepCMAES",
    "align_batch_size_to_sm_waves",
    "compute_sm_wave_metrics",
    "compute_version_code_sha256",
    "decode_morphogenesis",
    "dna_float_count",
    "duplicate_dna_jitter",
    "init_decrutched_dna",
    "query_gpu_power_watts",
    "query_gpu_sm_count",
    "record_and_verify_perf_receipt",
    "run_common_static_gates",
    "summarize_rollout_res",
    "verify_absorbing_death_and_solvency",
    "verify_diagnostic_randomization_invariance",
    "verify_ecological_bridge_viability",
    "verify_existing_perf_receipt",
]
