#!/usr/bin/env python3
"""
Unit & Parity Self-Tests for `tools/streamlm_harness` (`tools/test_streamlm_harness.py`).

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""` in workers, 0 GPU memory touched):
  1. SM wave-quantization math (`12x8=96` on `84` SMs -> `57.1%` FAIL; `12x7=84` -> `100.0%` PASS).
  2. Shared `SepCMAES` & `duplicate_dna_jitter` bit-for-bit parity vs `streamlm_v24`.
  3. Multi-process `AsyncBatchPrefetcher` bit-for-bit `0.0` byte diff vs synchronous `generate_batch`.
  4. `PERF_RECEIPT.json` threshold enforcement & automatic stale-SHA invalidation on code edit.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.streamlm_harness import (  # noqa: E402
    AsyncBatchPrefetcher,
    SepCMAES,
    align_batch_size_to_sm_waves,
    compute_sm_wave_metrics,
    dna_float_count,
    duplicate_dna_jitter,
    init_decrutched_dna,
    record_and_verify_perf_receipt,
    verify_ecological_bridge_viability,
    verify_existing_perf_receipt,
)


def test_sm_wave_quantization() -> None:
    m96 = compute_sm_wave_metrics(12 * 8, n_sm=84)
    assert not m96["ok"] and abs(m96["wave_efficiency"] - 96.0 / 168.0) < 1e-3, f"Expected 96 blocks to fail 75%: {m96}"
    m84 = compute_sm_wave_metrics(12 * 7, n_sm=84)
    assert m84["ok"] and m84["wave_efficiency"] == 1.0 and m84["n_waves"] == 1, f"Expected 84 blocks 100%: {m84}"
    b_aligned = align_batch_size_to_sm_waves(pop_count=12, target_b=8, n_sm=84)
    assert b_aligned == 7, f"Expected aligned B=7 for pop=12 on 84 SMs, got {b_aligned}"
    print("  [1/4] SM wave-quantization & batch alignment (96->57.1% FAIL, 84->100.0% PASS): OK")


def test_cmaes_and_dna_parity_vs_v24() -> None:
    v24_root = REPO_ROOT / "streamlm_v24"
    if str(v24_root) not in sys.path:
        sys.path.insert(0, str(v24_root))
    from experiments.evolve_streamlm_v24 import (
        SepCMAES as SepCMAESV24,
        duplicate_dna_jitter_v24,
        init_decrutched_dna_v24,
    )

    assert dna_float_count(16, 16, u_dim=1) == 502
    assert dna_float_count(16, 16, u_dim=4) == 646

    r1 = np.random.default_rng(20261228)
    r2 = np.random.default_rng(20261228)
    d1 = init_decrutched_dna(16, 16, r1, u_dim=4)
    d2 = init_decrutched_dna_v24(16, 16, r2, u_dim=4)
    assert np.array_equal(d1, d2), "init_decrutched_dna diverged from v24"

    dup1 = duplicate_dna_jitter(d1, 16, 16, 0.015, r1, u_dim=4)
    dup2 = duplicate_dna_jitter_v24(d2, 16, 16, 0.015, r2, u_dim=4)
    assert np.array_equal(dup1, dup2), "duplicate_dna_jitter diverged from v24"

    es1 = SepCMAES(d1, sigma_init=0.035, popsize=32)
    es2 = SepCMAESV24(d2, sigma_init=0.035, popsize=32)
    for _ in range(4):
        p1, z1 = es1.ask(r1)
        p2, z2 = es2.ask(r2)
        assert np.array_equal(p1, p2)
        fake_fit = r1.standard_normal(32)
        _ = r2.standard_normal(32)
        es1.tell(p1, z1, fake_fit)
        es2.tell(p2, z2, fake_fit)
    assert np.allclose(es1.mean, es2.mean, atol=0.0, rtol=0.0), "SepCMAES trajectory diverged from v24"
    print("  [2/4] Shared SepCMAES + cold-start init + 2x duplication exact 0.0 parity vs v24: OK")


def test_async_prefetch_exact_determinism() -> None:
    eco_mod = REPO_ROOT / "streamlm_v24" / "data" / "symbolic_ecology_v24.py"
    v24_root = REPO_ROOT / "streamlm_v24"
    if str(v24_root) not in sys.path:
        sys.path.insert(0, str(v24_root))
    from data.symbolic_ecology_v24 import SymbolicEcologyGeneratorV24

    gen_sync = SymbolicEcologyGeneratorV24()
    gen_specs = []
    for g in range(3):
        gs = 101 * 100003 + 3 * 10007 + g * 9173
        gen_specs.append((
            g,
            dict(split="train", B=4, T=400, stage=3, arm="C", seed=gs, K=12, backward_mix=True),
            dict(split="train", B=6, T=400, stage=3, arm="C", seed=gs + 5003, K=12, backward_mix=True),
            dict(split="train", B=7, T=400, stage=3, arm="C", seed=gs + 6007, K=16, backward_mix=True),
        ))

    with AsyncBatchPrefetcher(
        module_path=eco_mod,
        class_name="SymbolicEcologyGeneratorV24",
        num_workers=3,
        max_inflight=9,
        repo_root=REPO_ROOT,
    ) as pref:
        for g_out, b_tr, b_256, b_1k in pref.iter_generation_triplets(gen_specs):
            g_exp, kw_tr, kw_256, kw_1k = gen_specs[g_out]
            assert g_out == g_exp
            for b_async, kw in ((b_tr, kw_tr), (b_256, kw_256), (b_1k, kw_1k)):
                b_ref = gen_sync.generate_batch(**kw)
                assert set(b_async.keys()) == set(b_ref.keys()), f"Key set mismatch: {b_async.keys()} vs {b_ref.keys()}"
                for k, v_ref in b_ref.items():
                    v_async = b_async[k]
                    if isinstance(v_ref, np.ndarray):
                        assert np.array_equal(v_async, v_ref), f"Prefetch array mismatch on key={k} gen={g_out}"
                    else:
                        assert v_async == v_ref, f"Prefetch scalar mismatch on key={k} gen={g_out}: {v_async} != {v_ref}"
    print("  [3/4] Multi-process AsyncBatchPrefetcher exact 0-byte parity vs synchronous generator: OK")


def test_perf_receipt_thresholds_and_sha_invalidation() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        vroot = Path(tmp) / "streamlm_v25"
        (vroot / "core").mkdir(parents=True)
        hpp = vroot / "core" / "streamlm_v25.hpp"
        hpp.write_text("// version 1\n", encoding="utf-8")

        # 1. Slow/low-duty-cycle run MUST fail
        failed_as_expected = False
        try:
            record_and_verify_perf_receipt(
                vroot,
                stage_a_step_ms=3200.0,
                stage_b_gen_wall_ms=5200.0,
                stage_b_gpu_kernel_ms=1900.0,
                conf1k_blocks=96,
                gpu_sm_count=84,
            )
        except AssertionError:
            failed_as_expected = True
        assert failed_as_expected, "Slow 96-block low-duty-cycle receipt should have raised AssertionError"

        # 1b. 62.3 W single-SM straggler sawtooth (even with 99.9% NVML duty cycle!) MUST fail
        failed_sawtooth = False
        try:
            record_and_verify_perf_receipt(
                vroot,
                stage_a_step_ms=110.0,
                stage_b_gen_wall_ms=1800.0,
                stage_b_gpu_kernel_ms=1799.0,
                conf1k_blocks=84,
                gpu_sm_count=84,
                stressed_stage_b_gen_wall_ms=7700.0,
                stressed_max_wL1_1k=65000.0,
                mean_gpu_power_watts=62.3,
                idle_gpu_power_watts=49.0,
            )
        except AssertionError:
            failed_sawtooth = True
        assert failed_sawtooth, "62.3W 1-wave straggler sawtooth receipt should have raised AssertionError"

        # 2. Fast 2-wave straggler-hardened high-wattage run MUST pass
        rec = record_and_verify_perf_receipt(
            vroot,
            stage_a_step_ms=110.0,
            stage_b_gen_wall_ms=650.0,
            stage_b_gpu_kernel_ms=640.0,
            conf1k_blocks=168,
            gpu_sm_count=84,
            stressed_stage_b_gen_wall_ms=920.0,
            stressed_max_wL1_1k=85000.0,
            mean_gpu_power_watts=165.0,
            idle_gpu_power_watts=49.0,
        )
        ok, errs, _ = verify_existing_perf_receipt(vroot)
        assert ok and not errs and rec["ok"], f"Valid receipt rejected: {errs}"

        # 3. Editing any code file MUST invalidate stale receipt SHA-256
        hpp.write_text("// version 2 edited after benchmark\n", encoding="utf-8")
        ok_stale, errs_stale, _ = verify_existing_perf_receipt(vroot)
        assert not ok_stale and any("Stale" in e for e in errs_stale), f"Stale receipt was not invalidated: {errs_stale}"
    print("  [4/5] PERF_RECEIPT.json threshold enforcement & stale-SHA invalidation: OK")


def test_savanna_bridge_viability_catches_v24_s3_trap() -> None:
    v24_root = REPO_ROOT / "streamlm_v24"
    v23_root = REPO_ROOT / "streamlm_v23"
    for p in (v24_root, v23_root):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from data.symbolic_ecology_v24 import SymbolicEcologyGeneratorV24, compile_streamlm_v24_libs, eval_pop_on_batch_v24
    from data.symbolic_ecology_v23 import SymbolicEcologyGeneratorV23

    libs_u4 = compile_streamlm_v24_libs(v24_root, build_gpu=False, u_dim=4)
    v22_s2 = np.frombuffer(
        (REPO_ROOT / "streamlm_v22" / "results" / "streamlm_v22" / "v22_dend_armC_s2_seed101_H16.bin").read_bytes(),
        dtype=np.float32,
    )
    v23_s2 = np.frombuffer(
        (REPO_ROOT / "streamlm_v23" / "results" / "streamlm_v23" / "v23_dend_armC_s2_seed202_H16.bin").read_bytes(),
        dtype=np.float32,
    )
    v22_s3 = np.frombuffer(
        (REPO_ROOT / "streamlm_v22" / "results" / "streamlm_v22" / "v22_dend_armC_s3_seed303_H16.bin").read_bytes(),
        dtype=np.float32,
    )
    v23_s3 = np.frombuffer(
        (REPO_ROOT / "streamlm_v23" / "results" / "streamlm_v23" / "v23_dend_armC_s3_seed202_H16.bin").read_bytes(),
        dtype=np.float32,
    )
    founders = [("v22_s2", v22_s2), ("v23_s2", v23_s2), ("v22_s3", v22_s3), ("v23_s3", v23_s3)]
    stone = np.zeros_like(v22_s3)

    # Synthetic starvation trap (modeled on pre-fix v24 Stage-3 where Stone=-94.89 beat ALL s1/s2/s3 founders=-96.4..-102.6)
    caught = False
    try:
        verify_ecological_bridge_viability(
            lambda d: -94.89 if bool(np.all(d == 0.0)) else -98.50,
            founders,
            stone,
        )
    except AssertionError:
        caught = True
    assert caught, "Check 5b should catch Silent-Stone starvation traps!"

    b_s3_v24 = SymbolicEcologyGeneratorV24().generate_batch("validation", B=16, T=2200, stage=3, arm="C", seed=101 * 31 + 3 * 701, K=16)
    rep_24 = verify_ecological_bridge_viability(
        lambda d: eval_pop_on_batch_v24(libs_u4["cpu32"], d, 16, 16, 256, 160, 3, 999, b_s3_v24, num_threads=8, ramp=1.0)["fitness"].mean(),
        founders,
        stone,
        min_surplus_over_silent_stone=20.0,
    )
    assert rep_24["ok"], f"Remediated v24 Stage-3 Savanna Bridge should pass Check 5b: {rep_24}"

    b_s3_v23 = SymbolicEcologyGeneratorV23().generate_batch("validation", B=16, T=2200, stage=3, arm="C", seed=101 * 31 + 3 * 701, K=16)
    rep_23 = verify_ecological_bridge_viability(
        lambda d: eval_pop_on_batch_v24(libs_u4["cpu32"], d, 16, 16, 256, 160, 3, 999, b_s3_v23, num_threads=8, ramp=1.0)["fitness"].mean(),
        founders,
        stone,
        min_surplus_over_silent_stone=20.0,
    )
    assert rep_23["ok"], f"v23 Stage-3 healthy bridge should pass Check 5b: {rep_23}"
    print(
        f"  [5/5] Empirical Check 5b Savanna Bridge Gate (caught starvation trap, "
        f"passed v24 S3 +{rep_24['best_surplus_over_stone']:.1f} & v23 S3 +{rep_23['best_surplus_over_stone']:.1f}): OK"
    )


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    print("[streamlm_harness] Running CPU parity & gate unit tests...")
    test_sm_wave_quantization()
    test_cmaes_and_dna_parity_vs_v24()
    test_async_prefetch_exact_determinism()
    test_perf_receipt_thresholds_and_sha_invalidation()
    test_savanna_bridge_viability_catches_v24_s3_trap()
    print("[streamlm_harness] ALL 5/5 UNIT & PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
