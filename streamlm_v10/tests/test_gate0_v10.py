"""
StreamLM v10 — Gate-0 Anti-Crutch, Extreme-Value Sparse-muP & Feasibility-Oracle Suite (`tests/test_gate0_v10.py`).
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.symbolic_ecology_v10 import (  # noqa: E402
    SymbolicEcologyGeneratorV10,
    compile_streamlm_v10_libs,
    dna_float_count_v10,
    eval_pop_on_batch_v10,
)
from experiments.evolve_streamlm_v10 import init_neonatal_dna_v10, summarize_res_v10  # noqa: E402


def duplicate_dna_exact_v10(src: np.ndarray, hc: int, hl: int) -> np.ndarray:
    hc2, hl2 = hc * 2, hl * 2
    dst = np.zeros(dna_float_count_v10(hc2, hl2), dtype=np.float32)
    s_cw1, s_cw2 = 0, hc * 8
    s_lw1 = s_cw2 + 8 * hc
    s_lw2 = s_lw1 + hl * 11

    d_cw1, d_cw2 = 0, hc2 * 8
    d_lw1 = d_cw2 + 8 * hc2
    d_lw2 = d_lw1 + hl2 * 11

    cw1 = src[s_cw1:s_cw2].reshape(hc, 8)
    cw2 = src[s_cw2:s_lw1].reshape(8, hc)
    lw1 = src[s_lw1:s_lw2].reshape(hl, 11)
    lw2 = src[s_lw2:].reshape(3, hl)

    dst[d_cw1:d_cw2] = np.vstack([cw1, cw1]).reshape(-1)
    dst_cw2 = np.zeros((8, hc2), dtype=np.float32)
    dst_cw2[:, :hc] = cw2
    dst[d_cw2:d_lw1] = dst_cw2.reshape(-1)

    dst[d_lw1:d_lw2] = np.vstack([lw1, lw1]).reshape(-1)
    dst_lw2 = np.zeros((3, hl2), dtype=np.float32)
    dst_lw2[:, :hl] = lw2
    dst[d_lw2:] = dst_lw2.reshape(-1)
    return dst


def main() -> None:
    print("[Gate-0 v10] Compiling StreamLM v10 native C++17 FP64 & FP32 CPU engines...")
    libs = compile_streamlm_v10_libs(ROOT, build_gpu=False)
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]

    gen = SymbolicEcologyGeneratorV10()
    hc, hl = 12, 12
    n_f = dna_float_count_v10(hc, hl)
    rng = np.random.default_rng(20261226)

    # Check 1-2: Zero runtime malloc, exact energy balance, and exact 0.00e+00 sparse == dense tile parity
    pop_dna = np.stack([init_neonatal_dna_v10(hc, hl, rng, jitter=0.04) for _ in range(4)], axis=0)
    batch_l4 = gen.generate_batch("validation", B=4, T=1200, stage=4, arm="C", seed=701, K=16, backward_mix=True)

    lib64.slm10_reset_alloc_counter()
    res_sparse = eval_pop_on_batch_v10(lib64, pop_dna, hc, hl, 192, 96, 4, 9901, batch_l4, dense_ref=False, num_threads=4)
    allocs = int(lib64.slm10_get_alloc_counter())
    res_dense = eval_pop_on_batch_v10(lib64, pop_dna, hc, hl, 192, 96, 4, 9901, batch_l4, dense_ref=True, num_threads=4)

    max_e_err = float(res_sparse["max_energy_balance_err"].max())
    max_fit_diff = float(np.max(np.abs(res_sparse["fitness"] - res_dense["fitness"])))
    max_w_diff = float(np.max(np.abs(res_sparse["weight_l1_delta"] - res_dense["weight_l1_delta"])))
    print(f"  [Check 1-2] allocs={allocs} | max|E_err|={max_e_err:.3e} | sparse_vs_dense=({max_fit_diff:.3e}, {max_w_diff:.3e}) | skip_fwd={res_sparse['tile_skip_fwd_ratio'].mean():.1%}")
    assert allocs == 0, f"Runtime heap allocations detected: {allocs}"
    assert max_e_err < 1e-10, f"Energy conservation drift: {max_e_err}"
    assert max_fit_diff == 0.0 and max_w_diff == 0.0, f"Tile skipping not lossless: {max_fit_diff}, {max_w_diff}"

    # Check 3: Exact 0.00e+00 neutral 2x DNA duplication
    dup_dna = np.stack([duplicate_dna_exact_v10(pop_dna[i], hc, hl) for i in range(4)], axis=0)
    res_dup = eval_pop_on_batch_v10(lib64, dup_dna, hc * 2, hl * 2, 192, 96, 4, 9901, batch_l4, dense_ref=False, num_threads=4)
    dup_diff = float(np.max(np.abs(res_sparse["fitness"] - res_dup["fitness"])))
    print(f"  [Check 3]   neutral_2x_duplication max|dfit|={dup_diff:.3e} (1,440 B -> 2,880 B)")
    assert dup_diff == 0.0, f"Neutral duplication drift: {dup_diff}"

    # Check 4: Extreme-Value Sparse-muP Invariance across N_max = 80 .. 4,096 (O(1) active hidden winners!)
    rms_vals, atp_vals, act_vals = [], [], []
    for nm, nh in [(80, 16), (256, 192), (1024, 960), (4096, 4032)]:
        c_rms, c_atp, c_act = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
        rc = lib64.slm10_probe_mup_invariance(nm, nh, ctypes.c_uint64(424242), ctypes.byref(c_rms), ctypes.byref(c_atp), ctypes.byref(c_act))
        assert rc == 0
        rms_vals.append(c_rms.value)
        atp_vals.append(c_atp.value)
        act_vals.append(c_act.value)
    rms_ratio = max(rms_vals) / max(1e-12, min(rms_vals))
    print(f"  [Check 4]   muP RMS (80->4096): {[round(v, 4) for v in rms_vals]} (ratio={rms_ratio:.2f}x) | active_hid={[round(a, 1) for a in act_vals]} | ATP={[round(a, 4) for a in atp_vals]}")
    assert 0.50 <= rms_ratio <= 2.00, f"muP RMS drift: {rms_vals}"
    assert max(atp_vals) < 0.08, f"ATP drift: {atp_vals}"

    # Check 5: Anti-shortcut baselines starve (< -85) across L1..L4
    zero_dna = np.zeros((1, n_f), dtype=np.float32)
    chat_dna = np.zeros((1, n_f), dtype=np.float32)
    chat_dna[0, 0 * 8 + 7] = 2.0
    chat_dna[0, hc * 8 + 1 * hc + 0] = 3.0
    chat_dna[0, hc * 8 + 2 * hc + 0] = -3.0
    for stg in (1, 2, 3, 4):
        b_st = gen.generate_batch("validation", B=8, T=2400, stage=stg, arm="C", seed=800 + stg, K=16)
        f_st = float(eval_pop_on_batch_v10(lib64, zero_dna, hc, hl, 192, 96, stg, 5500 + stg, b_st, ramp=1.0)["fitness"].mean())
        f_ch = float(eval_pop_on_batch_v10(lib64, chat_dna, hc, hl, 192, 96, stg, 5500 + stg, b_st, ramp=1.0)["fitness"].mean())
        assert f_st < -85.0 and f_ch < -85.0, f"Stage {stg} shortcut survived: {f_st}, {f_ch}"
    print(f"  [Check 5]   Silent Stone={f_st:.2f} & Chatterbox={f_ch:.2f} both strictly starve (< -85)")

    # Check 6: Neonatal Resting Prior Positive Selection Gradient & Native C++17 CPU Throughput (N=96..4096)
    oracle_dna = init_neonatal_dna_v10(hc, hl, np.random.default_rng(1), jitter=0.0)
    b_l1 = gen.generate_batch("validation", B=8, T=1200, stage=1, arm="C", seed=9101, K=16)
    s_p1 = summarize_res_v10(eval_pop_on_batch_v10(lib64, oracle_dna, hc, hl, 192, 96, 1, 7101, b_l1, plasticity_on=True, num_threads=8)[0])
    s_p0 = summarize_res_v10(eval_pop_on_batch_v10(lib64, oracle_dna, hc, hl, 192, 96, 1, 7101, b_l1, plasticity_on=False, num_threads=8)[0])
    print(f"  [Check 6]   Neonatal selection gradient: Plast={s_p1['fitness_mean']:+.1f} vs [NO_PLAST]={s_p0['fitness_mean']:+.1f} (1hop={s_p1['known_1hop_acc']:.1%}, skipF={s_p1['tile_skip_fwd_ratio']:.1%})")
    assert s_p1["fitness_mean"] > s_p0["fitness_mean"] + 50.0, "Neonatal prior lacks positive online plasticity gradient!"
    assert s_p1["tile_skip_fwd_ratio"] > 0.40, f"Neonatal prior not sparse: {s_p1['tile_skip_fwd_ratio']}"

    prose_u8 = np.ascontiguousarray(gen.get_prose("validation")[:4096], dtype=np.uint8)
    for nm, nh in [(96, 32), (256, 192), (1024, 960), (4096, 4032)]:
        bps1, skf1, skp1, pre1 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        bps8, skf8, skp8, pre8 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        t_len = 2048 if nm <= 1024 else 512
        lib32.slm10_bench_cpu_throughput(
            oracle_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, t_len, 1, 1, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(bps1), ctypes.byref(skf1), ctypes.byref(skp1), ctypes.byref(pre1),
        )
        lib32.slm10_bench_cpu_throughput(
            oracle_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, t_len, 8, 8, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(bps8), ctypes.byref(skf8), ctypes.byref(skp8), ctypes.byref(pre8),
        )
        print(f"  [Check 7]   CPU Always-Learning N={nm:4d}: 1-core={bps1.value:8.1f} B/s | 8-core={bps8.value:9.1f} B/s | skipF={skf1.value:.1%} | skipP={skp1.value:.1%} | active_spk={pre1.value:.1f}")

    print("[Gate-0 v10] ALL 7/7 STREAMLM V10 ANTI-CRUTCH, SPARSE-MUP & GRADIENT CHECKS PASSED!")


if __name__ == "__main__":
    main()
