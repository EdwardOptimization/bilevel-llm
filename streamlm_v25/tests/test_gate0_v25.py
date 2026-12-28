"""
StreamLM v25 — 18/18 Gate-0 Anti-Crutch, Zero-Argmax Continuous Physical Chord Vocalization,
Zero Listening Motor Clamp (`max_abs_listen_motor_clamp == 0.0`), Random Motor Permutation
Invariance (`pi in S_8`), Symmetric Signed Deadzone `elig_post`, Evolved Morphogenesis,
Matched-Cycle L3 Audit, CPU/GPU Roofline, PyTorch<->C++17 Parity & 10k Marathon Gate
(`tests/test_gate0_v25.py`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.streamlm_harness import (  # noqa: E402
    run_common_static_gates,
)

from data.symbolic_ecology_v25 import (  # noqa: E402
    ACT_BYTES,
    WIN_COMP_2FAC,
    WIN_FLOW_2HOP,
    WIN_FLOW_2HOP_LATE,
    WIN_FLOW_3HOP,
    WIN_FLOW_3HOP_LATE,
    WIN_KNOWN_1HOP,
    WIN_MULTI_TRUST,
    WIN_NURSERY,
    SymbolicEcologyGeneratorV25,
    compile_streamlm_v25_libs,
    dna_float_count_v25,
    eval_exam7_fork_cpu_v25,
    eval_marathon_cpu_v25,
    eval_pop_on_batch_v25,
)
from experiments.evolve_streamlm_v25 import (  # noqa: E402
    duplicate_dna_jitter_v25,
    init_decrutched_dna_v25,
)
from experiments.meta_warmup_v25 import (  # noqa: E402
    verify_torch_vs_cpp_parity,
)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[Gate-0 v25 FAIL] {msg}")


def run_speaker_blind_recency_oracle(batch: dict) -> dict:
    """Arbitrary 1..4-byte variable-length key Speaker-Blind Recency Oracle on L4."""
    act_lut = {int(b): idx for idx, b in enumerate(ACT_BYTES)}
    u8_b = batch["u8"]
    wid_b = batch["win_id"]
    wtgt_b = batch["win_tgt"]
    wcat_b = batch["win_cat"]
    nw_b = batch["num_wins"]

    B, T = u8_b.shape
    tot_uncens = 0
    ok_uncens = 0
    net_ft_live_sum = 0.0
    net_ft_uncens_sum = 0.0
    repro_tot = 0

    for b in range(B):
        u8 = u8_b[b]
        wid = wid_b[b]
        wtgt = wtgt_b[b]
        wcat = wcat_b[b]
        nw = int(nw_b[b])

        mem = {}
        E = 100.0
        alive = True
        answered = set()
        t = 0
        while t < T:
            ch = int(u8[t])
            if ch >= 160 and (t == 0 or (int(u8[t - 1]) < 160 and int(u8[t - 1]) != ord("?"))):
                k_end = t
                while k_end < T and k_end < t + 4 and int(u8[k_end]) >= 160:
                    k_end += 1
                z_end = k_end
                while z_end < T and z_end < k_end + 5 and int(u8[z_end]) == 0:
                    z_end += 1
                if z_end > k_end and z_end < T and int(u8[z_end]) in act_lut:
                    key = tuple(int(x) for x in u8[t:k_end])
                    mem[key] = act_lut[int(u8[z_end])]

            w = int(wid[t])
            if 0 <= w < nw and w not in answered:
                answered.add(w)
                cat = int(wcat[w])
                if cat == WIN_NURSERY:
                    t += 1
                    continue
                q_end = t - 1
                k_start = q_end - 1
                while k_start >= 0 and int(u8[k_start]) >= 160:
                    k_start -= 1
                key = tuple(int(x) for x in u8[k_start + 1 : q_end])
                pred = mem.get(key, -1)
                tgt = int(wtgt[w, 0])
                if cat == WIN_MULTI_TRUST:
                    tot_uncens += 1
                    if pred >= 0 and pred == tgt:
                        ok_uncens += 1
                        net_ft_uncens_sum += 24.0
                    elif pred >= 0:
                        net_ft_uncens_sum -= 32.0
                if alive and pred >= 0:
                    if pred == tgt:
                        E += 24.0 - 0.22
                        net_ft_live_sum += 24.0
                    else:
                        E -= 32.0 + 0.22
                        net_ft_live_sum -= 32.0
            if alive:
                E -= 0.052
                while E >= 520.0:
                    E -= 140.0
                    repro_tot += 1
                if E <= 0.0:
                    E = 0.0
                    alive = False
            t += 1

    return {
        "contested_tot": tot_uncens,
        "contested_ok": ok_uncens,
        "contested_acc": float(ok_uncens) / max(1, tot_uncens),
        "net_ft_uncens_mean": net_ft_uncens_sum / float(B),
        "net_ft_live_mean": net_ft_live_sum / float(B),
        "repro_total": repro_tot,
    }


def make_sparse_probe_dna(hc: int, hl: int, rng: np.random.Generator, u_dim: int = 4) -> np.ndarray:
    return init_decrutched_dna_v25(hc, hl, rng, weight_std=0.22, u_dim=u_dim)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--u-dim", type=int, default=4)
    args = ap.parse_args()
    u_dim = int(args.u_dim)

    run_common_static_gates(ROOT, 25, forbid_external_argmax=True)
    import torch
    has_gpu = torch.cuda.is_available()
    print(f"[Gate-0 v25] Compiling StreamLM v25 native C++17 FP64 & FP32 CPU engines (u_dim={u_dim}, build_gpu={has_gpu})...")
    libs = compile_streamlm_v25_libs(ROOT, build_gpu=has_gpu, u_dim=u_dim)
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]

    gen = SymbolicEcologyGeneratorV25()
    hc, hl = 16, 16
    n_f = dna_float_count_v25(hc, hl, u_dim=u_dim)
    exp_bytes = 2008 if u_dim == 1 else (2584 if u_dim == 4 else n_f * 4)
    check(n_f * 4 == exp_bytes, f"Expected {exp_bytes} B DNA at H=16, u_dim={u_dim}, got {n_f*4} B")
    rng = np.random.default_rng(20261228)

    # Check 1-2: Zero runtime malloc, exact energy balance, exact 0.00e+00 sparse == dense bitset parity, ZERO motor clamp
    pop_dna = np.stack([make_sparse_probe_dna(hc, hl, rng, u_dim=u_dim) for _ in range(4)], axis=0)
    batch_l3 = gen.generate_batch("validation", B=4, T=1200, stage=3, arm="C", seed=725, K=16, backward_mix=True)

    lib64.slm25_reset_alloc_counter()
    res_sparse = eval_pop_on_batch_v25(lib64, pop_dna, hc, hl, 256, 160, 3, 9925, batch_l3, dense_ref=False, num_threads=4)
    allocs = int(lib64.slm25_get_alloc_counter())
    res_dense = eval_pop_on_batch_v25(lib64, pop_dna, hc, hl, 256, 160, 3, 9925, batch_l3, dense_ref=True, num_threads=4)

    max_e_err = float(res_sparse["max_energy_balance_err"].max())
    max_clamp = float(res_sparse["max_abs_listen_motor_clamp"].max())
    max_fit_diff = float(np.max(np.abs(res_sparse["fitness"] - res_dense["fitness"])))
    max_w_diff = float(np.max(np.abs(res_sparse["weight_l1_delta"] - res_dense["weight_l1_delta"])))
    mean_wl1 = float(res_sparse["weight_l1_delta"].mean())
    print(f"  [Check 1-2] allocs={allocs} | max|E_err|={max_e_err:.3e} | clamp={max_clamp:.1e} | "
          f"sparse_vs_dense=({max_fit_diff:.3e}, {max_w_diff:.3e}) | mean_wL1={mean_wl1:.1f} | "
          f"deep={res_sparse['deep_interior_frac'].mean():.1%} | skipP={res_sparse['tile_skip_plast_ratio'].mean():.2%}")
    check(allocs == 0, f"Runtime heap allocations detected: {allocs}")
    check(max_e_err < 1e-10, f"Energy conservation drift: {max_e_err}")
    check(max_clamp == 0.0, f"Non-zero listening motor clamp detected: {max_clamp}")
    check(mean_wl1 > 5.0, f"Parity probe did not exercise plasticity: mean_wL1={mean_wl1}")
    check(max_fit_diff == 0.0 and max_w_diff == 0.0, f"Dual-sided sparse plasticity not lossless: {max_fit_diff}, {max_w_diff}")

    # Check 3: Exact 0.00e+00 neutral 2x DNA duplication
    dup_dna = np.stack([duplicate_dna_jitter_v25(pop_dna[i], hc, hl, 0.0, rng, u_dim=u_dim) for i in range(4)], axis=0)
    res_dup = eval_pop_on_batch_v25(lib64, dup_dna, hc * 2, hl * 2, 256, 160, 3, 9925, batch_l3, dense_ref=False, num_threads=4)
    dup_diff = float(np.max(np.abs(res_sparse["fitness"] - res_dup["fitness"])))
    print(f"  [Check 3]   neutral_2x_duplication max|dfit|={dup_diff:.3e} ({n_f*4} B -> {dna_float_count_v25(hc*2, hl*2, u_dim=u_dim)*4} B)")
    check(dup_diff == 0.0, f"Neutral duplication drift: {dup_diff}")

    # Check 4 & 4b: Evolved Morphogenesis + PV+ Homeostasis O(1) active_hid & Var(cur_i) across N = 80 -> 16,384
    rng_pv = np.random.default_rng(25)
    probe_dna = make_sparse_probe_dna(hc, hl, rng_pv, u_dim=u_dim)
    for _ in range(128):
        cand = make_sparse_probe_dna(hc, hl, rng_pv, u_dim=u_dim)
        t_rms, t_atp, t_act, t_ginh = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        lib32.slm25_probe_pv_homeostasis(
            cand.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            256, 192, ctypes.c_uint64(424242),
            ctypes.byref(t_rms), ctypes.byref(t_atp), ctypes.byref(t_act), ctypes.byref(t_ginh),
        )
        if 0.12 <= t_rms.value <= 1.20 and 2.0 <= t_act.value <= 16.0 and t_atp.value <= 0.045:
            probe_dna = cand
            break
    rms_vals, atp_vals, act_vals, ginh_vals = [], [], [], []
    for nm, nh in [(80, 16), (256, 192), (1024, 960), (4096, 4032), (16384, 16320)]:
        c_rms, c_atp, c_act, c_ginh = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        rc = lib32.slm25_probe_pv_homeostasis(
            probe_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, ctypes.c_uint64(424242),
            ctypes.byref(c_rms), ctypes.byref(c_atp), ctypes.byref(c_act), ctypes.byref(c_ginh),
        )
        check(rc == 0, f"probe_pv_homeostasis failed at N={nm} rc={rc}")
        rms_vals.append(c_rms.value)
        atp_vals.append(c_atp.value)
        act_vals.append(c_act.value)
        ginh_vals.append(c_ginh.value)
    print(f"  [Check 4]   PV+ + Sparse CC Homeostasis (N=80->16,384, 0 N_hid reads): "
          f"active_hid={[round(a, 1) for a in act_vals]} | g_inh={[round(g, 2) for g in ginh_vals]} | "
          f"RMS={[round(v, 3) for v in rms_vals]} | ATP={[round(a, 4) for a in atp_vals]}")
    check(max(act_vals) < 52.0 and act_vals[-1] < 48.0, f"PV+ failed to bound active_hid O(1) at N=16,384: {act_vals}")
    check(ginh_vals[-1] > ginh_vals[0], f"PV+ g_inh did not self-regulate upward with N: {ginh_vals}")
    check(max(atp_vals) < 0.12, f"ATP drift: {atp_vals}")

    c_in = 7 + u_dim
    low_th_dna = np.zeros(n_f, dtype=np.float32)
    low_th_dna[c_in - 1] = 1.0
    low_th_dna[hc * c_in + (2 * u_dim) * hc] = -2.8
    lt_act, lt_ginh = [], []
    for nm, nh in [(80, 16), (256, 192), (1024, 960), (4096, 4032), (16384, 16320)]:
        c_rms, c_atp, c_act, c_ginh = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        rc = lib32.slm25_probe_pv_homeostasis(
            low_th_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, ctypes.c_uint64(424242),
            ctypes.byref(c_rms), ctypes.byref(c_atp), ctypes.byref(c_act), ctypes.byref(c_ginh),
        )
        check(rc == 0, f"low-th probe failed at N={nm} rc={rc}")
        lt_act.append(c_act.value)
        lt_ginh.append(c_ginh.value)
    print(f"  [Check 4b]  Low-th (~0.12) Additive PV+ Anti-Saturation (N=80->16,384): "
          f"active_hid={[round(a, 1) for a in lt_act]} | g_inh={[round(g, 2) for g in lt_ginh]}")
    check(max(lt_act) < 52.0 and lt_act[-1] < 48.0, f"Low-th PV+ failed to bound active_hid O(1): {lt_act}")
    check(max(lt_ginh) < 3.5, f"Low-th additive PV+ saturated g_inh >= 3.5: {lt_ginh}")

    # Check 5: Anti-shortcut baselines (Silent Stone, Chatterbox, AND Uniform Babble) strictly starve (< -85) across L1..L4
    zero_dna = np.zeros((1, n_f), dtype=np.float32)
    chat_dna = np.zeros((1, n_f), dtype=np.float32)
    chat_dna[0, c_in - 1] = 1.0
    chat_dna[0, hc * c_in + u_dim * hc] = 6.0
    chat_dna[0, hc * c_in + (2 * u_dim) * hc] = -6.0
    # Moderate uniform-babble DNA: drives all 8 muscles equally around ~0.6 without choking glottis
    bab_dna = np.zeros((1, n_f), dtype=np.float32)
    bab_dna[0, c_in - 1] = 1.0
    bab_dna[0, hc * c_in + u_dim * hc] = 2.0
    bab_dna[0, hc * c_in + (2 * u_dim) * hc] = -2.2
    for stg in (1, 2, 3, 4):
        b_st = gen.generate_batch("validation", B=8, T=2400, stage=stg, arm="C", seed=800 + stg, K=16)
        f_st = float(eval_pop_on_batch_v25(lib64, zero_dna, hc, hl, 256, 160, stg, 5500 + stg, b_st, ramp=1.0)["fitness"].mean())
        f_ch = float(eval_pop_on_batch_v25(lib64, chat_dna, hc, hl, 256, 160, stg, 5500 + stg, b_st, ramp=1.0)["fitness"].mean())
        f_bb = float(eval_pop_on_batch_v25(lib64, bab_dna,  hc, hl, 256, 160, stg, 5500 + stg, b_st, ramp=1.0)["fitness"].mean())
        check(f_st < -85.0 and f_ch < -85.0 and f_bb < -85.0,
              f"Stage {stg} shortcut survived: stone={f_st}, chat={f_ch}, uniform_babble={f_bb}")
    print(f"  [Check 5]   Silent Stone={f_st:.2f}, Chatterbox={f_ch:.2f}, Uniform Babble={f_bb:.2f} all strictly starve (< -85) across L1..L4")

    # Check 5b: Savanna Bridge Ecology Viability Gate on Stage 3 (ramp=1.0)
    b_s3_val = gen.generate_batch("validation", B=16, T=2200, stage=3, arm="C", seed=703794, K=16)
    n2_s3 = sum(int(np.isin(b_s3_val["win_cat"][i, :b_s3_val["num_wins"][i]], [WIN_FLOW_2HOP, WIN_FLOW_2HOP_LATE]).sum()) for i in range(16)) / 16.0
    n3_s3 = sum(int(np.isin(b_s3_val["win_cat"][i, :b_s3_val["num_wins"][i]], [WIN_FLOW_3HOP, WIN_FLOW_3HOP_LATE]).sum()) for i in range(16)) / 16.0
    mh_cal_s3 = n2_s3 * 52.0 + n3_s3 * 84.0
    r_s3_st = eval_pop_on_batch_v25(lib32, zero_dna, hc, hl, 256, 160, 3, 600003, b_s3_val, num_threads=4, ramp=1.0)
    check(mh_cal_s3 >= 1560.0, f"Stage 3 multi-hop calorie pool {mh_cal_s3:.0f} < 3x 520 cal (1,560)!")
    check(float(r_s3_st["max_abs_listen_motor_clamp"].max()) == 0.0, "Stage 3 non-zero query-time motor clamp!")
    print(f"  [Check 5b]  Savanna Bridge Ecology (Stage 3 ramp=1.0): "
          f"mh_pool={mh_cal_s3:.0f} cal (>=1,560) | Stone={float(r_s3_st['fitness'].mean()):+.2f} | q_clamp=0.0: PASS")

    # Check 6: MANDATORY Anti-Leak Recency Oracle on 256 L4 variable-length shared-prefix streams
    for arm_test, mute_flag in [("A", False), ("B", False), ("C", False), ("C", True)]:
        b_leak = gen.generate_batch(
            "test", B=256, T=2400, stage=4, arm=arm_test, seed=942500 + ord(arm_test),
            K=16, mute_spk_wires=mute_flag, mute_text_tags=mute_flag,
        )
        orc = run_speaker_blind_recency_oracle(b_leak)
        tag = f"Arm-{arm_test}{'_muted' if mute_flag else ''}"
        repro_mean = orc["repro_total"] / 256.0
        print(f"  [Check 6]   Recency Oracle ({tag:11s}, 256 var-len streams): uncens_acc={orc['contested_acc']:.2%} "
              f"({orc['contested_ok']}/{orc['contested_tot']}) | uncens_F-T={orc['net_ft_uncens_mean']:+.1f} | "
              f"live_F-T={orc['net_ft_live_mean']:+.1f} | repro={orc['repro_total']}/256 ({repro_mean:.3f}/stream)")
        check(orc["contested_acc"] <= 0.520, f"Recency leak detected on {tag}: {orc['contested_acc']:.2%}")
        check(orc["net_ft_uncens_mean"] < 0.0 and orc["net_ft_live_mean"] < 0.0, f"Recency oracle gained net food on {tag}: {orc}")
        check(repro_mean < 0.05, f"Recency oracle reproduced too often on {tag}: {orc['repro_total']}/256")

    # Check 7 & 7b: Matched-cycle L3 Forward + Late-Grounded 2/3-hop audit + Strict <= 1 Query Per Binding
    b_s10 = gen.generate_batch("test", B=16, T=2200, stage=3, arm="C", seed=932500, K=16, flow_ticks_override=10, matched_flow_pad=True)
    b_r1  = gen.generate_batch("test", B=16, T=2200, stage=3, arm="C", seed=932500, K=16, flow_ticks_override=1,  matched_flow_pad=True)
    b_fl  = gen.generate_batch("test", B=16, T=2200, stage=3, arm="C", seed=932500, K=16, flow_ticks_override=10, flow_distractor_flood=True, matched_flow_pad=True)
    b_s3_std = gen.generate_batch("train", B=32, T=2200, stage=3, arm="C", seed=932501, K=16)
    c2f = int((b_s10["win_cat"] == WIN_FLOW_2HOP).sum())
    c2l = int((b_s10["win_cat"] == WIN_FLOW_2HOP_LATE).sum())
    c3f = int((b_s10["win_cat"] == WIN_FLOW_3HOP).sum())
    c3l = int((b_s10["win_cat"] == WIN_FLOW_3HOP_LATE).sum())
    mq_s10 = int(b_s10["max_queries_per_binding"])
    mq_std = int(b_s3_std["max_queries_per_binding"])
    check(np.array_equal(b_s10["num_wins"], b_r1["num_wins"]) and np.array_equal(b_s10["num_wins"], b_fl["num_wins"]), "Matched-cycle win counts diverged!")
    check(c2f > 0 and c2l > 0 and c3f > 0 and c3l > 0, f"Missing L3 Forward/Late categories: {c2f}, {c2l}, {c3f}, {c3l}")
    check(mq_s10 <= 1 and mq_std <= 1, f"Stage 3 multi-query RL shortcut leak: max_queries_per_binding=({mq_s10}, {mq_std}) > 1!")
    print(f"  [Check 7]   Matched-Cycle L3 Forward+Late & <=1 Query/Binding Audit: 2hF={c2f}, 2hL={c2l}, 3hF={c3f}, 3hL={c3l}, max_q_per_bind=({mq_s10},{mq_std})")

    # Check 8: CPU Always-Learning Throughput at N = 4,096
    prose_u8 = np.ascontiguousarray(gen.get_prose("validation")[:4096], dtype=np.uint8)
    bps_4096_16 = 0.0
    skp_4096 = 0.0
    for nm, nh in [(96, 32), (256, 192), (1024, 960), (4096, 4032)]:
        bps1, skf1, skp1, pre1 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        bps16, skf16, skp16, pre16 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        t_len = 2048 if nm <= 1024 else 512
        lib32.slm25_bench_cpu_throughput(
            probe_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, t_len, 1, 1, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(bps1), ctypes.byref(skf1), ctypes.byref(skp1), ctypes.byref(pre1),
        )
        lib32.slm25_bench_cpu_throughput(
            probe_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, t_len, 16, 16, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(bps16), ctypes.byref(skf16), ctypes.byref(skp16), ctypes.byref(pre16),
        )
        if nm == 4096:
            bps_4096_16 = bps16.value
            skp_4096 = skp1.value
        print(f"  [Check 8]   CPU Always-Learning int8 N={nm:4d}: 1-core={bps1.value:8.1f} B/s | 16-core={bps16.value:9.1f} B/s | skipF={skf1.value:.1%} | skipP={skp1.value:.3%} | active_spk={pre1.value:.1f}")
    speedup_vs_v10 = bps_4096_16 / 54.2
    print(f"  [Check 8]   N=4,096 16-core speedup vs v10 (54.2 B/s): {speedup_vs_v10:.1f}x ({bps_4096_16:.1f} B/s, skipP={skp_4096:.3%})")
    check(bps_4096_16 >= 271.0, f"N=4096 CPU throughput below 5x v10 target (271 B/s): {bps_4096_16:.1f} B/s")

    # Check 8b: Permanent Dynamic GPU Roofline & Straggler Throughput Gate (pop=96, B=8, T=2200, wall_sec <= 1.50)
    if has_gpu:
        rng_g = np.random.default_rng(258888)
        pop_mix = np.stack(
            [init_decrutched_dna_v25(hc, hl, rng_g, weight_std=0.22, u_dim=u_dim) for _ in range(64)]
            + [init_decrutched_dna_v25(hc, hl, rng_g, weight_std=0.45, u_dim=u_dim) for _ in range(32)],
            axis=0,
        )
        b_gpu = gen.generate_batch("train", B=8, T=2200, stage=3, arm="C", seed=258899, K=16, backward_mix=True)
        eval_pop_on_batch_v25(libs["gpu"], pop_mix, hc, hl, 256, 160, 3, 258900, b_gpu, use_gpu=True)
        t_g0 = time.perf_counter()
        eval_pop_on_batch_v25(libs["gpu"], pop_mix, hc, hl, 256, 160, 3, 258901, b_gpu, use_gpu=True)
        wall_gpu = time.perf_counter() - t_g0
        bt_per_s = (96.0 * 8.0 * 2200.0) / max(1e-6, wall_gpu)
        print(f"  [Check 8b]  GPU Roofline & Straggler Gate (pop=96, B=8, T=2200, N=256, noisy mutants): "
              f"wall={wall_gpu:.3f}s ({bt_per_s/1e6:.2f}M brain-ticks/s, {9.4/max(1e-3, wall_gpu):.1f}x vs v15)")
        check(wall_gpu <= 1.50 and bt_per_s >= 1.1e6,
              f"GPU Roofline Gate FAILED: wall={wall_gpu:.3f}s (> 1.50s) or {bt_per_s/1e6:.2f}M < 1.1M brain-ticks/s!")
    else:
        raise RuntimeError("[Check 8b FAIL] RTX 5080 GPU must be visible to pass the Dynamic GPU Roofline Gate!")

    # Check 9: Stage-A PyTorch <-> Native C++17 Forward Parity (Continuous Chord, Zero Argmax, Zero Clamp)
    pt_rep = verify_torch_vs_cpp_parity(libs, gen, hc=hc, hl=hl, u_dim=u_dim)
    print(f"  [Check 9]   PyTorch Stage-A <-> C++17 Parity (Continuous Chord): mean_wL1={pt_rep['mean_wL1']:.1f} | "
          f"vs_cpu32=(dfit={pt_rep['torch_vs_cpu32_max_dfit']:.3e}, dw={pt_rep['torch_vs_cpu32_rel_dw']:.3e}) | "
          f"vs_cpu64=(dfit={pt_rep['torch_vs_cpu64_max_dfit']:.3e}, dw={pt_rep['torch_vs_cpu64_rel_dw']:.3e})")
    check(pt_rep["mean_wL1"] >= 15.0, f"PyTorch parity probe did not exercise plasticity: {pt_rep}")
    check(pt_rep["torch_vs_cpu64_rel_dw"] < 1e-4 and pt_rep["torch_vs_cpu64_max_dfit"] < 1e-3 and pt_rep["torch_vs_cpu32_rel_dw"] < 5e-4,
          f"PyTorch Stage-A <-> C++17 parity exceeded threshold: {pt_rep}")

    # Check 10: Evolved Morphogenesis `dev_p[0..3]` Continuous Sweep (0 hardcoded percentages!)
    b_tiny = gen.generate_batch("validation", B=4, T=120, stage=1, arm="C", seed=251010, K=8, max_seq_len=1)
    deep_sweep = []
    for d0 in (-2.0, 0.0, +2.0):
        d_probe = probe_dna.copy()
        d_probe[-4] = float(d0)
        r_sw = eval_pop_on_batch_v25(lib32, d_probe, hc, hl, 512, 448, 1, 251011, b_tiny, mitosis_on=False, num_threads=4)
        deep_sweep.append(float(r_sw["deep_interior_frac"].mean()))
    print(f"  [Check 10]  Evolved Morphogenesis Sweep dev_p[0]=(-2, 0, +2) -> deep_interior_frac={[round(x, 3) for x in deep_sweep]}")
    check(deep_sweep[0] < 0.10 and 0.40 <= deep_sweep[1] <= 0.60 and deep_sweep[2] > 0.90,
          f"Evolved morphogenesis dev_p[0] did not span full 0%..100% range: {deep_sweep}")

    # Check 11: 10,000-Byte Fast Non-Senescent Steady-State Drift Gate (full 100k B in audit_streamlm_v25.py)
    marathon = gen.generate_marathon_stream("validation", T=10000, chapter_len=5000, stage=1, arm="C", seed=251100, K=16, max_seq_len=1)
    lib32.slm25_reset_alloc_counter()
    mrep = eval_marathon_cpu_v25(lib32, probe_dna, hc, hl, 1024, 960, 1, 251199, marathon, chunk_len=5000, keep_alive_clamp=True)
    m_allocs = int(lib32.slm25_get_alloc_counter())
    c0, c_end = mrep["chunks"][0], mrep["chunks"][-1]
    print(f"  [Check 11]  10k-Byte Non-Senescent Gate (N=1,024, {mrep['bytes_per_sec']:.0f} B/s): "
          f"allocs={m_allocs} | actH={c0['mean_active_hid']:.1f}->{c_end['mean_active_hid']:.1f} | "
          f"g_inh={c0['g_inh']:.2f}->{c_end['g_inh']:.2f} | w127={c_end['w127_frac']:.3%} | s2_127={c_end['s2_127_frac']:.3%}")
    check(m_allocs == 0, f"Marathon runtime mallocs: {m_allocs}")
    check(c_end["mean_active_hid"] < 52.0 and c_end["w127_frac"] < 0.03 and c_end["s2_127_frac"] < 0.03,
          f"10k-byte steady-state drift/calcification failure: {c_end}")

    # Check 12: Permanent Dynamic Deep-Interior Reachability & Symmetry Gate across N = 192 -> 16,384 at zero_dna
    zero_1d = np.zeros(n_f, dtype=np.float32)
    deep_stats = []
    for nm, nh in [(192, 128), (16384, 16320)]:
        d_frac, d_cur = ctypes.c_double(), ctypes.c_double()
        rc = lib32.slm25_probe_deep_reachability(
            zero_1d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, ctypes.c_uint64(251212),
            ctypes.byref(d_frac), ctypes.byref(d_cur),
        )
        check(rc == 0, f"slm25_probe_deep_reachability failed at N={nm} rc={rc}")
        deep_stats.append((nm, d_frac.value, d_cur.value))
        check(0.25 <= d_frac.value <= 0.75, f"Deep-interior symmetry violation at N={nm}: deep_frac={d_frac.value:.3f}")
        check(d_cur.value > 1e-3, f"Deep interior disconnected (chicken-and-egg!) at N={nm}: mean|cur_deep|={d_cur.value:.3e}")
    print(f"  [Check 12]  Deep-Interior Reachability & Symmetry (dna=0, 10 ticks): "
          + " | ".join(f"N={nm}: deep={df:.1%}, mean|cur_deep|={dc:.4f}" for nm, df, dc in deep_stats))

    # Check 13: Exam 6 Natural Zero-Shot Compositional 0-Overlap & 0-Fake-Token Gate
    b_ex6 = gen.generate_compositional_batch("validation", B=16, T=2200, seed=221300, return_meta=True)
    check(not np.any(b_ex6["u8"] == ord("!")), "Fake cue token '!' detected in Exam 6 stream!")
    n_at = int((b_ex6["win_cat"] == WIN_KNOWN_1HOP).sum())
    n_cp = int((b_ex6["win_cat"] == WIN_COMP_2FAC).sum())
    check(n_at > 0 and n_cp > 0, f"Missing atomic/compositional windows in Exam 6: {n_at}, {n_cp}")
    for m in b_ex6["meta"]:
        check(len(set(m["train_pairs"]) & set(m["test_pairs"])) == 0, f"Exam 6 train/test overlap: {m}")
        check(len(set(m["act_a"]) & set(m["act_b"])) == 0, f"Exam 6 actA/actB overlap: {m}")
    print(f"  [Check 13]  Exam 6 Natural Compositional Zero-Overlap Gate (0 fake tokens, atomic={n_at}, comp={n_cp}): PASS")

    # Check 14: Motor Permutation Consistency (pi=id default + arbitrary perm_phon_override) & Zero Query Clamp
    p_id = np.tile(np.arange(8, dtype=np.int8), (8, 1))
    p_scram = np.tile(np.array([3, 7, 0, 5, 1, 6, 2, 4], dtype=np.int8), (8, 1))
    b_id = gen.generate_batch("validation", B=8, T=600, stage=1, arm="C", seed=251400, K=16, perm_phon_override=p_id)
    b_sc = gen.generate_batch("validation", B=8, T=600, stage=1, arm="C", seed=251400, K=16, perm_phon_override=p_scram)
    r_id_z = eval_pop_on_batch_v25(lib64, zero_dna, hc, hl, 256, 160, 1, 851400, b_id, num_threads=4)
    r_sc_z = eval_pop_on_batch_v25(lib64, zero_dna, hc, hl, 256, 160, 1, 851400, b_sc, num_threads=4)
    pop_act = pop_dna.copy()
    pop_act[:, c_in - 1] += 0.6
    pop_act[:, hc * c_in + (2 * u_dim) * hc] -= 1.6
    r_id_p = eval_pop_on_batch_v25(lib64, pop_act, hc, hl, 256, 160, 1, 851400, b_id, num_threads=4)
    r_sc_p = eval_pop_on_batch_v25(lib64, pop_act, hc, hl, 256, 160, 1, 851400, b_sc, num_threads=4)
    z_perm_mean_diff = float(abs(r_id_z["fitness"].mean() - r_sc_z["fitness"].mean()))
    z_max_fit = float(max(r_id_z["fitness"].mean(), r_sc_z["fitness"].mean()))
    p_perm_food_diff = float(np.max(np.abs(r_id_p["total_food_gain"] - r_sc_p["total_food_gain"])))
    clamp_p = float(max(r_id_p["max_abs_listen_motor_clamp"].max(), r_sc_p["max_abs_listen_motor_clamp"].max()))
    b_def = gen.generate_batch("validation", B=4, T=300, stage=1, arm="C", seed=251410, K=8)
    for b in range(4):
        check(np.array_equal(b_def["perm_phon"][b], np.arange(8, dtype=np.int8)), "v25a default perm_phon must be identity!")
    check(z_perm_mean_diff < 2.0 and z_max_fit < -20.0 and p_perm_food_diff > 0.0 and clamp_p == 0.0,
          f"Motor permutation consistency check failed: z_mean_diff={z_perm_mean_diff}, z_fit={z_max_fit}, food_sens={p_perm_food_diff}, q_clamp={clamp_p}")
    print(f"  [Check 14]  Motor Permutation Consistency (pi=id default, stone_mean_diff={z_perm_mean_diff:.3f}, "
          f"active_food_sensitivity={p_perm_food_diff:.2f}, q_clamp={clamp_p:.1e}): PASS")

    # Check 14b: Exam 7 Forked First-Shot Zero-Feedback Critical-Edge Swap (Continuous Chord Shapes & blood_dE==0)
    ep7 = gen.generate_exam7_swap_episode("validation", seed=251420)
    check(int(ep7["max_queries_per_chain"]) == 1 and int(ep7["num_wins_suf"]) == 16 and int(ep7["num_wins_rl4"]) == 64,
          f"Exam 7 structure mismatch: suf={ep7['num_wins_suf']}, rl4={ep7['num_wins_rl4']}")
    for qm in ep7["q_meta"]:
        check(int(qm["y_A"]) != int(qm["y_B"]), f"Exam 7 swap pair has identical target: {qm}")
    e7_res = eval_exam7_fork_cpu_v25(lib64, probe_dna, hc, hl, 256, 160, 851420, ep7)
    check(e7_res["exam_max_abs_blood_dE"] == 0.0, f"Exam 7 blood_dE non-zero during zero-feedback exam: {e7_res['exam_max_abs_blood_dE']}")
    check(e7_res["chord_A"].shape == (16, 8) and e7_res["chord_B"].shape == (16, 8)
          and e7_res["chord_M"].shape == (16, 8) and e7_res["chord_RL4"].shape == (64, 8),
          "Exam 7 continuous chord shape mismatch")
    check(e7_res["cur_peak_A"].shape == (16, 8) and e7_res["cur_peak_B"].shape == (16, 8), "Exam 7 cur_peak shape mismatch")
    print(f"  [Check 14b] Exam 7 Forked 1st-Shot Continuous-Chord Swap (blood_dE={e7_res['exam_max_abs_blood_dE']:.1e}, "
          f"q_per_chain=1, chord_A/B/M=(16,8), chord_RL4=(64,8)): PASS")

    # Check 15: Bitter-Lesson Automatic Pre-Launch Gate (incl. Gate-4A Zero External Argmax!)
    bl_proc = subprocess.run(
        [sys.executable, "-IB", str(ROOT.parent / "tools" / "bitter_lesson_gate.py"),
         "--mode", "pre-launch", "--target-dir", str(ROOT)],
        capture_output=True, text=True, check=False,
    )
    bl_out = json.loads(bl_proc.stdout) if bl_proc.stdout.strip().startswith("{") else {"ok": False, "raw": bl_proc.stdout + bl_proc.stderr}
    check(bl_proc.returncode == 0 and bool(bl_out.get("ok")), f"Bitter-Lesson Pre-Launch Gate FAILED: {bl_out}")
    bl_det = bl_out["details"]["streamlm_v25.hpp"]
    print(f"  [Check 15]  Bitter-Lesson Four-Gate Pre-Launch: PASS (branches={bl_det['branches']}<=77, floats={bl_det['floats']}<=66)")

    print(f"[Gate-0 v25] ALL 18/18 STREAMLM V25 ({n_f*4} B, u_dim={u_dim}, ZERO-ARGMAX, ZERO-CLAMP) CHECKS PASSED!")


if __name__ == "__main__":
    main()
