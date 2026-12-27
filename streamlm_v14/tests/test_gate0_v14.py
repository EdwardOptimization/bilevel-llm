"""
StreamLM v14 — 12/12 Gate-0 Anti-Crutch (incl. cortical_th_scale ban), Native int8_nearest +
All-or-None Unit Action Potential Parity, Local PV+ O(1) Homeostasis (N=80 -> 16,384),
Savanna 1/2/3-Hop Matched-Cycle Audit, Anti-Leak Recency Oracle, CPU Throughput &
Check 11 (100,000-Byte Non-Senescent Steady-State Drift Gate) (`tests/test_gate0_v14.py`).
"""

from __future__ import annotations

import ast
import ctypes
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.symbolic_ecology_v14 import (  # noqa: E402
    ACT_BYTES,
    WIN_FLOW_2HOP,
    WIN_FLOW_3HOP,
    WIN_MULTI_TRUST,
    SymbolicEcologyGeneratorV14,
    compile_streamlm_v14_libs,
    dna_float_count_v14,
    eval_marathon_cpu_v14,
    eval_pop_on_batch_v14,
)
from experiments.evolve_streamlm_v14 import (  # noqa: E402
    duplicate_dna_jitter_v14,
    init_decrutched_dna_v14,
)
from experiments.meta_warmup_v14 import (  # noqa: E402
    build_birth_tensors_np,
    verify_torch_vs_cpp_parity,
)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[Gate-0 v14 FAIL] {msg}")


def run_speaker_blind_recency_oracle(batch: dict) -> dict:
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
        for t in range(T):
            ch = int(u8[t])
            if ch >= 160 and t + 3 < T and int(u8[t + 1]) >= 160 and int(u8[t + 2]) == 0:
                if t == 0 or int(u8[t - 1]) != ord("?"):
                    k = t + 2
                    while k < T and k < t + 7 and int(u8[k]) == 0:
                        k += 1
                    if k < T and int(u8[k]) in act_lut:
                        mem[(int(u8[t]), int(u8[t + 1]))] = act_lut[int(u8[k])]
            w = int(wid[t])
            if 0 <= w < nw and w not in answered:
                answered.add(w)
                key = (int(u8[t - 3]), int(u8[t - 2])) if t >= 3 else (-1, -1)
                pred = mem.get(key, -1)
                tgt = int(wtgt[w])
                cat = int(wcat[w])
                if cat == WIN_MULTI_TRUST:
                    tot_uncens += 1
                    if pred >= 0 and pred == tgt:
                        ok_uncens += 1
                        net_ft_uncens_sum += 24.0
                    elif pred >= 0:
                        net_ft_uncens_sum -= 30.0
                if alive and pred >= 0:
                    if pred == tgt:
                        E += 24.0 - 0.22
                        net_ft_live_sum += 24.0
                    else:
                        E -= 30.0 + 0.22
                        net_ft_live_sum -= 30.0
            if alive:
                E -= 0.052
                while E >= 480.0:
                    E -= 140.0
                    repro_tot += 1
                if E <= 0.0:
                    E = 0.0
                    alive = False

    return {
        "contested_tot": tot_uncens,
        "contested_ok": ok_uncens,
        "contested_acc": float(ok_uncens) / max(1, tot_uncens),
        "net_ft_uncens_mean": net_ft_uncens_sum / float(B),
        "net_ft_live_mean": net_ft_live_sum / float(B),
        "repro_total": repro_tot,
    }


def _strip_cpp_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def _strip_py_comments(src: str) -> str:
    return re.sub(r"#[^\n]*", "", src)


def check_0_static_bitter_lesson_and_hygiene() -> None:
    banned_crutch_tokens = [
        "cur_ff",
        "shunt_cc",
        "cort_plast_gate",
        "assoc_g",
        "pre_gain",
        "phasic_bnd",
        "G_omega",
        "softmax",
        "attention",
        "cross_entropy",
        "24.0",
    ]
    crutch_targets = [
        (ROOT / "core" / "streamlm_v14.hpp", _strip_cpp_comments),
        (ROOT / "engine" / "streamlm_v14_gpu.cu", _strip_cpp_comments),
        (ROOT / "experiments" / "evolve_streamlm_v14.py", _strip_py_comments),
    ]
    for path, stripper in crutch_targets:
        code = stripper(path.read_text(encoding="utf-8"))
        for tok in banned_crutch_tokens:
            check(tok not in code, f"Banned Bitter-Lesson crutch token '{tok}' found in {path.relative_to(ROOT)}")

    banned_purified_tokens = [
        "cortical_th_scale",
        "elig_slow",
        "elig_post_slow",
        "ca_slow",
        "g_nmda",
        "mg_unblock",
        "c_b2",
        "cb2",
    ]
    purified_targets = [
        (ROOT / "core" / "streamlm_v14.hpp", _strip_cpp_comments),
        (ROOT / "engine" / "streamlm_v14_gpu.cu", _strip_cpp_comments),
        (ROOT / "experiments" / "evolve_streamlm_v14.py", _strip_py_comments),
        (ROOT / "experiments" / "meta_warmup_v14.py", _strip_py_comments),
    ]
    for path, stripper in purified_targets:
        code = stripper(path.read_text(encoding="utf-8"))
        for tok in banned_purified_tokens:
            check(tok not in code, f"Banned purified token '{tok}' found in {path.relative_to(ROOT)}")

    mw_path = ROOT / "experiments" / "meta_warmup_v14.py"
    mw_src = mw_path.read_text(encoding="utf-8")
    mw_lines = mw_src.splitlines()
    tree = ast.parse(mw_src)
    banned_meta_tokens = ["WIN_FLOW_2HOP", "WIN_FLOW_3HOP", "WIN_MULTI_TRUST", "flow_2hop_acc", "flow_3hop_acc", "trust_acc", "wage_loc"]
    checked_fns = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("metabolic_meta_bptt_loss", "eval_cpp_multistage_val"):
            checked_fns.add(node.name)
            fn_code = _strip_py_comments("\n".join(mw_lines[node.lineno - 1 : node.end_lineno]))
            for tok in banned_meta_tokens:
                check(tok not in fn_code, f"Banned Stage-A peeking token '{tok}' found in {node.name}()")
    check(checked_fns == {"metabolic_meta_bptt_loss", "eval_cpp_multistage_val"},
          f"Missing Stage-A functions for AST check: {checked_fns}")

    forbidden_hygiene = ["/" + "home/", "/" + "root/", "/" + "mnt/" + "deepflow", "SSH_" + "PASSWORD"]
    for ext in ("*.hpp", "*.cpp", "*.cu", "*.py", "*.sh"):
        for path in sorted(ROOT.rglob(ext)):
            if path.resolve() == Path(__file__).resolve():
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            for pat in forbidden_hygiene:
                check(pat not in txt, f"Leaked hygiene token '{pat}' found in {path.relative_to(ROOT)}")
    print("  [Check 0]   Static Bitter-Lesson Anti-Crutch (incl. cortical_th_scale ban), Anti-Peeking & Hygiene: PASS")


def make_sparse_probe_dna(hc: int, hl: int, rng: np.random.Generator) -> np.ndarray:
    return init_decrutched_dna_v14(hc, hl, rng, weight_std=0.22)


def main() -> None:
    check_0_static_bitter_lesson_and_hygiene()
    print("[Gate-0 v14] Compiling StreamLM v14 native C++17 FP64 & FP32 CPU engines...")
    libs = compile_streamlm_v14_libs(ROOT, build_gpu=False)
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]

    gen = SymbolicEcologyGeneratorV14()
    hc, hl = 16, 16
    n_f = dna_float_count_v14(hc, hl)
    check(n_f * 4 == 1992, f"Expected 1,992 B DNA at H=16, got {n_f*4} B")
    rng = np.random.default_rng(20261227)

    # Check 1-2: Zero runtime malloc, exact energy balance, and exact 0.00e+00 sparse == dense bitset parity
    pop_dna = np.stack([make_sparse_probe_dna(hc, hl, rng) for _ in range(4)], axis=0)
    batch_l3 = gen.generate_batch("validation", B=4, T=1200, stage=3, arm="C", seed=714, K=16, backward_mix=True)

    lib64.slm14_reset_alloc_counter()
    res_sparse = eval_pop_on_batch_v14(lib64, pop_dna, hc, hl, 192, 96, 3, 9914, batch_l3, dense_ref=False, num_threads=4)
    allocs = int(lib64.slm14_get_alloc_counter())
    res_dense = eval_pop_on_batch_v14(lib64, pop_dna, hc, hl, 192, 96, 3, 9914, batch_l3, dense_ref=True, num_threads=4)

    max_e_err = float(res_sparse["max_energy_balance_err"].max())
    max_fit_diff = float(np.max(np.abs(res_sparse["fitness"] - res_dense["fitness"])))
    max_w_diff = float(np.max(np.abs(res_sparse["weight_l1_delta"] - res_dense["weight_l1_delta"])))
    mean_wl1 = float(res_sparse["weight_l1_delta"].mean())
    print(f"  [Check 1-2] allocs={allocs} | max|E_err|={max_e_err:.3e} | sparse_vs_dense=({max_fit_diff:.3e}, {max_w_diff:.3e}) | mean_wL1={mean_wl1:.1f} | w127={res_sparse['w127_frac'].mean():.3%} | skipP={res_sparse['tile_skip_plast_ratio'].mean():.2%}")
    check(allocs == 0, f"Runtime heap allocations detected: {allocs}")
    check(max_e_err < 1e-10, f"Energy conservation drift: {max_e_err}")
    check(mean_wl1 > 5.0, f"Parity probe did not exercise plasticity: mean_wL1={mean_wl1}")
    check(max_fit_diff == 0.0 and max_w_diff == 0.0, f"Dual-sided sparse plasticity not lossless: {max_fit_diff}, {max_w_diff}")

    # Check 3: Exact 0.00e+00 neutral 2x DNA duplication (1,992 B -> 3,976 B)
    dup_dna = np.stack([duplicate_dna_jitter_v14(pop_dna[i], hc, hl, 0.0, rng) for i in range(4)], axis=0)
    res_dup = eval_pop_on_batch_v14(lib64, dup_dna, hc * 2, hl * 2, 192, 96, 3, 9914, batch_l3, dense_ref=False, num_threads=4)
    dup_diff = float(np.max(np.abs(res_sparse["fitness"] - res_dup["fitness"])))
    print(f"  [Check 3]   neutral_2x_duplication max|dfit|={dup_diff:.3e} ({n_f*4} B -> {dna_float_count_v14(hc*2, hl*2)*4} B)")
    check(dup_diff == 0.0, f"Neutral duplication drift: {dup_diff}")

    # Check 4: All-or-None + PV+ Homeostasis O(1) active_hid & O(1) cur RMS across N = 80 -> 16,384 (0 N_hid reads!)
    rng_pv = np.random.default_rng(7)
    probe_dna = make_sparse_probe_dna(hc, hl, rng_pv)
    for _ in range(128):
        cand = make_sparse_probe_dna(hc, hl, rng_pv)
        t_rms, t_atp, t_act, t_ginh = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        lib32.slm14_probe_pv_homeostasis(
            cand.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            256, 192, ctypes.c_uint64(424242),
            ctypes.byref(t_rms), ctypes.byref(t_atp), ctypes.byref(t_act), ctypes.byref(t_ginh),
        )
        if 0.15 <= t_rms.value <= 1.20 and 2.0 <= t_act.value <= 16.0:
            probe_dna = cand
            break
    rms_vals, atp_vals, act_vals, ginh_vals = [], [], [], []
    for nm, nh in [(80, 16), (256, 192), (1024, 960), (4096, 4032), (16384, 16320)]:
        c_rms, c_atp, c_act, c_ginh = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        rc = lib32.slm14_probe_pv_homeostasis(
            probe_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, ctypes.c_uint64(424242),
            ctypes.byref(c_rms), ctypes.byref(c_atp), ctypes.byref(c_act), ctypes.byref(c_ginh),
        )
        check(rc == 0, f"probe_pv_homeostasis failed at N={nm} rc={rc}")
        rms_vals.append(c_rms.value)
        atp_vals.append(c_atp.value)
        act_vals.append(c_act.value)
        ginh_vals.append(c_ginh.value)
    print(f"  [Check 4]   All-or-None PV+ Homeostasis (N=80->16,384, 0 N_hid reads): "
          f"active_hid={[round(a, 1) for a in act_vals]} | g_inh={[round(g, 2) for g in ginh_vals]} | "
          f"RMS={[round(v, 3) for v in rms_vals]} | ATP={[round(a, 4) for a in atp_vals]}")
    check(max(act_vals) < 48.0 and act_vals[-1] < 45.0, f"PV+ failed to bound active_hid O(1) at N=16,384: {act_vals}")
    check(ginh_vals[-1] > ginh_vals[0], f"PV+ g_inh did not self-regulate upward with N: {ginh_vals}")
    check(max(atp_vals) < 0.08, f"ATP drift: {atp_vals}")

    # Check 4b: Explicit low-th (th ~ 0.12) additive PV+ anti-saturation probe across N = 80 -> 16,384
    low_th_dna = np.zeros(n_f, dtype=np.float32)
    low_th_dna[7] = 1.0
    low_th_dna[hc * 8 + 2 * hc] = -2.8
    lt_act, lt_ginh = [], []
    for nm, nh in [(80, 16), (192, 128), (1024, 960), (4096, 4032), (16384, 16320)]:
        c_rms, c_atp, c_act, c_ginh = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        rc = lib32.slm14_probe_pv_homeostasis(
            low_th_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, ctypes.c_uint64(424242),
            ctypes.byref(c_rms), ctypes.byref(c_atp), ctypes.byref(c_act), ctypes.byref(c_ginh),
        )
        check(rc == 0, f"low-th probe_pv_homeostasis failed at N={nm} rc={rc}")
        lt_act.append(c_act.value)
        lt_ginh.append(c_ginh.value)
    print(f"  [Check 4b]  Low-th (~0.12) Additive PV+ Anti-Saturation (N=80->16,384): "
          f"active_hid={[round(a, 1) for a in lt_act]} | g_inh={[round(g, 2) for g in lt_ginh]}")
    check(max(lt_act) < 48.0 and lt_act[-1] < 45.0, f"Low-th PV+ failed to bound active_hid O(1): {lt_act}")
    check(max(lt_ginh) < 3.5, f"Low-th additive PV+ saturated g_inh >= 3.5: {lt_ginh}")

    # Check 5: Anti-shortcut baselines strictly starve (< -85) across L1..L4
    zero_dna = np.zeros((1, n_f), dtype=np.float32)
    chat_dna = np.zeros((1, n_f), dtype=np.float32)
    chat_dna[0, 7] = 1.0
    chat_dna[0, hc * 8 + hc] = 6.0
    chat_dna[0, hc * 8 + 2 * hc] = -6.0
    for stg in (1, 2, 3, 4):
        b_st = gen.generate_batch("validation", B=8, T=2400, stage=stg, arm="C", seed=800 + stg, K=16)
        f_st = float(eval_pop_on_batch_v14(lib64, zero_dna, hc, hl, 192, 96, stg, 5500 + stg, b_st, ramp=1.0)["fitness"].mean())
        f_ch = float(eval_pop_on_batch_v14(lib64, chat_dna, hc, hl, 192, 96, stg, 5500 + stg, b_st, ramp=1.0)["fitness"].mean())
        check(f_st < -85.0 and f_ch < -85.0, f"Stage {stg} shortcut survived: {f_st}, {f_ch}")
    print(f"  [Check 5]   Silent Stone={f_st:.2f} & Chatterbox={f_ch:.2f} both strictly starve (< -85) across L1..L4 (incl. Savanna L3)")

    # Check 6: MANDATORY Anti-Leak Recency Oracle on 256 L4 streams
    for arm_test, mute_flag in [("A", False), ("B", False), ("C", False), ("C", True)]:
        b_leak = gen.generate_batch(
            "test", B=256, T=2400, stage=4, arm=arm_test, seed=941400 + ord(arm_test),
            K=16, mute_spk_wires=mute_flag, mute_text_tags=mute_flag,
        )
        orc = run_speaker_blind_recency_oracle(b_leak)
        tag = f"Arm-{arm_test}{'_muted' if mute_flag else ''}"
        repro_mean = orc["repro_total"] / 256.0
        print(f"  [Check 6]   Recency Oracle ({tag:11s}, 256 streams): uncens_acc={orc['contested_acc']:.2%} ({orc['contested_ok']}/{orc['contested_tot']}) | uncens_F-T={orc['net_ft_uncens_mean']:+.1f} | live_F-T={orc['net_ft_live_mean']:+.1f} | repro={orc['repro_total']}/256 ({repro_mean:.3f}/stream)")
        check(orc["contested_acc"] <= 0.520, f"Recency leak detected on {tag}: {orc['contested_acc']:.2%}")
        check(orc["net_ft_uncens_mean"] < 0.0 and orc["net_ft_live_mean"] < 0.0, f"Recency oracle gained net food on {tag}: {orc}")
        check(repro_mean < 0.05, f"Recency oracle reproduced too often on {tag}: {orc['repro_total']}/256")

    # Check 7: Matched-cycle L3 Savanna 1/2/3-hop flow audit
    b_s10 = gen.generate_batch("test", B=16, T=2200, stage=3, arm="C", seed=931400, K=16, flow_ticks_override=10, matched_flow_pad=True)
    b_r1  = gen.generate_batch("test", B=16, T=2200, stage=3, arm="C", seed=931400, K=16, flow_ticks_override=1,  matched_flow_pad=True)
    b_fl  = gen.generate_batch("test", B=16, T=2200, stage=3, arm="C", seed=931400, K=16, flow_ticks_override=10, flow_distractor_flood=True, matched_flow_pad=True)
    c2_s10 = int((b_s10["win_cat"] == WIN_FLOW_2HOP).sum())
    c2_r1  = int((b_r1["win_cat"] == WIN_FLOW_2HOP).sum())
    c2_fl  = int((b_fl["win_cat"] == WIN_FLOW_2HOP).sum())
    c3_s10 = int((b_s10["win_cat"] == WIN_FLOW_3HOP).sum())
    c3_r1  = int((b_r1["win_cat"] == WIN_FLOW_3HOP).sum())
    c3_fl  = int((b_fl["win_cat"] == WIN_FLOW_3HOP).sum())
    check(np.array_equal(b_s10["num_wins"], b_r1["num_wins"]) and np.array_equal(b_s10["num_wins"], b_fl["num_wins"]), "Matched-cycle win counts diverged!")
    check(c2_s10 == c2_r1 == c2_fl and c2_s10 > 0, f"Matched-cycle 2hop counts diverged: {c2_s10}, {c2_r1}, {c2_fl}")
    check(c3_s10 == c3_r1 == c3_fl and c3_s10 > 0, f"Matched-cycle 3hop counts diverged: {c3_s10}, {c3_r1}, {c3_fl}")
    print(f"  [Check 7]   Matched-Cycle L3 Savanna Audit verified: identical 2hop={c2_s10}, 3hop={c3_s10}, total_wins={int(b_s10['num_wins'].sum())}")

    # Check 8: Native int8 + All-or-None Dual-Sided Bitset CPU Throughput at N = 4,096
    prose_u8 = np.ascontiguousarray(gen.get_prose("validation")[:4096], dtype=np.uint8)
    bps_4096_16 = 0.0
    skp_4096 = 0.0
    for nm, nh in [(96, 32), (256, 192), (1024, 960), (4096, 4032)]:
        bps1, skf1, skp1, pre1 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        bps16, skf16, skp16, pre16 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        t_len = 2048 if nm <= 1024 else 512
        lib32.slm14_bench_cpu_throughput(
            probe_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, t_len, 1, 1, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(bps1), ctypes.byref(skf1), ctypes.byref(skp1), ctypes.byref(pre1),
        )
        lib32.slm14_bench_cpu_throughput(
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

    # Check 9: Stage-A Differentiable PyTorch (QAT int8 + All-or-None) <-> Native C++17 Forward Parity
    pt_rep = verify_torch_vs_cpp_parity(libs, gen, hc=hc, hl=hl)
    print(f"  [Check 9]   PyTorch Stage-A <-> C++17 Parity: mean_wL1={pt_rep['mean_wL1']:.1f} | "
          f"vs_cpu32=(dfit={pt_rep['torch_vs_cpu32_max_dfit']:.3e}, dw={pt_rep['torch_vs_cpu32_rel_dw']:.3e}) | "
          f"vs_cpu64=(dfit={pt_rep['torch_vs_cpu64_max_dfit']:.3e}, dw={pt_rep['torch_vs_cpu64_rel_dw']:.3e})")
    check(pt_rep["mean_wL1"] >= 20.0, f"PyTorch parity probe did not exercise plasticity: {pt_rep}")
    check(pt_rep["torch_vs_cpu64_rel_dw"] < 1e-4 and pt_rep["torch_vs_cpu64_max_dfit"] < 1e-3 and pt_rep["torch_vs_cpu32_rel_dw"] < 5e-4,
          f"PyTorch Stage-A <-> C++17 parity exceeded threshold: {pt_rep}")

    # Check 10: Embryonic Speaker-Hair-Cell [56..59] -> Cortex Birth Wiring (int8_nearest quantized)
    W0_chk, S2_0_chk, _ = build_birth_tensors_np(2, 128, 16, 12345)
    coch_std = float(W0_chk[:, :48, 64:].std())
    spk_std = float(W0_chk[:, 56:60, 64:].std())
    spk_s2 = float(S2_0_chk[:, 56:60, 64:].mean())
    non_sens_abs = float(np.abs(W0_chk[:, 48:56, 64:]).max()) + float(np.abs(W0_chk[:, 60:64, 64:]).max())
    check(0.55 <= coch_std <= 0.75 and 0.50 <= spk_std <= 0.80 and abs(spk_s2 - 32.0 * 4.0 / 127.0) < 1e-5 and non_sens_abs == 0.0,
          f"Speaker/Cochlear birth wiring mismatch: coch_std={coch_std}, spk_std={spk_std}, spk_s2={spk_s2}, non_sens={non_sens_abs}")
    print(f"  [Check 10]  Speaker [56..59]->Cortex int8 Birth Wiring: coch_std={coch_std:.3f}, spk_std={spk_std:.3f}, spk_s2={spk_s2:.4f}, non_sens_max={non_sens_abs:.1e}")

    # Check 11: 100,000-Byte Non-Senescent Steady-State Drift Gate (N = 1,024, 20 chapters x 5k B)
    marathon = gen.generate_marathon_stream("validation", T=100000, chapter_len=5000, stage=1, arm="C", seed=141100, K=16)
    lib32.slm14_reset_alloc_counter()
    mrep = eval_marathon_cpu_v14(lib32, probe_dna, hc, hl, 1024, 960, 1, 141199, marathon, chunk_len=10000, keep_alive_clamp=True)
    m_allocs = int(lib32.slm14_get_alloc_counter())
    c0, c_end = mrep["chunks"][0], mrep["chunks"][-1]
    print(f"  [Check 11]  100k-Byte Non-Senescent Gate (N=1,024, {mrep['bytes_per_sec']:.0f} B/s): "
          f"allocs={m_allocs} | actH={c0['mean_active_hid']:.1f}->{c_end['mean_active_hid']:.1f} | "
          f"g_inh={c0['g_inh']:.2f}->{c_end['g_inh']:.2f} | w127={c_end['w127_frac']:.3%} | s2_127={c_end['s2_127_frac']:.3%}")
    check(m_allocs == 0, f"Marathon runtime mallocs: {m_allocs}")
    check(c_end["mean_active_hid"] < 48.0 and c_end["w127_frac"] < 0.03 and c_end["s2_127_frac"] < 0.03,
          f"100k-byte steady-state drift/calcification failure: {c_end}")

    print("[Gate-0 v14] ALL 12/12 STREAMLM V14 (1,992 B) INT8 ALL-OR-NONE, SAVANNA 1/2/3-HOP, 100K-BYTE NON-SENESCENT & PARITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
