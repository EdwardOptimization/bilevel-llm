"""
StreamLM v11 — Gate-0 Anti-Crutch, Dual-Sided Spine Parity, Anti-Leak Recency Oracle &
CPU Throughput Suite (`tests/test_gate0_v11.py`).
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

from data.symbolic_ecology_v11 import (  # noqa: E402
    ACT_BYTES,
    WIN_FLOW_2HOP,
    WIN_MULTI_TRUST,
    SymbolicEcologyGeneratorV11,
    compile_streamlm_v11_libs,
    dna_float_count_v11,
    eval_pop_on_batch_v11,
)
from experiments.evolve_streamlm_v11 import (  # noqa: E402
    duplicate_dna_jitter_v11,
    init_decrutched_dna_v11,
)
from experiments.meta_warmup_v11 import verify_torch_vs_cpp_parity  # noqa: E402


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[Gate-0 FAIL] {msg}")


def run_speaker_blind_recency_oracle(batch: dict) -> dict:
    """Deterministic speaker-blind recency oracle: parses every 1-hop rule (id0, id1, 0..0, act)
    ignoring all speaker wires/text tags, stores last action heard for (id0, id1), and answers
    every query with that most recent action!
    Reports BOTH uncensored full-stream contested accuracy (exact stream balance check)
    AND live Stage-4 metabolic simulation (E_init=100, E_food=26, E_toxin=30, E_cap=300, C_basal=0.052)."""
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
                while E >= 460.0:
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
    """Check 0: Mechanically strip comments and verify ZERO banned C++/shell crutches,
    ZERO exam-category/accuracy peeking in Stage-A Meta-BPTT, and ZERO leaked paths."""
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
        (ROOT / "core" / "streamlm_v11.hpp", _strip_cpp_comments),
        (ROOT / "engine" / "streamlm_v11_gpu.cu", _strip_cpp_comments),
        (ROOT / "experiments" / "evolve_streamlm_v11.py", _strip_py_comments),
    ]
    for path, stripper in crutch_targets:
        code = stripper(path.read_text(encoding="utf-8"))
        for tok in banned_crutch_tokens:
            check(tok not in code, f"Banned Bitter-Lesson crutch token '{tok}' found in {path.relative_to(ROOT)}")

    # Purified v11 bans across core, GPU engine, Stage-B evolution, AND Stage-A Meta-BPTT
    banned_purified_tokens = [
        "elig_slow",
        "elig_post_slow",
        "ca_slow",
        "g_nmda",
        "mg_unblock",
        "c_b2",
        "cb2",
    ]
    purified_targets = [
        (ROOT / "core" / "streamlm_v11.hpp", _strip_cpp_comments),
        (ROOT / "engine" / "streamlm_v11_gpu.cu", _strip_cpp_comments),
        (ROOT / "experiments" / "evolve_streamlm_v11.py", _strip_py_comments),
        (ROOT / "experiments" / "meta_warmup_v11.py", _strip_py_comments),
    ]
    for path, stripper in purified_targets:
        code = stripper(path.read_text(encoding="utf-8"))
        for tok in banned_purified_tokens:
            check(tok not in code, f"Banned purified token '{tok}' found in {path.relative_to(ROOT)}")

    # AST-level Stage-A anti-peeking check inside metabolic_meta_bptt_loss & eval_cpp_multistage_val
    mw_path = ROOT / "experiments" / "meta_warmup_v11.py"
    mw_src = mw_path.read_text(encoding="utf-8")
    mw_lines = mw_src.splitlines()
    tree = ast.parse(mw_src)
    banned_meta_tokens = ["WIN_FLOW_2HOP", "WIN_MULTI_TRUST", "flow_2hop_acc", "trust_acc", "wage_loc"]
    checked_fns = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("metabolic_meta_bptt_loss", "eval_cpp_multistage_val"):
            checked_fns.add(node.name)
            fn_code = _strip_py_comments("\n".join(mw_lines[node.lineno - 1 : node.end_lineno]))
            for tok in banned_meta_tokens:
                check(tok not in fn_code, f"Banned Stage-A peeking token '{tok}' found in {node.name}()")
    check(checked_fns == {"metabolic_meta_bptt_loss", "eval_cpp_multistage_val"},
          f"Missing Stage-A functions for AST check: {checked_fns}")

    # Scan ALL source files under streamlm_v11/ for leaked personal paths or credentials
    forbidden_hygiene = ["/" + "home/", "/" + "root/", "/" + "mnt/" + "deepflow", "SSH_" + "PASSWORD"]
    for ext in ("*.hpp", "*.cpp", "*.cu", "*.py", "*.sh"):
        for path in sorted(ROOT.rglob(ext)):
            if path.resolve() == Path(__file__).resolve():
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            for pat in forbidden_hygiene:
                check(pat not in txt, f"Leaked hygiene token '{pat}' found in {path.relative_to(ROOT)}")
    print("  [Check 0]   Static Bitter-Lesson Anti-Crutch, Anti-Peeking & Hygiene Scan: 0 banned tokens, 0 leaked paths")


def make_sparse_probe_dna(hc: int, hl: int, rng: np.random.Generator) -> np.ndarray:
    """Pure de-crutched v11 DNA (100% symmetric zero-mean Gaussian weights)."""
    return init_decrutched_dna_v11(hc, hl, rng, weight_std=0.22)


def main() -> None:
    check_0_static_bitter_lesson_and_hygiene()
    print("[Gate-0 v11] Compiling StreamLM v11 native C++17 FP64 & FP32 CPU engines...")
    libs = compile_streamlm_v11_libs(ROOT, build_gpu=False)
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]

    gen = SymbolicEcologyGeneratorV11()
    hc, hl = 16, 16
    n_f = dna_float_count_v11(hc, hl)
    rng = np.random.default_rng(20261227)

    # Check 1-2: Zero runtime malloc, exact energy balance, and exact 0.00e+00 sparse == dense dual-sided parity
    # Use actively firing/learning probes so thousands of real L_phi updates are stress-tested!
    pop_dna = np.stack([make_sparse_probe_dna(hc, hl, rng) for _ in range(4)], axis=0)
    batch_l4 = gen.generate_batch("validation", B=4, T=1200, stage=4, arm="C", seed=711, K=16, backward_mix=True)

    lib64.slm11_reset_alloc_counter()
    res_sparse = eval_pop_on_batch_v11(lib64, pop_dna, hc, hl, 192, 96, 4, 9911, batch_l4, dense_ref=False, num_threads=4)
    allocs = int(lib64.slm11_get_alloc_counter())
    res_dense = eval_pop_on_batch_v11(lib64, pop_dna, hc, hl, 192, 96, 4, 9911, batch_l4, dense_ref=True, num_threads=4)

    max_e_err = float(res_sparse["max_energy_balance_err"].max())
    max_fit_diff = float(np.max(np.abs(res_sparse["fitness"] - res_dense["fitness"])))
    max_w_diff = float(np.max(np.abs(res_sparse["weight_l1_delta"] - res_dense["weight_l1_delta"])))
    mean_wl1 = float(res_sparse["weight_l1_delta"].mean())
    print(f"  [Check 1-2] allocs={allocs} | max|E_err|={max_e_err:.3e} | sparse_vs_dense=({max_fit_diff:.3e}, {max_w_diff:.3e}) | mean_wL1={mean_wl1:.1f} | skipF={res_sparse['tile_skip_fwd_ratio'].mean():.1%} | skipP={res_sparse['tile_skip_plast_ratio'].mean():.2%}")
    check(allocs == 0, f"Runtime heap allocations detected: {allocs}")
    check(max_e_err < 1e-10, f"Energy conservation drift: {max_e_err}")
    check(mean_wl1 > 5.0, f"Parity probe did not exercise plasticity: mean_wL1={mean_wl1}")
    check(max_fit_diff == 0.0 and max_w_diff == 0.0, f"Dual-sided sparse plasticity not lossless: {max_fit_diff}, {max_w_diff}")

    # Check 3: Exact 0.00e+00 neutral 2x DNA duplication
    dup_dna = np.stack([duplicate_dna_jitter_v11(pop_dna[i], hc, hl, 0.0, rng) for i in range(4)], axis=0)
    res_dup = eval_pop_on_batch_v11(lib64, dup_dna, hc * 2, hl * 2, 192, 96, 4, 9911, batch_l4, dense_ref=False, num_threads=4)
    dup_diff = float(np.max(np.abs(res_sparse["fitness"] - res_dup["fitness"])))
    print(f"  [Check 3]   neutral_2x_duplication max|dfit|={dup_diff:.3e} ({n_f*4} B -> {dna_float_count_v11(hc*2, hl*2)*4} B)")
    check(dup_diff == 0.0, f"Neutral duplication drift: {dup_diff}")

    # Check 4: Extreme-Value Sparse-muP Invariance across N_max = 80 .. 4,096 (O(1) active hidden winners!)
    # Draw from pure symmetric Gaussian init until sensory cochlea fires sparsely at N=80 (zero hand-wired gates).
    rng_mup = np.random.default_rng(7)
    probe_dna = make_sparse_probe_dna(hc, hl, rng_mup)
    for _ in range(256):
        cand = make_sparse_probe_dna(hc, hl, rng_mup)
        t_rms, t_atp, t_act = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
        lib64.slm11_probe_mup_invariance(
            cand.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            80, 16, ctypes.c_uint64(424242),
            ctypes.byref(t_rms), ctypes.byref(t_atp), ctypes.byref(t_act),
        )
        if 0.15 <= t_rms.value <= 0.90 and 0.50 <= t_act.value <= 2.0:
            probe_dna = cand
            break
    rms_vals, atp_vals, act_vals = [], [], []
    for nm, nh in [(80, 16), (256, 192), (1024, 960), (4096, 4032)]:
        c_rms, c_atp, c_act = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
        rc = lib64.slm11_probe_mup_invariance(
            probe_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, ctypes.c_uint64(424242),
            ctypes.byref(c_rms), ctypes.byref(c_atp), ctypes.byref(c_act),
        )
        check(rc == 0, f"probe_mup failed rc={rc}")
        rms_vals.append(c_rms.value)
        atp_vals.append(c_atp.value)
        act_vals.append(c_act.value)
    rms_ratio = max(rms_vals) / max(1e-12, min(rms_vals))
    print(f"  [Check 4]   muP RMS (80->4096): {[round(v, 4) for v in rms_vals]} (ratio={rms_ratio:.2f}x) | active_hid={[round(a, 1) for a in act_vals]} | ATP={[round(a, 4) for a in atp_vals]}")
    check(min(rms_vals) > 0.05 and 0.50 <= rms_ratio <= 2.00, f"muP RMS drift: {rms_vals}")
    check(max(act_vals) < 100.0, f"Active hidden count exploded (not sparse O(1)): {act_vals}")
    check(max(atp_vals) < 0.08, f"ATP drift: {atp_vals}")

    # Check 5: Anti-shortcut baselines strictly starve (< -85) across L1..L4
    zero_dna = np.zeros((1, n_f), dtype=np.float32)
    chat_dna = np.zeros((1, n_f), dtype=np.float32)
    chat_dna[0, 7] = 1.0                 # c_w1[0, 7] = 1.0 (constant input x[7]=1.0)
    chat_dna[0, hc * 8 + hc] = 6.0       # c_w2[1, 0] = +6.0 (strong constant positive drive)
    chat_dna[0, hc * 8 + 2 * hc] = -6.0  # c_w2[2, 0] = -6.0 (near-zero threshold)
    for stg in (1, 2, 3, 4):
        b_st = gen.generate_batch("validation", B=8, T=2400, stage=stg, arm="C", seed=800 + stg, K=16)
        f_st = float(eval_pop_on_batch_v11(lib64, zero_dna, hc, hl, 192, 96, stg, 5500 + stg, b_st, ramp=1.0)["fitness"].mean())
        f_ch = float(eval_pop_on_batch_v11(lib64, chat_dna, hc, hl, 192, 96, stg, 5500 + stg, b_st, ramp=1.0)["fitness"].mean())
        check(f_st < -85.0 and f_ch < -85.0, f"Stage {stg} shortcut survived: {f_st}, {f_ch}")
    print(f"  [Check 5]   Silent Stone={f_st:.2f} & Chatterbox={f_ch:.2f} both strictly starve (< -85)")

    # Check 6: MANDATORY Anti-Leak Recency Oracle on 256 L4 streams (standard & L4_5_muted_all)
    for arm_test, mute_flag in [("A", False), ("B", False), ("C", False), ("C", True)]:
        b_leak = gen.generate_batch(
            "test", B=256, T=2400, stage=4, arm=arm_test, seed=941100 + ord(arm_test),
            K=16, mute_spk_wires=mute_flag, mute_text_tags=mute_flag,
        )
        orc = run_speaker_blind_recency_oracle(b_leak)
        tag = f"Arm-{arm_test}{'_muted' if mute_flag else ''}"
        repro_mean = orc["repro_total"] / 256.0
        print(f"  [Check 6]   Recency Oracle ({tag:11s}, 256 streams): uncens_acc={orc['contested_acc']:.2%} ({orc['contested_ok']}/{orc['contested_tot']}) | uncens_F-T={orc['net_ft_uncens_mean']:+.1f} | live_F-T={orc['net_ft_live_mean']:+.1f} | repro={orc['repro_total']}/256 ({repro_mean:.3f}/stream)")
        check(orc["contested_acc"] <= 0.520, f"Recency leak detected on {tag}: {orc['contested_acc']:.2%}")
        check(orc["net_ft_uncens_mean"] < 0.0 and orc["net_ft_live_mean"] < 0.0, f"Recency oracle gained net food on {tag}: {orc}")
        check(repro_mean < 0.05, f"Recency oracle reproduced too often on {tag}: {orc['repro_total']}/256")

    # Check 7: Matched-cycle L3 flow audit guarantees 100% identical query counts across silent/rushed/flood
    b_s10 = gen.generate_batch("test", B=16, T=2200, stage=3, arm="C", seed=931100, K=16, flow_ticks_override=10, matched_flow_pad=True)
    b_r1  = gen.generate_batch("test", B=16, T=2200, stage=3, arm="C", seed=931100, K=16, flow_ticks_override=1,  matched_flow_pad=True)
    b_fl  = gen.generate_batch("test", B=16, T=2200, stage=3, arm="C", seed=931100, K=16, flow_ticks_override=10, flow_distractor_flood=True, matched_flow_pad=True)
    c_s10 = int((b_s10["win_cat"] == WIN_FLOW_2HOP).sum())
    c_r1  = int((b_r1["win_cat"] == WIN_FLOW_2HOP).sum())
    c_fl  = int((b_fl["win_cat"] == WIN_FLOW_2HOP).sum())
    check(np.array_equal(b_s10["num_wins"], b_r1["num_wins"]) and np.array_equal(b_s10["num_wins"], b_fl["num_wins"]), "Matched-cycle win counts diverged!")
    check(c_s10 == c_r1 == c_fl and c_s10 > 0, f"Matched-cycle 2hop counts diverged: {c_s10}, {c_r1}, {c_fl}")
    print(f"  [Check 7]   Matched-Cycle L3 Audit verified: identical flow_2hop_wins={c_s10} & total_wins={int(b_s10['num_wins'].sum())} across silent_10t / rushed_1t / chatter_flood_10t")

    # Check 8: Dual-Sided Event-Driven Spine Plasticity CPU Throughput (target >= 5x over v10's 54.2 B/s at N=4096!)
    prose_u8 = np.ascontiguousarray(gen.get_prose("validation")[:4096], dtype=np.uint8)
    bps_4096_16 = 0.0
    skp_4096 = 0.0
    for nm, nh in [(96, 32), (256, 192), (1024, 960), (4096, 4032)]:
        bps1, skf1, skp1, pre1 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        bps16, skf16, skp16, pre16 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        t_len = 2048 if nm <= 1024 else 512
        lib32.slm11_bench_cpu_throughput(
            probe_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, t_len, 1, 1, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(bps1), ctypes.byref(skf1), ctypes.byref(skp1), ctypes.byref(pre1),
        )
        lib32.slm11_bench_cpu_throughput(
            probe_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, t_len, 16, 16, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(bps16), ctypes.byref(skf16), ctypes.byref(skp16), ctypes.byref(pre16),
        )
        if nm == 4096:
            bps_4096_16 = bps16.value
            skp_4096 = skp1.value
        print(f"  [Check 8]   CPU Always-Learning N={nm:4d}: 1-core={bps1.value:8.1f} B/s | 16-core={bps16.value:9.1f} B/s | skipF={skf1.value:.1%} | skipP={skp1.value:.3%} | active_spk={pre1.value:.1f}")
    speedup_vs_v10 = bps_4096_16 / 54.2
    print(f"  [Check 8]   N=4,096 16-core speedup vs v10 (54.2 B/s): {speedup_vs_v10:.1f}x ({bps_4096_16:.1f} B/s, skipP={skp_4096:.3%})")
    check(bps_4096_16 >= 271.0, f"N=4096 CPU throughput below 5x v10 target (271 B/s): {bps_4096_16:.1f} B/s")

    # Check 9: Stage-A Differentiable PyTorch <-> Native C++17 Forward Parity (< 1e-5 relative dw, < 1e-4 dfit)
    pt_rep = verify_torch_vs_cpp_parity(libs, gen, hc=hc, hl=hl)
    print(f"  [Check 9]   PyTorch Stage-A <-> C++17 Parity: mean_wL1={pt_rep['mean_wL1']:.1f} | "
          f"vs_cpu32=(dfit={pt_rep['torch_vs_cpu32_max_dfit']:.3e}, dw={pt_rep['torch_vs_cpu32_rel_dw']:.3e}) | "
          f"vs_cpu64=(dfit={pt_rep['torch_vs_cpu64_max_dfit']:.3e}, dw={pt_rep['torch_vs_cpu64_rel_dw']:.3e})")
    check(pt_rep["mean_wL1"] >= 20.0, f"PyTorch parity probe did not exercise plasticity: {pt_rep}")
    check(pt_rep["torch_vs_cpu64_rel_dw"] < 1e-5 and pt_rep["torch_vs_cpu64_max_dfit"] < 1e-4 and pt_rep["torch_vs_cpu32_rel_dw"] < 5e-4,
          f"PyTorch Stage-A <-> C++17 parity exceeded threshold: {pt_rep}")

    print("[Gate-0 v11] ALL 10/10 STREAMLM V11 ANTI-CRUTCH, ANTI-LEAK, PARITY, SPARSE-MUP & SPEEDUP CHECKS PASSED!")


if __name__ == "__main__":
    main()
