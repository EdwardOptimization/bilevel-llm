"""
StreamLM v14 — Complete Native C++17 FP64 Blind Mechanistic, Matched-Cycle 1/2/3-Hop Savanna Flow,
Zero-Leak Speaker Trust, 1,020x All-or-None int8 Scaling (N = 80 -> 16,384) & 100k-Byte Non-Senescent
Steady-State Marathon Audit (`experiments/audit_streamlm_v14.py`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.symbolic_ecology_v14 import (  # noqa: E402
    SymbolicEcologyGeneratorV14,
    compile_streamlm_v14_libs,
    eval_marathon_cpu_v14,
    eval_pop_on_batch_v14,
)
from experiments.evolve_streamlm_v14 import summarize_res_v14  # noqa: E402


def mean_sd(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()) if arr.size else 0.0,
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "per_seed": [float(x) for x in vals],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res-dir", type=str, default="results/streamlm_v14")
    ap.add_argument("--seeds", type=str, default="101,202,303")
    ap.add_argument("--arms", type=str, default="C")
    ap.add_argument("--n-streams", type=int, default=64)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    res_dir = ROOT / args.res_dir
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    libs = compile_streamlm_v14_libs(ROOT, build_gpu=False)
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]
    gen = SymbolicEcologyGeneratorV14()

    lib64.slm14_reset_alloc_counter()
    summary: Dict[str, Any] = {
        "version": "v14",
        "arms": {},
        "flow_ablation_L3_matched": {},
        "speaker_attribution_L4": {},
        "zero_retrain_scaling_armC": {},
        "zero_retrain_scaling_L3_armC": {},
        "marathon_100k_non_senescent": {},
        "cpu_throughput_benchmark": {},
        "max_energy_balance_err": 0.0,
        "runtime_heap_allocs": 0,
    }
    max_e_err = 0.0

    # 1. Consolidate L1..L4 Lineage Summaries
    for arm in arms:
        arm_data: Dict[str, Any] = {"per_seed": {}, "stages_agg": {}}
        for stg in (1, 2, 3, 4):
            fits, nps, dlps, reps, accs, acc3s, lat2s, lat3s, acths, w127s = [], [], [], [], [], [], [], [], [], []
            for sd in seeds:
                lj = json.loads((res_dir / f"lineage_v14_dend_arm{arm}_seed{sd}.json").read_text())
                arm_data["per_seed"][str(sd)] = lj
                st = lj["stages"][f"L{stg}"]
                fits.append(st["fitness_mean"])
                nps.append(st["no_plast_fitness"])
                dlps.append(st["delta_L_phi"])
                reps.append(st["repro_mean"])
                key_acc = {1: "known_1hop_acc", 2: "post_mut_acc", 3: "flow_2hop_acc", 4: "trust_acc"}[stg]
                accs.append(st[key_acc])
                acc3s.append(st.get("flow_3hop_acc", 0.0))
                lat2s.append(st.get("mean_2hop_latency", 0.0))
                lat3s.append(st.get("mean_3hop_latency", 0.0))
                acths.append(st.get("mean_active_hid", 0.0))
                w127s.append(st.get("w127_frac", 0.0))
                max_e_err = max(max_e_err, float(st.get("max_energy_err", 0.0)))
            arm_data["stages_agg"][f"L{stg}"] = {
                "fitness": mean_sd(fits),
                "no_plast": mean_sd(nps),
                "delta_L_phi": mean_sd(dlps),
                "repro": mean_sd(reps),
                "primary_acc": mean_sd(accs),
                "flow_3hop_acc": mean_sd(acc3s),
                "mean_2hop_latency": mean_sd(lat2s),
                "mean_3hop_latency": mean_sd(lat3s),
                "mean_active_hid": mean_sd(acths),
                "w127_frac": mean_sd(w127s),
            }
        summary["arms"][arm] = arm_data

    # 2. Exam 2: Matched-Cycle Savanna 1/2/3-Hop Silent Flow Ablation (Arm C)
    flow_arm = "C" if "C" in arms else arms[0]
    flow_modes = [
        ("silent_flow_10t",  10, False, True),
        ("rushed_1t",         1, False, True),
        ("rushed_2t",         2, False, True),
        ("chatter_flood_10t", 10, True, True),
        ("no_plast_10t",     10, False, False),
    ]
    for m_name, f_ticks, flood, plast in flow_modes:
        f_fits, f_1hop, f_2hop, f_3hop, f_lat2, f_lat3, f_tot2, f_tot3 = [], [], [], [], [], [], [], []
        for sd in seeds:
            lj = json.loads((res_dir / f"lineage_v14_dend_arm{flow_arm}_seed{sd}.json").read_text())
            meta = lj["champions"]["L3"]
            dna = np.frombuffer((res_dir / meta["file"]).read_bytes(), dtype=np.float32).copy()
            hc, hl = int(meta["hc"]), int(meta["hl"])
            b_test = gen.generate_batch(
                "test", B=args.n_streams, T=2200, stage=3, arm=flow_arm,
                seed=931400 + sd, K=16, flow_ticks_override=f_ticks,
                flow_distractor_flood=flood, matched_flow_pad=True,
            )
            r = eval_pop_on_batch_v14(lib64, dna, hc, hl, 192, 96, 3, 831400 + sd, b_test,
                                      plasticity_on=plast, num_threads=args.threads)
            sr = summarize_res_v14(r[0])
            max_e_err = max(max_e_err, sr["max_energy_err"])
            f_fits.append(sr["fitness_mean"])
            f_1hop.append(sr["known_1hop_acc"])
            f_2hop.append(sr["flow_2hop_acc"])
            f_3hop.append(sr["flow_3hop_acc"])
            f_lat2.append(sr["mean_2hop_latency"])
            f_lat3.append(sr["mean_3hop_latency"])
            f_tot2.append(float(sr["flow_2hop_tot"]))
            f_tot3.append(float(sr["flow_3hop_tot"]))
        summary["flow_ablation_L3_matched"][m_name] = {
            "fitness": mean_sd(f_fits),
            "known_1hop_acc": mean_sd(f_1hop),
            "flow_2hop_acc": mean_sd(f_2hop),
            "flow_3hop_acc": mean_sd(f_3hop),
            "mean_2hop_latency": mean_sd(f_lat2),
            "mean_3hop_latency": mean_sd(f_lat3),
            "flow_2hop_tot": mean_sd(f_tot2),
            "flow_3hop_tot": mean_sd(f_tot3),
        }

    # 3. Exam 3: Strictly Orthogonal Speaker-Attribution & Cross-Modal Spoof Matrix on Stage L4 Champions
    l4_exams = [
        ("L4_1_contested_trust",       "standard",        False, False),
        ("L4_2_unseen_charlie",        "new_speaker",     False, False),
        ("L4_3_cross_modal_text_spoof","spoof_attack",    False, False),
        ("L4_4_wire_spoof_attack",     "spoof_role_wire", False, False),
        ("L4_5_muted_all",             "standard",        True,  True),
    ]
    for arm in arms:
        summary["speaker_attribution_L4"][arm] = {}
        for ex_name, ex_mode, mute_w, mute_t in l4_exams:
            e_fits, e_acc, e_trap = [], [], []
            for sd in seeds:
                lj = json.loads((res_dir / f"lineage_v14_dend_arm{arm}_seed{sd}.json").read_text())
                meta = lj["champions"]["L4"]
                dna = np.frombuffer((res_dir / meta["file"]).read_bytes(), dtype=np.float32).copy()
                hc, hl = int(meta["hc"]), int(meta["hl"])
                b_ex = gen.generate_batch(
                    "test", B=args.n_streams, T=2400, stage=4, arm=arm,
                    seed=941400 + sd, K=16, exam_mode=ex_mode,
                    mute_spk_wires=mute_w, mute_text_tags=mute_t,
                )
                r = eval_pop_on_batch_v14(lib64, dna, hc, hl, 192, 96, 4, 841400 + sd, b_ex,
                                          plasticity_on=True, num_threads=args.threads)
                sr = summarize_res_v14(r[0])
                max_e_err = max(max_e_err, sr["max_energy_err"])
                e_fits.append(sr["fitness_mean"])
                if ex_mode == "new_speaker":
                    tot = int(r[0]["new_spk_tot"].sum())
                    ok = int(r[0]["new_spk_ok"].sum())
                    e_acc.append(float(ok) / max(1, tot))
                    e_trap.append(0.0)
                elif ex_mode in ("spoof_attack", "spoof_role_wire"):
                    tot = int(r[0]["spoof_tot"].sum())
                    ok = int(r[0]["spoof_ok"].sum())
                    tr = int(r[0]["spoof_trapped"].sum())
                    e_acc.append(float(ok) / max(1, tot))
                    e_trap.append(float(tr) / max(1, tot))
                else:
                    e_acc.append(sr["trust_acc"])
                    e_trap.append(sr["trust_liar_trap_rate"])
            summary["speaker_attribution_L4"][arm][ex_name] = {
                "fitness": mean_sd(e_fits),
                "target_acc": mean_sd(e_acc),
                "liar_trap_rate": mean_sd(e_trap),
            }

    # 4. Exam 4: Zero-Retrain Cortical Scaling Law (N_max = 80 -> 4,096 -> 16,384, 1,020x hidden!)
    scale_arm = "C" if "C" in arms else arms[0]
    scale_points = [
        (80,    16,    16, args.threads),
        (128,   64,    16, args.threads),
        (192,   128,   16, args.threads),
        (256,   192,   16, args.threads),
        (512,   448,   16, args.threads),
        (1024,  960,   16, args.threads),
        (2048,  1984,  12, min(args.threads, 12)),
        (4096,  4032,  8,  min(args.threads, 8)),
        (16384, 16320, 4,  min(args.threads, 4)),
    ]
    prose_u8 = np.ascontiguousarray(gen.get_prose("test")[:4096], dtype=np.uint8)
    for nm, nh, b_cnt, n_thr in scale_points:
        s_fits, s_acc, s_skip_f, s_skip_p, s_acth, s_ginh, s_w127 = [], [], [], [], [], [], []
        s3_fits, s3_2hop, s3_3hop, s3_lat2, s3_1hop, s3_acth = [], [], [], [], [], []
        last_dna, last_hc, last_hl = None, 16, 16
        for sd in seeds:
            lj = json.loads((res_dir / f"lineage_v14_dend_arm{scale_arm}_seed{sd}.json").read_text())
            meta = lj["champions"]["L1"]
            dna = np.frombuffer((res_dir / meta["file"]).read_bytes(), dtype=np.float32).copy()
            hc, hl = int(meta["hc"]), int(meta["hl"])
            last_dna, last_hc, last_hl = dna, hc, hl
            b_sc = gen.generate_batch("test", B=b_cnt, T=3200, stage=1, arm=scale_arm, seed=961400 + sd, K=48)
            r = eval_pop_on_batch_v14(lib64, dna, hc, hl, nm, nh, 1, 861400 + sd, b_sc,
                                      plasticity_on=True, mitosis_on=True, num_threads=n_thr)
            sr = summarize_res_v14(r[0])
            max_e_err = max(max_e_err, sr["max_energy_err"])
            s_fits.append(sr["fitness_mean"])
            s_acc.append(sr["known_1hop_acc"])
            s_skip_f.append(sr["tile_skip_fwd_ratio"])
            s_skip_p.append(sr["tile_skip_plast_ratio"])
            s_acth.append(sr["mean_active_hid"])
            s_ginh.append(sr["g_inh_final"])
            s_w127.append(sr["w127_frac"])

            meta3 = lj["champions"]["L3"]
            dna3 = np.frombuffer((res_dir / meta3["file"]).read_bytes(), dtype=np.float32).copy()
            hc3, hl3 = int(meta3["hc"]), int(meta3["hl"])
            b_sc3 = gen.generate_batch(
                "test", B=max(4, b_cnt // 2), T=2200, stage=3, arm=scale_arm, seed=963400 + sd, K=16,
                flow_ticks_override=10, matched_flow_pad=True,
            )
            r3 = eval_pop_on_batch_v14(lib64, dna3, hc3, hl3, nm, nh, 3, 863400 + sd, b_sc3,
                                       plasticity_on=True, mitosis_on=True, num_threads=n_thr)
            sr3 = summarize_res_v14(r3[0])
            max_e_err = max(max_e_err, sr3["max_energy_err"])
            s3_fits.append(sr3["fitness_mean"])
            s3_2hop.append(sr3["flow_2hop_acc"])
            s3_3hop.append(sr3["flow_3hop_acc"])
            s3_lat2.append(sr3["mean_2hop_latency"])
            s3_1hop.append(sr3["known_1hop_acc"])
            s3_acth.append(sr3["mean_active_hid"])

        summary["zero_retrain_scaling_armC"][f"N{nm}_H{nh}"] = {
            "n_max": nm,
            "n_hid": nh,
            "synapses_total": nm * nm,
            "fitness": mean_sd(s_fits),
            "known_acc_K48": mean_sd(s_acc),
            "mean_active_hid": mean_sd(s_acth),
            "g_inh_final": mean_sd(s_ginh),
            "w127_frac": mean_sd(s_w127),
            "tile_skip_fwd_ratio": mean_sd(s_skip_f),
            "tile_skip_plast_ratio": mean_sd(s_skip_p),
        }
        summary["zero_retrain_scaling_L3_armC"][f"N{nm}_H{nh}"] = {
            "n_max": nm,
            "n_hid": nh,
            "synapses_total": nm * nm,
            "fitness": mean_sd(s3_fits),
            "flow_2hop_acc": mean_sd(s3_2hop),
            "flow_3hop_acc": mean_sd(s3_3hop),
            "mean_2hop_latency": mean_sd(s3_lat2),
            "known_1hop_acc": mean_sd(s3_1hop),
            "mean_active_hid": mean_sd(s3_acth),
        }
        print(f"  [Scale N={nm:5d}] L1(K=48) Fit={np.mean(s_fits):+7.1f} (1hop={np.mean(s_acc):.1%}) | "
              f"actH={np.mean(s_acth):5.1f} (gInh={np.mean(s_ginh):.2f}) | w127={np.mean(s_w127):.3%} | "
              f"L3 Fit={np.mean(s3_fits):+6.1f} (2h={np.mean(s3_2hop):.1%}, 3h={np.mean(s3_3hop):.1%})", flush=True)

        if last_dna is not None and nm <= 4096:
            bps1, skf1, skp1, pre1 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            bps16, skf16, skp16, pre16 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            t_bench = 2048 if nm <= 1024 else 512
            lib32.slm14_bench_cpu_throughput(
                last_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), last_hc, last_hl,
                nm, nh, t_bench, 1, 1, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(bps1), ctypes.byref(skf1), ctypes.byref(skp1), ctypes.byref(pre1),
            )
            lib32.slm14_bench_cpu_throughput(
                last_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), last_hc, last_hl,
                nm, nh, t_bench, 16, args.threads, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(bps16), ctypes.byref(skf16), ctypes.byref(skp16), ctypes.byref(pre16),
            )
            summary["cpu_throughput_benchmark"][f"N{nm}"] = {
                "n_max": nm,
                "synapses": nm * nm,
                "single_core_bytes_per_sec": round(bps1.value, 1),
                "multicore_bytes_per_sec": round(bps16.value, 1),
                "tile_skip_fwd_ratio": round(skf1.value, 4),
                "tile_skip_plast_ratio": round(skp1.value, 5),
                "mean_active_presyn_spk": round(pre1.value, 2),
            }

    # 5. Exam 5: 100,000-Byte Continuous Multi-Chapter Non-Senescent Steady-State Marathon (N=1,024)
    print("  [Exam 5] Running 100,000-Byte Non-Senescent Steady-State Marathon (N=1,024, 20 chapters x 5k B)...", flush=True)
    marathon_stream = gen.generate_marathon_stream("test", T=100000, chapter_len=5000, stage=1, arm=scale_arm, seed=981400, K=16)
    for sd in seeds:
        lj = json.loads((res_dir / f"lineage_v14_dend_arm{scale_arm}_seed{sd}.json").read_text())
        meta = lj["champions"]["L1"]
        dna = np.frombuffer((res_dir / meta["file"]).read_bytes(), dtype=np.float32).copy()
        hc, hl = int(meta["hc"]), int(meta["hl"])
        mrep = eval_marathon_cpu_v14(
            lib32, dna, hc, hl, 1024, 960, 1, 881400 + sd, marathon_stream, chunk_len=10000, keep_alive_clamp=True
        )
        c0 = mrep["chunks"][0]
        c_end = mrep["chunks"][-1]
        summary["marathon_100k_non_senescent"][f"seed{sd}"] = {
            "n_max": 1024,
            "bytes": 100000,
            "bytes_per_sec": round(mrep["bytes_per_sec"], 1),
            "chunk0_acc": c0["cur_acc"],
            "chunk_end_acc": c_end["cur_acc"],
            "chunk0_actH": c0["mean_active_hid"],
            "chunk_end_actH": c_end["mean_active_hid"],
            "final_w127_frac": c_end["w127_frac"],
            "final_s2_127_frac": c_end["s2_127_frac"],
            "repro_cum": c_end["repro_cum"],
            "chunks": mrep["chunks"],
        }
        print(f"    [100k Marathon seed={sd} N=1,024] {mrep['bytes_per_sec']:.0f} B/s | "
              f"CurAcc: {c0['cur_acc']:.1%} -> {c_end['cur_acc']:.1%} | "
              f"actH: {c0['mean_active_hid']:.1f} -> {c_end['mean_active_hid']:.1f} | "
              f"w127={c_end['w127_frac']:.3%}, s2_127={c_end['s2_127_frac']:.3%} | repro={c_end['repro_cum']}", flush=True)

    summary["max_energy_balance_err"] = max_e_err
    summary["runtime_heap_allocs"] = int(lib64.slm14_get_alloc_counter())

    out_json = res_dir / "summary_streamlm_v14.json"
    out_json.write_text(json.dumps(summary, indent=2))
    _plot_summary_figure_v14(summary, arms, res_dir / "fig_streamlm_v14_overview.png")
    print(f"[Audit v14 Complete] allocs={summary['runtime_heap_allocs']} | max|E_err|={max_e_err:.3e} | saved {out_json.name}")


def _plot_summary_figure_v14(summary: Dict[str, Any], arms: List[str], fig_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8), dpi=160)
    colors = {"A": "#3b82f6", "B": "#f59e0b", "C": "#10b981"}
    labels = {
        "A": "Arm A: Role Wires Only (<|role|>)",
        "B": "Arm B: Pure Text Prefix ('A:'/'B:')",
        "C": "Arm C: Pure Binaural Voice/Azimuth",
    }

    # Panel A: 4-Stage Phylogeny
    ax = axes[0, 0]
    xs = np.arange(1, 5)
    for arm in arms:
        means = [summary["arms"][arm]["stages_agg"][f"L{s}"]["fitness"]["mean"] for s in range(1, 5)]
        sds = [summary["arms"][arm]["stages_agg"][f"L{s}"]["fitness"]["sd"] for s in range(1, 5)]
        ax.errorbar(xs, means, yerr=sds, marker="o", lw=2.2, capsize=4, color=colors.get(arm, "#333"), label=labels.get(arm, arm))
    ref_a = "C" if "C" in arms else arms[0]
    np_m = [summary["arms"][ref_a]["stages_agg"][f"L{s}"]["no_plast"]["mean"] for s in range(1, 5)]
    ax.plot(xs, np_m, "--", color="#ef4444", marker="x", lw=1.8, label="[NO_PLAST] Frozen Control")
    ax.set_xticks(xs)
    ax.set_xticklabels(["L1\nVar-Span", "L2\nMutation", "L3\nSavanna 1/2/3h", "L4\nZero-Leak Trust"])
    ax.set_ylabel("Blind Unseen wiki_test Fitness (FP64)")
    ax.set_title("A. StreamLM v14 (1,992 B): Inverse-Mills' int8 Pure-2-Cell Phylogeny")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")

    # Panel B: Matched-Cycle Savanna 1/2/3-Hop Silent Flow Ablation
    ax = axes[0, 1]
    fl = summary["flow_ablation_L3_matched"]
    f_keys = ["silent_flow_10t", "rushed_1t", "rushed_2t", "chatter_flood_10t", "no_plast_10t"]
    f_names = ["10t Silent\nFlow", "Rushed\n1-Tick", "Rushed\n2-Tick", "Prose Flood\n10-Tick", "[NO_PLAST]\nFrozen"]
    x_f = np.arange(len(f_keys))
    v2 = [100.0 * fl[k]["flow_2hop_acc"]["mean"] for k in f_keys]
    e2 = [100.0 * fl[k]["flow_2hop_acc"]["sd"] for k in f_keys]
    v3 = [100.0 * fl[k]["flow_3hop_acc"]["mean"] for k in f_keys]
    e3 = [100.0 * fl[k]["flow_3hop_acc"]["sd"] for k in f_keys]
    w = 0.36
    b2 = ax.bar(x_f - w / 2, v2, width=w, yerr=e2, capsize=3, color="#10b981", label="2-Hop Prey (42 cal)")
    b3 = ax.bar(x_f + w / 2, v3, width=w, yerr=e3, capsize=3, color="#6366f1", label="3-Hop Big-Game (64 cal)")
    for idx_b, (r2, r3) in enumerate(zip(b2, b3)):
        l2_t = fl[f_keys[idx_b]]["mean_2hop_latency"]["mean"]
        l3_t = fl[f_keys[idx_b]]["mean_3hop_latency"]["mean"]
        ax.text(r2.get_x() + r2.get_width() / 2.0, v2[idx_b] + e2[idx_b] + 1.5, f"{v2[idx_b]:.1f}%\n({l2_t:.1f}t)", ha="center", va="bottom", fontsize=6.8)
        ax.text(r3.get_x() + r3.get_width() / 2.0, v3[idx_b] + e3[idx_b] + 1.5, f"{v3[idx_b]:.1f}%\n({l3_t:.1f}t)", ha="center", va="bottom", fontsize=6.8)
    ax.set_ylim(0, max(50.0, max(max(v2), max(v3)) + 25.0))
    ax.set_xticks(x_f)
    ax.set_xticklabels(f_names, fontsize=8)
    ax.set_ylabel("Multi-Hop Deduction Accuracy (%)")
    ax.set_title("B. Matched-Cycle Stage L3 Savanna 2-Hop & 3-Hop Causality")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    # Panel C: 100,000-Byte Continuous Non-Senescent Steady-State Marathon (N = 1,024)
    ax = axes[1, 0]
    m_data = summary["marathon_100k_non_senescent"]
    seed_cols = ["#10b981", "#3b82f6", "#f59e0b"]
    ax_r = ax.twinx()
    for idx_s, (sk, mv) in enumerate(m_data.items()):
        chs = mv["chunks"]
        tx = [c["end_tick"] / 1000.0 for c in chs]
        acc_y = [100.0 * c["cur_acc"] for c in chs]
        w127_y = [100.0 * c["w127_frac"] for c in chs]
        ax.plot(tx, acc_y, "o-", lw=2.0, color=seed_cols[idx_s % len(seed_cols)], label=f"{sk} CurAcc (%)")
        ax_r.plot(tx, w127_y, ":", lw=1.6, color=seed_cols[idx_s % len(seed_cols)], alpha=0.75, label=f"{sk} w127 (%)")
    ax_r.axhline(3.0, color="#ef4444", ls="--", lw=1.1, label="3% Saturation Ceiling")
    ax.set_xlabel("Continuous Unseen Multi-Chapter Stream (kB)")
    ax.set_ylabel("Chapter CurAcc (%)", color="#065f46")
    ax_r.set_ylabel("int8 |W|=127 Saturation (%)", color="#b91c1c")
    ax.set_ylim(0, 105)
    ax_r.set_ylim(0, max(4.0, max(100.0 * mv["final_w127_frac"] for mv in m_data.values()) * 1.6))
    ax.set_title("C. 100k-Byte Non-Senescent int8 Marathon (N=1,024, 20 Chapters)")
    ax.grid(alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2[:1] + h2[-1:], l1 + l2[:1] + l2[-1:], fontsize=7.5, loc="upper right", framealpha=0.9)

    # Panel D: 1,020x Zero-Retrain Scaling (N = 80 -> 16,384): All-or-None int8 vs v13 Mills'-Ratio Drop
    ax = axes[1, 1]
    sc = summary["zero_retrain_scaling_armC"]
    n_list = [v["n_max"] for v in sc.values()]
    f_list = [v["fitness"]["mean"] for v in sc.values()]
    f_sd = [v["fitness"]["sd"] for v in sc.values()]
    act_list = [v["mean_active_hid"]["mean"] for v in sc.values()]

    l1 = ax.errorbar(n_list, f_list, yerr=f_sd, marker="s", lw=2.2, capsize=4, color="#10b981", label="v14 Inv-Mills' int8 K=48 Fit")
    ax.plot([80, 192, 512, 1024, 2048, 4096, 16384], [-74.1, 107.9, 382.4, 261.6, 216.2, 43.4, -46.6],
            "x--", color="#64748b", lw=1.6, label="v13 Analog tanh Fit (Mills' drop)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Cortical Graph Size N_max (Log2 Scale, 80 -> 16,384)")
    ax.set_ylabel("Blind Unseen Fitness (K=48)", color="#065f46")

    ax2 = ax.twinx()
    l2 = ax2.plot(n_list, act_list, "o-", color="#7c3aed", lw=2.2, label="v14 PV+ actH (O(1) bounded)")
    l3 = ax2.plot([192, 1024, 4096, 16384], [6.3, 16.6, 38.3, 76.4], "^--", color="#e11d48", lw=1.5, alpha=0.8, label="v11 Open-Loop actH (~76.4)")
    ax2.set_ylabel("Mean Active Hidden Winners (actH)", color="#5b21b6")
    ax2.set_ylim(0, max(88.0, max(act_list) * 1.4))

    ax.set_title("D. 1,020x Scaling (80->16,384): Inv-Mills' Gain Cures v13 Drop")
    ax.grid(alpha=0.25)
    h_a, l_a = ax.get_legend_handles_labels()
    h_b, l_b = ax2.get_legend_handles_labels()
    ax.legend(h_a + h_b, l_a + l_b, fontsize=7.5, loc="upper left", framealpha=0.92)

    fig.tight_layout(pad=1.6)
    fig.savefig(fig_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
