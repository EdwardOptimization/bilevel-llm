"""
StreamLM v9 — Complete Native C++17 FP64 Blind Mechanistic, Flow, 3-Arm Speaker & 252x Scaling Audit
(`experiments/audit_streamlm_v9.py`).

Consolidates all 3 controlled speaker-attribution arms (`Arm A: Role Flags`, `Arm B: Pure Text`,
`Arm C: Continuous Voice/Azimuth`, `n = 3` seeds each) on strictly held-out `wiki_test`:
  1. 4-Stage Phylogeny (`L1 -> L4`) & Causal Plasticity `Delta L_phi` (`Plastic - [NO_PLAST]`).
  2. Causal Endogenous Silent Flow Ablation (`L3`: 10-tick silent Flow `u8=0` vs 2-tick rushed
     vs 10-tick distractor-prose flood).
  3. 3-Arm Controlled Speaker-Attribution Matrix (`L4`):
       * Exam L4-1: Contested Multi-Speaker Room (`Reliable` vs `Liar`, 50/50 swap per life).
       * Exam L4-2: Unseen 3rd Speaker `Charlie` Zero-Shot Generalization.
       * Exam L4-3: Adversarial In-Text Prompt-Injection Spoofing (`Liar` forging `"A:"` in text)
                    + Unauthenticated Role-Wire Injection (`spoof_role_wire`).
       * Exam L4-4: Modality-Mute Transcript Fallback (`mute_spk_wires=True`).
  4. Zero-Retrain Cortical Scaling Law (`N_max = 80 -> 128 -> 256 -> 512 -> 1024 -> 2048 -> 4096`,
     `252x` hidden interneurons!) on High-Load `K = 48` unseen `wiki_test` + Multi-Core CPU `B/s` Table.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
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

from data.symbolic_ecology_v9 import (  # noqa: E402
    SymbolicEcologyGeneratorV9,
    compile_streamlm_v9_libs,
    eval_pop_on_batch,
)
from experiments.evolve_streamlm_v9 import summarize_res  # noqa: E402


def mean_sd(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()) if arr.size else 0.0,
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "per_seed": [float(x) for x in vals],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res-dir", type=str, default="results/streamlm_v9")
    ap.add_argument("--seeds", type=str, default="101,202,303")
    ap.add_argument("--arms", type=str, default="A,B,C")
    ap.add_argument("--n-streams", type=int, default=64)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    res_dir = ROOT / args.res_dir
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    libs = compile_streamlm_v9_libs(ROOT, build_gpu=False)
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]
    gen = SymbolicEcologyGeneratorV9()

    lib64.slm9_reset_alloc_counter()
    summary: Dict[str, Any] = {
        "arms": {},
        "flow_ablation_L3": {},
        "speaker_attribution_L4": {},
        "zero_retrain_scaling_armC": {},
        "cpu_throughput_benchmark": {},
        "max_energy_balance_err": 0.0,
        "runtime_heap_allocs": 0,
    }
    max_e_err = 0.0

    # 1. Consolidate L1..L4 Lineage Summaries & Backward Retention
    for arm in arms:
        arm_data: Dict[str, Any] = {"per_seed": {}, "stages_agg": {}}
        for stg in (1, 2, 3, 4):
            fits, nps, dlps, reps, accs = [], [], [], [], []
            for sd in seeds:
                lj = json.loads((res_dir / f"lineage_v9_dend_arm{arm}_seed{sd}.json").read_text())
                arm_data["per_seed"][str(sd)] = lj
                st = lj["stages"][f"L{stg}"]
                fits.append(st["fitness_mean"])
                nps.append(st["no_plast_fitness"])
                dlps.append(st["delta_L_phi"])
                reps.append(st["repro_mean"])
                key_acc = {1: "known_1hop_acc", 2: "post_mut_acc", 3: "flow_2hop_acc", 4: "trust_acc"}[stg]
                accs.append(st[key_acc])
                max_e_err = max(max_e_err, float(st.get("max_energy_err", 0.0)))
            arm_data["stages_agg"][f"L{stg}"] = {
                "fitness": mean_sd(fits),
                "no_plast": mean_sd(nps),
                "delta_L_phi": mean_sd(dlps),
                "repro": mean_sd(reps),
                "primary_acc": mean_sd(accs),
            }
        summary["arms"][arm] = arm_data

    # 2. Exam 2: Causal Endogenous Silent Flow Ablation on Stage L3 Champions (Arm C, held-out wiki_test)
    flow_arm = "C" if "C" in arms else arms[0]
    flow_modes = [
        ("silent_flow_10t", 10, False, True),
        ("rushed_2t",        2, False, True),
        ("chatter_flood_10t", 10, True, True),
        ("no_plast_10t",    10, False, False),
    ]
    for m_name, f_ticks, flood, plast in flow_modes:
        f_fits, f_2hop, f_1hop, f_lat = [], [], [], []
        for sd in seeds:
            lj = json.loads((res_dir / f"lineage_v9_dend_arm{flow_arm}_seed{sd}.json").read_text())
            meta = lj["champions"]["L3"]
            raw = (res_dir / meta["file"]).read_bytes()
            dna = np.frombuffer(raw, dtype=np.float32).copy()
            hc, hl = int(meta["hc"]), int(meta["hl"])
            b_test = gen.generate_batch(
                "test", B=args.n_streams, T=2200, stage=3, arm=flow_arm,
                seed=930000 + sd, K=16, flow_ticks_override=f_ticks, flow_distractor_flood=flood,
            )
            r = eval_pop_on_batch(lib64, dna, hc, hl, 192, 96, 3, 830000 + sd, b_test,
                                  plasticity_on=plast, num_threads=args.threads)
            sr = summarize_res(r[0])
            max_e_err = max(max_e_err, sr["max_energy_err"])
            f_fits.append(sr["fitness_mean"])
            f_2hop.append(sr["flow_2hop_acc"])
            f_1hop.append(sr["known_1hop_acc"])
            f_lat.append(sr["mean_flow_latency"])
        summary["flow_ablation_L3"][m_name] = {
            "fitness": mean_sd(f_fits),
            "flow_2hop_acc": mean_sd(f_2hop),
            "known_1hop_acc": mean_sd(f_1hop),
            "mean_flow_latency": mean_sd(f_lat),
        }

    # 3. Exam 3: Controlled 3-Arm Speaker-Attribution Matrix on Stage L4 Champions (held-out wiki_test)
    l4_exams = [
        ("L4_1_contested_trust",    "standard",        False),
        ("L4_2_unseen_charlie",     "new_speaker",     False),
        ("L4_3_text_spoof_attack",  "spoof_attack",    False),
        ("L4_4_wire_spoof_attack",  "spoof_role_wire", False),
        ("L4_5_muted_wires_text",   "standard",        True),
    ]
    for arm in arms:
        summary["speaker_attribution_L4"][arm] = {}
        for ex_name, ex_mode, mute_w in l4_exams:
            e_fits, e_acc, e_trap = [], [], []
            for sd in seeds:
                lj = json.loads((res_dir / f"lineage_v9_dend_arm{arm}_seed{sd}.json").read_text())
                meta = lj["champions"]["L4"]
                raw = (res_dir / meta["file"]).read_bytes()
                dna = np.frombuffer(raw, dtype=np.float32).copy()
                hc, hl = int(meta["hc"]), int(meta["hl"])
                # Same world seed across Arm A, B, C for exact paired comparison!
                b_ex = gen.generate_batch(
                    "test", B=args.n_streams, T=2400, stage=4, arm=arm,
                    seed=940000 + sd, K=16, exam_mode=ex_mode, mute_spk_wires=mute_w,
                )
                r = eval_pop_on_batch(lib64, dna, hc, hl, 192, 96, 4, 840000 + sd, b_ex,
                                      plasticity_on=True, num_threads=args.threads)
                sr = summarize_res(r[0])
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

    # 4. Exam 4: Zero-Retrain Cortical Scaling Law (N_max = 80 -> 4096, 252x hidden!) + CPU Throughput
    scale_arm = "C" if "C" in arms else arms[0]
    scale_points = [
        (80,   16,   16),
        (128,  64,   16),
        (192,  128,  16),
        (256,  192,  16),
        (512,  448,  16),
        (1024, 960,  16),
        (2048, 1984, 12),
        (4096, 4032, 8),
    ]
    prose_u8 = np.ascontiguousarray(gen.get_prose("test")[:4096], dtype=np.uint8)
    for nm, nh, b_cnt in scale_points:
        s_fits, s_acc, s_skip = [], [], []
        last_dna, last_hc, last_hl = None, 10, 10
        for sd in seeds:
            lj = json.loads((res_dir / f"lineage_v9_dend_arm{scale_arm}_seed{sd}.json").read_text())
            meta = lj["champions"]["L1"]
            raw = (res_dir / meta["file"]).read_bytes()
            dna = np.frombuffer(raw, dtype=np.float32).copy()
            hc, hl = int(meta["hc"]), int(meta["hl"])
            last_dna, last_hc, last_hl = dna, hc, hl
            # High-load K=48 unseen wiki_test factual stream
            b_sc = gen.generate_batch("test", B=b_cnt, T=3200, stage=1, arm=scale_arm, seed=960000 + sd, K=48)
            r = eval_pop_on_batch(lib64, dna, hc, hl, nm, nh, 1, 860000 + sd, b_sc,
                                  plasticity_on=True, mitosis_on=True, num_threads=args.threads)
            sr = summarize_res(r[0])
            max_e_err = max(max_e_err, sr["max_energy_err"])
            s_fits.append(sr["fitness_mean"])
            s_acc.append(sr["known_1hop_acc"])
            s_skip.append(sr["tile_skip_ratio"])

        summary["zero_retrain_scaling_armC"][f"N{nm}_H{nh}"] = {
            "n_max": nm,
            "n_hid": nh,
            "synapses_total": nm * nm,
            "fitness": mean_sd(s_fits),
            "known_acc_K48": mean_sd(s_acc),
            "tile_skip_ratio": mean_sd(s_skip),
        }

        if last_dna is not None:
            bps1, skip1, pre1 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            bps16, skip16, pre16 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            t_bench = 2048 if nm <= 1024 else 512
            lib32.slm9_bench_cpu_throughput(
                last_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), last_hc, last_hl,
                nm, nh, t_bench, 1, 1, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(bps1), ctypes.byref(skip1), ctypes.byref(pre1),
            )
            lib32.slm9_bench_cpu_throughput(
                last_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), last_hc, last_hl,
                nm, nh, t_bench, 16, args.threads, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(bps16), ctypes.byref(skip16), ctypes.byref(pre16),
            )
            summary["cpu_throughput_benchmark"][f"N{nm}"] = {
                "n_max": nm,
                "synapses": nm * nm,
                "single_core_bytes_per_sec": round(bps1.value, 1),
                "multicore_bytes_per_sec": round(bps16.value, 1),
                "tile_skip_ratio": round(skip1.value, 4),
                "mean_active_presyn": round(pre1.value, 2),
            }

    summary["max_energy_balance_err"] = max_e_err
    summary["runtime_heap_allocs"] = int(lib64.slm9_get_alloc_counter())

    out_json = res_dir / "summary_streamlm_v9.json"
    out_json.write_text(json.dumps(summary, indent=2))
    _plot_summary_figure(summary, arms, res_dir / "fig_streamlm_v9_overview.png")
    print(f"[Audit Complete] allocs={summary['runtime_heap_allocs']} | max|E_err|={max_e_err:.3e} | saved {out_json.name}")


def _plot_summary_figure(summary: Dict[str, Any], arms: List[str], fig_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    colors = {"A": "#3b82f6", "B": "#f59e0b", "C": "#10b981"}
    labels = {
        "A": "Arm A: Fixed Role-ID Wires (<|role|>)",
        "B": "Arm B: Pure Plain-Text ('A:'/'B:')",
        "C": "Arm C: Embodied Voice/Azimuth + Text",
    }

    # Panel 1: L1..L4 Phylogeny Fitness
    ax = axes[0, 0]
    xs = np.arange(1, 5)
    for arm in arms:
        means = [summary["arms"][arm]["stages_agg"][f"L{s}"]["fitness"]["mean"] for s in range(1, 5)]
        sds = [summary["arms"][arm]["stages_agg"][f"L{s}"]["fitness"]["sd"] for s in range(1, 5)]
        ax.errorbar(xs, means, yerr=sds, marker="o", lw=2.2, capsize=4, color=colors.get(arm, "#333"), label=labels.get(arm, arm))
    if "C" in arms or arms:
        ref_a = "C" if "C" in arms else arms[0]
        np_m = [summary["arms"][ref_a]["stages_agg"][f"L{s}"]["no_plast"]["mean"] for s in range(1, 5)]
        ax.plot(xs, np_m, "--", color="#ef4444", marker="x", lw=1.8, label="[NO_PLAST] Frozen Control")
    ax.set_xticks(xs)
    ax.set_xticklabels(["L1\nReading (Gc)", "L2\nMutation (Gf)", "L3\nSilent Flow", "L4\nMulti-Speaker"])
    ax.set_ylabel("Blind Unseen wiki_test Fitness (FP64)")
    ax.set_title("A. 4-Stage Layer-Free Pure-2-Cell Phylogeny")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 2: Endogenous Silent Flow Ablation (L3)
    ax = axes[0, 1]
    fl = summary["flow_ablation_L3"]
    f_keys = ["silent_flow_10t", "rushed_2t", "chatter_flood_10t", "no_plast_10t"]
    f_names = ["10-Tick Silent\nFlow (x_ext=0)", "Rushed\n(2-Tick)", "External Prose\nFlood (Disrupt)", "[NO_PLAST]\nFrozen"]
    vals = [100.0 * fl[k]["flow_2hop_acc"]["mean"] for k in f_keys if k in fl]
    errs = [100.0 * fl[k]["flow_2hop_acc"]["sd"] for k in f_keys if k in fl]
    ax.bar(np.arange(len(vals)), vals, yerr=errs, capsize=4, color=["#10b981", "#f59e0b", "#ef4444", "#6b7280"][:len(vals)])
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(f_names[:len(vals)], fontsize=8.5)
    ax.set_ylabel("2-Hop Pointer Deduction Accuracy (%)")
    ax.set_title("B. Stage L3 Endogenous Silent 'Flow' Causality")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: 3-Arm Speaker Attribution & Prompt-Injection Spoofing (L4)
    ax = axes[1, 0]
    ex_keys = ["L4_1_contested_trust", "L4_2_unseen_charlie", "L4_3_text_spoof_attack", "L4_5_muted_wires_text"]
    ex_lbls = ["Contested\nTrust", "Unseen 3rd\nSpeaker C", "Text Spoof\n('A:' Forged)", "Muted Wires\n(Text Only)"]
    w = 0.25
    x_pos = np.arange(len(ex_keys))
    for idx, arm in enumerate(arms):
        sp = summary["speaker_attribution_L4"][arm]
        y = [100.0 * sp[k]["target_acc"]["mean"] for k in ex_keys]
        ye = [100.0 * sp[k]["target_acc"]["sd"] for k in ex_keys]
        ax.bar(x_pos + (idx - 1) * w, y, width=w, yerr=ye, capsize=3, color=colors.get(arm, "#333"), label=f"Arm {arm}")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(ex_lbls, fontsize=8.5)
    ax.set_ylabel("True Informant Accuracy (%)")
    ax.set_title("C. 3-Arm Speaker Identity & Prompt-Injection Exam")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 4: Zero-Retrain Cortical Scaling & CPU Always-Learning Speed
    ax = axes[1, 1]
    sc = summary["zero_retrain_scaling_armC"]
    n_list = [v["n_max"] for v in sc.values()]
    f_list = [v["fitness"]["mean"] for v in sc.values()]
    f_sd = [v["fitness"]["sd"] for v in sc.values()]
    ax.errorbar(n_list, f_list, yerr=f_sd, marker="s", lw=2.2, capsize=4, color="#10b981", label="Zero-Retrain K=48 Fitness")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Cortical Graph Size N_max (Log2 Scale, 80 -> 4,096)")
    ax.set_ylabel("Blind Unseen Fitness (K=48)", color="#065f46")
    ax2 = ax.twinx()
    tp = summary["cpu_throughput_benchmark"]
    tp_n = [v["n_max"] for v in tp.values()]
    tp_bps = [v["multicore_bytes_per_sec"] / 1000.0 for v in tp.values()]
    ax2.plot(tp_n, tp_bps, "o--", color="#6366f1", lw=1.8, label="16-Core CPU Speed (KB/s)")
    ax2.set_yscale("log")
    ax2.set_ylabel("Always-Learning CPU Throughput (KB/s)", color="#4338ca")
    ax.set_title("D. 252x Hidden Cortical Scaling & CPU Online Speed")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
