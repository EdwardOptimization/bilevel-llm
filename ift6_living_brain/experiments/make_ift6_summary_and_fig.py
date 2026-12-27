#!/usr/bin/env python3
"""
Consolidate Starship IFT-6 results into canonical `summary_ift6_flight_test.json`
and render clean 4-panel figure `fig_ift6_late_deduction_3char.png`.
"""
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IFT6_DIR = Path(__file__).resolve().parents[1]
RES_DIR  = IFT6_DIR / "results"


def main():
    gate0 = json.loads((RES_DIR / "gate0_ift6.json").read_text())
    r6a   = json.loads((RES_DIR / "ift6a_late_lamina.json").read_text())
    r6b   = json.loads((RES_DIR / "ift6b_3char_comp.json").read_text())
    demo  = json.loads((RES_DIR / "ift6b_demo_transcript.json").read_text())

    # Highlight key champions directly from raw JSON (zero manual transcription!)
    best_l3_row = max(r6b["part_a_3char_scaling"], key=lambda x: (x["late_acc_l3"], x["acc_l3"]))
    best_comp_c2 = max(r6b["part_b_comp_2fac_scaling"], key=lambda x: x["acc_comp_c2"])
    best_comp_c1 = max(r6b["part_b_comp_2fac_scaling"], key=lambda x: x["acc_comp_c1"])
    best_clean_3hl = max(
        [r for r in r6a["part1_late_grounded_ascii96"] if r["style"] == "clean_late_mut"],
        key=lambda x: x["postmut_3hl"],
    )
    best_varlen_3hl = max(
        [r for r in r6a["part1_late_grounded_ascii96"] if r["style"] == "varlen_prefix_late"],
        key=lambda x: x["postmut_3hl"],
    )
    best_nvme262_1h = max(r6a["part2_nvme_2x2_262k"], key=lambda x: x["mean_1hop"])
    best_nvme262_lamina = max(
        [r for r in r6a["part2_nvme_2x2_262k"] if r["pv_label"] == "lamina_dale"],
        key=lambda x: x["mean_1hop"],
    )

    summary = {
        "mission": "Starship IFT-6: Frozen StreamLM v17 (H=16 & H=32) + v16 Late-Grounded Deduction, 2x2 Dale's-Law Lamina-PV NVMe, 3-Char ASCII & Zero-Shot Compositional 2-Factor",
        "gate0": gate0,
        "highlights": {
            "best_3char_ascii96": {
                "dna": best_l3_row["dna"], "H": best_l3_row["H"], "N": best_l3_row["N"],
                "runtime_tag": best_l3_row["runtime_tag"],
                "acc_l3": best_l3_row["acc_l3"], "late_acc_l3": best_l3_row["late_acc_l3"],
                "acc_l3_prefix2": best_l3_row["acc_l3_prefix2"], "acc_l3_char1": best_l3_row["acc_l3_char1"],
                "l3_x_chance": best_l3_row["l3_x_chance"], "late_l3_x_chance": best_l3_row["late_l3_x_chance"],
                "repro": best_l3_row["counts"]["repro"], "unk_sil": best_l3_row["unknown_silence"],
            },
            "comp_2fac_diagnostic": {
                "peak_c2_dna": best_comp_c2["dna"], "peak_c2_N": best_comp_c2["N"],
                "peak_c2": best_comp_c2["acc_comp_c2"], "peak_c2_c1": best_comp_c2["acc_comp_c1"],
                "peak_c1_dna": best_comp_c1["dna"], "peak_c1_N": best_comp_c1["N"],
                "peak_c1": best_comp_c1["acc_comp_c1"], "peak_c1_c2": best_comp_c1["acc_comp_c2"],
                "peak_c1_exact": best_comp_c1["acc_comp_2fac"],
            },
            "best_clean_late_mut_3hl": {
                "dna": best_clean_3hl["dna"], "H": best_clean_3hl["H"], "N": best_clean_3hl["N"],
                "acc_2hop_late": best_clean_3hl["acc_2hop_late"], "postmut_2hl": best_clean_3hl["postmut_2hl"],
                "acc_3hop_late": best_clean_3hl["acc_3hop_late"], "postmut_3hl": best_clean_3hl["postmut_3hl"],
                "unk_sil": best_clean_3hl["unknown_silence"],
            },
            "best_varlen_late_mut_3hl": {
                "dna": best_varlen_3hl["dna"], "H": best_varlen_3hl["H"], "N": best_varlen_3hl["N"],
                "acc_1hop": best_varlen_3hl["acc_1hop"],
                "acc_2hop_late": best_varlen_3hl["acc_2hop_late"], "postmut_2hl": best_varlen_3hl["postmut_2hl"],
                "acc_3hop_late": best_varlen_3hl["acc_3hop_late"], "postmut_3hl": best_varlen_3hl["postmut_3hl"],
                "unk_sil": best_varlen_3hl["unknown_silence"],
            },
            "best_nvme_262k_global": {
                "dna": best_nvme262_1h["dna"], "pv_label": best_nvme262_1h["pv_label"],
                "mean_1hop": best_nvme262_1h["mean_1hop"], "mean_2hop_late": best_nvme262_1h["mean_2hop_late"],
                "mean_3hop_late": best_nvme262_1h["mean_3hop_late"], "repro_total": best_nvme262_1h["repro_total"],
                "deep_fire_20t": best_nvme262_1h["deep_fire_20t"], "mature_deep_share": best_nvme262_1h["mature_deep_share"],
                "mean_bps": best_nvme262_1h["mean_bps"],
            },
            "best_nvme_262k_lamina": {
                "dna": best_nvme262_lamina["dna"], "pv_label": best_nvme262_lamina["pv_label"],
                "mean_1hop": best_nvme262_lamina["mean_1hop"], "mean_2hop_late": best_nvme262_lamina["mean_2hop_late"],
                "mean_3hop_late": best_nvme262_lamina["mean_3hop_late"], "repro_total": best_nvme262_lamina["repro_total"],
                "deep_fire_20t": best_nvme262_lamina["deep_fire_20t"], "deep_elig_20t": best_nvme262_lamina["deep_elig_20t"],
                "mature_deep_share": best_nvme262_lamina["mature_deep_share"], "mean_bps": best_nvme262_lamina["mean_bps"],
            },
        },
        "ift6a_part1_late_grounded_ascii96": r6a["part1_late_grounded_ascii96"],
        "ift6a_part2_nvme_2x2_65k": [
            {k: v for k, v in r.items() if k != "chapters"} for r in r6a["part2_nvme_2x2_65k"]
        ],
        "ift6a_part2_nvme_2x2_262k": [
            {k: v for k, v in r.items() if k != "chapters"} for r in r6a["part2_nvme_2x2_262k"]
        ],
        "ift6b_part_a_runtime_ablation_N16384": r6b["part_a_runtime_ablation_N16384"],
        "ift6b_part_a_3char_scaling": r6b["part_a_3char_scaling"],
        "ift6b_part_b_comp_2fac_scaling": r6b["part_b_comp_2fac_scaling"],
        "talk_to_brain_v6_demo": demo,
        "saved_brains": {**r6b.get("saved_brains", {}), **r6a.get("saved_brains", {})},
    }

    sum_path = RES_DIR / "summary_ift6_flight_test.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"[saved] {sum_path}")

    # =========================================================================
    # 4-Panel Publication-Quality Figure (Zero Overlapping Labels!)
    # =========================================================================
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.0,
        "figure.dpi": 150,
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), constrained_layout=True)
    fig.suptitle(
        "Starship IFT-6: Frozen StreamLM v17 (H=16/32) & v16 — 3-Char ASCII (1/884,736 ch.), Late-Grounded Deduction, Comp-2Fac & 2x2 NVMe",
        fontsize=12.0, fontweight="bold",
    )

    # --- Panel A: M=96 L=3 (3-Char ASCII Words) Scaling & Runtime Physics Ablation ---
    ax = axes[0, 0]
    Ns = [4096, 16384, 65536]
    x_pos = np.arange(len(Ns))
    series_a = [
        ("v16_s3_s101_H16", "v17_efference", "v16 s3_101 + v17 eff (Late L3)", "#d62728", "o", "-"),
        ("v16_s3_s101_H16", "native",        "v16 s3_101 native re-aff (Late L3)", "#ff7f0e", "s", "--"),
        ("v16_s1_s101_H16", "v17_efference", "v16 s1_101 + v17 eff (Late L3)", "#1f77b4", "^", "-"),
        ("v16_s1_s101_H16", "native",        "v16 s1_101 native re-aff (Late L3)", "#17becf", "v", "--"),
        ("v17_s1_s303_H16", "native",        "v17 s1_303 H16 (Overall L3)", "#2ca02c", "D", ":"),
        ("v17_s3_s101_H32", "v16_reaff",     "v17 s3_101 H32 (Late L3)", "#9467bd", "P", ":"),
    ]
    for dna_n, rtag, lbl, col, mk, ls in series_a:
        vals = []
        for n in Ns:
            match = [r for r in r6b["part_a_3char_scaling"] if r["dna"] == dna_n and r["runtime_tag"] == rtag and r["N"] == n]
            if match:
                val = match[0]["acc_l3"] if "Overall" in lbl else match[0]["late_acc_l3"]
                vals.append(100.0 * val)
            else:
                vals.append(0.0)
        ax.plot(x_pos, vals, marker=mk, linestyle=ls, color=col, linewidth=2.0, markersize=6.5, label=lbl)

    ax.annotate(
        "20.00% Late L3\n(176,947x blind ch!)\n2.46x vs v16_reaff",
        xy=(1, 20.00), xytext=(1.26, 18.5),
        fontsize=8.0, fontweight="bold", color="#b01a1a",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff5f5", ec="#d62728", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3),
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["4,096", "16,384", "65,536"])
    ax.set_xlabel("Adult Brain Size N (int8_nearest, M=96 Printable ASCII)")
    ax.set_ylabel("Exact 3-Char Word Accuracy (%)")
    ax.set_ylim(-0.8, 25.0)
    ax.set_title("A. Zero-Retrain 3-Char ASCII Words (L=3, Chance = 0.000113%)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    # --- Panel B: M=96 Reverse-Order Late-Grounded 3hL Post-Mutation (Clean vs VarLen) ---
    ax = axes[0, 1]
    dnas_b = [("v17_s3_s303_H16", "v17 s303\n(H=16)"), ("v17_s3_s101_H32", "v17 s101\n(H=32)"), ("v16_s3_s101_H16", "v16 s101\n(H=16)")]
    xb = np.arange(len(dnas_b))
    w = 0.19
    configs_b = [
        ("clean_late_mut",     4096,  "Clean 6-ch N=4k",   "#1f77b4", -1.5 * w),
        ("clean_late_mut",     65536, "Clean 6-ch N=65k",  "#aec7e8", -0.5 * w),
        ("varlen_prefix_late", 4096,  "VarLen 1-3ch N=4k", "#d62728", +0.5 * w),
        ("varlen_prefix_late", 65536, "VarLen 1-3ch N=65k","#ff9896", +1.5 * w),
    ]
    for style, n_val, lbl, col, dx in configs_b:
        ys = []
        for dn, _ in dnas_b:
            row = [r for r in r6a["part1_late_grounded_ascii96"] if r["style"] == style and r["dna"] == dn and r["N"] == n_val][0]
            ys.append(100.0 * row["postmut_3hl"])
        bars = ax.bar(xb + dx, ys, width=w, color=col, edgecolor="#333333", linewidth=0.6, label=lbl)
        for bar, y in zip(bars, ys):
            if y >= 2.0:
                ax.text(bar.get_x() + bar.get_width() / 2.0, y + 0.9, f"{y:.1f}", ha="center", va="bottom", fontsize=7.2)

    ax.axhline(100.0 / 96.0, color="#555555", linestyle=":", linewidth=1.2, label="Blind chance (1.04%)")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in dnas_b])
    ax.set_ylabel("Post-Mutation 3-Hop Late Accuracy (%)")
    ax.set_ylim(0, 56.0)
    ax.set_title("B. M=96 Late-Grounded 3-Hop After Base Mutation (0 Ptr Re-emit)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.4)

    # --- Panel C: Zero-Shot Compositional 2-Factor ASCII Recency-Overwrite Diagnostic ---
    ax = axes[1, 0]
    c_dnas = [
        ("v16_s1_s101_H16", "v16 s1\nH16"),
        ("v16_s3_s101_H16", "v16 s3\nH16"),
        ("v17_s1_s303_H16", "v17 s1\nH16"),
        ("v17_s3_s303_H16", "v17 s3\nH16"),
        ("v17_s3_s101_H32", "v17 s3\nH32"),
    ]
    xc = np.arange(len(c_dnas))
    wc = 0.25
    c1_65 = [100.0 * [r for r in r6b["part_b_comp_2fac_scaling"] if r["dna"] == dn and r["N"] == 65536][0]["acc_comp_c1"] for dn, _ in c_dnas]
    c2_65 = [100.0 * [r for r in r6b["part_b_comp_2fac_scaling"] if r["dna"] == dn and r["N"] == 65536][0]["acc_comp_c2"] for dn, _ in c_dnas]
    l1_65 = [100.0 * [r for r in r6b["part_b_comp_2fac_scaling"] if r["dna"] == dn and r["N"] == 65536][0]["acc_l1"] for dn, _ in c_dnas]

    b1 = ax.bar(xc - wc, l1_65, width=wc, color="#7f7f7f", alpha=0.55, edgecolor="#333", lw=0.6, label="Seen Atomic L1 (%)")
    b2 = ax.bar(xc,      c2_65, width=wc, color="#2ca02c", edgecolor="#333", lw=0.6, label="Zero-Shot c2: Verb (2t prior)")
    b3 = ax.bar(xc + wc, c1_65, width=wc, color="#d62728", edgecolor="#333", lw=0.6, label="Zero-Shot c1: Noun (6t prior)")
    for bars in (b2, b3):
        for bar in bars:
            y = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, y + 0.9, f"{y:.1f}", ha="center", va="bottom", fontsize=7.4)

    ax.annotate(
        "H=32 sole monotonic c1 climber\n(0.7% -> 1.7% -> 4.0% @ 65k)",
        xy=(4 + wc, 6.2), xytext=(2.45, 50.0),
        fontsize=7.8, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff5f5", ec="#d62728", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2, connectionstyle="arc3,rad=-0.15"),
    )
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in c_dnas])
    ax.set_ylabel("Accuracy @ N=65,536 (%)")
    ax.set_ylim(0, 77.0)
    ax.set_title("C. Zero-Shot Comp-2Fac (`? Noun Verb`): Recency-Overwrite Wall")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)

    # --- Panel D: 2x2 Runtime Dale's-Law Lamina-PV vs v17 Global PV @ FULL N=262,144 NVMe ---
    ax = axes[1, 1]
    d_order = [
        ("v17_s3_s101_H32", "v17 s101 (H32)"),
        ("v17_s3_s303_H16", "v17 s303 (H16)"),
        ("v16_s3_s101_H16", "v16 s101 (H16)"),
    ]
    xd = np.arange(len(d_order))
    wd = 0.19
    g_1h, l_1h, g_ds, l_ds, g_df, l_df = [], [], [], [], [], []
    for dn, _ in d_order:
        rg = [r for r in r6a["part2_nvme_2x2_262k"] if r["dna"] == dn and r["pv_label"] == "v17_global"][0]
        rl = [r for r in r6a["part2_nvme_2x2_262k"] if r["dna"] == dn and r["pv_label"] == "lamina_dale"][0]
        g_1h.append(100.0 * rg["mean_1hop"]); l_1h.append(100.0 * rl["mean_1hop"])
        g_ds.append(100.0 * rg["mature_deep_share"]); l_ds.append(100.0 * rl["mature_deep_share"])
        g_df.append(rg["deep_fire_20t"]); l_df.append(rl["deep_fire_20t"])

    bg1 = ax.bar(xd - 1.5 * wd, g_1h, width=wd, color="#1f77b4", edgecolor="#333", lw=0.6, label="Global PV: Mean 1H (%)")
    bl1 = ax.bar(xd - 0.5 * wd, l_1h, width=wd, color="#ff7f0e", edgecolor="#333", lw=0.6, label="Lamina-Dale PV: Mean 1H (%)")
    bgd = ax.bar(xd + 0.5 * wd, g_ds, width=wd, color="#aec7e8", edgecolor="#333", lw=0.6, hatch="//", label="Global PV: Deep Share (%)")
    bld = ax.bar(xd + 1.5 * wd, l_ds, width=wd, color="#ffbb78", edgecolor="#333", lw=0.6, hatch="//", label="Lamina-Dale PV: Deep Share (%)")

    for i in range(len(d_order)):
        ax.text(xd[i] - 1.5 * wd, g_1h[i] + 1.4, f"{g_1h[i]:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#1f77b4", fontweight="bold")
        ax.text(xd[i] - 0.5 * wd, l_1h[i] + 1.4, f"{l_1h[i]:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#cc5500", fontweight="bold")
        ax.text(xd[i] + 0.5 * wd, g_ds[i] + 1.4, f"dF20={g_df[i]}", ha="center", va="bottom", fontsize=6.9, color="#444444")
        x_off = (xd[i] + 1.85 * wd) if i == 2 else (xd[i] + 1.5 * wd)
        ax.text(x_off, l_ds[i] + 1.4, f"dF20={l_df[i]}", ha="center", va="bottom", fontsize=6.9, color="#8b0000", fontweight="bold")

    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in d_order])
    ax.set_xlim(-0.55, 2.70)
    ax.set_ylabel("Percentage (%) @ N=262,144 (500k B)")
    ax.set_ylim(0, 92.0)
    ax.set_title("D. 1.00 GiB NVMe 2x2: Lamina-Dale Wakes Deep Cortex (dF20 > 0)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.2)

    fig_path = RES_DIR / "fig_ift6_late_deduction_3char.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"[saved] {fig_path}")


if __name__ == "__main__":
    main()
