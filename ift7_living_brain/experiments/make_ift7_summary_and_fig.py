#!/usr/bin/env python3
"""
Consolidate Starship IFT-7 results into canonical `summary_ift7_flight_test.json`
and render clean 4-panel publication figure `fig_ift7_4char_fork_culture.png`.
"""
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IFT7_DIR = Path(__file__).resolve().parents[1]
RES_DIR  = IFT7_DIR / "results"


def main():
    gate0 = json.loads((RES_DIR / "gate0_ift7.json").read_text())
    r7a   = json.loads((RES_DIR / "ift7a_4char_ablation.json").read_text())
    r7b   = json.loads((RES_DIR / "ift7b_fork_culture.json").read_text())
    demo  = json.loads((RES_DIR / "ift7_demo_transcript.json").read_text())

    best_l4_all = max(r7a["rows"], key=lambda x: (x["acc_l4"], x["late_acc_l4"]))
    best_l4_m1  = max([r for r in r7a["rows"] if r["m1_cortical_eff"]], key=lambda x: (x["late_acc_l4"], x["acc_l4"]))
    best_l4_v19 = max([r for r in r7a["rows"] if r["dna"] == "v19_s1_s101_H16" and r["m1_cortical_eff"]],
                      key=lambda x: (x["acc_l4"], x["acc_l4_p2"]))
    best_peer = max(r7b["arm1_arm2_scaling"], key=lambda x: x["arm2_taught_mean"])
    best_aub_gain = max(r7b["arm1_arm2_scaling"], key=lambda x: x["arm2_combined_AB_gain_pp"])

    summary = {
        "mission": "Starship IFT-7: M1 Cortical-Routed Efference x v20 Somatic Readout on 4-Char ASCII (1/84,934,656 ch.) & Zero-Weight-Copy Adult Forking + Pure Acoustic Peer Cultural Teaching",
        "gate0": gate0,
        "highlights": {
            "best_4char_overall": {
                "dna": best_l4_all["dna"], "N": best_l4_all["N"], "mode": best_l4_all["mode"],
                "acc_l4": best_l4_all["acc_l4"], "late_acc_l4": best_l4_all["late_acc_l4"],
                "l4_x_chance": best_l4_all["l4_x_chance"], "late_l4_x_chance": best_l4_all["late_l4_x_chance"],
                "acc_l4_p2": best_l4_all["acc_l4_p2"], "acc_l4_p3": best_l4_all["acc_l4_p3"],
                "bigram_hijack_rate": best_l4_all["bigram_hijack_rate"],
                "spinal_edges_nonzero": best_l4_all["spinal_edges_nonzero"],
            },
            "best_4char_m1_zero_spinal": {
                "dna": best_l4_m1["dna"], "N": best_l4_m1["N"], "mode": best_l4_m1["mode"],
                "acc_l4": best_l4_m1["acc_l4"], "late_acc_l4": best_l4_m1["late_acc_l4"],
                "late_l4_x_chance": best_l4_m1["late_l4_x_chance"],
                "bigram_hijack_rate": best_l4_m1["bigram_hijack_rate"],
                "spinal_edges_nonzero": best_l4_m1["spinal_edges_nonzero"],
            },
            "best_4char_v19_m1_somatic": {
                "dna": best_l4_v19["dna"], "N": best_l4_v19["N"], "mode": best_l4_v19["mode"],
                "acc_l4": best_l4_v19["acc_l4"], "l4_x_chance": best_l4_v19["l4_x_chance"],
                "acc_l2": best_l4_v19["acc_l2"],
                "bigram_hijack_rate": best_l4_v19["bigram_hijack_rate"],
                "spinal_edges_nonzero": best_l4_v19["spinal_edges_nonzero"],
            },
            "best_peer_cultural_transfer": {
                "dna": best_peer["dna"], "N": best_peer["N"], "fork_ms": best_peer["fork_ms"],
                "teacher_mean": best_peer["teacher_mean"],
                "arm1_isolated_cross_acc": best_peer["arm1_isolated_cross_acc"],
                "arm2_taught_mean": best_peer["arm2_taught_mean"],
                "arm2_fidelity_ratio": best_peer["arm2_fidelity_ratio"],
                "arm2_own_ret_mean": best_peer["arm2_own_ret_mean"],
                "arm2_combined_AB_gain_pp": best_peer["arm2_combined_AB_gain_pp"],
            },
            "best_net_aub_cultural_gain": {
                "dna": best_aub_gain["dna"], "N": best_aub_gain["N"], "fork_ms": best_aub_gain["fork_ms"],
                "teacher_mean": best_aub_gain["teacher_mean"],
                "arm2_taught_mean": best_aub_gain["arm2_taught_mean"],
                "arm2_fidelity_ratio": best_aub_gain["arm2_fidelity_ratio"],
                "arm2_own_ret_mean": best_aub_gain["arm2_own_ret_mean"],
                "arm1_combined_AB_acc": best_aub_gain["arm1_combined_AB_acc"],
                "arm2_combined_AB_acc": best_aub_gain["arm2_combined_AB_acc"],
                "arm2_combined_AB_gain_pp": best_aub_gain["arm2_combined_AB_gain_pp"],
            },
            "nvme_262k_fork_culture": r7b["nvme_262k_verification"],
        },
        "ift7a_4char_ablation": r7a,
        "ift7b_fork_culture": r7b,
        "talk_to_brain_v7_demo": demo,
    }
    sum_path = RES_DIR / "summary_ift7_flight_test.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"[saved] {sum_path}")

    # =========================================================================
    # 4-Panel Publication-Quality Figure (Zero Overlapping Labels!)
    # =========================================================================
    plt.rcParams.update({
        "font.size": 9.3, "axes.titlesize": 10.3, "axes.labelsize": 9.3,
        "xtick.labelsize": 8.4, "ytick.labelsize": 8.4, "legend.fontsize": 7.6,
        "figure.dpi": 150,
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.2), constrained_layout=True)
    fig.suptitle(
        "Starship IFT-7: 4-Char ASCII Extrapolation (1/84,934,656 ch.), M1/Somatic Bigram Ablation & Zero-Weight-Copy Peer Culture",
        fontsize=11.8, fontweight="bold",
    )

    # --- Panel A: L=4 4-Char English Word Extrapolation Scaling (4k -> 16k -> 65k) ---
    ax = axes[0, 0]
    Ns = [4096, 16384, 65536]
    xp = np.arange(len(Ns))
    curves_a = [
        ("v16_s3_s101_H16", "spinal_stateless",  "v16 s3 Spinal+Stateless (spNZ>1k)", "#d62728", "o", "-"),
        ("v16_s3_s101_H16", "m1_cort_stateless", "v16 s3 M1 Cortical (spNZ=0)",       "#ff7f0e", "s", "--"),
        ("v19_s1_s101_H16", "m1_cort_somatic",   "v19 s1 M1+Somatic v20 (spNZ=0)",    "#1f77b4", "^", "-"),
        ("v19_s1_s101_H16", "m1_cort_stateless", "v19 s1 M1+Stateless (spNZ=0)",      "#17becf", "v", ":"),
        ("v17_s3_s101_H32", "m1_cort_stateless", "v17 s3 H32 M1+Stateless (spNZ=0)",  "#9467bd", "D", ":"),
    ]
    for dn, md, lbl, col, mk, ls in curves_a:
        ys = [100.0 * [r for r in r7a["rows"] if r["dna"] == dn and r["mode"] == md and r["N"] == n][0]["acc_l4"] for n in Ns]
        ax.plot(xp, ys, marker=mk, linestyle=ls, color=col, lw=2.0, ms=6.5, label=lbl)

    ax.annotate(
        "2.41% Exact L=4 @ 65k\n(2,044,155x blind ch!)",
        xy=(2, 2.41), xytext=(1.02, 2.68),
        fontsize=7.9, fontweight="bold", color="#b01a1a",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff5f5", ec="#d62728", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3),
    )
    ax.annotate(
        "v19 M1+Somatic: 4x vs stateless\n(0.12%->0.24%->0.48%, spNZ=0)",
        xy=(2, 0.48), xytext=(0.75, 1.38),
        fontsize=7.6, fontweight="bold", color="#104e8b",
        bbox=dict(boxstyle="round,pad=0.28", fc="#f0f7ff", ec="#1f77b4", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.2),
    )
    ax.set_xticks(xp)
    ax.set_xticklabels(["4,096", "16,384", "65,536"])
    ax.set_xlabel("Adult Brain Size N (int8_nearest, M=96)")
    ax.set_ylabel("Exact 4-Char Word Accuracy (%)")
    ax.set_ylim(-0.12, 3.25)
    ax.set_title("A. Zero-Retrain 4-Char English Words (L=4, 1/84,934,656 ch.)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.2)

    # --- Panel B: 2x2 Shared-Bigram Hijacking Rate (hj%) @ N=65,536 ---
    ax = axes[0, 1]
    g_b = [("v16_s3_s101_H16", "v16 s3\n(H16)"), ("v19_s1_s101_H16", "v19 s1\n(H16)"), ("v17_s3_s101_H32", "v17 s3\n(H32)")]
    xb = np.arange(len(g_b))
    wb = 0.19
    m_b = [
        ("spinal_stateless",  "Spinal + Stateless (spNZ>890)", "#d62728", -1.5 * wb),
        ("m1_cort_stateless", "M1 Cortical + Stateless (spNZ=0)", "#ff7f0e", -0.5 * wb),
        ("spinal_somatic",    "Spinal + Somatic v20",          "#aec7e8", +0.5 * wb),
        ("m1_cort_somatic",   "M1 Cortical + Somatic v20 (spNZ=0)", "#1f77b4", +1.5 * wb),
    ]
    for md, lbl, col, dx in m_b:
        ys = [100.0 * [r for r in r7a["rows"] if r["dna"] == dn and r["mode"] == md and r["N"] == 65536][0]["bigram_hijack_rate"] for dn, _ in g_b]
        bars = ax.bar(xb + dx, ys, width=wb, color=col, edgecolor="#333", lw=0.6, label=lbl)
        for bar, y in zip(bars, ys):
            ax.text(bar.get_x() + bar.get_width() / 2.0, y + 1.1, f"{y:.1f}", ha="center", va="bottom", fontsize=7.2)

    ax.set_xticks(xb)
    ax.set_xticklabels([l for _, l in g_b])
    ax.set_ylabel("Competitor-Bigram Hijack Rate on Misses (%)")
    ax.set_ylim(0, 68.0)
    ax.set_title("B. 2x2 Bigram Hijack Rate @ N=65,536 (M1 Sets spNZ=0)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.2)

    # --- Panel C: Zero-Weight-Copy Adult Forking & Acoustic Peer Cultural Teaching ---
    ax = axes[1, 0]
    c_cases = [
        ("v16_s3_s101_H16", 4096,   "v16 s3\n4k"),
        ("v16_s3_s101_H16", 16384,  "v16 s3\n16k"),
        ("v16_s3_s101_H16", 65536,  "v16 s3\n65k"),
        ("v16_s3_s101_H16", 262144, "v16 s3\n262k*"),
        ("v16_s4_s101_H16", 65536,  "v16 s4\n65k"),
        ("v19_s4_s101_H16", 4096,   "v19 s4\n4k"),
    ]
    xc = np.arange(len(c_cases))
    wc = 0.25
    tchr_v, peer_v, own_v = [], [], []
    for dn, nv, _ in c_cases:
        if nv == 262144:
            row = r7b["nvme_262k_verification"]
        else:
            row = [r for r in r7b["arm1_arm2_scaling"] if r["dna"] == dn and r["N"] == nv][0]
        tchr_v.append(100.0 * row["teacher_mean"])
        peer_v.append(100.0 * row["arm2_taught_mean"])
        own_v.append(100.0 * row["arm2_own_ret_mean"])

    ax.bar(xc - wc, tchr_v, width=wc, color="#7f7f7f", alpha=0.6, edgecolor="#333", lw=0.6, label="Teacher Own Frontier (Pre)")
    b_p = ax.bar(xc, peer_v, width=wc, color="#2ca02c", edgecolor="#333", lw=0.6, label="Peer Taught via Speech (Iso=0%)")
    b_o = ax.bar(xc + wc, own_v, width=wc, color="#ff7f0e", edgecolor="#333", lw=0.6, label="Own Frontier Retention (Post)")
    for bars in (b_p, b_o):
        for bar in bars:
            y = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, y + 1.0, f"{y:.1f}", ha="center", va="bottom", fontsize=7.0)

    ax.annotate(
        "v19 s4: +6.2pp net A U B\n(0% forgetting, Fid=0.60)",
        xy=(5 + wc, 18.8), xytext=(3.15, 42.0),
        fontsize=7.5, fontweight="bold", color="#1b5e20",
        bbox=dict(boxstyle="round,pad=0.28", fc="#f1f8e9", ec="#2ca02c", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2),
    )
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, _, l in c_cases])
    ax.set_ylabel("M=96 Accuracy (%)  [*1.00 GiB NVMe]")
    ax.set_ylim(0, 72.0)
    ax.set_title("C. Pure Acoustic Peer Teaching (0 Weight Copy) vs Forgetting Wall")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.1)

    # --- Panel D: Arm 3 Adversarial 50/50 Peer + Liar Jamming @ N=16,384 ---
    ax = axes[1, 1]
    d_cases = [
        ("v16_s3_s101_H16", True,  "v16 s3\nspk=1"),
        ("v16_s3_s101_H16", False, "v16 s3\nspk=0"),
        ("v16_s4_s101_H16", True,  "v16 s4\nspk=1"),
        ("v16_s4_s101_H16", False, "v16 s4\nspk=0"),
        ("v19_s4_s101_H16", True,  "v19 s4\nspk=1"),
    ]
    xd = np.arange(len(d_cases))
    wd = 0.25
    tr_v, li_v, ob_v = [], [], []
    for dn, spk_f, _ in d_cases:
        row = [r for r in r7b["arm3_adversarial_ablation"] if r["dna"] == dn and r["use_speakers"] == spk_f][0]
        tr_v.append(100.0 * row["peer_truth_acc"])
        li_v.append(100.0 * row["liar_poison_acc"])
        ob_v.append(100.0 * row["own_B_ret"])

    b_t = ax.bar(xd - wd, tr_v, width=wd, color="#2ca02c", edgecolor="#333", lw=0.6, label="Peer Truth Adopted (%)")
    b_l = ax.bar(xd,      li_v, width=wd, color="#d62728", edgecolor="#333", lw=0.6, label="Liar Poison Adopted (%)")
    b_b = ax.bar(xd + wd, ob_v, width=wd, color="#1f77b4", edgecolor="#333", lw=0.6, label="Own Frontier B Retained (%)")
    for bars in (b_t, b_l, b_b):
        for bar in bars:
            y = bar.get_height()
            if y > 0.0:
                ax.text(bar.get_x() + bar.get_width() / 2.0, y + 0.8, f"{y:.1f}", ha="center", va="bottom", fontsize=7.0)

    ax.annotate(
        "v16 s4 causal voice-gating:\n+12.5pp truth, -12.5pp poison\n(+25.0pp net vs spk=0!)",
        xy=(2 - wd, 15.0), xytext=(2.45, 36.5),
        fontsize=7.4, fontweight="bold", color="#104e8b",
        bbox=dict(boxstyle="round,pad=0.28", fc="#f0f7ff", ec="#1f77b4", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.2, connectionstyle="arc3,rad=0.12"),
    )
    ax.set_xticks(xd)
    ax.set_xticklabels([l for _, _, l in d_cases])
    ax.set_ylabel("Accuracy @ N=16,384 (%)")
    ax.set_ylim(0, 47.0)
    ax.set_title("D. Arm 3: 50/50 Adversarial Peer + Liar Jamming (spk=1 vs spk=0)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.2)

    fig_path = RES_DIR / "fig_ift7_4char_fork_culture.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"[saved] {fig_path}")


if __name__ == "__main__":
    main()
