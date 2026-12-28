#!/usr/bin/env python3
"""
Starship IFT-8 Summary Builder & 4-Panel Publication Figure Generator
=====================================================================
Reads gate0_ift8.json, ift8a_socratic_culture.json, ift8b_liar_defense.json,
and ift8_demo_transcript.json to produce:
  - ift8_living_brain/results/summary_ift8_flight_test.json
  - ift8_living_brain/results/fig_ift8_v16_socratic_culture.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IFT8_DIR = Path(__file__).resolve().parents[1]
RES_DIR  = IFT8_DIR / "results"


def main():
    g0   = json.loads((RES_DIR / "gate0_ift8.json").read_text())
    r8a  = json.loads((RES_DIR / "ift8a_socratic_culture.json").read_text())
    r8b  = json.loads((RES_DIR / "ift8b_liar_defense.json").read_text())
    demo = json.loads((RES_DIR / "ift8_demo_transcript.json").read_text())
    prop = json.loads((IFT8_DIR / "PROPOSAL.json").read_text())

    rows_8a = r8a["rows"]
    rows_8b = r8b["rows"]

    def get_series(label):
        return sorted([r for r in rows_8a if r["label"] == label], key=lambda x: x["N"])

    s4 = get_series("v16_s4_s101_H16")
    s1 = get_series("v16_s1_s101_H16")
    s3 = get_series("v16_s3_s101_H16")
    v17 = get_series("v17_s3_s101_H32")

    # Compute key headline metrics directly from JSON (single source of truth!)
    s4_262 = s4[-1]
    s4_65  = s4[-2]
    s1_4k  = s1[0]
    s1_262 = s1[-1]

    summary = {
        "mission": "Starship IFT-8: Pure StreamLM v16 Reciprocal Socratic Cultural Accumulation & Consequence-Grounded Peer Dialogue",
        "branch": "research/ift8-v16-reciprocal-socratic-culture",
        "proposal": prop,
        "gate0": g0,
        "headlines": {
            "parity_checks_exact_zero": f"{g0['check1_exact_v16_v17_parity']['n_checks']}/{g0['check1_exact_v16_v17_parity']['n_checks']}",
            "nvme_262k_fork_ms_v16_s4": s4_262["fork_ms"],
            "nvme_262k_bps_v16_s4": s4_262["bytes_per_sec"],
            "v16_s4_teacher_scaling_4k_to_262k_pct": [round(100.0 * r["teacher_mean"], 2) for r in s4],
            "v16_s4_arm3_aub_scaling_4k_to_262k_pct": [round(100.0 * r["arm3_reciprocal_dE0"]["aub_acc"], 2) for r in s4],
            "v16_s4_arm4_aub_scaling_4k_to_262k_pct": [round(100.0 * r["arm4_socratic_verified"]["aub_acc"], 2) for r in s4],
            "best_nvme_262k_culture": {
                "genome": "v16_s4_s101_H16", "N": 262144, "arm": "arm3_reciprocal_dE0",
                "peer_taught_pct": round(100.0 * s4_262["arm3_reciprocal_dE0"]["peer_taught"], 2),
                "own_ret_pct": round(100.0 * s4_262["arm3_reciprocal_dE0"]["own_ret"], 2),
                "aub_acc_pct": round(100.0 * s4_262["arm3_reciprocal_dE0"]["aub_acc"], 2),
                "delta_aub_vs_arm1_pp": s4_262["arm3_reciprocal_dE0"]["delta_aub_vs_arm1_pp"],
                "facts_aub_of_32": s4_262["arm3_reciprocal_dE0"]["facts_aub_of_32"],
                "net_vs_max_single_clone_facts": s4_262["arm3_reciprocal_dE0"]["net_culture_vs_max_facts"],
                "net_vs_mean_single_clone_facts": s4_262["arm3_reciprocal_dE0"]["net_culture_vs_mean_facts"],
            },
            "best_65k_culture": {
                "genome": "v16_s4_s101_H16", "N": 65536,
                "arm2_delta_pp": s4_65["arm2_monologue"]["delta_aub_vs_arm1_pp"],
                "arm3_delta_pp": s4_65["arm3_reciprocal_dE0"]["delta_aub_vs_arm1_pp"],
                "arm4_delta_pp": s4_65["arm4_socratic_verified"]["delta_aub_vs_arm1_pp"],
            },
            "v16_s1_own_ret_rescue_arm3_vs_arm2_pp": {
                "N4096": round(100.0 * (s1_4k["arm3_reciprocal_dE0"]["own_ret"] - s1_4k["arm2_monologue"]["own_ret"]), 2),
                "N262144": round(100.0 * (s1_262["arm3_reciprocal_dE0"]["own_ret"] - s1_262["arm2_monologue"]["own_ret"]), 2),
            },
            "ift8b_liar_defense_verdict": "PARTIAL_DEFENSE_ONLY (Arm 4 slashed liar trap by 18.8-31.2 pp at N=16k, but raw Truth-Liar remained <= 0.0 pp due to 100%-consistent Liar vs 12.5-43.8%-accurate Teacher Clone asymmetry -> positive Truth>>Liar NOT_PROVEN)",
        },
        "ift8a_socratic_culture": r8a,
        "ift8b_liar_defense": r8b,
        "demo_transcript": demo,
    }
    sum_path = RES_DIR / "summary_ift8_flight_test.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"[Saved] {sum_path.name}")

    # ========================================================================
    # 4-Panel Publication Figure (`fig_ift8_v16_socratic_culture.png`)
    # ========================================================================
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.0,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    fig.subplots_adjust(left=0.07, right=0.92, top=0.90, bottom=0.08, wspace=0.28, hspace=0.35)
    fig.suptitle(
        "Starship IFT-8: Pure StreamLM v16 (g_inh >= 0) Reciprocal Socratic Culture & 1.00 GiB NVMe Scaling",
        fontsize=12.5, fontweight="bold", y=0.965,
    )

    xs = np.arange(4)
    xlabels = ["4k", "16k", "65k", "262k\n(1 GiB NVMe)"]

    # --- Panel A: v16_s4_s101 4-Arm A U B Cultural Scaling ---
    ax = axes[0, 0]
    ax.plot(xs, [100 * r["arm1_isolated"]["aub_acc"] for r in s4], "o--", color="#64748b", lw=1.8, ms=6, label="Arm 1: Isolated (AUB ceiling)")
    ax.plot(xs, [100 * r["arm2_monologue"]["aub_acc"] for r in s4], "s-", color="#d97706", lw=1.8, ms=6, label="Arm 2: Monologue (dE=0)")
    ax.plot(xs, [100 * r["arm3_reciprocal_dE0"]["aub_acc"] for r in s4], "^-", color="#059669", lw=2.4, ms=7.5, label="Arm 3: Reciprocal Rehearsal (dE=0)")
    ax.plot(xs, [100 * r["arm4_socratic_verified"]["aub_acc"] for r in s4], "D-", color="#2563eb", lw=2.0, ms=6.5, label="Arm 4: Socratic Verified (dE!=0)")
    ax.plot(xs, [100 * r["teacher_mean"] for r in s4], ":x", color="#94a3b8", lw=1.4, ms=5, label="Single-Clone Teacher Acc (on own 16)")
    ax.annotate(
        "35.9% (+7.8 pp)\n+0.5f > max clone!",
        xy=(3, 100 * s4_262["arm3_reciprocal_dE0"]["aub_acc"]),
        xytext=(1.78, 46.5),
        fontsize=8.2, fontweight="bold", color="#047857",
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#059669", lw=0.8),
    )
    ax.set_title("A. Pure v16 (s4_s101) Cultural Scaling (M=96 ASCII, 0 Weight Copy)")
    ax.set_xticks(xs); ax.set_xticklabels(xlabels)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 64)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel B: Delta(A U B) vs Arm 1 across Genomes at N=65k & N=262k ---
    ax = axes[0, 1]
    g_names = ["v16_s4\n(65k)", "v16_s4\n(262k)", "v16_s1\n(4k)", "v16_s1\n(262k)", "v16_s3\n(65k)", "v16_s3\n(262k)", "v17_H32\n(262k)"]
    picks   = [s4[2], s4[3], s1[0], s1[3], s3[2], s3[3], v17[3]]
    bx = np.arange(len(picks))
    w = 0.25
    ax.bar(bx - w, [r["arm2_monologue"]["delta_aub_vs_arm1_pp"] for r in picks], width=w, color="#f59e0b", label="Arm 2: Monologue")
    ax.bar(bx,     [r["arm3_reciprocal_dE0"]["delta_aub_vs_arm1_pp"] for r in picks], width=w, color="#10b981", label="Arm 3: Recip (dE=0)")
    ax.bar(bx + w, [r["arm4_socratic_verified"]["delta_aub_vs_arm1_pp"] for r in picks], width=w, color="#3b82f6", label="Arm 4: Socratic Ver.")
    ax.axhline(0.0, color="#111827", lw=1.0)
    ax.axhline(-12.5, color="#dc2626", ls="--", lw=1.2, label="IFT-7B Monologue Anchor (-12.5 pp)")
    ax.set_title("B. Net Cumulative Culture Delta(A U B) vs. Arm 1 Isolated")
    ax.set_xticks(bx); ax.set_xticklabels(g_names, fontsize=7.8)
    ax.set_ylabel("Delta(A U B) vs. Isolated (pp)")
    ax.set_ylim(-16.5, 17.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.5)

    # --- Panel C: IFT-8B 50/50 Honest vs. Liar Peer Socratic Defense ---
    ax = axes[1, 0]
    b_labels = [f"{r['label'][4:6]}\n{r['N']//1024}k" for r in rows_8b]
    cx = np.arange(len(rows_8b))
    wc = 0.26
    a2_liar = [100 * r["speakers_on"]["arm2_passive"]["liar_trap"] for r in rows_8b]
    a4_liar = [100 * r["speakers_on"]["arm4_socratic"]["liar_trap"] for r in rows_8b]
    a4_tr   = [100 * r["speakers_on"]["arm4_socratic"]["truth_acc"] for r in rows_8b]
    ax.bar(cx - wc, a2_liar, width=wc, color="#ef4444", alpha=0.85, label="Arm 2 Passive: Liar Trap %")
    ax.bar(cx,      a4_liar, width=wc, color="#f97316", alpha=0.90, label="Arm 4 Socratic: Liar Trap %")
    ax.bar(cx + wc, a4_tr,   width=wc, color="#10b981", alpha=0.90, label="Arm 4 Socratic: Peer Truth %")
    for i, r in enumerate(rows_8b):
        tl2 = r["speakers_on"]["arm2_passive"]["truth_minus_liar_pp"]
        tl4 = r["speakers_on"]["arm4_socratic"]["truth_minus_liar_pp"]
        top_y = max(a2_liar[i], a4_liar[i], a4_tr[i]) + 1.5
        ax.text(i, top_y, f"T-L:\n{tl2:+.0f}->{tl4:+.0f}", ha="center", va="bottom", fontsize=7.2, color="#334155")
    ax.set_title("C. IFT-8B 50/50 Honest vs. Liar Defense (Spk ON, Zero Recency)")
    ax.set_xticks(cx); ax.set_xticklabels(b_labels)
    ax.set_ylabel("Frontier-A Probe Rate (%)")
    ax.set_ylim(0, 56)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    # --- Panel D: 1.00 GiB NVMe Systems Scorecard (Speed & Sub-500ms Fork) ---
    ax = axes[1, 1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l1 = ax.plot(xs, [r["bytes_per_sec"] / 1000.0 for r in s4], "o-", color="#2563eb", lw=2.2, ms=6.5, label="v16_s4 Speed (kB/s)")
    l2 = ax.plot(xs, [r["bytes_per_sec"] / 1000.0 for r in s3], "s--", color="#0891b2", lw=1.8, ms=5.5, label="v16_s3 Speed (kB/s)")
    l3 = ax.plot(xs, [r["bytes_per_sec"] / 1000.0 for r in v17], "d:", color="#7c3aed", lw=1.8, ms=5.5, label="v17_H32 Speed (kB/s)")
    l4 = ax2.bar(xs + 0.16, [r["fork_ms"] for r in s4], width=0.28, color="#f59e0b", alpha=0.45, label="v16_s4 Fork Latency (ms)")
    ax2.axhline(500.0, color="#dc2626", ls="--", lw=1.1)
    ax2.text(0.05, 514.0, "500 ms NVMe Fork SLA", fontsize=7.6, color="#dc2626", fontweight="bold")
    ax2.annotate("229.3 ms\n(1.00 GiB)", xy=(3.14, s4_262["fork_ms"]), xytext=(2.18, 305),
                 fontsize=8.0, fontweight="bold", color="#b45309",
                 arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.1))
    ax.set_title("D. 10-Thread CPU + NVMe Throughput & Connectome Fork Latency")
    ax.set_xticks(xs); ax.set_xticklabels(xlabels)
    ax.set_ylabel("Throughput (kB/s)", color="#1d4ed8")
    ax2.set_ylabel("Connectome Fork Latency (ms)", color="#b45309", labelpad=6)
    ax.set_ylim(0, 26)
    ax2.set_ylim(0, 580)
    ax.grid(axis="y", alpha=0.25)
    handles = l1 + l2 + l3 + [l4]
    labels  = [h.get_label() for h in handles]
    ax.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.99, 0.84), frameon=True, framealpha=0.94, fontsize=7.5)

    fig_path = RES_DIR / "fig_ift8_v16_socratic_culture.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"[Saved] {fig_path.name}")


if __name__ == "__main__":
    main()
