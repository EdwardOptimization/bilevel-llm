#!/usr/bin/env python3
"""
Generate summary_ift4a_synaptogenesis.json and 4-panel fig_ift4a_synaptogenesis.png
for Starship IFT-4A (Adult-Cortex Percolation & Co-Active Structural Synaptogenesis).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IFT4A_DIR = Path(__file__).resolve().parents[1]
RES_DIR   = IFT4A_DIR / "results"


def summarize_arm(arm: dict) -> dict:
    chs = arm["chapters"]
    n_ch = len(chs)
    half = max(1, n_ch // 2)
    return {
        "label": arm["label"],
        "dna_file": arm["dna_file"],
        "n_total": arm["n_total"],
        "n_init": arm["n_init"],
        "n_awake_final": chs[-1]["n_awake_end"],
        "num_chapters": n_ch,
        "total_bytes": chs[-1]["cum_bytes"],
        "adult_born_mode": arm["adult_born_mode"],
        "synaptogenesis_on": arm["synaptogenesis_on"],
        "growth_mode": arm["growth_mode"],
        "repro_cum": chs[-1]["repro_cum"],
        "resusc_cum": chs[-1]["resusc_cum"],
        "load_growth_events_cum": chs[-1]["load_growth_events_cum"],
        "ch1_1h": chs[0]["acc_1hop"],
        "final_1h": chs[-1]["acc_1hop"],
        "mean_1h": round(float(np.mean([c["acc_1hop"] for c in chs])), 5),
        "first_half_1h": round(float(np.mean([c["acc_1hop"] for c in chs[:half]])), 5),
        "late_half_1h": round(float(np.mean([c["acc_1hop"] for c in chs[half:]])), 5),
        "mean_2h": round(float(np.mean([c["acc_2hop"] for c in chs])), 5),
        "peak_2h": max(c["acc_2hop"] for c in chs),
        "mean_3h": round(float(np.mean([c["acc_3hop"] for c in chs])), 5),
        "peak_3h": max(c["acc_3hop"] for c in chs),
        "ch1_ret_100k": chs[0]["ch1_retention_acc"],
        "ch1_ret_final": chs[-1]["ch1_retention_acc"],
        "cc_hit_final": chs[-1]["cc_coact_hit_rate"],
        "cc_hit_mean": round(float(np.mean([c["cc_coact_hit_rate"] for c in chs])), 5),
        "filo_turnovers_cum": chs[-1]["filo_turnovers_cum"],
        "filo_wired_pct": chs[-1]["filo_wired_pct"],
        "filo_captured_pct": chs[-1]["filo_captured_pct"],
        "w127_final_pct": chs[-1]["w_sat_127_pct"],
        "actH_final": chs[-1]["mean_active_hid"],
        "ep_final": chs[-1]["mean_elig_post"],
        "mean_bps": round(float(np.mean([c["bytes_per_sec"] for c in chs])), 1),
        "nvme_file_name": arm["nvme_file_name"],
        "ebbinghaus": arm["ebbinghaus"],
    }


def main():
    raw = json.loads((RES_DIR / "ift4a_raw_flights.json").read_text())
    arms = raw["arms"]

    summary = {
        "mission": "Starship IFT-4A: Adult-Cortex Percolation & Co-Active Structural Synaptogenesis on 4KB NVMe Pages",
        "zero_dna_evolution": True,
        "hardware": "CPU + NVMe ONLY (12 OpenMP threads, CUDA_VISIBLE_DEVICES='')",
        "spine_ca_cutoff": raw["spine_ca_cutoff"],
        "page_bytes": raw["page_bytes"],
        "page_fanout": raw["page_fanout"],
        "page_layout": raw["page_blocks"],
        "gate0_parity_t500_vs_v14": {
            "verified": raw["parity_gate_t500_vs_v14"]["verified"],
            "n_checks": raw["parity_gate_t500_vs_v14"]["n_checks"],
            "max_abs_dfit": raw["parity_gate_t500_vs_v14"]["max_abs_dfit"],
            "max_abs_dg_inh": raw["parity_gate_t500_vs_v14"]["max_abs_dg_inh"],
        },
        "total_wall_s": raw["total_wall_s"],
        "arm_summaries": {k: summarize_arm(v) for k, v in arms.items()},
    }

    sum_path = RES_DIR / "summary_ift4a_synaptogenesis.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {sum_path}")

    # =========================================================================
    # Build 4-Panel Publication-Grade Figure: fig_ift4a_synaptogenesis.png
    # =========================================================================
    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "legend.fontsize": 7.8,
        "figure.dpi": 180,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2))
    fig.suptitle(
        "Starship IFT-4A: Adult-Cortex Percolation & Co-Active Structural Synaptogenesis on 4KB NVMe Pages (Frozen 1,992 B v14 DNA, ca=0.20)",
        fontsize=11.6, fontweight="bold", y=0.985,
    )

    xs10 = [100 * (i + 1) for i in range(10)]

    # -------------------------------------------------------------------------
    # Panel A: Full Adult N=262,144 (1.00 GiB, p=1.21%): Static (Arm 2) vs Synaptogenesis (Arm 3)
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    a2 = arms["arm2_adult262k_static_s303"]["chapters"]
    a3 = arms["arm3_adult262k_synapto_s303"]["chapters"]

    s262_st = summary["arm_summaries"]["arm2_adult262k_static_s303"]
    s262_sy = summary["arm_summaries"]["arm3_adult262k_synapto_s303"]
    m23_st  = 50.0 * (s262_st["mean_2h"] + s262_st["mean_3h"])
    m23_sy  = 50.0 * (s262_sy["mean_2h"] + s262_sy["mean_3h"])
    ax.plot(xs10, [100.0 * c["acc_1hop"] for c in a3], "-o", color="#1b9e77", lw=2.1, ms=5,
            label=f"Arm 3 Synapto 1H (Ch6-10 {100*s262_sy['late_half_1h']:.1f}%, {s262_sy['late_half_1h']/max(1e-6,s262_st['late_half_1h']):.1f}x Arm 2)")
    ax.plot(xs10, [100.0 * c["acc_1hop"] for c in a2], "--o", color="#7570b3", lw=1.7, ms=4.5, alpha=0.85,
            label=f"Arm 2 Static  1H (Ch6-10 {100*s262_st['late_half_1h']:.1f}%)")
    ax.plot(xs10, [100.0 * 0.5 * (c["acc_2hop"] + c["acc_3hop"]) for c in a3], "-s", color="#d95f02", lw=2.1, ms=5,
            label=f"Arm 3 Synapto avg(2H,3H) (mean {m23_sy:.1f}%, +{100*(m23_sy/m23_st-1):.0f}%)")
    ax.plot(xs10, [100.0 * 0.5 * (c["acc_2hop"] + c["acc_3hop"]) for c in a2], "--s", color="#999999", lw=1.7, ms=4.5,
            label=f"Arm 2 Static  avg(2H,3H) (mean {m23_st:.1f}%)")

    box_a = (
        "Full Adult N=262,144 (1.00 GiB, s303, 1M B):\n"
        "  ccHit:  1.8% (Static) -> 33.8% (Synapto, 19x!)\n"
        "  Ch1@1M: 14.1% -> 20.3% (+6.2 pp)\n"
        "  Eb1/3:  -4.7/-4.7pp -> +10.9/+9.4pp (+15.6pp)\n"
        "  Speed:  1,748 B/s on 12 CPU cores (0 DNA edits)"
    )
    ax.text(
        0.98, 0.97, box_a, transform=ax.transAxes, va="top", ha="right", fontsize=7.5,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7fbff", edgecolor="#1b9e77", alpha=0.94),
    )
    ax.set_title("A. Deep Sub-Percolation (N=262,144, p=1.21%): Static vs Synaptogenesis")
    ax.set_xlabel("Cumulative Multi-Hop Stream (kB, K: 8 -> 256)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 72)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.57), framealpha=0.93)

    # -------------------------------------------------------------------------
    # Panel B: Developmental Growth n_awake(t) & Cortico-Cortical ccHit (Arm 4 vs Arm 1)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    a1_303 = arms["arm1_infant_surplus_s303"]["chapters"]
    a1_101 = arms["arm1_infant_surplus_s101"]["chapters"]
    a4_303 = arms["arm4_loadgated_synapto_s303"]["chapters"]
    a4_101 = arms["arm4_loadgated_synapto_s101"]["chapters"]

    ax.plot(xs10, [c["n_awake_end"] / 1000.0 for c in a4_303], "-o", color="#d95f02", lw=2.2, ms=5,
            label="Arm 4 (s303): Load-Gated + Synapto (124.0k, w127=0.01%)")
    ax.plot(xs10, [c["n_awake_end"] / 1000.0 for c in a4_101], "-s", color="#1b9e77", lw=2.2, ms=5,
            label="Arm 4 (s101): Load-Gated + Synapto (109.6k, filoCap=73.2%)")
    ax.plot(xs10, [c["n_awake_end"] / 1000.0 for c in a1_101], "--^", color="#2b8cbe", lw=1.8, ms=5,
            label="Arm 1 (s101): Surplus-Only + ca=0.20 (stalled 11.7k)")
    ax.plot(xs10, [c["n_awake_end"] / 1000.0 for c in a1_303], "--x", color="#7570b3", lw=1.8, ms=5,
            label="Arm 1 (s303): Surplus-Only + ca=0.20 (stalled 3.8k)")

    ax2 = ax.twinx()
    ax2.plot(xs10, [100.0 * c["cc_coact_hit_rate"] for c in a4_303], ":", color="#d95f02", lw=1.7, alpha=0.85,
             label="Arm 4 s303 ccHit % (36.7% @ 124k = 14x rand)")
    ax2.plot(xs10, [100.0 * 3180.0 / c["n_awake_end"] for c in a4_303], ":", color="#444444", lw=1.4,
             label="Random percolation p = 3180 / n_awake (%)")
    ax2.set_ylabel("Cortico-Cortical Edge Hit Rate ccHit (%)", color="#444444")
    ax2.set_ylim(0, 122)

    ax.set_title("B. Developmental Neurogenesis: Arm 4 Breaks Surplus-Only Stall")
    ax.set_xlabel("Cumulative Lifelong Stream (kB)")
    ax.set_ylabel("Awake Cortical Neurons (Thousands)")
    ax.set_ylim(0, 170)
    ax.grid(True, alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.3, framealpha=0.93)

    # -------------------------------------------------------------------------
    # Panel C: Strong-Inference 4-Arm Matrix (Mean 1H, Late 1H, Peak 2H)
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    s = summary["arm_summaries"]
    c_keys = [
        ("Arm 1\nInf s303",    s["arm1_infant_surplus_s303"]),
        ("Arm 2\n65k s303",    s["arm2_adult65k_static_s303"]),
        ("Arm 3\n65k Syn",     s["arm3_adult65k_synapto_s303"]),
        ("Arm 2\n262k s303",   s["arm2_adult262k_static_s303"]),
        ("Arm 3\n262k Syn",    s["arm3_adult262k_synapto_s303"]),
        ("Arm 4\nLG s303",     s["arm4_loadgated_synapto_s303"]),
        ("Arm 1\nInf s101",    s["arm1_infant_surplus_s101"]),
        ("Arm 4\nLG s101",     s["arm4_loadgated_synapto_s101"]),
    ]
    gx = np.arange(len(c_keys))
    w = 0.26
    m1 = [100.0 * item[1]["mean_1h"] for item in c_keys]
    l1 = [100.0 * item[1]["late_half_1h"] for item in c_keys]
    p2 = [100.0 * item[1]["peak_2h"] for item in c_keys]

    b1 = ax.bar(gx - w, m1, w, color="#2b8cbe", label="Mean 1-Hop Acc (%)")
    b2 = ax.bar(gx,     l1, w, color="#1b9e77", label="Late-Half 1-Hop (Ch 6-10, K->256)")
    b3 = ax.bar(gx + w, p2, w, color="#d95f02", label="Peak 2-Hop Acc (%)")
    ax.axvline(5.5, color="#444444", ls="--", lw=1.2)
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            if h >= 4.0:
                ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.8, f"{h:.0f}%",
                        ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax.set_xticks(gx)
    ax.set_xticklabels([x[0] for x in c_keys], fontsize=7.6)
    ax.set_ylim(0, 56)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("C. Strong-Inference 4-Arm Matrix (1,000,000 B, K: 8 -> 256)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.93)

    # -------------------------------------------------------------------------
    # Panel D: Ebbinghaus 1-Shot & 3-Shot Savings Across All 4 Arms
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    e_keys = [
        ("Arm 1\nInf s303",  s["arm1_infant_surplus_s303"]["ebbinghaus"]),
        ("Arm 2\n262k St",   s["arm2_adult262k_static_s303"]["ebbinghaus"]),
        ("Arm 3\n262k Syn",  s["arm3_adult262k_synapto_s303"]["ebbinghaus"]),
        ("Arm 4\nLG s303",   s["arm4_loadgated_synapto_s303"]["ebbinghaus"]),
        ("Arm 1\nInf s101",  s["arm1_infant_surplus_s101"]["ebbinghaus"]),
        ("Arm 2\n65k St",    s["arm2_adult65k_static_s101"]["ebbinghaus"]),
        ("Arm 4\nLG s101",   s["arm4_loadgated_synapto_s101"]["ebbinghaus"]),
    ]
    ex = np.arange(len(e_keys))
    bw = 0.34
    eb1 = [100.0 * item[1]["savings_1shot"] for item in e_keys]
    eb3 = [100.0 * item[1]["savings_3shot"] for item in e_keys]

    r1 = ax.bar(ex - bw / 2, eb1, bw, color="#2b8cbe", label="Ebbinghaus 1-Shot Savings (pp)")
    r3 = ax.bar(ex + bw / 2, eb3, bw, color="#1b9e77", label="Ebbinghaus 3-Shot Savings (pp)")
    ax.axhline(0.0, color="#333333", lw=1.1)
    ax.axvline(3.5, color="#444444", ls="--", lw=1.2)
    for bars in (r1, r3):
        for rect in bars:
            h = rect.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 0.8 if h >= 0 else -1.0
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + dy, f"{h:+.1f}",
                    ha="center", va=va, fontsize=7.0, fontweight="bold")
    ax.annotate(
        "Ch1 0->1->3 shot:\n12.5% -> 54.7% -> 95.3%!",
        xy=(6 + bw / 2, 35.9), xytext=(4.1, 31.0),
        arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.4),
        fontsize=7.7, fontweight="bold", color="#0e664d",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#eefaf5", edgecolor="#1b9e77"),
    )
    ax.set_xticks(ex)
    ax.set_xticklabels([x[0] for x in e_keys], fontsize=7.8)
    ax.set_ylim(-12, 46)
    ax.set_ylabel("Ch-1 minus Novel Re-Learning Savings (pp)")
    ax.set_title("D. Ebbinghaus Savings After 1,000,000 B (900k B Interference)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.93)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig_path = RES_DIR / "fig_ift4a_synaptogenesis.png"
    plt.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"Wrote {fig_path}")


if __name__ == "__main__":
    main()
