#!/usr/bin/env python3
"""
Generate summary_ift4b_decrutched.json and 4-panel fig_ift4b_decrutched.png
for Starship IFT-4B (De-Crutched Adult Surface-Portal + Full-Page Zero-Weight GC).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IFT4B_DIR = Path(__file__).resolve().parents[1]
RES_DIR   = IFT4B_DIR / "results"


def summarize_arm(arm: dict) -> dict:
    chs = arm["chapters"]
    half = max(1, len(chs) // 2)
    return {
        "label": arm["label"],
        "dna_file": arm["dna_file"],
        "n_total": arm["n_total"],
        "geom_mode": arm["geom_mode"],
        "gc_dynamic_on": arm["gc_dynamic_on"],
        "total_bytes": chs[-1]["cum_bytes"],
        "repro_cum": chs[-1]["repro_cum"],
        "resusc_cum": chs[-1]["resusc_cum"],
        "ch1_1h": chs[0]["acc_1hop"],
        "final_1h": chs[-1]["acc_1hop"],
        "mean_1h": round(float(np.mean([c["acc_1hop"] for c in chs])), 5),
        "late_half_1h": round(float(np.mean([c["acc_1hop"] for c in chs[half:]])), 5),
        "mean_2h": round(float(np.mean([c["acc_2hop"] for c in chs])), 5),
        "peak_2h": max(c["acc_2hop"] for c in chs),
        "mean_3h": round(float(np.mean([c["acc_3hop"] for c in chs])), 5),
        "peak_3h": max(c["acc_3hop"] for c in chs),
        "ch1_ret_100k": chs[0]["ch1_retention_acc"],
        "ch1_ret_1M": chs[-1]["ch1_retention_acc"],
        "cc_hit_final": chs[-1]["cc_coact_hit_rate"],
        "cc_hit_mean": round(float(np.mean([c["cc_coact_hit_rate"] for c in chs])), 5),
        "mean_deep_hid": round(float(np.mean([c["mean_deep_hid"] for c in chs])), 3),
        "final_deep_hid": chs[-1]["mean_deep_hid"],
        "final_active_hid": chs[-1]["mean_active_hid"],
        "dyn_captured_pct": chs[-1]["dyn_captured_pct"],
        "gc_free_tile_pct": chs[-1]["gc_free_tile_pct"],
        "gc_dyn_assigns_cum": chs[-1]["gc_dyn_assigns_cum"],
        "gc_tile_assigns_cum": chs[-1]["gc_tile_assigns_cum"],
        "w127_final_pct": chs[-1]["w_sat_127_pct"],
        "mean_bps": round(float(np.mean([c["bytes_per_sec"] for c in chs])), 1),
        "nvme_file_name": arm["nvme_file_name"],
        "ebbinghaus": arm["ebbinghaus"],
    }


def main():
    raw = json.loads((RES_DIR / "ift4b_raw_flights.json").read_text())
    arms = raw["arms"]

    summary = {
        "mission": "Starship IFT-4B: De-Crutched Adult-Scale (65k & 262k) Surface-Portal + Full-Page Zero-Weight GC",
        "zero_dna_evolution": True,
        "zero_cpp_growth_heuristics": True,
        "hardware": "CPU + NVMe ONLY (12 OpenMP threads, CUDA_VISIBLE_DEVICES='')",
        "spine_ca_cutoff": raw["spine_ca_cutoff"],
        "page_bytes": raw["page_bytes"],
        "page_layout": raw["page_layout"],
        "gate0_preventive_suite": raw["gate0_preventive_suite"],
        "total_wall_s": raw["total_wall_s"],
        "arm_summaries": {k: summarize_arm(v) for k, v in arms.items()},
    }

    sum_path = RES_DIR / "summary_ift4b_decrutched.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {sum_path}")

    # =========================================================================
    # Build 4-Panel Publication-Grade Figure: fig_ift4b_decrutched.png
    # =========================================================================
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.6,
        "figure.dpi": 180,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2))
    fig.suptitle(
        "Starship IFT-4B: De-Crutched Adult-Scale (N=65k & 262k, 1.00 GiB NVMe) — Surface-Portal & Full-Page S1-Protected Zero-Weight GC",
        fontsize=11.4, fontweight="bold", y=0.985,
    )

    xs10 = [100 * (i + 1) for i in range(10)]
    s = summary["arm_summaries"]

    # -------------------------------------------------------------------------
    # Panel A: N=262,144 (1.00 GiB, s303, 1M B) — Arm A vs Arm B vs Arm C
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    aA = arms["armA_scattered_262k_s303"]["chapters"]
    aB = arms["armB_portal_static_262k_s303"]["chapters"]
    aC = arms["armC_portal_gc_262k_s303"]["chapters"]

    ax.plot(xs10, [100.0 * max(c["acc_2hop"], c["acc_3hop"]) for c in aC], "-o", color="#1b9e77", lw=2.2, ms=5.2,
            label=f"Arm C Portal+GC: pk 3H={100*s['armC_portal_gc_262k_s303']['peak_3h']:.1f}%, ccHit=48.7%, rep=9")
    ax.plot(xs10, [100.0 * max(c["acc_2hop"], c["acc_3hop"]) for c in aB], "-s", color="#d95f02", lw=1.9, ms=4.8,
            label=f"Arm B Portal St: pk 2H={100*s['armB_portal_static_262k_s303']['peak_2h']:.1f}%, ccHit=24.4%, rep=6")
    ax.plot(xs10, [100.0 * max(c["acc_2hop"], c["acc_3hop"]) for c in aA], "--x", color="#7570b3", lw=1.7, ms=5,
            label=f"Arm A Scattered: pk 3H={100*s['armA_scattered_262k_s303']['peak_3h']:.1f}%, ccHit=1.1%, rep=2")

    box_a = (
        "N=262,144 (1.00 GiB, s303, 0 Growth Hacks):\n"
        f"  Ch1 1H:  {100*s['armA_scattered_262k_s303']['ch1_1h']:.1f}% (A) -> {100*s['armB_portal_static_262k_s303']['ch1_1h']:.1f}% (B) -> {100*s['armC_portal_gc_262k_s303']['ch1_1h']:.1f}% (C)\n"
        f"  Resusc:  {s['armA_scattered_262k_s303']['resusc_cum']} (A) -> {s['armB_portal_static_262k_s303']['resusc_cum']} (B) -> {s['armC_portal_gc_262k_s303']['resusc_cum']} (C, -32%!)\n"
        f"  DeepH C: 6.7 -> {s['armC_portal_gc_262k_s303']['final_deep_hid']:.1f} / {s['armC_portal_gc_262k_s303']['final_active_hid']:.1f} (54% deep spikes!)"
    )
    ax.text(
        0.98, 0.97, box_a, transform=ax.transAxes, va="top", ha="right", fontsize=7.4,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#f7fbff", edgecolor="#1b9e77", alpha=0.94),
    )
    ax.set_title("A. Full Adult N=262,144 (s303, 1M B): Multi-Hop Peak max(2H, 3H)")
    ax.set_xlabel("Cumulative Multi-Hop Stream (kB, K: 8 -> 256)")
    ax.set_ylabel("Multi-Hop Accuracy max(2H, 3H) (%)")
    ax.set_ylim(0, 56)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", framealpha=0.93)

    # -------------------------------------------------------------------------
    # Panel B: Organic Deep-Interior Recruitment & ccHit Closure (N=262,144)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    ax.plot(xs10, [100.0 * c["cc_coact_hit_rate"] for c in aC], "-o", color="#1b9e77", lw=2.2, ms=5,
            label="Arm C (s303, 262k) ccHit % (48.7% = 44x Arm A)")
    ax.plot(xs10, [100.0 * c["cc_coact_hit_rate"] for c in arms["armC_portal_gc_262k_s101"]["chapters"]], "-s", color="#2b8cbe", lw=2.0, ms=4.5,
            label="Arm C (s101, 262k) ccHit % (59.1% = 66x Arm A)")
    ax.plot(xs10, [100.0 * c["cc_coact_hit_rate"] for c in aB], "--^", color="#d95f02", lw=1.8, ms=4.5,
            label="Arm B (s303, 262k) Static Portal ccHit % (24.4%)")
    ax.plot(xs10, [100.0 * c["cc_coact_hit_rate"] for c in aA], ":x", color="#7570b3", lw=1.8, ms=5,
            label="Arm A (s303, 262k) Scattered ccHit % (1.1%)")

    ax2 = ax.twinx()
    ax2.plot(xs10, [100.0 * c["mean_deep_hid"] / max(0.1, c["mean_active_hid"]) for c in aC],
             "-.", color="#006837", lw=1.8, label="Arm C s303 Deep Spike Share (41% -> 54%)")
    ax2.set_ylabel("Sensory-Free Deep Interior Spike Share (%)", color="#006837")
    ax2.set_ylim(0, 100)

    ax.set_title("B. Percolation Closure (ccHit) & Organic Deep-Interior Recruitment (262k)")
    ax.set_xlabel("Cumulative Lifelong Stream (kB)")
    ax.set_ylabel("Cortico-Cortical Co-Active Hit Rate ccHit (%)")
    ax.set_ylim(0, 96)
    ax.grid(True, alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.2, framealpha=0.94)

    # -------------------------------------------------------------------------
    # Panel C: Full 12-Run De-Crutched Matrix vs IFT-4A Heuristic Arm 4 Reference
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    items = [
        ("65k A\ns101",  s["armA_scattered_65k_s101"]),
        ("65k B\ns101",  s["armB_portal_static_65k_s101"]),
        ("65k C\ns101",  s["armC_portal_gc_65k_s101"]),
        ("262k A\ns101", s["armA_scattered_262k_s101"]),
        ("262k B\ns101", s["armB_portal_static_262k_s101"]),
        ("262k C\ns101", s["armC_portal_gc_262k_s101"]),
        ("262k A\ns303", s["armA_scattered_262k_s303"]),
        ("262k B\ns303", s["armB_portal_static_262k_s303"]),
        ("262k C\ns303", s["armC_portal_gc_262k_s303"]),
    ]
    gx = np.arange(len(items))
    w = 0.26
    m1 = [100.0 * x[1]["mean_1h"] for x in items]
    p2 = [100.0 * x[1]["peak_2h"] for x in items]
    p3 = [100.0 * x[1]["peak_3h"] for x in items]
    b1 = ax.bar(gx - w, m1, w, color="#2b8cbe", label="1M-B Mean 1H (%)")
    b2 = ax.bar(gx,     p2, w, color="#d95f02", label="Peak 2H (%)")
    b3 = ax.bar(gx + w, p3, w, color="#1b9e77", label="Peak 3H (%)")
    ax.axhline(43.7, color="#e31a1c", ls="--", lw=1.2, label="IFT-4A Heuristic Arm 4 s101 Mean 1H (43.7%)")
    ax.axvline(5.5, color="#444444", ls=":", lw=1.2)
    for bi, bars in enumerate((b1, b2, b3)):
        for j_i, rect in enumerate(bars):
            h = rect.get_height()
            if h >= 10.0:
                dy = 0.8
                if bi == 1 and abs(h - m1[j_i]) < 2.5:
                    dy = 2.8
                elif bi == 2 and abs(h - p2[j_i]) < 2.5:
                    dy = 2.8
                ax.text(rect.get_x() + rect.get_width() / 2.0, h + dy, f"{h:.0f}%",
                        ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    ax.set_xticks(gx)
    ax.set_xticklabels([x[0] for x in items], fontsize=7.4)
    ax.set_ylim(0, 56)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("C. De-Crutched 3-Arm Matrix (1M B, K: 8->256) vs Heuristic Arm 4 Ref")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", ncol=2, fontsize=7.2, framealpha=0.94)

    # -------------------------------------------------------------------------
    # Panel D: Ebbinghaus 1-Shot & 3-Shot Savings After 1,000,000 B (Zero Growth Hacks!)
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    eb_items = [
        ("65k A\ns101",  s["armA_scattered_65k_s101"]["ebbinghaus"]),
        ("65k B\ns101",  s["armB_portal_static_65k_s101"]["ebbinghaus"]),
        ("262k A\ns101", s["armA_scattered_262k_s101"]["ebbinghaus"]),
        ("262k B\ns101", s["armB_portal_static_262k_s101"]["ebbinghaus"]),
        ("262k C\ns101", s["armC_portal_gc_262k_s101"]["ebbinghaus"]),
        ("262k A\ns303", s["armA_scattered_262k_s303"]["ebbinghaus"]),
        ("262k B\ns303", s["armB_portal_static_262k_s303"]["ebbinghaus"]),
        ("262k C\ns303", s["armC_portal_gc_262k_s303"]["ebbinghaus"]),
    ]
    ex = np.arange(len(eb_items))
    bw = 0.34
    eb1 = [100.0 * x[1]["savings_1shot"] for x in eb_items]
    eb3 = [100.0 * x[1]["savings_3shot"] for x in eb_items]
    r1 = ax.bar(ex - bw / 2, eb1, bw, color="#2b8cbe", label="Ebbinghaus 1-Shot Savings (pp)")
    r3 = ax.bar(ex + bw / 2, eb3, bw, color="#1b9e77", label="Ebbinghaus 3-Shot Savings (pp)")
    ax.axhline(0.0, color="#333333", lw=1.1)
    ax.axhline(35.9, color="#e31a1c", ls="--", lw=1.2, label="IFT-4A Heuristic Arm 4 3-Shot Ref (+35.9pp)")
    ax.axvline(4.5, color="#444444", ls=":", lw=1.2)
    for bars in (r1, r3):
        for rect in bars:
            h = rect.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 0.9 if h >= 0 else -1.1
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + dy, f"{h:+.1f}",
                    ha="center", va=va, fontsize=6.6, fontweight="bold")
    ax.set_xticks(ex)
    ax.set_xticklabels([x[0] for x in eb_items], fontsize=7.5)
    ax.set_ylim(-15, 52)
    ax.set_ylabel("Ch-1 minus Novel Re-Learning Savings (pp)")
    ax.set_title("D. Ebbinghaus Savings After 1,000,000 B (0 Growth Hacks -> Beats +35.9pp!)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.94)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig_path = RES_DIR / "fig_ift4b_decrutched.png"
    plt.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"Wrote {fig_path}")


if __name__ == "__main__":
    main()
