#!/usr/bin/env python3
"""
Consolidate Starship IFT-10 results into `summary_ift10_flight_test.json` and generate
the 4-panel publication figure `fig_ift10_v22_vs_v16_vecsoma.png`.
"""
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IFT10_DIR = Path(__file__).resolve().parents[1]
RES_DIR   = IFT10_DIR / "results"


def load_json(name: str) -> dict:
    return json.loads((RES_DIR / name).read_text())


def paired_delta_stats(v22_map: dict, v16_map: dict, metric: str, seeds=("101", "202", "303")):
    diffs = [float(v22_map[s][metric]) - float(v16_map[s][metric]) for s in seeds]
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n) if n > 1 else 0.0
    return {"mean": round(mean, 6), "se": round(se, 6), "n": n, "values": [round(x, 6) for x in diffs]}


def build_summary():
    g0   = load_json("gate0_ift10.json")
    s10a = load_json("ift10a_vecsoma_wm.json")
    s10b = load_json("ift10b_4char_nvme262k.json")
    demo = load_json("ift10_demo_transcript.json")

    # Compute key paired CRN deltas (v22 - v16)
    p1_deltas = {}
    p2_deltas = {}
    p3_s3_deltas = {}
    p3_s1_deltas = {}
    for nk in ("N4096", "N16384", "N65536"):
        p1_deltas[nk] = {
            m: paired_delta_stats(
                s10a["part1_late_multihop_s3"]["per_seed"]["v22"][nk],
                s10a["part1_late_multihop_s3"]["per_seed"]["v16"][nk], m
            )
            for m in ("acc_1hop", "acc_2hop_late", "postmut_2hl")
        }
        p2_deltas[nk] = {
            m: paired_delta_stats(
                s10a["part2_distractor_wm_s3"]["per_seed"]["v22"][nk],
                s10a["part2_distractor_wm_s3"]["per_seed"]["v16"][nk], m
            )
            for m in ("acc_d0", "acc_d4", "acc_d8")
        }
        p3_s3_deltas[nk] = {
            m: paired_delta_stats(
                s10a["part3_comp2fac_s3"]["per_seed"]["v22"][nk],
                s10a["part3_comp2fac_s3"]["per_seed"]["v16"][nk], m
            )
            for m in ("train_exact", "held_c1", "held_c2", "held_exact")
        }
        p3_s1_deltas[nk] = {
            m: paired_delta_stats(
                s10a["part3_comp2fac_s1"]["per_seed"]["v22"][nk],
                s10a["part3_comp2fac_s1"]["per_seed"]["v16"][nk], m
            )
            for m in ("train_exact", "held_c1", "held_c2", "held_exact")
        }

    nvme_deltas = {
        m: paired_delta_stats(
            s10b["part2_nvme_262k_s3"]["per_seed"]["v22"],
            s10b["part2_nvme_262k_s3"]["per_seed"]["v16"], m
        )
        for m in ("mean_acc_1hop", "ch1_acc_1hop", "ch5_acc_1hop", "actH_ch5", "actH_ratio_ch5_ch1")
    }

    summary = {
        "mission": "Starship IFT-10: Unfiltered 3-Seed Vector-Soma (StreamLM v22 K=4 vs v16 K=1) on M=96 Working Memory, 3/4-Char ASCII & 1.00 GiB NVMe",
        "gate0": g0,
        "ift10a": {
            "meta": s10a["meta"],
            "part1_late_multihop_s3": s10a["part1_late_multihop_s3"],
            "part1_paired_deltas_v22_minus_v16": p1_deltas,
            "part2_distractor_wm_s3": s10a["part2_distractor_wm_s3"],
            "part2_paired_deltas_v22_minus_v16": p2_deltas,
            "part3_comp2fac_s3": s10a["part3_comp2fac_s3"],
            "part3_s3_paired_deltas_v22_minus_v16": p3_s3_deltas,
            "part3_comp2fac_s1": s10a["part3_comp2fac_s1"],
            "part3_s1_paired_deltas_v22_minus_v16": p3_s1_deltas,
        },
        "ift10b": {
            "meta": s10b["meta"],
            "part1_4char_s1": s10b["part1_4char_s1"],
            "part1_4char_s3": s10b["part1_4char_s3"],
            "part2_nvme_262k_s3": s10b["part2_nvme_262k_s3"],
            "part2_nvme_paired_deltas_v22_minus_v16": nvme_deltas,
            "saved_demo_brain": s10b["saved_demo_brain"],
        },
        "cli_demo": demo,
    }
    out_p = RES_DIR / "summary_ift10_flight_test.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_p}")
    return summary


def make_figure(summary: dict):
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6), dpi=180)
    c_v16 = "#5B6C8F"
    c_v22 = "#D95F02"
    c_v22_lt = "#1B9E77"
    c_v16_lt = "#7570B3"

    # ------------------------------------------------------------------
    # Panel A: Reverse-Order Late-Grounded Multi-Hop (1H, 2hL, pm2hL)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    p1 = summary["ift10a"]["part1_late_multihop_s3"]["summary"]
    rungs = ["N4096", "N16384", "N65536"]
    x_lbls = ["4k", "16k", "65k"]
    x = np.arange(len(rungs))
    w = 0.19

    v16_1h = [100 * p1["v16"][n]["acc_1hop"]["mean"] for n in rungs]
    v16_1h_se = [100 * p1["v16"][n]["acc_1hop"]["se"] for n in rungs]
    v22_1h = [100 * p1["v22"][n]["acc_1hop"]["mean"] for n in rungs]
    v22_1h_se = [100 * p1["v22"][n]["acc_1hop"]["se"] for n in rungs]

    v16_pm = [100 * p1["v16"][n]["postmut_2hl"]["mean"] for n in rungs]
    v16_pm_se = [100 * p1["v16"][n]["postmut_2hl"]["se"] for n in rungs]
    v22_pm = [100 * p1["v22"][n]["postmut_2hl"]["mean"] for n in rungs]
    v22_pm_se = [100 * p1["v22"][n]["postmut_2hl"]["se"] for n in rungs]

    b1 = ax.bar(x - 1.5*w, v16_1h, w, yerr=v16_1h_se, capsize=3, color=c_v16, alpha=0.88, label="v16 (K=1) 1-Hop")
    b2 = ax.bar(x - 0.5*w, v22_1h, w, yerr=v22_1h_se, capsize=3, color=c_v22, alpha=0.92, label="v22 (K=4) 1-Hop")
    b3 = ax.bar(x + 0.5*w, v16_pm, w, yerr=v16_pm_se, capsize=3, color=c_v16_lt, alpha=0.85, label="v16 (K=1) pm-2hL")
    b4 = ax.bar(x + 1.5*w, v22_pm, w, yerr=v22_pm_se, capsize=3, color=c_v22_lt, alpha=0.92, label="v22 (K=4) pm-2hL")

    ax.axhline(100.0/96.0, color="#666666", ls="--", lw=1.0, label="Blind chance (1.04%)")
    for bars, vals, ses in [(b2, v22_1h, v22_1h_se), (b4, v22_pm, v22_pm_se)]:
        for rect, val, se in zip(bars, vals, ses):
            ax.text(rect.get_x() + rect.get_width()/2, val + se + 1.3, f"{val:.1f}%",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbls)
    ax.set_ylim(0, 74)
    ax.set_ylabel("Accuracy (%) — Unfiltered 3-Seed Mean ± SE")
    ax.set_title("A. Post-Mutation Reverse-Order Multi-Hop (M=96, s3)")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Distractor-Bridged Working Memory (d={0,4,8}) + Comp 6t c1
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    p2 = summary["ift10a"]["part2_distractor_wm_s3"]["summary"]
    p3s1 = summary["ift10a"]["part3_comp2fac_s1"]["summary"]
    p3s3 = summary["ift10a"]["part3_comp2fac_s3"]["summary"]

    cats = ["Dist d=0\n(s3, 16k)", "Dist d=4\n(s3, 16k)", "Dist d=8\n(s3, 16k)",
            "6t Noun c1\n(s3, 16k)", "6t Noun c1\n(s1, 16k)"]
    xc = np.arange(len(cats))
    wb = 0.34
    v16_m = [
        100 * p2["v16"]["N16384"]["acc_d0"]["mean"],
        100 * p2["v16"]["N16384"]["acc_d4"]["mean"],
        100 * p2["v16"]["N16384"]["acc_d8"]["mean"],
        100 * p3s3["v16"]["N16384"]["held_c1"]["mean"],
        100 * p3s1["v16"]["N16384"]["held_c1"]["mean"],
    ]
    v16_e = [
        100 * p2["v16"]["N16384"]["acc_d0"]["se"],
        100 * p2["v16"]["N16384"]["acc_d4"]["se"],
        100 * p2["v16"]["N16384"]["acc_d8"]["se"],
        100 * p3s3["v16"]["N16384"]["held_c1"]["se"],
        100 * p3s1["v16"]["N16384"]["held_c1"]["se"],
    ]
    v22_m = [
        100 * p2["v22"]["N16384"]["acc_d0"]["mean"],
        100 * p2["v22"]["N16384"]["acc_d4"]["mean"],
        100 * p2["v22"]["N16384"]["acc_d8"]["mean"],
        100 * p3s3["v22"]["N16384"]["held_c1"]["mean"],
        100 * p3s1["v22"]["N16384"]["held_c1"]["mean"],
    ]
    v22_e = [
        100 * p2["v22"]["N16384"]["acc_d0"]["se"],
        100 * p2["v22"]["N16384"]["acc_d4"]["se"],
        100 * p2["v22"]["N16384"]["acc_d8"]["se"],
        100 * p3s3["v22"]["N16384"]["held_c1"]["se"],
        100 * p3s1["v22"]["N16384"]["held_c1"]["se"],
    ]

    r1 = ax.bar(xc - wb/2, v16_m, wb, yerr=v16_e, capsize=3, color=c_v16, alpha=0.88, label="v16 (K=1, 2,008 B)")
    r2 = ax.bar(xc + wb/2, v22_m, wb, yerr=v22_e, capsize=3, color=c_v22, alpha=0.92, label="v22 (K=4, 2,584 B)")
    ax.axhline(100.0/96.0, color="#666666", ls="--", lw=1.0, label="Blind chance (1.04%)")
    for rect, val, se in zip(r1, v16_m, v16_e):
        ax.text(rect.get_x() + rect.get_width()/2, val + se + 1.2, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=7.4, color="#333333")
    for rect, val, se in zip(r2, v22_m, v22_e):
        ax.text(rect.get_x() + rect.get_width()/2, val + se + 1.2, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#9A3E00")

    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 84)
    ax.set_ylabel("Accuracy (%) — Unfiltered 3-Seed Mean ± SE")
    ax.set_title("B. Distractor WM (0 Fake Cues) & 6-Tick Compositional c1")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: L=3 & Unseen L=4 ASCII Words — Per-Seed Reliability vs Peak
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    p4_s1 = summary["ift10b"]["part1_4char_s1"]["per_seed"]
    p4_s3 = summary["ift10b"]["part1_4char_s3"]["per_seed"]
    groups = ["s1 @ 16k\nL=3", "s1 @ 16k\nL=4", "s3 @ 65k\nL=3", "s3 @ 65k\nL=4"]
    xg = np.arange(len(groups))
    wg = 0.34

    def get_3(tbl, fam, nk, k):
        return [100.0 * tbl[fam][nk][s][k] for s in ("101", "202", "303")]

    v16_sets = [
        get_3(p4_s1, "v16", "N16384", "acc_l3"),
        get_3(p4_s1, "v16", "N16384", "acc_l4"),
        get_3(p4_s3, "v16", "N65536", "acc_l3"),
        get_3(p4_s3, "v16", "N65536", "acc_l4"),
    ]
    v22_sets = [
        get_3(p4_s1, "v22", "N16384", "acc_l3"),
        get_3(p4_s1, "v22", "N16384", "acc_l4"),
        get_3(p4_s3, "v22", "N65536", "acc_l3"),
        get_3(p4_s3, "v22", "N65536", "acc_l4"),
    ]
    v16_means = [np.mean(a) for a in v16_sets]
    v22_means = [np.mean(a) for a in v22_sets]

    ax.bar(xg - wg/2, v16_means, wg, color=c_v16, alpha=0.45, edgecolor=c_v16, lw=1.2, label="v16 (K=1) 3-seed mean")
    ax.bar(xg + wg/2, v22_means, wg, color=c_v22, alpha=0.45, edgecolor=c_v22, lw=1.2, label="v22 (K=4) 3-seed mean")

    seed_markers = [("101", "o"), ("202", "s"), ("303", "^")]
    offsets = [-0.07, 0.0, 0.07]
    for gi in range(len(groups)):
        for si, (sd, mk) in enumerate(seed_markers):
            lbl16 = f"seed {sd}" if gi == 0 else None
            ax.scatter(xg[gi] - wg/2 + offsets[si], v16_sets[gi][si], marker=mk, s=42, color="#24324F", zorder=5, label=lbl16)
            ax.scatter(xg[gi] + wg/2 + offsets[si], v22_sets[gi][si], marker=mk, s=42, color="#9A3E00", zorder=5)

    ax.annotate("v16 s101 peak:\n5.49% (4.66Mx)", xy=(3 - wg/2 - 0.07, 5.49), xytext=(1.85, 5.1),
                fontsize=7.7, fontweight="bold", color="#24324F",
                arrowprops=dict(arrowstyle="->", color="#24324F", lw=1.0))
    ax.annotate("v22: 3/3 seeds >0\n(0.14–1.01%, up to 859kx)", xy=(3 + wg/2, 1.01), xytext=(1.68, 3.15),
                fontsize=7.6, fontweight="bold", color="#9A3E00",
                arrowprops=dict(arrowstyle="->", color="#9A3E00", lw=1.0))

    ax.set_xticks(xg)
    ax.set_xticklabels(groups)
    ax.set_ylim(-0.15, 6.4)
    ax.set_ylabel("Full-Word Exact Match (%) — 0 Spinal Writeback")
    ax.set_title("C. M=96 L=3 (1/885k) & Unseen L=4 (1/84.9M) ASCII Words")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: Full N=262,144 (1.00 GiB NVMe) 125k-Byte Stability & Acc
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    nv = summary["ift10b"]["part2_nvme_262k_s3"]["summary"]
    ch_bytes = [c["bytes"] / 1000.0 for c in nv["v22"]["by_chapter"]]

    v16_acc = [100 * c["acc_1hop"]["mean"] for c in nv["v16"]["by_chapter"]]
    v16_acc_se = [100 * c["acc_1hop"]["se"] for c in nv["v16"]["by_chapter"]]
    v22_acc = [100 * c["acc_1hop"]["mean"] for c in nv["v22"]["by_chapter"]]
    v22_acc_se = [100 * c["acc_1hop"]["se"] for c in nv["v22"]["by_chapter"]]

    v16_act = [c["mean_active_hid"]["mean"] for c in nv["v16"]["by_chapter"]]
    v22_act = [c["mean_active_hid"]["mean"] for c in nv["v22"]["by_chapter"]]

    l1 = ax.errorbar(ch_bytes, v16_acc, yerr=v16_acc_se, marker="o", lw=2.0, capsize=3, color=c_v16,
                     label="v16 (K=1) 1-Hop Acc (%)")
    l2 = ax.errorbar(ch_bytes, v22_acc, yerr=v22_acc_se, marker="s", lw=2.2, capsize=3, color=c_v22,
                     label="v22 (K=4) 1-Hop Acc (%)")
    ax.set_xlabel("Cumulative Stream Bytes (kB) — K: 12 -> 60 Facts")
    ax.set_ylabel("Chapter 1-Hop Accuracy (%) — 3-Seed Mean ± SE", color="#222222")
    ax.set_ylim(0, 62)
    ax.set_xticks(ch_bytes)
    ax.set_xticklabels([f"{int(b)}k\n(Ch{i+1})" for i, b in enumerate(ch_bytes)])

    ax2 = ax.twinx()
    ax2.grid(False)
    l3, = ax2.plot(ch_bytes, v16_act, marker="^", ls="--", lw=1.6, color=c_v16_lt,
                   label="v16 actH (Ch5/Ch1=0.44x)")
    l4, = ax2.plot(ch_bytes, v22_act, marker="D", ls="--", lw=1.8, color=c_v22_lt,
                   label="v22 actH (Ch5/Ch1=1.05x)")
    ax2.set_ylabel("Active Cortical Neurons (actH)", color="#1B5E20")
    ax2.set_ylim(0, 56)

    lines = [l1, l2, l3, l4]
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)
    ax.set_title("D. N=262,144 (1.00 GiB NVMe) 125kB Continual & actH Stability")

    fig.suptitle(
        "Starship IFT-10: Unfiltered 3-Seed Vector-Soma (v22 K=4, 2,584 B) vs Scalar-Soma (v16 K=1, 2,008 B) on M=96 ASCII & 1.00 GiB NVMe",
        fontsize=11.8, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig_path = RES_DIR / "fig_ift10_v22_vs_v16_vecsoma.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"Wrote {fig_path}")


if __name__ == "__main__":
    s = build_summary()
    make_figure(s)
