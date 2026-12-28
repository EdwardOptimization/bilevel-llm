#!/usr/bin/env python3
"""
Consolidate Starship IFT-12 results into `summary_ift12_flight_test.json` and generate
the 4-panel publication figure `fig_ift12_v23_nvme_scaling.png`.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IFT12_DIR = Path(__file__).resolve().parents[1]
RES_DIR   = IFT12_DIR / "results"


def load_json(name: str) -> dict:
    return json.loads((RES_DIR / name).read_text())


def build_summary() -> dict:
    g0   = load_json("gate0_ift12.json")
    s12a = load_json("ift12a_nvme_scaling.json")
    s12b = load_json("ift12b_m96_cognitive.json")
    demo = load_json("ift12_demo_transcript.json")
    summary = {
        "mission": "Starship IFT-12: Pure 256x OOD Scaling-Law Extrapolation Audit (StreamLM v23 vs v22 vs v16 on M=96 Printable ASCII & 1.00 GiB NVMe)",
        "gate0": g0,
        "ift12a_nvme_scaling": s12a,
        "ift12b_m96_cognitive": s12b,
        "cli_demo_v23": demo,
    }
    out_p = RES_DIR / "summary_ift12_flight_test.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_p}")
    return summary


def make_figure(summary: dict):
    plt.rcParams.update({
        "font.size": 9.3, "axes.titlesize": 10.3, "axes.titleweight": "bold",
        "axes.labelsize": 9.2, "legend.fontsize": 7.9, "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4, "figure.facecolor": "white", "axes.grid": True, "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6), dpi=180)
    c_v16 = "#5B6C8F"
    c_v22 = "#D95F02"
    c_v23 = "#1B9E77"
    rungs4 = ["N4096", "N16384", "N65536", "N262144"]
    rungs3 = ["N4096", "N16384", "N65536"]

    # Panel A: 4k -> 262k (1.00 GiB NVMe) 125kB Continual Learning Scaling Slope (Mean 1H)
    ax = axes[0, 0]
    sc = summary["ift12a_nvme_scaling"]["s3_scaling"]["summary"]
    x4 = np.arange(4)
    for fam, col, mk, lbl in [("v16", c_v16, "o", "v16 (K=1, 2,008 B)"), ("v22", c_v22, "s", "v22 (K=4, N={256})"), ("v23", c_v23, "^", "v23 (K=4, N={256,1024})")]:
        ys = [100 * sc[fam][n]["mean_acc_1hop"]["mean"] for n in rungs4]
        es = [100 * sc[fam][n]["mean_acc_1hop"]["se"] for n in rungs4]
        ax.errorbar(x4, ys, yerr=es, marker=mk, lw=2.1, capsize=3.2, color=col, label=lbl)
    ax.set_xticks(x4)
    ax.set_xticklabels(["4k", "16k", "65k", "262k\n(1 GiB NVMe)"])
    ax.set_ylim(0, 52)
    ax.set_ylabel("125kB Mean 1-Hop Acc (%) — 3-Seed Mean ± SE")
    ax.set_title("A. 125kB M=96 Continual Scaling Slope (4k -> 262k NVMe, s3)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: N=262,144 (1.00 GiB NVMe) Trade-off: Ch5 Acc, actH Stability & Steady g_inh
    ax = axes[0, 1]
    x3 = np.arange(3)
    w = 0.25
    fams = ["v16", "v22", "v23"]
    ch5_m = [100 * sc[f]["N262144"]["ch5_acc_1hop"]["mean"] for f in fams]
    ch5_e = [100 * sc[f]["N262144"]["ch5_acc_1hop"]["se"] for f in fams]
    act_r = [sc[f]["N262144"]["actH_ratio_ch5_ch1"]["mean"] for f in fams]
    act_e = [sc[f]["N262144"]["actH_ratio_ch5_ch1"]["se"] for f in fams]
    g_m   = [sc[f]["N262144"]["g_inh_ch5"]["mean"] for f in fams]

    b1 = ax.bar(x3 - w, ch5_m, w, yerr=ch5_e, capsize=3, color=[c_v16, c_v22, c_v23], alpha=0.88, label="Ch5 1-Hop Acc (%)")
    for rect, val, se in zip(b1, ch5_m, ch5_e):
        ax.text(rect.get_x() + rect.get_width()/2, val + se + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x3)
    ax.set_xticklabels(["v16 (K=1)", "v22 (K=4)", "v23 (K=4)"])
    ax.set_ylim(0, 58)
    ax.set_ylabel("Ch5 (100k–125kB) 1-Hop Acc (%)")

    ax2 = ax.twinx()
    ax2.grid(False)
    b2 = ax2.bar(x3,     act_r, w, yerr=act_e, capsize=3, color="#66A61E", alpha=0.78, label="actH Ch5/Ch1 Ratio (x)")
    b3 = ax2.bar(x3 + w, g_m,   w, color="#7570B3", alpha=0.82, label="Ch5 Steady g_inh")
    ax2.axhline(1.0, color="#1B5E20", ls="--", lw=0.9)
    for rect, val in zip(b3, g_m):
        ax2.text(rect.get_x() + rect.get_width()/2, val + 0.04, f"g={val:.2f}", ha="center", va="bottom", fontsize=7.5, color="#4A428A", fontweight="bold")
    ax2.set_ylabel("actH Ratio (x) / Steady g_inh")
    ax2.set_ylim(0, 1.95)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)
    ax.set_title("B. N=262,144 (1.00 GiB NVMe): Ch5 Acc, Non-Senescence & g_inh")

    # Panel C: Where v23 Wins — 6-Tick Comp2Fac held_exact & Unseen L=4 (s1) @ 16k
    ax = axes[1, 0]
    b12 = summary["ift12b_m96_cognitive"]
    cats = ["Comp s3 @16k\nheld_exact (%)", "Comp s3 @65k\nheld_exact (%)", "Comp s1 @16k\nheld_exact (%)", "Unseen L=4 s1\n@16k (%)"]
    xc = np.arange(len(cats))
    wc = 0.25

    def get_ms(tbl_key, fam, nk, met):
        d = b12[tbl_key]["summary"][fam][nk][met]
        return 100.0 * d["mean"], 100.0 * d["se"]

    for fi, (fam, col) in enumerate([("v16", c_v16), ("v22", c_v22), ("v23", c_v23)]):
        ms, es = zip(
            get_ms("b2b_comp2fac_s3", fam, "N16384", "held_exact"),
            get_ms("b2b_comp2fac_s3", fam, "N65536", "held_exact"),
            get_ms("b2b_comp2fac_s1", fam, "N16384", "held_exact"),
            get_ms("b2a_4char_s1",    fam, "N16384", "acc_l4"),
        )
        bars = ax.bar(xc + (fi - 1) * wc, ms, wc, yerr=es, capsize=2.8, color=col, alpha=0.90, label=fam)
        if fam == "v23":
            for rect, val, se in zip(bars, ms, es):
                ax.text(rect.get_x() + rect.get_width()/2, val + se + 0.08, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F6B50")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 2.75)
    ax.set_ylabel("Exact Match (%) — 3-Seed Mean ± SE")
    ax.set_title("C. Where v23 Leads: 6-Tick Compositional & Unseen L=4 Words")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel D: M=96 Multi-Hop pm-2hL (@16k), 1st-Shot dSwap (@65k) & Closed-Loop Lift (@65k)
    ax = axes[1, 1]
    cats_d = ["pm-2hL\n@16k (%)", "1st-Shot 2hF\ndSwap @65k (pp)", "Closed-Loop\nBoth @65k (%)", "Closed-Loop\nLift @65k (pp)"]
    xd = np.arange(len(cats_d))
    for fi, (fam, col) in enumerate([("v16", c_v16), ("v22", c_v22), ("v23", c_v23)]):
        v_pm, e_pm = 100 * b12["b1a_late_multihop_s3"]["summary"][fam]["N16384"]["postmut_2hl"]["mean"], 100 * b12["b1a_late_multihop_s3"]["summary"][fam]["N16384"]["postmut_2hl"]["se"]
        v_ds, e_ds = 100 * b12["b1b_firstshot_edgeswap_m96_s3"]["summary"]["2hF"][fam]["N65536"]["delta_swap"]["mean"], 100 * b12["b1b_firstshot_edgeswap_m96_s3"]["summary"]["2hF"][fam]["N65536"]["delta_swap"]["se"]
        v_cl, e_cl = 100 * b12["b3_closed_loop_grounded_m96_s3"]["summary"][fam]["N65536"]["closed_inspect_and_harvest"]["mean"], 100 * b12["b3_closed_loop_grounded_m96_s3"]["summary"][fam]["N65536"]["closed_inspect_and_harvest"]["se"]
        v_lf, e_lf = 100 * b12["b3_closed_loop_grounded_m96_s3"]["summary"][fam]["N65536"]["agency_lift"]["mean"], 100 * b12["b3_closed_loop_grounded_m96_s3"]["summary"][fam]["N65536"]["agency_lift"]["se"]
        ms = [v_pm, v_ds, v_cl, v_lf]
        es = [e_pm, e_ds, e_cl, e_lf]
        ax.bar(xd + (fi - 1) * wc, ms, wc, yerr=es, capsize=2.8, color=col, alpha=0.90, label=fam)
    ax.axhline(0.0, color="#222222", lw=0.8)
    ax.set_xticks(xd)
    ax.set_xticklabels(cats_d)
    ax.set_ylim(-14, 72)
    ax.set_ylabel("Accuracy (%) or Delta / Lift (pp)")
    ax.set_title("D. M=96 Multi-Hop, 1st-Shot Swap & Closed-Loop Grounded Agency")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.suptitle(
        "Starship IFT-12: Unfiltered 3-Seed 256x OOD Audit — Multiscale StreamLM v23 vs Single-Scale v22 & v16 Anchor",
        fontsize=11.6, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig_path = RES_DIR / "fig_ift12_v23_nvme_scaling.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"Wrote {fig_path}")


if __name__ == "__main__":
    s = build_summary()
    make_figure(s)
