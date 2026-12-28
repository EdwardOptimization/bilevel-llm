#!/usr/bin/env python3
"""
Consolidate Starship IFT-11 results into `summary_ift11_flight_test.json` and generate
the 4-panel publication figure `fig_ift11_firstshot_echo.png`.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IFT11_DIR = Path(__file__).resolve().parents[1]
RES_DIR   = IFT11_DIR / "results"


def load_json(name: str) -> dict:
    return json.loads((RES_DIR / name).read_text())


def build_summary() -> dict:
    g0   = load_json("gate0_ift11.json")
    s11a = load_json("ift11a_firstshot_edgeswap.json")
    s11b = load_json("ift11b_pure_cochlea_echo.json")
    s11c = load_json("ift11c_closed_loop_inquiry.json")
    demo = load_json("ift11_demo_transcript.json")

    summary = {
        "mission": "Starship IFT-11: Single-Individual Cognitive Baseline Audit — First-Shot Critical-Edge Swap (D), Pure-Cochlea Babbling & 1:1 Echo Schooling, and Closed-Loop Active Inquiry",
        "gate0": g0,
        "ift11a_firstshot_edgeswap": s11a,
        "ift11b_pure_cochlea_echo": s11b,
        "ift11c_closed_loop_inquiry": s11c,
        "cli_demo_pure_cochlea": demo,
    }
    out_p = RES_DIR / "summary_ift11_flight_test.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_p}")
    return summary


def make_figure(summary: dict):
    plt.rcParams.update({
        "font.size": 9.4,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6), dpi=180)
    c_v16 = "#5B6C8F"
    c_v22 = "#D95F02"
    c_msk = "#7F7F7F"
    c_rl4 = "#1B9E77"
    c_clm = "#C0392B"

    # ------------------------------------------------------------------
    # Panel A: IFT-11A First-Shot Zero-Feedback vs W_mask vs W_RL4 (M=8, N=65k)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    s11a = summary["ift11a_firstshot_edgeswap"]["summary"]["M8"]
    modes = ["2hF", "2hL", "3hF", "3hL"]
    x = np.arange(len(modes))
    w = 0.20

    v22_1st = [100 * s11a[m]["v22"]["N65536"]["acc_1st_pooled"]["mean"] for m in modes]
    v22_1se = [100 * s11a[m]["v22"]["N65536"]["acc_1st_pooled"]["se"] for m in modes]
    v22_msk = [100 * s11a[m]["v22"]["N65536"]["acc_mask"]["mean"] for m in modes]
    v22_rl4 = [100 * s11a[m]["v22"]["N65536"]["rl4_q4_acc"]["mean"] for m in modes]
    v22_rse = [100 * s11a[m]["v22"]["N65536"]["rl4_q4_acc"]["se"] for m in modes]
    v22_dsw = [100 * s11a[m]["v22"]["N65536"]["delta_swap"]["mean"] for m in modes]
    v22_dse = [100 * s11a[m]["v22"]["N65536"]["delta_swap"]["se"] for m in modes]

    ax.bar(x - 1.5*w, v22_1st, w, yerr=v22_1se, capsize=2.8, color=c_v22, alpha=0.90, label="v22 1st-Shot (0-FB)")
    ax.bar(x - 0.5*w, v22_msk, w, color=c_msk, alpha=0.75, label="v22 W_mask (0 ptrs)")
    ax.bar(x + 0.5*w, v22_rl4, w, yerr=v22_rse, capsize=2.8, color=c_rl4, alpha=0.90, label="v22 W_RL4 (4-query RL)")
    ax.bar(x + 1.5*w, v22_dsw, w, yerr=v22_dse, capsize=2.8, color="#7570B3", alpha=0.90, label="v22 Delta_swap (pp)")

    ax.axhline(12.5, color="#444444", ls="--", lw=1.0, label="M=8 blind chance (12.5%)")
    ax.axhline(0.0, color="#222222", lw=0.8)
    for i in range(len(modes)):
        ax.text(x[i] + 0.5*w, v22_rl4[i] + v22_rse[i] + 0.9, f"{v22_rl4[i]:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F6B50")
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylim(-14, 34)
    ax.set_ylabel("Accuracy (%) or Delta_swap (pp) — 3-Seed Mean ± SE")
    ax.set_title("A. IFT-11A: 1st-Shot vs W_mask vs W_RL4 (M=8, N=65k, v22)")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: IFT-11B Arm 0 Channel-Conflict Diagnostic (M=96, N=16k)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    s11b96 = summary["ift11b_pure_cochlea_echo"]["summary"]["M96"]
    models = ["v16_s1", "v16_s4", "v22_s1", "v22_s3"]
    xm = np.arange(len(models))
    wb = 0.26
    f_clamp = [100 * s11b96[m]["N16384"]["arm0_follow_motor_clamp"]["mean"] for m in models]
    f_cl_se = [100 * s11b96[m]["N16384"]["arm0_follow_motor_clamp"]["se"] for m in models]
    f_coch  = [100 * s11b96[m]["N16384"]["arm0_follow_cochlea"]["mean"] for m in models]
    f_pass  = [100 * s11b96[m]["N16384"]["arm1_passive_acc"]["mean"] for m in models]

    r1 = ax.bar(xm - wb, f_clamp, wb, yerr=f_cl_se, capsize=3, color=c_clm, alpha=0.88, label="Arm 0: Follow Motor Clamp (c_B)")
    r2 = ax.bar(xm,      f_coch,  wb, color=c_rl4, alpha=0.90, label="Arm 0: Follow Cochlea Ears (c_A)")
    r3 = ax.bar(xm + wb, f_pass,  wb, color=c_v16, alpha=0.85, label="Arm 1: Pure-Cochlea Passive (clamp=0)")

    for rect, val, se in zip(r1, f_clamp, f_cl_se):
        ax.text(rect.get_x() + rect.get_width()/2, val + se + 2.0, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#8B1A1A")
    for rect, val in zip(r2, f_coch):
        ax.text(rect.get_x() + rect.get_width()/2, val + 1.8, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=7.3, color="#0F6B50")
    ax.set_xticks(xm)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 136)
    ax.set_ylabel("Response Share (%) — 3-Seed Mean ± SE")
    ax.set_title("B. IFT-11B: Mirror-Clamp Conflict vs Pure-Cochlea (M=96, 16k)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel C: IFT-11B Arm 2 Pure-Cochlea Babbling Nursery & 1:1 Echo (M=8)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    s11b8 = summary["ift11b_pure_cochlea_echo"]["summary"]["M8"]
    rungs = ["N4096", "N16384", "N65536"]
    xr = np.arange(len(rungs))
    wr = 0.20

    bab   = [100 * s11b8["v22_s3"][n]["arm2_nursery_babble"]["mean"] for n in rungs]
    bab_e = [100 * s11b8["v22_s3"][n]["arm2_nursery_babble"]["se"] for n in rungs]
    n_lt  = [100 * s11b8["v22_s3"][n]["arm2_nursery_late"]["mean"] for n in rungs]
    e_lt  = [100 * s11b8["v22_s3"][n]["arm2_echo_late"]["mean"] for n in rungs]
    d_rc  = [100 * s11b8["v22_s3"][n]["arm2_delayed_recall"]["mean"] for n in rungs]
    d_se  = [100 * s11b8["v22_s3"][n]["arm2_delayed_recall"]["se"] for n in rungs]

    ax.bar(xr - 1.5*wr, bab,  wr, yerr=bab_e, capsize=2.8, color="#E6AB02", alpha=0.90, label="v22_s3 Babble Rate (%)")
    ax.bar(xr - 0.5*wr, n_lt, wr, color="#66A61E", alpha=0.90, label="v22_s3 Nursery Late (%)")
    ax.bar(xr + 0.5*wr, e_lt, wr, color=c_v22, alpha=0.90, label="v22_s3 1:1 Echo Late (%)")
    ax.bar(xr + 1.5*wr, d_rc, wr, yerr=d_se, capsize=2.8, color=c_v16, alpha=0.90, label="v22_s3 Delayed Recall (%)")

    ax.axhline(12.5, color="#444444", ls="--", lw=1.0, label="M=8 blind chance (12.5%)")
    ax.text(-0.42, 33.5, "v16_s1, v16_s4, v22_s1:\n0.0% babble & 0.0% recall\nacross ALL sizes (mute!)",
            fontsize=7.8, bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF4E6", edgecolor="#D95F02", lw=0.9))
    ax.set_xticks(xr)
    ax.set_xticklabels(["4k", "16k", "65k"])
    ax.set_ylim(0, 44)
    ax.set_ylabel("Rate / Accuracy (%) — allow_clamp=0, pi in S_8")
    ax.set_title("C. IFT-11B Arm 2: Pure-Cochlea Babbling & 1:1 Echo (M=8)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel D: IFT-11C Closed-Loop Active Inquiry vs Yoked Replay (M=8 & M=96)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    s11c8  = summary["ift11c_closed_loop_inquiry"]["summary"]["M8"]
    s11c96 = summary["ift11c_closed_loop_inquiry"]["summary"]["M96"]
    xd = np.arange(len(rungs))
    wd = 0.20

    m8_cl  = [100 * s11c8["grounded_tool"]["v22"][n]["closed_inspect_and_harvest"]["mean"] for n in rungs]
    m8_ce  = [100 * s11c8["grounded_tool"]["v22"][n]["closed_inspect_and_harvest"]["se"] for n in rungs]
    m8_yk  = [100 * s11c8["grounded_tool"]["v22"][n]["yoked_harvest"]["mean"] for n in rungs]
    m96_cl = [100 * s11c96["grounded_tool"]["v22"][n]["closed_inspect_and_harvest"]["mean"] for n in rungs]
    m96_ce = [100 * s11c96["grounded_tool"]["v22"][n]["closed_inspect_and_harvest"]["se"] for n in rungs]
    m8_un  = [100 * s11c8["uncued_discovery"]["v22"][n]["closed_inspect_and_harvest"]["mean"] for n in rungs]

    b1 = ax.bar(xd - 1.5*wd, m8_cl,  wd, yerr=m8_ce,  capsize=2.8, color=c_v22, alpha=0.92, label="v22 M=8 Closed-Loop (Grounded)")
    b2 = ax.bar(xd - 0.5*wd, m8_yk,  wd, color=c_msk, alpha=0.78, label="v22 M=8 Open-Loop Yoked")
    b3 = ax.bar(xd + 0.5*wd, m96_cl, wd, yerr=m96_ce, capsize=2.8, color=c_rl4, alpha=0.92, label="v22 M=96 Closed-Loop (Grounded)")
    b4 = ax.bar(xd + 1.5*wd, m8_un,  wd, color="#377EB8", alpha=0.90, label="v22 M=8 Uncued Discovery (0 demos)")

    for bars, vals, ses, col in [(b1, m8_cl, m8_ce, "#9A3E00"), (b3, m96_cl, m96_ce, "#0F6B50")]:
        for rect, val, se in zip(bars, vals, ses):
            ax.text(rect.get_x() + rect.get_width()/2, val + se + 1.2, f"{val:.1f}%",
                    ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)
    ax.set_xticks(xd)
    ax.set_xticklabels(["4k", "16k", "65k"])
    ax.set_ylim(0, 76)
    ax.set_ylabel("Inspect + Harvest Rate (%) — R_step1=0, 3-Seed Mean ± SE")
    ax.set_title("D. IFT-11C: Closed-Loop Active Inquiry vs Open-Loop Yoked")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.suptitle(
        "Starship IFT-11: Single-Individual Cognitive Baseline Audit — First-Shot Edge Swap, Pure-Cochlea Echo & Closed-Loop Agency",
        fontsize=11.6, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig_path = RES_DIR / "fig_ift11_firstshot_echo.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"Wrote {fig_path}")


if __name__ == "__main__":
    s = build_summary()
    make_figure(s)
