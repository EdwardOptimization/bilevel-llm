#!/usr/bin/env python3
"""
Starship IFT-2 Unified Summary & 4-Panel Flight Telemetry Figure Generator
Reads:
  - ift1_living_brain/results/summary_ift1_flight_test.json  (IFT-1 baselines)
  - ift2_living_brain/results/ift2a_marathon.json            (IFT-2A 1M-B flight)
  - ift2_living_brain/results/ift2b_zero_retrain_ports.json  (IFT-2B Zero-Retrain M=8->42->96)
Writes:
  - ift2_living_brain/results/summary_ift2_flight_test.json
  - ift2_living_brain/results/fig_ift2_flight_test.png
"""
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
IFT1_RES  = REPO_ROOT / "ift1_living_brain" / "results" / "summary_ift1_flight_test.json"
IFT2_DIR  = REPO_ROOT / "ift2_living_brain" / "results"
IFT2A_RES = IFT2_DIR / "ift2a_marathon.json"
IFT2B_RES = IFT2_DIR / "ift2b_zero_retrain_ports.json"
OUT_JSON  = IFT2_DIR / "summary_ift2_flight_test.json"
OUT_FIG   = IFT2_DIR / "fig_ift2_flight_test.png"


def main():
    ift1  = json.loads(IFT1_RES.read_text())
    ift2a = json.loads(IFT2A_RES.read_text())
    ift2b = json.loads(IFT2B_RES.read_text())

    def ch_series(ch_list, key, scale=1.0):
        return [c["cum_bytes"] / 1000.0 for c in ch_list], [c[key] * scale for c in ch_list]

    ift1_grow = ift1["ift1a_full_chapters"]["growing_96_to_16384_int8"]
    ift1_nvme = ift1["ift1a_full_chapters"]["nvme_1B_262144_int8"]

    arm_v13_4k  = ift2a["arms"]["v13_fixed_4096_int8"]
    arm_v13_ca  = ift2a["arms"]["v13_fixed_4096_ca025_ablation"]
    arm_v12_1b  = ift2a["arms"]["v12_nvme_1B_living_sprout"]
    arm_v13_1b  = ift2a["arms"]["v13_nvme_1B_living_sprout"]

    sw = ift2b["port_invariance_sweep"]
    ad = ift2b["adult_zero_retrain_brain"]
    lt = ift2b["live_teach_96_ascii"]

    summary = {
        "mission": "Starship IFT-2: StreamLM v13 (1,992 B), Unbounded 1.04B-Synapse NVMe Living-Neighbor Brain (73k Awake) & Zero-Retrain M=8->42->96 Port-Count Invariance",
        "hardware_isolation": "CPU + NVMe ONLY (16 OpenMP threads, CUDA_VISIBLE_DEVICES empty)",
        "zero_dna_evolution_on_ift2": True,
        "invariants": {
            "v13_additive_pv_parity_t500_verified": ift2a["parity_gate_t500_vs_v13"]["verified"],
            "v13_parity_max_abs_dfit": ift2a["parity_gate_t500_vs_v13"]["max_abs_dfit"],
            "v13_parity_max_abs_dg_inh": ift2a["parity_gate_t500_vs_v13"]["max_abs_dg_inh"],
            "v13_dna_bytes": 1992,
            "v12_dna_bytes": 1984,
            "nvme_1B_file_bytes": 1073741824,
            "nvme_1B_total_synapses": 1040187392,
            "zero_tokenizers_zero_softmax_zero_kvcache": True,
        },
        "ift2a_headline_comparison": {
            "ift1_static_nvme_1B_ref": {
                "n_awake_final": ift1_nvme[-1]["n_awake_end"],
                "ch1_cur_acc_pct": round(100.0 * ift1_nvme[0]["cur_chapter_acc"], 1),
                "final_cur_acc_pct": round(100.0 * ift1_nvme[-1]["cur_chapter_acc"], 1),
                "final_ch1_ret_pct": round(100.0 * ift1_nvme[-1]["ch1_retention_acc"], 1),
                "bytes_run": ift1_nvme[-1]["cum_bytes"],
            },
            "ift1_skull_capped_grow_16k_ref": {
                "n_awake_final": ift1_grow[-1]["n_awake_end"],
                "ch6_peak_cur_acc_pct": round(100.0 * ift1_grow[5]["cur_chapter_acc"], 1),
                "ch10_cur_acc_pct": round(100.0 * ift1_grow[-1]["cur_chapter_acc"], 1),
                "ch10_ch1_ret_pct": round(100.0 * ift1_grow[-1]["ch1_retention_acc"], 1),
                "resuscitations": ift1_grow[-1]["resuscitations_cum"],
            },
            "ift2_v12_unbounded_nvme_1B": {
                "n_awake_final": arm_v12_1b["chapters"][-1]["n_awake_end"],
                "live_fanout_pct": round(100.0 * arm_v12_1b["chapters"][-1]["live_fanout_frac"], 1),
                "ch1_cur_acc_pct": round(100.0 * arm_v12_1b["chapters"][0]["cur_chapter_acc"], 1),
                "ch10_cur_acc_pct": round(100.0 * arm_v12_1b["chapters"][-1]["cur_chapter_acc"], 1),
                "mean_cur_acc_pct": round(100.0 * float(np.mean([c["cur_chapter_acc"] for c in arm_v12_1b["chapters"]])), 1),
                "ch10_ch1_ret_pct": round(100.0 * arm_v12_1b["chapters"][-1]["ch1_retention_acc"], 1),
                "repro_total": arm_v12_1b["chapters"][-1]["repro_cum"],
                "resuscitations": arm_v12_1b["chapters"][-1]["resuscitations_cum"],
                "w127_final_pct": round(arm_v12_1b["chapters"][-1]["w_sat_127_pct"], 3),
                "mean_bytes_per_sec": round(float(np.mean([c["bytes_per_sec"] for c in arm_v12_1b["chapters"]])), 1),
                "ebbinghaus": arm_v12_1b["ebbinghaus"],
            },
            "ift2_v13_unbounded_nvme_1B": {
                "n_awake_final": arm_v13_1b["chapters"][-1]["n_awake_end"],
                "live_fanout_pct": round(100.0 * arm_v13_1b["chapters"][-1]["live_fanout_frac"], 1),
                "ch1_cur_acc_pct": round(100.0 * arm_v13_1b["chapters"][0]["cur_chapter_acc"], 1),
                "ch10_cur_acc_pct": round(100.0 * arm_v13_1b["chapters"][-1]["cur_chapter_acc"], 1),
                "mean_cur_acc_pct": round(100.0 * float(np.mean([c["cur_chapter_acc"] for c in arm_v13_1b["chapters"]])), 1),
                "ch10_ch1_ret_pct": round(100.0 * arm_v13_1b["chapters"][-1]["ch1_retention_acc"], 1),
                "repro_total": arm_v13_1b["chapters"][-1]["repro_cum"],
                "resuscitations": arm_v13_1b["chapters"][-1]["resuscitations_cum"],
                "mean_elig_post": round(float(np.mean([c["mean_elig_post"] for c in arm_v13_1b["chapters"]])), 1),
                "mean_bytes_per_sec": round(float(np.mean([c["bytes_per_sec"] for c in arm_v13_1b["chapters"]])), 1),
                "ebbinghaus": arm_v13_1b["ebbinghaus"],
            },
            "ift2_v13_fixed_4096_vs_ca025_ablation_300k": {
                "ca004_ch1_3_cur_acc_pct": [round(100.0 * c["cur_chapter_acc"], 1) for c in arm_v13_4k["chapters"][:3]],
                "ca025_ch1_3_cur_acc_pct": [round(100.0 * c["cur_chapter_acc"], 1) for c in arm_v13_ca["chapters"][:3]],
                "ca004_ch1_3_ch1_ret_pct": [round(100.0 * c["ch1_retention_acc"], 1) for c in arm_v13_4k["chapters"][:3]],
                "ca025_ch1_3_ch1_ret_pct": [round(100.0 * c["ch1_retention_acc"], 1) for c in arm_v13_ca["chapters"][:3]],
                "ca004_mean_bps": round(float(np.mean([c["bytes_per_sec"] for c in arm_v13_4k["chapters"][:3]])), 1),
                "ca025_mean_bps": round(float(np.mean([c["bytes_per_sec"] for c in arm_v13_ca["chapters"][:3]])), 1),
                "speedup_x": round(
                    float(np.mean([c["bytes_per_sec"] for c in arm_v13_ca["chapters"][:3]]))
                    / max(1.0, float(np.mean([c["bytes_per_sec"] for c in arm_v13_4k["chapters"][:3]]))), 2
                ),
            },
        },
        "ift2b_zero_retrain_port_invariance": {
            "sweep": sw,
            "adult_zero_retrain_brain": {k: v for k, v in ad.items() if k not in ("seen_rows", "unseen_rows")},
            "live_teach_96_ascii": lt,
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"Wrote unified summary -> {OUT_JSON}")

    # =========================================================================
    # 4-Panel Publication-Quality Flight Telemetry Figure
    # =========================================================================
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.8,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.4), dpi=180)
    fig.suptitle(
        "Starship IFT-2 Telemetry: Unbounded 1.04B-Synapse NVMe Brain (73k Awake) & Zero-Retrain M=8→42→96 Port Invariance",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    # --- Panel A: 1M-Byte Current-Chapter Accuracy ---
    ax = axes[0, 0]
    x, y = ch_series(arm_v12_1b["chapters"], "cur_chapter_acc", 100.0)
    ax.plot(x, y, "-o", color="#059669", lw=2.6, ms=5.5, label="IFT-2 v12 Unbounded NVMe 1B (2k→73k, 45.7% @ 1M B)")
    x, y = ch_series(ift1_grow, "cur_chapter_acc", 100.0)
    ax.plot(x, y, "--s", color="#ea580c", lw=2.0, ms=4.5, alpha=0.85, label="IFT-1 Skull-Capped Growing (96→16k crash: 69.9→18.1%)")
    x, y = ch_series(arm_v13_1b["chapters"], "cur_chapter_acc", 100.0)
    ax.plot(x, y, "-^", color="#2563eb", lw=2.0, ms=5.0, label="IFT-2 v13 Unbounded NVMe 1B (Ch1 64.7%, stalls @ 10.6k)")
    x, y = ch_series(arm_v13_4k["chapters"], "cur_chapter_acc", 100.0)
    ax.plot(x, y, ":d", color="#7c3aed", lw=1.7, ms=4.2, label="IFT-2 v13 Fixed N=4,096 int8 (63.7%→8.1%)")
    x, y = ch_series(ift1_nvme, "cur_chapter_acc", 100.0)
    ax.plot(x, y, "--x", color="#dc2626", lw=2.0, ms=5.5, label="IFT-1 Static-Wiring NVMe 1B RUD (17.3%→1.8%)")
    ax.axhline(12.5, color="#6b7280", ls=":", lw=1.2, label="Chance (12.5%)")
    ax.annotate("No 16k skull crash!\n45.7% @ 1M B (73k awake)", xy=(1000, 45.7), xytext=(695, 53),
                fontsize=8.1, fontweight="bold", color="#065f46",
                bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#059669", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3))
    ax.set_title("A. 1,000,000-Byte Non-Senescent Flight (K: 8 → 256 Entities)")
    ax.set_xlabel("Cumulative Stream Bytes (kB)")
    ax.set_ylabel("Current-Chapter Accuracy (%)")
    ax.set_xlim(50, 1050)
    ax.set_ylim(0, 94)
    ax.legend(loc="upper right", framealpha=0.94)

    # --- Panel B: Unbounded Growth Past 16k Skull Cap + Ebbinghaus Savings Inset ---
    ax = axes[0, 1]
    x_v12, n_v12 = ch_series(arm_v12_1b["chapters"], "n_awake_end", 1e-3)
    x_v13, n_v13 = ch_series(arm_v13_1b["chapters"], "n_awake_end", 1e-3)
    x_g16, n_g16 = ch_series(ift1_grow, "n_awake_end", 1e-3)
    ax.plot(x_v12, n_v12, "-o", color="#059669", lw=2.6, ms=5.5, label="v12 NVMe 1B awake (2.0k → 73.0k, liveFan=100%)")
    ax.plot(x_g16, n_g16, "--s", color="#ea580c", lw=2.0, ms=4.5, label="IFT-1 Growing awake (capped @ 16.4k)")
    ax.plot(x_v13, n_v13, "-^", color="#2563eb", lw=2.0, ms=5.0, label="v13 NVMe 1B awake (stalls @ 10.6k, g_inh=0)")
    ax.axhline(16.384, color="#dc2626", ls="--", lw=1.3, alpha=0.75, label="IFT-1 16,384 Skull Ceiling")
    ax.set_title("B. Unbounded Neurogenesis (4.46× Past 16k) & Ebbinghaus Savings")
    ax.set_xlabel("Cumulative Stream Bytes (kB)")
    ax.set_ylabel("Awake Cortical Neurons (thousands)")
    ax.set_xlim(50, 1050)
    ax.set_ylim(0, 92)
    ax.legend(loc="upper left", framealpha=0.92)

    eb = arm_v12_1b["ebbinghaus"]
    ax_in = ax.inset_axes([0.54, 0.08, 0.43, 0.39])
    shots = np.arange(3)
    w = 0.34
    ch1_vals = [100.0 * eb["ch1_0shot_acc"], 100.0 * eb["ch1_1shot_acc"], 100.0 * eb["ch1_3shot_acc"]]
    nov_vals = [100.0 * eb["novel_0shot_acc"], 100.0 * eb["novel_1shot_acc"], 100.0 * eb["novel_3shot_acc"]]
    b1 = ax_in.bar(shots - w/2, ch1_vals, width=w, color="#059669", label="Ch-1 (900k B old)")
    b2 = ax_in.bar(shots + w/2, nov_vals, width=w, color="#94a3b8", label="8 Novel Strangers")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_in.text(bar.get_x() + bar.get_width()/2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax_in.set_xticks(shots)
    ax_in.set_xticklabels(["0-shot", "1-shot", "3-shot"], fontsize=7.8)
    ax_in.set_ylim(0, 110)
    ax_in.set_title("Ebbinghaus @ 1M B (+15.6 pp @ 3-shot)", fontsize=8.0, fontweight="bold")
    ax_in.legend(loc="upper left", fontsize=6.8, framealpha=0.9)
    ax_in.grid(axis="y", alpha=0.25)

    # --- Panel C: Finding #4 O(1) Spine-Ca Cutoff Ablation ---
    ax = axes[1, 0]
    cats = ["Ch 1\nCurAcc", "Ch 2\nCurAcc", "Ch 3\nCurAcc", "Ch 2\nCh1Ret", "Ch 3\nCh1Ret"]
    v_004 = [
        100*arm_v13_4k["chapters"][0]["cur_chapter_acc"],
        100*arm_v13_4k["chapters"][1]["cur_chapter_acc"],
        100*arm_v13_4k["chapters"][2]["cur_chapter_acc"],
        100*arm_v13_4k["chapters"][1]["ch1_retention_acc"],
        100*arm_v13_4k["chapters"][2]["ch1_retention_acc"],
    ]
    v_025 = [
        100*arm_v13_ca["chapters"][0]["cur_chapter_acc"],
        100*arm_v13_ca["chapters"][1]["cur_chapter_acc"],
        100*arm_v13_ca["chapters"][2]["cur_chapter_acc"],
        100*arm_v13_ca["chapters"][1]["ch1_retention_acc"],
        100*arm_v13_ca["chapters"][2]["ch1_retention_acc"],
    ]
    v_12n = [
        100*arm_v12_1b["chapters"][0]["cur_chapter_acc"],
        100*arm_v12_1b["chapters"][1]["cur_chapter_acc"],
        100*arm_v12_1b["chapters"][2]["cur_chapter_acc"],
        100*arm_v12_1b["chapters"][1]["ch1_retention_acc"],
        100*arm_v12_1b["chapters"][2]["ch1_retention_acc"],
    ]
    xx = np.arange(len(cats))
    ww = 0.25
    bars_a = ax.bar(xx - ww, v_004, width=ww, color="#7c3aed", alpha=0.85, label="v13 Fixed 4k (ca=0.04, 6.2 kB/s, ep=30)")
    bars_b = ax.bar(xx,      v_025, width=ww, color="#0ea5e9", alpha=0.92, label="v13 Fixed 4k (ca=0.25, 16.6 kB/s [2.7×], ep=5)")
    bars_c = ax.bar(xx + ww, v_12n, width=ww, color="#059669", alpha=0.90, label="v12 NVMe 1B Living-Sprout (ep=294, 2.3 kB/s)")
    for bars in (bars_a, bars_b, bars_c):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(xx)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Accuracy / Retention (%)")
    ax.set_ylim(0, 86)
    ax.set_title("C. Finding #4 O(1) Spine-Ca Cutoff (2.7× Speed + Higher Retention)")
    ax.legend(loc="upper right", framealpha=0.92)

    # --- Panel D: IFT-2B Zero-Retrain Port-Count Invariance (M=8 -> 42 -> 96) ---
    ax = axes[1, 1]
    groups = [
        "M=8\n(12.5% ch.)",
        "M=42\n(2.38% ch.)",
        "M=96 ASCII\n(1.04% ch.)",
        "M=96 Bug\n(Prose Leak)",
    ]
    v12_late = [
        sw["v12_M8_clean"]["late_query_acc_pct"],
        sw["v12_M42_clean"]["late_query_acc_pct"],
        sw["v12_M96_clean"]["late_query_acc_pct"],
        sw["v12_M96_proseLeak"]["late_query_acc_pct"],
    ]
    v12_prec = [
        sw["v12_M8_clean"]["spoken_prec_pct"],
        sw["v12_M42_clean"]["spoken_prec_pct"],
        sw["v12_M96_clean"]["spoken_prec_pct"],
        sw["v12_M96_proseLeak"]["spoken_prec_pct"],
    ]
    v13_late = [
        sw["v13_M8_clean"]["late_query_acc_pct"],
        sw["v13_M42_clean"]["late_query_acc_pct"],
        sw["v13_M96_clean"]["late_query_acc_pct"],
        0.0,
    ]
    x4 = np.arange(len(groups))
    w4 = 0.25
    b_v12 = ax.bar(x4 - w4, v12_late, width=w4, color="#059669", label="FROZEN v12 (1,984 B) Late Query Acc (%)")
    b_p12 = ax.bar(x4,      v12_prec, width=w4, color="#34d399", label="FROZEN v12 (1,984 B) Spoken Precision (%)")
    b_v13 = ax.bar(x4[:3] + w4, v13_late[:3], width=w4, color="#2563eb", label="FROZEN v13 (1,992 B) Late Query Acc (%)")
    # Highlight prose-leak bug bar in crimson
    b_v12[3].set_color("#dc2626")
    b_p12[3].set_color("#f87171")

    for bars in (b_v12, b_p12, b_v13):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    callout = (
        f"ZERO-RETRAIN Adult (adult_ascii_zero_retrain.brain)\n"
        f"• N=4,096 int8 | M=96 ASCII (1.04% ch.) | 1,984 B FROZEN v12\n"
        f"• Cultivation LateAcc: {ad['cultivation_stream']['late_query_acc_pct']:.1f}% (167 repros, 0 resus!)\n"
        f"• Reloaded Static: {ad['reloaded_seen_exact']}/{ad['reloaded_seen_total']} ({ad['reloaded_seen_exact_pct']:.0f}%, 48× chance)\n"
        f"• Live /teach (Z=9, Zn=Z, 6-5=1, K=P): {lt['immediate_recall_pct']:.0f}% imm (2–3 rnds)\n"
        f"• Prior-20 Retention after /teach: {lt['prior_20_retention_ok']}/{lt['prior_20_retention_total']} (0 forgetting!)"
    )
    ax.text(
        0.985, 0.975, callout, transform=ax.transAxes, ha="right", va="top", multialignment="left",
        fontsize=7.1, family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", fc="#f8fafc", ec="#334155", alpha=0.94),
    )
    ax.set_xticks(x4)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Accuracy / Precision (%)")
    ax.set_ylim(0, 130)
    ax.set_title("D. Zero-Retrain Port-Count Invariance (M=8→42→96, 0 DNA Edits)")
    ax.legend(loc="upper left", framealpha=0.92)

    plt.tight_layout(rect=[0, 0.0, 1, 0.96])
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Wrote 4-panel figure -> {OUT_FIG}")


if __name__ == "__main__":
    main()
