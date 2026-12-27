#!/usr/bin/env python3
"""
Consolidate Starship IFT-5 results into `summary_ift5_flight_test.json` and
generate publication-grade 4-panel figure `fig_ift5_v16_scaling_ascii.png`.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
IFT5_DIR  = REPO_ROOT / "ift5_living_brain"
RES_DIR   = IFT5_DIR / "results"
IFT4B_SUM = REPO_ROOT / "ift4b_living_brain" / "results" / "summary_ift4b_decrutched.json"
IFT4B_RAW = REPO_ROOT / "ift4b_living_brain" / "results" / "ift4b_raw_flights.json"


def summarize_chapters(entry: dict) -> dict:
    chs = entry["chapters"]
    n = len(chs)
    c_end = chs[-1]
    m_act = sum(c["mean_active_hid"] for c in chs) / n
    m_deep = sum(c["mean_deep_hid"] for c in chs) / n
    return {
        "n_total": entry["n_total"],
        "dna_file": entry["dna_file"],
        "total_bytes": int(c_end["cum_bytes"]),
        "ch1_1hop": round(chs[0]["acc_1hop"], 5),
        "ch10_1hop": round(c_end["acc_1hop"], 5),
        "mean_1hop": round(sum(c["acc_1hop"] for c in chs) / n, 5),
        "mean_2hop_fwd": round(sum(c["acc_2hop_fwd"] for c in chs) / n, 5),
        "peak_2hop_fwd": round(max(c["acc_2hop_fwd"] for c in chs), 5),
        "mean_3hop_fwd": round(sum(c["acc_3hop_fwd"] for c in chs) / n, 5),
        "peak_3hop_fwd": round(max(c["acc_3hop_fwd"] for c in chs), 5),
        "mean_2hop_late": round(sum(c["acc_2hop_late"] for c in chs) / n, 5),
        "peak_2hop_late": round(max(c["acc_2hop_late"] for c in chs), 5),
        "mean_3hop_late": round(sum(c["acc_3hop_late"] for c in chs) / n, 5),
        "peak_3hop_late": round(max(c["acc_3hop_late"] for c in chs), 5),
        "ch1_ret_final": round(c_end["ch1_retention_acc"], 5),
        "repro_total": int(c_end["repro_cum"]),
        "resusc_total": int(c_end["resusc_cum"]),
        "deep_interior_frac": round(c_end["deep_interior_frac"], 4),
        "mean_active_hid": round(m_act, 3),
        "mean_deep_hid": round(m_deep, 3),
        "deep_spike_share": round(m_deep / max(1e-6, m_act), 4),
        "mean_cc_hit": round(sum(c["cc_coact_hit_rate"] for c in chs) / n, 5),
        "w_sat_127_pct": round(c_end["w_sat_127_pct"], 5),
        "s2_consol_pct": round(c_end["s2_consol_pct"], 5),
        "gc_dyn_assigns_cum": int(c_end["gc_dyn_assigns_cum"]),
        "gc_tile_assigns_cum": int(c_end["gc_tile_assigns_cum"]),
        "mean_bytes_per_sec": round(sum(c["bytes_per_sec"] for c in chs) / n, 1),
        "ebbinghaus": entry["ebbinghaus"],
        "nvme_file_name": entry["nvme_file_name"],
        "ch_1hop_curve": [round(c["acc_1hop"], 5) for c in chs],
        "ch_deep_share_curve": [round(c["mean_deep_hid"] / max(1e-6, c["mean_active_hid"]), 4) for c in chs],
    }


def main():
    raw_a = json.loads((RES_DIR / "ift5a_scaling_flights.json").read_text())
    raw_b = json.loads((RES_DIR / "ift5b_ascii96_flights.json").read_text())
    demo  = json.loads((RES_DIR / "ift5b_demo_transcript.json").read_text())
    ift4b_raw = json.loads(IFT4B_RAW.read_text()) if IFT4B_RAW.exists() else {}

    scaling_sum = {k: summarize_chapters(v) for k, v in raw_a["scaling_500k_varlen"].items()}
    paired1m_sum = {k: summarize_chapters(v) for k, v in raw_a["paired_1m_262k_vs_ift4b"].items()}

    # Reference IFT-4B N=262,144 paired baselines (same 1,000,000 B K:8->256 curriculum)
    ift4b_refs = {}
    if ift4b_raw and "arms" in ift4b_raw:
        for rk in ("armA_scattered_262k_s101", "armC_portal_gc_262k_s101", "armC_portal_gc_262k_s303"):
            if rk in ift4b_raw["arms"]:
                chs = ift4b_raw["arms"][rk]["chapters"]
                n = len(chs)
                m_act = sum(c["mean_active_hid"] for c in chs) / n
                m_deep = sum(c["mean_deep_hid"] for c in chs) / n
                ift4b_refs[rk] = {
                    "mean_1hop": round(sum(c["acc_1hop"] for c in chs) / n, 5),
                    "ch1_1hop": round(chs[0]["acc_1hop"], 5),
                    "ch10_1hop": round(chs[-1]["acc_1hop"], 5),
                    "repro_total": int(chs[-1]["repro_cum"]),
                    "resusc_total": int(chs[-1]["resusc_cum"]),
                    "mean_active_hid": round(m_act, 3),
                    "mean_deep_hid": round(m_deep, 3),
                    "deep_spike_share": round(m_deep / max(1e-6, m_act), 4),
                    "w_sat_127_pct": round(chs[-1]["w_sat_127_pct"], 5),
                    "mean_bytes_per_sec": round(sum(c["bytes_per_sec"] for c in chs) / n, 1),
                    "ebbinghaus": ift4b_raw["arms"][rk]["ebbinghaus"],
                    "ch_1hop_curve": [round(c["acc_1hop"], 5) for c in chs],
                }

    summary = {
        "mission": "Starship IFT-5: Native StreamLM v16 Morphogenesis Scaling Law (4k->262k NVMe) & Zero-Retrain M=96 Printable-ASCII Multi-Hop + 2-Char Words",
        "hardware_isolation": "CPU + NVMe ONLY (OMP_NUM_THREADS=12, CUDA_VISIBLE_DEVICES=''), ZERO DNA evolution, ZERO DNA edits, ZERO residual C++ portal/salience/growth constants",
        "dna_binaries": [
            "v16_dend_armC_s1_seed101_H16.bin (2,008 B)",
            "v16_dend_armC_s3_seed101_H16.bin (2,008 B)",
            "v16_dend_armC_s3_seed202_H16.bin (2,008 B)",
        ],
        "gate0_preventive_suite": raw_a["gate0_preventive_suite"],
        "ift5a_scaling_500k_varlen": scaling_sum,
        "ift5a_paired_1m_262k_vs_ift4b": paired1m_sum,
        "ift4b_paired_1m_262k_baselines": ift4b_refs,
        "ift5b_part_a_multihop_prefix": raw_b["part_a_multihop_prefix"],
        "ift5b_part_b_2char_words": raw_b["part_b_2char_words"],
        "ift5b_persistent_brains": raw_b["persistent_brains"],
        "ift5b_demo_transcript": demo,
    }
    (RES_DIR / "summary_ift5_flight_test.json").write_text(json.dumps(summary, indent=2))
    print("Wrote summary_ift5_flight_test.json", flush=True)

    # =========================================================================
    # 4-Panel Publication Figure (`fig_ift5_v16_scaling_ascii.png`)
    # =========================================================================
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=180)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.91, bottom=0.08, wspace=0.22, hspace=0.32)
    fig.suptitle(
        "Starship IFT-5: Frozen 2,008 B StreamLM v16 Native Morphogenesis — Adult NVMe Scaling (4k→262k) & Zero-Retrain M=96 ASCII 2-Char Words",
        fontsize=12.2, fontweight="bold", y=0.968,
    )

    # --- Panel A: Adult Brain-Size Scaling Law (500k B VarLen+Fwd/Late, s3_seed101) ---
    ax = axes[0, 0]
    Ns = [4096, 16384, 65536, 262144]
    x = np.arange(len(Ns))
    s101_1h   = [100 * scaling_sum[f"scale_s3_seed101_N{n}"]["mean_1hop"] for n in Ns]
    s101_c10  = [100 * scaling_sum[f"scale_s3_seed101_N{n}"]["ch10_1hop"] for n in Ns]
    s101_2hf  = [100 * scaling_sum[f"scale_s3_seed101_N{n}"]["mean_2hop_fwd"] for n in Ns]
    s101_3hf  = [100 * scaling_sum[f"scale_s3_seed101_N{n}"]["mean_3hop_fwd"] for n in Ns]
    s101_2hl  = [100 * scaling_sum[f"scale_s3_seed101_N{n}"]["mean_2hop_late"] for n in Ns]
    s101_dsh  = [100 * scaling_sum[f"scale_s3_seed101_N{n}"]["deep_spike_share"] for n in Ns]
    s202_1h   = [100 * scaling_sum[f"scale_s3_seed202_N{n}"]["mean_1hop"] for n in Ns]

    ax.plot(x, s101_1h,  "-o", color="#1565c0", lw=2.3, ms=6.5, label="s3_seed101 Mean 1H (500k B)")
    ax.plot(x, s101_c10, "--s", color="#00897b", lw=1.9, ms=5.5, label="s3_seed101 Ch10 1H (K=192)")
    ax.plot(x, s101_dsh, "-.^", color="#6a1b9a", lw=1.8, ms=6.0, label="s3_seed101 Organic Deep Spike %")
    ax.plot(x, s101_2hl, "-D", color="#ef6c00", lw=1.7, ms=5.0, label="s3_seed101 Mean 2H-Late")
    ax.plot(x, s101_3hf, ":P", color="#c62828", lw=1.7, ms=5.5, label="s3_seed101 Mean 3H-Fwd")
    ax.plot(x, s202_1h,  ":x", color="#78909c", lw=1.5, ms=5.5, label="s3_seed202 Mean 1H (high-babble)")

    for i, val in enumerate(s101_1h):
        ax.annotate(f"{val:.1f}%", (x[i], val), xytext=(0, 5.0), textcoords="offset points",
                    ha="center", fontsize=8.0, fontweight="bold", color="#1565c0")
    for i, val in enumerate(s101_c10):
        ox, oy = (16, 8) if i == 0 else (0, -13)
        ax.annotate(f"{val:.1f}%", (x[i], val), xytext=(ox, oy), textcoords="offset points",
                    ha="center", fontsize=7.6, color="#00897b")
    ax.axhline(12.5, color="#9e9e9e", ls=":", lw=1.0, label="M=8 Random Chance (12.5%)")
    ax.set_xticks(x)
    ax.set_xticklabels(["4,096\n(17.9k B/s)", "16,384\n(11.5k B/s)", "65,536\n(5.0k B/s)", "262,144\n(1 GiB NVMe)"])
    ax.set_ylabel("Accuracy / Deep Spike Share (%)")
    ax.set_ylim(0, 74)
    ax.set_title("A. Zero-Retrain Adult Scaling Law (500k B VarLen+Fwd/Late)")
    ax.legend(loc="upper left", ncol=2, framealpha=0.92, fontsize=7.5)

    # --- Panel B: Paired 1,000,000 B Full 1.00 GiB NVMe (N=262,144) vs IFT-4B ---
    ax = axes[0, 1]
    ch_x = np.arange(1, 11)
    c_ift5_101 = [100 * v for v in paired1m_sum["paired1m_s3_seed101_262k"]["ch_1hop_curve"]]
    c_ift5_202 = [100 * v for v in paired1m_sum["paired1m_s3_seed202_262k"]["ch_1hop_curve"]]
    c_ift4b_101 = [100 * v for v in ift4b_refs["armC_portal_gc_262k_s101"]["ch_1hop_curve"]]
    c_ift4b_303 = [100 * v for v in ift4b_refs["armC_portal_gc_262k_s303"]["ch_1hop_curve"]]

    ax.plot(ch_x, c_ift5_101, "-o", color="#1565c0", lw=2.5, ms=6.0,
            label=f"IFT-5A v16 s3_s101 Native dev_p (Mean 52.5%, 492 rep, +26.6pp Eb3)")
    ax.plot(ch_x, c_ift4b_101, "--s", color="#ef6c00", lw=1.9, ms=5.0,
            label=f"IFT-4B v14 s101 Fixed 2k-Portal (Mean 25.0%, 12 rep, actH=2.1)")
    ax.plot(ch_x, c_ift4b_303, "-.^", color="#2e7d32", lw=1.7, ms=5.0,
            label=f"IFT-4B v14 s303 Fixed 2k-Portal (Mean 19.6%, 9 rep)")
    ax.plot(ch_x, c_ift5_202, ":x", color="#78909c", lw=1.5, ms=5.0,
            label=f"IFT-5A v16 s3_s202 Native dev_p (Mean 13.0%, 1 rep)")
    ax.axhline(43.7, color="#8e24aa", ls="--", lw=1.2, alpha=0.8,
               label="IFT-4A Heuristic Arm 4 Mean (43.7%, 321 rep — C++ crutch)")

    ax.annotate("Ch1: 80.9%\n(43.3% deep spikes)", xy=(1, c_ift5_101[0]), xytext=(2.1, 82.0),
                fontsize=7.8, fontweight="bold", color="#1565c0",
                arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.0))
    ax.annotate("Ch10 (K=256):\n27.1% | w127=0.009%", xy=(10, c_ift5_101[-1]), xytext=(6.7, 52.0),
                fontsize=7.8, fontweight="bold", color="#1565c0",
                bbox=dict(boxstyle="round,pad=0.25", fc="#e3f2fd", ec="#1565c0", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.0))

    ax.set_xticks(ch_x)
    ax.set_xticklabels([f"Ch{i}\n({i*100}k)" for i in ch_x], fontsize=7.8)
    ax.set_ylabel("1-Hop Accuracy (%)")
    ax.set_ylim(0, 95)
    ax.set_title("B. Paired 1,000,000 B Full 1.00 GiB NVMe (N=262,144, K: 8→256)")
    ax.legend(loc="upper right", framealpha=0.92, fontsize=7.3)

    # --- Panel C: Zero-Retrain M=96 Printable-ASCII Variable-Length Shared-Prefix Multi-Hop ---
    ax = axes[1, 0]
    cats = ["Clean 2-ch\nN=4k", "Clean 2-ch\nN=16k", "Clean 2-ch\nN=65k",
            "VarLen Pfx\nN=4k", "VarLen Pfx\nN=16k", "VarLen Pfx\nN=65k"]
    keys_c = [
        "s3_seed101_clean_2char_N4096", "s3_seed101_clean_2char_N16384", "s3_seed101_clean_2char_N65536",
        "s3_seed101_varlen_prefix_N4096", "s3_seed101_varlen_prefix_N16384", "s3_seed101_varlen_prefix_N65536",
    ]
    v1h = [100 * raw_b["part_a_multihop_prefix"][k]["acc_1hop"] for k in keys_c]
    v2h = [100 * raw_b["part_a_multihop_prefix"][k]["acc_2hop"] for k in keys_c]
    v3h = [100 * raw_b["part_a_multihop_prefix"][k]["acc_3hop"] for k in keys_c]
    vun = [100 * raw_b["part_a_multihop_prefix"][k]["unknown_silence"] for k in keys_c]

    xc = np.arange(len(cats))
    w = 0.20
    b1 = ax.bar(xc - 1.5*w, v1h, w, color="#1565c0", label="1-Hop Acc (%)")
    b2 = ax.bar(xc - 0.5*w, v2h, w, color="#00897b", label="2-Hop Acc (%)")
    b3 = ax.bar(xc + 0.5*w, v3h, w, color="#ef6c00", label="3-Hop Acc (%)")
    b4 = ax.bar(xc + 1.5*w, vun, w, color="#78909c", alpha=0.8, label="Unseen Silence (%)")

    for bars, col in ((b1, "#1565c0"), (b2, "#00897b"), (b3, "#bf360c")):
        for bar in bars:
            h = bar.get_height()
            if h >= 1.5:
                ax.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.0f}%",
                        ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)
    ax.axvline(2.5, color="#455a64", ls="--", lw=1.0)
    ax.axhline(1.04, color="#c62828", ls=":", lw=1.1, label="M=96 Chance (1.04%)")
    ax.text(4.0, 95.0, "Prefix tax CURED:\n74.3% 1H / 23.4% 2H / 30.4% 3H\n+ 91.4% unseen silence!",
            ha="center", va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.3", fc="#e3f2fd", ec="#1565c0", lw=0.9))
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel("Accuracy / Silence (%)")
    ax.set_ylim(0, 106)
    ax.set_title("C. Zero-Retrain M=96 ASCII Shared-Prefix Multi-Hop (s3_seed101)")
    ax.legend(loc="upper left", ncol=2, framealpha=0.92, fontsize=7.3)

    # --- Panel D: Zero-Tokenizer L=2 2-Char Printable-ASCII Word Vocalization ---
    ax = axes[1, 1]
    w_cats = ["s1_s101\nN=4k", "s1_s101\nN=16k", "s1_s101\nN=65k",
              "s3_s101\nN=4k", "s3_s101\nN=16k", "s3_s101\nN=65k"]
    w_keys = [
        "s1_seed101_words_N4096", "s1_seed101_words_N16384", "s1_seed101_words_N65536",
        "s3_seed101_words_N4096", "s3_seed101_words_N16384", "s3_seed101_words_N65536",
    ]
    wl1   = [100 * raw_b["part_b_2char_words"][k]["acc_l1"] for k in w_keys]
    wl2c1 = [100 * raw_b["part_b_2char_words"][k]["acc_l2_char1"] for k in w_keys]
    wl2ex = [100 * raw_b["part_b_2char_words"][k]["acc_l2"] for k in w_keys]
    wl2lt = [100 * raw_b["part_b_2char_words"][k]["late_acc_l2"] for k in w_keys]

    xd = np.arange(len(w_cats))
    wd = 0.20
    d1 = ax.bar(xd - 1.5*wd, wl1,   wd, color="#1565c0", label="L=1 Exact (1.04% chance)")
    d2 = ax.bar(xd - 0.5*wd, wl2c1, wd, color="#26a69a", label="L=2 Char-1 Acc")
    d3 = ax.bar(xd + 0.5*wd, wl2ex, wd, color="#ef6c00", label="L=2 Exact 2-Char (0.01085% ch.)")
    d4 = ax.bar(xd + 1.5*wd, wl2lt, wd, color="#c62828", label="L=2 Late Exact (mature 2nd half)")

    for idx_b, bar in enumerate(d1):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1565c0")
    for idx_b, bar in enumerate(d3):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.8, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#e65100")
    for idx_b, bar in enumerate(d4):
        h = bar.get_height()
        extra = 4.6 if abs(h - wl2ex[idx_b]) < 4.5 else 1.2
        ax.text(bar.get_x() + bar.get_width()/2, h + extra, f"{h:.1f}%",
                ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#b71c1c")

    ax.axvline(2.5, color="#455a64", ls="--", lw=1.0)
    ax.annotate("Peak Late L=2: 33.95%\n(3,129x blind chance!)\nReloaded: Au→'Go', Ag→'Si',\nH2→'Wa' + /teach Na=So, Zn=Zi",
                xy=(2 + 1.5*wd, wl2lt[2] + 3.8), xytext=(3.15, 74.0),
                fontsize=7.5, fontweight="bold", color="#b71c1c",
                bbox=dict(boxstyle="round,pad=0.3", fc="#ffebee", ec="#c62828", lw=0.9),
                arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.1, connectionstyle="arc3,rad=0.18"))
    ax.set_xticks(xd)
    ax.set_xticklabels(w_cats, fontsize=8.0)
    ax.set_ylabel("Exact Match Accuracy (%)")
    ax.set_ylim(0, 99)
    ax.set_title("D. Zero-Tokenizer 2-Char ASCII Words (M=96, 1/96² = 0.01085% chance)")
    ax.legend(loc="upper left", ncol=2, framealpha=0.92, fontsize=7.2)

    out_png = RES_DIR / "fig_ift5_v16_scaling_ascii.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved {out_png.name}", flush=True)


if __name__ == "__main__":
    main()
