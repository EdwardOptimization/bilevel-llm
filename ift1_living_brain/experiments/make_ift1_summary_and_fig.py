#!/usr/bin/env python3
"""
Generate Starship IFT-1 unified summary JSON and 4-panel flight-test telemetry figure:
  - ift1_living_brain/results/summary_ift1_flight_test.json
  - ift1_living_brain/results/fig_ift1_flight_test.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IFT1_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = IFT1_ROOT / "results"


def build_summary(d1a: Dict[str, Any], d1b: Dict[str, Any]) -> Dict[str, Any]:
    arms = d1a["arms"]

    def arm_digest(key: str) -> Dict[str, Any]:
        a = arms[key]
        chs = a["chapters"]
        ch1 = chs[0]
        ch_end = chs[-1]
        return {
            "label": a["label"],
            "total_bytes": ch_end["cum_bytes"],
            "n_init_awake": a["n_init_awake"],
            "n_awake_final": ch_end["n_awake_end"],
            "quant_mode": a["quant_mode"],
            "ch1_cur_acc": ch1["cur_chapter_acc"],
            "ch1_ret_at_100k": ch1["ch1_retention_acc"],
            "ch1_ret_at_500k": chs[4]["ch1_retention_acc"] if len(chs) >= 5 else None,
            "ch1_ret_final": ch_end["ch1_retention_acc"],
            "cur_acc_final": ch_end["cur_chapter_acc"],
            "mean_cur_acc": round(float(np.mean([c["cur_chapter_acc"] for c in chs])), 4),
            "repro_total": ch_end["repro_cum"],
            "resuscitations_total": ch_end["resuscitations_cum"],
            "w_sat_127_final_pct": ch_end["w_sat_127_pct"],
            "s2_consol_final_pct": ch_end["s2_consol_pct"],
            "g_inh_final": ch_end["g_inh_end"],
            "mean_bytes_per_sec": round(float(np.mean([c["bytes_per_sec"] for c in chs])), 1),
            "final_bytes_per_sec": ch_end["bytes_per_sec"],
            "max_trophic_overall": round(float(max(c["max_trophic_seen"] for c in chs)), 4),
        }

    # Combine Gen 1..150 milestone trajectory (from logged Phase-1 evolution) + Gen 151..300 history
    p1_milestones = [
        {"gen": 0,   "val_fit": -98.2,  "val_single_exact": 0.0,    "val_multi_first_acc": 0.0,    "val_multi_char_acc": 0.0,    "val_multi_exact": 0.0,    "val_listen_silence": 0.1156},
        {"gen": 30,  "val_fit": -101.2, "val_single_exact": 0.0,    "val_multi_first_acc": 0.125,  "val_multi_char_acc": 0.047,  "val_multi_exact": 0.0,    "val_listen_silence": 0.571},
        {"gen": 70,  "val_fit": -100.9, "val_single_exact": 0.0,    "val_multi_first_acc": 0.167,  "val_multi_char_acc": 0.067,  "val_multi_exact": 0.0,    "val_listen_silence": 0.655},
        {"gen": 90,  "val_fit": -100.7, "val_single_exact": 0.125,  "val_multi_first_acc": 0.258,  "val_multi_char_acc": 0.108,  "val_multi_exact": 0.0,    "val_listen_silence": 0.654},
        {"gen": 100, "val_fit": 357.1,  "val_single_exact": 0.135,  "val_multi_first_acc": 0.356,  "val_multi_char_acc": 0.114,  "val_multi_exact": 0.0,    "val_listen_silence": 0.759},
        {"gen": 110, "val_fit": 422.5,  "val_single_exact": 0.141,  "val_multi_first_acc": 0.398,  "val_multi_char_acc": 0.121,  "val_multi_exact": 0.0,    "val_listen_silence": 0.736},
        {"gen": 130, "val_fit": 519.2,  "val_single_exact": 0.143,  "val_multi_first_acc": 0.439,  "val_multi_char_acc": 0.128,  "val_multi_exact": 0.005,  "val_listen_silence": 0.804},
        {"gen": 140, "val_fit": 565.5,  "val_single_exact": 0.231,  "val_multi_first_acc": 0.423,  "val_multi_char_acc": 0.123,  "val_multi_exact": 0.005,  "val_listen_silence": 0.785},
        {"gen": 150, "val_fit": 761.8,  "val_single_exact": 0.2466, "val_multi_first_acc": 0.5629, "val_multi_char_acc": 0.1612, "val_multi_exact": 0.0,    "val_listen_silence": 0.8042},
    ]
    full_evo = p1_milestones + [h for h in d1b["cpu_cmaes_evolution"]["history"] if h["gen"] > 151]

    summary = {
        "mission": "Starship IFT-1: Persistent Growing int8 + NVMe Block-Sparse Living Brain & Printable-ASCII Mouth",
        "hardware_isolation": "CPU + NVMe ONLY (16 OpenMP threads, CUDA_VISIBLE_DEVICES empty)",
        "invariants": {
            "v12_pv_homeostasis_parity_t500_verified": d1a["parity_gate_t500_vs_v12"]["verified"],
            "v12_parity_max_abs_dfit": d1a["parity_gate_t500_vs_v12"]["max_abs_dfit"],
            "v12_parity_max_abs_dg_inh": d1a["parity_gate_t500_vs_v12"]["max_abs_dg_inh"],
            "dna_bytes_homogeneous_pure2cell": 1984,
            "nvme_1B_file_bytes": arms["nvme_1B_262144_int8"]["nvme_file_bytes"],
            "nvme_1B_total_synapses": arms["nvme_1B_262144_int8"]["total_synapses"],
            "zero_tokenizers_zero_softmax_zero_kvcache": True,
        },
        "max_q_findings": {
            "finding_1_frozen_trophic_infant": (
                "Unmodified frozen v12 1,984 B DNA evolved on short T=2,200 keeps max_trophic < 0.5 across all "
                "1,000,000 bytes (max_trophic = +0.1665); infant n_awake=96 executes 0 native mitoses, saturates "
                "40.36% of plastic synapses at |w_q|==127, and collapses to 4.4%-12.1% accuracy (759 resuscitations)."
            ),
            "finding_2_int8_metaplastic_gate_beats_fp32": (
                "At N=4,096 over 1,000,000 B, FP32 suffers runaway synaptic saturation (15.88% at |w|>=3.984, "
                "58.24% S2 consolidation, g_inh surging to 3.24) and Frey-Morris S1 tag bloat crashing throughput "
                "to 500 B/s (CurAcc dead at 10.1%-14.5%, 3,211 resuscitations). int8_nearest's 0.5 LSB dead-zone "
                "holds saturation 26x lower (0.61%), runs 27.4x faster (13,725 B/s), yields 3.7x more reproductions "
                "(1,563 vs 423), and sustains 52%-78% accuracy through 600k B."
            ),
            "finding_3_neurogenesis_vs_skull_ceiling": (
                "Growing Infant-to-Adult (n_awake: 96 -> 16,384, +16/surplus) sustains 55.6%-69.9% accuracy across "
                "Chapters 1-6 (600k B) while diluting saturation to 0.05%-0.06% (24 resuscitations). The instant it "
                "hits the N_max=16,384 ceiling in Ch 6, accuracy plunges 69.9% -> 34.7% -> 19.0% -> 18.1% in Ch 7-10. "
                "Conversely, Fixed N=16,384 achieves superior Chapter-1 Childhood Retention (37.5% at 1,000k B, 3.0x "
                "chance, zero re-teaching) because Ch 1 engrams span all 16,384 orthogonal columns from birth."
            ),
            "finding_4_spine_ca_plasticity_blowup": (
                "Under v12 PV+ homeostasis at N=16,384, spikes stay sparse (fire=52.6, elig_pre=93.9), yet low "
                "dendritic spine calcium thresholds (th_ca = th_eff * sig(-2*dend)) activate elig_post on 3,325 "
                "subthreshold neurons (20.3% of cortex), expanding L_phi work to 288k edges/tick."
            ),
            "finding_5_nvme_1B_developmental_axon_mismatch": (
                "The 1.0 GiB 4KB-page mmap NVMe brain (N=262,144, 1.04B synapses, 3,968 fanout) streams real online "
                "L_phi plasticity at 3,780-4,619 B/s over 500k B with stable PV+ homeostasis (actH=11.0-12.6, "
                "w127=0.19%), but static multiscale target addressing across 262k dormant slots wastes >75% of fanout "
                "while n_awake=256->1,104, stalling learning at 17.3% (Ch 1) -> 1.8% (Ch 5). Dynamic activity-guided "
                "axon sprouting into awake minicolumns is required for IFT-2."
            ),
            "finding_6_ascii_single_vs_multichar_wall": (
                "CPU Sep-CMA-ES (300 gens, pure metabolic fitness, 1,984 B DNA) lifts 42-channel printable-ASCII "
                "valFit from -98.2 -> +2,373.7 (57.1% 1ch exact, 88.2% multi 1st-char, 49.3% multi char-align at "
                "N=384). Reloaded adult_ascii_brain.bin (N=4,096 int8, 32.2 MB) achieves 90% spoken precision on "
                "seen 1ch arithmetic (8/20 exact, 1 stutter '00', 10 silent, 1 miss), 100% spoken / 75% total "
                "1st-char accuracy on multi-char facts ('au='->'g', 'h2o='->'w', 'ag='->'s', 'red='->'f', 'cat='->'p'), "
                "and 87.5% epistemic silence on unseen prompts—but breaks at 0/12 full-word multi-char exact because "
                "single-char self-auditory feedback falls below speak_th=0.32 after char 1 and lacks recurrent "
                "word-state disambiguation across shared prefixes ('silver'/'salt'/'star')."
            ),
        },
        "ift1a_arms_summary": {k: arm_digest(k) for k in arms.keys()},
        "ift1a_full_chapters": {k: arms[k]["chapters"] for k in arms.keys()},
        "ift1b_ascii_summary": {
            "ascii_channels": d1b["ascii_channels"],
            "boundary_ports": d1b["boundary_ports"],
            "dna_bytes": d1b["dna_bytes"],
            "adult_brain_file": d1b["adult_brain_file"],
            "adult_brain_size_mb": d1b["adult_brain_size_mb"],
            "zero_retrain_v12": d1b["zero_retrain_v12_baseline"],
            "evo_300gen_best_val_fit": d1b["cpu_cmaes_evolution"]["best_val_fit"],
            "evo_300gen_trajectory": full_evo,
            "adult_growth": d1b["adult_growth"],
            "disk_reload_audit": d1b["disk_reload_audit"],
        },
    }
    return summary


def make_figure(summary: Dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), dpi=180)
    fig.patch.set_facecolor("white")

    chs_full = summary["ift1a_full_chapters"]
    arm_styles = [
        ("unmodified_infant_96",   "Infant Fixed 96 (0 native mitoses)",  "#7f8c8d", "--", "x", 1.7),
        ("fixed_256_int8",         "Fixed N=256 (int8)",                  "#9b59b6", "-.", "^", 1.7),
        ("fixed_4096_fp32",        "Fixed N=4,096 (FP32)",                "#e74c3c", "-",  "s", 2.2),
        ("fixed_4096_int8",        "Fixed N=4,096 (int8_nearest)",        "#2980b9", "-",  "o", 2.3),
        ("growing_96_to_16384_int8", "Growing 96->16,384 (+16/surplus)",  "#27ae60", "-",  "D", 2.6),
        ("fixed_16384_int8",       "Fixed N=16,384 (int8, 268M syn)",     "#e67e22", "-",  "P", 2.3),
        ("nvme_1B_262144_int8",    "NVMe 1B mmap (N=262k, 3,968 fanout)", "#34495e", ":",  "v", 2.0),
    ]

    # Panel A: Current-Chapter Accuracy over 1,000,000 Bytes
    ax = axes[0, 0]
    for key, label, col, ls, mk, lw in arm_styles:
        rows = chs_full[key]
        xs = [r["cum_bytes"] / 1000.0 for r in rows]
        ys = [100.0 * r["cur_chapter_acc"] for r in rows]
        ax.plot(xs, ys, label=label, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=lw)
    ax.axhline(12.5, color="#555555", linestyle=":", linewidth=1.1, label="8-symbol chance (12.5%)")
    ax.axvline(600, color="#27ae60", linestyle="--", alpha=0.45, linewidth=1.2)
    ax.annotate(
        "Growing hits 16,384\nskull cap (Ch 6: 69.9%)\n-> Ch 7 plunge (34.7%)",
        xy=(600, 69.9), xytext=(650, 74.0),
        fontsize=7.8, color="#1e8449", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#eafaf1", ec="#27ae60", alpha=0.92),
    )
    ax.set_title("A. 1,000,000-Byte Marathon: Current-Chapter Accuracy (K: 8 -> 256)")
    ax.set_xlabel("Cumulative Stream Bytes (thousands)")
    ax.set_ylabel("Current-Chapter Accuracy (%)")
    ax.set_xlim(60, 1040)
    ax.set_ylim(-5, 95)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.67), ncol=1, fontsize=7.0, framealpha=0.92)

    # Panel B: Non-Destructive Chapter-1 Childhood Retention (Zero Re-Teaching after 100k B)
    ax = axes[0, 1]
    for key, label, col, ls, mk, lw in arm_styles:
        if key == "nvme_1B_262144_int8":
            continue
        rows = chs_full[key]
        xs = [r["cum_bytes"] / 1000.0 for r in rows]
        ys = [100.0 * r["ch1_retention_acc"] for r in rows]
        ax.plot(xs, ys, label=label, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=lw)
    ax.axhline(12.5, color="#555555", linestyle=":", linewidth=1.1, label="Chance (12.5%)")
    ax.annotate(
        "Fixed N=16,384: 37.5% at 1M B\n(3.0x chance after 900k B,\nzero re-teaching!)",
        xy=(1000, 37.5), xytext=(290, 74.0),
        fontsize=7.9, color="#ba4a00", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#e67e22", lw=1.2, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef5e7", ec="#e67e22", alpha=0.94),
    )
    ax.set_title("B. Childhood Retention: Ch-1 Probe (Plasticity=OFF, Never Re-Taught)")
    ax.set_xlabel("Cumulative Stream Bytes (thousands)")
    ax.set_ylabel("Chapter-1 Probe Accuracy (%)")
    ax.set_xlim(60, 1040)
    ax.set_ylim(-2, 95)
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.92)

    # Panel C: Max-Q Telemetry — |w|==127 Saturation & CPU Throughput (FP32 vs int8 vs Growing)
    ax = axes[1, 0]
    ax2 = ax.twinx()
    c_keys = [
        ("fixed_4096_fp32",          "FP32 N=4,096",           "#e74c3c", "s"),
        ("fixed_4096_int8",          "int8 N=4,096",           "#2980b9", "o"),
        ("growing_96_to_16384_int8", "Growing 96->16,384",     "#27ae60", "D"),
        ("fixed_16384_int8",         "int8 N=16,384",          "#e67e22", "P"),
        ("nvme_1B_262144_int8",      "NVMe 1B mmap (500k B)",  "#34495e", "v"),
    ]
    lns = []
    for key, short_lbl, col, mk in c_keys:
        rows = chs_full[key]
        xs = [r["cum_bytes"] / 1000.0 for r in rows]
        wsat = [r["w_sat_127_pct"] for r in rows]
        bps = [r["bytes_per_sec"] for r in rows]
        l1 = ax.plot(xs, wsat, color=col, marker=mk, markersize=4.5, linewidth=2.1, linestyle="-", label=f"{short_lbl} (solid: % sat, dash: B/s)")
        ax2.plot(xs, bps, color=col, marker=mk, markersize=3.3, linewidth=1.4, linestyle="--", alpha=0.72)
        lns.extend(l1)
    ax.set_title("C. Max-Q Bottleneck: Synaptic Saturation (solid) & CPU Speed (dashed)")
    ax.set_xlabel("Cumulative Stream Bytes (thousands)")
    ax.set_ylabel("|w| == 127 (or >=3.984) Saturation (%)", color="#922b21")
    ax2.set_ylabel("Online Plasticity Throughput (Bytes/sec, log)", color="#1b4f72")
    ax2.set_yscale("log")
    ax.set_xlim(60, 1040)
    ax.set_ylim(-0.6, 21.5)
    ax2.set_ylim(250, 65000)
    ax.annotate(
        "FP32 S1-tag bloat:\n15.88% sat, 500 B/s\nvs int8: 0.61%, 13,725 B/s (27.4x)",
        xy=(900, 14.73), xytext=(460, 3.2),
        fontsize=7.7, color="#922b21", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#e74c3c", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#fdedec", ec="#e74c3c", alpha=0.92),
    )
    ax.legend(handles=lns, loc="upper left", fontsize=7.2, framealpha=0.92)

    # Panel D: Stage IFT-1B — 42-Channel Printable-ASCII Pure-2-Cell Emergence & Adult Disk Audit
    ax = axes[1, 1]
    evo = summary["ift1b_ascii_summary"]["evo_300gen_trajectory"]
    gs = [e["gen"] for e in evo]
    s1 = [100.0 * e["val_single_exact"] for e in evo]
    m1 = [100.0 * e["val_multi_first_acc"] for e in evo]
    mc = [100.0 * e["val_multi_char_acc"] for e in evo]
    mx = [100.0 * e["val_multi_exact"] for e in evo]

    ax.plot(gs, m1, color="#27ae60", marker="o", markersize=4.2, linewidth=2.3, label="Multi-Char 1st-Char Acc (val N=384)")
    ax.plot(gs, s1, color="#2980b9", marker="s", markersize=4.2, linewidth=2.3, label="Single-Char Arithmetic Exact (val N=384)")
    ax.plot(gs, mc, color="#e67e22", marker="^", markersize=4.2, linewidth=2.0, label="Multi-Char Char-Align Acc (val N=384)")
    ax.plot(gs, mx, color="#e74c3c", marker="x", markersize=5.0, linewidth=1.8, linestyle="--", label="Multi-Char Full-Word Exact (val N=384)")
    ax.axhline(100.0 / 42.0, color="#555555", linestyle=":", linewidth=1.1, label="42-channel ASCII chance (2.38%)")

    audit = summary["ift1b_ascii_summary"]["disk_reload_audit"]
    box_txt = (
        "Reloaded adult_ascii_brain.bin (N=4,096 int8, 32.2 MB):\n"
        f"• Seen 1-char exact: {audit['seen_single_ok']}/{audit['seen_single_tot']} (40%, 90% when speaking)\n"
        f"• Seen multi 1st-char: 9/12 (75%, 100% when speaking)\n"
        f"  'au='->'g', 'h2o='->'w', 'ag='->'s', 'red='->'f'\n"
        f"• Seen multi full-word exact: 0/12 (auditory loop wall!)\n"
        f"• Unseen held-out silence: 7/8 (87.5%)"
    )
    ax.text(
        0.02, 0.98, box_txt, transform=ax.transAxes, va="top", ha="left",
        fontsize=7.3, family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", fc="#f8f9f9", ec="#2c3e50", alpha=0.94),
    )
    ax.set_title("D. Stage IFT-1B: 42-Ch Printable-ASCII Evolution (1,984 B DNA, CPU Only)")
    ax.set_xlabel("CPU Elitist Sep-CMA-ES Generation (Pure Metabolic Fitness)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlim(-5, 310)
    ax.set_ylim(-3, 105)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.65), fontsize=7.2, framealpha=0.93)

    fig.suptitle(
        "Starship IFT-1 Flight Test Telemetry: Persistent Growing int8 + NVMe Living Brain & Printable-ASCII Mouth",
        fontsize=12.8, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    d1a = json.loads((RESULTS_DIR / "ift1a_marathon.json").read_text())
    d1b = json.loads((RESULTS_DIR / "ift1b_ascii.json").read_text())
    summary = build_summary(d1a, d1b)
    out_json = RESULTS_DIR / "summary_ift1_flight_test.json"
    out_png = RESULTS_DIR / "fig_ift1_flight_test.png"
    out_json.write_text(json.dumps(summary, indent=2))
    make_figure(summary, out_png)
    print(f"Wrote {out_json} ({out_json.stat().st_size:,} B) and {out_png} ({out_png.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
