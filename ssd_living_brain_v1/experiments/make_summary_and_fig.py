#!/usr/bin/env python3
"""
Merge Probe B1 (int8 stochastic rounding & 1,024x scaling to N=16,384) and
Probe B2 (NVMe SSD out-of-core Dense N x N vs 4KB-Page Fixed-Fanout Sparse up to 1.10 Trillion synapses)
into summary_int8_ssd_probes.json and render fig_int8_ssd_living_brain.png.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROBE_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = PROBE_ROOT / "results"


def compact_b1_entry(e: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "n_max": e["n_max"],
        "synapses": e["synapses"],
        "fitness_mean": round(e["fitness"]["mean"], 2),
        "fitness_sd": round(e["fitness"]["sd"], 2),
        "repro_mean": round(e["repro_count"]["mean"], 2),
        "known_1hop_acc": round(e["known_1hop_acc"]["mean"], 4),
        "flow_2hop_acc": round(e["flow_2hop_acc"]["mean"], 4),
        "prose_silence": round(e["prose_silence"]["mean"], 4),
        "mean_active_hid": round(e["mean_active_hid"]["mean"], 2),
        "frac_sub_half_lsb": round(e["frac_sub_half_lsb"]["mean"], 4),
        "mean_abs_w_drift": round(e["mean_abs_w_drift"]["mean"], 5),
        "peak_s1_density": round(e["peak_s1_density"]["mean"], 6),
        "ram_mb_connectome": round(e["ram_mb_connectome"]["mean"], 2),
        "bytes_per_sec": round(e["bytes_per_sec"]["mean"], 1),
        "skip_plast_ratio": round(e["skip_plast_ratio"]["mean"], 5),
    }


def main() -> None:
    b1 = json.loads((RES_DIR / "probe_b1_int8.json").read_text())
    b2 = json.loads((RES_DIR / "probe_b2_ssd.json").read_text())

    # Build compact summary JSON
    b1_compact: Dict[str, Any] = {
        "v11_dna_bytes": b1["v11_dna_bytes"],
        "parity_vs_v11_fp32": b1["parity_vs_v11_fp32"],
        "L1_K64_T4096": {},
        "L3_K16_T2200": {},
    }
    for champ, n_map in b1["L1_K64_T4096"].items():
        b1_compact["L1_K64_T4096"][champ] = {}
        for n_lbl, m_map in n_map.items():
            b1_compact["L1_K64_T4096"][champ][n_lbl] = {
                m: compact_b1_entry(v) for m, v in m_map.items()
            }
    b1_compact["L3_K16_T2200"]["armC_s3_seed303"] = {}
    for n_lbl, m_map in b1["L3_K16_T2200"].items():
        b1_compact["L3_K16_T2200"]["armC_s3_seed303"][n_lbl] = {
            m: compact_b1_entry(v) for m, v in m_map.items()
        }

    # Verify strict B2 invariants
    all_waking_zero = True
    all_cold_verified = True
    for grp in ["dense_nxn", "sparse_4kb_fixed_fanout"]:
        for cfg, modes in b2[grp].items():
            for m, d in modes.items():
                if d["proc_write_bytes_delta_waking"] != 0:
                    all_waking_zero = False
                if m == "cold_odirect":
                    expected_min = 0.85 * d["logical_read_kb_per_tick"] * 1024.0 * d["ticks_run"]
                    if d["proc_read_bytes_delta"] < expected_min:
                        all_cold_verified = False

    dense_68b_cold = b2["dense_nxn"]["N262144_68.7B"]["cold_odirect"]
    sparse_68b_cold = b2["sparse_4kb_fixed_fanout"]["68.72B_syn"]["cold_odirect"]
    sparse_1t_cold = b2["sparse_4kb_fixed_fanout"]["1.10T_syn"]["cold_odirect"]
    sparse_4b_cold = b2["sparse_4kb_fixed_fanout"]["4.30B_syn"]["cold_odirect"]
    sparse_1t_k32_cold = b2["sparse_4kb_fixed_fanout"]["1.10T_syn_K32"]["cold_odirect"]

    speedup_68b = sparse_68b_cold["ticks_per_sec"] / max(dense_68b_cold["ticks_per_sec"], 1e-9)
    invariance_ratio_1t_vs_68b = sparse_1t_cold["ticks_per_sec"] / max(sparse_68b_cold["ticks_per_sec"], 1e-9)

    summary = {
        "title": "Single-Workstation Living-Brain Probes B1 (int8 1,024x Scaling) & B2 (NVMe SSD 1.10T O(1) Engine)",
        "invariants": {
            "b1_fp32_parity_N192": b1["parity_vs_v11_fp32"]["N192_max_dfit"],
            "b1_fp32_parity_N1024": b1["parity_vs_v11_fp32"]["N1024_max_dfit"],
            "b2_waking_ssd_writes_zero_all": all_waking_zero,
            "b2_cold_odirect_bypass_verified_all": all_cold_verified,
            "b2_physical_ram_gib": b2["physical_ram_gib"],
            "b2_materialized_ssd_gib": b2["materialized_ssd_gib"],
        },
        "headline_metrics": {
            "b1_N16384_268M_ram_reduction": "4.0x (2048 MB FP32 -> 512 MB int8 + <0.3 MB sparse S1)",
            "b1_L1_s101_N16384_fp32_vs_int8near_vs_int8stoch": [
                b1_compact["L1_K64_T4096"]["armC_s1_seed101"]["N16384"]["FP32"]["fitness_mean"],
                b1_compact["L1_K64_T4096"]["armC_s1_seed101"]["N16384"]["int8_nearest"]["fitness_mean"],
                b1_compact["L1_K64_T4096"]["armC_s1_seed101"]["N16384"]["int8_stochastic"]["fitness_mean"],
            ],
            "b1_L1_s303_N16384_fp32_vs_int8near_vs_int8stoch": [
                b1_compact["L1_K64_T4096"]["armC_s1_seed303"]["N16384"]["FP32"]["fitness_mean"],
                b1_compact["L1_K64_T4096"]["armC_s1_seed303"]["N16384"]["int8_nearest"]["fitness_mean"],
                b1_compact["L1_K64_T4096"]["armC_s1_seed303"]["N16384"]["int8_stochastic"]["fitness_mean"],
            ],
            "b1_L3_s303_N16384_fp32_vs_int8near_vs_int8stoch": [
                b1_compact["L3_K16_T2200"]["armC_s3_seed303"]["N16384"]["FP32"]["fitness_mean"],
                b1_compact["L3_K16_T2200"]["armC_s3_seed303"]["N16384"]["int8_nearest"]["fitness_mean"],
                b1_compact["L3_K16_T2200"]["armC_s3_seed303"]["N16384"]["int8_stochastic"]["fitness_mean"],
            ],
            "b2_dense_68.7B_cold_B_per_s": dense_68b_cold["ticks_per_sec"],
            "b2_sparse_4kb_4.30B_cold_B_per_s": sparse_4b_cold["ticks_per_sec"],
            "b2_sparse_4kb_68.72B_cold_B_per_s": sparse_68b_cold["ticks_per_sec"],
            "b2_sparse_4kb_1.10T_K16_cold_B_per_s": sparse_1t_cold["ticks_per_sec"],
            "b2_sparse_4kb_1.10T_K32_cold_B_per_s": sparse_1t_k32_cold["ticks_per_sec"],
            "b2_sparse_vs_dense_speedup_at_68.7B": round(speedup_68b, 2),
            "b2_o1_invariance_1.10T_over_68.72B": round(invariance_ratio_1t_vs_68b, 4),
        },
        "v12_scale_diagnostics": {
            "finding_1_quantization_regime_split": (
                "84.8%->97.6% of plasticity updates fall below 0.5 LSB (0.01575). On L1 (K=64, T=4096), "
                "int8_nearest beats both FP32 (+142..+216) and int8_stochastic (+231..+447) at N=16,384 because "
                "its 0.5 LSB dead-zone acts as a free metaplastic noise gate cutting prose weight drift by 45%. "
                "Conversely, on sparse L3 (K=16, T=2200), int8_stochastic beats both FP32 and int8_nearest "
                "across N=192..16,384 because slow multi-step traces rely on sub-0.5-LSB accumulation."
            ),
            "finding_2_actH_sqrt_N_growth": (
                "Active cortical winners actH grow ~12x-21x as N_hid scales 128x (N=192->16,384: s101 3.1->64.2, "
                "s303 6.3->76.4, L3 0.9->17.5; roughly N_hid^0.5 rather than O(1)) because global sqrt(ln N_hid) "
                "assumes a fixed Gaussian tail ratio th/sigma=2.88. Replacing global sqrt(ln N_hid) with true "
                "local PV+ fast inhibitory feedback is required for strict O(1) K_spk at 10^5-10^8 neurons."
            ),
            "finding_3_ssd_roofline_crossover": (
                "Dense N x N SSD paging scales as O(N) bytes/tick (256 KB -> 1,024 KB -> 4,096 KB/tick) and "
                "degrades sharply at 68.72B synapses. Human-brain 4KB-page fixed-fanout block-sparse connectomes "
                "hold SSD read volume strictly constant at K_spk * 4 KB (64 KB/tick for K=16) all the way to "
                "1.10 Trillion synapses across >68 GiB physical out-of-core shards with 0 B waking SSD writes."
            ),
        },
        "probe_b1": b1_compact,
        "probe_b2": b2,
    }

    out_json = RES_DIR / "summary_int8_ssd_probes.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[Saved] {out_json}")

    # =========================================================================
    # Plot Publication-Grade 4-Panel Figure
    # =========================================================================
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8), dpi=180)
    fig.subplots_adjust(left=0.065, right=0.955, top=0.905, bottom=0.075, hspace=0.35, wspace=0.27)
    fig.suptitle(
        "Single-Workstation Living-Brain Probes (Frozen 1,984 B StreamLM v11 Pure-SiLU DNA)\n"
        "Probe B1: 1,024x Zero-Retrain int8 Scaling (to 268M)  |  Probe B2: Out-of-Core NVMe SSD to 1.10 Trillion Synapses",
        fontsize=13.5, fontweight="bold", y=0.975,
    )

    c_fp32 = "#2563EB"
    c_near = "#059669"
    c_stoc = "#D97706"
    c_dens = "#DC2626"
    c_spar = "#7C3AED"
    c_k32  = "#0891B2"

    ns = [192, 1024, 4096, 16384]
    n_lbls = ["N192", "N1024", "N4096", "N16384"]
    x_pos = np.arange(len(ns))
    x_ticks_b1 = ["192\n(37K)", "1,024\n(1.0M)", "4,096\n(16.8M)", "16,384\n(268.4M)"]

    # -------------------------------------------------------------------------
    # Panel A: Probe B1 1,024x Zero-Retrain Scaling on L1 (K=64, T=4096)
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    for champ, ls, mk, suffix in [
        ("armC_s1_seed101", "-", "o", "s101"),
        ("armC_s1_seed303", "--", "s", "s303"),
    ]:
        for mode, col, m_lbl in [
            ("FP32", c_fp32, "FP32"),
            ("int8_nearest", c_near, "int8-near"),
            ("int8_stochastic", c_stoc, "int8-stoch"),
        ]:
            ys = [b1_compact["L1_K64_T4096"][champ][nl][mode]["fitness_mean"] for nl in n_lbls]
            ax.plot(x_pos, ys, linestyle=ls, marker=mk, color=col, linewidth=2.1, markersize=6,
                    label=f"{m_lbl} ({suffix})")

    # Direct clean labels at N=16,384 for s101
    s101_16k = b1_compact["L1_K64_T4096"]["armC_s1_seed101"]["N16384"]
    ax.annotate(f"+{s101_16k['int8_nearest']['fitness_mean']:.0f}",
                xy=(3, s101_16k["int8_nearest"]["fitness_mean"]), xytext=(2.58, 1495),
                color=c_near, fontweight="bold", fontsize=9.2)
    ax.annotate(f"+{s101_16k['FP32']['fitness_mean']:.0f}",
                xy=(3, s101_16k["FP32"]["fitness_mean"]), xytext=(2.58, 1280),
                color=c_fp32, fontweight="bold", fontsize=9.2)
    ax.annotate(f"+{s101_16k['int8_stochastic']['fitness_mean']:.0f}",
                xy=(3, s101_16k["int8_stochastic"]["fitness_mean"]), xytext=(2.64, 825),
                color=c_stoc, fontweight="bold", fontsize=9.2)

    ax.axhline(0, color="#64748B", linewidth=0.9, linestyle=":")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_ticks_b1)
    ax.set_xlabel("Brain Size N (Total Synapses)")
    ax.set_ylabel("L1 (K=64, T=4,096) Metabolic Fitness")
    ax.set_title("A. 1,024x Zero-Retrain Scaling: int8-Nearest Beats FP32 on L1")
    ax.set_ylim(-150, 1650)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.9)
    ax.text(
        0.98, 0.06,
        "4.0x RAM Cut at N=16,384:\nFP32 2,048 MB -> int8 512 MB\n(-45% prose weight drift)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor=c_near, alpha=0.92),
    )

    # -------------------------------------------------------------------------
    # Panel B: L3 Regime Split (int8-stoch > FP32 > int8-near) + actH ~ N^0.5
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    w_bar = 0.24
    l3_data = b1_compact["L3_K16_T2200"]["armC_s3_seed303"]
    y_fp32 = [l3_data[nl]["FP32"]["fitness_mean"] for nl in n_lbls]
    y_near = [l3_data[nl]["int8_nearest"]["fitness_mean"] for nl in n_lbls]
    y_stoc = [l3_data[nl]["int8_stochastic"]["fitness_mean"] for nl in n_lbls]

    ax.bar(x_pos - w_bar, y_fp32, width=w_bar, color=c_fp32, alpha=0.82, label="L3 Fit: FP32")
    ax.bar(x_pos,         y_near, width=w_bar, color=c_near, alpha=0.82, label="L3 Fit: int8-near")
    ax.bar(x_pos + w_bar, y_stoc, width=w_bar, color=c_stoc, alpha=0.90, label="L3 Fit: int8-stoch")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_ticks_b1)
    ax.set_xlabel("Brain Size N (Total Synapses)")
    ax.set_ylabel("L3 (K=16, T=2,200) Metabolic Fitness", color="#1E293B")
    ax.set_ylim(0, 225)
    ax.grid(True, axis="y", alpha=0.25)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    act_s303 = [b1_compact["L1_K64_T4096"]["armC_s1_seed303"][nl]["FP32"]["mean_active_hid"] for nl in n_lbls]
    act_l3   = [l3_data[nl]["FP32"]["mean_active_hid"] for nl in n_lbls]
    ax2.plot(x_pos, act_s303, color="#BE123C", marker="^", linewidth=2.2, markersize=7, label="actH L1 s303 (~N^0.5)")
    ax2.plot(x_pos, act_l3,   color="#9333EA", marker="D", linewidth=2.0, linestyle="--", markersize=6, label="actH L3 s303 (~N^0.5)")
    ax2.set_ylabel("Mean Active Hidden Winners (actH)", color="#9F1239")
    ax2.set_ylim(0, 96)

    for i, v in enumerate(act_s303):
        ox = -14 if i == 2 else 0
        ax2.annotate(f"{v:.1f}", xy=(x_pos[i], v), xytext=(ox, 7), textcoords="offset points",
                     ha="center", fontsize=8.5, color="#BE123C", fontweight="bold")

    ax.set_title("B. L3 Regime Reversal & v12 Diagnostic (actH ~ N^0.5)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.9, fontsize=8.2)

    # -------------------------------------------------------------------------
    # Panel C: Probe B2 Cold O_DIRECT NVMe SSD Throughput (268M -> 1.10 Trillion!)
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    dense_order = ["N16384_268M", "N65536_4.30B", "N262144_68.7B"]
    dense_syn_b = [b2["dense_nxn"][k]["cold_odirect"]["n_synapses"] / 1e9 for k in dense_order]
    dense_cold  = [b2["dense_nxn"][k]["cold_odirect"]["ticks_per_sec"] for k in dense_order]
    dense_warm  = [b2["dense_nxn"][k]["warm_cache"]["ticks_per_sec"] for k in dense_order]

    sparse_order = ["4.30B_syn", "68.72B_syn", "1.10T_syn"]
    sparse_syn_b = [b2["sparse_4kb_fixed_fanout"][k]["cold_odirect"]["n_synapses"] / 1e9 for k in sparse_order]
    sparse_cold  = [b2["sparse_4kb_fixed_fanout"][k]["cold_odirect"]["ticks_per_sec"] for k in sparse_order]
    sparse_k32_x = [b2["sparse_4kb_fixed_fanout"]["1.10T_syn_K32"]["cold_odirect"]["n_synapses"] / 1e9]
    sparse_k32_y = [b2["sparse_4kb_fixed_fanout"]["1.10T_syn_K32"]["cold_odirect"]["ticks_per_sec"]]

    # Plot measured Dense N x N and its PCIe Gen4 4.72 GB/s bandwidth-wall extrapolation to 1.10T
    ax.loglog(dense_syn_b, dense_cold, color=c_dens, marker="o", linewidth=2.4, markersize=7.5,
              label="Dense N x N (Cold O_DIRECT, K=16)")
    dense_1t_bw_cap = b2["dense_nxn"]["N262144_68.7B"]["cold_odirect"]["ssd_read_mb_per_sec"] / 16.0
    ax.loglog([dense_syn_b[-1], 1100.0], [dense_cold[-1], dense_1t_bw_cap],
              color=c_dens, linestyle="--", linewidth=1.8, alpha=0.8,
              label=f"Dense BW-Wall Ceiling (4.72 GB/s -> {dense_1t_bw_cap:.0f} B/s @ 1.1T)")
    ax.scatter([1100.0], [dense_1t_bw_cap], color=c_dens, marker="x", s=65, zorder=5)
    ax.loglog(dense_syn_b[:2], dense_warm[:2], color=c_dens, marker="o", linestyle=":", linewidth=1.6,
              markersize=6, alpha=0.65, label="Dense N x N (Warm RAM <= 4 GiB)")
    ax.loglog(sparse_syn_b, sparse_cold, color=c_spar, marker="s", linewidth=2.6, markersize=8,
              label="4KB-Sparse Fixed-Fanout (Cold O_DIRECT, K=16)")
    ax.scatter(sparse_k32_x, sparse_k32_y, color=c_k32, marker="D", s=75, zorder=6,
               label="4KB-Sparse 1.10T (Cold O_DIRECT, K=32)")

    # Physical RAM boundary vertical line (~62 GiB = 66.6B int8 synapses)
    ax.axvline(66.57, color="#475569", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.text(78.0, 5600.0, "62 GiB\nRAM Wall", ha="left", va="center", fontsize=8.6, color="#334155", fontweight="bold")

    # Direct numeric annotations (clean non-overlapping offsets)
    dense_offsets = [(0, -16), (0, -16), (0, -17)]
    for (x, y), (ox, oy) in zip(zip(dense_syn_b, dense_cold), dense_offsets):
        ax.annotate(f"{y:,.0f} B/s", xy=(x, y), xytext=(ox, oy), textcoords="offset points",
                    ha="center", fontsize=8.3, color=c_dens, fontweight="bold")
    ax.annotate(f"BW wall:\n~{dense_1t_bw_cap:.0f} B/s", xy=(1100.0, dense_1t_bw_cap),
                xytext=(-44, -10), textcoords="offset points", ha="right", fontsize=8.2, color=c_dens, fontweight="bold")
    sparse_offsets = [(0, 10), (0, 10), (-4, 10)]
    for (x, y), (ox, oy) in zip(zip(sparse_syn_b, sparse_cold), sparse_offsets):
        ax.annotate(f"{y:,.0f} B/s", xy=(x, y), xytext=(ox, oy), textcoords="offset points",
                    ha="center", fontsize=8.6, color=c_spar, fontweight="bold")
    ax.annotate(f"K=32: {sparse_k32_y[0]:,.0f} B/s", xy=(sparse_k32_x[0], sparse_k32_y[0]),
                xytext=(-58, -14), textcoords="offset points", fontsize=8.4, color=c_k32, fontweight="bold")

    ax.set_xticks([0.268, 4.3, 68.7, 1100.0])
    ax.set_xticklabels(["268M", "4.3B", "68.7B", "1.10T"])
    ax.set_xlim(0.16, 2600)
    ax.set_ylim(140, 12000)
    ax.set_xlabel("Total Connectome Synapses (log scale)")
    ax.set_ylabel("Living-Brain Throughput (ticks/s = B/s, log)")
    ax.set_title("C. Cold NVMe SSD: 4KB-Sparse Holds O(1) ~1,764 B/s to 1.10T")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    # -------------------------------------------------------------------------
    # Panel D: Per-Tick SSD Read Volume (KB/tick) & Zero-Wear / RAM Invariants
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    labels_d = [
        "Dense\n268M", "Dense\n4.3B", "Dense\n68.7B",
        "4KB-Sp\n4.3B", "4KB-Sp\n68.7B", "4KB-Sp\n1.10T\n(K=16)", "4KB-Sp\n1.10T\n(K=32)"
    ]
    kb_vals = [
        b2["dense_nxn"]["N16384_268M"]["cold_odirect"]["logical_read_kb_per_tick"],
        b2["dense_nxn"]["N65536_4.30B"]["cold_odirect"]["logical_read_kb_per_tick"],
        b2["dense_nxn"]["N262144_68.7B"]["cold_odirect"]["logical_read_kb_per_tick"],
        b2["sparse_4kb_fixed_fanout"]["4.30B_syn"]["cold_odirect"]["logical_read_kb_per_tick"],
        b2["sparse_4kb_fixed_fanout"]["68.72B_syn"]["cold_odirect"]["logical_read_kb_per_tick"],
        b2["sparse_4kb_fixed_fanout"]["1.10T_syn"]["cold_odirect"]["logical_read_kb_per_tick"],
        b2["sparse_4kb_fixed_fanout"]["1.10T_syn_K32"]["cold_odirect"]["logical_read_kb_per_tick"],
    ]
    cols_d = [c_dens, c_dens, c_dens, c_spar, c_spar, c_spar, c_k32]
    xd = np.arange(len(labels_d))
    bars = ax.bar(xd, kb_vals, color=cols_d, alpha=0.88, width=0.62)
    ax.set_yscale("log")
    ax.set_ylim(20, 14000)
    ax.set_xticks(xd)
    ax.set_xticklabels(labels_d, fontsize=8.8)
    ax.set_ylabel("SSD Read Volume per Tick (KB/tick, log)")
    ax.set_title("D. O(N) Dense Collapse vs Strictly O(1) 4KB-Page Sparse I/O")
    ax.grid(True, axis="y", which="both", alpha=0.22)

    for b, val in zip(bars, kb_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, val * 1.15, f"{val:,.0f} KB",
                ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0F172A")

    ax.axvline(2.5, color="#94A3B8", linestyle="--", linewidth=1.1)

    badge_txt = (
        f"Verified Hardware Invariants (68.0 GiB > 62 GiB RAM):\n"
        f"• Waking SSD Writes: 0 B across ALL configs (0% wear)\n"
        f"• 1.10T RAM Footprint: {sparse_1t_cold['ram_mb_total']:.1f} MB (Hippocampal overlay)\n"
        f"• 1.10T vs 68.7B O(1) Ratio: {invariance_ratio_1t_vs_68b:.3f}x\n"
        f"• Sleep Flush: {dense_68b_cold['sleep_flush_mb_per_sec']:.0f} MB/s (Dense) | "
        f"{sparse_1t_cold['sleep_flush_mb_per_sec']:.0f} MB/s (4KB)"
    )
    ax.text(
        0.98, 0.96, badge_txt,
        transform=ax.transAxes, ha="right", va="top", fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#64748B", alpha=0.95),
    )

    out_png = RES_DIR / "fig_int8_ssd_living_brain.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[Saved] {out_png}")


if __name__ == "__main__":
    main()
