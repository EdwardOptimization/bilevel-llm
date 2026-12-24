"""
Iteration 7 (v7) — Publication-Grade 4-Panel Figure (`media/fig8_v7_deep_bpb_and_16kb_scaling.png`):
  Panel A: Zero-Peripheral 256-Way Raw WikiText-2 Byte BPB (Smashing the v6 6.07 BPB Wall + Baselines + Q4)
  Panel B: Shallow-Unsolvable Multi-Timescale Context-Switching (`L = 2..8`, Full vs No-TD, ddof=1)
  Panel C: D1 Controlled Outer-Optimizer Battle (`Pure PGPE 128` vs `Pure PGPE 256` vs `Staged B -> A` at 4 KB & 8 KB)
  Panel D: D2 5-Point Local-Optimizer Capacity Scaling Law (`1 KB -> 2 KB -> 4 KB -> 8 KB -> 16 KB`, ddof=1 + Fits)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["TMPDIR"] = str(ROOT / ".tmp")
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    data = json.loads((ROOT / "results" / "summary_v7.json").read_text())
    out_path = ROOT / "media" / "fig8_v7_deep_bpb_and_16kb_scaling.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5), dpi=200)
    fig.subplots_adjust(left=0.065, right=0.955, top=0.905, bottom=0.075, wspace=0.26, hspace=0.34)
    fig.suptitle(
        "Iteration 7 (v7) · Zero-Peripheral 256-Way Byte BPB Breakthrough, Multi-Timescale Depth Audit, & 1 KB → 16 KB DNA Scaling",
        fontsize=13.5, fontweight="bold", y=0.965,
    )
    fig.text(
        0.5, 0.933,
        "Strict Zero-Crutch Constitution (0 Softmax, 0 NLMS, 0 Internal Peeking, torch.no_grad() Blind Audit) · Unfiltered 3-Seed Means ± Sample SD (ddof=1)",
        ha="center", fontsize=9.8, color="#444444",
    )

    d2 = data["d2_capacity_scaling"]
    d1 = data["d1_outer_optimizer_battle"]
    bb = data["byte_256_baselines"]
    scales = [s for s in ("1kb", "2kb", "4kb", "8kb", "16kb") if s in d2]

    # =========================================================================
    # Panel A · Zero-Peripheral 256-Way Raw WikiText-2 Byte BPB
    # =========================================================================
    ax = axes[0, 0]
    labels_a, vals_a, errs_a, q4_a, colors_a = [], [], [], [], []

    def add_bar(lbl, v, e, q4, col):
        labels_a.append(lbl); vals_a.append(v); errs_a.append(e); q4_a.append(q4); colors_a.append(col)

    add_bar("Static\n(0)", bb["static_zero"]["bpb"], 0.0, bb["static_zero"]["bpb_q4"], "#9e9e9e")
    add_bar("TTT-Lin\n(256)", bb["ttt_linear"]["bpb"], 0.0, bb["ttt_linear"]["bpb_q4"], "#78909c")
    add_bar("GatedDN\n(256)", bb["gated_deltanet"]["bpb"], 0.0, bb["gated_deltanet"]["bpb_q4"], "#5c6bc0")
    add_bar("Delta L3\n(256)", bb["online_delta_l3"]["bpb"], 0.0, bb["online_delta_l3"]["bpb_q4"], "#26a69a")
    pal_v7 = ["#42a5f5", "#1e88e5", "#1565c0", "#0d47a1", "#6a1b9a"]
    for idx, sc in enumerate(scales):
        b3 = d2[sc]["summary"]["byte_256"]["L3"]
        add_bar(f"v7 {sc.upper()}\n(L3)", b3["bpb"]["mean"], b3["bpb"]["std"], b3["bpb_q4"]["mean"], pal_v7[idx])

    x_a = np.arange(len(labels_a))
    bars = ax.bar(x_a, vals_a, yerr=errs_a, capsize=3.5, width=0.62, color=colors_a, edgecolor="#222222", linewidth=0.7, zorder=3)
    ax.scatter(x_a, q4_a, marker="D", s=34, color="#ffd54f", edgecolor="#222222", linewidth=0.8, zorder=5, label="Q4 Online Adapted BPB (t=768..1023)")
    ax.axhline(6.071, color="#d32f2f", linestyle="--", linewidth=1.3, zorder=2, label="v6 8-Bit Byte Wall (6.07 BPB)")
    ax.axhline(3.1304, color="#2e7d32", linestyle=":", linewidth=1.5, zorder=2, label="495K Offline Backprop Transformer (3.13 BPB)")

    for xi, (v, e, q4) in enumerate(zip(vals_a, errs_a, q4_a)):
        ax.text(xi, v + e + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        if abs(v - q4) > 0.18:
            q_col = "#ffffff" if xi >= 6 else "#1f1f1f"
            ax.text(xi, q4 - 0.18, f"Q4:{q4:.2f}", ha="center", va="top", fontsize=7.0, fontweight="bold", color=q_col)

    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a, fontsize=8.0)
    ax.set_ylim(2.4, 8.85)
    ax.set_ylabel("256-Way Bits-Per-Byte (BPB, lower is better)")
    ax.set_title("A. Zero-Peripheral Raw WikiText-2 Bytes (D₀=256 Exact 1-Hot, T=1024)")
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # =========================================================================
    # Panel B · Shallow-Unsolvable Multi-Timescale Context-Switching (L = 2..8)
    # =========================================================================
    ax = axes[0, 1]
    ref_sc = "4kb" if "4kb" in d2 else scales[-1]
    mt = d2[ref_sc]["summary"]["multitimescale_b1"]
    depths = [2, 3, 4, 6, 8]
    dx = np.arange(len(depths))
    j_full = [mt[f"L{L}"]["joint"]["mean"] * 100.0 for L in depths]
    j_full_sd = [mt[f"L{L}"]["joint"]["std"] * 100.0 for L in depths]
    j_notd = [mt[f"L{L}"]["notd_joint"]["mean"] * 100.0 for L in depths]
    f_full = [mt[f"L{L}"]["fast_acc"]["mean"] * 100.0 for L in depths]
    c_full = [mt[f"L{L}"]["ctx_acc"]["mean"] * 100.0 for L in depths]
    c_full_sd = [mt[f"L{L}"]["ctx_acc"]["std"] * 100.0 for L in depths]

    ax.errorbar(dx, f_full, marker="s", linewidth=1.8, markersize=5.5, color="#26a69a", label="Fast Local Tracking Acc (Full)")
    ax.errorbar(dx, j_full, yerr=j_full_sd, capsize=3.5, marker="o", linewidth=2.2, markersize=6.5, color="#1565c0", label=f"Joint √(Fast×Ctx) Full ({ref_sc.upper()})")
    ax.plot(dx, j_notd, marker="^", linestyle="--", linewidth=1.8, markersize=5.5, color="#ef5350", label="Joint √(Fast×Ctx) No-TD Ablation")
    ax.errorbar(dx, c_full, yerr=c_full_sd, capsize=3.0, marker="D", linewidth=1.8, markersize=5.5, color="#8e24aa", label="Delayed 4-Way Ctx Acc (Full)")
    ax.axhline(50.0, color="#777777", linestyle=":", linewidth=1.2, label="L=2 Shallow Joint Ceiling (50.0%)")
    ax.axhline(25.0, color="#aaaaaa", linestyle=":", linewidth=1.0, label="4-Way Context Chance (25.0%)")

    for i, L in enumerate(depths):
        td_g = mt[f"L{L}"]["td_gain"]["mean"] * 100.0
        if L >= 3:
            ax.annotate(
                f"TD {td_g:+.1f}pp", xy=(dx[i], j_full[i]), xytext=(0, 10),
                textcoords="offset points", ha="center", fontsize=7.8, fontweight="bold",
                color="#0d47a1" if td_g > 1.0 else "#555555",
            )

    ax.set_xticks(dx)
    ax.set_xticklabels([f"L={L}" for L in depths], fontsize=9.0)
    ax.set_ylim(10, 112)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"B. Multi-Timescale Context-Switching (gap=16, {ref_sc.upper()} Zero-Retrain L=2→8)")
    ax.grid(True, zorder=0)
    ax.legend(loc="lower right", fontsize=7.5, ncol=2, framealpha=0.92)

    # =========================================================================
    # Panel C · D1 Controlled Outer-Optimizer Battle (4 KB & 8 KB, ddof=1)
    # =========================================================================
    ax = axes[1, 0]
    arm_specs = [
        ("4kb_pure_pgpe_128", "4 KB\nPure PGPE\n(pop=128)", "#ef5350"),
        ("4kb_pure_pgpe_256", "4 KB\nPure PGPE\n(pop=256)", "#ffa726"),
        ("4kb_staged_ba", "4 KB\nStaged B→A\n(BPTT+PGPE)", "#1e88e5"),
        ("8kb_pure_pgpe_128", "8 KB\nPure PGPE\n(pop=128)", "#c62828"),
        ("8kb_staged_ba", "8 KB\nStaged B→A\n(BPTT+PGPE)", "#0d47a1"),
    ]
    present_arms = [(k, lbl, col) for k, lbl, col in arm_specs if k in d1]
    x_c = np.arange(len(present_arms))
    w_c = 0.24
    m_specs = [
        ("Byte Gain (8−BPB)/4", lambda s: (8.0 - s["byte_256"]["L3"]["bpb"]["mean"]) / 4.0, lambda s: s["byte_256"]["L3"]["bpb"]["std"] / 4.0, "#26a69a"),
        ("Gate 2a Earliest A (cos)", lambda s: s["gate2a_conflict"]["A_cos"]["mean"], lambda s: s["gate2a_conflict"]["A_cos"]["std"], "#1e88e5"),
        ("Gate 2b 4-Doc Wiki (cos)", lambda s: s["gate2b_4doc_wiki"]["mean_cos"]["mean"], lambda s: s["gate2b_4doc_wiki"]["mean_cos"]["std"], "#8e24aa"),
    ]
    for mi, (mlbl, mfn, sfn, mcol) in enumerate(m_specs):
        offs = x_c + (mi - 1) * w_c
        vs = [mfn(d1[k]["summary"]) for k, _, _ in present_arms]
        es = [sfn(d1[k]["summary"]) for k, _, _ in present_arms]
        ax.bar(offs, vs, yerr=es, capsize=3.0, width=w_c * 0.92, color=mcol, edgecolor="#222222", linewidth=0.6, label=mlbl, zorder=3)
        for ox, v, e in zip(offs, vs, es):
            ax.text(ox, max(0.02, v + e + 0.025), f"{v:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax.axvline(2.5, color="#555555", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.set_xticks(x_c)
    ax.set_xticklabels([lbl for _, lbl, _ in present_arms], fontsize=8.2)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Normalized Score / Cosine Similarity")
    ax.set_title("C. D1 Outer-Optimizer Battle at High Dimension (4 KB & 8 KB, Matched Budget)")
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    # =========================================================================
    # Panel D · D2 5-Point Local-Optimizer Capacity Scaling (1 KB -> 16 KB)
    # =========================================================================
    ax = axes[1, 1]
    kbs = np.array([d2[s]["num_bytes"] / 1024.0 for s in scales], dtype=np.float64)
    a_cos = np.array([d2[s]["summary"]["gate2a_conflict"]["A_cos"]["mean"] for s in scales])
    a_sd = np.array([d2[s]["summary"]["gate2a_conflict"]["A_cos"]["std"] for s in scales])
    w4_cos = np.array([d2[s]["summary"]["gate2b_4doc_wiki"]["mean_cos"]["mean"] for s in scales])
    w4_sd = np.array([d2[s]["summary"]["gate2b_4doc_wiki"]["mean_cos"]["std"] for s in scales])
    c64_cos = np.array([d2[s]["summary"]["gate1_c64"]["cos"]["mean"] for s in scales])
    c64_sd = np.array([d2[s]["summary"]["gate1_c64"]["cos"]["std"] for s in scales])
    bpb_m = np.array([d2[s]["summary"]["byte_256"]["L3"]["bpb"]["mean"] for s in scales])
    bpb_sd = np.array([d2[s]["summary"]["byte_256"]["L3"]["bpb"]["std"] for s in scales])

    l1 = ax.errorbar(kbs, a_cos, yerr=a_sd, capsize=3.5, marker="o", linewidth=2.0, markersize=6.5, color="#1565c0", label="Gate 2a Earliest A (cos)")
    l2 = ax.errorbar(kbs, w4_cos, yerr=w4_sd, capsize=3.5, marker="s", linewidth=2.0, markersize=6.0, color="#8e24aa", label="Gate 2b 4-Doc Wiki (cos)")
    l3 = ax.errorbar(kbs, c64_cos, yerr=c64_sd, capsize=3.5, marker="^", linewidth=1.8, markersize=6.0, color="#2e7d32", label="Gate 1 Wiki C64 (cos)")

    # Plot 2kb no_m causal control if present
    nom = data.get("d2_2kb_no_m_control")
    if nom is not None:
        kb_n = nom["num_bytes"] / 1024.0
        ax.scatter([kb_n], [nom["summary"]["gate2a_conflict"]["A_cos"]["mean"]], marker="o", s=70, facecolors="none", edgecolors="#1565c0", linewidths=1.8, zorder=6, label="2 KB (m=0) Earliest A")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l4 = ax2.errorbar(kbs, bpb_m, yerr=bpb_sd, capsize=3.5, marker="D", linestyle="--", linewidth=2.0, markersize=6.0, color="#d84315", label="Byte256 L3 BPB (right axis ↓)")
    ax2.set_ylabel("256-Way Raw-Byte BPB (lower is better)", color="#d84315")
    ax2.tick_params(axis="y", labelcolor="#d84315")
    ax2.set_ylim(max(3.8, float(bpb_m.min()) - 0.65), float(bpb_m.max()) + 0.85)

    # Fit annotation box
    fits = data.get("d2_parametric_fits", {})
    if fits:
        fit_txt = (
            f"Log₂ Fits (1→16 KB):\n"
            f"• BPB slope={fits['byte256_l3_bpb']['log2_slope']:+.3f}/2× (R²={fits['byte256_l3_bpb']['log2_r2']:.2f})\n"
            f"• 2a A slope={fits['gate2a_A_cos']['log2_slope']:+.3f}/2× (R²={fits['gate2a_A_cos']['log2_r2']:.2f})\n"
            f"• 2b W4 slope={fits['gate2b_4doc_mean']['log2_slope']:+.3f}/2× (R²={fits['gate2b_4doc_mean']['log2_r2']:.2f})"
        )
        ax.text(0.03, 0.04, fit_txt, transform=ax.transAxes, fontsize=7.6,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#fafafa", edgecolor="#cccccc", alpha=0.92), va="bottom", ha="left")

    ax.set_xscale("log", base=2)
    ax.set_xticks(kbs)
    ax.set_xticklabels([f"{k:.1f} KB" for k in kbs], fontsize=8.8)
    ax.set_ylim(0.0, 1.18)
    ax.set_xlabel("Immutable Local-Optimizer DNA Capacity (KB, log₂ scale)")
    ax.set_ylabel("Cosine Similarity (higher is better)")
    ax.set_title("D. D2 5-Point Local-Optimizer Capacity Scaling (1 KB → 16 KB, ddof=1)")
    ax.grid(True, zorder=0)

    # Unified legend for dual-axis Panel D
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, loc="upper left", fontsize=7.4, ncol=2, framealpha=0.92)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[DONE] Saved {out_path}")


if __name__ == "__main__":
    main()
