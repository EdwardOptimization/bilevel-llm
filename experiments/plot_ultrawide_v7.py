"""
Render publication-grade 4-panel figure `media/fig9_ultrawide_64x_scaling.png`
from `results/ultrawide_scaling_v7.json`:
  Panel A: 256-Pair & 512-Pair Conflicting Continual Memory (D = 64 -> 4096, 64x Zero-Retrain + Held-Out Power-Law Extrapolation)
  Panel B: 16-Doc Real WikiText-2 Continual Recall (Post-Wipe u=h=0, D = 64 -> 4096 + Power-Law Fits)
  Panel C: Unseen wiki_test Streaming C64 (cos) & Zero-Peripheral 256-Way Raw-Byte BPB (D = 64 -> 4096)
  Panel D: Deployment Cost & Sparsity Profile (ms/tick Learn & Infer, Peak VRAM, Block-Zero Skip%) + Extrapolation Summary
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


def eval_curve(fit_d: dict, D_arr: np.ndarray, lower_is_better: bool = False) -> np.ndarray:
    sign = 1.0 if lower_is_better else -1.0
    return fit_d["y_inf"] + sign * fit_d["c"] * (D_arr ** (-fit_d["alpha"]))


def main() -> None:
    data = json.loads((ROOT / "results" / "ultrawide_scaling_v7.json").read_text())
    out_path = ROOT / "media" / "fig9_ultrawide_64x_scaling.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    widths = np.array(data["meta"]["widths"], dtype=np.float64)
    D_dense = np.geomspace(widths[0], widths[-1], 200)
    sc2 = data["scales"]["2kb"]
    sc4 = data["scales"]["4kb"]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.6), dpi=200)
    fig.subplots_adjust(left=0.065, right=0.945, top=0.900, bottom=0.075, wspace=0.27, hspace=0.35)
    fig.suptitle(
        "64× Ultra-Wide Zero-Retrain Deployment Scaling (D = 64 → 4,096 · Strictly torch.no_grad(), Zero Retraining)",
        fontsize=13.5, fontweight="bold", y=0.965,
    )
    fig.text(
        0.5, 0.932,
        "Frozen v7 Immutable Digital DNA (2.04 KB & 4.04 KB, trained ONLY at D=64) · Unfiltered 3-Seed Means ± Sample SD (ddof=1) · Dashed = Power Law Fit on D≤1024",
        ha="center", fontsize=9.6, color="#444444",
    )

    def setup_width_axis(ax):
        ax.set_xscale("log", base=2)
        ax.set_xticks(widths)
        ax.set_xticklabels([f"{int(d)}" for d in widths], fontsize=8.8)
        ax.axvspan(1448, 4600, color="#fff8e1", alpha=0.55, zorder=0)
        ax.axvline(1448, color="#f57c00", linestyle=":", linewidth=1.1, alpha=0.85, zorder=1)
        ax.set_xlim(54, 4600)
        ax.set_xlabel("Deployment Layer Width D (log₂ scale; trained at D=64)")
        ax.grid(True, zorder=0)

    # =========================================================================
    # Panel A · 256-Pair & 512-Pair Conflicting Continual Memory (Top-1 %)
    # =========================================================================
    ax = axes[0, 0]
    setup_width_axis(ax)
    specs_a = [
        (sc2, "mem_256pair", "mean_top1", "2 KB · 256-Pair Top-1", "#1565c0", "o", True),
        (sc4, "mem_256pair", "mean_top1", "4 KB · 256-Pair Top-1", "#42a5f5", "s", True),
        (sc2, "mem_512pair", "mean_top1", "2 KB · 512-Pair Top-1", "#8e24aa", "D", True),
        (sc4, "mem_512pair", "mean_top1", "4 KB · 512-Pair Top-1", "#ec407a", "^", True),
    ]
    for sc, bk, mk, lbl, col, mrk, show_fit in specs_a:
        ym = np.array([sc["widths"][f"D{int(d)}"][bk][mk]["mean"] * 100.0 for d in widths])
        ys = np.array([sc["widths"][f"D{int(d)}"][bk][mk]["std"] * 100.0 for d in widths])
        ax.errorbar(widths, ym, yerr=ys, capsize=3.2, marker=mrk, linewidth=2.0, markersize=6.0, color=col, label=lbl, zorder=4)
        if show_fit:
            f_ho = sc["power_law_fits"][f"{bk}_{mk}"]["train_64_to_1024_fit"]
            yp = eval_curve(f_ho, D_dense, False) * 100.0
            ax.plot(D_dense, yp, linestyle="--", linewidth=1.3, color=col, alpha=0.72, zorder=3)

    f256_2 = sc2["power_law_fits"]["mem_256pair_mean_top1"]
    f512_2 = sc2["power_law_fits"]["mem_512pair_mean_top1"]
    f256_4 = sc4["power_law_fits"]["mem_256pair_mean_top1"]
    f512_4 = sc4["power_law_fits"]["mem_512pair_mean_top1"]
    box_a = (
        f"Power-Law Fits (y∞ − c·D⁻ᵅ, 7pt R² | HO MAE):\n"
        f"• 4 KB 256p: R²={f256_4['full_7pt_fit']['r2']:.3f} | HO MAE={f256_4['heldout_mae']*100:.1f}pp\n"
        f"• 4 KB 512p: R²={f512_4['full_7pt_fit']['r2']:.3f} | HO MAE={f512_4['heldout_mae']*100:.1f}pp\n"
        f"• 2 KB 256p: R²={f256_2['full_7pt_fit']['r2']:.3f} | HO MAE={f256_2['heldout_mae']*100:.1f}pp"
    )
    ax.text(0.03, 0.97, box_a, transform=ax.transAxes, fontsize=7.4, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#cccccc", alpha=0.94))
    ax.text(2600, 113.5, "Held-Out Extrap.", ha="center", va="top", fontsize=7.8, color="#e65100", fontweight="bold")
    ax.set_ylim(-2, 117)
    ax.set_ylabel("Post-Wipe Mean Top-1 Accuracy (%)")
    ax.set_title("A. Hard Continual Conflict Stress Test (256-Pair & 512-Pair, Post-Wipe)")
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    # =========================================================================
    # Panel B · 16-Doc Real WikiText-2 Continual Recall (Post-Wipe)
    # =========================================================================
    ax = axes[0, 1]
    setup_width_axis(ax)
    specs_b = [
        (sc2, "mean_16doc_cos", "2 KB · 16-Doc Mean cos", "#1565c0", "o", True),
        (sc4, "mean_16doc_cos", "4 KB · 16-Doc Mean cos", "#42a5f5", "s", False),
        (sc2, "doc1_cos", "2 KB · Earliest Doc 1 cos", "#2e7d32", "D", True),
        (sc4, "doc1_cos", "4 KB · Earliest Doc 1 cos", "#66bb6a", "^", False),
    ]
    for sc, mk, lbl, col, mrk, show_fit in specs_b:
        ym = np.array([sc["widths"][f"D{int(d)}"]["wiki_16doc"][mk]["mean"] for d in widths])
        ys = np.array([sc["widths"][f"D{int(d)}"]["wiki_16doc"][mk]["std"] for d in widths])
        ax.errorbar(widths, ym, yerr=ys, capsize=3.2, marker=mrk, linewidth=2.0, markersize=6.0, color=col, label=lbl, zorder=4)
        if show_fit:
            fk = "wiki_16doc_mean_cos" if mk == "mean_16doc_cos" else f"wiki_16doc_{mk}"
            f_ho = sc["power_law_fits"][fk]["train_64_to_1024_fit"]
            yp = eval_curve(f_ho, D_dense, False)
            ax.plot(D_dense, yp, linestyle="--", linewidth=1.4, color=col, alpha=0.75, zorder=3)

    fwm = sc2["power_law_fits"]["wiki_16doc_mean_cos"]
    fwd = sc2["power_law_fits"]["wiki_16doc_doc1_cos"]
    box_b = (
        f"2 KB 16-Doc Wiki Fits:\n"
        f"• Mean: α={fwm['full_7pt_fit']['alpha']:.2f}, y∞={fwm['full_7pt_fit']['y_inf']:.3f}, R²={fwm['full_7pt_fit']['r2']:.3f} (HO MAE={fwm['heldout_mae']:.3f})\n"
        f"• Doc1: α={fwd['full_7pt_fit']['alpha']:.2f}, y∞={fwd['full_7pt_fit']['y_inf']:.3f}, R²={fwd['full_7pt_fit']['r2']:.3f} (HO MAE={fwd['heldout_mae']:.3f})"
    )
    ax.text(0.03, 0.97, box_b, transform=ax.transAxes, fontsize=7.4, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#cccccc", alpha=0.94))
    ax.text(2600, 1.055, "Held-Out Extrap.", ha="center", va="top", fontsize=7.8, color="#e65100", fontweight="bold")
    ax.set_ylim(0.05, 1.09)
    ax.set_ylabel("Post-Wipe Cosine Similarity (u = h = 0)")
    ax.set_title("B. 16-Doc Real WikiText-2 Continual Recall (4× Harder Than Gate 2b)")
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    # =========================================================================
    # Panel C · Unseen wiki_test Streaming C64 & Zero-Peripheral 256-Way Byte BPB
    # =========================================================================
    ax = axes[1, 0]
    setup_width_axis(ax)
    c64_2 = np.array([sc2["widths"][f"D{int(d)}"]["c64_stream"]["cos"]["mean"] for d in widths])
    c64_2s = np.array([sc2["widths"][f"D{int(d)}"]["c64_stream"]["cos"]["std"] for d in widths])
    c64_4 = np.array([sc4["widths"][f"D{int(d)}"]["c64_stream"]["cos"]["mean"] for d in widths])
    c64_4s = np.array([sc4["widths"][f"D{int(d)}"]["c64_stream"]["cos"]["std"] for d in widths])

    ax.errorbar(widths, c64_2, yerr=c64_2s, capsize=3.0, marker="o", linewidth=2.0, markersize=6.0, color="#2e7d32", label="2 KB · Stream C64 cos (left ↑)")
    ax.errorbar(widths, c64_4, yerr=c64_4s, capsize=3.0, marker="s", linewidth=1.8, markersize=5.5, color="#81c784", label="4 KB · Stream C64 cos (left ↑)")
    ax.set_ylabel("Streaming C64 Cosine (higher is better)", color="#2e7d32")
    ax.tick_params(axis="y", labelcolor="#2e7d32")
    ax.set_ylim(0.16, 0.42)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    bpb_2 = np.array([sc2["widths"][f"D{int(d)}"]["byte256"]["bpb"]["mean"] for d in widths])
    bpb_2s = np.array([sc2["widths"][f"D{int(d)}"]["byte256"]["bpb"]["std"] for d in widths])
    bpb_4 = np.array([sc4["widths"][f"D{int(d)}"]["byte256"]["bpb"]["mean"] for d in widths])
    bpb_4s = np.array([sc4["widths"][f"D{int(d)}"]["byte256"]["bpb"]["std"] for d in widths])
    q4_4 = np.array([sc4["widths"][f"D{int(d)}"]["byte256"]["bpb_q4"]["mean"] for d in widths])

    ax2.errorbar(widths, bpb_2, yerr=bpb_2s, capsize=3.0, marker="D", linestyle="--", linewidth=1.9, markersize=5.5, color="#d84315", label="2 KB · Byte256 BPB (right ↓)")
    ax2.errorbar(widths, bpb_4, yerr=bpb_4s, capsize=3.0, marker="^", linestyle="-", linewidth=2.0, markersize=6.0, color="#ad1457", label="4 KB · Byte256 BPB (right ↓)")
    ax2.plot(widths, q4_4, marker="v", linestyle=":", linewidth=1.6, markersize=5.0, color="#ff8f00", label="4 KB · Byte256 Q4 BPB (right ↓)")
    ax2.axhline(5.129, color="#5c6bc0", linestyle="-.", linewidth=1.2, alpha=0.8, label="Gated DeltaNet 256-way (5.13 BPB)")
    ax2.set_ylabel("256-Way Raw-Byte BPB (lower is better)", color="#ad1457")
    ax2.tick_params(axis="y", labelcolor="#ad1457")
    b_lo = min(3.7, float(q4_4.min()) - 0.35)
    b_hi = max(5.45, float(max(bpb_2.max(), bpb_4.max())) + 0.45)
    ax2.set_ylim(b_lo, b_hi)

    ax.set_title("C. Unseen wiki_test Streaming C64 & 256-Way Raw-Byte BPB (D = 64 → 4,096)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.3, ncol=2, framealpha=0.92)

    # =========================================================================
    # Panel D · Deployment Systems Profile (ms/tick, VRAM, Skip%) + Held-Out Table
    # =========================================================================
    ax = axes[1, 1]
    setup_width_axis(ax)
    ms_l2 = np.array([sc2["widths"][f"D{int(d)}"]["timing"]["ms_per_tick_learn_b1"]["mean"] for d in widths])
    ms_i2 = np.array([sc2["widths"][f"D{int(d)}"]["timing"]["ms_per_tick_infer_b1"]["mean"] for d in widths])
    vram2 = np.array([sc2["widths"][f"D{int(d)}"]["timing"]["peak_vram_b1_mb"]["mean"] / 1024.0 for d in widths])
    skip2 = np.array([sc2["widths"][f"D{int(d)}"]["mem_256pair"]["skip_rate"]["mean"] * 100.0 for d in widths])

    ax.plot(widths, ms_l2, marker="o", linewidth=2.1, markersize=6.0, color="#c62828", label="ms/tick Online Learn (B=1, left)")
    ax.plot(widths, ms_i2, marker="s", linewidth=2.0, markersize=5.5, color="#ef6c00", label="ms/tick Frozen Infer (B=1, left)")
    ax.set_yscale("log")
    ax.set_ylabel("RTX 5080 Latency (ms/tick, log scale)", color="#c62828")
    ax.tick_params(axis="y", labelcolor="#c62828")
    ax.set_ylim(0.25, 300.0)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(widths, skip2, marker="D", linestyle="--", linewidth=1.9, markersize=5.5, color="#00695c", label="Block-Zero Skip % (256p, right)")
    ax2.plot(widths, vram2 * 10.0, marker="^", linestyle=":", linewidth=1.8, markersize=5.5, color="#3949ab", label="Peak VRAM × 10 (GB, right)")
    ax2.set_ylabel("Block-Zero Skip (%)  /  Peak VRAM × 10 (GB)", color="#00695c")
    ax2.tick_params(axis="y", labelcolor="#00695c")
    ax2.set_ylim(0.0, 95.0)

    # Annotate exact D=4096 latency & VRAM
    ax.annotate(f"{ms_l2[-1]:.1f}ms", xy=(4096, ms_l2[-1]), xytext=(-34, 8), textcoords="offset points", fontsize=7.8, fontweight="bold", color="#c62828")
    ax.annotate(f"{ms_i2[-1]:.1f}ms", xy=(4096, ms_i2[-1]), xytext=(-34, 8), textcoords="offset points", fontsize=7.8, fontweight="bold", color="#ef6c00")
    ax2.annotate(f"{vram2[-1]:.2f}GB", xy=(4096, vram2[-1]*10.0), xytext=(-38, 8), textcoords="offset points", fontsize=7.8, fontweight="bold", color="#3949ab")

    # Compact Held-Out Extrapolation Summary Box (4 KB & 2 KB)
    hp256_4 = f256_4["heldout_predictions"]
    hp512_4 = f512_4["heldout_predictions"]
    hp16d_2 = fwm["heldout_predictions"]
    tbl = (
        "Held-Out Extrap. (Fit D≤1024 → D=4096):\n"
        f"• 4 KB 256p Top-1: pred {hp256_4['D4096']['pred']*100:.1f}% vs act {hp256_4['D4096']['actual']*100:.1f}%\n"
        f"• 4 KB 512p Top-1: pred {hp512_4['D4096']['pred']*100:.1f}% vs act {hp512_4['D4096']['actual']*100:.1f}%\n"
        f"• 2 KB 16Doc cos : pred {hp16d_2['D4096']['pred']:.3f} vs act {hp16d_2['D4096']['actual']:.3f}"
    )
    ax.text(0.03, 0.97, tbl, transform=ax.transAxes, fontsize=7.4, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#cccccc", alpha=0.94))

    ax.set_title("D. Systems Cost (Dense-Masked PyTorch RTX 5080) & Extrapolation Check")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.02, 0.72), fontsize=7.2, ncol=1, framealpha=0.94)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[DONE] Saved {out_path}")


if __name__ == "__main__":
    main()
