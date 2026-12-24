"""
Phase 4 — Publication-Grade 2x2 Summary Figure for the
First-Principles Zero-Softmax Pure Continuous Bilevel Language Brain.

Reads /mnt/deepflow/continuous_bilevel_lm/results/summary.json and renders
/mnt/deepflow/continuous_bilevel_lm/media/fig1_continuous_bilevel_lm.png
with crisp typography, clear error bars (mean ± std across 3 seeds), and zero text overlap.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["MPLCONFIGDIR"] = str(ROOT / ".tmp" / "mpl")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    summary = json.loads((ROOT / "results" / "summary.json").read_text())
    media_dir = ROOT / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    out_path = media_dir / "fig1_continuous_bilevel_lm.png"

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=180)
    fig.patch.set_facecolor("white")

    colors = {
        "static": "#94a3b8",
        "delta": "#f59e0b",
        "no_m": "#3b82f6",
        "full": "#10b981",
    }
    labels = {
        "static": "Static\n(dw=0)",
        "delta": "Online Delta\n(tuned lr)",
        "no_m": "Bilevel DNA\n(m = 0)",
        "full": "Full Bilevel\n(1.41 KB DNA)",
    }
    modes = ["static", "delta", "no_m", "full"]

    # ------------------------------------------------------------------
    # Panel A: Gate 1 — Zero-Softmax Online WikiText-2 (Track A & Track B)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    g1a = summary["gate1_online_language"]["track_a_bytes"]
    g1b = summary["gate1_online_language"]["track_b_vectors"]

    x = np.arange(len(modes))
    w = 0.27

    a_bit = [g1a[m]["summary"]["bit_acc"]["mean"] for m in modes]
    a_bit_s = [g1a[m]["summary"]["bit_acc"]["std"] for m in modes]
    a_cos = [g1a[m]["summary"]["cosine"]["mean"] for m in modes]
    a_cos_s = [g1a[m]["summary"]["cosine"]["std"] for m in modes]
    b_cos = [g1b[m]["summary"]["cosine"]["mean"] for m in modes]
    b_cos_s = [g1b[m]["summary"]["cosine"]["std"] for m in modes]

    b1 = ax.bar(x - w, a_bit, width=w, yerr=a_bit_s, capsize=3, color="#0ea5e9", label="Track A Raw 8-Bit Acc")
    b2 = ax.bar(x, a_cos, width=w, yerr=a_cos_s, capsize=3, color="#6366f1", label="Track A Byte Cosine")
    b3 = ax.bar(x + w, b_cos, width=w, yerr=b_cos_s, capsize=3, color="#10b981", label="Track B 32D Word Cosine")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.025,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#1e293b",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([labels[m] for m in modes])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Held-Out WikiText-2 Score")
    ax.set_title("Gate 1 · Zero-Softmax Online WikiText-2 Adaptation\n(No Softmax, No Reset, torch.no_grad())")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Gate 2 — Continual Anti-Forgetting After Activation Wipe
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    g2 = summary["gate2_continual_anti_forgetting"]
    ca = [g2[m]["summary"]["post_wipe_cos_a"]["mean"] for m in modes]
    ca_s = [g2[m]["summary"]["post_wipe_cos_a"]["std"] for m in modes]
    cb = [g2[m]["summary"]["post_wipe_cos_b"]["mean"] for m in modes]
    cb_s = [g2[m]["summary"]["post_wipe_cos_b"]["std"] for m in modes]
    t1 = [g2[m]["summary"]["post_wipe_mean_top1"]["mean"] for m in modes]
    t1_s = [g2[m]["summary"]["post_wipe_mean_top1"]["std"] for m in modes]

    b1 = ax.bar(x - w, ca, width=w, yerr=ca_s, capsize=3, color="#ef4444", label="Domain A Cosine (Anti-Forget)")
    b2 = ax.bar(x, cb, width=w, yerr=cb_s, capsize=3, color="#f59e0b", label="Domain B Cosine (New Rules)")
    b3 = ax.bar(x + w, t1, width=w, yerr=t1_s, capsize=3, color="#10b981", label="Post-Wipe Mean Top-1 Acc")

    for b_idx, bars in enumerate((b1, b2, b3)):
        for bar in bars:
            h = bar.get_height()
            dy = 0.035 if b_idx == 1 else 0.022
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(h, 0.0) + dy,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.9,
                color="#1e293b",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([labels[m] for m in modes])
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Post-Wipe Retrieval (u = h = 0)")
    ax.set_title("Gate 2 · Continual Absorption & Anti-Forgetting\n(Stream A → Conflicting B → Wipe u,h=0 → Query A & B)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Gate 3 — Zero-Retrain Depth & Width Scaling (1.41 KB DNA)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    g3 = summary["gate3_zero_retrain_scaling"]
    geom_keys = ["L3_D128", "L4_D128", "L6_D128", "L3_D256", "L3_D512"]
    geom_lbls = ["L=3\nD=128", "L=4\nD=128", "L=6\nD=128", "L=3\nD=256", "L=3\nD=512"]
    xg = np.arange(len(geom_keys))

    w_cos = [g3[k]["summary"]["wiki_cos"]["mean"] for k in geom_keys]
    w_cos_s = [g3[k]["summary"]["wiki_cos"]["std"] for k in geom_keys]
    c_cos = [g3[k]["summary"]["cont_mean_cos"]["mean"] for k in geom_keys]
    c_cos_s = [g3[k]["summary"]["cont_mean_cos"]["std"] for k in geom_keys]
    c_top1 = [g3[k]["summary"]["cont_mean_top1"]["mean"] for k in geom_keys]
    c_top1_s = [g3[k]["summary"]["cont_mean_top1"]["std"] for k in geom_keys]
    skip = [g3[k]["summary"]["block_skip_rate"]["mean"] for k in geom_keys]

    ax.errorbar(xg, c_top1, yerr=c_top1_s, marker="o", linewidth=2.2, capsize=4, color="#10b981", label="Continual Post-Wipe Top-1")
    ax.errorbar(xg, c_cos, yerr=c_cos_s, marker="s", linewidth=2.2, capsize=4, color="#3b82f6", label="Continual Post-Wipe Cosine")
    ax.errorbar(xg, w_cos, yerr=w_cos_s, marker="^", linewidth=2.2, capsize=4, color="#8b5cf6", label="WikiText-2 32D Online Cosine")
    ax.plot(xg, skip, marker="D", linestyle="--", linewidth=1.8, color="#64748b", label="Block-Zero Skip Rate")

    for i, (ct, wc) in enumerate(zip(c_top1, w_cos)):
        ax.annotate(f"{ct*100:.0f}%", (xg[i], ct), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#047857")
        ax.annotate(f"{wc:.2f}", (xg[i], wc), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#6d28d9")

    ax.set_xticks(xg)
    ax.set_xticklabels(geom_lbls)
    ax.set_ylim(0.0, 1.14)
    ax.set_ylabel("Zero-Retrain Transfer Score")
    ax.set_title("Gate 3 · Zero-Retrain Depth & Width Scaling\n(Exact Same Frozen 1.41 KB DNA Trained Only at L=3, D=64)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, ncol=2)

    # ------------------------------------------------------------------
    # Panel D: Gate 4 — Zero-Softmax Iterative Predictive Diffusion
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    g4 = summary["gate4_predictive_diffusion"]
    Ks = [1, 2, 4, 8]
    xk = np.arange(len(Ks))

    c2 = [g4["multimodal_concepts_2way"][f"K={K}"]["summary"]["nearest_mode_cos"]["mean"] for K in Ks]
    c2_s = [g4["multimodal_concepts_2way"][f"K={K}"]["summary"]["nearest_mode_cos"]["std"] for K in Ks]
    c4 = [g4["multimodal_concepts_4way"][f"K={K}"]["summary"]["nearest_mode_cos"]["mean"] for K in Ks]
    c4_s = [g4["multimodal_concepts_4way"][f"K={K}"]["summary"]["nearest_mode_cos"]["std"] for K in Ks]
    sh2 = [g4["multimodal_concepts_2way"][f"K={K}"]["summary"]["sharp_mode_hit"]["mean"] for K in Ks]
    sh2_s = [g4["multimodal_concepts_2way"][f"K={K}"]["summary"]["sharp_mode_hit"]["std"] for K in Ks]
    cov_hi = [g4["multimodal_concepts_2way_high_temp"][f"K={K}"]["summary"]["mode_coverage"]["mean"] for K in Ks]
    ent_hi = [g4["multimodal_concepts_2way_high_temp"][f"K={K}"]["summary"]["mode_entropy_norm"]["mean"] for K in Ks]

    ax.errorbar(xk, c2, yerr=c2_s, marker="o", linewidth=2.4, capsize=4, color="#10b981", label="2-Way Nearest-Mode Cos")
    ax.errorbar(xk, c4, yerr=c4_s, marker="^", linewidth=2.2, capsize=4, color="#3b82f6", label="4-Way Nearest-Mode Cos (0-Shot)")
    ax.errorbar(xk, sh2, yerr=sh2_s, marker="s", linewidth=2.2, capsize=4, color="#f59e0b", label="2-Way Sharp-Mode Hit Rate")
    ax.plot(xk, cov_hi, marker="D", linestyle="--", linewidth=1.9, color="#ec4899", label="2-Way Mode Coverage (hi-T)")
    ax.plot(xk, ent_hi, marker="v", linestyle=":", linewidth=1.9, color="#8b5cf6", label="2-Way Mode Entropy (hi-T)")

    # Annotate key points cleanly without overlap
    for i in range(len(Ks)):
        ax.annotate(f"{c2[i]:.2f}", (xk[i], c2[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.4, color="#047857", fontweight="bold")
        if i == 0:
            ax.annotate(f"{sh2[i]*100:.0f}%", (xk[i], sh2[i]), textcoords="offset points", xytext=(16, 2), ha="left", fontsize=8.2, color="#b45309")
        elif i == 1:
            ax.annotate(f"{sh2[i]*100:.0f}%", (xk[i], sh2[i]), textcoords="offset points", xytext=(18, -3), ha="left", fontsize=8.2, color="#b45309")
        else:
            ax.annotate(f"{sh2[i]*100:.0f}%", (xk[i], sh2[i]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.2, color="#b45309")
        if i in (0, 3):
            ax.annotate(f"{cov_hi[i]*100:.0f}%", (xk[i], cov_hi[i]), textcoords="offset points", xytext=(-12 if i == 3 else 12, -13), ha="center", fontsize=8.0, color="#be185d")

    sil_k24 = max(
        g4["multimodal_concepts_2way"]["K=2"]["summary"]["max_silent_g"]["mean"],
        g4["multimodal_concepts_2way"]["K=4"]["summary"]["max_silent_g"]["mean"],
    )
    ax.set_xticks(xk)
    ax.set_xticklabels([f"K={K}\n({'1-Step MSE' if K==1 else 'Diffusion'})" for K in Ks])
    ax.set_ylim(-0.04, 1.12)
    ax.set_ylabel("Sharpness / Hit Rate / Diversity")
    ax.set_title(f"Gate 4 · Unified Zero-Softmax Iterative Predictive Diffusion\n(Same Bidirectional Layers; K=2,4 max silent g_out = {sil_k24:.4f})")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=8.2)

    fig.suptitle(
        "First-Principles Zero-Softmax Pure Continuous Bilevel Language Brain (1.41 KB Immutable DNA · 3 Seeds · torch.no_grad() Audit)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[PASS] Saved figure to {out_path}")


if __name__ == "__main__":
    main()
