"""
Iteration 2 (v2) — Publication-Grade 2x2 Summary Figure.

Reads /mnt/deepflow/continuous_bilevel_lm/results/summary_v2.json and renders
/mnt/deepflow/continuous_bilevel_lm/media/fig2_continuous_bilevel_v2.png
with crisp typography, error bars (mean ± std across 3 seeds), and zero text overlap.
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
    s2 = json.loads((ROOT / "results" / "summary_v2.json").read_text())
    media_dir = ROOT / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    out_path = media_dir / "fig2_continuous_bilevel_v2.png"

    plt.rcParams.update({
        "font.size": 10.2,
        "axes.titlesize": 11.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.2, 11.6), dpi=180)
    fig.patch.set_facecolor("white")

    modes = ["static", "delta", "no_m", "full"]
    mlbls = ["Static\n(dw=0)", "Online Delta\n(tuned lr)", "DNA v2\n(m = 0)", "Full DNA v2\n(1.65 KB)"]
    x = np.arange(len(modes))
    w = 0.25

    # ------------------------------------------------------------------
    # Panel A: Gate 1 (v2) — Streaming WikiText-2 (64D Sentence Concepts & 8D Bytes)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    g1c = s2["gate1_v2_online_language"]["track_c_concepts64"]
    g1a = s2["gate1_v2_online_language"]["track_a_bytes8"]

    c_cos = [g1c[m]["summary"]["cosine"]["mean"] for m in modes]
    c_cos_s = [g1c[m]["summary"]["cosine"]["std"] for m in modes]
    c_q4 = [g1c[m]["summary"]["q4_cos"]["mean"] for m in modes]
    c_q4_s = [g1c[m]["summary"]["q4_cos"]["std"] for m in modes]
    a_bit = [g1a[m]["summary"]["bit_acc"]["mean"] for m in modes]
    a_bit_s = [g1a[m]["summary"]["bit_acc"]["std"] for m in modes]

    b1 = ax.bar(x - w, c_cos, width=w, yerr=c_cos_s, capsize=3, color="#10b981", label="64D Sentence-Concept Cos")
    b2 = ax.bar(x, c_q4, width=w, yerr=c_q4_s, capsize=3, color="#0ea5e9", label="64D Adapted Q4 Cos")
    b3 = ax.bar(x + w, a_bit, width=w, yerr=a_bit_s, capsize=3, color="#6366f1", label="Raw 8-Bit Byte Acc")

    for idx, (bars, errs) in enumerate(zip((b1, b2, b3), (c_cos_s, c_q4_s, a_bit_s))):
        for bar, er in zip(bars, errs):
            h = bar.get_height()
            dy = 0.032 if idx == 1 else 0.020
            ax.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0.0) + er + dy, f"{h:.2f}", ha="center", va="bottom", fontsize=7.9, color="#1e293b")

    ax.set_xticks(x)
    ax.set_xticklabels(mlbls)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Held-Out WikiText-2 Score")
    ax.set_title("Gate 1 (v2) · Zero-Softmax Zero-NLMS Online WikiText-2\n(Frozen 64D Sentence Concepts & Raw 8-Bit Bytes)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Gate 2-Hard — 4-Domain 64-Pair Conflict & Real 4-Doc WikiText-2
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    g2a = s2["gate2_hard_continual"]["gate2a_high_load_4domain"]
    g2b = s2["gate2_hard_continual"]["gate2b_real_4doc_wiki"]

    dom_a = [g2a[m]["summary"]["dom_a_cos"]["mean"] for m in modes]
    dom_a_s = [g2a[m]["summary"]["dom_a_cos"]["std"] for m in modes]
    mean4 = [g2a[m]["summary"]["mean_all_cos"]["mean"] for m in modes]
    mean4_s = [g2a[m]["summary"]["mean_all_cos"]["std"] for m in modes]
    w4 = [g2b[m]["summary"]["mean_4doc_cos"]["mean"] for m in modes]
    w4_s = [g2b[m]["summary"]["mean_4doc_cos"]["std"] for m in modes]

    b1 = ax.bar(x - w, dom_a, width=w, yerr=dom_a_s, capsize=3, color="#ef4444", label="4-Domain Earliest A Cos")
    b2 = ax.bar(x, mean4, width=w, yerr=mean4_s, capsize=3, color="#f59e0b", label="4-Domain Mean (64 Pairs)")
    b3 = ax.bar(x + w, w4, width=w, yerr=w4_s, capsize=3, color="#10b981", label="Real 4-Doc Wiki Post-Wipe")

    for idx, (bars, errs) in enumerate(zip((b1, b2, b3), (dom_a_s, mean4_s, w4_s))):
        for bar, er in zip(bars, errs):
            h = bar.get_height()
            dy = 0.032 if idx == 1 else 0.020
            ax.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0.0) + er + dy, f"{h:.2f}", ha="center", va="bottom", fontsize=7.9, color="#1e293b")

    ax.set_xticks(x)
    ax.set_xticklabels(mlbls)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Post-Wipe Retrieval Cosine (u = h = 0)")
    ax.set_title("Gate 2-Hard · High-Load 4-Domain Conflict & 4-Doc Wiki\n(64 Conflicting Pairs in D=128 → Hard Wipe u,h=0)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Gate 3 (v2) — Zero-Retrain Depth (L=2..6, No-TD) & Width (D=128..1024)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    g3d = s2["gate3_v2_scaling_and_td"]["depth_scaling"]
    g3w = s2["gate3_v2_scaling_and_td"]["width_scaling"]

    d_keys = ["L2_D128", "L3_D128", "L4_D128", "L6_D128"]
    w_keys = ["L3_D256", "L3_D512", "L3_D1024"]
    all_lbls = ["L=2\nD=128", "L=3\nD=128", "L=4\nD=128", "L=6\nD=128", "L=3\nD=256", "L=3\nD=512", "L=3\nD=1024"]

    xd = np.arange(len(d_keys))
    xw = np.array([1, 4, 5, 6])  # L3_D128, L3_D256, L3_D512, L3_D1024

    hier_full = [g3d[k]["summary"]["hier_top1"]["mean"] for k in d_keys]
    hier_full_s = [g3d[k]["summary"]["hier_top1"]["std"] for k in d_keys]
    hier_notd = [g3d[k]["summary"]["hier_top1_no_td"]["mean"] for k in d_keys]
    hier_notd_s = [g3d[k]["summary"]["hier_top1_no_td"]["std"] for k in d_keys]

    w_hl_keys = ["L3_D128", "L3_D256", "L3_D512", "L3_D1024"]
    hl_top1 = [g3w[k]["summary"]["hl_mean_top1"]["mean"] for k in w_hl_keys]
    hl_top1_s = [g3w[k]["summary"]["hl_mean_top1"]["std"] for k in w_hl_keys]
    skip_all = [g3d[k]["summary"]["block_skip_rate"]["mean"] for k in d_keys] + [g3w[k]["summary"]["block_skip_rate"]["mean"] for k in w_keys]

    ax.axvline(3.5, color="#cbd5e1", linestyle="-", linewidth=1.4)
    ax.text(1.5, 1.07, "Depth Scaling (D=128)", ha="center", fontsize=8.8, color="#334155", fontweight="bold")
    ax.text(5.0, 1.07, "Width Scaling (L=3)", ha="center", fontsize=8.8, color="#334155", fontweight="bold")

    ax.errorbar(xd, hier_full, yerr=hier_full_s, marker="o", linewidth=2.3, capsize=3.5, color="#10b981", label="Non-Markov Hier Top-1 (Full TD)")
    ax.errorbar(xd, hier_notd, yerr=hier_notd_s, marker="x", linestyle="--", linewidth=2.0, capsize=3.5, color="#ef4444", label="Causal Ablation: No-TopDown (td=0)")
    ax.errorbar(xw, hl_top1, yerr=hl_top1_s, marker="s", linewidth=2.3, capsize=3.5, color="#3b82f6", label="64-Pair Continual Top-1 (Width)")
    ax.plot(np.arange(len(all_lbls)), skip_all, marker="D", linestyle=":", linewidth=1.9, color="#64748b", label="Hardware Block-Zero Skip")

    for i, v in enumerate(hier_full):
        ax.annotate(f"{v*100:.0f}%", (xd[i], v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, color="#047857")
    for idx_pos, v in zip(xw[1:], hl_top1[1:]):
        ax.annotate(f"{v*100:.0f}%", (idx_pos, v), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=8.0, color="#1d4ed8", fontweight="bold")
    ax.annotate(f"{skip_all[-1]*100:.0f}%", (6, skip_all[-1]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, color="#475569", fontweight="bold")

    ax.set_xticks(np.arange(len(all_lbls)))
    ax.set_xticklabels(all_lbls)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Zero-Retrain Score / Sparsity")
    ax.set_title("Gate 3 (v2) · Zero-Retrain Depth (L=2..6) & Width (D=128..1024)\n(Exact Same 1.65 KB DNA Trained Only at L=3, D=64)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=2, fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel D: Gate 4 (v2) — Persistent-State Diffusion (K = 1 -> 2 -> 4 -> 8 -> 16)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    g4 = s2["gate4_v2_persistent_diffusion"]
    Ks = [1, 2, 4, 8, 16]
    xk = np.arange(len(Ks))

    c2 = [g4["concepts_2way_persistent"][f"K={K}"]["summary"]["nearest_mode_cos"]["mean"] for K in Ks]
    c2_s = [g4["concepts_2way_persistent"][f"K={K}"]["summary"]["nearest_mode_cos"]["std"] for K in Ks]
    c4 = [g4["concepts_4way_persistent"][f"K={K}"]["summary"]["nearest_mode_cos"]["mean"] for K in Ks]
    c4_s = [g4["concepts_4way_persistent"][f"K={K}"]["summary"]["nearest_mode_cos"]["std"] for K in Ks]
    eng = [g4["real_english_concept_diffusion"]["ambiguous_english_diffusion"][f"K={K}"]["summary"]["nearest_mode_cos"]["mean"] for K in Ks]
    eng_s = [g4["real_english_concept_diffusion"]["ambiguous_english_diffusion"][f"K={K}"]["summary"]["nearest_mode_cos"]["std"] for K in Ks]
    sh2 = [g4["concepts_2way_persistent"][f"K={K}"]["summary"]["sharp_mode_hit"]["mean"] for K in Ks]
    cov_hi = [g4["concepts_2way_persistent_hiT"][f"K={K}"]["summary"]["mode_coverage"]["mean"] for K in Ks]

    ax.errorbar(xk, c2, yerr=c2_s, marker="o", linewidth=2.3, capsize=3.5, color="#10b981", label="2-Way Persistent Cos")
    ax.errorbar(xk, c4, yerr=c4_s, marker="^", linewidth=2.1, capsize=3.5, color="#3b82f6", label="4-Way Persistent Cos (0-Shot)")
    ax.errorbar(xk, eng, yerr=eng_s, marker="P", linewidth=2.1, capsize=3.5, color="#8b5cf6", label="Real English Branch Cos (64D)")
    ax.plot(xk, sh2, marker="s", linestyle="-", linewidth=2.0, color="#f59e0b", label="2-Way Sharp-Mode Hit")
    ax.plot(xk, cov_hi, marker="D", linestyle="--", linewidth=1.8, color="#ec4899", label="2-Way Mode Coverage (hi-T)")

    for i in (0, 2, 4):
        ax.annotate(f"{c2[i]:.2f}", (xk[i], c2[i]), textcoords="offset points", xytext=(0, 14 if i == 0 else 8), ha="center", fontsize=8.0, color="#047857", fontweight="bold")
        if i == 0:
            ax.annotate(f"{sh2[i]*100:.0f}%", (xk[i], sh2[i]), textcoords="offset points", xytext=(14, -4), ha="left", fontsize=7.9, color="#b45309")
        elif i == 2:
            ax.annotate(f"{sh2[i]*100:.0f}%", (xk[i], sh2[i]), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=7.9, color="#b45309")
        else:
            ax.annotate(f"{sh2[i]*100:.0f}%", (xk[i], sh2[i]), textcoords="offset points", xytext=(-18, -14), ha="center", fontsize=7.9, color="#b45309")

    max_sil_16 = max(g4["concepts_2way_persistent"][f"K={K}"]["summary"]["max_silent_g"]["mean"] for K in (2, 4, 8, 16))
    ax.set_xticks(xk)
    ax.set_xticklabels([f"K={K}\n({'MSE' if K==1 else 'Persist'})" for K in Ks])
    ax.set_ylim(-0.04, 1.13)
    ax.set_ylabel("Sharpness / Hit Rate / Coverage")
    ax.set_title(f"Gate 4 (v2) · True Persistent-State Bidirectional Diffusion\n(Unseen K=8,16 Extrapolation; max silent g_out = {max_sil_16:.4f})")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.9)

    fig.suptitle(
        "Iteration 2 (v2) · Zero-Softmax Zero-NLMS Continuous Bilevel Language Brain (1.65 KB DNA · 3 Seeds · torch.no_grad())",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[PASS] Saved v2 figure to {out_path}")


if __name__ == "__main__":
    main()
