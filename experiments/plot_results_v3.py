"""
Iteration 3 (v3) — Publication-Grade 2x2 Summary Figure.

Reads /mnt/deepflow/continuous_bilevel_lm/results/summary_v3.json and renders
/mnt/deepflow/continuous_bilevel_lm/media/fig3_continuous_bilevel_v3.png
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
    s3 = json.loads((ROOT / "results" / "summary_v3.json").read_text())
    media_dir = ROOT / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    out_path = media_dir / "fig3_continuous_bilevel_v3.png"

    plt.rcParams.update({
        "font.size": 10.2,
        "axes.titlesize": 11.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.6, 11.8), dpi=180)
    fig.patch.set_facecolor("white")

    modes = ["static", "delta", "no_m", "full"]
    dna_kb = s3["dna_bytes"] / 1024.0
    mlbls = ["Static\n(dw=0)", "Online Delta\n(tuned lr)", "DNA v3\n(m = 0)", f"Full DNA v3\n({dna_kb:.2f} KB)"]
    x = np.arange(len(modes))
    w = 0.25

    # ------------------------------------------------------------------
    # Panel A: Gate 1 (v3) — Streaming WikiText-2 (64D Concepts & 8D Raw Bytes, 0 Overshoot!)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    g1c = s3["gate1_v3_online_language"]["track_c_concepts64"]
    g1a = s3["gate1_v3_online_language"]["track_a_bytes8"]

    c_cos = [g1c[m]["summary"]["cosine"]["mean"] for m in modes]
    c_cos_s = [g1c[m]["summary"]["cosine"]["std"] for m in modes]
    c_q4 = [g1c[m]["summary"]["q4_cos"]["mean"] for m in modes]
    c_q4_s = [g1c[m]["summary"]["q4_cos"]["std"] for m in modes]
    a_bit = [g1a[m]["summary"]["bit_acc"]["mean"] for m in modes]
    a_bit_s = [g1a[m]["summary"]["bit_acc"]["std"] for m in modes]

    b1 = ax.bar(x - w, c_cos, width=w, yerr=c_cos_s, capsize=3, color="#10b981", label="64D Sentence-Concept Cos")
    b2 = ax.bar(x, c_q4, width=w, yerr=c_q4_s, capsize=3, color="#0ea5e9", label="64D Adapted Q4 Cos")
    b3 = ax.bar(x + w, a_bit, width=w, yerr=a_bit_s, capsize=3, color="#6366f1", label="Raw 8-Bit Byte Acc (0 Overshoot)")

    for idx, (bars, errs) in enumerate(zip((b1, b2, b3), (c_cos_s, c_q4_s, a_bit_s))):
        for bar, er in zip(bars, errs):
            h = bar.get_height()
            dy = 0.032 if idx == 1 else 0.018
            ax.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0.0) + er + dy, f"{h:.2f}", ha="center", va="bottom", fontsize=7.9, color="#1e293b")

    ax.set_xticks(x)
    ax.set_xticklabels(mlbls)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Held-Out WikiText-2 Score")
    ax.set_title("Gate 1 (v3) · Dimension-Invariant Online WikiText-2\n(64D Concepts & 8D Raw Bytes · Zero Softmax · Zero NLMS)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Gate 2-Hard (v3) — Balanced 4-Domain Conflict (A, D, Mean) & 4-Doc Wiki
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    g2a = s3["gate2_hard_v3_continual"]["gate2a_high_load_4domain"]
    g2b = s3["gate2_hard_v3_continual"]["gate2b_real_4doc_wiki"]

    dom_a = [g2a[m]["summary"]["dom_a_cos"]["mean"] for m in modes]
    dom_a_s = [g2a[m]["summary"]["dom_a_cos"]["std"] for m in modes]
    dom_d = [g2a[m]["summary"]["dom_d_cos"]["mean"] for m in modes]
    dom_d_s = [g2a[m]["summary"]["dom_d_cos"]["std"] for m in modes]
    mean4 = [g2a[m]["summary"]["mean_all_cos"]["mean"] for m in modes]
    mean4_s = [g2a[m]["summary"]["mean_all_cos"]["std"] for m in modes]
    w4 = [g2b[m]["summary"]["mean_4doc_cos"]["mean"] for m in modes]
    w4_s = [g2b[m]["summary"]["mean_4doc_cos"]["std"] for m in modes]

    w4b = 0.19
    b1 = ax.bar(x - 1.5 * w4b, dom_a, width=w4b, yerr=dom_a_s, capsize=2.5, color="#ef4444", label="4-Domain Earliest A")
    b2 = ax.bar(x - 0.5 * w4b, dom_d, width=w4b, yerr=dom_d_s, capsize=2.5, color="#f59e0b", label="4-Domain Latest D")
    b3 = ax.bar(x + 0.5 * w4b, mean4, width=w4b, yerr=mean4_s, capsize=2.5, color="#3b82f6", label="4-Domain Mean (64 Pairs)")
    b4 = ax.bar(x + 1.5 * w4b, w4, width=w4b, yerr=w4_s, capsize=2.5, color="#10b981", label="Real 4-Doc Wiki Post-Wipe")

    for idx, (bars, errs) in enumerate(zip((b1, b2, b3, b4), (dom_a_s, dom_d_s, mean4_s, w4_s))):
        for bar, er in zip(bars, errs):
            h = bar.get_height()
            dy = 0.036 if idx in (1, 3) else 0.014
            ax.text(bar.get_x() + bar.get_width() / 2.0, max(h, 0.0) + er + dy, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2, color="#1e293b")

    ax.set_xticks(x)
    ax.set_xticklabels(mlbls)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Post-Wipe Retrieval Cosine (u = h = 0)")
    ax.set_title("Gate 2-Hard (v3) · Balanced 4-Domain Conflict & 4-Doc Wiki\n(64 Conflicting Pairs in D=128 → Hard Wipe u,h=0)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2, fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel C: Gate 3 (v3) — Zero-Retrain Depth (L=2..6, Gap=6/10, No-TD) & Width (D=128..1024)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    g3d = s3["gate3_v3_depth_and_width"]["depth_scaling"]
    g3w = s3["gate3_v3_depth_and_width"]["width_scaling"]

    d_keys = ["L2_D128", "L3_D128", "L4_D128", "L6_D128"]
    w_keys = ["L3_D256", "L3_D512", "L3_D1024"]
    all_lbls = ["L=2\nD=128", "L=3\nD=128", "L=4\nD=128", "L=6\nD=128", "L=3\nD=256", "L=3\nD=512", "L=3\nD=1024"]

    xd = np.arange(len(d_keys))
    xw = np.array([1, 4, 5, 6])

    g6_full = [g3d[k]["summary"]["hier_gap6_top1"]["mean"] for k in d_keys]
    g6_full_s = [g3d[k]["summary"]["hier_gap6_top1"]["std"] for k in d_keys]
    g10_full = [g3d[k]["summary"]["hier_gap10_top1"]["mean"] for k in d_keys]
    g10_full_s = [g3d[k]["summary"]["hier_gap10_top1"]["std"] for k in d_keys]
    g6_notd = [g3d[k]["summary"]["hier_gap6_notd_top1"]["mean"] for k in d_keys]
    g6_notd_s = [g3d[k]["summary"]["hier_gap6_notd_top1"]["std"] for k in d_keys]

    w_hl_keys = ["L3_D128", "L3_D256", "L3_D512", "L3_D1024"]
    hl_top1 = [g3w[k]["summary"]["hl_mean_top1"]["mean"] for k in w_hl_keys]
    hl_top1_s = [g3w[k]["summary"]["hl_mean_top1"]["std"] for k in w_hl_keys]
    skip_all = [g3d[k]["summary"]["block_skip_rate"]["mean"] for k in d_keys] + [g3w[k]["summary"]["block_skip_rate"]["mean"] for k in w_keys]

    ax.axvline(3.5, color="#cbd5e1", linestyle="-", linewidth=1.4)
    ax.text(1.5, 1.09, "Depth Scaling (D=128)", ha="center", fontsize=8.8, color="#334155", fontweight="bold")
    ax.text(5.0, 1.09, "Width Scaling (L=3)", ha="center", fontsize=8.8, color="#334155", fontweight="bold")

    ax.errorbar(xd, g6_full, yerr=g6_full_s, marker="o", linewidth=2.3, capsize=3.5, color="#10b981", label="Hier Gap=6 Top-1 (Full TD)")
    ax.errorbar(xd, g10_full, yerr=g10_full_s, marker="^", linewidth=2.0, capsize=3.5, color="#0ea5e9", label="Hier Gap=10 Top-1 (0-Shot)")
    ax.errorbar(xd, g6_notd, yerr=g6_notd_s, marker="x", linestyle="--", linewidth=2.0, capsize=3.5, color="#ef4444", label="Causal Ablation: No-TopDown")
    ax.errorbar(xw, hl_top1, yerr=hl_top1_s, marker="s", linewidth=2.3, capsize=3.5, color="#6366f1", label="64-Pair Continual Top-1 (Width)")
    ax.plot(np.arange(len(all_lbls)), skip_all, marker="D", linestyle=":", linewidth=1.9, color="#64748b", label="Hardware Block-Zero Skip")

    for i, (v, er) in enumerate(zip(g6_full, g6_full_s)):
        if i == 0:
            ax.annotate(f"{v*100:.0f}%", (xd[i], v), textcoords="offset points", xytext=(0, 11), ha="center", fontsize=7.9, color="#047857", fontweight="bold")
        elif i in (1, 2):
            ax.annotate(f"{v*100:.0f}%", (xd[i], v + er), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.9, color="#047857", fontweight="bold")
        else:
            ax.annotate(f"{v*100:.0f}%", (xd[i], v), textcoords="offset points", xytext=(16, 2), ha="left", fontsize=7.9, color="#047857", fontweight="bold")
    for idx_pos, v in zip(xw[1:], hl_top1[1:]):
        ax.annotate(f"{v*100:.0f}%", (idx_pos, v), textcoords="offset points", xytext=(-14, 7), ha="right", fontsize=7.9, color="#4338ca", fontweight="bold")
    ax.annotate(f"Skip {skip_all[-1]*100:.0f}%", (6, skip_all[-1]), textcoords="offset points", xytext=(-4, -15), ha="right", fontsize=7.8, color="#475569", fontweight="bold")

    ax.set_xticks(np.arange(len(all_lbls)))
    ax.set_xticklabels(all_lbls)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Zero-Retrain Accuracy / Sparsity")
    ax.set_title(f"Gate 3 (v3) · Zero-Retrain Depth (L=2..6) & Width (D=128..1024)\n(Exact Same {dna_kb:.2f} KB DNA Trained Only at L=3, D=64)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=2, fontsize=7.4)

    # ------------------------------------------------------------------
    # Panel D: Gate 4-Gen (v3) — Persistent Diffusion (K=1..16) + Open-Ended English Gen
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    g4 = s3["gate4_v3_open_gen_diffusion"]
    Ks = [1, 2, 4, 8, 16]
    xk = np.arange(len(Ks))

    c2 = [g4["concepts_2way_persistent"][f"K={K}"]["summary"]["nearest_mode_cos"]["mean"] for K in Ks]
    c2_s = [g4["concepts_2way_persistent"][f"K={K}"]["summary"]["nearest_mode_cos"]["std"] for K in Ks]
    sh2 = [g4["concepts_2way_persistent"][f"K={K}"]["summary"]["sharp_mode_hit"]["mean"] for K in Ks]
    cov_hi = [g4["concepts_2way_persistent_hiT"][f"K={K}"]["summary"]["mode_coverage"]["mean"] for K in Ks]

    eng_Ks = [1, 4, 8, 16]
    x_eng = np.array([0, 2, 3, 4])
    eng_g = g4["open_ended_english_generation"]["ambiguous_english_open_gen"]
    eng_cos = [eng_g[f"K={K}"]["summary"]["nearest_mode_cos"]["mean"] for K in eng_Ks]
    eng_f1 = [eng_g[f"K={K}"]["summary"]["open_gen_token_f1"]["mean"] for K in eng_Ks]
    eng_f1_s = [eng_g[f"K={K}"]["summary"]["open_gen_token_f1"]["std"] for K in eng_Ks]

    ax.errorbar(xk, c2, yerr=c2_s, marker="o", linewidth=2.3, capsize=3.5, color="#10b981", label="2-Way Persistent Cos")
    ax.plot(xk, sh2, marker="s", linewidth=2.0, color="#f59e0b", label="2-Way Sharp-Mode Hit")
    ax.plot(xk, cov_hi, marker="D", linestyle="--", linewidth=1.8, color="#ec4899", label="2-Way Mode Coverage (hi-T)")
    ax.plot(x_eng, eng_cos, marker="P", linewidth=2.1, color="#3b82f6", label="English Branch Concept Cos")
    ax.errorbar(x_eng, eng_f1, yerr=eng_f1_s, marker="^", linewidth=2.3, capsize=3.5, color="#8b5cf6", label="Open-Ended Gen Token F1 (No Bank!)")

    for i in (0, 2, 4):
        ax.annotate(f"{c2[i]:.2f}", (xk[i], c2[i] + c2_s[i]), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7.9, color="#047857", fontweight="bold")
    ax.annotate(f"F1={eng_f1[0]*100:.0f}%", (x_eng[0], eng_f1[0] + eng_f1_s[0]), textcoords="offset points", xytext=(16, 4), ha="left", fontsize=7.8, color="#6d28d9", fontweight="bold")
    ax.annotate(f"F1={eng_f1[2]*100:.0f}%", (x_eng[2], eng_f1[2] - eng_f1_s[2]), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7.8, color="#6d28d9", fontweight="bold")
    ax.annotate(f"F1={eng_f1[3]*100:.0f}%", (x_eng[3], eng_f1[3] - eng_f1_s[3]), textcoords="offset points", xytext=(-6, -12), ha="right", fontsize=7.8, color="#6d28d9", fontweight="bold")

    max_sil_16 = max(g4["concepts_2way_persistent"][f"K={K}"]["summary"]["max_silent_g"]["mean"] for K in (2, 4, 8, 16))
    ax.set_xticks(xk)
    ax.set_xticklabels([f"K={K}\n({'MSE' if K==1 else 'Persist'})" for K in Ks])
    ax.set_ylim(-0.04, 1.15)
    ax.set_ylabel("Sharpness / Coverage / Open-Gen F1")
    ax.set_title(f"Gate 4-Gen (v3) · Persistent Diffusion & Open-Ended English Gen\n(Silent g_out={max_sil_16:.3f} mean [0.0000 on 2/3 seeds] · Zero Candidate Bank)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.35), frameon=True, framealpha=0.94, ncol=2, fontsize=7.2)

    fig.suptitle(
        f"Iteration 3 (v3) · Zero-Softmax Zero-NLMS Continuous Bilevel Language Brain ({dna_kb:.2f} KB DNA · 3 Seeds · torch.no_grad())",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[PASS] Saved v3 figure to {out_path}")


if __name__ == "__main__":
    main()
