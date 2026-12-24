"""
Publication-Grade 4-Panel Figure for Iteration 4 (v4) Zero-Crutch Continuous Bilevel Brain.
Renders /mnt/deepflow/continuous_bilevel_lm/media/fig4_continuous_bilevel_v4.png from results/summary_v4.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
SUMMARY_PATH = ROOT / "results" / "summary_v4.json"
OUT_PNG = ROOT / "media" / "fig4_continuous_bilevel_v4.png"
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    d = json.loads(SUMMARY_PATH.read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=180)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Gate 2-Hard Continual (4-Domain Conflict + Real 4-Doc Wiki)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    g2a = d["gate2_hard_v4_continual"]["gate2a_high_load_4domain"]
    g2b = d["gate2_hard_v4_continual"]["gate2b_real_4doc_wiki"]
    modes = ["static", "delta", "no_m", "full"]
    labels = ["Static", "Online Delta\n(tuned)", "DNA v4\n(m=0)", "Full DNA v4\n(2.03 KB)"]
    x = np.arange(len(modes))
    w = 0.26

    a_m = [g2a[m]["summary"]["dom_a_cos"]["mean"] for m in modes]
    a_s = [g2a[m]["summary"]["dom_a_cos"]["std"] for m in modes]
    mean_m = [g2a[m]["summary"]["mean_all_cos"]["mean"] for m in modes]
    mean_s = [g2a[m]["summary"]["mean_all_cos"]["std"] for m in modes]
    w4_m = [g2b[m]["summary"]["mean_4doc_cos"]["mean"] for m in modes]
    w4_s = [g2b[m]["summary"]["mean_4doc_cos"]["std"] for m in modes]

    b1 = ax.bar(x - w, a_m, w, yerr=a_s, capsize=3, color="#2563EB", label="Domain A (earliest)")
    b2 = ax.bar(x, mean_m, w, yerr=mean_s, capsize=3, color="#0D9488", label="4-Domain Mean (A..D)")
    b3 = ax.bar(x + w, w4_m, w, yerr=w4_s, capsize=3, color="#D97706", label="Real 4-Doc Wiki (no silence)")
    for bars, errs in ((b1, a_s), (b2, mean_s), (b3, w4_s)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, max(h, 0.0) + err + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Post-Wipe Prediction Cosine (u=h=0)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("A. Gate 2-Hard: 64-Pair Conflict & Real 4-Doc Wiki")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    # ------------------------------------------------------------------
    # Panel B: Gate 3 Zero-Retrain Depth Scaling (L = 2 -> 3 -> 4 -> 6 -> 8)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ds = d["gate3_v4_depth_and_width"]["depth_scaling"]
    d_keys = ["L2_D128", "L3_D128", "L4_D128", "L6_D128", "L8_D128"]
    d_lbls = ["L=2\n(unseen)", "L=3\n(train)", "L=4\n(train)", "L=6\n(unseen)", "L=8\n(unseen)"]
    xd = np.arange(len(d_keys))

    g6 = [ds[k]["summary"]["hier_gap6_top1"]["mean"] * 100 for k in d_keys]
    g6s = [ds[k]["summary"]["hier_gap6_top1"]["std"] * 100 for k in d_keys]
    g10 = [ds[k]["summary"]["hier_gap10_top1"]["mean"] * 100 for k in d_keys]
    g10s = [ds[k]["summary"]["hier_gap10_top1"]["std"] * 100 for k in d_keys]
    notd = [ds[k]["summary"]["hier_gap6_notd_top1"]["mean"] * 100 for k in d_keys]

    ax.errorbar(xd, g6, yerr=g6s, marker="o", linewidth=2.3, capsize=4, color="#2563EB", label="Full Brain (gap=6)")
    ax.errorbar(xd, g10, yerr=g10s, marker="s", linewidth=2.0, linestyle="--", capsize=4, color="#7C3AED", label="Full Brain (unseen gap=10)")
    ax.plot(xd, notd, marker="^", linewidth=1.8, linestyle=":", color="#DC2626", label="Causal Ablation: No-TopDown")
    for i in range(len(xd)):
        y_pos = g6[i] + g6s[i] + 2.2
        ax.text(xd[i], y_pos, f"{g6[i]:.1f}%", ha="center", va="bottom", fontsize=8.3, color="#1E40AF", fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(d_lbls)
    ax.set_ylabel("Non-Markov Rule-Probe Top-1 Acc (%)")
    ax.set_ylim(25, 108)
    ax.set_title("B. Gate 3: Zero-Retrain Depth Scaling (Linear c_depth)")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    # ------------------------------------------------------------------
    # Panel C: Gate 4a & 4b Persistent Diffusion (K=1..16) + Isotropic Story Branching
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    g4a = d["gate4_v4_open_gen_diffusion"]["gate4a_2way_persistent"]
    g4b = d["gate4_v4_open_gen_diffusion"]["gate4b_ambiguous_english_open_gen"]["ambiguous_english_open_gen"]
    ks_a = ["K=1", "K=2", "K=4", "K=8", "K=16"]
    xa = np.arange(len(ks_a))
    sh_a = [g4a[k]["summary"]["sharp_mode_hit"]["mean"] * 100 for k in ks_a]
    sh_as = [g4a[k]["summary"]["sharp_mode_hit"]["std"] * 100 for k in ks_a]
    nc_a = [g4a[k]["summary"]["nearest_mode_cos"]["mean"] * 100 for k in ks_a]

    ks_b = ["K=1", "K=4", "K=8", "K=16"]
    xb = [0, 2, 3, 4]
    f1_b = [g4b[k]["summary"]["open_gen_token_f1"]["mean"] * 100 for k in ks_b]
    cov_b = [g4b[k]["summary"]["mode_coverage"]["mean"] * 100 for k in ks_b]

    ax.errorbar(xa, sh_a, yerr=sh_as, marker="o", linewidth=2.3, capsize=4, color="#059669", label="4a: 2-Way Sharp-Mode Hit (%)")
    ax.plot(xa, nc_a, marker="d", linewidth=1.8, linestyle="--", color="#2563EB", label="4a: Nearest-Mode Cos (x100)")
    ax.plot(xb, cov_b, marker="s", linewidth=2.0, color="#D97706", label="4b: English Story Mode Coverage (%)")
    ax.plot(xb, f1_b, marker="^", linewidth=2.0, linestyle="-.", color="#9333EA", label="4b: Open-Ended English Gen F1 (%)")
    for i in range(len(xa)):
        if i == 0:
            ax.annotate(f"{sh_a[i]:.1f}%", (xa[i], sh_a[i]), textcoords="offset points", xytext=(14, 2), ha="left", fontsize=8.0, color="#065F46", fontweight="bold")
        else:
            ax.annotate(
                f"{sh_a[i]:.1f}%", (xa[i], sh_a[i]), textcoords="offset points", xytext=(8, -14), ha="left",
                fontsize=8.0, color="#065F46", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
            )
    ax.set_xticks(xa)
    ax.set_xticklabels(ks_a)
    ax.set_ylabel("Accuracy / Cosine x100 / F1 (%)")
    ax.set_ylim(-5, 112)
    ax.set_title("C. Gate 4a & 4b: Persistent Diffusion & Isotropic Stories")
    ax.legend(loc="lower right", frameon=True, fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel D: Gate 3 Width Scaling (D=128..1024) + Gate 4c Open-Ended Wiki Gen (D=128 vs D=512)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ws = d["gate3_v4_depth_and_width"]["width_scaling"]
    w_keys = ["L3_D128", "L3_D256", "L3_D512", "L3_D1024"]
    w_lbls = ["D=128\n(2x)", "D=256\n(4x)", "D=512\n(8x)", "D=1024\n(16x)"]
    xw = np.arange(len(w_keys))
    hl_t1 = [ws[k]["summary"]["hl_mean_top1"]["mean"] * 100 for k in w_keys]
    hl_t1s = [ws[k]["summary"]["hl_mean_top1"]["std"] * 100 for k in w_keys]
    skip_w = [ws[k]["summary"]["block_skip_rate"]["mean"] * 100 for k in w_keys]

    g4c = d["gate4_v4_open_gen_diffusion"]["gate4c_wiki_open_gen_d128_vs_d512"]["scaling_metrics"]
    c128_f1 = g4c["L3_D128"]["summary"]["open_gen_token_f1"]["mean"] * 100
    c512_f1 = g4c["L3_D512"]["summary"]["open_gen_token_f1"]["mean"] * 100
    c128_nn = g4c["L3_D128"]["summary"]["exact_nn_hit"]["mean"] * 100
    c512_nn = g4c["L3_D512"]["summary"]["exact_nn_hit"]["mean"] * 100

    ax.errorbar(xw, hl_t1, yerr=hl_t1s, marker="o", linewidth=2.3, capsize=4, color="#2563EB", label="64-Pair Conflict Top-1 (%)")
    ax.plot(xw, skip_w, marker="s", linewidth=2.0, linestyle="--", color="#0D9488", label="Hardware Block-Zero Skip (%)")
    ax.plot([0, 2], [c128_nn, c512_nn], marker="D", linewidth=2.2, color="#EA580C", label="4c: Wiki Post-Wipe Exact NN (%)")
    ax.plot([0, 2], [c128_f1, c512_f1], marker="^", linewidth=2.2, linestyle="-.", color="#9333EA", label="4c: Wiki Open-Ended Gen F1 (%)")
    for i in range(len(xw)):
        ax.text(xw[i], hl_t1[i] + hl_t1s[i] + 1.8, f"{hl_t1[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#1E40AF", fontweight="bold")
    ax.annotate(f"F1 {c128_f1:.1f}%", (0, c128_f1), textcoords="offset points", xytext=(8, -14), fontsize=8.0, color="#6B21A8", fontweight="bold")
    ax.annotate(f"F1 {c512_f1:.1f}%", (2, c512_f1), textcoords="offset points", xytext=(8, -14), fontsize=8.0, color="#6B21A8", fontweight="bold")
    ax.set_xticks(xw)
    ax.set_xticklabels(w_lbls)
    ax.set_ylabel("Accuracy / Skip / Open-Gen F1 (%)")
    ax.set_ylim(0, 110)
    ax.set_title("D. Gate 3 & 4c: Zero-Retrain Width & Open-Gen Scaling")
    ax.legend(loc="center right", frameon=True, fontsize=8.0)

    fig.suptitle(
        "Iteration 4 (v4): Zero-Softmax, Zero-NLMS, Zero-Crutch Pure Continuous Bilevel Brain (2.03 KB Frozen DNA, 3-Seed Blind Audit)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[PASS] Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
