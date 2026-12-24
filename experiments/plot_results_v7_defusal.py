"""
Publication-Grade 4-Panel Figure for the 5-Part Reviewer Defusal Suite (`media/fig7_reviewer_defusal.png`):
  - Panel A: Modern Baselines (RLS, TTT-Linear, Gated DeltaNet, Small Transformer, Online Delta) &
             Always-Learning Control (`learn=True` EVERY tick vs Oracle Mask) across Gate 2a/2b/4c
  - Panel B: Matched-B=8 4-Point Width Scaling (`D=128..1024`) + Full 4-Point Gate 4c Open-Ended Gen
             with Saturating Power-Law Fits y_inf - c * D^(-alpha)
  - Panel C: Controlled Multimodal Grounding / Ambiguity-Cost Experiment (`M = 1, 2, 3, 4`, fixed ||x||=1,
             ZERO pretrained encoder confound): Passes-to-80% & Final Post-Wipe Top-1 Accuracy
  - Panel D: Real Post-Hoc Low-Precision Plasticity Ablation (`FP32 / FP16 / BF16 / INT8 / INT4` ± SR)

Reads results/reviewer_defusal_v6.json and renders media/fig7_reviewer_defusal.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
IN_JSON = ROOT / "results" / "reviewer_defusal_v6.json"
OUT_PNG = ROOT / "media" / "fig7_reviewer_defusal.png"
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    d = json.loads(IN_JSON.read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.6,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.4), dpi=180)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Modern Baselines & Always-Learning Control
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    p2 = d["part2_always_learning_control"]
    p3b = d["part3_modern_baselines_and_compute"]["baselines"]
    p1w = d["part1_rigor_and_width"]["matched_b8_width_4pt_and_g4c"]

    labels_a = [
        "Small Trans.\n(Post-Reset)",
        "Online\nRLS",
        "TTT-\nLinear",
        "Gated\nDeltaNet",
        "Delta\n(AlwaysOn)",
        "v6 Base D128\n(AlwaysOn)",
        "v6 Base D128\n(Oracle)",
    ]
    g2a_a = [
        p3b["small_causal_transformer"]["g2a_post_reset"]["dom_a"] * 100,
        p3b["rls"]["g2a"]["dom_a"]["mean"] * 100,
        p3b["ttt_linear"]["g2a"]["dom_a"]["mean"] * 100,
        p3b["gated_deltanet"]["g2a"]["dom_a"]["mean"] * 100,
        p2["delta"]["always_learning"]["g2a_dom_a"]["mean"] * 100,
        p2["v6_base"]["always_learning"]["g2a_dom_a"]["mean"] * 100,
        p2["v6_base"]["oracle_mask"]["g2a_dom_a"]["mean"] * 100,
    ]
    g2b_w = [
        p3b["small_causal_transformer"]["g2b_wiki4_post_reset_static_prior"] * 100,
        p3b["rls"]["g2b_wiki4"]["mean"] * 100,
        p3b["ttt_linear"]["g2b_wiki4"]["mean"] * 100,
        p3b["gated_deltanet"]["g2b_wiki4"]["mean"] * 100,
        p2["delta"]["always_learning"]["g2b_wiki4"]["mean"] * 100,
        p2["v6_base"]["always_learning"]["g2b_wiki4"]["mean"] * 100,
        p2["v6_base"]["oracle_mask"]["g2b_wiki4"]["mean"] * 100,
    ]
    g4c_f1 = [
        p3b["small_causal_transformer"]["g4c_open_gen_post_reset"]["f1"] * 100,
        p3b["rls"]["g4c_open_gen"]["f1"] * 100,
        p3b["ttt_linear"]["g4c_open_gen"]["f1"] * 100,
        p3b["gated_deltanet"]["g4c_open_gen"]["f1"] * 100,
        0.0,
        p1w["D128"]["g4c_open_gen"]["open_gen_f1"]["mean"] * 100,
        p1w["D128"]["g4c_open_gen"]["open_gen_f1"]["mean"] * 100,
    ]

    xa = np.arange(len(labels_a))
    wb = 0.25
    b1 = ax.bar(xa - wb, g2a_a, wb, color="#2563EB", label="2a: Earliest Dom A Cos (x100)")
    b2 = ax.bar(xa, g2b_w, wb, color="#7C3AED", label="2b: Real 4-Doc Wiki Cos (x100)")
    b3 = ax.bar(xa + wb, g4c_f1, wb, color="#EA580C", label="4c: Unseen Wiki OpenGen F1 (%)")
    for idx_m, bars in enumerate((b1, b2, b3)):
        for i_b, bar in enumerate(bars):
            h = bar.get_height()
            if idx_m == 2 and i_b == 4:
                continue
            y_pos = max(h, 0.0) + 1.5
            ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{h:.0f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")

    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a, fontsize=7.6)
    ax.set_ylabel("Cosine (x100) / Open-Gen F1 (%)")
    ax.set_ylim(-5, 114)
    ax.axhline(0, color="#64748B", linewidth=0.8)
    ax.set_title("A. Modern Baselines & Always-Learning Control (Zero Oracle Mask)")
    ax.legend(loc="upper left", frameon=True, fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel B: Matched-B=8 4-Point Width Scaling + Saturating Power-Law Fits
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    Ds = [128, 256, 512, 1024]
    D_dense = np.linspace(128, 1024, 200)
    pf = d["part1_rigor_and_width"]["saturating_power_law_fits"]

    y_hl = [p1w[f"D{x}"]["g3_matched_b8"]["hl_mean_top1"]["mean"] * 100 for x in Ds]
    s_hl = [p1w[f"D{x}"]["g3_matched_b8"]["hl_mean_top1"]["sd_ddof1"] * 100 for x in Ds]
    y_nn = [p1w[f"D{x}"]["g4c_open_gen"]["exact_nn"]["mean"] * 100 for x in Ds]
    s_nn = [p1w[f"D{x}"]["g4c_open_gen"]["exact_nn"]["sd_ddof1"] * 100 for x in Ds]
    y_f1 = [p1w[f"D{x}"]["g4c_open_gen"]["open_gen_f1"]["mean"] * 100 for x in Ds]
    s_f1 = [p1w[f"D{x}"]["g4c_open_gen"]["open_gen_f1"]["sd_ddof1"] * 100 for x in Ds]

    fit_hl = (pf["hl64_mean_top1"]["y_inf"] - pf["hl64_mean_top1"]["c"] * (D_dense ** (-pf["hl64_mean_top1"]["alpha"]))) * 100
    fit_nn = (pf["g4c_exact_nn"]["y_inf"] - pf["g4c_exact_nn"]["c"] * (D_dense ** (-pf["g4c_exact_nn"]["alpha"]))) * 100
    fit_f1 = (pf["g4c_open_gen_f1"]["y_inf"] - pf["g4c_open_gen_f1"]["c"] * (D_dense ** (-pf["g4c_open_gen_f1"]["alpha"]))) * 100

    ax.plot(D_dense, fit_hl, "-", color="#2563EB", alpha=0.75, linewidth=2.0,
            label=f"HL64 Top-1 fit (α={pf['hl64_mean_top1']['alpha']:.2f}, R²={pf['hl64_mean_top1']['r2']:.3f})")
    ax.errorbar(Ds, y_hl, yerr=s_hl, fmt="o", color="#1D4ED8", capsize=4, markersize=6)

    ax.plot(D_dense, fit_nn, "--", color="#EA580C", alpha=0.80, linewidth=2.0,
            label=f"4c ExactNN fit (α={pf['g4c_exact_nn']['alpha']:.2f}, R²={pf['g4c_exact_nn']['r2']:.3f})")
    ax.errorbar(Ds, y_nn, yerr=s_nn, fmt="D", color="#C2410C", capsize=4, markersize=5.5)

    ax.plot(D_dense, fit_f1, "-.", color="#7C3AED", alpha=0.85, linewidth=2.1,
            label=f"4c OpenGen F1 fit (α={pf['g4c_open_gen_f1']['alpha']:.2f}, R²={pf['g4c_open_gen_f1']['r2']:.3f})")
    ax.errorbar(Ds, y_f1, yerr=s_f1, fmt="^", color="#6D28D9", capsize=4, markersize=6)

    for xv, yv, sv in zip(Ds, y_hl, s_hl):
        ax.text(xv, yv + sv + 1.8, f"{yv:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#1E40AF", fontweight="bold")
    for xv, yv, sv in zip(Ds, y_f1, s_f1):
        ax.text(xv, max(yv - sv - 4.8, 3.0), f"{yv:.1f}%", ha="center", va="top", fontsize=7.6, color="#6D28D9", fontweight="bold")

    ax.set_xscale("log", base=2)
    ax.set_xticks(Ds)
    ax.set_xticklabels([f"D={x}\n({x//64}x)" for x in Ds])
    ax.set_ylabel("Accuracy / Open-Gen Token F1 (%)")
    ax.set_ylim(20, 114)
    ax.set_title("B. Matched-B=8 4-Point Width Scaling & Power-Law Fits (y∞ − c D⁻ᵅ)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel C: Controlled Multimodal Grounding / Ambiguity-Cost (M = 1..4)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    p4 = d["part4_multimodal_ambiguity_cost"]
    Ms = [1, 2, 3, 4]
    m_t1 = [p4[f"M={m}"]["final_post_wipe_top1"]["mean"] * 100 for m in Ms]
    m_t1s = [p4[f"M={m}"]["final_post_wipe_top1"]["sd_ddof1"] * 100 for m in Ms]
    m_stc = [p4[f"M={m}"]["passes_to_80pct_top1"]["mean"] for m in Ms]
    m_stcs = [p4[f"M={m}"]["passes_to_80pct_top1"]["sd_ddof1"] for m in Ms]
    m_ov = [p4[f"M={m}"]["mean_interclass_cos"]["mean"] for m in Ms]

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    xm = np.arange(len(Ms))
    l1 = ax.errorbar(xm - 0.08, m_t1, yerr=m_t1s, marker="o", linewidth=2.4, capsize=4, color="#2563EB", label="Final Post-Wipe Top-1 (%)")
    l2 = ax2.errorbar(xm + 0.08, m_stc, yerr=m_stcs, marker="s", linewidth=2.2, linestyle="--", capsize=4, color="#DC2626", label="Passes to 80% Criterion (↓ better)")

    for i in range(len(Ms)):
        ax.text(xm[i] - 0.08, m_t1[i] + m_t1s[i] + 2.5, f"{m_t1[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#1E40AF", fontweight="bold")
        if i == 0:
            ax2.text(xm[i] + 0.14, m_stc[i] + 0.5, f">{int(m_stc[i]-1)}p", ha="left", va="bottom", fontsize=8.0, color="#B91C1C", fontweight="bold")
        else:
            ax2.text(xm[i] + 0.08, max(m_stc[i] - m_stcs[i] - 0.6, 0.8), f"{m_stc[i]:.1f}p", ha="center", va="top", fontsize=8.0, color="#B91C1C", fontweight="bold")

    ax.set_xticks(xm)
    ax.set_xticklabels([f"M={m} {'Modality' if m==1 else 'Modalities'}\n(cos_ov={m_ov[i]:.2f})" for i, m in enumerate(Ms)], fontsize=8.0)
    ax.set_ylabel("Final Post-Wipe Top-1 Accuracy (%)", color="#1E40AF")
    ax2.set_ylabel("Online Passes to 80% Top-1 (lower = faster)", color="#B91C1C")
    ax.set_ylim(0, 118)
    ax2.set_ylim(0, max(m_stc) + 4.0)
    ax.set_title("C. Controlled Multimodal Grounding / Ambiguity Cost (Fixed ||x||=1)")
    lines = [l1, l2]
    ax.legend(lines, [l.get_label() for l in lines], loc="lower left", frameon=True, fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel D: Post-Hoc Low-Precision Plasticity Ablation (FP32 -> INT4 ± SR)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    p5 = d["part5_low_precision_plasticity"]
    qkeys = ["fp32", "fp16", "bf16", "int8_rn", "int8_sr", "int4_rn", "int4_sr"]
    qlbls = ["FP32\n(Ref)", "FP16", "BF16", "INT8\n(RN)", "INT8\n(+SR)", "INT4\n(RN)", "INT4\n(+SR)"]
    xq = np.arange(len(qkeys))
    wq = 0.25

    q_a = [p5[k]["g2a_dom_a"]["mean"] * 100 for k in qkeys]
    q_t1 = [p5[k]["g2a_top1"]["mean"] * 100 for k in qkeys]
    q_a8 = [p5[k]["g1_a8_bit"]["mean"] * 100 for k in qkeys]

    bq1 = ax.bar(xq - wq, q_a, wq, color="#2563EB", label="2a: Earliest Dom A Cos (x100)")
    bq2 = ax.bar(xq, q_t1, wq, color="#0D9488", label="2a: 64-Pair Mean Top-1 (%)")
    bq3 = ax.bar(xq + wq, q_a8, wq, color="#D97706", label="Gate 1: Raw Byte Bit Acc (%)")
    for bars in (bq1, bq2, bq3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, max(h, 0.0) + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    ax.set_xticks(xq)
    ax.set_xticklabels(qlbls, fontsize=8.0)
    ax.set_ylabel("Accuracy / Cosine (x100)")
    ax.set_ylim(0, 114)
    ax.set_title("D. Live Plasticity Quantization Ablation (FP32 → INT4 ± Stochastic Rounding)")
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)

    fig.suptitle(
        "Reviewer Defusal Suite (v0.2): Baselines, Always-Learning, 4-Pt Width Laws, Ambiguity Cost & Low-Precision Plasticity (ddof=1)",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[PASS] Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
