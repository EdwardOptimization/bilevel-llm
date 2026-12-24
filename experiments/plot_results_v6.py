"""
Publication-Grade 4-Panel Figure for Iteration 6 (v6):
"Zero-Crutch BPTT (v5) vs Zero-Crutch PGPE Evolution (v6) — Scaling Local Optimizers Up Across All 4 Axes".

Renders /mnt/deepflow/continuous_bilevel_lm/media/fig6_bptt_vs_pgpe_scaling.png
directly comparing results/summary_v5.json (Zero-Crutch BPTT) vs results/summary_v6.json (Zero-Crutch PGPE).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
V5_PATH = ROOT / "results" / "summary_v5.json"
V6_PATH = ROOT / "results" / "summary_v6.json"
OUT_PNG = ROOT / "media" / "fig6_bptt_vs_pgpe_scaling.png"
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    d5 = json.loads(V5_PATH.read_text())
    d6 = json.loads(V6_PATH.read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.8,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.4), dpi=180)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Axis 1 — Zero-Retrain Depth Scaling (BPTT v5 vs PGPE v6, L=2..8)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ds5 = d5["gate3_v5_depth_and_width"]["depth_scaling"]
    ds6 = d6["gate3_v6_depth_and_width"]["depth_scaling"]
    d_keys = ["L2_D128", "L3_D128", "L4_D128", "L6_D128", "L8_D128"]
    d_lbls = ["L=2\n(unseen)", "L=3\n(train)", "L=4\n(train)", "L=6\n(unseen)", "L=8\n(unseen)"]
    xd = np.arange(len(d_keys))

    v6_g6 = [ds6[k]["summary"]["hier_gap6_top1"]["mean"] * 100 for k in d_keys]
    v6_g6s = [ds6[k]["summary"]["hier_gap6_top1"]["std"] * 100 for k in d_keys]
    v6_g10 = [ds6[k]["summary"]["hier_gap10_top1"]["mean"] * 100 for k in d_keys]
    v5_g6 = [ds5[k]["summary"]["hier_gap6_top1"]["mean"] * 100 for k in d_keys]
    v6_notd = [ds6[k]["summary"]["hier_gap6_notd_top1"]["mean"] * 100 for k in d_keys]

    ax.errorbar(xd, v6_g6, yerr=v6_g6s, marker="o", linewidth=2.5, capsize=4, color="#2563EB", label="v6 PGPE Base (gap=6)")
    ax.plot(xd, v6_g10, marker="s", linewidth=2.0, linestyle="--", color="#7C3AED", label="v6 PGPE Base (unseen gap=10)")
    ax.plot(xd, v6_notd, marker="^", linewidth=1.7, linestyle=":", color="#0D9488", label="v6 PGPE No-TopDown (gap=6)")
    ax.plot(xd, v5_g6, marker="x", linewidth=2.0, linestyle="-.", color="#DC2626", label="v5 BPTT Base (gap=6 plateau)")
    for i in range(len(xd)):
        ax.text(xd[i], v6_g6[i] + v6_g6s[i] + 2.2, f"{v6_g6[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#1E40AF", fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(d_lbls)
    ax.set_ylabel("Non-Markov Rule-Probe Top-1 (%)")
    ax.set_ylim(25, 115)
    ax.set_title("A. Axis 1: Zero-Retrain Depth (BPTT v5 vs PGPE v6, Pure External)")
    ax.legend(loc="lower left", frameon=True, fontsize=7.9)

    # ------------------------------------------------------------------
    # Panel B: Axis 2 — Zero-Retrain Width (D=128..1024) + Gate 4c OpenGen
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ws5 = d5["gate3_v5_depth_and_width"]["width_scaling"]
    ws6 = d6["gate3_v6_depth_and_width"]["width_scaling"]
    w_keys = ["L3_D128", "L3_D256", "L3_D512", "L3_D1024"]
    w_lbls = ["D=128\n(2x)", "D=256\n(4x)", "D=512\n(8x)", "D=1024\n(16x)"]
    xw = np.arange(len(w_keys))

    t1_6 = [ws6[k]["summary"]["hl_mean_top1"]["mean"] * 100 for k in w_keys]
    t1_6s = [ws6[k]["summary"]["hl_mean_top1"]["std"] * 100 for k in w_keys]
    t1_5 = [ws5[k]["summary"]["hl_mean_top1"]["mean"] * 100 for k in w_keys]

    g4c6 = d6["gate4_v6_self_timed_settling"]["gate4c_wiki_open_gen_d128_vs_d512"]["scaling_metrics"]
    c128_f1 = g4c6["L3_D128"]["summary"]["open_gen_token_f1"]["mean"] * 100
    c512_f1 = g4c6["L3_D512"]["summary"]["open_gen_token_f1"]["mean"] * 100
    c128_nn = g4c6["L3_D128"]["summary"]["exact_nn_hit"]["mean"] * 100
    c512_nn = g4c6["L3_D512"]["summary"]["exact_nn_hit"]["mean"] * 100

    ax.errorbar(xw, t1_6, yerr=t1_6s, marker="o", linewidth=2.4, capsize=4, color="#2563EB", label="v6 PGPE: 64-Pair Top-1 (%)")
    ax.plot(xw, t1_5, marker="x", linewidth=1.9, linestyle="--", color="#DC2626", label="v5 BPTT: 64-Pair Top-1 (%)")
    ax.plot([0, 2], [c128_nn, c512_nn], marker="D", linewidth=2.2, color="#EA580C", label="v6 4c: Wiki Exact NN (%)")
    ax.plot([0, 2], [c128_f1, c512_f1], marker="^", linewidth=2.2, linestyle="-.", color="#9333EA", label="v6 4c: Wiki Open-Gen F1 (%)")
    for i in range(len(xw)):
        ax.text(xw[i], t1_6[i] + t1_6s[i] + 1.8, f"{t1_6[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#1E40AF", fontweight="bold")
    ax.text(0.05, max(c128_f1 - 7.5, 2.0), f"F1 {c128_f1:.1f}%", fontsize=7.9, color="#6B21A8", fontweight="bold")
    ax.text(2.0, c512_f1 + 4.0, f"F1 {c512_f1:.1f}% (NN {c512_nn:.1f}%)", ha="center", fontsize=7.8, color="#6B21A8", fontweight="bold")
    ax.set_xticks(xw)
    ax.set_xticklabels(w_lbls)
    ax.set_ylabel("Top-1 / Exact NN / Open-Gen F1 (%)")
    ax.set_ylim(0, 114)
    ax.set_title("B. Axis 2: Zero-Retrain Width & Unseen Wiki Open-Gen")
    ax.legend(loc="lower right", frameon=True, fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel C: Axis 3 — Self-Timed Thinking & Multimodal Settling (BPTT v5 vs PGPE v6)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    g4a6 = d6["gate4_v6_self_timed_settling"]["gate4a_2way_self_timed"]
    g4a5 = d5["gate4_v5_self_timed_settling"]["gate4a_2way_self_timed"]["cap=12"]["summary"]
    g4b6 = d6["gate4_v6_self_timed_settling"]["gate4b_stories_self_timed"]["summary"]
    g4b5 = d5["gate4_v5_self_timed_settling"]["gate4b_stories_self_timed"]["summary"]

    cats = ["4a Sharp\nHit (%)", "4a Mode\nCov (%)", "4a Det\nCos x100", "4b Story\nCov (%)", "4b Story\nOpenGen F1", "4c Wiki\nD512 F1"]
    v5_c = [
        g4a5["sharp_mode_hit"]["mean"] * 100,
        g4a5["mode_coverage"]["mean"] * 100,
        g4a5["det_cos"]["mean"] * 100,
        g4b5["mode_coverage"]["mean"] * 100,
        g4b5["open_gen_token_f1"]["mean"] * 100,
        d5["gate4_v5_self_timed_settling"]["gate4c_wiki_open_gen_d128_vs_d512"]["scaling_metrics"]["L3_D512"]["summary"]["open_gen_token_f1"]["mean"] * 100,
    ]
    v6_c = [
        g4a6["cap=12"]["summary"]["sharp_mode_hit"]["mean"] * 100,
        g4a6["cap=12"]["summary"]["mode_coverage"]["mean"] * 100,
        g4a6["cap=12"]["summary"]["det_cos"]["mean"] * 100,
        g4b6["mode_coverage"]["mean"] * 100,
        g4b6["open_gen_token_f1"]["mean"] * 100,
        c512_f1,
    ]
    xc = np.arange(len(cats))
    bw = 0.36
    b5 = ax.bar(xc - bw / 2, v5_c, bw, color="#94A3B8", label="v5 Zero-Crutch BPTT")
    b6 = ax.bar(xc + bw / 2, v6_c, bw, color="#2563EB", label="v6 Zero-Crutch PGPE")
    for bars in (b5, b6):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    t_det6 = g4a6["cap=12"]["summary"]["ticks_det"]["mean"]
    t_amb6 = g4a6["cap=12"]["summary"]["ticks_amb"]["mean"]
    sil6 = g4a6["cap=12"]["summary"]["pre_emit_sil_max"]["mean"]
    ax.text(
        0.98, 0.96,
        f"v6 Self-Timed Ticks (cap=12): det={t_det6:.2f} vs amb={t_amb6:.2f} (pre_sil={sil6:.4f})\n"
        f"Cap invariance (8/12/16): amb={g4a6['cap=8']['summary']['ticks_amb']['mean']:.2f} / {t_amb6:.2f} / {g4a6['cap=16']['summary']['ticks_amb']['mean']:.2f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#EFF6FF", edgecolor="#2563EB", alpha=0.92),
    )
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylabel("Score (% / Cos x100)")
    ax.set_ylim(0, 126)
    ax.set_title("C. Axis 3: Self-Timed Settling & Open-Gen (BPTT v5 vs PGPE v6)")
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel D: Axis 4 — DNA-Capacity Scaling (1.04 KB -> 2.03 KB -> 4.02 KB, 3/3 Live!)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    cap6 = d6["axis4_dna_capacity_sweep"]
    d_2a = d6["gate2_hard_v6_continual"]["gate2a_high_load_4domain"]["delta"]["summary"]
    d_2b = d6["gate2_hard_v6_continual"]["gate2b_real_4doc_wiki"]["delta"]["summary"]
    d_1c = d6["gate1_v6_online_language"]["track_c_concepts64"]["delta"]["summary"]

    def m_v6(sc: str):
        if sc == "base":
            g1 = d6["gate1_v6_online_language"]["track_c_concepts64"]["full"]["summary"]
            g2a = d6["gate2_hard_v6_continual"]["gate2a_high_load_4domain"]["full"]["summary"]
            g2b = d6["gate2_hard_v6_continual"]["gate2b_real_4doc_wiki"]["full"]["summary"]
            g3 = d6["gate3_v6_depth_and_width"]["depth_scaling"]["L3_D128"]["summary"]
        else:
            c = cap6[sc]
            g1 = c["gate1"]["track_c_concepts64"]["full"]["summary"]
            g2a = c["gate2"]["gate2a_high_load_4domain"]["full"]["summary"]
            g2b = c["gate2"]["gate2b_real_4doc_wiki"]["full"]["summary"]
            g3 = c["gate3"]["depth_scaling"]["L3_D128"]["summary"]
        return (
            g1["cosine"]["mean"] * 100,
            g2a["dom_a_cos"]["mean"] * 100,
            g2b["mean_4doc_cos"]["mean"] * 100,
            g3["hier_gap6_top1"]["mean"] * 100,
        )

    m_delta = (d_1c["cosine"]["mean"] * 100, d_2a["dom_a_cos"]["mean"] * 100, d_2b["mean_4doc_cos"]["mean"] * 100, 0.0)
    m_v5b = (
        d5["gate1_v5_online_language"]["track_c_concepts64"]["full"]["summary"]["cosine"]["mean"] * 100,
        d5["gate2_hard_v5_continual"]["gate2a_high_load_4domain"]["full"]["summary"]["dom_a_cos"]["mean"] * 100,
        d5["gate2_hard_v5_continual"]["gate2b_real_4doc_wiki"]["full"]["summary"]["mean_4doc_cos"]["mean"] * 100,
        d5["gate3_v5_depth_and_width"]["depth_scaling"]["L3_D128"]["summary"]["hier_gap6_top1"]["mean"] * 100,
    )
    vals_d = np.array([m_delta, m_v5b, m_v6("small"), m_v6("base"), m_v6("large")])
    lbls_d = ["Tuned Delta\n(v6 lr)", "v5 BPTT\n(2.03 KB)", "v6 PGPE\nSmall 1.04 KB", "v6 PGPE\nBase 2.03 KB", "v6 PGPE\nLarge 4.02 KB"]
    xd4 = np.arange(len(lbls_d))
    wb = 0.19
    cols_d = ["#0D9488", "#2563EB", "#7C3AED", "#D97706"]
    names_d = ["Gate 1: Wiki64 Cos (x100)", "Gate 2a: Earliest A Cos (x100)", "Gate 2b: 4-Doc Wiki Cos (x100)", "Gate 3: L=3 Gap6 Top-1 (%)"]
    for j in range(4):
        bars = ax.bar(xd4 + (j - 1.5) * wb, vals_d[:, j], wb, color=cols_d[j], label=names_d[j])
        for idx_b, bar in enumerate(bars):
            h = bar.get_height()
            if idx_b == 0 and j == 3:
                continue
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")

    ax.set_xticks(xd4)
    ax.set_xticklabels(lbls_d, fontsize=8.0)
    ax.set_ylabel("Score (% / Cos x100)")
    ax.set_ylim(0, 122)
    ax.set_title("D. Axis 4: DNA-Capacity Scaling (1/2/4 KB, 3/3 Live) vs BPTT & Delta")
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.3)

    sp128 = d6.get("speed_benchmark", {}).get("benchmarks", {}).get("pop=128", {}).get("sec_per_gen", 1.53)
    fig.suptitle(
        f"Iteration 6 (v6): Zero-Crutch Pure Outer PGPE ({sp128:.2f}s/gen on RTX 5080) vs Zero-Crutch BPTT (v5) — 3-Seed Blind Audit",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[PASS] Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
