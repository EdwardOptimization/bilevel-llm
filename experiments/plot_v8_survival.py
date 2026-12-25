"""
Iteration 8 (v8) — Publication-Grade 4-Panel Figure (`experiments/plot_v8_survival.py`).

Generates `media/fig10_metabolic_text_survival.png` from `results/metabolic_text_survival_v8.json`:
  - Panel A: 64x Zero-Retrain Width Scaling (D = 64 -> 4,096) on K=128 (T=16k) & K=512 (T=65k) + Power-Law Fits
  - Panel B: Head-to-Head Physical Fitness vs Next-Token / KV-Cache / Fast-Weight / CE-Ablation Paradigms
  - Panel C: Emergent Metabolic Intelligence (Prose Silence, Brain ATP Savings, Anti-Hallucination, Post-Mut & 1st/2nd/3rd+)
  - Panel D: Systems Scaling vs Horizon T = 1k -> 65k (O(T) Full KV-Cache Blowup vs Flat O(1) v8 Active-Sparse)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES_PATH = ROOT / "results" / "metabolic_text_survival_v8.json"
OUT_PATH = ROOT / "media" / "fig10_metabolic_text_survival.png"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    data = json.loads(RES_PATH.read_text())
    s1 = data["stage1_width_scaling"]
    s2 = data["stage2_baselines"]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 11.5), dpi=200)
    fig.subplots_adjust(left=0.06, right=0.955, top=0.90, bottom=0.07, wspace=0.38, hspace=0.32)

    fig.suptitle(
        "v8 — Darwinian Metabolic Text-World Survival & 64× Zero-Retrain Width Scaling vs KV-Cache Transformers\n"
        "(Immutable 3.99 KB DNA Evolved ONLY at D=64; Unseen WikiText-2 Non-Stationary Streams, n=3 Seeds, Mean ± SD ddof=1)",
        fontsize=13, fontweight="bold", y=0.965,
    )

    # ------------------------------------------------------------------
    # Panel A: 64x Zero-Retrain Width Scaling (D = 64 -> 4,096)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ws = sorted([int(w) for w in s1["K128_T16384"]["by_width"].keys()])
    x_arr = np.array(ws, dtype=float)
    x_dense = np.geomspace(min(ws), max(ws), 200)

    def get_curve(bench: str, metric: str):
        bw = s1[bench]["by_width"]
        m = np.array([bw[str(w)][metric]["mean"] for w in ws])
        sd = np.array([bw[str(w)][metric]["sd"] for w in ws])
        return m, sd

    kn16, kn16_sd = get_curve("K128_T16384", "known_enc_acc")
    mt16, mt16_sd = get_curve("K128_T16384", "post_mut_acc")
    kn65, kn65_sd = get_curve("K512_T65536", "known_enc_acc")
    mt65, mt65_sd = get_curve("K512_T65536", "post_mut_acc")

    def bounded_yerr(mean_pct, sd_pct):
        lo = np.minimum(mean_pct, sd_pct)
        hi = np.minimum(100.0 - mean_pct, sd_pct)
        return np.vstack([lo, hi])

    ax.errorbar(x_arr, kn16 * 100, yerr=bounded_yerr(kn16 * 100, kn16_sd * 100), fmt="o-", color="#1b6ca8", lw=2.1, elinewidth=1.1, alpha=0.95, capsize=3, label="K=128 (16k) Known Acc")
    ax.errorbar(x_arr, mt16 * 100, yerr=bounded_yerr(mt16 * 100, mt16_sd * 100), fmt="s--", color="#3a9ad9", lw=1.7, elinewidth=1.0, alpha=0.90, capsize=3, label="K=128 (16k) Post-Mut Acc")
    ax.errorbar(x_arr, kn65 * 100, yerr=bounded_yerr(kn65 * 100, kn65_sd * 100), fmt="^-", color="#d95f02", lw=2.1, elinewidth=1.1, alpha=0.95, capsize=3, label="K=512 (65k) Known Acc")
    ax.errorbar(x_arr, mt65 * 100, yerr=bounded_yerr(mt65 * 100, mt65_sd * 100), fmt="D--", color="#e68a00", lw=1.7, elinewidth=1.0, alpha=0.90, capsize=3, label="K=512 (65k) Post-Mut Acc")

    # Overlay constrained power-law fits for Known Acc
    pl16 = s1["K128_T16384"]["power_laws"].get("known_enc_acc")
    pl65 = s1["K512_T65536"]["power_laws"].get("known_enc_acc")
    if pl16:
        y_f = (pl16["y_inf"] - pl16["c"] * (x_dense ** (-pl16["alpha"]))) * 100
        ax.plot(x_dense, y_f, ":", color="#0b3c5d", lw=1.6, label=f"16k Fit (α={pl16['alpha']:.2f}, R²={pl16['r2']:.3f})")
    if pl65:
        y_f = (pl65["y_inf"] - pl65["c"] * (x_dense ** (-pl65["alpha"]))) * 100
        ax.plot(x_dense, y_f, ":", color="#8c2d04", lw=1.6, label=f"65k Fit (α={pl65['alpha']:.2f}, R²={pl65['r2']:.3f})")

    ax.axvline(64, color="#555555", ls=":", lw=1.2, alpha=0.8)
    ax.text(70, 97, "Train D=64\n(0-Retrain →)", fontsize=8.5, color="#333333", va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.90))
    ax.set_xscale("log", base=2)
    ax.set_xticks(ws)
    ax.set_xticklabels([str(w) for w in ws])
    ax.set_ylim(-2, 108)
    ax.set_xlabel("Deployment Cortical Width D (64× Zero-Retrain Scaling)")
    ax.set_ylabel("Encounter Accuracy (%)")
    ax.set_title("A. 64× Zero-Retrain Width Scaling (Unseen WikiText-2 Streams)")
    ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Head-to-Head Physical Fitness vs Next-Token / KV-Cache Paradigms
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    rows = [
        ("v8 Metabolic (D=4096)", s1["K128_T16384"]["by_width"]["4096"]["fitness"], s1["K512_T65536"]["by_width"]["4096"]["fitness"], "#1b6ca8"),
        ("v8 Metabolic (D=2048)", s1["K128_T16384"]["by_width"]["2048"]["fitness"], s1["K512_T65536"]["by_width"]["2048"]["fitness"], "#2c82c9"),
        ("v8 Metabolic (D=64)",   s1["K128_T16384"]["by_width"]["64"]["fitness"],   s1["K512_T65536"]["by_width"]["64"]["fitness"],   "#6baed6"),
        ("Transformer Full KV",   s2["K128_T16384"]["transformer_full_kv"]["fitness"],    s2["K512_T65536"]["transformer_full_kv"]["fitness"],    "#c0392b"),
        ("Transformer SW-4096",   s2["K128_T16384"]["transformer_sw_kv_4096"]["fitness"], s2["K512_T65536"]["transformer_sw_kv_4096"]["fitness"], "#e67e22"),
        ("Transformer SW-2048",   s2["K128_T16384"]["transformer_sw_kv_2048"]["fitness"], s2["K512_T65536"]["transformer_sw_kv_2048"]["fitness"], "#f39c12"),
        ("TTT-Linear (D=64)",     s2["K128_T16384"]["ttt_linear_d64"]["fitness"],         s2["K512_T65536"]["ttt_linear_d64"]["fitness"],         "#8e44ad"),
        ("Gated DeltaNet (D=64)", s2["K128_T16384"]["gated_deltanet_d64"]["fitness"],     s2["K512_T65536"]["gated_deltanet_d64"]["fitness"],     "#9b59b6"),
        ("CE-4KB Local (D=2048)", s2["K128_T16384"]["ce_local_4kb_d2048"]["fitness"],     s2["K512_T65536"]["ce_local_4kb_d2048"]["fitness"],     "#16a085"),
        ("[NO_PLAST] (D=64)",     s2["K128_T16384"]["no_plast_d64"]["fitness"],           s2["K512_T65536"]["no_plast_d64"]["fitness"],           "#7f8c8d"),
    ]
    labels = [r[0] for r in rows]
    y_pos = np.arange(len(rows))
    h = 0.36
    v16 = [r[1]["mean"] for r in rows]
    e16 = [r[1]["sd"] for r in rows]
    v65 = [r[2]["mean"] for r in rows]
    e65 = [r[2]["sd"] for r in rows]

    ax.barh(y_pos - h / 2, v16, height=h, xerr=e16, color="#1b6ca8", alpha=0.88, capsize=2.5, label="K=128, T=16,384")
    ax.barh(y_pos + h / 2, v65, height=h, xerr=e65, color="#d95f02", alpha=0.85, capsize=2.5, label="K=512, T=65,536")
    ax.axvline(0.0, color="#222222", lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Pure Physical Outer Fitness (cum_net_E + 25·Repro + 0.005·Ticks)")
    ax.set_title("B. Head-to-Head Survival Fitness vs Next-Token / KV-Cache")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Emergent Metabolic Intelligence (K=128, T=16,384)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    cats = ["Prose\nSilence", "Brain ATP\nSavings", "Unknown\nSilence", "Known\nAcc", "Post-Mut\nAcc"]
    m_keys = ["prose_silence_rate", "atp_savings_pct", "unknown_enc_silence_rate", "known_enc_acc", "post_mut_acc"]
    scales = [100.0, 1.0, 100.0, 100.0, 100.0]

    def grab_bar(src_dict):
        ms = [src_dict[k]["mean"] * sc for k, sc in zip(m_keys, scales)]
        sds = [src_dict[k]["sd"] * sc for k, sc in zip(m_keys, scales)]
        return ms, sds

    b_4k, s_4k = grab_bar(s1["K128_T16384"]["by_width"]["4096"])
    b_64, s_64 = grab_bar(s1["K128_T16384"]["by_width"]["64"])
    b_tf, s_tf = grab_bar(s2["K128_T16384"]["transformer_full_kv"])
    b_ce, s_ce = grab_bar(s2["K128_T16384"]["ce_local_4kb_d2048"])

    xc = np.arange(len(cats))
    w_b = 0.19
    ax.bar(xc - 1.5 * w_b, b_4k, w_b, yerr=bounded_yerr(np.array(b_4k), np.array(s_4k)), capsize=2.5, color="#1b6ca8", label="v8 Metabolic (D=4096)")
    ax.bar(xc - 0.5 * w_b, b_64, w_b, yerr=bounded_yerr(np.array(b_64), np.array(s_64)), capsize=2.5, color="#6baed6", label="v8 Metabolic (D=64)")
    ax.bar(xc + 0.5 * w_b, b_tf, w_b, yerr=bounded_yerr(np.array(b_tf), np.array(s_tf)), capsize=2.5, color="#c0392b", label="Transformer Full KV")
    ax.bar(xc + 1.5 * w_b, b_ce, w_b, yerr=bounded_yerr(np.array(b_ce), np.array(s_ce)), capsize=2.5, color="#16a085", label="CE-Trained 4KB (D=2048)")

    # Annotate repeated-encounter self-erasure check cleanly in top-left box
    d4k = s1["K128_T16384"]["by_width"]["4096"]
    rep_txt = (
        f"v8 D=4096 Repeated-Encounter Check:\n"
        f"1st: {d4k['enc_1st_acc']['mean']*100:.1f}% | "
        f"2nd: {d4k['enc_2nd_acc']['mean']*100:.1f}% | "
        f"3rd+: {d4k['enc_3plus_acc']['mean']*100:.1f}%"
    )
    ax.text(0.02, 0.96, rep_txt, transform=ax.transAxes, fontsize=8.3, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92))

    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Percentage (%)")
    ax.set_title("C. Emergent Metabolic Economy & Anti-Hallucination (K=128, 16k)")
    ax.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: Systems Scaling vs Horizon T = 1k -> 65k (O(T) vs Flat O(1))
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    hs = [1024, 4096, 16384, 32768, 65536]
    hs_lbl = ["1k", "4k", "16k", "32k", "65k"]

    prof = data.get("uncontended_horizon_systems_profile") or {}
    tf_hp = prof.get("transformer_full_kv") or s2["meta"].get("transformer_full_kv_horizon_profile_65k") or {}
    v8_4k_hp = prof.get("v8_d4096") or {}
    v8_2k_hp = prof.get("v8_d2048") or {}

    tf_ms = [tf_hp.get(str(h), {}).get("seg_ms_per_tick", tf_hp.get(str(h), {}).get("avg_ms_per_tick", np.nan)) for h in hs]
    tf_kv_mb = [tf_hp.get(str(h), {}).get("kv_cache_mb", np.nan) for h in hs]
    v8_4k_ms = [v8_4k_hp.get(str(h), {}).get("seg_ms_per_tick", np.nan) for h in hs]
    v8_2k_ms = [v8_2k_hp.get(str(h), {}).get("seg_ms_per_tick", np.nan) for h in hs]
    v8_2k_mb = [v8_2k_hp.get(str(h), {}).get("state_mb", np.nan) for h in hs]
    v8_4k_mb = [v8_4k_hp.get(str(h), {}).get("state_mb", np.nan) for h in hs]

    ax2 = ax.twinx()
    l1, = ax.plot(hs, tf_ms, "o-", color="#c0392b", lw=2.3, label="Transformer Full KV — O(T) Latency (ms/t)")
    l2, = ax.plot(hs, v8_4k_ms, "s-", color="#1b6ca8", lw=2.2, label="v8 D=4096 Active-Sparse — O(1) Latency (ms/t)")
    l3, = ax.plot(hs, v8_2k_ms, "^--", color="#3a9ad9", lw=1.9, label="v8 D=2048 Active-Sparse — O(1) Latency (ms/t)")
    l4, = ax2.plot(hs, tf_kv_mb, "D:", color="#e74c3c", lw=2.1, label="Transformer KV-Cache — O(T) State (MB)")
    l5, = ax2.plot(hs, v8_4k_mb, "v:", color="#2e8b57", lw=2.1, label="v8 D=4096 Plastic State — O(1) (MB)")
    l6, = ax2.plot(hs, v8_2k_mb, "P:", color="#16a085", lw=1.8, label="v8 D=2048 Plastic State — O(1) (MB)")

    ax.set_xscale("log", base=2)
    ax.set_xticks(hs)
    ax.set_xticklabels(hs_lbl)
    ax.set_ylim(0, max(22.0, np.nanmax(tf_ms) * 1.18))
    ax2.set_ylim(0, max(290.0, np.nanmax(tf_kv_mb) * 1.15))
    ax.set_xlabel("Stream Horizon T (Raw Unseen WikiText-2 Bytes)")
    ax.set_ylabel("Uncontended Latency (ms / tick)", color="#1b4f72")
    ax2.set_ylabel("Online Memory State Footprint (MB)", color="#2e8b57")
    ax2.grid(False)
    ax.set_title("D. Uncontended RTX 5080 Scaling Across T=1k..65k: O(T) vs Flat O(1)")

    lines = [l1, l2, l3, l4, l5, l6]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.93)

    fig.savefig(OUT_PATH, dpi=200)
    plt.close(fig)
    print(f"[PASS] Rendered {OUT_PATH}")


if __name__ == "__main__":
    main()
