#!/usr/bin/env python3
"""
Generate unified summary_ift3_flight_test.json and 4-panel fig_ift3_flight_test.png
for Starship IFT-3 (Frozen StreamLM v14 1,992 B Native-int8 Multi-Hop Flight Test).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IFT3_DIR = Path(__file__).resolve().parents[1]
RES_DIR  = IFT3_DIR / "results"


def main():
    a_path = RES_DIR / "ift3a_marathon.json"
    b_path = RES_DIR / "ift3b_multihop_ascii96.json"
    data_a = json.loads(a_path.read_text())
    data_b = json.loads(b_path.read_text())

    # Unified summary JSON (zero personal paths!)
    summary = {
        "mission": "Starship IFT-3: Frozen StreamLM v14 (1,992 B Native-int8 + (1+g_inh) Gain) on 1.04B NVMe & M=96 Multi-Hop ASCII",
        "zero_dna_evolution": True,
        "hardware": "CPU + NVMe ONLY (16 OpenMP threads, CUDA_VISIBLE_DEVICES='')",
        "gate0_parity_t500_vs_v14": {
            "verified": data_a["parity_gate_t500_vs_v14"]["verified"],
            "n_checks": data_a["parity_gate_t500_vs_v14"]["n_checks"],
            "max_abs_dfit": data_a["parity_gate_t500_vs_v14"]["max_abs_dfit"],
            "max_abs_dg_inh": data_a["parity_gate_t500_vs_v14"]["max_abs_dg_inh"],
        },
        "ift3a_nvme_1B_1M_multihop": {},
        "ift3a_spine_ca_ablation_dense4096": {},
        "ift3b_port_invariance_multihop": data_b["port_invariance_sweep"],
        "ift3b_lexical_collision_ablation": data_b["key_length_ablation_m96"],
        "ift3b_adult_multihop_ascii96": data_b["adult_multihop_ascii96"],
        "ift3b_live_teach_transitive_audit": data_b["live_teach_transitive_audit"],
    }

    for k in ("v14_s3_seed303_nvme_1B", "v14_s3_seed101_nvme_1B", "v14_s1_seed303_nvme_1B", "v13_s3_seed303_nvme_1B"):
        arm = data_a["arms"][k]
        chs = arm["chapters"]
        summary["ift3a_nvme_1B_1M_multihop"][k] = {
            "label": arm["label"],
            "dna_file": arm["dna_file"],
            "dna_version": arm["dna_version"],
            "n_awake_final": chs[-1]["n_awake_end"],
            "repro_cum": chs[-1]["repro_cum"],
            "resuscitations_cum": chs[-1]["resuscitations_cum"],
            "ch1_acc_1hop": chs[0]["acc_1hop"],
            "ch10_acc_1hop": chs[-1]["acc_1hop"],
            "peak_acc_2hop": max(c["acc_2hop"] for c in chs),
            "mean_acc_2hop": round(float(np.mean([c["acc_2hop"] for c in chs])), 5),
            "peak_acc_3hop": max(c["acc_3hop"] for c in chs),
            "mean_acc_3hop": round(float(np.mean([c["acc_3hop"] for c in chs])), 5),
            "ch1_ret_at_100k": chs[0]["ch1_retention_acc"],
            "ch1_ret_at_1M": chs[-1]["ch1_retention_acc"],
            "w127_final_pct": chs[-1]["w_sat_127_pct"],
            "g_inh_final": chs[-1]["g_inh_end"],
            "actH_final": chs[-1]["mean_active_hid"],
            "ep_final": chs[-1]["mean_elig_post"],
            "mean_bps": round(float(np.mean([c["bytes_per_sec"] for c in chs])), 1),
            "ebbinghaus": arm["ebbinghaus"],
        }

    for k in ("v14_s3_dense4096_ca004", "v14_s3_dense4096_ca020"):
        arm = data_a["arms"][k]
        chs = arm["chapters"]
        summary["ift3a_spine_ca_ablation_dense4096"][k] = {
            "spine_ca_cutoff": arm["spine_ca_cutoff"],
            "ch1_1h": chs[0]["acc_1hop"], "ch1_2h": chs[0]["acc_2hop"], "ch1_3h": chs[0]["acc_3hop"],
            "ch3_1h": chs[-1]["acc_1hop"], "ch3_2h": chs[-1]["acc_2hop"], "ch3_3h": chs[-1]["acc_3hop"],
            "ch1_ret_100k": chs[0]["ch1_retention_acc"],
            "repro_cum": chs[-1]["repro_cum"],
            "w127_final_pct": chs[-1]["w_sat_127_pct"],
            "mean_elig_post": round(float(np.mean([c["mean_elig_post"] for c in chs])), 1),
            "mean_bps": round(float(np.mean([c["bytes_per_sec"] for c in chs])), 1),
            "ch1_bps": chs[0]["bytes_per_sec"],
        }

    sum_path = RES_DIR / "summary_ift3_flight_test.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {sum_path}")

    # =========================================================================
    # Build clean 4-panel publication-grade figure: fig_ift3_flight_test.png
    # =========================================================================
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "figure.dpi": 180,
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8))
    fig.suptitle(
        "Starship IFT-3: Frozen StreamLM v14 (1,992 B Native-int8 + (1+g_inh) Gain) — 1.04B NVMe & M=96 Multi-Hop ASCII (Zero DNA Evolution)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )

    # -------------------------------------------------------------------------
    # Panel A: 1.04B NVMe 1M-Byte Ch-1 Childhood Retention & Ebbinghaus Savings
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    xs = [100 * (i + 1) for i in range(10)]
    arm_specs = [
        ("v14_s3_seed101_nvme_1B", "v14 s3_seed101 (w127=0.05%, Eb1=+21.9pp)", "#1b9e77", "-o"),
        ("v14_s1_seed303_nvme_1B", "v14 s1_seed303 (Ch1@1M=43.8%, Eb1=+18.8pp)", "#2b8cbe", "-s"),
        ("v14_s3_seed303_nvme_1B", "v14 s3_seed303 (actH=17.0, Eb1=+7.8pp)", "#d95f02", "-^"),
        ("v13_s3_seed303_nvme_1B", "v13 s3_seed303 (Coma actH=0.2, Eb1=-29.7pp)", "#7570b3", "--x"),
    ]
    for key, lbl, col, fmt in arm_specs:
        ys = [100.0 * c["ch1_retention_acc"] for c in data_a["arms"][key]["chapters"]]
        ax.plot(xs, ys, fmt, color=col, lw=2.0, ms=5.5, label=lbl)
    ax.axhline(12.5, color="#888888", ls=":", lw=1.2, label="Random chance (12.5%)")
    ax.set_title("A. 1.04B NVMe 1M-Byte Ch-1 Childhood Retention (v14 Cures v13 Coma)")
    ax.set_xlabel("Cumulative Lifelong Stream (kB, K: 8 -> 256)")
    ax.set_ylabel("Ch-1 Retention Acc (%) [Never Re-Taught]")
    ax.set_ylim(-3, 106)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.92)

    # -------------------------------------------------------------------------
    # Panel B: 1.04B NVMe Multi-Hop (2H/3H) & Spine-Ca Cutoff (0.04 vs 0.20)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    c303 = data_a["arms"]["v14_s3_seed303_nvme_1B"]["chapters"]
    c101 = data_a["arms"]["v14_s3_seed101_nvme_1B"]["chapters"]
    cv13 = data_a["arms"]["v13_s3_seed303_nvme_1B"]["chapters"]
    ax.plot(xs, [100.0 * max(c["acc_2hop"], c["acc_3hop"]) for c in c303], "-o", color="#d95f02", lw=2.1, ms=5,
            label="v14 s3_seed303 NVMe 1B: max(2H,3H) [pk 39.6%]")
    ax.plot(xs, [100.0 * max(c["acc_2hop"], c["acc_3hop"]) for c in c101], "-s", color="#1b9e77", lw=1.8, ms=4.5,
            label="v14 s3_seed101 NVMe 1B: max(2H,3H) [pk 23.5%]")
    ax.plot(xs, [100.0 * max(c["acc_2hop"], c["acc_3hop"]) for c in cv13], "--x", color="#7570b3", lw=1.8, ms=5,
            label="v13 s3_seed303 NVMe 1B: max(2H,3H) [pk 16.8%]")
    ax.axhline(12.5, color="#888888", ls=":", lw=1.2)

    # Clean inset box for Arm 5a vs 5b Spine-Ca Cutoff Win
    ca04 = summary["ift3a_spine_ca_ablation_dense4096"]["v14_s3_dense4096_ca004"]
    ca20 = summary["ift3a_spine_ca_ablation_dense4096"]["v14_s3_dense4096_ca020"]
    box_txt = (
        "Dense N=4,096 O(1) Spine-Ca Ablation (v14 s3_303):\n"
        f"  ca=0.04: Ch1 1H={100*ca04['ch1_1h']:.1f}%, Ch3 2H/3H={100*ca04['ch3_2h']:.1f}%/{100*ca04['ch3_3h']:.1f}%,\n"
        f"           ep={ca04['mean_elig_post']:.0f}, {ca04['ch1_bps']:.0f} B/s, repro={ca04['repro_cum']}\n"
        f"  ca=0.20: Ch1 1H={100*ca20['ch1_1h']:.1f}%, Ch3 2H/3H={100*ca20['ch3_2h']:.1f}%/{100*ca20['ch3_3h']:.1f}%,\n"
        f"           ep={ca20['mean_elig_post']:.0f} (-51%), {ca20['ch1_bps']:.0f} B/s (2.1x!), repro={ca20['repro_cum']}"
    )
    ax.text(
        0.02, 0.97, box_txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f7fbff", edgecolor="#2b8cbe", alpha=0.94),
    )
    ax.set_title("B. 1.04B NVMe Multi-Hop Peak & O(1) Spine-Ca Cutoff (Finding #4)")
    ax.set_xlabel("Cumulative Lifelong Stream (kB)")
    ax.set_ylabel("Multi-Hop Accuracy max(2H, 3H) (%)")
    ax.set_ylim(-2, 58)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", framealpha=0.92)

    # -------------------------------------------------------------------------
    # Panel C: Zero-Retrain Port-Count Invariance M=8 -> 42 -> 96 Multi-Hop
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    sw = data_b["port_invariance_sweep"]
    groups = [
        ("v14_303\nM=8",  sw["v14_s3_seed303"]["M8"]),
        ("v14_303\nM=42", sw["v14_s3_seed303"]["M42"]),
        ("v14_303\nM=96", sw["v14_s3_seed303"]["M96"]),
        ("v14_101\nM=96", sw["v14_s3_seed101"]["M96"]),
        ("v14_303\n16k M96", sw[next(k for k in sw if "N16384" in k)]),
        ("v13_303\nM=96", sw["v13_s3_seed303"]["M96"]),
    ]
    gx = np.arange(len(groups))
    w = 0.25
    v1 = [100.0 * g[1]["late_acc_1hop"] for g in groups]
    v2 = [100.0 * g[1]["late_acc_2hop"] for g in groups]
    v3 = [100.0 * g[1]["late_acc_3hop"] for g in groups]
    b1 = ax.bar(gx - w, v1, w, color="#2b8cbe", label="1-Hop Late Acc (%)")
    b2 = ax.bar(gx,     v2, w, color="#d95f02", label="2-Hop Late Acc (%)")
    b3 = ax.bar(gx + w, v3, w, color="#1b9e77", label="3-Hop Late Acc (%)")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            if h >= 1.5:
                ax.text(rect.get_x() + rect.get_width() / 2.0, h + 1.0, f"{h:.0f}%",
                        ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.axhline(1.04, color="#e31a1c", ls="--", lw=1.1, label="M=96 Random Chance (1.04%)")
    ax.set_xticks(gx)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.3)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Late Window Accuracy (%)")
    ax.set_title("C. Zero-Retrain Port Invariance (M=8->42->96 Printable ASCII)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", ncol=2, framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel D: Lexical Collision Ablation & Live `/teach` Transitive Deduction
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    ab = data_b["key_length_ablation_m96"]
    lt = data_b["live_teach_transitive_audit"]["pointer_repeat_sweep_2byte"]

    cats = [
        "Unique 2B\n(KM->AU)",
        "Colliding 2B\n(M1->Au)",
        "Word Keys\n(Metal1->Au)",
        "/teach\nrep=1",
        "/teach\nrep=3",
        "/teach\nrep=6",
        "/teach\nrep=12",
    ]
    h1_vals = [
        100.0 * ab["unique_2byte_keys_clean"]["late_acc_1hop"],
        100.0 * ab["shared_prefix_prose_colliding_2byte"]["late_acc_1hop"],
        100.0 * ab["multibyte_word_keys"]["late_acc_1hop"],
        100.0 * lt["reps_1"]["hop1_ok"] / lt["reps_1"]["total"],
        100.0 * lt["reps_3"]["hop1_ok"] / lt["reps_3"]["total"],
        100.0 * lt["reps_6"]["hop1_ok"] / lt["reps_6"]["total"],
        100.0 * lt["reps_12"]["hop1_ok"] / lt["reps_12"]["total"],
    ]
    h2_vals = [
        100.0 * ab["unique_2byte_keys_clean"]["late_acc_2hop"],
        100.0 * ab["shared_prefix_prose_colliding_2byte"]["late_acc_2hop"],
        100.0 * ab["multibyte_word_keys"]["late_acc_2hop"],
        100.0 * lt["reps_1"]["hop2_ok"] / lt["reps_1"]["total"],
        100.0 * lt["reps_3"]["hop2_ok"] / lt["reps_3"]["total"],
        100.0 * lt["reps_6"]["hop2_ok"] / lt["reps_6"]["total"],
        100.0 * lt["reps_12"]["hop2_ok"] / lt["reps_12"]["total"],
    ]
    h3_vals = [
        100.0 * ab["unique_2byte_keys_clean"]["late_acc_3hop"],
        100.0 * ab["shared_prefix_prose_colliding_2byte"]["late_acc_3hop"],
        100.0 * ab["multibyte_word_keys"]["late_acc_3hop"],
        100.0 * lt["reps_1"]["hop3_ok"] / lt["reps_1"]["total"],
        100.0 * lt["reps_3"]["hop3_ok"] / lt["reps_3"]["total"],
        100.0 * lt["reps_6"]["hop3_ok"] / lt["reps_6"]["total"],
        100.0 * lt["reps_12"]["hop3_ok"] / lt["reps_12"]["total"],
    ]
    dx = np.arange(len(cats))
    bw = 0.25
    r1 = ax.bar(dx - bw, h1_vals, bw, color="#2b8cbe", label="1-Hop (%)")
    r2 = ax.bar(dx,      h2_vals, bw, color="#d95f02", label="2-Hop (%)")
    r3 = ax.bar(dx + bw, h3_vals, bw, color="#1b9e77", label="3-Hop (%)")
    ax.axvline(2.5, color="#444444", ls="--", lw=1.2)
    ax.axhline(1.04, color="#e31a1c", ls=":", lw=1.1, label="M=96 Chance (1.04%)")
    for bi, bars in enumerate((r1, r2, r3)):
        for rect in bars:
            h = rect.get_height()
            if h >= 3.0:
                dy = 3.8 if (bi == 2 and abs(h - 20.0) < 2.5) else 1.2
                ax.text(rect.get_x() + rect.get_width() / 2.0, h + dy, f"{h:.0f}%",
                        ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(dx)
    ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Accuracy (%) [M=96, 1.04% Chance]")
    ax.set_title("D. Lexical Collision Tax & Live /teach Transitive Chains (Zero Y=7 Exposure)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", ncol=2, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig_path = RES_DIR / "fig_ift3_flight_test.png"
    plt.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"Wrote {fig_path}")


if __name__ == "__main__":
    main()
