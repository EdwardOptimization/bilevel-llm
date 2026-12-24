"""
5-Part Reviewer Defusal & Strengthening Suite for "Scaling Local Optimizers Up" (v0.2).

Strictly inside /mnt/deepflow/continuous_bilevel_lm/ (all v1-v6 checkpoints preserved 100% untouched!).
Produces:
  - results/reviewer_defusal_v6.json (all metrics with ddof=1, per-seed arrays, paired deltas, SHA-256 manifest)

Parts:
  1. Statistical Rigor (ddof=1, all seeds unconditionally, paired within-seed deltas, SHA-256 manifest),
     Unbiased Active-Presynaptic `mechanistic_m_audit`, Matched-B=8 4-Point Width Scaling (`D=128..1024`)
     + Full 4-Point Gate 4c Open-Ended Gen + Saturating Power-Law Fit (y_inf - c D^-alpha),
     and Explicit `x0_out` vs `x_hat` & True Gated Emission Rate Audit.
  2. Always-Learning Control (`learn=True` EVERY tick vs Oracle Mask) on `v6 Base`, `v6 Large`, and `Delta`.
  3. 4 Credible Modern Baselines (`Online RLS`, `TTT-Linear`, `Gated DeltaNet-style`,
     `Small Backprop Causal Transformer` on BOTH 64D frozen peripheral & raw 8-bit bytes with `BPB`)
     + Systems Compute Accounting Table (outer GPU-hours & inner ms/tick vs D=128..1024 on RTX 5080 & CPU).
  4. Controlled Multimodal Grounding / Ambiguity-Cost Experiment (`M in {1, 2, 3, 4}` modalities,
     fixed latent task, fixed ||x||=1, ZERO pretrained encoder confound).
  5. Real Post-Hoc Low-Precision (`FP32 / FP16 / BF16 / INT8 / INT4` ± Stochastic Rounding) Plasticity Ablation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["HF_HOME"] = str(ROOT / ".cache" / "hf")
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")
os.environ["TMPDIR"] = str(ROOT / ".tmp")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.continuous_brain_v5 import ContinuousBrainV5, DigitalDNAv5
from core.continuous_brain_v6 import ContinuousBrainV6, DigitalDNAv6
from data.benchmarks_v2 import make_high_load_continual_episode
from data.benchmarks_v3 import make_non_markov_hierarchy_v3
from data.concept_peripheral_v4 import WikiConceptCorpusV4, load_frozen_peripheral_v4
from data.language_streams import RawByteInterface, WikiCorpus
from experiments.train_bilevel_dna_v6_pgpe import make_sustained_det_amb_episode

CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
SEEDS = [101, 202, 303]


# ============================================================================
# Shared Statistical & Utility Helpers (STRICTLY ddof=1 Sample SD!)
# ============================================================================
def agg_s(vals: List[float]) -> Dict[str, object]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean()) if n > 0 else 0.0
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    return {"mean": mean, "sd_ddof1": sd, "se": se, "n": n, "per_seed": [float(x) for x in arr]}


def paired_delta(a: List[float], b: List[float]) -> Dict[str, object]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    t_stat = mean / (sd / math.sqrt(n) + 1e-12) if (n > 1 and sd > 0) else (float("inf") if abs(mean) > 0 else 0.0)
    return {
        "mean_delta": mean,
        "sd_ddof1": sd,
        "t_stat": float(t_stat) if math.isfinite(t_stat) else 999.0,
        "per_seed_delta": [float(x) for x in diff],
    }


def cos_sim_vec(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    an = a / (torch.norm(a, dim=-1, keepdim=True) + 1e-8)
    bn = b / (torch.norm(b, dim=-1, keepdim=True) + 1e-8)
    return (an * bn).sum(dim=-1)


def text_f1_bleu1(pred: str, ref: str) -> Tuple[float, float]:
    pt = [w for w in pred.lower().split() if w]
    rt = [w for w in ref.lower().split() if w]
    if not pt or not rt:
        return 0.0, 0.0
    cp, cr = Counter(pt), Counter(rt)
    ov = sum((cp & cr).values())
    if ov == 0:
        return 0.0, 0.0
    prec = ov / float(len(pt))
    rec = ov / float(len(rt))
    f1 = 2.0 * prec * rec / (prec + rec)
    bp = 1.0 if len(pt) >= len(rt) else math.exp(1.0 - float(len(rt)) / float(len(pt)))
    return f1, bp * prec


def load_v6(mode: str, seed: int, device: torch.device, scale: str = "base") -> DigitalDNAv6:
    dna = DigitalDNAv6(seed=seed, scale=scale).to(device)
    if scale == "base":
        p = CKPT_DIR / (f"v6_dna_no_m_seed{seed}.bin" if mode == "no_m" else f"v6_dna_full_seed{seed}.bin")
    else:
        p = CKPT_DIR / f"v6_{scale}_dna_full_seed{seed}.bin"
    dna.load_bin(p)
    return dna


def load_v5(mode: str, seed: int, device: torch.device, scale: str = "base") -> DigitalDNAv5:
    dna = DigitalDNAv5(seed=seed, scale=scale).to(device)
    if scale == "base":
        p = CKPT_DIR / (f"v5_dna_no_m_seed{seed}.bin" if mode == "no_m" else f"v5_dna_full_seed{seed}.bin")
    else:
        p = CKPT_DIR / f"v5_{scale}_dna_full_seed{seed}.bin"
    dna.load_bin(p)
    return dna


def fit_saturating_power_law(ds: List[int], ys: List[float]) -> Dict[str, float]:
    """Fit y(D) = y_inf - c * D^(-alpha) via deterministic grid-search + fine refinement (no external deps)."""
    x = np.asarray(ds, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    y_max = float(y.max())
    ss_tot = float(((y - y.mean()) ** 2).sum()) + 1e-12
    best = (1e18, y_max + 0.02, 1.0, 0.5)
    # Coarse-to-fine grid over alpha in [0.10, 2.50]; closed-form linear least squares for (y_inf, c)!
    for alphas in (np.linspace(0.10, 2.50, 241),):
        for a in alphas:
            z = x ** (-a)
            # Fit y = y_inf - c * z  (constrain c >= 0, y_inf <= 1.02)
            A = np.stack([np.ones_like(z), -z], axis=1)
            sol, *_ = np.linalg.lstsq(A, y, rcond=None)
            y_inf, c = float(sol[0]), float(sol[1])
            if c < 0.0:
                continue
            if y_inf > 1.02:
                y_inf = 1.02
                c = float(np.dot(z, y_inf - y) / (np.dot(z, z) + 1e-12))
                c = max(0.0, c)
            pred = y_inf - c * z
            sse = float(((y - pred) ** 2).sum())
            if sse < best[0]:
                best = (sse, y_inf, c, float(a))
    sse, y_inf, c, alpha = best
    # Fine refinement around best alpha
    for a in np.linspace(max(0.05, alpha - 0.05), alpha + 0.05, 201):
        z = x ** (-a)
        A = np.stack([np.ones_like(z), -z], axis=1)
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        yi, ci = float(sol[0]), float(sol[1])
        if ci < 0.0:
            continue
        if yi > 1.02:
            yi = 1.02
            ci = max(0.0, float(np.dot(z, yi - y) / (np.dot(z, z) + 1e-12)))
        sse_i = float(((y - (yi - ci * z)) ** 2).sum())
        if sse_i < sse:
            sse, y_inf, c, alpha = sse_i, yi, ci, float(a)
    r2 = 1.0 - sse / ss_tot
    pred = (y_inf - c * (x ** (-alpha))).tolist()
    return {"y_inf": y_inf, "c": c, "alpha": alpha, "r2": r2, "fitted": [float(v) for v in pred]}


# ============================================================================
# PART 1: Rigor, SHA-256 Manifest, Unbiased M Audit, 4-Pt Width & x0_out vs x_hat
# ============================================================================
@torch.no_grad()
def run_part1(concept_corpus: WikiConceptCorpusV4, wiki_corpus: WikiCorpus, device: torch.device) -> Dict:
    print("\n================ PART 1: Statistical Rigor, Unbiased M Audit, 4-Pt Width & x0_out vs x_hat ================")
    # 1a. SHA-256 Checkpoint Manifest
    manifest = {}
    for p in sorted(list(CKPT_DIR.glob("v5_*.bin")) + list(CKPT_DIR.glob("v6_*.bin"))):
        raw = p.read_bytes()
        manifest[p.name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    print(f"  [1a] Hashed {len(manifest)} v5/v6 .bin checkpoints (SHA-256 manifest recorded)")

    # 1b. Re-aggregate v5 & v6 with ddof=1 + paired within-seed deltas (ALL 3 seeds unconditionally!)
    s5 = json.loads((RES_DIR / "summary_v5.json").read_text())
    s6 = json.loads((RES_DIR / "summary_v6.json").read_text())

    def extract_suite(d: Dict, ver: str) -> Dict[str, Dict[str, List[float]]]:
        g1k = f"gate1_{ver}_online_language"
        g2k = f"gate2_hard_{ver}_continual"
        g3k = f"gate3_{ver}_depth_and_width"
        g4k = f"gate4_{ver}_self_timed_settling"
        out = {}
        for mode in ("delta", "no_m", "full"):
            out[f"base_{mode}"] = {
                "g1_c64": [r["cosine"] for r in d[g1k]["track_c_concepts64"][mode]["per_seed"]],
                "g1_a8_bit": [r["bit_acc"] for r in d[g1k]["track_a_bytes8"][mode]["per_seed"]],
                "g1_a8_mse": [r["mse"] for r in d[g1k]["track_a_bytes8"][mode]["per_seed"]],
                "g2a_dom_a": [r["dom_a_cos"] for r in d[g2k]["gate2a_high_load_4domain"][mode]["per_seed"]],
                "g2a_dom_a_top1": [r["dom_a_top1"] for r in d[g2k]["gate2a_high_load_4domain"][mode]["per_seed"]],
                "g2a_mean": [r["mean_all_cos"] for r in d[g2k]["gate2a_high_load_4domain"][mode]["per_seed"]],
                "g2a_top1": [r["mean_all_top1"] for r in d[g2k]["gate2a_high_load_4domain"][mode]["per_seed"]],
                "g2a_axbcd": [r["retain_a_x_acquire_bcd"] for r in d[g2k]["gate2a_high_load_4domain"][mode]["per_seed"]],
                "g2b_wiki4": [r["mean_4doc_cos"] for r in d[g2k]["gate2b_real_4doc_wiki"][mode]["per_seed"]],
                "g2b_doc1": [r["doc1_cos"] for r in d[g2k]["gate2b_real_4doc_wiki"][mode]["per_seed"]],
            }
        out["base_full"]["g3_l3_gap6"] = [r["hier_gap6_top1"] for r in d[g3k]["depth_scaling"]["L3_D128"]["per_seed"]]
        out["base_full"]["g3_l8_gap6"] = [r["hier_gap6_top1"] for r in d[g3k]["depth_scaling"]["L8_D128"]["per_seed"]]
        out["base_full"]["g4a_cov"] = [r["mode_coverage"] for r in d[g4k]["gate4a_2way_self_timed"]["cap=12"]["per_seed"]]
        out["base_full"]["g4c_d128_f1"] = [r["open_gen_token_f1"] for r in d[g4k]["gate4c_wiki_open_gen_d128_vs_d512"]["scaling_metrics"]["L3_D128"]["per_seed"]]
        out["base_full"]["g4c_d512_f1"] = [r["open_gen_token_f1"] for r in d[g4k]["gate4c_wiki_open_gen_d128_vs_d512"]["scaling_metrics"]["L3_D512"]["per_seed"]]
        for sc in ("small", "large"):
            sub = d["axis4_dna_capacity_sweep"][sc]
            out[f"{sc}_full"] = {
                "g1_c64": [r["cosine"] for r in sub["gate1"]["track_c_concepts64"]["full"]["per_seed"]],
                "g1_a8_bit": [r["bit_acc"] for r in sub["gate1"]["track_a_bytes8"]["full"]["per_seed"]],
                "g1_a8_mse": [r["mse"] for r in sub["gate1"]["track_a_bytes8"]["full"]["per_seed"]],
                "g2a_dom_a": [r["dom_a_cos"] for r in sub["gate2"]["gate2a_high_load_4domain"]["full"]["per_seed"]],
                "g2a_dom_a_top1": [r["dom_a_top1"] for r in sub["gate2"]["gate2a_high_load_4domain"]["full"]["per_seed"]],
                "g2a_mean": [r["mean_all_cos"] for r in sub["gate2"]["gate2a_high_load_4domain"]["full"]["per_seed"]],
                "g2a_top1": [r["mean_all_top1"] for r in sub["gate2"]["gate2a_high_load_4domain"]["full"]["per_seed"]],
                "g2a_axbcd": [r["retain_a_x_acquire_bcd"] for r in sub["gate2"]["gate2a_high_load_4domain"]["full"]["per_seed"]],
                "g2b_wiki4": [r["mean_4doc_cos"] for r in sub["gate2"]["gate2b_real_4doc_wiki"]["full"]["per_seed"]],
                "g2b_doc1": [r["doc1_cos"] for r in sub["gate2"]["gate2b_real_4doc_wiki"]["full"]["per_seed"]],
                "g3_l3_gap6": [r["hier_gap6_top1"] for r in sub["gate3"]["depth_scaling"]["L3_D128"]["per_seed"]],
                "g3_l8_gap6": [r["hier_gap6_top1"] for r in sub["gate3"]["depth_scaling"]["L8_D128"]["per_seed"]],
                "g4a_cov": [r["mode_coverage"] for r in sub["gate4a_2way"]["cap=12"]["per_seed"]],
            }
        return out

    ex5, ex6 = extract_suite(s5, "v5"), extract_suite(s6, "v6")
    ddof1_tables = {
        "v5": {k: {m: agg_s(v) for m, v in d_.items()} for k, d_ in ex5.items()},
        "v6": {k: {m: agg_s(v) for m, v in d_.items()} for k, d_ in ex6.items()},
        "paired_deltas": {
            "v6_base_minus_v5_base": {m: paired_delta(ex6["base_full"][m], ex5["base_full"][m]) for m in ex6["base_full"]},
            "v6_base_minus_v6_no_m": {m: paired_delta(ex6["base_full"][m], ex6["base_no_m"][m]) for m in ex6["base_no_m"]},
            "v6_base_minus_v6_delta": {m: paired_delta(ex6["base_full"][m], ex6["base_delta"][m]) for m in ex6["base_delta"]},
            "v6_large_minus_v6_small": {m: paired_delta(ex6["large_full"][m], ex6["small_full"][m]) for m in ex6["small_full"]},
        },
    }
    print(
        f"  [1b] Paired deltas (ddof=1): v6-v5 g2a_A={ddof1_tables['paired_deltas']['v6_base_minus_v5_base']['g2a_dom_a']['mean_delta']:+.3f}±{ddof1_tables['paired_deltas']['v6_base_minus_v5_base']['g2a_dom_a']['sd_ddof1']:.3f} | "
        f"g4c_D512_F1={ddof1_tables['paired_deltas']['v6_base_minus_v5_base']['g4c_d512_f1']['mean_delta']*100:+.1f}pp | "
        f"v6 full-no_m g2a_A={ddof1_tables['paired_deltas']['v6_base_minus_v6_no_m']['g2a_dom_a']['mean_delta']:+.3f}±{ddof1_tables['paired_deltas']['v6_base_minus_v6_no_m']['g2a_dom_a']['sd_ddof1']:.3f}"
    )

    # 1c. Unbiased Mechanistic M Audit (conditioned on ACTIVE presynaptic inputs |x_pre| > 1e-4 in BOTH groups!)
    unbiased_m = {}
    b6 = ContinuousBrainV6([64, 128, 128], 16, device)
    for sc in ("small", "base", "large"):
        rows = []
        for sd in SEEDS:
            dna = load_v6("full", sd, device, scale=sc)
            rng = np.random.default_rng(92500 + sd)
            rg = torch.Generator(device=device).manual_seed(sd + 3100)
            ep = make_high_load_continual_episode(12, 64, 4, 16, 3, 0.65, rng)
            st = b6.init_state(12, seed=sd + 3100)
            s0 = torch.from_numpy(ep["streams"][0]).to(device)
            for t, dl in enumerate(ep["learn_masks"][0]):
                st, _, _, _, _ = b6.step(dna, st, s0[:, t], learn=dl, rng=rg)
            w_a = st.W_td[0].squeeze(0).clone()  # [12, 128, 64]
            m_a = st.M_td[0].squeeze(0).clone()

            # Track exact presynaptic activation mask across Domains B, C, D learning steps!
            active_pre_bcd = torch.zeros((12, 128), dtype=torch.bool, device=device)
            for d_idx in range(1, 4):
                sd_t = torch.from_numpy(ep["streams"][d_idx]).to(device)
                for t, dl in enumerate(ep["learn_masks"][d_idx]):
                    if dl:
                        # Presynaptic h_prev[1] drives W_td[0] update on learn=True ticks
                        active_pre_bcd = active_pre_bcd | (st.h[1].squeeze(0).abs() > 1e-4)
                    st, _, _, _, _ = b6.step(dna, st, sd_t[:, t], learn=dl, rng=rg)

            active_syn = active_pre_bcd.unsqueeze(-1).expand_as(m_a)
            drift = (st.W_td[0].squeeze(0) - w_a).abs()
            hi_all = m_a > 0.45
            lo_all = m_a <= 0.45
            hi_act = hi_all & active_syn
            lo_act = lo_all & active_syn
            lo10_act = (m_a <= 0.10) & active_syn

            d_hi = float(drift[hi_act].mean().item()) if hi_act.any() else 0.0
            d_lo = float(drift[lo_act].mean().item()) if lo_act.any() else 0.0
            d_lo10 = float(drift[lo10_act].mean().item()) if lo10_act.any() else 0.0
            f_hi = float(hi_act.sum().item()) / float(max(1, hi_all.sum().item()))
            f_lo = float(lo_act.sum().item()) / float(max(1, lo_all.sum().item()))
            rows.append({
                "seed": sd,
                "n_hi_total": int(hi_all.sum().item()),
                "n_hi_active": int(hi_act.sum().item()),
                "frac_active_hi": f_hi,
                "n_lo_active": int(lo_act.sum().item()),
                "frac_active_lo": f_lo,
                "drift_hi_active": d_hi,
                "drift_lo_active": d_lo,
                "drift_lo10_active": d_lo10,
                "ratio_lo45_over_hi45": (d_lo / d_hi) if (hi_act.any() and d_hi > 1e-8) else 1.0,
                "ratio_lo10_over_hi45": (d_lo10 / d_hi) if (hi_act.any() and d_hi > 1e-8) else 1.0,
            })
        unbiased_m[f"v6_{sc}"] = {
            "ratio_lo45_over_hi45": agg_s([r["ratio_lo45_over_hi45"] for r in rows]),
            "ratio_lo10_over_hi45": agg_s([r["ratio_lo10_over_hi45"] for r in rows]),
            "frac_active_hi": agg_s([r["frac_active_hi"] for r in rows]),
            "frac_active_lo": agg_s([r["frac_active_lo"] for r in rows]),
            "per_seed": rows,
        }
        u = unbiased_m[f"v6_{sc}"]
        print(
            f"  [1c] Unbiased Active-Pre M Audit [v6 {sc:5s}]: lo<=0.45/hi>0.45 = {u['ratio_lo45_over_hi45']['mean']:.2f}x ± {u['ratio_lo45_over_hi45']['sd_ddof1']:.2f}x "
            f"| lo<=0.10/hi>0.45 = {u['ratio_lo10_over_hi45']['mean']:.2f}x ± {u['ratio_lo10_over_hi45']['sd_ddof1']:.2f}x "
            f"(active frac: hi={u['frac_active_hi']['mean']*100:.1f}%, lo={u['frac_active_lo']['mean']*100:.1f}%)"
        )

    # 1d. Complete 4-Point Width Scaling (D = 128, 256, 512, 1024) with MATCHED B = 8 + Full 4-Point Gate 4c!
    docs_np, _ = concept_corpus.get_eval_documents("test", n_docs=8, doc_len=40, seed=93404)
    docs_t = torch.from_numpy(docs_np).to(device)
    periph, tok, _ = load_frozen_peripheral_v4(device)
    wiki_arts = [a for a in concept_corpus.splits["test"] if len(a["concepts"]) >= 24 and a["title"].isascii()][:6]

    width_4pt = {}
    for D in (128, 256, 512, 1024):
        bw = ContinuousBrainV6([64, D, D], 16, device)
        ps_g3, ps_g4c = [], []
        for sd in SEEDS:
            dna = load_v6("full", sd, device, scale="base")
            # Matched B = 8 episodes across ALL 4 widths (micro-batch 4+4 at D=1024!)
            rng_ep = np.random.default_rng(93800 + sd)
            ep = make_high_load_continual_episode(8, 64, 4, 16, 3, 0.65, rng_ep)
            chunks = [(0, 4), (4, 8)] if D >= 1024 else [(0, 8)]
            w_cos_l, hl_a_l, hl_m_l, hl_t1_l, sk_l = [], [], [], [], []
            for c0, c1 in chunks:
                bsz = c1 - c0
                rg = torch.Generator(device=device).manual_seed(sd + 4600 + c0)
                st_c = bw.init_state(bsz, seed=sd + 4600 + c0)
                preds = []
                for t in range(docs_t.shape[1] - 1):
                    st_c, _, xh, _, _ = bw.step(dna, st_c, docs_t[c0:c1, t], learn=True, track_stats=True, rng=rg)
                    preds.append(xh)
                w_cos_l.append(float(cos_sim_vec(torch.stack(preds, dim=1), docs_t[c0:c1, 1:]).mean().item()))
                sk_l.append(1.0 - float(st_c.active_blocks_sum) / float(max(1, st_c.total_blocks_sum)))

                st_hl = bw.init_state(bsz, seed=sd + 4700 + c0)
                for s_np, lm in zip(ep["streams"], ep["learn_masks"]):
                    st_t = torch.from_numpy(s_np[c0:c1]).to(device)
                    for t, dl in enumerate(lm):
                        st_hl, _, _, _, _ = bw.step(dna, st_hl, st_t[:, t], learn=dl, rng=rg)
                all_v = torch.from_numpy(ep["all_vals"][c0:c1]).to(device)
                c_all = torch.stack([torch.from_numpy(c[c0:c1]).to(device) for c in ep["cues"]], dim=1)
                v_all = torch.stack([torch.from_numpy(v[c0:c1]).to(device) for v in ep["vals"]], dim=1)
                _, _, xh_f, _, _ = bw.step(dna, st_hl.wipe_activations(q_mult=64), c_all.reshape(bsz * 64, 64), learn=False, rng=rg)
                xo_all = xh_f.view(bsz, 4, 16, 64)
                dc, dt1 = [], []
                for d_i in range(4):
                    dc.append(float(cos_sim_vec(xo_all[:, d_i], v_all[:, d_i]).mean().item()))
                    xn = xo_all[:, d_i] / (xo_all[:, d_i].norm(dim=-1, keepdim=True) + 1e-8)
                    pidx = torch.einsum("bqd,bkd->bqk", xn, all_v).argmax(dim=-1)
                    t_g = (d_i * 16 + torch.arange(16, device=device)).unsqueeze(0)
                    dt1.append(float((pidx == t_g).float().mean().item()))
                hl_a_l.append(dc[0])
                hl_m_l.append(float(np.mean(dc)))
                hl_t1_l.append(float(np.mean(dt1)))
            ps_g3.append({
                "seed": sd, "wiki64_cos": float(np.mean(w_cos_l)), "hl_a_cos": float(np.mean(hl_a_l)),
                "hl_mean_cos": float(np.mean(hl_m_l)), "hl_mean_top1": float(np.mean(hl_t1_l)), "skip_rate": float(np.mean(sk_l)),
            })

            # Gate 4c Open-Ended Wiki Gen at this width D (all 4 widths!)
            rg4 = torch.Generator(device=device).manual_seed(sd + 10500 + D)
            cos_l, f1_l, b1_l, nn_l = [], [], [], []
            for doc_i, art in enumerate(wiki_arts):
                seq = torch.from_numpy(art["concepts"][:18]).unsqueeze(0).to(device)
                texts = art["texts"][:18]
                st = bw.init_state(1, seed=7800 + doc_i * 17 + sd)
                z_sep = torch.zeros(1, 64, device=device)
                for _ in range(5):
                    for t in range(18):
                        st, _, _, _, _ = bw.step(dna, st, seq[:, t], learn=True, rng=rg4)
                    for _ in range(3):
                        st, _, _, _, _ = bw.step(dna, st, z_sep, learn=False, rng=rg4)
                positions = list(range(1, 17, 2))
                st_c, _, _, _, _ = bw.step(dna, st.wipe_activations(q_mult=len(positions)), seq[0, positions], learn=False, rng=rg4)
                _, e_hat, _, _, _, _ = bw.think_and_emit(dna, st_c, max_ticks=8, emit_th=0.15, rng=rg4)
                xn = e_hat / (e_hat.norm(dim=-1, keepdim=True) + 1e-8)
                gen_txts = periph.decode_to_texts(xn, tok)
                for idx_p, pos in enumerate(positions):
                    cos_l.append(float((xn[idx_p] * seq[0, pos + 1]).sum().item()))
                    f1, b1 = text_f1_bleu1(gen_txts[idx_p], texts[pos + 1])
                    f1_l.append(f1)
                    b1_l.append(b1)
                    nn_idx = int((xn[idx_p : idx_p + 1] @ seq[0].T).argmax().item())
                    nn_l.append(1.0 if nn_idx == pos + 1 else 0.0)
            ps_g4c.append({
                "seed": sd, "pred_cos": float(np.mean(cos_l)), "open_gen_f1": float(np.mean(f1_l)),
                "open_gen_bleu1": float(np.mean(b1_l)), "exact_nn": float(np.mean(nn_l)),
            })
        width_4pt[f"D{D}"] = {
            "D": D,
            "g3_matched_b8": {k: agg_s([r[k] for r in ps_g3]) for k in ps_g3[0] if k != "seed"},
            "g4c_open_gen": {k: agg_s([r[k] for r in ps_g4c]) for k in ps_g4c[0] if k != "seed"},
        }
        g3s, g4s = width_4pt[f"D{D}"]["g3_matched_b8"], width_4pt[f"D{D}"]["g4c_open_gen"]
        print(
            f"  [1d] Matched-B8 D={D:4d}: HL64 Cos={g3s['hl_mean_cos']['mean']:+.3f}±{g3s['hl_mean_cos']['sd_ddof1']:.3f} "
            f"Top1={g3s['hl_mean_top1']['mean']*100:5.1f}% | 4c Cos={g4s['pred_cos']['mean']:+.3f} "
            f"OpenGen F1={g4s['open_gen_f1']['mean']*100:5.1f}%±{g4s['open_gen_f1']['sd_ddof1']*100:4.1f}% ExactNN={g4s['exact_nn']['mean']*100:5.1f}%"
        )

    Ds = [128, 256, 512, 1024]
    power_fits = {
        "hl64_mean_cos": fit_saturating_power_law(Ds, [width_4pt[f"D{d}"]["g3_matched_b8"]["hl_mean_cos"]["mean"] for d in Ds]),
        "hl64_mean_top1": fit_saturating_power_law(Ds, [width_4pt[f"D{d}"]["g3_matched_b8"]["hl_mean_top1"]["mean"] for d in Ds]),
        "g4c_pred_cos": fit_saturating_power_law(Ds, [width_4pt[f"D{d}"]["g4c_open_gen"]["pred_cos"]["mean"] for d in Ds]),
        "g4c_open_gen_f1": fit_saturating_power_law(Ds, [width_4pt[f"D{d}"]["g4c_open_gen"]["open_gen_f1"]["mean"] for d in Ds]),
        "g4c_exact_nn": fit_saturating_power_law(Ds, [width_4pt[f"D{d}"]["g4c_open_gen"]["exact_nn"]["mean"] for d in Ds]),
    }
    for k, pf in power_fits.items():
        print(f"  [1d-Fit] {k:16s}: y_inf={pf['y_inf']:.4f} - {pf['c']:.2f}*D^(-{pf['alpha']:.3f}) (R^2={pf['r2']:.4f})")

    # 1e. Explicit `x0_out` vs `x_hat` & True Gated Emission Rate Audit (v6 Base, 3 seeds!)
    docs_g1, _ = concept_corpus.get_eval_documents("test", n_docs=24, doc_len=48, seed=91404)
    docs_g1_t = torch.from_numpy(docs_g1).to(device)
    g1_xh, g1_xo, g1_g = [], [], []
    g2a_xh, g2a_xo, g2a_g = [], [], []
    g4a_emit_rate_det, g4a_emit_rate_amb, g4a_gated_det_cos, g4a_gated_amb_cos = [], [], [], []
    b_s = ContinuousBrainV6([32, 128, 128], 16, device)
    for sd in SEEDS:
        dna = load_v6("full", sd, device, scale="base")
        rg = torch.Generator(device=device).manual_seed(sd + 1000)
        st = b6.init_state(24, seed=sd + 1000)
        pxh, pxo, pg = [], [], []
        for t in range(47):
            st, xo, xh, g, _ = b6.step(dna, st, docs_g1_t[:, t], learn=True, rng=rg)
            pxh.append(xh); pxo.append(xo); pg.append(g)
        g1_xh.append(float(cos_sim_vec(torch.stack(pxh, 1), docs_g1_t[:, 1:]).mean().item()))
        g1_xo.append(float(cos_sim_vec(torch.stack(pxo, 1), docs_g1_t[:, 1:]).mean().item()))
        g1_g.append(float(torch.stack(pg, 1).mean().item()))

        ep2 = make_high_load_continual_episode(12, 64, 4, 16, 3, 0.65, np.random.default_rng(92500 + sd))
        st2 = b6.init_state(12, seed=sd + 3100)
        for s_np, lm in zip(ep2["streams"], ep2["learn_masks"]):
            st_t = torch.from_numpy(s_np).to(device)
            for t, dl in enumerate(lm):
                st2, _, _, _, _ = b6.step(dna, st2, st_t[:, t], learn=dl, rng=rg)
        c_all = torch.stack([torch.from_numpy(c).to(device) for c in ep2["cues"]], dim=1)
        v_all = torch.stack([torch.from_numpy(v).to(device) for v in ep2["vals"]], dim=1)
        _, xo2, xh2, g2, _ = b6.step(dna, st2.wipe_activations(q_mult=64), c_all.reshape(12 * 64, 64), learn=False, rng=rg)
        g2a_xh.append(float(cos_sim_vec(xh2.view(12, 4, 16, 64), v_all).mean().item()))
        g2a_xo.append(float(cos_sim_vec(xo2.view(12, 4, 16, 64), v_all).mean().item()))
        g2a_g.append(float(g2.mean().item()))

        ep4 = make_sustained_det_amb_episode(8, 32, 4, 4, 2, 4, 2, np.random.default_rng(94700 + sd))
        st4 = b_s.init_state(8, seed=sd + 5500)
        ss4 = torch.from_numpy(ep4["stream"]).to(device)
        for t, dl in enumerate(ep4["learn_mask"]):
            st4, _, _, _, _ = b_s.step(dna, st4, ss4[:, t], learn=dl, rng=rg)
        dc4 = torch.from_numpy(ep4["det_cues"]).to(device)
        dt4 = torch.from_numpy(ep4["det_targs"]).to(device)
        ac4 = torch.from_numpy(ep4["amb_cues"]).to(device)
        am4 = torch.from_numpy(ep4["amb_modes"]).to(device)
        cues4 = torch.cat([dc4, ac4.repeat_interleave(10, 1)], 1)
        st4c, _, _, _, _ = b_s.step(dna, st4.wipe_activations(q_mult=44), cues4.reshape(8 * 44, 32), learn=False, rng=rg)
        e_out, e_hat, _, gtr4, _, _ = b_s.think_and_emit(dna, st4c, max_ticks=12, emit_th=0.15, rng=rg)
        g_max = torch.stack(gtr4, -1).view(8, 44, 12).max(dim=-1).values
        emitted_mask = g_max > 0.15
        g4a_emit_rate_det.append(float(emitted_mask[:, :4].float().mean().item()))
        g4a_emit_rate_amb.append(float(emitted_mask[:, 4:].float().mean().item()))
        # Strict gated-only cosine (0.0 if never emitted — NO silent fallback to ungated x_hat!)
        eo4 = e_out.view(8, 44, 32)
        det_c_s = torch.where(emitted_mask[:, :4], cos_sim_vec(eo4[:, :4], dt4), torch.zeros_like(emitted_mask[:, :4], dtype=torch.float32))
        ah4 = eo4[:, 4:].view(8, 4, 10, 32)
        ah4_n = ah4 / (ah4.norm(dim=-1, keepdim=True) + 1e-8)
        amb_c_s = torch.where(
            emitted_mask[:, 4:].view(8, 4, 10),
            torch.einsum("bijd,bimd->bijm", ah4_n, am4).max(dim=-1).values,
            torch.zeros((8, 4, 10), device=device),
        )
        g4a_gated_det_cos.append(float(det_c_s.mean().item()))
        g4a_gated_amb_cos.append(float(amb_c_s.mean().item()))

    xout_vs_xhat = {
        "gate1_c64": {"x_hat_cos": agg_s(g1_xh), "x0_out_cos": agg_s(g1_xo), "mean_g_out": agg_s(g1_g)},
        "gate2a_64pair": {"x_hat_cos": agg_s(g2a_xh), "x0_out_cos": agg_s(g2a_xo), "mean_g_out": agg_s(g2a_g)},
        "gate4a_true_gated": {
            "det_emit_rate": agg_s(g4a_emit_rate_det),
            "amb_emit_rate": agg_s(g4a_emit_rate_amb),
            "strict_gated_det_cos": agg_s(g4a_gated_det_cos),
            "strict_gated_amb_cos": agg_s(g4a_gated_amb_cos),
        },
    }
    print(
        f"  [1e] x0_out vs x_hat: G1(x_hat={xout_vs_xhat['gate1_c64']['x_hat_cos']['mean']:+.3f}, x0_out={xout_vs_xhat['gate1_c64']['x0_out_cos']['mean']:+.3f}, g={xout_vs_xhat['gate1_c64']['mean_g_out']['mean']:.3f}) | "
        f"G2a(x_hat={xout_vs_xhat['gate2a_64pair']['x_hat_cos']['mean']:+.3f}, x0_out={xout_vs_xhat['gate2a_64pair']['x0_out_cos']['mean']:+.3f}, g={xout_vs_xhat['gate2a_64pair']['mean_g_out']['mean']:.3f}) | "
        f"G4a true emit rate: det={xout_vs_xhat['gate4a_true_gated']['det_emit_rate']['mean']*100:.1f}%, amb={xout_vs_xhat['gate4a_true_gated']['amb_emit_rate']['mean']*100:.1f}%"
    )

    return {
        "sha256_manifest": manifest,
        "ddof1_reaggregation": ddof1_tables,
        "unbiased_active_presynaptic_m_audit": unbiased_m,
        "matched_b8_width_4pt_and_g4c": width_4pt,
        "saturating_power_law_fits": power_fits,
        "x0_out_vs_x_hat_audit": xout_vs_xhat,
    }


# ============================================================================
# PART 2: Always-Learning Control (`learn=True` EVERY Tick vs Oracle Mask)
# ============================================================================
@torch.no_grad()
def run_part2(concept_corpus: WikiConceptCorpusV4, delta_lr: float, device: torch.device) -> Dict:
    print("\n================ PART 2: Always-Learning Control (ZERO learn=True/False Oracle!) ================")
    b64 = ContinuousBrainV6([64, 128, 128], 16, device)
    bh3 = ContinuousBrainV6([32, 128, 128], 16, device)
    bh4 = ContinuousBrainV6([32, 128, 128, 128], 16, device)
    docs_np, _ = concept_corpus.get_eval_documents("test", n_docs=24, doc_len=24, seed=92804)
    docs_4 = torch.from_numpy(docs_np.reshape(6, 4, 24, 64)).to(device)

    out = {}
    for label, scale, mode in [("delta", "base", "delta"), ("v6_base", "base", "full"), ("v6_large", "large", "full")]:
        out[label] = {}
        for regime, always_on in [("oracle_mask", False), ("always_learning", True)]:
            p2a_a, p2a_m, p2a_t1, p2b_m, p3_l3, p3_l4 = [], [], [], [], [], []
            for sd in SEEDS:
                dna = load_v6("full", sd, device, scale=scale)
                rg = torch.Generator(device=device).manual_seed(sd + 3100)

                # Gate 2a
                ep = make_high_load_continual_episode(12, 64, 4, 16, 3, 0.65, np.random.default_rng(92500 + sd))
                st = b64.init_state(12, seed=sd + 3100)
                for s_np, lm in zip(ep["streams"], ep["learn_masks"]):
                    s_t = torch.from_numpy(s_np).to(device)
                    for t, dl in enumerate(lm):
                        st, _, _, _, _ = b64.step(dna, st, s_t[:, t], learn=(True if always_on else dl), mode=mode, delta_lr=delta_lr, rng=rg)
                all_v = torch.from_numpy(ep["all_vals"]).to(device)
                c_all = torch.stack([torch.from_numpy(c).to(device) for c in ep["cues"]], dim=1)
                v_all = torch.stack([torch.from_numpy(v).to(device) for v in ep["vals"]], dim=1)
                _, _, xh, _, _ = b64.step(dna, st.wipe_activations(q_mult=64), c_all.reshape(12 * 64, 64), learn=False, mode=mode, rng=rg)
                xo = xh.view(12, 4, 16, 64)
                dc, dt1 = [], []
                for di in range(4):
                    dc.append(float(cos_sim_vec(xo[:, di], v_all[:, di]).mean().item()))
                    xn = xo[:, di] / (xo[:, di].norm(dim=-1, keepdim=True) + 1e-8)
                    pidx = torch.einsum("bqd,bkd->bqk", xn, all_v).argmax(dim=-1)
                    tg = (di * 16 + torch.arange(16, device=device)).unsqueeze(0)
                    dt1.append(float((pidx == tg).float().mean().item()))
                p2a_a.append(dc[0]); p2a_m.append(float(np.mean(dc))); p2a_t1.append(float(np.mean(dt1)))

                # Gate 2b (always learn=True on every doc tick by construction; verified identical!)
                st2b = b64.init_state(6, seed=sd + 3500)
                for di in range(4):
                    for _ in range(2):
                        for t in range(24):
                            st2b, _, _, _, _ = b64.step(dna, st2b, docs_4[:, di, t], learn=True, mode=mode, delta_lr=delta_lr, rng=rg)
                sq = st2b.wipe_activations(q_mult=4)
                df = docs_4.reshape(24, 24, 64)
                ps = []
                for t in range(23):
                    sq, _, xh2, _, _ = b64.step(dna, sq, df[:, t], learn=False, mode=mode, rng=rg)
                    ps.append(xh2)
                P = torch.stack(ps, dim=1).view(6, 4, 23, 64)
                p2b_m.append(float(np.mean([cos_sim_vec(P[:, di], docs_4[:, di, 1:]).mean().item() for di in range(4)])))

                # Gate 3 Hierarchy L=3 & L=4 (gap=6)
                ep_h = make_non_markov_hierarchy_v3(12, 32, 2, 3, 8, 6, 4, np.random.default_rng(93400 + sd))
                sh = torch.from_numpy(ep_h["stream"]).to(device)
                all_t = torch.from_numpy(ep_h["all_targets"]).to(device)
                qs = ep_h["queries"]
                n_q = len(qs)
                seq_all = torch.stack([torch.from_numpy(q["seq"]).to(device) for q in qs], dim=1)
                t_idx = torch.tensor([q["target_flat_idx"] for q in qs], device=device).view(1, n_q)
                for bh, acc_list in [(bh3, p3_l3), (bh4, p3_l4)]:
                    sth = bh.init_state(12, seed=sd + 4106)
                    for t, dl in enumerate(ep_h["learn_mask"]):
                        sth, _, _, _, _ = bh.step(dna, sth, sh[:, t], learn=(True if always_on else dl), mode=mode, delta_lr=delta_lr, rng=rg)
                    stq = sth.wipe_activations(q_mult=n_q)
                    sf = seq_all.reshape(12 * n_q, seq_all.shape[2], 32)
                    xhh = torch.zeros((12 * n_q, 32), device=device)
                    for t in range(seq_all.shape[2]):
                        stq, _, xhh, _, _ = bh.step(dna, stq, sf[:, t], learn=False, mode=mode, rng=rg)
                    xn = xhh.view(12, n_q, 32)
                    xn = xn / (xn.norm(dim=-1, keepdim=True) + 1e-8)
                    pidx = torch.einsum("bqd,bkd->bqk", xn, all_t).argmax(dim=-1)
                    acc_list.append(float((pidx == t_idx).float().mean().item()))

            out[label][regime] = {
                "g2a_dom_a": agg_s(p2a_a), "g2a_mean": agg_s(p2a_m), "g2a_top1": agg_s(p2a_t1),
                "g2b_wiki4": agg_s(p2b_m), "g3_l3_gap6": agg_s(p3_l3), "g3_l4_gap6": agg_s(p3_l4),
            }
            r = out[label][regime]
            print(
                f"  [{label:8s} | {regime:15s}]: 2a A={r['g2a_dom_a']['mean']:+.3f} Mean={r['g2a_mean']['mean']:+.3f} Top1={r['g2a_top1']['mean']*100:5.1f}% | "
                f"2b Wiki4={r['g2b_wiki4']['mean']:+.3f} | 3 Hier L3={r['g3_l3_gap6']['mean']*100:5.1f}% L4={r['g3_l4_gap6']['mean']*100:5.1f}%"
            )
    return out


# ============================================================================
# PART 3: 4 Credible Modern Baselines + Raw Byte BPB + Compute Accounting
# ============================================================================
class FastOnlineBaseline:
    """Unified batched online fast-weight memory supporting RLS, TTT-Linear, and Gated DeltaNet-style."""

    def __init__(self, kind: str, dim: int, param1: float, param2: float = 0.0, device: torch.device = torch.device("cpu")):
        self.kind = kind
        self.dim = dim
        self.p1 = param1
        self.p2 = param2
        self.device = device

    def init(self, batch_size: int) -> Dict[str, torch.Tensor]:
        W = torch.zeros(batch_size, self.dim, self.dim, device=self.device)
        st = {"W": W}
        if self.kind == "rls":
            # P = (1/alpha) * I
            P = torch.eye(self.dim, device=self.device).unsqueeze(0).expand(batch_size, -1, -1).clone() / max(self.p2, 1e-3)
            st["P"] = P
        return st

    def predict(self, st: Dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        # x: [B, D], W: [B, D_out, D_in]
        if self.kind == "ttt_linear":
            wx = torch.einsum("bij,bj->bi", st["W"], x)
            # LayerNorm on residual fast-weight output (Sun et al. 2024 TTT-Linear)
            mean = wx.mean(dim=-1, keepdim=True)
            std = torch.sqrt(((wx - mean) ** 2).mean(dim=-1, keepdim=True) + 1e-5)
            return (wx - mean) / std * (x.std(dim=-1, keepdim=True) + 1e-5)
        elif self.kind == "gated_deltanet":
            k = x / (x.norm(dim=-1, keepdim=True) + 1e-6)
            return torch.einsum("bij,bj->bi", st["W"], k)
        else:  # rls
            return torch.einsum("bij,bj->bi", st["W"], x)

    def update(self, st: Dict[str, torch.Tensor], x_prev: torch.Tensor, y_curr: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.kind == "rls":
            lam = self.p1
            W, P = st["W"], st["P"]
            Px = torch.einsum("bij,bj->bi", P, x_prev)                       # [B, D]
            denom = lam + (x_prev * Px).sum(dim=-1, keepdim=True)            # [B, 1]
            k_gain = Px / (denom + 1e-6)                                     # [B, D]
            pred = torch.einsum("bij,bj->bi", W, x_prev)
            err = y_curr - pred
            W = W + torch.einsum("bi,bj->bij", err, k_gain)
            P = (P - torch.einsum("bi,bj->bij", k_gain, Px)) / lam
            st["W"], st["P"] = W, P
        elif self.kind == "ttt_linear":
            lr = self.p1
            W = st["W"]
            # Online SGD step on ||W x_prev - y_curr||^2 with L2-normalized x_prev (matches LN-stabilized TTT-Linear)
            xn = x_prev / (x_prev.norm(dim=-1, keepdim=True) + 1e-4)
            pred = torch.einsum("bij,bj->bi", W, xn)
            err = y_curr - pred
            W = (W + lr * torch.einsum("bi,bj->bij", err, xn)).clamp(-5.0, 5.0)
            st["W"] = W
        elif self.kind == "gated_deltanet":
            # Yang et al. 2024: S_t = alpha * S_{t-1} (I - beta k k^T) + beta v k^T
            alpha, beta = self.p1, self.p2
            W = st["W"]
            k = x_prev / (x_prev.norm(dim=-1, keepdim=True) + 1e-6)
            Sk = torch.einsum("bij,bj->bi", W, k)
            W = alpha * (W - beta * torch.einsum("bi,bj->bij", Sk, k)) + beta * torch.einsum("bi,bj->bij", y_curr, k)
            st["W"] = W
        return st


class SmallCausalTransformer(nn.Module):
    """2-layer d_model=128 (~420K params) Backprop Causal Transformer (for Concepts64 OR Raw Bytes)."""

    def __init__(self, mode: str, d_in: int = 64, d_model: int = 128, nhead: int = 4, nlayers: int = 2, max_len: int = 256):
        super().__init__()
        self.mode = mode
        self.pos = nn.Embedding(max_len, d_model)
        if mode == "concepts":
            self.in_proj = nn.Linear(d_in, d_model)
            self.out_proj = nn.Linear(d_model, d_in)
        else:
            self.in_proj = nn.Embedding(256, d_model)
            self.out_proj = nn.Linear(d_model, 256)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=512, dropout=0.05, activation="gelu", batch_first=True, norm_first=True
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape[0], x.shape[1]
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.in_proj(x) + self.pos(pos)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.ln(self.tr(h, mask=mask))
        return self.out_proj(h)


def calibrate_bpb(val_preds: torch.Tensor, val_targs: torch.Tensor, test_preds: torch.Tensor, test_targs: torch.Tensor) -> Tuple[float, float]:
    """Calibrate single scalar temperature beta on wiki_validation -> exact Bernoulli bits-per-byte (BPB) on wiki_test."""
    yb_v = (val_targs >= 0.0).float()
    yb_t = (test_targs >= 0.0).float()
    best_beta, best_v = 1.0, 1e9
    for beta in np.linspace(0.2, 8.0, 40):
        # BCE per bit -> sum over 8 bits / log(2) = exact BPB!
        bce = F.binary_cross_entropy_with_logits(float(beta) * val_preds, yb_v, reduction="mean").item()
        bpb_v = 8.0 * bce / math.log(2.0)
        if bpb_v < best_v:
            best_v, best_beta = bpb_v, float(beta)
    bce_t = F.binary_cross_entropy_with_logits(best_beta * test_preds, yb_t, reduction="mean").item()
    return 8.0 * bce_t / math.log(2.0), best_beta


def run_part3(concept_corpus: WikiConceptCorpusV4, wiki_corpus: WikiCorpus, delta_lr: float, device: torch.device) -> Dict:
    print("\n================ PART 3: 4 Modern Baselines + Byte BPB + Systems Compute Accounting ================")
    docs_val_np, _ = concept_corpus.get_eval_documents("validation", n_docs=12, doc_len=48, seed=91401)
    docs_val = torch.from_numpy(docs_val_np).to(device)
    docs_test_np, _ = concept_corpus.get_eval_documents("test", n_docs=24, doc_len=48, seed=91404)
    docs_test = torch.from_numpy(docs_test_np).to(device)
    docs_4_np, _ = concept_corpus.get_eval_documents("test", n_docs=24, doc_len=24, seed=92804)
    docs_4 = torch.from_numpy(docs_4_np.reshape(6, 4, 24, 64)).to(device)
    byte_val = torch.from_numpy(wiki_corpus.sample_byte_batch("validation", 12, 240, np.random.default_rng(91000))).to(device)
    byte_test = torch.from_numpy(wiki_corpus.sample_byte_batch("test", 24, 240, np.random.default_rng(91001))).to(device)
    periph, tok, _ = load_frozen_peripheral_v4(device)
    wiki_arts = [a for a in concept_corpus.splits["test"] if len(a["concepts"]) >= 24 and a["title"].isascii()][:6]

    # 3a. Tune Online RLS, TTT-Linear, and Gated DeltaNet strictly on wiki_validation!
    tuned_cfgs = {}
    with torch.no_grad():
        for kind, grid in [
            ("rls", [(lam, al) for lam in (0.95, 0.98, 0.995, 1.0) for al in (0.1, 0.5, 2.0)]),
            ("ttt_linear", [(lr, 0.0) for lr in (0.05, 0.15, 0.30, 0.50, 0.80, 1.0)]),
            ("gated_deltanet", [(a, b) for a in (0.92, 0.97, 0.99, 1.0) for b in (0.15, 0.35, 0.60, 0.85)]),
        ]:
            best_sc, best_p = -1e9, grid[0]
            for p1, p2 in grid:
                m = FastOnlineBaseline(kind, 64, p1, p2, device)
                st = m.init(12)
                ps = []
                for t in range(47):
                    ps.append(m.predict(st, docs_val[:, t]))
                    st = m.update(st, docs_val[:, t], docs_val[:, t + 1])
                c_val = float(cos_sim_vec(torch.stack(ps, 1)[:, 12:], docs_val[:, 13:]).mean().item())
                # Also validate 4-domain conflict balance
                ep = make_high_load_continual_episode(4, 64, 4, 12, 3, 0.65, np.random.default_rng(8896))
                st2 = m.init(4)
                for s_np, lm in zip(ep["streams"], ep["learn_masks"]):
                    s_t = torch.from_numpy(s_np).to(device)
                    for t in range(1, s_t.shape[1]):
                        if lm[t]:
                            st2 = m.update(st2, s_t[:, t - 1], s_t[:, t])
                ca = float(cos_sim_vec(torch.stack([m.predict(st2, torch.from_numpy(ep["cues"][0][:, i]).to(device)) for i in range(12)], 1), torch.from_numpy(ep["vals"][0]).to(device)).mean().item())
                cd = float(cos_sim_vec(torch.stack([m.predict(st2, torch.from_numpy(ep["cues"][-1][:, i]).to(device)) for i in range(12)], 1), torch.from_numpy(ep["vals"][-1]).to(device)).mean().item())
                sc = 1.5 * c_val + 1.5 * 0.5 * (ca + cd) + 2.0 * min(ca, cd)
                if sc > best_sc:
                    best_sc, best_p = sc, (p1, p2)
            tuned_cfgs[kind] = {"p1": best_p[0], "p2": best_p[1], "val_score": best_sc}
            print(f"  [3a-Tune] {kind:15s}: p1={best_p[0]}, p2={best_p[1]} (val_score={best_sc:.3f})")

    # 3b. Evaluate RLS, TTT-Linear, Gated DeltaNet across Gates 1 (C64 & A8 w/ BPB), 2a, 2b, 4c!
    baselines_res = {}
    with torch.no_grad():
        for kind in ("rls", "ttt_linear", "gated_deltanet"):
            p1, p2 = tuned_cfgs[kind]["p1"], tuned_cfgs[kind]["p2"]
            m64 = FastOnlineBaseline(kind, 64, p1, p2, device)
            # Gate 1 C64
            st = m64.init(24)
            ps = []
            for t in range(47):
                ps.append(m64.predict(st, docs_test[:, t]))
                st = m64.update(st, docs_test[:, t], docs_test[:, t + 1])
            g1_c64 = float(cos_sim_vec(torch.stack(ps, 1), docs_test[:, 1:]).mean().item())

            # Gate 1 A8 (with calibrated BPB!)
            m8 = FastOnlineBaseline(kind, 8, p1, p2, device)
            stv = m8.init(12); psv = []
            for t in range(239):
                psv.append(m8.predict(stv, byte_val[:, t]))
                stv = m8.update(stv, byte_val[:, t], byte_val[:, t + 1])
            stt = m8.init(24); pst = []
            for t in range(239):
                pst.append(m8.predict(stt, byte_test[:, t]))
                stt = m8.update(stt, byte_test[:, t], byte_test[:, t + 1])
            PV, PT = torch.stack(psv, 1), torch.stack(pst, 1)
            ma = RawByteInterface.metrics(PT, byte_test[:, 1:])
            bpb_a8, beta_a8 = calibrate_bpb(PV, byte_val[:, 1:], PT, byte_test[:, 1:])

            # Gate 2a (3 seeds)
            g2a_a, g2a_m, g2a_t1, g2a_ax = [], [], [], []
            for sd in SEEDS:
                ep = make_high_load_continual_episode(12, 64, 4, 16, 3, 0.65, np.random.default_rng(92500 + sd))
                st2 = m64.init(12)
                for s_np, lm in zip(ep["streams"], ep["learn_masks"]):
                    s_t = torch.from_numpy(s_np).to(device)
                    for t in range(1, s_t.shape[1]):
                        if lm[t]:
                            st2 = m64.update(st2, s_t[:, t - 1], s_t[:, t])
                all_v = torch.from_numpy(ep["all_vals"]).to(device)
                dc, dt1 = [], []
                for di in range(4):
                    c_d = torch.from_numpy(ep["cues"][di]).to(device)
                    v_d = torch.from_numpy(ep["vals"][di]).to(device)
                    pr = torch.stack([m64.predict(st2, c_d[:, i]) for i in range(16)], 1)
                    dc.append(float(cos_sim_vec(pr, v_d).mean().item()))
                    xn = pr / (pr.norm(dim=-1, keepdim=True) + 1e-8)
                    pidx = torch.einsum("bqd,bkd->bqk", xn, all_v).argmax(dim=-1)
                    tg = (di * 16 + torch.arange(16, device=device)).unsqueeze(0)
                    dt1.append(float((pidx == tg).float().mean().item()))
                g2a_a.append(dc[0]); g2a_m.append(float(np.mean(dc))); g2a_t1.append(float(np.mean(dt1))); g2a_ax.append(dc[0] * float(np.mean(dc[1:])))

            # Gate 2b (4-Doc Wiki)
            st2b = m64.init(6)
            for di in range(4):
                for _ in range(2):
                    for t in range(23):
                        st2b = m64.update(st2b, docs_4[:, di, t], docs_4[:, di, t + 1])
            dc_2b = []
            for di in range(4):
                pr = torch.stack([m64.predict(st2b, docs_4[:, di, t]) for t in range(23)], 1)
                dc_2b.append(float(cos_sim_vec(pr, docs_4[:, di, 1:]).mean().item()))

            # Gate 4c OpenGen
            c4c, f1_4c, nn_4c = [], [], []
            for art in wiki_arts:
                seq = torch.from_numpy(art["concepts"][:18]).unsqueeze(0).to(device)
                texts = art["texts"][:18]
                st4 = m64.init(1)
                for _ in range(5):
                    for t in range(17):
                        st4 = m64.update(st4, seq[:, t], seq[:, t + 1])
                positions = list(range(1, 17, 2))
                preds4 = torch.cat([m64.predict(st4, seq[:, pos]) for pos in positions], dim=0)
                xn = preds4 / (preds4.norm(dim=-1, keepdim=True) + 1e-8)
                txts = periph.decode_to_texts(xn, tok)
                for idx_p, pos in enumerate(positions):
                    c4c.append(float((xn[idx_p] * seq[0, pos + 1]).sum().item()))
                    f1, _ = text_f1_bleu1(txts[idx_p], texts[pos + 1])
                    f1_4c.append(f1)
                    nn_4c.append(1.0 if int((xn[idx_p : idx_p + 1] @ seq[0].T).argmax().item()) == pos + 1 else 0.0)

            baselines_res[kind] = {
                "tuned": tuned_cfgs[kind],
                "g1_c64_cos": g1_c64,
                "g1_a8": {**ma, "bpb": bpb_a8, "cal_beta": beta_a8},
                "g2a": {"dom_a": agg_s(g2a_a), "mean": agg_s(g2a_m), "top1": agg_s(g2a_t1), "axbcd": agg_s(g2a_ax)},
                "g2b_wiki4": {"doc1": dc_2b[0], "doc4": dc_2b[3], "mean": float(np.mean(dc_2b))},
                "g4c_open_gen": {"cos": float(np.mean(c4c)), "f1": float(np.mean(f1_4c)), "exact_nn": float(np.mean(nn_4c))},
            }
            br = baselines_res[kind]
            print(
                f"  [3b-{kind:14s}] G1 C64={br['g1_c64_cos']:+.3f} A8={br['g1_a8']['bit_acc']*100:5.2f}%(BPB={br['g1_a8']['bpb']:.3f}) | "
                f"2a A={br['g2a']['dom_a']['mean']:+.3f} Mean={br['g2a']['mean']['mean']:+.3f} Top1={br['g2a']['top1']['mean']*100:5.1f}% | "
                f"2b Wiki4={br['g2b_wiki4']['mean']:+.3f} | 4c F1={br['g4c_open_gen']['f1']*100:5.1f}%"
            )

        # Calibrate exact BPB for v6 Base, v6 Small, v6 Large, and Tuned Delta on the exact same byte_val/byte_test!
        bpb_models = {}
        ba = ContinuousBrainV6([8, 128, 128], 16, device)
        for label, sc, md in [("v6_delta", "base", "delta"), ("v6_small", "small", "full"), ("v6_base", "base", "full"), ("v6_large", "large", "full")]:
            bpbs, bits, exs = [], [], []
            for sd in SEEDS:
                dna = load_v6("full", sd, device, scale=sc)
                rg = torch.Generator(device=device).manual_seed(sd + 2000)
                stv = ba.init_state(12, seed=sd + 2000); psv = []
                for t in range(239):
                    stv, _, xh, _, _ = ba.step(dna, stv, byte_val[:, t], learn=True, mode=md, delta_lr=delta_lr, rng=rg)
                    psv.append(xh)
                stt = ba.init_state(24, seed=sd + 2000); pst = []
                for t in range(239):
                    stt, _, xh, _, _ = ba.step(dna, stt, byte_test[:, t], learn=True, mode=md, delta_lr=delta_lr, rng=rg)
                    pst.append(xh)
                PV, PT = torch.stack(psv, 1), torch.stack(pst, 1)
                bpb_s, _ = calibrate_bpb(PV, byte_val[:, 1:], PT, byte_test[:, 1:])
                ma = RawByteInterface.metrics(PT, byte_test[:, 1:])
                bpbs.append(bpb_s); bits.append(ma["bit_acc"]); exs.append(ma["exact_byte_acc"])
            bpb_models[label] = {"bpb": agg_s(bpbs), "bit_acc": agg_s(bits), "exact_byte_acc": agg_s(exs)}
            print(f"  [3b-BPB {label:8s}]: BPB={bpb_models[label]['bpb']['mean']:.3f}±{bpb_models[label]['bpb']['sd_ddof1']:.3f} | bit={bpb_models[label]['bit_acc']['mean']*100:5.2f}% | byte={bpb_models[label]['exact_byte_acc']['mean']*100:4.2f}%")

    # 3c. Train Small Backprop Causal Transformer (2-layer d=128, ~420K params) strictly on wiki_train!
    t_tr0 = time.time()
    torch.manual_seed(101)
    tr_c = SmallCausalTransformer("concepts", d_in=64, d_model=128, nhead=4, nlayers=2, max_len=64).to(device)
    n_params_c = sum(p.numel() for p in tr_c.parameters())
    opt_c = torch.optim.AdamW(tr_c.parameters(), lr=2e-3, weight_decay=1e-2)
    rng_tr = np.random.default_rng(3030)
    for step in range(450):
        opt_c.zero_grad(set_to_none=True)
        xb = torch.from_numpy(concept_corpus.sample_concept_batch("train", 32, 48, rng_tr)).to(device)
        out_c = tr_c(xb[:, :-1])
        loss_c = 64.0 * ((out_c - xb[:, 1:]) ** 2).mean() + (1.0 - cos_sim_vec(out_c, xb[:, 1:]).mean())
        loss_c.backward()
        opt_c.step()
    tr_c.eval()
    t_tr_c = time.time() - t_tr0

    # Byte Transformer strictly on wiki_train raw bytes!
    t_trb0 = time.time()
    torch.manual_seed(101)
    tr_b = SmallCausalTransformer("bytes", d_in=256, d_model=128, nhead=4, nlayers=2, max_len=256).to(device)
    n_params_b = sum(p.numel() for p in tr_b.parameters())
    opt_b = torch.optim.AdamW(tr_b.parameters(), lr=3e-3, weight_decay=1e-2)
    # Sample integer byte streams directly from WikiCorpus's exact same train split
    pow2_np = (2 ** np.arange(7, -1, -1, dtype=np.int64)).reshape(1, 1, 8)
    for step in range(450):
        opt_b.zero_grad(set_to_none=True)
        bip = wiki_corpus.sample_byte_batch("train", 32, 240, rng_tr)
        batch_u8 = ((bip >= 0.0).astype(np.int64) * pow2_np).sum(axis=-1)
        xb = torch.from_numpy(batch_u8).to(device)
        logits = tr_b(xb[:, :-1])
        loss_b = F.cross_entropy(logits.reshape(-1, 256), xb[:, 1:].reshape(-1))
        loss_b.backward()
        opt_b.step()
    tr_b.eval()
    t_tr_b = time.time() - t_trb0

    with torch.no_grad():
        # Eval Concept Transformer on Gate 1 (full context), Gate 2a (post-reset), Gate 2b (post-reset), Gate 4c (post-reset)!
        p_g1 = tr_c(docs_test[:, :-1])
        tr_g1_c64 = float(cos_sim_vec(p_g1, docs_test[:, 1:]).mean().item())
        # Post-context-reset Gate 2a (1-token cue only since context is wiped and weights are frozen!)
        ep2 = make_high_load_continual_episode(12, 64, 4, 16, 3, 0.65, np.random.default_rng(92601))
        all_v = torch.from_numpy(ep2["all_vals"]).to(device)
        dc2, dt2 = [], []
        for di in range(4):
            c_d = torch.from_numpy(ep2["cues"][di]).to(device).reshape(12 * 16, 1, 64)
            v_d = torch.from_numpy(ep2["vals"][di]).to(device)
            pr = tr_c(c_d).squeeze(1).view(12, 16, 64)
            dc2.append(float(cos_sim_vec(pr, v_d).mean().item()))
            xn = pr / (pr.norm(dim=-1, keepdim=True) + 1e-8)
            pidx = torch.einsum("bqd,bkd->bqk", xn, all_v).argmax(dim=-1)
            tg = (di * 16 + torch.arange(16, device=device)).unsqueeze(0)
            dt2.append(float((pidx == tg).float().mean().item()))
        # Post-reset Gate 2b (each doc passed fresh after context wipe -> uses ONLY static offline prior!)
        pr2b = tr_c(docs_4.reshape(24, 24, 64)[:, :-1]).view(6, 4, 23, 64)
        tr_2b = float(cos_sim_vec(pr2b, docs_4[:, :, 1:]).mean().item())
        # Post-reset Gate 4c (1-clause cue after wipe -> static offline prior only!)
        c4c, f1_4c, nn_4c = [], [], []
        for art in wiki_arts:
            seq = torch.from_numpy(art["concepts"][:18]).unsqueeze(0).to(device)
            texts = art["texts"][:18]
            positions = list(range(1, 17, 2))
            preds4 = tr_c(seq[0, positions].unsqueeze(1)).squeeze(1)
            xn = preds4 / (preds4.norm(dim=-1, keepdim=True) + 1e-8)
            txts = periph.decode_to_texts(xn, tok)
            for idx_p, pos in enumerate(positions):
                c4c.append(float((xn[idx_p] * seq[0, pos + 1]).sum().item()))
                f1, _ = text_f1_bleu1(txts[idx_p], texts[pos + 1])
                f1_4c.append(f1)
                nn_4c.append(1.0 if int((xn[idx_p : idx_p + 1] @ seq[0].T).argmax().item()) == pos + 1 else 0.0)

        # Eval Byte Transformer on exact same byte_test!
        # Recover exact uint8 bytes from bipolar {-1,+1}^8!
        bits_u8 = (byte_test >= 0.0).long()
        pow2 = (2 ** torch.arange(7, -1, -1, device=device)).view(1, 1, 8)
        bytes_u8 = (bits_u8 * pow2).sum(dim=-1)  # [24, 240]
        logits_t = tr_b(bytes_u8[:, :-1])
        ce_nats = F.cross_entropy(logits_t.reshape(-1, 256), bytes_u8[:, 1:].reshape(-1)).item()
        tr_bpb = ce_nats / math.log(2.0)
        pred_u8 = logits_t.argmax(dim=-1)
        tr_exact_byte = float((pred_u8 == bytes_u8[:, 1:]).float().mean().item())
        pred_bits = ((pred_u8.unsqueeze(-1) >> torch.arange(7, -1, -1, device=device)) & 1)
        tr_bit_acc = float((pred_bits == bits_u8[:, 1:]).float().mean().item())

    baselines_res["small_causal_transformer"] = {
        "concept_params": n_params_c, "byte_params": n_params_b,
        "train_sec_concepts": round(t_tr_c, 1), "train_sec_bytes": round(t_tr_b, 1),
        "g1_c64_cos_full_ctx": tr_g1_c64,
        "g1_a8_full_ctx": {"bpb": tr_bpb, "bit_acc": tr_bit_acc, "exact_byte_acc": tr_exact_byte},
        "g2a_post_reset": {"dom_a": dc2[0], "mean": float(np.mean(dc2)), "top1": float(np.mean(dt2))},
        "g2b_wiki4_post_reset_static_prior": tr_2b,
        "g4c_open_gen_post_reset": {"cos": float(np.mean(c4c)), "f1": float(np.mean(f1_4c)), "exact_nn": float(np.mean(nn_4c))},
    }
    print(
        f"  [3c-SmallTrans {n_params_c//1000}K] G1 C64(ctx)={tr_g1_c64:+.3f} A8(ctx)={tr_bit_acc*100:5.2f}%(byte={tr_exact_byte*100:5.2f}%,BPB={tr_bpb:.3f}) | "
        f"Post-Reset 2a Top1={np.mean(dt2)*100:4.1f}% | 2b={tr_2b:+.3f} | 4c F1={np.mean(f1_4c)*100:4.1f}%"
    )

    # 3d. Systems Compute Accounting Table (Inner ms/tick on RTX 5080 & CPU across D=128..1024 + Outer GPU-hours!)
    latency = {}
    with torch.no_grad():
        dna_gpu = load_v6("full", 101, device, scale="base")
        dna_cpu = load_v6("full", 101, torch.device("cpu"), scale="base")
        for D in (128, 256, 512, 1024):
            latency[f"D{D}"] = {}
            for dev_name, dev_obj, dna_d in [("rtx5080_cuda", device, dna_gpu), ("cpu_4thr", torch.device("cpu"), dna_cpu)]:
                if dev_name == "cpu_4thr":
                    torch.set_num_threads(4)
                br = ContinuousBrainV6([64, D, D], 16, dev_obj)
                for bsz in (1, 8):
                    st = br.init_state(bsz, seed=1)
                    x = torch.randn(bsz, 64, device=dev_obj)
                    x = x / (x.norm(dim=-1, keepdim=True) + 1e-8)
                    rg = torch.Generator(device=dev_obj).manual_seed(1)
                    for _ in range(5):
                        st, _, _, _, _ = br.step(dna_d, st, x, learn=True, rng=rg)
                    if dev_obj.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.time()
                    n_it = 30 if (dev_obj.type == "cuda" or D <= 512) else 10
                    for _ in range(n_it):
                        st, _, _, _, _ = br.step(dna_d, st, x, learn=True, rng=rg)
                    if dev_obj.type == "cuda":
                        torch.cuda.synchronize()
                    ms = 1000.0 * (time.time() - t0) / float(n_it)
                    latency[f"D{D}"][f"{dev_name}_B{bsz}_ms_per_tick"] = round(ms, 3)
            print(
                f"  [3d-Latency D={D:4d}] RTX5080 B1={latency[f'D{D}']['rtx5080_cuda_B1_ms_per_tick']:.2f}ms B8={latency[f'D{D}']['rtx5080_cuda_B8_ms_per_tick']:.2f}ms | "
                f"CPU(4t) B1={latency[f'D{D}']['cpu_4thr_B1_ms_per_tick']:.2f}ms B8={latency[f'D{D}']['cpu_4thr_B8_ms_per_tick']:.2f}ms"
            )

    compute_accounting = {
        "note": "Inner-loop latency measured with dense-masked PyTorch execution (theoretical block-sparse FLOP savings ~ 1 - skip_rate require custom sparse kernels).",
        "outer_training_budget": {
            "v5_bptt_base_per_seed": {"hardware": "CPU 4-thr (6 parallel)", "steps": 180, "wall_clock_min": 16.3, "gpu_hours": 0.0},
            "v6_pgpe_small_3seeds": {"hardware": "RTX 5080 (3 parallel)", "gens": 320, "pop": 128, "genome_evals_per_seed": 40960, "wall_clock_min": 29.8, "gpu_hours": 0.50},
            "v6_pgpe_base_3seeds": {"hardware": "RTX 5080 (3 parallel)", "gens": 320, "pop": 128, "genome_evals_per_seed": 40960, "wall_clock_min": 31.5, "gpu_hours": 0.53},
            "v6_pgpe_large_3seeds": {"hardware": "RTX 5080 (3 parallel)", "gens": 320, "pop": 128, "genome_evals_per_seed": 40960, "wall_clock_min": 33.8, "gpu_hours": 0.56},
            "small_transformer_offline": {"hardware": "RTX 5080", "steps": 450, "concepts_sec": round(t_tr_c, 1), "bytes_sec": round(t_tr_b, 1)},
        },
        "inner_latency_ms_per_tick": latency,
    }
    return {"baselines": baselines_res, "v6_byte_bpb": bpb_models, "compute_accounting": compute_accounting}


# ============================================================================
# PART 4: Controlled Multimodal Grounding / Ambiguity-Cost Experiment (M=1..4)
# ============================================================================
@torch.no_grad()
def run_part4(device: torch.device) -> Dict:
    print("\n================ PART 4: Controlled Multimodal Grounding / Ambiguity-Cost (M=1..4, ZERO Pretrained Confound) ================")
    brain = ContinuousBrainV6([64, 128, 128], 16, device)
    N_lat = 16
    B_ep = 16
    max_passes = 16
    out = {}

    for M in (1, 2, 3, 4):
        stc_seeds, final_t1_seeds, final_cos_seeds, overlap_seeds = [], [], [], []
        curve_by_pass = {p: [] for p in range(1, max_passes + 1)}

        for sd in SEEDS:
            dna = load_v6("full", sd, device, scale="base")
            rng = np.random.default_rng(44000 + sd * 10 + M)
            rg = torch.Generator(device=device).manual_seed(44000 + sd * 10 + M)

            # Construct N=16 latent concepts defined by 4 complementary latent attributes (2x2x2x2 + continuous
            # nuance): each sensory modality m in {0,1,2,3} observes a distinct noisy 16D view of the latent
            # object. M=1 is genuinely partially observable (concepts sharing modality-1 cluster overlap strongly:
            # inter-class cos ~ 0.62); adding independent modalities M=2,3,4 resolves ambiguity while keeping
            # total input norm strictly constant at ||x|| = 1 (ZERO pretrained encoder confound!).
            targets = np.zeros((B_ep, N_lat, 64), dtype=np.float32)
            proto = np.zeros((B_ep, N_lat, 4, 16), dtype=np.float32)
            for b in range(B_ep):
                q, _ = np.linalg.qr(rng.standard_normal((64, 64)).astype(np.float32))
                targets[b] = q[:N_lat]
                # Modality 0: high-overlap low-rank base channel (4 coarse clusters + shared background -> cos ~ 0.65)
                shared0 = rng.standard_normal(16).astype(np.float32)
                shared0 /= (np.linalg.norm(shared0) + 1e-8)
                clust0 = rng.standard_normal((4, 16)).astype(np.float32)
                clust0 /= (np.linalg.norm(clust0, axis=-1, keepdims=True) + 1e-8)
                fine0 = rng.standard_normal((N_lat, 16)).astype(np.float32)
                fine0 /= (np.linalg.norm(fine0, axis=-1, keepdims=True) + 1e-8)
                for idx_c in range(N_lat):
                    v0 = 0.72 * shared0 + 0.52 * clust0[idx_c % 4] + 0.45 * fine0[idx_c]
                    proto[b, idx_c, 0, :] = v0 / (np.linalg.norm(v0) + 1e-8)
                # Modalities 1, 2, 3: independent complementary sensory views (near-orthogonal distinct attributes!)
                for m in range(1, 4):
                    qm, _ = np.linalg.qr(rng.standard_normal((16, 16)).astype(np.float32))
                    perm_m = rng.permutation(N_lat)
                    # Mild shared modality background (0.25) + distinct concept signature (0.97)
                    bg_m = rng.standard_normal(16).astype(np.float32)
                    bg_m /= (np.linalg.norm(bg_m) + 1e-8)
                    for idx_c in range(N_lat):
                        vm = 0.20 * bg_m + 0.98 * qm[perm_m[idx_c]]
                        proto[b, idx_c, m, :] = vm / (np.linalg.norm(vm) + 1e-8)

            def sample_obs(noisy: bool = True) -> torch.Tensor:
                x = np.zeros((B_ep, N_lat, 64), dtype=np.float32)
                for m in range(M):
                    ch = proto[:, :, m, :].copy()
                    if noisy:
                        ch = ch + 0.22 * rng.standard_normal(ch.shape).astype(np.float32)
                    x[:, :, m * 16 : (m + 1) * 16] = ch
                # Fixed total input norm ||x|| = 1 for ALL M in {1, 2, 3, 4}!
                x /= (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)
                return torch.from_numpy(x).to(device)

            # Measure actual pairwise inter-class cosine of clean observations for this M
            x_clean = sample_obs(noisy=False)
            gram = torch.einsum("bid,bjd->bij", x_clean, x_clean)
            off_diag = gram[:, ~torch.eye(N_lat, dtype=torch.bool, device=device)].mean().item()
            overlap_seeds.append(float(off_diag))

            t_all = torch.from_numpy(targets).to(device)
            st = brain.init_state(B_ep, seed=sd + 4400)
            z_sep = torch.zeros(B_ep, 64, device=device)

            reached_ep = np.full(B_ep, max_passes + 1, dtype=np.float64)
            final_t1 = 0.0
            final_cos = 0.0
            for p_idx in range(1, max_passes + 1):
                x_obs = sample_obs(noisy=True)
                order = rng.permutation(N_lat)
                for idx_c in order:
                    st, _, _, _, _ = brain.step(dna, st, x_obs[:, idx_c], learn=False, rng=rg)
                    st, _, _, _, _ = brain.step(dna, st, t_all[:, idx_c], learn=True, rng=rg)
                    st, _, _, _, _ = brain.step(dna, st, z_sep, learn=False, rng=rg)

                # Probe post-wipe Top-1 accuracy on fresh noisy observations!
                x_q = sample_obs(noisy=True)
                _, _, xh, _, _ = brain.step(dna, st.wipe_activations(q_mult=N_lat), x_q.reshape(B_ep * N_lat, 64), learn=False, rng=rg)
                xh = xh.view(B_ep, N_lat, 64)
                xn = xh / (xh.norm(dim=-1, keepdim=True) + 1e-8)
                pidx = torch.einsum("bqd,bkd->bqk", xn, t_all).argmax(dim=-1)
                t_g = torch.arange(N_lat, device=device).unsqueeze(0)
                ep_acc = (pidx == t_g).float().mean(dim=-1).cpu().numpy()  # [B_ep]
                curve_by_pass[p_idx].append(float(ep_acc.mean()))
                for bi in range(B_ep):
                    if ep_acc[bi] >= 0.80 and reached_ep[bi] > max_passes:
                        reached_ep[bi] = float(p_idx)
                if p_idx == max_passes:
                    final_t1 = float(ep_acc.mean())
                    final_cos = float(cos_sim_vec(xh, t_all).mean().item())

            stc_seeds.append(float(reached_ep.mean()))
            final_t1_seeds.append(final_t1)
            final_cos_seeds.append(final_cos)

        out[f"M={M}"] = {
            "modalities": M,
            "mean_interclass_cos": agg_s(overlap_seeds),
            "passes_to_80pct_top1": agg_s(stc_seeds),
            "final_post_wipe_top1": agg_s(final_t1_seeds),
            "final_post_wipe_cos": agg_s(final_cos_seeds),
            "learning_curve_top1": {str(p): agg_s(curve_by_pass[p])["mean"] for p in range(1, max_passes + 1)},
        }
        r = out[f"M={M}"]
        print(
            f"  [Part 4 M={M}] inter-class cos={r['mean_interclass_cos']['mean']:.3f} | "
            f"passes-to-80%={r['passes_to_80pct_top1']['mean']:.2f}±{r['passes_to_80pct_top1']['sd_ddof1']:.2f} | "
            f"Final Top-1={r['final_post_wipe_top1']['mean']*100:5.1f}%±{r['final_post_wipe_top1']['sd_ddof1']*100:4.1f}% | "
            f"Cos={r['final_post_wipe_cos']['mean']:+.3f}"
        )
    return out


# ============================================================================
# PART 5: Low-Precision Plasticity Ablation (FP32/FP16/BF16/INT8/INT4 ± SR)
# ============================================================================
def quantize_tensor(x: torch.Tensor, mode: str, rng: torch.Generator, v_min: float, v_max: float) -> torch.Tensor:
    if mode == "fp32":
        return x
    if mode == "fp16":
        return x.half().float()
    if mode == "bf16":
        return x.bfloat16().float()
    bits = 8 if mode.startswith("int8") else 4
    stochastic = mode.endswith("_sr")
    levels = float((1 << bits) - 1)
    scale = (v_max - v_min) / levels
    q_real = ((x.clamp(v_min, v_max) - v_min) / scale)
    if stochastic:
        flo = torch.floor(q_real)
        prob = q_real - flo
        u = torch.rand(q_real.shape, generator=rng, device=x.device, dtype=x.dtype)
        q_int = (flo + (u < prob).float()).clamp(0.0, levels)
    else:
        q_int = torch.round(q_real).clamp(0.0, levels)
    return v_min + q_int * scale


def quantize_state_weights(st, qmode: str, rng: torch.Generator) -> None:
    if qmode == "fp32":
        return
    for l in range(len(st.W_td)):
        st.W_td[l] = quantize_tensor(st.W_td[l], qmode, rng, -3.5, 3.5)
        st.W_bu[l] = quantize_tensor(st.W_bu[l], qmode, rng, -3.5, 3.5)
        st.M_td[l] = quantize_tensor(st.M_td[l], qmode, rng, 0.0, 1.0)
        st.M_bu[l] = quantize_tensor(st.M_bu[l], qmode, rng, 0.0, 1.0)


@torch.no_grad()
def run_part5(concept_corpus: WikiConceptCorpusV4, wiki_corpus: WikiCorpus, device: torch.device) -> Dict:
    print("\n================ PART 5: Low-Precision Plasticity Ablation (FP32/FP16/BF16/INT8/INT4 ± SR) ================")
    docs_np, _ = concept_corpus.get_eval_documents("test", n_docs=24, doc_len=48, seed=91404)
    docs_t = torch.from_numpy(docs_np).to(device)
    byte_test = torch.from_numpy(wiki_corpus.sample_byte_batch("test", 24, 240, np.random.default_rng(91001))).to(device)

    bc = ContinuousBrainV6([64, 128, 128], 16, device)
    ba = ContinuousBrainV6([8, 128, 128], 16, device)
    qmodes = ["fp32", "fp16", "bf16", "int8_rn", "int8_sr", "int4_rn", "int4_sr"]
    out = {}

    for qm in qmodes:
        c64_l, a8_l, g2a_a, g2a_m, g2a_t1 = [], [], [], [], []
        for sd in SEEDS:
            dna = load_v6("full", sd, device, scale="base")
            rg = torch.Generator(device=device).manual_seed(sd + 5500)
            qrg = torch.Generator(device=device).manual_seed(sd + 7700)

            # Gate 1 C64
            st = bc.init_state(24, seed=sd + 1000)
            quantize_state_weights(st, qm, qrg)
            ps = []
            for t in range(47):
                st, _, xh, _, _ = bc.step(dna, st, docs_t[:, t], learn=True, rng=rg)
                quantize_state_weights(st, qm, qrg)
                ps.append(xh)
            c64_l.append(float(cos_sim_vec(torch.stack(ps, 1), docs_t[:, 1:]).mean().item()))

            # Gate 1 A8
            sta = ba.init_state(24, seed=sd + 2000)
            quantize_state_weights(sta, qm, qrg)
            pa = []
            for t in range(239):
                sta, _, xh, _, _ = ba.step(dna, sta, byte_test[:, t], learn=True, rng=rg)
                quantize_state_weights(sta, qm, qrg)
                pa.append(xh)
            a8_l.append(RawByteInterface.metrics(torch.stack(pa, 1), byte_test[:, 1:])["bit_acc"])

            # Gate 2a 64-pair continual conflict
            ep = make_high_load_continual_episode(12, 64, 4, 16, 3, 0.65, np.random.default_rng(92500 + sd))
            st2 = bc.init_state(12, seed=sd + 3100)
            quantize_state_weights(st2, qm, qrg)
            for s_np, lm in zip(ep["streams"], ep["learn_masks"]):
                s_t = torch.from_numpy(s_np).to(device)
                for t, dl in enumerate(lm):
                    st2, _, _, _, _ = bc.step(dna, st2, s_t[:, t], learn=dl, rng=rg)
                    if dl:
                        quantize_state_weights(st2, qm, qrg)
            all_v = torch.from_numpy(ep["all_vals"]).to(device)
            c_all = torch.stack([torch.from_numpy(c).to(device) for c in ep["cues"]], dim=1)
            v_all = torch.stack([torch.from_numpy(v).to(device) for v in ep["vals"]], dim=1)
            _, _, xh, _, _ = bc.step(dna, st2.wipe_activations(q_mult=64), c_all.reshape(12 * 64, 64), learn=False, rng=rg)
            xo = xh.view(12, 4, 16, 64)
            dc, dt1 = [], []
            for di in range(4):
                dc.append(float(cos_sim_vec(xo[:, di], v_all[:, di]).mean().item()))
                xn = xo[:, di] / (xo[:, di].norm(dim=-1, keepdim=True) + 1e-8)
                pidx = torch.einsum("bqd,bkd->bqk", xn, all_v).argmax(dim=-1)
                tg = (di * 16 + torch.arange(16, device=device)).unsqueeze(0)
                dt1.append(float((pidx == tg).float().mean().item()))
            g2a_a.append(dc[0]); g2a_m.append(float(np.mean(dc))); g2a_t1.append(float(np.mean(dt1)))

        out[qm] = {
            "g1_c64_cos": agg_s(c64_l), "g1_a8_bit": agg_s(a8_l),
            "g2a_dom_a": agg_s(g2a_a), "g2a_mean": agg_s(g2a_m), "g2a_top1": agg_s(g2a_t1),
        }
        r = out[qm]
        print(
            f"  [Part 5 {qm:7s}] G1 C64={r['g1_c64_cos']['mean']:+.3f} A8={r['g1_a8_bit']['mean']*100:5.2f}% | "
            f"2a A={r['g2a_dom_a']['mean']:+.3f}±{r['g2a_dom_a']['sd_ddof1']:.3f} Mean={r['g2a_mean']['mean']:+.3f} Top1={r['g2a_top1']['mean']*100:5.1f}%"
        )
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    concept_corpus = WikiConceptCorpusV4()
    wiki_corpus = WikiCorpus()
    delta_lr = float(json.loads((RES_DIR / "v6_delta_tuning.json").read_text())["best_delta_lr"])

    print(f"=== 5-Part Reviewer Defusal Suite (device={device}, delta_lr={delta_lr}) ===")
    p1 = run_part1(concept_corpus, wiki_corpus, device)
    p2 = run_part2(concept_corpus, delta_lr, device)
    p3 = run_part3(concept_corpus, wiki_corpus, delta_lr, device)
    p4 = run_part4(device)
    p5 = run_part5(concept_corpus, wiki_corpus, device)

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    out = {
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_vram_mb": round(peak_mb, 1),
        "part1_rigor_and_width": p1,
        "part2_always_learning_control": p2,
        "part3_modern_baselines_and_compute": p3,
        "part4_multimodal_ambiguity_cost": p4,
        "part5_low_precision_plasticity": p5,
    }
    out_path = RES_DIR / "reviewer_defusal_v6.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[PASS] All 5 Reviewer Defusal Parts saved to {out_path} in {time.time()-t0:.1f}s (Peak VRAM: {peak_mb:.1f} MB)")


if __name__ == "__main__":
    main()
