"""
Iteration 5 (v5) — Strict torch.no_grad() Blind Audit Across All 4 Scaling Axes
+ True Self-Timed Autonomous Settling (ZERO External K or sigma_k!) + DNA Capacity Sweep (~1 KB / ~2 KB / ~4 KB).

Audits 3 independent seeds (101, 202, 303) using ONLY frozen DigitalDNAv5 binaries:
  - Gate 1 (v5): Held-Out WikiText-2 64D Isotropic Concepts (24 x 48) & 8D Raw Bytes (24 x 240, 0 overshoot!)
  - Gate 2-Hard (v5):
      * 2a-Hard: 64-pair 4-Domain Conflict in D=128 + per-seed Mechanistic M drift audit
      * 2b-Hard: Real 4-Doc WikiText-2 Continual Post-Wipe (ZERO silence tokens!)
  - Gate 3 (v5):
      * Axis 1 (Depth): Zero-Retrain L = 2 -> 3 -> 4 -> 6 -> 8 (gap=6 & unseen gap=10, with No-TD ablation)
      * Axis 2 (Width): Zero-Retrain D = 128 -> 256 -> 512 -> 1024 + Hardware Block-Zero Skip
  - Gate 4-SelfTimed (v5, Axis 3 — Emergent Self-Timed Thinking Time, ZERO External K or sigma_k!):
      * 4a: Mixed Deterministic 1-mode vs Ambiguous 2-way & 4-way cues:
            reports emergent thinking ticks (`ticks_det` vs `ticks_amb`), pre-emission silent `g_out`,
            sharp-mode hit, mode entropy/coverage, AND zero-retrain safety-cap invariance (`max_ticks = 8, 12, 16`)!
      * 4b: Ambiguous English Story Branching (NO Candidate Bank!) via pure self-timed `think_and_emit`!
      * 4c: Held-Out `wiki_test` Article Online Read -> Hard Wipe -> Open-Ended Multi-Clause English
            Generation at D = 128 vs Zero-Retrain D = 512!
  - Axis 4 — DNA-Capacity Scaling (`small ~1.06 KB` vs `base ~2.08 KB` vs `large ~4.12 KB`):
      Head-to-head comparison across ALL 4 gates (3 seeds each)!

Saves complete JSON to /mnt/deepflow/continuous_bilevel_lm/results/summary_v5.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["HF_HOME"] = str(ROOT / ".cache" / "hf")
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")
os.environ["TMPDIR"] = str(ROOT / ".tmp")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from core.continuous_brain_v5 import ContinuousBrainV5, DigitalDNAv5
from data.benchmarks_v2 import make_high_load_continual_episode
from data.benchmarks_v3 import (
    AMBIGUOUS_ENGLISH_BRANCHES_V3,
    make_non_markov_hierarchy_v3,
)
from data.concept_peripheral_v4 import (
    WikiConceptCorpusV4,
    load_frozen_peripheral_v4,
)
from data.language_streams import RawByteInterface, WikiCorpus
from experiments.train_bilevel_dna_v5 import make_mixed_det_amb_episode

CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [101, 202, 303]


def cos_sim_vec(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    an = a / (torch.norm(a, dim=-1, keepdim=True) + 1e-8)
    bn = b / (torch.norm(b, dim=-1, keepdim=True) + 1e-8)
    return (an * bn).sum(dim=-1)


def agg(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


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


def load_dna_v5(mode: str, seed: int, device: torch.device, scale: str = "base") -> DigitalDNAv5:
    dna = DigitalDNAv5(seed=seed, scale=scale).to(device)
    if scale == "base":
        p = CKPT_DIR / (f"v5_dna_no_m_seed{seed}.bin" if mode == "no_m" else f"v5_dna_full_seed{seed}.bin")
    else:
        p = CKPT_DIR / f"v5_{scale}_dna_full_seed{seed}.bin"
    dna.load_bin(p)
    return dna


# ============================================================================
# GATE 1 (v5): Online WikiText-2 (64D Isotropic Concepts & 8D Raw Bytes)
# ============================================================================
@torch.no_grad()
def eval_gate1_v5(
    concept_corpus: WikiConceptCorpusV4,
    wiki_corpus: WikiCorpus,
    delta_lr: float,
    device: torch.device,
    scale: str = "base",
    modes: List[str] = ["static", "delta", "no_m", "full"],
) -> Dict:
    print(f"\n=== GATE 1 (v5 scale={scale}): Zero-Softmax Zero-Loopback Online WikiText-2 ===")
    docs_np, _ = concept_corpus.get_eval_documents("test", n_docs=24, doc_len=48, seed=91404)
    docs_t = torch.from_numpy(docs_np).to(device)
    bank_t = docs_t.reshape(-1, 64)
    targ_global_ids = torch.arange(24 * 48, device=device).view(24, 48)[:, 1:]

    rng_b = np.random.default_rng(91001)
    byte_test = torch.from_numpy(wiki_corpus.sample_byte_batch("test", batch_size=24, seq_len=240, rng=rng_b)).to(device)

    brain_c = ContinuousBrainV5(dims=[64, 128, 128], block_size=16, device=device)
    brain_a = ContinuousBrainV5(dims=[8, 128, 128], block_size=16, device=device)

    res_c, res_a = {}, {}
    for mode in modes:
        ps_c, ps_a = [], []
        for sd in SEEDS:
            dna = load_dna_v5(mode, sd, device, scale=scale)
            rg_g1 = torch.Generator(device="cpu").manual_seed(sd + 1000)
            st = brain_c.init_state(24, seed=sd + 1000)
            preds = []
            for t in range(docs_t.shape[1] - 1):
                st, xo, _, _, _ = brain_c.step(dna, st, docs_t[:, t], learn=True, mode=mode, delta_lr=delta_lr, track_stats=True, rng=rg_g1)
                preds.append(xo)
            P = torch.stack(preds, dim=1)
            T = docs_t[:, 1:]
            cos_all = float(cos_sim_vec(P, T).mean().item())
            mse_all = float(((P - T) ** 2).mean().item())
            var_all = float(((T - T.mean(dim=(0, 1), keepdim=True)) ** 2).mean().item()) + 1e-8
            r2_all = 1.0 - mse_all / var_all
            cos_q1 = float(cos_sim_vec(P[:, :12], T[:, :12]).mean().item())
            cos_q4 = float(cos_sim_vec(P[:, -12:], T[:, -12:]).mean().item())
            P_n = P.reshape(-1, 64)
            P_n = P_n / (P_n.norm(dim=-1, keepdim=True) + 1e-8)
            top5 = torch.topk(P_n @ bank_t.T, k=5, dim=-1).indices
            gids = targ_global_ids.reshape(-1)
            top1 = float((top5[:, 0] == gids).float().mean().item())
            top5_acc = float((top5 == gids.unsqueeze(-1)).any(dim=-1).float().mean().item())
            skip = 1.0 - float(st.active_blocks_sum) / float(max(1, st.total_blocks_sum))
            ps_c.append({
                "seed": sd, "cosine": cos_all, "mse": mse_all, "r2": r2_all,
                "top1_acc": top1, "top5_acc": top5_acc, "q1_cos": cos_q1, "q4_cos": cos_q4, "skip_rate": skip,
            })

            rg_a = torch.Generator(device="cpu").manual_seed(sd + 2000)
            st_a = brain_a.init_state(24, seed=sd + 2000)
            pa = []
            for t in range(byte_test.shape[1] - 1):
                st_a, xo, _, _, _ = brain_a.step(dna, st_a, byte_test[:, t], learn=True, mode=mode, delta_lr=delta_lr, track_stats=True, rng=rg_a)
                pa.append(xo)
            PA = torch.stack(pa, dim=1)
            ma = RawByteInterface.metrics(PA, byte_test[:, 1:])
            mq1 = RawByteInterface.metrics(PA[:, :60], byte_test[:, 1:61])
            mq4 = RawByteInterface.metrics(PA[:, -60:], byte_test[:, -60:])
            ps_a.append({
                "seed": sd, **ma, "q1_mse": mq1["mse"], "q4_mse": mq4["mse"],
                "skip_rate": 1.0 - float(st_a.active_blocks_sum) / float(max(1, st_a.total_blocks_sum)),
            })

        kc = [k for k in ps_c[0] if k != "seed"]
        ka = [k for k in ps_a[0] if k != "seed"]
        res_c[mode] = {"summary": {k: agg([r[k] for r in ps_c]) for k in kc}, "per_seed": ps_c}
        res_a[mode] = {"summary": {k: agg([r[k] for r in ps_a]) for k in ka}, "per_seed": ps_a}
        sc, sa = res_c[mode]["summary"], res_a[mode]["summary"]
        print(
            f"  Concepts64 [{mode:6s}]: cos={sc['cosine']['mean']:+.3f}±{sc['cosine']['std']:.3f} "
            f"(Q1 {sc['q1_cos']['mean']:+.3f}->Q4 {sc['q4_cos']['mean']:+.3f}) top5={sc['top5_acc']['mean']*100:4.2f}% skip={sc['skip_rate']['mean']*100:4.1f}%"
        )
        print(
            f"  RawBytes8  [{mode:6s}]: bit={sa['bit_acc']['mean']*100:5.2f}% byte={sa['exact_byte_acc']['mean']*100:4.2f}% "
            f"MSE {sa['q1_mse']['mean']:.3f}->{sa['q4_mse']['mean']:.3f} (all={sa['mse']['mean']:.3f})"
        )
    return {"track_c_concepts64": res_c, "track_a_bytes8": res_a}


# ============================================================================
# GATE 2-HARD (v5): High-Load 64-Pair Conflict + M Audit + Real 4-Doc Wiki
# ============================================================================
@torch.no_grad()
def eval_gate2_hard_v5(
    concept_corpus: WikiConceptCorpusV4,
    delta_lr: float,
    device: torch.device,
    scale: str = "base",
    modes: List[str] = ["static", "delta", "no_m", "full"],
) -> Dict:
    print(f"\n=== GATE 2-HARD (v5 scale={scale}): 64-Pair Conflict + M Audit + Real 4-Doc Wiki ===")
    brain = ContinuousBrainV5(dims=[64, 128, 128], block_size=16, device=device)

    res_2a = {}
    mech_m_audit = []
    for mode in modes:
        per_seed = []
        for sd in SEEDS:
            dna = load_dna_v5(mode, sd, device, scale=scale)
            rng = np.random.default_rng(92500 + sd)
            ep = make_high_load_continual_episode(batch_size=12, dim=64, n_domains=4, pairs_per_domain=16, reps=3, conflict_frac=0.65, rng=rng)
            rg_2a = torch.Generator(device="cpu").manual_seed(sd + 3100)
            st = brain.init_state(12, seed=sd + 3100)

            s0 = torch.from_numpy(ep["streams"][0]).to(device)
            for t, dl in enumerate(ep["learn_masks"][0]):
                st, _, _, _, _ = brain.step(dna, st, s0[:, t], learn=dl, mode=mode, delta_lr=delta_lr, rng=rg_2a)
            w_after_a, m_after_a = st.W_td[0].clone(), st.M_td[0].clone()

            for d_idx in range(1, 4):
                sd_t = torch.from_numpy(ep["streams"][d_idx]).to(device)
                for t, dl in enumerate(ep["learn_masks"][d_idx]):
                    st, _, _, _, _ = brain.step(dna, st, sd_t[:, t], learn=dl, mode=mode, delta_lr=delta_lr, rng=rg_2a)

            if mode == "full":
                drift = (st.W_td[0] - w_after_a).abs()
                hi_m = m_after_a > 0.45
                lo_m = (m_after_a <= 0.10) & (drift > 1e-6)
                hi_d = float(drift[hi_m].mean().item()) if hi_m.any() else 0.0
                lo_d = float(drift[lo_m].mean().item()) if lo_m.any() else 0.0
                mech_m_audit.append({
                    "seed": sd, "drift_high_m": hi_d, "drift_low_m": lo_d,
                    "protection_ratio_lo_over_hi": lo_d / (hi_d + 1e-8),
                })

            wiped = st.wipe_activations()
            all_vals = torch.from_numpy(ep["all_vals"]).to(device)
            c_all = torch.stack([torch.from_numpy(c).to(device) for c in ep["cues"]], dim=1)  # [12, 4, 16, 64]
            v_all = torch.stack([torch.from_numpy(v).to(device) for v in ep["vals"]], dim=1)
            _, xo_f, _, _, _ = brain.step(dna, wiped.expand_batch(64), c_all.reshape(12 * 64, 64), learn=False, mode=mode, rng=rg_2a)
            xo_all = xo_f.view(12, 4, 16, 64)
            dom_cos, dom_top1 = [], []
            for d_idx in range(4):
                dom_cos.append(float(cos_sim_vec(xo_all[:, d_idx], v_all[:, d_idx]).mean().item()))
                xn = xo_all[:, d_idx] / (xo_all[:, d_idx].norm(dim=-1, keepdim=True) + 1e-8)
                pidx = torch.einsum("bqd,bkd->bqk", xn, all_vals).argmax(dim=-1)
                t_g = (d_idx * 16 + torch.arange(16, device=device)).unsqueeze(0)
                dom_top1.append(float((pidx == t_g).float().mean().item()))

            per_seed.append({
                "seed": sd, "dom_a_cos": dom_cos[0], "dom_b_cos": dom_cos[1],
                "dom_c_cos": dom_cos[2], "dom_d_cos": dom_cos[3],
                "mean_all_cos": float(np.mean(dom_cos)),
                "retain_a_x_acquire_bcd": dom_cos[0] * float(np.mean(dom_cos[1:])),
                "dom_a_top1": dom_top1[0], "dom_d_top1": dom_top1[3],
                "mean_all_top1": float(np.mean(dom_top1)),
            })

        keys = [k for k in per_seed[0] if k != "seed"]
        res_2a[mode] = {"summary": {k: agg([r[k] for r in per_seed]) for k in keys}, "per_seed": per_seed}
        s = res_2a[mode]["summary"]
        print(
            f"  2a-Hard [{mode:6s}]: A={s['dom_a_cos']['mean']:+.3f}({s['dom_a_top1']['mean']*100:4.1f}%) "
            f"B={s['dom_b_cos']['mean']:+.3f} C={s['dom_c_cos']['mean']:+.3f} D={s['dom_d_cos']['mean']:+.3f} | "
            f"Mean={s['mean_all_cos']['mean']:+.3f} Top1={s['mean_all_top1']['mean']*100:4.1f}% | A*BCD={s['retain_a_x_acquire_bcd']['mean']:.3f}"
        )

    if mech_m_audit:
        pr = agg([r["protection_ratio_lo_over_hi"] for r in mech_m_audit])
        per_s = ", ".join(f"s{r['seed']}={r['protection_ratio_lo_over_hi']:.2f}x" for r in mech_m_audit)
        print(f"  [Mechanistic M Audit] mean={pr['mean']:.2f}x ± {pr['std']:.2f}x ({per_s})")

    # 2b-Hard: Real 4-Doc WikiText-2 Post-Wipe (ZERO silence tokens!)
    docs_np, _ = concept_corpus.get_eval_documents("test", n_docs=24, doc_len=24, seed=92804)
    docs_4 = torch.from_numpy(docs_np.reshape(6, 4, 24, 64)).to(device)
    res_2b = {}
    for mode in modes:
        per_seed = []
        for sd in SEEDS:
            dna = load_dna_v5(mode, sd, device, scale=scale)
            rg_2b = torch.Generator(device="cpu").manual_seed(sd + 3500)
            st = brain.init_state(6, seed=sd + 3500)
            for d_idx in range(4):
                for _ in range(2):
                    for t in range(24):
                        st, _, _, _, _ = brain.step(dna, st, docs_4[:, d_idx, t], learn=True, mode=mode, delta_lr=delta_lr, rng=rg_2b)
            sq = st.wipe_activations().expand_batch(4)
            df = docs_4.reshape(24, 24, 64)
            ps = []
            for t in range(23):
                sq, xo, _, _, _ = brain.step(dna, sq, df[:, t], learn=False, mode=mode, rng=rg_2b)
                ps.append(xo)
            P = torch.stack(ps, dim=1).view(6, 4, 23, 64)
            dc = [float(cos_sim_vec(P[:, d_idx], docs_4[:, d_idx, 1:]).mean().item()) for d_idx in range(4)]
            per_seed.append({"seed": sd, "doc1_cos": dc[0], "doc2_cos": dc[1], "doc3_cos": dc[2], "doc4_cos": dc[3], "mean_4doc_cos": float(np.mean(dc))})
        keys = [k for k in per_seed[0] if k != "seed"]
        res_2b[mode] = {"summary": {k: agg([r[k] for r in per_seed]) for k in keys}, "per_seed": per_seed}
        s = res_2b[mode]["summary"]
        print(f"  2b-Wiki4 [{mode:6s}]: Doc1={s['doc1_cos']['mean']:+.3f} Doc4={s['doc4_cos']['mean']:+.3f} | Mean={s['mean_4doc_cos']['mean']:+.3f}")

    return {"gate2a_high_load_4domain": res_2a, "gate2b_real_4doc_wiki": res_2b, "mechanistic_m_audit": mech_m_audit}


# ============================================================================
# GATE 3 (v5): Zero-Retrain Depth (L=2..8) & Width (D=128..1024)
# ============================================================================
@torch.no_grad()
def eval_gate3_v5(concept_corpus: WikiConceptCorpusV4, device: torch.device, scale: str = "base", full_axes: bool = True) -> Dict:
    print(f"\n=== GATE 3 (v5 scale={scale}): Zero-Retrain Depth (L=2..8) & Width (D=128..1024) ===")
    docs_np, _ = concept_corpus.get_eval_documents("test", n_docs=12, doc_len=40, seed=93404)
    docs_t = torch.from_numpy(docs_np).to(device)

    depth_geoms = [
        ("L2_D128", [32, 128], [64, 128]),
        ("L3_D128", [32, 128, 128], [64, 128, 128]),
        ("L4_D128", [32, 128, 128, 128], [64, 128, 128, 128]),
        ("L6_D128", [32] + [128] * 5, [64] + [128] * 5),
        ("L8_D128", [32] + [128] * 7, [64] + [128] * 7),
    ]
    if not full_axes:
        depth_geoms = [depth_geoms[0], depth_geoms[1], depth_geoms[3], depth_geoms[4]]

    depth_res = {}
    for name, dims_h, dims_c in depth_geoms:
        bh = ContinuousBrainV5(dims=dims_h, block_size=16, device=device)
        bc = ContinuousBrainV5(dims=dims_c, block_size=16, device=device)
        per_seed = []
        for sd in SEEDS:
            dna = load_dna_v5("full", sd, device, scale=scale)
            rng = np.random.default_rng(93400 + sd)

            def eval_gap(gap_len: int) -> Tuple[float, float, float, float]:
                ep_h = make_non_markov_hierarchy_v3(batch_size=12, dim=32, n_rules=2, n_probes=3, n_distractors=8, gap_len=gap_len, reps=4, rng=rng)
                sh = torch.from_numpy(ep_h["stream"]).to(device)
                all_t = torch.from_numpy(ep_h["all_targets"]).to(device)
                qs = ep_h["queries"]
                n_q = len(qs)
                seq_all = torch.stack([torch.from_numpy(q["seq"]).to(device) for q in qs], dim=1)
                tq_all = torch.stack([torch.from_numpy(q["target"]).to(device) for q in qs], dim=1)
                t_idx = torch.tensor([q["target_flat_idx"] for q in qs], device=device).view(1, n_q)

                def run(notd: bool) -> Tuple[float, float]:
                    rg_h = torch.Generator(device="cpu").manual_seed(sd + 4100 + gap_len)
                    st = bh.init_state(12, seed=sd + 4100 + gap_len)
                    for t, dl in enumerate(ep_h["learn_mask"]):
                        st, _, _, _, _ = bh.step(dna, st, sh[:, t], learn=dl, disable_td=notd, rng=rg_h)
                    stq = st.wipe_activations().expand_batch(n_q)
                    sf = seq_all.reshape(12 * n_q, seq_all.shape[2], 32)
                    xo = torch.zeros((12 * n_q, 32), device=device)
                    for t in range(seq_all.shape[2]):
                        stq, xo, _, _, _ = bh.step(dna, stq, sf[:, t], learn=False, disable_td=notd, rng=rg_h)
                    xo_v = xo.view(12, n_q, 32)
                    c_m = float(cos_sim_vec(xo_v, tq_all).mean().item())
                    xn = xo_v / (xo_v.norm(dim=-1, keepdim=True) + 1e-8)
                    pidx = torch.einsum("bqd,bkd->bqk", xn, all_t).argmax(dim=-1)
                    return c_m, float((pidx == t_idx).float().mean().item())

                cf, t1f = run(False)
                cn, t1n = run(True)
                return cf, t1f, cn, t1n

            c6, t6, c6n, t6n = eval_gap(6)
            c10, t10, c10n, t10n = eval_gap(10)

            rg_c = torch.Generator(device="cpu").manual_seed(sd + 4200)
            st_c = bc.init_state(12, seed=sd + 4200)
            preds = []
            for t in range(docs_t.shape[1] - 1):
                st_c, xo, _, _, _ = bc.step(dna, st_c, docs_t[:, t], learn=True, track_stats=True, rng=rg_c)
                preds.append(xo)
            w_cos = float(cos_sim_vec(torch.stack(preds, dim=1), docs_t[:, 1:]).mean().item())
            skip = 1.0 - float(st_c.active_blocks_sum) / float(max(1, st_c.total_blocks_sum))

            per_seed.append({
                "seed": sd, "hier_gap6_cos": c6, "hier_gap6_top1": t6,
                "hier_gap6_notd_top1": t6n, "td_gain_gap6_top1": t6 - t6n,
                "hier_gap10_cos": c10, "hier_gap10_top1": t10,
                "hier_gap10_notd_top1": t10n, "td_gain_gap10_top1": t10 - t10n,
                "wiki_concept_cos": w_cos, "block_skip_rate": skip,
            })

        keys = [k for k in per_seed[0] if k != "seed"]
        depth_res[name] = {"dims": dims_c, "summary": {k: agg([r[k] for r in per_seed]) for k in keys}, "per_seed": per_seed}
        s = depth_res[name]["summary"]
        print(
            f"  Depth {name:7s} | Gap6 Top1={s['hier_gap6_top1']['mean']*100:5.1f}% (NoTD={s['hier_gap6_notd_top1']['mean']*100:5.1f}%, "
            f"TD={s['td_gain_gap6_top1']['mean']*100:+5.1f}pp) | Gap10 Top1={s['hier_gap10_top1']['mean']*100:5.1f}% | Skip={s['block_skip_rate']['mean']*100:4.1f}%"
        )

    width_res = {}
    if full_axes:
        for name, dims in [("L3_D128", [64, 128, 128]), ("L3_D256", [64, 256, 256]), ("L3_D512", [64, 512, 512]), ("L3_D1024", [64, 1024, 1024])]:
            bw = ContinuousBrainV5(dims=dims, block_size=16, device=device)
            per_seed = []
            for sd in SEEDS:
                dna = load_dna_v5("full", sd, device, scale=scale)
                bsz = 4 if dims[1] >= 1024 else 8
                rg_w = torch.Generator(device="cpu").manual_seed(sd + 4600)
                st_c = bw.init_state(bsz, seed=sd + 4600)
                preds = []
                for t in range(docs_t.shape[1] - 1):
                    st_c, xo, _, _, _ = bw.step(dna, st_c, docs_t[:bsz, t], learn=True, track_stats=True, rng=rg_w)
                    preds.append(xo)
                w_cos = float(cos_sim_vec(torch.stack(preds, dim=1), docs_t[:bsz, 1:]).mean().item())
                skip = 1.0 - float(st_c.active_blocks_sum) / float(max(1, st_c.total_blocks_sum))

                rng = np.random.default_rng(93800 + sd)
                ep = make_high_load_continual_episode(batch_size=bsz, dim=64, n_domains=4, pairs_per_domain=16, reps=3, conflict_frac=0.65, rng=rng)
                st_hl = bw.init_state(bsz, seed=sd + 4700)
                for s_np, lm in zip(ep["streams"], ep["learn_masks"]):
                    st_t = torch.from_numpy(s_np).to(device)
                    for t, dl in enumerate(lm):
                        st_hl, _, _, _, _ = bw.step(dna, st_hl, st_t[:, t], learn=dl, rng=rg_w)
                wiped = st_hl.wipe_activations()
                all_v = torch.from_numpy(ep["all_vals"]).to(device)
                c_all = torch.stack([torch.from_numpy(c).to(device) for c in ep["cues"]], dim=1)
                v_all = torch.stack([torch.from_numpy(v).to(device) for v in ep["vals"]], dim=1)
                _, xo_f, _, _, _ = bw.step(dna, wiped.expand_batch(64), c_all.reshape(bsz * 64, 64), learn=False, rng=rg_w)
                xo_all = xo_f.view(bsz, 4, 16, 64)
                d_cos, d_t1 = [], []
                for d_idx in range(4):
                    d_cos.append(float(cos_sim_vec(xo_all[:, d_idx], v_all[:, d_idx]).mean().item()))
                    xn = xo_all[:, d_idx] / (xo_all[:, d_idx].norm(dim=-1, keepdim=True) + 1e-8)
                    pidx = torch.einsum("bqd,bkd->bqk", xn, all_v).argmax(dim=-1)
                    t_g = (d_idx * 16 + torch.arange(16, device=device)).unsqueeze(0)
                    d_t1.append(float((pidx == t_g).float().mean().item()))
                per_seed.append({
                    "seed": sd, "wiki_concept_cos": w_cos, "hl_dom_a_cos": d_cos[0],
                    "hl_mean_cos": float(np.mean(d_cos)), "hl_mean_top1": float(np.mean(d_t1)), "block_skip_rate": skip,
                })
            keys = [k for k in per_seed[0] if k != "seed"]
            width_res[name] = {"dims": dims, "summary": {k: agg([r[k] for r in per_seed]) for k in keys}, "per_seed": per_seed}
            s = width_res[name]["summary"]
            print(
                f"  Width {name:8s} | Wiki64={s['wiki_concept_cos']['mean']:+.3f} | "
                f"HL64 A={s['hl_dom_a_cos']['mean']:+.3f} Mean={s['hl_mean_cos']['mean']:+.3f} "
                f"Top1={s['hl_mean_top1']['mean']*100:5.1f}% | Skip={s['block_skip_rate']['mean']*100:4.1f}%"
            )
    return {"depth_scaling": depth_res, "width_scaling": width_res}


# ============================================================================
# GATE 4-SELFTIMED (v5): Emergent Adaptive Thinking Time (ZERO External K / sigma_k!)
# ============================================================================
@torch.no_grad()
def eval_gate4a_self_timed_v5(
    n_modes: int,
    label: str,
    device: torch.device,
    scale: str = "base",
    max_ticks_list: Tuple[int, ...] = (8, 12, 16),
    n_draws: int = 10,
) -> Dict:
    brain = ContinuousBrainV5(dims=[32, 128, 128], block_size=16, device=device)
    res_by_cap = {f"cap={cap}": [] for cap in max_ticks_list}

    for sd in SEEDS:
        dna = load_dna_v5("full", sd, device, scale=scale)
        rng = np.random.default_rng(94500 + sd + n_modes * 100)
        ep = make_mixed_det_amb_episode(batch_size=8, dim=32, n_det=4, n_amb=4, n_modes=n_modes, reps=4, rng=rng)
        stream = torch.from_numpy(ep["stream"]).to(device)
        det_c = torch.from_numpy(ep["det_cues"]).to(device)
        det_t = torch.from_numpy(ep["det_targs"]).to(device)
        amb_c = torch.from_numpy(ep["amb_cues"]).to(device)
        amb_m = torch.from_numpy(ep["amb_modes"]).to(device)
        all_tf = torch.from_numpy(ep["all_targets_flat"]).to(device)
        B, n_det, D0 = det_c.shape
        n_amb = amb_c.shape[1]

        rg = torch.Generator(device="cpu").manual_seed(sd + 7500)
        st = brain.init_state(B, seed=sd + 5500)
        for t, dl in enumerate(ep["learn_mask"]):
            st, _, _, _, _ = brain.step(dna, st, stream[:, t], learn=dl, rng=rg)
        wiped = st.wipe_activations()

        cues_cat = torch.cat([det_c, amb_c.repeat_interleave(n_draws, dim=1)], dim=1)  # [B, n_det + n_amb*n_draws, D0]
        M_tot = n_det + n_amb * n_draws

        for cap in max_ticks_list:
            rg_cap = torch.Generator(device="cpu").manual_seed(sd + 8500 + cap)
            st_c, _, _, _, _ = brain.step(dna, wiped.expand_batch(M_tot), cues_cat.reshape(B * M_tot, D0), learn=False)
            _, e_hat, e_ticks, g_tr, hat_tr, _ = brain.think_and_emit(dna, st_c, max_ticks=cap, emit_th=0.15, rng=rg_cap)
            e_hat = e_hat.view(B, M_tot, D0)
            e_ticks = e_ticks.view(B, M_tot)
            g_all = torch.stack(g_tr, dim=-1).view(B, M_tot, cap)
            hat1 = hat_tr[0].view(B, M_tot, D0)  # Tick-1 deterministic MSE baseline!

            t_det = float(e_ticks[:, :n_det].mean().item())
            t_amb = float(e_ticks[:, n_det:].mean().item())
            det_cos = float(cos_sim_vec(e_hat[:, :n_det], det_t).mean().item())

            tk_idx = torch.arange(1, cap + 1, device=device).view(1, 1, cap)
            pre_mask = tk_idx < e_ticks[:, n_det:].unsqueeze(-1)
            pre_sil_max = float(g_all[:, n_det:][pre_mask].max().item()) if pre_mask.any() else 0.0
            pre_sil_mean = float(g_all[:, n_det:][pre_mask].mean().item()) if pre_mask.any() else 0.0

            def eval_amb_preds(h_pred):
                ah = h_pred[:, n_det:].view(B, n_amb, n_draws, D0)
                ah_n = ah / (ah.norm(dim=-1, keepdim=True) + 1e-8)
                mid = amb_m.mean(dim=2)
                mid = mid / (mid.norm(dim=-1, keepdim=True) + 1e-8)
                sims_v = torch.einsum("bijd,bimd->bijm", ah_n, amb_m)
                best_c, best_m = sims_v.max(dim=-1)
                mid_c = (ah_n * mid.unsqueeze(2)).sum(dim=-1)
                pidx = torch.einsum("bijd,bkd->bijk", ah_n, all_tf).argmax(dim=-1)
                valid_lo = (n_det + torch.arange(n_amb, device=device) * n_modes).view(1, n_amb, 1)
                is_v = (pidx >= valid_lo) & (pidx < valid_lo + n_modes)
                sh = float((is_v & (best_c > mid_c + 0.05)).float().mean().item())
                nc = float(best_c.mean().item())
                mar = float((best_c - mid_c).mean().item())
                ch = best_m.cpu().numpy()
                ent_l, cov_l = [], []
                for bi in range(B):
                    for ai in range(n_amb):
                        cnt = np.bincount(ch[bi, ai], minlength=n_modes).astype(np.float64)
                        pr = cnt / cnt.sum()
                        pnz = pr[pr > 0]
                        ent_l.append(-float((pnz * np.log(pnz)).sum()) / math.log(float(n_modes)))
                        cov_l.append(float((cnt > 0).mean()))
                return nc, mar, sh, float(np.mean(ent_l)), float(np.mean(cov_l))

            nc1, mar1, sh1, _, _ = eval_amb_preds(hat1)
            nc, mar, sh, ent, cov = eval_amb_preds(e_hat)
            res_by_cap[f"cap={cap}"].append({
                "seed": sd, "ticks_det": t_det, "ticks_amb": t_amb, "delta_ticks": t_amb - t_det,
                "det_cos": det_cos, "tick1_sharp_hit": sh1, "tick1_near_cos": nc1,
                "nearest_mode_cos": nc, "sharpness_margin": mar, "sharp_mode_hit": sh,
                "mode_entropy_norm": ent, "mode_coverage": cov,
                "pre_emit_sil_max": pre_sil_max, "pre_emit_sil_mean": pre_sil_mean,
            })

    print(f"\n  --- Gate 4a Self-Timed ({label}, scale={scale}, ZERO external K/sigma_k!) ---")
    out = {}
    for cap in max_ticks_list:
        rows = res_by_cap[f"cap={cap}"]
        keys = [k for k in rows[0] if k != "seed"]
        s = {k: agg([r[k] for r in rows]) for k in keys}
        out[f"cap={cap}"] = {"summary": s, "per_seed": rows}
        print(
            f"    cap={cap:2d}: ticks(det={s['ticks_det']['mean']:.2f}, amb={s['ticks_amb']['mean']:.2f}, +{s['delta_ticks']['mean']:.2f}) | "
            f"det_cos={s['det_cos']['mean']:+.3f} | tick1_sh={s['tick1_sharp_hit']['mean']*100:4.1f}% -> "
            f"selfTimed_sh={s['sharp_mode_hit']['mean']*100:5.1f}% (cos={s['nearest_mode_cos']['mean']:+.3f}) | "
            f"ent={s['mode_entropy_norm']['mean']:.3f} cov={s['mode_coverage']['mean']*100:5.1f}% | pre_sil={s['pre_emit_sil_max']['mean']:.4f}"
        )
    return out


@torch.no_grad()
def eval_gate4b_stories_self_timed_v5(device: torch.device, scale: str = "base") -> Dict:
    periph, tok, _ = load_frozen_peripheral_v4(device)
    brain = ContinuousBrainV5(dims=[64, 256, 256], block_size=16, device=device)

    cue_texts = [b[0] for b in AMBIGUOUS_ENGLISH_BRANCHES_V3]
    m0_texts = [b[1] for b in AMBIGUOUS_ENGLISH_BRANCHES_V3]
    m1_texts = [b[2] for b in AMBIGUOUS_ENGLISH_BRANCHES_V3]
    cue_z = periph.encode_texts(cue_texts, tok, device)
    m0_z = periph.encode_texts(m0_texts, tok, device)
    m1_z = periph.encode_texts(m1_texts, tok, device)
    all_tz = torch.stack([m0_z, m1_z], dim=1).reshape(8, 64)

    n_draws = 6
    rows = []
    qual = []
    for sd in SEEDS:
        dna = load_dna_v5("full", sd, device, scale=scale)
        rg = torch.Generator(device="cpu").manual_seed(sd + 9955)
        rng = np.random.default_rng(sd + 9955)
        st = brain.init_state(1, seed=sd + 6155)
        zero_sep = torch.zeros(1, 64, device=device)

        pairs = [(i, m) for _ in range(6) for i in range(4) for m in (0, 1)]
        rng.shuffle(pairs)
        for i, m in pairs:
            st, _, _, _, _ = brain.step(dna, st, cue_z[i : i + 1], learn=False, rng=rg)
            targ = m0_z[i : i + 1] if m == 0 else m1_z[i : i + 1]
            st, _, _, _, _ = brain.step(dna, st, targ, learn=True, rng=rg)
            for _ in range(3):
                st, _, _, _, _ = brain.step(dna, st, zero_sep, learn=False, rng=rg)
        wiped = st.wipe_activations()

        nc_l, f1_l, b1_l, nn_l, ent_l, cov_l, tk_l = [], [], [], [], [], [], []
        sil_max = 0.0
        for i in range(4):
            st_c, _, _, _, _ = brain.step(dna, wiped.expand_batch(n_draws), cue_z[i : i + 1].expand(n_draws, 64), learn=False)
            _, e_hat, e_ticks, g_tr, hat_tr, _ = brain.think_and_emit(dna, st_c, max_ticks=12, emit_th=0.15, rng=rg)
            g_all = torch.stack(g_tr, dim=-1)  # [n_draws, 12]
            tk_idx = torch.arange(1, 13, device=device).unsqueeze(0)
            pm = tk_idx < e_ticks.unsqueeze(-1)
            if pm.any():
                sil_max = max(sil_max, float(g_all[pm].max().item()))
            tk_l.append(float(e_ticks.mean().item()))

            xn = e_hat / (e_hat.norm(dim=-1, keepdim=True) + 1e-8)
            gen_txts = periph.decode_to_texts(xn, tok)
            hat1_n = hat_tr[0][0:1] / (hat_tr[0][0:1].norm(dim=-1, keepdim=True) + 1e-8)
            gen_t1 = periph.decode_to_texts(hat1_n, tok)[0]

            picks = []
            s_rows = []
            for d in range(n_draws):
                c0 = float((xn[d] * m0_z[i]).sum().item())
                c1 = float((xn[d] * m1_z[i]).sum().item())
                nc_l.append(max(c0, c1))
                pk = 0 if c0 >= c1 else 1
                picks.append(pk)
                f1_0, b1_0 = text_f1_bleu1(gen_txts[d], m0_texts[i])
                f1_1, b1_1 = text_f1_bleu1(gen_txts[d], m1_texts[i])
                f1_l.append(max(f1_0, f1_1))
                b1_l.append(max(b1_0, b1_1))
                nn_idx = int((xn[d : d + 1] @ all_tz.T).argmax().item())
                nn_l.append(1.0 if (nn_idx == 2 * i or nn_idx == 2 * i + 1) else 0.0)
                if sd == 101:
                    s_rows.append({
                        "draw": d, "ticks": int(e_ticks[d].item()), "picked_mode": pk,
                        "cos_m0": round(c0, 3), "cos_m1": round(c1, 3),
                        "open_ended_gen": gen_txts[d], "best_f1": round(max(f1_0, f1_1), 3),
                    })
            cnt = np.bincount(picks, minlength=2).astype(np.float64)
            pr = cnt / cnt.sum()
            pnz = pr[pr > 0]
            ent_l.append(-float((pnz * np.log(pnz)).sum()) / math.log(2.0))
            cov_l.append(float((cnt > 0).mean()))
            if sd == 101:
                qual.append({
                    "story_idx": i, "cue": cue_texts[i], "mode_0": m0_texts[i], "mode_1": m1_texts[i],
                    "tick1_gen": gen_t1, "n_mode0": int(sum(p == 0 for p in picks)), "n_mode1": int(sum(p == 1 for p in picks)),
                    "mean_ticks": round(float(e_ticks.mean().item()), 2), "samples": s_rows,
                })

        rows.append({
            "seed": sd, "mean_ticks": float(np.mean(tk_l)), "nearest_mode_cos": float(np.mean(nc_l)),
            "open_gen_token_f1": float(np.mean(f1_l)), "open_gen_bleu1": float(np.mean(b1_l)),
            "nn_valid_hit": float(np.mean(nn_l)), "mode_entropy_norm": float(np.mean(ent_l)),
            "mode_coverage": float(np.mean(cov_l)), "pre_emit_sil_max": sil_max,
        })

    keys = [k for k in rows[0] if k != "seed"]
    s = {k: agg([r[k] for r in rows]) for k in keys}
    print(
        f"\n  --- Gate 4b Self-Timed English Stories (scale={scale}, NO Retrieval Bank!) ---\n"
        f"    ticks={s['mean_ticks']['mean']:.2f} | cos={s['nearest_mode_cos']['mean']:+.3f} | "
        f"OpenGen F1={s['open_gen_token_f1']['mean']*100:5.1f}% BLEU1={s['open_gen_bleu1']['mean']*100:5.1f}% | "
        f"NN_hit={s['nn_valid_hit']['mean']*100:5.1f}% | ent={s['mode_entropy_norm']['mean']:.3f} cov={s['mode_coverage']['mean']*100:5.1f}% | "
        f"pre_sil={s['pre_emit_sil_max']['mean']:.4f}"
    )
    return {"summary": s, "per_seed": rows, "qualitative_stories": qual}


@torch.no_grad()
def eval_gate4c_wiki_open_gen_v5(concept_corpus: WikiConceptCorpusV4, device: torch.device, scale: str = "base") -> Dict:
    periph, tok, _ = load_frozen_peripheral_v4(device)
    wiki_arts = [a for a in concept_corpus.splits["test"] if len(a["concepts"]) >= 24 and a["title"].isascii()][:6]
    seq_len = 18

    print(f"\n  --- Gate 4c Self-Timed Held-Out wiki_test Open-Ended Gen (scale={scale}, D=128 vs D=512) ---")
    width_out = {}
    qual = {"D128": [], "D512": []}
    for width in (128, 512):
        brain = ContinuousBrainV5(dims=[64, width, width], block_size=16, device=device)
        per_seed = []
        for sd in SEEDS:
            dna = load_dna_v5("full", sd, device, scale=scale)
            rg = torch.Generator(device="cpu").manual_seed(sd + 10500 + width)
            cos_l, f1_l, b1_l, nn_l, tk_l = [], [], [], [], []
            for doc_i, art in enumerate(wiki_arts):
                seq = torch.from_numpy(art["concepts"][:seq_len]).unsqueeze(0).to(device)
                texts = art["texts"][:seq_len]
                st = brain.init_state(1, seed=7800 + doc_i * 17 + sd)
                z_sep = torch.zeros(1, 64, device=device)
                for _ in range(5):
                    for t in range(seq_len):
                        st, _, _, _, _ = brain.step(dna, st, seq[:, t], learn=True, rng=rg)
                    for _ in range(3):
                        st, _, _, _, _ = brain.step(dna, st, z_sep, learn=False, rng=rg)
                wiped = st.wipe_activations()
                positions = list(range(1, seq_len - 1, 2))
                cues_b = seq[0, positions]  # [n_pos, 64]
                st_c, _, _, _, _ = brain.step(dna, wiped.expand_batch(len(positions)), cues_b, learn=False)
                _, e_hat, e_ticks, _, _, _ = brain.think_and_emit(dna, st_c, max_ticks=8, emit_th=0.15, rng=rg)
                xn = e_hat / (e_hat.norm(dim=-1, keepdim=True) + 1e-8)
                gen_txts = periph.decode_to_texts(xn, tok)
                doc_bank = seq[0]
                doc_items = []
                for idx_p, pos in enumerate(positions):
                    cos_gt = float((xn[idx_p] * seq[0, pos + 1]).sum().item())
                    f1, b1 = text_f1_bleu1(gen_txts[idx_p], texts[pos + 1])
                    nn_idx = int((xn[idx_p : idx_p + 1] @ doc_bank.T).argmax().item())
                    cos_l.append(cos_gt)
                    f1_l.append(f1)
                    b1_l.append(b1)
                    nn_l.append(1.0 if nn_idx == pos + 1 else 0.0)
                    tk_l.append(float(e_ticks[idx_p].item()))
                    if sd == 101 and doc_i < 2 and pos in (1, 5, 9):
                        doc_items.append({
                            "pos": pos, "ticks": int(e_ticks[idx_p].item()),
                            "cue_clause": texts[pos], "gt_next_clause": texts[pos + 1],
                            "pred_cos": round(cos_gt, 4), "open_ended_gen": gen_txts[idx_p],
                            "token_f1": round(f1, 3), "bleu1": round(b1, 3), "exact_nn_hit": bool(nn_idx == pos + 1),
                        })
                if sd == 101 and doc_i < 2:
                    qual[f"D{width}"].append({"title": art["title"], "recalls": doc_items})
            per_seed.append({
                "seed": sd, "mean_ticks": float(np.mean(tk_l)), "pred_cos": float(np.mean(cos_l)),
                "open_gen_token_f1": float(np.mean(f1_l)), "open_gen_bleu1": float(np.mean(b1_l)), "exact_nn_hit": float(np.mean(nn_l)),
            })
        keys = [k for k in per_seed[0] if k != "seed"]
        s = {k: agg([r[k] for r in per_seed]) for k in keys}
        width_out[f"L3_D{width}"] = {"summary": s, "per_seed": per_seed}
        print(
            f"    L3_D{width:3d}: ticks={s['mean_ticks']['mean']:.2f} | cos={s['pred_cos']['mean']:+.3f} | "
            f"OpenGen F1={s['open_gen_token_f1']['mean']*100:5.1f}% | BLEU1={s['open_gen_bleu1']['mean']*100:5.1f}% | ExactNN={s['exact_nn_hit']['mean']*100:5.1f}%"
        )
    return {"scaling_metrics": width_out, "qualitative_d128_vs_d512": qual}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cuda", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    concept_corpus = WikiConceptCorpusV4()
    wiki_corpus = WikiCorpus()
    dt_path = RES_DIR / "v5_delta_tuning.json"
    delta_lr = float(json.loads(dt_path.read_text())["best_delta_lr"]) if dt_path.exists() else 0.02

    print(f"=== Iteration 5 (v5) 4-Axis Blind Audit (strict torch.no_grad(), device={device}, delta_lr={delta_lr}) ===")
    g1 = eval_gate1_v5(concept_corpus, wiki_corpus, delta_lr, device, scale="base")
    g2 = eval_gate2_hard_v5(concept_corpus, delta_lr, device, scale="base")
    g3 = eval_gate3_v5(concept_corpus, device, scale="base", full_axes=True)
    g4 = {
        "gate4a_2way_self_timed": eval_gate4a_self_timed_v5(2, "2way_mixed", device, scale="base"),
        "gate4a_4way_self_timed_0shot": eval_gate4a_self_timed_v5(4, "4way_0shot_mixed", device, scale="base"),
        "gate4b_stories_self_timed": eval_gate4b_stories_self_timed_v5(device, scale="base"),
        "gate4c_wiki_open_gen_d128_vs_d512": eval_gate4c_wiki_open_gen_v5(concept_corpus, device, scale="base"),
    }

    # Axis 4: DNA-Capacity Scaling (~1.06 KB small vs ~2.08 KB base vs ~4.12 KB large)
    print("\n================ AXIS 4: DNA-CAPACITY SCALING (~1 KB vs ~2 KB vs ~4 KB) ================")
    cap_sweep = {}
    for sc in ("small", "large"):
        dna_sc = DigitalDNAv5(seed=101, scale=sc)
        c_g1 = eval_gate1_v5(concept_corpus, wiki_corpus, delta_lr, device, scale=sc, modes=["full"])
        c_g2 = eval_gate2_hard_v5(concept_corpus, delta_lr, device, scale=sc, modes=["full"])
        c_g3 = eval_gate3_v5(concept_corpus, device, scale=sc, full_axes=False)
        c_g4a = eval_gate4a_self_timed_v5(2, f"2way_{sc}", device, scale=sc, max_ticks_list=(12,))
        c_g4b = eval_gate4b_stories_self_timed_v5(device, scale=sc)
        cap_sweep[sc] = {
            "dna_floats": dna_sc.num_floats(),
            "dna_bytes": dna_sc.num_bytes(),
            "gate1": c_g1,
            "gate2": c_g2,
            "gate3": c_g3,
            "gate4a_2way": c_g4a,
            "gate4b_stories": c_g4b,
        }

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    dna_b = DigitalDNAv5(seed=101, scale="base")
    speed_p = RES_DIR / "v5_speed_benchmark.json"
    speed_bench = json.loads(speed_p.read_text()) if speed_p.exists() else {}

    summary = {
        "version": "v5",
        "dna_base_floats": dna_b.num_floats(),
        "dna_base_bytes": dna_b.num_bytes(),
        "seeds": SEEDS,
        "tuned_delta_lr": delta_lr,
        "speed_benchmark": speed_bench,
        "peak_eval_vram_mb": peak_mb,
        "elapsed_sec": time.time() - t0,
        "gate1_v5_online_language": g1,
        "gate2_hard_v5_continual": g2,
        "gate3_v5_depth_and_width": g3,
        "gate4_v5_self_timed_settling": g4,
        "axis4_dna_capacity_sweep": cap_sweep,
    }
    out_path = RES_DIR / "summary_v5.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[PASS] v5 Blind audit saved to {out_path} in {time.time()-t0:.1f}s (Peak VRAM: {peak_mb:.1f} MB)")


if __name__ == "__main__":
    main()
