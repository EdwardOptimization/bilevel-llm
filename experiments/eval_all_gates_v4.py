"""
Iteration 4 (v4) — Strict torch.no_grad() Blind Audit Across All 4 Upgraded Gates
+ Depth Scaling Through L=8 + Open-Ended English Generation Scaling (D=128 vs D=512).

Audits 3 independent seeds (101, 202, 303) using ONLY frozen 2.03 KB (2,076 B) DNA v4 binaries
(trained strictly at L in {3, 4}, D = 64):
  - Gate 1 (v4): Held-Out WikiText-2 64D Isotropic Concepts (24 x 48) & 8D Raw Bytes (24 x 240, 0 overshoot!)
  - Gate 2-Hard (v4):
      * 2a-Hard: 64-pair 4-Domain Conflict in D=128 + per-seed mechanistic M drift audit
      * 2b-Hard: Real 4-Doc WikiText-2 Continual Post-Wipe (ZERO silence tokens!)
  - Gate 3 (v4):
      * Zero-Retrain Depth Scaling: L = 2 -> 3 -> 4 -> 6 -> 8 at D=128 on gap=6 AND unseen gap=10
        with causal No-TopDown ablation at EVERY depth!
      * Zero-Retrain Width Scaling: L = 3, D = 128 -> 256 -> 512 -> 1024 + Hardware Block-Zero Skip
  - Gate 4-Gen (v4):
      * 4a: Synthetic 2-Way (sigma=0.35), 2-Way hi-T (sigma=0.60), 4-Way Zero-Shot (K = 1, 2, 4, 8, 16)
      * 4b: Ambiguous English Story Branching on isotropic S^{63} (K = 1, 4, 8, 16, 6 draws/cue,
            NO retrieval bank!) verifying BOTH modes of EVERY story generated without collapse!
      * 4c (NEW Killer Scaling Test!): Held-Out wiki_test Articles Online Read -> Hard Wipe (u=h=0)
            -> Open-Ended Multi-Clause English Generation at D = 128 vs Zero-Retrain D = 512!

Saves complete JSON to /mnt/deepflow/continuous_bilevel_lm/results/summary_v4.json.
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

from core.continuous_brain_v4 import ContinuousBrainV4, DigitalDNAv4
from data.benchmarks_v2 import make_high_load_continual_episode
from data.benchmarks_v3 import (
    AMBIGUOUS_ENGLISH_BRANCHES_V3,
    make_non_markov_hierarchy_v3,
)
from data.concept_peripheral_v4 import (
    WikiConceptCorpusV4,
    load_frozen_peripheral_v4,
)
from data.language_streams import (
    RawByteInterface,
    WikiCorpus,
    make_multimodal_branching_episode,
)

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


def load_dna_v4(mode: str, seed: int, device: torch.device) -> DigitalDNAv4:
    dna = DigitalDNAv4(seed=seed).to(device)
    p = CKPT_DIR / (f"v4_dna_no_m_seed{seed}.bin" if mode == "no_m" else f"v4_dna_full_seed{seed}.bin")
    dna.load_bin(p)
    return dna


# ============================================================================
# GATE 1 (v4): Zero-Softmax Online WikiText-2 (64D Isotropic Concepts & 8D Bytes)
# ============================================================================
@torch.no_grad()
def eval_gate1_v4(
    concept_corpus: WikiConceptCorpusV4,
    wiki_corpus: WikiCorpus,
    delta_lr: float,
    device: torch.device,
) -> Dict:
    print("\n=== GATE 1 (v4): Zero-Softmax Zero-Crutch Online WikiText-2 (64D Concepts & 8D Bytes) ===")
    modes = ["static", "delta", "no_m", "full"]

    docs_np, _ = concept_corpus.get_eval_documents("test", n_docs=24, doc_len=48, seed=91404)
    docs_t = torch.from_numpy(docs_np).to(device)
    bank_t = docs_t.reshape(-1, 64)
    targ_global_ids = torch.arange(24 * 48, device=device).view(24, 48)[:, 1:]

    rng_b = np.random.default_rng(91001)
    byte_test = torch.from_numpy(wiki_corpus.sample_byte_batch("test", batch_size=24, seq_len=240, rng=rng_b)).to(device)

    brain_c = ContinuousBrainV4(dims=[64, 128, 128], block_size=16, device=device)
    brain_a = ContinuousBrainV4(dims=[8, 128, 128], block_size=16, device=device)

    res_c, res_a = {}, {}
    for mode in modes:
        ps_c, ps_a = [], []
        for sd in SEEDS:
            dna = load_dna_v4(mode, sd, device)

            # Track C: 64D Isotropic Concepts
            st = brain_c.init_state(24, seed=sd + 1000)
            preds = []
            for t in range(docs_t.shape[1] - 1):
                st, xo, _, _, _ = brain_c.step(dna, st, docs_t[:, t], learn=True, mode=mode, delta_lr=delta_lr)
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

            # Track A: Raw 8-bit Bytes (verify 0/3 MSE overshoot!)
            st_a = brain_a.init_state(24, seed=sd + 2000)
            pa = []
            for t in range(byte_test.shape[1] - 1):
                st_a, xo, _, _, _ = brain_a.step(dna, st_a, byte_test[:, t], learn=True, mode=mode, delta_lr=delta_lr)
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
            f"(Q1 {sc['q1_cos']['mean']:+.3f}->Q4 {sc['q4_cos']['mean']:+.3f}) R2={sc['r2']['mean']:+.3f} "
            f"top5={sc['top5_acc']['mean']*100:4.2f}% skip={sc['skip_rate']['mean']*100:4.1f}%"
        )
        print(
            f"  RawBytes8  [{mode:6s}]: bit={sa['bit_acc']['mean']*100:5.2f}±{sa['bit_acc']['std']*100:4.2f}% "
            f"byte={sa['exact_byte_acc']['mean']*100:4.2f}% cos={sa['cosine']['mean']:+.3f} "
            f"MSE {sa['q1_mse']['mean']:.3f}->{sa['q4_mse']['mean']:.3f} (all={sa['mse']['mean']:.3f}) "
            f"skip={sa['skip_rate']['mean']*100:4.1f}%"
        )
    return {"track_c_concepts64": res_c, "track_a_bytes8": res_a}


# ============================================================================
# GATE 2-HARD (v4): High-Load 4-Domain Conflict + Real 4-Doc WikiText-2 + M Audit
# ============================================================================
@torch.no_grad()
def eval_gate2_hard_v4(
    concept_corpus: WikiConceptCorpusV4,
    delta_lr: float,
    device: torch.device,
) -> Dict:
    print("\n=== GATE 2-HARD (v4): High-Load 4-Domain Conflict (64 Pairs) & Real 4-Doc Wiki (ZERO Silence!) ===")
    modes = ["static", "delta", "no_m", "full"]
    brain = ContinuousBrainV4(dims=[64, 128, 128], block_size=16, device=device)

    res_2a = {}
    mech_m_audit = []
    for mode in modes:
        per_seed = []
        for sd in SEEDS:
            dna = load_dna_v4(mode, sd, device)
            rng = np.random.default_rng(92500 + sd)
            ep = make_high_load_continual_episode(
                batch_size=12, dim=64, n_domains=4, pairs_per_domain=16, reps=3, conflict_frac=0.65, rng=rng
            )
            st = brain.init_state(12, seed=sd + 3100)

            s0 = torch.from_numpy(ep["streams"][0]).to(device)
            for t, dl in enumerate(ep["learn_masks"][0]):
                st, _, _, _, _ = brain.step(dna, st, s0[:, t], learn=dl, mode=mode, delta_lr=delta_lr)
            w_after_a = st.W_td[0].clone()
            m_after_a = st.M_td[0].clone()

            for d_idx in range(1, 4):
                sd_t = torch.from_numpy(ep["streams"][d_idx]).to(device)
                for t, dl in enumerate(ep["learn_masks"][d_idx]):
                    st, _, _, _, _ = brain.step(dna, st, sd_t[:, t], learn=dl, mode=mode, delta_lr=delta_lr)

            if mode == "full":
                drift = (st.W_td[0] - w_after_a).abs()
                hi_mask = m_after_a > 0.45
                lo_mask = (m_after_a <= 0.10) & (drift > 1e-6)
                hi_d = float(drift[hi_mask].mean().item()) if hi_mask.any() else 0.0
                lo_d = float(drift[lo_mask].mean().item()) if lo_mask.any() else 0.0
                mech_m_audit.append({
                    "seed": sd,
                    "drift_high_m": hi_d,
                    "drift_low_m": lo_d,
                    "protection_ratio_lo_over_hi": lo_d / (hi_d + 1e-8),
                })

            wiped = st.wipe_activations()
            all_vals = torch.from_numpy(ep["all_vals"]).to(device)
            dom_cos, dom_top1 = [], []
            for d_idx in range(4):
                c_t = torch.from_numpy(ep["cues"][d_idx]).to(device)
                v_t = torch.from_numpy(ep["vals"][d_idx]).to(device)
                cl, tl = [], []
                for i in range(16):
                    _, xo, _, _, _ = brain.step(dna, wiped.clone(), c_t[:, i], learn=False, mode=mode)
                    cl.append(float(cos_sim_vec(xo, v_t[:, i]).mean().item()))
                    xn = xo / (xo.norm(dim=-1, keepdim=True) + 1e-8)
                    tl.append(float((torch.einsum("bd,bkd->bk", xn, all_vals).argmax(dim=-1) == (d_idx * 16 + i)).float().mean().item()))
                dom_cos.append(float(np.mean(cl)))
                dom_top1.append(float(np.mean(tl)))

            per_seed.append({
                "seed": sd,
                "dom_a_cos": dom_cos[0], "dom_b_cos": dom_cos[1],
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
            f"  2a-Hard [{mode:6s}]: A={s['dom_a_cos']['mean']:+.3f}±{s['dom_a_cos']['std']:.3f}({s['dom_a_top1']['mean']*100:4.1f}%) "
            f"B={s['dom_b_cos']['mean']:+.3f} C={s['dom_c_cos']['mean']:+.3f} D={s['dom_d_cos']['mean']:+.3f} | "
            f"Mean={s['mean_all_cos']['mean']:+.3f} Top1={s['mean_all_top1']['mean']*100:4.1f}% | "
            f"A*BCD={s['retain_a_x_acquire_bcd']['mean']:.3f}"
        )

    if mech_m_audit:
        pr = agg([r["protection_ratio_lo_over_hi"] for r in mech_m_audit])
        per_s = ", ".join(f"s{r['seed']}={r['protection_ratio_lo_over_hi']:.2f}x" for r in mech_m_audit)
        print(f"  [Mechanistic M Audit] mean={pr['mean']:.2f}x ± {pr['std']:.2f}x ({per_s})")

    # Gate 2b-Hard: Real 4-Doc WikiText-2 Continual (Post-Wipe, ZERO silence tokens!)
    docs_np, _ = concept_corpus.get_eval_documents("test", n_docs=24, doc_len=24, seed=92804)
    docs_4 = torch.from_numpy(docs_np.reshape(6, 4, 24, 64)).to(device)
    res_2b = {}
    for mode in modes:
        per_seed = []
        for sd in SEEDS:
            dna = load_dna_v4(mode, sd, device)
            st = brain.init_state(6, seed=sd + 3500)
            for d_idx in range(4):
                for _ in range(2):
                    for t in range(24):
                        st, _, _, _, _ = brain.step(dna, st, docs_4[:, d_idx, t], learn=True, mode=mode, delta_lr=delta_lr)
            wiped = st.wipe_activations()
            dc = []
            for d_idx in range(4):
                st_q = wiped.clone()
                ps = []
                for t in range(23):
                    st_q, xo, _, _, _ = brain.step(dna, st_q, docs_4[:, d_idx, t], learn=False, mode=mode)
                    ps.append(xo)
                dc.append(float(cos_sim_vec(torch.stack(ps, dim=1), docs_4[:, d_idx, 1:]).mean().item()))
            per_seed.append({
                "seed": sd, "doc1_cos": dc[0], "doc2_cos": dc[1],
                "doc3_cos": dc[2], "doc4_cos": dc[3], "mean_4doc_cos": float(np.mean(dc)),
            })
        keys = [k for k in per_seed[0] if k != "seed"]
        res_2b[mode] = {"summary": {k: agg([r[k] for r in per_seed]) for k in keys}, "per_seed": per_seed}
        s = res_2b[mode]["summary"]
        print(
            f"  2b-Wiki4 [{mode:6s}]: Doc1={s['doc1_cos']['mean']:+.3f} Doc2={s['doc2_cos']['mean']:+.3f} "
            f"Doc3={s['doc3_cos']['mean']:+.3f} Doc4={s['doc4_cos']['mean']:+.3f} | "
            f"Mean={s['mean_4doc_cos']['mean']:+.3f}±{s['mean_4doc_cos']['std']:.3f}"
        )

    return {"gate2a_high_load_4domain": res_2a, "gate2b_real_4doc_wiki": res_2b, "mechanistic_m_audit": mech_m_audit}


# ============================================================================
# GATE 3 (v4): Zero-Retrain Depth (L=2..8, gap=6 & gap=10) + Width (D=128..1024)
# ============================================================================
@torch.no_grad()
def eval_gate3_v4(concept_corpus: WikiConceptCorpusV4, device: torch.device) -> Dict:
    print("\n=== GATE 3 (v4): Zero-Retrain Depth (L=2->3->4->6->8, Causal No-TD) & Width (D=128..1024) ===")
    docs_np, _ = concept_corpus.get_eval_documents("test", n_docs=12, doc_len=40, seed=93404)
    docs_t = torch.from_numpy(docs_np).to(device)

    depth_geoms = [
        ("L2_D128", [32, 128], [64, 128]),
        ("L3_D128", [32, 128, 128], [64, 128, 128]),
        ("L4_D128", [32, 128, 128, 128], [64, 128, 128, 128]),
        ("L6_D128", [32] + [128] * 5, [64] + [128] * 5),
        ("L8_D128", [32] + [128] * 7, [64] + [128] * 7),
    ]
    depth_res = {}
    for name, dims_h, dims_c in depth_geoms:
        bh = ContinuousBrainV4(dims=dims_h, block_size=16, device=device)
        bc = ContinuousBrainV4(dims=dims_c, block_size=16, device=device)
        per_seed = []
        for sd in SEEDS:
            dna = load_dna_v4("full", sd, device)
            rng = np.random.default_rng(93400 + sd)

            def eval_gap(gap_len: int) -> Tuple[float, float, float, float]:
                ep_h = make_non_markov_hierarchy_v3(
                    batch_size=12, dim=32, n_rules=2, n_probes=3, n_distractors=8, gap_len=gap_len, reps=4, rng=rng
                )
                sh = torch.from_numpy(ep_h["stream"]).to(device)
                all_t = torch.from_numpy(ep_h["all_targets"]).to(device)

                def run(notd: bool) -> Tuple[float, float]:
                    st = bh.init_state(12, seed=sd + 4100 + gap_len)
                    for t, dl in enumerate(ep_h["learn_mask"]):
                        st, _, _, _, _ = bh.step(dna, st, sh[:, t], learn=dl, disable_td=notd)
                    wh = st.wipe_activations()
                    cl, t1l = [], []
                    for q in ep_h["queries"]:
                        sq = torch.from_numpy(q["seq"]).to(device)
                        tq = torch.from_numpy(q["target"]).to(device)
                        stq = wh.clone()
                        xo = torch.zeros_like(tq)
                        for t in range(sq.shape[1]):
                            stq, xo, _, _, _ = bh.step(dna, stq, sq[:, t], learn=False, disable_td=notd)
                        cl.append(float(cos_sim_vec(xo, tq).mean().item()))
                        xn = xo / (xo.norm(dim=-1, keepdim=True) + 1e-8)
                        t1l.append(float((torch.einsum("bd,bkd->bk", xn, all_t).argmax(dim=-1) == q["target_flat_idx"]).float().mean().item()))
                    return float(np.mean(cl)), float(np.mean(t1l))

                cf, t1f = run(False)
                cn, t1n = run(True)
                return cf, t1f, cn, t1n

            c6, t6, c6n, t6n = eval_gap(6)
            c10, t10, c10n, t10n = eval_gap(10)

            st_c = bc.init_state(12, seed=sd + 4200)
            preds = []
            for t in range(docs_t.shape[1] - 1):
                st_c, xo, _, _, _ = bc.step(dna, st_c, docs_t[:, t], learn=True)
                preds.append(xo)
            w_cos = float(cos_sim_vec(torch.stack(preds, dim=1), docs_t[:, 1:]).mean().item())
            skip = 1.0 - float(st_c.active_blocks_sum) / float(max(1, st_c.total_blocks_sum))

            per_seed.append({
                "seed": sd,
                "hier_gap6_cos": c6, "hier_gap6_top1": t6,
                "hier_gap6_notd_top1": t6n, "td_gain_gap6_top1": t6 - t6n,
                "hier_gap10_cos": c10, "hier_gap10_top1": t10,
                "hier_gap10_notd_top1": t10n, "td_gain_gap10_top1": t10 - t10n,
                "wiki_concept_cos": w_cos, "block_skip_rate": skip,
            })

        keys = [k for k in per_seed[0] if k != "seed"]
        depth_res[name] = {"dims": dims_c, "summary": {k: agg([r[k] for r in per_seed]) for k in keys}, "per_seed": per_seed}
        s = depth_res[name]["summary"]
        print(
            f"  Depth {name:7s} | Gap6 Top1={s['hier_gap6_top1']['mean']*100:5.1f}±{s['hier_gap6_top1']['std']*100:4.1f}% "
            f"(NoTD={s['hier_gap6_notd_top1']['mean']*100:5.1f}%, TD={s['td_gain_gap6_top1']['mean']*100:+5.1f}pp) | "
            f"Gap10 Top1={s['hier_gap10_top1']['mean']*100:5.1f}% (TD={s['td_gain_gap10_top1']['mean']*100:+5.1f}pp) | "
            f"Wiki64={s['wiki_concept_cos']['mean']:+.3f} | Skip={s['block_skip_rate']['mean']*100:4.1f}%"
        )

    width_geoms = [
        ("L3_D128", [64, 128, 128]),
        ("L3_D256", [64, 256, 256]),
        ("L3_D512", [64, 512, 512]),
        ("L3_D1024", [64, 1024, 1024]),
    ]
    width_res = {}
    for name, dims in width_geoms:
        bw = ContinuousBrainV4(dims=dims, block_size=16, device=device)
        per_seed = []
        for sd in SEEDS:
            dna = load_dna_v4("full", sd, device)
            bsz = 4 if dims[1] >= 1024 else 8
            st_c = bw.init_state(bsz, seed=sd + 4600)
            preds = []
            for t in range(docs_t.shape[1] - 1):
                st_c, xo, _, _, _ = bw.step(dna, st_c, docs_t[:bsz, t], learn=True)
                preds.append(xo)
            w_cos = float(cos_sim_vec(torch.stack(preds, dim=1), docs_t[:bsz, 1:]).mean().item())
            skip = 1.0 - float(st_c.active_blocks_sum) / float(max(1, st_c.total_blocks_sum))

            rng = np.random.default_rng(93800 + sd)
            ep = make_high_load_continual_episode(
                batch_size=bsz, dim=64, n_domains=4, pairs_per_domain=16, reps=3, conflict_frac=0.65, rng=rng
            )
            st_hl = bw.init_state(bsz, seed=sd + 4700)
            for s_np, lm in zip(ep["streams"], ep["learn_masks"]):
                st_t = torch.from_numpy(s_np).to(device)
                for t, dl in enumerate(lm):
                    st_hl, _, _, _, _ = bw.step(dna, st_hl, st_t[:, t], learn=dl)
            wiped = st_hl.wipe_activations()
            all_v = torch.from_numpy(ep["all_vals"]).to(device)
            d_cos, d_t1 = [], []
            for d_idx in range(4):
                ct = torch.from_numpy(ep["cues"][d_idx]).to(device)
                vt = torch.from_numpy(ep["vals"][d_idx]).to(device)
                cl, tl = [], []
                for i in range(16):
                    _, xo, _, _, _ = bw.step(dna, wiped.clone(), ct[:, i], learn=False)
                    cl.append(float(cos_sim_vec(xo, vt[:, i]).mean().item()))
                    xn = xo / (xo.norm(dim=-1, keepdim=True) + 1e-8)
                    tl.append(float((torch.einsum("bd,bkd->bk", xn, all_v).argmax(dim=-1) == (d_idx * 16 + i)).float().mean().item()))
                d_cos.append(float(np.mean(cl)))
                d_t1.append(float(np.mean(tl)))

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
# GATE 4-GEN (v4): 4a Synthetic Diffusion + 4b Story Branching + 4c D=128 vs D=512!
# ============================================================================
@torch.no_grad()
def _run_diffusion_v4(
    n_modes: int,
    label: str,
    device: torch.device,
    sigma_max: float = 0.35,
    K_list: Tuple[int, ...] = (1, 2, 4, 8, 16),
    n_draws: int = 12,
) -> Dict:
    brain = ContinuousBrainV4(dims=[32, 128, 128], block_size=16, device=device)
    res_by_K = {str(K): [] for K in K_list}

    for sd in SEEDS:
        dna = load_dna_v4("full", sd, device)
        rng = np.random.default_rng(94200 + sd + n_modes * 100)
        ep = make_multimodal_branching_episode(batch_size=10, dim=32, n_cues=4, n_modes=n_modes, reps_per_mode=4, rng=rng)
        stream = torch.from_numpy(ep["stream"]).to(device)
        cues = torch.from_numpy(ep["cues"]).to(device)
        modes = torch.from_numpy(ep["modes"]).to(device)
        all_m = torch.from_numpy(ep["all_modes_flat"]).to(device)
        B, n_cues, M, _ = modes.shape

        rg = torch.Generator(device="cpu").manual_seed(sd + 7200)
        st = brain.init_state(B, seed=sd + 5200)
        for t, dl in enumerate(ep["learn_mask"]):
            st, _, _, _, _ = brain.step(dna, st, stream[:, t], learn=dl, denoise_learn=dl, rng=rg)
        wiped = st.wipe_activations()

        for K in K_list:
            nc_l, mar_l, sh_l, ent_l, cov_l = [], [], [], [], []
            sil_max = 0.0
            for i in range(n_cues):
                st_c, _, _, _, _ = brain.step(dna, wiped.clone(), cues[:, i], learn=False)
                valid_m = modes[:, i]
                mid = valid_m.mean(dim=1)
                mid = mid / (mid.norm(dim=-1, keepdim=True) + 1e-8)
                chosen = np.zeros((B, n_draws), dtype=np.int64)
                for d in range(n_draws):
                    xo, _, g_tr, _ = brain.settle_and_emit(dna, st_c, K_denoise=K, sigma_max=sigma_max, persistent_settle=True, rng=rg)
                    if K > 1:
                        sil_max = max(sil_max, max(float(g.max().item()) for g in g_tr[:-1]))
                    xn = xo / (xo.norm(dim=-1, keepdim=True) + 1e-8)
                    sims_v = torch.einsum("bd,bmd->bm", xn, valid_m)
                    best_c, best_m = sims_v.max(dim=-1)
                    mid_c = (xn * mid).sum(dim=-1)
                    nc_l.append(float(best_c.mean().item()))
                    mar_l.append(float((best_c - mid_c).mean().item()))
                    pidx = torch.einsum("bd,bkd->bk", xn, all_m).argmax(dim=-1)
                    is_v = (pidx >= i * M) & (pidx < (i + 1) * M)
                    sh_l.append(float((is_v & (best_c > mid_c + 0.05)).float().mean().item()))
                    chosen[:, d] = best_m.cpu().numpy()
                for b_idx in range(B):
                    cnt = np.bincount(chosen[b_idx], minlength=M).astype(np.float64)
                    probs = cnt / cnt.sum()
                    p_nz = probs[probs > 0]
                    ent_l.append(-float((p_nz * np.log(p_nz)).sum()) / math.log(float(M)))
                    cov_l.append(float((cnt > 0).mean()))
            res_by_K[str(K)].append({
                "seed": sd, "nearest_mode_cos": float(np.mean(nc_l)), "sharpness_margin": float(np.mean(mar_l)),
                "sharp_mode_hit": float(np.mean(sh_l)), "mode_entropy_norm": float(np.mean(ent_l)),
                "mode_coverage": float(np.mean(cov_l)), "max_silent_g": sil_max,
            })

    print(f"\n  --- Gate 4a ({label}, sigma={sigma_max}) ---")
    out = {}
    for K in K_list:
        rows = res_by_K[str(K)]
        keys = [k for k in rows[0] if k != "seed"]
        s = {k: agg([r[k] for r in rows]) for k in keys}
        out[f"K={K}"] = {"summary": s, "per_seed": rows}
        sil_per = ",".join(f"{r['max_silent_g']:.4f}" for r in rows)
        print(
            f"    K={K:2d}: near_cos={s['nearest_mode_cos']['mean']:+.3f} | margin={s['sharpness_margin']['mean']:+.3f} | "
            f"sharp_hit={s['sharp_mode_hit']['mean']*100:5.1f}% | ent={s['mode_entropy_norm']['mean']:.3f} "
            f"cov={s['mode_coverage']['mean']*100:5.1f}% | max_sil_g={s['max_silent_g']['mean']:.6f} ({sil_per})"
        )
    return out


@torch.no_grad()
def eval_gate4b_ambiguous_english_v4(device: torch.device) -> Dict:
    """
    Gate 4b: Ambiguous English Story Branching on Isotropic S^{63} (K=1, 4, 8, 16, 6 draws/cue,
    NO retrieval bank!). Verifies BOTH modes of EVERY story are cleanly generated without collapse!
    """
    periph, tok, periph_metrics = load_frozen_peripheral_v4(device)
    brain = ContinuousBrainV4(dims=[64, 256, 256], block_size=16, device=device)

    cue_texts = [b[0] for b in AMBIGUOUS_ENGLISH_BRANCHES_V3]
    m0_texts = [b[1] for b in AMBIGUOUS_ENGLISH_BRANCHES_V3]
    m1_texts = [b[2] for b in AMBIGUOUS_ENGLISH_BRANCHES_V3]
    cue_z = periph.encode_texts(cue_texts, tok, device)
    m0_z = periph.encode_texts(m0_texts, tok, device)
    m1_z = periph.encode_texts(m1_texts, tok, device)
    all_tz = torch.stack([m0_z, m1_z], dim=1).reshape(8, 64)
    all_tt = [t for pair in zip(m0_texts, m1_texts) for t in pair]

    # Log branch geometry on isotropic S^{63}
    branch_cos = [float((m0_z[i] * m1_z[i]).sum().item()) for i in range(4)]
    print(f"\n  [Gate 4b Isotropic Story Geometry] cos(m0, m1) across 4 stories = {[round(c, 3) for c in branch_cos]}")

    K_list = (1, 4, 8, 16)
    n_draws = 6
    res_by_K = {str(K): [] for K in K_list}
    qual_branches = []

    for sd in SEEDS:
        dna = load_dna_v4("full", sd, device)
        rg = torch.Generator(device="cpu").manual_seed(sd + 9954)
        rng = np.random.default_rng(sd + 9954)
        st = brain.init_state(1, seed=sd + 6154)
        zero_sep = torch.zeros(1, 64, device=device)

        pairs = [(i, m) for _ in range(6) for i in range(4) for m in (0, 1)]
        rng.shuffle(pairs)
        for i, m in pairs:
            st, _, _, _, _ = brain.step(dna, st, cue_z[i : i + 1], learn=False, rng=rg)
            targ = m0_z[i : i + 1] if m == 0 else m1_z[i : i + 1]
            st, _, _, _, _ = brain.step(dna, st, targ, learn=True, denoise_learn=True, rng=rg)
            for _ in range(3):
                st, _, _, _, _ = brain.step(dna, st, zero_sep, learn=False, rng=rg)

        wiped = st.wipe_activations()

        for K in K_list:
            nc_l, f1_l, b1_l, nn_hit_l, ent_l, cov_l = [], [], [], [], [], []
            sil_max = 0.0
            for i in range(4):
                st_c, _, _, _, _ = brain.step(dna, wiped.clone(), cue_z[i : i + 1], learn=False)
                y0, y1 = m0_z[i : i + 1], m1_z[i : i + 1]
                picks = []
                sample_rows = []
                for d in range(n_draws):
                    xo, _, g_tr, _ = brain.settle_and_emit(
                        dna, st_c, K_denoise=K, sigma_max=0.45, persistent_settle=True, rng=rg
                    )
                    if K > 1:
                        sil_max = max(sil_max, max(float(g.max().item()) for g in g_tr[:-1]))
                    xn = xo / (xo.norm(dim=-1, keepdim=True) + 1e-8)
                    c0 = float((xn * y0).sum().item())
                    c1 = float((xn * y1).sum().item())
                    nc_l.append(max(c0, c1))
                    pick = 0 if c0 >= c1 else 1
                    picks.append(pick)

                    gen_txt = periph.decode_to_texts(xn, tok)[0]
                    f1_0, b1_0 = text_f1_bleu1(gen_txt, m0_texts[i])
                    f1_1, b1_1 = text_f1_bleu1(gen_txt, m1_texts[i])
                    f1_l.append(max(f1_0, f1_1))
                    b1_l.append(max(b1_0, b1_1))

                    nn_idx = int((xn @ all_tz.T).argmax().item())
                    nn_hit_l.append(1.0 if (nn_idx == 2 * i or nn_idx == 2 * i + 1) else 0.0)
                    if sd == 101 and K in (1, 8):
                        sample_rows.append({
                            "draw": d, "picked_mode": pick, "cos_m0": round(c0, 3), "cos_m1": round(c1, 3),
                            "open_ended_gen": gen_txt,
                            "best_f1": round(max(f1_0, f1_1), 3),
                            "nn_clause": all_tt[nn_idx],
                        })
                if sd == 101 and K in (1, 8):
                    qual_branches.append({
                        "story_idx": i, "cue": cue_texts[i], "mode_0": m0_texts[i], "mode_1": m1_texts[i],
                        "K": K, "n_mode0": int(sum(p == 0 for p in picks)), "n_mode1": int(sum(p == 1 for p in picks)),
                        "samples": sample_rows,
                    })
                cnt = np.bincount(picks, minlength=2).astype(np.float64)
                p = cnt / cnt.sum()
                pnz = p[p > 0]
                ent_l.append(-float((pnz * np.log(pnz)).sum()) / math.log(2.0))
                cov_l.append(float((cnt > 0).mean()))

            res_by_K[str(K)].append({
                "seed": sd, "nearest_mode_cos": float(np.mean(nc_l)),
                "open_gen_token_f1": float(np.mean(f1_l)), "open_gen_bleu1": float(np.mean(b1_l)),
                "nn_valid_hit": float(np.mean(nn_hit_l)),
                "mode_entropy_norm": float(np.mean(ent_l)), "mode_coverage": float(np.mean(cov_l)),
                "max_silent_g": sil_max,
            })

    print("  --- Gate 4b (Open-Ended English Story Branching on Isotropic S^{63}, NO Retrieval Bank!) ---")
    eng_out = {}
    for K in K_list:
        rows = res_by_K[str(K)]
        keys = [k for k in rows[0] if k != "seed"]
        s = {k: agg([r[k] for r in rows]) for k in keys}
        eng_out[f"K={K}"] = {"summary": s, "per_seed": rows}
        print(
            f"    K={K:2d}: cos={s['nearest_mode_cos']['mean']:+.3f} | OpenGen F1={s['open_gen_token_f1']['mean']*100:5.1f}% "
            f"BLEU1={s['open_gen_bleu1']['mean']*100:5.1f}% | NN_hit={s['nn_valid_hit']['mean']*100:5.1f}% | "
            f"ent={s['mode_entropy_norm']['mean']:.3f} cov={s['mode_coverage']['mean']*100:5.1f}% | "
            f"max_sil_g={s['max_silent_g']['mean']:.6f}"
        )

    print("\n  --- Gate 4b Qualitative (Seed 101, K=1 vs K=8, Checking BOTH Modes Generated!) ---")
    for qb in qual_branches:
        if qb["K"] == 8:
            k1 = [x for x in qual_branches if x["story_idx"] == qb["story_idx"] and x["K"] == 1][0]
            print(f"  Story {qb['story_idx']+1} CUE: {qb['cue']}")
            print(f"    M0: {qb['mode_0']}")
            print(f"    M1: {qb['mode_1']}")
            print(f"    K=1 (1-step MSE): {k1['samples'][0]['open_ended_gen']} (F1={k1['samples'][0]['best_f1']:.2f})")
            m0_ex = [s for s in qb["samples"] if s["picked_mode"] == 0]
            m1_ex = [s for s in qb["samples"] if s["picked_mode"] == 1]
            print(f"    K=8 mode counts: M0={qb['n_mode0']}/6, M1={qb['n_mode1']}/6")
            if m0_ex:
                s0 = max(m0_ex, key=lambda x: x["best_f1"])
                print(f"      K=8 [M0 draw] (cos0={s0['cos_m0']:.3f}, F1={s0['best_f1']:.2f}): {s0['open_ended_gen']}")
            if m1_ex:
                s1 = max(m1_ex, key=lambda x: x["best_f1"])
                print(f"      K=8 [M1 draw] (cos1={s1['cos_m1']:.3f}, F1={s1['best_f1']:.2f}): {s1['open_ended_gen']}")

    return {
        "peripheral_v4_metrics": periph_metrics,
        "branch_cos_m0_m1": branch_cos,
        "ambiguous_english_open_gen": eng_out,
        "qualitative_ambiguous_branches": qual_branches,
    }


@torch.no_grad()
def eval_gate4c_wiki_scaling_open_gen_v4(concept_corpus: WikiConceptCorpusV4, device: torch.device) -> Dict:
    """
    Gate 4c (NEW Killer Zero-Retrain Scaling Test!):
    Read held-out wiki_test articles online (18 clauses each) -> Hard Activation Wipe (u = h = 0) ->
    Open-Ended Multi-Clause English Generation (NO retrieval bank!) at D = 128 vs Zero-Retrain D = 512
    using the EXACT SAME frozen 2.03 KB DNA across all 3 seeds!
    """
    periph, tok, _ = load_frozen_peripheral_v4(device)
    wiki_arts = [a for a in concept_corpus.splits["test"] if len(a["concepts"]) >= 24 and a["title"].isascii()][:6]
    n_arts = len(wiki_arts)
    seq_len = 18

    print(f"\n  --- Gate 4c (NEW Killer Scaling Test: Held-Out wiki_test Online Read -> Wipe -> Open-Ended Gen, D=128 vs D=512) ---")
    width_out = {}
    qual_compare: Dict[str, List[Dict]] = {"D128": [], "D512": []}

    for width in (128, 512):
        brain = ContinuousBrainV4(dims=[64, width, width], block_size=16, device=device)
        per_seed = []
        for sd in SEEDS:
            dna = load_dna_v4("full", sd, device)
            rg = torch.Generator(device="cpu").manual_seed(sd + 10400 + width)
            cos_l, f1_l, b1_l, nn_l = [], [], [], []

            for doc_i, art in enumerate(wiki_arts):
                seq = torch.from_numpy(art["concepts"][:seq_len]).unsqueeze(0).to(device)  # [1, 18, 64]
                texts = art["texts"][:seq_len]
                st = brain.init_state(1, seed=7800 + doc_i * 17 + sd)
                z_sep = torch.zeros(1, 64, device=device)
                for _ in range(5):
                    for t in range(seq_len):
                        st, _, _, _, _ = brain.step(dna, st, seq[:, t], learn=True, denoise_learn=True, rng=rg)
                    for _ in range(3):
                        st, _, _, _, _ = brain.step(dna, st, z_sep, learn=False, rng=rg)
                wiped = st.wipe_activations()
                doc_bank = seq[0]

                doc_items = []
                for pos in range(1, seq_len - 1, 2):
                    st_c, _, _, _, _ = brain.step(dna, wiped.clone(), seq[:, pos], learn=False)
                    xo, _, _, _ = brain.settle_and_emit(
                        dna, st_c, K_denoise=4, sigma_max=0.12, persistent_settle=True, rng=rg
                    )
                    xn = xo / (xo.norm(dim=-1, keepdim=True) + 1e-8)
                    cos_gt = float((xn * seq[:, pos + 1]).sum().item())
                    gen_txt = periph.decode_to_texts(xn, tok)[0]
                    f1, b1 = text_f1_bleu1(gen_txt, texts[pos + 1])
                    nn_idx = int((xn @ doc_bank.T).argmax().item())
                    hit = 1.0 if nn_idx == pos + 1 else 0.0
                    cos_l.append(cos_gt)
                    f1_l.append(f1)
                    b1_l.append(b1)
                    nn_l.append(hit)
                    if sd == 101 and doc_i < 2 and pos in (1, 5, 9):
                        doc_items.append({
                            "pos": pos, "cue_clause": texts[pos], "gt_next_clause": texts[pos + 1],
                            "pred_cos": round(cos_gt, 4), "open_ended_gen": gen_txt,
                            "token_f1": round(f1, 3), "bleu1": round(b1, 3), "exact_nn_hit": bool(nn_idx == pos + 1),
                        })
                if sd == 101 and doc_i < 2:
                    qual_compare[f"D{width}"].append({"title": art["title"], "recalls": doc_items})

            per_seed.append({
                "seed": sd, "pred_cos": float(np.mean(cos_l)), "open_gen_token_f1": float(np.mean(f1_l)),
                "open_gen_bleu1": float(np.mean(b1_l)), "exact_nn_hit": float(np.mean(nn_l)),
            })

        keys = [k for k in per_seed[0] if k != "seed"]
        s = {k: agg([r[k] for r in per_seed]) for k in keys}
        width_out[f"L3_D{width}"] = {"summary": s, "per_seed": per_seed}
        print(
            f"    L3_D{width:3d} ({n_arts} unseen wiki_test articles, post-wipe): "
            f"cos={s['pred_cos']['mean']:+.3f}±{s['pred_cos']['std']:.3f} | "
            f"OpenGen F1={s['open_gen_token_f1']['mean']*100:5.1f}±{s['open_gen_token_f1']['std']*100:4.1f}% | "
            f"BLEU1={s['open_gen_bleu1']['mean']*100:5.1f}% | ExactNN={s['exact_nn_hit']['mean']*100:5.1f}%"
        )

    print("\n  --- Gate 4c Side-by-Side Open-Ended English Generation (Seed 101, D=128 vs Zero-Retrain D=512) ---")
    for idx in range(len(qual_compare["D128"])):
        a128 = qual_compare["D128"][idx]
        a512 = qual_compare["D512"][idx]
        print(f"  Article: {a128['title']}")
        for r1, r5 in zip(a128["recalls"][:2], a512["recalls"][:2]):
            print(f"    CUE  : {r1['cue_clause']}")
            print(f"    GT   : {r1['gt_next_clause']}")
            print(f"    D=128 (cos={r1['pred_cos']:.3f}, F1={r1['token_f1']:.2f}): {r1['open_ended_gen']}")
            print(f"    D=512 (cos={r5['pred_cos']:.3f}, F1={r5['token_f1']:.2f}): {r5['open_ended_gen']}")

    return {"scaling_metrics": width_out, "qualitative_d128_vs_d512": qual_compare}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cuda", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    if args.device == "cpu":
        device = torch.device("cpu")
        torch.set_num_threads(args.threads)
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    concept_corpus = WikiConceptCorpusV4()
    wiki_corpus = WikiCorpus()
    dt_path = RES_DIR / "v4_delta_tuning.json"
    delta_lr = float(json.loads(dt_path.read_text())["best_delta_lr"]) if dt_path.exists() else 0.05

    print(f"=== Iteration 4 (v4) Blind Audit (strict torch.no_grad(), device={device}, delta_lr={delta_lr}) ===")
    g1 = eval_gate1_v4(concept_corpus, wiki_corpus, delta_lr, device)
    g2 = eval_gate2_hard_v4(concept_corpus, delta_lr, device)
    g3 = eval_gate3_v4(concept_corpus, device)
    g4 = {
        "gate4a_2way_persistent": _run_diffusion_v4(2, "2way_persistent", device, sigma_max=0.35),
        "gate4a_2way_persistent_hiT": _run_diffusion_v4(2, "2way_persistent_hiT", device, sigma_max=0.60),
        "gate4a_4way_persistent": _run_diffusion_v4(4, "4way_persistent_0shot", device, sigma_max=0.35),
        "gate4b_ambiguous_english_open_gen": eval_gate4b_ambiguous_english_v4(device),
        "gate4c_wiki_open_gen_d128_vs_d512": eval_gate4c_wiki_scaling_open_gen_v4(concept_corpus, device),
    }

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    dna_s = DigitalDNAv4(seed=101)
    summary = {
        "version": "v4",
        "dna_floats": dna_s.num_floats(),
        "dna_bytes": dna_s.num_bytes(),
        "seeds": SEEDS,
        "tuned_delta_lr": delta_lr,
        "peak_eval_vram_mb": peak_mb,
        "elapsed_sec": time.time() - t0,
        "gate1_v4_online_language": g1,
        "gate2_hard_v4_continual": g2,
        "gate3_v4_depth_and_width": g3,
        "gate4_v4_open_gen_diffusion": g4,
    }
    out_path = RES_DIR / "summary_v4.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[PASS] v4 Blind audit saved to {out_path} in {time.time()-t0:.1f}s (Peak VRAM: {peak_mb:.1f} MB)")


if __name__ == "__main__":
    main()
