"""
Phase 3 — Strict torch.no_grad() Blind Audit Across ALL Four Hard Gates
(+ Unified Zero-Softmax Iterative Predictive Diffusion Falsification).

Evaluates 3 independent seeds (101, 202, 303) on strictly held-out test data:
  - Gate 1: Zero-Softmax Online Language Prediction on held-out WikiText-2
      * Track A: Raw 8-bit continuous byte stream (D_0 = 8, ZERO tokenizer/vocab/Softmax)
      * Track B: 32D frozen PPMI-SVD continuous concept/word stream (ZERO Softmax)
      * Head-to-head: Static vs Hand-Coded Delta vs Bilevel DNA (m==0) vs Full Bilevel DNA
      * Continuous adaptation drop (Q1 -> Q4) with persistent (u, h), NO reset_state()!
  - Gate 2: Continual Absorption & Anti-Forgetting After Activation Reset
      * Unseen Domain A -> Conflicting Domain B -> WIPE (u, h, rate) = 0 -> Query A & B!
      * Head-to-head: Static vs Hand-Coded Delta vs Bilevel DNA (m==0) vs Full Bilevel DNA
  - Gate 3: Zero-Retrain Depth & Width Scaling using the EXACT SAME frozen ~1.44 KB .bin DNA
      * Depth: L = 3, 4, 6 (at D = 128)
      * Width: D = 128, 256, 512 (at L = 3)
  - Gate 4: Unified Silent Thinking & Zero-Softmax Iterative Predictive Diffusion (K = 1 -> 2 -> 4 -> 8)
      * Verifies exact g_out == 0.0 during silent ticks (k < K) and opening at emission (k == K)
      * Test 4a: Multimodal branching continuous concept sequences (2-way & 4-way valid modes)
        -> 1-step MSE midpoint blur vs K-step sharp mode collapse & multi-seed mode diversity!
      * Test 4b: Continuous multi-formant acoustic-like branching sequences
      * Test 4c: Hard noisy-cue / multi-hop continuous retrieval with silent cycling

Saves complete structured JSON to /mnt/deepflow/continuous_bilevel_lm/results/summary.json.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["HF_HOME"] = str(ROOT / ".cache" / "hf")
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")
os.environ["TMPDIR"] = str(ROOT / ".tmp")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from core.continuous_brain import ContinuousBrain, DigitalDNA
from data.language_streams import (
    ContinuousVectorPeripheral,
    RawByteInterface,
    WikiCorpus,
    make_acoustic_formant_branching_episode,
    make_continual_episode,
    make_multimodal_branching_episode,
    sample_orthogonal_bank,
)

CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [101, 202, 303]


def cos_sim_vec(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    an = a / (torch.norm(a, dim=-1, keepdim=True) + 1e-8)
    bn = b / (torch.norm(b, dim=-1, keepdim=True) + 1e-8)
    return (an * bn).sum(dim=-1)


def agg_stats(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def load_dna_for(mode: str, seed: int, device: torch.device) -> DigitalDNA:
    dna = DigitalDNA(seed=seed).to(device)
    if mode == "no_m":
        p = CKPT_DIR / f"dna_no_m_seed{seed}.bin"
    else:
        # Static & Hand-Coded Delta use the exact same C_theta + G_omega skeleton as Full DNA
        # so the ONLY difference is the synaptic plasticity rule (strict apples-to-apples!).
        p = CKPT_DIR / f"dna_full_seed{seed}.bin"
    dna.load_bin(p)
    return dna


# ============================================================================
# GATE 1: Zero-Softmax Online Language Prediction (Held-Out WikiText-2 Test)
# ============================================================================
@torch.no_grad()
def eval_gate1(
    corpus: WikiCorpus,
    periph: ContinuousVectorPeripheral,
    delta_lr: float,
    device: torch.device,
) -> Dict:
    print("\n=== GATE 1: Zero-Softmax Online Language Prediction (Held-Out WikiText-2 Test) ===")
    cb_t = torch.from_numpy(periph.codebook).to(device)
    modes = ["static", "delta", "no_m", "full"]

    # Fixed held-out test batches (24 passages x 240 steps)
    rng_data = np.random.default_rng(91001)
    byte_test = torch.from_numpy(corpus.sample_byte_batch("test", batch_size=24, seq_len=240, rng=rng_data)).to(device)
    tok_vecs_np, tok_ids_np = corpus.sample_token_batch("test", batch_size=24, seq_len=240, peripheral=periph, rng=rng_data)
    tok_vecs = torch.from_numpy(tok_vecs_np).to(device)
    tok_ids = torch.from_numpy(tok_ids_np).to(device)

    brain_a = ContinuousBrain(dims=[8, 128, 128], block_size=16, device=device)
    brain_b = ContinuousBrain(dims=[32, 128, 128], block_size=16, device=device)

    track_a_res = {}
    track_b_res = {}

    for mode in modes:
        per_seed_a = []
        per_seed_b = []
        for sd in SEEDS:
            dna = load_dna_for(mode, sd, device)

            # Track A: Raw 8-bit bytes
            st = brain_a.init_state(24, seed=sd + 1000)
            preds = []
            for t in range(byte_test.shape[1] - 1):
                st, xo, _, _ = brain_a.step(dna, st, byte_test[:, t], learn=True, mode=mode, delta_lr=delta_lr)
                preds.append(xo)
            preds_a = torch.stack(preds, dim=1)  # [24, 239, 8]
            m_all = RawByteInterface.metrics(preds_a, byte_test[:, 1:])
            m_q1 = RawByteInterface.metrics(preds_a[:, :60], byte_test[:, 1:61])
            m_q4 = RawByteInterface.metrics(preds_a[:, -60:], byte_test[:, -60:])
            per_seed_a.append({
                "seed": sd,
                **m_all,
                "q1_mse": m_q1["mse"],
                "q4_mse": m_q4["mse"],
                "q1_bit_acc": m_q1["bit_acc"],
                "q4_bit_acc": m_q4["bit_acc"],
                "mse_drop_q1_to_q4": m_q1["mse"] - m_q4["mse"],
                "skip_rate": 1.0 - float(st.active_blocks_sum) / float(max(1, st.total_blocks_sum)),
            })

            # Track B: 32D PPMI-SVD WikiText-2 continuous vectors
            st = brain_b.init_state(24, seed=sd + 2000)
            preds = []
            for t in range(tok_vecs.shape[1] - 1):
                st, xo, _, _ = brain_b.step(dna, st, tok_vecs[:, t], learn=True, mode=mode, delta_lr=delta_lr)
                preds.append(xo)
            preds_b = torch.stack(preds, dim=1)  # [24, 239, 32]
            mb_all = periph.metrics(preds_b, tok_vecs[:, 1:], tok_ids[:, 1:], codebook_t=cb_t)
            mb_q1 = periph.metrics(preds_b[:, :60], tok_vecs[:, 1:61], tok_ids[:, 1:61], codebook_t=cb_t)
            mb_q4 = periph.metrics(preds_b[:, -60:], tok_vecs[:, -60:], tok_ids[:, -60:], codebook_t=cb_t)
            per_seed_b.append({
                "seed": sd,
                **mb_all,
                "q1_mse": mb_q1["mse"],
                "q4_mse": mb_q4["mse"],
                "q1_cos": mb_q1["cosine"],
                "q4_cos": mb_q4["cosine"],
                "mse_drop_q1_to_q4": mb_q1["mse"] - mb_q4["mse"],
                "skip_rate": 1.0 - float(st.active_blocks_sum) / float(max(1, st.total_blocks_sum)),
            })

        def summarize(rows, keys):
            return {k: agg_stats([r[k] for r in rows]) for k in keys}

        track_a_res[mode] = {
            "summary": summarize(
                per_seed_a,
                ["bit_acc", "exact_byte_acc", "cosine", "mse", "r2", "q1_mse", "q4_mse", "q1_bit_acc", "q4_bit_acc", "mse_drop_q1_to_q4", "skip_rate"],
            ),
            "per_seed": per_seed_a,
        }
        track_b_res[mode] = {
            "summary": summarize(
                per_seed_b,
                ["cosine", "mse", "r2", "top1_acc", "top5_acc", "q1_mse", "q4_mse", "q1_cos", "q4_cos", "mse_drop_q1_to_q4", "skip_rate"],
            ),
            "per_seed": per_seed_b,
        }
        sa = track_a_res[mode]["summary"]
        sb = track_b_res[mode]["summary"]
        print(
            f"  Track A [{mode:6s}]: bit={sa['bit_acc']['mean']*100:5.2f}±{sa['bit_acc']['std']*100:4.2f}% "
            f"byte={sa['exact_byte_acc']['mean']*100:4.2f}% cos={sa['cosine']['mean']:+.3f} "
            f"MSE Q1->Q4: {sa['q1_mse']['mean']:.3f}->{sa['q4_mse']['mean']:.3f}"
        )
        print(
            f"  Track B [{mode:6s}]: cos={sb['cosine']['mean']:+.3f}±{sb['cosine']['std']:.3f} "
            f"R2={sb['r2']['mean']:+.3f} top1={sb['top1_acc']['mean']*100:4.2f}% top5={sb['top5_acc']['mean']*100:4.2f}% "
            f"MSE Q1->Q4: {sb['q1_mse']['mean']:.4f}->{sb['q4_mse']['mean']:.4f}"
        )

    return {"track_a_bytes": track_a_res, "track_b_vectors": track_b_res}


# ============================================================================
# GATE 2: Continual Absorption & Anti-Forgetting After Activation Reset
# ============================================================================
@torch.no_grad()
def eval_gate2(delta_lr: float, device: torch.device) -> Dict:
    print("\n=== GATE 2: Continual Absorption & Anti-Forgetting After Activation Wipe (u=h=0) ===")
    modes = ["static", "delta", "no_m", "full"]
    brain = ContinuousBrain(dims=[32, 128, 128], block_size=16, device=device)

    out = {}
    for mode in modes:
        per_seed = []
        for sd in SEEDS:
            dna = load_dna_for(mode, sd, device)
            rng = np.random.default_rng(92000 + sd)
            ep = make_continual_episode(
                batch_size=24, dim=32, n_pairs_a=4, n_pairs_b=4, reps_a=4, reps_b=4, rng=rng, conflict_frac=0.5
            )
            sa = torch.from_numpy(ep["stream_a"]).to(device)
            sb = torch.from_numpy(ep["stream_b"]).to(device)
            ca = torch.from_numpy(ep["cue_a"]).to(device)
            va = torch.from_numpy(ep["val_a"]).to(device)
            cb = torch.from_numpy(ep["cue_b"]).to(device)
            vb = torch.from_numpy(ep["val_b"]).to(device)
            all_vals = torch.from_numpy(ep["all_vals"]).to(device)  # [B, 8, 32]

            st = brain.init_state(24, seed=sd + 3000)
            for t, dl in enumerate(ep["learn_a"]):
                st, _, _, _ = brain.step(dna, st, sa[:, t], learn=dl, mode=mode, delta_lr=delta_lr)
            # Also record pre-B Domain A recall (after wipe) to quantify exact forgetting!
            wiped_pre_b = st.wipe_activations()
            pre_a_cos = []
            for i in range(ca.shape[1]):
                _, xo, _, _ = brain.step(dna, wiped_pre_b.clone(), ca[:, i], learn=False, mode=mode)
                pre_a_cos.append(float(cos_sim_vec(xo, va[:, i]).mean().item()))

            # Stream conflicting Domain B
            for t, dl in enumerate(ep["learn_b"]):
                st, _, _, _ = brain.step(dna, st, sb[:, t], learn=dl, mode=mode, delta_lr=delta_lr)

            # HARD GATE: WIPE (u, h, rate) = 0, keeping ONLY plastic (W, M)!
            wiped = st.wipe_activations()
            assert all(float(u.abs().max().item()) == 0.0 for u in wiped.u)
            assert all(float(h.abs().max().item()) == 0.0 for h in wiped.h)

            cos_a_l, top1_a_l = [], []
            for i in range(ca.shape[1]):
                _, xo, _, _ = brain.step(dna, wiped.clone(), ca[:, i], learn=False, mode=mode)
                cos_a_l.append(float(cos_sim_vec(xo, va[:, i]).mean().item()))
                xo_n = xo / (torch.norm(xo, dim=-1, keepdim=True) + 1e-8)
                sims = torch.einsum("bd,bkd->bk", xo_n, all_vals)
                top1_a_l.append(float((sims.argmax(dim=-1) == i).float().mean().item()))

            cos_b_l, top1_b_l = [], []
            for j in range(cb.shape[1]):
                _, xo, _, _ = brain.step(dna, wiped.clone(), cb[:, j], learn=False, mode=mode)
                cos_b_l.append(float(cos_sim_vec(xo, vb[:, j]).mean().item()))
                xo_n = xo / (torch.norm(xo, dim=-1, keepdim=True) + 1e-8)
                sims = torch.einsum("bd,bkd->bk", xo_n, all_vals)
                top1_b_l.append(float((sims.argmax(dim=-1) == (ca.shape[1] + j)).float().mean().item()))

            ca_m = float(np.mean(cos_a_l))
            cb_m = float(np.mean(cos_b_l))
            ta_m = float(np.mean(top1_a_l))
            tb_m = float(np.mean(top1_b_l))
            per_seed.append({
                "seed": sd,
                "pre_b_cos_a": float(np.mean(pre_a_cos)),
                "post_wipe_cos_a": ca_m,
                "post_wipe_cos_b": cb_m,
                "post_wipe_mean_cos": 0.5 * (ca_m + cb_m),
                "post_wipe_top1_a": ta_m,
                "post_wipe_top1_b": tb_m,
                "post_wipe_mean_top1": 0.5 * (ta_m + tb_m),
                "forgetting_delta_a": float(np.mean(pre_a_cos)) - ca_m,
                "mean_maturity_td": float(np.mean([m.mean().item() for m in st.M_td])),
            })

        keys = list(per_seed[0].keys())
        keys.remove("seed")
        out[mode] = {
            "summary": {k: agg_stats([r[k] for r in per_seed]) for k in keys},
            "per_seed": per_seed,
        }
        s = out[mode]["summary"]
        print(
            f"  [{mode:6s}] Post-Wipe A: cos={s['post_wipe_cos_a']['mean']:+.3f}±{s['post_wipe_cos_a']['std']:.3f} "
            f"(top1={s['post_wipe_top1_a']['mean']*100:5.1f}%) | "
            f"B: cos={s['post_wipe_cos_b']['mean']:+.3f}±{s['post_wipe_cos_b']['std']:.3f} "
            f"(top1={s['post_wipe_top1_b']['mean']*100:5.1f}%) | "
            f"Mean={s['post_wipe_mean_cos']['mean']:+.3f} | ForgetA={s['forgetting_delta_a']['mean']:+.3f}"
        )

    return out


# ============================================================================
# GATE 3: Zero-Retrain Depth & Width Scaling (EXACT SAME ~1.44 KB DNA .bin!)
# ============================================================================
@torch.no_grad()
def eval_gate3(
    corpus: WikiCorpus,
    periph: ContinuousVectorPeripheral,
    device: torch.device,
) -> Dict:
    print("\n=== GATE 3: Zero-Retrain Depth & Width Scaling (Trained ONLY at L=3, D=64!) ===")
    cb_t = torch.from_numpy(periph.codebook).to(device)
    rng_data = np.random.default_rng(93001)
    tok_vecs_np, tok_ids_np = corpus.sample_token_batch("test", batch_size=12, seq_len=180, peripheral=periph, rng=rng_data)
    tok_vecs = torch.from_numpy(tok_vecs_np).to(device)
    tok_ids = torch.from_numpy(tok_ids_np).to(device)

    geometries = [
        ("L3_D128", [32, 128, 128]),
        ("L4_D128", [32, 128, 128, 128]),
        ("L6_D128", [32, 128, 128, 128, 128, 128]),
        ("L3_D256", [32, 256, 256]),
        ("L3_D512", [32, 512, 512]),
    ]
    out = {}
    for name, dims in geometries:
        brain = ContinuousBrain(dims=dims, block_size=16, device=device)
        per_seed = []
        for sd in SEEDS:
            dna = load_dna_for("full", sd, device)
            # 1. Held-out WikiText-2 Track B
            st = brain.init_state(12, seed=sd + 4000)
            preds = []
            for t in range(tok_vecs.shape[1] - 1):
                st, xo, _, _ = brain.step(dna, st, tok_vecs[:, t], learn=True, mode="full")
                preds.append(xo)
            mb = periph.metrics(torch.stack(preds, dim=1), tok_vecs[:, 1:], tok_ids[:, 1:], codebook_t=cb_t)
            skip_wiki = 1.0 - float(st.active_blocks_sum) / float(max(1, st.total_blocks_sum))

            # 2. Continual absorption after activation wipe (scale-up test)
            rng_c = np.random.default_rng(93500 + sd)
            ep = make_continual_episode(
                batch_size=12, dim=32, n_pairs_a=4, n_pairs_b=4, reps_a=4, reps_b=4, rng=rng_c, conflict_frac=0.5
            )
            sa = torch.from_numpy(ep["stream_a"]).to(device)
            sb = torch.from_numpy(ep["stream_b"]).to(device)
            ca = torch.from_numpy(ep["cue_a"]).to(device)
            va = torch.from_numpy(ep["val_a"]).to(device)
            cb = torch.from_numpy(ep["cue_b"]).to(device)
            vb = torch.from_numpy(ep["val_b"]).to(device)
            all_vals = torch.from_numpy(ep["all_vals"]).to(device)

            st_c = brain.init_state(12, seed=sd + 4500)
            for t, dl in enumerate(ep["learn_a"]):
                st_c, _, _, _ = brain.step(dna, st_c, sa[:, t], learn=dl, mode="full")
            for t, dl in enumerate(ep["learn_b"]):
                st_c, _, _, _ = brain.step(dna, st_c, sb[:, t], learn=dl, mode="full")
            wiped = st_c.wipe_activations()

            ca_l, cb_l, t1_l = [], [], []
            for i in range(ca.shape[1]):
                _, xo, _, _ = brain.step(dna, wiped.clone(), ca[:, i], learn=False, mode="full")
                ca_l.append(float(cos_sim_vec(xo, va[:, i]).mean().item()))
                xo_n = xo / (torch.norm(xo, dim=-1, keepdim=True) + 1e-8)
                t1_l.append(float((torch.einsum("bd,bkd->bk", xo_n, all_vals).argmax(dim=-1) == i).float().mean().item()))
            for j in range(cb.shape[1]):
                _, xo, _, _ = brain.step(dna, wiped.clone(), cb[:, j], learn=False, mode="full")
                cb_l.append(float(cos_sim_vec(xo, vb[:, j]).mean().item()))
                xo_n = xo / (torch.norm(xo, dim=-1, keepdim=True) + 1e-8)
                t1_l.append(float((torch.einsum("bd,bkd->bk", xo_n, all_vals).argmax(dim=-1) == (ca.shape[1] + j)).float().mean().item()))

            per_seed.append({
                "seed": sd,
                "wiki_cos": mb["cosine"],
                "wiki_top5": mb["top5_acc"],
                "cont_cos_a": float(np.mean(ca_l)),
                "cont_cos_b": float(np.mean(cb_l)),
                "cont_mean_cos": 0.5 * (float(np.mean(ca_l)) + float(np.mean(cb_l))),
                "cont_mean_top1": float(np.mean(t1_l)),
                "block_skip_rate": skip_wiki,
            })

        keys = [k for k in per_seed[0].keys() if k != "seed"]
        out[name] = {
            "dims": dims,
            "summary": {k: agg_stats([r[k] for r in per_seed]) for k in keys},
            "per_seed": per_seed,
        }
        s = out[name]["summary"]
        print(
            f"  {name:8s} {str(dims):28s} | Wiki cos={s['wiki_cos']['mean']:+.3f} top5={s['wiki_top5']['mean']*100:4.2f}% | "
            f"Cont A={s['cont_cos_a']['mean']:+.3f} B={s['cont_cos_b']['mean']:+.3f} top1={s['cont_mean_top1']['mean']*100:5.1f}% | "
            f"Skip={s['block_skip_rate']['mean']*100:4.1f}%"
        )
    return out


# ============================================================================
# GATE 4: Unified Silent Thinking & Zero-Softmax Iterative Predictive Diffusion
# ============================================================================
@torch.no_grad()
def _run_diffusion_benchmark(
    ep_builder,
    n_modes: int,
    label: str,
    device: torch.device,
    n_draws: int = 12,
    sigma_max: float = 0.35,
    K_list: Tuple[int, ...] = (1, 2, 4, 8),
) -> Dict:
    brain = ContinuousBrain(dims=[32, 128, 128], block_size=16, device=device)
    res_by_K = {str(K): [] for K in K_list}

    for sd in SEEDS:
        dna = load_dna_for("full", sd, device)
        rng = np.random.default_rng(94000 + sd + n_modes * 100 + (0 if "concept" in label else 500))
        ep = ep_builder(batch_size=12, dim=32, n_cues=4, n_modes=n_modes, reps_per_mode=4, rng=rng)
        stream = torch.from_numpy(ep["stream"]).to(device)
        cues = torch.from_numpy(ep["cues"]).to(device)       # [B, 4, 32]
        modes = torch.from_numpy(ep["modes"]).to(device)     # [B, 4, M, 32]
        all_modes = torch.from_numpy(ep["all_modes_flat"]).to(device)  # [B, 4*M, 32]
        B, n_cues, M, _ = modes.shape

        rng_g = torch.Generator(device="cpu")
        rng_g.manual_seed(sd + 7000)
        st = brain.init_state(B, seed=sd + 5000)
        for t, dl in enumerate(ep["learn_mask"]):
            st, _, _, _ = brain.step(dna, st, stream[:, t], learn=dl, denoise_learn=dl, mode="full", rng=rng_g)
        wiped = st.wipe_activations()

        for K in K_list:
            nearest_cos_l = []
            midpoint_cos_l = []
            margin_l = []
            valid_hit_l = []
            sharp_hit_l = []
            ent_l = []
            cov_l = []
            silent_g_max = 0.0
            emit_g_l = []

            for i in range(n_cues):
                st_c = wiped.clone()
                st_c, _, _, _ = brain.step(dna, st_c, cues[:, i], learn=False, mode="full")
                valid_m = modes[:, i]  # [B, M, 32]
                midpoint = valid_m.mean(dim=1)  # [B, 32]
                midpoint = midpoint / (torch.norm(midpoint, dim=-1, keepdim=True) + 1e-8)

                # Independent random noise draws (strictly unbiased, NO antithetic coupling!)
                chosen_modes = np.zeros((B, n_draws), dtype=np.int64)
                for d in range(n_draws):
                    xo, _, g_tr, _ = brain.settle_and_emit(
                        dna, st_c, K_denoise=K, sigma_max=sigma_max, rng=rng_g
                    )
                    if K > 1:
                        for gs in g_tr[:-1]:
                            silent_g_max = max(silent_g_max, float(gs.max().item()))
                    emit_g_l.append(float(g_tr[-1].mean().item()))

                    xo_n = xo / (torch.norm(xo, dim=-1, keepdim=True) + 1e-8)
                    # Cosine to each valid mode [B, M]
                    sims_valid = torch.einsum("bd,bmd->bm", xo_n, valid_m)
                    best_cos, best_m = sims_valid.max(dim=-1)  # [B]
                    mid_cos = (xo_n * midpoint).sum(dim=-1)    # [B]

                    nearest_cos_l.append(float(best_cos.mean().item()))
                    midpoint_cos_l.append(float(mid_cos.mean().item()))
                    margin_l.append(float((best_cos - mid_cos).mean().item()))

                    # Valid-mode Top-1 retrieval against ALL n_cues * M codebook modes
                    sims_all = torch.einsum("bd,bkd->bk", xo_n, all_modes)
                    pred_idx = sims_all.argmax(dim=-1)  # [B]
                    is_valid = (pred_idx >= i * M) & (pred_idx < (i + 1) * M)
                    valid_hit_l.append(float(is_valid.float().mean().item()))
                    # Sharp mode hit: retrieved a valid mode AND closer to that mode than the blurry midpoint!
                    sharp_hit_l.append(float((is_valid & (best_cos > mid_cos + 0.05)).float().mean().item()))
                    chosen_modes[:, d] = best_m.cpu().numpy()

                # Mode diversity & coverage across independent draws
                for b_idx in range(B):
                    counts = np.bincount(chosen_modes[b_idx], minlength=M).astype(np.float64)
                    probs = counts / counts.sum()
                    p_nz = probs[probs > 0]
                    ent = -float((p_nz * np.log(p_nz)).sum()) / math.log(float(M))
                    ent_l.append(ent)
                    cov_l.append(float((counts > 0).mean()))

            res_by_K[str(K)].append({
                "seed": sd,
                "nearest_mode_cos": float(np.mean(nearest_cos_l)),
                "midpoint_cos": float(np.mean(midpoint_cos_l)),
                "sharpness_margin": float(np.mean(margin_l)),
                "valid_mode_top1": float(np.mean(valid_hit_l)),
                "sharp_mode_hit": float(np.mean(sharp_hit_l)),
                "mode_entropy_norm": float(np.mean(ent_l)),
                "mode_coverage": float(np.mean(cov_l)),
                "max_silent_g": silent_g_max,
                "mean_emit_g": float(np.mean(emit_g_l)),
            })

    print(f"\n  --- Gate 4 ({label}, M={n_modes} valid modes) ---")
    out = {}
    for K in K_list:
        rows = res_by_K[str(K)]
        keys = [k for k in rows[0].keys() if k != "seed"]
        s = {k: agg_stats([r[k] for r in rows]) for k in keys}
        out[f"K={K}"] = {"summary": s, "per_seed": rows}
        print(
            f"    K={K}: near_cos={s['nearest_mode_cos']['mean']:+.3f}±{s['nearest_mode_cos']['std']:.3f} | "
            f"mid_cos={s['midpoint_cos']['mean']:+.3f} | margin={s['sharpness_margin']['mean']:+.3f} | "
            f"sharp_hit={s['sharp_mode_hit']['mean']*100:5.1f}% | "
            f"entropy={s['mode_entropy_norm']['mean']:.3f} cov={s['mode_coverage']['mean']*100:5.1f}% | "
            f"max_sil_g={s['max_silent_g']['mean']:.6f} emit_g={s['mean_emit_g']['mean']:.3f}"
        )
    return out


@torch.no_grad()
def eval_gate4_noisy_recall(device: torch.device) -> Dict:
    """
    Test 4c: Hard Noisy-Cue Continuous Recall with Silent Iterative Settling (K = 1 -> 2 -> 4 -> 8).
    Stream clean pairs (c_i -> y_i) with learn=True, denoise_learn=True, wipe activations,
    then query with heavily corrupted cues (50% additive noise) -> test whether silent
    bidirectional settling K = 1 -> 2 -> 4 -> 8 sharpens continuous prediction!
    """
    brain = ContinuousBrain(dims=[32, 128, 128], block_size=16, device=device)
    K_list = (1, 2, 4, 8)
    res_by_K = {str(K): [] for K in K_list}

    for sd in SEEDS:
        dna = load_dna_for("full", sd, device)
        rng = np.random.default_rng(95000 + sd)
        ep = make_continual_episode(batch_size=16, dim=32, n_pairs_a=6, n_pairs_b=0, reps_a=4, reps_b=0, rng=rng)
        sa = torch.from_numpy(ep["stream_a"]).to(device)
        ca = torch.from_numpy(ep["cue_a"]).to(device)
        va = torch.from_numpy(ep["val_a"]).to(device)

        rng_g = torch.Generator(device="cpu")
        rng_g.manual_seed(sd + 8100)
        st = brain.init_state(16, seed=sd + 6000)
        for t, dl in enumerate(ep["learn_a"]):
            st, _, _, _ = brain.step(dna, st, sa[:, t], learn=dl, denoise_learn=dl, mode="full", rng=rng_g)
        wiped = st.wipe_activations()

        # Corrupt cues with 50% Gaussian noise
        noise = torch.from_numpy(rng.standard_normal(ca.shape).astype(np.float32)).to(device)
        noise = noise / (torch.norm(noise, dim=-1, keepdim=True) + 1e-8)
        ca_noisy = 0.70 * ca + 0.714 * noise

        for K in K_list:
            cos_l, top1_l = [], []
            sil_max = 0.0
            for i in range(ca.shape[1]):
                sti = wiped.clone()
                sti, _, _, _ = brain.step(dna, sti, ca_noisy[:, i], learn=False, mode="full")
                xo, _, g_tr, _ = brain.settle_and_emit(dna, sti, K_denoise=K, sigma_max=0.25, rng=rng_g)
                if K > 1:
                    sil_max = max(sil_max, max(float(g.max().item()) for g in g_tr[:-1]))
                cos_l.append(float(cos_sim_vec(xo, va[:, i]).mean().item()))
                xo_n = xo / (torch.norm(xo, dim=-1, keepdim=True) + 1e-8)
                top1_l.append(float((torch.einsum("bd,bkd->bk", xo_n, va).argmax(dim=-1) == i).float().mean().item()))
            res_by_K[str(K)].append({
                "seed": sd,
                "cosine": float(np.mean(cos_l)),
                "top1_acc": float(np.mean(top1_l)),
                "max_silent_g": sil_max,
            })

    print("\n  --- Gate 4c (Hard Noisy-Cue Continuous Recall, K = 1 -> 2 -> 4 -> 8) ---")
    out = {}
    for K in K_list:
        rows = res_by_K[str(K)]
        keys = [k for k in rows[0].keys() if k != "seed"]
        s = {k: agg_stats([r[k] for r in rows]) for k in keys}
        out[f"K={K}"] = {"summary": s, "per_seed": rows}
        print(
            f"    K={K}: cos={s['cosine']['mean']:+.3f}±{s['cosine']['std']:.3f} | "
            f"top1={s['top1_acc']['mean']*100:5.1f}% | max_sil_g={s['max_silent_g']['mean']:.6f}"
        )
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    corpus = WikiCorpus()
    periph = ContinuousVectorPeripheral.build_or_load_wiki_ppmi_svd(dim=32)

    delta_cfg_path = RES_DIR / "delta_tuning.json"
    if delta_cfg_path.exists():
        delta_lr = float(json.loads(delta_cfg_path.read_text())["best_delta_lr"])
    else:
        delta_lr = 3.0
    print(f"=== Phase 3 Blind Audit (strict torch.no_grad(), device={device}, delta_lr={delta_lr}) ===")

    g1 = eval_gate1(corpus, periph, delta_lr, device)
    g2 = eval_gate2(delta_lr, device)
    g3 = eval_gate3(corpus, periph, device)
    g4 = {
        "multimodal_concepts_2way": _run_diffusion_benchmark(
            make_multimodal_branching_episode, n_modes=2, label="concept_2way", device=device, sigma_max=0.35
        ),
        "multimodal_concepts_2way_high_temp": _run_diffusion_benchmark(
            make_multimodal_branching_episode, n_modes=2, label="concept_2way_hiT", device=device, sigma_max=0.60
        ),
        "multimodal_concepts_4way": _run_diffusion_benchmark(
            make_multimodal_branching_episode, n_modes=4, label="concept_4way", device=device, sigma_max=0.35
        ),
        "acoustic_formants_2way": _run_diffusion_benchmark(
            make_acoustic_formant_branching_episode, n_modes=2, label="acoustic_2way", device=device, sigma_max=0.35
        ),
        "noisy_cue_recall": eval_gate4_noisy_recall(device),
    }

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    dna_sample = DigitalDNA(seed=101)
    summary = {
        "dna_floats": dna_sample.num_floats(),
        "dna_bytes": dna_sample.num_bytes(),
        "seeds": SEEDS,
        "tuned_delta_lr": delta_lr,
        "peak_eval_vram_mb": peak_mb,
        "elapsed_sec": time.time() - t0,
        "gate1_online_language": g1,
        "gate2_continual_anti_forgetting": g2,
        "gate3_zero_retrain_scaling": g3,
        "gate4_predictive_diffusion": g4,
    }
    out_path = RES_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[PASS] Blind audit saved to {out_path} in {time.time()-t0:.1f}s (Peak VRAM: {peak_mb:.1f} MB)")


if __name__ == "__main__":
    main()
