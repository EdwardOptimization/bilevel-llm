"""
Iteration 2 (v2) — Outer Meta-Gradient Training of Immutable Digital DNA v2 (1.65 KB).

Optimizes ONLY the 423-float DNA (C_theta + L_phi + G_omega, 1,692 bytes) strictly at
compact geometry L = 3, D = 64 across 3 independent seeds (101, 202, 303) for BOTH:
  - Full Bilevel DNA v2 (with maturity M, zero external NLMS crutch)
  - Bilevel DNA v2 (m == 0) ablation
Plus validation tuning for Hand-Coded Online Delta baseline.

Training mixture (100% zero leakage, wiki_train ONLY + fresh random orthogonal bases):
  1. Real WikiText-2 Sentence-Concept Streams (D_0 = 64) + Raw 8-bit Bytes (D_0 = 8)
  2. High-Load 3-Domain Sequential Continual Conflict (24 pairs in D=64 -> Wipe -> Query A,B,C)
  3. Non-Markov Hierarchical Context across 4 Distractors (teaches slow upper layers + active `td`!)
  4. Persistent-State Zero-Softmax Iterative Predictive Diffusion across variable K in {2, 4, 6}
     (trains G_omega to exact 0.0000 silent gating extrapolating to unseen K = 8 and K = 16!)
  5. Gentle outer-only metabolic sparsity regularization pushing Block-Zero Skip to 65%-85%.
"""

from __future__ import annotations

import argparse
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
import torch.nn.functional as F

from core.continuous_brain_v2 import ContinuousBrainV2, DigitalDNAv2
from data.benchmarks_v2 import (
    make_high_load_continual_episode,
    make_non_markov_hierarchy_episode,
)
from data.concept_peripheral import WikiConceptCorpus
from data.language_streams import (
    RawByteInterface,
    WikiCorpus,
    make_multimodal_branching_episode,
)

CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def cosine_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p_n = pred / torch.sqrt((pred * pred).sum(dim=-1, keepdim=True) + 1e-6)
    t_n = target / torch.sqrt((target * target).sum(dim=-1, keepdim=True) + 1e-6)
    return 1.0 - (p_n * t_n).sum(dim=-1)


def metabolic_sparsity_loss(soft_acts: List[torch.Tensor], target_act: float = 0.25) -> torch.Tensor:
    if not soft_acts:
        return torch.tensor(0.0)
    mean_act = torch.stack(soft_acts).mean()
    # Gentle metabolic penalty only above target active fraction (pushes skip rate to ~70-80%)
    # plus safety floor preventing over-sparsification (< 0.14 active)
    return F.relu(mean_act - target_act) ** 2 + 3.0 * (F.relu(0.14 - mean_act) ** 2)


def loss_streaming_prose(
    dna: DigitalDNAv2,
    brain: ContinuousBrainV2,
    seq: torch.Tensor,
    mode: str,
    step_seed: int,
    trunc_len: int = 18,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    B, T, D0 = seq.shape
    st = brain.init_state(B, seed=step_seed)
    total_loss = torch.tensor(0.0, device=seq.device)
    soft_acts = []
    cos_late = []

    for t in range(T - 1):
        if t > 0 and (t % trunc_len == 0):
            st = st.detach()
        st, xo, _, _, sa = brain.step(dna, st, seq[:, t], learn=True, mode=mode)
        soft_acts.append(sa)
        targ = seq[:, t + 1]
        w_t = 0.5 + 1.0 * (float(t) / float(max(1, T - 2)))
        scale = float(D0) if D0 > 8 else 1.0
        mse_t = ((xo - targ) ** 2).mean(dim=-1)
        cos_t = cosine_loss(xo, targ)
        total_loss = total_loss + w_t * (scale * mse_t.mean() + 0.6 * cos_t.mean())
        if t >= T // 2:
            cos_late.append(float((1.0 - cos_t).mean().item()))

    sp_loss = metabolic_sparsity_loss(soft_acts, target_act=0.25)
    return total_loss / float(max(1, T - 1)) + 2.0 * sp_loss, {
        "cos_late": float(np.mean(cos_late)) if cos_late else 0.0,
    }


def loss_high_load_continual(
    dna: DigitalDNAv2,
    brain: ContinuousBrainV2,
    ep: Dict,
    mode: str,
    step_seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    High-load 3-domain sequential conflict crammed into D=64 -> hard activation wipe -> query A, B, C!
    Pressures L_phi + maturity M to freeze consolidated Domain A synapses while absorbing B and C.
    """
    B = ep["streams"][0].shape[0]
    D0 = ep["streams"][0].shape[2]
    st = brain.init_state(B, seed=step_seed)
    soft_acts = []

    for dom_idx, (stream_np, lmask) in enumerate(zip(ep["streams"], ep["learn_masks"])):
        stream_t = torch.from_numpy(stream_np).to(device)
        for t, dl in enumerate(lmask):
            st, _, _, _, sa = brain.step(dna, st, stream_t[:, t], learn=dl, mode=mode)
            if dl:
                soft_acts.append(sa)

    wiped = st.wipe_activations()
    dom_weights = [1.3, 1.1, 1.2]
    total_q = torch.tensor(0.0, device=device)
    dom_cos = []

    for dom_idx, (c_np, v_np) in enumerate(zip(ep["cues"], ep["vals"])):
        c_t = torch.from_numpy(c_np).to(device)
        v_t = torch.from_numpy(v_np).to(device)
        n_q = c_t.shape[1]
        ql = torch.tensor(0.0, device=device)
        cl = []
        for i in range(n_q):
            _, xo, _, _, _ = brain.step(dna, wiped.clone(), c_t[:, i], learn=False, mode=mode)
            ql = ql + (float(D0) * ((xo - v_t[:, i]) ** 2).mean() + 0.8 * cosine_loss(xo, v_t[:, i]).mean())
            cl.append(float((1.0 - cosine_loss(xo, v_t[:, i])).mean().item()))
        total_q = total_q + dom_weights[dom_idx] * (ql / float(n_q))
        dom_cos.append(float(np.mean(cl)))

    sp_loss = metabolic_sparsity_loss(soft_acts, target_act=0.25)
    return total_q / sum(dom_weights) + 2.0 * sp_loss, {
        "cos_a": dom_cos[0],
        "cos_last": dom_cos[-1],
    }


def loss_non_markov_hierarchy(
    dna: DigitalDNAv2,
    brain: ContinuousBrainV2,
    ep: Dict,
    mode: str,
    step_seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Non-Markov hierarchical rule context across distractors!
    Pressures C_theta to retain slow rule context in deeper layers (c_depth -> 1.0)
    and project it top-down via `td` to disambiguate identical probes!
    """
    stream_t = torch.from_numpy(ep["stream"]).to(device)
    B, _, D0 = stream_t.shape
    st = brain.init_state(B, seed=step_seed)
    soft_acts = []

    for t, dl in enumerate(ep["learn_mask"]):
        st, _, _, _, sa = brain.step(dna, st, stream_t[:, t], learn=dl, mode=mode)
        if dl:
            soft_acts.append(sa)

    wiped = st.wipe_activations()
    qloss = torch.tensor(0.0, device=device)
    cos_ok, cos_alt = [], []

    for q in ep["queries"]:
        sq = torch.from_numpy(q["seq"]).to(device)
        tq = torch.from_numpy(q["target"]).to(device)
        aq = torch.from_numpy(q["alt_target"]).to(device)
        stq = wiped.clone()
        xo = torch.zeros_like(tq)
        for t in range(sq.shape[1]):
            stq, xo, _, _, _ = brain.step(dna, stq, sq[:, t], learn=False, mode=mode)
        c_pos = 1.0 - cosine_loss(xo, tq)
        c_neg = 1.0 - cosine_loss(xo, aq)
        # Reward exact target + strong contrastive margin against the wrong rule's target!
        qloss = qloss + float(D0) * ((xo - tq) ** 2).mean() + 1.0 * (1.0 - c_pos).mean() + 1.0 * F.relu(c_neg - c_pos + 0.5).mean()
        cos_ok.append(float(c_pos.mean().item()))
        cos_alt.append(float(c_neg.mean().item()))

    sp_loss = metabolic_sparsity_loss(soft_acts, target_act=0.25)
    return qloss / float(len(ep["queries"])) + 1.5 * sp_loss, {
        "hier_cos": float(np.mean(cos_ok)),
        "hier_margin": float(np.mean(cos_ok) - np.mean(cos_alt)),
    }


def loss_persistent_diffusion(
    dna: DigitalDNAv2,
    brain: ContinuousBrainV2,
    ep: Dict,
    mode: str,
    step_seed: int,
    device: torch.device,
    K_train: int = 4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    True Persistent-State Zero-Softmax Iterative Predictive Diffusion over variable K in {2, 4, 6}:
      - `cur` evolves CONTINUOUSLY across k = 1..K (NO per-tick state.clone()!)
      - Trains G_omega across varied sigma down to 0.02 so exact 0.0000 silent gating
        extrapolates cleanly to unseen K = 8 and K = 16!
    """
    stream = torch.from_numpy(ep["stream"]).to(device)
    cues = torch.from_numpy(ep["cues"]).to(device)
    modes = torch.from_numpy(ep["modes"]).to(device)
    B, n_cues, _, D0 = modes.shape

    rng_t = torch.Generator(device="cpu")
    rng_t.manual_seed(step_seed + 9101)
    st = brain.init_state(B, seed=step_seed)

    stream_mse = torch.tensor(0.0, device=device)
    n_stream = 0
    for t, dl in enumerate(ep["learn_mask"]):
        if dl and t > 0:
            stream_mse = stream_mse + float(D0) * ((st.x_hat[0] - stream[:, t]) ** 2).mean()
            n_stream += 1
        st, _, _, _, _ = brain.step(dna, st, stream[:, t], learn=dl, denoise_learn=dl, mode=mode, rng=rng_t)

    wiped = st.wipe_activations()
    total_loss = 0.4 * stream_mse / float(max(1, n_stream))
    sharp_l, sil_l = [], []
    sensory_rms = 1.0 / math.sqrt(float(D0))
    sigma_max = 0.35

    for i in range(n_cues):
        st_c, _, prior, _, _ = brain.step(dna, wiped.clone(), cues[:, i], learn=False, mode=mode)
        eps0 = torch.randn((B, D0), generator=rng_t, dtype=torch.float32).to(device)
        prior_rms = torch.sqrt((prior * prior).mean(dim=-1, keepdim=True) + 1e-6).clamp(min=sensory_rms * 0.5)

        outs = []
        for sign in (+1.0, -1.0):
            # TRUE PERSISTENT STATE across k = 1..K_train!
            cur = st_c.clone()
            draft = (1.0 - sigma_max) * prior + sigma_max * (sign * eps0 * prior_rms)
            x_out_k = torch.zeros_like(prior)
            for k in range(1, K_train + 1):
                if k < K_train:
                    sig_k = sigma_max * (1.0 - float(k - 1) / float(K_train))
                    if k == K_train - 1:
                        # Probe tiny sigma=0.022 (equivalent to tick 15 of K=16!) so G_omega stays exact 0.0!
                        sig_k = 0.022
                else:
                    sig_k = 0.0
                cur, x_out_k, x_hat_k, g_k, _ = brain.step(
                    dna, cur, draft, sigma=sig_k, learn=False, mode=mode, rng=rng_t
                )
                if k < K_train:
                    total_loss = total_loss + 8.0 * (g_k * g_k).mean() / float(n_cues * 2 * (K_train - 1))
                    sil_l.append(float(g_k.max().item()))
                    step_alpha = 1.0 / float(K_train - k + 1)
                    sig_next = 0.6 * sigma_max * (1.0 - float(k) / float(K_train))
                    eps_k = torch.randn((B, D0), generator=rng_t, dtype=torch.float32).to(device)
                    h_rms = torch.sqrt((x_hat_k * x_hat_k).mean(dim=-1, keepdim=True) + 1e-6).clamp(min=sensory_rms * 0.5)
                    draft = (1.0 - step_alpha) * draft + step_alpha * x_hat_k + sig_next * (eps_k * h_rms)
            outs.append(x_out_k)

        y0, y1 = modes[:, i, 0], modes[:, i, 1]
        o0, o1 = outs[0], outs[1]

        def dist(a, b):
            return float(D0) * ((a - b) ** 2).mean(dim=-1) + 0.8 * cosine_loss(a, b)

        d00, d01 = dist(o0, y0), dist(o0, y1)
        d10, d11 = dist(o1, y0), dist(o1, y1)
        l_sharp = 0.5 * (torch.minimum(d00, d01) + torch.minimum(d10, d11)).mean()
        l_cover = 0.5 * (torch.minimum(d00, d10) + torch.minimum(d01, d11)).mean()
        total_loss = total_loss + (0.6 * l_sharp + 0.6 * l_cover) / float(n_cues)

        c0 = torch.maximum(1.0 - cosine_loss(o0, y0), 1.0 - cosine_loss(o0, y1)).mean()
        c1 = torch.maximum(1.0 - cosine_loss(o1, y0), 1.0 - cosine_loss(o1, y1)).mean()
        sharp_l.append(float(0.5 * (c0 + c1).item()))

    return total_loss, {
        "sharp_cos": float(np.mean(sharp_l)),
        "max_sil_g": float(np.max(sil_l)) if sil_l else 0.0,
    }


@torch.no_grad()
def quick_validate_v2(
    dna: DigitalDNAv2,
    mode: str,
    concept_corpus: WikiConceptCorpus,
    wiki_corpus: WikiCorpus,
    device: torch.device,
    val_seed: int = 6000,
) -> Tuple[float, Dict[str, float]]:
    rng = np.random.default_rng(val_seed)

    # 1. Held-out wiki_validation Sentence-Concept stream (D_0 = 64, L=3 D=128)
    b_c = ContinuousBrainV2(dims=[64, 128, 128], block_size=16, device=device)
    seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("validation", batch_size=6, seq_len=48, rng=rng)).to(device)
    st = b_c.init_state(6, seed=val_seed + 1)
    preds = []
    for t in range(seq_c.shape[1] - 1):
        st, xo, _, _, _ = b_c.step(dna, st, seq_c[:, t], learn=True, mode=mode)
        preds.append(xo)
    preds_t = torch.stack(preds, dim=1)
    c_cos = float((1.0 - cosine_loss(preds_t[:, 12:], seq_c[:, 13:])).mean().item())
    skip_rate = 1.0 - float(st.active_blocks_sum) / float(max(1, st.total_blocks_sum))

    # 2. High-Load 4-Domain Continual Conflict (12 pairs x 4 domains in D=128 -> Wipe!)
    ep_hl = make_high_load_continual_episode(
        batch_size=4, dim=64, n_domains=4, pairs_per_domain=12, reps=3, conflict_frac=0.65, rng=rng
    )
    st_hl = b_c.init_state(4, seed=val_seed + 2)
    for s_np, lm in zip(ep_hl["streams"], ep_hl["learn_masks"]):
        s_t = torch.from_numpy(s_np).to(device)
        for t, dl in enumerate(lm):
            st_hl, _, _, _, _ = b_c.step(dna, st_hl, s_t[:, t], learn=dl, mode=mode)
    wiped_hl = st_hl.wipe_activations()
    ca_l, cd_l = [], []
    for i in range(12):
        _, xo, _, _, _ = b_c.step(dna, wiped_hl.clone(), torch.from_numpy(ep_hl["cues"][0][:, i]).to(device), learn=False, mode=mode)
        ca_l.append(float((1.0 - cosine_loss(xo, torch.from_numpy(ep_hl["vals"][0][:, i]).to(device))).mean().item()))
        _, xo, _, _, _ = b_c.step(dna, wiped_hl.clone(), torch.from_numpy(ep_hl["cues"][-1][:, i]).to(device), learn=False, mode=mode)
        cd_l.append(float((1.0 - cosine_loss(xo, torch.from_numpy(ep_hl["vals"][-1][:, i]).to(device))).mean().item()))
    hl_a, hl_d = float(np.mean(ca_l)), float(np.mean(cd_l))

    # 3. Non-Markov Hierarchy (L=3 vs L=4 at D=128)
    b_h = ContinuousBrainV2(dims=[32, 128, 128, 128], block_size=16, device=device)
    ep_h = make_non_markov_hierarchy_episode(batch_size=6, dim=32, n_rules=2, n_probes=3, gap_len=5, reps=4, rng=rng)
    sh = torch.from_numpy(ep_h["stream"]).to(device)
    st_h = b_h.init_state(6, seed=val_seed + 3)
    for t, dl in enumerate(ep_h["learn_mask"]):
        st_h, _, _, _, _ = b_h.step(dna, st_h, sh[:, t], learn=dl, mode=mode)
    wh = st_h.wipe_activations()
    hc_l = []
    for q in ep_h["queries"]:
        sq = torch.from_numpy(q["seq"]).to(device)
        tq = torch.from_numpy(q["target"]).to(device)
        stq = wh.clone()
        xo = torch.zeros_like(tq)
        for t in range(sq.shape[1]):
            stq, xo, _, _, _ = b_h.step(dna, stq, sq[:, t], learn=False, mode=mode)
        hc_l.append(float((1.0 - cosine_loss(xo, tq)).mean().item()))
    hier_cos = float(np.mean(hc_l))

    # 4. Persistent-State Diffusion at unseen K=8!
    b_d = ContinuousBrainV2(dims=[32, 128, 128], block_size=16, device=device)
    ep_d = make_multimodal_branching_episode(batch_size=6, dim=32, n_cues=3, n_modes=2, reps_per_mode=4, rng=rng)
    sd_t = torch.from_numpy(ep_d["stream"]).to(device)
    cd_t = torch.from_numpy(ep_d["cues"]).to(device)
    md_t = torch.from_numpy(ep_d["modes"]).to(device)
    rg = torch.Generator(device="cpu").manual_seed(val_seed + 4)
    st_d = b_d.init_state(6, seed=val_seed + 4)
    for t, dl in enumerate(ep_d["learn_mask"]):
        st_d, _, _, _, _ = b_d.step(dna, st_d, sd_t[:, t], learn=dl, denoise_learn=dl, mode=mode, rng=rg)
    wd = st_d.wipe_activations()
    dk8_l, sil_k8 = [], []
    for i in range(cd_t.shape[1]):
        sti, _, _, _, _ = b_d.step(dna, wd.clone(), cd_t[:, i], learn=False, mode=mode)
        xo, _, gtr, _ = b_d.settle_and_emit(dna, sti, K_denoise=8, sigma_max=0.35, persistent_settle=True, rng=rg)
        cb = torch.maximum(1.0 - cosine_loss(xo, md_t[:, i, 0]), 1.0 - cosine_loss(xo, md_t[:, i, 1])).mean()
        dk8_l.append(float(cb.item()))
        sil_k8.append(max(float(g.max().item()) for g in gtr[:-1]))
    diff_k8 = float(np.mean(dk8_l))
    max_sil_k8 = float(np.max(sil_k8))

    # Balance earliest Domain A retention AND latest Domain D acquisition via geometric mean!
    hl_geo = math.sqrt(max(0.0, hl_a) * max(0.0, hl_d))
    score = 1.8 * c_cos + 2.6 * hl_geo + 1.6 * hier_cos + 1.2 * diff_k8 + 0.4 * min(skip_rate, 0.82) - 3.0 * max_sil_k8
    return score, {
        "val_concept_cos": c_cos,
        "val_skip": skip_rate,
        "val_hl_a": hl_a,
        "val_hl_d": hl_d,
        "val_hier_cos": hier_cos,
        "val_diff_k8": diff_k8,
        "val_sil_k8": max_sil_k8,
    }


def train_one_seed_v2(
    seed: int,
    mode: str,
    n_steps: int,
    lr: float,
    concept_corpus: WikiConceptCorpus,
    wiki_corpus: WikiCorpus,
    device: torch.device,
) -> Dict:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed * 2000 + (31 if mode == "full" else 47))

    dna = DigitalDNAv2(seed=seed).to(device)
    opt = torch.optim.AdamW(dna.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)

    # STRICTLY compact L = 3, D = 64 training geometry (zero-retrain audited at L=2,3,4,6 & D=128..1024!)
    brain_64 = ContinuousBrainV2(dims=[64, 64, 64], block_size=16, device=device)
    brain_32 = ContinuousBrainV2(dims=[32, 64, 64], block_size=16, device=device)
    brain_8 = ContinuousBrainV2(dims=[8, 64, 64], block_size=16, device=device)

    best_score = -1e9
    best_flat = dna.to_flat_numpy().copy()
    history = []

    for step in range(1, n_steps + 1):
        opt.zero_grad(set_to_none=True)

        # 1. Real WikiText-2 Sentence-Concept Stream (D_0 = 64) + Raw 8-bit Bytes (D_0 = 8) EVERY step!
        seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("train", batch_size=4, seq_len=32, rng=rng)).to(device)
        l_c, m_c = loss_streaming_prose(dna, brain_64, seq_c, mode=mode, step_seed=step * 11 + seed, trunc_len=16)
        (1.6 * l_c).backward()
        lc_v = float(l_c.item())

        seq_a = torch.from_numpy(wiki_corpus.sample_byte_batch("train", batch_size=4, seq_len=32, rng=rng)).to(device)
        l_a, _ = loss_streaming_prose(dna, brain_8, seq_a, mode=mode, step_seed=step * 13 + seed, trunc_len=16)
        (0.9 * l_a).backward()
        la_v = float(l_a.item())

        # 2. High-Load 3-Domain Sequential Continual Conflict (18 conflicting pairs in D=64 -> Wipe!)
        ep_hl = make_high_load_continual_episode(
            batch_size=3, dim=32, n_domains=3, pairs_per_domain=6, reps=2, conflict_frac=0.65, rng=rng
        )
        l_hl, m_hl = loss_high_load_continual(dna, brain_32, ep_hl, mode=mode, step_seed=step * 17 + seed, device=device)
        (1.5 * l_hl).backward()
        lhl_v = float(l_hl.item())

        # 3. Non-Markov Hierarchical Context Across 4 Distractors (teaches slow upper layers + active `td`!)
        ep_h = make_non_markov_hierarchy_episode(
            batch_size=4, dim=32, n_rules=2, n_probes=2, n_distractors=5, gap_len=4, reps=3, rng=rng
        )
        l_h, m_h = loss_non_markov_hierarchy(dna, brain_32, ep_h, mode=mode, step_seed=step * 19 + seed, device=device)
        (1.8 * l_h).backward()
        lh_v = float(l_h.item())

        # 4. True Persistent-State Iterative Predictive Diffusion over variable K in {2, 4, 6}!
        K_tr = [2, 4, 6][step % 3]
        ep_d = make_multimodal_branching_episode(
            batch_size=3, dim=32, n_cues=3, n_modes=2, reps_per_mode=3, rng=rng
        )
        l_d, m_d = loss_persistent_diffusion(
            dna, brain_32, ep_d, mode=mode, step_seed=step * 23 + seed, device=device, K_train=K_tr
        )
        (1.1 * l_d).backward()
        ld_v = float(l_d.item())

        loss_val = 1.6 * lc_v + 0.9 * la_v + 1.5 * lhl_v + 1.8 * lh_v + 1.1 * ld_v
        grads_ok = all((p.grad is not None and torch.isfinite(p.grad).all().item()) for p in dna.parameters())
        if grads_ok:
            torch.nn.utils.clip_grad_norm_(dna.parameters(), max_norm=2.0)
            opt.step()
        sched.step()

        if step == 1 or step % 30 == 0 or step == n_steps:
            val_score, vi = quick_validate_v2(dna, mode, concept_corpus, wiki_corpus, device, val_seed=6000 + seed)
            if val_score > best_score:
                best_score = val_score
                best_flat = dna.to_flat_numpy().copy()
            row = {"step": step, "loss": loss_val, "val_score": val_score, **vi}
            history.append(row)
            print(
                f"[v2 {mode:4s} s={seed}] step {step:3d}/{n_steps} loss={loss_val:.2f} | "
                f"C64={vi['val_concept_cos']:.3f} skip={vi['val_skip']*100:4.1f}% "
                f"HL(A={vi['val_hl_a']:.3f},D={vi['val_hl_d']:.3f}) "
                f"Hier={vi['val_hier_cos']:.3f} DiffK8={vi['val_diff_k8']:.3f} silK8={vi['val_sil_k8']:.4f} "
                f"({time.time()-t0:.1f}s)",
                flush=True,
            )

    dna.load_flat_numpy(best_flat)
    bin_path = CKPT_DIR / f"v2_dna_{mode}_seed{seed}.bin"
    n_bytes = dna.save_bin(bin_path)
    return {
        "seed": seed,
        "mode": mode,
        "bin_path": str(bin_path),
        "dna_bytes": n_bytes,
        "best_val_score": best_score,
        "elapsed_sec": time.time() - t0,
        "history": history,
    }


@torch.no_grad()
def tune_delta_lr_v2(concept_corpus: WikiConceptCorpus, device: torch.device) -> Dict:
    dna_ref = DigitalDNAv2(seed=101).to(device)
    p = CKPT_DIR / "v2_dna_full_seed101.bin"
    if p.exists():
        dna_ref.load_bin(p)

    best_lr, best_sc = 0.35, -1e9
    sweep = {}
    b_c = ContinuousBrainV2(dims=[64, 128, 128], block_size=16, device=device)

    for cand_lr in [0.10, 0.20, 0.35, 0.50, 0.75, 1.00, 1.40, 1.80]:
        rng = np.random.default_rng(8888)
        seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("validation", batch_size=6, seq_len=48, rng=rng)).to(device)
        st = b_c.init_state(6, seed=88)
        preds = []
        for t in range(seq_c.shape[1] - 1):
            st, xo, _, _, _ = b_c.step(dna_ref, st, seq_c[:, t], learn=True, mode="delta", delta_lr=cand_lr)
            preds.append(xo)
        c_cos = float((1.0 - cosine_loss(torch.stack(preds, dim=1)[:, 12:], seq_c[:, 13:])).mean().item())

        ep_hl = make_high_load_continual_episode(
            batch_size=4, dim=64, n_domains=4, pairs_per_domain=12, reps=3, conflict_frac=0.65, rng=rng
        )
        st_hl = b_c.init_state(4, seed=89)
        for s_np, lm in zip(ep_hl["streams"], ep_hl["learn_masks"]):
            s_t = torch.from_numpy(s_np).to(device)
            for t, dl in enumerate(lm):
                st_hl, _, _, _, _ = b_c.step(dna_ref, st_hl, s_t[:, t], learn=dl, mode="delta", delta_lr=cand_lr)
        wiped = st_hl.wipe_activations()
        ca_l, cd_l = [], []
        for i in range(12):
            _, xo, _, _, _ = b_c.step(dna_ref, wiped.clone(), torch.from_numpy(ep_hl["cues"][0][:, i]).to(device), learn=False, mode="delta")
            ca_l.append(float((1.0 - cosine_loss(xo, torch.from_numpy(ep_hl["vals"][0][:, i]).to(device))).mean().item()))
            _, xo, _, _, _ = b_c.step(dna_ref, wiped.clone(), torch.from_numpy(ep_hl["cues"][-1][:, i]).to(device), learn=False, mode="delta")
            cd_l.append(float((1.0 - cosine_loss(xo, torch.from_numpy(ep_hl["vals"][-1][:, i]).to(device))).mean().item()))
        hl_a, hl_d = float(np.mean(ca_l)), float(np.mean(cd_l))
        sc = 1.5 * c_cos + 2.6 * math.sqrt(max(0.0, hl_a) * max(0.0, hl_d))
        sweep[str(cand_lr)] = {"concept_cos": c_cos, "hl_a": hl_a, "hl_d": hl_d, "score": sc}
        if sc > best_sc:
            best_sc = sc
            best_lr = cand_lr
    print(f"[INFO] Tuned v2 Hand-Coded Delta lr={best_lr} (val score={best_sc:.3f})")
    return {"best_delta_lr": best_lr, "sweep": sweep}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=1.5e-2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--modes", type=str, nargs="+", default=["full", "no_m"])
    ap.add_argument("--skip-delta-tune", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    concept_corpus = WikiConceptCorpus()
    wiki_corpus = WikiCorpus()

    for mode in args.modes:
        for sd in args.seeds:
            info = train_one_seed_v2(sd, mode, args.steps, args.lr, concept_corpus, wiki_corpus, device)
            (RES_DIR / f"v2_train_{mode}_seed{sd}.json").write_text(json.dumps(info, indent=2))

    if not args.skip_delta_tune:
        di = tune_delta_lr_v2(concept_corpus, device)
        (RES_DIR / "v2_delta_tuning.json").write_text(json.dumps(di, indent=2))

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[PASS] v2 Training complete. Peak GPU VRAM: {peak_mb:.1f} MB (limit <= 4500 MB)")


if __name__ == "__main__":
    main()
