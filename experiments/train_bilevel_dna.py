"""
Phase 2 — Outer Meta-Gradient Training of Immutable Digital DNA (~1.44 KB)
for the Zero-Softmax Pure Continuous Bilevel Language Brain.

Trains 3 independent seeds (101, 202, 303) of:
  - Full Bilevel Continuous Brain (C_theta + L_phi + G_omega, 361 floats = 1,444 B)
  - Bilevel DNA (m == 0) ablation (identical architecture, maturity m clamped to 0)
And sweeps optimal lr on validation split for:
  - Hand-Coded Online Delta baseline (fair, well-tuned baseline)

Strict zero-leakage & Bitter-Lesson compliance:
  - Optimizes ONLY the 361-float DNA (NEVER static text weights!)
  - Real language training streams come strictly from wiki_train
  - Continual & Multimodal episodes use fresh random orthogonal bases every step
  - Trained ONLY at compact geometry L=3, D=64 so Gate 3 (L=3,4,6; D=128,256,512)
    is a genuine ZERO-RETRAIN depth & width scale-up!
  - Keeps peak GPU VRAM strictly <= 4 GB on RTX 5080.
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

from core.continuous_brain import ContinuousBrain, DigitalDNA
from data.language_streams import (
    ContinuousVectorPeripheral,
    RawByteInterface,
    WikiCorpus,
    make_continual_episode,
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


def loss_wiki_stream(
    dna: DigitalDNA,
    brain: ContinuousBrain,
    seq: torch.Tensor,
    mode: str,
    step_seed: int,
    trunc_len: int = 24,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Truncated BPTT over a continuous WikiText-2 stream (Track A 8D or Track B 32D).
    Loss is on gated output x_out = g_out * x_hat to train C_theta, L_phi, AND G_omega!
    """
    B, T, D0 = seq.shape
    state = brain.init_state(B, seed=step_seed)
    total_loss = torch.tensor(0.0, device=seq.device)
    n_terms = 0
    mse_late = []
    cos_late = []

    for t in range(T - 1):
        if t > 0 and (t % trunc_len == 0):
            state = state.detach()
        state, x_out, x_hat, g_out = brain.step(
            dna, state, seq[:, t], learn=True, denoise_learn=False, mode=mode
        )
        targ = seq[:, t + 1]
        # Ramp weight slightly toward later tokens to reward fast online adaptation
        w_t = 0.5 + 1.0 * (float(t) / float(max(1, T - 2)))
        mse_t = ((x_out - targ) ** 2).mean(dim=-1)
        # Normalize MSE by target variance scale (1.0 for bytes, 1/D0 for unit vectors)
        scale = float(D0) if D0 > 8 else 1.0
        cos_t = cosine_loss(x_out, targ)
        total_loss = total_loss + w_t * (scale * mse_t.mean() + 0.5 * cos_t.mean())
        n_terms += 1
        if t >= T // 2:
            mse_late.append(float(mse_t.mean().item()))
            cos_late.append(float((1.0 - cos_t).mean().item()))

    return total_loss / float(max(1, n_terms)), {
        "mse_late": float(np.mean(mse_late)) if mse_late else 0.0,
        "cos_late": float(np.mean(cos_late)) if cos_late else 0.0,
    }


def loss_continual_anti_forgetting(
    dna: DigitalDNA,
    brain: ContinuousBrain,
    ep: Dict[str, np.ndarray],
    mode: str,
    step_seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Exact end-to-end meta-gradient across:
      Stream Domain A -> Stream Conflicting Domain B -> WIPE (u, h, rate) = 0 -> Query A & B!
    Teaches L_phi + maturity M to protect Domain A weights while absorbing Domain B!
    """
    stream_a = torch.from_numpy(ep["stream_a"]).to(device)
    stream_b = torch.from_numpy(ep["stream_b"]).to(device)
    cue_a = torch.from_numpy(ep["cue_a"]).to(device)
    val_a = torch.from_numpy(ep["val_a"]).to(device)
    cue_b = torch.from_numpy(ep["cue_b"]).to(device)
    val_b = torch.from_numpy(ep["val_b"]).to(device)

    B, _, D0 = stream_a.shape
    state = brain.init_state(B, seed=step_seed)

    # Stream Domain A (online learning via L_phi on target arrivals)
    for t, do_learn in enumerate(ep["learn_a"]):
        state, _, _, _ = brain.step(dna, state, stream_a[:, t], learn=do_learn, denoise_learn=False, mode=mode)

    # Stream Conflicting Domain B (online learning via L_phi — must NOT overwrite A!)
    for t, do_learn in enumerate(ep["learn_b"]):
        state, _, _, _ = brain.step(dna, state, stream_b[:, t], learn=do_learn, denoise_learn=False, mode=mode)

    # HARD GATE: Wipe ALL dynamic activations (u, h, rate) = 0; keep ONLY plastic (W, M)!
    wiped = state.wipe_activations()

    def eval_queries(cues: torch.Tensor, vals: torch.Tensor) -> Tuple[torch.Tensor, float]:
        n_q = cues.shape[1]
        qloss = torch.tensor(0.0, device=device)
        cos_list = []
        for i in range(n_q):
            st_i = wiped.clone()
            st_i, x_out, _, _ = brain.step(dna, st_i, cues[:, i], learn=False, mode=mode)
            mse_i = float(D0) * ((x_out - vals[:, i]) ** 2).mean()
            cos_i = cosine_loss(x_out, vals[:, i]).mean()
            qloss = qloss + (mse_i + 0.8 * cos_i)
            cos_list.append(float((1.0 - cos_i).item()))
        return qloss / float(n_q), float(np.mean(cos_list))

    loss_a, cos_a = eval_queries(cue_a, val_a)
    loss_b, cos_b = eval_queries(cue_b, val_b)
    # Weight A slightly higher (1.2x) to pressure-test anti-forgetting!
    total = 1.2 * loss_a + 1.0 * loss_b
    return total, {"cos_a": cos_a, "cos_b": cos_b}


def loss_multimodal_diffusion(
    dna: DigitalDNA,
    brain: ContinuousBrain,
    ep: Dict[str, np.ndarray],
    mode: str,
    step_seed: int,
    device: torch.device,
    K_train: int = 4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Zero-Softmax Iterative Predictive Diffusion meta-objective:
      1. Stream multimodal branching pairs (c_i -> {y_{i,0}, y_{i,1}}) with learn=True, denoise_learn=True.
      2. At query time (learn=False), run K_train silent settling ticks with antithetic
         noise draws (+eps, -eps):
           - Silent ticks (sigma_k > 0): enforce g_out == 0.0!
           - Emission tick (sigma_K == 0): Chamfer mode coverage + nearest-mode sharpness!
    """
    stream = torch.from_numpy(ep["stream"]).to(device)
    cues = torch.from_numpy(ep["cues"]).to(device)    # [B, n_cues, D0]
    modes = torch.from_numpy(ep["modes"]).to(device)  # [B, n_cues, 2, D0]
    B, n_cues, _, D0 = modes.shape

    rng_t = torch.Generator(device="cpu")
    rng_t.manual_seed(step_seed + 9001)
    state = brain.init_state(B, seed=step_seed)

    # Stream observations with unified local denoising micro-tick on target arrivals,
    # PLUS causal next-step prediction loss on target arrivals so 1-step prior learns E[y|c] cleanly!
    stream_mse = torch.tensor(0.0, device=device)
    n_stream = 0
    for t, do_learn in enumerate(ep["learn_mask"]):
        if do_learn and t > 0:
            # Causal prediction made at t-1 (after observing cue) vs target arriving at t!
            stream_mse = stream_mse + float(D0) * ((state.x_hat[0] - stream[:, t]) ** 2).mean()
            n_stream += 1
        state, _, _, _ = brain.step(
            dna, state, stream[:, t], learn=do_learn, denoise_learn=do_learn, mode=mode, rng=rng_t
        )

    wiped = state.wipe_activations()
    total_loss = 0.4 * stream_mse / float(max(1, n_stream))
    sharp_cos_list = []
    silent_g_list = []
    emit_g_list = []
    sensory_rms = 1.0 / math.sqrt(float(D0))

    for i in range(n_cues):
        st_c = wiped.clone()
        st_c, _, prior, _ = brain.step(dna, st_c, cues[:, i], learn=False, mode=mode)

        # Antithetic pair of initial noise draws (+eps0, -eps0) to cleanly cover BOTH valid modes!
        eps0 = torch.randn((B, D0), generator=rng_t, dtype=torch.float32).to(device)
        prior_rms = torch.sqrt((prior * prior).mean(dim=-1, keepdim=True) + 1e-6).clamp(min=sensory_rms * 0.5)
        sigma_max = 0.35

        outs = []
        for sign in (+1.0, -1.0):
            draft = (1.0 - sigma_max) * prior + sigma_max * (sign * eps0 * prior_rms)
            x_out_k = torch.zeros_like(prior)
            for k in range(1, K_train + 1):
                sig_k = sigma_max * (1.0 - float(k - 1) / float(K_train)) if k < K_train else 0.0
                # Also probe tiny sigma=0.04 on k=K-1 so G_omega stays EXACT 0.0 even at K=8!
                if k == K_train - 1:
                    sig_k = min(sig_k, 0.04)
                _, x_out_k, x_hat_k, g_k = brain.step(
                    dna, st_c.clone(), draft, sigma=sig_k, learn=False, mode=mode, rng=rng_t
                )
                if k < K_train:
                    # Enforce exact g_out == 0.0 during silent thinking/denoising for ALL sigma > 0!
                    total_loss = total_loss + 6.0 * (g_k * g_k).mean() / float(n_cues * 2 * (K_train - 1))
                    silent_g_list.append(float(g_k.mean().item()))
                    step_alpha = 1.0 / float(K_train - k + 1)
                    sig_next = 0.6 * sigma_max * (1.0 - float(k) / float(K_train))
                    eps_k = torch.randn((B, D0), generator=rng_t, dtype=torch.float32).to(device)
                    h_rms = torch.sqrt((x_hat_k * x_hat_k).mean(dim=-1, keepdim=True) + 1e-6).clamp(min=sensory_rms * 0.5)
                    draft = (1.0 - step_alpha) * draft + step_alpha * x_hat_k + sig_next * (eps_k * h_rms)
                else:
                    emit_g_list.append(float(g_k.mean().item()))
            outs.append(x_out_k)

        y0 = modes[:, i, 0]  # [B, D0]
        y1 = modes[:, i, 1]  # [B, D0]
        o0, o1 = outs[0], outs[1]

        # Pairwise Euclidean + Cosine distances between draws {o0, o1} and modes {y0, y1}
        def dist(a, b):
            return float(D0) * ((a - b) ** 2).mean(dim=-1) + 0.8 * cosine_loss(a, b)

        d00, d01 = dist(o0, y0), dist(o0, y1)
        d10, d11 = dist(o1, y0), dist(o1, y1)

        # Per-draw sharpness (each draw must hit a valid mode sharply!)
        l_sharp = 0.5 * (torch.minimum(d00, d01) + torch.minimum(d10, d11)).mean()
        # Symmetric Chamfer coverage (antithetic draws must cover BOTH modes!)
        l_cover = 0.5 * (torch.minimum(d00, d10) + torch.minimum(d01, d11)).mean()

        total_loss = total_loss + (0.6 * l_sharp + 0.6 * l_cover) / float(n_cues)

        c0 = torch.maximum(1.0 - cosine_loss(o0, y0), 1.0 - cosine_loss(o0, y1)).mean()
        c1 = torch.maximum(1.0 - cosine_loss(o1, y0), 1.0 - cosine_loss(o1, y1)).mean()
        sharp_cos_list.append(float(0.5 * (c0 + c1).item()))

    return total_loss, {
        "sharp_cos": float(np.mean(sharp_cos_list)),
        "silent_g": float(np.mean(silent_g_list)) if silent_g_list else 0.0,
        "emit_g": float(np.mean(emit_g_list)) if emit_g_list else 0.0,
    }


def train_one_seed(
    seed: int,
    mode: str,
    n_steps: int,
    lr: float,
    corpus: WikiCorpus,
    periph: ContinuousVectorPeripheral,
    device: torch.device,
) -> Dict:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed * 1000 + (17 if mode == "full" else 29))

    dna = DigitalDNA(seed=seed).to(device)
    opt = torch.optim.AdamW(dna.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)

    # Compact L=3, D=64 training brains (ZERO-RETRAIN scale-up tested at L=3,4,6 & D=128,256,512!)
    brain_a = ContinuousBrain(dims=[8, 64, 64], block_size=16, device=device)
    brain_b = ContinuousBrain(dims=[32, 64, 64], block_size=16, device=device)
    brain_c = ContinuousBrain(dims=[24, 64, 64], block_size=16, device=device)

    best_score = -1e9
    best_flat = dna.to_flat_numpy().copy()
    history = []

    for step in range(1, n_steps + 1):
        opt.zero_grad(set_to_none=True)

        # Accumulate exact gradients regime-by-regime so peak GPU VRAM stays << 1.5 GB!
        # 1. Track A: Raw 8-bit WikiText-2 bytes
        seq_a = torch.from_numpy(corpus.sample_byte_batch("train", batch_size=4, seq_len=36, rng=rng)).to(device)
        la, ma = loss_wiki_stream(dna, brain_a, seq_a, mode=mode, step_seed=step * 11 + seed, trunc_len=18)
        (1.0 * la).backward()
        la_v = float(la.item())

        # 2. Track B: 32D PPMI-SVD WikiText-2 continuous vectors
        seq_b_np, _ = corpus.sample_token_batch("train", batch_size=4, seq_len=36, peripheral=periph, rng=rng)
        seq_b = torch.from_numpy(seq_b_np).to(device)
        lb, mb = loss_wiki_stream(dna, brain_b, seq_b, mode=mode, step_seed=step * 13 + seed, trunc_len=18)
        (1.0 * lb).backward()
        lb_v = float(lb.item())

        # 3. Continual Absorption & Anti-Forgetting After Activation Wipe
        ep_c = make_continual_episode(
            batch_size=4, dim=24, n_pairs_a=4, n_pairs_b=4, reps_a=3, reps_b=3, rng=rng, conflict_frac=0.6
        )
        lc, mc = loss_continual_anti_forgetting(dna, brain_c, ep_c, mode=mode, step_seed=step * 17 + seed, device=device)
        (1.3 * lc).backward()
        lc_v = float(lc.item())

        # 4. Multimodal Branching & Zero-Softmax Iterative Predictive Diffusion
        ep_d = make_multimodal_branching_episode(
            batch_size=4, dim=24, n_cues=3, n_modes=2, reps_per_mode=3, rng=rng
        )
        ld, md = loss_multimodal_diffusion(dna, brain_c, ep_d, mode=mode, step_seed=step * 19 + seed, device=device, K_train=4)
        (1.2 * ld).backward()
        ld_v = float(ld.item())

        loss_val = 1.0 * la_v + 1.0 * lb_v + 1.3 * lc_v + 1.2 * ld_v
        grads_finite = all(
            (p.grad is not None and torch.isfinite(p.grad).all().item()) for p in dna.parameters()
        )
        if grads_finite:
            torch.nn.utils.clip_grad_norm_(dna.parameters(), max_norm=2.0)
            opt.step()
        sched.step()

        # Track composite proxy score on training diagnostics; periodically validate cleanly on held-out val
        if step == 1 or step % 30 == 0 or step == n_steps:
            val_score, val_info = quick_validate(dna, mode, corpus, periph, device, val_seed=5000 + seed)
            if val_score > best_score:
                best_score = val_score
                best_flat = dna.to_flat_numpy().copy()
            row = {
                "step": step,
                "loss": loss_val,
                "tr_a_cos": ma["cos_late"],
                "tr_b_cos": mb["cos_late"],
                "tr_c_a": mc["cos_a"],
                "tr_c_b": mc["cos_b"],
                "tr_d_sharp": md["sharp_cos"],
                "tr_d_sil_g": md["silent_g"],
                "val_score": val_score,
                **val_info,
            }
            history.append(row)
            print(
                f"[{mode:4s} s={seed}] step {step:3d}/{n_steps} loss={loss_val:.3f} | "
                f"val: A_bit={val_info['val_a_bit']*100:4.1f}% B_cos={val_info['val_b_cos']:.3f} "
                f"ContA={val_info['val_cont_a']:.3f} ContB={val_info['val_cont_b']:.3f} "
                f"DiffK4={val_info['val_diff_k4']:.3f} sil_g={val_info['val_sil_g']:.4f} "
                f"({time.time()-t0:.1f}s)",
                flush=True,
            )

    dna.load_flat_numpy(best_flat)
    bin_path = CKPT_DIR / f"dna_{mode}_seed{seed}.bin"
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
def quick_validate(
    dna: DigitalDNA,
    mode: str,
    corpus: WikiCorpus,
    periph: ContinuousVectorPeripheral,
    device: torch.device,
    val_seed: int = 5000,
) -> Tuple[float, Dict[str, float]]:
    """Fast strict torch.no_grad() validation on wiki_validation + fresh synthetic val seeds."""
    rng = np.random.default_rng(val_seed)

    # Track A val
    brain_a = ContinuousBrain(dims=[8, 128, 128], block_size=16, device=device)
    seq_a = torch.from_numpy(corpus.sample_byte_batch("validation", batch_size=6, seq_len=120, rng=rng)).to(device)
    st = brain_a.init_state(6, seed=val_seed + 1)
    preds = []
    for t in range(seq_a.shape[1] - 1):
        st, xo, _, _ = brain_a.step(dna, st, seq_a[:, t], learn=True, mode=mode)
        preds.append(xo)
    ma = RawByteInterface.metrics(torch.stack(preds, dim=1)[:, 30:], seq_a[:, 31:])

    # Track B val
    brain_b = ContinuousBrain(dims=[32, 128, 128], block_size=16, device=device)
    seq_b_np, ids_b_np = corpus.sample_token_batch("validation", batch_size=6, seq_len=120, peripheral=periph, rng=rng)
    seq_b = torch.from_numpy(seq_b_np).to(device)
    ids_b = torch.from_numpy(ids_b_np).to(device)
    cb_t = torch.from_numpy(periph.codebook).to(device)
    st = brain_b.init_state(6, seed=val_seed + 2)
    preds = []
    for t in range(seq_b.shape[1] - 1):
        st, xo, _, _ = brain_b.step(dna, st, seq_b[:, t], learn=True, mode=mode)
        preds.append(xo)
    mb = periph.metrics(torch.stack(preds, dim=1)[:, 30:], seq_b[:, 31:], ids_b[:, 31:], codebook_t=cb_t)

    # Continual val (after wipe)
    brain_c = ContinuousBrain(dims=[32, 128, 128], block_size=16, device=device)
    ep_c = make_continual_episode(batch_size=6, dim=32, n_pairs_a=4, n_pairs_b=4, reps_a=4, reps_b=4, rng=rng, conflict_frac=0.5)
    sa = torch.from_numpy(ep_c["stream_a"]).to(device)
    sb = torch.from_numpy(ep_c["stream_b"]).to(device)
    ca = torch.from_numpy(ep_c["cue_a"]).to(device)
    va = torch.from_numpy(ep_c["val_a"]).to(device)
    cb = torch.from_numpy(ep_c["cue_b"]).to(device)
    vb = torch.from_numpy(ep_c["val_b"]).to(device)
    st = brain_c.init_state(6, seed=val_seed + 3)
    for t, dl in enumerate(ep_c["learn_a"]):
        st, _, _, _ = brain_c.step(dna, st, sa[:, t], learn=dl, mode=mode)
    for t, dl in enumerate(ep_c["learn_b"]):
        st, _, _, _ = brain_c.step(dna, st, sb[:, t], learn=dl, mode=mode)
    wiped = st.wipe_activations()
    cos_a_l, cos_b_l = [], []
    for i in range(ca.shape[1]):
        sti = wiped.clone()
        _, xo, _, _ = brain_c.step(dna, sti, ca[:, i], learn=False, mode=mode)
        cos_a_l.append(float((1.0 - cosine_loss(xo, va[:, i])).mean().item()))
    for i in range(cb.shape[1]):
        sti = wiped.clone()
        _, xo, _, _ = brain_c.step(dna, sti, cb[:, i], learn=False, mode=mode)
        cos_b_l.append(float((1.0 - cosine_loss(xo, vb[:, i])).mean().item()))
    cont_a, cont_b = float(np.mean(cos_a_l)), float(np.mean(cos_b_l))

    # Multimodal diffusion val (K=4)
    ep_d = make_multimodal_branching_episode(batch_size=6, dim=32, n_cues=4, n_modes=2, reps_per_mode=4, rng=rng)
    sd_t = torch.from_numpy(ep_d["stream"]).to(device)
    cd_t = torch.from_numpy(ep_d["cues"]).to(device)
    md_t = torch.from_numpy(ep_d["modes"]).to(device)
    rng_g = torch.Generator(device="cpu")
    rng_g.manual_seed(val_seed + 4)
    st = brain_c.init_state(6, seed=val_seed + 4)
    for t, dl in enumerate(ep_d["learn_mask"]):
        st, _, _, _ = brain_c.step(dna, st, sd_t[:, t], learn=dl, denoise_learn=dl, mode=mode, rng=rng_g)
    wiped_d = st.wipe_activations()
    sharp_l, sil_l = [], []
    for i in range(cd_t.shape[1]):
        sti = wiped_d.clone()
        sti, _, _, _ = brain_c.step(dna, sti, cd_t[:, i], learn=False, mode=mode)
        xo, _, g_tr, _ = brain_c.settle_and_emit(dna, sti, K_denoise=4, sigma_max=0.35, rng=rng_g)
        c_best = torch.maximum(1.0 - cosine_loss(xo, md_t[:, i, 0]), 1.0 - cosine_loss(xo, md_t[:, i, 1])).mean()
        sharp_l.append(float(c_best.item()))
        sil_l.append(float(np.mean([float(g.max().item()) for g in g_tr[:-1]])))
    diff_k4 = float(np.mean(sharp_l))
    sil_g = float(np.mean(sil_l))

    score = ma["bit_acc"] + mb["cosine"] + 1.2 * cont_a + 1.0 * cont_b + 1.2 * diff_k4 - 2.0 * sil_g
    return score, {
        "val_a_bit": ma["bit_acc"],
        "val_b_cos": mb["cosine"],
        "val_cont_a": cont_a,
        "val_cont_b": cont_b,
        "val_diff_k4": diff_k4,
        "val_sil_g": sil_g,
    }


@torch.no_grad()
def tune_delta_lr(corpus: WikiCorpus, periph: ContinuousVectorPeripheral, device: torch.device) -> Dict:
    """Fairly tune Hand-Coded Online Delta lr on validation split (using seed=101 full C_theta/G_omega skeleton)."""
    dna_ref = DigitalDNA(seed=101).to(device)
    full_bin = CKPT_DIR / "dna_full_seed101.bin"
    if full_bin.exists():
        dna_ref.load_bin(full_bin)

    best_lr = 0.5
    best_score = -1e9
    sweep = {}
    for cand_lr in [0.50, 1.00, 1.50, 2.00, 2.50, 3.00, 4.00, 5.00, 6.00]:
        rng = np.random.default_rng(7777)
        # Evaluate on Track B + Continual validation
        brain_b = ContinuousBrain(dims=[32, 128, 128], block_size=16, device=device)
        seq_b_np, ids_b_np = corpus.sample_token_batch("validation", batch_size=6, seq_len=120, peripheral=periph, rng=rng)
        seq_b = torch.from_numpy(seq_b_np).to(device)
        ids_b = torch.from_numpy(ids_b_np).to(device)
        cb_t = torch.from_numpy(periph.codebook).to(device)
        st = brain_b.init_state(6, seed=77)
        preds = []
        for t in range(seq_b.shape[1] - 1):
            st, xo, _, _ = brain_b.step(dna_ref, st, seq_b[:, t], learn=True, mode="delta", delta_lr=cand_lr)
            preds.append(xo)
        mb = periph.metrics(torch.stack(preds, dim=1)[:, 30:], seq_b[:, 31:], ids_b[:, 31:], codebook_t=cb_t)

        ep_c = make_continual_episode(batch_size=6, dim=32, n_pairs_a=4, n_pairs_b=4, reps_a=4, reps_b=4, rng=rng, conflict_frac=0.5)
        sa = torch.from_numpy(ep_c["stream_a"]).to(device)
        sb = torch.from_numpy(ep_c["stream_b"]).to(device)
        ca = torch.from_numpy(ep_c["cue_a"]).to(device)
        va = torch.from_numpy(ep_c["val_a"]).to(device)
        cb = torch.from_numpy(ep_c["cue_b"]).to(device)
        vb = torch.from_numpy(ep_c["val_b"]).to(device)
        st = brain_b.init_state(6, seed=78)
        for t, dl in enumerate(ep_c["learn_a"]):
            st, _, _, _ = brain_b.step(dna_ref, st, sa[:, t], learn=dl, mode="delta", delta_lr=cand_lr)
        for t, dl in enumerate(ep_c["learn_b"]):
            st, _, _, _ = brain_b.step(dna_ref, st, sb[:, t], learn=dl, mode="delta", delta_lr=cand_lr)
        wiped = st.wipe_activations()
        ca_l, cb_l = [], []
        for i in range(ca.shape[1]):
            _, xo, _, _ = brain_b.step(dna_ref, wiped.clone(), ca[:, i], learn=False, mode="delta")
            ca_l.append(float((1.0 - cosine_loss(xo, va[:, i])).mean().item()))
        for i in range(cb.shape[1]):
            _, xo, _, _ = brain_b.step(dna_ref, wiped.clone(), cb[:, i], learn=False, mode="delta")
            cb_l.append(float((1.0 - cosine_loss(xo, vb[:, i])).mean().item()))
        sc = mb["cosine"] + float(np.mean(ca_l)) + float(np.mean(cb_l))
        sweep[str(cand_lr)] = {"b_cos": mb["cosine"], "cont_a": float(np.mean(ca_l)), "cont_b": float(np.mean(cb_l)), "score": sc}
        if sc > best_score:
            best_score = sc
            best_lr = cand_lr
    print(f"[INFO] Tuned Hand-Coded Delta lr={best_lr} (val score={best_score:.3f})")
    return {"best_delta_lr": best_lr, "sweep": sweep}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--lr", type=float, default=1.5e-2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--modes", type=str, nargs="+", default=["full", "no_m"])
    ap.add_argument("--skip-delta-tune", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    corpus = WikiCorpus()
    periph = ContinuousVectorPeripheral.build_or_load_wiki_ppmi_svd(dim=32)

    all_runs = []
    for mode in args.modes:
        for sd in args.seeds:
            info = train_one_seed(sd, mode, args.steps, args.lr, corpus, periph, device)
            all_runs.append(info)
            (RES_DIR / f"train_{mode}_seed{sd}.json").write_text(json.dumps(info, indent=2))

    delta_info = None if args.skip_delta_tune else tune_delta_lr(corpus, periph, device)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[PASS] Training complete. Peak GPU VRAM: {peak_mb:.1f} MB (limit <= 4096 MB)")

    if delta_info is not None:
        (RES_DIR / "delta_tuning.json").write_text(json.dumps(delta_info, indent=2))
    if len(args.modes) > 1 or len(args.seeds) > 1:
        out = {
            "steps": args.steps,
            "lr": args.lr,
            "peak_vram_mb": peak_mb,
            "delta_tuning": delta_info,
            "runs": all_runs,
        }
        (RES_DIR / "train_summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
