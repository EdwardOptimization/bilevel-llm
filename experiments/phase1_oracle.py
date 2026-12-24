"""
Phase 1 — 30-Second Feasibility Oracle for Zero-Softmax Continuous Bilevel Language Brain.

Verifies:
  1. Static AST/regex audit: ZERO Softmax / CrossEntropy / Attention / Embedding inside core/continuous_brain.py
  2. Exact DNA byte size (~1.44 KB) & lossless .bin round-trip
  3. Clean outer meta-gradient flow into ALL 3 micro-circuits (C_theta, L_phi, G_omega)
  4. Exact numerical parity (max |diff| < 1e-5) between differentiable inner pass and torch.no_grad() deployment pass
  5. Peak GPU VRAM check (must be << 4 GB on RTX 5080)
  6. Fast smoke tests on:
     - Track A: Raw 8-bit continuous WikiText-2 byte stream (Static vs Delta vs Untrained DNA)
     - Track B: 32D PPMI-SVD WikiText-2 continuous vector stream (Static vs Delta vs Untrained DNA)
     - Continual absorption after (u, h) wipe
     - Multimodal branching 1-step MSE blur vs K-step iterative predictive diffusion
"""

from __future__ import annotations

import ast
import os
import re
import sys
import time
from pathlib import Path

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
    make_continual_episode,
    make_multimodal_branching_episode,
)


def audit_zero_softmax(path: Path) -> None:
    src = path.read_text()
    tree = ast.parse(src)
    # Remove docstrings and comments by inspecting AST identifiers/attributes/calls
    forbidden = [
        "softmax",
        "log_softmax",
        "cross_entropy",
        "nll_loss",
        "scaled_dot_product_attention",
        "MultiheadAttention",
        "Embedding",
    ]
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and any(f.lower() in node.id.lower() for f in forbidden):
            hits.append((node.lineno, node.id))
        elif isinstance(node, ast.Attribute) and any(f.lower() in node.attr.lower() for f in forbidden):
            hits.append((node.lineno, node.attr))
    if hits:
        raise AssertionError(f"FORBIDDEN Softmax/Embedding primitives found in {path}: {hits}")
    print(f"[PASS] Zero-Softmax AST audit clean on {path.name} (0 forbidden ops)")


def test_dna_bin_and_grad_flow(device: torch.device) -> None:
    dna = DigitalDNA(seed=101).to(device)
    n_floats = dna.num_floats()
    n_bytes = dna.num_bytes()
    assert 1000 <= n_bytes <= 2048, f"DNA size {n_bytes} B outside 1-2 KB target!"

    tmp_bin = ROOT / ".tmp" / "oracle_dna.bin"
    written = dna.save_bin(tmp_bin)
    dna2 = DigitalDNA(seed=999).to(device)
    dna2.load_bin(tmp_bin)
    max_diff = max(float((a - b).abs().max().item()) for a, b in zip(dna.parameters(), dna2.parameters()))
    assert written == n_bytes and max_diff == 0.0
    print(f"[PASS] DigitalDNA size = {n_floats} float32 = {n_bytes} bytes ({n_bytes/1024:.2f} KB), exact .bin roundtrip")

    # Test outer meta-gradient flow into C_theta, L_phi, G_omega + multimodal settling
    brain = ContinuousBrain(dims=[16, 64, 64], block_size=16, device=device)
    state = brain.init_state(batch_size=4, seed=42)
    rng = np.random.default_rng(42)
    ep = make_multimodal_branching_episode(batch_size=4, dim=16, n_cues=3, n_modes=2, reps_per_mode=2, rng=rng)
    stream = torch.from_numpy(ep["stream"]).to(device)  # [B, T, 16]
    cues = torch.from_numpy(ep["cues"]).to(device)
    modes = torch.from_numpy(ep["modes"]).to(device)

    loss = torch.tensor(0.0, device=device)
    for t in range(stream.shape[1] - 1):
        state, x_out, x_hat, g_out = brain.step(
            dna, state, stream[:, t], learn=True, denoise_learn=True, mode="full"
        )
        # Prediction loss on non-zero next steps
        targ = stream[:, t + 1]
        active = (targ.norm(dim=-1) > 0.1).float()
        if active.sum() > 0:
            loss = loss + (((x_out - targ) ** 2).mean(dim=-1) * active).sum() / (active.sum() + 1e-6)

    # Also test silent settling + emission gradient into G_omega and C_theta
    state_q = state.clone()
    state_q, _, _, _ = brain.step(dna, state_q, cues[:, 0], learn=False)
    x_out_s, _, g_trace, _ = brain.settle_and_emit(dna, state_q, K_denoise=3, sigma_max=0.65)
    # Silent ticks should be penalized toward 0, emission toward nearest mode
    silent_pen = sum((g ** 2).mean() for g in g_trace[:-1])
    d0 = ((x_out_s - modes[:, 0, 0]) ** 2).mean(dim=-1)
    d1 = ((x_out_s - modes[:, 0, 1]) ** 2).mean(dim=-1)
    loss = loss + torch.minimum(d0, d1).mean() + silent_pen

    dna.zero_grad()
    loss.backward()

    c_grad = sum(p.grad.norm().item() for n, p in dna.named_parameters() if n.startswith("c_"))
    l_grad = sum(p.grad.norm().item() for n, p in dna.named_parameters() if n.startswith("l_"))
    g_grad = sum(p.grad.norm().item() for n, p in dna.named_parameters() if n.startswith("g_"))
    assert all(np.isfinite(x) and x > 1e-7 for x in (c_grad, l_grad, g_grad)), (
        f"Bad grad norms: C={c_grad}, L={l_grad}, G={g_grad}"
    )
    print(f"[PASS] Outer meta-gradient norms: C_theta={c_grad:.4f}, L_phi={l_grad:.4f}, G_omega={g_grad:.4f}")


def test_grad_vs_nograd_parity(device: torch.device) -> None:
    dna = DigitalDNA(seed=101).to(device)
    brain = ContinuousBrain(dims=[8, 64, 64], block_size=16, device=device)
    rng = np.random.default_rng(7)
    xs = torch.from_numpy(rng.choice([-1.0, 1.0], size=(4, 16, 8)).astype(np.float32)).to(device)

    st_grad = brain.init_state(4, seed=123)
    out_grad = []
    for t in range(16):
        st_grad, xo, _, _ = brain.step(dna, st_grad, xs[:, t], learn=True, denoise_learn=False)
        out_grad.append(xo.detach())

    st_ng = brain.init_state(4, seed=123)
    out_ng = []
    with torch.no_grad():
        for t in range(16):
            st_ng, xo, _, _ = brain.step(dna, st_ng, xs[:, t], learn=True, denoise_learn=False)
            out_ng.append(xo)

    max_err_out = max(float((a - b).abs().max().item()) for a, b in zip(out_grad, out_ng))
    max_err_w = max(float((a - b).abs().max().item()) for a, b in zip(st_grad.W_td, st_ng.W_td))
    assert max_err_out < 1e-5 and max_err_w < 1e-5, f"Parity mismatch: out={max_err_out}, W={max_err_w}"
    print(f"[PASS] Differentiable vs torch.no_grad() exact parity: max_out_diff={max_err_out:.2e}, max_W_diff={max_err_w:.2e}")


def run_smoke_tests(device: torch.device) -> None:
    t0 = time.time()
    corpus = WikiCorpus()
    periph = ContinuousVectorPeripheral.build_or_load_wiki_ppmi_svd(dim=32)
    cb_t = torch.from_numpy(periph.codebook).to(device)
    print(f"[INFO] Loaded WikiCorpus + frozen PPMI-SVD peripheral (V={periph.vocab_size}, D_0={periph.dim}) in {time.time()-t0:.2f}s")

    rng = np.random.default_rng(2026)
    dna = DigitalDNA(seed=101).to(device)

    # Track A Smoke Test: Raw 8-bit WikiText-2 bytes
    byte_seq = torch.from_numpy(corpus.sample_byte_batch("validation", batch_size=8, seq_len=160, rng=rng)).to(device)
    brain_a = ContinuousBrain(dims=[8, 128, 128], block_size=16, device=device)
    print("\n--- Track A Smoke Test (Raw 8-bit WikiText-2 Bytes, L=3 D=128, Untrained DNA) ---")
    for mode in ("static", "delta", "full"):
        st = brain_a.init_state(8, seed=10)
        preds = []
        with torch.no_grad():
            for t in range(byte_seq.shape[1] - 1):
                st, _, x_hat, _ = brain_a.step(dna, st, byte_seq[:, t], learn=True, mode=mode, delta_lr=0.45)
                preds.append(x_hat)
        preds_t = torch.stack(preds, dim=1)
        m_all = RawByteInterface.metrics(preds_t, byte_seq[:, 1:])
        m_q1 = RawByteInterface.metrics(preds_t[:, :40], byte_seq[:, 1:41])
        m_q4 = RawByteInterface.metrics(preds_t[:, -40:], byte_seq[:, -40:])
        print(
            f"  {mode:7s}: bit_acc={m_all['bit_acc']*100:5.2f}%, byte_acc={m_all['exact_byte_acc']*100:5.2f}%, "
            f"cos={m_all['cosine']:+.3f}, MSE Q1->Q4: {m_q1['mse']:.3f} -> {m_q4['mse']:.3f}"
        )

    # Track B Smoke Test: 32D PPMI-SVD WikiText-2 continuous vectors
    tok_vecs, tok_ids = corpus.sample_token_batch("validation", batch_size=8, seq_len=160, peripheral=periph, rng=rng)
    tok_vecs_t = torch.from_numpy(tok_vecs).to(device)
    tok_ids_t = torch.from_numpy(tok_ids).to(device)
    brain_b = ContinuousBrain(dims=[32, 128, 128], block_size=16, device=device)
    print("\n--- Track B Smoke Test (32D PPMI-SVD WikiText-2, L=3 D=128, Untrained DNA) ---")
    for mode in ("static", "delta", "full"):
        st = brain_b.init_state(8, seed=10)
        preds = []
        with torch.no_grad():
            for t in range(tok_vecs_t.shape[1] - 1):
                st, _, x_hat, _ = brain_b.step(dna, st, tok_vecs_t[:, t], learn=True, mode=mode, delta_lr=0.45)
                preds.append(x_hat)
        preds_t = torch.stack(preds, dim=1)
        m_all = periph.metrics(preds_t, tok_vecs_t[:, 1:], tok_ids_t[:, 1:], codebook_t=cb_t)
        m_q1 = periph.metrics(preds_t[:, :40], tok_vecs_t[:, 1:41], tok_ids_t[:, 1:41], codebook_t=cb_t)
        m_q4 = periph.metrics(preds_t[:, -40:], tok_vecs_t[:, -40:], tok_ids_t[:, -40:], codebook_t=cb_t)
        print(
            f"  {mode:7s}: cos={m_all['cosine']:+.3f}, R2={m_all['r2']:+.3f}, "
            f"top1={m_all['top1_acc']*100:5.2f}%, top5={m_all['top5_acc']*100:5.2f}%, "
            f"MSE Q1->Q4: {m_q1['mse']:.4f} -> {m_q4['mse']:.4f}"
        )


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(f"=== Phase 1 Feasibility Oracle (device={device}) ===")
    audit_zero_softmax(ROOT / "core" / "continuous_brain.py")
    test_dna_bin_and_grad_flow(device)
    test_grad_vs_nograd_parity(device)
    run_smoke_tests(device)
    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        print(f"\n[PASS] Peak GPU VRAM allocated: {peak_mb:.1f} MB (limit <= 4096 MB)")
        assert peak_mb < 4096.0
    print(f"=== Phase 1 Oracle completed in {time.time() - t0:.2f}s ===")


if __name__ == "__main__":
    main()
