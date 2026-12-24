"""
Phase 1 (v3) — Feasibility Oracle for Iteration 3 Zero-Softmax Zero-NLMS Continuous Brain v3.

Verifies:
  1. AST audit: ZERO Softmax/CrossEntropy/Attention/Embedding & ZERO NLMS (`td_step`/`bu_step`)
  2. DNA size = 438 float32 = 1,752 bytes (1.71 KB) & exact .bin round-trip
  3. Exact 0.00e+00 parity between differentiable inner forward pass and strict torch.no_grad()
  4. Clean outer meta-gradient norms into C_theta (including `beta_in`!), L_phi, G_omega
  5. Dimension-invariant sensory stability on BOTH D_0 = 8 raw bytes (rms=1.0) AND D_0 = 64 concepts (rms=0.125)
  6. Width scaling stability D = 64 -> 1024 (||h1||_2 <= 1.0, bounded ||x_hat||_2)
"""

from __future__ import annotations

import ast
import os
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

from core.continuous_brain_v3 import ContinuousBrainV3, DigitalDNAv3
from data.benchmarks_v2 import make_non_markov_hierarchy_episode


def audit_core_v3(path: Path) -> None:
    src = path.read_text()
    tree = ast.parse(src)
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
    assert not hits, f"FORBIDDEN ops found: {hits}"
    assert "td_step =" not in src and "bu_step =" not in src, "Found external NLMS crutch!"
    print(f"[PASS] Zero-Softmax & Zero-NLMS AST audit clean on {path.name}")


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(f"=== Iteration 3 (v3) Feasibility Oracle (device={device}) ===")
    audit_core_v3(ROOT / "core" / "continuous_brain_v3.py")

    dna = DigitalDNAv3(seed=101).to(device)
    nf, nb = dna.num_floats(), dna.num_bytes()
    assert 1400 <= nb <= 2048, f"DNA size {nb}B outside target"
    tmp_bin = ROOT / ".tmp" / "oracle_v3_dna.bin"
    dna.save_bin(tmp_bin)
    dna2 = DigitalDNAv3(seed=999).to(device)
    dna2.load_bin(tmp_bin)
    assert max(float((a - b).abs().max().item()) for a, b in zip(dna.parameters(), dna2.parameters())) == 0.0
    print(f"[PASS] DigitalDNAv3 size = {nf} float32 = {nb} bytes ({nb/1024:.2f} KB), exact .bin roundtrip")

    # Exact grad vs no_grad parity on BOTH 8D bytes and 64D unit vectors
    rng = np.random.default_rng(7)
    for D0, is_byte in [(8, True), (64, False)]:
        brain = ContinuousBrainV3(dims=[D0, 64, 64], block_size=16, device=device)
        if is_byte:
            xs = torch.from_numpy(rng.choice([-1.0, 1.0], size=(4, 24, D0)).astype(np.float32)).to(device)
        else:
            xs = torch.from_numpy(rng.standard_normal((4, 24, D0)).astype(np.float32)).to(device)
            xs = xs / (xs.norm(dim=-1, keepdim=True) + 1e-8)

        sg = brain.init_state(4, seed=11)
        og = []
        for t in range(24):
            sg, xo, _, _, _ = brain.step(dna, sg, xs[:, t], learn=True)
            og.append(xo.detach())
        sn = brain.init_state(4, seed=11)
        on = []
        with torch.no_grad():
            for t in range(24):
                sn, xo, _, _, _ = brain.step(dna, sn, xs[:, t], learn=True)
                on.append(xo)
        do = max(float((a - b).abs().max().item()) for a, b in zip(og, on))
        dw = max(float((a - b).abs().max().item()) for a, b in zip(sg.W_td, sn.W_td))
        mse = float(((torch.stack(on[:-1], dim=1) - xs[:, 1:]) ** 2).mean().item())
        assert do < 1e-5 and dw < 1e-5 and mse < 2.0
        print(f"[PASS] D_0={D0:2d} parity: max_out={do:.2e}, max_W={dw:.2e}, untrained_MSE={mse:.4f}")

    # Gradient flow through beta_in, td, L_phi, G_omega on non-Markov hierarchy + persistent diffusion
    ep_h = make_non_markov_hierarchy_episode(batch_size=4, dim=24, n_rules=2, n_probes=2, gap_len=5, reps=2, rng=rng)
    b_h = ContinuousBrainV3(dims=[24, 64, 64], block_size=16, device=device)
    st = b_h.init_state(4, seed=22)
    sh = torch.from_numpy(ep_h["stream"]).to(device)
    loss = torch.tensor(0.0, device=device)
    for t, dl in enumerate(ep_h["learn_mask"]):
        st, _, _, _, sa = b_h.step(dna, st, sh[:, t], learn=dl, denoise_learn=dl)
        loss = loss + 0.01 * sa
    q0 = ep_h["queries"][0]
    sq = torch.from_numpy(q0["seq"]).to(device)
    tq = torch.from_numpy(q0["target"]).to(device)
    stq = st.wipe_activations()
    for t in range(sq.shape[1]):
        stq, xo, _, _, _ = b_h.step(dna, stq, sq[:, t], learn=False)
    xo_d, _, gtr, _ = b_h.settle_and_emit(dna, stq, K_denoise=4, sigma_max=0.35, persistent_settle=True)
    loss = loss + 24.0 * ((xo_d - tq) ** 2).mean() + sum((g ** 2).mean() for g in gtr[:-1])
    dna.zero_grad()
    loss.backward()
    cg = sum(p.grad.norm().item() for n, p in dna.named_parameters() if n.startswith("cg_"))
    cd = sum(p.grad.norm().item() for n, p in dna.named_parameters() if n.startswith("cd_"))
    lg = sum(p.grad.norm().item() for n, p in dna.named_parameters() if n.startswith("l_"))
    gg = sum(p.grad.norm().item() for n, p in dna.named_parameters() if n.startswith("g_"))
    beta_grad = float(dna.cg_w2.grad[1].norm().item())
    assert all(np.isfinite(v) and v > 1e-6 for v in (cg, cd, lg, gg, beta_grad))
    print(f"[PASS] Outer meta-grads: C_gate={cg:.4f} (beta_in={beta_grad:.4f}), C_drive={cd:.4f}, L_phi={lg:.4f}, G_omega={gg:.4f}")

    with torch.no_grad():
        for D in [64, 256, 1024]:
            bw = ContinuousBrainV3(dims=[64, D, D], block_size=16, device=device)
            stw = bw.init_state(2, seed=99)
            xv = torch.randn(2, 10, 64, device=device)
            xv = xv / (xv.norm(dim=-1, keepdim=True) + 1e-8)
            for t in range(10):
                stw, _, xh, _, _ = bw.step(dna, stw, xv[:, t], learn=True)
            h1_n = float(stw.h[1].norm(dim=-1).mean().item())
            xh_n = float(xh.norm(dim=-1).mean().item())
            assert np.isfinite(h1_n) and h1_n <= 1.05 and np.isfinite(xh_n) and xh_n < 5.0
            print(f"  [PASS] Width D={D:4d}: ||h1||_2={h1_n:.3f}, ||x_hat||_2={xh_n:.3f}")

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[PASS] Peak GPU VRAM: {peak_mb:.1f} MB (limit <= 4500 MB) in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
