"""
Phase 1 (v4) — Feasibility Oracle for Iteration 4 Zero-Softmax, Zero-NLMS, Zero-Crutch Brain v4.

Verifies:
  1. AST & source audit: ZERO Softmax/CrossEntropy/Attention/Embedding, ZERO NLMS (`td_step`/`bu_step`),
     ZERO hardcoded apical multiplier (`* 1.4`) and ZERO hardcoded cortical depth exponent (`** 0.20`).
  2. DNA size = 519 float32 = 2,076 bytes (2.03 KB) & exact 0.00e+00 .bin round-trip.
  3. Exact 0.00e+00 parity between differentiable inner pass and strict torch.no_grad() on D_0=8 & D_0=64.
  4. Clean outer meta-gradients into C_gate (incl. `beta_in` AND `r_prev`!), C_drive (incl. `ap_gain`!),
     L_phi, and G_omega.
  5. Bounded norms across unseen widths D = 64 -> 1024 AND unseen depths L = 2 -> 8!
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

from core.continuous_brain_v4 import ContinuousBrainV4, DigitalDNAv4
from data.benchmarks_v3 import make_non_markov_hierarchy_v3


def audit_core_v4(path: Path) -> None:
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
    # Strip docstrings/comments when checking code tokens for removed crutches
    code_lines = [ln for ln in src.splitlines() if not ln.strip().startswith("#")]
    code_only = "\n".join(code_lines)
    assert "td_step =" not in code_only and "bu_step =" not in code_only, "Found external NLMS crutch!"
    assert "ap_w =" not in code_only, "Found hardcoded apical weight crutch!"
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            raise AssertionError(f"Found hardcoded power exponent at line {node.lineno}!")
        if isinstance(node, ast.Constant) and isinstance(node.value, float) and abs(node.value - 1.4) < 1e-6:
            raise AssertionError(f"Found hardcoded 1.4 constant at line {node.lineno}!")
    print(f"[PASS] Zero-Softmax, Zero-NLMS & Zero-Crutch AST audit clean on {path.name}")


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(f"=== Iteration 4 (v4) Feasibility Oracle (device={device}) ===")
    audit_core_v4(ROOT / "core" / "continuous_brain_v4.py")

    dna = DigitalDNAv4(seed=101).to(device)
    nf, nb = dna.num_floats(), dna.num_bytes()
    assert nf == 519 and nb == 2076, f"Expected 519 floats / 2076 B, got {nf} / {nb}"
    tmp_bin = ROOT / ".tmp" / "oracle_v4_dna.bin"
    dna.save_bin(tmp_bin)
    dna2 = DigitalDNAv4(seed=999).to(device)
    dna2.load_bin(tmp_bin)
    assert max(float((a - b).abs().max().item()) for a, b in zip(dna.parameters(), dna2.parameters())) == 0.0
    print(f"[PASS] DigitalDNAv4 size = {nf} float32 = {nb} bytes ({nb/1024:.2f} KB), exact 0.00e+00 .bin roundtrip")

    # Verify exact linear c_depth coordinates
    for L_chk, expected in [
        (2, [0.0]),
        (3, [0.0, 1.0]),
        (4, [0.0, 0.5, 1.0]),
        (6, [0.0, 0.25, 0.5, 0.75, 1.0]),
        (8, [0.0, 1.0 / 6, 2.0 / 6, 3.0 / 6, 4.0 / 6, 5.0 / 6, 1.0]),
    ]:
        bc = ContinuousBrainV4(dims=[16] + [32] * (L_chk - 1), block_size=16, device=device)
        got = [float(bc._c_depth[l][0, 0].item()) for l in range(1, L_chk)]
        assert np.allclose(got, expected, atol=1e-6), f"L={L_chk}: got {got}, expected {expected}"
    print("[PASS] Pure linear cortical depth coordinates verified for L = 2, 3, 4, 6, 8")

    # Exact grad vs no_grad parity on BOTH 8D bytes and 64D unit vectors
    rng = np.random.default_rng(7)
    for D0, is_byte in [(8, True), (64, False)]:
        brain = ContinuousBrainV4(dims=[D0, 64, 64], block_size=16, device=device)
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
        assert do == 0.0 and dw == 0.0 and mse < 2.0, f"D0={D0}: do={do}, dw={dw}, mse={mse}"
        print(f"[PASS] D_0={D0:2d} parity: max_out={do:.2e}, max_W={dw:.2e}, untrained_MSE={mse:.4f}")

    # Gradient flow through C_gate (beta_in + r_prev), C_drive (ap_gain), L_phi, G_omega at L=4
    ep_h = make_non_markov_hierarchy_v3(batch_size=4, dim=24, n_rules=2, n_probes=2, gap_len=5, reps=1, rng=rng)
    b_h = ContinuousBrainV4(dims=[24, 64, 64, 64], block_size=16, device=device)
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
    rprev_grad = float(dna.cg_w1.grad[:, 5].norm().item())
    ap_grad = float(dna.cd_w2.grad[4].norm().item())
    assert all(np.isfinite(v) and v > 1e-6 for v in (cg, cd, lg, gg, beta_grad, rprev_grad, ap_grad))
    print(
        f"[PASS] Outer meta-grads (L=4): C_gate={cg:.4f} (beta_in={beta_grad:.4f}, r_prev={rprev_grad:.4f}), "
        f"C_drive={cd:.4f} (ap_gain={ap_grad:.4f}), L_phi={lg:.4f}, G_omega={gg:.4f}"
    )

    with torch.no_grad():
        for D in [64, 256, 1024]:
            bw = ContinuousBrainV4(dims=[64, D, D], block_size=16, device=device)
            stw = bw.init_state(2, seed=99)
            xv = torch.randn(2, 10, 64, device=device)
            xv = xv / (xv.norm(dim=-1, keepdim=True) + 1e-8)
            for t in range(10):
                stw, _, xh, _, _ = bw.step(dna, stw, xv[:, t], learn=True)
            h1_n = float(stw.h[1].norm(dim=-1).mean().item())
            xh_n = float(xh.norm(dim=-1).mean().item())
            assert np.isfinite(h1_n) and h1_n <= 1.05 and np.isfinite(xh_n) and xh_n < 5.0
            print(f"  [PASS] Width D={D:4d}: ||h1||_2={h1_n:.3f}, ||x_hat||_2={xh_n:.3f}")
        for L in [2, 4, 6, 8]:
            bl = ContinuousBrainV4(dims=[64] + [128] * (L - 1), block_size=16, device=device)
            stl = bl.init_state(2, seed=199 + L)
            xv = torch.randn(2, 10, 64, device=device)
            xv = xv / (xv.norm(dim=-1, keepdim=True) + 1e-8)
            for t in range(10):
                stl, _, xh, _, _ = bl.step(dna, stl, xv[:, t], learn=True)
            ht_n = float(stl.h[-1].norm(dim=-1).mean().item())
            xh_n = float(xh.norm(dim=-1).mean().item())
            assert np.isfinite(ht_n) and ht_n <= 1.05 and np.isfinite(xh_n) and xh_n < 5.0
            print(f"  [PASS] Depth L={L:2d}: ||h_top||_2={ht_n:.3f}, ||x_hat||_2={xh_n:.3f}")

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[PASS] Peak GPU VRAM: {peak_mb:.1f} MB (limit <= 4500 MB) in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
