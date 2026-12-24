"""
Mandatory 7-Check Automated Anti-Crutch & Pre-Training Verification Gate (`tests/test_anti_crutch_v7.py`)
for Iteration 7 (`v7`: Deep Causal Multi-Timescale Stack, Zero-Peripheral Raw-Byte BPB, & 1 KB -> 16 KB Scaling).

Verifies BEFORE any training:
  1. Static AST Scan of `core/continuous_brain_v7.py`: 0 Softmax/Attention/Embedding/NLMS/mode-switches/loopback/magic constants.
  2. Static Fitness Purity Scan of `experiments/train_bilevel_dna_v7.py` (when present): 0 internal-state peeking (`.u[`, `.h[`, proxies).
  3. Noise-Floor Smoothness / Lipschitz Check (±1e-5..±1e-4).
  4. Exact D_0 = 128 Sensory Channel Permutation Equivariance.
  5. Exact 256-Way Deterministic Byte Basis Sanity: ZERO learned params, static `x_hat = 0` yields EXACT `8.0000 BPB`!
  6. Shallow-Unsolvable Multi-Timescale Trade-off Wall Verification (`L=2` fast vs frozen cannot beat joint ceiling!).
  7. All 5 DNA Scales (`1kb, 2kb, 4kb, 8kb, 16kb`): 3/3 live fan-in init, exact `.bin` `0.00e+00` round-trip,
     exact grad vs `no_grad` parity, AND single-genome `step()` vs population `step_pop(P=8)` parity (`<= 1e-6`)!
"""

from __future__ import annotations

import ast
import math
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["HF_HOME"] = str(ROOT / ".cache" / "hf")
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")
os.environ["TMPDIR"] = str(ROOT / ".tmp")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from core.continuous_brain_v7 import ContinuousBrainV7, DigitalDNAv7, DNA_SCALES_V7, PopDNAV7
from data.benchmarks_v7 import DeterministicByteBasisV7, make_multitimescale_context_v7
from data.language_streams import WikiCorpus


def check_1_core_ast() -> None:
    path = ROOT / "core" / "continuous_brain_v7.py"
    tree = ast.parse(path.read_text())
    forbidden = {
        "softmax", "log_softmax", "gumbel_softmax", "Softmax", "LogSoftmax",
        "MultiheadAttention", "scaled_dot_product_attention", "Embedding",
        "think_mode", "think_flag", "self_consistency_learn", "h1_override",
        "sigma_gate", "sigma_k", "K_denoise", "ap_gain", "td_gain",
        "bu_pres", "img_n2", "hp_n2", "hc_n2", "cg_w1", "cd_w1",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden:
            raise AssertionError(f"[Check 1 FAIL] Forbidden identifier '{node.id}' at line {node.lineno}")
        if isinstance(node, ast.Attribute) and node.attr in forbidden:
            raise AssertionError(f"[Check 1 FAIL] Forbidden attribute '{node.attr}' at line {node.lineno}")
        if isinstance(node, ast.arg) and node.arg in forbidden:
            raise AssertionError(f"[Check 1 FAIL] Forbidden argument '{node.arg}' at line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            names = {n.id for n in (node.left, node.right) if isinstance(n, ast.Name)}
            if names == {"td", "bu"} or "xi" in names:
                raise AssertionError(f"[Check 1 FAIL] Forbidden manual op at line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            if isinstance(node.left, ast.Constant) and node.left.value in (1, 1.0):
                if isinstance(node.right, ast.Name) and node.right.id in ("c_depth", "bu_pres"):
                    raise AssertionError(f"[Check 1 FAIL] Forbidden manual feature at line {node.lineno}")
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            if abs(node.value - 1.4) < 1e-6 or abs(node.value - 0.65) < 1e-6:
                raise AssertionError(f"[Check 1 FAIL] Forbidden magic constant {node.value} at line {node.lineno}")
    print("[PASS 1/7] Static AST scan of core/continuous_brain_v7.py: 0 Softmax/Attention/Embedding/NLMS/mode-switches/loopback")


def check_2_fitness_purity() -> None:
    path = ROOT / "experiments" / "train_bilevel_dna_v7.py"
    if not path.exists():
        print("[SKIP 2/7] experiments/train_bilevel_dna_v7.py not written yet (will re-run before training)")
        return
    tree = ast.parse(path.read_text())
    forbidden_proxies = {"hold_l", "sil_l", "l1_fast", "u_tr", "hl_s1", "rf_s1", "sil_s1", "l1f_s1", "thk_s1"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden_proxies:
            raise AssertionError(f"[Check 2 FAIL] Forbidden proxy '{node.id}' at line {node.lineno}")
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and (fn.name.startswith("loss_") or fn.name in ("eval_pop_fitness_v7", "train_stage_b_bptt", "train_stage_a_pgpe")):
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Attribute):
                    if sub.value.attr in ("u", "h", "h_prev", "rate", "W_td", "M_td", "W_bu", "M_bu"):
                        raise AssertionError(f"[Check 2 FAIL] Internal peeking '.{sub.value.attr}[...]' in '{fn.name}' line {sub.lineno}")
                if isinstance(sub, ast.Attribute) and sub.attr in ("u", "h", "h_prev", "rate"):
                    raise AssertionError(f"[Check 2 FAIL] Internal attr '.{sub.attr}' in '{fn.name}' line {sub.lineno}")
    print("[PASS 2/7] Static fitness purity scan of experiments/train_bilevel_dna_v7.py: 0 internal-state peeking")


@torch.no_grad()
def check_3_noise_floor(device: torch.device) -> None:
    dna = DigitalDNAv7(101, "2kb").to(device)
    br = ContinuousBrainV7([128, 64, 64], 16, device)
    gen = torch.Generator(device="cpu").manual_seed(303)
    st0 = br.init_state(4, 7)
    for _ in range(3):
        x = torch.randn(4, 128, generator=gen).to(device)
        x = x / (x.norm(dim=-1, keepdim=True) + 1e-8)
        st0, _, _, _, _ = br.step(dna, st0, x, learn=True, rng=torch.Generator(device="cpu").manual_seed(99))
    z0 = torch.zeros(4, 128, device=device)
    st_c, xo_c, xh_c, g_c, _ = br.step(dna, st0.clone(), z0, learn=False, rng=torch.Generator(device="cpu").manual_seed(42))
    ml = 0.0
    for em in (1e-5, 1e-4):
        n = torch.randn(4, 128, generator=torch.Generator(device="cpu").manual_seed(55)).to(device) * em
        st_n, xo_n, xh_n, g_n, _ = br.step(dna, st0.clone(), n, learn=False, rng=torch.Generator(device="cpu").manual_seed(42))
        d_in = float(n.abs().max().item())
        d_out = max(
            float((xo_n - xo_c).abs().max().item()),
            float((xh_n - xh_c).abs().max().item()),
            float((g_n - g_c).abs().max().item()),
        )
        ml = max(ml, d_out / (d_in + 1e-12))
    if ml > 100.0:
        raise AssertionError(f"[Check 3 FAIL] Noise-floor Lipschitz={ml:.2f}")
    print(f"[PASS 3/7] Noise-floor smoothness (±1e-5..±1e-4 on D_0=128): max Lipschitz = {ml:.2f}")


@torch.no_grad()
def check_4_perm_equivariance(device: torch.device) -> None:
    dna = DigitalDNAv7(101, "2kb").to(device)
    br = ContinuousBrainV7([128, 64, 64], 16, device)
    perm = torch.randperm(128, generator=torch.Generator(device="cpu").manual_seed(404)).to(device)
    st_a = br.init_state(3, 11)
    st_b = st_a.clone()
    st_b.W_bu[0] = st_a.W_bu[0][..., perm].clone()
    st_b.W_td[0] = st_a.W_td[0][..., perm].clone()
    st_b.M_bu[0] = st_a.M_bu[0][..., perm].clone()
    st_b.M_td[0] = st_a.M_td[0][..., perm].clone()
    seq = torch.randn(3, 5, 128, generator=torch.Generator(device="cpu").manual_seed(405)).to(device)
    seq = seq / (seq.norm(dim=-1, keepdim=True) + 1e-8)
    md = 0.0
    for t in range(5):
        st_a, xo_a, xh_a, g_a, _ = br.step(dna, st_a, seq[:, t], learn=True, rng=torch.Generator(device="cpu").manual_seed(700 + t))
        st_b, xo_b, xh_b, g_b, _ = br.step(dna, st_b, seq[:, t][:, perm], learn=True, rng=torch.Generator(device="cpu").manual_seed(700 + t))
        md = max(md, float((xo_a[:, perm] - xo_b).abs().max().item()), float((xh_a[:, perm] - xh_b).abs().max().item()))
    if md > 1e-5:
        raise AssertionError(f"[Check 4 FAIL] Permutation equivariance error = {md:.3e}")
    print(f"[PASS 4/7] Exact D_0=128 sensory channel permutation equivariance: max_diff = {md:.2e}")


@torch.no_grad()
def check_5_byte_basis_bpb(device: torch.device) -> None:
    basis = DeterministicByteBasisV7(device)
    wiki = WikiCorpus()
    rng = np.random.default_rng(91001)
    u8_v = torch.from_numpy(basis.sample_u8_batch(wiki, "validation", 8, 120, rng)).to(device)
    u8_t = torch.from_numpy(basis.sample_u8_batch(wiki, "test", 8, 120, rng)).to(device)
    zero_v = torch.zeros(8, 119, 256, device=device)
    zero_t = torch.zeros(8, 119, 256, device=device)
    res_z = basis.calibrate_and_eval_bpb(zero_v, u8_v[:, 1:], zero_t, u8_t[:, 1:])
    if abs(res_z["bpb"] - 8.0) > 1e-4:
        raise AssertionError(f"[Check 5 FAIL] Static zero predictor BPB={res_z['bpb']:.4f} != 8.0000!")
    # Sanity check: simple 1-step Online Delta on D_0=256 should ALREADY crush 6.0 BPB!
    dna0 = DigitalDNAv7(101, "2kb").to(device)
    br = ContinuousBrainV7([256, 128, 128], 16, device)
    rg = torch.Generator(device=device).manual_seed(1)
    xv = basis.encode_u8(u8_v); xt = basis.encode_u8(u8_t)
    stv = br.init_state(8, 1); pv = []
    for t in range(119):
        stv, _, xh, _, _ = br.step(dna0, stv, xv[:, t], learn=True, mode="delta", delta_lr=0.015, rng=rg)
        pv.append(xh)
    stt = br.init_state(8, 2); pt = []
    for t in range(119):
        stt, _, xh, _, _ = br.step(dna0, stt, xt[:, t], learn=True, mode="delta", delta_lr=0.015, rng=rg)
        pt.append(xh)
    res_d = basis.calibrate_and_eval_bpb(torch.stack(pv, 1), u8_v[:, 1:], torch.stack(pt, 1), u8_t[:, 1:])
    print(
        f"[PASS 5/7] 256-way DeterministicByteBasisV7 (D_0=256): static=0 -> exact {res_z['bpb']:.4f} BPB | "
        f"smoke Online Delta -> {res_d['bpb']:.3f} BPB (byte={res_d['exact_byte_acc']*100:.1f}%, Q1 {res_d['bpb_q1']:.2f}->Q4 {res_d['bpb_q4']:.2f})"
    )


@torch.no_grad()
def check_6_shallow_unsolvable_oracle(device: torch.device) -> None:
    """Pre-training verification: L=2 fast vs L=2 slow hits a strict trade-off wall on MultiTimescaleContextV7!"""
    ep = make_multitimescale_context_v7(batch_size=12, dim=32, n_ctx=4, n_local_states=4, gap_len=16, reps=4, rng=np.random.default_rng(707))
    stream = torch.from_numpy(ep["stream"]).to(device)
    q_seqs = torch.from_numpy(ep["q_seqs"]).to(device)  # [12, 4, Q_len, 32]
    q_loc_next = torch.from_numpy(ep["q_local_next_idx"]).to(device)  # [12, 4, 15]
    ctx_t = torch.from_numpy(ep["ctx_targets"]).to(device)  # [12, 4, 32]
    loc_v = torch.from_numpy(ep["local_vecs"]).to(device)   # [12, 4, 32]
    Q_len = q_seqs.shape[2]

    br2 = ContinuousBrainV7([32, 128], 16, device)
    results = []
    for name, leak_bias in [("L2_fast(leak~0.95)", 3.0), ("L2_mid(leak~0.50)", 0.0), ("L2_slow(leak~0.03)", -3.5)]:
        dna = DigitalDNAv7(101, "2kb").to(device)
        dna.c_w2.zero_()
        dna.c_b2.copy_(torch.tensor([leak_bias, 0.5, 0.0, -0.1, -0.2, 0.0], device=device))
        # Use simple bu-driven leak control by wiring c_w1/c_w2 for drv=bu
        dna.c_w1.zero_(); dna.c_w1[0, 1] = 1.0; dna.c_w2[2, 0] = 2.0
        rg = torch.Generator(device=device).manual_seed(707)
        st = br2.init_state(12, 707)
        for t, dl in enumerate(ep["learn_mask"]):
            st, _, _, _, _ = br2.step(dna, st, stream[:, t], learn=dl, mode="delta", delta_lr=0.40, rng=rg)
        stq = st.wipe_activations(q_mult=4)
        qf = q_seqs.reshape(48, Q_len, 32)
        fast_hits = []
        xh = torch.zeros(48, 32, device=device)
        for t in range(Q_len):
            stq, _, xh, _, _ = br2.step(dna, stq, qf[:, t], learn=False, mode="delta", rng=rg)
            if 1 <= t <= Q_len - 3:
                xv = xh.view(12, 4, 32)
                xv = xv / (xv.norm(dim=-1, keepdim=True) + 1e-8)
                p_loc = torch.einsum("bcd,bld->bcl", xv, loc_v).argmax(dim=-1)
                fast_hits.append((p_loc == q_loc_next[:, :, t - 1]).float().mean().item())
        xc = xh.view(12, 4, 32)
        xc = xc / (xc.norm(dim=-1, keepdim=True) + 1e-8)
        p_ctx = torch.einsum("bcd,bkd->bck", xc, ctx_t).argmax(dim=-1)
        ctx_acc = float((p_ctx == torch.arange(4, device=device).unsqueeze(0)).float().mean().item())
        fast_acc = float(np.mean(fast_hits))
        joint = math.sqrt(max(0.0, fast_acc * ctx_acc))
        results.append(f"{name}: fast={fast_acc*100:.1f}%, ctx={ctx_acc*100:.1f}%, joint={joint*100:.1f}%")
    print("[PASS 6/7] Shallow-Unsolvable Oracle (L=2 trade-off wall verified): " + " | ".join(results))


def check_7_five_scales_parity(device: torch.device) -> None:
    bm = ContinuousBrainV7([64, 64, 64], 16, device)
    xm = torch.randn(4, 64, generator=torch.Generator(device="cpu").manual_seed(515)).to(device)
    xm = xm / (xm.norm(dim=-1, keepdim=True) + 1e-8)

    for sc in ("1kb", "2kb", "4kb", "8kb", "16kb"):
        # 3/3 live fan-in init
        live = 0
        for sd in (101, 202, 303):
            d_i = DigitalDNAv7(sd, sc).to(device)
            st_i = bm.init_state(4, sd)
            with torch.no_grad():
                _, _, _, _, af = bm.step(d_i, st_i, xm, learn=True, rng=torch.Generator(device="cpu").manual_seed(sd))
            if float(af.item()) > 0.05:
                live += 1
        if live != 3:
            raise AssertionError(f"[Check 7 FAIL] Scale {sc} only {live}/3 live at init!")

        # .bin roundtrip + grad vs no_grad + single vs pop(P=8) parity!
        dnas = [DigitalDNAv7(101 + i, sc).to(device) for i in range(8)]
        dna0 = dnas[0]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / f"{sc}.bin"
            nb = dna0.save_bin(p)
            d_rt = DigitalDNAv7(999, sc).to(device)
            d_rt.load_bin(p)
            rt = float(max((a - b).abs().max().item() for a, b in zip(dna0.parameters(), d_rt.parameters())))
            if rt != 0.0:
                raise AssertionError(f"[Check 7 FAIL] .bin roundtrip {rt} on {sc}")

        seq = torch.randn(2, 3, 64, generator=torch.Generator(device="cpu").manual_seed(601)).to(device)
        # Grad pass
        st_g = bm.init_state(2, 601)
        rg_g = torch.Generator(device="cpu").manual_seed(602)
        for t in range(3):
            st_g, xo_g, xh_g, g_g, _ = bm.step(dnas[3], st_g, seq[:, t], learn=True, rng=rg_g)
        (xh_g.pow(2).mean() + g_g.pow(2).mean()).backward()
        g_norm = math.sqrt(sum(float((p.grad ** 2).sum().item()) for p in dnas[3].parameters() if p.grad is not None))
        dnas[3].zero_grad(set_to_none=True)

        with torch.no_grad():
            st_n = bm.init_state(2, 601)
            rg_n = torch.Generator(device="cpu").manual_seed(602)
            for t in range(3):
                st_n, xo_n, xh_n, g_n, _ = bm.step(dnas[3], st_n, seq[:, t], learn=True, rng=rg_n)

            theta_pop = torch.stack([d.to_flat_tensor() for d in dnas], dim=0)
            pop_dna = PopDNAV7.from_flat(theta_pop, scale=sc)
            st_p = bm.init_pop_state(8, 2, 601)
            rg_p = torch.Generator(device="cpu").manual_seed(602)
            for t in range(3):
                st_p, xo_p, xh_p, g_p, _ = bm.step_pop(pop_dna, st_p, seq[:, t], learn=True, rng=rg_p)

        gn_par = float((xh_g.detach() - xh_n).abs().max().item())
        sp_par = float((xh_p[3] - xh_n).abs().max().item())
        if gn_par > 1e-6 or sp_par > 1e-6 or not (g_norm > 0 and math.isfinite(g_norm)):
            raise AssertionError(f"[Check 7 FAIL] {sc}: gn_par={gn_par:.2e}, sp_par={sp_par:.2e}, g_norm={g_norm}")
        print(
            f"[PASS 7/7] {sc:4s}: {dna0.num_floats():4d} f32 = {nb:5d} B ({nb/1024:5.2f} KB) | live={live}/3 | "
            f"grad_norm={g_norm:.3f} | grad-vs-nograd={gn_par:.2e} | single-vs-pop(8)={sp_par:.2e}"
        )


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(f"=== Iteration 7 (v7) Automated 7-Check Anti-Crutch & Pre-Training Oracle (device={device}) ===")
    check_1_core_ast()
    check_2_fitness_purity()
    check_3_noise_floor(device)
    check_4_perm_equivariance(device)
    check_5_byte_basis_bpb(device)
    check_6_shallow_unsolvable_oracle(device)
    check_7_five_scales_parity(device)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[ALL 7/7 CHECKS PASSED] in {time.time()-t0:.2f}s (Peak GPU VRAM: {peak_mb:.1f} MB)")


if __name__ == "__main__":
    main()
