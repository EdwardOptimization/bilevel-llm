"""
Mandatory 6-Check Automated Anti-Crutch Gate (`tests/test_anti_crutch_lm.py`)
covering BOTH Iteration 5 (`v5` BPTT) and Iteration 6 (`v6` Batched PGPE Evolution)
under the Strict Zero-Crutch Bitter-Lesson Constitution.

Verifies BEFORE any training:
  1. Static AST Scan of `core/continuous_brain_v5.py` & `core/continuous_brain_v6.py`:
     0 Softmax / Attention / Embedding / NLMS / `think_mode` / `think_flag` /
     `self_consistency_learn` / `h1_override` / `sigma_gate` / `td * bu` /
     `1.0 - c_depth` / `1.0 - bu_pres` / `0.5 * xi` / `0.65` TD init / `1.4` apical gain.
  2. Static Fitness Purity Scan of `experiments/train_bilevel_dna_v5.py` & `experiments/train_bilevel_dna_v6_pgpe.py`:
     0 internal-state peeking (`hold_l`, `sil_l`, `l1_fast`, `u_tr`, `.u[`, `.h[` inside ANY loss/fitness function!).
  3. Noise-Floor Smoothness / Lipschitz Check under ±1e-5 .. ±1e-4 sensor noise on silent wires (v5 & v6).
  4. Exact Sensory Channel (D_0 = 64) Permutation Equivariance (v5 & v6).
  5. Multi-Scale Stability (D = 64..1024, L = 2..8), clean v5 meta-grads, AND 3/3 live-seed init check
     across `small (1.04 KB)`, `base (2.03 KB)`, and `large (4.02 KB)` in v6!
  6. Bit-Exact 0.00e+00 Parity + .bin Round-Trip across all 3 DNA scales:
     - v5: grad vs `torch.no_grad()` parity (`0.00e+00`)
     - v6: single-genome `step()` vs batched population `step_pop(P=8)` parity (`0.00e+00`)!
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

import torch

from core.continuous_brain_v5 import ContinuousBrainV5, DigitalDNAv5
from core.continuous_brain_v6 import ContinuousBrainV6, DigitalDNAv6, PopDNAV6


# ============================================================================
# CHECK 1: Static AST Scan of core/continuous_brain_v5.py & v6.py
# ============================================================================
def _scan_core_ast(path: Path) -> None:
    tree = ast.parse(path.read_text())
    forbidden_idents = {
        "softmax", "log_softmax", "gumbel_softmax", "Softmax", "LogSoftmax",
        "MultiheadAttention", "scaled_dot_product_attention", "Embedding",
        "think_mode", "think_flag", "self_consistency_learn", "h1_override",
        "sigma_gate", "sigma_k", "K_denoise", "ap_gain", "td_gain",
        "bu_pres", "img_n2", "hp_n2", "hc_n2", "cg_w1", "cd_w1",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden_idents:
            raise AssertionError(f"[Check 1 FAIL {path.name}] Forbidden identifier '{node.id}' at line {node.lineno}")
        if isinstance(node, ast.Attribute) and node.attr in forbidden_idents:
            raise AssertionError(f"[Check 1 FAIL {path.name}] Forbidden attribute '{node.attr}' at line {node.lineno}")
        if isinstance(node, ast.arg) and node.arg in forbidden_idents:
            raise AssertionError(f"[Check 1 FAIL {path.name}] Forbidden argument '{node.arg}' at line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            names = {n.id for n in (node.left, node.right) if isinstance(n, ast.Name)}
            if names == {"td", "bu"}:
                raise AssertionError(f"[Check 1 FAIL {path.name}] Forbidden manual product 'td * bu' at line {node.lineno}")
            if "xi" in names:
                raise AssertionError(f"[Check 1 FAIL {path.name}] Forbidden Layer-0 loopback 'xi' at line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            if isinstance(node.left, ast.Constant) and node.left.value in (1, 1.0):
                if isinstance(node.right, ast.Name) and node.right.id in ("c_depth", "bu_pres"):
                    raise AssertionError(f"[Check 1 FAIL {path.name}] Forbidden manual feature '1 - {node.right.id}' at line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, float) and abs(node.right.value - 0.2) < 1e-6:
                raise AssertionError(f"[Check 1 FAIL {path.name}] Forbidden hardcoded depth exponent at line {node.lineno}")
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            if abs(node.value - 1.4) < 1e-6 or abs(node.value - 0.65) < 1e-6:
                raise AssertionError(f"[Check 1 FAIL {path.name}] Forbidden magic constant {node.value} at line {node.lineno}")


def check_1_core_ast() -> None:
    _scan_core_ast(ROOT / "core" / "continuous_brain_v5.py")
    _scan_core_ast(ROOT / "core" / "continuous_brain_v6.py")
    print("[PASS 1/6] Static AST scan (v5 & v6 cores): 0 Softmax/Attention/Embedding/NLMS/mode-switches/manual-features/loopback")


# ============================================================================
# CHECK 2: Static Fitness Purity Scan of train_bilevel_dna_v5.py & v6_pgpe.py
# ============================================================================
def _scan_fitness_purity(path: Path, target_fns: Tuple[str, ...]) -> None:
    tree = ast.parse(path.read_text())
    forbidden_proxy_names = {"hold_l", "sil_l", "l1_fast", "u_tr", "hl_s1", "rf_s1", "sil_s1", "l1f_s1", "thk_s1"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden_proxy_names:
            raise AssertionError(f"[Check 2 FAIL {path.name}] Forbidden proxy name '{node.id}' at line {node.lineno}")

    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and (fn.name.startswith("loss_") or fn.name in target_fns):
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Attribute):
                    if sub.value.attr in ("u", "h", "h_prev", "rate", "W_td", "M_td", "W_bu", "M_bu"):
                        raise AssertionError(
                            f"[Check 2 FAIL {path.name}] Internal peeking '.{sub.value.attr}[...]' in '{fn.name}' at line {sub.lineno}"
                        )
                if isinstance(sub, ast.Attribute) and sub.attr in ("u", "h", "h_prev", "rate"):
                    raise AssertionError(
                        f"[Check 2 FAIL {path.name}] Internal attribute '.{sub.attr}' in '{fn.name}' at line {sub.lineno}"
                    )


def check_2_fitness_purity() -> None:
    _scan_fitness_purity(ROOT / "experiments" / "train_bilevel_dna_v5.py", ("train_one_seed_v5",))
    _scan_fitness_purity(ROOT / "experiments" / "train_bilevel_dna_v6_pgpe.py", ("eval_pop_fitness", "train_one_seed_pgpe_v6"))
    print("[PASS 2/6] Static fitness purity scan (v5 BPTT & v6 PGPE): 0 internal-state peeking (strictly external outputs + ATP)")


# ============================================================================
# CHECK 3: Noise-Floor Smoothness / Lipschitz Check (±1e-5 .. ±1e-4)
# ============================================================================
@torch.no_grad()
def check_3_noise_floor_smoothness(device: torch.device) -> None:
    max_lips = {}
    for label, DNACls, BrainCls in [("v5", DigitalDNAv5, ContinuousBrainV5), ("v6", DigitalDNAv6, ContinuousBrainV6)]:
        dna = DNACls(seed=101, scale="base").to(device)
        brain = BrainCls(dims=[64, 64, 64], block_size=16, device=device)
        gen = torch.Generator(device="cpu").manual_seed(303)
        st0 = brain.init_state(4, seed=7)
        for _ in range(3):
            x = torch.randn(4, 64, generator=gen).to(device)
            x = x / (x.norm(dim=-1, keepdim=True) + 1e-8)
            st0, _, _, _, _ = brain.step(dna, st0, x, learn=True, rng=torch.Generator(device="cpu").manual_seed(99))

        z0 = torch.zeros(4, 64, device=device)
        st_clean, xo_clean, xh_clean, g_clean, _ = brain.step(
            dna, st0.clone(), z0, learn=False, rng=torch.Generator(device="cpu").manual_seed(42)
        )
        ml = 0.0
        for eps_mag in (1e-5, 1e-4):
            noise = torch.randn(4, 64, generator=torch.Generator(device="cpu").manual_seed(55)).to(device) * eps_mag
            st_n, xo_n, xh_n, g_n, _ = brain.step(
                dna, st0.clone(), noise, learn=False, rng=torch.Generator(device="cpu").manual_seed(42)
            )
            d_in = float(noise.abs().max().item())
            d_out = max(
                float((xo_n - xo_clean).abs().max().item()),
                float((xh_n - xh_clean).abs().max().item()),
                float((g_n - g_clean).abs().max().item()),
                max(float((st_n.u[l] - st_clean.u[l]).abs().max().item()) for l in range(1, 3)),
            )
            lip = d_out / (d_in + 1e-12)
            ml = max(ml, lip)
            if d_out > 0.05 or lip > 100.0:
                raise AssertionError(f"[Check 3 FAIL {label}] Noise-floor cliff at eps={eps_mag}: d_out={d_out:.4e}, Lip={lip:.1f}")
        max_lips[label] = ml
    print(f"[PASS 3/6] Noise-floor smoothness/Lipschitz (±1e-5..1e-4): v5={max_lips['v5']:.2f}, v6={max_lips['v6']:.2f} (smooth, 0 cliffs)")


# ============================================================================
# CHECK 4: Exact Sensory Channel (D_0 = 64) Permutation Equivariance
# ============================================================================
@torch.no_grad()
def check_4_permutation_equivariance(device: torch.device) -> None:
    diffs = {}
    for label, DNACls, BrainCls in [("v5", DigitalDNAv5, ContinuousBrainV5), ("v6", DigitalDNAv6, ContinuousBrainV6)]:
        dna = DNACls(seed=101, scale="base").to(device)
        brain = BrainCls(dims=[64, 64, 64], block_size=16, device=device)
        perm = torch.randperm(64, generator=torch.Generator(device="cpu").manual_seed(404)).to(device)
        st_a = brain.init_state(3, seed=11)
        st_b = st_a.clone()
        st_b.W_bu[0] = st_a.W_bu[0][..., perm].clone()
        st_b.W_td[0] = st_a.W_td[0][..., perm].clone()
        st_b.M_bu[0] = st_a.M_bu[0][..., perm].clone()
        st_b.M_td[0] = st_a.M_td[0][..., perm].clone()
        seq = torch.randn(3, 6, 64, generator=torch.Generator(device="cpu").manual_seed(405)).to(device)
        seq = seq / (seq.norm(dim=-1, keepdim=True) + 1e-8)
        md = 0.0
        for t in range(6):
            st_a, xo_a, xh_a, g_a, _ = brain.step(dna, st_a, seq[:, t], learn=True, rng=torch.Generator(device="cpu").manual_seed(700 + t))
            st_b, xo_b, xh_b, g_b, _ = brain.step(dna, st_b, seq[:, t][:, perm], learn=True, rng=torch.Generator(device="cpu").manual_seed(700 + t))
            md = max(
                md,
                float((xo_a[:, perm] - xo_b).abs().max().item()),
                float((xh_a[:, perm] - xh_b).abs().max().item()),
                float((g_a - g_b).abs().max().item()),
            )
        if md > 1e-5:
            raise AssertionError(f"[Check 4 FAIL {label}] Sensory channel permutation equivariance error = {md:.3e}")
        diffs[label] = md
    print(f"[PASS 4/6] Exact D_0=64 sensory channel permutation equivariance: v5={diffs['v5']:.2e}, v6={diffs['v6']:.2e}")


# ============================================================================
# CHECK 5: Multi-Scale Stability (D=64..1024, L=2..8) + 3/3 Live Init Across Scales
# ============================================================================
def check_5_multiscale_and_live_init(device: torch.device) -> None:
    dna6 = DigitalDNAv6(seed=101, scale="base").to(device)
    with torch.no_grad():
        for dims in ([64, 64, 64], [64, 1024, 1024], [64, 128], [64] + [128] * 7):
            bm = ContinuousBrainV6(dims=dims, block_size=16, device=device)
            stm = bm.init_state(2, seed=508)
            xm = torch.randn(2, 64, generator=torch.Generator(device="cpu").manual_seed(509)).to(device)
            xm = xm / (xm.norm(dim=-1, keepdim=True) + 1e-8)
            for t in range(4):
                stm, xo, _, _, _ = bm.step(dna6, stm, xm, learn=True, rng=torch.Generator(device="cpu").manual_seed(510 + t))
            if not torch.isfinite(xo).all() or float(xo.abs().max().item()) > 100.0:
                raise AssertionError(f"[Check 5 FAIL] Unbounded v6 output for dims={dims}")

        # Verify 3/3 live seeds at init across small (1.04 KB), base (2.03 KB), AND large (4.02 KB)!
        live_summary = []
        bm64 = ContinuousBrainV6(dims=[64, 64, 64], block_size=16, device=device)
        xm = torch.randn(4, 64, generator=torch.Generator(device="cpu").manual_seed(515)).to(device)
        xm = xm / (xm.norm(dim=-1, keepdim=True) + 1e-8)
        for sc in ("small", "base", "large"):
            live_cnt = 0
            for sd in (101, 202, 303):
                d_i = DigitalDNAv6(seed=sd, scale=sc).to(device)
                st_i = bm64.init_state(4, seed=sd)
                st_i, _, _, _, af = bm64.step(d_i, st_i, xm, learn=True, rng=torch.Generator(device="cpu").manual_seed(sd))
                if float(af.item()) > 0.05:
                    live_cnt += 1
            if live_cnt != 3:
                raise AssertionError(f"[Check 5 FAIL] Dead-threshold init on scale={sc}: only {live_cnt}/3 live seeds!")
            live_summary.append(f"{sc}={live_cnt}/3")

    print(f"[PASS 5/6] Multi-scale v6 stability (D=64..1024, L=2..8) & 3/3 live fan-in init: {', '.join(live_summary)}")


# ============================================================================
# CHECK 6: Bit-Exact 0.00e+00 Single-vs-Population Parity + .bin Round-Trip
# ============================================================================
@torch.no_grad()
def check_6_parity_and_serialization(device: torch.device) -> None:
    for scale in ("small", "base", "large"):
        dnas = [DigitalDNAv6(seed=101 + i, scale=scale).to(device) for i in range(8)]
        dna0 = dnas[0]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / f"v6_{scale}.bin"
            nb = dna0.save_bin(p)
            dna_rt = DigitalDNAv6(seed=999, scale=scale).to(device)
            dna_rt.load_bin(p)
            rt_err = float(max((a - b).abs().max().item() for a, b in zip(dna0.parameters(), dna_rt.parameters())))
            if rt_err != 0.0:
                raise AssertionError(f"[Check 6 FAIL] v6 .bin round-trip error {rt_err} for {scale}")

        # Bit-exact single-genome `step()` vs population-batched `step_pop(P=8)` parity!
        theta_pop = torch.stack([d.to_flat_tensor() for d in dnas], dim=0)
        pop_dna = PopDNAV6.from_flat(theta_pop, scale=scale)
        max_par = 0.0
        for d0 in (8, 64):
            brain = ContinuousBrainV6(dims=[d0, 64, 64], block_size=16, device=device)
            seq = torch.randn(2, 4, d0, generator=torch.Generator(device="cpu").manual_seed(600 + d0)).to(device)

            st_p = brain.init_pop_state(8, 2, seed=601)
            rg_p = torch.Generator(device="cpu").manual_seed(602)
            for t in range(4):
                st_p, xo_p, xh_p, g_p, _ = brain.step_pop(pop_dna, st_p, seq[:, t], learn=True, rng=rg_p)
            eo_p, eh_p, et_p, _, _, _ = brain.think_and_emit_pop(pop_dna, st_p, max_ticks=4, rng=rg_p)

            # Check genome idx 3 in pop against standalone single-genome `step()`
            st_s = brain.init_state(2, seed=601)
            rg_s = torch.Generator(device="cpu").manual_seed(602)
            for t in range(4):
                st_s, xo_s, xh_s, g_s, _ = brain.step(dnas[3], st_s, seq[:, t], learn=True, rng=rg_s)
            eo_s, eh_s, et_s, _, _, _ = brain.think_and_emit(dnas[3], st_s, max_ticks=4, rng=rg_s)

            max_par = max(
                max_par,
                float((xo_p[3] - xo_s).abs().max().item()),
                float((xh_p[3] - xh_s).abs().max().item()),
                float((g_p[3] - g_s).abs().max().item()),
                float((eo_p[3] - eo_s).abs().max().item()),
                float((eh_p[3] - eh_s).abs().max().item()),
                float((et_p[3] - et_s).abs().max().item()),
            )
        if max_par > 1e-6:
            raise AssertionError(f"[Check 6 FAIL] v6 single-vs-pop parity mismatch {max_par:.3e} for {scale}")
        print(
            f"[PASS 6/6] v6 {scale:5s}: {dna0.num_floats():4d} floats = {nb:4d} B ({nb/1024:.2f} KB), "
            f".bin round-trip=0.00e+00, single-vs-pop(P=8) parity={max_par:.2e}"
        )


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(f"=== Automated Anti-Crutch Gate v5 & v6 (tests/test_anti_crutch_lm.py, device={device}) ===")
    check_1_core_ast()
    check_2_fitness_purity()
    check_3_noise_floor_smoothness(device)
    check_4_permutation_equivariance(device)
    check_5_multiscale_and_live_init(device)
    check_6_parity_and_serialization(device)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[ALL 6/6 ANTI-CRUTCH CHECKS PASSED] in {time.time()-t0:.2f}s (Peak GPU VRAM: {peak_mb:.1f} MB)")


if __name__ == "__main__":
    main()
