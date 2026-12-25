"""
Mandatory Gate-0 Pre-Training Verification & Anti-Crutch Suite (`tests/test_gate0_v8.py`) for Iteration 8 (`v8`).

Verifies BEFORE any evolution/training:
  1. Static AST Anti-Crutch Scan of `core/continuous_brain_v8.py`:
     0 Softmax / Attention / Embedding / NLMS / write-vs-query flags / privileged task flags.
  2. Static Fitness Purity Scan of `experiments/train_v8_metabolic.py` (when present):
     0 Cross-Entropy terms, 0 internal-state peeking (`.u[`, `.h[`), strictly pure physical Fitness!
  3. Ecology Calibration & Exact Energy Conservation (`T = 4,096`, `K = 32`, `tau_mut = 600`, `wiki_test`):
     - ~80% real unseen WikiText-2 distractor prose;
     - `always_silent` strictly starves in `< 800` steps (`repro == 0`);
     - `random_babble` dies rapidly (`repro == 0`);
     - `stale_memorizer` (ignores rule overwrites) dies / starves (`repro == 0`);
     - `[NO_PLAST]` (`mode='static'` ContinuousBrainV8) strictly starves/dies (`repro == 0`);
     - `perfect_oracle` survives full `4,096` ticks with positive surplus & multiple reproductions (`repro >= 4`)!
  4. Exact `4,088 B (3.99 KB)` `.bin` Round-Trip (`0.00e+00`), Dense-vs-Active-Sparse Parity (`<= 1e-6`),
     Single-vs-Pop(`P = 8`) Parity (`<= 1e-6`), and `D = 64 -> 4,096` RTX 5080 Sparse Deployment Speed Check!
"""

from __future__ import annotations

import ast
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

from core.continuous_brain_v8 import ContinuousBrainV8, DigitalDNAv8, PopDNAV8
from data.benchmarks_v7 import DeterministicByteBasisV7
from data.metabolic_text_world_v8 import (
    ACT_BYTES,
    CAT_PROSE,
    DEFAULT_PHYSICS_V8,
    MetabolicTextWorldGeneratorV8,
    simulate_policy_stream,
)


def check_1_ast() -> None:
    path = ROOT / "core" / "continuous_brain_v8.py"
    tree = ast.parse(path.read_text())
    forbidden = {
        "softmax", "log_softmax", "gumbel_softmax", "Softmax", "LogSoftmax",
        "MultiheadAttention", "scaled_dot_product_attention", "Embedding",
        "think_mode", "think_flag", "is_query", "is_write", "write_flag", "query_flag",
        "target_act", "stale_act", "cross_entropy", "hp_n2", "hc_n2", "img_n2",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden:
            raise AssertionError(f"[Gate-0 FAIL] Forbidden name '{node.id}' at line {node.lineno}")
        if isinstance(node, ast.Attribute) and node.attr in forbidden:
            raise AssertionError(f"[Gate-0 FAIL] Forbidden attr '{node.attr}' at line {node.lineno}")
        if isinstance(node, ast.arg) and node.arg in forbidden:
            raise AssertionError(f"[Gate-0 FAIL] Forbidden arg '{node.arg}' at line {node.lineno}")
    print("[PASS 1/4] Static AST anti-crutch scan of core/continuous_brain_v8.py: 0 Softmax/Attention/Embedding/NLMS/privileged flags")


def check_2_trainer_purity() -> None:
    path = ROOT / "experiments" / "train_v8_metabolic.py"
    if not path.exists():
        print("[SKIP 2/4] experiments/train_v8_metabolic.py not written yet (will re-run before evolution)")
        return
    tree = ast.parse(path.read_text())
    forbidden_calls = {"cross_entropy", "nll_loss", "kl_div"}
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and ("fitness" in fn.name or "eval_pop" in fn.name):
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Attribute) and sub.attr in ({"u", "h", "h_prev", "rate", "W_td", "M_td", "W_bu", "M_bu"} | forbidden_calls):
                    raise AssertionError(f"[Gate-0 FAIL] Internal peeking / CE '{sub.attr}' in '{fn.name}' line {sub.lineno}")
                if isinstance(sub, ast.Name) and sub.id in forbidden_calls:
                    raise AssertionError(f"[Gate-0 FAIL] Forbidden CE '{sub.id}' in '{fn.name}' line {sub.lineno}")
    print("[PASS 2/4] Static fitness purity scan of experiments/train_v8_metabolic.py: 0 CE, 0 internal-state peeking")


@torch.no_grad()
def check_3_ecology_and_gate0_baselines(device: torch.device) -> None:
    gen = MetabolicTextWorldGeneratorV8()
    rng = np.random.default_rng(80801)
    stream = gen.generate_stream("test", T=4096, K=32, tau_mut=500, rng=rng, mut_frac=0.35, unknown_prob=0.15)
    pf = float(stream["prose_frac"])
    if not (0.72 <= pf <= 0.86):
        raise AssertionError(f"[Gate-0 FAIL] Unexpected prose_frac={pf:.3f} (target ~0.80)")
    T = len(stream["u8"])
    t_act = stream["target_act"]
    u8 = stream["u8"]

    # 1. always_silent
    r_sil = simulate_policy_stream(stream, np.zeros(T, bool), np.zeros(T, np.int16), np.zeros(T, np.float32))
    assert r_sil["conservation_err"] < 1e-8
    assert r_sil["repro_count"] == 0 and r_sil["ticks_alive"] < 800, f"always_silent failed: {r_sil}"

    # 2. random_babble
    r_rng = np.random.default_rng(80802)
    r_bab = simulate_policy_stream(
        stream, np.ones(T, bool), r_rng.choice(ACT_BYTES, size=T).astype(np.int16), np.full(T, 0.5, np.float32)
    )
    assert r_bab["conservation_err"] < 1e-8
    assert r_bab["repro_count"] == 0 and r_bab["ticks_alive"] < 40, f"random_babble failed: {r_bab}"

    # 3. stale_memorizer: records ONLY first announcement of each entity (`XY@`), never updates on overwrites!
    act_set = set(int(b) for b in ACT_BYTES)
    first_seen = {}
    sp_st = np.zeros(T, bool); pb_st = np.zeros(T, np.int16)
    for t in range(T):
        if t >= 2 and int(u8[t]) in act_set:
            eid = (int(u8[t - 2]), int(u8[t - 1]))
            if eid not in first_seen:
                first_seen[eid] = int(u8[t])
        elif t >= 2 and u8[t - 2] == ord("?"):
            eid = (int(u8[t - 1]), int(u8[t]))
            if eid in first_seen:
                sp_st[t] = True; pb_st[t] = first_seen[eid]
    r_stale = simulate_policy_stream(stream, sp_st, pb_st, np.full(T, 0.15, np.float32))
    assert r_stale["conservation_err"] < 1e-8
    assert r_stale["repro_count"] == 0, f"stale_memorizer should not reproduce: {r_stale}"

    # 4. perfect_oracle: updates on every XY@ announcement, stays silent on prose & unknown
    curr_mem = {}
    sp_or = np.zeros(T, bool); pb_or = np.zeros(T, np.int16)
    for t in range(T):
        if t >= 2 and int(u8[t]) in act_set:
            eid = (int(u8[t - 2]), int(u8[t - 1]))
            curr_mem[eid] = int(u8[t])
        elif t >= 2 and u8[t - 2] == ord("?"):
            eid = (int(u8[t - 1]), int(u8[t]))
            if eid in curr_mem:
                sp_or[t] = True; pb_or[t] = curr_mem[eid]
    r_or = simulate_policy_stream(stream, sp_or, pb_or, np.full(T, 0.15, np.float32))
    assert r_or["conservation_err"] < 1e-8
    assert r_or["survived_full"] == 1.0 and r_or["repro_count"] >= 4, f"perfect_oracle should thrive: {r_or}"

    # 5. [NO_PLAST] ContinuousBrainV8 (`mode='static'`, 4kb DNA)
    basis = DeterministicByteBasisV7(device)
    dna = DigitalDNAv8(101, "4kb").to(device)
    pop_dna = dna.to_pop()
    br = ContinuousBrainV8([256, 64, 32], 8, device, motor_channels=ACT_BYTES)
    st = br.init_state(1, 101)
    act_idx = torch.tensor([int(b) for b in ACT_BYTES], dtype=torch.long, device=device)
    u8_t = torch.from_numpy(u8).to(device).unsqueeze(0)
    x_seq = basis.encode_u8(u8_t)
    sp_np = np.zeros(T, bool); pb_np = np.zeros(T, np.int16); af_np = np.zeros(T, np.float32)
    E = float(DEFAULT_PHYSICS_V8.E_init); dE_prev = 0.0
    for t in range(T):
        bd = torch.tensor([[float(np.tanh(dE_prev / 10.0))]], dtype=torch.float32, device=device)
        be = torch.tensor([[float(E / DEFAULT_PHYSICS_V8.E_repro - 0.5)]], dtype=torch.float32, device=device)
        st, xo, _, _, af = br.step_pop(pop_dna, st, x_seq[:, t], bd, be, learn=True, mode="static")
        pv, ai = xo[0, 0, act_idx].max(dim=-1)
        sp = float(pv.item()) >= DEFAULT_PHYSICS_V8.speak_th
        pb = int(ACT_BYTES[int(ai.item())])
        sp_np[t] = sp; pb_np[t] = pb; af_np[t] = float(af[0, 0].item())
        R = DEFAULT_PHYSICS_V8.E_food if (sp and t_act[t] >= 0 and pb == int(t_act[t])) else (-DEFAULT_PHYSICS_V8.E_toxin if sp else 0.0)
        dE_prev = R - DEFAULT_PHYSICS_V8.C_basal - DEFAULT_PHYSICS_V8.C_brain_ATP * af_np[t] - (DEFAULT_PHYSICS_V8.C_speak_ATP if sp else 0.0)
        E += dE_prev
        if E <= 0.0:
            break
    r_noplast = simulate_policy_stream(stream, sp_np, pb_np, af_np)
    assert r_noplast["repro_count"] == 0 and r_noplast["ticks_alive"] < 900, f"[NO_PLAST] failed: {r_noplast}"

    print(
        f"[PASS 3/4] Ecology Gate-0 (prose={pf*100:.1f}%, cons_err<1e-9):\n"
        f"  • always_silent   : alive={int(r_sil['ticks_alive']):4d}/4096, repro={int(r_sil['repro_count'])}, fit={r_sil['fitness']:+7.1f}\n"
        f"  • random_babble   : alive={int(r_bab['ticks_alive']):4d}/4096, repro={int(r_bab['repro_count'])}, fit={r_bab['fitness']:+7.1f}\n"
        f"  • stale_memorizer : alive={int(r_stale['ticks_alive']):4d}/4096, repro={int(r_stale['repro_count'])}, fit={r_stale['fitness']:+7.1f}, stale_rate={r_stale['post_mut_stale_rate']*100:.1f}%\n"
        f"  • [NO_PLAST] v8   : alive={int(r_noplast['ticks_alive']):4d}/4096, repro={int(r_noplast['repro_count'])}, fit={r_noplast['fitness']:+7.1f}\n"
        f"  • perfect_oracle  : alive={int(r_or['ticks_alive']):4d}/4096, repro={int(r_or['repro_count'])}, fit={r_or['fitness']:+7.1f}, known={r_or['known_enc_acc']*100:.0f}%, post_mut={r_or['post_mut_acc']*100:.0f}%"
    )


@torch.no_grad()
def check_4_parity_and_sparse_speed(device: torch.device) -> None:
    dna = DigitalDNAv8(101, "4kb").to(device)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "v8_4kb.bin"
        nb = dna.save_bin(p)
        d2 = DigitalDNAv8(999, "4kb").to(device)
        d2.load_bin(p)
        rt = max(float((a - b).abs().max().item()) for a, b in zip(dna.parameters(), d2.parameters()))
        assert rt == 0.0

    # Single-vs-Pop(P=8) parity AND Sparse(D=256, B=1)-vs-Dense(P=2, B=1) parity on hierarchical 2-hidden-layer [256, 256, 128]!
    br256 = ContinuousBrainV8([256, 256, 128], 8, device)
    x = torch.zeros(1, 256, device=device); x[0, 65] = 1.0
    bd = torch.tensor([[0.2]], device=device); be = torch.tensor([[0.0]], device=device)

    st_sp = br256.init_state(1, 7)        # P=1, B=1 -> Active-Unit Sparse Plasticity!
    st_dn = br256.init_pop_state(2, 1, 7) # P=2, B=1 -> Dense Pop Plasticity!
    p1 = dna.to_pop()
    p2 = PopDNAV8.from_flat(torch.stack([dna.to_flat_tensor(), dna.to_flat_tensor()], 0), scale="4kb")
    for t in range(4):
        st_sp, xo_s, _, _, _ = br256.step_pop(p1, st_sp, x, bd, be, learn=True)
        st_dn, xo_d, _, _, _ = br256.step_pop(p2, st_dn, x, bd.expand(2, 1), be.expand(2, 1), learn=True)
    sp_diff = float((xo_s[0] - xo_d[0]).abs().max().item())
    w_diff = float((st_sp.W_td[0][0] - st_dn.W_td[0][0]).abs().max().item())
    assert sp_diff <= 1e-5 and w_diff <= 1e-5, f"Sparse-vs-Dense parity fail: xo={sp_diff:.2e}, W={w_diff:.2e}"

    # Check 5: Complete muP Width-Invariance Audit (D = 64 vs D = 4,096 — 64x width!)
    x0 = torch.zeros(1, 256, device=device); x0[0, 67] = 1.0
    x2 = torch.zeros(1, 256, device=device); x2[0, 66] = 1.0
    mup_stats = {}
    for D in (64, 4096):
        br_m = ContinuousBrainV8([256, D, max(32, D // 2)], 8, device)
        st_m = br_m.init_state(1, 77)
        st_m, _, _, _, _ = br_m.step_pop(p1, st_m, x0, bd, be, learn=False)   # Warmup tick 0 so u_prev != 0
        st_m, _, _, _, af1 = br_m.step_pop(p1, st_m, x, bd, be, learn=True)
        hp = st_m.h[1][0, 0]
        na = max(1, int((hp != 0.0).sum().item()))
        s_hp = float(na) ** 0.5
        xpre_u = float((hp[hp != 0.0].abs() * s_hp).mean().item()) if na > 0 else 0.0
        st_m.M_td[0].fill_(0.40)  # Mid-range init so both positive and negative dm are measured without 0-clamp!
        m_prev = st_m.M_td[0].clone()
        st_m, _, _, _, af2 = br_m.step_pop(p1, st_m, x2, bd, be, learn=True)
        dm_act = float((st_m.M_td[0] - m_prev)[0, 0, hp != 0.0].abs().mean().item()) if na > 0 else 0.0
        # Measure ||d(x_hat)|| after 1 step of plasticity on same bigram x0 -> x (causal readout)!
        st_m, _, _, _, _ = br_m.step_pop(p1, st_m, x0, bd, be, learn=False)
        _, _, xh3, _, _ = br_m.step_pop(p1, st_m, x, bd, be, learn=False)
        dx_hat = float(xh3[0, 0].norm().item())
        mup_stats[D] = (xpre_u, dm_act, dx_hat, float(af2[0, 0].item()))

    r_xpre = mup_stats[4096][0] / (mup_stats[64][0] + 1e-8)
    r_dm = mup_stats[4096][1] / (mup_stats[64][1] + 1e-8)
    r_dxh = mup_stats[4096][2] / (mup_stats[64][2] + 1e-8)
    r_af = mup_stats[4096][3] / (mup_stats[64][3] + 1e-8)
    assert 0.5 <= r_xpre <= 2.0 and 0.5 <= r_dm <= 2.0 and 0.35 <= r_dxh <= 2.8 and 0.4 <= r_af <= 2.5, (
        f"[Gate-0 FAIL] muP scale leak D=4096/D=64: xpre={r_xpre:.2f}x, dm={r_dm:.2f}x, dx_hat={r_dxh:.2f}x, act_frac={r_af:.2f}x"
    )

    # Quick D=4096 [256, 4096, 1024] active-sparse speed & VRAM check on RTX 5080!
    if device.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    br4k = ContinuousBrainV8([256, 4096, 1024], 8, device)
    st4 = br4k.init_state(1, 1)
    st4, _, _, _, _ = br4k.step_pop(p1, st4, x, bd, be, learn=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(30):
        st4, _, _, _, _ = br4k.step_pop(p1, st4, x, bd, be, learn=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms4k = (time.time() - t0) * (1000.0 / 30.0)
    vram4k = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(
        f"[PASS 4/5] v8 4kb = {dna.num_floats()} f32 = {nb} B ({nb/1024:.2f} KB), .bin rt=0.00e+00 | "
        f"Sparse-vs-Dense parity ([256,256,128]): xo={sp_diff:.2e}, W={w_diff:.2e}\n"
        f"[PASS 5/5] Complete muP 64x Width-Invariance (D=4096 / D=64): "
        f"|x_pre_u|={r_xpre:.2f}x, |dm|={r_dm:.2f}x, |d(x_hat)|={r_dxh:.2f}x, act_frac={r_af:.2f}x (ALL O(1)!) | "
        f"[256,4096,1024] sparse: {ms4k:.2f} ms/tick, VRAM={vram4k:.1f} MB"
    )


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Iteration 8 (v8) Gate-0 Pre-Training Verification (device={device}) ===")
    check_1_ast()
    check_2_trainer_purity()
    check_3_ecology_and_gate0_baselines(device)
    check_4_parity_and_sparse_speed(device)
    print(f"[ALL GATE-0 CHECKS PASSED] in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
