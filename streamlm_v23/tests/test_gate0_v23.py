"""
StreamLM v23 — 12/12 Gate-0 Anti-Crutch (incl. ZERO hardcoded sensory-fraction constants),
Evolved Surface/Deep Cortical Morphogenesis (`dev_p[0..3]`), Attwell-Laughlin `c_plast_atp`,
All-or-Nothing Terminal Payoff Dominance, Arbitrary 1..4-Tick Shared-Prefix Recency Oracle,
Matched-Cycle L3 Forward+Late Audit, CPU Throughput, PyTorch<->C++17 Parity &
100,000-Byte Non-Senescent Steady-State Drift Gate (`tests/test_gate0_v23.py`).
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.symbolic_ecology_v23 import (  # noqa: E402
    ACT_BYTES,
    WIN_COMP_2FAC,
    WIN_FLOW_2HOP,
    WIN_FLOW_2HOP_LATE,
    WIN_FLOW_3HOP,
    WIN_FLOW_3HOP_LATE,
    WIN_KNOWN_1HOP,
    WIN_MULTI_TRUST,
    SymbolicEcologyGeneratorV23,
    compile_streamlm_v23_libs,
    dna_float_count_v23,
    eval_marathon_cpu_v23,
    eval_pop_on_batch_v23,
)
from experiments.evolve_streamlm_v23 import (  # noqa: E402
    duplicate_dna_jitter_v23,
    init_decrutched_dna_v23,
)
from experiments.meta_warmup_v23 import (  # noqa: E402
    verify_torch_vs_cpp_parity,
)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[Gate-0 v23 FAIL] {msg}")


def run_speaker_blind_recency_oracle(batch: dict) -> dict:
    """Arbitrary 1..4-byte variable-length key Speaker-Blind Recency Oracle on L4."""
    act_lut = {int(b): idx for idx, b in enumerate(ACT_BYTES)}
    u8_b = batch["u8"]
    wid_b = batch["win_id"]
    wtgt_b = batch["win_tgt"]
    wcat_b = batch["win_cat"]
    nw_b = batch["num_wins"]

    B, T = u8_b.shape
    tot_uncens = 0
    ok_uncens = 0
    net_ft_live_sum = 0.0
    net_ft_uncens_sum = 0.0
    repro_tot = 0

    for b in range(B):
        u8 = u8_b[b]
        wid = wid_b[b]
        wtgt = wtgt_b[b]
        wcat = wcat_b[b]
        nw = int(nw_b[b])

        mem = {}
        E = 100.0
        alive = True
        answered = set()
        t = 0
        while t < T:
            ch = int(u8[t])
            # Parse rule: <1..4 ID bytes >=160> <1..4 zeros> <ACT byte> (not preceded by '?')
            if ch >= 160 and (t == 0 or (int(u8[t - 1]) < 160 and int(u8[t - 1]) != ord("?"))):
                k_end = t
                while k_end < T and k_end < t + 4 and int(u8[k_end]) >= 160:
                    k_end += 1
                z_end = k_end
                while z_end < T and z_end < k_end + 5 and int(u8[z_end]) == 0:
                    z_end += 1
                if z_end > k_end and z_end < T and int(u8[z_end]) in act_lut:
                    key = tuple(int(x) for x in u8[t:k_end])
                    mem[key] = act_lut[int(u8[z_end])]

            w = int(wid[t])
            if 0 <= w < nw and w not in answered:
                answered.add(w)
                # Extract variable-length key immediately before '?' ... 0
                q_end = t - 1  # expected 0
                k_start = q_end - 1
                while k_start >= 0 and int(u8[k_start]) >= 160:
                    k_start -= 1
                key = tuple(int(x) for x in u8[k_start + 1 : q_end])
                pred = mem.get(key, -1)
                tgt = int(wtgt[w, 0])
                cat = int(wcat[w])
                if cat == WIN_MULTI_TRUST:
                    tot_uncens += 1
                    if pred >= 0 and pred == tgt:
                        ok_uncens += 1
                        net_ft_uncens_sum += 24.0
                    elif pred >= 0:
                        net_ft_uncens_sum -= 32.0
                if alive and pred >= 0:
                    if pred == tgt:
                        E += 24.0 - 0.22
                        net_ft_live_sum += 24.0
                    else:
                        E -= 32.0 + 0.22
                        net_ft_live_sum -= 32.0
            if alive:
                E -= 0.052
                while E >= 520.0:
                    E -= 140.0
                    repro_tot += 1
                if E <= 0.0:
                    E = 0.0
                    alive = False
            t += 1

    return {
        "contested_tot": tot_uncens,
        "contested_ok": ok_uncens,
        "contested_acc": float(ok_uncens) / max(1, tot_uncens),
        "net_ft_uncens_mean": net_ft_uncens_sum / float(B),
        "net_ft_live_mean": net_ft_live_sum / float(B),
        "repro_total": repro_tot,
    }


def _strip_cpp_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def _strip_py_comments(src: str) -> str:
    return re.sub(r"#[^\n]*", "", src)


def check_0_static_bitter_lesson_and_hygiene() -> None:
    banned_crutch_tokens = [
        "cur_ff",
        "shunt_cc",
        "cort_plast_gate",
        "assoc_g",
        "pre_gain",
        "phasic_bnd",
        "G_omega",
        "softmax",
        "attention",
        "cross_entropy",
        "24.0",
    ]
    crutch_targets = [
        (ROOT / "core" / "streamlm_v23.hpp", _strip_cpp_comments),
        (ROOT / "engine" / "streamlm_v23_gpu.cu", _strip_cpp_comments),
        (ROOT / "experiments" / "evolve_streamlm_v23.py", _strip_py_comments),
    ]
    for path, stripper in crutch_targets:
        code = stripper(path.read_text(encoding="utf-8"))
        for tok in banned_crutch_tokens:
            check(tok not in code, f"Banned Bitter-Lesson crutch token '{tok}' found in {path.relative_to(ROOT)}")

    banned_purified_tokens = [
        "cortical_th_scale",
        "elig_slow",
        "elig_post_slow",
        "ca_slow",
        "g_nmda",
        "mg_unblock",
        "c_b2",
        "cb2",
    ]
    purified_targets = [
        (ROOT / "core" / "streamlm_v23.hpp", _strip_cpp_comments),
        (ROOT / "engine" / "streamlm_v23_gpu.cu", _strip_cpp_comments),
        (ROOT / "experiments" / "evolve_streamlm_v23.py", _strip_py_comments),
        (ROOT / "experiments" / "meta_warmup_v23.py", _strip_py_comments),
    ]
    for path, stripper in purified_targets:
        code = stripper(path.read_text(encoding="utf-8"))
        for tok in banned_purified_tokens:
            check(tok not in code, f"Banned purified token '{tok}' found in {path.relative_to(ROOT)}")

    mw_path = ROOT / "experiments" / "meta_warmup_v23.py"
    mw_src = mw_path.read_text(encoding="utf-8")
    mw_lines = mw_src.splitlines()
    tree = ast.parse(mw_src)
    banned_meta_tokens = [
        "WIN_FLOW_2HOP", "WIN_FLOW_3HOP", "WIN_FLOW_2HOP_LATE", "WIN_FLOW_3HOP_LATE",
        "WIN_MULTI_TRUST", "flow_2hop_acc", "flow_3hop_acc", "trust_acc", "wage_loc",
    ]
    checked_fns = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("metabolic_meta_bptt_loss", "eval_cpp_multistage_val"):
            checked_fns.add(node.name)
            fn_code = _strip_py_comments("\n".join(mw_lines[node.lineno - 1 : node.end_lineno]))
            for tok in banned_meta_tokens:
                check(tok not in fn_code, f"Banned Stage-A peeking token '{tok}' found in {node.name}()")
    check(checked_fns == {"metabolic_meta_bptt_loss", "eval_cpp_multistage_val"},
          f"Missing Stage-A functions for AST check: {checked_fns}")

    forbidden_hygiene = ["/" + "home/", "/" + "root/", "/" + "mnt/" + "deepflow", "SSH_" + "PASSWORD"]
    for ext in ("*.hpp", "*.cpp", "*.cu", "*.py", "*.sh"):
        for path in sorted(ROOT.rglob(ext)):
            if path.resolve() == Path(__file__).resolve():
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            for pat in forbidden_hygiene:
                check(pat not in txt, f"Leaked hygiene token '{pat}' found in {path.relative_to(ROOT)}")
    print("  [Check 0]   Static Bitter-Lesson Anti-Crutch, Anti-Peeking & Hygiene: PASS")


def check_0b_cuda_simt_hygiene() -> None:
    """Permanent Static CUDA SIMT & Occupancy Hygiene Gate on engine/streamlm_v23_gpu.cu."""
    cu_path = ROOT / "engine" / "streamlm_v23_gpu.cu"
    cu_code = _strip_cpp_comments(cu_path.read_text(encoding="utf-8"))

    m_thr = re.search(r"SLM23_GPU_THREADS\s*=\s*(\d+)", cu_code)
    check(m_thr is not None and int(m_thr.group(1)) >= 128,
          f"SLM23_GPU_THREADS must be >= 128 in {cu_path.name}")

    m_dna_struct = re.search(r"struct\s+Gpu\w*Dna\w*\s*\{(.*?)\};", cu_code, flags=re.S)
    check(m_dna_struct is not None, f"DNA smem view struct missing in {cu_path.name}")
    check("SLM23_MAX_H" not in m_dna_struct.group(1),
          f"Static SLM23_MAX_H array found inside GPU DNA smem struct (must use dynamic extern __shared__!)")
    check("extern __shared__" in cu_code, f"Dynamic extern __shared__ missing in {cu_path.name}")

    check("for (int j = tid;" not in cu_code,
          f"Uncoalesced row-strided 'for (int j = tid;' found in {cu_path.name} Step-4 plasticity!")

    # Extract ALL per-tick loops `for (int t = 0; t < T; ++t) { ... }` (both 256 & 1k kernels)
    # and verify NO `if (tid == 0)` wraps n_max / s_n_awake scans!
    search_pos = 0
    n_kernels_checked = 0
    while True:
        tick_start = cu_code.find("for (int t = 0; t < T; ++t)", search_pos)
        if tick_start < 0:
            break
        post_pos = cu_code.find("if (!s_keep_alive) break;", tick_start)
        check(post_pos > tick_start, f"Per-tick loop end marker not found in {cu_path.name}")
        tick_body = cu_code[tick_start:post_pos]
        n_kernels_checked += 1

        idx = 0
        while True:
            pos = tick_body.find("if (tid == 0)", idx)
            if pos < 0:
                break
            brace_open = tick_body.find("{", pos)
            check(brace_open > pos, "Malformed if (tid == 0) block")
            depth = 0
            end_pos = brace_open
            for k in range(brace_open, len(tick_body)):
                if tick_body[k] == "{":
                    depth += 1
                elif tick_body[k] == "}":
                    depth -= 1
                    if depth == 0:
                        end_pos = k
                        break
            blk = tick_body[brace_open : end_pos + 1]
            check(not re.search(r"for\s*\([^;]*;\s*[^;]*<\s*n_max\b", blk),
                  f"Serial 'for (... < n_max)' node scan found inside 'if (tid == 0)' per-tick block!")
            check(not re.search(r"for\s*\([^;]*;\s*[^;]*<\s*s_n_awake\b", blk),
                  f"Serial 'for (... < s_n_awake)' node scan found inside 'if (tid == 0)' per-tick block!")
            idx = end_pos + 1
        search_pos = post_pos + 1
    check(n_kernels_checked >= 2, f"Expected >= 2 GPU kernels (256 + 1k) in {cu_path.name}, found {n_kernels_checked}")
    print(f"  [Check 0b]  Static CUDA SIMT & Occupancy Hygiene (threads={m_thr.group(1)}, {n_kernels_checked} kernels, dynamic smem, 0 serial scans): PASS")


def check_0c_morphogenesis_anti_hardcoding() -> None:
    """Permanent Static Bitter-Lesson Morphogenesis Anti-Hardcoding Check on core/streamlm_v23.hpp."""
    hpp_code = _strip_cpp_comments((ROOT / "core" / "streamlm_v23.hpp").read_text(encoding="utf-8"))

    m_sr = re.search(r"bool is_sensory_recipient\([^)]*\)[^{]*\{([^}]*)\}", hpp_code, flags=re.S)
    check(m_sr is not None, "is_sensory_recipient() missing in core/streamlm_v23.hpp")
    sr_body = m_sr.group(1)
    check("dev_p[0]" in sr_body, "is_sensory_recipient() must be governed by evolved dev_p[0]")
    for bad_c in ("0.8", "0.2", "32", "N_max", "N_hid", "n_hid"):
        check(bad_c not in sr_body, f"Hardcoded sensory-split token '{bad_c}' found in is_sensory_recipient()")

    m_bw = re.search(r"int8_t birth_weight_q\([^)]*\)[^{]*\{(.*?)\n  \}", hpp_code, flags=re.S)
    check(m_bw is not None, "birth_weight_q() missing in core/streamlm_v23.hpp")
    bw_body = m_bw.group(1)
    check("0.65" not in bw_body, "Hardcoded 0.65 sensory birth scale found in birth_weight_q()")
    for tok in ("dev_p[1]", "dev_p[2]", "dev_p[3]"):
        check(tok in bw_body, f"Evolved morphogenesis parameter '{tok}' missing in birth_weight_q()")

    m_bs2 = re.search(r"int8_t birth_s2_q\([^)]*\)[^{]*\{(.*?)\n  \}", hpp_code, flags=re.S)
    check(m_bs2 is not None, "birth_s2_q() missing in core/streamlm_v23.hpp")
    bs2_body = m_bs2.group(1)
    check("dev_p[1]" in bs2_body, "Evolved dev_p[1] missing in birth_s2_q()")
    check("Real(1.0)" not in bs2_body and "Real(1)" not in bs2_body,
          "Hardcoded S2=1.0 sensory lock found in birth_s2_q()")
    print("  [Check 0c]  Static Bitter-Lesson Morphogenesis Anti-Hardcoding (dev_p[0..3], 0 hardcoded splits/0.65/S2=1): PASS")


def make_sparse_probe_dna(hc: int, hl: int, rng: np.random.Generator, u_dim: int = 1) -> np.ndarray:
    return init_decrutched_dna_v23(hc, hl, rng, weight_std=0.22, u_dim=u_dim)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--u-dim", type=int, default=4)
    args = ap.parse_args()
    u_dim = int(args.u_dim)

    check_0_static_bitter_lesson_and_hygiene()
    check_0b_cuda_simt_hygiene()
    check_0c_morphogenesis_anti_hardcoding()
    import torch
    has_gpu = torch.cuda.is_available()
    print(f"[Gate-0 v23] Compiling StreamLM v23 native C++17 FP64 & FP32 CPU engines (u_dim={u_dim}, build_gpu={has_gpu})...")
    libs = compile_streamlm_v23_libs(ROOT, build_gpu=has_gpu, u_dim=u_dim)
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]

    gen = SymbolicEcologyGeneratorV23()
    hc, hl = 16, 16
    n_f = dna_float_count_v23(hc, hl, u_dim=u_dim)
    exp_bytes = 2008 if u_dim == 1 else (2584 if u_dim == 4 else n_f * 4)
    check(n_f * 4 == exp_bytes, f"Expected {exp_bytes} B DNA at H=16, u_dim={u_dim}, got {n_f*4} B")
    rng = np.random.default_rng(20261227)

    # Check 1-2: Zero runtime malloc, exact energy balance, exact 0.00e+00 sparse == dense bitset parity
    pop_dna = np.stack([make_sparse_probe_dna(hc, hl, rng, u_dim=u_dim) for _ in range(4)], axis=0)
    batch_l3 = gen.generate_batch("validation", B=4, T=1200, stage=3, arm="C", seed=716, K=16, backward_mix=True)

    lib64.slm23_reset_alloc_counter()
    res_sparse = eval_pop_on_batch_v23(lib64, pop_dna, hc, hl, 256, 160, 3, 9916, batch_l3, dense_ref=False, num_threads=4)
    allocs = int(lib64.slm23_get_alloc_counter())
    res_dense = eval_pop_on_batch_v23(lib64, pop_dna, hc, hl, 256, 160, 3, 9916, batch_l3, dense_ref=True, num_threads=4)

    max_e_err = float(res_sparse["max_energy_balance_err"].max())
    max_fit_diff = float(np.max(np.abs(res_sparse["fitness"] - res_dense["fitness"])))
    max_w_diff = float(np.max(np.abs(res_sparse["weight_l1_delta"] - res_dense["weight_l1_delta"])))
    mean_wl1 = float(res_sparse["weight_l1_delta"].mean())
    print(f"  [Check 1-2] allocs={allocs} | max|E_err|={max_e_err:.3e} | sparse_vs_dense=({max_fit_diff:.3e}, {max_w_diff:.3e}) | "
          f"mean_wL1={mean_wl1:.1f} | deep={res_sparse['deep_interior_frac'].mean():.1%} | skipP={res_sparse['tile_skip_plast_ratio'].mean():.2%}")
    check(allocs == 0, f"Runtime heap allocations detected: {allocs}")
    check(max_e_err < 1e-10, f"Energy conservation drift: {max_e_err}")
    check(mean_wl1 > 5.0, f"Parity probe did not exercise plasticity: mean_wL1={mean_wl1}")
    check(max_fit_diff == 0.0 and max_w_diff == 0.0, f"Dual-sided sparse plasticity not lossless: {max_fit_diff}, {max_w_diff}")

    # Check 3: Exact 0.00e+00 neutral 2x DNA duplication
    dup_dna = np.stack([duplicate_dna_jitter_v23(pop_dna[i], hc, hl, 0.0, rng, u_dim=u_dim) for i in range(4)], axis=0)
    res_dup = eval_pop_on_batch_v23(lib64, dup_dna, hc * 2, hl * 2, 256, 160, 3, 9916, batch_l3, dense_ref=False, num_threads=4)
    dup_diff = float(np.max(np.abs(res_sparse["fitness"] - res_dup["fitness"])))
    print(f"  [Check 3]   neutral_2x_duplication max|dfit|={dup_diff:.3e} ({n_f*4} B -> {dna_float_count_v23(hc*2, hl*2, u_dim=u_dim)*4} B)")
    check(dup_diff == 0.0, f"Neutral duplication drift: {dup_diff}")

    # Check 4 & 4b: Evolved Morphogenesis + PV+ Homeostasis O(1) active_hid & Var(cur_i) across N = 80 -> 16,384
    rng_pv = np.random.default_rng(7)
    probe_dna = make_sparse_probe_dna(hc, hl, rng_pv, u_dim=u_dim)
    for _ in range(128):
        cand = make_sparse_probe_dna(hc, hl, rng_pv, u_dim=u_dim)
        t_rms, t_atp, t_act, t_ginh = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        lib32.slm23_probe_pv_homeostasis(
            cand.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            256, 192, ctypes.c_uint64(424242),
            ctypes.byref(t_rms), ctypes.byref(t_atp), ctypes.byref(t_act), ctypes.byref(t_ginh),
        )
        if 0.12 <= t_rms.value <= 1.20 and 2.0 <= t_act.value <= 16.0 and t_atp.value <= 0.045:
            probe_dna = cand
            break
    rms_vals, atp_vals, act_vals, ginh_vals = [], [], [], []
    for nm, nh in [(80, 16), (256, 192), (1024, 960), (4096, 4032), (16384, 16320)]:
        c_rms, c_atp, c_act, c_ginh = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        rc = lib32.slm23_probe_pv_homeostasis(
            probe_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, ctypes.c_uint64(424242),
            ctypes.byref(c_rms), ctypes.byref(c_atp), ctypes.byref(c_act), ctypes.byref(c_ginh),
        )
        check(rc == 0, f"probe_pv_homeostasis failed at N={nm} rc={rc}")
        rms_vals.append(c_rms.value)
        atp_vals.append(c_atp.value)
        act_vals.append(c_act.value)
        ginh_vals.append(c_ginh.value)
    print(f"  [Check 4]   PV+ + Sparse CC Homeostasis (N=80->16,384, 0 N_hid reads): "
          f"active_hid={[round(a, 1) for a in act_vals]} | g_inh={[round(g, 2) for g in ginh_vals]} | "
          f"RMS={[round(v, 3) for v in rms_vals]} | ATP={[round(a, 4) for a in atp_vals]}")
    check(max(act_vals) < 52.0 and act_vals[-1] < 48.0, f"PV+ failed to bound active_hid O(1) at N=16,384: {act_vals}")
    check(ginh_vals[-1] > ginh_vals[0], f"PV+ g_inh did not self-regulate upward with N: {ginh_vals}")
    check(max(atp_vals) < 0.12, f"ATP drift: {atp_vals}")

    c_in = 7 + u_dim
    low_th_dna = np.zeros(n_f, dtype=np.float32)
    low_th_dna[c_in - 1] = 1.0
    low_th_dna[hc * c_in + (2 * u_dim) * hc] = -2.8
    lt_act, lt_ginh = [], []
    for nm, nh in [(80, 16), (256, 192), (1024, 960), (4096, 4032), (16384, 16320)]:
        c_rms, c_atp, c_act, c_ginh = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        rc = lib32.slm23_probe_pv_homeostasis(
            low_th_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, ctypes.c_uint64(424242),
            ctypes.byref(c_rms), ctypes.byref(c_atp), ctypes.byref(c_act), ctypes.byref(c_ginh),
        )
        check(rc == 0, f"low-th probe failed at N={nm} rc={rc}")
        lt_act.append(c_act.value)
        lt_ginh.append(c_ginh.value)
    print(f"  [Check 4b]  Low-th (~0.12) Additive PV+ Anti-Saturation (N=80->16,384): "
          f"active_hid={[round(a, 1) for a in lt_act]} | g_inh={[round(g, 2) for g in lt_ginh]}")
    check(max(lt_act) < 52.0 and lt_act[-1] < 48.0, f"Low-th PV+ failed to bound active_hid O(1): {lt_act}")
    check(max(lt_ginh) < 3.5, f"Low-th additive PV+ saturated g_inh >= 3.5: {lt_ginh}")

    # Check 5: Anti-shortcut baselines strictly starve (< -85) across L1..L4
    zero_dna = np.zeros((1, n_f), dtype=np.float32)
    chat_dna = np.zeros((1, n_f), dtype=np.float32)
    chat_dna[0, c_in - 1] = 1.0
    chat_dna[0, hc * c_in + u_dim * hc] = 6.0
    chat_dna[0, hc * c_in + (2 * u_dim) * hc] = -6.0
    for stg in (1, 2, 3, 4):
        b_st = gen.generate_batch("validation", B=8, T=2400, stage=stg, arm="C", seed=800 + stg, K=16)
        f_st = float(eval_pop_on_batch_v23(lib64, zero_dna, hc, hl, 256, 160, stg, 5500 + stg, b_st, ramp=1.0)["fitness"].mean())
        f_ch = float(eval_pop_on_batch_v23(lib64, chat_dna, hc, hl, 256, 160, stg, 5500 + stg, b_st, ramp=1.0)["fitness"].mean())
        check(f_st < -85.0 and f_ch < -85.0, f"Stage {stg} shortcut survived: {f_st}, {f_ch}")
    print(f"  [Check 5]   Silent Stone={f_st:.2f} & Chatterbox={f_ch:.2f} both strictly starve (< -85) across L1..L4")

    # Check 6: MANDATORY Anti-Leak Recency Oracle on 256 L4 variable-length shared-prefix streams
    for arm_test, mute_flag in [("A", False), ("B", False), ("C", False), ("C", True)]:
        b_leak = gen.generate_batch(
            "test", B=256, T=2400, stage=4, arm=arm_test, seed=941600 + ord(arm_test),
            K=16, mute_spk_wires=mute_flag, mute_text_tags=mute_flag,
        )
        orc = run_speaker_blind_recency_oracle(b_leak)
        tag = f"Arm-{arm_test}{'_muted' if mute_flag else ''}"
        repro_mean = orc["repro_total"] / 256.0
        print(f"  [Check 6]   Recency Oracle ({tag:11s}, 256 var-len streams): uncens_acc={orc['contested_acc']:.2%} "
              f"({orc['contested_ok']}/{orc['contested_tot']}) | uncens_F-T={orc['net_ft_uncens_mean']:+.1f} | "
              f"live_F-T={orc['net_ft_live_mean']:+.1f} | repro={orc['repro_total']}/256 ({repro_mean:.3f}/stream)")
        check(orc["contested_acc"] <= 0.520, f"Recency leak detected on {tag}: {orc['contested_acc']:.2%}")
        check(orc["net_ft_uncens_mean"] < 0.0 and orc["net_ft_live_mean"] < 0.0, f"Recency oracle gained net food on {tag}: {orc}")
        check(repro_mean < 0.05, f"Recency oracle reproduced too often on {tag}: {orc['repro_total']}/256")

    # Check 7: Matched-cycle L3 Forward + Late-Grounded 2/3-hop audit
    b_s10 = gen.generate_batch("test", B=16, T=2200, stage=3, arm="C", seed=931600, K=16, flow_ticks_override=10, matched_flow_pad=True)
    b_r1  = gen.generate_batch("test", B=16, T=2200, stage=3, arm="C", seed=931600, K=16, flow_ticks_override=1,  matched_flow_pad=True)
    b_fl  = gen.generate_batch("test", B=16, T=2200, stage=3, arm="C", seed=931600, K=16, flow_ticks_override=10, flow_distractor_flood=True, matched_flow_pad=True)
    c2f = int((b_s10["win_cat"] == WIN_FLOW_2HOP).sum())
    c2l = int((b_s10["win_cat"] == WIN_FLOW_2HOP_LATE).sum())
    c3f = int((b_s10["win_cat"] == WIN_FLOW_3HOP).sum())
    c3l = int((b_s10["win_cat"] == WIN_FLOW_3HOP_LATE).sum())
    check(np.array_equal(b_s10["num_wins"], b_r1["num_wins"]) and np.array_equal(b_s10["num_wins"], b_fl["num_wins"]), "Matched-cycle win counts diverged!")
    check(c2f > 0 and c2l > 0 and c3f > 0 and c3l > 0, f"Missing L3 Forward/Late categories: {c2f}, {c2l}, {c3f}, {c3l}")
    print(f"  [Check 7]   Matched-Cycle L3 Forward+Late Audit verified: 2hF={c2f}, 2hL={c2l}, 3hF={c3f}, 3hL={c3l}, total={int(b_s10['num_wins'].sum())}")

    # Check 8: CPU Always-Learning Throughput at N = 4,096
    prose_u8 = np.ascontiguousarray(gen.get_prose("validation")[:4096], dtype=np.uint8)
    bps_4096_16 = 0.0
    skp_4096 = 0.0
    for nm, nh in [(96, 32), (256, 192), (1024, 960), (4096, 4032)]:
        bps1, skf1, skp1, pre1 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        bps16, skf16, skp16, pre16 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        t_len = 2048 if nm <= 1024 else 512
        lib32.slm23_bench_cpu_throughput(
            probe_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, t_len, 1, 1, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(bps1), ctypes.byref(skf1), ctypes.byref(skp1), ctypes.byref(pre1),
        )
        lib32.slm23_bench_cpu_throughput(
            probe_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, t_len, 16, 16, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(bps16), ctypes.byref(skf16), ctypes.byref(skp16), ctypes.byref(pre16),
        )
        if nm == 4096:
            bps_4096_16 = bps16.value
            skp_4096 = skp1.value
        print(f"  [Check 8]   CPU Always-Learning int8 N={nm:4d}: 1-core={bps1.value:8.1f} B/s | 16-core={bps16.value:9.1f} B/s | skipF={skf1.value:.1%} | skipP={skp1.value:.3%} | active_spk={pre1.value:.1f}")
    speedup_vs_v10 = bps_4096_16 / 54.2
    print(f"  [Check 8]   N=4,096 16-core speedup vs v10 (54.2 B/s): {speedup_vs_v10:.1f}x ({bps_4096_16:.1f} B/s, skipP={skp_4096:.3%})")
    check(bps_4096_16 >= 271.0, f"N=4096 CPU throughput below 5x v10 target (271 B/s): {bps_4096_16:.1f} B/s")

    # Check 8b: Permanent Dynamic GPU Roofline & Straggler Throughput Gate (pop=96, B=8, T=2200, wall_sec <= 1.50)
    if has_gpu:
        rng_g = np.random.default_rng(168888)
        pop_mix = np.stack(
            [init_decrutched_dna_v23(hc, hl, rng_g, weight_std=0.22, u_dim=u_dim) for _ in range(64)]
            + [init_decrutched_dna_v23(hc, hl, rng_g, weight_std=0.45, u_dim=u_dim) for _ in range(32)],
            axis=0,
        )
        b_gpu = gen.generate_batch("train", B=8, T=2200, stage=3, arm="C", seed=168899, K=16, backward_mix=True)
        # Warmup allocation
        eval_pop_on_batch_v23(libs["gpu"], pop_mix, hc, hl, 256, 160, 3, 168900, b_gpu, use_gpu=True)
        t_g0 = time.perf_counter()
        eval_pop_on_batch_v23(libs["gpu"], pop_mix, hc, hl, 256, 160, 3, 168901, b_gpu, use_gpu=True)
        wall_gpu = time.perf_counter() - t_g0
        bt_per_s = (96.0 * 8.0 * 2200.0) / max(1e-6, wall_gpu)
        print(f"  [Check 8b]  GPU Roofline & Straggler Gate (pop=96, B=8, T=2200, N=256, noisy mutants): "
              f"wall={wall_gpu:.3f}s ({bt_per_s/1e6:.2f}M brain-ticks/s, {9.4/max(1e-3, wall_gpu):.1f}x vs v15)")
        check(wall_gpu <= 1.50 and bt_per_s >= 1.1e6,
              f"GPU Roofline Gate FAILED: wall={wall_gpu:.3f}s (> 1.50s) or {bt_per_s/1e6:.2f}M < 1.1M brain-ticks/s!")
    else:
        raise RuntimeError("[Check 8b FAIL] RTX 5080 GPU must be visible to pass the Dynamic GPU Roofline Gate!")

    # Check 9: Stage-A PyTorch <-> Native C++17 Forward Parity (L1 + L3, incl. dev_p & c_plast_atp)
    pt_rep = verify_torch_vs_cpp_parity(libs, gen, hc=hc, hl=hl, u_dim=u_dim)
    print(f"  [Check 9]   PyTorch Stage-A <-> C++17 Parity (L1+L3): mean_wL1={pt_rep['mean_wL1']:.1f} | "
          f"vs_cpu32=(dfit={pt_rep['torch_vs_cpu32_max_dfit']:.3e}, dw={pt_rep['torch_vs_cpu32_rel_dw']:.3e}) | "
          f"vs_cpu64=(dfit={pt_rep['torch_vs_cpu64_max_dfit']:.3e}, dw={pt_rep['torch_vs_cpu64_rel_dw']:.3e})")
    check(pt_rep["mean_wL1"] >= 15.0, f"PyTorch parity probe did not exercise plasticity: {pt_rep}")
    check(pt_rep["torch_vs_cpu64_rel_dw"] < 1e-4 and pt_rep["torch_vs_cpu64_max_dfit"] < 1e-3 and pt_rep["torch_vs_cpu32_rel_dw"] < 5e-4,
          f"PyTorch Stage-A <-> C++17 parity exceeded threshold: {pt_rep}")

    # Check 10: Evolved Morphogenesis `dev_p[0..3]` Continuous Sweep (0 hardcoded percentages!)
    b_tiny = gen.generate_batch("validation", B=4, T=120, stage=1, arm="C", seed=161010, K=8, max_seq_len=1)
    deep_sweep = []
    for d0 in (-2.0, 0.0, +2.0):
        d_probe = probe_dna.copy()
        d_probe[-4] = float(d0)
        r_sw = eval_pop_on_batch_v23(lib32, d_probe, hc, hl, 512, 448, 1, 161011, b_tiny, mitosis_on=False, num_threads=4)
        deep_sweep.append(float(r_sw["deep_interior_frac"].mean()))
    print(f"  [Check 10]  Evolved Morphogenesis Sweep dev_p[0]=(-2, 0, +2) -> deep_interior_frac={[round(x, 3) for x in deep_sweep]}")
    check(deep_sweep[0] < 0.10 and 0.40 <= deep_sweep[1] <= 0.60 and deep_sweep[2] > 0.90,
          f"Evolved morphogenesis dev_p[0] did not span full 0%..100% range: {deep_sweep}")

    # Check 11: 10,000-Byte Fast Non-Senescent Steady-State Drift Gate (full 100k B in audit_streamlm_v23.py)
    marathon = gen.generate_marathon_stream("validation", T=10000, chapter_len=5000, stage=1, arm="C", seed=161100, K=16, max_seq_len=1)
    lib32.slm23_reset_alloc_counter()
    mrep = eval_marathon_cpu_v23(lib32, probe_dna, hc, hl, 1024, 960, 1, 161199, marathon, chunk_len=5000, keep_alive_clamp=True)
    m_allocs = int(lib32.slm23_get_alloc_counter())
    c0, c_end = mrep["chunks"][0], mrep["chunks"][-1]
    print(f"  [Check 11]  10k-Byte Non-Senescent Gate (N=1,024, {mrep['bytes_per_sec']:.0f} B/s): "
          f"allocs={m_allocs} | actH={c0['mean_active_hid']:.1f}->{c_end['mean_active_hid']:.1f} | "
          f"g_inh={c0['g_inh']:.2f}->{c_end['g_inh']:.2f} | w127={c_end['w127_frac']:.3%} | s2_127={c_end['s2_127_frac']:.3%}")
    check(m_allocs == 0, f"Marathon runtime mallocs: {m_allocs}")
    check(c_end["mean_active_hid"] < 52.0 and c_end["w127_frac"] < 0.03 and c_end["s2_127_frac"] < 0.03,
          f"10k-byte steady-state drift/calcification failure: {c_end}")

    # Check 12: Permanent Dynamic Deep-Interior Reachability & Symmetry Gate across N = 192 -> 16,384 at zero_dna
    zero_1d = np.zeros(n_f, dtype=np.float32)
    deep_stats = []
    for nm, nh in [(192, 128), (16384, 16320)]:
        d_frac, d_cur = ctypes.c_double(), ctypes.c_double()
        rc = lib32.slm23_probe_deep_reachability(
            zero_1d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, ctypes.c_uint64(161212),
            ctypes.byref(d_frac), ctypes.byref(d_cur),
        )
        check(rc == 0, f"slm23_probe_deep_reachability failed at N={nm} rc={rc}")
        deep_stats.append((nm, d_frac.value, d_cur.value))
        check(0.25 <= d_frac.value <= 0.75, f"Deep-interior symmetry violation at N={nm}: deep_frac={d_frac.value:.3f}")
        check(d_cur.value > 1e-3, f"Deep interior disconnected (chicken-and-egg!) at N={nm}: mean|cur_deep|={d_cur.value:.3e}")
    print(f"  [Check 12]  Deep-Interior Reachability & Symmetry (dna=0, 10 ticks): "
          + " | ".join(f"N={nm}: deep={df:.1%}, mean|cur_deep|={dc:.4f}" for nm, df, dc in deep_stats))

    # Check 13: Exam 6 Natural Zero-Shot Compositional 0-Overlap & 0-Fake-Token Gate
    b_ex6 = gen.generate_compositional_batch("validation", B=16, T=2200, seed=221300, return_meta=True)
    check(not np.any(b_ex6["u8"] == ord("!")), "Fake cue token '!' detected in Exam 6 stream!")
    n_at = int((b_ex6["win_cat"] == WIN_KNOWN_1HOP).sum())
    n_cp = int((b_ex6["win_cat"] == WIN_COMP_2FAC).sum())
    check(n_at > 0 and n_cp > 0, f"Missing atomic/compositional windows in Exam 6: {n_at}, {n_cp}")
    for m in b_ex6["meta"]:
        check(len(set(m["train_pairs"]) & set(m["test_pairs"])) == 0, f"Exam 6 train/test overlap: {m}")
        check(len(set(m["act_a"]) & set(m["act_b"])) == 0, f"Exam 6 actA/actB overlap: {m}")
    print(f"  [Check 13]  Exam 6 Natural Compositional Zero-Overlap Gate (0 fake tokens, atomic={n_at}, comp={n_cp}): PASS")

    # Check 14: Exact 0.000e+00 Bit-for-Bit T=500 Parity vs StreamLM v16 at u_dim=1 on Frozen v16 Champions
    v16_root = ROOT.parent / "streamlm_v16"
    v16_res = v16_root / "results" / "streamlm_v16"
    import importlib.util
    spec16 = importlib.util.spec_from_file_location("symbolic_ecology_v16_ref", v16_root / "data" / "symbolic_ecology_v16.py")
    mod16 = importlib.util.module_from_spec(spec16)
    spec16.loader.exec_module(mod16)
    libs16 = mod16.compile_streamlm_v16_libs(v16_root, build_gpu=False)
    libs22_u1 = compile_streamlm_v23_libs(ROOT, build_gpu=False, u_dim=1)
    max_v16_df, max_v16_dw = 0.0, 0.0
    for stg_p, bin_name in [(1, "v16_dend_armC_s1_seed101_H16.bin"), (3, "v16_dend_armC_s3_seed101_H16.bin")]:
        dna16 = np.frombuffer((v16_res / bin_name).read_bytes(), dtype=np.float32).copy()
        for nm_p, nh_p in [(256, 160), (512, 448)]:
            b_p = gen.generate_batch("validation", B=4, T=500, stage=stg_p, arm="C", seed=221400 + stg_p * 10 + nm_p, K=16)
            r16 = mod16.eval_pop_on_batch_v16(libs16["cpu64"], dna16, 16, 16, nm_p, nh_p, stg_p, 821400 + nm_p, b_p, num_threads=4)
            r22 = eval_pop_on_batch_v23(libs22_u1["cpu64"], dna16, 16, 16, nm_p, nh_p, stg_p, 821400 + nm_p, b_p, num_threads=4)
            df = float(np.max(np.abs(r22["fitness"] - r16["fitness"])))
            dw = float(np.max(np.abs(r22["weight_l1_delta"] - r16["weight_l1_delta"])))
            max_v16_df = max(max_v16_df, df)
            max_v16_dw = max(max_v16_dw, dw)
    print(f"  [Check 14]  Bit-for-Bit v16 Parity at u_dim=1 (s1 & s3 seed101 @ N=256,512, T=500): "
          f"max|dfit|={max_v16_df:.3e} | max|dwL1|={max_v16_dw:.3e}")
    check(max_v16_df == 0.0 and max_v16_dw == 0.0, f"v22 (u_dim=1) drifted from v16: dfit={max_v16_df}, dwL1={max_v16_dw}")

    # Check 15: Bitter-Lesson Automatic Pre-Launch Gate
    bl_proc = subprocess.run(
        [sys.executable, "-IB", str(ROOT.parent / "tools" / "bitter_lesson_gate.py"),
         "--mode", "pre-launch", "--target-dir", str(ROOT)],
        capture_output=True, text=True, check=False,
    )
    bl_out = json.loads(bl_proc.stdout) if bl_proc.stdout.strip().startswith("{") else {"ok": False, "raw": bl_proc.stdout + bl_proc.stderr}
    check(bl_proc.returncode == 0 and bool(bl_out.get("ok")), f"Bitter-Lesson Pre-Launch Gate FAILED: {bl_out}")
    bl_det = bl_out["details"]["streamlm_v23.hpp"]
    print(f"  [Check 15]  Bitter-Lesson Three-Gate Pre-Launch: PASS (branches={bl_det['branches']}<=77, floats={bl_det['floats']}<=66)")

    print(f"[Gate-0 v23] ALL 18/18 STREAMLM V23 ({n_f*4} B, u_dim={u_dim}) CHECKS PASSED!")


if __name__ == "__main__":
    main()
