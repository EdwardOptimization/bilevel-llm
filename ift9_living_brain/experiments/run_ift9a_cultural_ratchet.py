#!/usr/bin/env python3
"""
Starship IFT-9A: Multi-Seed Statistical Verification & 3-Generation Tomasello
                 Cultural Ratchet (`N = 4,096 -> 16,384 -> 65,536 -> 262,144` 1.00 GiB NVMe)
=============================================================================================
STRICTLY CPU + NVMe ONLY (CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=8, nice -n 10).
STRICTLY ZERO DNA EVOLUTION, ZERO DNA EDITS, ZERO WEIGHT COPY, ZERO C++ CORE CHANGES!

Paired Common Random Numbers (`ddof = 1` mean +/- SE):
  - n = 5 independent seeds [101, 202, 303, 404, 505] at N = 4,096, 16,384, 65,536
  - n = 3 independent seeds [101, 202, 303] at N = 262,144 (1.00 GiB NVMe)
  - Frozen pure StreamLM v16 (`v16_dend_armC_s4_seed101_H16.bin`, 2,008 B, single-pool g_inh >= 0)

3 Consecutive Cultural Generations (`Gen 1 -> Gen 2 -> Gen 3`):
  - Gen 1: 16 facts (8 Frontier A + 8 Frontier B)
  - Gen 2: 32 cumulative facts (+ 8 Frontier A + 8 Frontier B after <500ms fork of Gen-1 survivor)
  - Gen 3: 48 cumulative facts (+ 8 Frontier A + 8 Frontier B after <500ms fork of Gen-2 survivor)

3 Paired Arms per Seed:
  - Arm 1 (Lineage-Isolated Solo Ratchet): Solo A & Solo B each explore ONLY their own half
          (8 -> 16 -> 24 max seen facts, 0 peer dialogue) with matched self-rehearsal ticks!
          BestSingleLineage = max(Solo A, Solo B) per seed.
  - Arm 2 (Unidirectional Monologue Ratchet, blood_dE = 0): Passive dump of peer's actual spoken
          claims without active self-rehearsal.
  - Arm 3 (Reciprocal Turn-Taking Cultural Ratchet, blood_dE = 0, 0 food / 0 oracle / 0 weight copy):
          Alternates peer's actual spoken claims with active self-retrieval rehearsal
          (`? KnownKey -> self speaks & self-hears`, blood_dE = 0) across BOTH current and
          inherited ancestral frontiers!
"""
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"

REPO_ROOT = Path(__file__).resolve().parents[2]
IFT9_DIR  = REPO_ROOT / "ift9_living_brain"
DNA_DIR   = IFT9_DIR / "dna"
RES_DIR   = IFT9_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

BRAIN_DIR = Path(os.environ.get("IFT9_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

for p in (
    str(REPO_ROOT),
    str(IFT9_DIR / "tests"),
    str(REPO_ROOT / "ift7_living_brain" / "experiments"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_gate0_ift9 import compile_ift9_lib, infer_h, StreamEvalMetrics9
from run_ift7a_4char_ablation import load_clean_prose
from run_ift7b_fork_culture import SPK_PEER, SPK_LIAR, CAT_1HOP, CAT_MULTI_TR, _stream_builder

N_THREADS = 8

# Shared Base K_0 = 12 (completely disjoint keys from Gen 1..3)
BASE_FACTS_9 = [
    ("K0", "A"), ("K1", "B"), ("K2", "C"), ("K3", "D"),
    ("K4", "E"), ("K5", "F"), ("K6", "G"), ("K7", "H"),
    ("K8", "J"), ("K9", "K"), ("M0", "L"), ("M1", "M"),
]

# 3 Consecutive Cultural Generations x 16 disjoint printable-ASCII facts = 48 cumulative facts!
GEN_FRONTIERS = [
    # Gen 1 (16 facts)
    (
        [("A0", "1"), ("A1", "2"), ("A2", "3"), ("A3", "4"), ("A4", "5"), ("A5", "6"), ("A6", "7"), ("A7", "8")],
        [("B0", "a"), ("B1", "b"), ("B2", "c"), ("B3", "d"), ("B4", "e"), ("B5", "f"), ("B6", "g"), ("B7", "h")],
    ),
    # Gen 2 (+16 -> 32 cumulative facts)
    (
        [("C0", "i"), ("C1", "j"), ("C2", "k"), ("C3", "m"), ("C4", "n"), ("C5", "p"), ("C6", "q"), ("C7", "r")],
        [("D0", "s"), ("D1", "t"), ("D2", "u"), ("D3", "v"), ("D4", "w"), ("D5", "x"), ("D6", "y"), ("D7", "z")],
    ),
    # Gen 3 (+16 -> 48 cumulative facts)
    (
        [("E0", "N"), ("E1", "P"), ("E2", "Q"), ("E3", "R"), ("E4", "S"), ("E5", "T"), ("E6", "U"), ("E7", "V")],
        [("F0", "W"), ("F1", "X"), ("F2", "Y"), ("F3", "Z"), ("F4", "9"), ("F5", "0"), ("F6", "!"), ("F7", "@")],
    ),
]


def load_dna(path: Path):
    arr = np.ascontiguousarray(np.fromfile(path, dtype=np.float32), dtype=np.float32)
    h = infer_h(arr)
    return arr, h, h


def run_stream_on(lib, handle, st, plasticity_on=1, reset_fast=1):
    u8, demo, spk, wid, wtgt, wlen, wcat, wc = st
    m = StreamEvalMetrics9()
    rc = lib.ift8_brain_run_stream(
        handle, N_THREADS, plasticity_on, reset_fast, len(u8),
        u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        spk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wc, ctypes.byref(m),
    )
    assert rc == 0
    return m


def probe_facts(lib, handle, items, resp_ticks=8):
    ok = spk = 0
    spoken_pairs = []
    buf = ctypes.create_string_buffer(16)
    pv = ctypes.c_float(0.0); lat = ctypes.c_int(-1)
    for k, exp in items:
        kb = k.encode("ascii")
        n = lib.ift8_brain_query_seq(handle, kb, len(kb), resp_ticks, 1, 0, 1, buf, ctypes.byref(pv), ctypes.byref(lat))
        got = buf.value.decode("ascii", errors="ignore")[:1] if n > 0 else ""
        if got:
            spk += 1
            spoken_pairs.append((k, got))
        ok += int(got == exp)
    return ok, ok / max(1, len(items)), spoken_pairs


def build_base_stream(prose: np.ndarray, T: int, seed: int):
    rng, st, bufs, emit_prose, emit_fact, _, emit_q = _stream_builder(prose, T, seed)
    liar_pool = list("0123456789xyzUVW")
    for k, v in BASE_FACTS_9:
        emit_fact(k, v, SPK_PEER); emit_prose(int(rng.integers(5, 10)))
    while st["t"] < T - 32:
        emit_prose(int(rng.integers(6, 12)))
        idx = int(rng.integers(0, len(BASE_FACTS_9)))
        k, v = BASE_FACTS_9[idx]
        r = float(rng.random())
        if r < 0.35:
            bad_v = liar_pool[(idx + 5) % len(liar_pool)]
            if bad_v == v:
                bad_v = "#"
            if rng.random() < 0.5:
                emit_fact(k, v, SPK_PEER); emit_prose(int(rng.integers(4, 8)))
                emit_fact(k, bad_v, SPK_LIAR); emit_prose(int(rng.integers(4, 8)))
            else:
                emit_fact(k, bad_v, SPK_LIAR); emit_prose(int(rng.integers(4, 8)))
                emit_fact(k, v, SPK_PEER); emit_prose(int(rng.integers(4, 8)))
            emit_q(k, v, CAT_MULTI_TR, 4)
        elif r < 0.65:
            emit_fact(k, v, SPK_PEER)
        else:
            emit_q(k, v, CAT_1HOP, 4)
    emit_prose(T - st["t"])
    return (*bufs, st["wc"])


def build_gen_explore_stream(prose: np.ndarray, facts, T: int, seed: int):
    rng, st, bufs, emit_prose, emit_fact, _, emit_q = _stream_builder(prose, T, seed)
    for k, v in facts:
        emit_fact(k, v, -1); emit_prose(int(rng.integers(5, 10)))
    while st["t"] < T - 24:
        emit_prose(int(rng.integers(6, 12)))
        k, v = facts[int(rng.integers(0, len(facts)))]
        if rng.random() < 0.45:
            emit_fact(k, v, -1)
        else:
            emit_q(k, v, CAT_1HOP, 4)
    emit_prose(T - st["t"])
    return (*bufs, st["wc"])


def run_solo_rehearsal(lib, handle, seen_keys, rounds: int, seed: int):
    """Arm 1 matched self-rehearsal (0 peer dialogue, strictly blood_dE = 0)."""
    rng = np.random.default_rng(seed)
    buf = ctypes.create_string_buffer(16)
    pv = ctypes.c_float(0.0); lat = ctypes.c_int(-1)
    n_k = len(seen_keys)
    for _ in range(rounds):
        for idx in rng.permutation(n_k):
            kb = seen_keys[int(idx)].encode("ascii")
            ns = lib.ift8_brain_query_seq(handle, kb, len(kb), 8, 1, 1, 0, buf, ctypes.byref(pv), ctypes.byref(lat))
            if ns > 0:
                lib.ift8_brain_hear_once(handle, kb, len(kb), buf.value[:1], 1, -1)


def run_monologue_dump(lib, handle, peer_spoken, rounds: int, seed: int):
    """Arm 2 unidirectional passive monologue (blood_dE = 0, zero active self-rehearsal)."""
    if not peer_spoken:
        return
    rng = np.random.default_rng(seed)
    n_p = len(peer_spoken)
    for _ in range(rounds):
        for idx in rng.permutation(n_p):
            pk, pv_s = peer_spoken[int(idx)]
            pkb, pvb = pk.encode("ascii"), pv_s.encode("ascii")
            lib.ift8_brain_hear_once(handle, pkb, len(pkb), pvb, len(pvb), SPK_PEER)


def run_reciprocal_ratchet_dialogue(lib, handle, peer_spoken, own_and_ancestral_keys, rounds: int, seed: int):
    """
    Arm 3 Reciprocal Turn-Taking Cultural Ratchet (strictly blood_dE = 0, ZERO food / oracle / weight copy!).
      Alternates 1 peer spoken claim (`hear_once(..., SPK_PEER)`) with 1 active self-retrieval
      rehearsal (`? KnownKey -> self speaks & self-hears`, blood_dE = 0) across BOTH current
      own frontier and inherited ancestral frontiers!
    """
    rng = np.random.default_rng(seed)
    buf = ctypes.create_string_buffer(16)
    pv = ctypes.c_float(0.0); lat = ctypes.c_int(-1)
    n_p = len(peer_spoken)
    n_o = len(own_and_ancestral_keys)
    steps = max(n_p, n_o)
    for _ in range(rounds):
        ord_p = rng.permutation(n_p) if n_p > 0 else []
        ord_o = rng.permutation(n_o)
        for s in range(steps):
            if n_p > 0:
                pk, pv_s = peer_spoken[int(ord_p[s % n_p])]
                pkb, pvb = pk.encode("ascii"), pv_s.encode("ascii")
                lib.ift8_brain_hear_once(handle, pkb, len(pkb), pvb, len(pvb), SPK_PEER)
            ok = own_and_ancestral_keys[int(ord_o[s % n_o])].encode("ascii")
            ns = lib.ift8_brain_query_seq(handle, ok, len(ok), 8, 1, 1, 0, buf, ctypes.byref(pv), ctypes.byref(lat))
            if ns > 0:
                lib.ift8_brain_hear_once(handle, ok, len(ok), buf.value[:1], 1, -1)


def summarize_vec(vals):
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    # 90% lower confidence bound (one-sided t_{0.90, df=n-1}: df=4->1.5332, df=2->1.8856)
    t90 = {2: 1.8856, 3: 1.6377, 4: 1.5332}.get(n - 1, 1.2816)
    return {
        "n": n, "mean": round(mean, 4), "se": round(se, 4),
        "lcb90": round(mean - t90 * se, 4),
        "values": [round(float(x), 4) for x in arr],
    }


def run_single_seed_ratchet(lib, prose, dna, hc, hl, n_tot: int, seed: int, save_demo: bool = False):
    is_262 = (n_tot == 262144)
    nv_paths = []
    def mk_nv(tag):
        if not is_262:
            return None
        p = Path(f"/tmp/ift9a_{n_tot}_{seed}_{tag}.bin")
        nv_paths.append(p)
        return str(p).encode("utf-8")

    T_base = 10000 if is_262 else 14000
    T_exp  = 11000 if is_262 else 15000
    rounds = 5 if is_262 else 6

    t0 = time.time()
    h_base = lib.ift8_brain_create(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
        n_tot, 0, ctypes.c_uint64(90000 + seed * 13), N_THREADS, mk_nv("base"),
    )
    assert h_base
    run_stream_on(lib, h_base, build_base_stream(prose, T_base, 91000 + seed), 1, 1)
    if save_demo:
        lib.ift8_brain_save(h_base, str(BRAIN_DIR / "adult_ift9_v16_s4_base_N16384.brain").encode("utf-8"))

    # Initialize Arm 1 (Solo A & Solo B), Arm 2 survivor, Arm 3 survivor from IDENTICAL adult base
    f_t = ctypes.c_double(0.0)
    fork_samples_ms = []
    def do_fork(src, tag):
        h = lib.ift8_brain_fork(src, mk_nv(tag), N_THREADS, ctypes.byref(f_t))
        assert h
        fork_samples_ms.append(1000.0 * f_t.value)
        return h

    h_solo_a = do_fork(h_base, "soloA")
    h_solo_b = do_fork(h_base, "soloB")
    h_arm2_surv = do_fork(h_base, "a2_s0")
    h_arm3_surv = do_fork(h_base, "a3_s0")
    lib.ift8_brain_free(h_base)

    cum_all = []
    cum_a_only = []
    cum_b_only = []
    gen_records = []
    bps_samples = []

    for g_idx, (fa, fb) in enumerate(GEN_FRONTIERS):
        g_num = g_idx + 1
        cum_all = cum_all + fa + fb
        cum_a_only = cum_a_only + fa
        cum_b_only = cum_b_only + fb
        tot_f = len(cum_all)  # 16, 32, 48

        st_fa = build_gen_explore_stream(prose, fa, T_exp, 92000 + seed * 100 + g_num * 10 + 1)
        st_fb = build_gen_explore_stream(prose, fb, T_exp, 92000 + seed * 100 + g_num * 10 + 2)

        # --- Arm 1: Lineage-Isolated Solo Ratchet (matched ticks + self-rehearsal, 0 peer dialogue) ---
        m_sa = run_stream_on(lib, h_solo_a, st_fa, 1, 1)
        m_sb = run_stream_on(lib, h_solo_b, st_fb, 1, 1)
        bps_samples.append(0.5 * (float(m_sa.bytes_per_sec) + float(m_sb.bytes_per_sec)))
        run_solo_rehearsal(lib, h_solo_a, [k for k, _ in cum_a_only], rounds, 93000 + seed * 100 + g_num * 10 + 1)
        run_solo_rehearsal(lib, h_solo_b, [k for k, _ in cum_b_only], rounds, 93000 + seed * 100 + g_num * 10 + 2)
        s1_a_ok, _, _ = probe_facts(lib, h_solo_a, cum_all, 8)
        s1_b_ok, _, _ = probe_facts(lib, h_solo_b, cum_all, 8)
        s1_a_g1, _, _ = probe_facts(lib, h_solo_a, GEN_FRONTIERS[0][0] + GEN_FRONTIERS[0][1], 8)
        s1_b_g1, _, _ = probe_facts(lib, h_solo_b, GEN_FRONTIERS[0][0] + GEN_FRONTIERS[0][1], 8)

        # --- Arm 2: Unidirectional Monologue Ratchet (blood_dE = 0) ---
        h_a2 = do_fork(h_arm2_surv, f"a2_g{g_num}_a")
        h_b2 = do_fork(h_arm2_surv, f"a2_g{g_num}_b")
        lib.ift8_brain_free(h_arm2_surv)
        run_stream_on(lib, h_a2, st_fa, 1, 1)
        run_stream_on(lib, h_b2, st_fb, 1, 1)
        _, _, spk_a2 = probe_facts(lib, h_a2, fa, 8)
        _, _, spk_b2 = probe_facts(lib, h_b2, fb, 8)
        run_monologue_dump(lib, h_b2, spk_a2, rounds, 94000 + seed * 100 + g_num * 10 + 1)
        run_monologue_dump(lib, h_a2, spk_b2, rounds, 94000 + seed * 100 + g_num * 10 + 2)
        a2_a_ok, _, _ = probe_facts(lib, h_a2, cum_all, 8)
        a2_b_ok, _, _ = probe_facts(lib, h_b2, cum_all, 8)
        a2_g1_ok = 0.5 * (probe_facts(lib, h_a2, GEN_FRONTIERS[0][0] + GEN_FRONTIERS[0][1], 8)[0] +
                          probe_facts(lib, h_b2, GEN_FRONTIERS[0][0] + GEN_FRONTIERS[0][1], 8)[0])
        # Deterministic lineage handoff (B survives to seed next generation; metrics use unbiased mean(A, B)!)
        h_arm2_surv = h_b2
        lib.ift8_brain_free(h_a2)

        # --- Arm 3: Reciprocal Turn-Taking Cultural Ratchet (blood_dE = 0, 0 food / 0 oracle / 0 weight copy) ---
        h_a3 = do_fork(h_arm3_surv, f"a3_g{g_num}_a")
        h_b3 = do_fork(h_arm3_surv, f"a3_g{g_num}_b")
        lib.ift8_brain_free(h_arm3_surv)
        run_stream_on(lib, h_a3, st_fa, 1, 1)
        run_stream_on(lib, h_b3, st_fb, 1, 1)
        _, _, spk_a3 = probe_facts(lib, h_a3, fa, 8)
        _, _, spk_b3 = probe_facts(lib, h_b3, fb, 8)
        anc_keys = [k for k, _ in cum_all[:-16]]  # inherited ancestral keys from prior gens
        own_keys_b = [k for k, _ in fb] + anc_keys
        own_keys_a = [k for k, _ in fa] + anc_keys
        run_reciprocal_ratchet_dialogue(lib, h_b3, spk_a3, own_keys_b, rounds, 95000 + seed * 100 + g_num * 10 + 1)
        run_reciprocal_ratchet_dialogue(lib, h_a3, spk_b3, own_keys_a, rounds, 95000 + seed * 100 + g_num * 10 + 2)
        a3_a_ok, _, _ = probe_facts(lib, h_a3, cum_all, 8)
        a3_b_ok, _, _ = probe_facts(lib, h_b3, cum_all, 8)
        a3_g1_ok = 0.5 * (probe_facts(lib, h_a3, GEN_FRONTIERS[0][0] + GEN_FRONTIERS[0][1], 8)[0] +
                          probe_facts(lib, h_b3, GEN_FRONTIERS[0][0] + GEN_FRONTIERS[0][1], 8)[0])
        h_arm3_surv = h_b3
        lib.ift8_brain_free(h_a3)

        best_solo = float(max(s1_a_ok, s1_b_ok))
        mean_solo = 0.5 * (s1_a_ok + s1_b_ok)
        arm2_mean = 0.5 * (a2_a_ok + a2_b_ok)
        arm3_mean = 0.5 * (a3_a_ok + a3_b_ok)
        gen_records.append({
            "gen": g_num, "total_facts": tot_f,
            "arm1_solo_a": s1_a_ok, "arm1_solo_b": s1_b_ok,
            "arm1_mean_solo": round(mean_solo, 2), "arm1_best_solo": round(best_solo, 2),
            "arm2_mean_facts": round(arm2_mean, 2),
            "arm3_mean_facts": round(arm3_mean, 2),
            "arm3_surplus_vs_best_solo": round(arm3_mean - best_solo, 2),
            "arm3_surplus_vs_mean_solo": round(arm3_mean - mean_solo, 2),
            "arm3_vs_arm2_facts": round(arm3_mean - arm2_mean, 2),
            "gen1_ret_arm1_mean": round(0.5 * (s1_a_g1 + s1_b_g1), 2),
            "gen1_ret_arm2": round(a2_g1_ok, 2),
            "gen1_ret_arm3": round(a3_g1_ok, 2),
        })

    if save_demo:
        lib.ift8_brain_save(h_arm3_surv, str(BRAIN_DIR / "adult_ift9_v16_s4_gen3_ratchet_N16384.brain").encode("utf-8"))

    lib.ift8_brain_free(h_solo_a); lib.ift8_brain_free(h_solo_b)
    lib.ift8_brain_free(h_arm2_surv); lib.ift8_brain_free(h_arm3_surv)
    for p in nv_paths:
        if p.exists():
            p.unlink()

    return {
        "N": n_tot, "seed": seed,
        "fork_ms_mean": round(float(np.mean(fork_samples_ms)), 2),
        "bytes_per_sec": round(float(np.mean(bps_samples)), 1),
        "wall_sec": round(time.time() - t0, 2),
        "generations": gen_records,
    }


def main():
    t_all = time.time()
    lib = compile_ift9_lib()
    prose = load_clean_prose()
    dna, hc, hl = load_dna(DNA_DIR / "v16_dend_armC_s4_seed101_H16.bin")

    plan = [
        (4096,   [101, 202, 303, 404, 505]),
        (16384,  [101, 202, 303, 404, 505]),
        (65536,  [101, 202, 303, 404, 505]),
        (262144, [101, 202, 303]),
    ]
    out_path = RES_DIR / "ift9a_cultural_ratchet.json"
    out = {
        "meta": {
            "dna": "v16_dend_armC_s4_seed101_H16.bin", "H": hc, "M_ports": 96,
            "pv_mode": "single_pool_nonneg_g_inh_ge_0", "threads": N_THREADS,
            "facts_per_gen": 16, "total_facts_gen3": 48, "ddof": 1,
        },
        "per_seed_runs": [],
        "by_scale": [],
        "saved_brains": {},
    }

    print("=" * 126)
    print("[IFT-9A] Multi-Seed 3-Generation Tomasello Cultural Ratchet (v16_s4_s101, 4k->16k->65k [n=5], 262k NVMe [n=3], g_inh>=0)")
    print("=" * 126)
    for n_tot, seeds in plan:
        scale_runs = []
        for s in seeds:
            save_d = (n_tot == 16384 and s == 101)
            r = run_single_seed_ratchet(lib, prose, dna, hc, hl, n_tot, s, save_demo=save_d)
            scale_runs.append(r)
            out["per_seed_runs"].append(r)
            g1, g2, g3 = r["generations"]
            print(
                f"  N={n_tot:6d} seed={s} ({r['fork_ms_mean']:5.1f}ms, {r['bytes_per_sec']:6.0f}B/s) | "
                f"Gen1(/16): S={g1['arm1_best_solo']:4.1f} A2={g1['arm2_mean_facts']:4.1f} A3={g1['arm3_mean_facts']:4.1f} | "
                f"Gen2(/32): S={g2['arm1_best_solo']:4.1f} A2={g2['arm2_mean_facts']:4.1f} A3={g2['arm3_mean_facts']:4.1f} | "
                f"Gen3(/48): BestSolo={g3['arm1_best_solo']:4.1f} A2={g3['arm2_mean_facts']:4.1f} A3={g3['arm3_mean_facts']:4.1f} "
                f"(Surplus={g3['arm3_surplus_vs_best_solo']:+5.2f}f, G1Ret={g3['gen1_ret_arm3']:4.1f}/16)",
                flush=True,
            )
            out_path.write_text(json.dumps(out, indent=2))

        gen_agg = []
        for gi in range(3):
            gen_agg.append({
                "gen": gi + 1, "total_facts": 16 * (gi + 1),
                "arm1_mean_solo": summarize_vec([x["generations"][gi]["arm1_mean_solo"] for x in scale_runs]),
                "arm1_best_solo": summarize_vec([x["generations"][gi]["arm1_best_solo"] for x in scale_runs]),
                "arm2_mean_facts": summarize_vec([x["generations"][gi]["arm2_mean_facts"] for x in scale_runs]),
                "arm3_mean_facts": summarize_vec([x["generations"][gi]["arm3_mean_facts"] for x in scale_runs]),
                "arm3_surplus_vs_best_solo": summarize_vec([x["generations"][gi]["arm3_surplus_vs_best_solo"] for x in scale_runs]),
                "arm3_surplus_vs_mean_solo": summarize_vec([x["generations"][gi]["arm3_surplus_vs_mean_solo"] for x in scale_runs]),
                "arm3_vs_arm2_facts": summarize_vec([x["generations"][gi]["arm3_vs_arm2_facts"] for x in scale_runs]),
                "gen1_ret_arm1": summarize_vec([x["generations"][gi]["gen1_ret_arm1_mean"] for x in scale_runs]),
                "gen1_ret_arm2": summarize_vec([x["generations"][gi]["gen1_ret_arm2"] for x in scale_runs]),
                "gen1_ret_arm3": summarize_vec([x["generations"][gi]["gen1_ret_arm3"] for x in scale_runs]),
            })
        agg = {
            "N": n_tot, "n_seeds": len(seeds), "seeds": seeds,
            "fork_ms": summarize_vec([x["fork_ms_mean"] for x in scale_runs]),
            "bytes_per_sec": summarize_vec([x["bytes_per_sec"] for x in scale_runs]),
            "generations": gen_agg,
        }
        out["by_scale"].append(agg)
        g3a = gen_agg[2]
        print(
            f"  >>> AGG N={n_tot:6d} (n={len(seeds)}) Gen3(/48): BestSolo={g3a['arm1_best_solo']['mean']:.2f}+/-{g3a['arm1_best_solo']['se']:.2f} | "
            f"Arm2={g3a['arm2_mean_facts']['mean']:.2f}+/-{g3a['arm2_mean_facts']['se']:.2f} | "
            f"Arm3={g3a['arm3_mean_facts']['mean']:.2f}+/-{g3a['arm3_mean_facts']['se']:.2f} | "
            f"Surplus(A3-BestSolo)={g3a['arm3_surplus_vs_best_solo']['mean']:+.2f}+/-{g3a['arm3_surplus_vs_best_solo']['se']:.2f} "
            f"(LCB90={g3a['arm3_surplus_vs_best_solo']['lcb90']:+.2f}) | G1Ret@G3={g3a['gen1_ret_arm3']['mean']:.2f}+/-{g3a['gen1_ret_arm3']['se']:.2f}/16\n",
            flush=True,
        )
        out["meta"]["elapsed_sec"] = round(time.time() - t_all, 2)
        out_path.write_text(json.dumps(out, indent=2))

    for tag, fn_b in [
        ("v16_s4_base_N16384", "adult_ift9_v16_s4_base_N16384.brain"),
        ("v16_s4_gen3_ratchet_N16384", "adult_ift9_v16_s4_gen3_ratchet_N16384.brain"),
    ]:
        p = BRAIN_DIR / fn_b
        if p.exists():
            out["saved_brains"][tag] = {"filename": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 2)}

    out["meta"]["total_wall_sec"] = round(time.time() - t_all, 2)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[DONE] IFT-9A saved -> {out_path.name} ({out['meta']['total_wall_sec']}s)")


if __name__ == "__main__":
    main()
