#!/usr/bin/env python3
"""
Starship IFT-11A — Single-Individual Strict First-Shot Zero-Feedback Multi-Hop &
Paired Critical-Edge Swap Audit (D) across M=8 & M=96, N=4,096 -> 16,384 -> 65,536,
unfiltered 3 seeds (101, 202, 303) of StreamLM v16 (K=1) vs StreamLM v22 (K=4).

STRICT INVARIANTS:
  - 1st-shot exam: blood_dE == 0.0, each target entity queried AT MOST ONCE (asserted!)
  - Paired CRN fork apparatus (W_A vs W_B swapped critical edge vs W_mask omitted vs W_RL4 4-query RL)
  - 0% DNA evolution, 0 DNA edits, 0 C++ core changes, strict single-pool g_inh >= 0
"""
import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "8")

IFT11_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = IFT11_DIR.parent
RES_DIR   = IFT11_DIR / "results"
DNA_DIR   = IFT11_DIR / "frozen_dna"
RES_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(IFT11_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(IFT11_DIR / "tests"))

from data.language_streams import WikiCorpus
from test_gate0_ift11 import FirstShotSwapMetrics11, compile_ift11_lib, load_dna_info

NUM_THREADS = int(os.environ.get("OMP_NUM_THREADS", "8"))
SEEDS   = [101, 202, 303]
N_RUNGS = [4096, 16384, 65536]
ACT8_BYTES = np.frombuffer(b"@#$%&*+=", dtype=np.uint8)


def port_to_byte(sym: int, m_ports: int) -> int:
    if m_ports == 8:
        return int(ACT8_BYTES[sym])
    return 10 if sym == 95 else (32 + sym)


def load_clean_prose(m_ports: int) -> np.ndarray:
    wiki = WikiCorpus()
    chunks = []
    for sp in sorted(wiki.splits.keys()):
        for it in wiki.splits[sp]:
            txt = wiki.tok.decode(it["ids"]) if isinstance(it, dict) and "ids" in it else str(it)
            chunks.append(txt)
    raw = "\n".join(chunks).encode("utf-8", errors="ignore")
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    arr[arr == 0] = ord(" ")
    arr[arr >= 128] = ord(" ")
    reserved = b"?>@#$%&*+=" if m_ports == 8 else b"?>"
    for ch in reserved:
        arr[arr == ch] = ord(" ")
    return arr


def stats_mean_se(vals):
    xs = [float(v) for v in vals]
    n = len(xs)
    mean = sum(xs) / n
    if n < 2:
        return {"mean": round(mean, 6), "se": 0.0, "n": n, "values": [round(v, 6) for v in xs]}
    var = sum((v - mean) ** 2 for v in xs) / (n - 1)
    return {"mean": round(mean, 6), "se": round(math.sqrt(var / n), 6), "n": n, "values": [round(v, 6) for v in xs]}


def make_entities(m_ports: int):
    """
    16 base entities m_0..m_15 with uniform target diversity:
      - M=8: 1-byte keys in [160..175], targets 0..7 (each used twice), 16 ptr keys [176..191], 16 mid keys [192..207]
      - M=96: 2-byte ASCII keys M0..MF -> 16 distinct printable ASCII symbols; ptr keys Q0..QF, mid keys P0..PF
    Returns (base_facts, ptr2_keys, mid_keys, ptr3_keys) where base_facts = [(key_bytes, sym), ...].
    """
    if m_ports == 8:
        base_facts = [(bytes([160 + k]), k % 8) for k in range(16)]
        ptr2_keys  = [bytes([176 + k]) for k in range(16)]
        mid_keys   = [bytes([192 + k]) for k in range(16)]
        ptr3_keys  = [bytes([208 + k]) for k in range(16)]
    else:
        # 100% character-disjoint 2-byte ASCII keys across base / ptr2 / mid / ptr3 (ZERO shared chars!)
        base_pool = [f"{a}{b}".encode("ascii") for a in "abcdefgh" for b in "01"]
        ptr2_pool = [f"{a}{b}".encode("ascii") for a in "jklmnopq" for b in "23"]
        mid_pool  = [f"{a}{b}".encode("ascii") for a in "rstuvwxy" for b in "45"]
        ptr3_pool = [f"{a}{b}".encode("ascii") for a in "CDEFGHIJ" for b in "67"]
        tgt_chars = "KLMNOPQRSTUVWXYZ"  # 16 distinct uppercase ASCII targets disjoint from keys!
        base_facts = [(base_pool[k], ord(tgt_chars[k]) - 32) for k in range(16)]
        ptr2_keys  = ptr2_pool
        mid_keys   = mid_pool
        ptr3_keys  = ptr3_pool
    return base_facts, ptr2_keys, mid_keys, ptr3_keys


def build_base_consolidation_stream(prose: np.ndarray, base_facts, m_ports: int, T: int, seed: int):
    rng = np.random.default_rng(seed)
    n_p = len(prose)
    p_pos = int(rng.integers(0, max(1, n_p - 1)))
    max_w = T // 8
    u8   = np.zeros(T, dtype=np.uint8)
    demo = np.full(T, -1, dtype=np.int16)
    wid  = np.full(T, -1, dtype=np.int32)
    wtgt = np.full(max_w, -1, dtype=np.int16)
    t, wc = 0, 0

    def emit_prose(n: int):
        nonlocal t, p_pos
        nw = min(n, T - t)
        if nw <= 0: return
        if p_pos + nw <= n_p:
            u8[t:t+nw] = prose[p_pos:p_pos+nw]; p_pos += nw
        else:
            k1 = n_p - p_pos; u8[t:t+k1] = prose[p_pos:]
            u8[t+k1:t+nw] = prose[:nw-k1]; p_pos = nw - k1
        t += nw

    def emit_fact(kb: bytes, sym: int):
        nonlocal t
        gap = int(rng.integers(1, 3))
        if t + len(kb) + gap + 1 > T: emit_prose(T - t); return
        for b in kb: u8[t] = b; t += 1
        t += gap
        u8[t] = port_to_byte(sym, m_ports); demo[t] = sym; t += 1

    def emit_q(kb: bytes, sym: int, resp: int = 5):
        nonlocal t, wc
        if wc >= max_w or t + 1 + len(kb) + 1 + resp > T: emit_prose(T - t); return
        u8[t] = ord("?"); t += 1
        for b in kb: u8[t] = b; t += 1
        t += 1
        wid[t:t+resp] = wc; wtgt[wc] = sym; wc += 1; t += resp

    for kb, sym in base_facts:
        emit_fact(kb, sym); emit_prose(int(rng.integers(5, 10)))
    while t < T - 20 and wc < max_w:
        emit_prose(int(rng.integers(6, 12)))
        kb, sym = base_facts[int(rng.integers(0, len(base_facts)))]
        if rng.random() < 0.52:
            emit_fact(kb, sym)
        else:
            emit_q(kb, sym, 5)
    emit_prose(T - t)
    return u8, demo, wid, wtgt, wc


def build_counterfactual_bundle(prose: np.ndarray, m_ports: int, mode: str, seed: int):
    """
    Build exact paired counterfactual bundle for mode in {'2hF', '2hL', '3hF', '3hL'}:
      - 16 paired probes i=0..15:
          W_A links q_i -> m1_i (target a1_i)
          W_B links q_i -> m2_i (target a2_i != a1_i, specifically m2_i = (i + 3) % 16 so a2_i != a1_i always!)
          W_mask replaces every pointer statement with neutral prose of EXACT SAME BYTE LENGTH!
      - For Forward ('2hF', '3hF'): base_stream consolidates m_0..m_15 FIRST (T_base=6000),
        then W_A/W_B/W_mask diverge on T_exp=3600 (4 pointer rounds + light base maintenance).
      - For Late-Grounded ('2hL', '3hL'): base_stream is warm prose ONLY (T_base=600, ZERO m_k exposure!),
        then W_A/W_B/W_mask diverge on T_exp=7200: pointers FIRST (4 rounds before ANY m_k has a value!),
        followed by identical base fact consolidation of m_0..m_15!
    """
    base_facts, ptr2_keys, mid_keys, ptr3_keys = make_entities(m_ports)
    is_3hop = mode in ("3hF", "3hL")
    is_late = mode in ("2hL", "3hL")

    # Ensure strictly a1 != a2 for every probe i=0..15
    pairs = []
    for i in range(16):
        m1 = i
        m2 = (i + 3) % 16
        assert base_facts[m1][1] != base_facts[m2][1]
        pairs.append((i, m1, m2))

    if not is_late:
        T_base = 6000
        st_base = build_base_consolidation_stream(prose, base_facts, m_ports, T_base, seed + 1)
    else:
        T_base = 600
        u8_b = prose[:T_base].copy()
        st_base = (u8_b, np.full(T_base, -1, dtype=np.int16), np.full(T_base, -1, dtype=np.int32), np.full(16, -1, dtype=np.int16), 0)

    T_exp = 7200 if is_late else 3600

    def build_exp_stream(variant: str):
        # variant in {'A', 'B', 'M'} — uses IDENTICAL rng sequence so prose/base timing is 100% bit-aligned!
        rng = np.random.default_rng(seed + 77)
        n_p = len(prose)
        p_pos = int(rng.integers(0, max(1, n_p - 1)))
        max_w = T_exp // 8
        u8   = np.zeros(T_exp, dtype=np.uint8)
        demo = np.full(T_exp, -1, dtype=np.int16)
        wid  = np.full(T_exp, -1, dtype=np.int32)
        wtgt = np.full(max_w, -1, dtype=np.int16)
        t, wc = 0, 0

        def emit_prose(n: int):
            nonlocal t, p_pos
            nw = min(n, T_exp - t)
            if nw <= 0: return
            if p_pos + nw <= n_p:
                u8[t:t+nw] = prose[p_pos:p_pos+nw]; p_pos += nw
            else:
                k1 = n_p - p_pos; u8[t:t+k1] = prose[p_pos:]
                u8[t+k1:t+nw] = prose[:nw-k1]; p_pos = nw - k1
            t += nw

        def emit_ptr_or_mask(pk: bytes, dk: bytes):
            nonlocal t
            need = 2 + len(pk) + 1 + len(dk) + 1
            if t + need > T_exp: emit_prose(T_exp - t); return
            if variant == "M":
                # Exact same byte length of neutral prose!
                emit_prose(need)
            else:
                u8[t] = ord(">"); t += 2
                for b in pk: u8[t] = b; t += 1
                t += 1
                for b in dk: u8[t] = b; t += 1
                t += 1

        def emit_fact(kb: bytes, sym: int):
            nonlocal t
            gap = int(rng.integers(1, 3))
            if t + len(kb) + gap + 1 > T_exp: emit_prose(T_exp - t); return
            for b in kb: u8[t] = b; t += 1
            t += gap
            u8[t] = port_to_byte(sym, m_ports); demo[t] = sym; t += 1

        def emit_q(kb: bytes, sym: int, resp: int = 5):
            nonlocal t, wc
            if wc >= max_w or t + 1 + len(kb) + 1 + resp > T_exp: emit_prose(T_exp - t); return
            u8[t] = ord("?"); t += 1
            for b in kb: u8[t] = b; t += 1
            t += 1
            wid[t:t+resp] = wc; wtgt[wc] = sym; wc += 1; t += resp

        # Pointer exposition (4 rounds — in 3-hop, swap the critical edge mid_i -> m1 vs mid_i -> m2!)
        for _ in range(4):
            for i, m1, m2 in pairs:
                m_tgt = m1 if variant == "A" else m2
                if not is_3hop:
                    emit_ptr_or_mask(ptr2_keys[i], base_facts[m_tgt][0])
                    emit_prose(int(rng.integers(6, 10)))
                else:
                    emit_ptr_or_mask(mid_keys[i], base_facts[m_tgt][0])
                    emit_prose(int(rng.integers(5, 8)))
                    emit_ptr_or_mask(ptr3_keys[i], mid_keys[i])
                    emit_prose(int(rng.integers(6, 10)))
        emit_prose(16)

        if is_late:
            # Late-Grounded: NOW ground m_0..m_15 AFTER pointers!
            for kb, sym in base_facts:
                emit_fact(kb, sym); emit_prose(int(rng.integers(5, 9)))
            while t < T_exp - 20 and wc < max_w:
                emit_prose(int(rng.integers(6, 12)))
                kb, sym = base_facts[int(rng.integers(0, len(base_facts)))]
                if rng.random() < 0.52:
                    emit_fact(kb, sym)
                else:
                    emit_q(kb, sym, 5)
        else:
            # Forward: light base refresher interleaved with final pointer reinforcement
            while t < T_exp - 20 and wc < max_w:
                emit_prose(int(rng.integers(6, 12)))
                r = float(rng.random())
                if r < 0.35:
                    i, m1, m2 = pairs[int(rng.integers(0, 16))]
                    m_tgt = m1 if variant == "A" else m2
                    if not is_3hop:
                        emit_ptr_or_mask(ptr2_keys[i], base_facts[m_tgt][0])
                    else:
                        emit_ptr_or_mask(mid_keys[i], base_facts[m_tgt][0])
                        emit_prose(4)
                        emit_ptr_or_mask(ptr3_keys[i], mid_keys[i])
                elif r < 0.70:
                    kb, sym = base_facts[int(rng.integers(0, len(base_facts)))]
                    emit_fact(kb, sym)
                else:
                    kb, sym = base_facts[int(rng.integers(0, len(base_facts)))]
                    emit_q(kb, sym, 5)
        emit_prose(T_exp - t)
        return u8, demo, wid, wtgt, wc

    st_A = build_exp_stream("A")
    st_B = build_exp_stream("B")
    st_M = build_exp_stream("M")

    key_stride = 4
    pkeys  = np.zeros((16, key_stride), dtype=np.uint8)
    pklens = np.zeros(16, dtype=np.int32)
    tgt_a1 = np.zeros(16, dtype=np.int16)
    tgt_a2 = np.zeros(16, dtype=np.int16)
    for i, m1, m2 in pairs:
        qk = ptr3_keys[i] if is_3hop else ptr2_keys[i]
        pkeys[i, :len(qk)] = np.frombuffer(qk, dtype=np.uint8)
        pklens[i] = len(qk)
        tgt_a1[i] = base_facts[m1][1]
        tgt_a2[i] = base_facts[m2][1]

    return {
        "st_base": st_base, "st_A": st_A, "st_B": st_B, "st_M": st_M,
        "pkeys": np.ascontiguousarray(pkeys), "pklens": np.ascontiguousarray(pklens),
        "key_stride": key_stride, "tgt_a1": np.ascontiguousarray(tgt_a1), "tgt_a2": np.ascontiguousarray(tgt_a2),
        "is_3hop": int(is_3hop),
    }


def run_ift11a():
    only_m96 = ("--only-m96" in sys.argv)
    t_all = time.time()
    lib = compile_ift11_lib()
    m_list = (96,) if only_m96 else (8, 96)
    prose_map = {m: load_clean_prose(m) for m in m_list}
    modes = ["2hF", "2hL", "3hF", "3hL"]

    # Prebuild paired CRN counterfactual bundles shared identically across v16 & v22, all seeds & sizes!
    bundles = {}
    for m_ports in m_list:
        bundles[m_ports] = {}
        for mi, mode in enumerate(modes):
            bundles[m_ports][mode] = build_counterfactual_bundle(prose_map[m_ports], m_ports, mode, seed=20261100 + m_ports * 10 + mi)

    out_path = RES_DIR / "ift11a_firstshot_edgeswap.json"
    if only_m96 and out_path.exists():
        results = json.loads(out_path.read_text())
    else:
        results = {
            "meta": {
                "seeds": SEEDS, "n_rungs": N_RUNGS, "m_ports_list": [8, 96], "modes": modes,
                "num_threads": NUM_THREADS, "n_probes_per_run": 16,
                "protocol": "Strict 1st-shot zero-feedback (blood_dE=0, max 1 query/entity) paired critical-edge swap W_A vs W_B vs W_mask vs W_RL4 (100% character-disjoint keys)",
            },
            "per_seed": {},
            "summary": {},
            "invariants": {"max_abs_exam_blood_dE": 0.0, "max_exam_queries_per_entity": 0},
        }

    def save_now():
        out_path.write_text(json.dumps(results, indent=2) + "\n")

    for m_ports in m_list:
        mk = f"M{m_ports}"
        results["per_seed"][mk] = {}
        results["summary"][mk]  = {}
        prose = prose_map[m_ports]
        for mode in modes:
            print(f"\n=== [IFT-11A {mk} {mode}] Strict 1st-Shot Zero-Feedback Critical-Edge Swap (s3, 3 seeds) ===", flush=True)
            results["per_seed"][mk][mode] = {}
            results["summary"][mk][mode]  = {}
            b = bundles[m_ports][mode]
            u8_b, dm_b, wi_b, wt_b, nw_b = b["st_base"]
            u8_A, dm_A, wi_A, wt_A, nw_A = b["st_A"]
            u8_B, dm_B, wi_B, wt_B, nw_B = b["st_B"]
            u8_M, dm_M, wi_M, wt_M, nw_M = b["st_M"]

            for fam in ("v16", "v22"):
                results["per_seed"][mk][mode][fam] = {}
                results["summary"][mk][mode][fam]  = {}
                for N in N_RUNGS:
                    nk = f"N{N}"
                    results["per_seed"][mk][mode][fam][nk] = {}
                    rows = []
                    for sd in SEEDS:
                        arr, h, ud = load_dna_info(DNA_DIR / f"{fam}_dend_armC_s3_seed{sd}_H16.bin")
                        m = FirstShotSwapMetrics11()
                        rc = lib.ift11_run_firstshot_edgeswap(
                            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, m_ports, ud, N,
                            ctypes.c_uint64(110000 + sd), NUM_THREADS,
                            len(u8_b), u8_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), dm_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                            wi_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wt_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), nw_b,
                            len(u8_A),
                            u8_A.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), dm_A.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                            wi_A.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wt_A.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), nw_A,
                            u8_B.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), dm_B.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                            wi_B.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wt_B.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), nw_B,
                            u8_M.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), dm_M.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                            wi_M.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wt_M.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), nw_M,
                            16, b["pkeys"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            b["pklens"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), b["key_stride"],
                            b["tgt_a1"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                            b["tgt_a2"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                            b["is_3hop"], prose.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(prose),
                            ctypes.byref(m),
                        )
                        assert rc == 0
                        assert m.exam_max_abs_blood_dE == 0.0 and m.exam_max_queries_per_entity == 1
                        results["invariants"]["max_abs_exam_blood_dE"] = max(results["invariants"]["max_abs_exam_blood_dE"], float(m.exam_max_abs_blood_dE))
                        results["invariants"]["max_exam_queries_per_entity"] = max(results["invariants"]["max_exam_queries_per_entity"], int(m.exam_max_queries_per_entity))
                        rec = {
                            "base_1hop_acc": round(float(m.base_1hop_acc), 6),
                            "acc_1st_pooled": round(float(m.acc_1st_pooled), 6),
                            "acc_1st_A": round(float(m.acc_1st_A), 6),
                            "acc_1st_B": round(float(m.acc_1st_B), 6),
                            "acc_mask": round(float(m.acc_mask), 6),
                            "delta_swap": round(float(m.delta_swap), 6),
                            "d_joint": round(float(m.d_joint), 6),
                            "rl4_q1_acc": round(float(m.rl4_q1_acc), 6),
                            "rl4_q4_acc": round(float(m.rl4_q4_acc), 6),
                            "rl4_lift": round(float(m.rl4_q4_acc - m.rl4_q1_acc), 6),
                            "speak_rate_A": round(float(m.speak_rate_A), 6),
                            "mean_active_hid": round(float(m.mean_active_hid), 3),
                            "bytes_per_sec": round(float(m.bytes_per_sec), 1),
                        }
                        results["per_seed"][mk][mode][fam][nk][str(sd)] = rec
                        rows.append(rec)
                    sm = {
                        k: stats_mean_se([r[k] for r in rows])
                        for k in ("base_1hop_acc", "acc_1st_pooled", "acc_mask", "delta_swap", "d_joint",
                                  "rl4_q1_acc", "rl4_q4_acc", "rl4_lift", "speak_rate_A", "mean_active_hid")
                    }
                    results["summary"][mk][mode][fam][nk] = sm
                    print(
                        f"  [{mk} {mode} {fam} N={N:5d}] 1st={100*sm['acc_1st_pooled']['mean']:5.1f}±{100*sm['acc_1st_pooled']['se']:4.1f}% "
                        f"mask={100*sm['acc_mask']['mean']:5.1f}% | dSwap={100*sm['delta_swap']['mean']:+5.1f}±{100*sm['delta_swap']['se']:4.1f}pp "
                        f"D_jnt={100*sm['d_joint']['mean']:4.1f}% | RL4: q1={100*sm['rl4_q1_acc']['mean']:4.1f}%->q4={100*sm['rl4_q4_acc']['mean']:4.1f}% "
                        f"(base1H={100*sm['base_1hop_acc']['mean']:4.1f}%)",
                        flush=True,
                    )
                    save_now()

    results["meta"]["wall_sec"] = round(time.time() - t_all, 2)
    save_now()
    print(f"\n[IFT-11A COMPLETE] Saved {out_path} in {results['meta']['wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    run_ift11a()
