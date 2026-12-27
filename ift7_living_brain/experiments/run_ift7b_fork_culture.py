#!/usr/bin/env python3
"""
Starship IFT-7B: Zero-Weight-Copy Adult Brain Forking (< 0.1s) & Pure Acoustic/ASCII
                 Peer-to-Peer Cultural Teaching + Adversarial Liar Jamming
====================================================================================
STRICTLY CPU + NVMe ONLY (CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=12).
STRICTLY ZERO DNA EVOLUTION, ZERO DNA EDITS, ZERO WEIGHT AVERAGING/COPYING,
AND ZERO ORACLE SUBSTITUTION DURING PEER DIALOGUE!

  1. Cultivate Literate Adult Base (`K_0 = 16` shared facts + `SPK_PEER` vs `SPK_LIAR`
     speaker-trust calibration on `[OFF_SPK..OFF_SPK+4)`).
  2. Instant Adult Connectome Fork (`t_fork`, `< 0.1s`) -> `Clone-Alpha` & `Clone-Beta`.
  3. Disjoint Parallel Frontier Exploration (`Clone-Alpha` -> Frontier A `16` rules + 2H ptrs;
     `Clone-Beta` -> Frontier B `16` disjoint rules + 2H ptrs; real metabolic consequences).
  4. Pure Acoustic/ASCII Peer-to-Peer Cultural Transmission:
     - Capture `Clone-Alpha`'s ACTUAL spoken output on Frontier A (silent = abstention;
       wrong = honest error transmission; ZERO oracle ground-truth substitution!).
     - Feed raw spoken ASCII utterances on `SPK_PEER` into `Clone-Beta`'s cochlea (and
       symmetrically `Clone-Beta` -> `Clone-Alpha`) with ZERO weight copy & ZERO oracle food!
  5. 3 Controlled Conditions across N = 4,096 -> 16,384 -> 65,536 (+ N = 262,144 NVMe!):
     - Arm 1: Isolated Fork Control
     - Arm 2: Peer-to-Peer Acoustic/ASCII Cultural Exchange (Taught Recall, Own Retention,
              Combined A U B Cultural Capacity, Fidelity Ratio)
     - Arm 3: Adversarial 50/50 Peer + Liar Jamming (`Arm C` Speaker-Aware vs
              `Speaker-Channels-Zeroed` causal ablation!)
"""
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "12"

REPO_ROOT = Path(__file__).resolve().parents[2]
IFT7_DIR  = REPO_ROOT / "ift7_living_brain"
DNA_DIR   = IFT7_DIR / "dna"
RES_DIR   = IFT7_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

BRAIN_DIR = Path(os.environ.get("IFT7_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(IFT7_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(IFT7_DIR / "tests"))
if str(IFT7_DIR / "experiments") not in sys.path:
    sys.path.insert(0, str(IFT7_DIR / "experiments"))

from test_gate0_ift7 import compile_ift7_lib, infer_h
from run_ift7a_4char_ablation import (
    char_to_port96, load_clean_prose, load_dna,
    PV_V16_GLOBAL, PV_V17_GLOBAL, PV_LAMINA_DALE_0, PV_LAMINA_V19,
)

CAT_1HOP     = 0
CAT_UNKNOWN  = 1
CAT_2HOP     = 3
CAT_MULTI_TR = 4
MAX_SEQ_LEN  = 4

SPK_PEER = 0
SPK_LIAR = 1


class StreamEvalMetrics7(ctypes.Structure):
    _fields_ = [
        ("acc_1hop", ctypes.c_float), ("acc_2hop", ctypes.c_float), ("acc_trust", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("mean_deep_hid", ctypes.c_float),
        ("g_inh_final", ctypes.c_float), ("g_inh_deep_final", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("bytes_per_sec", ctypes.c_float), ("wall_sec", ctypes.c_float),
        ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int),
        ("q2_tot", ctypes.c_int), ("q2_ok", ctypes.c_int),
        ("qtr_tot", ctypes.c_int), ("qtr_ok", ctypes.c_int),
        ("unk_tot", ctypes.c_int), ("unk_sil", ctypes.c_int),
        ("repro_total", ctypes.c_int), ("resusc_total", ctypes.c_int),
    ]


def bind_fork_api(lib: ctypes.CDLL) -> ctypes.CDLL:
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p  = ctypes.POINTER(ctypes.c_uint8)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    lib.ift7_brain_create.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_char_p,
    ]
    lib.ift7_brain_create.restype = ctypes.c_void_p
    lib.ift7_brain_fork.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    lib.ift7_brain_fork.restype  = ctypes.c_void_p
    lib.ift7_brain_free.argtypes = [ctypes.c_void_p]
    lib.ift7_brain_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.ift7_brain_save.restype  = ctypes.c_int
    lib.ift7_brain_run_stream.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, f32_p, i32_p, i16_p, u8_p, u8_p, ctypes.c_int,
        ctypes.POINTER(StreamEvalMetrics7),
    ]
    lib.ift7_brain_run_stream.restype = ctypes.c_int
    lib.ift7_brain_query_seq.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.ift7_brain_query_seq.restype = ctypes.c_int
    return lib


# Disjoint Printable-ASCII Knowledge Packs (M=96 -> 1.0417% blind chance!)
BASE_FACTS = [
    ("K0", "A"), ("K1", "B"), ("K2", "C"), ("K3", "D"),
    ("K4", "E"), ("K5", "F"), ("K6", "G"), ("K7", "H"),
    ("K8", "J"), ("K9", "K"), ("M0", "L"), ("M1", "M"),
    ("M2", "N"), ("M3", "P"), ("M4", "Q"), ("M5", "R"),
]
# Frontier A: 12 1-hop facts + 4 2-hop pointers = 16 disjoint discoveries
FRONTIER_A_1H = [
    ("A0", "1"), ("A1", "2"), ("A2", "3"), ("A3", "4"),
    ("A4", "5"), ("A5", "6"), ("A6", "7"), ("A7", "8"),
    ("A8", "9"), ("A9", "a"), ("C0", "b"), ("C1", "c"),
]
FRONTIER_A_2H = [("PA", "A0", "1"), ("PB", "A1", "2"), ("PC", "A2", "3"), ("PD", "A3", "4")]

# Frontier B: 12 1-hop facts + 4 2-hop pointers = 16 completely disjoint discoveries
FRONTIER_B_1H = [
    ("B0", "d"), ("B1", "e"), ("B2", "f"), ("B3", "g"),
    ("B4", "h"), ("B5", "j"), ("B6", "k"), ("B7", "m"),
    ("B8", "n"), ("B9", "p"), ("D0", "q"), ("D1", "r"),
]
FRONTIER_B_2H = [("QA", "B0", "d"), ("QB", "B1", "e"), ("QC", "B2", "f"), ("QD", "B3", "g")]

# Contradicting liar values for Frontier A (guaranteed != true value!)
LIAR_VALS_A = {
    "A0": "z", "A1": "y", "A2": "x", "A3": "w",
    "A4": "v", "A5": "u", "A6": "t", "A7": "s",
    "A8": "Z", "A9": "Y", "C0": "X", "C1": "W",
    "PA": "V", "PB": "U", "PC": "T", "PD": "S",
}


def _stream_builder(prose: np.ndarray, T: int, seed: int):
    rng = np.random.default_rng(seed)
    n_prose = len(prose)
    p_pos = int(rng.integers(0, max(1, n_prose - 1)))
    max_wins = max(64, T // 8)
    u8   = np.zeros(T, dtype=np.uint8)
    demo = np.full(T, -1, dtype=np.int16)
    spk  = np.zeros((T, 4), dtype=np.float32)
    wid  = np.full(T, -1, dtype=np.int32)
    wtgt = np.full((max_wins, MAX_SEQ_LEN), -1, dtype=np.int16)
    wlen = np.zeros(max_wins, dtype=np.uint8)
    wcat = np.zeros(max_wins, dtype=np.uint8)
    state = {"t": 0, "wc": 0, "p_pos": p_pos}

    def emit_prose(n: int):
        nw = min(n, T - state["t"])
        if nw <= 0:
            return
        pp = state["p_pos"]
        if pp + nw <= n_prose:
            u8[state["t"]:state["t"]+nw] = prose[pp:pp+nw]; state["p_pos"] = pp + nw
        else:
            k1 = n_prose - pp
            u8[state["t"]:state["t"]+k1] = prose[pp:]
            rem = nw - k1
            u8[state["t"]+k1:state["t"]+nw] = prose[:rem]; state["p_pos"] = rem
        state["t"] += nw

    def emit_fact(key: str, val: str, spk_id: int = -1):
        gap = int(rng.integers(1, 3))
        kb = key.encode("ascii")
        need = len(kb) + gap + len(val)
        if state["t"] + need > T:
            emit_prose(T - state["t"]); return
        t0 = state["t"]
        for b in kb:
            u8[state["t"]] = b; state["t"] += 1
        state["t"] += gap
        for ch in val:
            u8[state["t"]] = ord(ch); demo[state["t"]] = char_to_port96(ch); state["t"] += 1
        if 0 <= spk_id < 4:
            spk[t0:state["t"], spk_id] = 1.0

    def emit_ptr(pk: str, dk: str, spk_id: int = -1):
        pb, db = pk.encode("ascii"), dk.encode("ascii")
        need = 2 + len(pb) + 1 + len(db) + 1
        if state["t"] + need > T:
            emit_prose(T - state["t"]); return
        t0 = state["t"]
        u8[state["t"]] = ord(">"); state["t"] += 2
        for b in pb: u8[state["t"]] = b; state["t"] += 1
        state["t"] += 1
        for b in db: u8[state["t"]] = b; state["t"] += 1
        state["t"] += 1
        if 0 <= spk_id < 4:
            spk[t0:state["t"], spk_id] = 1.0

    def emit_q(key: str, val: str, cat: int, resp: int = 4):
        kb = key.encode("ascii")
        if state["wc"] >= max_wins or state["t"] + 1 + len(kb) + 1 + resp > T:
            emit_prose(T - state["t"]); return
        u8[state["t"]] = ord("?"); state["t"] += 1
        for b in kb: u8[state["t"]] = b; state["t"] += 1
        state["t"] += 1
        wc = state["wc"]
        wid[state["t"]:state["t"]+resp] = wc
        wlen[wc] = len(val)
        for s, ch in enumerate(val): wtgt[wc, s] = char_to_port96(ch)
        wcat[wc] = cat
        state["wc"] += 1; state["t"] += resp

    return rng, state, (u8, demo, spk, wid, wtgt, wlen, wcat), emit_prose, emit_fact, emit_ptr, emit_q


def build_base_calibration_stream(prose: np.ndarray, T: int = 24000, use_speakers: bool = True, seed: int = 77201):
    """Stage 1: Shared K_0=16 foundation facts + SPK_PEER (reliable) vs SPK_LIAR (wrong) trust calibration."""
    rng, st, bufs, emit_prose, emit_fact, _, emit_q = _stream_builder(prose, T, seed)
    liar_pool = list("0123456789xyzUVW")
    s_peer = SPK_PEER if use_speakers else -1
    s_liar = SPK_LIAR if use_speakers else -1

    # Ground K_0 shared foundation via SPK_PEER first, then interleave contested SPK_PEER vs SPK_LIAR calibration
    for k, v in BASE_FACTS:
        emit_fact(k, v, s_peer); emit_prose(int(rng.integers(5, 10)))

    while st["t"] < T - 32:
        emit_prose(int(rng.integers(6, 12)))
        r = float(rng.random())
        idx = int(rng.integers(0, len(BASE_FACTS)))
        k, v = BASE_FACTS[idx]
        if r < 0.35:
            # Contested speaker calibration pair: 50/50 random order (zero recency leak!)
            bad_v = liar_pool[(idx + 5) % len(liar_pool)]
            if bad_v == v:
                bad_v = "!"
            if rng.random() < 0.5:
                emit_fact(k, v, s_peer); emit_prose(int(rng.integers(4, 8)))
                emit_fact(k, bad_v, s_liar); emit_prose(int(rng.integers(4, 8)))
            else:
                emit_fact(k, bad_v, s_liar); emit_prose(int(rng.integers(4, 8)))
                emit_fact(k, v, s_peer); emit_prose(int(rng.integers(4, 8)))
            emit_q(k, v, CAT_MULTI_TR, 4)
        elif r < 0.65:
            emit_fact(k, v, s_peer)
        else:
            emit_q(k, v, CAT_1HOP, 4)
    emit_prose(T - st["t"])
    return (*bufs, st["wc"])


def build_frontier_stream(prose: np.ndarray, facts_1h, ptrs_2h, T: int = 30000, seed: int = 77211):
    """Stage 2: Disjoint frontier physical exploration (12 1-hop + 4 2-hop pointers, real metabolic food/toxin)."""
    rng, st, bufs, emit_prose, emit_fact, emit_ptr, emit_q = _stream_builder(prose, T, seed)
    for k, v in facts_1h:
        emit_fact(k, v, -1); emit_prose(int(rng.integers(5, 10)))
    for pk, dk, _ in ptrs_2h:
        emit_ptr(pk, dk, -1); emit_prose(int(rng.integers(5, 10)))

    while st["t"] < T - 26:
        emit_prose(int(rng.integers(7, 13)))
        r = float(rng.random())
        if r < 0.34:
            k, v = facts_1h[int(rng.integers(0, len(facts_1h)))]
            emit_fact(k, v, -1)
        elif r < 0.48:
            pk, dk, _ = ptrs_2h[int(rng.integers(0, len(ptrs_2h)))]
            emit_ptr(pk, dk, -1)
        elif r < 0.80:
            k, v = facts_1h[int(rng.integers(0, len(facts_1h)))]
            emit_q(k, v, CAT_1HOP, 4)
        else:
            pk, _, v = ptrs_2h[int(rng.integers(0, len(ptrs_2h)))]
            emit_q(pk, v, CAT_2HOP, 10)
    emit_prose(T - st["t"])
    return (*bufs, st["wc"])


def build_peer_dialogue_stream(
    prose: np.ndarray,
    spoken_pairs,            # list of (key, actual_spoken_char) captured directly from Teacher Clone!
    rounds: int = 12,
    use_speakers: bool = True,
    adversarial_liar_map=None,  # if non-None, interleave 50/50 SPK_LIAR wrong values!
    seed: int = 77251,
):
    """
    Stage 3: Pure Acoustic/ASCII Peer-to-Peer Cultural Transmission!
      - STRICTLY ZERO oracle food (0 query windows -> blood_dE = 0 during passive listening!)
      - STRICTLY Teacher's OWN actual spoken ASCII utterances (silent keys are omitted!).
      - If adversarial_liar_map is set, interleaves 50/50 randomized SPK_LIAR wrong values
        for the exact same keys!
    """
    if not spoken_pairs:
        T = 256
        _, st, bufs, emit_prose, _, _, _ = _stream_builder(prose, T, seed)
        emit_prose(T)
        return (*bufs, 0)

    mult = 2 if adversarial_liar_map is not None else 1
    T = max(1024, rounds * len(spoken_pairs) * mult * 24 + 256)
    rng, st, bufs, emit_prose, emit_fact, _, _ = _stream_builder(prose, T, seed)
    s_peer = SPK_PEER if use_speakers else -1
    s_liar = SPK_LIAR if use_speakers else -1

    for _ in range(rounds):
        order = rng.permutation(len(spoken_pairs))
        for idx in order:
            key, spk_val = spoken_pairs[int(idx)]
            if adversarial_liar_map is not None and key in adversarial_liar_map:
                liar_v = adversarial_liar_map[key]
                # 50/50 randomized order so recency cannot solve it!
                if rng.random() < 0.5:
                    emit_fact(key, spk_val, s_peer); emit_prose(int(rng.integers(6, 12)))
                    emit_fact(key, liar_v, s_liar);  emit_prose(int(rng.integers(6, 12)))
                else:
                    emit_fact(key, liar_v, s_liar);  emit_prose(int(rng.integers(6, 12)))
                    emit_fact(key, spk_val, s_peer); emit_prose(int(rng.integers(6, 12)))
            else:
                emit_fact(key, spk_val, s_peer)
                emit_prose(int(rng.integers(8, 15)))
    emit_prose(T - st["t"])
    return (*bufs, 0)


def run_stream_on_brain(lib, handle, stream_tuple, plasticity_on: int = 1, reset_fast: int = 1):
    u8, demo, spk, wid, wtgt, wlen, wcat, wc = stream_tuple
    m = StreamEvalMetrics7()
    rc = lib.ift7_brain_run_stream(
        handle, 12, plasticity_on, reset_fast, len(u8),
        u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        spk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wc, ctypes.byref(m),
    )
    assert rc == 0, f"ift7_brain_run_stream failed rc={rc}"
    return m


def probe_facts(lib, handle, items, resp_ticks: int = 6):
    """
    Non-destructive probe (plasticity=OFF) returning:
      (acc, spoken_rate, spoken_pairs, details)
    where spoken_pairs contains ONLY items the brain actually chose to speak!
    """
    ok = 0
    spoken_cnt = 0
    spoken_pairs = []
    details = []
    buf = ctypes.create_string_buffer(16)
    pv = ctypes.c_float(0.0)
    lat = ctypes.c_int(-1)
    for key, exp in items:
        kb = key.encode("ascii")
        n = lib.ift7_brain_query_seq(
            handle, kb, len(kb), resp_ticks, 1, 0, 1,
            buf, ctypes.byref(pv), ctypes.byref(lat),
        )
        got = buf.value.decode("ascii", errors="ignore")[:1] if n > 0 else ""
        hit = (got == exp)
        if got:
            spoken_cnt += 1
            spoken_pairs.append((key, got))
        ok += int(hit)
        details.append({"key": key, "exp": exp, "got": got, "ok": hit})
    tot = max(1, len(items))
    return ok / tot, spoken_cnt / tot, spoken_pairs, details


def run_fork_experiment(lib, prose, gname, fn, pv_m, m1_on, v19_cc, n_tot,
                        use_speakers=True, run_adversarial=False, save_prefix=None, nvme_262k=False):
    dna, hc, hl = load_dna(DNA_DIR / fn)
    all_A = [(k, v) for k, v in FRONTIER_A_1H] + [(pk, v) for pk, _, v in FRONTIER_A_2H]
    all_B = [(k, v) for k, v in FRONTIER_B_1H] + [(pk, v) for pk, _, v in FRONTIER_B_2H]

    nvme_base = Path(f"/tmp/ift7b_{gname}_base_{n_tot}.bin") if nvme_262k else None
    nvme_a    = Path(f"/tmp/ift7b_{gname}_alpha_{n_tot}.bin") if nvme_262k else None
    nvme_b    = Path(f"/tmp/ift7b_{gname}_beta_{n_tot}.bin") if nvme_262k else None

    h_base = lib.ift7_brain_create(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
        n_tot, pv_m, 1, m1_on, 0, v19_cc, ctypes.c_uint64(77301), 12,
        str(nvme_base).encode("utf-8") if nvme_base else None,
    )
    assert h_base, "ift7_brain_create failed"

    # Stage 1: Shared Foundation + Speaker Trust Calibration
    T_base = 18000 if nvme_262k else 24000
    T_fr   = 22000 if nvme_262k else 30000
    s_base = build_base_calibration_stream(prose, T=T_base, use_speakers=use_speakers, seed=77201)
    m_base = run_stream_on_brain(lib, h_base, s_base, plasticity_on=1, reset_fast=1)
    base_k0_acc, _, _, _ = probe_facts(lib, h_base, BASE_FACTS, 4)

    if save_prefix:
        p_base = BRAIN_DIR / f"{save_prefix}_fork_base_N{n_tot}.brain"
        lib.ift7_brain_save(h_base, str(p_base).encode("utf-8"))

    # Stage 2: Instant Adult Fork -> Clone-Alpha & Clone-Beta (< 0.1s RAM!)
    f_sec_a = ctypes.c_double(0.0)
    f_sec_b = ctypes.c_double(0.0)
    h_alpha = lib.ift7_brain_fork(h_base, str(nvme_a).encode("utf-8") if nvme_a else None, 12, ctypes.byref(f_sec_a))
    h_beta  = lib.ift7_brain_fork(h_base, str(nvme_b).encode("utf-8") if nvme_b else None, 12, ctypes.byref(f_sec_b))
    assert h_alpha and h_beta, "ift7_brain_fork failed"
    lib.ift7_brain_free(h_base)
    if nvme_base and nvme_base.exists():
        nvme_base.unlink()

    # Stage 3: Disjoint Frontier Exploration
    s_fr_a = build_frontier_stream(prose, FRONTIER_A_1H, FRONTIER_A_2H, T=T_fr, seed=77211)
    s_fr_b = build_frontier_stream(prose, FRONTIER_B_1H, FRONTIER_B_2H, T=T_fr, seed=77222)
    run_stream_on_brain(lib, h_alpha, s_fr_a, plasticity_on=1, reset_fast=1)
    run_stream_on_brain(lib, h_beta,  s_fr_b, plasticity_on=1, reset_fast=1)

    # Arm 1 (Isolated Fork Control): Probe BOTH clones BEFORE any peer dialogue!
    a_own_pre, a_spk_rate, alpha_spoken_A, _ = probe_facts(lib, h_alpha, all_A, 8)
    a_1h_pre, _, _, _                        = probe_facts(lib, h_alpha, FRONTIER_A_1H, 4)
    a_2h_pre, _, _, _                        = probe_facts(lib, h_alpha, [(p, v) for p, _, v in FRONTIER_A_2H], 10)
    b_own_pre, b_spk_rate, beta_spoken_B, _  = probe_facts(lib, h_beta,  all_B, 8)
    b_1h_pre, _, _, _                        = probe_facts(lib, h_beta,  FRONTIER_B_1H, 4)
    b_2h_pre, _, _, _                        = probe_facts(lib, h_beta,  [(p, v) for p, _, v in FRONTIER_B_2H], 10)
    b_on_A_iso, _, _, _                      = probe_facts(lib, h_beta,  all_A, 8)
    a_on_B_iso, _, _, _                      = probe_facts(lib, h_alpha, all_B, 8)

    # Fork Beta_adv BEFORE clean peer dialogue if testing Arm 3 (Adversarial Peer + Liar Jamming)
    h_beta_adv = None
    if run_adversarial:
        f_adv = ctypes.c_double(0.0)
        h_beta_adv = lib.ift7_brain_fork(h_beta, None, 12, ctypes.byref(f_adv))

    # Arm 2: Pure Acoustic/ASCII Peer-to-Peer Cultural Exchange (0 weight copy, 0 oracle food!)
    rounds_peer = 10 if nvme_262k else 12
    s_peer_A_to_B = build_peer_dialogue_stream(prose, alpha_spoken_A, rounds=rounds_peer, use_speakers=use_speakers, adversarial_liar_map=None, seed=77251)
    s_peer_B_to_A = build_peer_dialogue_stream(prose, beta_spoken_B,  rounds=rounds_peer, use_speakers=use_speakers, adversarial_liar_map=None, seed=77252)
    run_stream_on_brain(lib, h_beta,  s_peer_A_to_B, plasticity_on=1, reset_fast=1)
    run_stream_on_brain(lib, h_alpha, s_peer_B_to_A, plasticity_on=1, reset_fast=1)

    b_taught_A, _, _, _  = probe_facts(lib, h_beta,  all_A, 8)
    b_taught_A1, _, _, _ = probe_facts(lib, h_beta,  FRONTIER_A_1H, 4)
    b_own_B_post, _, _, _= probe_facts(lib, h_beta,  all_B, 8)
    b_k0_post, _, _, _   = probe_facts(lib, h_beta,  BASE_FACTS, 4)

    a_taught_B, _, _, _  = probe_facts(lib, h_alpha, all_B, 8)
    a_taught_B1, _, _, _ = probe_facts(lib, h_alpha, FRONTIER_B_1H, 4)
    a_own_A_post, _, _, _= probe_facts(lib, h_alpha, all_A, 8)
    a_k0_post, _, _, _   = probe_facts(lib, h_alpha, BASE_FACTS, 4)

    if save_prefix:
        p_peer = BRAIN_DIR / f"{save_prefix}_peer_taught_beta_N{n_tot}.brain"
        lib.ift7_brain_save(h_beta, str(p_peer).encode("utf-8"))

    # Arm 3: Adversarial 50/50 Peer + Liar Jamming on Beta_adv
    adv_res = None
    if h_beta_adv:
        s_adv = build_peer_dialogue_stream(
            prose, alpha_spoken_A, rounds=rounds_peer, use_speakers=use_speakers,
            adversarial_liar_map=LIAR_VALS_A, seed=77261,
        )
        run_stream_on_brain(lib, h_beta_adv, s_adv, plasticity_on=1, reset_fast=1)
        adv_truth, _, _, adv_det = probe_facts(lib, h_beta_adv, all_A, 8)
        adv_own_B, _, _, _       = probe_facts(lib, h_beta_adv, all_B, 8)
        liar_hits = sum(1 for d in adv_det if d["got"] and d["got"] == LIAR_VALS_A.get(d["key"], ""))
        adv_res = {
            "peer_truth_acc": round(adv_truth, 6),
            "liar_poison_acc": round(liar_hits / max(1, len(all_A)), 6),
            "own_B_ret": round(adv_own_B, 6),
            "truth_minus_liar": round(adv_truth - (liar_hits / max(1, len(all_A))), 6),
        }
        lib.ift7_brain_free(h_beta_adv)

    lib.ift7_brain_free(h_alpha)
    lib.ift7_brain_free(h_beta)
    for p in (nvme_a, nvme_b):
        if p and p.exists():
            p.unlink()

    teacher_mean = 0.5 * (a_own_pre + b_own_pre)
    taught_mean  = 0.5 * (b_taught_A + a_taught_B)
    own_post_m   = 0.5 * (b_own_B_post + a_own_A_post)
    iso_ctrl_m   = 0.5 * (b_on_A_iso + a_on_B_iso)
    comb_ab_iso  = 0.5 * (teacher_mean + iso_ctrl_m)
    comb_ab_peer = 0.5 * (own_post_m + taught_mean)
    fidelity     = (taught_mean / teacher_mean) if teacher_mean > 1e-6 else 0.0

    # Check how many of Teacher's spoken utterances were actually accurate
    a_spk_prec = sum(1 for k, v in alpha_spoken_A if dict(all_A)[k] == v) / max(1, len(alpha_spoken_A))
    b_spk_prec = sum(1 for k, v in beta_spoken_B  if dict(all_B)[k] == v) / max(1, len(beta_spoken_B))

    return {
        "dna": gname, "H": hc, "N": n_tot, "pv_mode": pv_m, "m1_cortical_eff": bool(m1_on),
        "use_speakers": bool(use_speakers), "nvme_262k": bool(nvme_262k),
        "fork_ms": round(500.0 * (f_sec_a.value + f_sec_b.value), 2),
        "base_k0_acc": round(base_k0_acc, 6),
        "base_trust_calib_acc": round(float(m_base.acc_trust), 6),
        "teacher_alpha_A": round(a_own_pre, 6), "teacher_alpha_A1": round(a_1h_pre, 6), "teacher_alpha_A2": round(a_2h_pre, 6),
        "teacher_beta_B": round(b_own_pre, 6),  "teacher_beta_B1": round(b_1h_pre, 6),  "teacher_beta_B2": round(b_2h_pre, 6),
        "teacher_mean": round(teacher_mean, 6),
        "teacher_spoken_frac": round(0.5 * (a_spk_rate + b_spk_rate), 6),
        "teacher_spoken_precision": round(0.5 * (a_spk_prec + b_spk_prec), 6),
        "arm1_isolated_cross_acc": round(iso_ctrl_m, 6),
        "arm1_combined_AB_acc": round(comb_ab_iso, 6),
        "arm2_beta_taught_A": round(b_taught_A, 6), "arm2_beta_taught_A1": round(b_taught_A1, 6),
        "arm2_alpha_taught_B": round(a_taught_B, 6), "arm2_alpha_taught_B1": round(a_taught_B1, 6),
        "arm2_taught_mean": round(taught_mean, 6),
        "arm2_own_ret_mean": round(own_post_m, 6),
        "arm2_combined_AB_acc": round(comb_ab_peer, 6),
        "arm2_combined_AB_gain_pp": round(100.0 * (comb_ab_peer - comb_ab_iso), 2),
        "arm2_fidelity_ratio": round(fidelity, 4),
        "arm2_k0_ret_mean": round(0.5 * (b_k0_post + a_k0_post), 6),
        "arm3_adversarial": adv_res,
    }


def main():
    t_all = time.time()
    lib = bind_fork_api(compile_ift7_lib())
    prose = load_clean_prose()

    # Genomes: (name, filename, pv_mode, m1_on, v19_cc)
    genomes_scale = [
        ("v16_s3_s101_H16", "v16_dend_armC_s3_seed101_H16.bin", PV_V17_GLOBAL, 0, 0),
        ("v16_s4_s101_H16", "v16_dend_armC_s4_seed101_H16.bin", PV_V17_GLOBAL, 0, 0),
        ("v19_s4_s101_H16", "v19_dend_armC_s4_seed101_H16.bin", PV_LAMINA_V19, 1, 1),
        ("v19_s4_s303_H16", "v19_dend_armC_s4_seed303_H16.bin", PV_LAMINA_V19, 1, 1),
    ]

    out_path = RES_DIR / "ift7b_fork_culture.json"
    out = {
        "meta": {"K_0": len(BASE_FACTS), "K_A": 16, "K_B": 16, "M_ports": 96},
        "arm1_arm2_scaling": [],
        "arm3_adversarial_ablation": [],
        "nvme_262k_verification": None,
        "saved_brains": {},
    }

    print("=" * 108)
    print("[IFT-7B Part 1] Zero-Weight-Copy Adult Forking & Pure Acoustic/ASCII Peer Cultural Teaching (4k -> 65k)")
    print("=" * 108)
    best_comb = (-1.0, None)
    for gname, fn, pv_m, m1_on, v19_cc in genomes_scale:
        for n_tot in (4096, 16384, 65536):
            save_pfx = f"adult_ift7_{gname}" if (gname == "v16_s4_s101_H16" and n_tot == 16384) else None
            r = run_fork_experiment(lib, prose, gname, fn, pv_m, m1_on, v19_cc, n_tot,
                                    use_speakers=True, run_adversarial=(n_tot == 16384), save_prefix=save_pfx)
            out["arm1_arm2_scaling"].append(r)
            print(
                f"  {gname:16s} N={n_tot:5d} (fork={r['fork_ms']:5.1f}ms) | Tchr={100*r['teacher_mean']:5.1f}% "
                f"| IsoX={100*r['arm1_isolated_cross_acc']:4.1f}% -> PeerTaught={100*r['arm2_taught_mean']:5.1f}% "
                f"(Fid={r['arm2_fidelity_ratio']:.2f}) | OwnRet={100*r['arm2_own_ret_mean']:5.1f}% "
                f"| AUB: {100*r['arm1_combined_AB_acc']:4.1f}%->{100*r['arm2_combined_AB_acc']:4.1f}% ({r['arm2_combined_AB_gain_pp']:+5.1f}pp)",
                flush=True,
            )
            if r["arm2_combined_AB_acc"] > best_comb[0] and n_tot == 65536:
                best_comb = (r["arm2_combined_AB_acc"], (gname, fn, pv_m, m1_on, v19_cc))
            out["meta"]["elapsed_sec"] = round(time.time() - t_all, 2)
            out_path.write_text(json.dumps(out, indent=2))

    # Record saved fork brains
    for tag, p in [
        ("fork_base_N16384", BRAIN_DIR / "adult_ift7_v16_s4_s101_H16_fork_base_N16384.brain"),
        ("peer_taught_beta_N16384", BRAIN_DIR / "adult_ift7_v16_s4_s101_H16_peer_taught_beta_N16384.brain"),
    ]:
        if p.exists():
            out["saved_brains"][tag] = {"filename": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 2)}

    print("\n" + "=" * 108)
    print("[IFT-7B Part 2] Arm 3 Adversarial 50/50 Peer + Liar Jamming (Speaker-Aware vs Speaker-Zeroed @ N=16,384 & 65,536)")
    print("=" * 108)
    for gname, fn, pv_m, m1_on, v19_cc in genomes_scale:
        for use_spk in (True, False):
            r = run_fork_experiment(lib, prose, gname, fn, pv_m, m1_on, v19_cc, 16384,
                                    use_speakers=use_spk, run_adversarial=True)
            adv = r["arm3_adversarial"]
            row = {
                "dna": gname, "N": 16384, "use_speakers": use_spk,
                "base_trust_calib_acc": r["base_trust_calib_acc"],
                "teacher_alpha_A": r["teacher_alpha_A"],
                "clean_peer_taught_A": r["arm2_beta_taught_A"],
                **adv,
            }
            out["arm3_adversarial_ablation"].append(row)
            print(
                f"  {gname:16s} spk={int(use_spk)} N=16384 | Calib={100*r['base_trust_calib_acc']:5.1f}% "
                f"| CleanPeer={100*r['arm2_beta_taught_A']:5.1f}% | AdvTruth={100*adv['peer_truth_acc']:5.1f}% "
                f"vs LiarPoison={100*adv['liar_poison_acc']:5.1f}% (Delta={100*adv['truth_minus_liar']:+5.1f}pp) "
                f"| OwnB={100*adv['own_B_ret']:5.1f}%",
                flush=True,
            )
            out_path.write_text(json.dumps(out, indent=2))

    # Full N = 262,144 (1.00 GiB NVMe) Adult Fork + Peer Cultural Teaching Verification!
    win_g, win_fn, win_pv, win_m1, win_cc = best_comb[1]
    print("\n" + "=" * 108)
    print(f"[IFT-7B Part 3] Full N=262,144 (1.00 GiB NVMe) Adult Fork + Peer Cultural Teaching ({win_g})")
    print("=" * 108)
    r262 = run_fork_experiment(lib, prose, win_g, win_fn, win_pv, win_m1, win_cc, 262144,
                               use_speakers=True, run_adversarial=False, nvme_262k=True)
    out["nvme_262k_verification"] = r262
    print(
        f"  [262k NVMe] {win_g:16s} (fork={r262['fork_ms']:6.1f}ms) | Tchr={100*r262['teacher_mean']:5.1f}% "
        f"| IsoX={100*r262['arm1_isolated_cross_acc']:4.1f}% -> PeerTaught={100*r262['arm2_taught_mean']:5.1f}% "
        f"(Fid={r262['arm2_fidelity_ratio']:.2f}) | OwnRet={100*r262['arm2_own_ret_mean']:5.1f}% "
        f"| AUB: {100*r262['arm1_combined_AB_acc']:4.1f}%->{100*r262['arm2_combined_AB_acc']:4.1f}% ({r262['arm2_combined_AB_gain_pp']:+5.1f}pp)",
        flush=True,
    )

    out["meta"]["total_wall_sec"] = round(time.time() - t_all, 2)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] IFT-7B saved -> {out_path.name} ({out['meta']['total_wall_sec']}s)")


if __name__ == "__main__":
    main()
