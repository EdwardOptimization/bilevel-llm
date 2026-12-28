#!/usr/bin/env python3
"""
Starship IFT-10A — Unfiltered 3-Seed Paired Head-to-Head (StreamLM v16 K=1 vs StreamLM v22 K=4)
on M=96 Full Printable-ASCII Working Memory, Reverse-Order Multi-Hop & Compositional 2-Factor.

STRICT CONSTRAINTS:
  - CPU + NVMe ONLY (CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=8, nice -n 10)
  - 0% DNA evolution, 0 DNA edits, 0 weight copying, 0 fake cue tokens, 0 artificial breath gaps
  - Strict single-pool non-negative PV+ (g_inh >= 0), 100% pure acoustic re-afference
  - All 3 unfiltered seeds (101, 202, 303) reported with ddof=1 mean +- SE + per-seed breakdown!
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

IFT10_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = IFT10_DIR.parent
RES_DIR   = IFT10_DIR / "results"
DNA_DIR   = IFT10_DIR / "frozen_dna"
RES_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(IFT10_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(IFT10_DIR / "tests"))

from data.language_streams import WikiCorpus
from test_gate0_ift10 import compile_ift10_lib, infer_h_udim


def load_dna_info(path: Path):
    arr = np.ascontiguousarray(np.fromfile(path, dtype=np.float32), dtype=np.float32)
    h, ud = infer_h_udim(arr)
    return arr, h, ud

NUM_THREADS = int(os.environ.get("OMP_NUM_THREADS", "8"))
SEEDS = [101, 202, 303]
N_RUNGS = [4096, 16384, 65536]

CAT_1HOP      = 0
CAT_UNKNOWN   = 1
CAT_2HOP_LATE = 8
CAT_3HOP_LATE = 9
CAT_COMP2F    = 11
SEQ_CAP       = 4


class LateAsciiMetrics10(ctypes.Structure):
    _fields_ = [
        ("acc_1hop", ctypes.c_float), ("acc_2hop_late", ctypes.c_float),
        ("acc_3hop_late", ctypes.c_float), ("postmut_2hl", ctypes.c_float),
        ("postmut_3hl", ctypes.c_float), ("unknown_silence", ctypes.c_float),
        ("prose_silence", ctypes.c_float), ("mean_active_hid", ctypes.c_float),
        ("g_inh_final", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int),
        ("q2l_tot", ctypes.c_int), ("q2l_ok", ctypes.c_int),
        ("q3l_tot", ctypes.c_int), ("q3l_ok", ctypes.c_int),
        ("pm2l_tot", ctypes.c_int), ("pm2l_ok", ctypes.c_int),
        ("pm3l_tot", ctypes.c_int), ("pm3l_ok", ctypes.c_int),
    ]


class DistractorWMMetrics10(ctypes.Structure):
    _fields_ = [
        ("acc_d0", ctypes.c_float), ("acc_d4", ctypes.c_float), ("acc_d8", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("bytes_per_sec", ctypes.c_float),
        ("d0_tot", ctypes.c_int), ("d0_ok", ctypes.c_int),
        ("d4_tot", ctypes.c_int), ("d4_ok", ctypes.c_int),
        ("d8_tot", ctypes.c_int), ("d8_ok", ctypes.c_int),
        ("unk_tot", ctypes.c_int), ("unk_sil", ctypes.c_int),
    ]


class Comp2FacMetrics10(ctypes.Structure):
    _fields_ = [
        ("train_exact", ctypes.c_float), ("train_c1", ctypes.c_float), ("train_c2", ctypes.c_float),
        ("held_exact", ctypes.c_float), ("held_c1", ctypes.c_float), ("held_c2", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("tr_tot", ctypes.c_int), ("tr_ok", ctypes.c_int),
        ("h_tot", ctypes.c_int), ("h_ok", ctypes.c_int),
        ("h_c1_ok", ctypes.c_int), ("h_c2_ok", ctypes.c_int),
    ]


def bind_10a(lib: ctypes.CDLL) -> ctypes.CDLL:
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p  = ctypes.POINTER(ctypes.c_uint8)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.ift10_run_late_ascii96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, u8_p, ctypes.c_int,
        ctypes.POINTER(LateAsciiMetrics10),
    ]
    lib.ift10_run_late_ascii96.restype = ctypes.c_int

    lib.ift10_run_distractor_wm_ascii96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, ctypes.c_int,
        ctypes.POINTER(DistractorWMMetrics10),
    ]
    lib.ift10_run_distractor_wm_ascii96.restype = ctypes.c_int

    lib.ift10_run_comp2fac_ascii96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, u8_p, ctypes.c_int,
        ctypes.POINTER(Comp2FacMetrics10),
    ]
    lib.ift10_run_comp2fac_ascii96.restype = ctypes.c_int
    return lib


def char_to_port96(ch: str) -> int:
    b = ord(ch)
    if 32 <= b <= 126:
        return b - 32
    if b == 10:
        return 95
    raise ValueError(f"Non-ASCII96 char: {ch!r}")


def load_clean_prose() -> np.ndarray:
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
    for ch in b"?>":
        arr[arr == ch] = ord(" ")
    return arr


def stats_mean_se(vals):
    xs = [float(v) for v in vals]
    n = len(xs)
    mean = sum(xs) / n
    if n < 2:
        return {"mean": round(mean, 6), "se": 0.0, "n": n, "values": [round(v, 6) for v in xs]}
    var = sum((v - mean) ** 2 for v in xs) / (n - 1)
    se = math.sqrt(var / n)
    return {"mean": round(mean, 6), "se": round(se, 6), "n": n, "values": [round(v, 6) for v in xs]}


def build_late_grounded_ascii96_stream(prose: np.ndarray, T: int = 48000, seed: int = 20261001):
    """
    Strictly sealed Reverse-Order Late-Grounded 2-Hop & 3-Hop ASCII-96 stream with
    Mid-Stream Base Mutation (ZERO pointer re-emission in Phase 2!).
    """
    rng = np.random.default_rng(seed)
    n_prose = len(prose)
    p_pos = int(rng.integers(0, max(1, n_prose - 1)))
    chains = [
        ("Tax1", "7", "9", "PriceA", "TotalA"),
        ("Tax2", "3", "8", "PriceB", "TotalB"),
        ("Fee1", "4", "6", "CostA",  "SumA"),
        ("Fee2", "2", "5", "CostB",  "SumB"),
        ("Rate", "A", "Z", "BillA",  "DueA"),
        ("Code", "G", "K", "KeyA",   "LockA"),
    ]
    unk_keys = ["Tax9", "PriceZ", "TotalX"]

    max_wins = T // 10
    u8   = np.zeros(T, dtype=np.uint8)
    demo = np.full(T, -1, dtype=np.int16)
    wid  = np.full(T, -1, dtype=np.int32)
    wtgt = np.full((max_wins, SEQ_CAP), -1, dtype=np.int16)
    wlen = np.zeros(max_wins, dtype=np.uint8)
    wcat = np.zeros(max_wins, dtype=np.uint8)
    wpm  = np.zeros(max_wins, dtype=np.uint8)
    t, wc = 0, 0

    def emit_prose(n: int):
        nonlocal t, p_pos
        nw = min(n, T - t)
        if nw <= 0:
            return
        if p_pos + nw <= n_prose:
            u8[t:t+nw] = prose[p_pos:p_pos+nw]; p_pos += nw
        else:
            k1 = n_prose - p_pos
            u8[t:t+k1] = prose[p_pos:]
            rem = nw - k1
            u8[t+k1:t+nw] = prose[:rem]; p_pos = rem
        t += nw

    def emit_fact(key: str, val: str):
        nonlocal t
        gap = int(rng.integers(1, 4))
        kb = key.encode("ascii")
        if t + len(kb) + gap + len(val) > T:
            emit_prose(T - t); return
        for b in kb: u8[t] = b; t += 1
        t += gap
        for ch in val: u8[t] = ord(ch); demo[t] = char_to_port96(ch); t += 1

    def emit_ptr(pk: str, dk: str):
        nonlocal t
        pb, db = pk.encode("ascii"), dk.encode("ascii")
        if t + 2 + len(pb) + 1 + len(db) + 1 > T:
            emit_prose(T - t); return
        u8[t] = ord(">"); t += 2
        for b in pb: u8[t] = b; t += 1
        t += 1
        for b in db: u8[t] = b; t += 1
        t += 1

    def emit_q(key: str, val: str, cat: int, resp: int, postmut: int = 0):
        nonlocal t, wc
        kb = key.encode("ascii")
        if wc >= max_wins or t + 1 + len(kb) + 1 + resp > T:
            emit_prose(T - t); return
        u8[t] = ord("?"); t += 1
        for b in kb: u8[t] = b; t += 1
        t += 1
        wid[t:t+resp] = wc
        wlen[wc] = len(val)
        for s, ch in enumerate(val): wtgt[wc, s] = char_to_port96(ch)
        wcat[wc] = cat
        wpm[wc] = postmut
        wc += 1; t += resp

    # Phase 1A: Emit all pointers BEFORE any base key has a value
    for _ in range(3):
        for bk, _, _, p2, p3 in chains:
            emit_ptr(p2, bk); emit_prose(int(rng.integers(6, 11)))
            emit_ptr(p3, p2); emit_prose(int(rng.integers(6, 11)))
    emit_prose(18)

    # Phase 1B: Ground base keys AFTER pointers
    for bk, v1, _, _, _ in chains:
        emit_fact(bk, v1); emit_prose(int(rng.integers(6, 11)))

    half_T = T // 2
    while t < half_T - 26 and wc < max_wins:
        emit_prose(int(rng.integers(8, 16)))
        r = float(rng.random())
        ci = int(rng.integers(0, len(chains)))
        bk, v1, _, p2, p3 = chains[ci]
        if r < 0.24:
            emit_fact(bk, v1)
        elif r < 0.34:
            emit_ptr(p2, bk)
        elif r < 0.42:
            emit_ptr(p3, p2)
        elif r < 0.47:
            emit_q(unk_keys[int(rng.integers(0, len(unk_keys)))], "", CAT_UNKNOWN, 4, 0)
        elif r < 0.65:
            emit_q(bk, v1, CAT_1HOP, 4, 0)
        elif r < 0.83:
            emit_q(p2, v1, CAT_2HOP_LATE, 10, 0)
        else:
            emit_q(p3, v1, CAT_3HOP_LATE, 10, 0)

    # Phase 2: Mid-stream base mutation — ZERO pointer re-emission!
    emit_prose(20)
    for _ in range(3):
        for bk, _, v2, _, _ in chains:
            emit_fact(bk, v2); emit_prose(int(rng.integers(6, 11)))

    while t < T - 26 and wc < max_wins:
        emit_prose(int(rng.integers(8, 16)))
        r = float(rng.random())
        ci = int(rng.integers(0, len(chains)))
        bk, _, v2, p2, p3 = chains[ci]
        if r < 0.34:
            emit_fact(bk, v2)
        elif r < 0.39:
            emit_q(unk_keys[int(rng.integers(0, len(unk_keys)))], "", CAT_UNKNOWN, 4, 1)
        elif r < 0.57:
            emit_q(bk, v2, CAT_1HOP, 4, 1)
        elif r < 0.79:
            emit_q(p2, v2, CAT_2HOP_LATE, 10, 1)
        else:
            emit_q(p3, v2, CAT_3HOP_LATE, 10, 1)

    emit_prose(T - t)
    return u8, demo, wid, np.ascontiguousarray(wtgt), wlen, wcat, wpm, wc


def build_distractor_wm_ascii96_stream(prose: np.ndarray, T: int = 48000, seed: int = 20261002):
    """
    Distractor-Bridged Multi-Tick Working Memory (ZERO fake cue tokens, ZERO artificial breath gaps!).
    12 distinct printable-ASCII facts (`Au -> G`, `Fe -> I`, ...; 1.04% blind chance).
    Queries emit `?Key` followed by d in {0, 4, 8} genuine WikiCorpus prose bytes (starting at a space
    boundary, zero '?' or '>' inside) before the natural silent response window (6 ticks).
    """
    rng = np.random.default_rng(seed)
    n_prose = len(prose)
    p_pos = int(rng.integers(0, max(1, n_prose - 1)))

    # Collect clean prose space-boundary slices of length 4 and 8 directly from WikiCorpus
    space_idx = np.where(prose[:-12] == ord(" "))[0]
    def sample_distractor(d: int) -> np.ndarray:
        if d <= 0:
            return np.empty(0, dtype=np.uint8)
        idx = int(space_idx[int(rng.integers(0, len(space_idx)))])
        sl = prose[idx:idx + d].copy()
        # Ensure printable ASCII non-zero (already sanitized of '?' and '>')
        sl[(sl < 32) | (sl > 126)] = ord(" ")
        return sl

    facts = [
        ("Au", "G"), ("Fe", "I"), ("Cu", "C"), ("Pb", "L"),
        ("Zn", "Z"), ("Ag", "S"), ("Na", "N"), ("Mg", "M"),
        ("Sn", "T"), ("Hg", "H"), ("Co", "K"), ("Ni", "P"),
    ]
    unk_keys = ["Qx", "Vz", "Jx"]

    max_wins = T // 10
    u8   = np.zeros(T, dtype=np.uint8)
    demo = np.full(T, -1, dtype=np.int16)
    wid  = np.full(T, -1, dtype=np.int32)
    wtgt = np.full(max_wins, -1, dtype=np.int16)
    wcat = np.zeros(max_wins, dtype=np.uint8)  # 0->d=0, 1->unk, 2->d=4, 3->d=8
    t, wc = 0, 0

    def emit_prose(n: int):
        nonlocal t, p_pos
        nw = min(n, T - t)
        if nw <= 0:
            return
        if p_pos + nw <= n_prose:
            u8[t:t+nw] = prose[p_pos:p_pos+nw]; p_pos += nw
        else:
            k1 = n_prose - p_pos
            u8[t:t+k1] = prose[p_pos:]
            rem = nw - k1
            u8[t+k1:t+nw] = prose[:rem]; p_pos = rem
        t += nw

    def emit_fact(key: str, val: str):
        nonlocal t
        gap = int(rng.integers(1, 4))
        kb = key.encode("ascii")
        if t + len(kb) + gap + 1 > T:
            emit_prose(T - t); return
        for b in kb: u8[t] = b; t += 1
        t += gap
        u8[t] = ord(val); demo[t] = char_to_port96(val); t += 1

    def emit_q_dist(key: str, val: str, d: int, cat: int, resp: int = 6):
        nonlocal t, wc
        kb = key.encode("ascii")
        dist = sample_distractor(d)
        if wc >= max_wins or t + 1 + len(kb) + d + 1 + resp > T:
            emit_prose(T - t); return
        u8[t] = ord("?"); t += 1
        for b in kb: u8[t] = b; t += 1
        if d > 0:
            u8[t:t+d] = dist; t += d
        t += 1  # single natural silence tick before response window
        wid[t:t+resp] = wc
        wtgt[wc] = char_to_port96(val) if val else -1
        wcat[wc] = cat
        wc += 1; t += resp

    # Bootstrap all 12 facts 2x
    for _ in range(2):
        for k, v in facts:
            emit_fact(k, v); emit_prose(int(rng.integers(6, 12)))

    while t < T - 32 and wc < max_wins:
        emit_prose(int(rng.integers(8, 15)))
        r = float(rng.random())
        k, v = facts[int(rng.integers(0, len(facts)))]
        if r < 0.34:
            emit_fact(k, v)
        elif r < 0.40:
            emit_q_dist(unk_keys[int(rng.integers(0, len(unk_keys)))], "", 0, 1, 4)
        elif r < 0.60:
            emit_q_dist(k, v, 0, 0, 6)
        elif r < 0.80:
            emit_q_dist(k, v, 4, 2, 6)
        else:
            emit_q_dist(k, v, 8, 3, 6)

    emit_prose(T - t)
    return u8, demo, wid, wtgt, wcat, wc


def build_comp_2fac_ascii96_stream(prose: np.ndarray, T: int = 50000, seed: int = 20261003):
    """
    6-Tick Compositional 2-Factor Working Memory (`? Noun Verb -> c(Noun) c(Verb)`, 1/9,216 chance).
    ZERO fake tokens, ZERO artificial breath gaps.
    4 diagonal pairs (Cat Run -> Cr, Dog Fly -> Df, Fox Dig -> Fd, Owl Hop -> Oh) have ZERO joint demos.
    """
    rng = np.random.default_rng(seed)
    n_prose = len(prose)
    p_pos = int(rng.integers(0, max(1, n_prose - 1)))

    nouns = [("Cat", "C"), ("Dog", "D"), ("Fox", "F"), ("Owl", "O")]
    verbs = [("Run", "r"), ("Fly", "f"), ("Dig", "d"), ("Hop", "h")]
    train_pairs = [(ni, vi) for ni in range(4) for vi in range(4) if ni != vi]
    held_pairs  = [(i, i) for i in range(4)]
    held_set = set(held_pairs)
    unk_keys = ["Rat", "Bat"]

    max_wins = T // 10
    u8    = np.zeros(T, dtype=np.uint8)
    demo  = np.full(T, -1, dtype=np.int16)
    wid   = np.full(T, -1, dtype=np.int32)
    wtgt  = np.full((max_wins, 3), -1, dtype=np.int16)
    wlen  = np.zeros(max_wins, dtype=np.uint8)
    wcat  = np.zeros(max_wins, dtype=np.uint8)
    wheld = np.zeros(max_wins, dtype=np.uint8)
    t, wc = 0, 0

    def emit_prose(n: int):
        nonlocal t, p_pos
        nw = min(n, T - t)
        if nw <= 0:
            return
        if p_pos + nw <= n_prose:
            u8[t:t+nw] = prose[p_pos:p_pos+nw]; p_pos += nw
        else:
            k1 = n_prose - p_pos
            u8[t:t+k1] = prose[p_pos:]
            rem = nw - k1
            u8[t+k1:t+nw] = prose[:rem]; p_pos = rem
        t += nw

    def emit_atomic(key: str, ch: str):
        nonlocal t
        gap = int(rng.integers(1, 3))
        kb = key.encode("ascii")
        if t + len(kb) + gap + 1 > T:
            emit_prose(T - t); return
        for b in kb: u8[t] = b; t += 1
        t += gap
        u8[t] = ord(ch); demo[t] = char_to_port96(ch); t += 1

    def emit_pair_demo(ni: int, vi: int):
        nonlocal t
        assert (ni, vi) not in held_set, "ZERO-SHOT LEAK VIOLATION!"
        nk, nc = nouns[ni]; vk, vc = verbs[vi]
        nb, vb = nk.encode("ascii"), vk.encode("ascii")
        gap = int(rng.integers(1, 3))
        if t + len(nb) + 1 + len(vb) + gap + 2 > T:
            emit_prose(T - t); return
        for b in nb: u8[t] = b; t += 1
        u8[t] = ord(" "); t += 1
        for b in vb: u8[t] = b; t += 1
        t += gap
        u8[t] = ord(nc); demo[t] = char_to_port96(nc); t += 1
        u8[t] = ord(vc); demo[t] = char_to_port96(vc); t += 1

    def emit_q_single(key: str, ch: str, cat: int, resp: int):
        nonlocal t, wc
        kb = key.encode("ascii")
        if wc >= max_wins or t + 1 + len(kb) + 1 + resp > T:
            emit_prose(T - t); return
        u8[t] = ord("?"); t += 1
        for b in kb: u8[t] = b; t += 1
        t += 1
        wid[t:t+resp] = wc
        wlen[wc] = len(ch)
        for s, c in enumerate(ch): wtgt[wc, s] = char_to_port96(c)
        wcat[wc] = cat
        wheld[wc] = 0
        wc += 1; t += resp

    def emit_q_pair(ni: int, vi: int, is_held: int, resp: int = 8):
        nonlocal t, wc
        nk, nc = nouns[ni]; vk, vc = verbs[vi]
        nb, vb = nk.encode("ascii"), vk.encode("ascii")
        if wc >= max_wins or t + 1 + len(nb) + 1 + len(vb) + 1 + resp > T:
            emit_prose(T - t); return
        u8[t] = ord("?"); t += 1
        for b in nb: u8[t] = b; t += 1
        u8[t] = ord(" "); t += 1
        for b in vb: u8[t] = b; t += 1
        t += 1
        wid[t:t+resp] = wc
        wlen[wc] = 2
        wtgt[wc, 0] = char_to_port96(nc)
        wtgt[wc, 1] = char_to_port96(vc)
        wcat[wc] = CAT_COMP2F
        wheld[wc] = is_held
        wc += 1; t += resp

    for nk, nc in nouns:
        emit_atomic(nk, nc); emit_prose(int(rng.integers(5, 10)))
    for vk, vc in verbs:
        emit_atomic(vk, vc); emit_prose(int(rng.integers(5, 10)))
    for ni, vi in train_pairs:
        emit_pair_demo(ni, vi); emit_prose(int(rng.integers(5, 10)))

    while t < T - 26 and wc < max_wins:
        emit_prose(int(rng.integers(8, 15)))
        r = float(rng.random())
        if r < 0.16:
            if rng.random() < 0.5:
                emit_atomic(*nouns[int(rng.integers(0, 4))])
            else:
                emit_atomic(*verbs[int(rng.integers(0, 4))])
        elif r < 0.42:
            ni, vi = train_pairs[int(rng.integers(0, len(train_pairs)))]
            emit_pair_demo(ni, vi)
        elif r < 0.47:
            emit_q_single(unk_keys[int(rng.integers(0, len(unk_keys)))], "", CAT_UNKNOWN, 4)
        elif r < 0.62:
            if rng.random() < 0.5:
                nk, nc = nouns[int(rng.integers(0, 4))]
                emit_q_single(nk, nc, CAT_1HOP, 4)
            else:
                vk, vc = verbs[int(rng.integers(0, 4))]
                emit_q_single(vk, vc, CAT_1HOP, 4)
        elif r < 0.80:
            ni, vi = train_pairs[int(rng.integers(0, len(train_pairs)))]
            emit_q_pair(ni, vi, 0, 8)
        else:
            ni, vi = held_pairs[int(rng.integers(0, len(held_pairs)))]
            emit_q_pair(ni, vi, 1, 8)

    emit_prose(T - t)
    return u8, demo, wid, np.ascontiguousarray(wtgt), wlen, wcat, wheld, wc


def run_ift10a():
    t_all = time.time()
    lib = bind_10a(compile_ift10_lib())
    prose = load_clean_prose()

    # Paired Common Random Number streams (shared across v16 & v22 and all seeds/sizes!)
    st_late = build_late_grounded_ascii96_stream(prose, T=48000, seed=20261001)
    st_dist = build_distractor_wm_ascii96_stream(prose, T=48000, seed=20261002)
    st_comp = build_comp_2fac_ascii96_stream(prose, T=50000, seed=20261003)

    out_path = RES_DIR / "ift10a_vecsoma_wm.json"
    results = {
        "meta": {
            "seeds": SEEDS,
            "n_rungs": N_RUNGS,
            "num_threads": NUM_THREADS,
            "m_ports": 96,
            "protocol": "paired CRN, 0 fake cue tokens, 0 artificial breath gaps, strict g_inh>=0, pure acoustic re-afference",
            "T_late": 48000, "T_distractor": 48000, "T_comp2fac": 50000,
        },
        "part1_late_multihop_s3": {"per_seed": {}, "summary": {}},
        "part2_distractor_wm_s3": {"per_seed": {}, "summary": {}},
        "part3_comp2fac_s3":      {"per_seed": {}, "summary": {}},
        "part3_comp2fac_s1":      {"per_seed": {}, "summary": {}},
    }

    def save_now():
        out_path.write_text(json.dumps(results, indent=2) + "\n")

    # Helper to load DNA
    def get_dna(fam: str, stage_tag: str, sd: int):
        p = DNA_DIR / f"{fam}_dend_armC_{stage_tag}_seed{sd}_H16.bin"
        return load_dna_info(p)

    # ------------------------------------------------------------------
    # PART 1: Sealed Post-Mutation Reverse-Order Multi-Hop (s3, 3 seeds)
    # ------------------------------------------------------------------
    print("\n=== [IFT-10A Part 1] Sealed Post-Mutation Reverse-Order Multi-Hop (M=96, s3, 3 seeds) ===", flush=True)
    u8, demo, wid, wtgt, wlen, wcat, wpm, wc = st_late
    for fam in ("v16", "v22"):
        results["part1_late_multihop_s3"]["per_seed"][fam] = {}
        results["part1_late_multihop_s3"]["summary"][fam] = {}
        for N in N_RUNGS:
            nk = f"N{N}"
            results["part1_late_multihop_s3"]["per_seed"][fam][nk] = {}
            rows = []
            for sd in SEEDS:
                arr, h, ud = get_dna(fam, "s3", sd)
                m = LateAsciiMetrics10()
                rc = lib.ift10_run_late_ascii96(
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, N,
                    ctypes.c_uint64(770000 + sd), NUM_THREADS,
                    len(u8),
                    u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    wpm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    wc, ctypes.byref(m),
                )
                assert rc == 0
                rec = {
                    "acc_1hop": round(float(m.acc_1hop), 6),
                    "acc_2hop_late": round(float(m.acc_2hop_late), 6),
                    "acc_3hop_late": round(float(m.acc_3hop_late), 6),
                    "postmut_2hl": round(float(m.postmut_2hl), 6),
                    "postmut_3hl": round(float(m.postmut_3hl), 6),
                    "unknown_silence": round(float(m.unknown_silence), 6),
                    "prose_silence": round(float(m.prose_silence), 6),
                    "mean_active_hid": round(float(m.mean_active_hid), 3),
                    "g_inh_final": round(float(m.g_inh_final), 4),
                    "bytes_per_sec": round(float(m.bytes_per_sec), 1),
                    "q1_ok": int(m.q1_ok), "q1_tot": int(m.q1_tot),
                    "pm2l_ok": int(m.pm2l_ok), "pm2l_tot": int(m.pm2l_tot),
                    "pm3l_ok": int(m.pm3l_ok), "pm3l_tot": int(m.pm3l_tot),
                }
                results["part1_late_multihop_s3"]["per_seed"][fam][nk][str(sd)] = rec
                rows.append(rec)
                print(
                    f"  [Late {fam} K={ud} N={N:5d} s={sd}] 1H={100*rec['acc_1hop']:5.1f}% "
                    f"2hL={100*rec['acc_2hop_late']:5.1f}% 3hL={100*rec['acc_3hop_late']:5.1f}% "
                    f"| pm2hL={100*rec['postmut_2hl']:5.1f}% pm3hL={100*rec['postmut_3hl']:5.1f}% "
                    f"| actH={rec['mean_active_hid']:5.1f} {rec['bytes_per_sec']:7.0f} B/s",
                    flush=True,
                )
            results["part1_late_multihop_s3"]["summary"][fam][nk] = {
                k: stats_mean_se([r[k] for r in rows])
                for k in ("acc_1hop", "acc_2hop_late", "acc_3hop_late", "postmut_2hl", "postmut_3hl",
                          "unknown_silence", "prose_silence", "mean_active_hid", "bytes_per_sec")
            }
            save_now()

    # ------------------------------------------------------------------
    # PART 2: Distractor-Bridged Multi-Tick Working Memory (s3, 3 seeds)
    # ------------------------------------------------------------------
    print("\n=== [IFT-10A Part 2] Distractor-Bridged Working Memory d={0,4,8} (M=96, 0 fake cues, s3, 3 seeds) ===", flush=True)
    u8, demo, wid, wtgt, wcat, wc = st_dist
    for fam in ("v16", "v22"):
        results["part2_distractor_wm_s3"]["per_seed"][fam] = {}
        results["part2_distractor_wm_s3"]["summary"][fam] = {}
        for N in N_RUNGS:
            nk = f"N{N}"
            results["part2_distractor_wm_s3"]["per_seed"][fam][nk] = {}
            rows = []
            for sd in SEEDS:
                arr, h, ud = get_dna(fam, "s3", sd)
                m = DistractorWMMetrics10()
                rc = lib.ift10_run_distractor_wm_ascii96(
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, N,
                    ctypes.c_uint64(880000 + sd), NUM_THREADS,
                    len(u8),
                    u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    wc, ctypes.byref(m),
                )
                assert rc == 0
                rec = {
                    "acc_d0": round(float(m.acc_d0), 6),
                    "acc_d4": round(float(m.acc_d4), 6),
                    "acc_d8": round(float(m.acc_d8), 6),
                    "unknown_silence": round(float(m.unknown_silence), 6),
                    "prose_silence": round(float(m.prose_silence), 6),
                    "mean_active_hid": round(float(m.mean_active_hid), 3),
                    "g_inh_final": round(float(m.g_inh_final), 4),
                    "bytes_per_sec": round(float(m.bytes_per_sec), 1),
                    "d0_ok": int(m.d0_ok), "d0_tot": int(m.d0_tot),
                    "d4_ok": int(m.d4_ok), "d4_tot": int(m.d4_tot),
                    "d8_ok": int(m.d8_ok), "d8_tot": int(m.d8_tot),
                }
                results["part2_distractor_wm_s3"]["per_seed"][fam][nk][str(sd)] = rec
                rows.append(rec)
                print(
                    f"  [Dist {fam} K={ud} N={N:5d} s={sd}] d0={100*rec['acc_d0']:5.1f}% "
                    f"d4={100*rec['acc_d4']:5.1f}% d8={100*rec['acc_d8']:5.1f}% "
                    f"| unkS={100*rec['unknown_silence']:5.1f}% prS={100*rec['prose_silence']:5.1f}% "
                    f"| actH={rec['mean_active_hid']:5.1f} {rec['bytes_per_sec']:7.0f} B/s",
                    flush=True,
                )
            results["part2_distractor_wm_s3"]["summary"][fam][nk] = {
                k: stats_mean_se([r[k] for r in rows])
                for k in ("acc_d0", "acc_d4", "acc_d8", "unknown_silence", "prose_silence", "mean_active_hid", "bytes_per_sec")
            }
            save_now()

    # ------------------------------------------------------------------
    # PART 3: 6-Tick Compositional 2-Factor Working Memory (s3 & s1, 3 seeds)
    # ------------------------------------------------------------------
    u8, demo, wid, wtgt, wlen, wcat, wheld, wc = st_comp
    for stage_tag, bucket in (("s3", "part3_comp2fac_s3"), ("s1", "part3_comp2fac_s1")):
        print(f"\n=== [IFT-10A Part 3 ({stage_tag})] 6-Tick Compositional 2-Factor (M=96, 1/9,216 ch., 3 seeds) ===", flush=True)
        for fam in ("v16", "v22"):
            results[bucket]["per_seed"][fam] = {}
            results[bucket]["summary"][fam] = {}
            for N in N_RUNGS:
                nk = f"N{N}"
                results[bucket]["per_seed"][fam][nk] = {}
                rows = []
                for sd in SEEDS:
                    arr, h, ud = get_dna(fam, stage_tag, sd)
                    m = Comp2FacMetrics10()
                    rc = lib.ift10_run_comp2fac_ascii96(
                        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, N,
                        ctypes.c_uint64(990000 + sd), NUM_THREADS,
                        len(u8),
                        u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                        wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                        wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        wheld.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        wc, ctypes.byref(m),
                    )
                    assert rc == 0
                    rec = {
                        "train_exact": round(float(m.train_exact), 6),
                        "train_c1": round(float(m.train_c1), 6),
                        "train_c2": round(float(m.train_c2), 6),
                        "held_exact": round(float(m.held_exact), 6),
                        "held_c1": round(float(m.held_c1), 6),
                        "held_c2": round(float(m.held_c2), 6),
                        "held_exact_x_chance": round(float(m.held_exact) * 9216.0, 2),
                        "unknown_silence": round(float(m.unknown_silence), 6),
                        "prose_silence": round(float(m.prose_silence), 6),
                        "mean_active_hid": round(float(m.mean_active_hid), 3),
                        "bytes_per_sec": round(float(m.bytes_per_sec), 1),
                        "tr_ok": int(m.tr_ok), "tr_tot": int(m.tr_tot),
                        "h_ok": int(m.h_ok), "h_tot": int(m.h_tot),
                        "h_c1_ok": int(m.h_c1_ok), "h_c2_ok": int(m.h_c2_ok),
                    }
                    results[bucket]["per_seed"][fam][nk][str(sd)] = rec
                    rows.append(rec)
                    print(
                        f"  [Comp-{stage_tag} {fam} K={ud} N={N:5d} s={sd}] trEx={100*rec['train_exact']:5.1f}% "
                        f"| held_c1={100*rec['held_c1']:5.1f}% held_c2={100*rec['held_c2']:5.1f}% "
                        f"held_ex={100*rec['held_exact']:5.2f}% ({rec['held_exact_x_chance']:6.1f}x) "
                        f"| {rec['bytes_per_sec']:7.0f} B/s",
                        flush=True,
                    )
                results[bucket]["summary"][fam][nk] = {
                    k: stats_mean_se([r[k] for r in rows])
                    for k in ("train_exact", "train_c1", "train_c2", "held_exact", "held_c1", "held_c2",
                              "held_exact_x_chance", "unknown_silence", "prose_silence", "mean_active_hid")
                }
                save_now()

    results["meta"]["wall_sec"] = round(time.time() - t_all, 2)
    save_now()
    print(f"\n[IFT-10A COMPLETE] Saved {out_path} in {results['meta']['wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    run_ift10a()
