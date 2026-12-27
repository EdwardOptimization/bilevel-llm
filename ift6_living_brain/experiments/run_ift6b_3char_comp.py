#!/usr/bin/env python3
"""
Starship IFT-6B: Breaking the 3-Character Printable-ASCII Word Barrier (`L=3`,
                 1-in-884,736 Chance!) & Zero-Shot Compositional 2-Factor ASCII
================================================================================
STRICTLY CPU + NVMe ONLY (CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=12).
STRICTLY ZERO DNA EVOLUTION & ZERO DNA EDITS (unmodified frozen v16 & v17 `.bin`!).

  Part (a): L=1, L=2, L=3 Printable-ASCII Words & Math across M=96 ports:
            - Blind chance: L=1 = 1/96 (1.0417%), L=2 = 1/9,216 (0.01085%),
                            L=3 = 1/884,736 (0.00011303%!).
            - Tests BOTH runtime physics: v16 acoustic re-afference (eff=0) vs
              v17 motor-efference-copy + unit proprioception (eff=1), across
              N = 4,096 -> 16,384 -> 65,536 on frozen v16 (H=16) & v17 (H=16, H=32)!
  Part (b): Zero-Shot Compositional 2-Factor ASCII (`? Noun Verb -> c(N) c(V)`,
            STRICTLY 0 joint exposures on 4 held-out diagonal pairs, 1/9,216 chance!)
            across N = 4,096 -> 16,384 -> 65,536!
  Part (c): Save persistent adult ASCII-96 3-char word brain to persistent_brains/
            for `talk_to_brain_v6.py --demo` fresh disk reload + live /teach!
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
IFT6_DIR  = REPO_ROOT / "ift6_living_brain"
DNA_DIR   = IFT6_DIR / "dna"
RES_DIR   = IFT6_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

BRAIN_DIR = Path(os.environ.get("IFT6_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(IFT6_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(IFT6_DIR / "tests"))

from data.language_streams import WikiCorpus
from test_gate0_ift6 import compile_ift6_lib, infer_h


def load_dna_v17(path: Path):
    arr = np.fromfile(path, dtype=np.float32)
    h = infer_h(arr)
    return np.ascontiguousarray(arr, dtype=np.float32), h, h

CAT_1HOP      = 0
CAT_UNKNOWN   = 1
CAT_2HOP      = 3
CAT_3HOP      = 8
CAT_2HOP_LATE = 9
CAT_3HOP_LATE = 10
CAT_COMP_2FAC = 11
MAX_SEQ_LEN   = 3

PV_V16_GLOBAL  = 0
PV_V17_GLOBAL  = 1
PV_LAMINA_DALE = 2


class Ascii96Metrics6(ctypes.Structure):
    _fields_ = [
        ("acc_1hop", ctypes.c_float), ("acc_2hop_fwd", ctypes.c_float), ("acc_3hop_fwd", ctypes.c_float),
        ("acc_2hop_late", ctypes.c_float), ("acc_3hop_late", ctypes.c_float),
        ("postmut_2hl", ctypes.c_float), ("postmut_3hl", ctypes.c_float),
        ("acc_l1", ctypes.c_float), ("acc_l2", ctypes.c_float), ("acc_l2_char1", ctypes.c_float),
        ("acc_l3", ctypes.c_float), ("acc_l3_char1", ctypes.c_float), ("acc_l3_prefix2", ctypes.c_float),
        ("late_acc_l1", ctypes.c_float), ("late_acc_l2", ctypes.c_float),
        ("late_acc_l3", ctypes.c_float), ("late_acc_l3_prefix2", ctypes.c_float),
        ("acc_comp_2fac", ctypes.c_float), ("acc_comp_c1", ctypes.c_float), ("acc_comp_c2", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("deep_interior_frac", ctypes.c_float), ("mean_active_hid", ctypes.c_float), ("mean_deep_hid", ctypes.c_float),
        ("g_inh_final", ctypes.c_float), ("g_inh_deep_final", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("s2_consol_pct", ctypes.c_float),
        ("bytes_per_sec", ctypes.c_float), ("wall_sec", ctypes.c_float),
        ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int),
        ("q2f_tot", ctypes.c_int), ("q2f_ok", ctypes.c_int),
        ("q3f_tot", ctypes.c_int), ("q3f_ok", ctypes.c_int),
        ("q2l_tot", ctypes.c_int), ("q2l_ok", ctypes.c_int),
        ("q3l_tot", ctypes.c_int), ("q3l_ok", ctypes.c_int),
        ("pm2l_tot", ctypes.c_int), ("pm2l_ok", ctypes.c_int),
        ("pm3l_tot", ctypes.c_int), ("pm3l_ok", ctypes.c_int),
        ("l1_tot", ctypes.c_int), ("l1_ok", ctypes.c_int),
        ("l2_tot", ctypes.c_int), ("l2_ok", ctypes.c_int), ("l2_c1_ok", ctypes.c_int),
        ("l3_tot", ctypes.c_int), ("l3_ok", ctypes.c_int), ("l3_c1_ok", ctypes.c_int), ("l3_p2_ok", ctypes.c_int),
        ("comp_tot", ctypes.c_int), ("comp_ok", ctypes.c_int), ("comp_c1_ok", ctypes.c_int), ("comp_c2_ok", ctypes.c_int),
        ("unk_tot", ctypes.c_int), ("unk_sil", ctypes.c_int),
        ("repro_total", ctypes.c_int), ("resusc_total", ctypes.c_int),
    ]


def bind_ascii96(lib: ctypes.CDLL) -> ctypes.CDLL:
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p  = ctypes.POINTER(ctypes.c_uint8)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    lib.ift6_run_ascii96_stream.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, u8_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(Ascii96Metrics6),
    ]
    lib.ift6_run_ascii96_stream.restype = ctypes.c_int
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


def build_3char_words_ascii96_stream(prose: np.ndarray, T: int, seed: int):
    """
    Build Zero-Tokenizer M=96 Printable-ASCII L=1, L=2, AND L=3 Word/Math stream.
      L=1 blind chance = 1/96 = 1.0417%
      L=2 blind chance = 1/96^2 = 0.010851%
      L=3 blind chance = 1/96^3 = 0.00011303% (1-in-884,736!)
    """
    rng = np.random.default_rng(seed)
    n_prose = len(prose)
    p_pos = int(rng.integers(0, max(1, n_prose - 1)))

    facts_l1 = [
        ("H", "1"), ("C", "6"), ("O", "8"), ("N", "7"),
        ("2+3", "5"), ("4+4", "8"),
    ]
    facts_l2 = [
        ("Na", "So"), ("K2", "Po"), ("7+8", "15"), ("6+7", "13"),
    ]
    facts_l3 = [
        ("Au", "Gol"), ("Ag", "Sil"), ("Fe", "Iro"), ("Cu", "Cop"),
        ("H2", "Wat"), ("16*7", "112"), ("12*9", "108"), ("32*4", "128"),
    ]
    unk_keys = ["Qx", "Vz", "9*9"]

    max_wins = T // 10
    u8   = np.zeros(T, dtype=np.uint8)
    demo = np.full(T, -1, dtype=np.int16)
    wid  = np.full(T, -1, dtype=np.int32)
    wtgt = np.full((max_wins, MAX_SEQ_LEN), -1, dtype=np.int16)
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
        for b in kb:
            u8[t] = b; t += 1
        t += gap
        for ch in val:
            u8[t] = ord(ch); demo[t] = char_to_port96(ch); t += 1

    def emit_q(key: str, val: str, cat: int, resp: int):
        nonlocal t, wc
        kb = key.encode("ascii")
        if wc >= max_wins or t + 1 + len(kb) + 1 + resp > T:
            emit_prose(T - t); return
        u8[t] = ord("?"); t += 1
        for b in kb:
            u8[t] = b; t += 1
        t += 1
        wid[t:t+resp] = wc
        wlen[wc] = len(val)
        for s, ch in enumerate(val):
            wtgt[wc, s] = char_to_port96(ch)
        wcat[wc] = cat
        wc += 1; t += resp

    # Bootstrap all facts
    for k, v in facts_l1 + facts_l2 + facts_l3:
        emit_fact(k, v); emit_prose(int(rng.integers(6, 12)))

    while t < T - 26 and wc < max_wins:
        emit_prose(int(rng.integers(8, 16)))
        r = float(rng.random())
        if r < 0.08:
            emit_fact(*facts_l1[int(rng.integers(0, len(facts_l1)))])
        elif r < 0.16:
            emit_fact(*facts_l2[int(rng.integers(0, len(facts_l2)))])
        elif r < 0.38:
            emit_fact(*facts_l3[int(rng.integers(0, len(facts_l3)))])
        elif r < 0.43:
            emit_q(unk_keys[int(rng.integers(0, len(unk_keys)))], "", CAT_UNKNOWN, 4)
        elif r < 0.56:
            k, v = facts_l1[int(rng.integers(0, len(facts_l1)))]
            emit_q(k, v, CAT_1HOP, 4)
        elif r < 0.70:
            k, v = facts_l2[int(rng.integers(0, len(facts_l2)))]
            emit_q(k, v, CAT_1HOP, 8)
        else:
            k, v = facts_l3[int(rng.integers(0, len(facts_l3)))]
            emit_q(k, v, CAT_1HOP, 10)

    emit_prose(T - t)
    return u8, demo, wid, wtgt, wlen, wcat, wpm, wc


def build_comp_2fac_ascii96_stream(prose: np.ndarray, T: int, seed: int):
    """
    Build Zero-Shot Compositional 2-Factor Printable-ASCII stream (`1/9,216` blind chance!).
      4 Nouns -> 4 ASCII chars: Cat->C, Dog->D, Fox->F, Owl->O
      4 Verbs -> 4 ASCII chars: Run->r, Fly->f, Dig->d, Hop->h
      12 off-diagonal (ni != vi) pairs demonstrated jointly + 8 atomic single-factor demos.
      4 diagonal pairs (Cat Run -> Cr, Dog Fly -> Df, Fox Dig -> Fd, Owl Hop -> Oh)
      have STRICTLY ZERO joint demonstrations anywhere in the stream!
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
    u8   = np.zeros(T, dtype=np.uint8)
    demo = np.full(T, -1, dtype=np.int16)
    wid  = np.full(T, -1, dtype=np.int32)
    wtgt = np.full((max_wins, MAX_SEQ_LEN), -1, dtype=np.int16)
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
        wc += 1; t += resp

    def emit_q_pair(ni: int, vi: int, cat: int, resp: int = 8):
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
        wcat[wc] = cat
        wc += 1; t += resp

    # Bootstrap atomic factors + seen pairs (NEVER held_pairs!)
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
            # Seen compositional pair query (counted under CAT_1HOP L=2)
            ni, vi = train_pairs[int(rng.integers(0, len(train_pairs)))]
            emit_q_pair(ni, vi, CAT_1HOP, 8)
        else:
            # STRICT ZERO-SHOT held-out pair query (0 joint demos in stream!)
            ni, vi = held_pairs[int(rng.integers(0, len(held_pairs)))]
            emit_q_pair(ni, vi, CAT_COMP_2FAC, 8)

    emit_prose(T - t)
    return u8, demo, wid, wtgt, wlen, wcat, wpm, wc


def metrics_to_dict(m: Ascii96Metrics6) -> dict:
    return {
        "acc_1hop": round(float(m.acc_1hop), 6),
        "acc_l1": round(float(m.acc_l1), 6),
        "acc_l2": round(float(m.acc_l2), 6),
        "acc_l2_char1": round(float(m.acc_l2_char1), 6),
        "acc_l3": round(float(m.acc_l3), 6),
        "acc_l3_char1": round(float(m.acc_l3_char1), 6),
        "acc_l3_prefix2": round(float(m.acc_l3_prefix2), 6),
        "late_acc_l1": round(float(m.late_acc_l1), 6),
        "late_acc_l2": round(float(m.late_acc_l2), 6),
        "late_acc_l3": round(float(m.late_acc_l3), 6),
        "late_acc_l3_prefix2": round(float(m.late_acc_l3_prefix2), 6),
        "l3_x_chance": round(float(m.acc_l3) * (96.0 ** 3), 2),
        "late_l3_x_chance": round(float(m.late_acc_l3) * (96.0 ** 3), 2),
        "acc_comp_2fac": round(float(m.acc_comp_2fac), 6),
        "acc_comp_c1": round(float(m.acc_comp_c1), 6),
        "acc_comp_c2": round(float(m.acc_comp_c2), 6),
        "comp_2fac_x_chance": round(float(m.acc_comp_2fac) * (96.0 ** 2), 2),
        "unknown_silence": round(float(m.unknown_silence), 6),
        "prose_silence": round(float(m.prose_silence), 6),
        "deep_interior_frac": round(float(m.deep_interior_frac), 6),
        "mean_active_hid": round(float(m.mean_active_hid), 3),
        "mean_deep_hid": round(float(m.mean_deep_hid), 3),
        "g_inh_final": round(float(m.g_inh_final), 4),
        "g_inh_deep_final": round(float(m.g_inh_deep_final), 4),
        "w_sat_127_pct": round(float(m.w_sat_127_pct), 4),
        "s2_consol_pct": round(float(m.s2_consol_pct), 4),
        "bytes_per_sec": round(float(m.bytes_per_sec), 1),
        "wall_sec": round(float(m.wall_sec), 2),
        "counts": {
            "l1": [int(m.l1_ok), int(m.l1_tot)],
            "l2": [int(m.l2_ok), int(m.l2_c1_ok), int(m.l2_tot)],
            "l3": [int(m.l3_ok), int(m.l3_p2_ok), int(m.l3_c1_ok), int(m.l3_tot)],
            "comp_2fac": [int(m.comp_ok), int(m.comp_c1_ok), int(m.comp_c2_ok), int(m.comp_tot)],
            "unk": [int(m.unk_sil), int(m.unk_tot)],
            "repro": int(m.repro_total),
            "resusc": int(m.resusc_total),
        },
    }


def run_stream(lib, dna, hc, hl, n_total, pv_mode, eff_on, seed, stream_tuple, save_path=None):
    u8, demo, wid, wtgt, wlen, wcat, wpm, wc = stream_tuple
    T = len(u8)
    m = Ascii96Metrics6()
    sp = str(save_path).encode("utf-8") if save_path else None
    rc = lib.ift6_run_ascii96_stream(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
        n_total, pv_mode, eff_on, ctypes.c_uint64(seed), 12,
        T,
        u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wpm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wc, sp, ctypes.byref(m),
    )
    assert rc == 0, f"ift6_run_ascii96_stream failed rc={rc}"
    return metrics_to_dict(m)


def main():
    t_all = time.time()
    lib = bind_ascii96(compile_ift6_lib())
    prose = load_clean_prose()

    genomes = [
        ("v16_s1_s101_H16", "v16_dend_armC_s1_seed101_H16.bin", PV_V16_GLOBAL, 0),
        ("v16_s3_s101_H16", "v16_dend_armC_s3_seed101_H16.bin", PV_V16_GLOBAL, 0),
        ("v17_s1_s303_H16", "v17_dend_armC_s1_seed303_H16.bin", PV_V17_GLOBAL, 1),
        ("v17_s3_s101_H32", "v17_dend_armC_s3_seed101_H32.bin", PV_V17_GLOBAL, 1),
    ]
    loaded = {name: (load_dna_v17(DNA_DIR / fn), pv, eff) for name, fn, pv, eff in genomes}

    # Build deterministic streams once so every genome & N sees IDENTICAL bytes
    T_words = 60000
    T_comp  = 50000
    s_words = build_3char_words_ascii96_stream(prose, T_words, seed=20260610)
    s_comp  = build_comp_2fac_ascii96_stream(prose, T_comp, seed=20260620)

    out = {
        "meta": {
            "T_words": T_words, "T_comp": T_comp, "M_ports": 96,
            "blind_chance_l1": round(1.0 / 96.0, 8),
            "blind_chance_l2": round(1.0 / (96.0 ** 2), 10),
            "blind_chance_l3": round(1.0 / (96.0 ** 3), 12),
            "blind_chance_comp_2fac": round(1.0 / (96.0 ** 2), 10),
        },
        "part_a_runtime_ablation_N16384": [],
        "part_a_3char_scaling": [],
        "part_b_comp_2fac_scaling": [],
        "saved_brains": {},
    }

    # 1) Runtime Physics Ablation at N=16,384: eff=0 (v16 re-aff) vs eff=1 (v17 efference+prop)
    print("=" * 94)
    print("[IFT-6B Part (a-1)] Runtime Physics Ablation @ N=16,384 (eff=0 v16 vs eff=1 v17, M=96, L=1..3)")
    print("=" * 94)
    for name, ((dna, hc, hl), nat_pv, nat_eff) in loaded.items():
        for eff_mode, pv_m, mode_lbl in [(0, PV_V16_GLOBAL, "v16_reaff"), (1, PV_V17_GLOBAL, "v17_efference")]:
            res = run_stream(lib, dna, hc, hl, 16384, pv_m, eff_mode, 66101, s_words)
            row = {"dna": name, "H": hc, "N": 16384, "runtime": mode_lbl, "pv_mode": pv_m, "eff_on": eff_mode, **res}
            out["part_a_runtime_ablation_N16384"].append(row)
            print(
                f"  {name:16s} [{mode_lbl:13s}] | L1={100*res['acc_l1']:5.1f}% L2={100*res['acc_l2']:5.1f}% "
                f"| L3: c1={100*res['acc_l3_char1']:5.1f}% p2={100*res['acc_l3_prefix2']:5.1f}% "
                f"EXACT={100*res['acc_l3']:5.2f}% (late={100*res['late_acc_l3']:5.2f}%, {res['late_l3_x_chance']:8.1f}x ch!) "
                f"| unkSil={100*res['unknown_silence']:5.1f}% | {res['bytes_per_sec']:6.0f} B/s"
            )

    # 2) Full Scaling Sweep N = 4,096 -> 16,384 -> 65,536 on L=1..3 Printable-ASCII Words
    #    Run each genome at its native runtime physics AND run best eff=0/1 champion if different!
    print("\n" + "=" * 94)
    print("[IFT-6B Part (a-2)] 3-Char Printable-ASCII Word Scaling (N = 4,096 -> 16,384 -> 65,536, M=96)")
    print("=" * 94)
    best_l3_n16 = (-1.0, None)
    for name, ((dna, hc, hl), nat_pv, nat_eff) in loaded.items():
        # Pick best runtime for this genome from N=16384 ablation for scaling sweep, AND keep native
        abl_rows = [r for r in out["part_a_runtime_ablation_N16384"] if r["dna"] == name]
        best_abl = max(abl_rows, key=lambda r: (r["late_acc_l3"], r["acc_l3"], r["acc_l2"]))
        modes_to_sweep = [(nat_pv, nat_eff, "native")]
        if (best_abl["pv_mode"], best_abl["eff_on"]) != (nat_pv, nat_eff):
            modes_to_sweep.append((best_abl["pv_mode"], best_abl["eff_on"], best_abl["runtime"]))

        for pv_m, eff_m, tag in modes_to_sweep:
            for n_tot in (4096, 16384, 65536):
                res = run_stream(lib, dna, hc, hl, n_tot, pv_m, eff_m, 66101, s_words)
                row = {"dna": name, "H": hc, "N": n_tot, "runtime_tag": tag, "pv_mode": pv_m, "eff_on": eff_m, **res}
                out["part_a_3char_scaling"].append(row)
                print(
                    f"  {name:16s} ({tag:13s}) N={n_tot:5d} | L1={100*res['acc_l1']:5.1f}% L2={100*res['acc_l2']:5.1f}% "
                    f"| L3: c1={100*res['acc_l3_char1']:5.1f}% p2={100*res['acc_l3_prefix2']:5.1f}% "
                    f"EXACT={100*res['acc_l3']:5.2f}% (late={100*res['late_acc_l3']:5.2f}%, {res['late_l3_x_chance']:8.1f}x ch!) "
                    f"| unkSil={100*res['unknown_silence']:5.1f}% | rep={res['counts']['repro']:3d} | {res['bytes_per_sec']:6.0f} B/s"
                )
                if n_tot == 16384 and (res["late_acc_l3"], res["acc_l3"], res["acc_l2"]) > (best_l3_n16[0], -1.0, -1.0):
                    best_l3_n16 = (res["late_acc_l3"], (name, pv_m, eff_m, res))

    # Save persistent adult 3-char ASCII-96 brain (N=16,384) for talk_to_brain_v6.py --demo
    win_name, win_pv, win_eff, _ = best_l3_n16[1]
    (win_dna, win_hc, win_hl), _, _ = loaded[win_name]
    ckpt_words = BRAIN_DIR / "adult_ift6_ascii96_3char_N16384.brain"
    res_saved = run_stream(lib, win_dna, win_hc, win_hl, 16384, win_pv, win_eff, 66101, s_words, save_path=ckpt_words)
    out["saved_brains"]["words_3char_N16384"] = {
        "filename": ckpt_words.name, "size_mb": round(ckpt_words.stat().st_size / (1024 * 1024), 2),
        "dna": win_name, "H": win_hc, "pv_mode": win_pv, "eff_on": win_eff,
        "acc_l1": res_saved["acc_l1"], "acc_l2": res_saved["acc_l2"],
        "acc_l3": res_saved["acc_l3"], "late_acc_l3": res_saved["late_acc_l3"],
        "late_l3_x_chance": res_saved["late_l3_x_chance"],
    }
    print(f"  [saved] {ckpt_words.name} ({out['saved_brains']['words_3char_N16384']['size_mb']} MB, dna={win_name}, late_L3={100*res_saved['late_acc_l3']:.2f}%)")

    # 3) Part (b): Zero-Shot Compositional 2-Factor ASCII Probe (N = 4,096 -> 16,384 -> 65,536)
    print("\n" + "=" * 94)
    print("[IFT-6B Part (b)] Zero-Shot Compositional 2-Factor ASCII (`0` joint demos on 4 held-out pairs, 1/9,216 chance)")
    print("=" * 94)
    # Include v17_s3_s303_H16 too for completeness
    comp_genomes = list(loaded.items()) + [
        ("v17_s3_s303_H16", (load_dna_v17(DNA_DIR / "v17_dend_armC_s3_seed303_H16.bin"), PV_V17_GLOBAL, 1))
    ]
    for name, ((dna, hc, hl), nat_pv, nat_eff) in comp_genomes:
        for n_tot in (4096, 16384, 65536):
            res = run_stream(lib, dna, hc, hl, n_tot, nat_pv, nat_eff, 66202, s_comp)
            row = {"dna": name, "H": hc, "N": n_tot, "pv_mode": nat_pv, "eff_on": nat_eff, **res}
            out["part_b_comp_2fac_scaling"].append(row)
            print(
                f"  {name:16s} N={n_tot:5d} | Seen L1={100*res['acc_l1']:5.1f}% Seen Pair={100*res['acc_l2']:5.1f}% "
                f"| ZERO-SHOT Comp2Fac: c1={100*res['acc_comp_c1']:5.1f}% c2={100*res['acc_comp_c2']:5.1f}% "
                f"EXACT={100*res['acc_comp_2fac']:5.2f}% ({res['comp_2fac_x_chance']:6.1f}x ch!) "
                f"| unkSil={100*res['unknown_silence']:5.1f}% | {res['bytes_per_sec']:6.0f} B/s"
            )

    out["meta"]["total_wall_sec"] = round(time.time() - t_all, 2)
    out_path = RES_DIR / "ift6b_3char_comp.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] IFT-6B saved -> {out_path.name} ({out['meta']['total_wall_sec']}s)")


if __name__ == "__main__":
    main()
