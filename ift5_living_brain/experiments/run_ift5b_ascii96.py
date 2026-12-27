#!/usr/bin/env python3
"""
Starship IFT-5B: Zero-Retrain M=96 Full Printable-ASCII Variable-Length Shared-Prefix
                 Multi-Hop (1/2/3-Hop) & 2-Character Word Vocalization (`L=1, L=2`)
=====================================================================================
STRICTLY CPU + NVMe ONLY (OMP_NUM_THREADS=12, CUDA_VISIBLE_DEVICES="").
STRICTLY ZERO DNA EVOLUTION & ZERO DNA EDITS (frozen 2,008 B StreamLM v16 binaries!).

  Part (a): Variable-Length (1..5-char) Shared-Prefix vs Clean 2-char ASCII Multi-Hop
            across N = 4,096 -> 16,384 -> 65,536 (s3_seed101 & s3_seed202).
  Part (b): Zero-Tokenizer 2-Character Printable-ASCII Word & 2-Digit Math Vocalization
            (L=1 chance = 1.0417%; L=2 exact chance = 1/96^2 = 0.01085%!)
            across N = 4,096 -> 16,384 -> 65,536 (s1_seed101, s3_seed101, s3_seed202).
  Part (c): Save persistent adult ASCII-96 brain(s) to persistent_brains/ for
            talk_to_brain_v5.py --demo fresh disk reload + live /teach verification!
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
IFT5_DIR  = REPO_ROOT / "ift5_living_brain"
DNA_DIR   = IFT5_DIR / "dna"
RES_DIR   = IFT5_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

BRAIN_DIR = Path(os.environ.get("IFT5_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(IFT5_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(IFT5_DIR / "tests"))

from data.language_streams import WikiCorpus
from test_gate0_ift5 import compile_ift5_lib

CAT_1HOP    = 0
CAT_UNKNOWN = 1
CAT_2HOP    = 3
CAT_3HOP    = 8
MAX_SEQ_LEN = 3


class Ascii96Metrics5(ctypes.Structure):
    _fields_ = [
        ("acc_1hop", ctypes.c_float), ("acc_2hop", ctypes.c_float), ("acc_3hop", ctypes.c_float),
        ("late_acc_1hop", ctypes.c_float), ("late_acc_2hop", ctypes.c_float), ("late_acc_3hop", ctypes.c_float),
        ("acc_l1", ctypes.c_float), ("acc_l2", ctypes.c_float), ("acc_l2_char1", ctypes.c_float),
        ("late_acc_l1", ctypes.c_float), ("late_acc_l2", ctypes.c_float), ("late_acc_l2_char1", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("deep_interior_frac", ctypes.c_float), ("mean_active_hid", ctypes.c_float),
        ("mean_deep_hid", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("s2_consol_pct", ctypes.c_float),
        ("cc_coact_hit_rate", ctypes.c_float), ("bytes_per_sec", ctypes.c_float), ("wall_sec", ctypes.c_float),
        ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int),
        ("q2_tot", ctypes.c_int), ("q2_ok", ctypes.c_int),
        ("q3_tot", ctypes.c_int), ("q3_ok", ctypes.c_int),
        ("l1_tot", ctypes.c_int), ("l1_ok", ctypes.c_int),
        ("l2_tot", ctypes.c_int), ("l2_ok", ctypes.c_int), ("l2_c1_ok", ctypes.c_int),
        ("unk_tot", ctypes.c_int), ("unk_sil", ctypes.c_int),
        ("repro_total", ctypes.c_int), ("resusc_total", ctypes.c_int),
    ]


def bind_ascii96(lib: ctypes.CDLL) -> ctypes.CDLL:
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p  = ctypes.POINTER(ctypes.c_uint8)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    lib.ift5_run_ascii96_stream.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(Ascii96Metrics5),
    ]
    lib.ift5_run_ascii96_stream.restype = ctypes.c_int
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


def build_multihop_ascii96_stream(prose: np.ndarray, T: int, key_style: str, seed: int):
    """
    Build M=96 printable-ASCII multi-hop (1H/2H/3H) stream.
      key_style == "clean_2char": exact non-overlapping 2-char keys (IFT-3B baseline).
      key_style == "varlen_prefix": adversarial 1..5-char overlapping-prefix keys
                                    (M, M1, M1A, M2, Metal, Metal1, X, ...).
    """
    rng = np.random.default_rng(seed)
    n_prose = len(prose)
    p_pos = int(rng.integers(0, max(1, n_prose - 1)))

    if key_style == "clean_2char":
        base_facts = [
            ("AU", "G"), ("FE", "I"), ("CU", "C"), ("NA", "N"),
            ("HE", "H"), ("ZN", "Z"), ("12", "3"), ("34", "7"),
        ]
        ptr2_pairs = [
            ("KM", 0), ("LP", 1), ("BQ", 2), ("TW", 3),
            ("DX", 4), ("RY", 5), ("JV", 6), ("PS", 7),
        ]
        ptr3_pairs = [
            ("58", 0), ("69", 1), ("70", 2), ("81", 3), ("92", 4), ("43", 5),
        ]
        unk_keys = ["KX", "VQ", "BZ"]
    elif key_style == "varlen_prefix":
        base_facts = [
            ("M", "G"), ("M1", "I"), ("M1A", "C"), ("M2", "N"),
            ("Au", "A"), ("Metal", "Z"), ("Metal1", "S"), ("X", "7"),
        ]
        ptr2_pairs = [
            ("P", 0), ("P1", 1), ("P1A", 2), ("P2", 3),
            ("Ore", 4), ("Ore1", 5), ("Ore1A", 6), ("Y", 7),
        ]
        ptr3_pairs = [
            ("R", 0), ("R1", 1), ("R1A", 2), ("R2", 3), ("Top1", 4), ("Z", 7),
        ]
        unk_keys = ["M9", "P9", "Ore9"]
    else:
        raise ValueError(key_style)

    max_wins = T // 10
    u8   = np.zeros(T, dtype=np.uint8)
    demo = np.full(T, -1, dtype=np.int16)
    wid  = np.full(T, -1, dtype=np.int32)
    wtgt = np.full((max_wins, MAX_SEQ_LEN), -1, dtype=np.int16)
    wlen = np.zeros(max_wins, dtype=np.uint8)
    wcat = np.zeros(max_wins, dtype=np.uint8)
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
        vb = val.encode("ascii")
        if t + len(kb) + gap + len(vb) > T:
            emit_prose(T - t); return
        for b in kb:
            u8[t] = b; t += 1
        t += gap
        for ch in val:
            u8[t] = ord(ch); demo[t] = char_to_port96(ch); t += 1

    def emit_ptr(pk: str, dk: str):
        nonlocal t
        pb, db = pk.encode("ascii"), dk.encode("ascii")
        need = 2 + len(pb) + 1 + len(db) + 1
        if t + need > T:
            emit_prose(T - t); return
        u8[t] = ord(">"); t += 2
        for b in pb: u8[t] = b; t += 1
        t += 1
        for b in db: u8[t] = b; t += 1
        t += 1

    def emit_q(key: str, val: str, cat: int, resp: int):
        nonlocal t, wc
        kb = key.encode("ascii")
        if wc >= max_wins or t + 1 + len(kb) + 1 + resp > T:
            emit_prose(T - t); return
        u8[t] = ord("?"); t += 1
        for b in kb: u8[t] = b; t += 1
        t += 1
        wid[t:t+resp] = wc
        wlen[wc] = len(val)
        for s, ch in enumerate(val):
            wtgt[wc, s] = char_to_port96(ch)
        wcat[wc] = cat
        wc += 1; t += resp

    # Bootstrap
    for k, v in base_facts:
        emit_fact(k, v); emit_prose(int(rng.integers(6, 12)))
    for pk, bi in ptr2_pairs:
        emit_ptr(pk, base_facts[bi][0]); emit_prose(int(rng.integers(6, 12)))
    for pk, p2i in ptr3_pairs:
        emit_ptr(pk, ptr2_pairs[p2i][0]); emit_prose(int(rng.integers(6, 12)))

    while t < T - 24 and wc < max_wins:
        emit_prose(int(rng.integers(8, 18)))
        r = float(rng.random())
        if r < 0.24:
            bi = int(rng.integers(0, len(base_facts)))
            emit_fact(*base_facts[bi])
        elif r < 0.35:
            pi = int(rng.integers(0, len(ptr2_pairs)))
            emit_ptr(ptr2_pairs[pi][0], base_facts[ptr2_pairs[pi][1]][0])
        elif r < 0.43:
            pi = int(rng.integers(0, len(ptr3_pairs)))
            emit_ptr(ptr3_pairs[pi][0], ptr2_pairs[ptr3_pairs[pi][1]][0])
        elif r < 0.48:
            uk = unk_keys[int(rng.integers(0, len(unk_keys)))]
            emit_q(uk, "", CAT_UNKNOWN, 4)
        elif r < 0.72:
            bi = int(rng.integers(0, len(base_facts)))
            emit_q(base_facts[bi][0], base_facts[bi][1], CAT_1HOP, 4)
        elif r < 0.88:
            pi = int(rng.integers(0, len(ptr2_pairs)))
            bi = ptr2_pairs[pi][1]
            emit_q(ptr2_pairs[pi][0], base_facts[bi][1], CAT_2HOP, 10)
        else:
            pi = int(rng.integers(0, len(ptr3_pairs)))
            p2i = ptr3_pairs[pi][1]
            bi = ptr2_pairs[p2i][1]
            emit_q(ptr3_pairs[pi][0], base_facts[bi][1], CAT_3HOP, 10)
    emit_prose(T - t)
    return u8, demo, wid, wtgt, wlen, wcat, wc


def build_multichar_words_ascii96_stream(prose: np.ndarray, T: int, seed: int, include_pointers: bool = False):
    """
    Build Zero-Tokenizer M=96 Printable-ASCII L=1 & L=2 Word/Math Vocalization stream.
      L=1 chance = 1/96 = 1.0417%; L=2 exact chance = 1/96^2 = 0.01085%!
    """
    rng = np.random.default_rng(seed)
    n_prose = len(prose)
    p_pos = int(rng.integers(0, max(1, n_prose - 1)))

    facts_l1 = [
        ("H", "1"), ("C", "6"), ("O", "8"), ("N", "7"),
        ("2+3", "5"), ("4+4", "8"),
    ]
    facts_l2 = [
        ("Au", "Go"), ("Fe", "Ir"), ("Cu", "Cp"), ("Ag", "Si"),
        ("H2", "Wa"), ("7+8", "15"), ("6+7", "13"), ("9+5", "14"),
    ]
    ptr2_pairs = [("M1", 0), ("M2", 1), ("M3", 2), ("S1", 4)] if include_pointers else []
    unk_keys = ["Qx", "Vz", "9+9"]

    max_wins = T // 10
    u8   = np.zeros(T, dtype=np.uint8)
    demo = np.full(T, -1, dtype=np.int16)
    wid  = np.full(T, -1, dtype=np.int32)
    wtgt = np.full((max_wins, MAX_SEQ_LEN), -1, dtype=np.int16)
    wlen = np.zeros(max_wins, dtype=np.uint8)
    wcat = np.zeros(max_wins, dtype=np.uint8)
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

    def emit_ptr(pk: str, dk: str):
        nonlocal t
        pb, db = pk.encode("ascii"), dk.encode("ascii")
        need = 2 + len(pb) + 1 + len(db) + 1
        if t + need > T:
            emit_prose(T - t); return
        u8[t] = ord(">"); t += 2
        for b in pb: u8[t] = b; t += 1
        t += 1
        for b in db: u8[t] = b; t += 1
        t += 1

    def emit_q(key: str, val: str, cat: int, resp: int):
        nonlocal t, wc
        kb = key.encode("ascii")
        if wc >= max_wins or t + 1 + len(kb) + 1 + resp > T:
            emit_prose(T - t); return
        u8[t] = ord("?"); t += 1
        for b in kb: u8[t] = b; t += 1
        t += 1
        wid[t:t+resp] = wc
        wlen[wc] = len(val)
        for s, ch in enumerate(val):
            wtgt[wc, s] = char_to_port96(ch)
        wcat[wc] = cat
        wc += 1; t += resp

    for k, v in facts_l1:
        emit_fact(k, v); emit_prose(int(rng.integers(6, 12)))
    for k, v in facts_l2:
        emit_fact(k, v); emit_prose(int(rng.integers(6, 12)))
    for pk, fi in ptr2_pairs:
        emit_ptr(pk, facts_l1[fi][0]); emit_prose(int(rng.integers(6, 12)))

    while t < T - 24 and wc < max_wins:
        emit_prose(int(rng.integers(8, 16)))
        r = float(rng.random())
        if r < 0.14:
            fi = int(rng.integers(0, len(facts_l1)))
            emit_fact(*facts_l1[fi])
        elif r < 0.36:
            fi = int(rng.integers(0, len(facts_l2)))
            emit_fact(*facts_l2[fi])
        elif include_pointers and r < 0.44:
            pi = int(rng.integers(0, len(ptr2_pairs)))
            emit_ptr(ptr2_pairs[pi][0], facts_l1[ptr2_pairs[pi][1]][0])
        elif r < 0.50:
            uk = unk_keys[int(rng.integers(0, len(unk_keys)))]
            emit_q(uk, "", CAT_UNKNOWN, 8)
        elif r < 0.66:
            fi = int(rng.integers(0, len(facts_l1)))
            emit_q(facts_l1[fi][0], facts_l1[fi][1], CAT_1HOP, 8)
        elif include_pointers and r < 0.76:
            pi = int(rng.integers(0, len(ptr2_pairs)))
            fi = ptr2_pairs[pi][1]
            emit_q(ptr2_pairs[pi][0], facts_l1[fi][1], CAT_2HOP, 10)
        else:
            fi = int(rng.integers(0, len(facts_l2)))
            emit_q(facts_l2[fi][0], facts_l2[fi][1], CAT_1HOP, 8)
    emit_prose(T - t)
    return u8, demo, wid, wtgt, wlen, wcat, wc


def metrics_to_dict(m: Ascii96Metrics5) -> dict:
    l1_chance = 1.0 / 96.0
    l2_chance = 1.0 / (96.0 * 96.0)
    return {
        "acc_1hop": round(float(m.acc_1hop), 5),
        "acc_2hop": round(float(m.acc_2hop), 5),
        "acc_3hop": round(float(m.acc_3hop), 5),
        "late_acc_1hop": round(float(m.late_acc_1hop), 5),
        "late_acc_2hop": round(float(m.late_acc_2hop), 5),
        "late_acc_3hop": round(float(m.late_acc_3hop), 5),
        "acc_l1": round(float(m.acc_l1), 5),
        "acc_l2": round(float(m.acc_l2), 5),
        "acc_l2_char1": round(float(m.acc_l2_char1), 5),
        "late_acc_l1": round(float(m.late_acc_l1), 5),
        "late_acc_l2": round(float(m.late_acc_l2), 5),
        "late_acc_l2_char1": round(float(m.late_acc_l2_char1), 5),
        "l1_x_chance": round(float(m.acc_l1) / l1_chance, 1),
        "late_l1_x_chance": round(float(m.late_acc_l1) / l1_chance, 1),
        "l2_x_chance": round(float(m.acc_l2) / l2_chance, 1),
        "late_l2_x_chance": round(float(m.late_acc_l2) / l2_chance, 1),
        "unknown_silence": round(float(m.unknown_silence), 5),
        "prose_silence": round(float(m.prose_silence), 5),
        "deep_interior_frac": round(float(m.deep_interior_frac), 4),
        "mean_active_hid": round(float(m.mean_active_hid), 3),
        "mean_deep_hid": round(float(m.mean_deep_hid), 3),
        "g_inh_final": round(float(m.g_inh_final), 4),
        "w_sat_127_pct": round(float(m.w_sat_127_pct), 4),
        "s2_consol_pct": round(float(m.s2_consol_pct), 4),
        "cc_coact_hit_rate": round(float(m.cc_coact_hit_rate), 4),
        "bytes_per_sec": round(float(m.bytes_per_sec), 1),
        "wall_sec": round(float(m.wall_sec), 2),
        "q1": [int(m.q1_ok), int(m.q1_tot)],
        "q2": [int(m.q2_ok), int(m.q2_tot)],
        "q3": [int(m.q3_ok), int(m.q3_tot)],
        "l1": [int(m.l1_ok), int(m.l1_tot)],
        "l2": [int(m.l2_ok), int(m.l2_c1_ok), int(m.l2_tot)],
        "unk": [int(m.unk_sil), int(m.unk_tot)],
        "repro_total": int(m.repro_total),
        "resusc_total": int(m.resusc_total),
    }


def main():
    t0 = time.time()
    lib = bind_ascii96(compile_ift5_lib())
    prose = load_clean_prose()

    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p  = ctypes.POINTER(ctypes.c_uint8)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    T = 60000
    out = {
        "stage": "IFT-5B_ZeroRetrain_ASCII96_VarLenPrefix_MultiHop_And_2Char_Words",
        "zero_dna_evolution": True,
        "zero_dna_edits": True,
        "M_ports": 96,
        "L1_random_chance": round(1.0 / 96.0, 6),
        "L2_random_chance": round(1.0 / (96.0 * 96.0), 8),
        "T_bytes": T,
        "part_a_multihop_prefix": {},
        "part_b_2char_words": {},
        "persistent_brains": {},
    }

    def run_stream(dna_file: str, n_total: int, stream_tuple, save_path=None):
        u8, demo, wid, wtgt, wlen, wcat, wc = stream_tuple
        dna = np.fromfile(DNA_DIR / dna_file, dtype=np.float32)
        m = Ascii96Metrics5()
        sp_b = str(save_path).encode("utf-8") if save_path else b""
        rc = lib.ift5_run_ascii96_stream(
            dna.ctypes.data_as(f32_p), 16, 16,
            n_total, 1, ctypes.c_uint64(20260516), 12,
            len(u8),
            u8.ctypes.data_as(u8_p), demo.ctypes.data_as(i16_p),
            wid.ctypes.data_as(i32_p), wtgt.ctypes.data_as(i16_p),
            wlen.ctypes.data_as(u8_p), wcat.ctypes.data_as(u8_p), wc,
            sp_b, ctypes.byref(m),
        )
        assert rc == 0, f"ascii96 failed rc={rc}"
        return metrics_to_dict(m)

    print("=== [IFT-5B Part (a)] M=96 ASCII Variable-Length Shared-Prefix vs Clean 2-Char Multi-Hop ===", flush=True)
    stream_clean  = build_multihop_ascii96_stream(prose, T, "clean_2char", 55001)
    stream_prefix = build_multihop_ascii96_stream(prose, T, "varlen_prefix", 55002)

    for tag, dna_f in (
        ("s3_seed101", "v16_dend_armC_s3_seed101_H16.bin"),
        ("s3_seed202", "v16_dend_armC_s3_seed202_H16.bin"),
    ):
        for style, st in (("clean_2char", stream_clean), ("varlen_prefix", stream_prefix)):
            for N in (4096, 16384, 65536):
                key = f"{tag}_{style}_N{N}"
                res = run_stream(dna_f, N, st)
                out["part_a_multihop_prefix"][key] = {
                    "dna": dna_f, "style": style, "N": N, **res
                }
                print(
                    f"  [{key:34s}] 1H={100*res['acc_1hop']:5.1f}% (late {100*res['late_acc_1hop']:5.1f}%) | "
                    f"2H={100*res['acc_2hop']:5.1f}% (late {100*res['late_acc_2hop']:5.1f}%) | "
                    f"3H={100*res['acc_3hop']:5.1f}% (late {100*res['late_acc_3hop']:5.1f}%) | "
                    f"unkSil={100*res['unknown_silence']:5.1f}% | {res['bytes_per_sec']:.0f} B/s",
                    flush=True,
                )

    print("\n=== [IFT-5B Part (b)] Zero-Tokenizer 2-Char Printable-ASCII Word Vocalization (L=1 & L=2) ===", flush=True)
    stream_words = build_multichar_words_ascii96_stream(prose, T, 55003, include_pointers=False)
    best_l2_key, best_l2_score = None, -1.0

    for tag, dna_f in (
        ("s1_seed101", "v16_dend_armC_s1_seed101_H16.bin"),
        ("s3_seed101", "v16_dend_armC_s3_seed101_H16.bin"),
        ("s3_seed202", "v16_dend_armC_s3_seed202_H16.bin"),
    ):
        for N in (4096, 16384, 65536):
            key = f"{tag}_words_N{N}"
            res = run_stream(dna_f, N, stream_words)
            out["part_b_2char_words"][key] = {"dna": dna_f, "N": N, **res}
            print(
                f"  [{key:24s}] L1={100*res['acc_l1']:5.1f}% ({res['l1_x_chance']:5.1f}x) | "
                f"L2_c1={100*res['acc_l2_char1']:5.1f}% | "
                f"L2_EXACT={100*res['acc_l2']:5.2f}% ({res['l2_x_chance']:7.1f}x chance) | "
                f"late_L2={100*res['late_acc_l2']:5.2f}% ({res['late_l2_x_chance']:7.1f}x) | "
                f"unkSil={100*res['unknown_silence']:5.1f}% | {res['bytes_per_sec']:.0f} B/s",
                flush=True,
            )
            if res["late_acc_l2"] > best_l2_score:
                best_l2_score = res["late_acc_l2"]
                best_l2_key = (tag, dna_f, N)

    print("\n=== [IFT-5B Part (c)] Cultivating Persistent Adult ASCII-96 Interactive Brain(s) ===", flush=True)
    # 1) Save unified L=1 + L=2 + 2-hop interactive adult brain at N=16,384 (fast interactive load)
    #    using the top L=2 champion DNA (and also save a dedicated multi-hop N=16,384 brain)
    champ_tag, champ_dna, _ = best_l2_key
    stream_unified = build_multichar_words_ascii96_stream(prose, 80000, 55004, include_pointers=True)
    p_words = BRAIN_DIR / "adult_v16_ascii96_words_N16384.brain"
    res_w = run_stream(champ_dna, 16384, stream_unified, save_path=p_words)
    out["persistent_brains"]["words_N16384"] = {
        "file": p_words.name, "dna": champ_dna, "N": 16384, **res_w
    }
    print(
        f"  [SAVED {p_words.name}] dna={champ_dna} | L1={100*res_w['late_acc_l1']:.1f}% | "
        f"L2={100*res_w['late_acc_l2']:.2f}% ({res_w['late_l2_x_chance']:.1f}x) | "
        f"2H={100*res_w['late_acc_2hop']:.1f}%",
        flush=True,
    )

    # 2) Save persistent multi-hop variable-prefix adult brain at N=16,384 using s3_seed101 (Part a champion!)
    p_mh = BRAIN_DIR / "adult_v16_ascii96_multihop_N16384.brain"
    res_mh = run_stream("v16_dend_armC_s3_seed101_H16.bin", 16384, stream_prefix, save_path=p_mh)
    out["persistent_brains"]["multihop_N16384"] = {
        "file": p_mh.name, "dna": "v16_dend_armC_s3_seed101_H16.bin", "N": 16384, **res_mh
    }
    print(
        f"  [SAVED {p_mh.name}] dna=s3_seed101 | 1H={100*res_mh['late_acc_1hop']:.1f}% | "
        f"2H={100*res_mh['late_acc_2hop']:.1f}% | 3H={100*res_mh['late_acc_3hop']:.1f}%",
        flush=True,
    )

    out["total_wall_s"] = round(time.time() - t0, 1)
    out_path = RES_DIR / "ift5b_ascii96_flights.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== IFT-5B Complete in {out['total_wall_s']}s -> {out_path.name} ===", flush=True)


if __name__ == "__main__":
    main()
