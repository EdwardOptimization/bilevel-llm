#!/usr/bin/env python3
"""
Starship IFT-6A: True Reverse-Order Late-Grounded Multi-Hop ASCII-96 Deduction
                 & 2x2 Runtime Dale's-Law Lamina-PV NVMe Flight (65k & 262k)
==============================================================================
STRICTLY CPU + NVMe ONLY (CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=12).
STRICTLY ZERO DNA EVOLUTION & ZERO DNA EDITS (unmodified frozen v16 & v17 `.bin`!).

  Part 1 (M=96 ASCII Late-Grounded Multi-Hop + Mid-Stream Base Mutation):
    - Compares frozen v17_s3_s101_H32 (3,992 B), v17_s3_s303_H16 (2,008 B),
      and v16_s3_s101_H16 (2,008 B) across N = 4,096 -> 16,384 -> 65,536 on:
      (a) Clean Late-Grounded 2H/3H chains (`>PriceA Tax1`, `>TotalA PriceA`
          emitted BEFORE `Tax1` has any value -> ground `Tax1='7'` -> query
          `?TotalA` -> mutate `Tax1='9'` mid-stream WITHOUT re-emitting pointers
          -> query `?PriceA` and `?TotalA` again!)
      (b) Variable-Length Shared-Prefix Late-Grounded chains (`M/M1/M1A/Metal/Metal1`).
    - Saves best N=16,384 persistent Late-Grounded ASCII-96 adult brain for
      `talk_to_brain_v6.py --demo`!

  Part 2 (2x2 Runtime Physics on 500,000 B VarLen+Fwd/Late Curriculum @ 65k & 262k NVMe):
    - Flies frozen v17_s3_s101_H32, v17_s3_s303_H16, and v16_s3_s101_H16 under
      2 zero-DNA-edit runtime PV+ modes:
        * PV_V17_GLOBAL  (g_inh in [-0.35, 8.0])
        * PV_LAMINA_DALE (strict Dale's Law: g_inh_surf >= 0, g_inh_deep >= 0!)
    - Measures 1H, 2hF, 3hF, 2hL, 3hL, Ch1 retention, Ebbinghaus 0->1->3-shot,
      cold-birth deep waking (deepF_20t, deepEP_20t), mature deep firing, and B/s!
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
if str(IFT6_DIR / "experiments") not in sys.path:
    sys.path.insert(0, str(IFT6_DIR / "experiments"))

from test_gate0_ift6 import compile_ift6_lib, infer_h
from run_ift6b_3char_comp import (
    Ascii96Metrics6, bind_ascii96, char_to_port96, load_clean_prose,
    CAT_1HOP, CAT_UNKNOWN, CAT_2HOP, CAT_3HOP, CAT_2HOP_LATE, CAT_3HOP_LATE,
    MAX_SEQ_LEN, PV_V16_GLOBAL, PV_V17_GLOBAL, PV_LAMINA_DALE,
)

ID_ALPHABET = np.arange(160, 192, dtype=np.uint8)
ACT_BYTES   = np.frombuffer(b"@#$%&*+=", dtype=np.uint8)
RESERVED_M8 = b"?>@#$%&*+="


def load_dna_v17(path: Path):
    arr = np.fromfile(path, dtype=np.float32)
    h = infer_h(arr)
    return np.ascontiguousarray(arr, dtype=np.float32), h, h


class ChapterMetrics6(ctypes.Structure):
    _fields_ = [
        ("chapter_idx", ctypes.c_int), ("cum_bytes", ctypes.c_int), ("n_awake", ctypes.c_int),
        ("repro_in_chapter", ctypes.c_int), ("repro_cum", ctypes.c_int),
        ("resusc_in_chapter", ctypes.c_int), ("resusc_cum", ctypes.c_int),
        ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int),
        ("q2f_tot", ctypes.c_int), ("q2f_ok", ctypes.c_int),
        ("q3f_tot", ctypes.c_int), ("q3f_ok", ctypes.c_int),
        ("q2l_tot", ctypes.c_int), ("q2l_ok", ctypes.c_int),
        ("q3l_tot", ctypes.c_int), ("q3l_ok", ctypes.c_int),
        ("ch1_probe_tot", ctypes.c_int), ("ch1_probe_ok", ctypes.c_int),
        ("acc_1hop", ctypes.c_float), ("acc_2hop_fwd", ctypes.c_float),
        ("acc_3hop_fwd", ctypes.c_float), ("acc_2hop_late", ctypes.c_float),
        ("acc_3hop_late", ctypes.c_float), ("acc_all", ctypes.c_float),
        ("ch1_retention_acc", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("g_inh_end", ctypes.c_float), ("g_inh_deep_end", ctypes.c_float),
        ("deep_interior_frac", ctypes.c_float), ("mean_active_hid", ctypes.c_float),
        ("mean_deep_hid", ctypes.c_float), ("w_sat_127_pct", ctypes.c_float),
        ("s2_consol_pct", ctypes.c_float), ("cc_coact_hit_rate", ctypes.c_float),
        ("bytes_per_sec", ctypes.c_float), ("wall_sec", ctypes.c_float),
    ]


class EbbinghausResult6(ctypes.Structure):
    _fields_ = [
        ("ch1_0shot_acc", ctypes.c_float), ("ch1_1shot_acc", ctypes.c_float), ("ch1_3shot_acc", ctypes.c_float),
        ("novel_0shot_acc", ctypes.c_float), ("novel_1shot_acc", ctypes.c_float), ("novel_3shot_acc", ctypes.c_float),
        ("savings_1shot", ctypes.c_float), ("savings_3shot", ctypes.c_float),
        ("ch1_probe_tot", ctypes.c_int), ("novel_probe_tot", ctypes.c_int),
    ]


def bind_nvme_2x2(lib: ctypes.CDLL) -> ctypes.CDLL:
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p  = ctypes.POINTER(ctypes.c_uint8)
    i8_p  = ctypes.POINTER(ctypes.c_int8)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    i64_p = ctypes.POINTER(ctypes.c_longlong)
    lib.ift6_run_nvme_2x2_flight.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int,
        u8_p, i32_p, i8_p, u8_p, ctypes.c_int, i32_p,
        ctypes.c_int, u8_p, i32_p, i8_p, ctypes.c_int,
        ctypes.c_int, u8_p,
        ctypes.c_int, u8_p, i32_p, i8_p, ctypes.c_int,
        ctypes.c_int, u8_p,
        ctypes.POINTER(ChapterMetrics6), ctypes.POINTER(EbbinghausResult6),
        i64_p, i64_p,
    ]
    lib.ift6_run_nvme_2x2_flight.restype = ctypes.c_int
    return lib


def build_late_grounded_ascii96_stream(prose: np.ndarray, T: int, key_style: str, seed: int):
    """
    Build strictly sealed Reverse-Order Late-Grounded 2-Hop & 3-Hop ASCII-96 stream
    with Mid-Stream Base Mutation (NO pointer re-emission in Phase 2!).
      - Phase 1 (t < T/2):
          1) Emit ALL 2-hop (`>PriceA Tax1`) & 3-hop (`>TotalA PriceA`) pointers FIRST
             (3x rehearsal BEFORE any base key has a value!).
          2) Ground base keys (`Tax1 -> '7'`, etc.), then query `?Tax1`, `?PriceA`, `?TotalA`.
      - Phase 2 (t >= T/2):
          1) Mutate ALL base keys (`Tax1 -> '9'`, etc.) WITHOUT EVER RE-EMITTING ANY POINTER!
          2) Query `?Tax1`, `?PriceA` (`win_postmut=1`), `?TotalA` (`win_postmut=1`).
    """
    rng = np.random.default_rng(seed)
    n_prose = len(prose)
    p_pos = int(rng.integers(0, max(1, n_prose - 1)))

    if key_style == "clean_late_mut":
        chains = [
            # (base_key, val_phase1, val_phase2, ptr2_key, ptr3_key)
            ("Tax1", "7", "9", "PriceA", "TotalA"),
            ("Tax2", "3", "8", "PriceB", "TotalB"),
            ("Fee1", "4", "6", "CostA",  "SumA"),
            ("Fee2", "2", "5", "CostB",  "SumB"),
            ("Rate", "A", "Z", "BillA",  "DueA"),
            ("Code", "G", "K", "KeyA",   "LockA"),
        ]
        unk_keys = ["Tax9", "PriceZ", "TotalX"]
    elif key_style == "varlen_prefix_late":
        chains = [
            ("M",      "G", "Q", "P",     "R"),
            ("M1",     "I", "W", "P1",    "R1"),
            ("M1A",    "C", "E", "P1A",   "R1A"),
            ("M2",     "N", "Y", "P2",    "R2"),
            ("Metal",  "A", "7", "Ore",   "Top"),
            ("Metal1", "S", "4", "Ore1",  "Top1"),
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

    # PHASE 1A: Emit ALL pointers FIRST (BEFORE any base key has EVER been grounded!)
    for _ in range(3):
        for bk, _, _, p2, p3 in chains:
            emit_ptr(p2, bk); emit_prose(int(rng.integers(6, 11)))
            emit_ptr(p3, p2); emit_prose(int(rng.integers(6, 11)))
    emit_prose(18)

    # PHASE 1B: Ground base keys AFTER pointers
    for bk, v1, _, _, _ in chains:
        emit_fact(bk, v1); emit_prose(int(rng.integers(6, 11)))

    # PHASE 1 loop (t < T/2)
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

    # PHASE 2: MID-STREAM BASE MUTATION — STRICTLY ZERO POINTER RE-EMISSION!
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
    return u8, demo, wid, wtgt, wlen, wcat, wpm, wc


def load_m8_prose() -> np.ndarray:
    arr = load_clean_prose()
    for ch in RESERVED_M8:
        arr[arr == ch] = ord(" ")
    return arr


def build_varlen_500k_curriculum(prose: np.ndarray, num_chapters: int = 10, ch_len: int = 50000):
    """Exact same 500,000 B (10 x 50k B) K: 8->192 VarLen + Fwd/Late curriculum as IFT-5A."""
    sys.path.insert(0, str(REPO_ROOT / "ift5_living_brain" / "experiments"))
    from run_ift5a_scaling import build_v16_varlen_scaling_curriculum
    return build_v16_varlen_scaling_curriculum(prose, num_chapters=num_chapters, ch_len=ch_len)


def run_ascii_late(lib, dna, hc, hl, n_total, pv_mode, eff_on, seed, stream_tuple, save_path=None):
    u8, demo, wid, wtgt, wlen, wcat, wpm, wc = stream_tuple
    m = Ascii96Metrics6()
    sp = str(save_path).encode("utf-8") if save_path else None
    rc = lib.ift6_run_ascii96_stream(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
        n_total, pv_mode, eff_on, ctypes.c_uint64(seed), 12,
        len(u8),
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
    return {
        "acc_1hop": round(float(m.acc_1hop), 6),
        "acc_2hop_late": round(float(m.acc_2hop_late), 6),
        "acc_3hop_late": round(float(m.acc_3hop_late), 6),
        "postmut_2hl": round(float(m.postmut_2hl), 6),
        "postmut_3hl": round(float(m.postmut_3hl), 6),
        "unknown_silence": round(float(m.unknown_silence), 6),
        "prose_silence": round(float(m.prose_silence), 6),
        "deep_interior_frac": round(float(m.deep_interior_frac), 6),
        "mean_active_hid": round(float(m.mean_active_hid), 3),
        "mean_deep_hid": round(float(m.mean_deep_hid), 3),
        "g_inh_final": round(float(m.g_inh_final), 4),
        "g_inh_deep_final": round(float(m.g_inh_deep_final), 4),
        "w_sat_127_pct": round(float(m.w_sat_127_pct), 4),
        "bytes_per_sec": round(float(m.bytes_per_sec), 1),
        "wall_sec": round(float(m.wall_sec), 2),
        "counts": {
            "1h": [int(m.q1_ok), int(m.q1_tot)],
            "2hl": [int(m.q2l_ok), int(m.q2l_tot)],
            "3hl": [int(m.q3l_ok), int(m.q3l_tot)],
            "pm2hl": [int(m.pm2l_ok), int(m.pm2l_tot)],
            "pm3hl": [int(m.pm3l_ok), int(m.pm3l_tot)],
            "unk": [int(m.unk_sil), int(m.unk_tot)],
            "repro": int(m.repro_total), "resusc": int(m.resusc_total),
        },
    }


def run_nvme_2x2(lib, dna, hc, hl, n_total, pv_mode, eff_on, life_seed, nvme_path, meta_path, cur_tuple):
    u8_all, wid_all, wtgt_all, wcat_all, nw_ch, max_wins, p1, pn = cur_tuple
    num_ch, ch_len = u8_all.shape
    pu8_1, pwid_1, pwt_1, nw_1, ru8_1 = p1
    pu8_n, pwid_n, pwt_n, nw_n, ru8_n = pn
    ch_out = (ChapterMetrics6 * num_ch)()
    eb_out = EbbinghausResult6()
    df20 = ctypes.c_longlong(0)
    de20 = ctypes.c_longlong(0)

    t0 = time.time()
    rc = lib.ift6_run_nvme_2x2_flight(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
        n_total, pv_mode, eff_on, ctypes.c_uint64(life_seed), 12,
        str(nvme_path).encode("utf-8") if nvme_path else None,
        str(meta_path).encode("utf-8") if meta_path else None,
        num_ch, ch_len,
        u8_all.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wid_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        wtgt_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        wcat_all.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        max_wins, nw_ch.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        len(pu8_1), pu8_1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        pwid_1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        pwt_1.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), nw_1,
        len(ru8_1), ru8_1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(pu8_n), pu8_n.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        pwid_n.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        pwt_n.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), nw_n,
        len(ru8_n), ru8_n.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ch_out, ctypes.byref(eb_out), ctypes.byref(df20), ctypes.byref(de20),
    )
    assert rc == 0, f"ift6_run_nvme_2x2_flight failed rc={rc}"
    wall = time.time() - t0

    ch_list = []
    for c in range(num_ch):
        cm = ch_out[c]
        ch_list.append({
            "ch": int(cm.chapter_idx), "cum_bytes": int(cm.cum_bytes),
            "acc_1hop": round(float(cm.acc_1hop), 6),
            "acc_2hop_fwd": round(float(cm.acc_2hop_fwd), 6),
            "acc_3hop_fwd": round(float(cm.acc_3hop_fwd), 6),
            "acc_2hop_late": round(float(cm.acc_2hop_late), 6),
            "acc_3hop_late": round(float(cm.acc_3hop_late), 6),
            "ch1_ret": round(float(cm.ch1_retention_acc), 6),
            "prose_sil": round(float(cm.prose_silence), 6),
            "g_inh": round(float(cm.g_inh_end), 4),
            "g_inh_deep": round(float(cm.g_inh_deep_end), 4),
            "deep_frac": round(float(cm.deep_interior_frac), 6),
            "mean_hid": round(float(cm.mean_active_hid), 3),
            "mean_deep_hid": round(float(cm.mean_deep_hid), 3),
            "w127_pct": round(float(cm.w_sat_127_pct), 4),
            "s2_pct": round(float(cm.s2_consol_pct), 4),
            "cc_hit": round(float(cm.cc_coact_hit_rate), 6),
            "repro_cum": int(cm.repro_cum), "resusc_cum": int(cm.resusc_cum),
            "bytes_per_sec": round(float(cm.bytes_per_sec), 1),
        })

    q1_o = sum(int(ch_out[c].q1_ok) for c in range(num_ch))
    q1_t = sum(int(ch_out[c].q1_tot) for c in range(num_ch))
    q2f_o = sum(int(ch_out[c].q2f_ok) for c in range(num_ch))
    q2f_t = sum(int(ch_out[c].q2f_tot) for c in range(num_ch))
    q3f_o = sum(int(ch_out[c].q3f_ok) for c in range(num_ch))
    q3f_t = sum(int(ch_out[c].q3f_tot) for c in range(num_ch))
    q2l_o = sum(int(ch_out[c].q2l_ok) for c in range(num_ch))
    q2l_t = sum(int(ch_out[c].q2l_tot) for c in range(num_ch))
    q3l_o = sum(int(ch_out[c].q3l_ok) for c in range(num_ch))
    q3l_t = sum(int(ch_out[c].q3l_tot) for c in range(num_ch))

    return {
        "mean_1hop": round(q1_o / max(1, q1_t), 6),
        "mean_2hop_fwd": round(q2f_o / max(1, q2f_t), 6),
        "mean_3hop_fwd": round(q3f_o / max(1, q3f_t), 6),
        "mean_2hop_late": round(q2l_o / max(1, q2l_t), 6),
        "mean_3hop_late": round(q3l_o / max(1, q3l_t), 6),
        "ch10_1hop": ch_list[-1]["acc_1hop"],
        "ch10_ret": ch_list[-1]["ch1_ret"],
        "deep_fire_20t": int(df20.value),
        "deep_elig_20t": int(de20.value),
        "mature_deep_share": round(
            float(np.mean([c["mean_deep_hid"] / max(1e-6, c["mean_hid"]) for c in ch_list[2:]])), 6
        ),
        "mean_active_hid": round(float(np.mean([c["mean_hid"] for c in ch_list])), 3),
        "mean_deep_hid": round(float(np.mean([c["mean_deep_hid"] for c in ch_list])), 3),
        "g_inh_end": ch_list[-1]["g_inh"],
        "g_inh_deep_end": ch_list[-1]["g_inh_deep"],
        "w127_end_pct": ch_list[-1]["w127_pct"],
        "s2_end_pct": ch_list[-1]["s2_pct"],
        "repro_total": ch_list[-1]["repro_cum"],
        "resusc_total": ch_list[-1]["resusc_cum"],
        "mean_bps": round(float(np.mean([c["bytes_per_sec"] for c in ch_list])), 1),
        "wall_sec": round(wall, 2),
        "ebbinghaus": {
            "ch1_0shot": round(float(eb_out.ch1_0shot_acc), 6),
            "ch1_1shot": round(float(eb_out.ch1_1shot_acc), 6),
            "ch1_3shot": round(float(eb_out.ch1_3shot_acc), 6),
            "novel_0shot": round(float(eb_out.novel_0shot_acc), 6),
            "novel_1shot": round(float(eb_out.novel_1shot_acc), 6),
            "novel_3shot": round(float(eb_out.novel_3shot_acc), 6),
            "savings_1shot": round(float(eb_out.savings_1shot), 6),
            "savings_3shot": round(float(eb_out.savings_3shot), 6),
        },
        "chapters": ch_list,
    }


def main():
    t_all = time.time()
    lib = bind_nvme_2x2(bind_ascii96(compile_ift6_lib()))
    prose_ascii = load_clean_prose()
    prose_m8    = load_m8_prose()

    genomes = [
        ("v17_s3_s101_H32", "v17_dend_armC_s3_seed101_H32.bin", PV_V17_GLOBAL, 1),
        ("v17_s3_s303_H16", "v17_dend_armC_s3_seed303_H16.bin", PV_V17_GLOBAL, 1),
        ("v16_s3_s101_H16", "v16_dend_armC_s3_seed101_H16.bin", PV_V16_GLOBAL, 0),
    ]
    loaded = {name: (load_dna_v17(DNA_DIR / fn), pv, eff) for name, fn, pv, eff in genomes}

    out_path = RES_DIR / "ift6a_late_lamina.json"
    out = {
        "meta": {"M_ascii": 96, "T_late_ascii": 60000, "T_nvme_2x2": 500000},
        "part1_late_grounded_ascii96": [],
        "part2_nvme_2x2_65k": [],
        "part2_nvme_2x2_262k": [],
        "saved_brains": {},
    }

    def checkpoint_json():
        out["meta"]["elapsed_sec"] = round(time.time() - t_all, 2)
        out_path.write_text(json.dumps(out, indent=2))

    # =========================================================================
    # PART 1: M=96 True Reverse-Order Late-Grounded Multi-Hop + Mid-Stream Mut
    # =========================================================================
    print("=" * 96)
    print("[IFT-6A Part 1] M=96 True Reverse-Order Late-Grounded 2H/3H + Mid-Stream Base Mutation (4k->65k)")
    print("=" * 96)
    streams_late = {
        "clean_late_mut":     build_late_grounded_ascii96_stream(prose_ascii, 60000, "clean_late_mut", 20260631),
        "varlen_prefix_late": build_late_grounded_ascii96_stream(prose_ascii, 60000, "varlen_prefix_late", 20260632),
    }

    best_late_n16 = (-1.0, None)
    for style, st in streams_late.items():
        print(f"\n  --- Stream: {style} (blind chance = 1.04%) ---")
        for name, ((dna, hc, hl), nat_pv, nat_eff) in loaded.items():
            for n_tot in (4096, 16384, 65536):
                res = run_ascii_late(lib, dna, hc, hl, n_tot, nat_pv, nat_eff, 66301, st)
                row = {"style": style, "dna": name, "H": hc, "N": n_tot, "pv_mode": nat_pv, "eff_on": nat_eff, **res}
                out["part1_late_grounded_ascii96"].append(row)
                print(
                    f"  {name:16s} N={n_tot:5d} | 1H={100*res['acc_1hop']:5.1f}% "
                    f"| 2hL={100*res['acc_2hop_late']:5.1f}% (pm={100*res['postmut_2hl']:5.1f}%) "
                    f"| 3hL={100*res['acc_3hop_late']:5.1f}% (pm={100*res['postmut_3hl']:5.1f}%) "
                    f"| unkSil={100*res['unknown_silence']:5.1f}% | {res['bytes_per_sec']:6.0f} B/s"
                )
                score = res["acc_2hop_late"] + res["acc_3hop_late"] + 0.5 * (res["postmut_2hl"] + res["postmut_3hl"])
                if style == "clean_late_mut" and n_tot == 16384 and score > best_late_n16[0]:
                    best_late_n16 = (score, (name, nat_pv, nat_eff))
    checkpoint_json()

    # Save best N=16,384 Late-Grounded Multi-Hop ASCII-96 adult brain for talk_to_brain_v6.py --demo
    w_name, w_pv, w_eff = best_late_n16[1]
    (w_dna, w_hc, w_hl), _, _ = loaded[w_name]
    ckpt_late = BRAIN_DIR / "adult_ift6_ascii96_late_N16384.brain"
    res_l = run_ascii_late(lib, w_dna, w_hc, w_hl, 16384, w_pv, w_eff, 66301, streams_late["clean_late_mut"], save_path=ckpt_late)
    out["saved_brains"]["late_multihop_N16384"] = {
        "filename": ckpt_late.name, "size_mb": round(ckpt_late.stat().st_size / (1024 * 1024), 2),
        "dna": w_name, "H": w_hc, "pv_mode": w_pv, "eff_on": w_eff,
        "acc_1hop": res_l["acc_1hop"], "acc_2hop_late": res_l["acc_2hop_late"],
        "acc_3hop_late": res_l["acc_3hop_late"], "postmut_2hl": res_l["postmut_2hl"],
        "postmut_3hl": res_l["postmut_3hl"],
    }
    print(f"  [saved] {ckpt_late.name} ({out['saved_brains']['late_multihop_N16384']['size_mb']} MB, dna={w_name})")
    checkpoint_json()

    # =========================================================================
    # PART 2: 2x2 Runtime Dale's-Law Lamina-PV vs v17 Global PV (500k B @ 65k & 262k)
    # =========================================================================
    cur_500k = build_varlen_500k_curriculum(prose_m8, num_chapters=10, ch_len=50000)

    print("\n" + "=" * 96)
    print("[IFT-6A Part 2A] 2x2 Runtime Dale's-Law Lamina-PV vs v17 Global PV @ N=65,536 (500,000 B)")
    print("=" * 96)
    for name, ((dna, hc, hl), _, nat_eff) in loaded.items():
        for pv_m, pv_lbl in [(PV_V17_GLOBAL, "v17_global"), (PV_LAMINA_DALE, "lamina_dale")]:
            print(f"\n  >>> {name} | N=65,536 | mode={pv_lbl} (pv={pv_m}, eff={nat_eff})")
            res = run_nvme_2x2(lib, dna, hc, hl, 65536, pv_m, nat_eff, 20260650, None, None, cur_500k)
            row = {"dna": name, "H": hc, "N": 65536, "pv_label": pv_lbl, "pv_mode": pv_m, "eff_on": nat_eff, **res}
            out["part2_nvme_2x2_65k"].append(row)
            eb = res["ebbinghaus"]
            print(
                f"  [SUMMARY 65k] {name:16s} {pv_lbl:11s} | 1H={100*res['mean_1hop']:5.1f}% "
                f"2hF={100*res['mean_2hop_fwd']:5.1f}% 2hL={100*res['mean_2hop_late']:5.1f}% 3hL={100*res['mean_3hop_late']:5.1f}% "
                f"| dF20={res['deep_fire_20t']:5d} dEP20={res['deep_elig_20t']:6d} deepSh={100*res['mature_deep_share']:4.1f}% "
                f"| Eb1/3={100*eb['savings_1shot']:+5.1f}/{100*eb['savings_3shot']:+5.1f}pp | rep={res['repro_total']:3d} | {res['mean_bps']:.0f} B/s"
            )
            checkpoint_json()

    print("\n" + "=" * 96)
    print("[IFT-6A Part 2B] 2x2 Runtime Dale's-Law Lamina-PV vs v17 Global PV @ FULL N=262,144 (1.00 GiB NVMe, 500,000 B)")
    print("=" * 96)
    for name, ((dna, hc, hl), _, nat_eff) in loaded.items():
        for pv_m, pv_lbl in [(PV_V17_GLOBAL, "v17_global"), (PV_LAMINA_DALE, "lamina_dale")]:
            # Persist the Lamina-Dale 1.00 GiB brains on NVMe; use scratch /tmp for Global control
            if pv_m == PV_LAMINA_DALE:
                nvme_p = BRAIN_DIR / f"brain_ift6_{name}_lamina_262k_nvme.bin"
                meta_p = BRAIN_DIR / f"brain_ift6_{name}_lamina_262k_meta.bin"
            else:
                nvme_p = Path(f"/tmp/ift6_global_{name}_262k_nvme.bin")
                meta_p = Path(f"/tmp/ift6_global_{name}_262k_meta.bin")

            print(f"\n  >>> {name} | N=262,144 (1.00 GiB NVMe) | mode={pv_lbl} (pv={pv_m}, eff={nat_eff})")
            res = run_nvme_2x2(lib, dna, hc, hl, 262144, pv_m, nat_eff, 20260650, nvme_p, meta_p, cur_500k)
            row = {"dna": name, "H": hc, "N": 262144, "pv_label": pv_lbl, "pv_mode": pv_m, "eff_on": nat_eff, **res}
            out["part2_nvme_2x2_262k"].append(row)
            eb = res["ebbinghaus"]
            print(
                f"  [SUMMARY 262k] {name:16s} {pv_lbl:11s} | 1H={100*res['mean_1hop']:5.1f}% "
                f"2hF={100*res['mean_2hop_fwd']:5.1f}% 2hL={100*res['mean_2hop_late']:5.1f}% 3hL={100*res['mean_3hop_late']:5.1f}% "
                f"| dF20={res['deep_fire_20t']:5d} dEP20={res['deep_elig_20t']:6d} deepSh={100*res['mature_deep_share']:4.1f}% "
                f"| Eb1/3={100*eb['savings_1shot']:+5.1f}/{100*eb['savings_3shot']:+5.1f}pp | rep={res['repro_total']:3d} | {res['mean_bps']:.0f} B/s"
            )
            if pv_m == PV_LAMINA_DALE:
                out["saved_brains"][f"nvme262k_{name}_lamina"] = {
                    "filename": nvme_p.name, "size_mb": round(nvme_p.stat().st_size / (1024 * 1024), 2),
                    "dna": name, "H": hc, "mean_1hop": res["mean_1hop"],
                    "deep_fire_20t": res["deep_fire_20t"], "repro_total": res["repro_total"],
                }
            else:
                for p in (nvme_p, meta_p):
                    if p.exists():
                        p.unlink()
            checkpoint_json()

    print(f"\n[DONE] IFT-6A saved -> {out_path.name} ({round(time.time() - t_all, 1)}s)")


if __name__ == "__main__":
    main()
