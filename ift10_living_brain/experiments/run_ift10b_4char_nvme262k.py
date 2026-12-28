#!/usr/bin/env python3
"""
Starship IFT-10B — Unfiltered 3-Seed Paired Head-to-Head (StreamLM v16 K=1 vs StreamLM v22 K=4):
  Part 1: M=96 3-Char (1/884,736 ch.) & Unseen 4-Char (1/84,934,656 ch.) ASCII Words (N=4k -> 16k -> 65k)
          using 100% pure acoustic re-afference (0 spinal writeback, 0 DNA edits).
          Saves compact N=16,384 v22 adult checkpoint to persistent_brains/ (outside git).
  Part 2: Full N=262,144 (1.00 GiB NVMe) 3-Seed 125,000-Byte Multi-Chapter M=96 Continual Learning
          & Non-Senescent actH Stability (ddof=1 mean +- SE across seeds 101, 202, 303).
          Cleans up temporary 1.00 GiB NVMe scratch files immediately after each run!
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
BRAIN_DIR = Path(os.environ.get("IFT10_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
RES_DIR.mkdir(parents=True, exist_ok=True)
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(IFT10_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(IFT10_DIR / "tests"))
if str(IFT10_DIR / "experiments") not in sys.path:
    sys.path.insert(0, str(IFT10_DIR / "experiments"))

from test_gate0_ift10 import compile_ift10_lib
from run_ift10a_vecsoma_wm import char_to_port96, load_clean_prose, load_dna_info, stats_mean_se

NUM_THREADS = int(os.environ.get("OMP_NUM_THREADS", "8"))
SEEDS = [101, 202, 303]
N_RUNGS_4C = [4096, 16384, 65536]

CAT_1HOP    = 0
CAT_UNKNOWN = 1
SEQ_CAP     = 4


class Ascii4CharMetrics10(ctypes.Structure):
    _fields_ = [
        ("acc_l1", ctypes.c_float), ("acc_l2", ctypes.c_float),
        ("acc_l3", ctypes.c_float), ("acc_l4", ctypes.c_float),
        ("late_acc_l3", ctypes.c_float), ("late_acc_l4", ctypes.c_float),
        ("acc_l4_p2", ctypes.c_float), ("acc_l4_p3", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("l1_tot", ctypes.c_int), ("l1_ok", ctypes.c_int),
        ("l2_tot", ctypes.c_int), ("l2_ok", ctypes.c_int),
        ("l3_tot", ctypes.c_int), ("l3_ok", ctypes.c_int),
        ("l4_tot", ctypes.c_int), ("l4_ok", ctypes.c_int),
        ("late_l3_tot", ctypes.c_int), ("late_l3_ok", ctypes.c_int),
        ("late_l4_tot", ctypes.c_int), ("late_l4_ok", ctypes.c_int),
        ("repro_total", ctypes.c_int),
    ]


class ChapterM96Metrics10(ctypes.Structure):
    _fields_ = [
        ("ch", ctypes.c_int), ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int),
        ("repro_ch", ctypes.c_int), ("resusc_ch", ctypes.c_int),
        ("acc_1hop", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("g_inh_end", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
    ]


def bind_10b(lib: ctypes.CDLL) -> ctypes.CDLL:
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p  = ctypes.POINTER(ctypes.c_uint8)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.ift10_run_4char_ascii96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(Ascii4CharMetrics10),
    ]
    lib.ift10_run_4char_ascii96.restype = ctypes.c_int

    lib.ift10_run_continual_m96_262k.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int, i32_p,
        ctypes.POINTER(ChapterM96Metrics10),
    ]
    lib.ift10_run_continual_m96_262k.restype = ctypes.c_int
    return lib


def build_4char_ascii96_stream(prose: np.ndarray, T: int = 56000, seed: int = 20261011):
    """Mixed L=1,2,3,4 printable-ASCII English words & math (M=96, 1/84,934,656 L=4 chance)."""
    rng = np.random.default_rng(seed)
    n_prose = len(prose)
    p_pos = int(rng.integers(0, max(1, n_prose - 1)))

    facts_l1 = [("H", "1"), ("C", "6"), ("O", "8"), ("2+3", "5")]
    facts_l2 = [("Na", "So"), ("K2", "Po"), ("7+8", "15"), ("6+7", "13")]
    facts_l3 = [("Sn", "Tin"), ("Mg", "Mag"), ("16*7", "112"), ("12*9", "108")]
    facts_l4 = [
        ("Au", "Gold"), ("Ag", "Silv"), ("Fe", "Iron"), ("Pb", "Lead"),
        ("Zn", "Zinc"), ("Cu", "Copp"), ("NaCl", "Salt"), ("H2O", "Aqua"),
    ]
    unk_keys = ["Qx", "Vz", "9*9"]

    max_wins = T // 10
    u8   = np.zeros(T, dtype=np.uint8)
    demo = np.full(T, -1, dtype=np.int16)
    wid  = np.full(T, -1, dtype=np.int32)
    wtgt = np.full((max_wins, SEQ_CAP), -1, dtype=np.int16)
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
        for b in kb: u8[t] = b; t += 1
        t += gap
        for ch in val: u8[t] = ord(ch); demo[t] = char_to_port96(ch); t += 1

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
        for s, ch in enumerate(val): wtgt[wc, s] = char_to_port96(ch)
        wcat[wc] = cat
        wc += 1; t += resp

    for k, v in facts_l1 + facts_l2 + facts_l3 + facts_l4:
        emit_fact(k, v); emit_prose(int(rng.integers(6, 12)))

    while t < T - 28 and wc < max_wins:
        emit_prose(int(rng.integers(8, 15)))
        r = float(rng.random())
        if r < 0.05:
            emit_fact(*facts_l1[int(rng.integers(0, len(facts_l1)))])
        elif r < 0.11:
            emit_fact(*facts_l2[int(rng.integers(0, len(facts_l2)))])
        elif r < 0.19:
            emit_fact(*facts_l3[int(rng.integers(0, len(facts_l3)))])
        elif r < 0.42:
            emit_fact(*facts_l4[int(rng.integers(0, len(facts_l4)))])
        elif r < 0.46:
            emit_q(unk_keys[int(rng.integers(0, len(unk_keys)))], "", CAT_UNKNOWN, 4)
        elif r < 0.54:
            k, v = facts_l1[int(rng.integers(0, len(facts_l1)))]
            emit_q(k, v, CAT_1HOP, 4)
        elif r < 0.62:
            k, v = facts_l2[int(rng.integers(0, len(facts_l2)))]
            emit_q(k, v, CAT_1HOP, 8)
        elif r < 0.72:
            k, v = facts_l3[int(rng.integers(0, len(facts_l3)))]
            emit_q(k, v, CAT_1HOP, 10)
        else:
            k, v = facts_l4[int(rng.integers(0, len(facts_l4)))]
            emit_q(k, v, CAT_1HOP, 12)

    emit_prose(T - t)
    return u8, demo, wid, np.ascontiguousarray(wtgt), wlen, wcat, wc


def build_continual_m96_chapters(prose: np.ndarray, num_ch: int = 5, ch_len: int = 25000, seed: int = 20261012):
    """
    125,000-byte (5 chapters x 25,000 B) M=96 continual learning stream (K accumulating 12 -> 60 facts).
    Each chapter introduces 12 brand-new 2-char printable-ASCII keys -> 12 distinct printable-ASCII targets.
    """
    rng = np.random.default_rng(seed)
    n_prose = len(prose)
    p_pos = int(rng.integers(0, max(1, n_prose - 1)))

    # 60 unique 2-char keys mapped across 60 printable-ASCII targets
    key_pref = ["A", "B", "C", "D", "E"]
    key_suf  = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "X", "Y"]
    val_pool = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    ch_facts = []
    for ci in range(num_ch):
        fs = []
        for j in range(12):
            k = key_pref[ci] + key_suf[j]
            v = val_pool[(ci * 12 + j) % len(val_pool)]
            fs.append((k, v))
        ch_facts.append(fs)

    max_wins_ch = ch_len // 12
    u8_all   = np.zeros((num_ch, ch_len), dtype=np.uint8)
    demo_all = np.full((num_ch, ch_len), -1, dtype=np.int16)
    wid_all  = np.full((num_ch, ch_len), -1, dtype=np.int32)
    wtgt_all = np.full((num_ch, max_wins_ch), -1, dtype=np.int16)
    nw_ch    = np.zeros(num_ch, dtype=np.int32)

    for ci in range(num_ch):
        u8   = u8_all[ci]
        demo = demo_all[ci]
        wid  = wid_all[ci]
        wtgt = wtgt_all[ci]
        t, wc = 0, 0
        fs = ch_facts[ci]
        prev_fs = [x for prev in ch_facts[:ci] for x in prev]

        def emit_prose(n: int):
            nonlocal t, p_pos
            nw = min(n, ch_len - t)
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
            if t + len(kb) + gap + 1 > ch_len:
                emit_prose(ch_len - t); return
            for b in kb: u8[t] = b; t += 1
            t += gap
            u8[t] = ord(val); demo[t] = char_to_port96(val); t += 1

        def emit_q(key: str, val: str, resp: int = 5):
            nonlocal t, wc
            kb = key.encode("ascii")
            if wc >= max_wins_ch or t + 1 + len(kb) + 1 + resp > ch_len:
                emit_prose(ch_len - t); return
            u8[t] = ord("?"); t += 1
            for b in kb: u8[t] = b; t += 1
            t += 1
            wid[t:t+resp] = wc
            wtgt[wc] = char_to_port96(val)
            wc += 1; t += resp

        for k, v in fs:
            emit_fact(k, v); emit_prose(int(rng.integers(6, 12)))

        while t < ch_len - 20 and wc < max_wins_ch:
            emit_prose(int(rng.integers(8, 16)))
            r = float(rng.random())
            if r < 0.36:
                k, v = fs[int(rng.integers(0, len(fs)))]
                emit_fact(k, v)
            elif r < 0.44 and prev_fs:
                k, v = prev_fs[int(rng.integers(0, len(prev_fs)))]
                emit_fact(k, v)
            elif r < 0.88 or not prev_fs:
                k, v = fs[int(rng.integers(0, len(fs)))]
                emit_q(k, v, 5)
            else:
                k, v = prev_fs[int(rng.integers(0, len(prev_fs)))]
                emit_q(k, v, 5)
        emit_prose(ch_len - t)
        nw_ch[ci] = wc

    return (
        np.ascontiguousarray(u8_all),
        np.ascontiguousarray(demo_all),
        np.ascontiguousarray(wid_all),
        np.ascontiguousarray(wtgt_all),
        max_wins_ch,
        np.ascontiguousarray(nw_ch),
    )


def run_ift10b():
    t_all = time.time()
    lib = bind_10b(compile_ift10_lib())
    prose = load_clean_prose()

    st_4c = build_4char_ascii96_stream(prose, T=56000, seed=20261011)
    ch_stream = build_continual_m96_chapters(prose, num_ch=5, ch_len=25000, seed=20261012)

    out_path = RES_DIR / "ift10b_4char_nvme262k.json"
    results = {
        "meta": {
            "seeds": SEEDS,
            "n_rungs_4char": N_RUNGS_4C,
            "nvme_262k_chapters": 5,
            "nvme_262k_ch_len": 25000,
            "nvme_262k_total_bytes": 125000,
            "num_threads": NUM_THREADS,
            "m_ports": 96,
            "l3_blind_chance": 1.0 / (96.0 ** 3),
            "l4_blind_chance": 1.0 / (96.0 ** 4),
        },
        "part1_4char_s1": {"per_seed": {}, "summary": {}},
        "part1_4char_s3": {"per_seed": {}, "summary": {}},
        "part2_nvme_262k_s3": {"per_seed": {}, "summary": {}},
        "saved_demo_brain": None,
    }

    def save_now():
        out_path.write_text(json.dumps(results, indent=2) + "\n")

    def get_dna(fam: str, stage_tag: str, sd: int):
        p = DNA_DIR / f"{fam}_dend_armC_{stage_tag}_seed{sd}_H16.bin"
        return load_dna_info(p)

    # ------------------------------------------------------------------
    # PART 1: 3-Char & Unseen 4-Char ASCII Words (s1 & s3, 3 seeds, 4k->65k)
    # ------------------------------------------------------------------
    u8, demo, wid, wtgt, wlen, wcat, wc = st_4c
    best_v22_16k = {"score": -1.0, "stage": None, "seed": None}
    for stage_tag, bucket in (("s1", "part1_4char_s1"), ("s3", "part1_4char_s3")):
        print(f"\n=== [IFT-10B Part 1 ({stage_tag})] M=96 L=1..4 ASCII Words (0 spinal writeback, 3 seeds, 4k->65k) ===", flush=True)
        for fam in ("v16", "v22"):
            results[bucket]["per_seed"][fam] = {}
            results[bucket]["summary"][fam] = {}
            for N in N_RUNGS_4C:
                nk = f"N{N}"
                results[bucket]["per_seed"][fam][nk] = {}
                rows = []
                for sd in SEEDS:
                    arr, h, ud = get_dna(fam, stage_tag, sd)
                    m = Ascii4CharMetrics10()
                    rc = lib.ift10_run_4char_ascii96(
                        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, N,
                        ctypes.c_uint64(660000 + sd), NUM_THREADS,
                        len(u8),
                        u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                        wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                        wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        wc, None, ctypes.byref(m),
                    )
                    assert rc == 0
                    rec = {
                        "acc_l1": round(float(m.acc_l1), 6),
                        "acc_l2": round(float(m.acc_l2), 6),
                        "acc_l3": round(float(m.acc_l3), 6),
                        "acc_l4": round(float(m.acc_l4), 6),
                        "late_acc_l3": round(float(m.late_acc_l3), 6),
                        "late_acc_l4": round(float(m.late_acc_l4), 6),
                        "acc_l4_p2": round(float(m.acc_l4_p2), 6),
                        "acc_l4_p3": round(float(m.acc_l4_p3), 6),
                        "l3_x_chance": round(float(m.acc_l3) * (96.0 ** 3), 2),
                        "l4_x_chance": round(float(m.acc_l4) * (96.0 ** 4), 2),
                        "late_l4_x_chance": round(float(m.late_acc_l4) * (96.0 ** 4), 2),
                        "unknown_silence": round(float(m.unknown_silence), 6),
                        "prose_silence": round(float(m.prose_silence), 6),
                        "mean_active_hid": round(float(m.mean_active_hid), 3),
                        "g_inh_final": round(float(m.g_inh_final), 4),
                        "w_sat_127_pct": round(float(m.w_sat_127_pct), 4),
                        "bytes_per_sec": round(float(m.bytes_per_sec), 1),
                        "l3_ok": int(m.l3_ok), "l3_tot": int(m.l3_tot),
                        "l4_ok": int(m.l4_ok), "l4_tot": int(m.l4_tot),
                        "late_l4_ok": int(m.late_l4_ok), "late_l4_tot": int(m.late_l4_tot),
                        "repro_total": int(m.repro_total),
                    }
                    results[bucket]["per_seed"][fam][nk][str(sd)] = rec
                    rows.append(rec)
                    if fam == "v22" and N == 16384:
                        sc = rec["acc_l4"] * 10.0 + rec["acc_l3"] * 3.0 + rec["acc_l2"] + rec["acc_l1"] * 0.5
                        if sc > best_v22_16k["score"]:
                            best_v22_16k = {"score": sc, "stage": stage_tag, "seed": sd}
                    print(
                        f"  [4C-{stage_tag} {fam} K={ud} N={N:5d} s={sd}] L1={100*rec['acc_l1']:5.1f}% "
                        f"L2={100*rec['acc_l2']:5.1f}% L3={100*rec['acc_l3']:5.1f}% "
                        f"L4={100*rec['acc_l4']:5.2f}% (late={100*rec['late_acc_l4']:5.2f}%, {rec['l4_x_chance']:9.0f}x) "
                        f"| actH={rec['mean_active_hid']:5.1f} {rec['bytes_per_sec']:7.0f} B/s",
                        flush=True,
                    )
                results[bucket]["summary"][fam][nk] = {
                    k: stats_mean_se([r[k] for r in rows])
                    for k in ("acc_l1", "acc_l2", "acc_l3", "acc_l4", "late_acc_l3", "late_acc_l4",
                              "acc_l4_p2", "acc_l4_p3", "l3_x_chance", "l4_x_chance", "late_l4_x_chance",
                              "unknown_silence", "prose_silence", "mean_active_hid", "repro_total")
                }
                save_now()

    # Save compact N=16,384 v22 adult checkpoint for talk_to_brain_v10.py (outside git!)
    demo_brain_path = BRAIN_DIR / "adult_ift10_v22_ascii96_N16384.brain"
    st_b = best_v22_16k["stage"] or "s1"
    sd_b = best_v22_16k["seed"] or 101
    arr_b, h_b, ud_b = get_dna("v22", st_b, sd_b)
    m_b = Ascii4CharMetrics10()
    rc_b = lib.ift10_run_4char_ascii96(
        arr_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h_b, h_b, ud_b, 16384,
        ctypes.c_uint64(660000 + sd_b), NUM_THREADS,
        len(u8),
        u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wc, str(demo_brain_path).encode("utf-8"), ctypes.byref(m_b),
    )
    assert rc_b == 0 and demo_brain_path.exists()
    results["saved_demo_brain"] = {
        "filename": demo_brain_path.name,
        "dna": f"v22_dend_armC_{st_b}_seed{sd_b}_H16.bin",
        "N_total": 16384,
        "U_dim": 4,
        "size_mb": round(demo_brain_path.stat().st_size / (1024.0 * 1024.0), 2),
        "acc_l1": round(float(m_b.acc_l1), 6),
        "acc_l2": round(float(m_b.acc_l2), 6),
        "acc_l3": round(float(m_b.acc_l3), 6),
        "acc_l4": round(float(m_b.acc_l4), 6),
        "late_acc_l4": round(float(m_b.late_acc_l4), 6),
    }
    print(f"  [Saved Persistent v22 Demo Brain] {demo_brain_path.name} ({results['saved_demo_brain']['size_mb']} MiB) "
          f"DNA={results['saved_demo_brain']['dna']} L1={100*m_b.acc_l1:.1f}% L3={100*m_b.acc_l3:.1f}% L4={100*m_b.acc_l4:.2f}%", flush=True)
    save_now()

    # ------------------------------------------------------------------
    # PART 2: Full N=262,144 (1.00 GiB NVMe) 3-Seed 125k-Byte Continual Learning & actH Stability
    # ------------------------------------------------------------------
    print("\n=== [IFT-10B Part 2] N=262,144 (1.00 GiB NVMe) 3-Seed 125k-Byte M=96 Continual Learning & actH Stability ===", flush=True)
    u8_all, demo_all, wid_all, wtgt_all, max_wins_ch, nw_ch = ch_stream
    num_ch, ch_len = u8_all.shape
    for fam in ("v16", "v22"):
        results["part2_nvme_262k_s3"]["per_seed"][fam] = {}
        seed_summaries = []
        for sd in SEEDS:
            arr, h, ud = get_dna(fam, "s3", sd)
            nvme_tmp = Path(f"/tmp/ift10b_{fam}_s3_seed{sd}_262k.bin")
            if nvme_tmp.exists():
                nvme_tmp.unlink()
            out_ch = (ChapterM96Metrics10 * num_ch)()
            rc = lib.ift10_run_continual_m96_262k(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, 262144,
                ctypes.c_uint64(550000 + sd), NUM_THREADS,
                str(nvme_tmp).encode("utf-8"), num_ch, ch_len,
                u8_all.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                demo_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wid_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                wtgt_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                max_wins_ch,
                nw_ch.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_ch,
            )
            if nvme_tmp.exists():
                nvme_tmp.unlink()
            assert rc == 0
            chs = []
            for ci in range(num_ch):
                c = out_ch[ci]
                chs.append({
                    "ch": int(c.ch),
                    "acc_1hop": round(float(c.acc_1hop), 6),
                    "q1_ok": int(c.q1_ok), "q1_tot": int(c.q1_tot),
                    "prose_silence": round(float(c.prose_silence), 6),
                    "mean_active_hid": round(float(c.mean_active_hid), 3),
                    "g_inh_end": round(float(c.g_inh_end), 4),
                    "w_sat_127_pct": round(float(c.w_sat_127_pct), 4),
                    "repro_ch": int(c.repro_ch),
                    "resusc_ch": int(c.resusc_ch),
                    "bytes_per_sec": round(float(c.bytes_per_sec), 1),
                })
            mean_acc = sum(c["acc_1hop"] for c in chs) / num_ch
            ch5_acc  = chs[-1]["acc_1hop"]
            act_ch1  = chs[0]["mean_active_hid"]
            act_ch5  = chs[-1]["mean_active_hid"]
            act_ratio = act_ch5 / max(1e-6, act_ch1)
            tot_repro = sum(c["repro_ch"] for c in chs)
            mean_bps  = sum(c["bytes_per_sec"] for c in chs) / num_ch
            srec = {
                "chapters": chs,
                "mean_acc_1hop": round(mean_acc, 6),
                "ch1_acc_1hop": round(chs[0]["acc_1hop"], 6),
                "ch5_acc_1hop": round(ch5_acc, 6),
                "actH_ch1": round(act_ch1, 3),
                "actH_ch5": round(act_ch5, 3),
                "actH_ratio_ch5_ch1": round(act_ratio, 4),
                "w_sat_127_end_pct": chs[-1]["w_sat_127_pct"],
                "repro_total": tot_repro,
                "mean_bytes_per_sec": round(mean_bps, 1),
            }
            results["part2_nvme_262k_s3"]["per_seed"][fam][str(sd)] = srec
            seed_summaries.append(srec)
            print(
                f"  [NVMe-262k {fam} K={ud} s={sd}] mean1H={100*mean_acc:5.1f}% (Ch1={100*chs[0]['acc_1hop']:5.1f}% -> Ch5={100*ch5_acc:5.1f}%) "
                f"| actH: {act_ch1:5.1f} -> {act_ch5:5.1f} (ratio={act_ratio:.2f}x) "
                f"| repro={tot_repro:3d} w127={chs[-1]['w_sat_127_pct']:.3f}% {mean_bps:6.0f} B/s",
                flush=True,
            )
            save_now()
        results["part2_nvme_262k_s3"]["summary"][fam] = {
            k: stats_mean_se([r[k] for r in seed_summaries])
            for k in ("mean_acc_1hop", "ch1_acc_1hop", "ch5_acc_1hop",
                      "actH_ch1", "actH_ch5", "actH_ratio_ch5_ch1",
                      "w_sat_127_end_pct", "repro_total", "mean_bytes_per_sec")
        }
        # Also per-chapter mean +- SE for plotting
        results["part2_nvme_262k_s3"]["summary"][fam]["by_chapter"] = [
            {
                "ch": ci + 1,
                "bytes": (ci + 1) * ch_len,
                "acc_1hop": stats_mean_se([r["chapters"][ci]["acc_1hop"] for r in seed_summaries]),
                "mean_active_hid": stats_mean_se([r["chapters"][ci]["mean_active_hid"] for r in seed_summaries]),
                "g_inh_end": stats_mean_se([r["chapters"][ci]["g_inh_end"] for r in seed_summaries]),
            }
            for ci in range(num_ch)
        ]
        save_now()

    results["meta"]["wall_sec"] = round(time.time() - t_all, 2)
    save_now()
    print(f"\n[IFT-10B COMPLETE] Saved {out_path} in {results['meta']['wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    run_ift10b()
