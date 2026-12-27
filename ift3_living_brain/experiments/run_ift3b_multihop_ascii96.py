#!/usr/bin/env python3
"""
Starship IFT-3B: Zero-Retrain M = 8 -> 42 -> 96 Printable-ASCII Multi-Hop (1/2/3-Hop)
                 Transitive Deduction & Live `/teach` Transitive Chains (Frozen v14 DNA)
========================================================================================
STRICTLY CPU + NVMe ONLY (OMP_NUM_THREADS=16, CUDA_VISIBLE_DEVICES="").
STRICTLY ZERO DNA EVOLUTION / ZERO DNA EDITS!

Tests unmodified frozen StreamLM v14 (1,992 B, originally evolved ONLY on M=8 @#$%&*+=):
  1. Port-Count Invariance Multi-Hop Sweep (M = 8 -> 42 -> 96) at N = 4,096 int8_nearest
     comparing v14_s3_seed303, v14_s3_seed101, and v13_s3_seed303 (zero retraining!),
     plus N = 16,384 int8_nearest M = 96 scaling check!
  2. Compact 2-byte ASCII keys (exact v14 cadence: Au->G, >M1 Au, >O1 M1)
     VS Longer Human-Readable Words (Au->G, >Metal1 Au, >Ore1 Metal1) — honest Max-Q comparison!
  3. Cultivate persistent adult_v14_multihop_ascii96.brain (N = 4,096 int8_nearest, M = 96
     full printable ASCII, 1.04% random chance) from W_0 = 0, reload from disk, audit
     1-hop / 2-hop / 3-hop accuracy & unseen silence.
  4. Live `/teach` Transitive Deduction Audit:
     - Teach unseen base rules (/teach X=7, /teach X1=7, ...)
     - Teach PURE pointers (/teach >Y X, /teach >Y1 X1, /teach >Z1 Y1) — NEVER showing Y=7 or Z1=7!
     - Query Y?, Y1?, Z1? (10-tick silent flow, plasticity=0) and report exact raw results honestly!
"""
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
IFT3_DIR  = REPO_ROOT / "ift3_living_brain"
IFT2_DIR  = REPO_ROOT / "ift2_living_brain"
DNA_DIR   = IFT3_DIR / "dna"
RES_DIR   = IFT3_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

BRAIN_DIR = Path(os.environ.get("IFT3_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

SO_DIR = Path("/tmp/ift3_so")
SO_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from data.language_streams import WikiCorpus

TABLE_8  = "@#$%&*+="
TABLE_42 = "0123456789abcdefghijklmnopqrstuvwxyz+-=? \n"

CAT_1HOP = 0
CAT_2HOP = 3
CAT_3HOP = 8


def char_to_port_idx(ch: str, M: int) -> int:
    u = ord(ch)
    if M == 8:
        return TABLE_8.find(ch)
    if M == 42:
        c = ch.lower()
        return TABLE_42.find(c)
    if M == 96:
        if 32 <= u <= 126:
            return u - 32
        if u == 10:
            return 95
    return -1


class MultiHopPortMetrics(ctypes.Structure):
    _fields_ = [
        ("acc_1hop", ctypes.c_float), ("acc_2hop", ctypes.c_float), ("acc_3hop", ctypes.c_float),
        ("late_acc_1hop", ctypes.c_float), ("late_acc_2hop", ctypes.c_float), ("late_acc_3hop", ctypes.c_float),
        ("spoken_prec_1hop", ctypes.c_float), ("spoken_prec_2hop", ctypes.c_float), ("spoken_prec_3hop", ctypes.c_float),
        ("prose_silence", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("s2_consol_pct", ctypes.c_float),
        ("g_inh_final", ctypes.c_float), ("mean_active_hid", ctypes.c_float),
        ("bytes_per_sec", ctypes.c_float), ("wall_sec", ctypes.c_float),
        ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int), ("q1_spk", ctypes.c_int),
        ("q2_tot", ctypes.c_int), ("q2_ok", ctypes.c_int), ("q2_spk", ctypes.c_int),
        ("q3_tot", ctypes.c_int), ("q3_ok", ctypes.c_int), ("q3_spk", ctypes.c_int),
        ("repro_total", ctypes.c_int), ("resusc_total", ctypes.c_int),
    ]


def compile_ift3b_lib() -> ctypes.CDLL:
    src  = IFT3_DIR / "engine" / "ift3b_multihop_ascii96.cpp"
    hdr1 = IFT3_DIR / "core" / "port_invariant_v14_ascii.hpp"
    hdr2 = IFT3_DIR / "core" / "nvme_living_brain_ift3.hpp"
    so   = SO_DIR / "libift3b_multihop_ascii96.so"
    newest = max(src.stat().st_mtime, hdr1.stat().st_mtime, hdr2.stat().st_mtime)
    if not so.exists() or so.stat().st_mtime < newest:
        cmd = [
            "g++", "-O3", "-march=native", "-ffp-contract=off", "-fopenmp",
            "-shared", "-fPIC", "-std=c++17", str(src), "-o", str(so),
        ]
        print("[build]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so))
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p  = ctypes.POINTER(ctypes.c_uint8)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.ift3b_run_multihop_port_stream.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint64,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(MultiHopPortMetrics),
    ]
    lib.ift3b_run_multihop_port_stream.restype = ctypes.c_int
    lib.ift3p_brain_load.argtypes = [ctypes.c_char_p]
    lib.ift3p_brain_load.restype  = ctypes.c_void_p
    lib.ift3p_brain_free.argtypes = [ctypes.c_void_p]
    lib.ift3p_brain_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.ift3p_brain_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.ift3p_brain_save.restype  = ctypes.c_int
    lib.ift3p_brain_query.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.ift3p_brain_query.restype = ctypes.c_int
    lib.ift3p_brain_teach_base.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_uint8, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.POINTER(ctypes.c_float),
    ]
    lib.ift3p_brain_teach_base.restype = ctypes.c_int
    lib.ift3p_brain_teach_pointer.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
    ]
    return lib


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
    for ch in b"?>@#$%&*+=":
        arr[arr == ch] = ord(" ")
    return arr


def build_multihop_ascii_stream(prose: np.ndarray, base_rules: list, ptr2_rules: list, ptr3_rules: list,
                                M: int, T: int, seed: int = 20260314):
    """
    Build exact StreamLM v14 multi-hop stream with clean port-invariant separation:
      - Background prose, base key bytes, pointer rules (> ptr dst), and queries (? key)
        excite ONLY Cochlea [0..47] (demo_idx = -1).
      - ONLY the vocal demonstration target character `C` in a base rule excites Motor-Echo
        `demo_idx = char_to_port_idx(C, M)`!
    """
    rng = np.random.default_rng(seed)
    n_prose = len(prose)
    p_pos = int(rng.integers(0, max(1, n_prose - 2000)))

    u8   = np.zeros(T, dtype=np.uint8)
    demo = np.full(T, -1, dtype=np.int16)
    wid  = np.full(T, -1, dtype=np.int32)
    max_wins = T // 10
    wtgt = np.full(max_wins, -1, dtype=np.int16)
    wcat = np.zeros(max_wins, dtype=np.uint8)

    base_map = {k: v for k, v in base_rules}
    p2_map   = {p: d for p, d in ptr2_rules}

    t = 0
    wc = 0

    def emit_prose(n: int):
        nonlocal t, p_pos
        nw = min(n, T - t)
        if nw <= 0:
            return
        if p_pos + nw <= n_prose:
            u8[t:t+nw] = prose[p_pos:p_pos+nw]
            p_pos += nw
        else:
            k1 = n_prose - p_pos
            u8[t:t+k1] = prose[p_pos:]
            rem = nw - k1
            u8[t+k1:t+nw] = prose[:rem]
            p_pos = rem
        t += nw

    def emit_base(key: str, val: str):
        nonlocal t
        kb = key.encode("ascii")
        gap = int(rng.integers(1, 3))
        if t + len(kb) + gap + 1 > T:
            emit_prose(T - t); return
        for b in kb:
            u8[t] = b; t += 1
        for _ in range(gap):
            u8[t] = 0; t += 1
        u8[t] = ord(val)
        demo[t] = char_to_port_idx(val, M)
        t += 1

    def emit_ptr(ptr_k: str, dst_k: str):
        nonlocal t
        pb = ptr_k.encode("ascii")
        db = dst_k.encode("ascii")
        if t + 4 + len(pb) + len(db) > T:
            emit_prose(T - t); return
        u8[t] = ord(">"); t += 1
        u8[t] = 0; t += 1
        for b in pb: u8[t] = b; t += 1
        u8[t] = 0; t += 1
        for b in db: u8[t] = b; t += 1
        u8[t] = 0; t += 1

    def emit_query(key: str, val: str, cat: int, resp: int):
        nonlocal t, wc
        kb = key.encode("ascii")
        if wc >= max_wins or t + 2 + len(kb) + resp > T:
            emit_prose(T - t); return
        u8[t] = ord("?"); t += 1
        for b in kb: u8[t] = b; t += 1
        u8[t] = 0; t += 1
        wid[t:t+resp] = wc
        u8[t:t+resp] = 0
        wtgt[wc] = char_to_port_idx(val, M)
        wcat[wc] = cat
        wc += 1
        t += resp

    # Bootstrap all base rules, then 2-hop pointers, then 3-hop pointers
    for k, v in base_rules:
        emit_base(k, v); emit_prose(int(rng.integers(8, 16)))
    for p, d in ptr2_rules:
        emit_ptr(p, d); emit_prose(int(rng.integers(8, 14)))
    for p, d in ptr3_rules:
        emit_ptr(p, d); emit_prose(int(rng.integers(8, 14)))

    while t < T - 28 and wc < max_wins:
        emit_prose(int(rng.integers(10, 22)))
        r = float(rng.random())
        if r < 0.28:
            k, v = base_rules[int(rng.integers(0, len(base_rules)))]
            emit_base(k, v)
        elif r < 0.40 and ptr2_rules:
            p, d = ptr2_rules[int(rng.integers(0, len(ptr2_rules)))]
            emit_ptr(p, d)
        elif r < 0.50 and ptr3_rules:
            p, d = ptr3_rules[int(rng.integers(0, len(ptr3_rules)))]
            emit_ptr(p, d)
        elif r < 0.72:
            k, v = base_rules[int(rng.integers(0, len(base_rules)))]
            emit_query(k, v, CAT_1HOP, 4)
        elif r < 0.87 and ptr2_rules:
            p, d = ptr2_rules[int(rng.integers(0, len(ptr2_rules)))]
            emit_query(p, base_map[d], CAT_2HOP, 10)
        elif ptr3_rules:
            p3, p2 = ptr3_rules[int(rng.integers(0, len(ptr3_rules)))]
            emit_query(p3, base_map[p2_map[p2]], CAT_3HOP, 10)
        else:
            k, v = base_rules[int(rng.integers(0, len(base_rules)))]
            emit_query(k, v, CAT_1HOP, 4)

    emit_prose(T - t)
    return u8, demo, wid, wtgt[:wc].copy(), wcat[:wc].copy(), wc


def metrics_to_dict(m: MultiHopPortMetrics, M: int) -> dict:
    chance = 1.0 / float(M)
    return {
        "M_ports": M,
        "random_chance": round(chance, 5),
        "acc_1hop": round(float(m.acc_1hop), 5),
        "acc_2hop": round(float(m.acc_2hop), 5),
        "acc_3hop": round(float(m.acc_3hop), 5),
        "late_acc_1hop": round(float(m.late_acc_1hop), 5),
        "late_acc_2hop": round(float(m.late_acc_2hop), 5),
        "late_acc_3hop": round(float(m.late_acc_3hop), 5),
        "late_2hop_vs_chance_x": round(float(m.late_acc_2hop) / chance, 2),
        "late_3hop_vs_chance_x": round(float(m.late_acc_3hop) / chance, 2),
        "spoken_prec_1hop": round(float(m.spoken_prec_1hop), 5),
        "spoken_prec_2hop": round(float(m.spoken_prec_2hop), 5),
        "spoken_prec_3hop": round(float(m.spoken_prec_3hop), 5),
        "prose_silence": round(float(m.prose_silence), 5),
        "w_sat_127_pct": round(float(m.w_sat_127_pct), 5),
        "s2_consol_pct": round(float(m.s2_consol_pct), 5),
        "g_inh_final": round(float(m.g_inh_final), 4),
        "mean_active_hid": round(float(m.mean_active_hid), 3),
        "bytes_per_sec": round(float(m.bytes_per_sec), 1),
        "wall_sec": round(float(m.wall_sec), 2),
        "q1_tot": int(m.q1_tot), "q1_ok": int(m.q1_ok), "q1_spk": int(m.q1_spk),
        "q2_tot": int(m.q2_tot), "q2_ok": int(m.q2_ok), "q2_spk": int(m.q2_spk),
        "q3_tot": int(m.q3_tot), "q3_ok": int(m.q3_ok), "q3_spk": int(m.q3_spk),
        "repro_total": int(m.repro_total),
        "resusc_total": int(m.resusc_total),
    }


def query_brain(lib, handle, key: str, resp_ticks: int = 10):
    buf = ctypes.create_string_buffer(32)
    pv = ctypes.c_float(0.0)
    lat = ctypes.c_int(-1)
    kb = key.encode("ascii")
    lib.ift3p_brain_query(handle, kb, len(kb), resp_ticks, 0, 1, buf, ctypes.byref(pv), ctypes.byref(lat))
    return buf.value.decode("ascii", errors="ignore"), round(float(pv.value), 4), int(lat.value)


def main():
    t0 = time.time()
    lib = compile_ift3b_lib()
    prose = load_clean_prose()

    out = {
        "stage": "IFT-3B_ZeroRetrain_PortInvariant_M96_MultiHop_ASCII",
        "zero_dna_evolution": True,
        "port_invariance_sweep": {},
        "key_length_ablation_m96": {},
        "adult_multihop_ascii96": {},
        "live_teach_transitive_audit": {},
    }

    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p  = ctypes.POINTER(ctypes.c_uint8)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    def run_stream(dna_path: Path, dna_ver: int, n_max: int, M: int,
                   base_r, p2_r, p3_r, T: int, seed: int, save_path=None):
        dna = np.fromfile(dna_path, dtype=np.float32)
        u8, demo, wid, wtgt, wcat, wc = build_multihop_ascii_stream(prose, base_r, p2_r, p3_r, M, T, seed)
        m = MultiHopPortMetrics()
        sp = str(save_path).encode("utf-8") if save_path else None
        ok = lib.ift3b_run_multihop_port_stream(
            dna.ctypes.data_as(f32_p), dna_ver, 16, 16,
            n_max, M, ctypes.c_float(0.04), ctypes.c_uint64(seed),
            T, u8.ctypes.data_as(u8_p), demo.ctypes.data_as(i16_p),
            wid.ctypes.data_as(i32_p), wtgt.ctypes.data_as(i16_p), wcat.ctypes.data_as(u8_p),
            wc, sp, ctypes.byref(m),
        )
        assert ok == 1
        return metrics_to_dict(m, M)

    # -------------------------------------------------------------------------
    # Part 1: Zero-Retrain Multi-Hop Port-Count Invariance Sweep (M = 8 -> 42 -> 96)
    #         Using clean unique-prefix printable-ASCII 2-byte entities in lowercase prose
    #         (eliminates shared-prefix M1..M4 & English-prose cochlear collisions!)
    # -------------------------------------------------------------------------
    print("=== [Part 1] Zero-Retrain Multi-Hop Port-Count Invariance (M = 8 -> 42 -> 96) ===", flush=True)
    prose_lower = np.frombuffer(bytes(prose).lower(), dtype=np.uint8).copy()
    for ch in b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ[]{}~^|_":
        prose_lower[prose_lower == ch] = ord(" ")

    base_8  = [("AU", "@"), ("FE", "#"), ("CU", "$"), ("NA", "%"),
               ("HE", "&"), ("ZN", "*"), ("12", "+"), ("34", "=")]
    base_42 = [("AU", "g"), ("FE", "i"), ("CU", "c"), ("NA", "n"),
               ("HE", "h"), ("ZN", "z"), ("12", "3"), ("34", "7")]
    base_96 = [("AU", "G"), ("FE", "I"), ("CU", "C"), ("NA", "N"),
               ("HE", "H"), ("ZN", "Z"), ("12", "3"), ("34", "7")]
    ptr2_u  = [("KM", "AU"), ("LP", "FE"), ("BQ", "CU"), ("TW", "NA"),
               ("DX", "HE"), ("RY", "ZN"), ("JV", "12"), ("PS", "34")]
    ptr3_u  = [("58", "KM"), ("69", "LP"), ("70", "BQ"), ("81", "TW"),
               ("92", "DX"), ("43", "RY")]

    def run_stream_with_prose(pr_arr, dna_path: Path, dna_ver: int, n_max: int, M: int,
                              base_r, p2_r, p3_r, T: int, seed: int, ca_cut: float = 0.04, save_path=None):
        dna = np.fromfile(dna_path, dtype=np.float32)
        u8, demo, wid, wtgt, wcat, wc = build_multihop_ascii_stream(pr_arr, base_r, p2_r, p3_r, M, T, seed)
        m = MultiHopPortMetrics()
        sp = str(save_path).encode("utf-8") if save_path else None
        ok = lib.ift3b_run_multihop_port_stream(
            dna.ctypes.data_as(f32_p), dna_ver, 16, 16,
            n_max, M, ctypes.c_float(ca_cut), ctypes.c_uint64(seed),
            T, u8.ctypes.data_as(u8_p), demo.ctypes.data_as(i16_p),
            wid.ctypes.data_as(i32_p), wtgt.ctypes.data_as(i16_p), wcat.ctypes.data_as(u8_p),
            wc, sp, ctypes.byref(m),
        )
        assert ok == 1
        return metrics_to_dict(m, M)

    sweep_dnas = [
        ("v14_s3_seed303", DNA_DIR / "v14_dend_armC_s3_seed303_H16.bin", 14),
        ("v14_s3_seed101", DNA_DIR / "v14_dend_armC_s3_seed101_H16.bin", 14),
        ("v13_s3_seed303", IFT2_DIR / "dna" / "v13_dend_armC_s3_seed303_H16.bin", 13),
    ]
    for dname, dpath, dver in sweep_dnas:
        out["port_invariance_sweep"][dname] = {}
        for M, br in ((8, base_8), (42, base_42), (96, base_96)):
            res = run_stream_with_prose(prose_lower, dpath, dver, 4096, M, br, ptr2_u, ptr3_u, T=30000, seed=314159)
            out["port_invariance_sweep"][dname][f"M{M}"] = res
            print(f"  {dname:15s} M={M:2d} (N=4096): "
                  f"late 1h={100*res['late_acc_1hop']:5.1f}% | 2h={100*res['late_acc_2hop']:5.1f}% ({res['late_2hop_vs_chance_x']:4.1f}x) | "
                  f"3h={100*res['late_acc_3hop']:5.1f}% ({res['late_3hop_vs_chance_x']:4.1f}x) | "
                  f"sil={100*res['prose_silence']:5.1f}% | w127={res['w_sat_127_pct']:.3f}% | {res['bytes_per_sec']:.0f} B/s", flush=True)

    # Select best multi-hop v14 DNA at M = 96
    best_v14_name = max(
        ("v14_s3_seed303", "v14_s3_seed101"),
        key=lambda k: (out["port_invariance_sweep"][k]["M96"]["late_acc_2hop"]
                       + out["port_invariance_sweep"][k]["M96"]["late_acc_3hop"]
                       + 0.3 * out["port_invariance_sweep"][k]["M96"]["late_acc_1hop"]),
    )
    best_v14_path = DNA_DIR / (f"v14_dend_armC_s3_{best_v14_name.split('_')[-1]}_H16.bin")
    print(f"\n  Selected best M=96 multi-hop v14 DNA: {best_v14_name} ({best_v14_path.name})", flush=True)

    res_16k = run_stream_with_prose(prose_lower, best_v14_path, 14, 16384, 96, base_96, ptr2_u, ptr3_u, T=25000, seed=314159)
    out["port_invariance_sweep"][f"{best_v14_name}_N16384_M96"] = res_16k
    print(f"  {best_v14_name:15s} M=96 (N=16384): "
          f"late 1h={100*res_16k['late_acc_1hop']:5.1f}% | 2h={100*res_16k['late_acc_2hop']:5.1f}% ({res_16k['late_2hop_vs_chance_x']:4.1f}x) | "
          f"3h={100*res_16k['late_acc_3hop']:5.1f}% ({res_16k['late_3hop_vs_chance_x']:4.1f}x) | "
          f"w127={res_16k['w_sat_127_pct']:.3f}% | {res_16k['bytes_per_sec']:.0f} B/s", flush=True)

    # -------------------------------------------------------------------------
    # Part 2: Lexical Collision & Key-Length Honesty Ablation at M = 96
    # -------------------------------------------------------------------------
    print("\n=== [Part 2] Lexical Collision & Key-Length Ablation at M = 96 ===", flush=True)
    base_col  = [("Au", "G"), ("Fe", "I"), ("Cu", "C"), ("Na", "N"),
                 ("He", "H"), ("Zn", "Z"), ("12", "3"), ("34", "7")]
    ptr2_col  = [("M1", "Au"), ("M2", "Fe"), ("M3", "Cu"), ("M4", "Na"),
                 ("S1", "He"), ("G1", "Zn"), ("A1", "12"), ("A2", "34")]
    ptr3_col  = [("O1", "M1"), ("O2", "M2"), ("O3", "M3"), ("O4", "M4"),
                 ("Q1", "S1"), ("R1", "G1")]
    res_col = run_stream_with_prose(prose, best_v14_path, 14, 4096, 96, base_col, ptr2_col, ptr3_col, T=30000, seed=314159)

    base_long = [("Au", "G"), ("Fe", "I"), ("Cu", "C"), ("Na", "N"),
                 ("He", "H"), ("1+2", "3"), ("3+4", "7"), ("H2O", "W")]
    ptr2_long = [("Metal1", "Au"), ("Metal2", "Fe"), ("Metal3", "Cu"), ("Salt1", "Na"),
                 ("Gas1", "He"), ("Sum1", "1+2"), ("Sum2", "3+4"), ("Liq1", "H2O")]
    ptr3_long = [("Ore1", "Metal1"), ("Ore2", "Metal2"), ("Ore3", "Metal3"), ("Sea1", "Salt1"),
                 ("Air1", "Gas1"), ("Tot1", "Sum1")]
    res_long = run_stream_with_prose(prose, best_v14_path, 14, 4096, 96, base_long, ptr2_long, ptr3_long, T=30000, seed=314159)

    out["key_length_ablation_m96"] = {
        "dna": best_v14_path.name,
        "unique_2byte_keys_clean": out["port_invariance_sweep"][best_v14_name]["M96"],
        "shared_prefix_prose_colliding_2byte": res_col,
        "multibyte_word_keys": res_long,
    }
    print(f"  Unique 2-byte ASCII (KM->AU->G):      late 1h={100*out['port_invariance_sweep'][best_v14_name]['M96']['late_acc_1hop']:5.1f}% | "
          f"2h={100*out['port_invariance_sweep'][best_v14_name]['M96']['late_acc_2hop']:5.1f}% | "
          f"3h={100*out['port_invariance_sweep'][best_v14_name]['M96']['late_acc_3hop']:5.1f}%", flush=True)
    print(f"  Colliding 2-byte ASCII (M1->Au->G):   late 1h={100*res_col['late_acc_1hop']:5.1f}% | "
          f"2h={100*res_col['late_acc_2hop']:5.1f}% | 3h={100*res_col['late_acc_3hop']:5.1f}%", flush=True)
    print(f"  Multi-byte words (Metal1->Au->G):     late 1h={100*res_long['late_acc_1hop']:5.1f}% | "
          f"2h={100*res_long['late_acc_2hop']:5.1f}% | 3h={100*res_long['late_acc_3hop']:5.1f}%", flush=True)

    # -------------------------------------------------------------------------
    # Part 3: Cultivate Persistent adult_v14_multihop_ascii96.brain (N=4096, M=96)
    # -------------------------------------------------------------------------
    adult_path = BRAIN_DIR / "adult_v14_multihop_ascii96.brain"
    print(f"\n=== [Part 3] Cultivating Persistent {adult_path.name} (N=4096 int8, M=96, 35k B) ===", flush=True)
    adult_base = list(base_96)
    adult_ptr2 = list(ptr2_u)
    adult_ptr3 = list(ptr3_u)
    cult_res = run_stream_with_prose(prose_lower, best_v14_path, 14, 4096, 96, adult_base, adult_ptr2, adult_ptr3,
                                     T=35000, seed=314159, ca_cut=0.04, save_path=adult_path)
    print(f"  Cultivation done ({cult_res['wall_sec']:.1f}s, {adult_path.stat().st_size/1e6:.1f} MB): "
          f"late 1h={100*cult_res['late_acc_1hop']:.1f}% | 2h={100*cult_res['late_acc_2hop']:.1f}% | "
          f"3h={100*cult_res['late_acc_3hop']:.1f}% | w127={cult_res['w_sat_127_pct']:.3f}%", flush=True)

    # Reload from disk and run frozen-connectome (plasticity=0) static audit
    h = lib.ift3p_brain_load(str(adult_path).encode("utf-8"))
    assert h, "Failed to reload adult_v14_multihop_ascii96.brain"

    base_map = dict(adult_base)
    p2_map   = dict(adult_ptr2)
    audit_1h, audit_2h, audit_3h, audit_unk = [], [], [], []
    for k, v in adult_base:
        got, pv, lat = query_brain(lib, h, k, resp_ticks=4)
        audit_1h.append({"key": k, "expected": v, "got": got, "ok": got == v, "peak_voc": pv, "lat": lat})
    for p, d in adult_ptr2:
        exp = base_map[d]
        got, pv, lat = query_brain(lib, h, p, resp_ticks=10)
        audit_2h.append({"ptr": p, "dst": d, "expected": exp, "got": got, "ok": got == exp, "peak_voc": pv, "lat": lat})
    for p3, p2 in adult_ptr3:
        exp = base_map[p2_map[p2]]
        got, pv, lat = query_brain(lib, h, p3, resp_ticks=10)
        audit_3h.append({"ptr3": p3, "ptr2": p2, "dst": p2_map[p2], "expected": exp, "got": got, "ok": got == exp, "peak_voc": pv, "lat": lat})
    for uk in ("KX", "VQ", "BZ", "JP", "YW", "DF"):
        got, pv, lat = query_brain(lib, h, uk, resp_ticks=10)
        audit_unk.append({"key": uk, "got": got, "silent": got == "", "peak_voc": pv})

    s1_ok = sum(1 for x in audit_1h if x["ok"])
    s2_ok = sum(1 for x in audit_2h if x["ok"])
    s3_ok = sum(1 for x in audit_3h if x["ok"])
    su_ok = sum(1 for x in audit_unk if x["silent"])
    print(f"  [Disk-Reload Frozen Audit] 1-hop={s1_ok}/{len(audit_1h)} ({100*s1_ok/len(audit_1h):.1f}%) | "
          f"2-hop={s2_ok}/{len(audit_2h)} ({100*s2_ok/len(audit_2h):.1f}%) | "
          f"3-hop={s3_ok}/{len(audit_3h)} ({100*s3_ok/len(audit_3h):.1f}%) | "
          f"Unseen silent={su_ok}/{len(audit_unk)}", flush=True)

    out["adult_multihop_ascii96"] = {
        "brain_file": adult_path.name,
        "file_size_mb": round(adult_path.stat().st_size / 1e6, 2),
        "dna_file": best_v14_path.name,
        "n_max": 4096, "M_ports": 96,
        "cultivation_metrics": cult_res,
        "static_reload_audit": {
            "acc_1hop": round(s1_ok / len(audit_1h), 5),
            "acc_2hop": round(s2_ok / len(audit_2h), 5),
            "acc_3hop": round(s3_ok / len(audit_3h), 5),
            "unseen_silence": round(su_ok / len(audit_unk), 5),
            "hop1_items": audit_1h,
            "hop2_items": audit_2h,
            "hop3_items": audit_3h,
            "unseen_items": audit_unk,
        },
    }

    # -------------------------------------------------------------------------
    # Part 4: Live Interactive `/teach` Transitive Deduction Audit
    #         Teach /teach X=7 (and X1=7...), then PURE /teach >Y X (NEVER Y=7!),
    #         then query Y? (10-tick silent flow, plasticity=0)!
    # -------------------------------------------------------------------------
    print("\n=== [Part 4] Live `/teach` Transitive Deduction Audit (Zero Direct Y=7 Exposure!) ===", flush=True)
    # Test 5 novel 2-byte transitive chains + 1 exact 1-byte chain (`X=7`, `>Y X` -> `Y?`)
    teach_chains = [
        {"base_k": "X",  "val": "7", "ptr2": "Y",  "ptr3": "Z",  "note": "1-byte user example"},
        {"base_k": "X1", "val": "7", "ptr2": "Y1", "ptr3": "Z1", "note": "2-byte chain 1"},
        {"base_k": "Q2", "val": "9", "ptr2": "P2", "ptr3": "T2", "note": "2-byte chain 2"},
        {"base_k": "W3", "val": "K", "ptr2": "V3", "ptr3": "U3", "note": "2-byte chain 3"},
        {"base_k": "J4", "val": "4", "ptr2": "K4", "ptr3": "L4", "note": "2-byte chain 4"},
        {"base_k": "B5", "val": "R", "ptr2": "D5", "ptr3": "F5", "note": "2-byte chain 5"},
    ]

    teach_results = []
    for ch in teach_chains:
        # Reload fresh clean adult brain for independent per-chain evaluation (also test sequential retention below)
        hc = lib.ift3p_brain_load(str(adult_path).encode("utf-8"))
        bk, val, p2, p3 = ch["base_k"], ch["val"], ch["ptr2"], ch["ptr3"]

        # Pre-check: brain should NOT already know ptr2 -> val
        pre_p2, pre_pv, _ = query_brain(lib, hc, p2, resp_ticks=10)

        # Step A: /teach base_k=val
        rounds = ctypes.c_int(0)
        rc_c = ctypes.create_string_buffer(4)
        pv = ctypes.c_float(0.0)
        ok_b = lib.ift3p_brain_teach_base(
            hc, bk.encode("ascii"), len(bk), ord(val), 12,
            ctypes.byref(rounds), rc_c, ctypes.byref(pv),
        )
        got_1h, pv_1h, lat_1h = query_brain(lib, hc, bk, resp_ticks=4)

        # Step B: PURE POINTER /teach >ptr2 base_k (ZERO mention of `val`!)
        lib.ift3p_brain_teach_pointer(hc, p2.encode("ascii"), len(p2), bk.encode("ascii"), len(bk), 6)
        got_2h, pv_2h, lat_2h = query_brain(lib, hc, p2, resp_ticks=10)

        # Step C: PURE 3-HOP POINTER /teach >ptr3 ptr2 (ZERO mention of `val`!)
        lib.ift3p_brain_teach_pointer(hc, p3.encode("ascii"), len(p3), p2.encode("ascii"), len(p2), 6)
        got_3h, pv_3h, lat_3h = query_brain(lib, hc, p3, resp_ticks=10)

        # Check preservation of prior learned 1-hop facts (first 6 adult base facts)
        prior_ok = sum(1 for k, v in adult_base[:6] if query_brain(lib, hc, k, resp_ticks=4)[0] == v)

        item = {
            "note": ch["note"],
            "chain": f"{p3} -> {p2} -> {bk} = {val}",
            "pre_ptr2_got": pre_p2,
            "teach_base_rounds": int(rounds.value),
            "hop1_got": got_1h, "hop1_ok": got_1h == val, "hop1_voc": pv_1h, "hop1_lat": lat_1h,
            "hop2_got": got_2h, "hop2_ok": got_2h == val, "hop2_voc": pv_2h, "hop2_lat": lat_2h,
            "hop3_got": got_3h, "hop3_ok": got_3h == val, "hop3_voc": pv_3h, "hop3_lat": lat_3h,
            "prior_6_preserved": prior_ok,
        }
        teach_results.append(item)
        print(f"  [{ch['note']:19s}] {item['chain']:18s} | "
              f"1h={got_1h or '∅'}({'OK' if item['hop1_ok'] else 'NO'}, r={item['teach_base_rounds']}) | "
              f"2h={got_2h or '∅'}({'OK' if item['hop2_ok'] else 'NO'}, v={pv_2h:.2f}, lat={lat_2h}) | "
              f"3h={got_3h or '∅'}({'OK' if item['hop3_ok'] else 'NO'}, v={pv_3h:.2f}, lat={lat_3h}) | "
              f"prior={prior_ok}/6", flush=True)
        lib.ift3p_brain_free(hc)

    # Also test pointer-repeat sweep (reps = 1, 3, 6, 12) on the 5 2-byte chains to diagnose pointer consolidation!
    ptr_rep_sweep = {}
    for reps in (1, 3, 6, 12):
        h1_ok_c = h2_ok_c = h3_ok_c = 0
        for ch in teach_chains[1:]:
            hc = lib.ift3p_brain_load(str(adult_path).encode("utf-8"))
            bk, val, p2, p3 = ch["base_k"], ch["val"], ch["ptr2"], ch["ptr3"]
            rounds = ctypes.c_int(0); rc_c = ctypes.create_string_buffer(4); pv = ctypes.c_float(0.0)
            lib.ift3p_brain_teach_base(hc, bk.encode("ascii"), len(bk), ord(val), 12,
                                       ctypes.byref(rounds), rc_c, ctypes.byref(pv))
            if query_brain(lib, hc, bk, 4)[0] == val: h1_ok_c += 1
            lib.ift3p_brain_teach_pointer(hc, p2.encode("ascii"), len(p2), bk.encode("ascii"), len(bk), reps)
            if query_brain(lib, hc, p2, 10)[0] == val: h2_ok_c += 1
            lib.ift3p_brain_teach_pointer(hc, p3.encode("ascii"), len(p3), p2.encode("ascii"), len(p2), reps)
            if query_brain(lib, hc, p3, 10)[0] == val: h3_ok_c += 1
            lib.ift3p_brain_free(hc)
        ptr_rep_sweep[f"reps_{reps}"] = {"hop1_ok": h1_ok_c, "hop2_ok": h2_ok_c, "hop3_ok": h3_ok_c, "total": 5}
        print(f"  [Ptr-Rep Sweep reps={reps:2d}] 1h={h1_ok_c}/5 | 2h={h2_ok_c}/5 | 3h={h3_ok_c}/5", flush=True)

    lib.ift3p_brain_free(h)

    out["live_teach_transitive_audit"] = {
        "chains": teach_results,
        "hop1_ok_2byte": sum(1 for x in teach_results[1:] if x["hop1_ok"]),
        "hop2_ok_2byte": sum(1 for x in teach_results[1:] if x["hop2_ok"]),
        "hop3_ok_2byte": sum(1 for x in teach_results[1:] if x["hop3_ok"]),
        "total_2byte": len(teach_results) - 1,
        "user_1byte_example": teach_results[0],
        "pointer_repeat_sweep_2byte": ptr_rep_sweep,
    }
    out["total_wall_s"] = round(time.time() - t0, 1)

    out_path = RES_DIR / "ift3b_multihop_ascii96.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== IFT-3B Complete in {out['total_wall_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
