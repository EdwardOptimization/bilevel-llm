#!/usr/bin/env python3
"""
Starship IFT-7A: Curing the Spinal Bigram Attractor (`M1` Cortical-Routed Efference)
                 x `v20` Somatic Readout & Breaking the 4-Char Printable-ASCII Word
                 Barrier (`L=4`, 1-in-84,934,656 Blind Chance!)
====================================================================================
STRICTLY CPU + NVMe ONLY (CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=12).
STRICTLY ZERO DNA EVOLUTION & ZERO DNA EDITS!

  Controlled 2 x 2 Runtime Physics Matrix across N = 4,096 -> 16,384 -> 65,536:
    Factor 1: Spinal Efference (m1=0) vs M1 Cortical-Routed Efference (m1=1, 0 direct
              96x96 OFF_PHON/OFF_PROP -> OFF_PHON edges; routed through sens_rec cortex!)
    Factor 2: Stateless `cur[OFF_PHON]` (som=0) vs v20 Somatic `u - x_ext` + rate commit (som=1)
  Frozen Genomes:
    - v16_dend_armC_s3_seed101_H16.bin (2,008 B, H=16)
    - v19_dend_armC_s1_seed101_H16.bin (2,008 B, H=16, natively evolved under M1!)
    - v17_dend_armC_s3_seed101_H32.bin (3,992 B, H=32)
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

from data.language_streams import WikiCorpus
from test_gate0_ift7 import compile_ift7_lib, infer_h

CAT_1HOP    = 0
CAT_UNKNOWN = 1
MAX_SEQ_LEN = 4

PV_V16_GLOBAL    = 0
PV_V17_GLOBAL    = 1
PV_LAMINA_DALE_0 = 2
PV_LAMINA_V19    = 3


class Ascii4CharMetrics7(ctypes.Structure):
    _fields_ = [
        ("acc_l1", ctypes.c_float), ("acc_l2", ctypes.c_float),
        ("acc_l3", ctypes.c_float), ("acc_l4", ctypes.c_float),
        ("late_acc_l1", ctypes.c_float), ("late_acc_l2", ctypes.c_float),
        ("late_acc_l3", ctypes.c_float), ("late_acc_l4", ctypes.c_float),
        ("acc_l3_c1", ctypes.c_float), ("acc_l3_p2", ctypes.c_float),
        ("acc_l4_c1", ctypes.c_float), ("acc_l4_p2", ctypes.c_float), ("acc_l4_p3", ctypes.c_float),
        ("late_acc_l4_p2", ctypes.c_float), ("late_acc_l4_p3", ctypes.c_float),
        ("bigram_hijack_rate", ctypes.c_float), ("bigram_hijack_all_rate", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("deep_interior_frac", ctypes.c_float), ("mean_active_hid", ctypes.c_float), ("mean_deep_hid", ctypes.c_float),
        ("g_inh_final", ctypes.c_float), ("g_inh_deep_final", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("s2_consol_pct", ctypes.c_float),
        ("spinal_edges_l1", ctypes.c_float),
        ("bytes_per_sec", ctypes.c_float), ("wall_sec", ctypes.c_float),
        ("spinal_edges_nonzero", ctypes.c_int),
        ("l1_tot", ctypes.c_int), ("l1_ok", ctypes.c_int),
        ("l2_tot", ctypes.c_int), ("l2_ok", ctypes.c_int),
        ("l3_tot", ctypes.c_int), ("l3_ok", ctypes.c_int), ("l3_c1_ok", ctypes.c_int), ("l3_p2_ok", ctypes.c_int),
        ("l4_tot", ctypes.c_int), ("l4_ok", ctypes.c_int), ("l4_c1_ok", ctypes.c_int), ("l4_p2_ok", ctypes.c_int), ("l4_p3_ok", ctypes.c_int),
        ("late_l4_tot", ctypes.c_int), ("late_l4_ok", ctypes.c_int), ("late_l4_p2_ok", ctypes.c_int), ("late_l4_p3_ok", ctypes.c_int),
        ("hijack_hits", ctypes.c_int), ("hijack_miss_denom", ctypes.c_int), ("hijack_all_denom", ctypes.c_int),
        ("unk_tot", ctypes.c_int), ("unk_sil", ctypes.c_int),
        ("repro_total", ctypes.c_int), ("resusc_total", ctypes.c_int),
    ]


def bind_4char(lib: ctypes.CDLL) -> ctypes.CDLL:
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p  = ctypes.POINTER(ctypes.c_uint8)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    lib.ift7_run_4char_ablation.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, ctypes.c_int,
        ctypes.c_int, i16_p, ctypes.c_char_p, ctypes.POINTER(Ascii4CharMetrics7),
    ]
    lib.ift7_run_4char_ablation.restype = ctypes.c_int
    return lib


def load_dna(path: Path):
    arr = np.ascontiguousarray(np.fromfile(path, dtype=np.float32), dtype=np.float32)
    h = infer_h(arr)
    return arr, h, h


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


def build_4char_ascii96_stream(prose: np.ndarray, T: int = 70000, seed: int = 20260711):
    """
    Build mixed L=1, 2, 3, 4 Printable-ASCII English Word & Math stream (M=96).
      L=4 blind random chance = 1 / 96^4 = 1 / 84,934,656 = 0.0000011774%!
      Deliberately includes overlapping interior bigrams (`ol`, `il`, `al`, `ro`, `ea`, ...)
      so we can directly quantify spinal bigram hijacking vs M1 cortical routing!
    """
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

    # Collect all distinct competitor interior bigrams from L=3 and L=4 targets
    bg_set = set()
    for _, w in facts_l3 + facts_l4:
        for s in range(len(w) - 1):
            bg_set.add((char_to_port96(w[s]), char_to_port96(w[s + 1])))
    comp_bigrams = np.asarray(sorted(bg_set), dtype=np.int16).reshape(-1, 2)
    comp_bigrams = np.ascontiguousarray(comp_bigrams)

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

    # Bootstrap all facts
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
    return u8, demo, wid, wtgt, wlen, wcat, wc, comp_bigrams


def run_one(lib, dna, hc, hl, n_tot, pv_m, eff_on, m1_on, som_on, v19_cc, seed, st, save_p=None):
    u8, demo, wid, wtgt, wlen, wcat, wc, comp_bg = st
    m = Ascii4CharMetrics7()
    sp = str(save_p).encode("utf-8") if save_p else None
    rc = lib.ift7_run_4char_ablation(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
        n_tot, pv_m, eff_on, m1_on, som_on, v19_cc,
        ctypes.c_uint64(seed), 12,
        len(u8),
        u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wc, len(comp_bg),
        comp_bg.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        sp, ctypes.byref(m),
    )
    assert rc == 0, f"ift7_run_4char_ablation failed rc={rc}"
    ch4 = 96.0 ** 4
    ch3 = 96.0 ** 3
    return {
        "acc_l1": round(float(m.acc_l1), 6),
        "acc_l2": round(float(m.acc_l2), 6),
        "acc_l3": round(float(m.acc_l3), 6),
        "acc_l4": round(float(m.acc_l4), 6),
        "late_acc_l1": round(float(m.late_acc_l1), 6),
        "late_acc_l2": round(float(m.late_acc_l2), 6),
        "late_acc_l3": round(float(m.late_acc_l3), 6),
        "late_acc_l4": round(float(m.late_acc_l4), 6),
        "acc_l3_c1": round(float(m.acc_l3_c1), 6),
        "acc_l3_p2": round(float(m.acc_l3_p2), 6),
        "acc_l4_c1": round(float(m.acc_l4_c1), 6),
        "acc_l4_p2": round(float(m.acc_l4_p2), 6),
        "acc_l4_p3": round(float(m.acc_l4_p3), 6),
        "late_acc_l4_p2": round(float(m.late_acc_l4_p2), 6),
        "late_acc_l4_p3": round(float(m.late_acc_l4_p3), 6),
        "l3_x_chance": round(float(m.acc_l3) * ch3, 1),
        "l4_x_chance": round(float(m.acc_l4) * ch4, 1),
        "late_l4_x_chance": round(float(m.late_acc_l4) * ch4, 1),
        "bigram_hijack_rate": round(float(m.bigram_hijack_rate), 6),
        "bigram_hijack_all_rate": round(float(m.bigram_hijack_all_rate), 6),
        "spinal_edges_nonzero": int(m.spinal_edges_nonzero),
        "spinal_edges_l1": round(float(m.spinal_edges_l1), 3),
        "unknown_silence": round(float(m.unknown_silence), 6),
        "prose_silence": round(float(m.prose_silence), 6),
        "deep_interior_frac": round(float(m.deep_interior_frac), 6),
        "mean_active_hid": round(float(m.mean_active_hid), 3),
        "mean_deep_hid": round(float(m.mean_deep_hid), 3),
        "w_sat_127_pct": round(float(m.w_sat_127_pct), 4),
        "bytes_per_sec": round(float(m.bytes_per_sec), 1),
        "wall_sec": round(float(m.wall_sec), 2),
        "counts": {
            "l1": [int(m.l1_ok), int(m.l1_tot)],
            "l2": [int(m.l2_ok), int(m.l2_tot)],
            "l3": [int(m.l3_ok), int(m.l3_p2_ok), int(m.l3_c1_ok), int(m.l3_tot)],
            "l4": [int(m.l4_ok), int(m.l4_p3_ok), int(m.l4_p2_ok), int(m.l4_c1_ok), int(m.l4_tot)],
            "late_l4": [int(m.late_l4_ok), int(m.late_l4_p3_ok), int(m.late_l4_p2_ok), int(m.late_l4_tot)],
            "hijack": [int(m.hijack_hits), int(m.hijack_miss_denom), int(m.hijack_all_denom)],
            "unk": [int(m.unk_sil), int(m.unk_tot)],
            "repro": int(m.repro_total), "resusc": int(m.resusc_total),
        },
    }


def main():
    t_all = time.time()
    lib = bind_4char(compile_ift7_lib())
    prose = load_clean_prose()
    T = 70000
    st = build_4char_ascii96_stream(prose, T=T, seed=20260711)

    # Frozen genomes: (name, filename, pv_mode, v19_cc)
    genomes = [
        ("v16_s3_s101_H16", "v16_dend_armC_s3_seed101_H16.bin", PV_V17_GLOBAL, 0),
        ("v19_s1_s101_H16", "v19_dend_armC_s1_seed101_H16.bin", PV_LAMINA_V19, 1),
        ("v17_s3_s101_H32", "v17_dend_armC_s3_seed101_H32.bin", PV_V17_GLOBAL, 0),
    ]
    modes_2x2 = [
        ("spinal_stateless",   0, 0),
        ("m1_cort_stateless",  1, 0),
        ("spinal_somatic",     0, 1),
        ("m1_cort_somatic",    1, 1),
    ]

    out_path = RES_DIR / "ift7a_4char_ablation.json"
    out = {
        "meta": {
            "T": T, "M_ports": 96,
            "blind_chance_l4": 1.0 / (96.0 ** 4),
            "blind_chance_l3": 1.0 / (96.0 ** 3),
            "num_comp_bigrams": int(len(st[7])),
        },
        "rows": [],
        "saved_brains": {},
    }

    print("=" * 106)
    print("[IFT-7A] 2x2 Runtime Physics Ablation (Spinal vs M1 Cortical x Stateless vs v20 Somatic) on M=96 L=1..4")
    print("=" * 106)
    best_n16 = ((-1.0, -1.0, -1.0), None)

    for gname, fn, pv_m, v19_cc in genomes:
        dna, hc, hl = load_dna(DNA_DIR / fn)
        print(f"\n--- Genome: {gname} (H={hc}, pv={pv_m}, v19_cc={v19_cc}) ---", flush=True)
        for m_lbl, m1_on, som_on in modes_2x2:
            for n_tot in (4096, 16384, 65536):
                res = run_one(lib, dna, hc, hl, n_tot, pv_m, 1, m1_on, som_on, v19_cc, 77101, st)
                row = {
                    "dna": gname, "H": hc, "N": n_tot, "pv_mode": pv_m, "v19_cc": v19_cc,
                    "mode": m_lbl, "m1_cortical_eff": bool(m1_on), "somatic_readout": bool(som_on),
                    **res,
                }
                out["rows"].append(row)
                print(
                    f"  {m_lbl:18s} N={n_tot:5d} | L1={100*res['acc_l1']:4.1f}% L2={100*res['acc_l2']:4.1f}% L3={100*res['acc_l3']:4.1f}% "
                    f"| L4: p2={100*res['acc_l4_p2']:4.1f}% p3={100*res['acc_l4_p3']:4.1f}% "
                    f"EXACT={100*res['acc_l4']:5.2f}% (late={100*res['late_acc_l4']:5.2f}%, {res['late_l4_x_chance']:10.0f}x ch!) "
                    f"| hj={100*res['bigram_hijack_rate']:4.1f}% spNZ={res['spinal_edges_nonzero']:4d} | {res['bytes_per_sec']:6.0f} B/s",
                    flush=True,
                )
                key_score = (res["late_acc_l4"], res["acc_l4"], res["acc_l4_p3"] + res["acc_l3"])
                if n_tot == 16384 and key_score > best_n16[0]:
                    best_n16 = (key_score, (gname, fn, pv_m, v19_cc, m_lbl, m1_on, som_on))
                out["meta"]["elapsed_sec"] = round(time.time() - t_all, 2)
                out_path.write_text(json.dumps(out, indent=2))

    # Save best N=16,384 persistent 4-char ASCII-96 adult brain (and also best M1 brain if different!)
    gname, fn, pv_m, v19_cc, m_lbl, m1_on, som_on = best_n16[1]
    dna, hc, hl = load_dna(DNA_DIR / fn)
    ckpt = BRAIN_DIR / "adult_ift7_ascii96_4char_N16384.brain"
    res_sv = run_one(lib, dna, hc, hl, 16384, pv_m, 1, m1_on, som_on, v19_cc, 77101, st, save_p=ckpt)
    out["saved_brains"]["words_4char_N16384"] = {
        "filename": ckpt.name, "size_mb": round(ckpt.stat().st_size / (1024 * 1024), 2),
        "dna": gname, "H": hc, "mode": m_lbl, "pv_mode": pv_m,
        "m1_cortical_eff": bool(m1_on), "somatic_readout": bool(som_on),
        "acc_l3": res_sv["acc_l3"], "acc_l4": res_sv["acc_l4"], "late_acc_l4": res_sv["late_acc_l4"],
        "late_l4_x_chance": res_sv["late_l4_x_chance"], "bigram_hijack_rate": res_sv["bigram_hijack_rate"],
        "spinal_edges_nonzero": res_sv["spinal_edges_nonzero"],
    }
    print(f"\n  [saved] {ckpt.name} ({out['saved_brains']['words_4char_N16384']['size_mb']} MB, {gname}/{m_lbl}, late_L4={100*res_sv['late_acc_l4']:.2f}%)", flush=True)

    out["meta"]["total_wall_sec"] = round(time.time() - t_all, 2)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[DONE] IFT-7A saved -> {out_path.name} ({out['meta']['total_wall_sec']}s)")


if __name__ == "__main__":
    main()
