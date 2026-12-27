#!/usr/bin/env python3
"""
Starship IFT-4B: De-Crutched Adult-Scale (65,536 & 262,144) NVMe Flight Matrix
===============================================================================
STRICTLY CPU + NVMe ONLY (OMP_NUM_THREADS=12, CUDA_VISIBLE_DEVICES="").
STRICTLY ZERO DNA EVOLUTION, ZERO DNA EDITS, ZERO C++ NEUROGENESIS HEURISTICS!

Runs Permanent Preventive Gate-0 Suite (Checks 0, 1, 2, 3) FIRST, then executes
the controlled 3-Arm Adult 1.00 GiB NVMe Comparison (1,000,000 B Multi-Hop K: 8->256):
  - Arm A: Scattered Adult Baseline (IFT-4A scattered sensory, static graph)
  - Arm B: Surface-Portal + Deep-Interior Adult (Static graph, gc=OFF)
  - Arm C: Surface-Portal + Deep-Interior Adult + Full-Page Zero-Weight GC Dynamic
           Sparse Table (S1-protected, firing/salience-gated, gc=ON, ZERO fixed cap!)
"""
import argparse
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
IFT4B_DIR = REPO_ROOT / "ift4b_living_brain"
DNA_DIR   = IFT4B_DIR / "dna"
RES_DIR   = IFT4B_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

BRAIN_DIR = Path(os.environ.get("IFT4B_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(IFT4B_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(IFT4B_DIR / "tests"))

from data.language_streams import WikiCorpus
from test_gate0_ift4b import compile_ift4b_lib, run_all_gate0_checks

ID_ALPHABET = np.arange(160, 192, dtype=np.uint8)
ACT_BYTES   = np.frombuffer(b"@#$%&*+=", dtype=np.uint8)
RESERVED    = b"?>@#$%&*+="

CAT_1HOP = 0
CAT_2HOP = 3
CAT_3HOP = 8


class ChapterMetrics4B(ctypes.Structure):
    _fields_ = [
        ("chapter_idx", ctypes.c_int), ("cum_bytes", ctypes.c_int),
        ("n_awake", ctypes.c_int),
        ("repro_in_chapter", ctypes.c_int), ("repro_cum", ctypes.c_int),
        ("resusc_in_chapter", ctypes.c_int), ("resusc_cum", ctypes.c_int),
        ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int),
        ("q2_tot", ctypes.c_int), ("q2_ok", ctypes.c_int),
        ("q3_tot", ctypes.c_int), ("q3_ok", ctypes.c_int),
        ("ch1_probe_tot", ctypes.c_int), ("ch1_probe_ok", ctypes.c_int),
        ("acc_1hop", ctypes.c_float), ("acc_2hop", ctypes.c_float),
        ("acc_3hop", ctypes.c_float), ("acc_all", ctypes.c_float),
        ("ch1_retention_acc", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("g_inh_end", ctypes.c_float), ("mean_active_hid", ctypes.c_float),
        ("mean_deep_hid", ctypes.c_float), ("mean_elig_post", ctypes.c_float),
        ("mean_edges_eval", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("s2_consol_pct", ctypes.c_float),
        ("dyn_captured_pct", ctypes.c_float), ("gc_free_tile_pct", ctypes.c_float),
        ("cc_coact_hit_rate", ctypes.c_float),
        ("gc_dyn_assigns_cum", ctypes.c_longlong), ("gc_tile_assigns_cum", ctypes.c_longlong),
        ("bytes_per_sec", ctypes.c_float), ("wall_sec", ctypes.c_float),
        ("cum_net_energy", ctypes.c_float),
    ]


class EbbinghausResult4B(ctypes.Structure):
    _fields_ = [
        ("ch1_0shot_acc", ctypes.c_float), ("ch1_1shot_acc", ctypes.c_float), ("ch1_3shot_acc", ctypes.c_float),
        ("novel_0shot_acc", ctypes.c_float), ("novel_1shot_acc", ctypes.c_float), ("novel_3shot_acc", ctypes.c_float),
        ("savings_1shot", ctypes.c_float), ("savings_3shot", ctypes.c_float),
        ("ch1_probe_tot", ctypes.c_int), ("novel_probe_tot", ctypes.c_int),
    ]


def bind_flight_fn(lib: ctypes.CDLL):
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p  = ctypes.POINTER(ctypes.c_uint8)
    i8_p  = ctypes.POINTER(ctypes.c_int8)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    lib.ift4b_run_adult_flight.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int,
        u8_p, i32_p, i8_p, u8_p, ctypes.c_int, i32_p,
        ctypes.c_int, u8_p, i32_p, i8_p, ctypes.c_int,
        ctypes.c_int, u8_p,
        ctypes.c_int, u8_p, i32_p, i8_p, ctypes.c_int,
        ctypes.c_int, u8_p,
        ctypes.POINTER(ChapterMetrics4B), ctypes.POINTER(EbbinghausResult4B),
    ]
    return lib


def encode_entity(idx: int):
    return int(ID_ALPHABET[(idx >> 5) & 31]), int(ID_ALPHABET[idx & 31])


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
    for ch in RESERVED:
        arr[arr == ch] = ord(" ")
    return arr


def build_multihop_1m_curriculum(prose: np.ndarray, num_chapters: int = 10, ch_len: int = 100000):
    """Exact same 10-chapter 1,000,000 B K:8->256 Multi-Hop curriculum as IFT-3A & IFT-4A."""
    rng = np.random.default_rng(20260314)
    n_prose = len(prose)
    perm_ids = rng.choice(1024, size=600, replace=False)

    ch1_base_ids  = [int(x) for x in perm_ids[0:8]]
    ch1_base_acts = [int(i % 8) for i in range(8)]
    novel_ids     = [int(x) for x in perm_ids[500:508]]
    novel_acts    = [int((i + 3) % 8) for i in range(8)]

    chapter_k_new = [8, 8, 8, 12, 12, 24, 24, 32, 64, 64]
    id_cursor = 8

    max_wins = ch_len // 12
    u8_all   = np.zeros((num_chapters, ch_len), dtype=np.uint8)
    wid_all  = np.full((num_chapters, ch_len), -1, dtype=np.int32)
    wtgt_all = np.full((num_chapters, max_wins), -1, dtype=np.int8)
    wcat_all = np.zeros((num_chapters, max_wins), dtype=np.uint8)
    nw_ch    = np.zeros(num_chapters, dtype=np.int32)

    p_pos = 0
    for ch in range(num_chapters):
        u8, wid, wtgt, wcat = u8_all[ch], wid_all[ch], wtgt_all[ch], wcat_all[ch]
        t, wc = 0, 0

        def emit_prose(n: int):
            nonlocal t, p_pos
            nw = min(n, ch_len - t)
            if nw <= 0: return
            if p_pos + nw <= n_prose:
                u8[t:t+nw] = prose[p_pos:p_pos+nw]; p_pos += nw
            else:
                k1 = n_prose - p_pos
                u8[t:t+k1] = prose[p_pos:]
                rem = nw - k1
                u8[t+k1:t+nw] = prose[:rem]; p_pos = rem
            t += nw

        def emit_1hop(eid: int, act: int):
            nonlocal t
            gap = int(rng.integers(1, 4))
            if t + 3 + gap > ch_len: emit_prose(ch_len - t); return
            c0, c1 = encode_entity(eid)
            u8[t] = c0; u8[t+1] = c1; t += 2
            for _ in range(gap): u8[t] = 0; t += 1
            u8[t] = ACT_BYTES[act]; t += 1

        def emit_ptr(e_ptr: int, e_dst: int):
            nonlocal t
            if t + 8 > ch_len: emit_prose(ch_len - t); return
            p0, p1 = encode_entity(e_ptr); d0, d1 = encode_entity(e_dst)
            for b in (ord(">"), 0, p0, p1, 0, d0, d1, 0): u8[t] = b; t += 1

        def emit_q(eid: int, tgt: int, cat: int, resp: int):
            nonlocal t, wc
            if wc >= max_wins or t + 4 + resp > ch_len: emit_prose(ch_len - t); return
            c0, c1 = encode_entity(eid)
            u8[t] = ord("?"); u8[t+1] = c0; u8[t+2] = c1; u8[t+3] = 0; t += 4
            wid[t:t+resp] = wc; u8[t:t+resp] = 0
            wtgt[wc] = tgt; wcat[wc] = cat; wc += 1; t += resp

        if ch == 0:
            base_ids, base_acts = list(ch1_base_ids), list(ch1_base_acts)
            p2_ids = [int(x) for x in perm_ids[300:304]]
            p3_ids = [int(x) for x in perm_ids[304:308]]
        else:
            k_new = chapter_k_new[ch]
            base_ids  = [int(x) for x in perm_ids[id_cursor:id_cursor + k_new]]
            base_acts = [int(rng.integers(0, 8)) for _ in range(k_new)]
            id_cursor += k_new
            p_base_off = 308 + ch * 12
            p2_ids = [int(x) for x in perm_ids[p_base_off : p_base_off + 6]]
            p3_ids = [int(x) for x in perm_ids[p_base_off + 6 : p_base_off + 12]]

        p2_dst_idx = [int(i % len(base_ids)) for i in range(len(p2_ids))]
        p3_dst_idx = [int(i % len(p2_ids)) for i in range(len(p3_ids))]

        for i, eid in enumerate(base_ids): emit_1hop(eid, base_acts[i]); emit_prose(int(rng.integers(8, 16)))
        for i, pid in enumerate(p2_ids):   emit_ptr(pid, base_ids[p2_dst_idx[i]]); emit_prose(int(rng.integers(8, 14)))
        for i, pid in enumerate(p3_ids):   emit_ptr(pid, p2_ids[p3_dst_idx[i]]);   emit_prose(int(rng.integers(8, 14)))

        while t < ch_len - 24 and wc < max_wins:
            emit_prose(int(rng.integers(10, 22)))
            r = float(rng.random())
            if r < 0.25:
                bi = int(rng.integers(0, len(base_ids))); emit_1hop(base_ids[bi], base_acts[bi])
            elif r < 0.35:
                pi = int(rng.integers(0, len(p2_ids))); emit_ptr(p2_ids[pi], base_ids[p2_dst_idx[pi]])
            elif r < 0.43:
                pi = int(rng.integers(0, len(p3_ids))); emit_ptr(p3_ids[pi], p2_ids[p3_dst_idx[pi]])
            elif r < 0.72:
                bi = int(rng.integers(0, len(base_ids))); emit_q(base_ids[bi], base_acts[bi], CAT_1HOP, 4)
            elif r < 0.88:
                pi = int(rng.integers(0, len(p2_ids))); bi = p2_dst_idx[pi]; emit_q(p2_ids[pi], base_acts[bi], CAT_2HOP, 10)
            else:
                pi = int(rng.integers(0, len(p3_ids))); p2i = p3_dst_idx[pi]; bi = p2_dst_idx[p2i]
                emit_q(p3_ids[pi], base_acts[bi], CAT_3HOP, 10)

        emit_prose(ch_len - t)
        nw_ch[ch] = wc

    def make_probe_and_reminder(eids, acts, seed_off: int):
        rr = np.random.default_rng(seed_off)
        pu8, pwid, pwtgt = [], [], []
        wc = 0
        for _ in range(8):
            for idx in rr.permutation(len(eids)):
                for ch in b" Quiet ridge water. ": pu8.append(ch); pwid.append(-1)
                c0, c1 = encode_entity(eids[int(idx)])
                for ch in (ord("?"), c0, c1, 0): pu8.append(ch); pwid.append(-1)
                for _ in range(4): pu8.append(0); pwid.append(wc)
                pwtgt.append(acts[int(idx)]); wc += 1
        ru8 = []
        for idx in rr.permutation(len(eids)):
            for ch in b" Steady river light. ": ru8.append(ch)
            c0, c1 = encode_entity(eids[int(idx)])
            ru8.extend([c0, c1, 0, 0, int(ACT_BYTES[acts[int(idx)]])])
        for ch in b" Quiet ridge. ": ru8.append(ch)
        return (
            np.asarray(pu8, dtype=np.uint8), np.asarray(pwid, dtype=np.int32),
            np.asarray(pwtgt, dtype=np.int8), wc, np.asarray(ru8, dtype=np.uint8),
        )

    return u8_all, wid_all, wtgt_all, wcat_all, nw_ch, max_wins, make_probe_and_reminder(ch1_base_ids, ch1_base_acts, 99101), make_probe_and_reminder(novel_ids, novel_acts, 99202)


def ch_to_dict(c: ChapterMetrics4B) -> dict:
    return {
        "chapter_idx": int(c.chapter_idx), "cum_bytes": int(c.cum_bytes), "n_awake": int(c.n_awake),
        "repro_in_chapter": int(c.repro_in_chapter), "repro_cum": int(c.repro_cum),
        "resusc_in_chapter": int(c.resusc_in_chapter), "resusc_cum": int(c.resusc_cum),
        "q1_tot": int(c.q1_tot), "q1_ok": int(c.q1_ok),
        "q2_tot": int(c.q2_tot), "q2_ok": int(c.q2_ok),
        "q3_tot": int(c.q3_tot), "q3_ok": int(c.q3_ok),
        "acc_1hop": round(float(c.acc_1hop), 5),
        "acc_2hop": round(float(c.acc_2hop), 5),
        "acc_3hop": round(float(c.acc_3hop), 5),
        "acc_all": round(float(c.acc_all), 5),
        "ch1_retention_acc": round(float(c.ch1_retention_acc), 5),
        "prose_silence": round(float(c.prose_silence), 5),
        "g_inh_end": round(float(c.g_inh_end), 5),
        "mean_active_hid": round(float(c.mean_active_hid), 4),
        "mean_deep_hid": round(float(c.mean_deep_hid), 4),
        "mean_elig_post": round(float(c.mean_elig_post), 2),
        "mean_edges_eval": round(float(c.mean_edges_eval), 1),
        "w_sat_127_pct": round(float(c.w_sat_127_pct), 5),
        "s2_consol_pct": round(float(c.s2_consol_pct), 5),
        "dyn_captured_pct": round(float(c.dyn_captured_pct), 3),
        "gc_free_tile_pct": round(float(c.gc_free_tile_pct), 3),
        "cc_coact_hit_rate": round(float(c.cc_coact_hit_rate), 5),
        "gc_dyn_assigns_cum": int(c.gc_dyn_assigns_cum),
        "gc_tile_assigns_cum": int(c.gc_tile_assigns_cum),
        "bytes_per_sec": round(float(c.bytes_per_sec), 2),
        "wall_sec": round(float(c.wall_sec), 3),
        "cum_net_energy": round(float(c.cum_net_energy), 2),
    }


def eb_to_dict(eb: EbbinghausResult4B) -> dict:
    return {
        "ch1_0shot_acc": round(float(eb.ch1_0shot_acc), 5),
        "ch1_1shot_acc": round(float(eb.ch1_1shot_acc), 5),
        "ch1_3shot_acc": round(float(eb.ch1_3shot_acc), 5),
        "novel_0shot_acc": round(float(eb.novel_0shot_acc), 5),
        "novel_1shot_acc": round(float(eb.novel_1shot_acc), 5),
        "novel_3shot_acc": round(float(eb.novel_3shot_acc), 5),
        "savings_1shot": round(float(eb.savings_1shot), 5),
        "savings_3shot": round(float(eb.savings_3shot), 5),
        "ch1_probe_tot": int(eb.ch1_probe_tot),
        "novel_probe_tot": int(eb.novel_probe_tot),
    }


def main():
    t0_all = time.time()
    # Mandatory Permanent Preventive Gate-0 Suite (Checks 0, 1, 2, 3) BEFORE any flight!
    gate0 = run_all_gate0_checks()
    lib = bind_flight_fn(compile_ift4b_lib())

    print("\n=== Building 10-Chapter Multi-Hop (1/2/3-Hop) 1,000,000 B Curriculum + Ebbinghaus Probes ===", flush=True)
    prose = load_clean_prose()
    u8_all, wid_all, wtgt_all, wcat_all, nw_ch, max_wins, p1, pn = build_multihop_1m_curriculum(prose, 10, 100000)
    pu8_1, pwid_1, pwtgt_1, nw_p1, ru8_1 = p1
    pu8_n, pwid_n, pwtgt_n, nw_pn, ru8_n = pn

    out_path = RES_DIR / "ift4b_raw_flights.json"
    results = {
        "stage": "IFT-4B_DeCrutched_Adult_SurfacePortal_FullPageZeroWeightGC",
        "zero_dna_evolution": True,
        "zero_cpp_growth_heuristics": True,
        "threads": 12,
        "spine_ca_cutoff": 0.20,
        "page_bytes": 4096,
        "page_layout": "16 motor + 32x64 reassignable micro-tiles + 380 individual GC slots = 2,444 syn/page (S1-protected)",
        "gate0_preventive_suite": gate0,
        "arms": {},
    }

    def save_inc():
        out_path.write_text(json.dumps(results, indent=2))

    u8_p, i8_p, i32_p, f32_p = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)

    def run_arm(key, label, dna_name: str, n_total: int, geom: int, gc_on: int,
                n_ch: int, bin_path: Path, meta_path: Path, keep_file: bool = False):
        print(f"\n>>> {label} ({dna_name}, N={n_total}, geom={geom}, gc={gc_on}, {n_ch*100}k B) ...", flush=True)
        dna = np.fromfile(DNA_DIR / dna_name, dtype=np.float32)
        cms = (ChapterMetrics4B * n_ch)()
        eb  = EbbinghausResult4B()
        rc = lib.ift4b_run_adult_flight(
            dna.ctypes.data_as(f32_p), 16, 16,
            n_total, geom, gc_on, 4, ctypes.c_float(0.20),
            ctypes.c_uint64(20260314), 12,
            str(bin_path).encode("utf-8"), str(meta_path).encode("utf-8"),
            n_ch, 100000,
            u8_all.ctypes.data_as(u8_p), wid_all.ctypes.data_as(i32_p),
            wtgt_all.ctypes.data_as(i8_p), wcat_all.ctypes.data_as(u8_p),
            max_wins, nw_ch.ctypes.data_as(i32_p),
            len(pu8_1), pu8_1.ctypes.data_as(u8_p), pwid_1.ctypes.data_as(i32_p), pwtgt_1.ctypes.data_as(i8_p), nw_p1,
            len(ru8_1), ru8_1.ctypes.data_as(u8_p),
            len(pu8_n), pu8_n.ctypes.data_as(u8_p), pwid_n.ctypes.data_as(i32_p), pwtgt_n.ctypes.data_as(i8_p), nw_pn,
            len(ru8_n), ru8_n.ctypes.data_as(u8_p),
            cms, ctypes.byref(eb),
        )
        assert rc == 0, f"Arm {key} failed rc={rc}"
        ebd = eb_to_dict(eb)
        print(f"  [Ebbinghaus {key}] Ch1 0->1->3shot: {100*ebd['ch1_0shot_acc']:.1f}%->{100*ebd['ch1_1shot_acc']:.1f}%->{100*ebd['ch1_3shot_acc']:.1f}% | "
              f"Novel: {100*ebd['novel_0shot_acc']:.1f}%->{100*ebd['novel_1shot_acc']:.1f}%->{100*ebd['novel_3shot_acc']:.1f}% | "
              f"Savings: 1shot={100*ebd['savings_1shot']:+.1f}pp, 3shot={100*ebd['savings_3shot']:+.1f}pp", flush=True)
        results["arms"][key] = {
            "label": label, "dna_file": dna_name, "n_total": n_total,
            "geom_mode": "surface_portal_deep" if geom == 1 else "scattered",
            "gc_dynamic_on": bool(gc_on), "num_chapters": n_ch,
            "nvme_file_name": bin_path.name if keep_file else "(scratch)",
            "chapters": [ch_to_dict(cms[i]) for i in range(n_ch)],
            "ebbinghaus": ebd,
        }
        save_inc()
        if not keep_file:
            for p in (bin_path, meta_path):
                if p.exists(): p.unlink()

    s101 = "v14_dend_armC_s3_seed101_H16.bin"
    s303 = "v14_dend_armC_s3_seed303_H16.bin"

    # ---- N = 65,536 Adult 3-Arm Comparison (1,000,000 B on s101; 1,000,000 B on s303) ----
    for tag, dna_f in (("s101", s101), ("s303", s303)):
        run_arm(f"armA_scattered_65k_{tag}", f"Arm A ({tag}): Scattered Adult N=65,536 (1M B)",
                dna_f, 65536, 0, 0, 10, Path(f"/tmp/ift4b_a65_{tag}.bin"), Path(f"/tmp/ift4b_a65_{tag}.meta"), False)
        run_arm(f"armB_portal_static_65k_{tag}", f"Arm B ({tag}): Surface-Portal Static Adult N=65,536 (1M B)",
                dna_f, 65536, 1, 0, 10, Path(f"/tmp/ift4b_b65_{tag}.bin"), Path(f"/tmp/ift4b_b65_{tag}.meta"), False)
        run_arm(f"armC_portal_gc_65k_{tag}", f"Arm C ({tag}): Surface-Portal + Full-Page GC Adult N=65,536 (1M B)",
                dna_f, 65536, 1, 1, 10, Path(f"/tmp/ift4b_c65_{tag}.bin"), Path(f"/tmp/ift4b_c65_{tag}.meta"), False)

    # ---- N = 262,144 (1.00 GiB NVMe) Full Adult 3-Arm Comparison (1,000,000 B on BOTH s101 & s303!) ----
    for tag, dna_f in (("s101", s101), ("s303", s303)):
        run_arm(f"armA_scattered_262k_{tag}", f"Arm A ({tag}): Scattered Adult N=262,144 (1M B, 1.0 GiB)",
                dna_f, 262144, 0, 0, 10, Path(f"/tmp/ift4b_a262_{tag}.bin"), Path(f"/tmp/ift4b_a262_{tag}.meta"), False)
        run_arm(f"armB_portal_static_262k_{tag}", f"Arm B ({tag}): Surface-Portal Static Adult N=262,144 (1M B, 1.0 GiB)",
                dna_f, 262144, 1, 0, 10, Path(f"/tmp/ift4b_b262_{tag}.bin"), Path(f"/tmp/ift4b_b262_{tag}.meta"), False)
        run_arm(f"armC_portal_gc_262k_{tag}", f"Arm C ({tag}): Surface-Portal + Full-Page GC Adult N=262,144 (1M B, 1.0 GiB)",
                dna_f, 262144, 1, 1, 10,
                BRAIN_DIR / f"brain_ift4b_adult262k_portal_gc_{tag}.bin",
                BRAIN_DIR / f"brain_ift4b_adult262k_portal_gc_{tag}.meta", True)

    results["total_wall_s"] = round(time.time() - t0_all, 1)
    save_inc()
    print(f"\n=== IFT-4B Complete in {results['total_wall_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
