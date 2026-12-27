#!/usr/bin/env python3
"""
Starship IFT-4A: Adult-Cortex Percolation & Co-Active Structural Synaptogenesis
                 on Exact 4KB NVMe/mmap Pages (N = 2,048 -> 65,536 -> 262,144)
===============================================================================
STRICTLY CPU + NVMe ONLY (OMP_NUM_THREADS=12, CUDA_VISIBLE_DEVICES="").
STRICTLY ZERO DNA EVOLUTION / ZERO DNA EDITS!

Flies unmodified frozen 1,992 B StreamLM v14 binaries (s3_seed303 & s3_seed101)
with spine_ca_cutoff = 0.20 across a controlled 4-arm Strong-Inference Matrix:
  - Gate 0: Exact T=500 parity (0.000e+00) vs streamlm_v14 (ca=0.04, synapto=OFF)
  - Arm 1 : Infant Surplus-Only + ca=0.20 (2,048 -> growing, 1,000,000 B)
  - Arm 2 : Adult-Born Static Random 4KB Pages (N=65,536 & N=262,144, synapto=OFF)
  - Arm 3 : Adult-Born + Co-Active Structural Spine Turnover (N=65,536 & N=262,144, synapto=ON)
  - Arm 4 : Load/Crowding-Gated Neurogenesis + Structural Spine Turnover (2,048 -> unbounded, 1,000,000 B)
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "12"

REPO_ROOT = Path(__file__).resolve().parents[2]
IFT4A_DIR = REPO_ROOT / "ift4a_living_brain"
DNA_DIR   = IFT4A_DIR / "dna"
RES_DIR   = IFT4A_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

BRAIN_DIR = Path(os.environ.get("IFT4A_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

SO_DIR = Path("/tmp/ift4a_so")
SO_DIR.mkdir(parents=True, exist_ok=True)

V14_REF_ROOT = Path(os.environ.get(
    "STREAMLM_V14_REF_DIR",
    str(REPO_ROOT.parent.parent / "bilevel-llm-repo" / "streamlm_v14"),
))

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from data.language_streams import WikiCorpus

ID_ALPHABET = np.arange(160, 192, dtype=np.uint8)
ACT_BYTES   = np.frombuffer(b"@#$%&*+=", dtype=np.uint8)
RESERVED    = b"?>@#$%&*+="

CAT_1HOP = 0
CAT_2HOP = 3
CAT_3HOP = 8


class ParityResult4A(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float), ("cum_net_energy", ctypes.c_float),
        ("energy_final", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float),
        ("ticks_alive", ctypes.c_int), ("repro_count", ctypes.c_int),
        ("awake_final", ctypes.c_int),
    ]


class ChapterMetrics4A(ctypes.Structure):
    _fields_ = [
        ("chapter_idx", ctypes.c_int), ("cum_bytes", ctypes.c_int),
        ("n_awake_end", ctypes.c_int),
        ("repro_in_chapter", ctypes.c_int), ("repro_cum", ctypes.c_int),
        ("resusc_in_chapter", ctypes.c_int), ("resusc_cum", ctypes.c_int),
        ("load_growth_events_ch", ctypes.c_int), ("load_growth_events_cum", ctypes.c_int),
        ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int),
        ("q2_tot", ctypes.c_int), ("q2_ok", ctypes.c_int),
        ("q3_tot", ctypes.c_int), ("q3_ok", ctypes.c_int),
        ("ch1_probe_tot", ctypes.c_int), ("ch1_probe_ok", ctypes.c_int), ("ch1_probe_spoke", ctypes.c_int),
        ("acc_1hop", ctypes.c_float), ("acc_2hop", ctypes.c_float),
        ("acc_3hop", ctypes.c_float), ("acc_all", ctypes.c_float),
        ("ch1_retention_acc", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("g_inh_end", ctypes.c_float), ("mean_active_hid", ctypes.c_float),
        ("mean_elig_post", ctypes.c_float), ("mean_edges_eval", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("s2_consol_pct", ctypes.c_float),
        ("filo_wired_pct", ctypes.c_float), ("filo_captured_pct", ctypes.c_float),
        ("active_col_occ_pct", ctypes.c_float), ("cc_coact_hit_rate", ctypes.c_float),
        ("filo_turnovers_ch", ctypes.c_longlong), ("filo_turnovers_cum", ctypes.c_longlong),
        ("bytes_per_sec", ctypes.c_float), ("wall_sec", ctypes.c_float),
        ("cum_net_energy", ctypes.c_float),
    ]


class EbbinghausResult4A(ctypes.Structure):
    _fields_ = [
        ("ch1_0shot_acc", ctypes.c_float), ("ch1_1shot_acc", ctypes.c_float), ("ch1_3shot_acc", ctypes.c_float),
        ("novel_0shot_acc", ctypes.c_float), ("novel_1shot_acc", ctypes.c_float), ("novel_3shot_acc", ctypes.c_float),
        ("savings_1shot", ctypes.c_float), ("savings_3shot", ctypes.c_float),
        ("ch1_probe_tot", ctypes.c_int), ("novel_probe_tot", ctypes.c_int),
    ]


def compile_ift4a_lib() -> ctypes.CDLL:
    src = IFT4A_DIR / "engine" / "ift4a_engine.cpp"
    hdr = IFT4A_DIR / "core" / "nvme_synaptogenesis_ift4a.hpp"
    so  = SO_DIR / "libift4a_engine.so"
    newest = max(src.stat().st_mtime, hdr.stat().st_mtime)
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
    i8_p  = ctypes.POINTER(ctypes.c_int8)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.ift4a_parity_eval.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int,
        u8_p, f32_p, i16_p, i8_p, u8_p, ctypes.c_int,
        ctypes.POINTER(ParityResult4A),
    ]
    lib.ift4a_run_nvme_flight.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int,
        u8_p, i32_p, i8_p, u8_p, ctypes.c_int, i32_p,
        ctypes.c_int, u8_p, i32_p, i8_p, ctypes.c_int,
        ctypes.c_int, u8_p,
        ctypes.c_int, u8_p, i32_p, i8_p, ctypes.c_int,
        ctypes.c_int, u8_p,
        ctypes.POINTER(ChapterMetrics4A), ctypes.POINTER(EbbinghausResult4A),
    ]
    return lib


def verify_v14_parity_gate(lib_ift4a: ctypes.CDLL):
    print("=== [Gate 0] Exact T=500 StreamLM v14 Parity (ca=0.04, synaptogenesis=OFF) ===", flush=True)
    if str(V14_REF_ROOT) not in sys.path:
        sys.path.insert(0, str(V14_REF_ROOT))
    from data.symbolic_ecology_v14 import compile_streamlm_v14_libs, SymbolicEcologyGeneratorV14, eval_pop_on_batch_v14

    os.environ["SLM14_SO_DIR"] = str(SO_DIR)
    ref_libs = compile_streamlm_v14_libs(V14_REF_ROOT, build_gpu=False, no_dendrite=False)
    ref_cpu32 = ref_libs["cpu32"]

    gen = SymbolicEcologyGeneratorV14()
    max_dfit = 0.0
    max_dg   = 0.0
    checks = []

    for idx, fname in enumerate(("v14_dend_armC_s3_seed303_H16.bin", "v14_dend_armC_s3_seed101_H16.bin")):
        dna = np.fromfile(DNA_DIR / fname, dtype=np.float32)
        assert dna.size == 498, f"{fname}: expected 498 floats"
        batch = gen.generate_batch("test", B=1, T=500, stage=3, arm="C", seed=40400 + idx, K=12)
        for n_max in (192, 512):
            n_init = n_max - 64
            ref_out = eval_pop_on_batch_v14(
                ref_cpu32, dna, 16, 16, n_max, n_init, 3, 141414, batch,
                use_gpu=False, plasticity_on=True, mitosis_on=False, dense_ref=False, num_threads=1, ramp=1.0,
            )[0, 0]
            pr = ParityResult4A()
            u8 = np.ascontiguousarray(batch["u8"][0], dtype=np.uint8)
            spk = np.ascontiguousarray(batch["spk"][0], dtype=np.float32)
            wid = np.ascontiguousarray(batch["win_id"][0], dtype=np.int16)
            wtgt = np.ascontiguousarray(batch["win_tgt"][0], dtype=np.int8)
            wcat = np.ascontiguousarray(batch["win_cat"][0], dtype=np.uint8)
            nw = int(batch["num_wins"][0])
            lib_ift4a.ift4a_parity_eval(
                dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                16, 16, n_max, n_init, 3, ctypes.c_float(1.0),
                ctypes.c_uint64(141414), 500,
                u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                spk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                nw, ctypes.byref(pr),
            )
            dfit = abs(float(ref_out["fitness"]) - float(pr.fitness))
            dg   = abs(float(ref_out["g_inh_final"]) - float(pr.g_inh_final))
            max_dfit = max(max_dfit, dfit)
            max_dg   = max(max_dg, dg)
            checks.append({
                "dna": fname, "n_max": n_max,
                "ref_fit": round(float(ref_out["fitness"]), 5),
                "ift4a_fit": round(float(pr.fitness), 5),
                "abs_dfit": dfit, "abs_dg": dg,
            })

    verified = (max_dfit < 1e-4 and max_dg < 1e-5)
    print(f"Parity verified={verified} ({len(checks)}/4 checks) | max|dfit|={max_dfit:.3e} | max|dg|={max_dg:.3e}", flush=True)
    if not verified:
        for c in checks:
            print("  CHECK:", c)
        raise RuntimeError("Gate 0 v14 parity failed!")
    return {"verified": verified, "n_checks": len(checks), "max_abs_dfit": max_dfit, "max_abs_dg_inh": max_dg, "checks": checks}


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
    """Exact same 10-chapter 1,000,000 B K:8->256 1/2/3-Hop Savanna curriculum as IFT-3A."""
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


def ch_to_dict(c: ChapterMetrics4A) -> dict:
    return {
        "chapter_idx": int(c.chapter_idx), "cum_bytes": int(c.cum_bytes),
        "n_awake_end": int(c.n_awake_end),
        "repro_in_chapter": int(c.repro_in_chapter), "repro_cum": int(c.repro_cum),
        "resusc_in_chapter": int(c.resusc_in_chapter), "resusc_cum": int(c.resusc_cum),
        "load_growth_events_ch": int(c.load_growth_events_ch),
        "load_growth_events_cum": int(c.load_growth_events_cum),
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
        "mean_elig_post": round(float(c.mean_elig_post), 2),
        "mean_edges_eval": round(float(c.mean_edges_eval), 1),
        "w_sat_127_pct": round(float(c.w_sat_127_pct), 5),
        "s2_consol_pct": round(float(c.s2_consol_pct), 5),
        "filo_wired_pct": round(float(c.filo_wired_pct), 3),
        "filo_captured_pct": round(float(c.filo_captured_pct), 3),
        "active_col_occ_pct": round(float(c.active_col_occ_pct), 3),
        "cc_coact_hit_rate": round(float(c.cc_coact_hit_rate), 5),
        "filo_turnovers_ch": int(c.filo_turnovers_ch),
        "filo_turnovers_cum": int(c.filo_turnovers_cum),
        "bytes_per_sec": round(float(c.bytes_per_sec), 2),
        "wall_sec": round(float(c.wall_sec), 3),
        "cum_net_energy": round(float(c.cum_net_energy), 2),
    }


def eb_to_dict(eb: EbbinghausResult4A) -> dict:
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-only", action="store_true", help="Run Gate-0 parity + 10k-byte 262k speed probe only")
    ap.add_argument("--adult-chapters", type=int, default=5, help="Chapters (100k B each) for adult 65k/262k Arms 2 & 3")
    args = ap.parse_args()

    t0_all = time.time()
    lib = compile_ift4a_lib()
    parity = verify_v14_parity_gate(lib)

    prose = load_clean_prose()
    if args.bench_only:
        print("\n=== Speed Probe: Full Adult N_awake = 262,144 (1.00 GiB NVMe, 12 CPU threads, 20k B) ===", flush=True)
        u8_all, wid_all, wtgt_all, wcat_all, nw_ch, max_wins, p1, pn = build_multihop_1m_curriculum(prose, 1, 20000)
        pu8_1, pwid_1, pwtgt_1, nw_p1, ru8_1 = p1
        pu8_n, pwid_n, pwtgt_n, nw_pn, ru8_n = pn
        dna = np.fromfile(DNA_DIR / "v14_dend_armC_s3_seed303_H16.bin", dtype=np.float32)
        cms = (ChapterMetrics4A * 1)()
        eb = EbbinghausResult4A()
        u8_p, i8_p, i32_p, f32_p = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)
        for syn in (0, 1):
            rc = lib.ift4a_run_nvme_flight(
                dna.ctypes.data_as(f32_p), 16, 16,
                262144, 262144 - 64, 1, syn, 4, 0, 0, ctypes.c_float(0.20),
                ctypes.c_uint64(20260314), 12,
                b"/tmp/ift4a_bench.bin", b"/tmp/ift4a_bench.meta",
                1, 20000,
                u8_all.ctypes.data_as(u8_p), wid_all.ctypes.data_as(i32_p),
                wtgt_all.ctypes.data_as(i8_p), wcat_all.ctypes.data_as(u8_p),
                max_wins, nw_ch.ctypes.data_as(i32_p),
                len(pu8_1), pu8_1.ctypes.data_as(u8_p), pwid_1.ctypes.data_as(i32_p), pwtgt_1.ctypes.data_as(i8_p), nw_p1,
                len(ru8_1), ru8_1.ctypes.data_as(u8_p),
                len(pu8_n), pu8_n.ctypes.data_as(u8_p), pwid_n.ctypes.data_as(i32_p), pwtgt_n.ctypes.data_as(i8_p), nw_pn,
                len(ru8_n), ru8_n.ctypes.data_as(u8_p),
                cms, ctypes.byref(eb),
            )
            assert rc == 0
        for p in ("/tmp/ift4a_bench.bin", "/tmp/ift4a_bench.meta"):
            if os.path.exists(p): os.remove(p)
        return

    print("\n=== Building 10-Chapter Multi-Hop (1/2/3-Hop) 1,000,000 B Curriculum + Ebbinghaus Probes ===", flush=True)
    u8_all, wid_all, wtgt_all, wcat_all, nw_ch, max_wins, p1, pn = build_multihop_1m_curriculum(prose, 10, 100000)
    pu8_1, pwid_1, pwtgt_1, nw_p1, ru8_1 = p1
    pu8_n, pwid_n, pwtgt_n, nw_pn, ru8_n = pn

    out_path = RES_DIR / "ift4a_raw_flights.json"
    results = {
        "stage": "IFT-4A_AdultCortex_Percolation_StructuralSynaptogenesis",
        "zero_dna_evolution": True,
        "threads": 12,
        "spine_ca_cutoff": 0.20,
        "page_bytes": 4096,
        "page_fanout": 3180,
        "page_blocks": "24x124=2976 + 204 individual filopodia = 3180",
        "parity_gate_t500_vs_v14": parity,
        "arms": {},
    }

    def save_inc():
        out_path.write_text(json.dumps(results, indent=2))

    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i8_p = ctypes.POINTER(ctypes.c_int8)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    f32_p = ctypes.POINTER(ctypes.c_float)

    def run_arm(key, label, dna_name: str, n_total: int, n_init: int,
                adult_mode: int, syn_on: int, b_turn: int, growth_mode: int, grow_step: int,
                n_ch: int, bin_path: Path, meta_path: Path, keep_file: bool = False):
        print(f"\n>>> {label} ({dna_name}, N_init={n_init}, syn={syn_on}, gm={growth_mode}, {n_ch*100}k B) ...", flush=True)
        dna = np.fromfile(DNA_DIR / dna_name, dtype=np.float32)
        cms = (ChapterMetrics4A * n_ch)()
        eb  = EbbinghausResult4A()
        rc = lib.ift4a_run_nvme_flight(
            dna.ctypes.data_as(f32_p), 16, 16,
            n_total, n_init - 64,
            adult_mode, syn_on, b_turn, growth_mode, grow_step, ctypes.c_float(0.20),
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
            "label": label, "dna_file": dna_name,
            "n_total": n_total, "n_init": n_init,
            "adult_born_mode": bool(adult_mode),
            "synaptogenesis_on": bool(syn_on), "b_turn_per_axon": b_turn,
            "growth_mode": growth_mode, "grow_step": grow_step,
            "spine_ca_cutoff": 0.20, "num_chapters": n_ch,
            "nvme_file_name": bin_path.name if keep_file else "(scratch)",
            "chapters": [ch_to_dict(cms[i]) for i in range(n_ch)],
            "ebbinghaus": ebd,
        }
        save_inc()
        if not keep_file:
            for p in (bin_path, meta_path):
                if p.exists(): p.unlink()

    ach_s303 = 10  # Full 1,000,000 B (K: 8 -> 256) across ALL 4 arms on primary multi-hop genome s303!
    ach_s101 = args.adult_chapters  # 500,000 B replication across 65k & 262k on second seed s101!
    s303 = "v14_dend_armC_s3_seed303_H16.bin"
    s101 = "v14_dend_armC_s3_seed101_H16.bin"

    # ---- Arm 1: Infant Surplus-Only + ca=0.20 (2,048 -> growing, 1,000,000 B) ----
    run_arm("arm1_infant_surplus_s303", "Arm 1 (s303): Infant Surplus-Only + ca=0.20 (1M B)",
            s303, 262144, 2048, 0, 0, 0, 1, 48, 10,
            Path("/tmp/ift4a_arm1_s303.bin"), Path("/tmp/ift4a_arm1_s303.meta"), keep_file=False)
    run_arm("arm1_infant_surplus_s101", "Arm 1 (s101): Infant Surplus-Only + ca=0.20 (1M B)",
            s101, 262144, 2048, 0, 0, 0, 1, 48, 10,
            Path("/tmp/ift4a_arm1_s101.bin"), Path("/tmp/ift4a_arm1_s101.meta"), keep_file=False)

    # ---- Arm 2 vs Arm 3 at N_awake = 65,536 (p = 4.85% Percolation Cliff!) ----
    run_arm("arm2_adult65k_static_s303", "Arm 2 (s303): Adult-Born Static Random N=65,536 (1M B)",
            s303, 65536, 65536, 1, 0, 0, 0, 0, ach_s303,
            Path("/tmp/ift4a_arm2_65k_s303.bin"), Path("/tmp/ift4a_arm2_65k_s303.meta"), keep_file=False)
    run_arm("arm3_adult65k_synapto_s303", "Arm 3 (s303): Adult-Born + Structural Synaptogenesis N=65,536 (1M B)",
            s303, 65536, 65536, 1, 1, 4, 0, 0, ach_s303,
            Path("/tmp/ift4a_arm3_65k_s303.bin"), Path("/tmp/ift4a_arm3_65k_s303.meta"), keep_file=False)

    run_arm("arm2_adult65k_static_s101", "Arm 2 (s101): Adult-Born Static Random N=65,536 (500k B)",
            s101, 65536, 65536, 1, 0, 0, 0, 0, ach_s101,
            Path("/tmp/ift4a_arm2_65k_s101.bin"), Path("/tmp/ift4a_arm2_65k_s101.meta"), keep_file=False)
    run_arm("arm3_adult65k_synapto_s101", "Arm 3 (s101): Adult-Born + Structural Synaptogenesis N=65,536 (500k B)",
            s101, 65536, 65536, 1, 1, 4, 0, 0, ach_s101,
            Path("/tmp/ift4a_arm3_65k_s101.bin"), Path("/tmp/ift4a_arm3_65k_s101.meta"), keep_file=False)

    # ---- Arm 2 vs Arm 3 at N_awake = 262,144 (Full 1.00 GiB NVMe, p = 1.21% Deep Sub-Percolation!) ----
    run_arm("arm2_adult262k_static_s303", "Arm 2 (s303): Adult-Born Static Random N=262,144 (1M B, 1.0 GiB)",
            s303, 262144, 262144, 1, 0, 0, 0, 0, ach_s303,
            Path("/tmp/ift4a_arm2_262k_s303.bin"), Path("/tmp/ift4a_arm2_262k_s303.meta"), keep_file=False)
    run_arm("arm3_adult262k_synapto_s303", "Arm 3 (s303): Adult-Born + Structural Synaptogenesis N=262,144 (1M B, 1.0 GiB)",
            s303, 262144, 262144, 1, 1, 4, 0, 0, ach_s303,
            BRAIN_DIR / "brain_ift4a_adult262k_synapto_s303.bin",
            BRAIN_DIR / "brain_ift4a_adult262k_synapto_s303.meta", keep_file=True)

    run_arm("arm2_adult262k_static_s101", "Arm 2 (s101): Adult-Born Static Random N=262,144 (500k B, 1.0 GiB)",
            s101, 262144, 262144, 1, 0, 0, 0, 0, ach_s101,
            Path("/tmp/ift4a_arm2_262k_s101.bin"), Path("/tmp/ift4a_arm2_262k_s101.meta"), keep_file=False)
    run_arm("arm3_adult262k_synapto_s101", "Arm 3 (s101): Adult-Born + Structural Synaptogenesis N=262,144 (500k B, 1.0 GiB)",
            s101, 262144, 262144, 1, 1, 4, 0, 0, ach_s101,
            BRAIN_DIR / "brain_ift4a_adult262k_synapto_s101.bin",
            BRAIN_DIR / "brain_ift4a_adult262k_synapto_s101.meta", keep_file=True)

    # ---- Arm 4: Load/Crowding-Gated Neurogenesis + Structural Synaptogenesis (2,048 -> unbounded, 1M B) ----
    run_arm("arm4_loadgated_synapto_s303", "Arm 4 (s303): Load-Gated Neurogenesis + Synaptogenesis (1M B)",
            s303, 262144, 2048, 0, 1, 4, 2, 64, 10,
            BRAIN_DIR / "brain_ift4a_loadgated_1B_nvme.bin",
            BRAIN_DIR / "brain_ift4a_loadgated_1B_nvme.meta", keep_file=True)
    run_arm("arm4_loadgated_synapto_s101", "Arm 4 (s101): Load-Gated Neurogenesis + Synaptogenesis (1M B)",
            s101, 262144, 2048, 0, 1, 4, 2, 64, 10,
            BRAIN_DIR / "brain_ift4a_loadgated_s101_1B_nvme.bin",
            BRAIN_DIR / "brain_ift4a_loadgated_s101_1B_nvme.meta", keep_file=True)

    results["total_wall_s"] = round(time.time() - t0_all, 1)
    save_inc()
    print(f"\n=== IFT-4A Complete in {results['total_wall_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
