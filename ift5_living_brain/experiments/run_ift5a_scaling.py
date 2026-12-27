#!/usr/bin/env python3
"""
Starship IFT-5A: Zero-Retrain Adult Brain-Size Scaling Law (N = 4k -> 16k -> 65k -> 262k)
                 & Paired 1,000,000 B Full 1.00 GiB NVMe Head-to-Head vs IFT-4B
==========================================================================================
STRICTLY CPU + NVMe ONLY (OMP_NUM_THREADS=12, CUDA_VISIBLE_DEVICES="").
STRICTLY ZERO DNA EVOLUTION & ZERO DNA EDITS (frozen 2,008 B StreamLM v16 binaries!).

  Part 1: Adult Brain-Size Scaling Law (N = 4,096 -> 16,384 -> 65,536 -> 262,144)
          500,000 B (10 x 50k B chapters, K: 8 -> 192) with variable-length 1..4-byte
          shared-prefix keys, 1/2/3-hop Forward & Late-Grounded queries, and end-of-life
          Ch-1 Ebbinghaus 0->1->3-shot re-learning savings!
  Part 2: Paired 1,000,000 B (10 x 100k B, exact IFT-4B K: 8 -> 256 curriculum!) at
          full N = 262,144 (1.00 GiB NVMe) comparing native v16 dev_p[0..3] against
          IFT-4B's fixed 2,048-portal v14 baseline!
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
from test_gate0_ift5 import compile_ift5_lib, run_all_gate0_checks

ID_ALPHABET = np.arange(160, 192, dtype=np.uint8)
ACT_BYTES   = np.frombuffer(b"@#$%&*+=", dtype=np.uint8)
RESERVED    = b"?>@#$%&*+="

CAT_1HOP      = 0
CAT_2HOP      = 3
CAT_3HOP      = 8
CAT_2HOP_LATE = 9
CAT_3HOP_LATE = 10


class ChapterMetrics5(ctypes.Structure):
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
        ("g_inh_end", ctypes.c_float), ("deep_interior_frac", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("mean_deep_hid", ctypes.c_float),
        ("mean_elig_post", ctypes.c_float), ("mean_edges_eval", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("s2_consol_pct", ctypes.c_float),
        ("dyn_captured_pct", ctypes.c_float), ("gc_free_tile_pct", ctypes.c_float),
        ("cc_coact_hit_rate", ctypes.c_float),
        ("gc_dyn_assigns_cum", ctypes.c_longlong), ("gc_tile_assigns_cum", ctypes.c_longlong),
        ("bytes_per_sec", ctypes.c_float), ("wall_sec", ctypes.c_float),
        ("cum_net_energy", ctypes.c_float),
    ]


class EbbinghausResult5(ctypes.Structure):
    _fields_ = [
        ("ch1_0shot_acc", ctypes.c_float), ("ch1_1shot_acc", ctypes.c_float), ("ch1_3shot_acc", ctypes.c_float),
        ("novel_0shot_acc", ctypes.c_float), ("novel_1shot_acc", ctypes.c_float), ("novel_3shot_acc", ctypes.c_float),
        ("savings_1shot", ctypes.c_float), ("savings_3shot", ctypes.c_float),
        ("ch1_probe_tot", ctypes.c_int), ("novel_probe_tot", ctypes.c_int),
    ]


def bind_scaling_fn(lib: ctypes.CDLL) -> ctypes.CDLL:
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p  = ctypes.POINTER(ctypes.c_uint8)
    i8_p  = ctypes.POINTER(ctypes.c_int8)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    lib.ift5_run_scaling_flight.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int,
        u8_p, i32_p, i8_p, u8_p, ctypes.c_int, i32_p,
        ctypes.c_int, u8_p, i32_p, i8_p, ctypes.c_int,
        ctypes.c_int, u8_p,
        ctypes.c_int, u8_p, i32_p, i8_p, ctypes.c_int,
        ctypes.c_int, u8_p,
        ctypes.POINTER(ChapterMetrics5), ctypes.POINTER(EbbinghausResult5),
    ]
    lib.ift5_run_scaling_flight.restype = ctypes.c_int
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
    for ch in RESERVED:
        arr[arr == ch] = ord(" ")
    return arr


def _build_varlen_prefix_keys(rng: np.random.Generator, total_keys: int):
    """Build total_keys unique 1..4-byte shared-prefix keys (A, AB, ABC, ABD, ABCE) matching v16."""
    roots = [int(x) for x in ID_ALPHABET[:16]]
    ext   = [int(x) for x in ID_ALPHABET[16:]]
    keys = []
    seen = set()

    def add(k):
        t = tuple(k)
        if t in seen:
            return False
        seen.add(t); keys.append(k); return True

    for r in roots:
        add([r])
        for c1 in ext[:4]:
            add([r, c1])
            for c2 in ext[4:8]:
                add([r, c1, c2])
                if len(keys) >= total_keys:
                    break
            if len(keys) >= total_keys:
                break
        if len(keys) >= total_keys:
            break
    while len(keys) < total_keys:
        L = int(rng.choice([2, 3, 4], p=[0.35, 0.40, 0.25]))
        r = roots[int(rng.integers(0, len(roots)))]
        cand = [r] + [ext[int(rng.integers(0, len(ext)))] for _ in range(L - 1)]
        add(cand)
    order = rng.permutation(len(keys))
    return [keys[int(i)] for i in order[:total_keys]]


def build_v16_varlen_scaling_curriculum(prose: np.ndarray, num_chapters: int = 10, ch_len: int = 50000):
    """500,000 B (10 x 50k B) K: 8->192 variable-length 1..4-byte shared-prefix keys + Forward & Late-Grounded 1/2/3-hop."""
    rng = np.random.default_rng(20260516)
    n_prose = len(prose)
    all_keys = _build_varlen_prefix_keys(rng, 520)

    ch1_base_ids  = list(range(0, 8))
    ch1_base_acts = [int(i % 8) for i in range(8)]
    novel_ids     = list(range(480, 488))
    novel_acts    = [int((i + 3) % 8) for i in range(8)]

    chapter_k_new = [8, 8, 12, 12, 16, 16, 24, 24, 36, 36]  # sums to 192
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

        def emit_1hop(eid: int, act: int):
            nonlocal t
            kb = all_keys[eid]
            gap = int(rng.integers(1, 4))
            if t + len(kb) + gap + 1 > ch_len:
                emit_prose(ch_len - t); return
            for b in kb: u8[t] = b; t += 1
            t += gap
            u8[t] = ACT_BYTES[act]; t += 1

        def emit_ptr(e_ptr: int, e_dst: int):
            nonlocal t
            pb, db = all_keys[e_ptr], all_keys[e_dst]
            if t + 2 + len(pb) + 1 + len(db) + 1 > ch_len:
                emit_prose(ch_len - t); return
            u8[t] = ord(">"); t += 2
            for b in pb: u8[t] = b; t += 1
            t += 1
            for b in db: u8[t] = b; t += 1
            t += 1

        def emit_q(eid: int, tgt: int, cat: int, resp: int):
            nonlocal t, wc
            kb = all_keys[eid]
            if wc >= max_wins or t + 1 + len(kb) + 1 + resp > ch_len:
                emit_prose(ch_len - t); return
            u8[t] = ord("?"); t += 1
            for b in kb: u8[t] = b; t += 1
            t += 1
            wid[t:t+resp] = wc
            wtgt[wc] = tgt; wcat[wc] = cat; wc += 1; t += resp

        if ch == 0:
            base_ids, base_acts = list(ch1_base_ids), list(ch1_base_acts)
            p_off = 240
        else:
            k_new = chapter_k_new[ch]
            base_ids  = list(range(id_cursor, id_cursor + k_new))
            base_acts = [int(rng.integers(0, 8)) for _ in range(k_new)]
            id_cursor += k_new
            p_off = 240 + ch * 16

        # Split chapter pointers 50% Forward + 50% Late-Grounded!
        p2_fwd  = list(range(p_off, p_off + 4))
        p3_fwd  = list(range(p_off + 4, p_off + 8))
        p2_late = list(range(p_off + 8, p_off + 12))
        p3_late = list(range(p_off + 12, p_off + 16))

        half_b = max(2, len(base_ids) // 2)
        fwd_b_idx  = list(range(0, half_b))
        late_b_idx = list(range(half_b, len(base_ids)))

        p2_fwd_dst  = [fwd_b_idx[i % len(fwd_b_idx)] for i in range(len(p2_fwd))]
        p3_fwd_dst  = [i % len(p2_fwd) for i in range(len(p3_fwd))]
        p2_late_dst = [late_b_idx[i % len(late_b_idx)] for i in range(len(p2_late))]
        p3_late_dst = [i % len(p2_late) for i in range(len(p3_late))]

        # 1) Ground forward bases first, then emit forward pointers
        for bi in fwd_b_idx:
            emit_1hop(base_ids[bi], base_acts[bi]); emit_prose(int(rng.integers(6, 12)))
        for i, pid in enumerate(p2_fwd):
            emit_ptr(pid, base_ids[p2_fwd_dst[i]]); emit_prose(int(rng.integers(6, 12)))
        for i, pid in enumerate(p3_fwd):
            emit_ptr(pid, p2_fwd[p3_fwd_dst[i]]); emit_prose(int(rng.integers(6, 12)))

        # 2) LATE-GROUNDED: Emit > A B and > D A BEFORE grounding late bases!
        for i, pid in enumerate(p2_late):
            emit_ptr(pid, base_ids[p2_late_dst[i]]); emit_prose(int(rng.integers(6, 12)))
        for i, pid in enumerate(p3_late):
            emit_ptr(pid, p2_late[p3_late_dst[i]]); emit_prose(int(rng.integers(6, 12)))
        emit_prose(int(rng.integers(10, 16)))
        for bi in late_b_idx:
            emit_1hop(base_ids[bi], base_acts[bi]); emit_prose(int(rng.integers(6, 12)))

        while t < ch_len - 24 and wc < max_wins:
            emit_prose(int(rng.integers(10, 20)))
            r = float(rng.random())
            if r < 0.24:
                bi = int(rng.integers(0, len(base_ids)))
                emit_1hop(base_ids[bi], base_acts[bi])
            elif r < 0.34:
                if rng.random() < 0.5:
                    pi = int(rng.integers(0, len(p2_fwd)))
                    emit_ptr(p2_fwd[pi], base_ids[p2_fwd_dst[pi]])
                else:
                    pi = int(rng.integers(0, len(p2_late)))
                    emit_ptr(p2_late[pi], base_ids[p2_late_dst[pi]])
            elif r < 0.42:
                if rng.random() < 0.5:
                    pi = int(rng.integers(0, len(p3_fwd)))
                    emit_ptr(p3_fwd[pi], p2_fwd[p3_fwd_dst[pi]])
                else:
                    pi = int(rng.integers(0, len(p3_late)))
                    emit_ptr(p3_late[pi], p2_late[p3_late_dst[pi]])
            elif r < 0.68:
                bi = int(rng.integers(0, len(base_ids)))
                emit_q(base_ids[bi], base_acts[bi], CAT_1HOP, 4)
            elif r < 0.80:
                pi = int(rng.integers(0, len(p2_fwd)))
                emit_q(p2_fwd[pi], base_acts[p2_fwd_dst[pi]], CAT_2HOP, 10)
            elif r < 0.90:
                pi = int(rng.integers(0, len(p2_late)))
                emit_q(p2_late[pi], base_acts[p2_late_dst[pi]], CAT_2HOP_LATE, 10)
            elif r < 0.95:
                pi = int(rng.integers(0, len(p3_fwd)))
                emit_q(p3_fwd[pi], base_acts[p2_fwd_dst[p3_fwd_dst[pi]]], CAT_3HOP, 10)
            else:
                pi = int(rng.integers(0, len(p3_late)))
                emit_q(p3_late[pi], base_acts[p2_late_dst[p3_late_dst[pi]]], CAT_3HOP_LATE, 10)

        emit_prose(ch_len - t)
        nw_ch[ch] = wc

    def make_probe_rem(eids, acts, seed_off):
        rr = np.random.default_rng(seed_off)
        pu8, pwid, pwtgt = [], [], []
        wc = 0
        for _ in range(8):
            for idx in rr.permutation(len(eids)):
                for ch in b" Quiet ridge water. ": pu8.append(ch); pwid.append(-1)
                kb = all_keys[eids[int(idx)]]
                pu8.append(ord("?")); pwid.append(-1)
                for b in kb: pu8.append(b); pwid.append(-1)
                pu8.append(0); pwid.append(-1)
                for _ in range(4): pu8.append(0); pwid.append(wc)
                pwtgt.append(acts[int(idx)]); wc += 1
        ru8 = []
        for idx in rr.permutation(len(eids)):
            for ch in b" Steady river light. ": ru8.append(ch)
            kb = all_keys[eids[int(idx)]]
            ru8.extend(kb); ru8.extend([0, 0, int(ACT_BYTES[acts[int(idx)]])])
        for ch in b" Quiet ridge. ": ru8.append(ch)
        return (
            np.asarray(pu8, dtype=np.uint8), np.asarray(pwid, dtype=np.int32),
            np.asarray(pwtgt, dtype=np.int8), wc, np.asarray(ru8, dtype=np.uint8),
        )

    return u8_all, wid_all, wtgt_all, wcat_all, nw_ch, max_wins, make_probe_rem(ch1_base_ids, ch1_base_acts, 99501), make_probe_rem(novel_ids, novel_acts, 99502)


def build_exact_ift4b_1m_curriculum(prose: np.ndarray):
    """Exact same 1,000,000 B (10 x 100k B) K: 8->256 curriculum as IFT-4B for 100% paired comparison!"""
    sys.path.insert(0, str(REPO_ROOT / "ift4b_living_brain" / "experiments"))
    from run_ift4b_decrutched import build_multihop_1m_curriculum
    return build_multihop_1m_curriculum(prose, 10, 100000)


def ch_to_dict(c: ChapterMetrics5) -> dict:
    return {
        "chapter_idx": int(c.chapter_idx), "cum_bytes": int(c.cum_bytes), "n_awake": int(c.n_awake),
        "repro_in_chapter": int(c.repro_in_chapter), "repro_cum": int(c.repro_cum),
        "resusc_in_chapter": int(c.resusc_in_chapter), "resusc_cum": int(c.resusc_cum),
        "q1": [int(c.q1_ok), int(c.q1_tot)],
        "q2f": [int(c.q2f_ok), int(c.q2f_tot)], "q3f": [int(c.q3f_ok), int(c.q3f_tot)],
        "q2l": [int(c.q2l_ok), int(c.q2l_tot)], "q3l": [int(c.q3l_ok), int(c.q3l_tot)],
        "acc_1hop": round(float(c.acc_1hop), 5),
        "acc_2hop_fwd": round(float(c.acc_2hop_fwd), 5),
        "acc_3hop_fwd": round(float(c.acc_3hop_fwd), 5),
        "acc_2hop_late": round(float(c.acc_2hop_late), 5),
        "acc_3hop_late": round(float(c.acc_3hop_late), 5),
        "acc_all": round(float(c.acc_all), 5),
        "ch1_retention_acc": round(float(c.ch1_retention_acc), 5),
        "prose_silence": round(float(c.prose_silence), 5),
        "g_inh_end": round(float(c.g_inh_end), 4),
        "deep_interior_frac": round(float(c.deep_interior_frac), 4),
        "mean_active_hid": round(float(c.mean_active_hid), 3),
        "mean_deep_hid": round(float(c.mean_deep_hid), 3),
        "mean_elig_post": round(float(c.mean_elig_post), 2),
        "mean_edges_eval": round(float(c.mean_edges_eval), 1),
        "w_sat_127_pct": round(float(c.w_sat_127_pct), 5),
        "s2_consol_pct": round(float(c.s2_consol_pct), 5),
        "dyn_captured_pct": round(float(c.dyn_captured_pct), 3),
        "gc_free_tile_pct": round(float(c.gc_free_tile_pct), 3),
        "cc_coact_hit_rate": round(float(c.cc_coact_hit_rate), 5),
        "gc_dyn_assigns_cum": int(c.gc_dyn_assigns_cum),
        "gc_tile_assigns_cum": int(c.gc_tile_assigns_cum),
        "bytes_per_sec": round(float(c.bytes_per_sec), 1),
        "wall_sec": round(float(c.wall_sec), 2),
        "cum_net_energy": round(float(c.cum_net_energy), 2),
    }


def eb_to_dict(eb: EbbinghausResult5) -> dict:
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
    gate0 = run_all_gate0_checks()
    lib = bind_scaling_fn(compile_ift5_lib())

    prose = load_clean_prose()
    print("\n=== Building IFT-5A Curricula: (1) 500k B VarLen-Prefix Forward+Late + (2) 1M B Paired IFT-4B ===", flush=True)
    c500 = build_v16_varlen_scaling_curriculum(prose, 10, 50000)
    c1m  = build_exact_ift4b_1m_curriculum(prose)

    out_path = RES_DIR / "ift5a_scaling_flights.json"
    results = {
        "stage": "IFT-5A_NativeV16_Morphogenesis_ScalingLaw_And_1M_NVMe",
        "zero_dna_evolution": True,
        "zero_dna_edits": True,
        "zero_residual_constants": True,
        "threads": 12,
        "spine_ca_cutoff": 0.16,
        "gate0_preventive_suite": gate0,
        "scaling_500k_varlen": {},
        "paired_1m_262k_vs_ift4b": {},
    }

    def save_inc():
        out_path.write_text(json.dumps(results, indent=2))

    u8_p, i8_p, i32_p, f32_p = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)

    def run_flight(bucket: str, key: str, label: str, dna_name: str, n_total: int,
                   curr_tuple, ch_len: int, bin_path: Path, meta_path: Path, keep_file: bool):
        u8_all, wid_all, wtgt_all, wcat_all, nw_ch, max_wins, p1, pn = curr_tuple
        pu8_1, pwid_1, pwtgt_1, nw_p1, ru8_1 = p1
        pu8_n, pwid_n, pwtgt_n, nw_pn, ru8_n = pn
        n_ch = u8_all.shape[0]
        print(f"\n>>> {label} ({dna_name}, N={n_total}, {n_ch*ch_len//1000}k B) ...", flush=True)
        dna = np.fromfile(DNA_DIR / dna_name, dtype=np.float32)
        cms = (ChapterMetrics5 * n_ch)()
        eb  = EbbinghausResult5()
        rc = lib.ift5_run_scaling_flight(
            dna.ctypes.data_as(f32_p), 16, 16,
            n_total, 1, 4, ctypes.c_float(0.16),
            ctypes.c_uint64(20260314), 12,
            str(bin_path).encode("utf-8"), str(meta_path).encode("utf-8"),
            n_ch, ch_len,
            u8_all.ctypes.data_as(u8_p), wid_all.ctypes.data_as(i32_p),
            wtgt_all.ctypes.data_as(i8_p), wcat_all.ctypes.data_as(u8_p),
            max_wins, nw_ch.ctypes.data_as(i32_p),
            len(pu8_1), pu8_1.ctypes.data_as(u8_p), pwid_1.ctypes.data_as(i32_p), pwtgt_1.ctypes.data_as(i8_p), nw_p1,
            len(ru8_1), ru8_1.ctypes.data_as(u8_p),
            len(pu8_n), pu8_n.ctypes.data_as(u8_p), pwid_n.ctypes.data_as(i32_p), pwtgt_n.ctypes.data_as(i8_p), nw_pn,
            len(ru8_n), ru8_n.ctypes.data_as(u8_p),
            cms, ctypes.byref(eb),
        )
        assert rc == 0, f"Flight {key} failed rc={rc}"
        ebd = eb_to_dict(eb)
        print(
            f"  [Ebbinghaus {key}] Ch1 0->1->3shot: {100*ebd['ch1_0shot_acc']:.1f}%->{100*ebd['ch1_1shot_acc']:.1f}%->{100*ebd['ch1_3shot_acc']:.1f}% | "
            f"Novel: {100*ebd['novel_0shot_acc']:.1f}%->{100*ebd['novel_1shot_acc']:.1f}%->{100*ebd['novel_3shot_acc']:.1f}% | "
            f"Savings: 1shot={100*ebd['savings_1shot']:+.1f}pp, 3shot={100*ebd['savings_3shot']:+.1f}pp",
            flush=True,
        )
        results[bucket][key] = {
            "label": label, "dna_file": dna_name, "n_total": n_total,
            "num_chapters": n_ch, "chapter_len": ch_len,
            "nvme_file_name": bin_path.name if keep_file else "(scratch)",
            "chapters": [ch_to_dict(cms[i]) for i in range(n_ch)],
            "ebbinghaus": ebd,
        }
        save_inc()
        if not keep_file:
            for p in (bin_path, meta_path):
                if p.exists(): p.unlink()

    # ---- Part 1: Adult Brain-Size Scaling Law (N = 4k -> 16k -> 65k -> 262k, 500k B VarLen+Late) ----
    for tag, dna_f in (
        ("s3_seed101", "v16_dend_armC_s3_seed101_H16.bin"),
        ("s3_seed202", "v16_dend_armC_s3_seed202_H16.bin"),
    ):
        for N in (4096, 16384, 65536, 262144):
            key = f"scale_{tag}_N{N}"
            run_flight(
                "scaling_500k_varlen", key,
                f"v16 {tag} Adult N={N:,} (500k B VarLen+Fwd/Late)",
                dna_f, N, c500, 50000,
                Path(f"/tmp/ift5a_{key}.bin"), Path(f"/tmp/ift5a_{key}.meta"),
                keep_file=False,
            )

    # ---- Part 2: Paired 1,000,000 B Full 1.00 GiB NVMe Head-to-Head vs IFT-4B ----
    for tag, dna_f in (
        ("s3_seed101", "v16_dend_armC_s3_seed101_H16.bin"),
        ("s3_seed202", "v16_dend_armC_s3_seed202_H16.bin"),
    ):
        key = f"paired1m_{tag}_262k"
        run_flight(
            "paired_1m_262k_vs_ift4b", key,
            f"v16 {tag} Native Morphogenesis N=262,144 (1,000,000 B, 1.00 GiB NVMe)",
            dna_f, 262144, c1m, 100000,
            BRAIN_DIR / f"brain_ift5_v16_262k_{tag}.bin",
            BRAIN_DIR / f"brain_ift5_v16_262k_{tag}.meta",
            keep_file=True,
        )

    results["total_wall_s"] = round(time.time() - t0_all, 1)
    save_inc()
    print(f"\n=== IFT-5A Complete in {results['total_wall_s']}s -> {out_path.name} ===", flush=True)


if __name__ == "__main__":
    main()
