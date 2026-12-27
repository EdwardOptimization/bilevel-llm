#!/usr/bin/env python3
"""
Starship IFT-2A: StreamLM v13 (1,992 B) vs v12 (1,984 B) + Unbounded 1.04B-Synapse
NVMe Living-Neighbor Axon-Sprouting Brain (1,000,000 B) + Ebbinghaus Savings.
Strictly CPU + NVMe ONLY (OMP_NUM_THREADS=16, CUDA_VISIBLE_DEVICES="").
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

IFT2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = IFT2_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

from data.language_streams import WikiCorpus  # noqa: E402

ID_ALPHABET = np.arange(160, 192, dtype=np.uint8)
ACT_BYTES = np.frombuffer(b"@#$%&*+=", dtype=np.uint8)
RESERVED_BYTES = b"?>@#$%&*+="

CHAPTER_SPECS = [
    (1,  "Arithmetic Foundations",        8),
    (2,  "Multiplication & Powers",      16),
    (3,  "Boolean & Modular Logic",      24),
    (4,  "Atomic Elements I",            24),
    (5,  "Atomic Elements II & Physics", 24),
    (6,  "Geometry & Constants",         32),
    (7,  "Biology & Metabolism",         32),
    (8,  "Astronomy & Orbits",           32),
    (9,  "Computing & Information",      32),
    (10, "Synthesis & Scientific Laws",  32),
]


class ParityResultV2(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float),
        ("cum_net_energy", ctypes.c_float),
        ("energy_final", ctypes.c_float),
        ("g_inh_final", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float),
        ("mean_elig_post", ctypes.c_float),
        ("max_trophic", ctypes.c_float),
        ("ticks_alive", ctypes.c_int32),
        ("repro_count", ctypes.c_int32),
        ("awake_final", ctypes.c_int32),
        ("mitosis_total", ctypes.c_int32),
        ("known_1hop_tot", ctypes.c_int32),
        ("known_1hop_ok", ctypes.c_int32),
    ]


class ChapterMetricsV2(ctypes.Structure):
    _fields_ = [
        ("chapter_idx", ctypes.c_int32),
        ("cum_bytes", ctypes.c_int32),
        ("n_awake_end", ctypes.c_int32),
        ("repro_in_chapter", ctypes.c_int32),
        ("repro_cum", ctypes.c_int32),
        ("resuscitations_in_chapter", ctypes.c_int32),
        ("resuscitations_cum", ctypes.c_int32),
        ("cur_queries_tot", ctypes.c_int32),
        ("cur_queries_ok", ctypes.c_int32),
        ("ch1_probe_tot", ctypes.c_int32),
        ("ch1_probe_ok", ctypes.c_int32),
        ("ch1_probe_spoke", ctypes.c_int32),
        ("cur_chapter_acc", ctypes.c_float),
        ("ch1_retention_acc", ctypes.c_float),
        ("ch1_spoke_rate", ctypes.c_float),
        ("prose_silence", ctypes.c_float),
        ("g_inh_end", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float),
        ("mean_elig_post", ctypes.c_float),
        ("mean_edges_eval", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float),
        ("s2_consol_pct", ctypes.c_float),
        ("live_fanout_frac", ctypes.c_float),
        ("bytes_per_sec", ctypes.c_float),
        ("wall_sec", ctypes.c_float),
        ("cum_net_energy", ctypes.c_float),
    ]


class EbbinghausResult(ctypes.Structure):
    _fields_ = [
        ("ch1_0shot_acc", ctypes.c_float),
        ("ch1_1shot_acc", ctypes.c_float),
        ("ch1_3shot_acc", ctypes.c_float),
        ("novel_0shot_acc", ctypes.c_float),
        ("novel_1shot_acc", ctypes.c_float),
        ("novel_3shot_acc", ctypes.c_float),
        ("savings_1shot", ctypes.c_float),
        ("savings_3shot", ctypes.c_float),
        ("ch1_probe_tot", ctypes.c_int32),
        ("novel_probe_tot", ctypes.c_int32),
    ]


def compile_ift2_lib() -> ctypes.CDLL:
    so_dir = Path(os.environ.get("IFT2_SO_DIR", "/tmp/ift2_so"))
    so_dir.mkdir(parents=True, exist_ok=True)
    src = IFT2_ROOT / "engine" / "ift2_marathon.cpp"
    hdr = IFT2_ROOT / "core" / "nvme_living_brain_ift2.hpp"
    so = so_dir / "libift2_marathon.so"
    if not so.exists() or max(src.stat().st_mtime, hdr.stat().st_mtime) > so.stat().st_mtime:
        subprocess.run([
            "g++", "-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math",
            "-std=c++17", "-shared", "-fPIC", "-fopenmp", "-Wall", "-Wextra",
            str(src), "-o", str(so),
        ], check=True)
    lib = ctypes.CDLL(str(so))
    lib.ift2_parity_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ParityResultV2),
    ]
    lib.ift2_parity_eval.restype = ctypes.c_int
    lib.ift2_run_dense_marathon.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ChapterMetricsV2), ctypes.POINTER(EbbinghausResult),
    ]
    lib.ift2_run_dense_marathon.restype = ctypes.c_int
    lib.ift2_run_nvme_marathon.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ChapterMetricsV2), ctypes.POINTER(EbbinghausResult),
    ]
    lib.ift2_run_nvme_marathon.restype = ctypes.c_int
    return lib


def get_clean_prose() -> np.ndarray:
    wiki = WikiCorpus()
    texts = []
    for sp in sorted(wiki.splits.keys()):
        for it in wiki.splits[sp]:
            texts.append(wiki.tok.decode(it["ids"]) if isinstance(it, dict) and "ids" in it else str(it))
    raw = "\n".join(texts).encode("utf-8", errors="ignore")
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    arr[arr == 0] = ord(" ")
    arr[arr >= 128] = ord(" ")
    for ch in RESERVED_BYTES:
        arr[arr == ch] = ord(" ")
    return arr


def encode_entity_id(idx: int) -> Tuple[int, int]:
    return int(ID_ALPHABET[(idx >> 5) & 31]), int(ID_ALPHABET[idx & 31])


def build_curriculum_with_ebbinghaus(
    prose: np.ndarray, chapter_len: int = 100_000, seed: int = 20261227,
) -> Dict[str, Any]:
    """
    Identical 10-chapter curriculum to IFT-1A (for exact apples-to-apples comparison)
    PLUS Ebbinghaus 1-shot & 3-shot reminder/probe streams for Ch-1 childhood entities (0..7)
    vs 8 brand-new unseen stranger entities (disjoint from all 256 curriculum IDs).
    """
    rng = np.random.default_rng(seed)
    n_prose = len(prose)
    p_pos = int(rng.integers(0, max(1, n_prose - 1)))

    total_K = sum(sp[2] for sp in CHAPTER_SPECS)  # 256
    # Draw 264 disjoint IDs: first 256 identical to IFT-1A if drawn with same rng?
    # Draw 256 first (exact match to IFT-1A!), then draw 8 disjoint novel IDs from remaining 768!
    perm_ids = rng.choice(1024, size=total_K, replace=False)
    used_set = set(int(x) for x in perm_ids)
    rem_ids = np.array([i for i in range(1024) if i not in used_set], dtype=np.int32)
    novel_rng = np.random.default_rng(seed + 99991)
    novel_ids = novel_rng.choice(rem_ids, size=8, replace=False)

    entity_bytes = np.array([encode_entity_id(int(i)) for i in perm_ids], dtype=np.uint8)
    novel_bytes = np.array([encode_entity_id(int(i)) for i in novel_ids], dtype=np.uint8)
    novel_tgts = np.arange(8, dtype=np.int8)
    novel_rng.shuffle(novel_tgts)

    entity_tgts = np.zeros(total_K, dtype=np.int8)
    off = 0
    for _, _, k_new in CHAPTER_SPECS:
        tgts = np.tile(np.arange(8, dtype=np.int8), (k_new + 7) // 8)[:k_new]
        rng.shuffle(tgts)
        entity_tgts[off : off + k_new] = tgts
        off += k_new

    num_chapters = len(CHAPTER_SPECS)
    max_wins_per_ch = chapter_len // 10
    u8_all = np.zeros((num_chapters, chapter_len), dtype=np.uint8)
    wid_all = np.full((num_chapters, chapter_len), -1, dtype=np.int32)
    wtgt_all = np.full((num_chapters, max_wins_per_ch), -1, dtype=np.int8)
    num_wins_ch = np.zeros(num_chapters, dtype=np.int32)

    k_cursor = 0
    for ch_idx, (ch_num, ch_name, k_new) in enumerate(CHAPTER_SPECS):
        e_lo, e_hi = k_cursor, k_cursor + k_new
        k_cursor = e_hi
        u8, wid, wtgt = u8_all[ch_idx], wid_all[ch_idx], wtgt_all[ch_idx]
        t, w_cnt = 0, 0

        def emit_prose(n: int) -> None:
            nonlocal t, p_pos
            nw = min(n, chapter_len - t)
            if nw <= 0:
                return
            if p_pos + nw <= n_prose:
                u8[t : t + nw] = prose[p_pos : p_pos + nw]
                p_pos += nw
            else:
                k1 = n_prose - p_pos
                u8[t : t + k1] = prose[p_pos:]
                rem = nw - k1
                u8[t + k1 : t + nw] = prose[:rem]
                p_pos = rem
            t += nw

        def emit_rule(e: int) -> None:
            nonlocal t
            gap = int(rng.integers(1, 5))
            need = 3 + gap
            if t + need > chapter_len:
                emit_prose(chapter_len - t)
                return
            u8[t], u8[t + 1] = entity_bytes[e, 0], entity_bytes[e, 1]
            u8[t + 2 : t + 2 + gap] = 0
            u8[t + 2 + gap] = ACT_BYTES[int(entity_tgts[e])]
            t += need

        def emit_query(e: int, resp_ticks: int = 4) -> None:
            nonlocal t, w_cnt
            need = 4 + resp_ticks
            if w_cnt >= max_wins_per_ch or t + need > chapter_len:
                emit_prose(chapter_len - t)
                return
            u8[t] = ord("?")
            u8[t + 1], u8[t + 2], u8[t + 3] = entity_bytes[e, 0], entity_bytes[e, 1], 0
            t += 4
            w = w_cnt
            w_cnt += 1
            wtgt[w] = entity_tgts[e]
            wid[t : t + resp_ticks] = w
            u8[t : t + resp_ticks] = 0
            t += resp_ticks

        hdr = f" Chapter {ch_num} {ch_name} ".encode("ascii", errors="ignore")
        for b in hdr:
            if t < chapter_len:
                u8[t] = b if b not in RESERVED_BYTES else ord(" ")
                t += 1

        cur_entities = np.arange(e_lo, e_hi, dtype=np.int32)
        for _ in range(2):
            for e in rng.permutation(cur_entities):
                emit_rule(int(e))
                emit_prose(int(rng.integers(8, 16)))

        while t + 28 < chapter_len and w_cnt < max_wins_per_ch:
            e = int(rng.choice(cur_entities))
            if rng.random() < 0.45:
                emit_rule(e)
            else:
                emit_query(e, resp_ticks=4)
            emit_prose(int(rng.integers(8, 18)))
        emit_prose(chapter_len - t)
        num_wins_ch[ch_idx] = w_cnt

    def build_probe_and_reminder(eb_arr: np.ndarray, tgts: np.ndarray, salt: int) -> Dict[str, Any]:
        prng = np.random.default_rng(seed + salt)
        probe_len = 2400
        u8_p = np.zeros(probe_len, dtype=np.uint8)
        wid_p = np.full(probe_len, -1, dtype=np.int32)
        wtgt_p = np.full(128, -1, dtype=np.int8)
        tp, wp = 0, 0
        u8_p[tp : tp + 32] = prose[:32]
        tp += 32
        for rep in range(8):
            for e in prng.permutation(len(eb_arr)):
                if tp + 22 > probe_len:
                    break
                u8_p[tp] = ord("?")
                u8_p[tp + 1], u8_p[tp + 2], u8_p[tp + 3] = eb_arr[int(e), 0], eb_arr[int(e), 1], 0
                tp += 4
                wtgt_p[wp] = tgts[int(e)]
                wid_p[tp : tp + 4] = wp
                u8_p[tp : tp + 4] = 0
                wp += 1
                tp += 4
                u8_p[tp : tp + 12] = prose[100 + (rep * 97 + int(e) * 13 + salt) % (n_prose - 200) :][:12]
                tp += 12

        # Single-shot reminder pass: exactly 1 exposure of each of the 8 entities
        rem_buf: List[int] = list(prose[200 : 220])
        for e in range(len(eb_arr)):
            rem_buf.extend([int(eb_arr[e, 0]), int(eb_arr[e, 1]), 0, 0, int(ACT_BYTES[int(tgts[e])])])
            rem_buf.extend(int(x) for x in prose[300 + e * 23 : 300 + e * 23 + 12])
        return {
            "u8_probe": np.ascontiguousarray(u8_p[:tp]),
            "wid_probe": np.ascontiguousarray(wid_p[:tp]),
            "wtgt_probe": np.ascontiguousarray(wtgt_p[:wp]),
            "num_probe_wins": wp,
            "u8_rem": np.ascontiguousarray(np.array(rem_buf, dtype=np.uint8)),
        }

    ch1_eb = build_probe_and_reminder(entity_bytes[:8], entity_tgts[:8], salt=111)
    nov_eb = build_probe_and_reminder(novel_bytes, novel_tgts, salt=222)

    return {
        "u8_all": np.ascontiguousarray(u8_all),
        "wid_all": np.ascontiguousarray(wid_all),
        "wtgt_all": np.ascontiguousarray(wtgt_all),
        "num_wins_ch": np.ascontiguousarray(num_wins_ch),
        "max_wins_per_ch": max_wins_per_ch,
        "chapter_len": chapter_len,
        "num_chapters": num_chapters,
        "ch1": ch1_eb,
        "novel": nov_eb,
    }


def verify_v13_parity(lib_ift2: ctypes.CDLL, dna_v13: np.ndarray) -> Dict[str, Any]:
    ref_dir = Path(os.environ.get("V13_REF_DIR", str(REPO_ROOT.parent.parent / "bilevel-llm-repo" / "streamlm_v13")))
    ref_so = Path(os.environ.get("IFT2_SO_DIR", "/tmp/ift2_so")) / "libv13_ref_cpu32.so"
    if not (ref_dir / "engine" / "streamlm_v13_cpu.cpp").exists():
        return {"verified": False, "reason": "v13_ref_not_found"}
    if not ref_so.exists():
        subprocess.run([
            "g++", "-O3", "-march=native", "-ffp-contract=off", "-std=c++17",
            "-shared", "-fPIC", "-fopenmp", f"-I{ref_dir}",
            str(ref_dir / "engine" / "streamlm_v13_cpu.cpp"), "-o", str(ref_so),
        ], check=True)
    sys.path.insert(0, str(ref_dir / "data"))
    from symbolic_ecology_v13 import SymbolicEcologyGeneratorV13, _bind_cpu_lib, eval_pop_on_batch_v13

    lib_v13 = _bind_cpu_lib(ctypes.CDLL(str(ref_so)))
    gen = SymbolicEcologyGeneratorV13()
    batch = gen.generate_batch("test", B=2, T=500, stage=1, arm="C", seed=42123, K=12)

    def mix64(z: int) -> int:
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    life_seed = mix64(42123 ^ (1 * 0x9E3779B97F4A7C15))
    max_dfit, max_dg = 0.0, 0.0
    checks = []
    for n_max, n_hid in [(192, 128), (512, 448)]:
        r_ref = eval_pop_on_batch_v13(
            lib_v13, dna_v13[None, :], 16, 16, n_max, n_hid, 1, 42123, batch,
            use_gpu=False, plasticity_on=True, mitosis_on=True, num_threads=16, ramp=1.0,
        )[0, 0]
        res = ParityResultV2()
        lib_ift2.ift2_parity_eval(
            dna_v13.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 16, 16, 13,
            n_max, n_hid, 1, ctypes.c_float(1.0), ctypes.c_uint64(life_seed), 500,
            batch["u8"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["spk"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            batch["win_id"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            batch["win_tgt"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["win_cat"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(batch["num_wins"][0]), 1, 1, 16, ctypes.byref(res),
        )
        dfit = abs(float(r_ref["fitness"]) - float(res.fitness))
        dg = abs(float(r_ref["g_inh_final"]) - float(res.g_inh_final))
        max_dfit, max_dg = max(max_dfit, dfit), max(max_dg, dg)
        checks.append({"n_max": n_max, "ref_fit": round(float(r_ref["fitness"]), 5),
                       "ift2_fit": round(float(res.fitness), 5), "abs_dfit": dfit, "abs_dg": dg})
    return {"verified": max_dfit < 1e-4, "max_abs_dfit": max_dfit, "max_abs_dg_inh": max_dg, "checks": checks}


def struct_to_dict(obj: Any) -> Dict[str, Any]:
    out = {}
    for k, _ in obj._fields_:
        v = getattr(obj, k)
        out[k] = int(v) if isinstance(v, int) else round(float(v), 5)
    return out


def main() -> None:
    t0_all = time.time()
    threads = int(os.environ.get("OMP_NUM_THREADS", "16"))
    brain_dir = Path(os.environ.get("IFT2_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
    brain_dir.mkdir(parents=True, exist_ok=True)
    res_dir = IFT2_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    lib = compile_ift2_lib()
    dna_v12 = np.ascontiguousarray(np.frombuffer((IFT2_ROOT / "dna" / "v12_dend_armC_s1_seed303_H16.bin").read_bytes(), dtype=np.float32).copy())
    dna_v13 = np.ascontiguousarray(np.frombuffer((IFT2_ROOT / "dna" / "v13_dend_armC_s1_seed303_H16.bin").read_bytes(), dtype=np.float32).copy())

    print("=== [Gate 0] Exact T=500 StreamLM v13 (1,992 B) Additive PV+ Parity ===", flush=True)
    parity = verify_v13_parity(lib, dna_v13)
    print(f"Parity verified={parity['verified']} | max|dfit|={parity.get('max_abs_dfit', -1):.3e} | max|dg|={parity.get('max_abs_dg_inh', -1):.3e}", flush=True)
    if not parity["verified"]:
        raise RuntimeError(f"v13 parity gate failed: {parity}")

    print("\n=== Building 10-Chapter Curriculum (1,000,000 B) + Ebbinghaus Savings Probes ===", flush=True)
    prose = get_clean_prose()
    curr = build_curriculum_with_ebbinghaus(prose, chapter_len=100_000, seed=20261227)

    out_path = res_dir / "ift2a_marathon.json"
    out_json: Dict[str, Any] = {
        "stage": "IFT-2A_v13_and_Unbounded_1B_NVMe_Living_Neighbor_Sprouting",
        "threads": threads,
        "parity_gate_t500_vs_v13": parity,
        "arms": {},
    }
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        if isinstance(prev, dict) and "arms" in prev:
            out_json["arms"].update(prev["arms"])

    def save_progress() -> None:
        out_path.write_text(json.dumps(out_json, indent=2))

    # Arm 1: v13 Fixed Pool N=4,096 int8 (1,000,000 B, exact v13 ca_cut=0.04)
    if "v13_fixed_4096_int8" not in out_json["arms"]:
        print("\n>>> Arm 1: StreamLM v13 (1,992 B) Fixed N=4,096 int8_nearest (1,000,000 B) ...", flush=True)
        out_m = (ChapterMetricsV2 * 10)()
        eb = EbbinghausResult()
        lib.ift2_run_dense_marathon(
            dna_v13.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 16, 16, 13,
            4096, 4032, 1, ctypes.c_float(0.04), ctypes.c_uint64(777001), threads,
            10, curr["chapter_len"],
            curr["u8_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["wid_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["wtgt_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            curr["max_wins_per_ch"], curr["num_wins_ch"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(curr["ch1"]["u8_probe"]), curr["ch1"]["u8_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["ch1"]["wid_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["ch1"]["wtgt_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), curr["ch1"]["num_probe_wins"],
            len(curr["ch1"]["u8_rem"]), curr["ch1"]["u8_rem"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            len(curr["novel"]["u8_probe"]), curr["novel"]["u8_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["novel"]["wid_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["novel"]["wtgt_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), curr["novel"]["num_probe_wins"],
            len(curr["novel"]["u8_rem"]), curr["novel"]["u8_rem"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_m, ctypes.byref(eb),
        )
        eb_d = struct_to_dict(eb)
        print(f"  [Ebbinghaus v13 Fixed 4096] Ch1 0->1->3shot: {eb_d['ch1_0shot_acc']:.1%}->{eb_d['ch1_1shot_acc']:.1%}->{eb_d['ch1_3shot_acc']:.1%} | "
              f"Novel: {eb_d['novel_0shot_acc']:.1%}->{eb_d['novel_1shot_acc']:.1%}->{eb_d['novel_3shot_acc']:.1%} | "
              f"Savings: 1shot={eb_d['savings_1shot']:+.1%}, 3shot={eb_d['savings_3shot']:+.1%}", flush=True)
        out_json["arms"]["v13_fixed_4096_int8"] = {
            "label": "v13 (1,992 B) Fixed N=4,096 int8",
            "dna_version": 13, "dna_bytes": 1992, "n_max": 4096, "n_init_awake": 4096,
            "spine_ca_cutoff": 0.04,
            "chapters": [struct_to_dict(out_m[i]) for i in range(10)],
            "ebbinghaus": eb_d,
        }
        save_progress()

    # Arm 2: Finding #4 Spine-Ca O(1) Cutoff Ablation on v13 Fixed N=4,096 (300k B)
    if "v13_fixed_4096_ca025_ablation" not in out_json["arms"]:
        print("\n>>> Arm 2 (Finding #4 Ablation): v13 Fixed N=4,096 with O(1) spine_ca_cutoff=0.25 (300k B) ...", flush=True)
        out_m = (ChapterMetricsV2 * 3)()
        eb = EbbinghausResult()
        lib.ift2_run_dense_marathon(
            dna_v13.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 16, 16, 13,
            4096, 4032, 1, ctypes.c_float(0.25), ctypes.c_uint64(777001), threads,
            3, curr["chapter_len"],
            curr["u8_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["wid_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["wtgt_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            curr["max_wins_per_ch"], curr["num_wins_ch"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(curr["ch1"]["u8_probe"]), curr["ch1"]["u8_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["ch1"]["wid_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["ch1"]["wtgt_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), curr["ch1"]["num_probe_wins"],
            0, curr["ch1"]["u8_rem"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            0, curr["novel"]["u8_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["novel"]["wid_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["novel"]["wtgt_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), 0,
            0, curr["novel"]["u8_rem"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_m, ctypes.byref(eb),
        )
        out_json["arms"]["v13_fixed_4096_ca025_ablation"] = {
            "label": "v13 Fixed N=4,096 (spine_ca_cutoff=0.25 ablation)",
            "dna_version": 13, "dna_bytes": 1992, "n_max": 4096, "n_init_awake": 4096,
            "spine_ca_cutoff": 0.25,
            "chapters": [struct_to_dict(out_m[i]) for i in range(3)],
        }
        save_progress()

    # Arm 3: v12 Unbounded 1.04B NVMe Living-Neighbor Growing Brain (1,000,000 B, n_init=2,048, +48/surplus -> 65k+)
    if "v12_nvme_1B_living_sprout" not in out_json["arms"]:
        nvme_bin_v12 = brain_dir / "brain_ift2_v12_1B_nvme.bin"
        nvme_meta_v12 = brain_dir / "brain_ift2_v12_1B_nvme.meta"
        print("\n>>> Arm 3: v12 (1,984 B) Unbounded 1.04B NVMe Living-Neighbor Growing Brain (1,000,000 B, NO 16k cap!) ...", flush=True)
        out_m = (ChapterMetricsV2 * 10)()
        eb = EbbinghausResult()
        rc = lib.ift2_run_nvme_marathon(
            str(nvme_bin_v12).encode("utf-8"), str(nvme_meta_v12).encode("utf-8"),
            dna_v12.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 16, 16, 12,
            262144, 2048 - 64, 48, ctypes.c_float(0.04), ctypes.c_uint64(777001), threads,
            10, curr["chapter_len"],
            curr["u8_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["wid_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["wtgt_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            curr["max_wins_per_ch"], curr["num_wins_ch"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(curr["ch1"]["u8_probe"]), curr["ch1"]["u8_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["ch1"]["wid_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["ch1"]["wtgt_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), curr["ch1"]["num_probe_wins"],
            len(curr["ch1"]["u8_rem"]), curr["ch1"]["u8_rem"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            len(curr["novel"]["u8_probe"]), curr["novel"]["u8_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["novel"]["wid_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["novel"]["wtgt_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), curr["novel"]["num_probe_wins"],
            len(curr["novel"]["u8_rem"]), curr["novel"]["u8_rem"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_m, ctypes.byref(eb),
        )
        if rc != 0:
            raise RuntimeError(f"v12 NVMe 1B failed rc={rc}")
        eb_d = struct_to_dict(eb)
        print(f"  [Ebbinghaus v12 NVMe 1B] Ch1 0->1->3shot: {eb_d['ch1_0shot_acc']:.1%}->{eb_d['ch1_1shot_acc']:.1%}->{eb_d['ch1_3shot_acc']:.1%} | "
              f"Novel: {eb_d['novel_0shot_acc']:.1%}->{eb_d['novel_1shot_acc']:.1%}->{eb_d['novel_3shot_acc']:.1%} | "
              f"Savings: 1shot={eb_d['savings_1shot']:+.1%}, 3shot={eb_d['savings_3shot']:+.1%}", flush=True)
        out_json["arms"]["v12_nvme_1B_living_sprout"] = {
            "label": "v12 Unbounded 1.04B NVMe Living-Neighbor Growing",
            "dna_version": 12, "dna_bytes": 1984, "n_total": 262144, "fanout_int8": 3968,
            "total_synapses": 262144 * 3968, "nvme_file_bytes": nvme_bin_v12.stat().st_size,
            "nvme_file_name": nvme_bin_v12.name, "n_init_awake": 2048, "surplus_grow_step": 48,
            "spine_ca_cutoff": 0.04,
            "chapters": [struct_to_dict(out_m[i]) for i in range(10)],
            "ebbinghaus": eb_d,
        }
        save_progress()

    # Arm 4: v13 Unbounded 1.04B NVMe Living-Neighbor Growing Brain (1,000,000 B -> brain_ift2_1B_nvme.bin!)
    if "v13_nvme_1B_living_sprout" not in out_json["arms"]:
        nvme_bin_v13 = brain_dir / "brain_ift2_1B_nvme.bin"
        nvme_meta_v13 = brain_dir / "brain_ift2_1B_nvme.meta"
        print("\n>>> Arm 4: v13 (1,992 B) Unbounded 1.04B NVMe Living-Neighbor Growing Brain (1,000,000 B -> brain_ift2_1B_nvme.bin!) ...", flush=True)
        out_m = (ChapterMetricsV2 * 10)()
        eb = EbbinghausResult()
        rc = lib.ift2_run_nvme_marathon(
            str(nvme_bin_v13).encode("utf-8"), str(nvme_meta_v13).encode("utf-8"),
            dna_v13.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 16, 16, 13,
            262144, 2048 - 64, 48, ctypes.c_float(0.04), ctypes.c_uint64(777001), threads,
            10, curr["chapter_len"],
            curr["u8_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["wid_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["wtgt_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            curr["max_wins_per_ch"], curr["num_wins_ch"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(curr["ch1"]["u8_probe"]), curr["ch1"]["u8_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["ch1"]["wid_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["ch1"]["wtgt_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), curr["ch1"]["num_probe_wins"],
            len(curr["ch1"]["u8_rem"]), curr["ch1"]["u8_rem"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            len(curr["novel"]["u8_probe"]), curr["novel"]["u8_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["novel"]["wid_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["novel"]["wtgt_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), curr["novel"]["num_probe_wins"],
            len(curr["novel"]["u8_rem"]), curr["novel"]["u8_rem"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_m, ctypes.byref(eb),
        )
        if rc != 0:
            raise RuntimeError(f"v13 NVMe 1B failed rc={rc}")
        eb_d = struct_to_dict(eb)
        print(f"  [Ebbinghaus v13 NVMe 1B] Ch1 0->1->3shot: {eb_d['ch1_0shot_acc']:.1%}->{eb_d['ch1_1shot_acc']:.1%}->{eb_d['ch1_3shot_acc']:.1%} | "
              f"Novel: {eb_d['novel_0shot_acc']:.1%}->{eb_d['novel_1shot_acc']:.1%}->{eb_d['novel_3shot_acc']:.1%} | "
              f"Savings: 1shot={eb_d['savings_1shot']:+.1%}, 3shot={eb_d['savings_3shot']:+.1%}", flush=True)
        out_json["arms"]["v13_nvme_1B_living_sprout"] = {
            "label": "v13 Unbounded 1.04B NVMe Living-Neighbor Growing",
            "dna_version": 13, "dna_bytes": 1992, "n_total": 262144, "fanout_int8": 3968,
            "total_synapses": 262144 * 3968, "nvme_file_bytes": nvme_bin_v13.stat().st_size,
            "nvme_file_name": nvme_bin_v13.name, "n_init_awake": 2048, "surplus_grow_step": 48,
            "spine_ca_cutoff": 0.04,
            "chapters": [struct_to_dict(out_m[i]) for i in range(10)],
            "ebbinghaus": eb_d,
        }
        save_progress()

    out_json["elapsed_sec"] = round(time.time() - t0_all, 1)
    save_progress()
    print(f"\n=== IFT-2A Complete in {out_json['elapsed_sec']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
