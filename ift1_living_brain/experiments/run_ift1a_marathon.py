#!/usr/bin/env python3
"""
Starship IFT-1A: 1,000,000-Byte Non-Stop Life, Growth & Childhood-Retention Marathon
  - Exact StreamLM v12 Zero-N_hid PV+ Somatic Shunting Homeostasis (T=500 parity gate)
  - 10-Chapter Continuous Deterministic Curriculum (100,000 B/chapter = 1,000,000 B)
    accumulating K = 8 -> 24 -> 48 -> 72 -> 96 -> 128 -> 160 -> 192 -> 224 -> 256
    deterministic math/logic/science mappings embedded in clean English prose.
  - Chapter-1 (8 childhood mappings) is NEVER re-taught after 100k bytes; probed
    non-destructively (fast-state clone, plasticity_on=False) at every 100k checkpoint.
  - Compares:
      0. Unmodified Infant (native v12 mitosis only, n_awake=96) -> Finding #1 check
      1. Fixed Pool N=256 (int8_nearest)
      2. Fixed Pool N=4,096 (FP32)
      3. Fixed Pool N=4,096 (int8_nearest)
      4. Fixed Pool N=16,384 (int8_nearest, 268.4M synapses)
      5. Growing Infant-to-Adult Brain (n_awake: 96 -> 16,384, +16/surplus, int8_nearest)
      6. Persistent 4KB-Page Fixed-Fanout NVMe/mmap 1B-Synapse Brain
         (N=262,144, 3,968 int8 syn/neuron = 1.04B synapses = 1.0 GiB on NVMe)
  - Strictly CPU + NVMe ONLY (zero CUDA/GPU).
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

IFT1_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = IFT1_ROOT.parent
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
]  # Cumulative K: 8 -> 24 -> 48 -> 72 -> 96 -> 128 -> 160 -> 192 -> 224 -> 256


class ParityResult(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float),
        ("cum_net_energy", ctypes.c_float),
        ("energy_final", ctypes.c_float),
        ("g_inh_final", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float),
        ("max_trophic", ctypes.c_float),
        ("ticks_alive", ctypes.c_int32),
        ("repro_count", ctypes.c_int32),
        ("awake_final", ctypes.c_int32),
        ("mitosis_total", ctypes.c_int32),
        ("known_1hop_tot", ctypes.c_int32),
        ("known_1hop_ok", ctypes.c_int32),
    ]


class ChapterMetrics(ctypes.Structure):
    _fields_ = [
        ("chapter_idx", ctypes.c_int32),
        ("cum_bytes", ctypes.c_int32),
        ("n_awake_end", ctypes.c_int32),
        ("repro_in_chapter", ctypes.c_int32),
        ("repro_cum", ctypes.c_int32),
        ("resuscitations_in_chapter", ctypes.c_int32),
        ("resuscitations_cum", ctypes.c_int32),
        ("mitosis_native_in_chapter", ctypes.c_int32),
        ("mitosis_surplus_in_chapter", ctypes.c_int32),
        ("cur_queries_tot", ctypes.c_int32),
        ("cur_queries_ok", ctypes.c_int32),
        ("cur_queries_spoke", ctypes.c_int32),
        ("ch1_probe_tot", ctypes.c_int32),
        ("ch1_probe_ok", ctypes.c_int32),
        ("ch1_probe_spoke", ctypes.c_int32),
        ("prose_ticks", ctypes.c_int32),
        ("prose_silent_ticks", ctypes.c_int32),
        ("cur_chapter_acc", ctypes.c_float),
        ("ch1_retention_acc", ctypes.c_float),
        ("ch1_spoke_rate", ctypes.c_float),
        ("prose_silence", ctypes.c_float),
        ("g_inh_end", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float),
        ("max_trophic_seen", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float),
        ("w_nonzero_pct", ctypes.c_float),
        ("s2_consol_pct", ctypes.c_float),
        ("s2_sat_127_pct", ctypes.c_float),
        ("mean_abs_w", ctypes.c_float),
        ("mean_abs_s2", ctypes.c_float),
        ("frac_sub_half_lsb", ctypes.c_float),
        ("bytes_per_sec", ctypes.c_float),
        ("wall_sec", ctypes.c_float),
        ("cum_net_energy", ctypes.c_float),
    ]


def compile_ift1_marathon() -> ctypes.CDLL:
    so_dir = Path(os.environ.get("IFT1_SO_DIR", "/tmp/ift1_so"))
    so_dir.mkdir(parents=True, exist_ok=True)
    src = IFT1_ROOT / "engine" / "ift1_marathon.cpp"
    hdr = IFT1_ROOT / "core" / "persistent_brain_ift1.hpp"
    so = so_dir / "libift1_marathon.so"
    if not so.exists() or max(src.stat().st_mtime, hdr.stat().st_mtime) > so.stat().st_mtime:
        cmd = [
            "g++", "-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math",
            "-std=c++17", "-shared", "-fPIC", "-fopenmp", "-Wall", "-Wextra",
            str(src), "-o", str(so),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so))
    lib.ift1_parity_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ParityResult),
    ]
    lib.ift1_parity_eval.restype = ctypes.c_int
    lib.ift1_run_dense_marathon.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ChapterMetrics),
    ]
    lib.ift1_run_dense_marathon.restype = ctypes.c_int
    lib.ift1_run_nvme_1b_marathon.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
        ctypes.POINTER(ChapterMetrics),
    ]
    lib.ift1_run_nvme_1b_marathon.restype = ctypes.c_int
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


def build_10_chapter_curriculum(
    prose: np.ndarray,
    chapter_len: int = 100_000,
    seed: int = 20261227,
) -> Dict[str, Any]:
    """
    Deterministic 10-chapter continuous curriculum (10 * 100,000 = 1,000,000 bytes).
    Accumulates K = 8 -> 24 -> 48 -> 72 -> 96 -> 128 -> 160 -> 192 -> 224 -> 256
    distinct deterministic mappings embedded in clean English prose.
    Chapter 1's 8 childhood entities (indices 0..7) are NEVER re-taught after Chapter 1!
    """
    rng = np.random.default_rng(seed)
    n_prose = len(prose)
    p_pos = int(rng.integers(0, max(1, n_prose - 1)))

    total_K = sum(sp[2] for sp in CHAPTER_SPECS)  # 256
    perm_ids = rng.choice(1024, size=total_K, replace=False)
    entity_bytes = np.array([encode_entity_id(int(i)) for i in perm_ids], dtype=np.uint8)
    # Deterministic balanced target symbol assignment 0..7 across each chapter's entities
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
    ch_ranges = []
    for ch_idx, (ch_num, ch_name, k_new) in enumerate(CHAPTER_SPECS):
        e_lo = k_cursor
        e_hi = k_cursor + k_new
        k_cursor = e_hi
        ch_ranges.append((e_lo, e_hi))

        u8 = u8_all[ch_idx]
        wid = wid_all[ch_idx]
        wtgt = wtgt_all[ch_idx]
        t = 0
        w_cnt = 0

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
            u8[t] = entity_bytes[e, 0]
            u8[t + 1] = entity_bytes[e, 1]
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
            u8[t + 1] = entity_bytes[e, 0]
            u8[t + 2] = entity_bytes[e, 1]
            u8[t + 3] = 0
            t += 4
            w = w_cnt
            w_cnt += 1
            wtgt[w] = entity_tgts[e]
            wid[t : t + resp_ticks] = w
            u8[t : t + resp_ticks] = 0
            t += resp_ticks

        # Chapter header prose (clean ASCII, zero reserved chars)
        hdr = f" Chapter {ch_num} {ch_name} ".encode("ascii", errors="ignore")
        for b in hdr:
            if t < chapter_len:
                u8[t] = b if b not in RESERVED_BYTES else ord(" ")
                t += 1

        # Boot pass: introduce every new mapping in this chapter twice before heavy querying
        cur_entities = np.arange(e_lo, e_hi, dtype=np.int32)
        for _ in range(2):
            order = rng.permutation(cur_entities)
            for e in order:
                emit_rule(int(e))
                emit_prose(int(rng.integers(8, 16)))

        # Main chapter loop: interleave current-chapter rules (45%) & current-chapter queries (55%)
        # IMPORTANT: NEVER re-teach or query Chapter 1 entities (0..7) once ch_idx >= 1!
        while t + 28 < chapter_len and w_cnt < max_wins_per_ch:
            e = int(rng.choice(cur_entities))
            if rng.random() < 0.45:
                emit_rule(e)
            else:
                emit_query(e, resp_ticks=4)
            emit_prose(int(rng.integers(8, 18)))

        emit_prose(chapter_len - t)
        num_wins_ch[ch_idx] = w_cnt

    # Build non-destructive Chapter-1 Childhood Retention Probe (ONLY queries on e_0..e_7, NO rules!)
    probe_reps = 8  # 8 entities * 8 reps = 64 queries
    probe_len = 2400
    u8_probe = np.zeros(probe_len, dtype=np.uint8)
    wid_probe = np.full(probe_len, -1, dtype=np.int32)
    wtgt_probe = np.full(128, -1, dtype=np.int8)
    tp = 0
    wp = 0
    # Warm prose buffer (32 B)
    u8_probe[tp : tp + 32] = prose[:32]
    tp += 32
    for rep in range(probe_reps):
        order = rng.permutation(np.arange(0, CHAPTER_SPECS[0][2], dtype=np.int32))
        for e in order:
            if tp + 22 > probe_len:
                break
            u8_probe[tp] = ord("?")
            u8_probe[tp + 1] = entity_bytes[int(e), 0]
            u8_probe[tp + 2] = entity_bytes[int(e), 1]
            u8_probe[tp + 3] = 0
            tp += 4
            wtgt_probe[wp] = entity_tgts[int(e)]
            wid_probe[tp : tp + 4] = wp
            u8_probe[tp : tp + 4] = 0
            wp += 1
            tp += 4
            # 12 bytes clean English prose separator
            u8_probe[tp : tp + 12] = prose[100 + (rep * 97 + int(e) * 13) % (n_prose - 200) :][:12]
            tp += 12
    if tp < probe_len:
        u8_probe[tp:] = ord(" ")

    return {
        "u8_all": np.ascontiguousarray(u8_all),
        "wid_all": np.ascontiguousarray(wid_all),
        "wtgt_all": np.ascontiguousarray(wtgt_all),
        "num_wins_ch": np.ascontiguousarray(num_wins_ch),
        "max_wins_per_ch": max_wins_per_ch,
        "chapter_len": chapter_len,
        "num_chapters": num_chapters,
        "u8_probe": np.ascontiguousarray(u8_probe[:tp]),
        "wid_probe": np.ascontiguousarray(wid_probe[:tp]),
        "wtgt_probe": np.ascontiguousarray(wtgt_probe[:wp]),
        "num_probe_wins": wp,
        "chapter_specs": [
            {"chapter": c, "topic": name, "k_new": kn, "k_cum": ch_ranges[i][1]}
            for i, (c, name, kn) in enumerate(CHAPTER_SPECS)
        ],
    }


def metrics_to_list(arr: Any, n: int) -> List[Dict[str, Any]]:
    fields = [f[0] for f in ChapterMetrics._fields_]
    out = []
    for i in range(n):
        d = {}
        for k in fields:
            v = getattr(arr[i], k)
            d[k] = int(v) if isinstance(v, int) else round(float(v), 5)
        out.append(d)
    return out


def verify_v12_parity(lib_ift: ctypes.CDLL, dna: np.ndarray) -> Dict[str, Any]:
    ref_dir = Path(os.environ.get("V12_REF_DIR", str(REPO_ROOT.parent.parent / "bilevel-llm-repo" / "streamlm_v12")))
    ref_so = Path(os.environ.get("IFT1_SO_DIR", "/tmp/ift1_so")) / "libv12_ref_cpu32.so"
    if not (ref_dir / "engine" / "streamlm_v12_cpu.cpp").exists():
        return {"verified": False, "reason": "v12_ref_not_found"}
    if not ref_so.exists():
        subprocess.run([
            "g++", "-O3", "-march=native", "-ffp-contract=off", "-std=c++17",
            "-shared", "-fPIC", "-fopenmp", f"-I{ref_dir}",
            str(ref_dir / "engine" / "streamlm_v12_cpu.cpp"), "-o", str(ref_so),
        ], check=True)
    sys.path.insert(0, str(ref_dir / "data"))
    from symbolic_ecology_v12 import SymbolicEcologyGeneratorV12, _bind_cpu_lib, eval_pop_on_batch_v12

    lib_v12 = _bind_cpu_lib(ctypes.CDLL(str(ref_so)))
    gen = SymbolicEcologyGeneratorV12()
    batch = gen.generate_batch("test", B=2, T=500, stage=1, arm="C", seed=42123, K=12)

    def mix64(z: int) -> int:
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    life_seed = mix64(42123 ^ (1 * 0x9E3779B97F4A7C15))
    checks = []
    max_dfit = 0.0
    max_dg = 0.0
    for n_max, n_hid in [(192, 128), (512, 448), (192, 32)]:
        r_ref = eval_pop_on_batch_v12(
            lib_v12, dna[None, :], 16, 16, n_max, n_hid, 1, 42123, batch,
            use_gpu=False, plasticity_on=True, mitosis_on=True, num_threads=16, ramp=1.0,
        )[0, 0]
        res = ParityResult()
        lib_ift.ift1_parity_eval(
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 16, 16,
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
        max_dfit = max(max_dfit, dfit)
        max_dg = max(max_dg, dg)
        checks.append({
            "n_max": n_max, "n_init_hid": n_hid,
            "ref_fitness": round(float(r_ref["fitness"]), 5),
            "ift_fitness": round(float(res.fitness), 5),
            "abs_dfit": dfit, "abs_dg_inh": dg,
            "awake_final": int(res.awake_final),
            "mitosis_total": int(res.mitosis_total),
            "max_trophic": round(float(res.max_trophic), 5),
        })
    return {"verified": max_dfit < 1e-4, "max_abs_dfit": max_dfit, "max_abs_dg_inh": max_dg, "checks": checks}


def print_arm_summary(name: str, chapters: List[Dict[str, Any]]) -> None:
    print(f"\n--- {name} ---", flush=True)
    for c in chapters:
        print(
            f"  Ch{c['chapter_idx']:2d} ({c['cum_bytes']//1000:4d}k B) | awake={c['n_awake_end']:6d} | "
            f"CurAcc={c['cur_chapter_acc']:5.1%} | Ch1Ret={c['ch1_retention_acc']:5.1%} (spk={c['ch1_spoke_rate']:4.0%}) | "
            f"ProseSil={c['prose_silence']:5.1%} | w127={c['w_sat_127_pct']:5.2f}% | S2con={c['s2_consol_pct']:5.2f}% | "
            f"g_inh={c['g_inh_end']:.2f} | actH={c['mean_active_hid']:5.1f} | "
            f"repro={c['repro_cum']:4d} | resus={c['resuscitations_cum']:3d} | {c['bytes_per_sec']:7.1f} B/s ({c['wall_sec']:.1f}s)",
            flush=True,
        )


def main() -> None:
    t_all0 = time.time()
    threads = int(os.environ.get("OMP_NUM_THREADS", "16"))
    brain_dir = Path(os.environ.get("IFT1_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
    brain_dir.mkdir(parents=True, exist_ok=True)
    results_dir = IFT1_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    lib = compile_ift1_marathon()
    dna_path = IFT1_ROOT / "dna" / "v12_dend_armC_s1_seed303_H16.bin"
    dna = np.ascontiguousarray(np.frombuffer(dna_path.read_bytes(), dtype=np.float32).copy())

    print("=== [Gate 0] Verifying Exact T=500 StreamLM v12 PV+ Parity ===", flush=True)
    parity = verify_v12_parity(lib, dna)
    print(f"Parity verified={parity['verified']} | max|dfit|={parity.get('max_abs_dfit', -1):.3e} | max|dg_inh|={parity.get('max_abs_dg_inh', -1):.3e}", flush=True)
    if not parity["verified"]:
        raise RuntimeError(f"v12 parity gate failed: {parity}")

    print("\n=== Building 10-Chapter Continuous Deterministic Curriculum (1,000,000 B) ===", flush=True)
    prose = get_clean_prose()
    curr = build_10_chapter_curriculum(prose, chapter_len=100_000, seed=20261227)
    print(f"Curriculum ready: {curr['num_chapters']} chapters x {curr['chapter_len']:,} B = {curr['num_chapters']*curr['chapter_len']:,} B | Ch1 probe={curr['num_probe_wins']} queries ({len(curr['u8_probe'])} B)", flush=True)

    out_json: Dict[str, Any] = {
        "stage": "IFT-1A_1M_Byte_Marathon_and_1B_NVMe_Living_Brain",
        "dna_file": dna_path.name,
        "dna_bytes": int(dna.nbytes),
        "threads": threads,
        "parity_gate_t500_vs_v12": parity,
        "curriculum": {
            "total_bytes": curr["num_chapters"] * curr["chapter_len"],
            "chapter_len": curr["chapter_len"],
            "ch1_probe_queries": int(curr["num_probe_wins"]),
            "chapters": curr["chapter_specs"],
        },
        "arms": {},
    }

    out_path = results_dir / "ift1a_marathon.json"
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        if isinstance(prev, dict) and "arms" in prev:
            out_json["arms"].update(prev["arms"])
            print(f"Resuming with existing arms: {list(out_json['arms'].keys())}", flush=True)

    def run_dense_arm(
        key: str, label: str, n_max: int, n_init_hid: int, quant_mode: int,
        native_mit: int, surplus_mit: int, surplus_step: int, ckpt_name: str,
        num_ch: int = 10,
    ) -> List[Dict[str, Any]]:
        if key in out_json["arms"] and len(out_json["arms"][key].get("chapters", [])) == num_ch:
            print(f"\n>>> Skipping already-completed {label}", flush=True)
            return out_json["arms"][key]["chapters"]
        print(f"\n>>> Launching {label} ({num_ch * curr['chapter_len']:,} B) ...", flush=True)
        out_arr = (ChapterMetrics * num_ch)()
        ckpt_path = str(brain_dir / ckpt_name).encode("utf-8") if ckpt_name else b""
        rc = lib.ift1_run_dense_marathon(
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 16, 16,
            n_max, n_init_hid, quant_mode,
            native_mit, surplus_mit, surplus_step,
            ctypes.c_uint64(777001), threads,
            num_ch, curr["chapter_len"],
            curr["u8_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["wid_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["wtgt_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            curr["max_wins_per_ch"],
            curr["num_wins_ch"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(curr["u8_probe"]),
            curr["u8_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["wid_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["wtgt_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            curr["num_probe_wins"],
            ckpt_path, 0, out_arr,
        )
        if rc != 0:
            raise RuntimeError(f"Dense arm {key} failed rc={rc}")
        chs = metrics_to_list(out_arr, num_ch)
        print_arm_summary(label, chs)
        out_json["arms"][key] = {
            "label": label,
            "n_max": n_max,
            "n_init_awake": 64 + n_init_hid,
            "quant_mode": "int8_nearest" if quant_mode == 1 else "FP32",
            "native_mitosis_on": bool(native_mit),
            "surplus_mitosis_on": bool(surplus_mit),
            "surplus_grow_step": surplus_step,
            "checkpoint_file": ckpt_name if ckpt_name else None,
            "chapters": chs,
        }
        # Incrementally save JSON after every arm so progress is never lost
        (results_dir / "ift1a_marathon.json").write_text(json.dumps(out_json, indent=2))
        return chs

    # Arm 0: Finding #1 — Unmodified Infant (native v12 mitosis only, n_awake=96)
    run_dense_arm(
        "unmodified_infant_96", "Arm 0: Unmodified Infant (native v12 mitosis, n_awake=96)",
        n_max=4096, n_init_hid=32, quant_mode=1, native_mit=1, surplus_mit=0, surplus_step=0,
        ckpt_name="", num_ch=10,
    )

    # Arm 1: Fixed Pool N=256 (int8_nearest)
    run_dense_arm(
        "fixed_256_int8", "Arm 1: Fixed Pool N=256 (int8_nearest)",
        n_max=256, n_init_hid=192, quant_mode=1, native_mit=0, surplus_mit=0, surplus_step=0,
        ckpt_name="", num_ch=10,
    )

    # Arm 3: Fixed Pool N=4,096 (int8_nearest)
    run_dense_arm(
        "fixed_4096_int8", "Arm 3: Fixed Pool N=4,096 (int8_nearest)",
        n_max=4096, n_init_hid=4032, quant_mode=1, native_mit=0, surplus_mit=0, surplus_step=0,
        ckpt_name="brain_fixed_4096_int8.brain", num_ch=10,
    )

    # Arm 2: Fixed Pool N=4,096 (FP32)
    run_dense_arm(
        "fixed_4096_fp32", "Arm 2: Fixed Pool N=4,096 (FP32)",
        n_max=4096, n_init_hid=4032, quant_mode=0, native_mit=0, surplus_mit=0, surplus_step=0,
        ckpt_name="", num_ch=10,
    )

    # Arm 6: Persistent 4KB-Page Fixed-Fanout NVMe/mmap 1B-Synapse Brain (N=262,144, 1.04B syn = 1.0 GiB)
    nvme_ch = int(os.environ.get("IFT1_NVME_CHAPTERS", "5"))  # 500,000 B (within 250k-1M B)
    nvme_bin = brain_dir / "brain_1B_nvme.bin"
    nvme_meta = brain_dir / "brain_1B_nvme.meta"
    if "nvme_1B_262144_int8" not in out_json["arms"] or len(out_json["arms"]["nvme_1B_262144_int8"].get("chapters", [])) != nvme_ch:
        print(f"\n>>> Launching Arm 6: Persistent 4KB-Page NVMe/mmap 1B-Synapse Brain ({nvme_ch * curr['chapter_len']:,} B, 1.0 GiB on NVMe) ...", flush=True)
        out_nvme = (ChapterMetrics * nvme_ch)()
        rc = lib.ift1_run_nvme_1b_marathon(
            str(nvme_bin).encode("utf-8"),
            str(nvme_meta).encode("utf-8"),
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 16, 16,
            262144, 192,  # N_total=262,144 (1.04B syn), n_init_awake=256 -> dynamic growth
            1, 16,        # surplus_mitosis_on=True, +16 neurons per reproduction surplus
            ctypes.c_uint64(777001), threads,
            nvme_ch, curr["chapter_len"],
            curr["u8_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["wid_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["wtgt_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            curr["max_wins_per_ch"],
            curr["num_wins_ch"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(curr["u8_probe"]),
            curr["u8_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            curr["wid_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            curr["wtgt_probe"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            curr["num_probe_wins"],
            out_nvme,
        )
        if rc != 0:
            raise RuntimeError(f"NVMe 1B arm failed rc={rc}")
        nvme_chs = metrics_to_list(out_nvme, nvme_ch)
        print_arm_summary("Arm 6: Persistent 4KB-Page NVMe/mmap 1B-Synapse Brain (N=262,144, 1.04B syn)", nvme_chs)
        out_json["arms"]["nvme_1B_262144_int8"] = {
            "label": "Arm 6: Persistent 4KB-Page NVMe/mmap 1B-Synapse Brain (N=262,144)",
            "n_total": 262144,
            "fanout_int8": 3968,
            "total_synapses": 262144 * 3968,
            "nvme_file_bytes": nvme_bin.stat().st_size,
            "nvme_file_name": nvme_bin.name,
            "n_init_awake": 256,
            "quant_mode": "int8_nearest_4kb_mmap",
            "surplus_mitosis_on": True,
            "surplus_grow_step": 16,
            "chapters": nvme_chs,
        }
        (results_dir / "ift1a_marathon.json").write_text(json.dumps(out_json, indent=2))
    else:
        print("\n>>> Skipping already-completed Arm 6: Persistent 4KB-Page NVMe/mmap 1B-Synapse Brain", flush=True)

    # Arm 4: Growing Infant-to-Adult Brain (n_awake: 96 -> 16,384, +16/surplus, int8_nearest)
    run_dense_arm(
        "growing_96_to_16384_int8", "Arm 4: Growing Infant-to-Adult (n_awake: 96 -> 16,384, +16/surplus, int8)",
        n_max=16384, n_init_hid=32, quant_mode=1, native_mit=0, surplus_mit=1, surplus_step=16,
        ckpt_name="brain_growing_96_to_16384_int8.brain", num_ch=10,
    )

    # Arm 5: Fixed Pool N=16,384 (int8_nearest, 268.4M synapses)
    run_dense_arm(
        "fixed_16384_int8", "Arm 5: Fixed Pool N=16,384 (int8_nearest, 268.4M synapses)",
        n_max=16384, n_init_hid=16320, quant_mode=1, native_mit=0, surplus_mit=0, surplus_step=0,
        ckpt_name="brain_fixed_16384_int8.brain", num_ch=10,
    )

    out_json["elapsed_sec"] = round(time.time() - t_all0, 1)
    out_path = results_dir / "ift1a_marathon.json"
    out_path.write_text(json.dumps(out_json, indent=2))
    print(f"\n=== IFT-1A Complete in {out_json['elapsed_sec']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
