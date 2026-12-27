#!/usr/bin/env python3
"""
Starship IFT-3A: Frozen StreamLM v14 (1,992 B Native-int8 + (1+g_inh) Gain)
                 on Unbounded 1.04B-Synapse NVMe Multi-Hop (1/2/3-Hop) 1M-Byte Flight
=====================================================================================
STRICTLY CPU + NVMe ONLY (OMP_NUM_THREADS=16, CUDA_VISIBLE_DEVICES="").
STRICTLY ZERO DNA EVOLUTION / ZERO DNA EDITS!

1. Gate 0: Exact T=500 parity across all 6 frozen v14 binaries (s{1,3,4}_seed{101,303})
   at N=192 and N=512 vs read-only streamlm_v14 reference engine (Stage 1 & Stage 3).
2. 10-Chapter Continuous 1/2/3-Hop Multi-Hop Curriculum (100k B/ch = 1,000,000 B, K: 8->256):
   - Measures lifelong 1-hop, 2-hop, 3-hop accuracy, Ch-1 childhood retention, n_awake(t),
     w127, S2, g_inh, actH, elig_post, B/s, AND Ebbinghaus 0->1->3-shot savings at 1,000,000 B!
3. Flight Matrix:
   - Arm 1: v14_s3_seed303 (1,992 B) Unbounded 1.04B NVMe Living-Neighbor Growing (1M B -> brain_ift3_v14_1B_nvme.bin)
   - Arm 2: v14_s3_seed101 (1,992 B) Unbounded 1.04B NVMe Living-Neighbor Growing (1M B -> brain_ift3_v14_s101_1B_nvme.bin)
   - Arm 3: v14_s1_seed303 (1,992 B) Unbounded 1.04B NVMe Living-Neighbor Growing (1M B -> /tmp/nvme_v14_s1.bin)
   - Arm 4: v13_s3_seed303 (1,992 B) Unbounded 1.04B NVMe Living-Neighbor Baseline (1M B, apples-to-apples v13 vs v14!)
   - Arm 5: Spine-Ca cutoff ablation (0.04 vs 0.20) on v14_s3_seed303 Dense N=4,096 int8 (300k B)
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

# Read-only reference v14 path resolved dynamically (no personal path literals in source!)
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


class ParityResultV3(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float), ("cum_net_energy", ctypes.c_float),
        ("energy_final", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("mean_elig_post", ctypes.c_float),
        ("max_trophic", ctypes.c_float),
        ("ticks_alive", ctypes.c_int), ("repro_count", ctypes.c_int),
        ("awake_final", ctypes.c_int),
        ("known_1hop_tot", ctypes.c_int), ("known_1hop_ok", ctypes.c_int),
        ("flow_2hop_tot", ctypes.c_int), ("flow_2hop_ok", ctypes.c_int),
        ("flow_3hop_tot", ctypes.c_int), ("flow_3hop_ok", ctypes.c_int),
    ]


class ChapterMetricsV3(ctypes.Structure):
    _fields_ = [
        ("chapter_idx", ctypes.c_int), ("cum_bytes", ctypes.c_int),
        ("n_awake_end", ctypes.c_int),
        ("repro_in_chapter", ctypes.c_int), ("repro_cum", ctypes.c_int),
        ("resuscitations_in_chapter", ctypes.c_int), ("resuscitations_cum", ctypes.c_int),
        ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int),
        ("q2_tot", ctypes.c_int), ("q2_ok", ctypes.c_int),
        ("q3_tot", ctypes.c_int), ("q3_ok", ctypes.c_int),
        ("ch1_probe_tot", ctypes.c_int), ("ch1_probe_ok", ctypes.c_int), ("ch1_probe_spoke", ctypes.c_int),
        ("acc_1hop", ctypes.c_float), ("acc_2hop", ctypes.c_float),
        ("acc_3hop", ctypes.c_float), ("acc_all", ctypes.c_float),
        ("ch1_retention_acc", ctypes.c_float), ("ch1_spoke_rate", ctypes.c_float),
        ("prose_silence", ctypes.c_float), ("g_inh_end", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("mean_elig_post", ctypes.c_float),
        ("mean_edges_eval", ctypes.c_float), ("w_sat_127_pct", ctypes.c_float),
        ("s2_consol_pct", ctypes.c_float), ("live_fanout_frac", ctypes.c_float),
        ("bytes_per_sec", ctypes.c_float), ("wall_sec", ctypes.c_float),
        ("cum_net_energy", ctypes.c_float),
    ]


class EbbinghausResultV3(ctypes.Structure):
    _fields_ = [
        ("ch1_0shot_acc", ctypes.c_float), ("ch1_1shot_acc", ctypes.c_float), ("ch1_3shot_acc", ctypes.c_float),
        ("novel_0shot_acc", ctypes.c_float), ("novel_1shot_acc", ctypes.c_float), ("novel_3shot_acc", ctypes.c_float),
        ("savings_1shot", ctypes.c_float), ("savings_3shot", ctypes.c_float),
        ("ch1_probe_tot", ctypes.c_int), ("novel_probe_tot", ctypes.c_int),
    ]


def compile_ift3_lib() -> ctypes.CDLL:
    src = IFT3_DIR / "engine" / "ift3_marathon.cpp"
    hdr = IFT3_DIR / "core" / "nvme_living_brain_ift3.hpp"
    so  = SO_DIR / "libift3_marathon.so"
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

    lib.ift3_parity_eval.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int,
        u8_p, f32_p, i16_p, i8_p, u8_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ParityResultV3),
    ]
    lib.ift3_run_dense_multihop_marathon.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        u8_p, i32_p, i8_p, u8_p, ctypes.c_int, i32_p,
        ctypes.c_int, u8_p, i32_p, i8_p, ctypes.c_int,
        ctypes.c_int, u8_p,
        ctypes.c_int, u8_p, i32_p, i8_p, ctypes.c_int,
        ctypes.c_int, u8_p,
        ctypes.POINTER(ChapterMetricsV3), ctypes.POINTER(EbbinghausResultV3),
    ]
    lib.ift3_run_nvme_multihop_marathon.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int,
        u8_p, i32_p, i8_p, u8_p, ctypes.c_int, i32_p,
        ctypes.c_int, u8_p, i32_p, i8_p, ctypes.c_int,
        ctypes.c_int, u8_p,
        ctypes.c_int, u8_p, i32_p, i8_p, ctypes.c_int,
        ctypes.c_int, u8_p,
        ctypes.POINTER(ChapterMetricsV3), ctypes.POINTER(EbbinghausResultV3),
    ]
    return lib


def verify_v14_parity_gate(lib_ift3: ctypes.CDLL):
    print("=== [Gate 0] Exact T=500 StreamLM v14 Native-int8 + (1+g_inh) Parity ===", flush=True)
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

    dna_files = [
        "v14_dend_armC_s1_seed101_H16.bin",
        "v14_dend_armC_s3_seed101_H16.bin",
        "v14_dend_armC_s4_seed101_H16.bin",
        "v14_dend_armC_s1_seed303_H16.bin",
        "v14_dend_armC_s3_seed303_H16.bin",
        "v14_dend_armC_s4_seed303_H16.bin",
    ]
    for idx, fname in enumerate(dna_files):
        dna = np.fromfile(DNA_DIR / fname, dtype=np.float32)
        assert dna.size == 498, f"{fname}: expected 498 floats, got {dna.size}"
        stage = 3 if "_s3_" in fname else 1
        batch = gen.generate_batch("test", B=1, T=500, stage=stage, arm="C", seed=30300 + idx, K=12)
        for n_max in (192, 512):
            n_init = n_max - 64
            ref_out = eval_pop_on_batch_v14(
                ref_cpu32, dna, 16, 16, n_max, n_init, stage, 141414, batch,
                use_gpu=False, plasticity_on=True, mitosis_on=False, dense_ref=False, num_threads=1, ramp=1.0,
            )[0, 0]
            pr = ParityResultV3()
            u8 = np.ascontiguousarray(batch["u8"][0], dtype=np.uint8)
            spk = np.ascontiguousarray(batch["spk"][0], dtype=np.float32)
            wid = np.ascontiguousarray(batch["win_id"][0], dtype=np.int16)
            wtgt = np.ascontiguousarray(batch["win_tgt"][0], dtype=np.int8)
            wcat = np.ascontiguousarray(batch["win_cat"][0], dtype=np.uint8)
            nw = int(batch["num_wins"][0])
            lib_ift3.ift3_parity_eval(
                dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                16, 16, 14, n_max, n_init, stage, ctypes.c_float(1.0),
                ctypes.c_uint64(141414), 500,
                u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                spk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                nw, 1, 0, 1, ctypes.byref(pr),
            )
            dfit = abs(float(ref_out["fitness"]) - float(pr.fitness))
            dg   = abs(float(ref_out["g_inh_final"]) - float(pr.g_inh_final))
            max_dfit = max(max_dfit, dfit)
            max_dg   = max(max_dg, dg)
            checks.append({
                "dna": fname, "stage": stage, "n_max": n_max,
                "ref_fit": round(float(ref_out["fitness"]), 5),
                "ift3_fit": round(float(pr.fitness), 5),
                "abs_dfit": dfit, "abs_dg": dg,
                "actH": round(float(pr.mean_active_hid), 2),
                "ep": round(float(pr.mean_elig_post), 1),
            })

    verified = (max_dfit < 1e-4 and max_dg < 1e-5)
    print(f"Parity verified={verified} ({len(checks)}/12 checks) | max|dfit|={max_dfit:.3e} | max|dg|={max_dg:.3e}", flush=True)
    if not verified:
        for c in checks:
            if c["abs_dfit"] >= 1e-4:
                print("  MISMATCH:", c)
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
    """
    10-Chapter Continuous 1/2/3-Hop Multi-Hop Savanna Curriculum (1,000,000 B total):
      - K_cum grows 8 -> 16 -> 24 -> 36 -> 48 -> 72 -> 96 -> 128 -> 192 -> 256.
      - Chapter 1 introduces 8 childhood entities (base 1-hop + 2-hop/3-hop pointers)
        NEVER re-taught in Chapters 2..10!
      - Every chapter introduces fresh base rules (B -> C), 2-hop pointers (> A B),
        and 3-hop pointers (> D A), querying 1-hop (4-tick), 2-hop (10-tick silent flow),
        and 3-hop (10-tick silent flow) using exact StreamLM v14 syntax!
      - Also builds exact Ch-1 Retention Probe + Ch-1 & 8-Novel Ebbinghaus 1-shot/3-shot streams.
    """
    rng = np.random.default_rng(20260314)
    n_prose = len(prose)
    perm_ids = rng.choice(1024, size=600, replace=False)

    # Reserve 8 entities for Ch-1 childhood, 256+ for Ch 2..10, and 8 disjoint entities for Novel Ebbinghaus
    ch1_base_ids = [int(x) for x in perm_ids[0:8]]
    ch1_base_acts = [int(i % 8) for i in range(8)]
    novel_ids = [int(x) for x in perm_ids[500:508]]
    novel_acts = [int((i + 3) % 8) for i in range(8)]

    chapter_k_new = [8, 8, 8, 12, 12, 24, 24, 32, 64, 64]  # cumulative K = 8..256
    id_cursor = 8

    max_wins = ch_len // 12
    u8_all   = np.zeros((num_chapters, ch_len), dtype=np.uint8)
    wid_all  = np.full((num_chapters, ch_len), -1, dtype=np.int32)
    wtgt_all = np.full((num_chapters, max_wins), -1, dtype=np.int8)
    wcat_all = np.zeros((num_chapters, max_wins), dtype=np.uint8)
    nw_ch    = np.zeros(num_chapters, dtype=np.int32)

    p_pos = 0
    for ch in range(num_chapters):
        u8 = u8_all[ch]
        wid = wid_all[ch]
        wtgt = wtgt_all[ch]
        wcat = wcat_all[ch]
        t = 0
        wc = 0

        def emit_prose(n: int):
            nonlocal t, p_pos
            nw = min(n, ch_len - t)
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

        def emit_1hop(eid: int, act: int):
            nonlocal t
            gap = int(rng.integers(1, 4))
            if t + 3 + gap > ch_len:
                emit_prose(ch_len - t); return
            c0, c1 = encode_entity(eid)
            u8[t] = c0; u8[t+1] = c1; t += 2
            for _ in range(gap): u8[t] = 0; t += 1
            u8[t] = ACT_BYTES[act]; t += 1

        def emit_ptr(e_ptr: int, e_dst: int):
            nonlocal t
            if t + 8 > ch_len:
                emit_prose(ch_len - t); return
            p0, p1 = encode_entity(e_ptr)
            d0, d1 = encode_entity(e_dst)
            for b in (ord(">"), 0, p0, p1, 0, d0, d1, 0):
                u8[t] = b; t += 1

        def emit_q(eid: int, tgt: int, cat: int, resp: int):
            nonlocal t, wc
            if wc >= max_wins or t + 4 + resp > ch_len:
                emit_prose(ch_len - t); return
            c0, c1 = encode_entity(eid)
            u8[t] = ord("?"); u8[t+1] = c0; u8[t+2] = c1; u8[t+3] = 0; t += 4
            wid[t:t+resp] = wc
            u8[t:t+resp] = 0
            wtgt[wc] = tgt
            wcat[wc] = cat
            wc += 1
            t += resp

        if ch == 0:
            base_ids  = list(ch1_base_ids)
            base_acts = list(ch1_base_acts)
            # Also create 4 2-hop pointers & 4 3-hop pointers pointing into Ch-1 bases (fresh ptr IDs!)
            p2_ids = [int(x) for x in perm_ids[300:304]]
            p3_ids = [int(x) for x in perm_ids[304:308]]
        else:
            k_new = chapter_k_new[ch]
            base_ids  = [int(x) for x in perm_ids[id_cursor:id_cursor + k_new]]
            base_acts = [int(rng.integers(0, 8)) for _ in range(k_new)]
            id_cursor += k_new
            # Fresh 2-hop & 3-hop pointers for this chapter (4 each, pointing into this chapter's bases!)
            p_base_off = 308 + ch * 12
            p2_ids = [int(x) for x in perm_ids[p_base_off : p_base_off + 6]]
            p3_ids = [int(x) for x in perm_ids[p_base_off + 6 : p_base_off + 12]]

        p2_dst_idx = [int(i % len(base_ids)) for i in range(len(p2_ids))]
        p3_dst_idx = [int(i % len(p2_ids)) for i in range(len(p3_ids))]

        # Bootstrap base 1-hop rules + 2-hop & 3-hop pointers
        for i, eid in enumerate(base_ids):
            emit_1hop(eid, base_acts[i])
            emit_prose(int(rng.integers(8, 16)))
        for i, pid in enumerate(p2_ids):
            emit_ptr(pid, base_ids[p2_dst_idx[i]])
            emit_prose(int(rng.integers(8, 14)))
        for i, pid in enumerate(p3_ids):
            emit_ptr(pid, p2_ids[p3_dst_idx[i]])
            emit_prose(int(rng.integers(8, 14)))

        while t < ch_len - 24 and wc < max_wins:
            emit_prose(int(rng.integers(10, 22)))
            r = float(rng.random())
            if r < 0.25:
                # Re-teach a base 1-hop rule
                bi = int(rng.integers(0, len(base_ids)))
                emit_1hop(base_ids[bi], base_acts[bi])
            elif r < 0.35:
                # Re-teach a 2-hop pointer
                pi = int(rng.integers(0, len(p2_ids)))
                emit_ptr(p2_ids[pi], base_ids[p2_dst_idx[pi]])
            elif r < 0.43:
                # Re-teach a 3-hop pointer
                pi = int(rng.integers(0, len(p3_ids)))
                emit_ptr(p3_ids[pi], p2_ids[p3_dst_idx[pi]])
            elif r < 0.72:
                # 1-hop query (4-tick window)
                bi = int(rng.integers(0, len(base_ids)))
                emit_q(base_ids[bi], base_acts[bi], CAT_1HOP, 4)
            elif r < 0.88:
                # 2-hop transitive query (10-tick silent flow!)
                pi = int(rng.integers(0, len(p2_ids)))
                bi = p2_dst_idx[pi]
                emit_q(p2_ids[pi], base_acts[bi], CAT_2HOP, 10)
            else:
                # 3-hop transitive query (10-tick silent flow!)
                pi = int(rng.integers(0, len(p3_ids)))
                p2i = p3_dst_idx[pi]
                bi = p2_dst_idx[p2i]
                emit_q(p3_ids[pi], base_acts[bi], CAT_3HOP, 10)

        emit_prose(ch_len - t)
        nw_ch[ch] = wc

    def make_probe_and_reminder(eids, acts, seed_off: int):
        rr = np.random.default_rng(seed_off)
        # 64 query probes (8 reps × 8 entities) interleaved with short prose
        pu8, pwid, pwtgt = [], [], []
        wc = 0
        for rep in range(8):
            for idx in rr.permutation(len(eids)):
                for ch in b" Quiet ridge water. ":
                    pu8.append(ch); pwid.append(-1)
                c0, c1 = encode_entity(eids[int(idx)])
                for ch in (ord("?"), c0, c1, 0):
                    pu8.append(ch); pwid.append(-1)
                for _ in range(4):
                    pu8.append(0); pwid.append(wc)
                pwtgt.append(acts[int(idx)])
                wc += 1
        # 1-shot reminder stream (each entity shown once with brief prose)
        ru8 = []
        for idx in rr.permutation(len(eids)):
            for ch in b" Steady river light. ":
                ru8.append(ch)
            c0, c1 = encode_entity(eids[int(idx)])
            ru8.extend([c0, c1, 0, 0, int(ACT_BYTES[acts[int(idx)]])])
        for ch in b" Quiet ridge. ":
            ru8.append(ch)
        return (
            np.asarray(pu8, dtype=np.uint8),
            np.asarray(pwid, dtype=np.int32),
            np.asarray(pwtgt, dtype=np.int8),
            wc,
            np.asarray(ru8, dtype=np.uint8),
        )

    p1 = make_probe_and_reminder(ch1_base_ids, ch1_base_acts, 99101)
    pn = make_probe_and_reminder(novel_ids, novel_acts, 99202)
    return u8_all, wid_all, wtgt_all, wcat_all, nw_ch, max_wins, p1, pn


def chapter_struct_to_dict(c: ChapterMetricsV3) -> dict:
    return {
        "chapter_idx": int(c.chapter_idx), "cum_bytes": int(c.cum_bytes),
        "n_awake_end": int(c.n_awake_end),
        "repro_in_chapter": int(c.repro_in_chapter), "repro_cum": int(c.repro_cum),
        "resuscitations_in_chapter": int(c.resuscitations_in_chapter),
        "resuscitations_cum": int(c.resuscitations_cum),
        "q1_tot": int(c.q1_tot), "q1_ok": int(c.q1_ok),
        "q2_tot": int(c.q2_tot), "q2_ok": int(c.q2_ok),
        "q3_tot": int(c.q3_tot), "q3_ok": int(c.q3_ok),
        "acc_1hop": round(float(c.acc_1hop), 5),
        "acc_2hop": round(float(c.acc_2hop), 5),
        "acc_3hop": round(float(c.acc_3hop), 5),
        "acc_all": round(float(c.acc_all), 5),
        "ch1_retention_acc": round(float(c.ch1_retention_acc), 5),
        "ch1_spoke_rate": round(float(c.ch1_spoke_rate), 5),
        "prose_silence": round(float(c.prose_silence), 5),
        "g_inh_end": round(float(c.g_inh_end), 5),
        "mean_active_hid": round(float(c.mean_active_hid), 4),
        "mean_elig_post": round(float(c.mean_elig_post), 2),
        "mean_edges_eval": round(float(c.mean_edges_eval), 1),
        "w_sat_127_pct": round(float(c.w_sat_127_pct), 5),
        "s2_consol_pct": round(float(c.s2_consol_pct), 5),
        "live_fanout_frac": round(float(c.live_fanout_frac), 5),
        "bytes_per_sec": round(float(c.bytes_per_sec), 2),
        "wall_sec": round(float(c.wall_sec), 3),
        "cum_net_energy": round(float(c.cum_net_energy), 2),
    }


def eb_struct_to_dict(eb: EbbinghausResultV3) -> dict:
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
    lib = compile_ift3_lib()

    parity = verify_v14_parity_gate(lib)

    print("\n=== Building 10-Chapter Multi-Hop (1/2/3-Hop) 1,000,000 B Curriculum + Ebbinghaus Probes ===", flush=True)
    prose = load_clean_prose()
    u8_all, wid_all, wtgt_all, wcat_all, nw_ch, max_wins, p1, pn = build_multihop_1m_curriculum(prose, 10, 100000)
    pu8_1, pwid_1, pwtgt_1, nw_p1, ru8_1 = p1
    pu8_n, pwid_n, pwtgt_n, nw_pn, ru8_n = pn

    out_path = RES_DIR / "ift3a_marathon.json"
    results = {
        "stage": "IFT-3A_v14_NativeInt8_MultiHop_Unbounded_1B_NVMe",
        "zero_dna_evolution": True,
        "threads": 16,
        "parity_gate_t500_vs_v14": parity,
        "arms": {},
    }

    def save_inc():
        out_path.write_text(json.dumps(results, indent=2))

    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i8_p = ctypes.POINTER(ctypes.c_int8)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    f32_p = ctypes.POINTER(ctypes.c_float)

    def run_nvme_arm(key, label, dna_path: Path, dna_ver: int, bin_path: Path, meta_path: Path,
                     n_ch: int = 10, ca_cut: float = 0.04, grow_step: int = 48):
        print(f"\n>>> {label} ({dna_path.name}, ca={ca_cut}) ...", flush=True)
        dna = np.fromfile(dna_path, dtype=np.float32)
        cms = (ChapterMetricsV3 * n_ch)()
        eb = EbbinghausResultV3()
        rc = lib.ift3_run_nvme_multihop_marathon(
            dna.ctypes.data_as(f32_p), 16, 16, dna_ver,
            262144, 2048 - 64, grow_step, ctypes.c_float(ca_cut),
            ctypes.c_uint64(20260314), 16,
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
        assert rc == 0, f"NVMe arm {key} failed rc={rc}"
        ebd = eb_struct_to_dict(eb)
        print(f"  [Ebbinghaus {key}] Ch1 0->1->3shot: {100*ebd['ch1_0shot_acc']:.1f}%->{100*ebd['ch1_1shot_acc']:.1f}%->{100*ebd['ch1_3shot_acc']:.1f}% | "
              f"Novel: {100*ebd['novel_0shot_acc']:.1f}%->{100*ebd['novel_1shot_acc']:.1f}%->{100*ebd['novel_3shot_acc']:.1f}% | "
              f"Savings: 1shot={100*ebd['savings_1shot']:+.1f}%, 3shot={100*ebd['savings_3shot']:+.1f}%", flush=True)
        results["arms"][key] = {
            "label": label, "dna_file": dna_path.name, "dna_version": dna_ver, "dna_bytes": int(dna.size * 4),
            "n_total": 262144, "fanout_int8": 3968, "total_synapses": 262144 * 3968,
            "nvme_file_name": bin_path.name, "spine_ca_cutoff": ca_cut, "surplus_grow_step": grow_step,
            "chapters": [chapter_struct_to_dict(cms[i]) for i in range(n_ch)],
            "ebbinghaus": ebd,
        }
        save_inc()

    def run_dense_arm(key, label, dna_path: Path, dna_ver: int, n_max: int, n_ch: int, ca_cut: float):
        print(f"\n>>> {label} ({dna_path.name}, N={n_max}, ca={ca_cut}) ...", flush=True)
        dna = np.fromfile(dna_path, dtype=np.float32)
        cms = (ChapterMetricsV3 * n_ch)()
        eb = EbbinghausResultV3()
        rc = lib.ift3_run_dense_multihop_marathon(
            dna.ctypes.data_as(f32_p), 16, 16, dna_ver,
            n_max, n_max - 64, ctypes.c_float(ca_cut),
            ctypes.c_uint64(20260314), 16,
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
        assert rc == 0
        results["arms"][key] = {
            "label": label, "dna_file": dna_path.name, "dna_version": dna_ver, "dna_bytes": int(dna.size * 4),
            "n_max": n_max, "spine_ca_cutoff": ca_cut,
            "chapters": [chapter_struct_to_dict(cms[i]) for i in range(n_ch)],
            "ebbinghaus": eb_struct_to_dict(eb),
        }
        save_inc()

    # Arm 1: Primary v14 s3_seed303 Unbounded 1.04B NVMe (1,000,000 B -> persistent brain_ift3_v14_1B_nvme.bin!)
    run_nvme_arm(
        "v14_s3_seed303_nvme_1B",
        "Arm 1: v14 s3_seed303 (1,992 B Native-int8 Multi-Hop) Unbounded 1.04B NVMe (1M B)",
        DNA_DIR / "v14_dend_armC_s3_seed303_H16.bin", 14,
        BRAIN_DIR / "brain_ift3_v14_1B_nvme.bin",
        BRAIN_DIR / "brain_ift3_v14_1B_nvme.meta",
        n_ch=10, ca_cut=0.04, grow_step=48,
    )

    # Arm 2: v14 s3_seed101 Unbounded 1.04B NVMe (1,000,000 B -> persistent brain_ift3_v14_s101_1B_nvme.bin)
    run_nvme_arm(
        "v14_s3_seed101_nvme_1B",
        "Arm 2: v14 s3_seed101 (1,992 B Native-int8 Multi-Hop) Unbounded 1.04B NVMe (1M B)",
        DNA_DIR / "v14_dend_armC_s3_seed101_H16.bin", 14,
        BRAIN_DIR / "brain_ift3_v14_s101_1B_nvme.bin",
        BRAIN_DIR / "brain_ift3_v14_s101_1B_nvme.meta",
        n_ch=10, ca_cut=0.04, grow_step=48,
    )

    # Arm 3: v14 s1_seed303 Unbounded 1.04B NVMe (1,000,000 B, scratch NVMe file)
    run_nvme_arm(
        "v14_s1_seed303_nvme_1B",
        "Arm 3: v14 s1_seed303 (1,992 B Native-int8 Stage-1) Unbounded 1.04B NVMe (1M B)",
        DNA_DIR / "v14_dend_armC_s1_seed303_H16.bin", 14,
        Path("/tmp/ift3_nvme_v14_s1.bin"),
        Path("/tmp/ift3_nvme_v14_s1.meta"),
        n_ch=10, ca_cut=0.04, grow_step=48,
    )

    # Arm 4: v13 s3_seed303 Unbounded 1.04B NVMe Baseline on the EXACT same 1M B Multi-Hop stream!
    run_nvme_arm(
        "v13_s3_seed303_nvme_1B",
        "Arm 4: v13 s3_seed303 (1,992 B FP32-Evolved) Unbounded 1.04B NVMe Baseline (1M B)",
        IFT2_DIR / "dna" / "v13_dend_armC_s3_seed303_H16.bin", 13,
        Path("/tmp/ift3_nvme_v13_s3.bin"),
        Path("/tmp/ift3_nvme_v13_s3.meta"),
        n_ch=10, ca_cut=0.04, grow_step=48,
    )

    # Arm 5a & 5b: Spine-Ca cutoff ablation (0.04 vs 0.20) on v14 s3_seed303 Dense N=4,096 int8 (300k B)
    run_dense_arm(
        "v14_s3_dense4096_ca004",
        "Arm 5a: v14 s3_seed303 Dense N=4,096 int8 (ca=0.04, 300k B)",
        DNA_DIR / "v14_dend_armC_s3_seed303_H16.bin", 14, 4096, 3, 0.04,
    )
    run_dense_arm(
        "v14_s3_dense4096_ca020",
        "Arm 5b: v14 s3_seed303 Dense N=4,096 int8 (ca=0.20 O(1) cutoff, 300k B)",
        DNA_DIR / "v14_dend_armC_s3_seed303_H16.bin", 14, 4096, 3, 0.20,
    )

    # Clean up /tmp scratch 1G files (keeping persistent_brains/ untouched!)
    for p in ("/tmp/ift3_nvme_v14_s1.bin", "/tmp/ift3_nvme_v14_s1.meta",
              "/tmp/ift3_nvme_v13_s3.bin", "/tmp/ift3_nvme_v13_s3.meta"):
        if os.path.exists(p):
            os.remove(p)

    results["total_wall_s"] = round(time.time() - t0_all, 1)
    save_inc()
    print(f"\n=== IFT-3A Complete in {results['total_wall_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
