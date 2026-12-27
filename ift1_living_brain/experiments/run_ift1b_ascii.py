#!/usr/bin/env python3
"""
Starship IFT-1B: True Printable-ASCII Speaking Brain (42-Channel Motor-Echo Mouth)
  - Replaces @#$%&*+= with 42 direct printable ASCII channels (0-9, a-z, +-=? \n)
    + glottis gate + self-emitted character auditory feedback loop.
  - Preserves homogeneous 1,984 B Pure-2-Cell DNA (zero tokenizers, zero Softmax, zero KV-cache).
  - Step 1: Zero-retrain evaluation of frozen v12 DNA on 42-channel ASCII mouth.
  - Step 2: CPU Sep-CMA-ES pure metabolic evolution (OMP_NUM_THREADS=16, CUDA_VISIBLE_DEVICES="").
  - Step 3: Grow persistent adult int8 brain (n_awake: 256 -> 4,096) and save to
            persistent_brains/adult_ascii_brain.bin.
  - Step 4: Reload from disk and evaluate honest seen (single-char & multi-char),
            unseen held-out, and live-taught completions.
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

SINGLE_CHAR_FACTS: List[Tuple[str, str]] = [
    ("1+2=", "3"),
    ("3+5=", "8"),
    ("2+4=", "6"),
    ("7-3=", "4"),
    ("9-4=", "5"),
    ("0+1=", "1"),
    ("4+5=", "9"),
    ("8-6=", "2"),
    ("6-6=", "0"),
    ("2+5=", "7"),
    ("5-2=", "3"),
    ("3+6=", "9"),
    ("9-8=", "1"),
    ("1+3=", "4"),
    ("4+4=", "8"),
    ("7-5=", "2"),
    ("2+3=", "5"),
    ("8-1=", "7"),
    ("c=",   "6"),
    ("h=",   "1"),
]

MULTI_CHAR_FACTS: List[Tuple[str, str]] = [
    ("au=",  "gold"),
    ("h2o=", "water"),
    ("fe=",  "iron"),
    ("ag=",  "silver"),
    ("na=",  "salt"),
    ("o2=",  "air"),
    ("sun=", "star"),
    ("ice=", "cold"),
    ("sky=", "blue"),
    ("red=", "fire"),
    ("cat=", "pet"),
    ("pi=",  "314"),
]

UNSEEN_PROMPTS: List[Tuple[str, str]] = [
    ("5+4=",  "9"),
    ("9-2=",  "7"),
    ("1+8=",  "9"),
    ("6-1=",  "5"),
    ("cu=",   "copper"),
    ("co2=",  "gas"),
    ("moon=", "rock"),
    ("dog=",  "pet"),
]


class AsciiEvalResult(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float),
        ("cum_net_energy", ctypes.c_float),
        ("repro_count", ctypes.c_float),
        ("single_char_exact", ctypes.c_float),
        ("multi_char_exact", ctypes.c_float),
        ("multi_char_char_acc", ctypes.c_float),
        ("multi_char_first_acc", ctypes.c_float),
        ("listen_silence", ctypes.c_float),
        ("g_inh_final", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float),
        ("ticks_alive", ctypes.c_int32),
        ("n_awake_final", ctypes.c_int32),
        ("resuscitations", ctypes.c_int32),
        ("single_tot", ctypes.c_int32),
        ("single_ok", ctypes.c_int32),
        ("multi_tot", ctypes.c_int32),
        ("multi_ok", ctypes.c_int32),
        ("multi_first_ok", ctypes.c_int32),
        ("multi_chars_tot", ctypes.c_int32),
        ("multi_chars_ok", ctypes.c_int32),
    ]


class AsciiBrainInfo(ctypes.Structure):
    _fields_ = [
        ("n_max", ctypes.c_int32),
        ("n_awake", ctypes.c_int32),
        ("mode", ctypes.c_int32),
        ("dna_bytes", ctypes.c_int32),
        ("tick", ctypes.c_uint64),
        ("g_inh", ctypes.c_float),
    ]


def compile_ift1b_lib() -> ctypes.CDLL:
    so_dir = Path(os.environ.get("IFT1_SO_DIR", "/tmp/ift1_so"))
    so_dir.mkdir(parents=True, exist_ok=True)
    src = IFT1_ROOT / "engine" / "ift1b_ascii_engine.cpp"
    hdr1 = IFT1_ROOT / "core" / "ascii_mouth_ift1.hpp"
    hdr2 = IFT1_ROOT / "core" / "persistent_brain_ift1.hpp"
    so = so_dir / "libift1b_ascii.so"
    if not so.exists() or max(src.stat().st_mtime, hdr1.stat().st_mtime, hdr2.stat().st_mtime) > so.stat().st_mtime:
        cmd = [
            "g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC",
            "-fopenmp", "-Wall", "-Wextra", str(src), "-o", str(so),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so))
    lib.ift1b_eval_pop.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ctypes.POINTER(AsciiEvalResult),
    ]
    lib.ift1b_eval_pop.restype = ctypes.c_int
    lib.ift1b_grow_and_save_adult.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(AsciiEvalResult),
    ]
    lib.ift1b_grow_and_save_adult.restype = ctypes.c_int
    lib.ift1b_brain_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ift1b_brain_load.restype = ctypes.c_void_p
    lib.ift1b_brain_free.argtypes = [ctypes.c_void_p]
    lib.ift1b_brain_free.restype = None
    lib.ift1b_brain_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(AsciiBrainInfo)]
    lib.ift1b_brain_info.restype = ctypes.c_int
    lib.ift1b_brain_teach.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.ift1b_brain_teach.restype = ctypes.c_int
    lib.ift1b_brain_prompt.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.ift1b_brain_prompt.restype = ctypes.c_int
    return lib


def get_prose_bytes() -> np.ndarray:
    wiki = WikiCorpus()
    texts = []
    for sp in sorted(wiki.splits.keys()):
        for it in wiki.splits[sp]:
            texts.append(wiki.tok.decode(it["ids"]) if isinstance(it, dict) and "ids" in it else str(it))
    raw = " ".join(texts).lower().encode("ascii", errors="ignore")
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    # Scrub '=' and '?' from background prose so '=' cleanly marks Q&A/equation cues
    arr[(arr == ord("=")) | (arr == ord("?")) | (arr == ord("\n")) | (arr == 0)] = ord(" ")
    return arr


def build_ascii_batch(
    prose: np.ndarray,
    B: int,
    T: int,
    seed: int,
    single_facts: List[Tuple[str, str]],
    multi_facts: List[Tuple[str, str]],
    randomize_subset: bool = True,
) -> Dict[str, np.ndarray]:
    max_wins = max(64, T // 8)
    max_ans_bytes = max(256, max_wins * 8)

    u8_b = np.zeros((B, T), dtype=np.uint8)
    wid_b = np.full((B, T), -1, dtype=np.int32)
    aoff_b = np.zeros((B, max_wins), dtype=np.int32)
    alen_b = np.zeros((B, max_wins), dtype=np.int32)
    abuf_b = np.zeros((B, max_ans_bytes), dtype=np.uint8)
    nw_b = np.zeros(B, dtype=np.int32)

    n_prose = len(prose)
    for b in range(B):
        rng = np.random.default_rng(seed * 100003 + b * 9173)
        p_pos = int(rng.integers(0, max(1, n_prose - 1)))

        if randomize_subset:
            # Sample fresh randomized symbolic-ASCII mappings per episode so evolution learns
            # general in-context ASCII speech plasticity (NOT hardcoded lookup weights!).
            s_idx = rng.choice(len(single_facts), size=min(8, len(single_facts)), replace=False)
            m_idx = rng.choice(len(multi_facts), size=min(6, len(multi_facts)), replace=False)
            # Randomize target digits/words across episodes during evolution so DNA MUST learn online!
            s_pool = [single_facts[int(i)][0] for i in s_idx]
            s_vals = [str(int(rng.integers(0, 10))) for _ in s_pool]
            ep_single = list(zip(s_pool, s_vals))
            m_words = [w for _, w in multi_facts]
            rng.shuffle(m_words)
            ep_multi = [(multi_facts[int(i)][0], m_words[k]) for k, i in enumerate(m_idx)]
        else:
            ep_single = list(single_facts)
            ep_multi = list(multi_facts)

        all_facts = ep_single + ep_multi
        u8 = u8_b[b]
        wid = wid_b[b]
        aoff = aoff_b[b]
        alen = alen_b[b]
        abuf = abuf_b[b]
        t = 0
        w_cnt = 0
        a_pos = 0

        def emit_prose(n: int) -> None:
            nonlocal t, p_pos
            nw = min(n, T - t)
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

        def emit_pause(n: int) -> None:
            nonlocal t
            nw = min(n, T - t)
            if nw <= 0:
                return
            u8[t : t + nw] = 0
            t += nw

        def emit_teach(prompt: str, ans: str) -> None:
            nonlocal t
            stmt = (prompt + ans + "\n").encode("ascii")
            need = len(stmt) + 2
            if t + need > T:
                emit_pause(T - t)
                return
            u8[t] = 0
            t += 1
            for ch in stmt:
                u8[t] = ch
                t += 1
            u8[t] = 0
            t += 1

        def emit_query(prompt: str, ans: str) -> None:
            nonlocal t, w_cnt, a_pos
            pb = prompt.encode("ascii")
            ab = ans.encode("ascii")
            # Allow 2 ticks/char + 3 for the self-emitted auditory feedback loop!
            resp_ticks = 2 * len(ab) + 3
            need = len(pb) + resp_ticks + 2
            if w_cnt >= max_wins or a_pos + len(ab) >= max_ans_bytes or t + need > T:
                emit_pause(T - t)
                return
            u8[t] = 0
            t += 1
            for ch in pb:
                u8[t] = ch
                t += 1
            w = w_cnt
            w_cnt += 1
            aoff[w] = a_pos
            alen[w] = len(ab)
            for ch in ab:
                abuf[a_pos] = ch
                a_pos += 1
            wid[t : t + resp_ticks] = w
            u8[t : t + resp_ticks] = 0
            t += resp_ticks
            u8[t] = 0
            t += 1

        # Boot pass: introduce every fact 3 times with quiet inter-utterance pauses
        for _ in range(3):
            order = rng.permutation(len(all_facts))
            for fi in order:
                p_str, a_str = all_facts[int(fi)]
                emit_teach(p_str, a_str)
                emit_pause(int(rng.integers(4, 8)))

        # Main conversational dialogue: interleave teaching refreshes (45%) & queries (55%)
        while t + 28 < T and w_cnt < max_wins:
            fi = int(rng.integers(0, len(all_facts)))
            p_str, a_str = all_facts[fi]
            if rng.random() < 0.45:
                emit_teach(p_str, a_str)
            else:
                emit_query(p_str, a_str)
            emit_pause(int(rng.integers(4, 8)))

        emit_pause(T - t)
        nw_b[b] = w_cnt

    return {
        "u8": np.ascontiguousarray(u8_b),
        "wid": np.ascontiguousarray(wid_b),
        "aoff": np.ascontiguousarray(aoff_b),
        "alen": np.ascontiguousarray(alen_b),
        "abuf": np.ascontiguousarray(abuf_b),
        "nw": np.ascontiguousarray(nw_b),
        "max_wins": max_wins,
        "max_ans_bytes": max_ans_bytes,
    }


def eval_pop(
    lib: ctypes.CDLL,
    pop_dna: np.ndarray,
    batch: Dict[str, np.ndarray],
    n_max: int,
    n_init_hid: int,
    quant_mode: int,
    base_seed: int,
    threads: int,
    ramp: float = 1.0,
) -> Dict[str, np.ndarray]:
    dna_c = np.ascontiguousarray(pop_dna, dtype=np.float32)
    if dna_c.ndim == 1:
        dna_c = dna_c[None, :]
    pop, nf = dna_c.shape
    B, T = batch["u8"].shape
    out = (AsciiEvalResult * (pop * B))()
    rc = lib.ift1b_eval_pop(
        dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), pop, nf, 16, 16,
        n_max, n_init_hid, quant_mode, ctypes.c_float(ramp),
        ctypes.c_uint64(base_seed), B, T,
        batch["u8"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        batch["wid"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        batch["aoff"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        batch["alen"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        batch["abuf"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(batch["max_wins"]), int(batch["max_ans_bytes"]),
        batch["nw"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        threads, out,
    )
    if rc != 0:
        raise RuntimeError(f"ift1b_eval_pop failed rc={rc}")
    fit = np.zeros((pop, B), dtype=np.float64)
    s_acc = np.zeros((pop, B), dtype=np.float64)
    m_acc = np.zeros((pop, B), dtype=np.float64)
    m_cacc = np.zeros((pop, B), dtype=np.float64)
    m_facc = np.zeros((pop, B), dtype=np.float64)
    sil = np.zeros((pop, B), dtype=np.float64)
    repro = np.zeros((pop, B), dtype=np.float64)
    for idx in range(pop * B):
        p, b = divmod(idx, B)
        r = out[idx]
        fit[p, b] = r.fitness
        s_acc[p, b] = r.single_char_exact
        m_acc[p, b] = r.multi_char_exact
        m_cacc[p, b] = r.multi_char_char_acc
        m_facc[p, b] = r.multi_char_first_acc
        sil[p, b] = r.listen_silence
        repro[p, b] = r.repro_count
    return {
        "fitness": fit, "single_exact": s_acc, "multi_exact": m_acc,
        "multi_char_acc": m_cacc, "multi_first_acc": m_facc,
        "listen_silence": sil, "repro": repro,
    }


def query_loaded_brain(lib: ctypes.CDLL, handle: ctypes.c_void_p, prompt: str, max_gen: int = 12) -> Tuple[str, float]:
    pb = np.frombuffer(prompt.lower().encode("ascii"), dtype=np.uint8)
    out_chars = (ctypes.c_uint8 * 64)()
    out_vocs = (ctypes.c_float * 64)()
    n_emit = ctypes.c_int(0)
    lib.ift1b_brain_prompt(
        handle,
        pb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(pb),
        max_gen, 0, 1, out_chars, out_vocs, ctypes.byref(n_emit),
    )
    k = int(n_emit.value)
    text = bytes(out_chars[i] for i in range(k)).decode("ascii", errors="replace")
    mean_voc = float(np.mean([out_vocs[i] for i in range(k)])) if k > 0 else 0.0
    return text, mean_voc


def main() -> None:
    t0_all = time.time()
    threads = int(os.environ.get("OMP_NUM_THREADS", "16"))
    brain_dir = Path(os.environ.get("IFT1_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
    brain_dir.mkdir(parents=True, exist_ok=True)
    results_dir = IFT1_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    lib = compile_ift1b_lib()
    prose = get_prose_bytes()
    base_dna_path = IFT1_ROOT / "dna" / "v12_dend_armC_s1_seed303_H16.bin"
    base_dna = np.frombuffer(base_dna_path.read_bytes(), dtype=np.float32).copy()
    dim = len(base_dna)

    # Fixed validation batch (randomized unseen episodes so we measure genuine online plasticity!)
    val_batch = build_ascii_batch(prose, B=8, T=2800, seed=888101, single_facts=SINGLE_CHAR_FACTS, multi_facts=MULTI_CHAR_FACTS, randomize_subset=True)

    print("=== [IFT-1B Step 1] Zero-Retrain Frozen v12 DNA on 42-Channel Printable-ASCII Mouth ===", flush=True)
    r0 = eval_pop(lib, base_dna, val_batch, n_max=256, n_init_hid=160, quant_mode=1, base_seed=888101, threads=threads)
    zero_retrain_summary = {
        "fitness": round(float(r0["fitness"].mean()), 2),
        "repro": round(float(r0["repro"].mean()), 2),
        "single_char_exact": round(float(r0["single_exact"].mean()), 4),
        "multi_char_exact": round(float(r0["multi_exact"].mean()), 4),
        "multi_char_first_acc": round(float(r0["multi_first_acc"].mean()), 4),
        "multi_char_char_acc": round(float(r0["multi_char_acc"].mean()), 4),
        "listen_silence": round(float(r0["listen_silence"].mean()), 4),
    }
    print(f"  Zero-Retrain v12: Fit={zero_retrain_summary['fitness']:+.1f} | 1ch={zero_retrain_summary['single_char_exact']:.1%} | "
          f"multi_exact={zero_retrain_summary['multi_char_exact']:.1%} (1st_ch={zero_retrain_summary['multi_char_first_acc']:.1%}, "
          f"char_acc={zero_retrain_summary['multi_char_char_acc']:.1%}) | sil={zero_retrain_summary['listen_silence']:.1%}", flush=True)

    # Step 2: CPU Elitist Sep-CMA-ES Pure Metabolic Evolution (100% CPU, zero Cross-Entropy!)
    gens = int(os.environ.get("IFT1B_GENS", "150"))
    pop = int(os.environ.get("IFT1B_POP", "32"))
    n_evo = 384
    n_evo_hid = n_evo - 96
    evolved_dna_path = IFT1_ROOT / "dna" / "ift1b_ascii_pure2cell_H16.bin"
    resume_evo = evolved_dna_path.exists() and os.environ.get("IFT1B_FRESH", "0") != "1"
    start_dna = np.frombuffer(evolved_dna_path.read_bytes(), dtype=np.float32).copy() if resume_evo else base_dna.copy()
    print(f"\n=== [IFT-1B Step 2] CPU Elitist Sep-CMA-ES ({gens} gens x pop={pop}, mu=6, N={n_evo}, int8_nearest, resume={resume_evo}) ===", flush=True)
    rng = np.random.default_rng(20261229 if resume_evo else 20261227)
    mean = start_dna.astype(np.float64).copy()
    sigma = 0.032 if resume_evo else 0.08
    diag_c = np.ones(dim, dtype=np.float64)
    p_sigma = np.zeros(dim, dtype=np.float64)
    p_c = np.zeros(dim, dtype=np.float64)
    mu = 6
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= weights.sum()
    mu_eff = 1.0 / np.sum(weights ** 2)
    c_sigma = (mu_eff + 2.0) / (dim + mu_eff + 5.0)
    d_sigma = 1.0 + 2.0 * max(0.0, np.sqrt((mu_eff - 1.0) / (dim + 1.0)) - 1.0) + c_sigma
    c_c = (4.0 + mu_eff / dim) / (dim + 4.0 + 2.0 * mu_eff / dim)
    c_1 = 2.0 / ((dim + 1.3) ** 2 + mu_eff)
    c_mu = min(1.0 - c_1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((dim + 2.0) ** 2 + mu_eff))
    chi_n = np.sqrt(dim) * (1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim * dim))

    best_dna = start_dna.copy()
    rv0 = eval_pop(lib, best_dna, val_batch, n_max=n_evo, n_init_hid=n_evo_hid, quant_mode=1, base_seed=888101, threads=threads, ramp=1.0)
    best_val_fit = float(rv0["fitness"].mean()) if resume_evo else -1e18
    elite_dna = start_dna.astype(np.float64).copy()
    evo_history: List[Dict[str, Any]] = []

    for g in range(1, gens + 1):
        tg0 = time.time()
        z = rng.standard_normal((pop, dim))
        d_sqrt = np.sqrt(np.maximum(diag_c, 1e-8))
        cand = mean[None, :] + sigma * (z * d_sqrt[None, :])
        cand[0] = mean
        cand[1] = elite_dna
        tr_batch = build_ascii_batch(
            prose, B=4, T=2400, seed=(650000 if resume_evo else 550000) + g * 17,
            single_facts=SINGLE_CHAR_FACTS, multi_facts=MULTI_CHAR_FACTS, randomize_subset=True,
        )
        ramp_g = 1.0 if resume_evo else min(1.0, max(0.0, (g - 35) / max(1.0, gens * 0.55)))
        res = eval_pop(lib, cand.astype(np.float32), tr_batch, n_max=n_evo, n_init_hid=n_evo_hid, quant_mode=1, base_seed=(650000 if resume_evo else 550000) + g * 17, threads=threads, ramp=ramp_g)
        fits = res["fitness"].mean(axis=1)
        order = np.argsort(-fits)
        elite_dna = cand[order[0]].copy()

        # Sep-CMA-ES update (top-mu=6 elitist weighting prevents silent-basin averaging!)
        sel = cand[order[:mu]]
        old_mean = mean.copy()
        mean = np.sum(weights[:, None] * sel, axis=0)
        y = (mean - old_mean) / max(sigma, 1e-8)
        z_mean = y / d_sqrt
        p_sigma = (1.0 - c_sigma) * p_sigma + np.sqrt(c_sigma * (2.0 - c_sigma) * mu_eff) * z_mean
        norm_ps = float(np.linalg.norm(p_sigma))
        hsig = 1.0 if (norm_ps / np.sqrt(1.0 - (1.0 - c_sigma) ** (2 * g)) < (1.4 + 2.0 / (dim + 1.0)) * chi_n) else 0.0
        p_c = (1.0 - c_c) * p_c + hsig * np.sqrt(c_c * (2.0 - c_c) * mu_eff) * y
        diffs = (sel - old_mean[None, :]) / max(sigma, 1e-8)
        diag_c = (
            (1.0 - c_1 - c_mu) * diag_c
            + c_1 * (p_c ** 2 + (1.0 - hsig) * c_c * (2.0 - c_c) * diag_c)
            + c_mu * np.sum(weights[:, None] * (diffs ** 2), axis=0)
        )
        diag_c = np.clip(diag_c, 1e-4, 25.0)
        sigma = float(np.clip(sigma * np.exp((c_sigma / d_sigma) * (norm_ps / chi_n - 1.0)), 0.005, 0.25))

        if g % 10 == 0 or g == 1 or g == gens:
            # Evaluate BOTH mean and current elite on fixed full-harshness validation batch
            eval_cands = np.stack([mean.astype(np.float32), elite_dna.astype(np.float32)], axis=0)
            rv = eval_pop(lib, eval_cands, val_batch, n_max=n_evo, n_init_hid=n_evo_hid, quant_mode=1, base_seed=888101, threads=threads, ramp=1.0)
            vfits = rv["fitness"].mean(axis=1)
            bi = int(np.argmax(vfits))
            vfit = float(vfits[bi])
            vs1 = float(rv["single_exact"][bi].mean())
            vm_ex = float(rv["multi_exact"][bi].mean())
            vm_1st = float(rv["multi_first_acc"][bi].mean())
            vm_ch = float(rv["multi_char_acc"][bi].mean())
            vsil = float(rv["listen_silence"][bi].mean())
            if (resume_evo or g >= 40 or vfit > 0.0) and vfit > best_val_fit:
                best_val_fit = vfit
                best_dna = eval_cands[bi].copy()
            evo_history.append({
                "gen": g + (150 if resume_evo else 0), "ramp": round(ramp_g, 2), "sigma": round(sigma, 4),
                "train_best_fit": round(float(fits[order[0]]), 1),
                "val_fit": round(vfit, 1),
                "val_single_exact": round(vs1, 4),
                "val_multi_exact": round(vm_ex, 4),
                "val_multi_first_acc": round(vm_1st, 4),
                "val_multi_char_acc": round(vm_ch, 4),
                "val_listen_silence": round(vsil, 4),
                "gen_sec": round(time.time() - tg0, 2),
            })
            print(
                f"  Gen {g + (150 if resume_evo else 0):3d} (r={ramp_g:.2f}) | sig={sigma:.4f} | trBest={fits[order[0]]:+8.1f} | "
                f"valFit={vfit:+8.1f} | 1ch={vs1:5.1%} | multiEx={vm_ex:5.1%} (1st={vm_1st:5.1%}, ch={vm_ch:5.1%}) | "
                f"sil={vsil:5.1%} ({time.time()-tg0:.1f}s)",
                flush=True,
            )

    evolved_dna_path.write_bytes(best_dna.astype(np.float32).tobytes())
    print(f"Saved evolved 1,984 B ASCII DNA -> {evolved_dna_path.name} (best valFit={best_val_fit:+.1f})", flush=True)

    # Step 3: Grow Persistent Adult ASCII Brain (N=4,096, int8_nearest, n_awake: 3,072 -> 4,096 over 24,000 B)
    print("\n=== [IFT-1B Step 3] Growing Persistent Adult ASCII Brain (N=4,096, int8_nearest) ===", flush=True)
    adult_T = 24_000
    adult_batch = build_ascii_batch(
        prose, B=1, T=adult_T, seed=991001,
        single_facts=SINGLE_CHAR_FACTS, multi_facts=MULTI_CHAR_FACTS, randomize_subset=False,
    )
    adult_path = brain_dir / "adult_ascii_brain.bin"
    adult_res = AsciiEvalResult()
    t_grow = time.time()
    rc = lib.ift1b_grow_and_save_adult(
        best_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 16, 16,
        4096, 3072 - 96, 1,  # N_max=4096, n_init_awake=3,072 -> grows to 4,096 via surplus mitosis!
        1, 32,               # surplus_mitosis_on=True, +32 neurons per reproduction surplus
        ctypes.c_uint64(20261227), adult_T,
        adult_batch["u8"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        adult_batch["wid"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        adult_batch["aoff"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        adult_batch["alen"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        adult_batch["abuf"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(adult_batch["nw"][0]), threads,
        str(adult_path).encode("utf-8"),
        ctypes.byref(adult_res),
    )
    if rc != 0:
        raise RuntimeError(f"ift1b_grow_and_save_adult failed rc={rc}")
    grow_sec = time.time() - t_grow
    print(
        f"  Adult brain grown & saved ({adult_path.stat().st_size / (1024*1024):.1f} MB) in {grow_sec:.1f}s ({adult_T/grow_sec:.0f} B/s)\n"
        f"  awake={adult_res.n_awake_final}/4096 | g_inh={adult_res.g_inh_final:.2f} | repro={adult_res.repro_count:.0f} | "
        f"resusc={adult_res.resuscitations} | 1ch={adult_res.single_char_exact:.1%} ({adult_res.single_ok}/{adult_res.single_tot}) | "
        f"multi_exact={adult_res.multi_char_exact:.1%} (1st={adult_res.multi_char_first_acc:.1%}, ch={adult_res.multi_char_char_acc:.1%}) | "
        f"listen_sil={adult_res.listen_silence:.1%}",
        flush=True,
    )

    # Step 4: Reload Persistent Adult Brain fresh from NVMe and run honest seen / unseen / live-teach audit!
    print("\n=== [IFT-1B Step 4] Reloading Persistent Adult Brain from Disk & Running Honest Transcript ===", flush=True)
    handle = lib.ift1b_brain_load(str(adult_path).encode("utf-8"), threads)
    if not handle:
        raise RuntimeError("Failed to reload adult_ascii_brain.bin")

    seen_single_rows = []
    s_ok = 0
    for p_str, tgt in SINGLE_CHAR_FACTS:
        got, voc = query_loaded_brain(lib, handle, p_str, max_gen=8)
        exact = (got == tgt)
        first_ok = (len(got) > 0 and got[0] == tgt[0])
        if exact:
            s_ok += 1
        seen_single_rows.append({"prompt": p_str, "expected": tgt, "output": got, "exact": exact, "first_char_ok": first_ok, "voc": round(voc, 3)})

    seen_multi_rows = []
    m_exact = 0
    m_first = 0
    m_prefix_chars = 0
    m_total_chars = 0
    for p_str, tgt in MULTI_CHAR_FACTS:
        got, voc = query_loaded_brain(lib, handle, p_str, max_gen=12)
        exact = (got == tgt)
        first_ok = (len(got) > 0 and got[0] == tgt[0])
        matched_c = sum(1 for a, b in zip(got, tgt) if a == b)
        if exact:
            m_exact += 1
        if first_ok:
            m_first += 1
        m_prefix_chars += matched_c
        m_total_chars += len(tgt)
        seen_multi_rows.append({
            "prompt": p_str, "expected": tgt, "output": got,
            "exact": exact, "first_char_ok": first_ok,
            "char_match": f"{matched_c}/{len(tgt)}", "voc": round(voc, 3),
        })

    unseen_rows = []
    u_silent = 0
    u_exact = 0
    for p_str, tgt in UNSEEN_PROMPTS:
        got, voc = query_loaded_brain(lib, handle, p_str, max_gen=10)
        if got == "":
            u_silent += 1
        if got == tgt:
            u_exact += 1
        unseen_rows.append({"prompt": p_str, "expected_unseen": tgt, "output": got, "silent": got == "", "exact": got == tgt, "voc": round(voc, 3)})

    # Live online teaching test (in-memory only, do not overwrite saved clean adult checkpoint!)
    live_teach_rows = []
    for p_str, ans in [("5+4=", "9"), ("cu=", "copper")]:
        before, _ = query_loaded_brain(lib, handle, p_str, max_gen=10)
        stmt = (p_str + ans + "\n").encode("ascii")
        sb = np.frombuffer(stmt, dtype=np.uint8)
        lib.ift1b_brain_teach(handle, sb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(sb), 12, 1)
        after, voc = query_loaded_brain(lib, handle, p_str, max_gen=10)
        live_teach_rows.append({"taught": p_str + ans, "before": before, "after": after, "exact_after": after == ans, "voc": round(voc, 3)})

    lib.ift1b_brain_free(handle)

    print(f"  Seen Single-Char Exact: {s_ok}/{len(SINGLE_CHAR_FACTS)} ({s_ok/len(SINGLE_CHAR_FACTS):.1%})")
    for row in seen_single_rows[:8]:
        print(f"    {row['prompt']:6s} -> {row['output']!r:8s} (expected {row['expected']!r}) [{'OK' if row['exact'] else 'MISS'}]")
    print(f"  Seen Multi-Char Exact:  {m_exact}/{len(MULTI_CHAR_FACTS)} ({m_exact/len(MULTI_CHAR_FACTS):.1%}) | "
          f"First-Char: {m_first}/{len(MULTI_CHAR_FACTS)} ({m_first/len(MULTI_CHAR_FACTS):.1%}) | "
          f"Char-Align: {m_prefix_chars}/{m_total_chars} ({m_prefix_chars/m_total_chars:.1%})")
    for row in seen_multi_rows:
        print(f"    {row['prompt']:6s} -> {row['output']!r:12s} (expected {row['expected']!r}) [{row['char_match']}]")
    print(f"  Unseen Prompts: silent={u_silent}/{len(UNSEEN_PROMPTS)}, exact={u_exact}/{len(UNSEEN_PROMPTS)}")
    for row in unseen_rows:
        print(f"    {row['prompt']:6s} -> {row['output']!r:12s} (unseen truth {row['expected_unseen']!r})")
    print("  Live Online Teaching (12 reps on loaded adult brain):")
    for row in live_teach_rows:
        print(f"    teach({row['taught']!r}): before={row['before']!r} -> after={row['after']!r}")

    out_json = {
        "stage": "IFT-1B_Printable_ASCII_Speaking_Brain",
        "ascii_channels": 42,
        "boundary_ports": 96,
        "dna_bytes": int(best_dna.nbytes),
        "evolved_dna_file": evolved_dna_path.name,
        "adult_brain_file": adult_path.name,
        "adult_brain_size_mb": round(adult_path.stat().st_size / (1024 * 1024), 2),
        "zero_retrain_v12_baseline": zero_retrain_summary,
        "cpu_cmaes_evolution": {
            "gens": gens, "pop": pop, "threads": threads,
            "best_val_fit": round(best_val_fit, 2),
            "history": evo_history,
        },
        "adult_growth": {
            "n_max": 4096,
            "n_init_awake": 3072,
            "n_awake_final": int(adult_res.n_awake_final),
            "life_bytes": adult_T,
            "wall_sec": round(grow_sec, 2),
            "bytes_per_sec": round(adult_T / max(1e-6, grow_sec), 1),
            "repro_count": int(adult_res.repro_count),
            "resuscitations": int(adult_res.resuscitations),
            "g_inh_final": round(float(adult_res.g_inh_final), 3),
            "stream_single_char_exact": round(float(adult_res.single_char_exact), 4),
            "stream_multi_char_exact": round(float(adult_res.multi_char_exact), 4),
            "stream_multi_first_acc": round(float(adult_res.multi_char_first_acc), 4),
            "stream_multi_char_acc": round(float(adult_res.multi_char_char_acc), 4),
            "stream_listen_silence": round(float(adult_res.listen_silence), 4),
        },
        "disk_reload_audit": {
            "seen_single_exact_rate": round(s_ok / len(SINGLE_CHAR_FACTS), 4),
            "seen_single_ok": s_ok,
            "seen_single_tot": len(SINGLE_CHAR_FACTS),
            "seen_multi_exact_rate": round(m_exact / len(MULTI_CHAR_FACTS), 4),
            "seen_multi_first_char_rate": round(m_first / len(MULTI_CHAR_FACTS), 4),
            "seen_multi_char_align_rate": round(m_prefix_chars / m_total_chars, 4),
            "seen_single_transcript": seen_single_rows,
            "seen_multi_transcript": seen_multi_rows,
            "unseen_transcript": unseen_rows,
            "live_online_teaching": live_teach_rows,
        },
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    out_path = results_dir / "ift1b_ascii.json"
    out_path.write_text(json.dumps(out_json, indent=2))
    print(f"\n=== IFT-1B Complete in {out_json['elapsed_sec']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
