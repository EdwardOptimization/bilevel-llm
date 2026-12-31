#!/usr/bin/env python3
"""
Starship IFT-15 Full-Suite Living-Brain Flight Exam (`run_ift15_flight_test.py`, ZERO Early Stop):
  * Strict ZERO DNA evolution & ZERO DNA edits (10 unmodified SHA-256 frozen .bin genomes).
  * CPU + Physical RAM + 64 GiB PCIe 5.0 NVMe (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=16`, 0.00 GiB swap).
  * Stage IFT-15B: Single-Brain M=96 Cognitive Suite (N = 4k -> 16k -> 65k) across ALL 10 genomes
                   (+ computed v53_s1_3seed_mean_sd):
                   - 15B-1:  L = 1, 2, 3, 4 unseen 4-char ASCII words + adult N=16,384 v53_s1 & v53_s5
                             cold disk reload & live /teach demo (`talk_to_brain_v15.py --demo`)
                   - 15B-1b: Pure-Cochlear (`clamp=0`, `demo_idx=-1`) vs Vocal-Rehearsal (`clamp=1`) @ N=4k & 16k
                   - 15B-2a: Sealed post-mutation reverse-order multi-hop (pm-2hL)
                   - 15B-2b: Strict 1st-shot (blood_dE == 0) critical-edge swap (2hF, 2hL, 3hF, 3hL)
                   - 15B-3a: 6-tick `? Noun Verb -> c1 c2` compositional 2-factor working memory (hc1, hc2, held_exact)
                   - 15B-3b: Closed-loop `grounded_tool` (R_step1 = 0) vs Open-Loop Yoked
  * Stage IFT-15A-1: Long 65,000 B (5 x 13,000 B, K: 16 -> 80, seed=20261401) Continual + Ebbinghaus (4k -> 1.05M)
  * Stage IFT-15A-2: Matched 25,000 B (5 x 5,000 B, K: 16 -> 80, seed=20261402) Ultra-Scale Continual + Ebbinghaus
                     up to N = 8,388,608 (32.0 GiB RAM, 20.24B syn) AND N = 16,777,216 (64.0 GiB NVMe, 40.48B syn!)
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = os.environ.get("IFT15_THREADS", "16")

import ctypes
import json
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

IFT15_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = IFT15_DIR.parent
RES_DIR   = IFT15_DIR / "results"
DNA_DIR   = IFT15_DIR / "frozen_dna"
BRAIN_DIR = Path(os.environ.get("IFT15_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
RES_DIR.mkdir(parents=True, exist_ok=True)
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

for p in (
    str(REPO_ROOT),
    str(IFT15_DIR / "tests"),
    str(REPO_ROOT / "ift10_living_brain" / "experiments"),
    str(REPO_ROOT / "ift11_living_brain" / "experiments"),
    str(REPO_ROOT / "ift12_living_brain" / "experiments"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from data.language_streams import WikiCorpus
from test_gate0_ift15 import (
    Ascii4CharMetrics15, ChapterM96Metrics15, ClosedLoopMetrics15,
    Comp2FacMetrics15, ContinualEbbinghausResult15, FirstShotSwapMetrics15,
    LateAsciiMetrics15, compile_ift15_lib, load_dna_spec,
)
from run_ift10a_vecsoma_wm import build_comp_2fac_ascii96_stream, build_late_grounded_ascii96_stream
from run_ift10b_4char_nvme262k import build_4char_ascii96_stream
from run_ift11a_firstshot_edgeswap import build_counterfactual_bundle
from run_ift11c_closed_loop_inquiry import build_11c_bundle

# Re-assert OMP_NUM_THREADS=16 AFTER legacy ift10/11 imports!
os.environ["OMP_NUM_THREADS"] = os.environ.get("IFT15_THREADS", "16")
NUM_THREADS = int(os.environ["OMP_NUM_THREADS"])
assert NUM_THREADS == 16, f"Hard thread-count guard failed: expected 16, got {NUM_THREADS}"

DNA_MAP = {
    "v53_s1_101":   "v53_s1_seed101.bin",
    "v53_s1_202":   "v53_s1_seed202.bin",
    "v53_s1_303":   "v53_s1_seed303.bin",
    "v53_s5_101":   "v53_s5_seed101.bin",
    "v53_s5_202":   "v53_s5_seed202.bin",
    "v52_s1_101":   "v52_s1_seed101.bin",
    "v61_s1_202":   "v61_s1_seed202.bin",
    "v61_s1l1_202": "v61_s1l1_seed202.bin",
    "v50_s1_202":   "v50_s1_seed202.bin",
    "v16_s3":       "v16_s3_seed101.bin",
}
ALL_10_TAGS = list(DNA_MAP.keys())
V53_S1_SEEDS = ["v53_s1_101", "v53_s1_202", "v53_s1_303"]


def mean_sd(vals):
    xs = [float(v) for v in vals]
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in xs) / max(1, n - 1)) if n > 1 else 0.0
    return {"mean": round(m, 6), "sd": round(sd, 6), "n": n, "values": [round(v, 6) for v in xs]}


def aggregate_v53_s1_dict(section: dict, rungs: list, keys: list) -> dict:
    out = {}
    for N in rungs:
        nk = f"N{N}"
        if all(nk in section.get(t, {}) for t in V53_S1_SEEDS):
            out[nk] = {k: mean_sd([section[t][nk][k] for t in V53_S1_SEEDS]) for k in keys}
    return out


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


def build_continual_k16_to_80_chapters(prose: np.ndarray, num_ch: int = 5, ch_len: int = 13000, seed: int = 20261401):
    rng = np.random.default_rng(seed)
    n_prose = len(prose)
    p_pos = int(rng.integers(0, max(1, n_prose - 1)))

    key_pref = ["A", "B", "C", "D", "E"]
    key_suf  = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "X", "Y", "Z", "K", "M", "Q"]
    val_pool = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&*+-/:;=@^_~"
    ch_facts = []
    for ci in range(num_ch):
        ch_facts.append([
            (key_pref[ci] + key_suf[j], val_pool[(ci * 16 + j) % len(val_pool)])
            for j in range(16)
        ])

    max_wins_ch = ch_len // 10
    u8_all   = np.zeros((num_ch, ch_len), dtype=np.uint8)
    demo_all = np.full((num_ch, ch_len), -1, dtype=np.int16)
    wid_all  = np.full((num_ch, ch_len), -1, dtype=np.int32)
    wtgt_all = np.full((num_ch, max_wins_ch), -1, dtype=np.int16)
    nw_ch    = np.zeros(num_ch, dtype=np.int32)

    for ci in range(num_ch):
        u8, demo, wid, wtgt = u8_all[ci], demo_all[ci], wid_all[ci], wtgt_all[ci]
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
                k1 = n_prose - p_pos; u8[t:t+k1] = prose[p_pos:]
                u8[t+k1:t+nw] = prose[:nw-k1]; p_pos = nw - k1
            t += nw

        def emit_fact(key: str, val: str):
            nonlocal t
            gap = int(rng.integers(1, 4))
            kb = key.encode("ascii")
            if t + len(kb) + gap + 1 > ch_len:
                emit_prose(ch_len - t); return
            for b in kb:
                u8[t] = b; t += 1
            t += gap
            u8[t] = ord(val); demo[t] = char_to_port96(val); t += 1

        def emit_q(key: str, val: str, resp: int = 5):
            nonlocal t, wc
            kb = key.encode("ascii")
            if wc >= max_wins_ch or t + 1 + len(kb) + 1 + resp > ch_len:
                emit_prose(ch_len - t); return
            u8[t] = ord("?"); t += 1
            for b in kb:
                u8[t] = b; t += 1
            t += 1
            wid[t:t+resp] = wc; wtgt[wc] = char_to_port96(val); wc += 1; t += resp

        for k, v in fs:
            emit_fact(k, v); emit_prose(int(rng.integers(5, 10)))
        while t < ch_len - 20 and wc < max_wins_ch:
            emit_prose(int(rng.integers(7, 14)))
            r = float(rng.random())
            if r < 0.38:
                emit_fact(*fs[int(rng.integers(0, len(fs)))])
            elif r < 0.44 and prev_fs:
                emit_fact(*prev_fs[int(rng.integers(0, len(prev_fs)))])
            elif r < 0.88 or not prev_fs:
                emit_q(*fs[int(rng.integers(0, len(fs)))], 5)
            else:
                emit_q(*prev_fs[int(rng.integers(0, len(prev_fs)))], 5)
        emit_prose(ch_len - t)
        nw_ch[ci] = wc

    eb_facts = ch_facts[0]
    eb_kstride = 4
    eb_keys  = np.zeros((len(eb_facts), eb_kstride), dtype=np.uint8)
    eb_klens = np.zeros(len(eb_facts), dtype=np.int32)
    eb_tgts  = np.zeros(len(eb_facts), dtype=np.int16)
    for i, (k, v) in enumerate(eb_facts):
        kb = k.encode("ascii")
        eb_klens[i] = len(kb)
        for j, b in enumerate(kb):
            eb_keys[i, j] = b
        eb_tgts[i] = char_to_port96(v)

    return {
        "u8_all": np.ascontiguousarray(u8_all),
        "demo_all": np.ascontiguousarray(demo_all),
        "wid_all": np.ascontiguousarray(wid_all),
        "wtgt_all": np.ascontiguousarray(wtgt_all),
        "max_wins_ch": max_wins_ch,
        "nw_ch": np.ascontiguousarray(nw_ch),
        "eb_n": len(eb_facts),
        "eb_keys": np.ascontiguousarray(eb_keys),
        "eb_klens": np.ascontiguousarray(eb_klens),
        "eb_kstride": eb_kstride,
        "eb_tgts": np.ascontiguousarray(eb_tgts),
    }


def run_one_continual(
    lib, dna_tag: str, N: int, bundle: dict, prose: np.ndarray,
    seed: int = 140101, disable_clamp: bool = False, lazy_soma: bool = False,
):
    arr, h, km, ud = load_dna_spec(DNA_DIR / DNA_MAP[dna_tag])
    u8_all = bundle["u8_all"]
    demo_all = np.full_like(bundle["demo_all"], -1) if disable_clamp else bundle["demo_all"]
    wid_all, wtgt_all = bundle["wid_all"], bundle["wtgt_all"]
    num_ch, ch_len = u8_all.shape
    out_ch = (ChapterM96Metrics15 * num_ch)()
    out_eb = ContinualEbbinghausResult15()
    tmp_nvme = BRAIN_DIR / "ift15_tmp_16m.nvme"
    nvme_arg = str(tmp_nvme).encode("utf-8") if N >= 16777216 else None
    t0 = time.time()
    try:
        rc = lib.ift15_run_continual_ebbinghaus_m96(
            km, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, N,
            ctypes.c_uint64(seed), NUM_THREADS, nvme_arg, int(lazy_soma),
            num_ch, ch_len,
            u8_all.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            demo_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            wid_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            wtgt_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            bundle["max_wins_ch"], bundle["nw_ch"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bundle["eb_n"], bundle["eb_keys"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bundle["eb_klens"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bundle["eb_kstride"], bundle["eb_tgts"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            prose.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(prose),
            out_ch, ctypes.byref(out_eb),
        )
    finally:
        if tmp_nvme.exists():
            tmp_nvme.unlink()
    assert rc == 0, f"continual failed rc={rc} for {dna_tag} N={N} lazy={lazy_soma}"
    wall = time.time() - t0
    chs = []
    for ci in range(num_ch):
        c = out_ch[ci]
        chs.append({
            "ch": int(c.ch), "q1_tot": int(c.q1_tot),
            "q1_winok": int(c.q1_winok), "q1_dom_ok": int(c.q1_dom_ok),
            "chord_dom": round(float(c.chord_dom), 6),
            "acc_1hop_winok": round(float(c.acc_1hop_winok), 6),
            "acc_1hop_dom": round(float(c.acc_1hop_dom), 6),
            "prose_silence": round(float(c.prose_silence), 6),
            "mean_active_hid": round(float(c.mean_active_hid), 3),
            "mean_n_elig_post": round(float(c.mean_n_elig_post), 2),
            "mean_edges_eval": round(float(c.mean_edges_eval), 1),
            "mean_soma_evals": round(float(c.mean_soma_evals), 1),
            "soma_skip_pct": round(float(c.soma_skip_pct), 3),
            "g_inh_end": round(float(c.g_inh_end), 4),
            "w_sat_127_pct": round(float(c.w_sat_127_pct), 5),
            "cc_hit_pct": round(float(c.cc_hit_pct), 3),
            "repro_ch": int(c.repro_ch), "resusc_ch": int(c.resusc_ch),
            "bytes_per_sec": round(float(c.bytes_per_sec), 1),
        })
    mean_cdom   = sum(c["chord_dom"] for c in chs) / num_ch
    mean_winok  = sum(c["acc_1hop_winok"] for c in chs) / num_ch
    mean_domacc = sum(c["acc_1hop_dom"] for c in chs) / num_ch
    mean_psil   = sum(c["prose_silence"] for c in chs) / num_ch
    mean_nep    = sum(c["mean_n_elig_post"] for c in chs) / num_ch
    mean_edges  = sum(c["mean_edges_eval"] for c in chs) / num_ch
    mean_se     = sum(c["mean_soma_evals"] for c in chs) / num_ch
    mean_skip   = sum(c["soma_skip_pct"] for c in chs) / num_ch
    mean_cchit  = sum(c["cc_hit_pct"] for c in chs) / num_ch
    mean_bps    = sum(c["bytes_per_sec"] for c in chs) / num_ch
    act_ratio   = chs[-1]["mean_active_hid"] / max(1e-6, chs[0]["mean_active_hid"])
    eb = {
        "n_facts": int(out_eb.eb_n_facts),
        "shot0_dom": round(float(out_eb.eb_0shot_dom), 6),
        "shot0_acc": round(float(out_eb.eb_0shot_acc), 6),
        "shot0_winok": round(float(out_eb.eb_0shot_winok), 6),
        "shot1_dom": round(float(out_eb.eb_1shot_dom), 6),
        "shot1_acc": round(float(out_eb.eb_1shot_acc), 6),
        "shot1_winok": round(float(out_eb.eb_1shot_winok), 6),
        "shot3_dom": round(float(out_eb.eb_3shot_dom), 6),
        "shot3_acc": round(float(out_eb.eb_3shot_acc), 6),
        "shot3_winok": round(float(out_eb.eb_3shot_winok), 6),
        "sav_1vs0_dom_pp": round(100.0 * float(out_eb.eb_1shot_dom - out_eb.eb_0shot_dom), 2),
        "sav_3vs0_dom_pp": round(100.0 * float(out_eb.eb_3shot_dom - out_eb.eb_0shot_dom), 2),
        "sav_1vs0_acc_pp": round(100.0 * float(out_eb.eb_1shot_acc - out_eb.eb_0shot_acc), 2),
        "sav_3vs0_acc_pp": round(100.0 * float(out_eb.eb_3shot_acc - out_eb.eb_0shot_acc), 2),
    }
    return {
        "dna": DNA_MAP[dna_tag], "kernel_mode": km, "u_dim": ud, "N_total": N,
        "lazy_soma": bool(lazy_soma),
        "total_bytes": int(num_ch * ch_len), "wall_sec": round(wall, 2),
        "init_sec": round(float(out_eb.init_sec), 3),
        "rss_gib": round(float(out_eb.rss_gib), 3),
        "swap_gib": round(float(out_eb.swap_gib), 4),
        "deep_interior_frac": round(float(out_eb.deep_interior_frac), 4),
        "mean_chord_dom": round(mean_cdom, 6),
        "mean_acc_1hop_winok": round(mean_winok, 6),
        "mean_acc_1hop_dom": round(mean_domacc, 6),
        "ch1_chord_dom": chs[0]["chord_dom"],
        "ch_last_chord_dom": chs[-1]["chord_dom"],
        "ch1_acc_1hop_dom": chs[0]["acc_1hop_dom"],
        "ch_last_acc_1hop_dom": chs[-1]["acc_1hop_dom"],
        "mean_prose_silence": round(mean_psil, 6),
        "actH_ch1": chs[0]["mean_active_hid"],
        "actH_ch_last": chs[-1]["mean_active_hid"],
        "actH_ratio": round(act_ratio, 4),
        "mean_n_elig_post": round(mean_nep, 2),
        "mean_edges_eval": round(mean_edges, 1),
        "mean_soma_evals": round(mean_se, 1),
        "soma_skip_pct": round(mean_skip, 3),
        "g_inh_end": chs[-1]["g_inh_end"],
        "w_sat_127_pct": chs[-1]["w_sat_127_pct"],
        "cc_hit_pct": round(mean_cchit, 3),
        "repro_total": sum(c["repro_ch"] for c in chs),
        "resusc_total": sum(c["resusc_ch"] for c in chs),
        "mean_bytes_per_sec": round(mean_bps, 1),
        "ebbinghaus": eb,
        "chapters": chs,
    }


def main():
    t_all = time.time()
    lib = compile_ift15_lib()
    prose = load_clean_prose()

    gate0_path = RES_DIR / "gate0_ift15.json"
    gate0_data = json.loads(gate0_path.read_text()) if gate0_path.exists() else None

    out_path = RES_DIR / "summary_ift15_flight_test.json"
    summary = {
        "meta": {
            "experiment": "Starship IFT-15: Full-Suite 1-Byte/Synapse (40.48B Synapses, 64 GiB NVMe) & O(active) Lazy-Soma Flight Exam of StreamLM v53/v52/v61 vs v50 & v16",
            "num_threads": NUM_THREADS,
            "m_ports": 96,
            "chance_1hop": round(1.0 / 96.0, 6),
            "dna_map": DNA_MAP,
        },
        "gate0": gate0_data,
        "stage_15b_4char": {},
        "stage_15b_1b_pure_cochlea": {},
        "stage_15b_late_multihop": {},
        "stage_15b_firstshot_swap": {},
        "stage_15b_comp2fac": {},
        "stage_15b_closed_loop": {},
        "stage_15a_long_65kB": {},
        "stage_15a_ultrascale_25kB": {},
        "saved_demo_brains": [],
        "cold_reload_demo": None,
    }

    def save_now():
        summary["meta"]["elapsed_sec"] = round(time.time() - t_all, 2)
        out_path.write_text(json.dumps(summary, indent=2) + "\n")

    # =========================================================================
    # STAGE IFT-15B: Single-Brain M=96 Cognitive Suite (N = 4k -> 16k -> 65k, ALL 10 Genomes!)
    # =========================================================================
    print(f"\n================ [STAGE IFT-15B] Single-Brain M=96 Cognitive Suite (threads={NUM_THREADS}, 10 genomes, 4k->16k->65k) ================", flush=True)
    cog_rungs = [4096, 16384, 65536]

    # 15B-1: L=1, 2, 3, 4 Printable ASCII Word Vocalization
    print("\n--- [15B-1] M=96 L=1..4 Printable ASCII Word Vocalization (All 10 Genomes) ---", flush=True)
    st_4c = build_4char_ascii96_stream(prose, T=56000, seed=20261011)
    u8_4c, demo_4c, wid_4c, wtgt_4c, wlen_4c, wcat_4c, wc_4c = st_4c
    saved_s1_paths = {}
    demo_brain_s5 = BRAIN_DIR / "adult_ift15_v53_s5_seed101_N16384.brain"
    for tag in ALL_10_TAGS:
        summary["stage_15b_4char"][tag] = {}
        arr, h, km, ud = load_dna_spec(DNA_DIR / DNA_MAP[tag])
        for N in cog_rungs:
            m = Ascii4CharMetrics15()
            ckpt_p = None
            if tag in V53_S1_SEEDS and N == 16384:
                ckpt_p = BRAIN_DIR / f"adult_ift15_{tag}_N16384.brain"
                saved_s1_paths[tag] = ckpt_p
            elif tag == "v53_s5_101" and N == 16384:
                ckpt_p = demo_brain_s5
            ckpt = str(ckpt_p).encode("utf-8") if ckpt_p else None
            rc = lib.ift15_run_4char_ascii96(
                km, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, N,
                ctypes.c_uint64(660101), NUM_THREADS, 0, len(u8_4c),
                u8_4c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                demo_4c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wid_4c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                wtgt_4c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wlen_4c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wcat_4c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wc_4c, ckpt, ctypes.byref(m),
            )
            assert rc == 0
            rec = {
                "acc_l1": round(float(m.acc_l1), 6), "acc_l1_dom": round(float(m.acc_l1_dom), 6),
                "chord_dom_l1": round(float(m.chord_dom_l1), 6),
                "acc_l2": round(float(m.acc_l2), 6), "acc_l3": round(float(m.acc_l3), 6),
                "acc_l4": round(float(m.acc_l4), 6), "late_acc_l3": round(float(m.late_acc_l3), 6),
                "late_acc_l4": round(float(m.late_acc_l4), 6),
                "acc_l4_p2": round(float(m.acc_l4_p2), 6), "acc_l4_p3": round(float(m.acc_l4_p3), 6),
                "l3_x_chance": round(float(m.acc_l3) * (96.0**3), 2),
                "l4_x_chance": round(float(m.acc_l4) * (96.0**4), 2),
                "unknown_silence": round(float(m.unknown_silence), 6),
                "prose_silence": round(float(m.prose_silence), 6),
                "mean_active_hid": round(float(m.mean_active_hid), 3),
                "mean_n_elig_post": round(float(m.mean_n_elig_post), 2),
                "g_inh_final": round(float(m.g_inh_final), 4),
                "w_sat_127_pct": round(float(m.w_sat_127_pct), 5),
                "repro_total": int(m.repro_total),
                "bytes_per_sec": round(float(m.bytes_per_sec), 1),
            }
            summary["stage_15b_4char"][tag][f"N{N}"] = rec
            print(
                f"  [15B-1 {tag:12s} N={N:5d}] L1={100*rec['acc_l1']:5.1f}% (dom={100*rec['acc_l1_dom']:5.1f}%, ch={100*rec['chord_dom_l1']:5.1f}%) "
                f"L2={100*rec['acc_l2']:5.1f}% L3={100*rec['acc_l3']:5.2f}% L4={100*rec['acc_l4']:5.2f}% "
                f"| unkSil={100*rec['unknown_silence']:5.1f}% prSil={100*rec['prose_silence']:5.1f}% "
                f"| actH={rec['mean_active_hid']:4.1f} n_ep={rec['mean_n_elig_post']:5.1f} g={rec['g_inh_final']:.2f}",
                flush=True,
            )
        save_now()

    summary["stage_15b_4char"]["v53_s1_3seed_mean_sd"] = aggregate_v53_s1_dict(
        summary["stage_15b_4char"], cog_rungs,
        ["acc_l1", "acc_l1_dom", "chord_dom_l1", "acc_l2", "acc_l3", "acc_l4", "unknown_silence", "prose_silence", "mean_active_hid", "mean_n_elig_post", "g_inh_final"],
    )

    # Pick best v53_s1 seed at N=16,384 by (acc_l1_dom, acc_l2, acc_l4) and remove non-selected scratch .brain files
    best_s1_demo_tag = max(
        V53_S1_SEEDS,
        key=lambda t: (
            summary["stage_15b_4char"][t]["N16384"]["acc_l1_dom"],
            summary["stage_15b_4char"][t]["N16384"]["acc_l2"],
            summary["stage_15b_4char"][t]["N16384"]["acc_l4"],
        ),
    )
    demo_brain_s1 = saved_s1_paths[best_s1_demo_tag]
    for t, p in saved_s1_paths.items():
        if t != best_s1_demo_tag and p.exists():
            p.unlink()
    for tag_b, bp in ((best_s1_demo_tag, demo_brain_s1), ("v53_s5_101", demo_brain_s5)):
        if bp.exists():
            summary["saved_demo_brains"].append({
                "filename": bp.name, "dna": DNA_MAP[tag_b], "N_total": 16384,
                "size_mb": round(bp.stat().st_size / (1024.0 * 1024.0), 2),
            })
    save_now()

    # Cold disk reload + live /teach demo via talk_to_brain_v15.py --demo
    demo_brains_exist = [str(p) for p in (demo_brain_s1, demo_brain_s5) if p.exists()]
    if demo_brains_exist:
        print("\n--- [15B-Demo] Cold Disk Reload + Live /teach via talk_to_brain_v15.py --demo ---", flush=True)
        subprocess.run(
            [sys.executable, str(IFT15_DIR / "talk_to_brain_v15.py"), "--demo",
             "--brain", *demo_brains_exist, "--threads", str(NUM_THREADS)],
            check=True,
        )
        tr_path = RES_DIR / "ift15_demo_transcript.json"
        if tr_path.exists():
            summary["cold_reload_demo"] = json.loads(tr_path.read_text())
        save_now()

    # 15B-1b: Pure-Cochlear (clamp=0, demo_idx=-1) vs Vocal-Rehearsal (clamp=1) @ N=4k & 16k
    print("\n--- [15B-1b] Pure-Cochlear (clamp=0) vs Vocal-Rehearsal (clamp=1) Bottleneck Diagnostic (N=4k & 16k) ---", flush=True)
    demo_neg1_4c = np.full_like(demo_4c, -1)
    b_ch1 = build_continual_k16_to_80_chapters(prose, num_ch=1, ch_len=13000, seed=20261401)
    pc_rungs = [4096, 16384]
    for tag in ALL_10_TAGS:
        summary["stage_15b_1b_pure_cochlea"][tag] = {}
        arr, h, km, ud = load_dna_spec(DNA_DIR / DNA_MAP[tag])
        for N in pc_rungs:
            m0 = Ascii4CharMetrics15()
            rc = lib.ift15_run_4char_ascii96(
                km, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, N,
                ctypes.c_uint64(660101), NUM_THREADS, 0, len(u8_4c),
                u8_4c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                demo_neg1_4c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wid_4c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                wtgt_4c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wlen_4c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wcat_4c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wc_4c, None, ctypes.byref(m0),
            )
            assert rc == 0
            ref_c1 = summary["stage_15b_4char"][tag][f"N{N}"]
            c1_dom = float(ref_c1["acc_l1_dom"])
            c0_dom = float(m0.acc_l1_dom)

            r_1h_c1 = run_one_continual(lib, tag, N, b_ch1, prose, seed=140101, disable_clamp=False)
            r_1h_c0 = run_one_continual(lib, tag, N, b_ch1, prose, seed=140101, disable_clamp=True)

            rec = {
                "vocal_clamp_domAcc": round(c1_dom, 6),
                "pure_cochlea_domAcc": round(c0_dom, 6),
                "vocal_crutch_gap_pp": round(100.0 * (c1_dom - c0_dom), 2),
                "pure_cochlea_winOk": round(float(m0.acc_l1), 6),
                "pure_cochlea_chordDom": round(float(m0.chord_dom_l1), 6),
                "pure_cochlea_l2": round(float(m0.acc_l2), 6),
                "pure_cochlea_l3": round(float(m0.acc_l3), 6),
                "pure_cochlea_l4": round(float(m0.acc_l4), 6),
                "k16_1hop_clamp1_domAcc": r_1h_c1["mean_acc_1hop_dom"],
                "k16_1hop_clamp0_domAcc": r_1h_c0["mean_acc_1hop_dom"],
                "k16_1hop_clamp1_chordDom": r_1h_c1["mean_chord_dom"],
                "k16_1hop_clamp0_chordDom": r_1h_c0["mean_chord_dom"],
                "k16_1hop_vocal_crutch_gap_pp": round(100.0 * (r_1h_c1["mean_acc_1hop_dom"] - r_1h_c0["mean_acc_1hop_dom"]), 2),
            }
            summary["stage_15b_1b_pure_cochlea"][tag][f"N{N}"] = rec
            print(
                f"  [15B-1b {tag:12s} N={N:5d}] 4char-L1: clamp1={100*c1_dom:5.1f}% vs clamp0={100*c0_dom:5.1f}% (gap={rec['vocal_crutch_gap_pp']:+5.1f}pp) "
                f"| K16-1H: clamp1={100*rec['k16_1hop_clamp1_domAcc']:5.1f}% vs clamp0={100*rec['k16_1hop_clamp0_domAcc']:5.1f}% (gap={rec['k16_1hop_vocal_crutch_gap_pp']:+5.1f}pp)",
                flush=True,
            )
        save_now()
    summary["stage_15b_1b_pure_cochlea"]["v53_s1_3seed_mean_sd"] = aggregate_v53_s1_dict(
        summary["stage_15b_1b_pure_cochlea"], pc_rungs,
        ["vocal_clamp_domAcc", "pure_cochlea_domAcc", "vocal_crutch_gap_pp",
         "k16_1hop_clamp1_domAcc", "k16_1hop_clamp0_domAcc", "k16_1hop_vocal_crutch_gap_pp"],
    )
    save_now()

    # 15B-2a: Sealed Post-Mutation Reverse-Order Multi-Hop (pm-2hL)
    print("\n--- [15B-2a] Sealed Post-Mutation Reverse-Order Multi-Hop (pm-2hL, All 10 Genomes) ---", flush=True)
    st_late = build_late_grounded_ascii96_stream(prose, T=48000, seed=20261001)
    u8, demo, wid, wtgt, wlen, wcat, wpm, wc = st_late
    for tag in ALL_10_TAGS:
        summary["stage_15b_late_multihop"][tag] = {}
        arr, h, km, ud = load_dna_spec(DNA_DIR / DNA_MAP[tag])
        for N in cog_rungs:
            m = LateAsciiMetrics15()
            rc = lib.ift15_run_late_ascii96(
                km, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, N,
                ctypes.c_uint64(770101), NUM_THREADS, 0, len(u8),
                u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wpm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wc, ctypes.byref(m),
            )
            assert rc == 0
            rec = {
                "acc_1hop": round(float(m.acc_1hop), 6), "acc_1hop_dom": round(float(m.acc_1hop_dom), 6),
                "chord_dom_1h": round(float(m.chord_dom_1h), 6),
                "acc_2hop_late": round(float(m.acc_2hop_late), 6),
                "acc_3hop_late": round(float(m.acc_3hop_late), 6),
                "postmut_2hl": round(float(m.postmut_2hl), 6),
                "postmut_3hl": round(float(m.postmut_3hl), 6),
                "unknown_silence": round(float(m.unknown_silence), 6),
                "prose_silence": round(float(m.prose_silence), 6),
                "mean_active_hid": round(float(m.mean_active_hid), 3),
                "mean_n_elig_post": round(float(m.mean_n_elig_post), 2),
                "g_inh_final": round(float(m.g_inh_final), 4),
                "bytes_per_sec": round(float(m.bytes_per_sec), 1),
            }
            summary["stage_15b_late_multihop"][tag][f"N{N}"] = rec
            print(
                f"  [15B-2a {tag:12s} N={N:5d}] 1H={100*rec['acc_1hop']:5.1f}% (dom={100*rec['acc_1hop_dom']:5.1f}%, ch={100*rec['chord_dom_1h']:5.1f}%) "
                f"2hL={100*rec['acc_2hop_late']:5.1f}% pm2hL={100*rec['postmut_2hl']:5.1f}% "
                f"| actH={rec['mean_active_hid']:4.1f} n_ep={rec['mean_n_elig_post']:5.1f} g={rec['g_inh_final']:.2f}",
                flush=True,
            )
        save_now()
    summary["stage_15b_late_multihop"]["v53_s1_3seed_mean_sd"] = aggregate_v53_s1_dict(
        summary["stage_15b_late_multihop"], cog_rungs,
        ["acc_1hop", "acc_1hop_dom", "chord_dom_1h", "acc_2hop_late", "postmut_2hl", "mean_n_elig_post", "g_inh_final"],
    )
    save_now()

    # 15B-2b: Strict 1st-Shot (blood_dE == 0) Critical-Edge Swap (2hF, 2hL, 3hF, 3hL)
    print("\n--- [15B-2b] Strict 1st-Shot (blood_dE == 0) Critical-Edge Swap (2hF, 2hL, 3hF, 3hL, All 10 Genomes) ---", flush=True)
    for mi, mode in enumerate(["2hF", "2hL", "3hF", "3hL"]):
        summary["stage_15b_firstshot_swap"][mode] = {}
        b = build_counterfactual_bundle(prose, 96, mode, seed=20261100 + 96 * 10 + mi)
        u8_b, dm_b, wi_b, wt_b, nw_b = b["st_base"]
        u8_A, dm_A, wi_A, wt_A, nw_A = b["st_A"]
        u8_B, dm_B, wi_B, wt_B, nw_B = b["st_B"]
        u8_M, dm_M, wi_M, wt_M, nw_M = b["st_M"]
        for tag in ALL_10_TAGS:
            summary["stage_15b_firstshot_swap"][mode][tag] = {}
            arr, h, km, ud = load_dna_spec(DNA_DIR / DNA_MAP[tag])
            for N in cog_rungs:
                m = FirstShotSwapMetrics15()
                rc = lib.ift15_run_firstshot_edgeswap(
                    km, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, N,
                    ctypes.c_uint64(110101), NUM_THREADS, 0,
                    len(u8_b), u8_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), dm_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    wi_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wt_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), nw_b,
                    len(u8_A),
                    u8_A.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), dm_A.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    wi_A.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wt_A.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), nw_A,
                    u8_B.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), dm_B.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    wi_B.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wt_B.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), nw_B,
                    u8_M.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), dm_M.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    wi_M.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wt_M.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), nw_M,
                    16, b["pkeys"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), b["pklens"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    b["key_stride"], b["tgt_a1"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), b["tgt_a2"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    b["is_3hop"], prose.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(prose), ctypes.byref(m),
                )
                assert rc == 0 and m.exam_max_abs_blood_dE == 0.0 and m.exam_max_queries_per_entity == 1
                rec = {
                    "base_1hop_acc": round(float(m.base_1hop_acc), 6),
                    "base_chord_dom": round(float(m.base_chord_dom), 6),
                    "acc_1st_pooled": round(float(m.acc_1st_pooled), 6),
                    "acc_mask": round(float(m.acc_mask), 6),
                    "delta_swap": round(float(m.delta_swap), 6),
                    "d_joint": round(float(m.d_joint), 6),
                    "chord_1st_pooled": round(float(m.chord_1st_pooled), 6),
                    "chord_delta_swap": round(float(m.chord_delta_swap), 6),
                    "rl4_q1_acc": round(float(m.rl4_q1_acc), 6),
                    "rl4_q4_acc": round(float(m.rl4_q4_acc), 6),
                }
                summary["stage_15b_firstshot_swap"][mode][tag][f"N{N}"] = rec
                print(
                    f"  [15B-2b {mode} {tag:12s} N={N:5d}] base={100*rec['base_1hop_acc']:5.1f}% "
                    f"| 1st={100*rec['acc_1st_pooled']:5.1f}% mask={100*rec['acc_mask']:5.1f}% "
                    f"| dSwap={100*rec['delta_swap']:+5.1f}pp (ch={100*rec['chord_delta_swap']:+5.1f}pp) D_jnt={100*rec['d_joint']:4.1f}% "
                    f"| RL4={100*rec['rl4_q1_acc']:4.1f}%->{100*rec['rl4_q4_acc']:4.1f}%",
                    flush=True,
                )
            save_now()
        summary["stage_15b_firstshot_swap"][mode]["v53_s1_3seed_mean_sd"] = aggregate_v53_s1_dict(
            summary["stage_15b_firstshot_swap"][mode], cog_rungs,
            ["base_1hop_acc", "acc_1st_pooled", "delta_swap", "chord_delta_swap", "d_joint"],
        )
        save_now()

    # 15B-3a: 6-Tick Compositional 2-Factor (? Noun Verb -> c1 c2)
    print("\n--- [15B-3a] 6-Tick Compositional 2-Factor Working Memory (hc1, hc2, held_exact, All 10 Genomes) ---", flush=True)
    st_comp = build_comp_2fac_ascii96_stream(prose, T=50000, seed=20261003)
    u8, demo, wid, wtgt, wlen, wcat, wheld, wc = st_comp
    for tag in ALL_10_TAGS:
        summary["stage_15b_comp2fac"][tag] = {}
        arr, h, km, ud = load_dna_spec(DNA_DIR / DNA_MAP[tag])
        for N in cog_rungs:
            m = Comp2FacMetrics15()
            rc = lib.ift15_run_comp2fac_ascii96(
                km, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, N,
                ctypes.c_uint64(990101), NUM_THREADS, 0, len(u8),
                u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wheld.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wc, ctypes.byref(m),
            )
            assert rc == 0
            rec = {
                "train_exact": round(float(m.train_exact), 6), "train_c1": round(float(m.train_c1), 6),
                "train_c2": round(float(m.train_c2), 6), "held_exact": round(float(m.held_exact), 6),
                "held_c1": round(float(m.held_c1), 6), "held_c2": round(float(m.held_c2), 6),
                "held_exact_x_chance": round(float(m.held_exact) * 9216.0, 2),
                "unknown_silence": round(float(m.unknown_silence), 6),
                "prose_silence": round(float(m.prose_silence), 6),
                "mean_active_hid": round(float(m.mean_active_hid), 3),
                "mean_n_elig_post": round(float(m.mean_n_elig_post), 2),
            }
            summary["stage_15b_comp2fac"][tag][f"N{N}"] = rec
            print(
                f"  [15B-3a {tag:12s} N={N:5d}] trEx={100*rec['train_exact']:5.1f}% "
                f"| hc1={100*rec['held_c1']:5.1f}% hc2={100*rec['held_c2']:5.1f}% hex={100*rec['held_exact']:5.2f}% ({rec['held_exact_x_chance']:6.1f}x)",
                flush=True,
            )
        save_now()
    summary["stage_15b_comp2fac"]["v53_s1_3seed_mean_sd"] = aggregate_v53_s1_dict(
        summary["stage_15b_comp2fac"], cog_rungs,
        ["train_exact", "held_c1", "held_c2", "held_exact", "held_exact_x_chance"],
    )
    save_now()

    # 15B-3b: Closed-Loop Grounded Tool (R_step1 = 0 vs Open-Loop Yoked)
    print("\n--- [15B-3b] Closed-Loop Grounded Tool (R_step1 = 0) vs Open-Loop Yoked (All 10 Genomes) ---", flush=True)
    b11c = build_11c_bundle(prose, 96, "grounded_tool", n_episodes=160, seed=20261200 + 96 * 10)
    u8_b, dm_b, wi_b, wt_b, nw_b = b11c["st_base"]
    for tag in ALL_10_TAGS:
        summary["stage_15b_closed_loop"][tag] = {}
        arr, h, km, ud = load_dna_spec(DNA_DIR / DNA_MAP[tag])
        for N in cog_rungs:
            m = ClosedLoopMetrics15()
            rc = lib.ift15_run_closed_loop_inquiry(
                km, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, N,
                ctypes.c_uint64(310101), NUM_THREADS, 0,
                len(u8_b), u8_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), dm_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wi_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wt_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), nw_b,
                4, b11c["bkeys"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), b11c["blens"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), b11c["kstride"],
                b11c["bacts"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                4, b11c["ckeys"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), b11c["clens"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                b11c["cacts"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                160, b11c["ep_box"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), b11c["ep_cue"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                prose.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(prose), ctypes.byref(m),
            )
            assert rc == 0
            rec = {
                "base_cue_acc": round(float(m.base_cue_acc), 6),
                "closed_inspect_rate": round(float(m.closed_inspect_rate), 6),
                "closed_inspect_and_harvest": round(float(m.closed_inspect_and_harvest), 6),
                "closed_harvest_given_inspect": round(float(m.closed_harvest_given_inspect), 6),
                "yoked_harvest": round(float(m.yoked_harvest), 6),
                "agency_lift": round(float(m.agency_lift), 6),
                "late_agency_lift": round(float(m.late_agency_lift), 6),
                "g_inh_final": round(float(m.g_inh_final), 4),
            }
            summary["stage_15b_closed_loop"][tag][f"N{N}"] = rec
            print(
                f"  [15B-3b {tag:12s} N={N:5d}] insp={100*rec['closed_inspect_rate']:5.1f}% "
                f"both={100*rec['closed_inspect_and_harvest']:5.1f}% (h|i={100*rec['closed_harvest_given_inspect']:4.1f}%) "
                f"| yk={100*rec['yoked_harvest']:5.1f}% | lift={100*rec['agency_lift']:+5.1f}pp (late={100*rec['late_agency_lift']:+5.1f}pp)",
                flush=True,
            )
        save_now()
    summary["stage_15b_closed_loop"]["v53_s1_3seed_mean_sd"] = aggregate_v53_s1_dict(
        summary["stage_15b_closed_loop"], cog_rungs,
        ["closed_inspect_rate", "closed_inspect_and_harvest", "yoked_harvest", "agency_lift", "late_agency_lift"],
    )
    save_now()

    # =========================================================================
    # STAGE IFT-15A-1: Long 65,000 B (5 x 13,000 B, K: 16 -> 80, seed=20261401)
    # =========================================================================
    print("\n================ [STAGE IFT-15A-1] 65kB (K:16->80) M=96 Continual + Ebbinghaus (4k -> 1.05M) ================", flush=True)
    b_long = build_continual_k16_to_80_chapters(prose, num_ch=5, ch_len=13000, seed=20261401)
    # (out_key, dna_tag, lazy_soma, rungs)
    long_specs = [
        ("v53_s1_101",      "v53_s1_101", False, [4096, 16384, 65536, 262144]),
        ("v53_s1_202",      "v53_s1_202", False, [4096, 16384, 65536, 262144]),
        ("v53_s1_303",      "v53_s1_303", False, [4096, 16384, 65536, 262144]),
        ("v53_s5_101",      "v53_s5_101", False, [4096, 16384, 65536, 262144, 1048576]),
        ("v52_s1_101",      "v52_s1_101", False, [4096, 16384, 65536, 262144, 1048576]),
        ("v61_s1_202",      "v61_s1_202", False, [4096, 16384, 65536, 262144, 1048576]),
        ("v61_s1_202_lazy", "v61_s1_202", True,  [4096, 16384, 65536, 262144, 1048576]),
        ("v50_s1_202",      "v50_s1_202", False, [4096, 16384, 65536, 262144, 1048576]),
        ("v16_s3",          "v16_s3",     False, [4096, 16384, 65536, 262144, 1048576]),
    ]
    for out_k, dna_tag, lazy_f, rungs in long_specs:
        summary["stage_15a_long_65kB"][out_k] = {}
        for N in rungs:
            rec = run_one_continual(lib, dna_tag, N, b_long, prose, seed=140101, lazy_soma=lazy_f)
            summary["stage_15a_long_65kB"][out_k][f"N{N}"] = rec
            eb = rec["ebbinghaus"]
            print(
                f"  [15A-65k {out_k:15s} N={N:7d}] chDom={100*rec['mean_chord_dom']:5.1f}% domAcc={100*rec['mean_acc_1hop_dom']:5.1f}% "
                f"(Ch5={100*rec['ch_last_acc_1hop_dom']:5.1f}%) prSil={100*rec['mean_prose_silence']:5.1f}% "
                f"| Eb(0->1->3)={100*eb['shot0_acc']:4.1f}->{100*eb['shot1_acc']:4.1f}->{100*eb['shot3_acc']:4.1f}% ({eb['sav_3vs0_acc_pp']:+5.1f}pp) "
                f"| actH={rec['actH_ch1']:4.1f}->{rec['actH_ch_last']:4.1f} ({rec['actH_ratio']:.2f}x) "
                f"| n_ep={rec['mean_n_elig_post']:6.1f} skip={rec['soma_skip_pct']:4.1f}% "
                f"| RSS={rec['rss_gib']:5.2f}G {rec['mean_bytes_per_sec']:6.1f} B/s ({rec['wall_sec']:.1f}s)",
                flush=True,
            )
            save_now()
    # Run best v53_s1 seed at N=1,048,576 on 65kB
    best_v53_long = max(V53_S1_SEEDS, key=lambda t: summary["stage_15a_long_65kB"][t]["N262144"]["mean_acc_1hop_dom"])
    summary["stage_15a_long_65kB"]["best_v53_s1_seed_for_1M"] = best_v53_long
    rec_1m = run_one_continual(lib, best_v53_long, 1048576, b_long, prose, seed=140101, lazy_soma=False)
    summary["stage_15a_long_65kB"][best_v53_long]["N1048576"] = rec_1m
    eb = rec_1m["ebbinghaus"]
    print(
        f"  [15A-65k {best_v53_long:15s} N=1048576] chDom={100*rec_1m['mean_chord_dom']:5.1f}% domAcc={100*rec_1m['mean_acc_1hop_dom']:5.1f}% "
        f"(Ch5={100*rec_1m['ch_last_acc_1hop_dom']:5.1f}%) | Eb={100*eb['shot0_acc']:4.1f}->{100*eb['shot1_acc']:4.1f}->{100*eb['shot3_acc']:4.1f}% "
        f"| n_ep={rec_1m['mean_n_elig_post']:6.1f} | RSS={rec_1m['rss_gib']:5.2f}G {rec_1m['mean_bytes_per_sec']:6.1f} B/s ({rec_1m['wall_sec']:.1f}s)",
        flush=True,
    )
    summary["stage_15a_long_65kB"]["v53_s1_3seed_mean_sd"] = aggregate_v53_s1_dict(
        summary["stage_15a_long_65kB"], [4096, 16384, 65536, 262144],
        ["mean_chord_dom", "mean_acc_1hop_dom", "mean_acc_1hop_winok", "ch_last_acc_1hop_dom",
         "mean_prose_silence", "mean_n_elig_post", "g_inh_end"],
    )
    save_now()

    # =========================================================================
    # STAGE IFT-15A-2: Matched 25,000 B (5 x 5,000 B, K: 16 -> 80, seed=20261402)
    #                  Up to N = 8,388,608 (32 GiB RAM, 20.24B syn)
    #                    AND N = 16,777,216 (64 GiB NVMe, 40.48B syn, 0 swap!)
    # =========================================================================
    print("\n================ [STAGE IFT-15A-2] 25kB Ultra-Scale (65k -> 8.39M [20.24B] -> 16.78M [40.48B syn, 64 GiB NVMe]) ================", flush=True)
    b_ultra = build_continual_k16_to_80_chapters(prose, num_ch=5, ch_len=5000, seed=20261402)
    ultra_plan = [
        ("v53_s1_101",      "v53_s1_101", False, [65536, 262144, 1048576, 4194304, 8388608]),
        ("v53_s1_202",      "v53_s1_202", False, [65536, 262144, 1048576, 4194304, 8388608]),
        ("v53_s1_303",      "v53_s1_303", False, [65536, 262144, 1048576, 4194304]),
        ("v53_s5_101",      "v53_s5_101", False, [65536, 262144, 1048576, 4194304, 8388608]),
        ("v52_s1_101",      "v52_s1_101", False, [65536, 262144, 1048576, 4194304, 8388608]),
        ("v61_s1_202",      "v61_s1_202", False, [65536, 262144, 1048576, 4194304, 8388608]),
        ("v61_s1_202_lazy", "v61_s1_202", True,  [65536, 262144, 1048576, 4194304, 8388608]),
        ("v50_s1_202",      "v50_s1_202", False, [65536, 262144, 1048576, 4194304, 8388608]),
        ("v16_s3",          "v16_s3",     False, [65536, 262144, 1048576, 4194304, 8388608]),
    ]
    for out_k, dna_tag, lazy_f, rungs in ultra_plan:
        summary["stage_15a_ultrascale_25kB"][out_k] = {}
        for N in rungs:
            rec = run_one_continual(lib, dna_tag, N, b_ultra, prose, seed=140201, lazy_soma=lazy_f)
            summary["stage_15a_ultrascale_25kB"][out_k][f"N{N}"] = rec
            eb = rec["ebbinghaus"]
            print(
                f"  [15A-25k {out_k:15s} N={N:8d}] chDom={100*rec['mean_chord_dom']:5.1f}% domAcc={100*rec['mean_acc_1hop_dom']:5.1f}% "
                f"(Ch5={100*rec['ch_last_acc_1hop_dom']:5.1f}%) prSil={100*rec['mean_prose_silence']:5.1f}% "
                f"| Eb(0->1->3)={100*eb['shot0_acc']:4.1f}->{100*eb['shot1_acc']:4.1f}->{100*eb['shot3_acc']:4.1f}% ({eb['sav_3vs0_acc_pp']:+5.1f}pp) "
                f"| actH={rec['actH_ch1']:4.1f}->{rec['actH_ch_last']:4.1f} ({rec['actH_ratio']:.2f}x) "
                f"| n_ep={rec['mean_n_elig_post']:6.1f} skip={rec['soma_skip_pct']:4.1f}% "
                f"| RSS={rec['rss_gib']:5.2f}G (swp={rec['swap_gib']:.2f}) {rec['mean_bytes_per_sec']:6.1f} B/s ({rec['wall_sec']:.1f}s)",
                flush=True,
            )
            save_now()

    summary["stage_15a_ultrascale_25kB"]["v53_s1_3seed_mean_sd"] = aggregate_v53_s1_dict(
        summary["stage_15a_ultrascale_25kB"], [65536, 262144, 1048576, 4194304],
        ["mean_chord_dom", "mean_acc_1hop_dom", "mean_acc_1hop_winok", "ch_last_acc_1hop_dom",
         "mean_prose_silence", "mean_n_elig_post", "g_inh_end"],
    )

    # Grand Finale: N = 16,777,216 (64.0 GiB PCIe 5.0 NVMe page arena, 40.48 Billion Synapses, 0.00 GiB swap!)
    # on best v53_s1 seed (selected from 8.39M) AND v61_s1_202 (lazy_soma=True)!
    best_v53_16m = max(
        ["v53_s1_101", "v53_s1_202"],
        key=lambda t: summary["stage_15a_ultrascale_25kB"][t]["N8388608"]["mean_acc_1hop_dom"],
    )
    summary["stage_15a_ultrascale_25kB"]["best_v53_s1_seed_for_16M"] = best_v53_16m
    print(f"\n--- [15A-2 GRAND FINALE: N=16,777,216 (40.48 Billion Synapses, 64.0 GiB PCIe 5.0 NVMe)] {best_v53_16m} & v61_s1_202_lazy ---", flush=True)
    for out_k, dna_tag, lazy_f in (
        (best_v53_16m, best_v53_16m, False),
        ("v61_s1_202_lazy", "v61_s1_202", True),
    ):
        rec16 = run_one_continual(lib, dna_tag, 16777216, b_ultra, prose, seed=140201, lazy_soma=lazy_f)
        summary["stage_15a_ultrascale_25kB"][out_k]["N16777216"] = rec16
        eb = rec16["ebbinghaus"]
        print(
            f"  [15A-25k {out_k:15s} N=16777216 (40.48B syn!)] chDom={100*rec16['mean_chord_dom']:5.1f}% domAcc={100*rec16['mean_acc_1hop_dom']:5.1f}% "
            f"(Ch5={100*rec16['ch_last_acc_1hop_dom']:5.1f}%) prSil={100*rec16['mean_prose_silence']:5.1f}% "
            f"| Eb(0->1->3)={100*eb['shot0_acc']:4.1f}->{100*eb['shot1_acc']:4.1f}->{100*eb['shot3_acc']:4.1f}% ({eb['sav_3vs0_acc_pp']:+5.1f}pp) "
            f"| actH={rec16['actH_ch1']:4.1f}->{rec16['actH_ch_last']:4.1f} ({rec16['actH_ratio']:.2f}x) "
            f"| n_ep={rec16['mean_n_elig_post']:6.1f} skip={rec16['soma_skip_pct']:4.1f}% repro={rec16['repro_total']} resusc={rec16['resusc_total']} "
            f"| RSS={rec16['rss_gib']:5.2f}G (swp={rec16['swap_gib']:.2f}) {rec16['mean_bytes_per_sec']:6.1f} B/s ({rec16['wall_sec']:.1f}s)",
            flush=True,
        )
        save_now()

    summary["meta"]["total_wall_sec"] = round(time.time() - t_all, 2)
    save_now()
    print(f"\n=== [STARSHIP IFT-15 FULL FLIGHT EXAM COMPLETE (100% ZERO EARLY STOP)] Saved {out_path} in {summary['meta']['total_wall_sec']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
