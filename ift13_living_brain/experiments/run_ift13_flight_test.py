#!/usr/bin/env python3
"""
Starship IFT-13 Unified-Current Living-Brain Flight Test Battery (`run_ift13_flight_test.py`):
  * Strict ZERO DNA evolution & ZERO DNA edits (unmodified SHA-256 frozen .bin genomes).
  * CPU + Physical RAM (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=16`), 0 swap.
  * Stage IFT-13A-1: Long 65,000 B (5 x 13,000 B, K: 16 -> 80) M=96 Continual Scaling +
                     Ebbinghaus 0 -> 1 -> 3-Shot Savings across N = 4k -> 16k -> 65k -> 262k (1 GiB)
                     (all 5 genomes: v41_s0, v41_s5, v42_s0, v23_s3, v16_s3) + N = 1.05M (4 GiB, 2.53B syn).
  * Stage IFT-13A-2: Matched 25,000 B (5 x 5,000 B, K: 16 -> 80) Ultra-Scale Continual Scaling +
                     Ebbinghaus 0 -> 1 -> 3-Shot Savings across
                     N = 65k -> 262k -> 1.05M (4 GiB, 2.53B) -> 4.19M (16 GiB, 10.12B) -> 8.39M (32 GiB, 20.24B)!
  * Stage IFT-13B:   Single-Brain M=96 Cognitive Suite (N = 4k -> 16k -> 65k):
                     - 13B-1:  L = 1, 2, 3, 4 printable ASCII word vocalization (0 argmax, 0 speak_th!)
                               + saves N=16,384 v41_s0 adult brain & runs talk_to_brain_v13.py --demo!
                     - 13B-2a: Sealed post-mutation reverse-order multi-hop (pm-2hL)
                     - 13B-2b: Strict 1st-shot (blood_dE == 0) critical-edge swap (2hF, 2hL, 3hF, 3hL)
                     - 13B-3a: 6-tick `? Noun Verb -> c1 c2` working memory (hc1, hc2, held_exact)
                     - 13B-3b: Closed-loop `grounded_tool` (R_step1 = 0) vs Open-Loop Yoked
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
os.environ.setdefault("OMP_NUM_THREADS", "16")

IFT13_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = IFT13_DIR.parent
RES_DIR   = IFT13_DIR / "results"
DNA_DIR   = IFT13_DIR / "frozen_dna"
BRAIN_DIR = Path(os.environ.get("IFT13_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
RES_DIR.mkdir(parents=True, exist_ok=True)
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

for p in (
    str(REPO_ROOT),
    str(IFT13_DIR / "tests"),
    str(REPO_ROOT / "ift10_living_brain" / "experiments"),
    str(REPO_ROOT / "ift11_living_brain" / "experiments"),
    str(REPO_ROOT / "ift12_living_brain" / "experiments"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from data.language_streams import WikiCorpus
from test_gate0_ift13 import (
    Ascii4CharMetrics13, ChapterM96Metrics13, ClosedLoopMetrics13,
    Comp2FacMetrics13, ContinualEbbinghausResult13, FirstShotSwapMetrics13,
    LateAsciiMetrics13, compile_ift13_lib, load_dna_spec,
)
from run_ift10a_vecsoma_wm import build_comp_2fac_ascii96_stream, build_late_grounded_ascii96_stream
from run_ift10b_4char_nvme262k import build_4char_ascii96_stream
from run_ift11a_firstshot_edgeswap import build_counterfactual_bundle
from run_ift11c_closed_loop_inquiry import build_11c_bundle

NUM_THREADS = int(os.environ.get("OMP_NUM_THREADS", "16"))

DNA_MAP = {
    "v41_s0": "v41_s0_seed101.bin",
    "v41_s5": "v41_s5_seed101.bin",
    "v42_s0": "v42_s0_seed101.bin",
    "v23_s3": "v23_s3_seed101.bin",
    "v23_s1": "v23_s1_seed101.bin",
    "v16_s3": "v16_s3_seed101.bin",
    "v16_s1": "v16_s1_seed101.bin",
}


def char_to_port96(ch: str) -> int:
    b = ord(ch)
    if 32 <= b <= 126: return b - 32
    if b == 10: return 95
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


def build_continual_k16_to_80_chapters(prose: np.ndarray, num_ch: int = 5, ch_len: int = 13000, seed: int = 20261301):
    """M=96 Printable-ASCII multi-chapter continual stream: K: 16 -> 80 facts (16 new facts/chapter) + Chapter-1 Ebbinghaus table."""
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
            if nw <= 0: return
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
            if t + len(kb) + gap + 1 > ch_len: emit_prose(ch_len - t); return
            for b in kb: u8[t] = b; t += 1
            t += gap
            u8[t] = ord(val); demo[t] = char_to_port96(val); t += 1

        def emit_q(key: str, val: str, resp: int = 5):
            nonlocal t, wc
            kb = key.encode("ascii")
            if wc >= max_wins_ch or t + 1 + len(kb) + 1 + resp > ch_len: emit_prose(ch_len - t); return
            u8[t] = ord("?"); t += 1
            for b in kb: u8[t] = b; t += 1
            t += 1
            wid[t:t+resp] = wc; wtgt[wc] = char_to_port96(val); wc += 1; t += resp

        for k, v in fs:
            emit_fact(k, v); emit_prose(int(rng.integers(5, 10)))
        while t < ch_len - 20 and wc < max_wins_ch:
            emit_prose(int(rng.integers(7, 14)))
            r = float(rng.random())
            if r < 0.38: emit_fact(*fs[int(rng.integers(0, len(fs)))])
            elif r < 0.44 and prev_fs: emit_fact(*prev_fs[int(rng.integers(0, len(prev_fs)))])
            elif r < 0.88 or not prev_fs: emit_q(*fs[int(rng.integers(0, len(fs)))], 5)
            else: emit_q(*prev_fs[int(rng.integers(0, len(prev_fs)))], 5)
        emit_prose(ch_len - t)
        nw_ch[ci] = wc

    # Chapter-1 Ebbinghaus probe facts (16 facts)
    eb_facts = ch_facts[0]
    eb_kstride = 4
    eb_keys  = np.zeros((len(eb_facts), eb_kstride), dtype=np.uint8)
    eb_klens = np.zeros(len(eb_facts), dtype=np.int32)
    eb_tgts  = np.zeros(len(eb_facts), dtype=np.int16)
    for i, (k, v) in enumerate(eb_facts):
        kb = k.encode("ascii")
        eb_klens[i] = len(kb)
        for j, b in enumerate(kb): eb_keys[i, j] = b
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


def run_one_continual(lib, tag: str, N: int, bundle: dict, prose: np.ndarray, seed: int = 130101):
    arr, h, ud, uni = load_dna_spec(DNA_DIR / DNA_MAP[tag])
    u8_all, demo_all, wid_all, wtgt_all = bundle["u8_all"], bundle["demo_all"], bundle["wid_all"], bundle["wtgt_all"]
    num_ch, ch_len = u8_all.shape
    out_ch = (ChapterM96Metrics13 * num_ch)()
    out_eb = ContinualEbbinghausResult13()
    t0 = time.time()
    rc = lib.ift13_run_continual_ebbinghaus_m96(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, uni, N,
        ctypes.c_uint64(seed), NUM_THREADS, None,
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
    assert rc == 0, f"continual failed rc={rc} for {tag} N={N}"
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
        "dna": DNA_MAP[tag], "unified_v41": uni, "u_dim": ud, "N_total": N,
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
    lib = compile_ift13_lib()
    prose = load_clean_prose()

    gate0_path = RES_DIR / "gate0_ift13.json"
    gate0_data = json.loads(gate0_path.read_text()) if gate0_path.exists() else None

    out_path = RES_DIR / "summary_ift13_flight_test.json"
    summary = {
        "meta": {
            "experiment": "Starship IFT-13: Unified-Current Living-Brain (v41/v42, 2,520 B, 0 argmax, 0 speak_th) & 10B-20B Synapse RAM Scaling",
            "num_threads": NUM_THREADS,
            "m_ports": 96,
            "chance_1hop": round(1.0 / 96.0, 6),
            "dna_map": DNA_MAP,
        },
        "gate0": gate0_data,
        "stage_13a_long_65kB": {},
        "stage_13a_ultrascale_25kB": {},
        "stage_13b_4char": {},
        "stage_13b_late_multihop": {},
        "stage_13b_firstshot_swap": {},
        "stage_13b_comp2fac": {},
        "stage_13b_closed_loop": {},
        "saved_demo_brain": None,
        "cold_reload_demo": None,
    }

    def save_now():
        summary["meta"]["elapsed_sec"] = round(time.time() - t_all, 2)
        out_path.write_text(json.dumps(summary, indent=2) + "\n")

    # =========================================================================
    # STAGE IFT-13B: Single-Brain M=96 Cognitive & Multi-Character Suite (4k -> 16k -> 65k)
    # =========================================================================
    print("\n================ [STAGE IFT-13B] Single-Brain M=96 Cognitive Suite (4k -> 16k -> 65k) ================", flush=True)
    cog_rungs = [4096, 16384, 65536]
    cog_tags  = ["v41_s0", "v41_s5", "v42_s0", "v23_s3", "v16_s3"]

    # 13B-1: L=1, 2, 3, 4 Printable ASCII Word Vocalization (0 argmax, 0 speak_th!)
    print("\n--- [13B-1] M=96 L=1..4 Printable ASCII Word Vocalization ---", flush=True)
    st_4c = build_4char_ascii96_stream(prose, T=56000, seed=20261011)
    u8, demo, wid, wtgt, wlen, wcat, wc = st_4c
    demo_brain_path = BRAIN_DIR / "adult_ift13_v41_ascii96_N16384.brain"
    for tag in cog_tags:
        summary["stage_13b_4char"][tag] = {}
        arr, h, ud, uni = load_dna_spec(DNA_DIR / DNA_MAP[tag])
        for N in cog_rungs:
            m = Ascii4CharMetrics13()
            ckpt = str(demo_brain_path).encode("utf-8") if (tag == "v41_s0" and N == 16384) else None
            rc = lib.ift13_run_4char_ascii96(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, uni, N,
                ctypes.c_uint64(660101), NUM_THREADS, len(u8),
                u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wc, ckpt, ctypes.byref(m),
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
            summary["stage_13b_4char"][tag][f"N{N}"] = rec
            print(
                f"  [13B-1 {tag:6s} N={N:5d}] L1={100*rec['acc_l1']:5.1f}% (dom={100*rec['acc_l1_dom']:5.1f}%, ch={100*rec['chord_dom_l1']:5.1f}%) "
                f"L2={100*rec['acc_l2']:5.1f}% L3={100*rec['acc_l3']:5.2f}% L4={100*rec['acc_l4']:5.2f}% "
                f"| unkSil={100*rec['unknown_silence']:5.1f}% prSil={100*rec['prose_silence']:5.1f}% "
                f"| actH={rec['mean_active_hid']:4.1f} n_ep={rec['mean_n_elig_post']:6.1f} g={rec['g_inh_final']:.2f}",
                flush=True,
            )
            if ckpt and demo_brain_path.exists():
                summary["saved_demo_brain"] = {
                    "filename": demo_brain_path.name, "dna": DNA_MAP[tag], "N_total": N,
                    "size_mb": round(demo_brain_path.stat().st_size / (1024.0 * 1024.0), 2),
                }
        save_now()

    # Cold disk reload test via talk_to_brain_v13.py --demo
    if demo_brain_path.exists():
        print("\n--- [13B-Demo] Cold Disk Reload via talk_to_brain_v13.py --demo ---", flush=True)
        subprocess.run(
            [sys.executable, str(IFT13_DIR / "talk_to_brain_v13.py"), "--demo",
             "--brain", str(demo_brain_path), "--threads", str(NUM_THREADS)],
            check=True,
        )
        tr_path = RES_DIR / "ift13_demo_transcript.json"
        if tr_path.exists():
            summary["cold_reload_demo"] = json.loads(tr_path.read_text())
        save_now()

    # 13B-2a: Sealed Post-Mutation Reverse-Order Multi-Hop (pm-2hL)
    print("\n--- [13B-2a] Sealed Post-Mutation Reverse-Order Multi-Hop (pm-2hL) ---", flush=True)
    st_late = build_late_grounded_ascii96_stream(prose, T=48000, seed=20261001)
    u8, demo, wid, wtgt, wlen, wcat, wpm, wc = st_late
    for tag in cog_tags:
        summary["stage_13b_late_multihop"][tag] = {}
        arr, h, ud, uni = load_dna_spec(DNA_DIR / DNA_MAP[tag])
        for N in cog_rungs:
            m = LateAsciiMetrics13()
            rc = lib.ift13_run_late_ascii96(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, uni, N,
                ctypes.c_uint64(770101), NUM_THREADS, len(u8),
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
            summary["stage_13b_late_multihop"][tag][f"N{N}"] = rec
            print(
                f"  [13B-2a {tag:6s} N={N:5d}] 1H={100*rec['acc_1hop']:5.1f}% (dom={100*rec['acc_1hop_dom']:5.1f}%) "
                f"2hL={100*rec['acc_2hop_late']:5.1f}% pm2hL={100*rec['postmut_2hl']:5.1f}% "
                f"| actH={rec['mean_active_hid']:4.1f} g={rec['g_inh_final']:.2f}",
                flush=True,
            )
        save_now()

    # 13B-2b: Strict 1st-Shot (blood_dE == 0) Critical-Edge Swap
    print("\n--- [13B-2b] Strict 1st-Shot (blood_dE == 0) Critical-Edge Swap ---", flush=True)
    swap_tags = ["v41_s0", "v41_s5", "v42_s0", "v23_s3", "v16_s3"]
    for mi, mode in enumerate(["2hF", "2hL"]):
        summary["stage_13b_firstshot_swap"][mode] = {}
        b = build_counterfactual_bundle(prose, 96, mode, seed=20261100 + 96 * 10 + mi)
        u8_b, dm_b, wi_b, wt_b, nw_b = b["st_base"]
        u8_A, dm_A, wi_A, wt_A, nw_A = b["st_A"]
        u8_B, dm_B, wi_B, wt_B, nw_B = b["st_B"]
        u8_M, dm_M, wi_M, wt_M, nw_M = b["st_M"]
        for tag in swap_tags:
            summary["stage_13b_firstshot_swap"][mode][tag] = {}
            arr, h, ud, uni = load_dna_spec(DNA_DIR / DNA_MAP[tag])
            for N in cog_rungs:
                m = FirstShotSwapMetrics13()
                rc = lib.ift13_run_firstshot_edgeswap(
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, uni, N,
                    ctypes.c_uint64(110101), NUM_THREADS,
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
                summary["stage_13b_firstshot_swap"][mode][tag][f"N{N}"] = rec
                print(
                    f"  [13B-2b {mode} {tag:6s} N={N:5d}] base={100*rec['base_1hop_acc']:5.1f}% "
                    f"| 1st={100*rec['acc_1st_pooled']:5.1f}% mask={100*rec['acc_mask']:5.1f}% "
                    f"| dSwap={100*rec['delta_swap']:+5.1f}pp (ch={100*rec['chord_delta_swap']:+5.1f}pp) D_jnt={100*rec['d_joint']:4.1f}% "
                    f"| RL4={100*rec['rl4_q1_acc']:4.1f}%->{100*rec['rl4_q4_acc']:4.1f}%",
                    flush=True,
                )
            save_now()

    # 13B-3a: 6-Tick Compositional 2-Factor (? Noun Verb -> c1 c2)
    print("\n--- [13B-3a] 6-Tick Compositional 2-Factor Working Memory (hc1, hc2, held_exact) ---", flush=True)
    st_comp = build_comp_2fac_ascii96_stream(prose, T=50000, seed=20261003)
    u8, demo, wid, wtgt, wlen, wcat, wheld, wc = st_comp
    for tag in cog_tags:
        summary["stage_13b_comp2fac"][tag] = {}
        arr, h, ud, uni = load_dna_spec(DNA_DIR / DNA_MAP[tag])
        for N in cog_rungs:
            m = Comp2FacMetrics13()
            rc = lib.ift13_run_comp2fac_ascii96(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, uni, N,
                ctypes.c_uint64(990101), NUM_THREADS, len(u8),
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
            summary["stage_13b_comp2fac"][tag][f"N{N}"] = rec
            print(
                f"  [13B-3a {tag:6s} N={N:5d}] trEx={100*rec['train_exact']:5.1f}% "
                f"| hc1={100*rec['held_c1']:5.1f}% hc2={100*rec['held_c2']:5.1f}% hex={100*rec['held_exact']:5.2f}% ({rec['held_exact_x_chance']:6.1f}x)",
                flush=True,
            )
        save_now()

    # 13B-3b: Closed-Loop Grounded Tool (R_step1 = 0 vs Open-Loop Yoked)
    print("\n--- [13B-3b] Closed-Loop Grounded Tool (R_step1 = 0) vs Open-Loop Yoked ---", flush=True)
    b11c = build_11c_bundle(prose, 96, "grounded_tool", n_episodes=160, seed=20261200 + 96 * 10)
    u8_b, dm_b, wi_b, wt_b, nw_b = b11c["st_base"]
    for tag in cog_tags:
        summary["stage_13b_closed_loop"][tag] = {}
        arr, h, ud, uni = load_dna_spec(DNA_DIR / DNA_MAP[tag])
        for N in cog_rungs:
            m = ClosedLoopMetrics13()
            rc = lib.ift13_run_closed_loop_inquiry(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, uni, N,
                ctypes.c_uint64(310101), NUM_THREADS,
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
            summary["stage_13b_closed_loop"][tag][f"N{N}"] = rec
            print(
                f"  [13B-3b {tag:6s} N={N:5d}] insp={100*rec['closed_inspect_rate']:5.1f}% "
                f"both={100*rec['closed_inspect_and_harvest']:5.1f}% (h|i={100*rec['closed_harvest_given_inspect']:4.1f}%) "
                f"| yk={100*rec['yoked_harvest']:5.1f}% | lift={100*rec['agency_lift']:+5.1f}pp",
                flush=True,
            )
        save_now()

    # =========================================================================
    # STAGE IFT-13A-1: Long 65,000 B (5 x 13,000 B, K: 16 -> 80) Continual + Ebbinghaus (4k -> 1.05M)
    # =========================================================================
    print("\n================ [STAGE IFT-13A-1] 65kB (K:16->80) M=96 Continual + Ebbinghaus (4k -> 1.05M) ================", flush=True)
    b_long = build_continual_k16_to_80_chapters(prose, num_ch=5, ch_len=13000, seed=20261301)
    long_specs = [
        ("v41_s0", [4096, 16384, 65536, 262144, 1048576]),
        ("v41_s5", [4096, 16384, 65536, 262144]),
        ("v42_s0", [4096, 16384, 65536, 262144]),
        ("v23_s3", [4096, 16384, 65536, 262144, 1048576]),
        ("v16_s3", [4096, 16384, 65536, 262144, 1048576]),
    ]
    for tag, rungs in long_specs:
        summary["stage_13a_long_65kB"][tag] = {}
        for N in rungs:
            rec = run_one_continual(lib, tag, N, b_long, prose, seed=130101)
            summary["stage_13a_long_65kB"][tag][f"N{N}"] = rec
            eb = rec["ebbinghaus"]
            print(
                f"  [13A-65k {tag:6s} N={N:7d}] chDom={100*rec['mean_chord_dom']:5.1f}% domAcc={100*rec['mean_acc_1hop_dom']:5.1f}% "
                f"(Ch5={100*rec['ch_last_acc_1hop_dom']:5.1f}%) prSil={100*rec['mean_prose_silence']:5.1f}% "
                f"| Eb(0->1->3)={100*eb['shot0_acc']:4.1f}->{100*eb['shot1_acc']:4.1f}->{100*eb['shot3_acc']:4.1f}% ({eb['sav_3vs0_acc_pp']:+5.1f}pp) "
                f"| actH={rec['actH_ch1']:4.1f}->{rec['actH_ch_last']:4.1f} ({rec['actH_ratio']:.2f}x) "
                f"| n_ep={rec['mean_n_elig_post']:7.1f} edg={rec['mean_edges_eval']:8.1f} g={rec['g_inh_end']:.2f} "
                f"| RSS={rec['rss_gib']:5.2f}G {rec['mean_bytes_per_sec']:6.1f} B/s ({rec['wall_sec']:.1f}s)",
                flush=True,
            )
            save_now()

    # =========================================================================
    # STAGE IFT-13A-2: Matched 25,000 B (5 x 5,000 B, K: 16 -> 80) Ultra-Scale (65k -> 4.19M [16 GiB] -> 8.39M [32 GiB])
    # =========================================================================
    print("\n================ [STAGE IFT-13A-2] 25kB Ultra-Scale Continual + Ebbinghaus (65k -> 4.19M -> 8.39M / 32 GiB) ================", flush=True)
    b_ultra = build_continual_k16_to_80_chapters(prose, num_ch=5, ch_len=5000, seed=20261302)
    ultra_plan = [
        ("v41_s0", [65536, 262144, 1048576, 4194304, 8388608]),
        ("v23_s3", [65536, 262144, 1048576, 4194304]),
        ("v16_s3", [65536, 262144, 1048576, 4194304]),
        ("v41_s5", [65536, 262144, 1048576]),
        ("v42_s0", [65536, 262144, 1048576]),
    ]
    for tag, rungs in ultra_plan:
        summary["stage_13a_ultrascale_25kB"][tag] = {}
        for N in rungs:
            rec = run_one_continual(lib, tag, N, b_ultra, prose, seed=130201)
            summary["stage_13a_ultrascale_25kB"][tag][f"N{N}"] = rec
            eb = rec["ebbinghaus"]
            print(
                f"  [13A-25k {tag:6s} N={N:7d}] chDom={100*rec['mean_chord_dom']:5.1f}% domAcc={100*rec['mean_acc_1hop_dom']:5.1f}% "
                f"(Ch5={100*rec['ch_last_acc_1hop_dom']:5.1f}%) prSil={100*rec['mean_prose_silence']:5.1f}% "
                f"| Eb(0->1->3)={100*eb['shot0_acc']:4.1f}->{100*eb['shot1_acc']:4.1f}->{100*eb['shot3_acc']:4.1f}% ({eb['sav_3vs0_acc_pp']:+5.1f}pp) "
                f"| actH={rec['actH_ch1']:4.1f}->{rec['actH_ch_last']:4.1f} ({rec['actH_ratio']:.2f}x) "
                f"| n_ep={rec['mean_n_elig_post']:7.1f} edg={rec['mean_edges_eval']:9.1f} g={rec['g_inh_end']:.2f} cc={rec['cc_hit_pct']:.2f}% "
                f"| RSS={rec['rss_gib']:5.2f}G (swp={rec['swap_gib']:.2f}) {rec['mean_bytes_per_sec']:6.1f} B/s ({rec['wall_sec']:.1f}s)",
                flush=True,
            )
            save_now()

    # Time-guarded bonus: if total wall time < 20 min, also run v23_s3 & v16_s3 at N=8,388,608 (32 GiB, 20.24B syn)!
    for bonus_tag in ("v16_s3", "v23_s3"):
        elapsed_min = (time.time() - t_all) / 60.0
        if elapsed_min < 20.0:
            print(f"\n--- [13A-2 Bonus @ N=8,388,608 (32 GiB)] {bonus_tag} (elapsed={elapsed_min:.1f}m < 20m) ---", flush=True)
            rec = run_one_continual(lib, bonus_tag, 8388608, b_ultra, prose, seed=130201)
            summary["stage_13a_ultrascale_25kB"][bonus_tag]["N8388608"] = rec
            eb = rec["ebbinghaus"]
            print(
                f"  [13A-25k {bonus_tag:6s} N=8388608] chDom={100*rec['mean_chord_dom']:5.1f}% domAcc={100*rec['mean_acc_1hop_dom']:5.1f}% "
                f"(Ch5={100*rec['ch_last_acc_1hop_dom']:5.1f}%) | Eb={100*eb['shot0_acc']:4.1f}->{100*eb['shot3_acc']:4.1f}% "
                f"| n_ep={rec['mean_n_elig_post']:7.1f} g={rec['g_inh_end']:.2f} | RSS={rec['rss_gib']:5.2f}G {rec['mean_bytes_per_sec']:5.1f} B/s ({rec['wall_sec']:.1f}s)",
                flush=True,
            )
            save_now()

    summary["meta"]["total_wall_sec"] = round(time.time() - t_all, 2)
    save_now()
    print(f"\n=== [STARSHIP IFT-13 FLIGHT TEST COMPLETE] Saved {out_path} in {summary['meta']['total_wall_sec']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
