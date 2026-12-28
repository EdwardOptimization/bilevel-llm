#!/usr/bin/env python3
"""
Starship IFT-12B — Unfiltered 3-Seed 3-Way Head-to-Head (v16 vs v22 vs v23) on M=96 Printable ASCII
across N = 4,096 -> 16,384 -> 65,536 using exact matched IFT-10 & IFT-11 protocols:
  - 12B-1a: Sealed post-mutation reverse-order 1-Hop & pm-2hL (IFT-10A-1 exact stream, s3)
  - 12B-1b: Strict 1st-shot blood_dE=0 critical-edge swap Delta_swap (IFT-11A M=96 disjoint keys, s3)
  - 12B-2a: M=96 L=1..3 & unseen L=4 (1/84.9M ch.) ASCII words (IFT-10B-1 exact stream, s1 & s3)
            Saves compact N=16,384 v23 adult checkpoint to persistent_brains/ (outside git).
  - 12B-2b: 6-tick `? Noun Verb -> c(Noun) c(Verb)` (1/9,216 ch., IFT-10A-3 exact stream, s1 & s3)
  - 12B-3:  Closed-Loop 2-Step Active Inquiry (`grounded_tool`, R_step1=0) vs Open-Loop Yoked (IFT-11C M=96, s3)
"""
import ctypes
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "8")

IFT12_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = IFT12_DIR.parent
RES_DIR   = IFT12_DIR / "results"
DNA_DIR   = IFT12_DIR / "frozen_dna"
BRAIN_DIR = Path(os.environ.get("IFT12_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
RES_DIR.mkdir(parents=True, exist_ok=True)
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

for p in (
    str(REPO_ROOT),
    str(IFT12_DIR / "tests"),
    str(IFT12_DIR / "experiments"),
    str(REPO_ROOT / "ift10_living_brain" / "experiments"),
    str(REPO_ROOT / "ift11_living_brain" / "experiments"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_gate0_ift12 import (
    Ascii4CharMetrics12, ClosedLoopMetrics12, Comp2FacMetrics12,
    FirstShotSwapMetrics12, LateAsciiMetrics12, compile_ift12_lib, load_dna_info,
)
from run_ift12a_nvme_scaling import load_clean_prose, stats_mean_se
from run_ift10a_vecsoma_wm import build_comp_2fac_ascii96_stream, build_late_grounded_ascii96_stream
from run_ift10b_4char_nvme262k import build_4char_ascii96_stream
from run_ift11a_firstshot_edgeswap import build_counterfactual_bundle
from run_ift11c_closed_loop_inquiry import build_11c_bundle

NUM_THREADS = int(os.environ.get("OMP_NUM_THREADS", "8"))
SEEDS   = [101, 202, 303]
N_RUNGS = [4096, 16384, 65536]


def run_ift12b():
    t_all = time.time()
    lib = compile_ift12_lib()
    prose = load_clean_prose()

    # Load verified v16/v22 CRN reference results from IFT-10 & IFT-11 AND run fresh v23 + 100% parity sanity check!
    ref10a = json.loads((REPO_ROOT / "ift10_living_brain" / "results" / "ift10a_vecsoma_wm.json").read_text())
    ref10b = json.loads((REPO_ROOT / "ift10_living_brain" / "results" / "ift10b_4char_nvme262k.json").read_text())
    ref11a = json.loads((REPO_ROOT / "ift11_living_brain" / "results" / "ift11a_firstshot_edgeswap.json").read_text())
    ref11c = json.loads((REPO_ROOT / "ift11_living_brain" / "results" / "ift11c_closed_loop_inquiry.json").read_text())

    out_path = RES_DIR / "ift12b_m96_cognitive.json"
    results = {
        "meta": {
            "seeds": SEEDS, "n_rungs": N_RUNGS, "m_ports": 96, "num_threads": NUM_THREADS,
            "protocol": "Exact matched IFT-10 & IFT-11 CRN streams comparing v23 head-to-head against v22 and v16 across 4k->16k->65k",
        },
        "crn_repro_check": {},
        "b1a_late_multihop_s3": {"per_seed": {}, "summary": {}},
        "b1b_firstshot_edgeswap_m96_s3": {"per_seed": {}, "summary": {}},
        "b2a_4char_s1": {"per_seed": {}, "summary": {}},
        "b2a_4char_s3": {"per_seed": {}, "summary": {}},
        "b2b_comp2fac_s1": {"per_seed": {}, "summary": {}},
        "b2b_comp2fac_s3": {"per_seed": {}, "summary": {}},
        "b3_closed_loop_grounded_m96_s3": {"per_seed": {}, "summary": {}},
        "saved_demo_brain": None,
    }

    def save_now():
        out_path.write_text(json.dumps(results, indent=2) + "\n")

    # ------------------------------------------------------------------
    # 12B-1a: Sealed Post-Mutation Reverse-Order Multi-Hop (IFT-10A-1 exact stream)
    # ------------------------------------------------------------------
    print("\n=== [IFT-12B-1a] Sealed Post-Mutation Reverse-Order Multi-Hop (M=96, s3, v23 vs v22 vs v16) ===", flush=True)
    st_late = build_late_grounded_ascii96_stream(prose, T=48000, seed=20261001)
    u8, demo, wid, wtgt, wlen, wcat, wpm, wc = st_late

    # Sanity-check exact CRN match on v22 s3 seed 101 @ N=4096 against IFT-10A!
    arr_chk, h_chk, ud_chk = load_dna_info(DNA_DIR / "v22_dend_armC_s3_seed101_H16.bin")
    m_chk = LateAsciiMetrics12()
    assert lib.ift12_run_late_ascii96(
        arr_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h_chk, h_chk, ud_chk, 4096,
        ctypes.c_uint64(770101), NUM_THREADS, len(u8),
        u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wpm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), wc, ctypes.byref(m_chk),
    ) == 0
    ref_v22_1h = ref10a["part1_late_multihop_s3"]["per_seed"]["v22"]["N4096"]["101"]["acc_1hop"]
    diff_chk = abs(float(m_chk.acc_1hop) - float(ref_v22_1h))
    results["crn_repro_check"]["late_v22_s101_4k_abs_diff"] = round(diff_chk, 8)
    assert diff_chk < 1e-6, f"CRN drift vs IFT-10A: {diff_chk}"
    print(f"  [CRN Exact Match Check] v22 s101 @ 4k diff vs IFT-10A = {diff_chk:.2e} (EXACT!)", flush=True)

    for fam in ("v16", "v22"):
        results["b1a_late_multihop_s3"]["per_seed"][fam] = ref10a["part1_late_multihop_s3"]["per_seed"][fam]
        results["b1a_late_multihop_s3"]["summary"][fam]  = ref10a["part1_late_multihop_s3"]["summary"][fam]

    results["b1a_late_multihop_s3"]["per_seed"]["v23"] = {}
    results["b1a_late_multihop_s3"]["summary"]["v23"]  = {}
    for N in N_RUNGS:
        nk = f"N{N}"
        results["b1a_late_multihop_s3"]["per_seed"]["v23"][nk] = {}
        rows = []
        for sd in SEEDS:
            arr, h, ud = load_dna_info(DNA_DIR / f"v23_dend_armC_s3_seed{sd}_H16.bin")
            m = LateAsciiMetrics12()
            assert lib.ift12_run_late_ascii96(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, N,
                ctypes.c_uint64(770000 + sd), NUM_THREADS, len(u8),
                u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wpm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), wc, ctypes.byref(m),
            ) == 0
            rec = {
                "acc_1hop": round(float(m.acc_1hop), 6), "acc_2hop_late": round(float(m.acc_2hop_late), 6),
                "acc_3hop_late": round(float(m.acc_3hop_late), 6), "postmut_2hl": round(float(m.postmut_2hl), 6),
                "postmut_3hl": round(float(m.postmut_3hl), 6), "unknown_silence": round(float(m.unknown_silence), 6),
                "prose_silence": round(float(m.prose_silence), 6), "mean_active_hid": round(float(m.mean_active_hid), 3),
                "g_inh_final": round(float(m.g_inh_final), 4), "bytes_per_sec": round(float(m.bytes_per_sec), 1),
            }
            results["b1a_late_multihop_s3"]["per_seed"]["v23"][nk][str(sd)] = rec
            rows.append(rec)
            print(f"  [Late v23 N={N:5d} s={sd}] 1H={100*rec['acc_1hop']:5.1f}% 2hL={100*rec['acc_2hop_late']:5.1f}% pm2hL={100*rec['postmut_2hl']:5.1f}% | g={rec['g_inh_final']:.2f} actH={rec['mean_active_hid']:5.1f}", flush=True)
        results["b1a_late_multihop_s3"]["summary"]["v23"][nk] = {
            k: stats_mean_se([r[k] for r in rows])
            for k in ("acc_1hop", "acc_2hop_late", "acc_3hop_late", "postmut_2hl", "postmut_3hl", "unknown_silence", "prose_silence", "mean_active_hid", "g_inh_final")
        }
        save_now()

    # ------------------------------------------------------------------
    # 12B-1b: Strict 1st-Shot blood_dE=0 Critical-Edge Swap (IFT-11A M=96 disjoint keys)
    # ------------------------------------------------------------------
    print("\n=== [IFT-12B-1b] Strict 1st-Shot Zero-Feedback Critical-Edge Swap (M=96, s3, v23 vs v22 vs v16) ===", flush=True)
    modes = ["2hF", "2hL", "3hF", "3hL"]
    for mi, mode in enumerate(modes):
        results["b1b_firstshot_edgeswap_m96_s3"]["per_seed"][mode] = {
            "v16": ref11a["per_seed"]["M96"][mode]["v16"],
            "v22": ref11a["per_seed"]["M96"][mode]["v22"],
            "v23": {},
        }
        results["b1b_firstshot_edgeswap_m96_s3"]["summary"][mode] = {
            "v16": ref11a["summary"]["M96"][mode]["v16"],
            "v22": ref11a["summary"]["M96"][mode]["v22"],
            "v23": {},
        }
        b = build_counterfactual_bundle(prose, 96, mode, seed=20261100 + 96 * 10 + mi)
        u8_b, dm_b, wi_b, wt_b, nw_b = b["st_base"]
        u8_A, dm_A, wi_A, wt_A, nw_A = b["st_A"]
        u8_B, dm_B, wi_B, wt_B, nw_B = b["st_B"]
        u8_M, dm_M, wi_M, wt_M, nw_M = b["st_M"]
        for N in N_RUNGS:
            nk = f"N{N}"
            results["b1b_firstshot_edgeswap_m96_s3"]["per_seed"][mode]["v23"][nk] = {}
            rows = []
            for sd in SEEDS:
                arr, h, ud = load_dna_info(DNA_DIR / f"v23_dend_armC_s3_seed{sd}_H16.bin")
                m = FirstShotSwapMetrics12()
                assert lib.ift12_run_firstshot_edgeswap(
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, N,
                    ctypes.c_uint64(110000 + sd), NUM_THREADS,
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
                ) == 0
                assert m.exam_max_abs_blood_dE == 0.0 and m.exam_max_queries_per_entity == 1
                rec = {
                    "base_1hop_acc": round(float(m.base_1hop_acc), 6), "acc_1st_pooled": round(float(m.acc_1st_pooled), 6),
                    "acc_mask": round(float(m.acc_mask), 6), "delta_swap": round(float(m.delta_swap), 6),
                    "d_joint": round(float(m.d_joint), 6), "rl4_q1_acc": round(float(m.rl4_q1_acc), 6),
                    "rl4_q4_acc": round(float(m.rl4_q4_acc), 6), "mean_active_hid": round(float(m.mean_active_hid), 3),
                }
                results["b1b_firstshot_edgeswap_m96_s3"]["per_seed"][mode]["v23"][nk][str(sd)] = rec
                rows.append(rec)
            sm = {k: stats_mean_se([r[k] for r in rows]) for k in ("base_1hop_acc", "acc_1st_pooled", "acc_mask", "delta_swap", "d_joint", "rl4_q1_acc", "rl4_q4_acc")}
            results["b1b_firstshot_edgeswap_m96_s3"]["summary"][mode]["v23"][nk] = sm
            print(f"  [1stSwap {mode} v23 N={N:5d}] 1st={100*sm['acc_1st_pooled']['mean']:5.1f}% mask={100*sm['acc_mask']['mean']:5.1f}% | dSwap={100*sm['delta_swap']['mean']:+5.1f}±{100*sm['delta_swap']['se']:4.1f}pp D_jnt={100*sm['d_joint']['mean']:4.1f}%", flush=True)
            save_now()

    # ------------------------------------------------------------------
    # 12B-2a: M=96 L=1..4 ASCII Words (IFT-10B-1 exact stream, s1 & s3)
    # ------------------------------------------------------------------
    st_4c = build_4char_ascii96_stream(prose, T=56000, seed=20261011)
    u8, demo, wid, wtgt, wlen, wcat, wc = st_4c
    best_v23_16k = {"score": -1.0, "stage": "s3", "seed": 101}
    for stg, bkey, ref_k in (("s1", "b2a_4char_s1", "part1_4char_s1"), ("s3", "b2a_4char_s3", "part1_4char_s3")):
        print(f"\n=== [IFT-12B-2a ({stg})] M=96 L=1..4 ASCII Words (v23 vs v22 vs v16, 3 seeds) ===", flush=True)
        for fam in ("v16", "v22"):
            results[bkey]["per_seed"][fam] = ref10b[ref_k]["per_seed"][fam]
            results[bkey]["summary"][fam]  = ref10b[ref_k]["summary"][fam]
        results[bkey]["per_seed"]["v23"] = {}
        results[bkey]["summary"]["v23"]  = {}
        for N in N_RUNGS:
            nk = f"N{N}"
            results[bkey]["per_seed"]["v23"][nk] = {}
            rows = []
            for sd in SEEDS:
                arr, h, ud = load_dna_info(DNA_DIR / f"v23_dend_armC_{stg}_seed{sd}_H16.bin")
                m = Ascii4CharMetrics12()
                assert lib.ift12_run_4char_ascii96(
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, N,
                    ctypes.c_uint64(660000 + sd), NUM_THREADS, len(u8),
                    u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    wc, None, ctypes.byref(m),
                ) == 0
                rec = {
                    "acc_l1": round(float(m.acc_l1), 6), "acc_l2": round(float(m.acc_l2), 6),
                    "acc_l3": round(float(m.acc_l3), 6), "acc_l4": round(float(m.acc_l4), 6),
                    "late_acc_l3": round(float(m.late_acc_l3), 6), "late_acc_l4": round(float(m.late_acc_l4), 6),
                    "acc_l4_p2": round(float(m.acc_l4_p2), 6), "acc_l4_p3": round(float(m.acc_l4_p3), 6),
                    "l3_x_chance": round(float(m.acc_l3)*(96.0**3), 2), "l4_x_chance": round(float(m.acc_l4)*(96.0**4), 2),
                    "late_l4_x_chance": round(float(m.late_acc_l4)*(96.0**4), 2),
                    "unknown_silence": round(float(m.unknown_silence), 6), "prose_silence": round(float(m.prose_silence), 6),
                    "mean_active_hid": round(float(m.mean_active_hid), 3), "g_inh_final": round(float(m.g_inh_final), 4),
                    "w_sat_127_pct": round(float(m.w_sat_127_pct), 4), "repro_total": int(m.repro_total),
                }
                results[bkey]["per_seed"]["v23"][nk][str(sd)] = rec
                rows.append(rec)
                if N == 16384:
                    sc = rec["acc_l4"]*10.0 + rec["acc_l3"]*3.0 + rec["acc_l2"] + rec["acc_l1"]*0.5
                    if sc > best_v23_16k["score"]:
                        best_v23_16k = {"score": sc, "stage": stg, "seed": sd}
                print(f"  [4C-{stg} v23 N={N:5d} s={sd}] L1={100*rec['acc_l1']:5.1f}% L2={100*rec['acc_l2']:5.1f}% L3={100*rec['acc_l3']:5.1f}% L4={100*rec['acc_l4']:5.2f}% ({rec['l4_x_chance']:9.0f}x) | g={rec['g_inh_final']:.2f}", flush=True)
            results[bkey]["summary"]["v23"][nk] = {
                k: stats_mean_se([r[k] for r in rows])
                for k in ("acc_l1", "acc_l2", "acc_l3", "acc_l4", "late_acc_l3", "late_acc_l4", "l3_x_chance", "l4_x_chance", "late_l4_x_chance", "mean_active_hid", "g_inh_final", "repro_total")
            }
            save_now()

    # Save compact N=16,384 v23 adult checkpoint for talk_to_brain_v12.py (outside git!)
    demo_path = BRAIN_DIR / "adult_ift12_v23_ascii96_N16384.brain"
    arr_b, h_b, ud_b = load_dna_info(DNA_DIR / f"v23_dend_armC_{best_v23_16k['stage']}_seed{best_v23_16k['seed']}_H16.bin")
    m_b = Ascii4CharMetrics12()
    assert lib.ift12_run_4char_ascii96(
        arr_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h_b, h_b, ud_b, 16384,
        ctypes.c_uint64(660000 + best_v23_16k["seed"]), NUM_THREADS, len(u8),
        u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wc, str(demo_path).encode("utf-8"), ctypes.byref(m_b),
    ) == 0 and demo_path.exists()
    results["saved_demo_brain"] = {
        "filename": demo_path.name,
        "dna": f"v23_dend_armC_{best_v23_16k['stage']}_seed{best_v23_16k['seed']}_H16.bin",
        "N_total": 16384, "U_dim": 4, "size_mb": round(demo_path.stat().st_size / (1024.0*1024.0), 2),
        "acc_l1": round(float(m_b.acc_l1), 6), "acc_l2": round(float(m_b.acc_l2), 6),
        "acc_l3": round(float(m_b.acc_l3), 6), "acc_l4": round(float(m_b.acc_l4), 6),
    }
    print(f"  [Saved Persistent v23 Demo Brain] {demo_path.name} ({results['saved_demo_brain']['size_mb']} MiB) DNA={results['saved_demo_brain']['dna']}", flush=True)
    save_now()

    # ------------------------------------------------------------------
    # 12B-2b: 6-Tick Compositional 2-Factor (IFT-10A-3 exact stream, s1 & s3)
    # ------------------------------------------------------------------
    st_comp = build_comp_2fac_ascii96_stream(prose, T=50000, seed=20261003)
    u8, demo, wid, wtgt, wlen, wcat, wheld, wc = st_comp
    for stg, bkey, ref_k in (("s1", "b2b_comp2fac_s1", "part3_comp2fac_s1"), ("s3", "b2b_comp2fac_s3", "part3_comp2fac_s3")):
        print(f"\n=== [IFT-12B-2b ({stg})] 6-Tick Compositional 2-Factor (M=96, 1/9,216 ch., v23 vs v22 vs v16) ===", flush=True)
        for fam in ("v16", "v22"):
            results[bkey]["per_seed"][fam] = ref10a[ref_k]["per_seed"][fam]
            results[bkey]["summary"][fam]  = ref10a[ref_k]["summary"][fam]
        results[bkey]["per_seed"]["v23"] = {}
        results[bkey]["summary"]["v23"]  = {}
        for N in N_RUNGS:
            nk = f"N{N}"
            results[bkey]["per_seed"]["v23"][nk] = {}
            rows = []
            for sd in SEEDS:
                arr, h, ud = load_dna_info(DNA_DIR / f"v23_dend_armC_{stg}_seed{sd}_H16.bin")
                m = Comp2FacMetrics12()
                assert lib.ift12_run_comp2fac_ascii96(
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, N,
                    ctypes.c_uint64(990000 + sd), NUM_THREADS, len(u8),
                    u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    wheld.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), wc, ctypes.byref(m),
                ) == 0
                rec = {
                    "train_exact": round(float(m.train_exact), 6), "train_c1": round(float(m.train_c1), 6),
                    "train_c2": round(float(m.train_c2), 6), "held_exact": round(float(m.held_exact), 6),
                    "held_c1": round(float(m.held_c1), 6), "held_c2": round(float(m.held_c2), 6),
                    "held_exact_x_chance": round(float(m.held_exact)*9216.0, 2),
                    "unknown_silence": round(float(m.unknown_silence), 6), "prose_silence": round(float(m.prose_silence), 6),
                    "mean_active_hid": round(float(m.mean_active_hid), 3),
                }
                results[bkey]["per_seed"]["v23"][nk][str(sd)] = rec
                rows.append(rec)
                print(f"  [Comp-{stg} v23 N={N:5d} s={sd}] trEx={100*rec['train_exact']:5.1f}% | hc1={100*rec['held_c1']:5.1f}% hc2={100*rec['held_c2']:5.1f}% hex={100*rec['held_exact']:5.2f}% ({rec['held_exact_x_chance']:6.1f}x)", flush=True)
            results[bkey]["summary"]["v23"][nk] = {
                k: stats_mean_se([r[k] for r in rows])
                for k in ("train_exact", "train_c1", "train_c2", "held_exact", "held_c1", "held_c2", "held_exact_x_chance")
            }
            save_now()

    # ------------------------------------------------------------------
    # 12B-3: Closed-Loop 2-Step Active Inquiry (grounded_tool, R_step1=0, M=96, IFT-11C exact)
    # ------------------------------------------------------------------
    print("\n=== [IFT-12B-3] Closed-Loop Active Inquiry grounded_tool (M=96, R_step1=0, v23 vs v22 vs v16) ===", flush=True)
    for fam in ("v16", "v22"):
        results["b3_closed_loop_grounded_m96_s3"]["per_seed"][fam] = ref11c["per_seed"]["M96"]["grounded_tool"][fam]
        results["b3_closed_loop_grounded_m96_s3"]["summary"][fam]  = ref11c["summary"]["M96"]["grounded_tool"][fam]
    results["b3_closed_loop_grounded_m96_s3"]["per_seed"]["v23"] = {}
    results["b3_closed_loop_grounded_m96_s3"]["summary"]["v23"]  = {}
    b11c = build_11c_bundle(prose, 96, "grounded_tool", n_episodes=160, seed=20261200 + 96 * 10 + 0)
    u8_b, dm_b, wi_b, wt_b, nw_b = b11c["st_base"]
    for N in N_RUNGS:
        nk = f"N{N}"
        results["b3_closed_loop_grounded_m96_s3"]["per_seed"]["v23"][nk] = {}
        rows = []
        for sd in SEEDS:
            arr, h, ud = load_dna_info(DNA_DIR / f"v23_dend_armC_s3_seed{sd}_H16.bin")
            m = ClosedLoopMetrics12()
            assert lib.ift12_run_closed_loop_inquiry(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, N,
                ctypes.c_uint64(310000 + sd), NUM_THREADS,
                len(u8_b), u8_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), dm_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wi_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wt_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), nw_b,
                4, b11c["bkeys"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), b11c["blens"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), b11c["kstride"],
                b11c["bacts"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                4, b11c["ckeys"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), b11c["clens"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                b11c["cacts"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                160, b11c["ep_box"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), b11c["ep_cue"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                prose.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(prose), ctypes.byref(m),
            ) == 0
            rec = {
                "base_cue_acc": round(float(m.base_cue_acc), 6),
                "closed_inspect_rate": round(float(m.closed_inspect_rate), 6),
                "closed_inspect_and_harvest": round(float(m.closed_inspect_and_harvest), 6),
                "closed_harvest_given_inspect": round(float(m.closed_harvest_given_inspect), 6),
                "closed_late_inspect_and_harvest": round(float(m.closed_late_inspect_and_harvest), 6),
                "yoked_inspect_rate": round(float(m.yoked_inspect_rate), 6),
                "yoked_harvest": round(float(m.yoked_harvest), 6),
                "yoked_late_harvest": round(float(m.yoked_late_harvest), 6),
                "agency_lift": round(float(m.agency_lift), 6),
                "late_agency_lift": round(float(m.late_agency_lift), 6),
                "g_inh_final": round(float(m.g_inh_final), 4),
            }
            results["b3_closed_loop_grounded_m96_s3"]["per_seed"]["v23"][nk][str(sd)] = rec
            rows.append(rec)
        sm = {
            k: stats_mean_se([r[k] for r in rows])
            for k in ("base_cue_acc", "closed_inspect_rate", "closed_inspect_and_harvest", "closed_harvest_given_inspect",
                      "closed_late_inspect_and_harvest", "yoked_harvest", "agency_lift", "late_agency_lift", "g_inh_final")
        }
        results["b3_closed_loop_grounded_m96_s3"]["summary"]["v23"][nk] = sm
        print(
            f"  [ClosedLoop M96 v23 N={N:5d}] insp={100*sm['closed_inspect_rate']['mean']:5.1f}% "
            f"both={100*sm['closed_inspect_and_harvest']['mean']:5.1f}±{100*sm['closed_inspect_and_harvest']['se']:4.1f}% "
            f"(h|i={100*sm['closed_harvest_given_inspect']['mean']:4.1f}%) | yk={100*sm['yoked_harvest']['mean']:5.1f}% "
            f"| lift={100*sm['agency_lift']['mean']:+5.1f}±{100*sm['agency_lift']['se']:4.1f}pp",
            flush=True,
        )
        save_now()

    results["meta"]["wall_sec"] = round(time.time() - t_all, 2)
    save_now()
    print(f"\n[IFT-12B COMPLETE] Saved {out_path} in {results['meta']['wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    run_ift12b()
