#!/usr/bin/env python3
"""
Starship IFT-11B — Single-Individual Pure-Cochlea (allow_listening_motor_clamp = 0)
+ Vocal Babbling Nursery (random motor permutation pi in S_M) + 1:1 Teacher-Learner Echo Schooling.

Arms across M=8 & M=96, N=4,096 -> 16,384 -> 65,536, unfiltered 3 seeds (101, 202, 303)
of v16 (s1, s4) and v22 (s1, s3):
  - Arm 0: Legacy Mirror Clamp (allow_clamp=1) + Channel-Conflict diagnostic (cochlea=c_A vs clamp=c_B)
  - Arm 1: Pure-Cochlea Passive Listening (allow_clamp=0, blood_dE=0, 0 learner echo)
  - Arm 2: Pure-Cochlea (allow_clamp=0) + Random Motor Permutation pi in S_M
           + Babbling / Single-Symbol Imitation Nursery
           + 1:1 Teacher-Learner Echo Fact Schooling ("Teacher-Says-One, Learner-Repeats-One")
           -> Blind Zero-Feedback Delayed Recall!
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

IFT11_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = IFT11_DIR.parent
RES_DIR   = IFT11_DIR / "results"
DNA_DIR   = IFT11_DIR / "frozen_dna"
BRAIN_DIR = Path(os.environ.get("IFT11_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
RES_DIR.mkdir(parents=True, exist_ok=True)
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(IFT11_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(IFT11_DIR / "tests"))
if str(IFT11_DIR / "experiments") not in sys.path:
    sys.path.insert(0, str(IFT11_DIR / "experiments"))

from test_gate0_ift11 import (
    Arm0ConflictMetrics11, Arm1PassiveMetrics11, Arm2EchoMetrics11,
    compile_ift11_lib, load_dna_info,
)
from run_ift11a_firstshot_edgeswap import (
    build_base_consolidation_stream, load_clean_prose, port_to_byte, stats_mean_se,
)

NUM_THREADS = int(os.environ.get("OMP_NUM_THREADS", "8"))
SEEDS   = [101, 202, 303]
N_RUNGS = [4096, 16384, 65536]
MODELS  = [
    ("v16_s1", "v16", "s1"),
    ("v16_s4", "v16", "s4"),
    ("v22_s1", "v22", "s1"),
    ("v22_s3", "v22", "s3"),
]


def make_11b_facts(m_ports: int):
    key_stride = 4
    if m_ports == 8:
        base_facts = [(bytes([160 + i]), i % 8) for i in range(8)]
        conf_facts = [(bytes([176 + i]), i % 8, (i + 3) % 8) for i in range(8)]
        nursery_syms = np.arange(8, dtype=np.int16)
    else:
        # 100% character-disjoint keys between base_facts (Ka..Kh) and conf_facts (C0..C7)
        tgt_c = "GICLZSNM"
        base_facts = [(f"K{chr(ord('a') + i)}".encode("ascii"), ord(tgt_c[i]) - 32) for i in range(8)]
        conf_c2 = "THKPRWVY"
        conf_facts = [(f"C{i}".encode("ascii"), ord(tgt_c[i]) - 32, ord(conf_c2[i]) - 32) for i in range(8)]
        nursery_syms = np.array([ord(c) - 32 for c in tgt_c], dtype=np.int16)

    def pack_keys(items):
        n = len(items)
        arr = np.zeros((n, key_stride), dtype=np.uint8)
        lens = np.zeros(n, dtype=np.int32)
        for idx, kb in enumerate(items):
            arr[idx, :len(kb)] = np.frombuffer(kb, dtype=np.uint8)
            lens[idx] = len(kb)
        return np.ascontiguousarray(arr), np.ascontiguousarray(lens)

    fkeys, flens = pack_keys([x[0] for x in base_facts])
    fsyms = np.ascontiguousarray(np.array([x[1] for x in base_facts], dtype=np.int16))
    ckeys, clens = pack_keys([x[0] for x in conf_facts])
    ccoch  = np.ascontiguousarray(np.array([x[1] for x in conf_facts], dtype=np.int16))
    cclamp = np.ascontiguousarray(np.array([x[2] for x in conf_facts], dtype=np.int16))
    return base_facts, fkeys, flens, fsyms, ckeys, clens, ccoch, cclamp, nursery_syms, key_stride


def make_random_perm(m_ports: int, seed: int) -> np.ndarray:
    """Deterministic non-identity derangement/permutation pi in S_M (no fixed points!)."""
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(m_ports).astype(np.int32)
        if not np.any(p == np.arange(m_ports)):
            return np.ascontiguousarray(p)


def run_ift11b():
    t_all = time.time()
    lib = compile_ift11_lib()
    prose_map = {8: load_clean_prose(8), 96: load_clean_prose(96)}

    out_path = RES_DIR / "ift11b_pure_cochlea_echo.json"
    results = {
        "meta": {
            "seeds": SEEDS, "n_rungs": N_RUNGS, "m_ports_list": [8, 96],
            "models": [m[0] for m in MODELS], "num_threads": NUM_THREADS,
            "nursery_trials_M8": 420, "nursery_trials_M96": 600, "echo_rounds": 6,
            "protocol": "Arm0 mirror+conflict vs Arm1 pure-cochlea passive vs Arm2 pure-cochlea babbling nursery (pi in S_M) + 1:1 echo schooling",
        },
        "per_seed": {},
        "summary": {},
        "invariants": {"max_abs_listen_motor_clamp": 0.0},
        "saved_demo_brain": None,
    }

    def save_now():
        out_path.write_text(json.dumps(results, indent=2) + "\n")

    best_demo = {"score": -1.0, "m_ports": 8, "model": "v22_s3", "fam": "v22", "stg": "s3", "seed": 202, "pi": None}

    for m_ports in (8, 96):
        mk = f"M{m_ports}"
        results["per_seed"][mk] = {}
        results["summary"][mk]  = {}
        prose = prose_map[m_ports]
        base_facts, fkeys, flens, fsyms, ckeys, clens, ccoch, cclamp, nsyms, kstride = make_11b_facts(m_ports)
        u8_b, dm_b, wi_b, wt_b, nw_b = build_base_consolidation_stream(prose, base_facts, m_ports, T=3200, seed=20261150 + m_ports)
        pi_perm = make_random_perm(m_ports, seed=20261199 + m_ports)
        n_nurs = 420 if m_ports == 8 else 600

        print(f"\n=== [IFT-11B {mk}] Pure-Cochlea (allow_clamp=0) vs Mirror-Clamp Conflict & 1:1 Echo Schooling ===", flush=True)
        for mtag, fam, stg in MODELS:
            results["per_seed"][mk][mtag] = {}
            results["summary"][mk][mtag]  = {}
            for N in N_RUNGS:
                nk = f"N{N}"
                results["per_seed"][mk][mtag][nk] = {}
                rows = []
                for sd in SEEDS:
                    arr, h, ud = load_dna_info(DNA_DIR / f"{fam}_dend_armC_{stg}_seed{sd}_H16.bin")

                    # Arm 0: Legacy Mirror Clamp + Channel-Conflict Diagnostic
                    m0 = Arm0ConflictMetrics11()
                    rc0 = lib.ift11_run_arm0_conflict(
                        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, m_ports, ud, N,
                        ctypes.c_uint64(210000 + sd), NUM_THREADS,
                        len(u8_b), u8_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), dm_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                        wi_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wt_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), nw_b,
                        8, ckeys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), clens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), kstride,
                        ccoch.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), cclamp.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                        prose.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(prose), ctypes.byref(m0),
                    )
                    assert rc0 == 0

                    # Arm 1: Pure-Cochlea Passive Listening (allow_clamp=0)
                    m1 = Arm1PassiveMetrics11()
                    rc1 = lib.ift11_run_arm1_passive_cochlea(
                        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, m_ports, ud, N,
                        ctypes.c_uint64(220000 + sd), NUM_THREADS,
                        8, fkeys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), flens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), kstride,
                        fsyms.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), 6,
                        prose.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(prose), ctypes.byref(m1),
                    )
                    assert rc1 == 0 and m1.max_abs_listen_motor_clamp == 0.0

                    # Arm 2: Pure-Cochlea Babbling Nursery (pi in S_M) + 1:1 Echo Schooling
                    m2 = Arm2EchoMetrics11()
                    rc2 = lib.ift11_run_arm2_babble_echo(
                        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, m_ports, ud, N,
                        ctypes.c_uint64(230000 + sd), NUM_THREADS,
                        pi_perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        len(nsyms), nsyms.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), n_nurs,
                        8, fkeys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), flens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), kstride,
                        fsyms.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), 6,
                        prose.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(prose),
                        None, ctypes.byref(m2),
                    )
                    assert rc2 == 0 and m2.max_abs_listen_motor_clamp == 0.0
                    results["invariants"]["max_abs_listen_motor_clamp"] = max(
                        results["invariants"]["max_abs_listen_motor_clamp"],
                        float(m1.max_abs_listen_motor_clamp), float(m2.max_abs_listen_motor_clamp),
                    )
                    rec = {
                        "arm0_base_acc": round(float(m0.base_1hop_acc), 6),
                        "arm0_follow_cochlea": round(float(m0.pct_follow_cochlea), 6),
                        "arm0_follow_motor_clamp": round(float(m0.pct_follow_motor_clamp), 6),
                        "arm0_other": round(float(m0.pct_other), 6),
                        "arm0_silent": round(float(m0.pct_silent), 6),
                        "arm1_passive_acc": round(float(m1.acc_passive), 6),
                        "arm1_speak_rate": round(float(m1.speak_rate), 6),
                        "arm2_nursery_early": round(float(m2.nursery_early_acc), 6),
                        "arm2_nursery_mid": round(float(m2.nursery_mid_acc), 6),
                        "arm2_nursery_late": round(float(m2.nursery_late_acc), 6),
                        "arm2_nursery_exam": round(float(m2.nursery_exam_acc), 6),
                        "arm2_nursery_babble": round(float(m2.nursery_babble_rate), 6),
                        "arm2_echo_early": round(float(m2.echo_early_acc), 6),
                        "arm2_echo_late": round(float(m2.echo_late_acc), 6),
                        "arm2_delayed_recall": round(float(m2.delayed_recall_acc), 6),
                        "arm2_delayed_speak": round(float(m2.delayed_speak_rate), 6),
                        "arm2_mean_active_hid": round(float(m2.mean_active_hid), 3),
                    }
                    results["per_seed"][mk][mtag][nk][str(sd)] = rec
                    rows.append(rec)
                    if m_ports == 8 and N == 16384 and fam == "v22":
                        sc = rec["arm2_delayed_recall"] * 2.0 + rec["arm2_echo_late"] + rec["arm2_nursery_late"]
                        if sc > best_demo["score"]:
                            best_demo = {"score": sc, "m_ports": 8, "model": mtag, "fam": fam, "stg": stg, "seed": sd, "pi": pi_perm.tolist()}

                sm = {
                    k: stats_mean_se([r[k] for r in rows])
                    for k in ("arm0_base_acc", "arm0_follow_cochlea", "arm0_follow_motor_clamp", "arm0_silent",
                              "arm1_passive_acc", "arm1_speak_rate",
                              "arm2_nursery_early", "arm2_nursery_mid", "arm2_nursery_late", "arm2_nursery_exam",
                              "arm2_nursery_babble", "arm2_echo_early", "arm2_echo_late", "arm2_delayed_recall")
                }
                results["summary"][mk][mtag][nk] = sm
                print(
                    f"  [{mk} {mtag:6s} N={N:5d}] Arm0(coch={100*sm['arm0_follow_cochlea']['mean']:4.1f}% clamp={100*sm['arm0_follow_motor_clamp']['mean']:4.1f}%) "
                    f"| Arm1(pass={100*sm['arm1_passive_acc']['mean']:4.1f}%) "
                    f"| Arm2(nurs={100*sm['arm2_nursery_early']['mean']:4.1f}->{100*sm['arm2_nursery_late']['mean']:4.1f}% bab={100*sm['arm2_nursery_babble']['mean']:4.1f}% "
                    f"echoL={100*sm['arm2_echo_late']['mean']:4.1f}% del={100*sm['arm2_delayed_recall']['mean']:4.1f}%)",
                    flush=True,
                )
                save_now()

    # Save compact N=16,384 pure-cochlea adult demo brain (outside git!)
    m_p = best_demo["m_ports"]
    prose = prose_map[m_p]
    base_facts, fkeys, flens, fsyms, _, _, _, _, nsyms, kstride = make_11b_facts(m_p)
    pi_demo = make_random_perm(m_p, seed=20261199 + m_p)
    demo_path = BRAIN_DIR / "adult_ift11_pure_cochlea_M8_N16384.brain"
    arr_d, h_d, ud_d = load_dna_info(DNA_DIR / f"{best_demo['fam']}_dend_armC_{best_demo['stg']}_seed{best_demo['seed']}_H16.bin")
    m2d = Arm2EchoMetrics11()
    rc_d = lib.ift11_run_arm2_babble_echo(
        arr_d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h_d, h_d, m_p, ud_d, 16384,
        ctypes.c_uint64(230000 + best_demo["seed"]), NUM_THREADS,
        pi_demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        len(nsyms), nsyms.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), 420,
        8, fkeys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), flens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), kstride,
        fsyms.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), 6,
        prose.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(prose),
        str(demo_path).encode("utf-8"), ctypes.byref(m2d),
    )
    assert rc_d == 0 and demo_path.exists()
    results["saved_demo_brain"] = {
        "filename": demo_path.name,
        "dna": f"{best_demo['fam']}_dend_armC_{best_demo['stg']}_seed{best_demo['seed']}_H16.bin",
        "N_total": 16384, "M_ports": m_p, "U_dim": ud_d,
        "pi_motor_to_sym": pi_demo.tolist(),
        "size_mb": round(demo_path.stat().st_size / (1024.0 * 1024.0), 2),
        "nursery_late": round(float(m2d.nursery_late_acc), 6),
        "echo_late": round(float(m2d.echo_late_acc), 6),
        "delayed_recall": round(float(m2d.delayed_recall_acc), 6),
    }
    results["meta"]["wall_sec"] = round(time.time() - t_all, 2)
    save_now()
    print(f"\n[IFT-11B COMPLETE] Saved {out_path} in {results['meta']['wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    run_ift11b()
