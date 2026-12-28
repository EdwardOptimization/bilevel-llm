#!/usr/bin/env python3
"""
Starship IFT-11C — Single-Individual Closed-Loop Active Inquiry (a_t -> o_{t+1}) vs Open-Loop Yoked Replay
across M=8 & M=96, N=4,096 -> 16,384 -> 65,536, unfiltered 3 seeds (101, 202, 303) of v16_s3 vs v22_s3.

Each episode presents a locked container `Box_k` whose hidden contents `Cue_j -> a*(Cue_j)` change
uniformly at random every trial (zero static shortcut).
  - Step 1 (`?Box_k`, strictly R_step1 = 0): ONLY emitting `act_inspect(Box_k)` opens the container
    at t+1 and reveals `?Cue_j` into OFF_COCH; otherwise equal-length locked prose filler is heard.
  - Step 2: emitting `a*(Cue_j)` harvests +E_food_2hop.
  - Open-Loop Yoked Replay: exact same marginal unlock schedule shifted by 1 episode so o_{t+1}
    is 100% independent of the organism's Step-1 action!
Two sub-regimes tested cleanly:
  (1) `grounded_tool`: base stream grounds both `Cue_j -> a_j` and tool action `Box_k -> inspect_k`,
      then closed-loop episodes test instrumental 2-step chaining with R_step1 = 0.
  (2) `uncued_discovery`: base stream grounds `Cue_j -> a_j` ONLY (ZERO `Box_k -> inspect_k` demos!),
      testing whether unmodified DNA discovers instrumental inspection purely from delayed Step-2 food.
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
RES_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(IFT11_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(IFT11_DIR / "tests"))
if str(IFT11_DIR / "experiments") not in sys.path:
    sys.path.insert(0, str(IFT11_DIR / "experiments"))

from test_gate0_ift11 import ClosedLoopMetrics11, compile_ift11_lib, load_dna_info
from run_ift11a_firstshot_edgeswap import (
    build_base_consolidation_stream, load_clean_prose, stats_mean_se,
)

NUM_THREADS = int(os.environ.get("OMP_NUM_THREADS", "8"))
SEEDS   = [101, 202, 303]
N_RUNGS = [4096, 16384, 65536]
REGIMES = ["grounded_tool", "uncued_discovery"]


def build_11c_bundle(prose: np.ndarray, m_ports: int, regime: str, n_episodes: int, seed: int):
    rng = np.random.default_rng(seed)
    kstride = 4
    if m_ports == 8:
        # 4 boxes inspect with actions 0..3; 4 cues harvest with disjoint actions 4..7!
        box_facts = [(bytes([160 + k]), k) for k in range(4)]
        cue_facts = [(bytes([170 + j]), 4 + j) for j in range(4)]
    else:
        # 100% character-disjoint keys between box_facts (Ba..Bd) and cue_facts (U5..U8)
        insp_c = "ABCD"
        harv_c = "1234"
        box_facts = [(f"B{chr(ord('a') + k)}".encode("ascii"), ord(insp_c[k]) - 32) for k in range(4)]
        cue_facts = [(f"U{5 + j}".encode("ascii"), ord(harv_c[j]) - 32) for j in range(4)]

    base_items = (cue_facts + box_facts) if regime == "grounded_tool" else list(cue_facts)
    st_base = build_base_consolidation_stream(prose, base_items, m_ports, T=4000, seed=seed + 11)

    def pack(items):
        arr = np.zeros((len(items), kstride), dtype=np.uint8)
        lens = np.zeros(len(items), dtype=np.int32)
        acts = np.zeros(len(items), dtype=np.int16)
        for idx, (kb, act) in enumerate(items):
            arr[idx, :len(kb)] = np.frombuffer(kb, dtype=np.uint8)
            lens[idx] = len(kb)
            acts[idx] = act
        return np.ascontiguousarray(arr), np.ascontiguousarray(lens), np.ascontiguousarray(acts)

    bkeys, blens, bacts = pack(box_facts)
    ckeys, clens, cacts = pack(cue_facts)
    ep_box = np.ascontiguousarray(rng.integers(0, 4, size=n_episodes, dtype=np.int32))
    ep_cue = np.ascontiguousarray(rng.integers(0, 4, size=n_episodes, dtype=np.int32))
    return {
        "st_base": st_base, "kstride": kstride,
        "bkeys": bkeys, "blens": blens, "bacts": bacts,
        "ckeys": ckeys, "clens": clens, "cacts": cacts,
        "ep_box": ep_box, "ep_cue": ep_cue, "n_episodes": n_episodes,
    }


def run_ift11c():
    t_all = time.time()
    lib = compile_ift11_lib()
    prose_map = {8: load_clean_prose(8), 96: load_clean_prose(96)}
    n_episodes = 160

    out_path = RES_DIR / "ift11c_closed_loop_inquiry.json"
    results = {
        "meta": {
            "seeds": SEEDS, "n_rungs": N_RUNGS, "m_ports_list": [8, 96],
            "regimes": REGIMES, "n_episodes": n_episodes, "num_threads": NUM_THREADS,
            "protocol": "Single-individual closed-loop active inquiry (R_step1=0, a_t->o_{t+1}) vs shifted Open-Loop Yoked Replay",
        },
        "per_seed": {},
        "summary": {},
    }

    def save_now():
        out_path.write_text(json.dumps(results, indent=2) + "\n")

    for m_ports in (8, 96):
        mk = f"M{m_ports}"
        results["per_seed"][mk] = {}
        results["summary"][mk]  = {}
        prose = prose_map[m_ports]
        for ri, reg in enumerate(REGIMES):
            print(f"\n=== [IFT-11C {mk} {reg}] Closed-Loop Active Inquiry vs Open-Loop Yoked Replay (s3, 3 seeds) ===", flush=True)
            results["per_seed"][mk][reg] = {}
            results["summary"][mk][reg]  = {}
            b = build_11c_bundle(prose, m_ports, reg, n_episodes=n_episodes, seed=20261200 + m_ports * 10 + ri)
            u8_b, dm_b, wi_b, wt_b, nw_b = b["st_base"]

            for fam in ("v16", "v22"):
                results["per_seed"][mk][reg][fam] = {}
                results["summary"][mk][reg][fam]  = {}
                for N in N_RUNGS:
                    nk = f"N{N}"
                    results["per_seed"][mk][reg][fam][nk] = {}
                    rows = []
                    for sd in SEEDS:
                        arr, h, ud = load_dna_info(DNA_DIR / f"{fam}_dend_armC_s3_seed{sd}_H16.bin")
                        m = ClosedLoopMetrics11()
                        rc = lib.ift11_run_closed_loop_inquiry(
                            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, m_ports, ud, N,
                            ctypes.c_uint64(310000 + sd), NUM_THREADS,
                            len(u8_b), u8_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), dm_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                            wi_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wt_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), nw_b,
                            4, b["bkeys"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), b["blens"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), b["kstride"],
                            b["bacts"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                            4, b["ckeys"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), b["clens"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            b["cacts"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                            n_episodes, b["ep_box"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), b["ep_cue"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            prose.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(prose), ctypes.byref(m),
                        )
                        assert rc == 0
                        rec = {
                            "base_cue_acc": round(float(m.base_cue_acc), 6),
                            "closed_inspect_rate": round(float(m.closed_inspect_rate), 6),
                            "closed_inspect_and_harvest": round(float(m.closed_inspect_and_harvest), 6),
                            "closed_harvest_given_inspect": round(float(m.closed_harvest_given_inspect), 6),
                            "closed_late_inspect_rate": round(float(m.closed_late_inspect_rate), 6),
                            "closed_late_inspect_and_harvest": round(float(m.closed_late_inspect_and_harvest), 6),
                            "yoked_inspect_rate": round(float(m.yoked_inspect_rate), 6),
                            "yoked_harvest": round(float(m.yoked_harvest), 6),
                            "yoked_late_harvest": round(float(m.yoked_late_harvest), 6),
                            "agency_lift": round(float(m.agency_lift), 6),
                            "late_agency_lift": round(float(m.late_agency_lift), 6),
                            "mean_active_hid": round(float(m.mean_active_hid), 3),
                            "bytes_per_sec": round(float(m.bytes_per_sec), 1),
                        }
                        results["per_seed"][mk][reg][fam][nk][str(sd)] = rec
                        rows.append(rec)
                    sm = {
                        k: stats_mean_se([r[k] for r in rows])
                        for k in ("base_cue_acc", "closed_inspect_rate", "closed_inspect_and_harvest",
                                  "closed_harvest_given_inspect", "closed_late_inspect_and_harvest",
                                  "yoked_inspect_rate", "yoked_harvest", "yoked_late_harvest",
                                  "agency_lift", "late_agency_lift")
                    }
                    results["summary"][mk][reg][fam][nk] = sm
                    print(
                        f"  [{mk} {reg:16s} {fam} N={N:5d}] insp={100*sm['closed_inspect_rate']['mean']:5.1f}% "
                        f"both={100*sm['closed_inspect_and_harvest']['mean']:5.1f}±{100*sm['closed_inspect_and_harvest']['se']:4.1f}% "
                        f"(harv|insp={100*sm['closed_harvest_given_inspect']['mean']:4.1f}%) "
                        f"| yoked={100*sm['yoked_harvest']['mean']:5.1f}% | lift={100*sm['agency_lift']['mean']:+5.1f}±{100*sm['agency_lift']['se']:4.1f}pp "
                        f"(lateLift={100*sm['late_agency_lift']['mean']:+5.1f}pp)",
                        flush=True,
                    )
                    save_now()

    results["meta"]["wall_sec"] = round(time.time() - t_all, 2)
    save_now()
    print(f"\n[IFT-11C COMPLETE] Saved {out_path} in {results['meta']['wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    run_ift11c()
