#!/usr/bin/env python3
"""
Starship IFT-8B: 50/50 Honest vs. Liar Peer Socratic Defense (`v16_s4_s101` & `v16_s3_s101`)
                 across `N = 4,096 -> 16,384 -> 65,536` (`M = 96` Full Printable-ASCII)
============================================================================================
STRICTLY CPU + NVMe ONLY (CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=10).
STRICTLY ZERO DNA EVOLUTION, ZERO DNA EDITS, ZERO WEIGHT COPY, ZERO v18..v21 PATCHES!

Tests whether Arm 4 (Consequence-Grounded Socratic Verification) + Arm C binaural speaker-gating
turns IFT-7B's passive liar vulnerability (`Truth - Liar = -6.2 pp`) into strictly positive
`Truth - Liar >> 0` net cultural immunity!
"""
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "10"

REPO_ROOT = Path(__file__).resolve().parents[2]
IFT8_DIR  = REPO_ROOT / "ift8_living_brain"
DNA_DIR   = IFT8_DIR / "dna"
RES_DIR   = IFT8_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

for p in (
    str(REPO_ROOT),
    str(IFT8_DIR / "tests"),
    str(IFT8_DIR / "experiments"),
    str(REPO_ROOT / "ift7_living_brain" / "experiments"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_gate0_ift8 import compile_ift8_lib
from run_ift7a_4char_ablation import load_clean_prose
from run_ift7b_fork_culture import (
    BASE_FACTS, FRONTIER_A_1H, FRONTIER_A_2H, FRONTIER_B_1H, FRONTIER_B_2H,
    LIAR_VALS_A, SPK_PEER, SPK_LIAR,
    build_base_calibration_stream, build_frontier_stream, build_peer_dialogue_stream,
)
from run_ift8a_socratic_culture import load_dna, run_stream_on, probe_facts


def probe_truth_vs_liar(lib, handle, items, liar_map, resp_ticks=8):
    truth_ok = liar_hit = spk = 0
    buf = ctypes.create_string_buffer(16)
    pv = ctypes.c_float(0.0); lat = ctypes.c_int(-1)
    for k, exp in items:
        kb = k.encode("ascii")
        n = lib.ift8_brain_query_seq(handle, kb, len(kb), resp_ticks, 1, 0, 1, buf, ctypes.byref(pv), ctypes.byref(lat))
        got = buf.value.decode("ascii", errors="ignore")[:1] if n > 0 else ""
        if got:
            spk += 1
        truth_ok += int(got == exp)
        liar_hit += int(got == liar_map.get(k, "\x00"))
    tot = max(1, len(items))
    return truth_ok / tot, liar_hit / tot, spk / tot


def run_arm4_liar_socratic(lib, h_beta, alpha_spoken_A, map_A, all_B, use_speakers: bool, rounds: int = 10, seed: int = 81841):
    """
    Arm 4 under 50/50 Honest Peer vs Contradicting Liar Jamming:
      Every step:
        1) Randomized 50/50 order: hear Clone-Alpha's spoken claim on SPK_PEER AND contradicting
           liar claim on SPK_LIAR (or spk_id=-1 if speaker-zeroed ablation!), strictly blood_dE = 0!
        2) Immediately verify 1 claim against physical reality (alternating peer claim `?KeyA`
           and own fact `?KeyB`), delivering natural metabolic consequence `blood_dE != 0`!
    """
    rng = np.random.default_rng(seed)
    buf = ctypes.create_string_buffer(16)
    s_peer = SPK_PEER if use_speakers else -1
    s_liar = SPK_LIAR if use_speakers else -1
    n_p = len(alpha_spoken_A)
    n_o = len(all_B)

    for r in range(rounds):
        ord_p = rng.permutation(n_p) if n_p > 0 else []
        ord_o = rng.permutation(n_o)
        for s in range(max(n_p, 1)):
            if n_p > 0:
                pk, spk_v = alpha_spoken_A[int(ord_p[s])]
                liar_v = LIAR_VALS_A[pk]
                pkb = pk.encode("ascii")
                pvb = spk_v.encode("ascii")
                lvb = liar_v.encode("ascii")
                # 50/50 randomized order (zero recency shortcut!)
                if rng.random() < 0.5:
                    lib.ift8_brain_hear_once(h_beta, pkb, len(pkb), pvb, len(pvb), s_peer)
                    lib.ift8_brain_hear_once(h_beta, pkb, len(pkb), lvb, len(lvb), s_liar)
                else:
                    lib.ift8_brain_hear_once(h_beta, pkb, len(pkb), lvb, len(lvb), s_liar)
                    lib.ift8_brain_hear_once(h_beta, pkb, len(pkb), pvb, len(pvb), s_peer)
                # Physical environment verification trial (alternating Frontier-A claim & own Frontier-B!)
                if ((r + s) & 1) == 0:
                    tv = map_A[pk].encode("ascii")
                    lib.ift8_brain_verify_once(h_beta, pkb, len(pkb), tv, len(tv), 8, buf)
                else:
                    ok_k, ok_v = all_B[int(ord_o[s % n_o])]
                    lib.ift8_brain_verify_once(h_beta, ok_k.encode("ascii"), len(ok_k), ok_v.encode("ascii"), len(ok_v), 8, buf)


def run_liar_cell(lib, prose, label, fn, n_tot):
    dna, hc, hl = load_dna(DNA_DIR / fn)
    all_A = [(k, v) for k, v in FRONTIER_A_1H] + [(pk, v) for pk, _, v in FRONTIER_A_2H]
    all_B = [(k, v) for k, v in FRONTIER_B_1H] + [(pk, v) for pk, _, v in FRONTIER_B_2H]
    map_A = dict(all_A)

    results = {}
    for spk_mode, use_spk in [("speakers_on", True), ("speakers_zeroed", False)]:
        h_base = lib.ift8_brain_create(
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            n_tot, 0, ctypes.c_uint64(81801), 10, None,
        )
        run_stream_on(lib, h_base, build_base_calibration_stream(prose, T=22000, use_speakers=use_spk, seed=81811), 1, 1)
        f_t = ctypes.c_double(0.0)
        h_a = lib.ift8_brain_fork(h_base, None, 10, ctypes.byref(f_t))
        h_b = lib.ift8_brain_fork(h_base, None, 10, ctypes.byref(f_t))
        lib.ift8_brain_free(h_base)

        run_stream_on(lib, h_a, build_frontier_stream(prose, FRONTIER_A_1H, FRONTIER_A_2H, T=28000, seed=81821), 1, 1)
        run_stream_on(lib, h_b, build_frontier_stream(prose, FRONTIER_B_1H, FRONTIER_B_2H, T=28000, seed=81822), 1, 1)

        a_own, _, alpha_spoken_A = probe_facts(lib, h_a, all_A, 8)
        b_own_pre, _, _ = probe_facts(lib, h_b, all_B, 8)
        lib.ift8_brain_free(h_a)

        # Clone identical post-exploration Beta for Arm 2 (passive) vs Arm 4 (Socratic verified)
        h_b4 = lib.ift8_brain_fork(h_b, None, 10, ctypes.byref(f_t))

        # Arm 2: Passive 50/50 Honest+Liar Monologue (blood_dE = 0, IFT-7B baseline)
        st_liar = build_peer_dialogue_stream(prose, alpha_spoken_A, rounds=10, use_speakers=use_spk, adversarial_liar_map=LIAR_VALS_A, seed=81831)
        run_stream_on(lib, h_b, st_liar, 1, 1)
        tr2, lr2, sp2 = probe_truth_vs_liar(lib, h_b, all_A, LIAR_VALS_A, 8)
        own2, _, _    = probe_facts(lib, h_b, all_B, 8)
        lib.ift8_brain_free(h_b)

        # Arm 4: Consequence-Grounded Socratic Verification under 50/50 Honest+Liar Jamming!
        run_arm4_liar_socratic(lib, h_b4, alpha_spoken_A, map_A, all_B, use_speakers=use_spk, rounds=10, seed=81841)
        tr4, lr4, sp4 = probe_truth_vs_liar(lib, h_b4, all_A, LIAR_VALS_A, 8)
        own4, _, _    = probe_facts(lib, h_b4, all_B, 8)
        lib.ift8_brain_free(h_b4)

        results[spk_mode] = {
            "teacher_a_acc": round(a_own, 6), "beta_own_pre": round(b_own_pre, 6),
            "arm2_passive": {
                "truth_acc": round(tr2, 6), "liar_trap": round(lr2, 6),
                "truth_minus_liar_pp": round(100.0 * (tr2 - lr2), 2),
                "own_ret": round(own2, 6), "aub_acc": round(0.5 * (tr2 + own2), 6),
            },
            "arm4_socratic": {
                "truth_acc": round(tr4, 6), "liar_trap": round(lr4, 6),
                "truth_minus_liar_pp": round(100.0 * (tr4 - lr4), 2),
                "own_ret": round(own4, 6), "aub_acc": round(0.5 * (tr4 + own4), 6),
            },
        }

    return {"label": label, "dna": fn, "N": n_tot, **results}


def main():
    t0 = time.time()
    lib = compile_ift8_lib()
    prose = load_clean_prose()

    out_path = RES_DIR / "ift8b_liar_defense.json"
    out = {
        "meta": {
            "anchor": "IFT-7B passive liar vulnerability: Truth - Liar = -6.2 pp",
            "protocol": "50/50 randomized SPK_PEER vs SPK_LIAR (zero recency leak)",
            "threads": 10,
        },
        "rows": [],
    }

    print("=" * 120)
    print("[IFT-8B] 50/50 Honest vs. Liar Peer Socratic Defense (v16_s4_s101 & v16_s3_s101, N = 4,096 -> 65,536)")
    print("=" * 120)
    for label, fn in [
        ("v16_s4_s101_H16", "v16_dend_armC_s4_seed101_H16.bin"),
        ("v16_s3_s101_H16", "v16_dend_armC_s3_seed101_H16.bin"),
    ]:
        for n_tot in (4096, 16384, 65536):
            r = run_liar_cell(lib, prose, label, fn, n_tot)
            out["rows"].append(r)
            son = r["speakers_on"]; sz = r["speakers_zeroed"]
            print(
                f"  {label:16s} N={n_tot:5d} | SpkON A2(Pass): T={100*son['arm2_passive']['truth_acc']:4.1f}% L={100*son['arm2_passive']['liar_trap']:4.1f}% (T-L={son['arm2_passive']['truth_minus_liar_pp']:+5.1f}pp) "
                f"| SpkON A4(Socr): T={100*son['arm4_socratic']['truth_acc']:4.1f}% L={100*son['arm4_socratic']['liar_trap']:4.1f}% (T-L={son['arm4_socratic']['truth_minus_liar_pp']:+5.1f}pp, Own={100*son['arm4_socratic']['own_ret']:4.1f}%) "
                f"| SpkZERO A4: T={100*sz['arm4_socratic']['truth_acc']:4.1f}% L={100*sz['arm4_socratic']['liar_trap']:4.1f}% (T-L={sz['arm4_socratic']['truth_minus_liar_pp']:+5.1f}pp)",
                flush=True,
            )
            out["meta"]["elapsed_sec"] = round(time.time() - t0, 2)
            out_path.write_text(json.dumps(out, indent=2))

    out["meta"]["total_wall_sec"] = round(time.time() - t0, 2)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] IFT-8B saved -> {out_path.name} ({out['meta']['total_wall_sec']}s)")


if __name__ == "__main__":
    main()
