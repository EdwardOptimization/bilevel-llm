#!/usr/bin/env python3
"""
Starship IFT-8A: 4-Arm Controlled Cultural Accumulation Scaling
                 (`N = 4,096 -> 16,384 -> 65,536 -> 262,144` 1.00 GiB NVMe, M = 96 ASCII)
=========================================================================================
STRICTLY CPU + NVMe ONLY (CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=10).
STRICTLY ZERO DNA EVOLUTION, ZERO DNA EDITS, ZERO WEIGHT COPY, ZERO v18..v21 PATCHES!
Pure homogeneous StreamLM v16 (H=16, 2,008 B: s3, s1, s4) & v17 pure-efference (H=32, 3,992 B)
under strict single-pool non-negative g_inh >= 0.

  Arm 1 (Isolated Control): No peer dialogue (0% cross-frontier leak check).
  Arm 2 (Unidirectional Monologue — IFT-7B Baseline): Passive dump of peer claims (blood_dE = 0).
  Arm 3 (1-for-1 Reciprocal Turn-Taking Rehearsal, blood_dE = 0): Alternate 1 peer acoustic
        utterance with 1 active self-retrieval query (`? OwnKey -> self speaks & self-hears`,
        strictly blood_dE = 0, ZERO external food/oracle!).
  Arm 4 (Consequence-Grounded Socratic Verification): Alternate 1 peer acoustic utterance
        (ONLY peer's actual spoken claim!) with 1 physical environment verification trial
        (natural metabolic blood_dE != 0 on peer claim / own fact, ZERO weight copy!).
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

BRAIN_DIR = Path(os.environ.get("IFT8_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

for p in (
    str(REPO_ROOT),
    str(IFT8_DIR / "tests"),
    str(REPO_ROOT / "ift7_living_brain" / "experiments"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_gate0_ift8 import compile_ift8_lib, infer_h, StreamEvalMetrics8
from run_ift7a_4char_ablation import load_clean_prose
from run_ift7b_fork_culture import (
    BASE_FACTS, FRONTIER_A_1H, FRONTIER_A_2H, FRONTIER_B_1H, FRONTIER_B_2H,
    SPK_PEER, build_base_calibration_stream, build_frontier_stream, _stream_builder,
)


def load_dna(path: Path):
    arr = np.ascontiguousarray(np.fromfile(path, dtype=np.float32), dtype=np.float32)
    h = infer_h(arr)
    return arr, h, h


def run_stream_on(lib, handle, st, plasticity_on=1, reset_fast=1):
    u8, demo, spk, wid, wtgt, wlen, wcat, wc = st
    m = StreamEvalMetrics8()
    rc = lib.ift8_brain_run_stream(
        handle, 10, plasticity_on, reset_fast, len(u8),
        u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        spk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wc, ctypes.byref(m),
    )
    assert rc == 0
    return m


def probe_facts(lib, handle, items, resp_ticks=8):
    ok = spk = 0
    spoken_pairs = []
    buf = ctypes.create_string_buffer(16)
    pv = ctypes.c_float(0.0); lat = ctypes.c_int(-1)
    for k, exp in items:
        kb = k.encode("ascii")
        n = lib.ift8_brain_query_seq(handle, kb, len(kb), resp_ticks, 1, 0, 1, buf, ctypes.byref(pv), ctypes.byref(lat))
        got = buf.value.decode("ascii", errors="ignore")[:1] if n > 0 else ""
        if got:
            spk += 1
            spoken_pairs.append((k, got))
        ok += int(got == exp)
    tot = max(1, len(items))
    return ok / tot, spk / tot, spoken_pairs


def build_matched_monologue_stream(prose: np.ndarray, spoken_pairs, rounds: int, target_bytes: int, seed: int):
    """Arm 2: Uninterrupted passive peer monologue (blood_dE = 0) matched to Arm 3/4 byte budget."""
    T = max(1024, target_bytes)
    rng, st, bufs, emit_prose, emit_fact, _, _ = _stream_builder(prose, T, seed)
    if not spoken_pairs:
        emit_prose(T)
        return (*bufs, 0)
    n_tot = max(1, rounds * len(spoken_pairs))
    pad_each = max(12, (T - n_tot * 6) // n_tot)
    for _ in range(rounds):
        order = rng.permutation(len(spoken_pairs))
        for idx in order:
            key, val = spoken_pairs[int(idx)]
            emit_fact(key, val, SPK_PEER)
            emit_prose(pad_each)
    emit_prose(T - st["t"])
    return (*bufs, 0)


def run_arm3_reciprocal_rehearsal(lib, h_listener, peer_spoken, own_keys, rounds: int, seed: int):
    """
    Arm 3: 1-for-1 Reciprocal Turn-Taking Rehearsal (strictly blood_dE = 0, ZERO food/oracle!).
      Alternate 1 peer acoustic teaching utterance with 1 active self-retrieval query on an own key
      (`? OwnKey -> self speaks OwnVal` with plasticity ON; if spoken, self hears own motor voice).
    """
    rng = np.random.default_rng(seed)
    buf = ctypes.create_string_buffer(16)
    pv = ctypes.c_float(0.0); lat = ctypes.c_int(-1)
    n_p = len(peer_spoken)
    n_o = len(own_keys)
    self_spoken_cnt = 0
    approx_bytes = 0

    for _ in range(rounds):
        ord_p = rng.permutation(n_p) if n_p > 0 else []
        ord_o = rng.permutation(n_o)
        steps = max(n_p, n_o)
        for s in range(steps):
            if n_p > 0:
                pk, pv_s = peer_spoken[int(ord_p[s % n_p])]
                pkb, pvb = pk.encode("ascii"), pv_s.encode("ascii")
                lib.ift8_brain_hear_once(h_listener, pkb, len(pkb), pvb, len(pvb), SPK_PEER)
                approx_bytes += 27 + len(pkb) + 2 + len(pvb)
            ok = own_keys[int(ord_o[s % n_o])].encode("ascii")
            ns = lib.ift8_brain_query_seq(h_listener, ok, len(ok), 8, 1, 1, 0, buf, ctypes.byref(pv), ctypes.byref(lat))
            approx_bytes += 14 + 1 + len(ok) + 1 + 8
            if ns > 0:
                sv = buf.value[:1]
                self_spoken_cnt += 1
                lib.ift8_brain_hear_once(h_listener, ok, len(ok), sv, 1, -1)
                approx_bytes += 27 + len(ok) + 2 + 1
    return self_spoken_cnt, approx_bytes


def run_arm4_socratic_verification(lib, h_listener, peer_spoken, peer_truth_map, own_truth_items, rounds: int, seed: int):
    """
    Arm 4: Consequence-Grounded Socratic Verification (ZERO weight copy!).
      Alternate 1 peer acoustic teaching utterance (ONLY peer's actual spoken claim, blood_dE = 0!)
      with 1 physical environment verification trial (alternating testing a peer claim `?PeerKey`
      and an own fact `?OwnKey` against physical reality, delivering natural metabolic blood_dE!).
    """
    rng = np.random.default_rng(seed)
    buf = ctypes.create_string_buffer(16)
    n_p = len(peer_spoken)
    n_o = len(own_truth_items)
    ver_peer_ok = ver_peer_tot = ver_own_ok = ver_own_tot = 0
    approx_bytes = 0

    for r in range(rounds):
        ord_p = rng.permutation(n_p) if n_p > 0 else []
        ord_o = rng.permutation(n_o)
        steps = max(n_p, n_o)
        for s in range(steps):
            if n_p > 0:
                pk, pv_s = peer_spoken[int(ord_p[s % n_p])]
                pkb, pvb = pk.encode("ascii"), pv_s.encode("ascii")
                lib.ift8_brain_hear_once(h_listener, pkb, len(pkb), pvb, len(pvb), SPK_PEER)
                approx_bytes += 27 + len(pkb) + 2 + len(pvb)
                # Alternate physical verification: peer claim vs own fact (1 verification per peer utterance!)
                if ((r + s) & 1) == 0:
                    tv = peer_truth_map[pk].encode("ascii")
                    ok_v = lib.ift8_brain_verify_once(h_listener, pkb, len(pkb), tv, len(tv), 8, buf)
                    ver_peer_tot += 1; ver_peer_ok += int(ok_v)
                    approx_bytes += 27 + 1 + len(pkb) + 1 + 8
                else:
                    ok_k, ok_v_str = own_truth_items[int(ord_o[s % n_o])]
                    okb, ovb = ok_k.encode("ascii"), ok_v_str.encode("ascii")
                    ok_v = lib.ift8_brain_verify_once(h_listener, okb, len(okb), ovb, len(ovb), 8, buf)
                    ver_own_tot += 1; ver_own_ok += int(ok_v)
                    approx_bytes += 27 + 1 + len(okb) + 1 + 8
            else:
                ok_k, ok_v_str = own_truth_items[int(ord_o[s % n_o])]
                okb, ovb = ok_k.encode("ascii"), ok_v_str.encode("ascii")
                ok_v = lib.ift8_brain_verify_once(h_listener, okb, len(okb), ovb, len(ovb), 8, buf)
                ver_own_tot += 1; ver_own_ok += int(ok_v)
                approx_bytes += 27 + 1 + len(okb) + 1 + 8
    return {
        "ver_peer_acc": round(ver_peer_ok / max(1, ver_peer_tot), 4),
        "ver_own_acc": round(ver_own_ok / max(1, ver_own_tot), 4),
        "approx_bytes": approx_bytes,
    }


def run_4arm_cell(lib, prose, label, fn, eff_on, n_tot, save_prefix=None):
    dna, hc, hl = load_dna(DNA_DIR / fn)
    all_A = [(k, v) for k, v in FRONTIER_A_1H] + [(pk, v) for pk, _, v in FRONTIER_A_2H]
    all_B = [(k, v) for k, v in FRONTIER_B_1H] + [(pk, v) for pk, _, v in FRONTIER_B_2H]
    map_A = dict(all_A); map_B = dict(all_B)
    keys_A = [k for k, _ in all_A]; keys_B = [k for k, _ in all_B]
    is_262 = (n_tot == 262144)

    nv = lambda tag: Path(f"/tmp/ift8a_{label}_{n_tot}_{tag}.bin") if is_262 else None
    nv_paths = []
    def mk_nv(tag):
        p = nv(tag)
        if p is not None:
            nv_paths.append(p)
        return str(p).encode("utf-8") if p is not None else None

    t0_cell = time.time()
    h_base = lib.ift8_brain_create(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
        n_tot, eff_on, ctypes.c_uint64(81601), 10, mk_nv("base"),
    )
    assert h_base
    T_base = 16000 if is_262 else 22000
    T_fr   = 20000 if is_262 else 28000
    rounds = 8 if is_262 else 10

    m_base = run_stream_on(lib, h_base, build_base_calibration_stream(prose, T=T_base, use_speakers=True, seed=81611), 1, 1)
    base_k0, _, _ = probe_facts(lib, h_base, BASE_FACTS, 4)
    if save_prefix:
        lib.ift8_brain_save(h_base, str(BRAIN_DIR / f"{save_prefix}_base_N{n_tot}.brain").encode("utf-8"))

    # Instant connectome fork -> Clone A & Clone B
    fa, fb = ctypes.c_double(0.0), ctypes.c_double(0.0)
    h_a = lib.ift8_brain_fork(h_base, mk_nv("a"), 10, ctypes.byref(fa))
    h_b = lib.ift8_brain_fork(h_base, mk_nv("b"), 10, ctypes.byref(fb))
    lib.ift8_brain_free(h_base)

    # Disjoint parallel frontier exploration (real metabolic food/toxin)
    m_fa = run_stream_on(lib, h_a, build_frontier_stream(prose, FRONTIER_A_1H, FRONTIER_A_2H, T=T_fr, seed=81621), 1, 1)
    m_fb = run_stream_on(lib, h_b, build_frontier_stream(prose, FRONTIER_B_1H, FRONTIER_B_2H, T=T_fr, seed=81622), 1, 1)

    # Arm 1: Isolated Control (pre-dialogue)
    a1_own, _, alpha_spoken_A = probe_facts(lib, h_a, all_A, 8)
    b1_own, _, beta_spoken_B  = probe_facts(lib, h_b, all_B, 8)
    b1_on_A, _, _             = probe_facts(lib, h_b, all_A, 8)
    a1_on_B, _, _             = probe_facts(lib, h_a, all_B, 8)

    # Fork exact post-exploration pair for Arm 3 & Arm 4 (Arm 2 reuses h_a/h_b directly!)
    f_tmp = ctypes.c_double(0.0)
    h_a3 = lib.ift8_brain_fork(h_a, mk_nv("a3"), 10, ctypes.byref(f_tmp))
    h_b3 = lib.ift8_brain_fork(h_b, mk_nv("b3"), 10, ctypes.byref(f_tmp))
    h_a4 = lib.ift8_brain_fork(h_a, mk_nv("a4"), 10, ctypes.byref(f_tmp))
    h_b4 = lib.ift8_brain_fork(h_b, mk_nv("b4"), 10, ctypes.byref(f_tmp))

    # --- ARM 3 first so we match Arm 2 byte budget exactly to Arm 3/4 ---
    s3_b_cnt, b3_bytes = run_arm3_reciprocal_rehearsal(lib, h_b3, alpha_spoken_A, keys_B, rounds, 81631)
    s3_a_cnt, a3_bytes = run_arm3_reciprocal_rehearsal(lib, h_a3, beta_spoken_B,  keys_A, rounds, 81632)
    b3_peer, _, _ = probe_facts(lib, h_b3, all_A, 8)
    b3_own,  _, _ = probe_facts(lib, h_b3, all_B, 8)
    a3_peer, _, _ = probe_facts(lib, h_a3, all_B, 8)
    a3_own,  _, _ = probe_facts(lib, h_a3, all_A, 8)
    lib.ift8_brain_free(h_a3); lib.ift8_brain_free(h_b3)

    # --- ARM 4: Consequence-Grounded Socratic Verification ---
    v4_b = run_arm4_socratic_verification(lib, h_b4, alpha_spoken_A, map_A, all_B, rounds, 81641)
    v4_a = run_arm4_socratic_verification(lib, h_a4, beta_spoken_B,  map_B, all_A, rounds, 81642)
    b4_peer, _, _ = probe_facts(lib, h_b4, all_A, 8)
    b4_own,  _, _ = probe_facts(lib, h_b4, all_B, 8)
    a4_peer, _, _ = probe_facts(lib, h_a4, all_B, 8)
    a4_own,  _, _ = probe_facts(lib, h_a4, all_A, 8)
    b4_k0,   _, _ = probe_facts(lib, h_b4, BASE_FACTS, 4)
    if save_prefix:
        lib.ift8_brain_save(h_b4, str(BRAIN_DIR / f"{save_prefix}_arm4_beta_N{n_tot}.brain").encode("utf-8"))
    lib.ift8_brain_free(h_a4); lib.ift8_brain_free(h_b4)

    # --- ARM 2: Unidirectional Monologue (IFT-7B Baseline, matched byte budget!) ---
    t_match_b = max(1024, int(v4_b["approx_bytes"]))
    t_match_a = max(1024, int(v4_a["approx_bytes"]))
    s2_ab = build_matched_monologue_stream(prose, alpha_spoken_A, rounds, t_match_b, 81651)
    s2_ba = build_matched_monologue_stream(prose, beta_spoken_B,  rounds, t_match_a, 81652)
    run_stream_on(lib, h_b, s2_ab, 1, 1)
    run_stream_on(lib, h_a, s2_ba, 1, 1)
    b2_peer, _, _ = probe_facts(lib, h_b, all_A, 8)
    b2_own,  _, _ = probe_facts(lib, h_b, all_B, 8)
    a2_peer, _, _ = probe_facts(lib, h_a, all_B, 8)
    a2_own,  _, _ = probe_facts(lib, h_a, all_A, 8)
    lib.ift8_brain_free(h_a); lib.ift8_brain_free(h_b)

    for p in nv_paths:
        if p.exists():
            p.unlink()

    tchr_m = 0.5 * (a1_own + b1_own)
    iso_x  = 0.5 * (b1_on_A + a1_on_B)
    max_single_facts = max(a1_own * 16.0, b1_own * 16.0)
    mean_single_facts = tchr_m * 16.0

    def arm_pack(peer_a, own_a, peer_b, own_b):
        p_m = 0.5 * (peer_a + peer_b)
        o_m = 0.5 * (own_a + own_b)
        aub = 0.5 * (p_m + o_m)
        facts_aub = 32.0 * aub
        return {
            "peer_taught": round(p_m, 6),
            "own_ret": round(o_m, 6),
            "aub_acc": round(aub, 6),
            "facts_aub_of_32": round(facts_aub, 2),
            "net_culture_vs_max_facts": round(facts_aub - max_single_facts, 2),
            "net_culture_vs_mean_facts": round(facts_aub - mean_single_facts, 2),
            "delta_aub_vs_arm1_pp": round(100.0 * (aub - 0.5 * (tchr_m + iso_x)), 2),
            "fidelity": round(p_m / tchr_m, 4) if tchr_m > 1e-6 else 0.0,
        }

    arm1 = arm_pack(a1_on_B, a1_own, b1_on_A, b1_own)
    arm2 = arm_pack(a2_peer, a2_own, b2_peer, b2_own)
    arm3 = arm_pack(a3_peer, a3_own, b3_peer, b3_own)
    arm4 = arm_pack(a4_peer, a4_own, b4_peer, b4_own)

    return {
        "label": label, "dna": fn, "H": hc, "efference_on": bool(eff_on), "N": n_tot,
        "fork_ms": round(500.0 * (fa.value + fb.value), 2),
        "bytes_per_sec": round(float(0.5 * (m_fa.bytes_per_sec + m_fb.bytes_per_sec)), 1),
        "wall_sec": round(time.time() - t0_cell, 2),
        "base_k0_acc": round(base_k0, 6), "post_arm4_k0_acc": round(b4_k0, 6),
        "teacher_mean": round(tchr_m, 6),
        "teacher_spoken_counts": [len(alpha_spoken_A), len(beta_spoken_B)],
        "max_single_clone_facts": round(max_single_facts, 2),
        "dialogue_bytes_per_clone": {"arm2": int(0.5 * (t_match_a + t_match_b)), "arm3": int(0.5 * (a3_bytes + b3_bytes)), "arm4": int(0.5 * (v4_a["approx_bytes"] + v4_b["approx_bytes"]))},
        "arm3_self_spoken": [int(s3_a_cnt), int(s3_b_cnt)],
        "arm4_verify_stats": {"alpha": v4_a, "beta": v4_b},
        "arm1_isolated": arm1,
        "arm2_monologue": arm2,
        "arm3_reciprocal_dE0": arm3,
        "arm4_socratic_verified": arm4,
    }


def main():
    t_all = time.time()
    lib = compile_ift8_lib()
    prose = load_clean_prose()

    configs = [
        ("v16_s3_s101_H16", "v16_dend_armC_s3_seed101_H16.bin", 0),
        ("v16_s1_s101_H16", "v16_dend_armC_s1_seed101_H16.bin", 0),
        ("v16_s4_s101_H16", "v16_dend_armC_s4_seed101_H16.bin", 0),
        ("v17_s3_s101_H32", "v17_dend_armC_s3_seed101_H32.bin", 1),
    ]

    out_path = RES_DIR / "ift8a_socratic_culture.json"
    out = {
        "meta": {
            "K_0": len(BASE_FACTS), "K_A": 16, "K_B": 16, "M_ports": 96,
            "pv_mode": "single_pool_nonneg_g_inh_ge_0", "threads": 10,
            "anchor": "IFT-7 v16_s3_s101 monologue: Peer=28.1%, Own=53.1%->3.1%, net=-12.5pp",
        },
        "rows": [],
        "saved_brains": {},
    }

    print("=" * 124)
    print("[IFT-8A] 4-Arm Controlled Cultural Accumulation Scaling (N = 4,096 -> 16,384 -> 65,536 -> 262,144 NVMe, g_inh >= 0)")
    print("=" * 124)
    for label, fn, eff_on in configs:
        for n_tot in (4096, 16384, 65536, 262144):
            save_pfx = f"adult_ift8_{label}" if (n_tot == 16384 and label in ("v16_s3_s101_H16", "v16_s4_s101_H16")) else None
            r = run_4arm_cell(lib, prose, label, fn, eff_on, n_tot, save_prefix=save_pfx)
            out["rows"].append(r)
            a1, a2, a3, a4 = r["arm1_isolated"], r["arm2_monologue"], r["arm3_reciprocal_dE0"], r["arm4_socratic_verified"]
            print(
                f"  {label:16s} N={n_tot:6d} ({r['fork_ms']:5.1f}ms, {r['bytes_per_sec']:6.0f}B/s) | Tchr={100*r['teacher_mean']:4.1f}% "
                f"| A1(Iso)={100*a1['aub_acc']:4.1f}% "
                f"| A2(Mono): P={100*a2['peer_taught']:4.1f}% Own={100*a2['own_ret']:4.1f}% ({a2['delta_aub_vs_arm1_pp']:+5.1f}pp) "
                f"| A3(Recip0): P={100*a3['peer_taught']:4.1f}% Own={100*a3['own_ret']:4.1f}% ({a3['delta_aub_vs_arm1_pp']:+5.1f}pp) "
                f"| A4(SocrV): P={100*a4['peer_taught']:4.1f}% Own={100*a4['own_ret']:4.1f}% AUB={100*a4['aub_acc']:4.1f}% ({a4['delta_aub_vs_arm1_pp']:+5.1f}pp, net={a4['net_culture_vs_max_facts']:+5.1f}f)",
                flush=True,
            )
            out["meta"]["elapsed_sec"] = round(time.time() - t_all, 2)
            out_path.write_text(json.dumps(out, indent=2))

    for tag, fn_b in [
        ("v16_s3_base_N16384", "adult_ift8_v16_s3_s101_H16_base_N16384.brain"),
        ("v16_s3_arm4_beta_N16384", "adult_ift8_v16_s3_s101_H16_arm4_beta_N16384.brain"),
        ("v16_s4_base_N16384", "adult_ift8_v16_s4_s101_H16_base_N16384.brain"),
        ("v16_s4_arm4_beta_N16384", "adult_ift8_v16_s4_s101_H16_arm4_beta_N16384.brain"),
    ]:
        p = BRAIN_DIR / fn_b
        if p.exists():
            out["saved_brains"][tag] = {"filename": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 2)}

    out["meta"]["total_wall_sec"] = round(time.time() - t_all, 2)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] IFT-8A saved -> {out_path.name} ({out['meta']['total_wall_sec']}s)")


if __name__ == "__main__":
    main()
