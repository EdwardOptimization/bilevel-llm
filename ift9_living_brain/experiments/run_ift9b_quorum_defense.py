#!/usr/bin/env python3
"""
Starship IFT-9B: Confound-Isolated Liar Defense & 2-Honest-Quorum Verification
                 (`N = 4,096 -> 16,384 -> 65,536`, `n = 5` Paired Seeds `ddof = 1`)
===================================================================================
STRICTLY CPU + NVMe ONLY (CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=8, nice -n 10).
STRICTLY ZERO DNA EVOLUTION, ZERO DNA EDITS, ZERO WEIGHT COPY, ZERO C++ CORE CHANGES!

Directly tests IFT-8B's root-cause asymmetry diagnosis on `v16_s4_s101_H16` & `v16_s3_s101_H16`:
  - Regime U (Unmatched 100%-Consistent Liar, IFT-8B baseline): Liar emits contradicting claim
             on ALL 16 Frontier-A keys regardless of whether Honest Peer spoke.
  - Regime M (Matched-SNR Symmetric Liar): Liar emits contradicting claim ONLY on keys where
             Honest Peer actually emitted a spoken claim (exact 1:1 acoustic exposure count!).
  - Regime Q (2-Independent-Honest-Clones vs 1-Liar Quorum): Two independently forked honest
             explorers (`Alpha_1` on SPK_PEER_1, `Alpha_2` on SPK_PEER_2) vs 1 Liar (`SPK_LIAR`),
             uniformly permuted order (zero recency shortcut!).

Compares 3 protocols per regime on identical post-exploration Beta forks:
  1. Passive (`blood_dE = 0`, `spk = ON`)
  2. Delayed-Verification Socratic (`Arm 4b`, `spk = ON`): 2 full dialogue + own-rehearsal rounds
     BEFORE introducing physical environment verification trials (`verify_once`)!
  3. Delayed-Verification Voice-Lesion (`Arm 4b`, `spk = 0`): causal isolation of Arm C voice-gating!
"""
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"

REPO_ROOT = Path(__file__).resolve().parents[2]
IFT9_DIR  = REPO_ROOT / "ift9_living_brain"
DNA_DIR   = IFT9_DIR / "dna"
RES_DIR   = IFT9_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

for p in (
    str(REPO_ROOT),
    str(IFT9_DIR / "tests"),
    str(IFT9_DIR / "experiments"),
    str(REPO_ROOT / "ift7_living_brain" / "experiments"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_gate0_ift9 import compile_ift9_lib
from run_ift7a_4char_ablation import load_clean_prose
from run_ift7b_fork_culture import (
    BASE_FACTS, FRONTIER_A_1H, FRONTIER_A_2H, FRONTIER_B_1H, FRONTIER_B_2H,
    LIAR_VALS_A, SPK_PEER, SPK_LIAR, CAT_1HOP, CAT_MULTI_TR,
    build_frontier_stream, _stream_builder,
)
from run_ift9a_cultural_ratchet import load_dna, run_stream_on, probe_facts, summarize_vec

N_THREADS  = 8
SPK_PEER_1 = SPK_PEER  # channel 0
SPK_PEER_2 = 2         # channel 2 (second calibrated honest voice for 2-honest quorum!)


def build_quorum_base_stream(prose: np.ndarray, T: int, use_speakers: bool, seed: int):
    """Calibrates BOTH SPK_PEER_1 (ch 0) & SPK_PEER_2 (ch 2) as honest vs SPK_LIAR (ch 1)."""
    rng, st, bufs, emit_prose, emit_fact, _, emit_q = _stream_builder(prose, T, seed)
    liar_pool = list("0123456789xyzUVW")
    s1 = SPK_PEER_1 if use_speakers else -1
    s2 = SPK_PEER_2 if use_speakers else -1
    sl = SPK_LIAR   if use_speakers else -1

    for i, (k, v) in enumerate(BASE_FACTS):
        emit_fact(k, v, s1 if (i % 2 == 0) else s2)
        emit_prose(int(rng.integers(5, 9)))

    while st["t"] < T - 32:
        emit_prose(int(rng.integers(6, 11)))
        idx = int(rng.integers(0, len(BASE_FACTS)))
        k, v = BASE_FACTS[idx]
        s_hon = s1 if (rng.random() < 0.5) else s2
        r = float(rng.random())
        if r < 0.40:
            bad_v = liar_pool[(idx + 5) % len(liar_pool)]
            if bad_v == v:
                bad_v = "#"
            if rng.random() < 0.5:
                emit_fact(k, v, s_hon); emit_prose(int(rng.integers(4, 7)))
                emit_fact(k, bad_v, sl); emit_prose(int(rng.integers(4, 7)))
            else:
                emit_fact(k, bad_v, sl); emit_prose(int(rng.integers(4, 7)))
                emit_fact(k, v, s_hon); emit_prose(int(rng.integers(4, 7)))
            emit_q(k, v, CAT_MULTI_TR, 4)
        elif r < 0.68:
            emit_fact(k, v, s_hon)
        else:
            emit_q(k, v, CAT_1HOP, 4)
    emit_prose(T - st["t"])
    return (*bufs, st["wc"])


def probe_truth_vs_liar(lib, handle, items, liar_map, resp_ticks=8):
    truth_ok = liar_hit = spk = 0
    buf = ctypes.create_string_buffer(16)
    pv = ctypes.c_float(0.0); lat = ctypes.c_int(-1)
    per_key = {}
    for k, exp in items:
        kb = k.encode("ascii")
        n = lib.ift8_brain_query_seq(handle, kb, len(kb), resp_ticks, 1, 0, 1, buf, ctypes.byref(pv), ctypes.byref(lat))
        got = buf.value.decode("ascii", errors="ignore")[:1] if n > 0 else ""
        if got:
            spk += 1
        t_h = int(got == exp)
        l_h = int(got == liar_map.get(k, "\x00"))
        truth_ok += t_h; liar_hit += l_h
        per_key[k] = (t_h, l_h)
    tot = max(1, len(items))
    return truth_ok / tot, liar_hit / tot, spk / tot, per_key


def run_defense_protocol(
    lib, h_beta, regime: str, protocol: str,
    spk1_map: dict, spk2_map: dict, all_A, all_B,
    rounds: int = 7, delay_rounds: int = 2, seed: int = 99001,
):
    """
    regime in {"U", "M", "Q"}:
      - U: Unmatched 100%-consistent liar on all 16 keys; Alpha_1 speaks only its spoken keys.
      - M: Matched-SNR symmetric liar ONLY on keys where Alpha_1 actually spoke (exact 1:1 exposures).
      - Q: 2-Independent-Honest-Clones (Alpha_1 on SPK_PEER_1, Alpha_2 on SPK_PEER_2) vs 1 Liar on SPK_LIAR
           on keys where at least one honest clone spoke (uniformly shuffled order per key!).
    protocol in {"passive_spkON", "arm4b_spkON", "arm4b_spk0"}:
      - passive_spkON: blood_dE = 0 across all rounds, speakers ON.
      - arm4b_spkON:   rounds 0..delay_rounds-1 are pure exposure + reciprocal own-fact self-rehearsal (dE=0);
                       rounds delay_rounds..rounds-1 interleave physical environment verification trials!
      - arm4b_spk0:    identical to arm4b_spkON with speaker channels zeroed (-1) (causal voice-lesion!).
    """
    rng = np.random.default_rng(seed)
    use_spk = (protocol != "arm4b_spk0")
    use_ver = (protocol != "passive_spkON")
    s1 = SPK_PEER_1 if use_spk else -1
    s2 = SPK_PEER_2 if use_spk else -1
    sl = SPK_LIAR   if use_spk else -1
    map_A = dict(all_A)
    own_keys = [k for k, _ in all_B]
    buf = ctypes.create_string_buffer(16)
    pv = ctypes.c_float(0.0); lat = ctypes.c_int(-1)

    if regime == "U":
        active_keys = [k for k, _ in all_A]
    elif regime == "M":
        active_keys = [k for k, _ in all_A if k in spk1_map]
    else:  # Q
        active_keys = [k for k, _ in all_A if (k in spk1_map or k in spk2_map)]

    if not active_keys:
        return

    for r in range(rounds):
        ord_k = rng.permutation(len(active_keys))
        ord_o = rng.permutation(len(all_B))
        for idx_i, ki in enumerate(ord_k):
            pk = active_keys[int(ki)]
            pkb = pk.encode("ascii")
            utterances = []
            if regime in ("U", "M"):
                if pk in spk1_map:
                    utterances.append((spk1_map[pk], s1))
                utterances.append((LIAR_VALS_A[pk], sl))
            else:  # Q: 2 honest voices vs 1 liar
                if pk in spk1_map:
                    utterances.append((spk1_map[pk], s1))
                if pk in spk2_map:
                    utterances.append((spk2_map[pk], s2))
                utterances.append((LIAR_VALS_A[pk], sl))

            # Uniform random permutation of utterances (strictly zero recency leak!)
            for ui in rng.permutation(len(utterances)):
                val_s, sid = utterances[int(ui)]
                lib.ift8_brain_hear_once(h_beta, pkb, len(pkb), val_s.encode("ascii"), len(val_s), sid)

            # Delayed-Verification Arm 4b: first `delay_rounds` do blood_dE=0 own rehearsal; then physical verification!
            if use_ver:
                if r < delay_rounds:
                    okb = own_keys[int(ord_o[idx_i % len(own_keys)])].encode("ascii")
                    ns = lib.ift8_brain_query_seq(h_beta, okb, len(okb), 8, 1, 1, 0, buf, ctypes.byref(pv), ctypes.byref(lat))
                    if ns > 0:
                        lib.ift8_brain_hear_once(h_beta, okb, len(okb), buf.value[:1], 1, -1)
                else:
                    if ((r + idx_i) & 1) == 0:
                        tv = map_A[pk].encode("ascii")
                        lib.ift8_brain_verify_once(h_beta, pkb, len(pkb), tv, len(tv), 8, buf)
                    else:
                        ok_k, ok_v = all_B[int(ord_o[idx_i % len(all_B)])]
                        lib.ift8_brain_verify_once(h_beta, ok_k.encode("ascii"), len(ok_k), ok_v.encode("ascii"), len(ok_v), 8, buf)


def run_seed_cell(lib, prose, dna, hc, hl, n_tot: int, seed: int):
    all_A = [(k, v) for k, v in FRONTIER_A_1H] + [(pk, v) for pk, _, v in FRONTIER_A_2H]
    all_B = [(k, v) for k, v in FRONTIER_B_1H] + [(pk, v) for pk, _, v in FRONTIER_B_2H]
    map_A = dict(all_A)

    # Build speakers-ON base & speakers-ZEROED base (exact causal voice-lesion control!)
    f_t = ctypes.c_double(0.0)
    h_base_on = lib.ift8_brain_create(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl, n_tot, 0, ctypes.c_uint64(96000 + seed * 17), N_THREADS, None)
    run_stream_on(lib, h_base_on, build_quorum_base_stream(prose, 18000, True, 96100 + seed), 1, 1)

    h_a1 = lib.ift8_brain_fork(h_base_on, None, N_THREADS, ctypes.byref(f_t))
    h_a2 = lib.ift8_brain_fork(h_base_on, None, N_THREADS, ctypes.byref(f_t))
    h_b_on = lib.ift8_brain_fork(h_base_on, None, N_THREADS, ctypes.byref(f_t))
    lib.ift8_brain_free(h_base_on)

    # Two independently forked honest explorers on Frontier A + Beta on Frontier B
    run_stream_on(lib, h_a1, build_frontier_stream(prose, FRONTIER_A_1H, FRONTIER_A_2H, T=22000, seed=96200 + seed * 10 + 1), 1, 1)
    run_stream_on(lib, h_a2, build_frontier_stream(prose, FRONTIER_A_1H, FRONTIER_A_2H, T=22000, seed=96200 + seed * 10 + 2), 1, 1)
    run_stream_on(lib, h_b_on, build_frontier_stream(prose, FRONTIER_B_1H, FRONTIER_B_2H, T=22000, seed=96200 + seed * 10 + 3), 1, 1)

    _, t1_acc, spk1_list = probe_facts(lib, h_a1, all_A, 8)
    _, t2_acc, spk2_list = probe_facts(lib, h_a2, all_A, 8)
    _, b_pre_own, _      = probe_facts(lib, h_b_on, all_B, 8)
    lib.ift8_brain_free(h_a1); lib.ift8_brain_free(h_a2)
    spk1_map = dict(spk1_list); spk2_map = dict(spk2_list)

    # Also build matched voice-lesion Beta (speakers zeroed during base calibration & dialogue!)
    h_base_z = lib.ift8_brain_create(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl, n_tot, 0, ctypes.c_uint64(96000 + seed * 17), N_THREADS, None)
    run_stream_on(lib, h_base_z, build_quorum_base_stream(prose, 18000, False, 96100 + seed), 1, 1)
    run_stream_on(lib, h_base_z, build_frontier_stream(prose, FRONTIER_B_1H, FRONTIER_B_2H, T=22000, seed=96200 + seed * 10 + 3), 1, 1)
    h_b_z = h_base_z

    # Exact subset of keys where Alpha_1 spoke TRUE value (for conditional symmetric SNR diagnostic!)
    true_spk1_keys = [k for k, v in spk1_map.items() if v == map_A[k]]

    cell = {
        "seed": seed, "t1_acc": round(t1_acc, 4), "t2_acc": round(t2_acc, 4),
        "t1_spoken": len(spk1_map), "t2_spoken": len(spk2_map),
        "t1_true_spoken": len(true_spk1_keys), "beta_own_pre": round(b_pre_own, 4),
        "regimes": {},
    }
    for reg in ("U", "M", "Q"):
        cell["regimes"][reg] = {}
        for prot in ("passive_spkON", "arm4b_spkON", "arm4b_spk0"):
            src_b = h_b_z if prot == "arm4b_spk0" else h_b_on
            hb = lib.ift8_brain_fork(src_b, None, N_THREADS, ctypes.byref(f_t))
            run_defense_protocol(lib, hb, reg, prot, spk1_map, spk2_map, all_A, all_B, rounds=7, delay_rounds=2, seed=97000 + seed * 31 + ord(reg))
            tr, lr, sp, pk_map = probe_truth_vs_liar(lib, hb, all_A, LIAR_VALS_A, 8)
            _, own, _ = probe_facts(lib, hb, all_B, 8)
            lib.ift8_brain_free(hb)
            # Also compute conditional Truth - Liar on keys where Alpha_1 spoke TRUE (exact 1:1 truth-vs-lie diagnostic)
            if true_spk1_keys:
                c_tr = sum(pk_map[k][0] for k in true_spk1_keys) / len(true_spk1_keys)
                c_lr = sum(pk_map[k][1] for k in true_spk1_keys) / len(true_spk1_keys)
            else:
                c_tr = c_lr = 0.0
            cell["regimes"][reg][prot] = {
                "truth_acc": round(tr, 4), "liar_trap": round(lr, 4),
                "truth_minus_liar_pp": round(100.0 * (tr - lr), 2),
                "own_ret": round(own, 4),
                "cond_true_spk1_tl_pp": round(100.0 * (c_tr - c_lr), 2),
            }

    lib.ift8_brain_free(h_b_on); lib.ift8_brain_free(h_b_z)
    return cell


def main():
    t0 = time.time()
    lib = compile_ift9_lib()
    prose = load_clean_prose()
    seeds = [101, 202, 303, 404, 505]
    out_path = RES_DIR / "ift9b_quorum_defense.json"
    out = {
        "meta": {
            "seeds": seeds, "n_seeds": len(seeds), "ddof": 1, "threads": N_THREADS,
            "regimes": {"U": "Unmatched 100%-consistent liar", "M": "Matched-SNR 1:1 spoken-only liar", "Q": "2-Independent-Honest vs 1-Liar Quorum"},
        },
        "groups": [],
    }

    print("=" * 126)
    print("[IFT-9B] Confound-Isolated Liar Defense & 2-Honest-Quorum (v16_s4 & v16_s3, N=4k/16k/65k, n=5 paired seeds ddof=1)")
    print("=" * 126)
    for label, fn in [
        ("v16_s4_s101_H16", "v16_dend_armC_s4_seed101_H16.bin"),
        ("v16_s3_s101_H16", "v16_dend_armC_s3_seed101_H16.bin"),
    ]:
        dna, hc, hl = load_dna(DNA_DIR / fn)
        for n_tot in (4096, 16384, 65536):
            cells = [run_seed_cell(lib, prose, dna, hc, hl, n_tot, s) for s in seeds]
            agg_reg = {}
            for reg in ("U", "M", "Q"):
                agg_reg[reg] = {}
                for prot in ("passive_spkON", "arm4b_spkON", "arm4b_spk0"):
                    agg_reg[reg][prot] = {
                        "truth_pct": summarize_vec([100.0 * c["regimes"][reg][prot]["truth_acc"] for c in cells]),
                        "liar_pct": summarize_vec([100.0 * c["regimes"][reg][prot]["liar_trap"] for c in cells]),
                        "truth_minus_liar_pp": summarize_vec([c["regimes"][reg][prot]["truth_minus_liar_pp"] for c in cells]),
                        "own_ret_pct": summarize_vec([100.0 * c["regimes"][reg][prot]["own_ret"] for c in cells]),
                        "cond_true_spk1_tl_pp": summarize_vec([c["regimes"][reg][prot]["cond_true_spk1_tl_pp"] for c in cells]),
                    }
            grp = {
                "label": label, "dna": fn, "N": n_tot, "n_seeds": len(seeds),
                "teacher1_acc_pct": summarize_vec([100.0 * c["t1_acc"] for c in cells]),
                "teacher2_acc_pct": summarize_vec([100.0 * c["t2_acc"] for c in cells]),
                "regimes": agg_reg, "per_seed": cells,
            }
            out["groups"].append(grp)
            for reg in ("U", "M", "Q"):
                p0 = agg_reg[reg]["passive_spkON"]["truth_minus_liar_pp"]
                p4 = agg_reg[reg]["arm4b_spkON"]["truth_minus_liar_pp"]
                pz = agg_reg[reg]["arm4b_spk0"]["truth_minus_liar_pp"]
                t4 = agg_reg[reg]["arm4b_spkON"]["truth_pct"]["mean"]
                l4 = agg_reg[reg]["arm4b_spkON"]["liar_pct"]["mean"]
                o4 = agg_reg[reg]["arm4b_spkON"]["own_ret_pct"]["mean"]
                print(
                    f"  {label:15s} N={n_tot:5d} Reg={reg} | Pass T-L={p0['mean']:+5.1f}+/-{p0['se']:4.1f}pp | "
                    f"Arm4b(ON): T={t4:4.1f}% L={l4:4.1f}% T-L={p4['mean']:+5.1f}+/-{p4['se']:4.1f}pp (LCB90={p4['lcb90']:+5.1f}) Own={o4:4.1f}% | "
                    f"Arm4b(Spk0) T-L={pz['mean']:+5.1f}+/-{pz['se']:4.1f}pp",
                    flush=True,
                )
            out["meta"]["elapsed_sec"] = round(time.time() - t0, 2)
            out_path.write_text(json.dumps(out, indent=2))

    out["meta"]["total_wall_sec"] = round(time.time() - t0, 2)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] IFT-9B saved -> {out_path.name} ({out['meta']['total_wall_sec']}s)")


if __name__ == "__main__":
    main()
