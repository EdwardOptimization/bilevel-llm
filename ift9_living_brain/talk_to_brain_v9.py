#!/usr/bin/env python3
"""
Starship IFT-9 Interactive Cultural Ratchet & Quorum CLI (`talk_to_brain_v9.py`)
================================================================================
Reloads persistent pure StreamLM v16 Gen-3 cultural-ratchet `.brain` checkpoints
(`N = 16,384 int8`, strict single-pool `g_inh >= 0`) and supports:
  - Fresh disk reload audit across all 48 Gen-1..Gen-3 cumulative ASCII facts + unseen silence
  - Live `/ratchet` (fork base brain -> 2-generation disjoint exploration + Arm-3 blood_dE=0
    reciprocal rehearsal with 0 weight copy)
  - Live `/teach Key=Val` and direct printable-ASCII querying
"""
import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"

REPO_ROOT = Path(__file__).resolve().parents[1]
IFT9_DIR  = Path(__file__).resolve().parent
BRAIN_DIR = Path(os.environ.get("IFT9_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))

for p in (str(IFT9_DIR / "tests"), str(IFT9_DIR / "experiments")):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_gate0_ift9 import compile_ift9_lib, BrainInfo9
from run_ift9a_cultural_ratchet import GEN_FRONTIERS, BASE_FACTS_9


def query_brain(lib, h, key: str, resp_ticks: int = 8, max_chars: int = 1):
    kb = key.encode("ascii")
    buf = ctypes.create_string_buffer(16)
    pv = ctypes.c_float(0.0); lat = ctypes.c_int(-1)
    n = lib.ift8_brain_query_seq(h, kb, len(kb), resp_ticks, max_chars, 0, 1, buf, ctypes.byref(pv), ctypes.byref(lat))
    return buf.value.decode("ascii", errors="ignore")[:max_chars] if n > 0 else "", float(pv.value), int(lat.value)


def run_live_ratchet_demo(lib, h_base):
    """Live 2-generation Arm-3 blood_dE=0 reciprocal ratchet from reloaded disk brain (0 weight copy!)."""
    fa, fb = ctypes.c_double(0.0), ctypes.c_double(0.0)
    h_a = lib.ift8_brain_fork(h_base, None, 8, ctypes.byref(fa))
    h_b = lib.ift8_brain_fork(h_base, None, 8, ctypes.byref(fb))
    fork_ms = round(500.0 * (fa.value + fb.value), 2)

    g1_a = [("X1", "3"), ("X2", "7"), ("X3", "9")]
    g1_b = [("Y1", "m"), ("Y2", "p"), ("Y3", "r")]
    ru = ctypes.c_int(0); rbuf = ctypes.create_string_buffer(16); pv = ctypes.c_float(0.0)
    for k, v in g1_a:
        lib.ift8_brain_teach_seq(h_a, k.encode(), len(k), v.encode(), len(v), 12, ctypes.byref(ru), rbuf, ctypes.byref(pv))
    for k, v in g1_b:
        lib.ift8_brain_teach_seq(h_b, k.encode(), len(k), v.encode(), len(v), 12, ctypes.byref(ru), rbuf, ctypes.byref(pv))

    a_spk = [(k, query_brain(lib, h_a, k, 8, 1)[0]) for k, _ in g1_a]
    a_spk = [(k, s) for k, s in a_spk if s]
    b_spk = [(k, query_brain(lib, h_b, k, 8, 1)[0]) for k, _ in g1_b]
    b_spk = [(k, s) for k, s in b_spk if s]

    # Arm-3 strictly blood_dE = 0 reciprocal turn-taking rehearsal (0 food, 0 oracle, 0 weight copy!)
    buf = ctypes.create_string_buffer(16); lat = ctypes.c_int(-1)
    for _ in range(6):
        for i in range(max(len(a_spk), len(b_spk), 1)):
            if a_spk:
                ka, sa = a_spk[i % len(a_spk)]
                lib.ift8_brain_hear_once(h_b, ka.encode(), len(ka), sa.encode(), 1, 0)
            okb = g1_b[i % len(g1_b)][0].encode()
            if lib.ift8_brain_query_seq(h_b, okb, len(okb), 8, 1, 1, 0, buf, ctypes.byref(pv), ctypes.byref(lat)) > 0:
                lib.ift8_brain_hear_once(h_b, okb, len(okb), buf.value[:1], 1, -1)
            if b_spk:
                kb, sb = b_spk[i % len(b_spk)]
                lib.ift8_brain_hear_once(h_a, kb.encode(), len(kb), sb.encode(), 1, 0)
            oka = g1_a[i % len(g1_a)][0].encode()
            if lib.ift8_brain_query_seq(h_a, oka, len(oka), 8, 1, 1, 0, buf, ctypes.byref(pv), ctypes.byref(lat)) > 0:
                lib.ift8_brain_hear_once(h_a, oka, len(oka), buf.value[:1], 1, -1)

    post_a = {k: query_brain(lib, h_a, k, 8, 1)[0] for k, _ in (g1_a + g1_b)}
    post_b = {k: query_brain(lib, h_b, k, 8, 1)[0] for k, _ in (g1_a + g1_b)}
    lib.ift8_brain_free(h_a); lib.ift8_brain_free(h_b)
    return {
        "fork_ms": fork_ms, "alpha_spoken": a_spk, "beta_spoken": b_spk,
        "post_alpha": post_a, "post_beta": post_b,
        "alpha_ok": sum(post_a[k] == v for k, v in (g1_a + g1_b)),
        "beta_ok": sum(post_b[k] == v for k, v in (g1_a + g1_b)),
        "total": len(g1_a) + len(g1_b),
    }


def main():
    ap = argparse.ArgumentParser(description="Starship IFT-9 Pure v16 Cultural Ratchet Interactive CLI")
    ap.add_argument("--brain", default=str(BRAIN_DIR / "adult_ift9_v16_s4_gen3_ratchet_N16384.brain"))
    ap.add_argument("--base-brain", default=str(BRAIN_DIR / "adult_ift9_v16_s4_base_N16384.brain"))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--save-demo-json", default="")
    args = ap.parse_args()

    lib = compile_ift9_lib()
    h = lib.ift8_brain_load(args.brain.encode("utf-8"), 8)
    assert h, f"Could not load persistent brain: {args.brain}"
    info = BrainInfo9()
    lib.ift8_brain_info(h, ctypes.byref(info))
    print(f"[Loaded {Path(args.brain).name}] N={info.N_total:,} M={info.M_ports} H={info.H_c} g_inh={info.g_inh:.2f} (>=0) deep={100*info.deep_interior_frac:.1f}% tick={info.tick:,}")

    if args.demo:
        probe_sets = {
            "gen1_ancestral_16": GEN_FRONTIERS[0][0] + GEN_FRONTIERS[0][1],
            "gen2_inherited_16": GEN_FRONTIERS[1][0] + GEN_FRONTIERS[1][1],
            "gen3_current_16":   GEN_FRONTIERS[2][0] + GEN_FRONTIERS[2][1],
            "unseen_silence_6":  [("Z9", ""), ("Q7", ""), ("W8", ""), ("V6", ""), ("U4", ""), ("H9", "")],
        }
        reload_res = {}
        print("\n--- [1] Fresh Disk Reload Audit (Gen-3 Arm-3 Cultural Ratchet Survivor, N=16,384 int8) ---")
        tot_48_ok = 0
        for grp, pairs in probe_sets.items():
            ok = 0; rows = []
            for k, exp in pairs:
                got, pv, lat = query_brain(lib, h, k, 8, 1)
                hit = (got == exp)
                ok += int(hit)
                rows.append({"key": k, "expected": exp, "got": got, "peak_voc": round(pv, 3), "ok": hit})
            if grp.startswith("gen"):
                tot_48_ok += ok
            reload_res[grp] = {"ok": ok, "tot": len(pairs), "acc": round(ok / len(pairs), 4), "rows": rows}
            hits = "  ".join(f"{r['key']}->{r['got'] or '<sil>'}" for r in rows if r["ok"])
            print(f"  {grp:18s}: {ok:2d}/{len(pairs):2d} ({100*ok/len(pairs):5.1f}%) | hits: {hits or '(none)'}")
        print(f"  TOTAL Gen1..3 (/48): {tot_48_ok}/48 ({100*tot_48_ok/48:.1f}% vs 1.04% blind chance)")

        print("\n--- [2] Live `/ratchet` Peer Exchange (blood_dE=0, 0 Food, 0 Oracle, 0 Weight Copy) ---")
        hb = lib.ift8_brain_load(args.base_brain.encode("utf-8"), 8)
        assert hb, f"Could not load base brain: {args.base_brain}"
        lr = run_live_ratchet_demo(lib, hb)
        lib.ift8_brain_free(hb)
        print(f"  Fork latency: {lr['fork_ms']} ms | Alpha spoke: {lr['alpha_spoken']} | Beta spoke: {lr['beta_spoken']}")
        print(f"  Post-Ratchet Alpha: {lr['post_alpha']} ({lr['alpha_ok']}/{lr['total']}) | Beta: {lr['post_beta']} ({lr['beta_ok']}/{lr['total']})")

        out_obj = {
            "brain_file": Path(args.brain).name, "base_brain_file": Path(args.base_brain).name,
            "info": {"N": info.N_total, "M": info.M_ports, "H": info.H_c, "g_inh": round(float(info.g_inh), 4), "tick": int(info.tick)},
            "reload_probes": reload_res, "total_gen1_to_3_ok_of_48": tot_48_ok, "live_ratchet": lr,
        }
        if args.save_demo_json:
            Path(args.save_demo_json).write_text(json.dumps(out_obj, indent=2))
            print(f"\n[Saved demo transcript -> {Path(args.save_demo_json).name}]")
        lib.ift8_brain_free(h)
        return

    print("Interactive Pure-v16 Cultural Ratchet REPL. Commands: <Key>, /teach K=V, /ratchet, /quit")
    for line in sys.stdin:
        s = line.strip()
        if not s or s == "/quit":
            break
        if s.startswith("/teach ") and "=" in s:
            k, v = s[7:].strip().split("=", 1)
            ru = ctypes.c_int(0); rbuf = ctypes.create_string_buffer(16); pv = ctypes.c_float(0.0)
            ok = lib.ift8_brain_teach_seq(h, k.encode(), len(k), v.encode(), len(v), 12, ctypes.byref(ru), rbuf, ctypes.byref(pv))
            print(f"  [teach {k}={v}] ok={bool(ok)} rounds={ru.value} recall='{rbuf.value.decode()}' peak={pv.value:.2f}")
        elif s == "/ratchet":
            print(json.dumps(run_live_ratchet_demo(lib, h), indent=2))
        else:
            k = s[1:] if s.startswith("?") else s
            got, pv, lat = query_brain(lib, h, k, 8, 1)
            print(f"  ?{k} -> '{got or '<silence>'}' (peak_voc={pv:.3f}, lat={lat})")
    lib.ift8_brain_free(h)


if __name__ == "__main__":
    main()
