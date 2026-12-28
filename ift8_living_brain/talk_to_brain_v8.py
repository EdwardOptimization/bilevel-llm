#!/usr/bin/env python3
"""
Starship IFT-8 Interactive Adult Brain CLI (`talk_to_brain_v8.py`)
==================================================================
Reloads persistent pure StreamLM v16 adult `.brain` checkpoints (`N=16,384 int8`,
strict single-pool `g_inh >= 0`) and supports:
  - Direct printable-ASCII queries (`?Key` or `Key`)
  - Live `/teach Key=Val` (consequence-grounded learning)
  - Live `/socratic` (fork persistent adult brain into Clone-A & Clone-B, teach
    disjoint novel facts to each, then run live Arm-4 Consequence-Grounded Socratic
    peer dialogue with ZERO weight copying and verify cumulative A U B recall!)
"""
import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "10"

REPO_ROOT = Path(__file__).resolve().parents[1]
IFT8_DIR  = Path(__file__).resolve().parent
BRAIN_DIR = Path(os.environ.get("IFT8_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))

if str(IFT8_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(IFT8_DIR / "tests"))

from test_gate0_ift8 import compile_ift8_lib, BrainInfo8


def query_brain(lib, h, key: str, resp_ticks: int = 8, max_chars: int = 1):
    kb = key.encode("ascii")
    buf = ctypes.create_string_buffer(16)
    pv = ctypes.c_float(0.0); lat = ctypes.c_int(-1)
    n = lib.ift8_brain_query_seq(h, kb, len(kb), resp_ticks, max_chars, 0, 1, buf, ctypes.byref(pv), ctypes.byref(lat))
    return buf.value.decode("ascii", errors="ignore")[:max_chars] if n > 0 else "", float(pv.value), int(lat.value)


def run_live_socratic(lib, h_base, items_a, items_b, rounds: int = 8):
    fa, fb = ctypes.c_double(0.0), ctypes.c_double(0.0)
    h_a = lib.ift8_brain_fork(h_base, None, 10, ctypes.byref(fa))
    h_b = lib.ift8_brain_fork(h_base, None, 10, ctypes.byref(fb))
    fork_ms = round(500.0 * (fa.value + fb.value), 2)

    # Disjoint frontier teaching to Clone-A & Clone-B
    ru = ctypes.c_int(0); rbuf = ctypes.create_string_buffer(16); pv = ctypes.c_float(0.0)
    for k, v in items_a:
        lib.ift8_brain_teach_seq(h_a, k.encode(), len(k), v.encode(), len(v), 12, ctypes.byref(ru), rbuf, ctypes.byref(pv))
    for k, v in items_b:
        lib.ift8_brain_teach_seq(h_b, k.encode(), len(k), v.encode(), len(v), 12, ctypes.byref(ru), rbuf, ctypes.byref(pv))

    # Capture each clone's ACTUAL spoken discoveries (ZERO oracle substitution!)
    a_spoken = [(k, query_brain(lib, h_a, k, 8, 1)[0]) for k, _ in items_a]
    a_spoken = [(k, s) for k, s in a_spoken if s]
    b_spoken = [(k, query_brain(lib, h_b, k, 8, 1)[0]) for k, _ in items_b]
    b_spoken = [(k, s) for k, s in b_spoken if s]

    pre_b_on_a = {k: query_brain(lib, h_b, k, 8, 1)[0] for k, _ in items_a}
    pre_b_on_b = {k: query_brain(lib, h_b, k, 8, 1)[0] for k, _ in items_b}

    # Live Arm-4 Consequence-Grounded Socratic Turn-Taking Dialogue (0 Weight Copy!)
    map_a = dict(items_a); map_b = dict(items_b)
    vbuf = ctypes.create_string_buffer(16)
    for r in range(rounds):
        for i in range(max(len(a_spoken), len(b_spoken))):
            if a_spoken:
                ka, sa = a_spoken[i % len(a_spoken)]
                lib.ift8_brain_hear_once(h_b, ka.encode(), len(ka), sa.encode(), len(sa), 0)
                if ((r + i) & 1) == 0:
                    lib.ift8_brain_verify_once(h_b, ka.encode(), len(ka), map_a[ka].encode(), 1, 8, vbuf)
                elif items_b:
                    kb_o, vb_o = items_b[i % len(items_b)]
                    lib.ift8_brain_verify_once(h_b, kb_o.encode(), len(kb_o), vb_o.encode(), 1, 8, vbuf)
            if b_spoken:
                kb, sb = b_spoken[i % len(b_spoken)]
                lib.ift8_brain_hear_once(h_a, kb.encode(), len(kb), sb.encode(), len(sb), 0)
                if ((r + i) & 1) == 0:
                    lib.ift8_brain_verify_once(h_a, kb.encode(), len(kb), map_b[kb].encode(), 1, 8, vbuf)
                elif items_a:
                    ka_o, va_o = items_a[i % len(items_a)]
                    lib.ift8_brain_verify_once(h_a, ka_o.encode(), len(ka_o), va_o.encode(), 1, 8, vbuf)

    post_b_on_a = {k: query_brain(lib, h_b, k, 8, 1)[0] for k, _ in items_a}
    post_b_on_b = {k: query_brain(lib, h_b, k, 8, 1)[0] for k, _ in items_b}
    post_a_on_b = {k: query_brain(lib, h_a, k, 8, 1)[0] for k, _ in items_b}
    post_a_on_a = {k: query_brain(lib, h_a, k, 8, 1)[0] for k, _ in items_a}

    lib.ift8_brain_free(h_a); lib.ift8_brain_free(h_b)
    return {
        "fork_ms": fork_ms,
        "alpha_spoken": a_spoken, "beta_spoken": b_spoken,
        "pre_beta_on_A": pre_b_on_a, "pre_beta_on_B": pre_b_on_b,
        "post_beta_on_A": post_b_on_a, "post_beta_on_B": post_b_on_b,
        "post_alpha_on_B": post_a_on_b, "post_alpha_on_A": post_a_on_a,
        "beta_aub_ok": sum(post_b_on_a[k] == v for k, v in items_a) + sum(post_b_on_b[k] == v for k, v in items_b),
        "alpha_aub_ok": sum(post_a_on_b[k] == v for k, v in items_b) + sum(post_a_on_a[k] == v for k, v in items_a),
        "aub_total": len(items_a) + len(items_b),
    }


def main():
    ap = argparse.ArgumentParser(description="Starship IFT-8 Pure v16 Interactive Socratic Living Brain CLI")
    ap.add_argument("--brain", default=str(BRAIN_DIR / "adult_ift8_v16_s3_s101_H16_arm4_beta_N16384.brain"))
    ap.add_argument("--base-brain", default=str(BRAIN_DIR / "adult_ift8_v16_s3_s101_H16_base_N16384.brain"))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--save-demo-json", default="")
    args = ap.parse_args()

    lib = compile_ift8_lib()
    h = lib.ift8_brain_load(args.brain.encode("utf-8"), 10)
    if not h:
        raise FileNotFoundError(f"Could not load persistent brain: {args.brain}")
    info = BrainInfo8()
    lib.ift8_brain_info(h, ctypes.byref(info))
    print(f"[Loaded {Path(args.brain).name}] N={info.N_total:,} M={info.M_ports} H={info.H_c} g_inh={info.g_inh:.2f} (>=0) deep={100*info.deep_interior_frac:.1f}% tick={info.tick:,}")

    if args.demo:
        # 1. Reload verification on persisted Arm-4 Beta across ALL 16 Frontier-A + 16 Frontier-B + 8 K0 + 6 Unseen!
        probe_sets = {
            "peer_taught_A": [
                ("A0", "1"), ("A1", "2"), ("A2", "3"), ("A3", "4"),
                ("A4", "5"), ("A5", "6"), ("A6", "7"), ("A7", "8"),
                ("A8", "9"), ("A9", "a"), ("C0", "b"), ("C1", "c"),
                ("PA", "1"), ("PB", "2"), ("PC", "3"), ("PD", "4"),
            ],
            "own_frontier_B": [
                ("B0", "d"), ("B1", "e"), ("B2", "f"), ("B3", "g"),
                ("B4", "h"), ("B5", "j"), ("B6", "k"), ("B7", "m"),
                ("B8", "n"), ("B9", "p"), ("D0", "q"), ("D1", "r"),
                ("QA", "d"), ("QB", "e"), ("QC", "f"), ("QD", "g"),
            ],
            "shared_base_K0": [("K0", "A"), ("K1", "B"), ("K2", "C"), ("K3", "D"), ("K4", "E"), ("K5", "F"), ("K6", "G"), ("K7", "H")],
            "unseen_silence": [("Z9", ""), ("Q7", ""), ("W8", ""), ("Y5", ""), ("V6", ""), ("U4", "")],
        }
        reload_res = {}
        print("\n--- [1] Fresh Disk Reload Verification (Full 16A + 16B + 8 K0 + 6 Unseen, N=16,384 int8) ---")
        for grp, pairs in probe_sets.items():
            ok = 0
            rows = []
            for k, exp in pairs:
                got, pv, lat = query_brain(lib, h, k, 8, 1)
                hit = (got == exp)
                ok += int(hit)
                rows.append({"key": k, "expected": exp, "got": got, "peak_voc": round(pv, 3), "ok": hit})
            reload_res[grp] = {"ok": ok, "tot": len(pairs), "acc": round(ok / len(pairs), 4), "rows": rows}
            hits_str = "  ".join(f"{r['key']}->{r['got'] or '<sil>'}" for r in rows if r["ok"])
            print(f"  {grp:16s}: {ok:2d}/{len(pairs):2d} ({100*ok/len(pairs):5.1f}%) | hits: {hits_str or '(none)'}")

        # 2. Live /socratic peer dialogue from reloaded adult base brain!
        print("\n--- [2] Live `/socratic` Peer-to-Peer Dialogue (Fork + Disjoint Explore + Arm-4 Socratic Exchange, 0 Weight Copy) ---")
        hb = lib.ift8_brain_load(args.base_brain.encode("utf-8"), 10)
        assert hb, f"Could not load base brain: {args.base_brain}"
        live_a = [("X1", "5"), ("X2", "8"), ("X3", "3")]
        live_b = [("Y1", "m"), ("Y2", "p"), ("Y3", "r")]
        soc = run_live_socratic(lib, hb, live_a, live_b, rounds=8)
        lib.ift8_brain_free(hb)
        print(f"  Fork latency: {soc['fork_ms']} ms | Alpha spoke: {soc['alpha_spoken']} | Beta spoke: {soc['beta_spoken']}")
        print(f"  Beta pre-dialogue  on A: {soc['pre_beta_on_A']} | on B: {soc['pre_beta_on_B']}")
        print(f"  Beta post-Socratic on A: {soc['post_beta_on_A']} | on B: {soc['post_beta_on_B']}  (A U B = {soc['beta_aub_ok']}/{soc['aub_total']})")
        print(f"  Alpha post-Socratic on B: {soc['post_alpha_on_B']} | on A: {soc['post_alpha_on_A']} (A U B = {soc['alpha_aub_ok']}/{soc['aub_total']})")

        out_obj = {
            "brain_file": Path(args.brain).name,
            "base_brain_file": Path(args.base_brain).name,
            "info": {"N": info.N_total, "M": info.M_ports, "H": info.H_c, "g_inh": round(float(info.g_inh), 4), "tick": int(info.tick)},
            "reload_probes": reload_res,
            "live_socratic": soc,
        }
        if args.save_demo_json:
            Path(args.save_demo_json).write_text(json.dumps(out_obj, indent=2))
            print(f"\n[Saved demo transcript -> {Path(args.save_demo_json).name}]")
        lib.ift8_brain_free(h)
        return

    print("Interactive Pure-v16 Adult Brain REPL. Commands: <Key>, /teach K=V, /socratic, /quit")
    for line in sys.stdin:
        s = line.strip()
        if not s or s == "/quit":
            break
        if s.startswith("/teach ") and "=" in s:
            kv = s[7:].strip()
            k, v = kv.split("=", 1)
            ru = ctypes.c_int(0); rbuf = ctypes.create_string_buffer(16); pv = ctypes.c_float(0.0)
            ok = lib.ift8_brain_teach_seq(h, k.encode(), len(k), v.encode(), len(v), 12, ctypes.byref(ru), rbuf, ctypes.byref(pv))
            print(f"  [teach {k}={v}] ok={bool(ok)} rounds={ru.value} recall='{rbuf.value.decode()}' peak={pv.value:.2f}")
        elif s == "/socratic":
            res = run_live_socratic(lib, h, [("X1", "5"), ("X2", "8")], [("Y1", "m"), ("Y2", "p")], rounds=6)
            print(json.dumps(res, indent=2))
        else:
            k = s[1:] if s.startswith("?") else s
            got, pv, lat = query_brain(lib, h, k, 8, 1)
            print(f"  ?{k} -> '{got or '<silence>'}' (peak_voc={pv:.3f}, lat={lat})")
    lib.ift8_brain_free(h)


if __name__ == "__main__":
    main()
