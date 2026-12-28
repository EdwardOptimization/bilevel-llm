#!/usr/bin/env python3
"""
Starship IFT-10 Interactive & Demo CLI for Persistent Vector-Soma (`U_DIM=4`) Adult ASCII-96 Brain.
Loads `adult_ift10_v22_ascii96_N16384.brain` (auto-detecting U_DIM in {1, 4} from disk header)
and probes L=1..4 ASCII words, distractor-bridged working-memory queries (d=0, 4, 8), and unseen silence.
"""
import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "8")

IFT10_DIR = Path(__file__).resolve().parent
REPO_ROOT = IFT10_DIR.parent
RES_DIR   = IFT10_DIR / "results"
BRAIN_DIR = Path(os.environ.get("IFT10_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))

if str(IFT10_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(IFT10_DIR / "tests"))

from test_gate0_ift10 import BrainInfo10, compile_ift10_lib


def bind_cli(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.ift10_brain_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ift10_brain_load.restype  = ctypes.c_void_p
    lib.ift10_brain_free.argtypes = [ctypes.c_void_p]
    lib.ift10_brain_free.restype  = None
    lib.ift10_brain_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(BrainInfo10)]
    lib.ift10_brain_info.restype  = ctypes.c_int
    lib.ift10_brain_query_seq.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.ift10_brain_query_seq.restype = ctypes.c_int
    return lib


def query_brain(lib, handle, key: str, distractor: str = "", resp_ticks: int = 12, max_chars: int = 4):
    kb = key.encode("ascii")
    db = distractor.encode("ascii") if distractor else b""
    buf = ctypes.create_string_buffer(max_chars + 4)
    pv = ctypes.c_float(0.0)
    lat = ctypes.c_int(-1)
    n = lib.ift10_brain_query_seq(
        handle, kb, len(kb), len(db), db if db else None,
        resp_ticks, max_chars, buf, ctypes.byref(pv), ctypes.byref(lat),
    )
    out = buf.raw[:n].decode("ascii", errors="replace")
    return out, round(float(pv.value), 4), int(lat.value)


def run_demo(brain_path: Path, threads: int):
    lib = bind_cli(compile_ift10_lib())
    handle = lib.ift10_brain_load(str(brain_path).encode("utf-8"), threads)
    if not handle:
        raise RuntimeError(f"Failed to load persistent brain: {brain_path.name}")

    info = BrainInfo10()
    rc = lib.ift10_brain_info(handle, ctypes.byref(info))
    assert rc == 0

    meta = {
        "brain_file": brain_path.name,
        "N_total": int(info.N_total),
        "M_ports": int(info.M_ports),
        "U_dim": int(info.U_dim),
        "H_c": int(info.H_c),
        "H_l": int(info.H_l),
        "n_deep_cells": int(info.n_deep_cells),
        "deep_interior_frac": round(float(info.deep_interior_frac), 4),
        "g_inh": round(float(info.g_inh), 4),
        "w_sat_127_pct": round(float(info.w_sat_127_pct), 4),
        "w_nonzero_pct": round(float(info.w_nonzero_pct), 4),
        "s2_consol_pct": round(float(info.s2_consol_pct), 4),
        "tick": int(info.tick),
    }

    probes = [
        ("L1", "H",    "1",    ""),
        ("L1", "C",    "6",    ""),
        ("L1", "2+3",  "5",    ""),
        ("L2", "Na",   "So",   ""),
        ("L2", "7+8",  "15",   ""),
        ("L3", "Sn",   "Tin",  ""),
        ("L3", "16*7", "112",  ""),
        ("L4", "Au",   "Gold", ""),
        ("L4", "Ag",   "Silv", ""),
        ("L4", "Fe",   "Iron", ""),
        ("L4", "Pb",   "Lead", ""),
        ("L4", "Zn",   "Zinc", ""),
        ("L4", "NaCl", "Salt", ""),
        ("L4", "H2O",  "Aqua", ""),
        ("Dist4", "H",   "1",  " the"),
        ("Dist8", "H",   "1",  " in the "),
        ("Dist4", "Au",  "Gold", " and"),
        ("Unk",   "Qx",  "",   ""),
        ("Unk",   "Vz",  "",   ""),
        ("Unk",   "9*9", "",   ""),
    ]

    transcript = []
    print(f"=== Starship IFT-10 Persistent Brain Demo ({brain_path.name}) ===")
    print(f"  N={meta['N_total']:,} | M={meta['M_ports']} | U_dim={meta['U_dim']} | H={meta['H_c']} "
          f"| deep={100*meta['deep_interior_frac']:.1f}% | g_inh={meta['g_inh']:.3f} "
          f"| w127={meta['w_sat_127_pct']:.3f}% | tick={meta['tick']:,}")
    for cat, key, expected, dist in probes:
        resp_t = 4 if cat in ("L1", "Unk") else (8 if cat == "L2" else (10 if cat == "L3" else 12))
        max_c  = 1 if cat in ("L1", "Unk") else (2 if cat == "L2" else (3 if cat == "L3" else 4))
        out, pv, lat = query_brain(lib, handle, key, distractor=dist, resp_ticks=resp_t, max_chars=max_c)
        ok = (out == expected)
        row = {
            "category": cat, "key": key, "distractor": dist, "expected": expected,
            "spoken": out, "exact_match": ok, "peak_voc": pv, "first_tick": lat,
        }
        transcript.append(row)
        tag = "PASS" if ok else "MISS"
        dshow = f" + dist={dist!r}" if dist else ""
        print(f"  [{cat:5s}] ?{key}{dshow} -> {out!r:8s} (exp={expected!r:6s}) [{tag}] pv={pv:.2f} lat={lat}")

    lib.ift10_brain_free(handle)

    out_obj = {"brain_info": meta, "transcript": transcript}
    out_path = RES_DIR / "ift10_demo_transcript.json"
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"\nSaved transcript: {out_path.name}")
    return out_obj


def run_repl(brain_path: Path, threads: int):
    lib = bind_cli(compile_ift10_lib())
    handle = lib.ift10_brain_load(str(brain_path).encode("utf-8"), threads)
    if not handle:
        raise RuntimeError(f"Failed to load persistent brain: {brain_path.name}")
    info = BrainInfo10()
    lib.ift10_brain_info(handle, ctypes.byref(info))
    print(f"Loaded {brain_path.name} (N={info.N_total:,}, M={info.M_ports}, U_dim={info.U_dim}, tick={info.tick:,})")
    print("Type a key (e.g. `Au`, `Fe`, `7+8`, or `H | the` for distractor), or `/quit` to exit.")
    try:
        while True:
            line = input("? ").strip()
            if not line or line in ("/quit", "/exit"):
                break
            if "|" in line:
                k, d = line.split("|", 1)
                k, d = k.strip(), d
            else:
                k, d = line, ""
            out, pv, lat = query_brain(lib, handle, k, distractor=d, resp_ticks=12, max_chars=4)
            print(f"  brain -> {out!r} (peak_voc={pv:.2f}, first_tick={lat})")
    except EOFError:
        pass
    finally:
        lib.ift10_brain_free(handle)


def main():
    ap = argparse.ArgumentParser(description="Starship IFT-10 Persistent Vector-Soma Brain CLI")
    ap.add_argument("--brain", type=str, default=str(BRAIN_DIR / "adult_ift10_v22_ascii96_N16384.brain"))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "8")))
    ap.add_argument("--demo", action="store_true", help="Run non-interactive honest demo transcript")
    args = ap.parse_args()
    bp = Path(args.brain)
    if args.demo:
        run_demo(bp, args.threads)
    else:
        run_repl(bp, args.threads)


if __name__ == "__main__":
    main()
