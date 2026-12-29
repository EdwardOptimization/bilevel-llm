#!/usr/bin/env python3
"""
Starship IFT-13 Interactive & Demo CLI for Persistent Unified-Current StreamLM v41 (`2,520 B`, 0 argmax, 0 speak_th) Brain.
Reloads `adult_ift13_v41_ascii96_N16384.brain` cold from disk and runs honest L=1..4 & unseen-silence probes.
"""
import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "16")

IFT13_DIR = Path(__file__).resolve().parent
REPO_ROOT = IFT13_DIR.parent
RES_DIR   = IFT13_DIR / "results"
BRAIN_DIR = Path(os.environ.get("IFT13_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))

if str(IFT13_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(IFT13_DIR / "tests"))

from test_gate0_ift13 import BrainInfo13, compile_ift13_lib


def bind_cli(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.ift13_brain_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ift13_brain_load.restype  = ctypes.c_void_p
    lib.ift13_brain_free.argtypes = [ctypes.c_void_p]
    lib.ift13_brain_free.restype  = None
    lib.ift13_brain_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(BrainInfo13)]
    lib.ift13_brain_info.restype  = ctypes.c_int
    lib.ift13_brain_query_seq.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.ift13_brain_query_seq.restype = ctypes.c_int
    return lib


def run_demo(brain_path: Path, threads: int):
    lib = bind_cli(compile_ift13_lib())
    handle = lib.ift13_brain_load(str(brain_path).encode("utf-8"), threads)
    if not handle:
        raise RuntimeError(f"Failed to load persistent brain: {brain_path.name}")
    info = BrainInfo13()
    assert lib.ift13_brain_info(handle, ctypes.byref(info)) == 0
    meta = {
        "brain_file": brain_path.name,
        "N_total": int(info.N_total), "M_ports": int(info.M_ports),
        "U_dim": int(info.U_dim), "unified_v41": int(info.unified_v41),
        "H_c": int(info.H_c), "H_l": int(info.H_l),
        "deep_interior_frac": round(float(info.deep_interior_frac), 4),
        "g_inh": round(float(info.g_inh), 4),
        "w_sat_127_pct": round(float(info.w_sat_127_pct), 4),
        "s2_consol_pct": round(float(info.s2_consol_pct), 4),
        "tick": int(info.tick),
    }
    probes = [
        ("L1", "H",    "1"),    ("L1", "C",    "6"),   ("L1", "O",    "8"), ("L1", "2+3", "5"),
        ("L2", "Na",   "So"),   ("L2", "7+8",  "15"),  ("L2", "6+7",  "13"),
        ("L3", "Sn",   "Tin"),  ("L3", "Mg",   "Mag"), ("L3", "16*7", "112"),
        ("L4", "Au",   "Gold"), ("L4", "Ag",   "Silv"),("L4", "Fe",   "Iron"),
        ("L4", "Pb",   "Lead"), ("L4", "Zn",   "Zinc"),("L4", "NaCl", "Salt"), ("L4", "H2O", "Aqua"),
        ("Unk","Qx",   ""),     ("Unk","Vz",   ""),    ("Unk","9*9",  ""),
    ]
    print(f"=== Starship IFT-13 Persistent Unified-Current Brain Demo ({brain_path.name}) ===")
    print(f"  N={meta['N_total']:,} | M={meta['M_ports']} | U_dim={meta['U_dim']} | unified={meta['unified_v41']} | deep={100*meta['deep_interior_frac']:.1f}% | g_inh={meta['g_inh']:.3f} | w127={meta['w_sat_127_pct']:.3f}% | tick={meta['tick']:,}")
    transcript = []
    n_pass = 0
    for cat, key, exp in probes:
        resp_t = 4 if cat in ("L1", "Unk") else (8 if cat == "L2" else (10 if cat == "L3" else 12))
        max_c  = 1 if cat in ("L1", "Unk") else (2 if cat == "L2" else (3 if cat == "L3" else 4))
        kb = key.encode("ascii")
        buf = ctypes.create_string_buffer(max_c + 4)
        pv = ctypes.c_float(0.0); lat = ctypes.c_int(-1)
        n = lib.ift13_brain_query_seq(handle, kb, len(kb), resp_t, max_c, buf, ctypes.byref(pv), ctypes.byref(lat))
        out = buf.raw[:n].decode("ascii", errors="replace")
        ok = (out == exp)
        if ok: n_pass += 1
        transcript.append({
            "category": cat, "key": key, "expected": exp, "spoken": out,
            "exact_match": ok, "peak_chord": round(float(pv.value), 4), "first_tick": int(lat.value),
        })
        print(f"  [{cat:3s}] ?{key:4s} -> {out!r:8s} (exp={exp!r:6s}) [{'PASS' if ok else 'MISS'}] chord={pv.value:.2f} lat={lat.value}")
    print(f"  Cold-reload exact matches: {n_pass}/{len(probes)}")
    lib.ift13_brain_free(handle)
    out_obj = {"brain_info": meta, "exact_matches": n_pass, "total_probes": len(probes), "transcript": transcript}
    out_path = RES_DIR / "ift13_demo_transcript.json"
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"Saved transcript: {out_path.name}")
    return out_obj


def main():
    ap = argparse.ArgumentParser(description="Starship IFT-13 Persistent Unified-Current Brain CLI")
    ap.add_argument("--brain", type=str, default=str(BRAIN_DIR / "adult_ift13_v41_ascii96_N16384.brain"))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "16")))
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if args.demo:
        run_demo(Path(args.brain), args.threads)
    else:
        print("Use --demo to run the non-interactive IFT-13 cold-reload transcript.")


if __name__ == "__main__":
    main()
