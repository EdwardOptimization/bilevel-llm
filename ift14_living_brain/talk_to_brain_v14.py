#!/usr/bin/env python3
"""
Starship IFT-14 Interactive & Demo CLI for Persistent De-Crutched StreamLM v50 (`2,588 B`, 37 floats) Brain.
Reloads saved adult N=16,384 `.brain` checkpoint(s) cold from disk, runs 20 honest L=1..4 & unseen-silence
probes, then tests live post-reload `/teach` + immediate recall without restarting!
"""
import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = os.environ.get("IFT14_THREADS", "16")

IFT14_DIR = Path(__file__).resolve().parent
REPO_ROOT = IFT14_DIR.parent
RES_DIR   = IFT14_DIR / "results"
BRAIN_DIR = Path(os.environ.get("IFT14_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))

if str(IFT14_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(IFT14_DIR / "tests"))

from test_gate0_ift14 import BrainInfo14, compile_ift14_lib

MODE_NAMES = {0: "MODE_V16", 1: "MODE_V23", 2: "MODE_V41", 3: "MODE_V48", 4: "MODE_V50"}


def bind_cli(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.ift14_brain_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ift14_brain_load.restype  = ctypes.c_void_p
    lib.ift14_brain_free.argtypes = [ctypes.c_void_p]
    lib.ift14_brain_free.restype  = None
    lib.ift14_brain_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(BrainInfo14)]
    lib.ift14_brain_info.restype  = ctypes.c_int
    lib.ift14_brain_teach.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.ift14_brain_teach.restype = ctypes.c_int
    lib.ift14_brain_query_seq.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.ift14_brain_query_seq.restype = ctypes.c_int
    return lib


def probe_one(lib, handle, key: str, resp_t: int, max_c: int):
    kb = key.encode("ascii")
    buf = ctypes.create_string_buffer(max_c + 4)
    pv = ctypes.c_float(0.0)
    lat = ctypes.c_int(-1)
    n = lib.ift14_brain_query_seq(handle, kb, len(kb), resp_t, max_c, buf, ctypes.byref(pv), ctypes.byref(lat))
    out = buf.raw[:n].decode("ascii", errors="replace")
    return out, round(float(pv.value), 4), int(lat.value)


def run_demo_one(lib, brain_path: Path, threads: int) -> dict:
    handle = lib.ift14_brain_load(str(brain_path).encode("utf-8"), threads)
    if not handle:
        raise RuntimeError(f"Failed to load persistent brain: {brain_path.name}")
    info = BrainInfo14()
    assert lib.ift14_brain_info(handle, ctypes.byref(info)) == 0
    meta = {
        "brain_file": brain_path.name,
        "N_total": int(info.N_total), "M_ports": int(info.M_ports),
        "U_dim": int(info.U_dim), "kernel_mode": MODE_NAMES.get(int(info.kernel_mode), str(info.kernel_mode)),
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
    print(f"=== Starship IFT-14 Persistent Brain Demo ({brain_path.name}) ===")
    print(
        f"  N={meta['N_total']:,} | M={meta['M_ports']} | mode={meta['kernel_mode']} | deep={100*meta['deep_interior_frac']:.1f}% "
        f"| g_inh={meta['g_inh']:.3f} | w127={meta['w_sat_127_pct']:.4f}% | tick={meta['tick']:,}"
    )
    transcript = []
    n_pass = 0
    for cat, key, exp in probes:
        resp_t = 4 if cat in ("L1", "Unk") else (8 if cat == "L2" else (10 if cat == "L3" else 12))
        max_c  = 1 if cat in ("L1", "Unk") else (2 if cat == "L2" else (3 if cat == "L3" else 4))
        out, pv, lat = probe_one(lib, handle, key, resp_t, max_c)
        ok = (out == exp)
        if ok:
            n_pass += 1
        transcript.append({
            "category": cat, "key": key, "expected": exp, "spoken": out,
            "exact_match": ok, "peak_chord": pv, "first_tick": lat,
        })
        print(f"  [{cat:3s}] ?{key:4s} -> {out!r:8s} (exp={exp!r:6s}) [{'PASS' if ok else 'MISS'}] chord={pv:.2f} lat={lat}")
    print(f"  Cold-reload exact matches: {n_pass}/{len(probes)}")

    # Live post-reload /teach test on 4 novel unseen single-char facts
    live_facts = [("Xe", "9"), ("Kr", "K"), ("Ne", "N"), ("Ar", "A")]
    teach_transcript = []
    teach_pass = 0
    for k, v in live_facts:
        pre_out, pre_pv, _ = probe_one(lib, handle, k, 4, 1)
        rc = lib.ift14_brain_teach(handle, k.encode("ascii"), len(k), v.encode("ascii"), len(v), 12)
        assert rc == 0
        post_out, post_pv, post_lat = probe_one(lib, handle, k, 4, 1)
        ok = (post_out == v)
        if ok:
            teach_pass += 1
        teach_transcript.append({
            "key": k, "taught_val": v, "pre_spoken": pre_out, "post_spoken": post_out,
            "exact_match": ok, "pre_chord": pre_pv, "post_chord": post_pv, "first_tick": post_lat,
        })
        print(f"  [/teach] {k} -> {v} | pre={pre_out!r:4s} -> post={post_out!r:4s} [{'PASS' if ok else 'MISS'}] chord={post_pv:.2f}")
    print(f"  Live /teach exact matches: {teach_pass}/{len(live_facts)}")

    lib.ift14_brain_free(handle)
    return {
        "brain_info": meta,
        "exact_matches": n_pass,
        "total_probes": len(probes),
        "transcript": transcript,
        "live_teach_matches": teach_pass,
        "live_teach_total": len(live_facts),
        "live_teach_transcript": teach_transcript,
    }


def main():
    ap = argparse.ArgumentParser(description="Starship IFT-14 Persistent Brain CLI")
    ap.add_argument("--brain", type=str, nargs="+", default=[str(BRAIN_DIR / "adult_ift14_v50_s1_seed202_N16384.brain")])
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "16")))
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    lib = bind_cli(compile_ift14_lib())
    if args.demo:
        results = {}
        for bp in args.brain:
            p = Path(bp)
            results[p.name] = run_demo_one(lib, p, args.threads)
        out_obj = results[Path(args.brain[0]).name] if len(args.brain) == 1 else {"brains": results}
        out_path = RES_DIR / "ift14_demo_transcript.json"
        out_path.write_text(json.dumps(out_obj, indent=2) + "\n")
        print(f"Saved transcript: {out_path.name}")
    else:
        print("Use --demo to run the non-interactive IFT-14 cold-reload + /teach transcript.")


if __name__ == "__main__":
    main()
