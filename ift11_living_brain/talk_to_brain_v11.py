#!/usr/bin/env python3
"""
Starship IFT-11 Interactive & Demo CLI (`--pure-cochlea` mode: allow_listening_motor_clamp = 0).
Reloads `adult_ift11_pure_cochlea_M8_N16384.brain` (with its birth motor permutation pi in S_M),
verifies max_abs_listen_motor_clamp == 0.0, and queries learned facts strictly via OFF_COCH ears.
"""
import argparse
import ctypes
import json
import os
import sys
from pathlib import Path
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "8")

IFT11_DIR = Path(__file__).resolve().parent
REPO_ROOT = IFT11_DIR.parent
RES_DIR   = IFT11_DIR / "results"
BRAIN_DIR = Path(os.environ.get("IFT11_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))

if str(IFT11_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(IFT11_DIR / "tests"))

from test_gate0_ift11 import BrainInfo11, compile_ift11_lib

ACT8 = "@#$%&*+="


def bind_cli(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.ift11_brain_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ift11_brain_load.restype  = ctypes.c_void_p
    lib.ift11_brain_free.argtypes = [ctypes.c_void_p]
    lib.ift11_brain_free.restype  = None
    lib.ift11_brain_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(BrainInfo11)]
    lib.ift11_brain_info.restype  = ctypes.c_int
    lib.ift11_brain_query_pure_cochlea.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double),
    ]
    lib.ift11_brain_query_pure_cochlea.restype = ctypes.c_int
    return lib


def run_demo(brain_path: Path, threads: int, pure_cochlea: bool):
    assert pure_cochlea, "IFT-11 demo runs strictly in --pure-cochlea (allow_listening_motor_clamp=0) mode."
    lib = bind_cli(compile_ift11_lib())
    handle = lib.ift11_brain_load(str(brain_path).encode("utf-8"), threads)
    if not handle:
        raise RuntimeError(f"Failed to load persistent brain: {brain_path.name}")

    info = BrainInfo11()
    assert lib.ift11_brain_info(handle, ctypes.byref(info)) == 0

    b11_path = RES_DIR / "ift11b_pure_cochlea_echo.json"
    pi_list = list(range(int(info.M_ports)))
    if b11_path.exists():
        b11 = json.loads(b11_path.read_text())
        sdb = b11.get("saved_demo_brain") or {}
        if sdb.get("pi_motor_to_sym") and len(sdb["pi_motor_to_sym"]) == int(info.M_ports):
            pi_list = list(sdb["pi_motor_to_sym"])
    pi_arr = np.ascontiguousarray(np.array(pi_list, dtype=np.int32))

    meta = {
        "brain_file": brain_path.name,
        "pure_cochlea_mode": True,
        "allow_listening_motor_clamp": 0,
        "N_total": int(info.N_total), "M_ports": int(info.M_ports), "U_dim": int(info.U_dim),
        "H_c": int(info.H_c), "H_l": int(info.H_l),
        "deep_interior_frac": round(float(info.deep_interior_frac), 4),
        "g_inh": round(float(info.g_inh), 4),
        "w_sat_127_pct": round(float(info.w_sat_127_pct), 4),
        "tick": int(info.tick),
        "pi_motor_to_sym": pi_list,
    }

    print(f"=== Starship IFT-11 Pure-Cochlea Persistent Brain Demo ({brain_path.name}) ===")
    print(f"  N={meta['N_total']:,} | M={meta['M_ports']} | U_dim={meta['U_dim']} | pi={pi_list} | allow_clamp=0 | tick={meta['tick']:,}")
    transcript = []
    max_clamp_seen = 0.0
    # Probe the 8 taught M=8 facts (keys 160..167 -> symbols 0..7) + 4 nursery symbol echoes + 2 unseen keys (210, 211)
    probes = [(f"Fact_{i}", bytes([160 + i]), i) for i in range(8)]
    probes += [(f"Echo_{i}", bytes([ord(ACT8[i])]), i) for i in range(4)]
    probes += [("Unseen_0", bytes([210]), -1), ("Unseen_1", bytes([211]), -1)]

    for label, kb, exp_sym in probes:
        sym = ctypes.c_int(-1)
        out_b = ctypes.c_uint8(0)
        pv = ctypes.c_float(0.0)
        mc = ctypes.c_double(0.0)
        lib.ift11_brain_query_pure_cochlea(
            handle, pi_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            kb, len(kb), 6,
            ctypes.byref(sym), ctypes.byref(out_b), ctypes.byref(pv), ctypes.byref(mc),
        )
        max_clamp_seen = max(max_clamp_seen, float(mc.value))
        assert float(mc.value) == 0.0
        sp_ch = chr(int(out_b.value)) if int(sym.value) >= 0 else ""
        exp_ch = ACT8[exp_sym] if exp_sym >= 0 else ""
        ok = (int(sym.value) == exp_sym)
        row = {
            "probe": label, "expected_sym": exp_sym, "expected_char": exp_ch,
            "spoken_sym": int(sym.value), "spoken_char": sp_ch,
            "exact_match": ok, "peak_voc": round(float(pv.value), 4),
            "max_abs_listen_motor_clamp": float(mc.value),
        }
        transcript.append(row)
        print(f"  [{label:8s}] spoken={sp_ch!r:4s} (exp={exp_ch!r:4s}) [{'PASS' if ok else 'MISS'}] pv={pv.value:.2f} clamp={mc.value:.1e}")

    lib.ift11_brain_free(handle)
    out_obj = {"brain_info": meta, "max_abs_listen_motor_clamp": max_clamp_seen, "transcript": transcript}
    out_path = RES_DIR / "ift11_demo_transcript.json"
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"Saved transcript: {out_path.name} (max_clamp={max_clamp_seen:.1e})")
    return out_obj


def main():
    ap = argparse.ArgumentParser(description="Starship IFT-11 Pure-Cochlea Brain CLI")
    ap.add_argument("--brain", type=str, default=str(BRAIN_DIR / "adult_ift11_pure_cochlea_M8_N16384.brain"))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "8")))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--pure-cochlea", action="store_true", default=True)
    args = ap.parse_args()
    if args.demo:
        run_demo(Path(args.brain), args.threads, args.pure_cochlea)
    else:
        print("Use --demo --pure-cochlea to run the non-interactive pure-cochlea transcript.")


if __name__ == "__main__":
    main()
