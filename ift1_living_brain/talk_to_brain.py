#!/usr/bin/env python3
"""
Interactive CLI to talk directly to a persistent disk-resident IFT-1B Living Brain.

Usage:
  python3 ift1_living_brain/talk_to_brain.py --demo
  python3 ift1_living_brain/talk_to_brain.py
  python3 ift1_living_brain/talk_to_brain.py --brain /path/to/adult_ascii_brain.bin

Interactive REPL commands:
  <prompt>          Query the brain (e.g., `1+2=`, `3+5=`, `au=`, `h2o=`)
  /teach <fact>     Teach a new fact live via online L_phi plasticity (e.g., `/teach cu=copper`)
  /plastic on|off   Toggle live plasticity during queries (default: off for read-only probing)
  /save             Persist current connectome back to disk
  /info             Show brain geometry, DNA size, tick, and PV+ homeostasis state
  /quit             Exit
"""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
from pathlib import Path
from typing import Tuple

import numpy as np

IFT1_ROOT = Path(__file__).resolve().parent
REPO_ROOT = IFT1_ROOT.parent


class AsciiBrainInfo(ctypes.Structure):
    _fields_ = [
        ("n_max", ctypes.c_int32),
        ("n_awake", ctypes.c_int32),
        ("mode", ctypes.c_int32),
        ("dna_bytes", ctypes.c_int32),
        ("tick", ctypes.c_uint64),
        ("g_inh", ctypes.c_float),
    ]


def load_engine() -> ctypes.CDLL:
    so_dir = Path(os.environ.get("IFT1_SO_DIR", "/tmp/ift1_so"))
    so_dir.mkdir(parents=True, exist_ok=True)
    src = IFT1_ROOT / "engine" / "ift1b_ascii_engine.cpp"
    hdr1 = IFT1_ROOT / "core" / "ascii_mouth_ift1.hpp"
    hdr2 = IFT1_ROOT / "core" / "persistent_brain_ift1.hpp"
    so = so_dir / "libift1b_ascii.so"
    if not so.exists() or max(src.stat().st_mtime, hdr1.stat().st_mtime, hdr2.stat().st_mtime) > so.stat().st_mtime:
        subprocess.run(
            ["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-fopenmp", str(src), "-o", str(so)],
            check=True,
        )
    lib = ctypes.CDLL(str(so))
    lib.ift1b_brain_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ift1b_brain_load.restype = ctypes.c_void_p
    lib.ift1b_brain_free.argtypes = [ctypes.c_void_p]
    lib.ift1b_brain_free.restype = None
    lib.ift1b_brain_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(AsciiBrainInfo)]
    lib.ift1b_brain_info.restype = ctypes.c_int
    lib.ift1b_brain_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.ift1b_brain_save.restype = ctypes.c_int
    lib.ift1b_brain_teach.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.ift1b_brain_teach.restype = ctypes.c_int
    lib.ift1b_brain_prompt.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.ift1b_brain_prompt.restype = ctypes.c_int
    return lib


def query_brain(
    lib: ctypes.CDLL, handle: ctypes.c_void_p, prompt: str,
    max_gen: int = 12, plasticity_on: bool = False,
) -> Tuple[str, float]:
    pb = np.frombuffer(prompt.lower().encode("ascii", errors="ignore"), dtype=np.uint8)
    if len(pb) == 0:
        return "", 0.0
    out_chars = (ctypes.c_uint8 * 64)()
    out_vocs = (ctypes.c_float * 64)()
    n_emit = ctypes.c_int(0)
    lib.ift1b_brain_prompt(
        handle,
        pb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(pb),
        max_gen, 1 if plasticity_on else 0, 1,
        out_chars, out_vocs, ctypes.byref(n_emit),
    )
    k = int(n_emit.value)
    text = bytes(out_chars[i] for i in range(k)).decode("ascii", errors="replace")
    voc = float(np.mean([out_vocs[i] for i in range(k)])) if k > 0 else 0.0
    return text, voc


def teach_brain(lib: ctypes.CDLL, handle: ctypes.c_void_p, fact: str, repeats: int = 12) -> None:
    if not fact.endswith("\n"):
        fact = fact + "\n"
    sb = np.frombuffer(fact.lower().encode("ascii", errors="ignore"), dtype=np.uint8)
    if len(sb) == 0:
        return
    lib.ift1b_brain_teach(handle, sb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(sb), repeats, 1)


def print_info(lib: ctypes.CDLL, handle: ctypes.c_void_p, brain_path: Path) -> None:
    info = AsciiBrainInfo()
    lib.ift1b_brain_info(handle, ctypes.byref(info))
    mode_str = "int8_nearest" if info.mode == 1 else "FP32"
    sz_mb = brain_path.stat().st_size / (1024 * 1024)
    print(
        f"[Living Brain Loaded] {brain_path.name} ({sz_mb:.1f} MB) | "
        f"N_awake={info.n_awake}/{info.n_max} ({mode_str}) | DNA={info.dna_bytes} B Pure-2-Cell | "
        f"Age={info.tick:,} ticks | PV+ g_inh={info.g_inh:.3f}"
    )


def run_demo(lib: ctypes.CDLL, handle: ctypes.c_void_p, brain_path: Path) -> None:
    print("=== Starship IFT-1B: Honest Persistent Disk-Brain Demo ===")
    print_info(lib, handle, brain_path)

    print("\n[1] Seen Single-Character Arithmetic & Atomic Prompts (plasticity=OFF):")
    for p, truth in [("1+2=", "3"), ("3+5=", "8"), ("2+4=", "6"), ("7-3=", "4"), ("4+5=", "9"), ("c=", "6")]:
        got, voc = query_brain(lib, handle, p, max_gen=8, plasticity_on=False)
        status = "EXACT" if got == truth else "MISS"
        print(f"  User: {p:8s} -> Brain: {got!r:10s} (truth={truth!r}, voc={voc:.2f}) [{status}]")

    print("\n[2] Seen Multi-Character Factual Prompts (plasticity=OFF, auditory feedback loop):")
    for p, truth in [("au=", "gold"), ("h2o=", "water"), ("fe=", "iron"), ("ag=", "silver"), ("na=", "salt"), ("sun=", "star"), ("sky=", "blue")]:
        got, voc = query_brain(lib, handle, p, max_gen=12, plasticity_on=False)
        status = "EXACT" if got == truth else ("1ST-CHAR" if (got and got[0] == truth[0]) else "MISS")
        print(f"  User: {p:8s} -> Brain: {got!r:12s} (truth={truth!r}, voc={voc:.2f}) [{status}]")

    print("\n[3] Unseen Held-Out Prompts (NEVER taught during adult growth):")
    for p, truth in [("5+4=", "9"), ("9-2=", "7"), ("cu=", "copper"), ("co2=", "gas"), ("moon=", "rock")]:
        got, voc = query_brain(lib, handle, p, max_gen=10, plasticity_on=False)
        note = "SILENT" if got == "" else f"EMITTED ({'EXACT' if got == truth else 'HALLUC/ASSOC'})"
        print(f"  User: {p:8s} -> Brain: {got!r:12s} (unseen truth={truth!r}, voc={voc:.2f}) [{note}]")

    print("\n[4] Live Online Plasticity Demo (in-memory only, disk file untouched):")
    for p, ans in [("5+4=", "9"), ("cu=", "copper")]:
        before, _ = query_brain(lib, handle, p, max_gen=10, plasticity_on=False)
        teach_brain(lib, handle, p + ans, repeats=12)
        after, voc = query_brain(lib, handle, p, max_gen=10, plasticity_on=False)
        print(f"  /teach {p}{ans:7s} | before={before!r:10s} -> after={after!r:10s} (voc={voc:.2f})")


def run_repl(lib: ctypes.CDLL, handle: ctypes.c_void_p, brain_path: Path) -> None:
    print("=== Starship IFT-1B: Interactive Persistent Living Brain REPL ===")
    print_info(lib, handle, brain_path)
    print("Type a prompt (e.g., `1+2=`, `au=`, `h2o=`), `/teach <k>=<v>`, `/plastic on|off`, `/save`, `/info`, or `/quit`.\n")
    plastic = False
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "quit", "exit"):
            break
        if line == "/info":
            print_info(lib, handle, brain_path)
            continue
        if line.startswith("/plastic"):
            arg = line.split(maxsplit=1)[1].lower() if " " in line else ""
            plastic = arg in ("on", "1", "true")
            print(f"[plasticity_on = {plastic}]")
            continue
        if line == "/save":
            rc = lib.ift1b_brain_save(handle, str(brain_path).encode("utf-8"))
            print(f"[saved -> {brain_path.name} (rc={rc})]")
            continue
        if line.startswith("/teach "):
            fact = line[len("/teach "):].strip()
            teach_brain(lib, handle, fact, repeats=12)
            print(f"[taught live via L_phi: {fact!r}]")
            continue
        got, voc = query_brain(lib, handle, line, max_gen=12, plasticity_on=plastic)
        if got == "":
            print(f"brain> <silence> (voc={voc:.2f})")
        else:
            print(f"brain> {got}  (voc={voc:.2f})")


def main() -> None:
    default_dir = Path(os.environ.get("IFT1_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
    parser = argparse.ArgumentParser(description="Chat with a persistent disk-resident IFT-1B Living Brain")
    parser.add_argument("--brain", type=str, default=str(default_dir / "adult_ascii_brain.bin"),
                        help="Path to persistent adult_ascii_brain.bin")
    parser.add_argument("--demo", action="store_true", help="Run non-interactive honest demo transcript")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "16")))
    args = parser.parse_args()

    brain_path = Path(args.brain)
    if not brain_path.exists():
        print(f"ERROR: Persistent brain file not found: {brain_path}", file=sys.stderr)
        print("Run `python3 ift1_living_brain/experiments/run_ift1b_ascii.py` first to grow it.", file=sys.stderr)
        sys.exit(1)

    lib = load_engine()
    handle = lib.ift1b_brain_load(str(brain_path).encode("utf-8"), args.threads)
    if not handle:
        print(f"ERROR: Failed to load brain file: {brain_path}", file=sys.stderr)
        sys.exit(1)
    try:
        if args.demo:
            run_demo(lib, handle, brain_path)
        else:
            run_repl(lib, handle, brain_path)
    finally:
        lib.ift1b_brain_free(handle)


if __name__ == "__main__":
    main()
