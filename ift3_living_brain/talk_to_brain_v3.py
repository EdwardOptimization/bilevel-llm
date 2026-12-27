#!/usr/bin/env python3
"""
Starship IFT-3B Interactive Multi-Hop Printable-ASCII Living Brain CLI (`talk_to_brain_v3.py`)
==============================================================================================
Talk directly to a persistent `int8_nearest` adult brain grown from UNMODIFIED frozen
StreamLM v14 (`1,992 B` DNA, zero retraining!) across `M = 96` printable-ASCII motor ports
(`1.04%` random chance), including 1-hop, 2-hop, 3-hop silent-flow reasoning AND live
online `/teach` transitive chains (`/teach X1=7` -> `/teach >Y1 X1` -> `Y1?`)!

Usage:
  python3 ift3_living_brain/talk_to_brain_v3.py --demo
  python3 ift3_living_brain/talk_to_brain_v3.py --brain /path/to/adult_v14_multihop_ascii96.brain
"""
import argparse
import ctypes
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
IFT3_DIR  = Path(__file__).resolve().parent
SO_DIR    = Path("/tmp/ift3_so")
SO_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_BRAIN_DIR = Path(os.environ.get("IFT3_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
DEFAULT_BRAIN     = DEFAULT_BRAIN_DIR / "adult_v14_multihop_ascii96.brain"


def load_lib() -> ctypes.CDLL:
    src  = IFT3_DIR / "engine" / "ift3b_multihop_ascii96.cpp"
    hdr1 = IFT3_DIR / "core" / "port_invariant_v14_ascii.hpp"
    hdr2 = IFT3_DIR / "core" / "nvme_living_brain_ift3.hpp"
    so   = SO_DIR / "libift3b_multihop_ascii96.so"
    newest = max(src.stat().st_mtime, hdr1.stat().st_mtime, hdr2.stat().st_mtime)
    if not so.exists() or so.stat().st_mtime < newest:
        cmd = [
            "g++", "-O3", "-march=native", "-ffp-contract=off", "-fopenmp",
            "-shared", "-fPIC", "-std=c++17", str(src), "-o", str(so),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so))
    lib.ift3p_brain_load.argtypes = [ctypes.c_char_p]
    lib.ift3p_brain_load.restype  = ctypes.c_void_p
    lib.ift3p_brain_free.argtypes = [ctypes.c_void_p]
    lib.ift3p_brain_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.ift3p_brain_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.ift3p_brain_save.restype  = ctypes.c_int
    lib.ift3p_brain_query.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.ift3p_brain_query.restype = ctypes.c_int
    lib.ift3p_brain_teach_base.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_uint8, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.POINTER(ctypes.c_float),
    ]
    lib.ift3p_brain_teach_base.restype = ctypes.c_int
    lib.ift3p_brain_teach_pointer.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
    ]
    return lib


def brain_info_str(lib, h) -> str:
    nmax, nawake, mports, dver = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    tick = ctypes.c_uint64()
    ginh, w127, s2 = ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
    lib.ift3p_brain_info(h, ctypes.byref(nmax), ctypes.byref(nawake), ctypes.byref(mports),
                         ctypes.byref(dver), ctypes.byref(tick), ctypes.byref(ginh),
                         ctypes.byref(w127), ctypes.byref(s2))
    return (f"v{dver.value} DNA (1,992 B frozen) | N={nawake.value}/{nmax.value} int8 | "
            f"M={mports.value} ASCII ports ({100.0/max(1,mports.value):.2f}% chance) | "
            f"age={tick.value:,} ticks | g_inh={ginh.value:.3f} | "
            f"|w|=127: {w127.value:.3f}% | S2: {s2.value:.2f}%")


def query_once(lib, h, key: str, resp_ticks: int = 10):
    buf = ctypes.create_string_buffer(32)
    pv = ctypes.c_float(0.0)
    lat = ctypes.c_int(-1)
    kb = key.encode("ascii", errors="ignore")
    lib.ift3p_brain_query(h, kb, len(kb), resp_ticks, 0, 1, buf, ctypes.byref(pv), ctypes.byref(lat))
    return buf.value.decode("ascii", errors="ignore"), float(pv.value), int(lat.value)


def run_demo(lib, brain_path: Path):
    h = lib.ift3p_brain_load(str(brain_path).encode("utf-8"))
    if not h:
        raise SystemExit(f"Failed to load brain checkpoint: {brain_path}")
    print("=" * 78)
    print(f"Starship IFT-3B Persistent Living Brain Demo — {brain_path.name}")
    print(f"  {brain_info_str(lib, h)}")
    print("=" * 78)

    print("\n[1] Static 1-Hop Printable-ASCII Recall (M=96, 1.04% random chance, plasticity=OFF):")
    for k, exp in [("AU", "G"), ("FE", "I"), ("CU", "C"), ("NA", "N"), ("HE", "H"), ("ZN", "Z"), ("12", "3"), ("34", "7")]:
        got, pv, lat = query_once(lib, h, k, resp_ticks=4)
        tag = "OK" if got == exp else "MISS"
        print(f"  {k:4s}? -> {repr(got or '<silent>'):10s} (expected {repr(exp)})  [voc={pv:.3f}, lat={lat}t]  {tag}")

    print("\n[2] Static 2-Hop Transitive Deduction (10-tick silent flow, plasticity=OFF):")
    for p, chain, exp in [
        ("KM", "KM -> AU -> G", "G"),
        ("LP", "LP -> FE -> I", "I"),
        ("BQ", "BQ -> CU -> C", "C"),
        ("TW", "TW -> NA -> N", "N"),
        ("DX", "DX -> HE -> H", "H"),
        ("RY", "RY -> ZN -> Z", "Z"),
        ("JV", "JV -> 12 -> 3", "3"),
        ("PS", "PS -> 34 -> 7", "7"),
    ]:
        got, pv, lat = query_once(lib, h, p, resp_ticks=10)
        tag = "OK" if got == exp else "MISS"
        print(f"  {p:4s}? ({chain:14s}) -> {repr(got or '<silent>'):10s} (exp {repr(exp)}) [voc={pv:.3f}, lat={lat}t] {tag}")

    print("\n[3] Static 3-Hop Transitive Deduction (10-tick silent flow, plasticity=OFF):")
    for p, chain, exp in [
        ("58", "58 -> KM -> AU -> G", "G"),
        ("69", "69 -> LP -> FE -> I", "I"),
        ("70", "70 -> BQ -> CU -> C", "C"),
        ("81", "81 -> TW -> NA -> N", "N"),
        ("92", "92 -> DX -> HE -> H", "H"),
        ("43", "43 -> RY -> ZN -> Z", "Z"),
    ]:
        got, pv, lat = query_once(lib, h, p, resp_ticks=10)
        tag = "OK" if got == exp else "MISS"
        print(f"  {p:4s}? ({chain:20s}) -> {repr(got or '<silent>'):10s} (exp {repr(exp)}) [voc={pv:.3f}, lat={lat}t] {tag}")

    print("\n[4] Unseen Entity Abstention (Honest Silence Check):")
    for uk in ("KX", "VQ", "BZ"):
        got, pv, lat = query_once(lib, h, uk, resp_ticks=10)
        print(f"  {uk:4s}? -> {repr(got or '<silent>'):10s} [voc={pv:.3f}]  {'SILENT OK' if got == '' else 'FALSE SPEAK'}")

    print("\n[5] Live Online `/teach` Transitive Deduction (ZERO direct Y=7 exposure!):")
    for label, bk, val, p2, p3 in [
        ("User 1-byte chain", "X",  "7", "Y",  "Z"),
        ("2-byte chain A",    "X1", "7", "Y1", "Z1"),
        ("2-byte chain B",    "Q2", "9", "P2", "T2"),
    ]:
        hc = lib.ift3p_brain_load(str(brain_path).encode("utf-8"))
        rounds = ctypes.c_int(0); rc_c = ctypes.create_string_buffer(4); pv = ctypes.c_float(0.0)
        lib.ift3p_brain_teach_base(hc, bk.encode("ascii"), len(bk), ord(val), 12,
                                   ctypes.byref(rounds), rc_c, ctypes.byref(pv))
        g1, v1, l1 = query_once(lib, hc, bk, 4)
        lib.ift3p_brain_teach_pointer(hc, p2.encode("ascii"), len(p2), bk.encode("ascii"), len(bk), 6)
        g2, v2, l2 = query_once(lib, hc, p2, 10)
        lib.ift3p_brain_teach_pointer(hc, p3.encode("ascii"), len(p3), p2.encode("ascii"), len(p2), 6)
        g3, v3, l3 = query_once(lib, hc, p3, 10)
        print(f"  [{label}] /teach {bk}={val} (r={rounds.value}) -> {bk}?={repr(g1 or '∅')} | "
              f"/teach >{p2} {bk} -> {p2}?={repr(g2 or '∅')} (v={v2:.2f}, lat={l2}t) | "
              f"/teach >{p3} {p2} -> {p3}?={repr(g3 or '∅')} (v={v3:.2f}, lat={l3}t)")
        lib.ift3p_brain_free(hc)

    lib.ift3p_brain_free(h)


def run_repl(lib, brain_path: Path):
    h = lib.ift3p_brain_load(str(brain_path).encode("utf-8"))
    if not h:
        raise SystemExit(f"Failed to load brain checkpoint: {brain_path}")
    print("=" * 78)
    print(f"Starship IFT-3B Interactive Brain REPL — {brain_path.name}")
    print(f"  {brain_info_str(lib, h)}")
    print("Commands: <key>?  |  /teach <key>=<C>  |  /teach ><ptr> <dst>  |  /info  |  /save  |  /quit")
    print("=" * 78)

    try:
        for line in sys.stdin:
            s = line.strip()
            if not s:
                continue
            if s in ("/quit", "/exit", "quit", "exit"):
                break
            if s == "/info":
                print(" ", brain_info_str(lib, h))
                continue
            if s == "/save":
                ok = lib.ift3p_brain_save(h, str(brain_path).encode("utf-8"))
                print(f"  saved={bool(ok)} -> {brain_path.name}")
                continue
            if s.startswith("/teach "):
                body = s[len("/teach "):].strip()
                if body.startswith(">"):
                    parts = body[1:].strip().split()
                    if len(parts) != 2:
                        print("  usage: /teach ><ptr> <dst>")
                        continue
                    ptr_k, dst_k = parts
                    lib.ift3p_brain_teach_pointer(h, ptr_k.encode("ascii"), len(ptr_k),
                                                  dst_k.encode("ascii"), len(dst_k), 6)
                    got, pv, lat = query_once(lib, h, ptr_k, 10)
                    print(f"  learned pure pointer >{ptr_k} {dst_k} | probe {ptr_k}? -> {repr(got or '<silent>')} [voc={pv:.3f}, lat={lat}t]")
                elif "=" in body:
                    k, v = body.split("=", 1)
                    k = k.strip()
                    if not k or len(v) != 1:
                        print("  usage: /teach <key>=<single_ascii_char>")
                        continue
                    rounds = ctypes.c_int(0); rc_c = ctypes.create_string_buffer(4); pv = ctypes.c_float(0.0)
                    ok = lib.ift3p_brain_teach_base(h, k.encode("ascii"), len(k), ord(v), 12,
                                                    ctypes.byref(rounds), rc_c, ctypes.byref(pv))
                    got = rc_c.value.decode("ascii", errors="ignore")
                    print(f"  taught {k}={v} in {rounds.value} rounds | recall {k}? -> {repr(got or '<silent>')} [voc={pv.value:.3f}] ({'OK' if ok else 'PARTIAL'})")
                else:
                    print("  usage: /teach <key>=<C>  OR  /teach ><ptr> <dst>")
                continue

            key = s[:-1].strip() if s.endswith("?") else s
            got, pv, lat = query_once(lib, h, key, 10)
            print(f"  {key}? -> {repr(got or '<silent>')}  [voc={pv:.3f}, lat={lat}t]")
    finally:
        lib.ift3p_brain_free(h)


def main():
    ap = argparse.ArgumentParser(description="Starship IFT-3B Interactive Multi-Hop ASCII Brain")
    ap.add_argument("--brain", type=Path, default=DEFAULT_BRAIN, help="Path to persistent .brain file")
    ap.add_argument("--demo", action="store_true", help="Run non-interactive honest verification demo")
    args = ap.parse_args()
    lib = load_lib()
    if args.demo:
        run_demo(lib, args.brain)
    else:
        run_repl(lib, args.brain)


if __name__ == "__main__":
    main()
