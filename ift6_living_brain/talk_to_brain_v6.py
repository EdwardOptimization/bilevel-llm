#!/usr/bin/env python3
"""
Starship IFT-6 Interactive Zero-Tokenizer 3-Char Word & Late-Grounded Multi-Hop CLI (`talk_to_brain_v6.py`)
===========================================================================================================
Talk directly to persistent adult `int8_nearest` living brains grown from UNMODIFIED frozen
StreamLM v16 / v17 (`2,008 B` H=16 or `3,992 B` H=32 DNA, ZERO retraining!) across `M = 96`
printable-ASCII motor ports (`L=1` chance `1.04%`, `L=2` chance `0.01085%`, `L=3` chance `0.000113%` = `1/884,736`!):
  - Static 1-char, 2-char, AND 3-char word/math recall (`Au? -> "Gol"`, `Fe? -> "Iro"`, `16*7? -> "112"`)
  - Unseen entity silence abstention
  - Live online `/teach key=val` for 1-char, 2-char, AND 3-char words!
  - Live online **Reverse-Order Late-Grounded `/teach >B A` BEFORE `/teach A=val` then `?B`**!

Usage:
  python3 ift6_living_brain/talk_to_brain_v6.py --demo
  python3 ift6_living_brain/talk_to_brain_v6.py --brain /path/to/adult_ift6_ascii96_3char_N16384.brain
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "12"

REPO_ROOT = Path(__file__).resolve().parents[1]
IFT6_DIR  = Path(__file__).resolve().parent
SO_DIR    = Path("/tmp/ift6_so")
SO_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_BRAIN_DIR   = Path(os.environ.get("IFT6_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
DEFAULT_WORDS_BRAIN = DEFAULT_BRAIN_DIR / "adult_ift6_ascii96_3char_N16384.brain"
DEFAULT_LATE_BRAIN  = DEFAULT_BRAIN_DIR / "adult_ift6_ascii96_late_N16384.brain"


def load_lib() -> ctypes.CDLL:
    src = IFT6_DIR / "engine" / "ift6_engine.cpp"
    hdr = IFT6_DIR / "core" / "nvme_v17_living_brain_ift6.hpp"
    so  = SO_DIR / "libift6_engine.so"
    newest = max(src.stat().st_mtime, hdr.stat().st_mtime)
    if not so.exists() or so.stat().st_mtime < newest:
        cmd = [
            "g++", "-O3", "-march=native", "-ffp-contract=off", "-fopenmp",
            "-shared", "-fPIC", "-std=c++17", str(src), "-o", str(so),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so))
    lib.ift6_brain_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ift6_brain_load.restype  = ctypes.c_void_p
    lib.ift6_brain_free.argtypes = [ctypes.c_void_p]
    lib.ift6_brain_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.ift6_brain_save.restype  = ctypes.c_int
    lib.ift6_brain_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.ift6_brain_query_seq.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.ift6_brain_query_seq.restype = ctypes.c_int
    lib.ift6_brain_teach_seq.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.POINTER(ctypes.c_float),
    ]
    lib.ift6_brain_teach_seq.restype = ctypes.c_int
    lib.ift6_brain_teach_pointer.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
    ]
    return lib


def brain_info_str(lib, h) -> str:
    n, hc, pv, eff = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    tick = ctypes.c_uint64()
    ginh, df, w127 = ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
    lib.ift6_brain_info(h, ctypes.byref(n), ctypes.byref(hc), ctypes.byref(pv), ctypes.byref(eff),
                        ctypes.byref(tick), ctypes.byref(ginh), ctypes.byref(df), ctypes.byref(w127))
    dna_b = (hc.value * 31 + 6) * 4
    pv_s = {0: "v16_global", 1: "v17_global", 2: "lamina_dale"}.get(pv.value, str(pv.value))
    return (f"Frozen DNA H={hc.value} ({dna_b:,} B, pv={pv_s}, eff={eff.value}) | N={n.value:,} int8 "
            f"(deep={100*df.value:.1f}%) | M=96 ASCII | age={tick.value:,}t | g_inh={ginh.value:.3f} | |w|=127: {w127.value:.3f}%")


def query_seq(lib, h, key: str, resp_ticks: int = 10, max_chars: int = 3):
    buf = ctypes.create_string_buffer(32)
    pv = ctypes.c_float(0.0)
    lat = ctypes.c_int(-1)
    kb = key.encode("ascii", errors="ignore")
    lib.ift6_brain_query_seq(h, kb, len(kb), resp_ticks, max_chars, 0, 1, buf, ctypes.byref(pv), ctypes.byref(lat))
    return buf.value.decode("ascii", errors="ignore"), float(pv.value), int(lat.value)


def run_demo(lib, words_path: Path, late_path: Path, save_json: Path = None):
    summary = {"words_3char_brain": {}, "late_multihop_brain": {}, "live_teach": {}}

    h = lib.ift6_brain_load(str(words_path).encode("utf-8"), 12)
    if not h:
        raise SystemExit(f"Failed to load 3-char words brain: {words_path}")
    print("=" * 88)
    print(f"Starship IFT-6B Persistent Adult Brain Demo (Fresh Disk Reload) — {words_path.name}")
    print(f"  {brain_info_str(lib, h)}")
    print("=" * 88)

    print("\n[1] Static L=1 & L=2 Printable-ASCII Recall (plasticity=OFF):")
    l1_ok, l1_tot, l2_ok, l2_tot = 0, 0, 0, 0
    for k, exp in [("H", "1"), ("C", "6"), ("O", "8"), ("N", "7"), ("2+3", "5"), ("4+4", "8")]:
        got, pv, lat = query_seq(lib, h, k, resp_ticks=4, max_chars=1)
        ok = (got == exp); l1_tot += 1; l1_ok += int(ok)
        print(f"  [L=1] {k:5s}? -> {repr(got or '<silent>'):10s} (exp {repr(exp):5s}) [voc={pv:.3f}, lat={lat}t]  {'OK' if ok else 'MISS'}")
    for k, exp in [("Na", "So"), ("K2", "Po"), ("7+8", "15"), ("6+7", "13")]:
        got, pv, lat = query_seq(lib, h, k, resp_ticks=8, max_chars=2)
        ok = (got == exp); l2_tot += 1; l2_ok += int(ok)
        print(f"  [L=2] {k:5s}? -> {repr(got or '<silent>'):10s} (exp {repr(exp):5s}) [voc={pv:.3f}, lat={lat}t]  {'OK' if ok else 'MISS'}")
    summary["words_3char_brain"]["static_l1"] = [l1_ok, l1_tot]
    summary["words_3char_brain"]["static_l2"] = [l2_ok, l2_tot]

    print("\n[2] Static L=3 Zero-Tokenizer 3-Char Word & 3-Digit Math Recall (1/884,736 chance!):")
    l3_ok, l3_p2, l3_c1, l3_tot = 0, 0, 0, 0
    l3_rows = []
    for k, exp in [
        ("Au", "Gol"), ("Ag", "Sil"), ("Fe", "Iro"), ("Cu", "Cop"),
        ("H2", "Wat"), ("16*7", "112"), ("12*9", "108"), ("32*4", "128"),
    ]:
        got, pv, lat = query_seq(lib, h, k, resp_ticks=10, max_chars=3)
        ok = (got == exp)
        p2 = (len(got) >= 2 and got[:2] == exp[:2])
        c1 = (len(got) >= 1 and got[0] == exp[0])
        l3_tot += 1; l3_ok += int(ok); l3_p2 += int(p2); l3_c1 += int(c1)
        l3_rows.append({"key": k, "exp": exp, "got": got, "exact": ok, "prefix2": p2, "char1": c1})
        tag = "EXACT 3-CHAR!" if ok else ("PREFIX-2" if p2 else ("C1_ONLY" if c1 else "MISS"))
        print(f"  [L=3] {k:5s}? -> {repr(got or '<silent>'):10s} (exp {repr(exp):5s}) [voc={pv:.3f}, lat={lat}t]  {tag}")
    summary["words_3char_brain"]["static_l3"] = [l3_ok, l3_p2, l3_c1, l3_tot]
    summary["words_3char_brain"]["static_l3_rows"] = l3_rows

    print("\n[3] Unseen Entity Abstention (Honest Silence Check):")
    unk_sil = 0
    for uk in ("Qx", "Vz", "9*9"):
        got, pv, lat = query_seq(lib, h, uk, resp_ticks=8, max_chars=3)
        sil = (got == ""); unk_sil += int(sil)
        print(f"  {uk:5s}? -> {repr(got or '<silent>'):10s} [voc={pv:.3f}]  {'SILENT OK' if sil else 'FALSE SPEAK'}")
    summary["words_3char_brain"]["unseen_silent"] = [unk_sil, 3]

    print("\n[4] Live Online `/teach` on Fresh Reloaded Brain (1-char, 2-char, AND 3-char words!):")
    t1_ok, t2_ok, t3_ok, t3_p2 = 0, 0, 0, 0
    for k, v in [("Li", "3"), ("Be", "4")]:
        hc = lib.ift6_brain_load(str(words_path).encode("utf-8"), 12)
        rounds = ctypes.c_int(0); rbuf = ctypes.create_string_buffer(16); pv = ctypes.c_float(0.0)
        ok = lib.ift6_brain_teach_seq(hc, k.encode("ascii"), len(k), v.encode("ascii"), len(v),
                                      12, ctypes.byref(rounds), rbuf, ctypes.byref(pv))
        got = rbuf.value.decode("ascii", errors="ignore")
        t1_ok += int(bool(ok))
        print(f"  /teach {k}={v:3s} (L=1, r={rounds.value:2d}) -> {k}? = {repr(got or '<silent>'):10s} {'OK' if ok else 'MISS'}")
        lib.ift6_brain_free(hc)
    for k, v in [("Zn", "Zi"), ("5+7", "12")]:
        hc = lib.ift6_brain_load(str(words_path).encode("utf-8"), 12)
        rounds = ctypes.c_int(0); rbuf = ctypes.create_string_buffer(16); pv = ctypes.c_float(0.0)
        ok = lib.ift6_brain_teach_seq(hc, k.encode("ascii"), len(k), v.encode("ascii"), len(v),
                                      16, ctypes.byref(rounds), rbuf, ctypes.byref(pv))
        got = rbuf.value.decode("ascii", errors="ignore")
        t2_ok += int(bool(ok))
        print(f"  /teach {k}={v:3s} (L=2, r={rounds.value:2d}) -> {k}? = {repr(got or '<silent>'):10s} {'OK' if ok else 'PARTIAL/MISS'}")
        lib.ift6_brain_free(hc)
    for k, v in [("Sn", "Tin"), ("Pb", "Lea"), ("9*12", "108")]:
        hc = lib.ift6_brain_load(str(words_path).encode("utf-8"), 12)
        rounds = ctypes.c_int(0); rbuf = ctypes.create_string_buffer(16); pv = ctypes.c_float(0.0)
        ok = lib.ift6_brain_teach_seq(hc, k.encode("ascii"), len(k), v.encode("ascii"), len(v),
                                      20, ctypes.byref(rounds), rbuf, ctypes.byref(pv))
        got = rbuf.value.decode("ascii", errors="ignore")
        t3_ok += int(bool(ok))
        t3_p2 += int(len(got) >= 2 and got[:2] == v[:2])
        print(f"  /teach {k:4s}={v:3s} (L=3, r={rounds.value:2d}) -> {k}? = {repr(got or '<silent>'):10s} {'EXACT 3-CHAR!' if ok else 'PARTIAL/MISS'}")
        lib.ift6_brain_free(hc)
    summary["live_teach"]["l1_1char"] = [t1_ok, 2]
    summary["live_teach"]["l2_2char"] = [t2_ok, 2]
    summary["live_teach"]["l3_3char"] = [t3_ok, t3_p2, 3]
    lib.ift6_brain_free(h)

    # [5] Late-Grounded Multi-Hop Adult Brain + LIVE Reverse-Order `/teach >B A` BEFORE `/teach A=val`!
    if late_path.exists():
        hl = lib.ift6_brain_load(str(late_path).encode("utf-8"), 12)
        print("\n" + "=" * 88)
        print(f"[5] Late-Grounded Multi-Hop Adult Brain (Post-Mutation Check!) — {late_path.name}")
        print(f"  {brain_info_str(lib, hl)}")
        print("=" * 88)
        pm1_ok, pm2_ok, pm3_ok = 0, 0, 0
        for bk, v2, p2, p3 in [
            ("Tax1", "9", "PriceA", "TotalA"),
            ("Tax2", "8", "PriceB", "TotalB"),
            ("Fee1", "6", "CostA",  "SumA"),
            ("Fee2", "5", "CostB",  "SumB"),
            ("Rate", "Z", "BillA",  "DueA"),
            ("Code", "K", "KeyA",   "LockA"),
        ]:
            g1, _, _ = query_seq(lib, hl, bk, 4, 1)
            g2, _, l2 = query_seq(lib, hl, p2, 10, 1)
            g3, _, l3 = query_seq(lib, hl, p3, 10, 1)
            pm1_ok += int(g1 == v2); pm2_ok += int(g2 == v2); pm3_ok += int(g3 == v2)
            print(f"  {bk:4s}?={repr(g1 or '.'):4s} | {p2:6s}?={repr(g2 or '.'):4s} ({l2:2d}t) | {p3:6s}?={repr(g3 or '.'):4s} ({l3:2d}t)  [exp {repr(v2)}]")
        summary["late_multihop_brain"]["static_postmut_1h"] = [pm1_ok, 6]
        summary["late_multihop_brain"]["static_postmut_2hl"] = [pm2_ok, 6]
        summary["late_multihop_brain"]["static_postmut_3hl"] = [pm3_ok, 6]

        print("\n[6] Live Reverse-Order Late-Grounded `/teach >B A` BEFORE `/teach A=val` then `?B`:")
        lg_ok = 0
        for pk, bk, val in [("W1", "Q1", "4"), ("U9", "T9", "8"), ("PtrX", "BoxX", "7")]:
            hc = lib.ift6_brain_load(str(late_path).encode("utf-8"), 12)
            # Step 1: Teach pointer >B A FIRST while A has ZERO value!
            lib.ift6_brain_teach_pointer(hc, pk.encode("ascii"), len(pk), bk.encode("ascii"), len(bk), 8)
            g_pre, _, _ = query_seq(lib, hc, pk, 10, 1)
            # Step 2: NOW ground A=val (WITHOUT ever re-teaching >B A!)
            rounds = ctypes.c_int(0); rbuf = ctypes.create_string_buffer(16); pv = ctypes.c_float(0.0)
            lib.ift6_brain_teach_seq(hc, bk.encode("ascii"), len(bk), val.encode("ascii"), 1,
                                     12, ctypes.byref(rounds), rbuf, ctypes.byref(pv))
            g_base, _, _ = query_seq(lib, hc, bk, 4, 1)
            g_ptr, v_ptr, l_ptr = query_seq(lib, hc, pk, 10, 1)
            ok = (g_ptr == val); lg_ok += int(ok)
            print(f"  [Late /teach] >{pk} {bk} (pre={repr(g_pre or '<sil>')}) -> {bk}={val} ({bk}?={repr(g_base)}) -> {pk}?={repr(g_ptr or '<sil>')} (exp {repr(val)}, lat={l_ptr}t) {'OK' if ok else 'MISS'}")
            lib.ift6_brain_free(hc)
        summary["live_teach"]["late_grounded_2h"] = [lg_ok, 3]
        lib.ift6_brain_free(hl)

    if save_json:
        save_json.write_text(json.dumps(summary, indent=2))
    return summary


def run_repl(lib, brain_path: Path):
    h = lib.ift6_brain_load(str(brain_path).encode("utf-8"), 12)
    if not h:
        raise SystemExit(f"Failed to load brain checkpoint: {brain_path}")
    print("=" * 88)
    print(f"Starship IFT-6 Interactive Brain REPL — {brain_path.name}")
    print(f"  {brain_info_str(lib, h)}")
    print("Commands: <key>? | /teach <key>=<1..3 chars> | /teach ><ptr> <dst> | /info | /save | /quit")
    print("=" * 88)
    try:
        for line in sys.stdin:
            s = line.strip()
            if not s:
                continue
            if s in ("/quit", "/exit", "quit", "exit"):
                break
            if s == "/info":
                print(" ", brain_info_str(lib, h)); continue
            if s == "/save":
                ok = lib.ift6_brain_save(h, str(brain_path).encode("utf-8"))
                print(f"  saved={bool(ok)} -> {brain_path.name}"); continue
            if s.startswith("/teach "):
                body = s[len("/teach "):].strip()
                if body.startswith(">"):
                    parts = body[1:].strip().split()
                    if len(parts) != 2:
                        print("  usage: /teach ><ptr> <dst>"); continue
                    pk, dk = parts
                    lib.ift6_brain_teach_pointer(h, pk.encode("ascii"), len(pk), dk.encode("ascii"), len(dk), 8)
                    got, pv, lat = query_seq(lib, h, pk, 10, 3)
                    print(f"  learned >{pk} {dk} | {pk}? -> {repr(got or '<silent>')} [voc={pv:.3f}, lat={lat}t]")
                elif "=" in body:
                    k, v = body.split("=", 1)
                    k = k.strip()
                    if not k or not (1 <= len(v) <= 3):
                        print("  usage: /teach <key>=<1..3 ASCII chars>"); continue
                    rounds = ctypes.c_int(0); rbuf = ctypes.create_string_buffer(16); pv = ctypes.c_float(0.0)
                    ok = lib.ift6_brain_teach_seq(h, k.encode("ascii"), len(k), v.encode("ascii"), len(v),
                                                  20, ctypes.byref(rounds), rbuf, ctypes.byref(pv))
                    got = rbuf.value.decode("ascii", errors="ignore")
                    print(f"  taught {k}={v} in {rounds.value} rounds | recall {k}? -> {repr(got or '<silent>')} [voc={pv.value:.3f}] ({'OK' if ok else 'PARTIAL'})")
                else:
                    print("  usage: /teach <key>=<val> OR /teach ><ptr> <dst>")
                continue
            key = s[:-1].strip() if s.endswith("?") else s
            got, pv, lat = query_seq(lib, h, key, 10, 3)
            print(f"  {key}? -> {repr(got or '<silent>')} [voc={pv:.3f}, lat={lat}t]")
    finally:
        lib.ift6_brain_free(h)


def main():
    ap = argparse.ArgumentParser(description="Starship IFT-6 Interactive 3-Char Word & Late-Grounded Multi-Hop ASCII Brain")
    ap.add_argument("--brain", type=Path, default=DEFAULT_WORDS_BRAIN)
    ap.add_argument("--late-brain", type=Path, default=DEFAULT_LATE_BRAIN)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--save-demo-json", type=Path, default=None)
    args = ap.parse_args()
    lib = load_lib()
    if args.demo:
        run_demo(lib, args.brain, args.late_brain, args.save_demo_json)
    else:
        run_repl(lib, args.brain)


if __name__ == "__main__":
    main()
