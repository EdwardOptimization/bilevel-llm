#!/usr/bin/env python3
"""
Starship IFT-5B Interactive Zero-Tokenizer Multi-Char & Multi-Hop Printable-ASCII CLI (`talk_to_brain_v5.py`)
=============================================================================================================
Talk directly to persistent adult `int8_nearest` living brains grown from UNMODIFIED frozen
StreamLM v16 (`2,008 B` DNA with native `dev_p[0..3]` morphogenesis, ZERO retraining!)
across `M = 96` printable-ASCII motor ports (`L=1` chance `1.04%`; `L=2` chance `0.01085%`!):
  - Static 1-char & 2-char word recall (`Au? -> "Go"`, `Fe? -> "Ir"`, `7+8? -> "15"`)
  - Variable-length shared-prefix 2-hop/3-hop deduction (`Ore? -> "A"`, `P1? -> "I"`)
  - Unseen entity silence abstention
  - Live online `/teach key=C`, `/teach key=XY` (2-char words!), AND `/teach >ptr dst`!

Usage:
  python3 ift5_living_brain/talk_to_brain_v5.py --demo
  python3 ift5_living_brain/talk_to_brain_v5.py --brain /path/to/adult_v16_ascii96_words_N16384.brain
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
IFT5_DIR  = Path(__file__).resolve().parent
SO_DIR    = Path("/tmp/ift5_so")
SO_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_BRAIN_DIR = Path(os.environ.get("IFT5_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
DEFAULT_WORDS_BRAIN = DEFAULT_BRAIN_DIR / "adult_v16_ascii96_words_N16384.brain"
DEFAULT_MH_BRAIN    = DEFAULT_BRAIN_DIR / "adult_v16_ascii96_multihop_N16384.brain"


def load_lib() -> ctypes.CDLL:
    src = IFT5_DIR / "engine" / "ift5_engine.cpp"
    hdr = IFT5_DIR / "core" / "nvme_v16_morphogenesis_ift5.hpp"
    so  = SO_DIR / "libift5_engine.so"
    newest = max(src.stat().st_mtime, hdr.stat().st_mtime)
    if not so.exists() or so.stat().st_mtime < newest:
        cmd = [
            "g++", "-O3", "-march=native", "-ffp-contract=off", "-fopenmp",
            "-shared", "-fPIC", "-std=c++17", str(src), "-o", str(so),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so))
    lib.ift5_brain_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ift5_brain_load.restype  = ctypes.c_void_p
    lib.ift5_brain_free.argtypes = [ctypes.c_void_p]
    lib.ift5_brain_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.ift5_brain_save.restype  = ctypes.c_int
    lib.ift5_brain_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.ift5_brain_query_seq.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.ift5_brain_query_seq.restype = ctypes.c_int
    lib.ift5_brain_teach_seq.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.POINTER(ctypes.c_float),
    ]
    lib.ift5_brain_teach_seq.restype = ctypes.c_int
    lib.ift5_brain_teach_pointer.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
    ]
    return lib


def brain_info_str(lib, h) -> str:
    n, m = ctypes.c_int(), ctypes.c_int()
    tick = ctypes.c_uint64()
    ginh, df, w127, s2 = ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
    lib.ift5_brain_info(h, ctypes.byref(n), ctypes.byref(m), ctypes.byref(tick),
                        ctypes.byref(ginh), ctypes.byref(df), ctypes.byref(w127), ctypes.byref(s2))
    return (f"v16 DNA (2,008 B frozen, native dev_p[0..3]) | N={n.value:,} int8 (deep={100*df.value:.1f}%) | "
            f"M={m.value} ASCII ports (L1=1.04%, L2=0.01085% chance) | "
            f"age={tick.value:,} ticks | g_inh={ginh.value:.3f} | |w|=127: {w127.value:.3f}% | S2: {s2.value:.2f}%")


def query_seq(lib, h, key: str, resp_ticks: int = 8, max_chars: int = 2):
    buf = ctypes.create_string_buffer(32)
    pv = ctypes.c_float(0.0)
    lat = ctypes.c_int(-1)
    kb = key.encode("ascii", errors="ignore")
    lib.ift5_brain_query_seq(h, kb, len(kb), resp_ticks, max_chars, 0, 1, buf, ctypes.byref(pv), ctypes.byref(lat))
    return buf.value.decode("ascii", errors="ignore"), float(pv.value), int(lat.value)


def run_demo(lib, words_path: Path, mh_path: Path, save_json: Path = None):
    summary = {"words_brain": {}, "multihop_brain": {}, "live_teach": {}}

    h = lib.ift5_brain_load(str(words_path).encode("utf-8"), 12)
    if not h:
        raise SystemExit(f"Failed to load words brain checkpoint: {words_path}")
    print("=" * 84)
    print(f"Starship IFT-5B Persistent Adult Brain Demo (Fresh Disk Reload) — {words_path.name}")
    print(f"  {brain_info_str(lib, h)}")
    print("=" * 84)

    print("\n[1] Static L=1 Printable-ASCII Recall (plasticity=OFF, 1.04% random chance):")
    l1_ok, l1_tot = 0, 0
    for k, exp in [("H", "1"), ("C", "6"), ("O", "8"), ("N", "7"), ("2+3", "5"), ("4+4", "8")]:
        got, pv, lat = query_seq(lib, h, k, resp_ticks=8, max_chars=2)
        ok = (got == exp)
        l1_tot += 1; l1_ok += int(ok)
        print(f"  {k:5s}? -> {repr(got or '<silent>'):10s} (exp {repr(exp):4s}) [voc={pv:.3f}, lat={lat}t]  {'OK' if ok else 'MISS'}")
    summary["words_brain"]["static_l1"] = [l1_ok, l1_tot]

    print("\n[2] Static L=2 Zero-Tokenizer 2-Character Word & 2-Digit Math Recall (0.01085% chance!):")
    l2_ok, l2_c1, l2_tot = 0, 0, 0
    l2_rows = []
    for k, exp in [
        ("Au", "Go"), ("Fe", "Ir"), ("Cu", "Cp"), ("Ag", "Si"),
        ("H2", "Wa"), ("7+8", "15"), ("6+7", "13"), ("9+5", "14"),
    ]:
        got, pv, lat = query_seq(lib, h, k, resp_ticks=8, max_chars=2)
        ok = (got == exp)
        c1 = (len(got) >= 1 and got[0] == exp[0])
        l2_tot += 1; l2_ok += int(ok); l2_c1 += int(c1)
        l2_rows.append({"key": k, "exp": exp, "got": got, "ok": ok, "c1_ok": c1})
        print(f"  {k:5s}? -> {repr(got or '<silent>'):10s} (exp {repr(exp):4s}) [voc={pv:.3f}, lat={lat}t]  {'EXACT OK' if ok else ('C1_ONLY' if c1 else 'MISS')}")
    summary["words_brain"]["static_l2"] = [l2_ok, l2_c1, l2_tot]
    summary["words_brain"]["static_l2_rows"] = l2_rows

    print("\n[3] Unseen Entity Abstention (Honest Silence Check):")
    unk_sil = 0
    for uk in ("Qx", "Vz", "9+9"):
        got, pv, lat = query_seq(lib, h, uk, resp_ticks=8, max_chars=2)
        sil = (got == "")
        unk_sil += int(sil)
        print(f"  {uk:5s}? -> {repr(got or '<silent>'):10s} [voc={pv:.3f}]  {'SILENT OK' if sil else 'FALSE SPEAK'}")
    summary["words_brain"]["unseen_silent"] = [unk_sil, 3]

    print("\n[4] Live Online `/teach` on Fresh Reloaded Brain (1-char, 2-char word, AND 2-hop pointer!):")
    teach_1c_ok = 0
    for k, v in [("K1", "9"), ("Li", "3")]:
        hc = lib.ift5_brain_load(str(words_path).encode("utf-8"), 12)
        rounds = ctypes.c_int(0); rbuf = ctypes.create_string_buffer(16); pv = ctypes.c_float(0.0)
        ok = lib.ift5_brain_teach_seq(hc, k.encode("ascii"), len(k), v.encode("ascii"), len(v),
                                      12, ctypes.byref(rounds), rbuf, ctypes.byref(pv))
        got = rbuf.value.decode("ascii", errors="ignore")
        teach_1c_ok += int(bool(ok))
        print(f"  /teach {k}={v} (L=1, r={rounds.value:2d}) -> {k}? = {repr(got or '<silent>')} [voc={pv.value:.3f}] {'OK' if ok else 'MISS'}")
        lib.ift5_brain_free(hc)
    summary["live_teach"]["l1_1char"] = [teach_1c_ok, 2]

    teach_2c_ok, teach_2c_c1 = 0, 0
    for k, v in [("Na", "So"), ("5+7", "12"), ("Zn", "Zi")]:
        hc = lib.ift5_brain_load(str(words_path).encode("utf-8"), 12)
        rounds = ctypes.c_int(0); rbuf = ctypes.create_string_buffer(16); pv = ctypes.c_float(0.0)
        ok = lib.ift5_brain_teach_seq(hc, k.encode("ascii"), len(k), v.encode("ascii"), len(v),
                                      16, ctypes.byref(rounds), rbuf, ctypes.byref(pv))
        got = rbuf.value.decode("ascii", errors="ignore")
        teach_2c_ok += int(bool(ok))
        teach_2c_c1 += int(len(got) >= 1 and got[0] == v[0])
        print(f"  /teach {k}={v} (L=2, r={rounds.value:2d}) -> {k}? = {repr(got or '<silent>')} [voc={pv.value:.3f}] {'EXACT OK' if ok else 'PARTIAL/MISS'}")
        lib.ift5_brain_free(hc)
    summary["live_teach"]["l2_2char"] = [teach_2c_ok, teach_2c_c1, 3]

    # Live 2-hop pointer deduction on reloaded multi-hop brain
    if mh_path.exists():
        hm = lib.ift5_brain_load(str(mh_path).encode("utf-8"), 12)
        print("\n" + "=" * 84)
        print(f"[5] Variable-Length Shared-Prefix Multi-Hop Adult Brain — {mh_path.name}")
        print(f"  {brain_info_str(lib, hm)}")
        print("=" * 84)
        mh1_ok, mh2_ok = 0, 0
        for k, exp in [("M", "G"), ("M1", "I"), ("M1A", "C"), ("M2", "N"), ("Au", "A"), ("Metal", "Z"), ("Metal1", "S"), ("X", "7")]:
            got, pv, lat = query_seq(lib, hm, k, resp_ticks=4, max_chars=1)
            ok = (got == exp); mh1_ok += int(ok)
            print(f"  [1H] {k:7s}? -> {repr(got or '<silent>'):10s} (exp {repr(exp)}) [voc={pv:.3f}] {'OK' if ok else 'MISS'}")
        for pk, chain, exp in [
            ("P", "P->M->G", "G"), ("P1", "P1->M1->I", "I"), ("P1A", "P1A->M1A->C", "C"),
            ("Ore", "Ore->Au->A", "A"), ("Ore1", "Ore1->Metal->Z", "Z"), ("Y", "Y->X->7", "7"),
        ]:
            got, pv, lat = query_seq(lib, hm, pk, resp_ticks=10, max_chars=1)
            ok = (got == exp); mh2_ok += int(ok)
            print(f"  [2H] {pk:7s}? ({chain:16s}) -> {repr(got or '<silent>'):10s} (exp {repr(exp)}) [voc={pv:.3f}, lat={lat}t] {'OK' if ok else 'MISS'}")
        summary["multihop_brain"]["static_1h"] = [mh1_ok, 8]
        summary["multihop_brain"]["static_2h"] = [mh2_ok, 6]

        # Live /teach 2-hop transitive deduction on reloaded multi-hop brain
        t2h_ok = 0
        for bk, val, pk in [("Q1", "4", "W1"), ("T9", "8", "U9")]:
            hc = lib.ift5_brain_load(str(mh_path).encode("utf-8"), 12)
            rounds = ctypes.c_int(0); rbuf = ctypes.create_string_buffer(16); pv = ctypes.c_float(0.0)
            lib.ift5_brain_teach_seq(hc, bk.encode("ascii"), len(bk), val.encode("ascii"), 1,
                                     12, ctypes.byref(rounds), rbuf, ctypes.byref(pv))
            g1, v1, _ = query_seq(lib, hc, bk, 4, 1)
            lib.ift5_brain_teach_pointer(hc, pk.encode("ascii"), len(pk), bk.encode("ascii"), len(bk), 6)
            g2, v2, l2 = query_seq(lib, hc, pk, 10, 1)
            ok = (g2 == val); t2h_ok += int(ok)
            print(f"  [Live /teach 2H] /teach {bk}={val} (r={rounds.value}) -> {bk}?={repr(g1)} | /teach >{pk} {bk} -> {pk}?={repr(g2 or '<silent>')} (exp {repr(val)}, lat={l2}t) {'OK' if ok else 'MISS'}")
            lib.ift5_brain_free(hc)
        summary["live_teach"]["multihop_2h"] = [t2h_ok, 2]
        lib.ift5_brain_free(hm)

    lib.ift5_brain_free(h)
    if save_json:
        save_json.write_text(json.dumps(summary, indent=2))
    return summary


def run_repl(lib, brain_path: Path):
    h = lib.ift5_brain_load(str(brain_path).encode("utf-8"), 12)
    if not h:
        raise SystemExit(f"Failed to load brain checkpoint: {brain_path}")
    print("=" * 84)
    print(f"Starship IFT-5B Interactive Brain REPL — {brain_path.name}")
    print(f"  {brain_info_str(lib, h)}")
    print("Commands: <key>? | /teach <key>=<val (1..3 chars)> | /teach ><ptr> <dst> | /info | /save | /quit")
    print("=" * 84)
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
                ok = lib.ift5_brain_save(h, str(brain_path).encode("utf-8"))
                print(f"  saved={bool(ok)} -> {brain_path.name}"); continue
            if s.startswith("/teach "):
                body = s[len("/teach "):].strip()
                if body.startswith(">"):
                    parts = body[1:].strip().split()
                    if len(parts) != 2:
                        print("  usage: /teach ><ptr> <dst>"); continue
                    pk, dk = parts
                    lib.ift5_brain_teach_pointer(h, pk.encode("ascii"), len(pk), dk.encode("ascii"), len(dk), 6)
                    got, pv, lat = query_seq(lib, h, pk, 10, 2)
                    print(f"  learned >{pk} {dk} | {pk}? -> {repr(got or '<silent>')} [voc={pv:.3f}, lat={lat}t]")
                elif "=" in body:
                    k, v = body.split("=", 1)
                    k = k.strip()
                    if not k or not (1 <= len(v) <= 3):
                        print("  usage: /teach <key>=<1..3 ASCII chars>"); continue
                    rounds = ctypes.c_int(0); rbuf = ctypes.create_string_buffer(16); pv = ctypes.c_float(0.0)
                    ok = lib.ift5_brain_teach_seq(h, k.encode("ascii"), len(k), v.encode("ascii"), len(v),
                                                  16, ctypes.byref(rounds), rbuf, ctypes.byref(pv))
                    got = rbuf.value.decode("ascii", errors="ignore")
                    print(f"  taught {k}={v} in {rounds.value} rounds | recall {k}? -> {repr(got or '<silent>')} [voc={pv.value:.3f}] ({'OK' if ok else 'PARTIAL'})")
                else:
                    print("  usage: /teach <key>=<val> OR /teach ><ptr> <dst>")
                continue
            key = s[:-1].strip() if s.endswith("?") else s
            got, pv, lat = query_seq(lib, h, key, 10, 2)
            print(f"  {key}? -> {repr(got or '<silent>')} [voc={pv:.3f}, lat={lat}t]")
    finally:
        lib.ift5_brain_free(h)


def main():
    ap = argparse.ArgumentParser(description="Starship IFT-5B Interactive Multi-Char & Multi-Hop ASCII Brain")
    ap.add_argument("--brain", type=Path, default=DEFAULT_WORDS_BRAIN)
    ap.add_argument("--mh-brain", type=Path, default=DEFAULT_MH_BRAIN)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--save-demo-json", type=Path, default=None)
    args = ap.parse_args()
    lib = load_lib()
    if args.demo:
        run_demo(lib, args.brain, args.mh_brain, args.save_demo_json)
    else:
        run_repl(lib, args.brain)


if __name__ == "__main__":
    main()
