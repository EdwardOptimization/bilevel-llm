#!/usr/bin/env python3
"""
Starship IFT-7 Interactive 4-Char Printable-ASCII Word & Live `/fork_teach` CLI (`talk_to_brain_v7.py`)
========================================================================================================
Talk directly to persistent adult `int8_nearest` living brains grown from UNMODIFIED frozen
StreamLM v16/v17/v19 DNA across `M = 96` printable-ASCII motor ports (`L=4` chance = `1 / 84,934,656`!):
  - Static 1/2/3/4-char English word recall (`Au? -> "Gold"`, `Fe? -> "Iron"`, `Pb? -> "Lead"`, ...)
  - Live `/fork_teach <key>=<val>`: forks the adult brain into `Clone-Alpha` & `Clone-Beta`
    in `< 0.1s`, teaches `Clone-Alpha` a brand-new fact, captures `Clone-Alpha`'s actual spoken
    ASCII utterance (0 weight copy, 0 oracle substitution!), streams it acoustically into
    `Clone-Beta`, and verifies `Clone-Beta` learned the discovery purely via speech!

Usage:
  python3 ift7_living_brain/talk_to_brain_v7.py --demo
  python3 ift7_living_brain/talk_to_brain_v7.py --brain /path/to/adult_ift7_ascii96_4char_N16384.brain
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
IFT7_DIR  = Path(__file__).resolve().parent
SO_DIR    = Path("/tmp/ift7_so")
SO_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_BRAIN_DIR   = Path(os.environ.get("IFT7_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
DEFAULT_WORDS_BRAIN = DEFAULT_BRAIN_DIR / "adult_ift7_ascii96_4char_N16384.brain"
DEFAULT_FORK_BRAIN  = DEFAULT_BRAIN_DIR / "adult_ift7_v16_s3_s101_H16_fork_base_N16384.brain"


def load_lib() -> ctypes.CDLL:
    src = IFT7_DIR / "engine" / "ift7_engine.cpp"
    hdr = IFT7_DIR / "core" / "nvme_v19_living_brain_ift7.hpp"
    so  = SO_DIR / "libift7_engine.so"
    newest = max(src.stat().st_mtime, hdr.stat().st_mtime)
    if not so.exists() or so.stat().st_mtime < newest:
        subprocess.run([
            "g++", "-O3", "-march=native", "-ffp-contract=off", "-fopenmp",
            "-shared", "-fPIC", "-std=c++17", str(src), "-o", str(so),
        ], check=True)
    lib = ctypes.CDLL(str(so))
    lib.ift7_brain_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ift7_brain_load.restype  = ctypes.c_void_p
    lib.ift7_brain_fork.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    lib.ift7_brain_fork.restype  = ctypes.c_void_p
    lib.ift7_brain_free.argtypes = [ctypes.c_void_p]
    lib.ift7_brain_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.ift7_brain_save.restype  = ctypes.c_int
    lib.ift7_brain_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.ift7_brain_query_seq.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.ift7_brain_query_seq.restype = ctypes.c_int
    lib.ift7_brain_teach_seq.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.POINTER(ctypes.c_float),
    ]
    lib.ift7_brain_teach_seq.restype = ctypes.c_int
    lib.ift7_brain_listen_utterance.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    return lib


def brain_info_str(lib, h) -> str:
    n, hc, pv, fl, spnz = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    tick = ctypes.c_uint64()
    ginh, df, w127 = ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
    lib.ift7_brain_info(h, ctypes.byref(n), ctypes.byref(hc), ctypes.byref(pv), ctypes.byref(fl),
                        ctypes.byref(tick), ctypes.byref(ginh), ctypes.byref(df), ctypes.byref(w127),
                        ctypes.byref(spnz))
    dna_b = (hc.value * 31 + 6) * 4
    m1 = bool(fl.value & 2)
    som = bool(fl.value & 4)
    return (f"Frozen DNA H={hc.value} ({dna_b:,} B, pv={pv.value}, M1={int(m1)}, som={int(som)}) | "
            f"N={n.value:,} int8 (deep={100*df.value:.1f}%) | age={tick.value:,}t | "
            f"spNZ={spnz.value} | |w|=127: {w127.value:.3f}%")


def query_seq(lib, h, key: str, resp_ticks: int = 12, max_chars: int = 4):
    buf = ctypes.create_string_buffer(32)
    pv = ctypes.c_float(0.0)
    lat = ctypes.c_int(-1)
    kb = key.encode("ascii", errors="ignore")
    lib.ift7_brain_query_seq(h, kb, len(kb), resp_ticks, max_chars, 0, 1, buf, ctypes.byref(pv), ctypes.byref(lat))
    return buf.value.decode("ascii", errors="ignore"), float(pv.value), int(lat.value)


def do_fork_teach(lib, h_base, key: str, val: str):
    """
    Live `/fork_teach`:
      1) Fork adult brain into Clone-Alpha and Clone-Beta (< 0.1s).
      2) Teach Clone-Alpha `key=val` via physical metabolic consequence.
      3) Capture Clone-Alpha's ACTUAL spoken output (`plasticity=OFF`, 0 oracle!).
      4) Stream Clone-Alpha's spoken ASCII acoustically to Clone-Beta (`SPK_PEER=0`, 0 weight copy!).
      5) Query Clone-Beta (`plasticity=OFF`) to verify peer cultural transmission!
    """
    fa, fb = ctypes.c_double(0.0), ctypes.c_double(0.0)
    h_a = lib.ift7_brain_fork(h_base, None, 12, ctypes.byref(fa))
    h_b = lib.ift7_brain_fork(h_base, None, 12, ctypes.byref(fb))
    kb, vb = key.encode("ascii"), val.encode("ascii")

    beta_pre, _, _ = query_seq(lib, h_b, key, 6, len(val))
    rounds = ctypes.c_int(0); rbuf = ctypes.create_string_buffer(16); pv = ctypes.c_float(0.0)
    lib.ift7_brain_teach_seq(h_a, kb, len(kb), vb, len(vb), 16, ctypes.byref(rounds), rbuf, ctypes.byref(pv))
    alpha_spoke, _, _ = query_seq(lib, h_a, key, 8, len(val))

    if alpha_spoke:
        sb = alpha_spoke.encode("ascii")
        lib.ift7_brain_listen_utterance(h_b, kb, len(kb), sb, len(sb), 0, 14)

    beta_post, bv, blat = query_seq(lib, h_b, key, 8, len(val))
    lib.ift7_brain_free(h_a)
    lib.ift7_brain_free(h_b)
    return {
        "key": key, "exp": val,
        "fork_ms": round(500.0 * (fa.value + fb.value), 2),
        "alpha_rounds": int(rounds.value),
        "alpha_spoke": alpha_spoke,
        "beta_pre": beta_pre,
        "beta_post": beta_post,
        "ok": (beta_post == val),
    }


def run_demo(lib, words_path: Path, fork_path: Path, save_json: Path = None):
    summary = {"words_4char_brain": {}, "live_fork_teach": []}

    h = lib.ift7_brain_load(str(words_path).encode("utf-8"), 12)
    if not h:
        raise SystemExit(f"Failed to load 4-char words brain: {words_path}")
    print("=" * 92)
    print(f"Starship IFT-7 Persistent Adult 4-Char ASCII Brain Demo — {words_path.name}")
    print(f"  {brain_info_str(lib, h)}")
    print("=" * 92)

    print("\n[1] Static L=4 Zero-Tokenizer 4-Char English Word Recall (1 / 84,934,656 blind chance!):")
    l4_ok = l4_p3 = l4_p2 = l4_c1 = 0
    rows = []
    for k, exp in [
        ("Au", "Gold"), ("Ag", "Silv"), ("Fe", "Iron"), ("Pb", "Lead"),
        ("Zn", "Zinc"), ("Cu", "Copp"), ("NaCl", "Salt"), ("H2O", "Aqua"),
    ]:
        got, pv, lat = query_seq(lib, h, k, resp_ticks=12, max_chars=4)
        ok = (got == exp)
        p3 = (len(got) >= 3 and got[:3] == exp[:3])
        p2 = (len(got) >= 2 and got[:2] == exp[:2])
        c1 = (len(got) >= 1 and got[0] == exp[0])
        l4_ok += int(ok); l4_p3 += int(p3); l4_p2 += int(p2); l4_c1 += int(c1)
        rows.append({"key": k, "exp": exp, "got": got, "exact": ok, "p3": p3, "p2": p2, "c1": c1})
        tag = "EXACT 4-CHAR!" if ok else ("PREFIX-3" if p3 else ("PREFIX-2" if p2 else ("C1" if c1 else "MISS")))
        print(f"  [L=4] {k:5s}? -> {repr(got or '<silent>'):10s} (exp {repr(exp):6s}) [voc={pv:.3f}, lat={lat}t]  {tag}")
    summary["words_4char_brain"]["static_l4"] = [l4_ok, l4_p3, l4_p2, l4_c1, 8]
    summary["words_4char_brain"]["static_l4_rows"] = rows

    print("\n[2] Static L=3 & Unseen Abstention Check:")
    l3_ok = 0
    for k, exp in [("Sn", "Tin"), ("Mg", "Mag"), ("16*7", "112"), ("12*9", "108")]:
        got, pv, lat = query_seq(lib, h, k, 10, 3)
        ok = (got == exp); l3_ok += int(ok)
        print(f"  [L=3] {k:5s}? -> {repr(got or '<silent>'):10s} (exp {repr(exp):5s})  {'EXACT' if ok else 'MISS'}")
    unk_sil = 0
    for uk in ("Qx", "Vz", "9*9"):
        got, pv, _ = query_seq(lib, h, uk, 8, 4)
        sil = (got == ""); unk_sil += int(sil)
        print(f"  [UNK] {uk:5s}? -> {repr(got or '<silent>'):10s} [voc={pv:.3f}]  {'SILENT OK' if sil else 'FALSE SPEAK'}")
    summary["words_4char_brain"]["static_l3"] = [l3_ok, 4]
    summary["words_4char_brain"]["unseen_silent"] = [unk_sil, 3]
    lib.ift7_brain_free(h)

    if fork_path.exists():
        hf = lib.ift7_brain_load(str(fork_path).encode("utf-8"), 12)
        print("\n" + "=" * 92)
        print(f"[3] Live `/fork_teach` Zero-Weight-Copy Peer Acoustic Cultural Dialogue — {fork_path.name}")
        print(f"  {brain_info_str(lib, hf)}")
        print("=" * 92)
        ft_ok = 0
        for k, v in [("F1", "7"), ("F2", "9"), ("F3", "Q"), ("F4", "m")]:
            res = do_fork_teach(lib, hf, k, v)
            ft_ok += int(res["ok"])
            summary["live_fork_teach"].append(res)
            print(
                f"  /fork_teach {k}={v} (fork={res['fork_ms']:4.1f}ms) | Beta_pre={repr(res['beta_pre'] or '<sil>'):6s} "
                f"| Alpha_spoke={repr(res['alpha_spoke'] or '<sil>'):6s} (r={res['alpha_rounds']:2d}) "
                f"-> Beta_post={repr(res['beta_post'] or '<sil>'):6s}  {'PEER LEARNED OK!' if res['ok'] else 'MISS'}"
            )
        summary["live_fork_teach_score"] = [ft_ok, 4]
        lib.ift7_brain_free(hf)

    if save_json:
        save_json.write_text(json.dumps(summary, indent=2))
    return summary


def run_repl(lib, brain_path: Path):
    h = lib.ift7_brain_load(str(brain_path).encode("utf-8"), 12)
    if not h:
        raise SystemExit(f"Failed to load brain checkpoint: {brain_path}")
    print("=" * 92)
    print(f"Starship IFT-7 Interactive Brain REPL — {brain_path.name}")
    print(f"  {brain_info_str(lib, h)}")
    print("Commands: <key>? | /teach <key>=<1..4 chars> | /fork_teach <key>=<val> | /info | /save | /quit")
    print("=" * 92)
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
                ok = lib.ift7_brain_save(h, str(brain_path).encode("utf-8"))
                print(f"  saved={bool(ok)} -> {brain_path.name}"); continue
            if s.startswith("/fork_teach ") and "=" in s:
                k, v = s[len("/fork_teach "):].split("=", 1)
                res = do_fork_teach(lib, h, k.strip(), v.strip())
                print(f"  fork={res['fork_ms']}ms | Alpha spoke {repr(res['alpha_spoke'])} -> Beta learned {repr(res['beta_post'])} ({'OK' if res['ok'] else 'MISS'})")
                continue
            if s.startswith("/teach ") and "=" in s:
                k, v = s[len("/teach "):].split("=", 1)
                k = k.strip()
                if not k or not (1 <= len(v) <= 4):
                    print("  usage: /teach <key>=<1..4 ASCII chars>"); continue
                rounds = ctypes.c_int(0); rbuf = ctypes.create_string_buffer(16); pv = ctypes.c_float(0.0)
                ok = lib.ift7_brain_teach_seq(h, k.encode("ascii"), len(k), v.encode("ascii"), len(v),
                                              20, ctypes.byref(rounds), rbuf, ctypes.byref(pv))
                got = rbuf.value.decode("ascii", errors="ignore")
                print(f"  taught {k}={v} in {rounds.value} rounds | {k}? -> {repr(got or '<silent>')} ({'OK' if ok else 'PARTIAL'})")
                continue
            key = s[:-1].strip() if s.endswith("?") else s
            got, pv, lat = query_seq(lib, h, key, 12, 4)
            print(f"  {key}? -> {repr(got or '<silent>')} [voc={pv:.3f}, lat={lat}t]")
    finally:
        lib.ift7_brain_free(h)


def main():
    ap = argparse.ArgumentParser(description="Starship IFT-7 Interactive 4-Char ASCII & Live /fork_teach CLI")
    ap.add_argument("--brain", type=Path, default=DEFAULT_WORDS_BRAIN)
    ap.add_argument("--fork-brain", type=Path, default=DEFAULT_FORK_BRAIN)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--save-demo-json", type=Path, default=None)
    args = ap.parse_args()
    lib = load_lib()
    if args.demo:
        run_demo(lib, args.brain, args.fork_brain, args.save_demo_json)
    else:
        run_repl(lib, args.brain)


if __name__ == "__main__":
    main()
