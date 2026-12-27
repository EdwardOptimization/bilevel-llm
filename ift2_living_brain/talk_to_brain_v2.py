#!/usr/bin/env python3
"""
Interactive & Demo CLI for Starship IFT-2B Zero-Retrain 96-ASCII Living Brain
=============================================================================
Loads `adult_ascii_zero_retrain.brain` (N=4,096 int8_nearest, M=96 full printable-ASCII
motor channels, cultivated from W_0 = 0 using UNMODIFIED FROZEN 1,984 B StreamLM v12 DNA
— ZERO DNA retraining, ZERO tokenizers, ZERO Softmax, ZERO KV-cache!) and lets you query
or teach brand-new rules online via `/teach prompt=char` (e.g. `/teach 5+4=9`, `/teach Z=9`).

Usage:
  python3 ift2_living_brain/talk_to_brain_v2.py --demo
  python3 ift2_living_brain/talk_to_brain_v2.py
  python3 ift2_living_brain/talk_to_brain_v2.py --brain path/to/adult_ascii_zero_retrain.brain
"""
import argparse
import ctypes
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
IFT2_DIR  = REPO_ROOT / "ift2_living_brain"
SO_DIR    = Path("/tmp/ift2_so")
SO_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_BRAIN = Path(
    os.environ.get("IFT2_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains"))
) / "adult_ascii_zero_retrain.brain"


def ensure_lib() -> ctypes.CDLL:
    src = IFT2_DIR / "engine" / "ift2b_port_invariance.cpp"
    so  = SO_DIR / "libift2b_port.so"
    hdrs = [IFT2_DIR / "core" / "port_invariant_ascii_ift2.hpp",
            IFT2_DIR / "core" / "nvme_living_brain_ift2.hpp"]
    newest = max([src.stat().st_mtime] + [h.stat().st_mtime for h in hdrs])
    if not so.exists() or so.stat().st_mtime < newest:
        subprocess.run(
            ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
             "-std=c++17", str(src), "-o", str(so)],
            check=True,
        )
    lib = ctypes.CDLL(str(so))
    f32_p = ctypes.POINTER(ctypes.c_float)
    u64_p = ctypes.POINTER(ctypes.c_uint64)

    lib.ift2p_brain_load.argtypes = [ctypes.c_char_p]
    lib.ift2p_brain_load.restype  = ctypes.c_void_p
    lib.ift2p_brain_free.argtypes = [ctypes.c_void_p]
    lib.ift2p_brain_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), u64_p,
        f32_p, f32_p, f32_p,
    ]
    lib.ift2p_brain_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.ift2p_brain_save.restype  = ctypes.c_int
    lib.ift2p_brain_prompt.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, f32_p,
    ]
    lib.ift2p_brain_prompt.restype = ctypes.c_int
    lib.ift2p_brain_teach.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_uint8, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, f32_p,
    ]
    lib.ift2p_brain_teach.restype = ctypes.c_int
    return lib


def get_info(lib, handle):
    nmax, nawake, mports, mode, dver = (ctypes.c_int() for _ in range(5))
    tk = ctypes.c_uint64()
    gi, w127, s2p = ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
    lib.ift2p_brain_info(
        handle, ctypes.byref(nmax), ctypes.byref(nawake), ctypes.byref(mports),
        ctypes.byref(mode), ctypes.byref(dver), ctypes.byref(tk),
        ctypes.byref(gi), ctypes.byref(w127), ctypes.byref(s2p),
    )
    return {
        "nmax": nmax.value, "nawake": nawake.value, "mports": mports.value,
        "mode": "fp32" if mode.value == 0 else "int8_nearest",
        "dna_ver": dver.value, "dna_bytes": 1992 if dver.value == 13 else 1984,
        "tick": tk.value, "g_inh": gi.value, "w127_pct": w127.value, "s2_pct": s2p.value,
    }


def ask(lib, handle, prompt: str, plast: bool = False):
    buf = ctypes.create_string_buffer(16)
    pv = ctypes.c_float(0.0)
    pb = prompt.encode("ascii", errors="ignore")
    n = lib.ift2p_brain_prompt(handle, pb, len(pb), 3, 1 if plast else 0, 1, buf, ctypes.byref(pv))
    return buf.raw[:n].decode("ascii", errors="replace"), float(pv.value)


def teach(lib, handle, prompt: str, target_ch: str, max_rounds: int = 10):
    if not target_ch:
        return False, 0, "", 0.0
    pb = prompt.encode("ascii", errors="ignore")
    rnds = ctypes.c_int(0)
    rc = ctypes.create_string_buffer(4)
    pv = ctypes.c_float(0.0)
    ok = lib.ift2p_brain_teach(handle, pb, len(pb), ord(target_ch[0]), max_rounds, ctypes.byref(rnds), rc, ctypes.byref(pv))
    return bool(ok), int(rnds.value), rc.value.decode("ascii", errors="replace"), float(pv.value)


def run_demo(lib, handle, brain_path: Path):
    info = get_info(lib, handle)
    print("=" * 78)
    print("  Starship IFT-2B Zero-Retrain 96-ASCII Living Brain -- Honest Flight Demo")
    print(f"  File  : {brain_path.name} ({brain_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"  Brain : N={info['nawake']}/{info['nmax']} ({info['mode']}) | M={info['mports']} ASCII ports (chance={100.0/info['mports']:.2f}%)")
    print(f"  DNA   : FROZEN StreamLM v{info['dna_ver']} ({info['dna_bytes']} B, ZERO retraining!) | tick={info['tick']} | w127={info['w127_pct']:.3f}%")
    print("=" * 78)

    sections = [
        ("Seen 96-ASCII Arithmetic (1.04% random chance)", [
            ("1+2=", "3"), ("2+4=", "6"), ("3+5=", "8"), ("7-3=", "4"),
            ("9-2=", "7"), ("4+5=", "9"), ("8-6=", "2"), ("5-4=", "1"),
        ]),
        ("Seen 96-ASCII Chemistry & Logic (Upper/Lower/Digits)", [
            ("Au=", "G"), ("Fe=", "I"), ("Ag=", "S"), ("Na=", "N"),
            ("1&1=", "T"), ("1&0=", "F"), ("0|1=", "T"), ("0|0=", "F"),
            ("x>y?", "y"), ("a->?", "b"),
        ]),
        ("Unseen Held-Out Prompts (Epistemic Silence Check)", [
            ("5+4=", ""), ("Z=", ""), ("Zn=", ""), ("6-5=", ""), ("K=", ""),
        ]),
    ]
    for title, items in sections:
        print(f"\n[{title}]")
        for p, tgt in items:
            rep, pv = ask(lib, handle, p, plast=False)
            disp = rep if rep else "<silence>"
            if tgt == "":
                verdict = "SILENT" if rep == "" else f"BABBLE({rep!r})"
            else:
                verdict = "EXACT" if rep == tgt else f"MISS(exp {tgt!r})"
            print(f"  you> {p:7s}  brain> {disp:10s} (voc={pv:.2f})  [{verdict}]")

    print("\n[Live Online /teach Using Unmodified Frozen 1,984 B v12 DNA (Zero Backprop)]")
    for p, val in [("5+4=", "9"), ("Z=", "9"), ("Zn=", "Z"), ("6-5=", "1"), ("K=", "P")]:
        before, _ = ask(lib, handle, p, plast=False)
        ok, rnds, after, pv = teach(lib, handle, p, val, max_rounds=10)
        b_disp = before if before else "<silence>"
        a_disp = after if after else "<silence>"
        print(f"  /teach {p}{val:2s}  before={b_disp:10s} -> after={a_disp:10s} (rounds={rnds:2d}, voc={pv:.2f}) [{'LEARNED' if ok else 'MISS'}]")

    print("\n[Post-/teach Retention Check on Pre-Existing 96-ASCII Rules]")
    for p, tgt in [("2+4=", "6"), ("7-3=", "4"), ("Au=", "G"), ("Fe=", "I"), ("1&1=", "T"), ("a->?", "b")]:
        rep, _ = ask(lib, handle, p, plast=False)
        print(f"  you> {p:7s}  brain> {rep or '<silence>':10s}  [{'RETAINED' if rep == tgt else 'DRIFT(' + tgt + ')'}]")


def run_repl(lib, handle, brain_path: Path):
    info = get_info(lib, handle)
    plast = False
    print("=" * 74)
    print(f"  Starship IFT-2B Zero-Retrain 96-ASCII Brain REPL ({brain_path.name})")
    print(f"  N={info['nawake']}/{info['nmax']} {info['mode']} | M={info['mports']} ports | FROZEN v{info['dna_ver']} ({info['dna_bytes']} B)")
    print("  Commands: /teach prompt=char | /plastic on|off | /info | /save | /quit")
    print("=" * 74)
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line in ("/quit", "/exit", "quit", "exit"):
            break
        if line == "/info":
            i = get_info(lib, handle)
            print(f"  [info] N={i['nawake']}/{i['nmax']} M={i['mports']} {i['mode']} tick={i['tick']} "
                  f"g_inh={i['g_inh']:.3f} w127={i['w127_pct']:.3f}% S2={i['s2_pct']:.2f}% plastic={'on' if plast else 'off'}")
            continue
        if line.startswith("/plastic"):
            arg = line.split()[1].lower() if len(line.split()) > 1 else ""
            if arg in ("on", "1", "true"): plast = True
            elif arg in ("off", "0", "false"): plast = False
            print(f"  [plasticity] {'ON' if plast else 'OFF'}")
            continue
        if line == "/save":
            ok = lib.ift2p_brain_save(handle, str(brain_path).encode("utf-8"))
            print(f"  [save] {'OK' if ok else 'FAILED'} -> {brain_path.name}")
            continue
        if line.startswith("/teach "):
            body = line[len("/teach "):].strip()
            if "=" not in body:
                print("  [usage] /teach prompt=char  (e.g. /teach 5+4=9 or /teach Z=9)")
                continue
            k, v = body.rsplit("=", 1)
            k = k.strip() + "="
            v = v.strip()
            if not v:
                print("  [usage] /teach prompt=char  (missing target character)")
                continue
            ok, rnds, after, pv = teach(lib, handle, k, v[0], max_rounds=10)
            print(f"  [teach] {k}{v[0]} -> immediate recall={after!r} (rounds={rnds}, voc={pv:.2f}) [{'OK' if ok else 'MISS'}]")
            continue
        rep, pv = ask(lib, handle, line, plast=plast)
        disp = rep if rep else "<silence>"
        print(f"  brain> {disp}  (peak_voc={pv:.2f})")


def main():
    ap = argparse.ArgumentParser(description="Talk to Starship IFT-2B Zero-Retrain 96-ASCII Living Brain")
    ap.add_argument("--brain", type=Path, default=DEFAULT_BRAIN, help="Path to adult_ascii_zero_retrain.brain")
    ap.add_argument("--demo", action="store_true", help="Run non-interactive honest verification demo")
    args = ap.parse_args()

    if not args.brain.exists():
        sys.stderr.write(f"ERROR: persistent brain file not found: {args.brain}\n")
        sys.exit(1)

    lib = ensure_lib()
    handle = lib.ift2p_brain_load(str(args.brain).encode("utf-8"))
    if not handle:
        sys.stderr.write(f"ERROR: failed to load persistent brain: {args.brain}\n")
        sys.exit(1)
    try:
        if args.demo:
            run_demo(lib, handle, args.brain)
        else:
            run_repl(lib, handle, args.brain)
    finally:
        lib.ift2p_brain_free(handle)


if __name__ == "__main__":
    main()
