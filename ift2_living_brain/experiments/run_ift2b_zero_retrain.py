#!/usr/bin/env python3
"""
Starship IFT-2B: 100% Zero-Retrain Port-Count Invariance Flight Test
                 (M = 8 -> 42 -> 96 Printable-ASCII Motor Channels)
====================================================================
ZERO DNA evolution, ZERO DNA edits!
Tests the Homogeneous Current-Invariance Theorem ("所有输入输出都是电流"):
  - Unmodified frozen StreamLM v12 (1,984 B) & v13 (1,992 B) DNA evolved ONLY on
    8 toy symbols (@#$%&*+=) immediately generalizes with 0 bytes of retraining to
    42-channel and 96-channel FULL Printable-ASCII motor outputs (1.04% random chance!)
    as long as reading/prose bytes excite ONLY Cochlea [0..47] and ONLY vocalized
    target demonstrations excite Motor-Echo [48..48+M)!
  - Also includes the smoking-gun control (`leak_prose_to_motor=1`) proving why
    IFT-1B collapsed at 0% zero-retrain when prose bytes polluted motor channels.
  - Cultivates persistent `adult_ascii_zero_retrain.brain` (N=4,096 int8, M=96,
    unmodified frozen 1,984 B v12 DNA) from W_0 = 0, reloads it from disk, and
    verifies both static recall AND live online `/teach` (`5+4=9`, `Z=9`, `Zn=Z`, `6-5=1`)!
"""
import ctypes
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
IFT2_DIR  = REPO_ROOT / "ift2_living_brain"
DNA_DIR   = IFT2_DIR / "dna"
RES_DIR   = IFT2_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

BRAIN_DIR = Path(os.environ.get("IFT2_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

SO_DIR = Path("/tmp/ift2_so")
SO_DIR.mkdir(parents=True, exist_ok=True)

PROSE_SNIPPETS = [
    " The quiet valley held clear water near the stone ridge. ",
    " Bright light crossed the northern ridge before dawn arrived. ",
    " Every steady signal travels along the dark copper wire. ",
    " Fresh wind moved across the tall pines beside the river. ",
    " Simple rules govern motion energy and living memory. ",
    " A calm observer records facts without wasted effort. ",
]

# M = 8 rules (12.5% random chance, exact StreamLM v12/v13 alphabet)
RULES_M8 = [
    ("alpha ", "@"), ("bravo ", "#"), ("delta ", "$"), ("gamma ", "%"),
    ("kappa ", "&"), ("omega ", "*"), ("sigma ", "+"), ("theta ", "="),
]

# M = 42 rules (2.38% random chance, lowercase alphanumeric + math)
RULES_M42 = [
    ("1+2=", "3"), ("2+4=", "6"), ("3+5=", "8"), ("7-3=", "4"),
    ("9-2=", "7"), ("4+5=", "9"), ("8-6=", "2"), ("5-4=", "1"),
    ("au=",  "g"), ("fe=",  "i"), ("cu=",  "c"), ("na=",  "s"),
    ("1&1=", "t"), ("1&0=", "f"), ("0|1=", "t"), ("0|0=", "f"),
]

# M = 96 rules (1.04% random chance -- FULL 96 Printable-ASCII: digits, upper, lower, symbols!)
RULES_M96_16 = [
    ("1+2=", "3"), ("2+4=", "6"), ("3+5=", "8"), ("7-3=", "4"),
    ("9-2=", "7"), ("4+5=", "9"), ("8-6=", "2"), ("5-4=", "1"),
    ("Au=",  "G"), ("Fe=",  "I"), ("Ag=",  "S"), ("Na=",  "N"),
    ("1&1=", "T"), ("1&0=", "F"), ("0|1=", "T"), ("0|0=", "F"),
]

# Adult 96-ASCII Brain Curriculum (20 seen deterministic rules across digits, uppercase, lowercase, symbols + 5 unseen!)
ADULT_96_SEEN = [
    # Arithmetic (8)
    ("1+2=", "3"), ("2+4=", "6"), ("3+5=", "8"), ("7-3=", "4"),
    ("9-2=", "7"), ("4+5=", "9"), ("8-6=", "2"), ("5-4=", "1"),
    # Chemistry & Constants (6) -- Uppercase + digit targets across full 96-ASCII!
    ("Au=",  "G"), ("Fe=",  "I"), ("Ag=",  "S"), ("Na=",  "N"), ("He=", "H"), ("Pi=", "3"),
    # Logic & Symbol Rules (6) -- Uppercase + lowercase + punctuation targets!
    ("1&1=", "T"), ("1&0=", "F"), ("0|1=", "T"), ("0|0=", "F"), ("x>y?", "y"), ("a->?", "b"),
]

ADULT_96_UNSEEN = [
    ("5+4=", ""), ("Z=", ""), ("Zn=", ""), ("6-5=", ""), ("K=", ""),
]

LIVE_TEACH_96 = [
    ("5+4=", "9"),
    ("Z=",   "9"),
    ("Zn=",  "Z"),
    ("6-5=", "1"),
    ("K=",   "P"),
]


class StreamFlightMetrics(ctypes.Structure):
    _fields_ = [
        ("query_acc",       ctypes.c_float),
        ("spoken_prec",     ctypes.c_float),
        ("spoke_rate",      ctypes.c_float),
        ("prose_silence",   ctypes.c_float),
        ("late_query_acc",  ctypes.c_float),
        ("w_sat_127_pct",   ctypes.c_float),
        ("s2_consol_pct",   ctypes.c_float),
        ("g_inh_final",     ctypes.c_float),
        ("mean_active_hid", ctypes.c_float),
        ("bytes_per_sec",   ctypes.c_float),
        ("wall_sec",        ctypes.c_float),
        ("queries_tot",     ctypes.c_int),
        ("queries_ok",      ctypes.c_int),
        ("queries_spoke",   ctypes.c_int),
        ("repro_total",     ctypes.c_int),
        ("resusc_total",    ctypes.c_int),
    ]


def char_to_port_idx(ch: str, M: int) -> int:
    u8 = ord(ch)
    if M == 8:
        tbl = "@#$%&*+="
        return tbl.find(ch)
    if M == 42:
        c = ch.lower()
        tbl = "0123456789abcdefghijklmnopqrstuvwxyz+-=? \n"
        return tbl.find(c)
    if M == 96:
        if 32 <= u8 <= 126:
            return u8 - 32
        if u8 == 10:
            return 95
    return -1


def compile_and_load() -> ctypes.CDLL:
    src = IFT2_DIR / "engine" / "ift2b_port_invariance.cpp"
    so  = SO_DIR / "libift2b_port.so"
    hdrs = [IFT2_DIR / "core" / "port_invariant_ascii_ift2.hpp",
            IFT2_DIR / "core" / "nvme_living_brain_ift2.hpp"]
    newest = max([src.stat().st_mtime] + [h.stat().st_mtime for h in hdrs])
    if not so.exists() or so.stat().st_mtime < newest:
        cmd = [
            "g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
            "-std=c++17", str(src), "-o", str(so),
        ]
        print("[build]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so))
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p  = ctypes.POINTER(ctypes.c_uint8)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    u64_p = ctypes.POINTER(ctypes.c_uint64)

    lib.ift2b_run_port_stream.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        u8_p, i16_p, i16_p,
        ctypes.c_char_p, ctypes.POINTER(StreamFlightMetrics),
    ]
    lib.ift2b_run_port_stream.restype = ctypes.c_int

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


def build_continuous_stream(rules, M: int, total_bytes: int, seed: int = 2026):
    """
    Build a continuous deterministic stream of English prose interleaved with:
      - Vocal teaching demonstrations: `<prompt><target_char>` where `demo_idx` is
        >= 0 ONLY on `<target_char>` (NEVER on prose or `<prompt>`!)
      - Active query windows: `<prompt>` followed by 3 silent query ticks (`u8=0`, `q_target=tgt_idx`)
    Exact same stream ecology structure as StreamLM v12/v13!
    """
    rng = np.random.default_rng(seed)
    u8_list = []
    demo_list = []
    qtgt_list = []

    def push_prose(text: str):
        for ch in text:
            u8_list.append(ord(ch))
            demo_list.append(-1)
            qtgt_list.append(-1)

    def push_teach(prompt: str, ans_ch: str):
        for ch in prompt:
            u8_list.append(ord(ch))
            demo_list.append(-1)
            qtgt_list.append(-1)
        idx = char_to_port_idx(ans_ch, M)
        assert idx >= 0, f"Char {ans_ch!r} not in M={M} alphabet!"
        u8_list.append(ord(ans_ch))
        demo_list.append(idx)   # Motor-echo fires ONLY on vocalized answer char!
        qtgt_list.append(-1)
        push_prose(". ")

    def push_query(prompt: str, ans_ch: str):
        for ch in prompt:
            u8_list.append(ord(ch))
            demo_list.append(-1)
            qtgt_list.append(-1)
        idx = char_to_port_idx(ans_ch, M)
        for _ in range(3):
            u8_list.append(0)
            demo_list.append(-1)
            qtgt_list.append(idx)
        push_prose(" ")

    # Warm-up prose
    push_prose(PROSE_SNIPPETS[0])
    step_i = 0
    while len(u8_list) < total_bytes:
        order = rng.permutation(len(rules))
        for ridx in order:
            if len(u8_list) >= total_bytes:
                break
            p, a = rules[int(ridx)]
            # Interleave short English prose, vocal teaching demo, prose gap, and query!
            push_prose(PROSE_SNIPPETS[step_i % len(PROSE_SNIPPETS)][:24])
            if step_i % 3 != 2:
                push_teach(p, a)
            push_prose(PROSE_SNIPPETS[(step_i + 2) % len(PROSE_SNIPPETS)][:20])
            push_query(p, a)
            step_i += 1

    T = total_bytes
    return (
        np.asarray(u8_list[:T], dtype=np.uint8),
        np.asarray(demo_list[:T], dtype=np.int16),
        np.asarray(qtgt_list[:T], dtype=np.int16),
    )


def run_stream_arm(lib, dna_path: Path, dna_ver: int, M: int, rules, total_bytes: int,
                   N_max: int = 4096, leak_prose: int = 0, seed: int = 20261227,
                   save_path: Path = None):
    dna = np.fromfile(dna_path, dtype=np.float32)
    u8, demo, qtgt = build_continuous_stream(rules, M, total_bytes, seed=seed ^ M)
    m = StreamFlightMetrics()
    sp = str(save_path).encode("utf-8") if save_path is not None else None
    ok = lib.ift2b_run_port_stream(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        dna_ver, 16, 16,
        N_max, M, 1, ctypes.c_uint64(seed),
        leak_prose, len(u8),
        u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        demo.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        qtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        sp, ctypes.byref(m),
    )
    assert ok == 1
    return {
        "dna_file": dna_path.name,
        "dna_bytes": int(dna.size * 4),
        "dna_version": dna_ver,
        "M_ports": M,
        "chance_pct": round(100.0 / M, 2),
        "K_rules": len(rules),
        "N_max": N_max,
        "total_bytes": total_bytes,
        "leak_prose_to_motor": bool(leak_prose),
        "query_acc_pct": round(100.0 * float(m.query_acc), 1),
        "late_query_acc_pct": round(100.0 * float(m.late_query_acc), 1),
        "spoken_prec_pct": round(100.0 * float(m.spoken_prec), 1),
        "spoke_rate_pct": round(100.0 * float(m.spoke_rate), 1),
        "prose_silence_pct": round(100.0 * float(m.prose_silence), 1),
        "queries_ok": int(m.queries_ok),
        "queries_tot": int(m.queries_tot),
        "repro_total": int(m.repro_total),
        "resusc_total": int(m.resusc_total),
        "w_sat_127_pct": round(float(m.w_sat_127_pct), 4),
        "s2_consol_pct": round(float(m.s2_consol_pct), 3),
        "g_inh_final": round(float(m.g_inh_final), 4),
        "mean_active_hid": round(float(m.mean_active_hid), 2),
        "bytes_per_sec": round(float(m.bytes_per_sec), 1),
        "wall_sec": round(float(m.wall_sec), 2),
    }


def query_handle(lib, handle, prompt: str, plast: int = 0):
    buf = ctypes.create_string_buffer(16)
    pv = ctypes.c_float(0.0)
    pb = prompt.encode("ascii")
    n = lib.ift2p_brain_prompt(handle, pb, len(pb), 3, plast, 1, buf, ctypes.byref(pv))
    return buf.raw[:n].decode("ascii", errors="replace"), float(pv.value)


def main():
    t0_all = time.time()
    lib = compile_and_load()
    dna_v12 = DNA_DIR / "v12_dend_armC_s1_seed303_H16.bin"
    dna_v13 = DNA_DIR / "v13_dend_armC_s1_seed303_H16.bin"

    print("=== Starship IFT-2B: 100% Zero-Retrain Port-Count Invariance Flight Test (M = 8 -> 42 -> 96) ===", flush=True)
    print("    ZERO DNA evolution | ZERO DNA edits | Strictly CPU int8_nearest (N=4,096)\n", flush=True)

    sweep = {}
    configs = [
        ("v12_M8_clean",      dna_v12, 12,  8, RULES_M8,     0, 80000),
        ("v12_M42_clean",     dna_v12, 12, 42, RULES_M42,    0, 80000),
        ("v12_M96_clean",     dna_v12, 12, 96, RULES_M96_16, 0, 80000),
        ("v12_M96_proseLeak", dna_v12, 12, 96, RULES_M96_16, 1, 80000),  # Smoking-gun IFT-1B bug control!
        ("v13_M8_clean",      dna_v13, 13,  8, RULES_M8,     0, 80000),
        ("v13_M42_clean",     dna_v13, 13, 42, RULES_M42,    0, 80000),
        ("v13_M96_clean",     dna_v13, 13, 96, RULES_M96_16, 0, 80000),
    ]
    for key, dp, ver, M, rules, leak, T in configs:
        res = run_stream_arm(lib, dp, ver, M, rules, T, N_max=4096, leak_prose=leak)
        sweep[key] = res
        tag = "PROSE-LEAK BUG" if leak else "CLEAN SENSORY"
        print(f"  [{key:18s} | M={M:2d} chance={res['chance_pct']:5.2f}% | {tag:14s}] "
              f"Acc={res['query_acc_pct']:5.1f}% (Late={res['late_query_acc_pct']:5.1f}%) "
              f"Prec={res['spoken_prec_pct']:5.1f}% ProseSil={res['prose_silence_pct']:5.1f}% "
              f"Repro={res['repro_total']:3d} Resus={res['resusc_total']:3d} "
              f"w127={res['w_sat_127_pct']:.3f}% {res['bytes_per_sec']:7.0f} B/s", flush=True)

    # Cultivate persistent `adult_ascii_zero_retrain.brain` (N=4,096 int8, M=96, FROZEN 1,984 B v12 DNA!)
    adult_path = BRAIN_DIR / "adult_ascii_zero_retrain.brain"
    print(f"\n=== Cultivating Persistent adult_ascii_zero_retrain.brain (N=4,096 int8, M=96, FROZEN 1,984 B v12 DNA) ===", flush=True)
    adult_train = run_stream_arm(
        lib, dna_v12, 12, 96, ADULT_96_SEEN, 120000,
        N_max=4096, leak_prose=0, seed=20269696, save_path=adult_path,
    )
    file_mb = adult_path.stat().st_size / (1024 * 1024)
    print(f"  Saved {adult_path.name} ({file_mb:.2f} MB) | LateAcc={adult_train['late_query_acc_pct']}% | "
          f"Repro={adult_train['repro_total']} | Resus={adult_train['resusc_total']} | {adult_train['bytes_per_sec']:.0f} B/s", flush=True)

    # Freshly reload from disk & audit!
    handle = lib.ift2p_brain_load(str(adult_path).encode("utf-8"))
    assert handle, f"Failed to reload {adult_path}"
    nmax, nawake, mports, mode, dver = (ctypes.c_int() for _ in range(5))
    tk = ctypes.c_uint64()
    gi, w127, s2p = ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
    lib.ift2p_brain_info(
        handle, ctypes.byref(nmax), ctypes.byref(nawake), ctypes.byref(mports),
        ctypes.byref(mode), ctypes.byref(dver), ctypes.byref(tk),
        ctypes.byref(gi), ctypes.byref(w127), ctypes.byref(s2p),
    )
    print(f"  [Reloaded Disk Brain] N={nawake.value}/{nmax.value} int8 | M={mports.value} ASCII ports | "
          f"DNA=v{dver.value} (1,984 B FROZEN) | tick={tk.value} | g_inh={gi.value:.3f} | w127={w127.value:.3f}%", flush=True)

    seen_rows = []
    seen_ok = 0
    seen_spoke = 0
    for p, tgt in ADULT_96_SEEN:
        rep, pv = query_handle(lib, handle, p, plast=0)
        ok = (rep == tgt)
        if rep: seen_spoke += 1
        if ok: seen_ok += 1
        seen_rows.append({"prompt": p, "target": tgt, "reply": rep, "peak_voc": round(pv, 3), "ok": ok})

    unseen_rows = []
    unseen_sil = 0
    for p, _ in ADULT_96_UNSEEN:
        rep, pv = query_handle(lib, handle, p, plast=0)
        sil = (rep == "")
        if sil: unseen_sil += 1
        unseen_rows.append({"prompt": p, "reply": rep, "peak_voc": round(pv, 3), "silent": sil})

    print(f"  [Reloaded Static Audit] Seen Exact={seen_ok}/{len(ADULT_96_SEEN)} ({100.0*seen_ok/len(ADULT_96_SEEN):.1f}%, "
          f"SpokenPrec={100.0*seen_ok/max(1,seen_spoke):.1f}%) | Unseen Silent={unseen_sil}/{len(ADULT_96_UNSEEN)} "
          f"({100.0*unseen_sil/len(ADULT_96_UNSEEN):.1f}%)", flush=True)
    for r in seen_rows:
        print(f"    SEEN   {r['prompt']:6s} -> {r['reply']!r:5s} (tgt={r['target']!r}) voc={r['peak_voc']:.2f} [{'OK' if r['ok'] else 'MISS'}]", flush=True)
    for r in unseen_rows:
        print(f"    UNSEEN {r['prompt']:6s} -> {r['reply']!r:5s} voc={r['peak_voc']:.2f} [{'SILENT' if r['silent'] else 'BABBLE'}]", flush=True)

    # Live online `/teach` benchmark (on in-memory reloaded brain; disk checkpoint stays clean!)
    print("\n=== Live Online `/teach` on Reloaded 96-ASCII Brain (UNMODIFIED FROZEN 1,984 B v12 DNA) ===", flush=True)
    teach_rows = []
    imm_ok = 0
    for tp, ta in LIVE_TEACH_96:
        before, _ = query_handle(lib, handle, tp, plast=0)
        rnds = ctypes.c_int(0)
        rc = ctypes.create_string_buffer(4)
        pv = ctypes.c_float(0.0)
        pb = tp.encode("ascii")
        ok = lib.ift2p_brain_teach(handle, pb, len(pb), ord(ta), 10, ctypes.byref(rnds), rc, ctypes.byref(pv))
        after = rc.value.decode("ascii", errors="replace")
        if ok: imm_ok += 1
        teach_rows.append({
            "prompt": tp, "target": ta, "before": before, "after_immediate": after,
            "rounds_used": int(rnds.value), "peak_voc": round(float(pv.value), 3), "immediate_ok": bool(ok),
        })
        print(f"    /teach {tp}{ta}  | before={before!r:5s} -> after={after!r:5s} (rounds={rnds.value:2d}, voc={pv.value:.2f}) [{'OK' if ok else 'MISS'}]", flush=True)

    # Joint check on all 5 newly taught items AFTER all 5 were taught + retention check on prior 20 seen rules!
    joint_ok = 0
    for tr in teach_rows:
        rep, _ = query_handle(lib, handle, tr["prompt"], plast=0)
        tr["after_all_5"] = rep
        tr["after_all_5_ok"] = (rep == tr["target"])
        if tr["after_all_5_ok"]: joint_ok += 1

    post_seen_ok = 0
    for p, tgt in ADULT_96_SEEN:
        rep, _ = query_handle(lib, handle, p, plast=0)
        if rep == tgt: post_seen_ok += 1

    print(f"  [Live /teach Summary] Immediate={imm_ok}/{len(teach_rows)} ({100.0*imm_ok/len(teach_rows):.1f}%) | "
          f"JointAll5={joint_ok}/{len(teach_rows)} ({100.0*joint_ok/len(teach_rows):.1f}%) | "
          f"Prior-20 Retention={post_seen_ok}/{len(ADULT_96_SEEN)} ({100.0*post_seen_ok/len(ADULT_96_SEEN):.1f}%)", flush=True)

    lib.ift2p_brain_free(handle)

    out_json = {
        "stage": "IFT-2B_Zero_Retrain_Port_Count_Invariance_M8_42_96",
        "zero_dna_evolution": True,
        "zero_dna_edits": True,
        "port_invariance_sweep": sweep,
        "adult_zero_retrain_brain": {
            "filename": adult_path.name,
            "file_mb": round(file_mb, 2),
            "dna_file": dna_v12.name,
            "dna_bytes": 1984,
            "N_max": int(nmax.value),
            "n_awake": int(nawake.value),
            "M_ports": int(mports.value),
            "chance_pct": round(100.0 / int(mports.value), 2),
            "tick": int(tk.value),
            "g_inh": round(float(gi.value), 4),
            "w127_pct": round(float(w127.value), 4),
            "s2_pct": round(float(s2p.value), 3),
            "cultivation_stream": adult_train,
            "reloaded_seen_exact": seen_ok,
            "reloaded_seen_total": len(ADULT_96_SEEN),
            "reloaded_seen_exact_pct": round(100.0 * seen_ok / len(ADULT_96_SEEN), 1),
            "reloaded_seen_spoken_prec_pct": round(100.0 * seen_ok / max(1, seen_spoke), 1),
            "reloaded_unseen_silent": unseen_sil,
            "reloaded_unseen_total": len(ADULT_96_UNSEEN),
            "reloaded_unseen_silent_pct": round(100.0 * unseen_sil / len(ADULT_96_UNSEEN), 1),
            "seen_rows": seen_rows,
            "unseen_rows": unseen_rows,
        },
        "live_teach_96_ascii": {
            "items": teach_rows,
            "immediate_recall_pct": round(100.0 * imm_ok / len(teach_rows), 1),
            "joint_recall_pct": round(100.0 * joint_ok / len(teach_rows), 1),
            "prior_20_retention_ok": post_seen_ok,
            "prior_20_retention_total": len(ADULT_96_SEEN),
            "prior_20_retention_pct": round(100.0 * post_seen_ok / len(ADULT_96_SEEN), 1),
        },
        "total_wall_s": round(time.time() - t0_all, 1),
    }
    res_path = RES_DIR / "ift2b_zero_retrain_ports.json"
    res_path.write_text(json.dumps(out_json, indent=2))
    print(f"\nSaved IFT-2B Zero-Retrain Port-Invariance results -> {res_path} ({out_json['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
