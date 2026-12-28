#!/usr/bin/env python3
"""
Starship IFT-12A — Pure 256x OOD Scaling-Law Extrapolation (4k -> 16k -> 65k -> 262k 1.00 GiB NVMe)
on M=96 Printable-ASCII 125,000-Byte (5 x 25,000 B, K: 12 -> 60) Continual Learning.
Paired CRN 3-way head-to-head across unfiltered 3 seeds (101, 202, 303, ddof=1):
  - v16 (s3, K=1, 2,008 B)
  - v22 (s3, K=4, 2,584 B, N_evol={256})
  - v23 (s3, K=4, 2,584 B, N_evol={256, 1024})
  - PLUS v23 (s1, K=4, 2,584 B) at full N=262,144 (1.00 GiB NVMe)!
Temporary 1.00 GiB NVMe backing files are deleted cleanly after every seed.
"""
import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "8")

IFT12_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = IFT12_DIR.parent
RES_DIR   = IFT12_DIR / "results"
DNA_DIR   = IFT12_DIR / "frozen_dna"
RES_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(IFT12_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(IFT12_DIR / "tests"))

from data.language_streams import WikiCorpus
from test_gate0_ift12 import ChapterM96Metrics12, compile_ift12_lib, load_dna_info

NUM_THREADS = int(os.environ.get("OMP_NUM_THREADS", "8"))
SEEDS   = [101, 202, 303]
N_RUNGS = [4096, 16384, 65536, 262144]


def char_to_port96(ch: str) -> int:
    b = ord(ch)
    if 32 <= b <= 126: return b - 32
    if b == 10: return 95
    raise ValueError(f"Non-ASCII96 char: {ch!r}")


def load_clean_prose() -> np.ndarray:
    wiki = WikiCorpus()
    chunks = []
    for sp in sorted(wiki.splits.keys()):
        for it in wiki.splits[sp]:
            txt = wiki.tok.decode(it["ids"]) if isinstance(it, dict) and "ids" in it else str(it)
            chunks.append(txt)
    raw = "\n".join(chunks).encode("utf-8", errors="ignore")
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    arr[arr == 0] = ord(" ")
    arr[arr >= 128] = ord(" ")
    for ch in b"?>":
        arr[arr == ch] = ord(" ")
    return arr


def stats_mean_se(vals):
    xs = [float(v) for v in vals]
    n = len(xs)
    mean = sum(xs) / n
    if n < 2:
        return {"mean": round(mean, 6), "se": 0.0, "n": n, "values": [round(v, 6) for v in xs]}
    var = sum((v - mean) ** 2 for v in xs) / (n - 1)
    return {"mean": round(mean, 6), "se": round(math.sqrt(var / n), 6), "n": n, "values": [round(v, 6) for v in xs]}


def build_continual_m96_chapters(prose: np.ndarray, num_ch: int = 5, ch_len: int = 25000, seed: int = 20261012):
    """Exact IFT-10B-2 125,000-byte (5 x 25k B, K: 12 -> 60) M=96 continual stream."""
    rng = np.random.default_rng(seed)
    n_prose = len(prose)
    p_pos = int(rng.integers(0, max(1, n_prose - 1)))

    key_pref = ["A", "B", "C", "D", "E"]
    key_suf  = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "X", "Y"]
    val_pool = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    ch_facts = []
    for ci in range(num_ch):
        ch_facts.append([(key_pref[ci] + key_suf[j], val_pool[(ci * 12 + j) % len(val_pool)]) for j in range(12)])

    max_wins_ch = ch_len // 12
    u8_all   = np.zeros((num_ch, ch_len), dtype=np.uint8)
    demo_all = np.full((num_ch, ch_len), -1, dtype=np.int16)
    wid_all  = np.full((num_ch, ch_len), -1, dtype=np.int32)
    wtgt_all = np.full((num_ch, max_wins_ch), -1, dtype=np.int16)
    nw_ch    = np.zeros(num_ch, dtype=np.int32)

    for ci in range(num_ch):
        u8, demo, wid, wtgt = u8_all[ci], demo_all[ci], wid_all[ci], wtgt_all[ci]
        t, wc = 0, 0
        fs = ch_facts[ci]
        prev_fs = [x for prev in ch_facts[:ci] for x in prev]

        def emit_prose(n: int):
            nonlocal t, p_pos
            nw = min(n, ch_len - t)
            if nw <= 0: return
            if p_pos + nw <= n_prose:
                u8[t:t+nw] = prose[p_pos:p_pos+nw]; p_pos += nw
            else:
                k1 = n_prose - p_pos; u8[t:t+k1] = prose[p_pos:]
                u8[t+k1:t+nw] = prose[:nw-k1]; p_pos = nw - k1
            t += nw

        def emit_fact(key: str, val: str):
            nonlocal t
            gap = int(rng.integers(1, 4))
            kb = key.encode("ascii")
            if t + len(kb) + gap + 1 > ch_len: emit_prose(ch_len - t); return
            for b in kb: u8[t] = b; t += 1
            t += gap
            u8[t] = ord(val); demo[t] = char_to_port96(val); t += 1

        def emit_q(key: str, val: str, resp: int = 5):
            nonlocal t, wc
            kb = key.encode("ascii")
            if wc >= max_wins_ch or t + 1 + len(kb) + 1 + resp > ch_len: emit_prose(ch_len - t); return
            u8[t] = ord("?"); t += 1
            for b in kb: u8[t] = b; t += 1
            t += 1
            wid[t:t+resp] = wc; wtgt[wc] = char_to_port96(val); wc += 1; t += resp

        for k, v in fs:
            emit_fact(k, v); emit_prose(int(rng.integers(6, 12)))
        while t < ch_len - 20 and wc < max_wins_ch:
            emit_prose(int(rng.integers(8, 16)))
            r = float(rng.random())
            if r < 0.36: emit_fact(*fs[int(rng.integers(0, len(fs)))])
            elif r < 0.44 and prev_fs: emit_fact(*prev_fs[int(rng.integers(0, len(prev_fs)))])
            elif r < 0.88 or not prev_fs: emit_q(*fs[int(rng.integers(0, len(fs)))], 5)
            else: emit_q(*prev_fs[int(rng.integers(0, len(prev_fs)))], 5)
        emit_prose(ch_len - t)
        nw_ch[ci] = wc

    return (
        np.ascontiguousarray(u8_all), np.ascontiguousarray(demo_all),
        np.ascontiguousarray(wid_all), np.ascontiguousarray(wtgt_all),
        max_wins_ch, np.ascontiguousarray(nw_ch),
    )


def run_one_continual(lib, fam: str, stg: str, sd: int, N: int, ch_stream):
    u8_all, demo_all, wid_all, wtgt_all, max_wins_ch, nw_ch = ch_stream
    num_ch, ch_len = u8_all.shape
    arr, h, ud = load_dna_info(DNA_DIR / f"{fam}_dend_armC_{stg}_seed{sd}_H16.bin")
    nvme_tmp = Path(f"/tmp/ift12a_{fam}_{stg}_s{sd}_N{N}.bin") if N >= 262144 else None
    if nvme_tmp and nvme_tmp.exists():
        nvme_tmp.unlink()
    out_ch = (ChapterM96Metrics12 * num_ch)()
    rc = lib.ift12_run_continual_m96(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, N,
        ctypes.c_uint64(550000 + sd), NUM_THREADS,
        str(nvme_tmp).encode("utf-8") if nvme_tmp else None,
        num_ch, ch_len,
        u8_all.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        demo_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wid_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        wtgt_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        max_wins_ch, nw_ch.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_ch,
    )
    if nvme_tmp and nvme_tmp.exists():
        nvme_tmp.unlink()
    assert rc == 0
    chs = []
    for ci in range(num_ch):
        c = out_ch[ci]
        chs.append({
            "ch": int(c.ch), "acc_1hop": round(float(c.acc_1hop), 6),
            "q1_ok": int(c.q1_ok), "q1_tot": int(c.q1_tot),
            "prose_silence": round(float(c.prose_silence), 6),
            "mean_active_hid": round(float(c.mean_active_hid), 3),
            "g_inh_end": round(float(c.g_inh_end), 4),
            "w_sat_127_pct": round(float(c.w_sat_127_pct), 4),
            "repro_ch": int(c.repro_ch), "resusc_ch": int(c.resusc_ch),
            "bytes_per_sec": round(float(c.bytes_per_sec), 1),
        })
    mean_acc  = sum(c["acc_1hop"] for c in chs) / num_ch
    act_ch1   = chs[0]["mean_active_hid"]
    act_ch5   = chs[-1]["mean_active_hid"]
    act_ratio = act_ch5 / max(1e-6, act_ch1)
    g_mean    = sum(c["g_inh_end"] for c in chs) / num_ch
    return {
        "chapters": chs,
        "mean_acc_1hop": round(mean_acc, 6),
        "ch1_acc_1hop": round(chs[0]["acc_1hop"], 6),
        "ch5_acc_1hop": round(chs[-1]["acc_1hop"], 6),
        "actH_ch1": round(act_ch1, 3),
        "actH_ch5": round(act_ch5, 3),
        "actH_ratio_ch5_ch1": round(act_ratio, 4),
        "g_inh_ch5": round(chs[-1]["g_inh_end"], 4),
        "g_inh_mean": round(g_mean, 4),
        "w_sat_127_end_pct": chs[-1]["w_sat_127_pct"],
        "repro_total": sum(c["repro_ch"] for c in chs),
        "mean_bytes_per_sec": round(sum(c["bytes_per_sec"] for c in chs) / num_ch, 1),
    }


def summarize_seeds(seed_rows, ch_len: int = 25000):
    sm = {
        k: stats_mean_se([r[k] for r in seed_rows])
        for k in ("mean_acc_1hop", "ch1_acc_1hop", "ch5_acc_1hop", "actH_ch1", "actH_ch5",
                  "actH_ratio_ch5_ch1", "g_inh_ch5", "g_inh_mean", "w_sat_127_end_pct",
                  "repro_total", "mean_bytes_per_sec")
    }
    num_ch = len(seed_rows[0]["chapters"])
    sm["by_chapter"] = [
        {
            "ch": ci + 1, "bytes": (ci + 1) * ch_len,
            "acc_1hop": stats_mean_se([r["chapters"][ci]["acc_1hop"] for r in seed_rows]),
            "mean_active_hid": stats_mean_se([r["chapters"][ci]["mean_active_hid"] for r in seed_rows]),
            "g_inh_end": stats_mean_se([r["chapters"][ci]["g_inh_end"] for r in seed_rows]),
        }
        for ci in range(num_ch)
    ]
    return sm


def run_ift12a():
    t_all = time.time()
    lib = compile_ift12_lib()
    prose = load_clean_prose()
    ch_stream = build_continual_m96_chapters(prose, num_ch=5, ch_len=25000, seed=20261012)

    out_path = RES_DIR / "ift12a_nvme_scaling.json"
    results = {
        "meta": {
            "seeds": SEEDS, "n_rungs": N_RUNGS, "num_ch": 5, "ch_len": 25000, "total_bytes": 125000,
            "m_ports": 96, "num_threads": NUM_THREADS,
            "protocol": "Exact IFT-10B-2 125kB (5x25kB, K:12->60) M=96 continual scaling across 4k->16k->65k->262k (1.00 GiB NVMe)",
        },
        "s3_scaling": {"per_seed": {}, "summary": {}},
        "s1_262k":    {"per_seed": {}, "summary": {}},
    }

    def save_now():
        out_path.write_text(json.dumps(results, indent=2) + "\n")

    print("\n=== [IFT-12A] 125kB M=96 Continual Scaling (4k -> 16k -> 65k -> 262k 1.00 GiB NVMe, s3, 3 seeds) ===", flush=True)
    for fam in ("v16", "v22", "v23"):
        results["s3_scaling"]["per_seed"][fam] = {}
        results["s3_scaling"]["summary"][fam]  = {}
        for N in N_RUNGS:
            nk = f"N{N}"
            results["s3_scaling"]["per_seed"][fam][nk] = {}
            rows = []
            for sd in SEEDS:
                rec = run_one_continual(lib, fam, "s3", sd, N, ch_stream)
                results["s3_scaling"]["per_seed"][fam][nk][str(sd)] = rec
                rows.append(rec)
                print(
                    f"  [12A-s3 {fam} N={N:6d} s={sd}] mean1H={100*rec['mean_acc_1hop']:5.1f}% "
                    f"(Ch1={100*rec['ch1_acc_1hop']:5.1f}%->Ch5={100*rec['ch5_acc_1hop']:5.1f}%) "
                    f"| actH={rec['actH_ch1']:4.1f}->{rec['actH_ch5']:4.1f} ({rec['actH_ratio_ch5_ch1']:.2f}x) "
                    f"| g={rec['g_inh_ch5']:.2f} rep={rec['repro_total']:3d} w127={rec['w_sat_127_end_pct']:.3f}% {rec['mean_bytes_per_sec']:6.0f} B/s",
                    flush=True,
                )
            results["s3_scaling"]["summary"][fam][nk] = summarize_seeds(rows)
            sm = results["s3_scaling"]["summary"][fam][nk]
            print(
                f"  >>> SUMMARY [{fam} s3 {nk}] mean1H={100*sm['mean_acc_1hop']['mean']:5.2f}±{100*sm['mean_acc_1hop']['se']:5.2f}% "
                f"| Ch5={100*sm['ch5_acc_1hop']['mean']:5.2f}±{100*sm['ch5_acc_1hop']['se']:5.2f}% "
                f"| actH_ratio={sm['actH_ratio_ch5_ch1']['mean']:.2f}±{sm['actH_ratio_ch5_ch1']['se']:.2f}x "
                f"| g_ch5={sm['g_inh_ch5']['mean']:.3f} | repro={sm['repro_total']['mean']:.1f}",
                flush=True,
            )
            save_now()

    print("\n=== [IFT-12A] Bonus s1 @ N=262,144 (1.00 GiB NVMe, v23 vs v22 vs v16, 3 seeds) ===", flush=True)
    for fam in ("v23", "v22", "v16"):
        results["s1_262k"]["per_seed"][fam] = {}
        rows = []
        for sd in SEEDS:
            rec = run_one_continual(lib, fam, "s1", sd, 262144, ch_stream)
            results["s1_262k"]["per_seed"][fam][str(sd)] = rec
            rows.append(rec)
            print(
                f"  [12A-s1 {fam} N=262144 s={sd}] mean1H={100*rec['mean_acc_1hop']:5.1f}% "
                f"(Ch1={100*rec['ch1_acc_1hop']:5.1f}%->Ch5={100*rec['ch5_acc_1hop']:5.1f}%) "
                f"| actH={rec['actH_ch1']:4.1f}->{rec['actH_ch5']:4.1f} ({rec['actH_ratio_ch5_ch1']:.2f}x) "
                f"| g={rec['g_inh_ch5']:.2f} rep={rec['repro_total']:3d} {rec['mean_bytes_per_sec']:6.0f} B/s",
                flush=True,
            )
        results["s1_262k"]["summary"][fam] = summarize_seeds(rows)
        save_now()

    results["meta"]["wall_sec"] = round(time.time() - t_all, 2)
    save_now()
    print(f"\n[IFT-12A COMPLETE] Saved {out_path} in {results['meta']['wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    run_ift12a()
