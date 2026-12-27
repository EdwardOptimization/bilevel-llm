#!/usr/bin/env python3
"""
Starship IFT-7 Permanent Preventive Gate-0 Verification Suite (`test_gate0_ift7.py`)
=====================================================================================
MUST RUN AND PASS 4/4 BEFORE ANY STAGE FLIGHT STARTS!

  Check 0: Static Bitter-Lesson Anti-Crutch & Privacy Scan across `ift7_living_brain/`
           (0 hardcoded portal/salience/growth crutches, 0 personal path leaks).
  Check 1: Exact T=500 Bit Parity (0.000e+00!) against BOTH:
             - StreamLM v19 (M1 Cortical-Routed Efference + Dale's-Law Lamina-PV + 0.36*softplus)
             - StreamLM v17 (H=16 2,008 B AND H=32 3,992 B!)
  Check 2: Dynamic Throughput Gate >= 1,000 B/s at Full N = 262,144 (1.00 GiB NVMe, 12 threads)
           under Strict Dale's-Law Lamina-Local PV+ (G_PV_TONIC = 0.0) & v19 Lamina-PV.
  Check 3: Dynamic Cold-Birth Deep-Interior Reachability (dF_20t > 0, dEP_20t > 0) at N = 262,144!
"""
import ctypes
import json
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "12"

REPO_ROOT = Path(__file__).resolve().parents[2]
IFT7_DIR  = REPO_ROOT / "ift7_living_brain"
DNA_DIR   = IFT7_DIR / "dna"
SO_DIR    = Path("/tmp/ift7_so")
SO_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class ParityResult7(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float), ("cum_net_energy", ctypes.c_float),
        ("energy_final", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("deep_interior_frac", ctypes.c_float),
        ("ticks_alive", ctypes.c_int), ("repro_count", ctypes.c_int), ("awake_final", ctypes.c_int),
    ]


class DeepReachabilityResult7(ctypes.Structure):
    _fields_ = [
        ("deep_interior_frac", ctypes.c_double),
        ("mean_abs_cur_deep", ctypes.c_double),
        ("max_abs_cur_deep", ctypes.c_double),
        ("deep_firing_total", ctypes.c_longlong),
        ("deep_elig_total", ctypes.c_longlong),
        ("total_hid_firing", ctypes.c_longlong),
        ("g_inh_end", ctypes.c_double),
        ("g_inh_deep_end", ctypes.c_double),
        ("bytes_per_sec", ctypes.c_double),
        ("wall_sec", ctypes.c_double),
    ]


def compile_ift7_lib() -> ctypes.CDLL:
    src = IFT7_DIR / "engine" / "ift7_engine.cpp"
    hdr = IFT7_DIR / "core" / "nvme_v19_living_brain_ift7.hpp"
    so  = SO_DIR / "libift7_engine.so"
    newest = max(src.stat().st_mtime, hdr.stat().st_mtime)
    if not so.exists() or so.stat().st_mtime < newest:
        cmd = [
            "g++", "-O3", "-march=native", "-ffp-contract=off", "-fopenmp",
            "-shared", "-fPIC", "-std=c++17", str(src), "-o", str(so),
        ]
        print("[build]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so))
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p  = ctypes.POINTER(ctypes.c_uint8)
    i8_p  = ctypes.POINTER(ctypes.c_int8)
    i16_p = ctypes.POINTER(ctypes.c_int16)

    lib.ift7_parity_eval.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int,
        u8_p, f32_p, i16_p, i8_p, u8_p, u8_p, ctypes.c_int,
        ctypes.POINTER(ParityResult7),
    ]
    lib.ift7_parity_eval.restype = ctypes.c_int

    lib.ift7_probe_deep_and_speed.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        u8_p, ctypes.POINTER(DeepReachabilityResult7),
    ]
    lib.ift7_probe_deep_and_speed.restype = ctypes.c_int
    return lib


def infer_h(dna) -> int:
    n = len(dna)
    assert (n - 6) % 31 == 0, f"Unexpected DNA float count: {n}"
    return (n - 6) // 31


def check_0_static_anti_crutch() -> dict:
    print("=== [Check 0] Static Bitter-Lesson Anti-Crutch & Privacy Scan ===", flush=True)
    banned_code = [
        "measure_active_column_occupancy", "FILO_CNT", "PORTAL_NEURONS",
        "cortical_th_scale", "slm_cortical_th_scale",
        "cur_ff", "shunt_cc", "cort_plast_gate", "assoc_g",
        "phasic_bnd", "G_omega", "softmax", "cross_entropy",
        "absf(blood_dE) > 0.02",
    ]
    banned_paths = [
        "/" + "home/", "/" + "root/", "/" + "mnt/" + "deepflow",
        "quya" + "onan",
    ]
    code_hits, path_hits = [], []

    def strip_cpp_comments(text: str) -> str:
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        text = re.sub(r"//.*", "", text)
        return text

    for p in sorted(IFT7_DIR.rglob("*")):
        if not p.is_file() or p.suffix not in (".hpp", ".cpp", ".py", ".md"):
            continue
        if p.name == "test_gate0_ift7.py":
            continue
        raw = p.read_text(encoding="utf-8", errors="ignore")
        rel = str(p.relative_to(REPO_ROOT))
        for tok in banned_paths:
            if tok in raw:
                path_hits.append({"file": rel, "token": tok})
        if p.suffix in (".hpp", ".cpp", ".py"):
            body = strip_cpp_comments(raw) if p.suffix in (".hpp", ".cpp") else raw
            for tok in banned_code:
                if tok in body:
                    code_hits.append({"file": rel, "token": tok})

    ok = (len(code_hits) == 0 and len(path_hits) == 0)
    print(f"  Check 0 passed={ok} | code_hits={len(code_hits)} | path_hits={len(path_hits)}", flush=True)
    if not ok:
        print("  CODE HITS:", code_hits)
        print("  PATH HITS:", path_hits)
    assert ok, "Check 0 Static Anti-Crutch / Privacy Scan FAILED!"
    return {"passed": True, "code_hits": code_hits, "path_hits": path_hits}


def _find_ref_repo() -> Path:
    cand = REPO_ROOT.parent.parent / "bilevel-llm-repo"
    if cand.exists():
        return cand
    env_p = os.environ.get("BILEVEL_LLM_REF_REPO", "")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    raise FileNotFoundError("Reference repository not found for Check 1 parity verification.")


def check_1_exact_v19_and_v17_parity(lib: ctypes.CDLL) -> dict:
    import numpy as np
    print("=== [Check 1] Exact T=500 StreamLM v19 (M1 + Lamina-PV) & v17 (H=16 & H=32) Parity Gate ===", flush=True)
    ref_repo = _find_ref_repo()
    v19_root = ref_repo / "streamlm_v19"
    v17_root = ref_repo / "streamlm_v17"
    for p in (str(v19_root), str(v17_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from data.symbolic_ecology_v19 import compile_streamlm_v19_libs, SymbolicEcologyGeneratorV19, eval_pop_on_batch_v19
    from data.symbolic_ecology_v17 import compile_streamlm_v17_libs, SymbolicEcologyGeneratorV17, eval_pop_on_batch_v17

    os.environ["SLM19_SO_DIR"] = str(SO_DIR)
    os.environ["SLM17_SO_DIR"] = str(SO_DIR)
    ref19_cpu32 = compile_streamlm_v19_libs(v19_root, build_gpu=False, no_dendrite=False)["cpu32"]
    ref17_cpu32 = compile_streamlm_v17_libs(v17_root, build_gpu=False, no_dendrite=False)["cpu32"]
    gen19 = SymbolicEcologyGeneratorV19()
    gen17 = SymbolicEcologyGeneratorV17()

    cases = [
        ("v19_dend_armC_s1_seed101_H16.bin", 19, 1, 2, 256),
        ("v19_dend_armC_s1_seed101_H16.bin", 19, 1, 2, 512),
        ("v19_dend_armC_s3_seed101_H16.bin", 19, 3, 1, 256),
        ("v19_dend_armC_s3_seed101_H16.bin", 19, 3, 1, 512),
        ("v17_dend_armC_s3_seed101_H32.bin", 17, 3, 1, 256),
        ("v17_dend_armC_s3_seed101_H32.bin", 17, 3, 1, 512),
    ]
    rows = []
    max_dfit = max_dg = max_ddeep = 0.0
    for idx, (fn, ver, stg, msl, n_max) in enumerate(cases):
        dna = np.ascontiguousarray(np.fromfile(DNA_DIR / fn, dtype=np.float32))
        h = infer_h(dna)
        n_init = n_max - 64
        if ver == 19:
            batch = gen19.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=71900 + idx, K=12, max_seq_len=msl)
            ref_out = eval_pop_on_batch_v19(
                ref19_cpu32, dna, h, h, n_max, n_init, stg, 191919, batch,
                use_gpu=False, plasticity_on=True, mitosis_on=False, dense_ref=False, num_threads=1, ramp=1.0,
            )[0, 0]
            seed_u64 = 191919
        else:
            batch = gen17.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=71700 + idx, K=12, max_seq_len=msl)
            ref_out = eval_pop_on_batch_v17(
                ref17_cpu32, dna, h, h, n_max, n_init, stg, 171717, batch,
                use_gpu=False, plasticity_on=True, mitosis_on=False, dense_ref=False, num_threads=1, ramp=1.0,
            )[0, 0]
            seed_u64 = 171717

        u8   = np.ascontiguousarray(batch["u8"][0], dtype=np.uint8)
        spk  = np.ascontiguousarray(batch["spk"][0], dtype=np.float32)
        wid  = np.ascontiguousarray(batch["win_id"][0], dtype=np.int16)
        wtgt = np.ascontiguousarray(batch["win_tgt"][0], dtype=np.int8)
        wlen = np.ascontiguousarray(batch["win_len"][0], dtype=np.uint8)
        wcat = np.ascontiguousarray(batch["win_cat"][0], dtype=np.uint8)
        nw   = int(batch["num_wins"][0])
        r_ift = ParityResult7()
        lib.ift7_parity_eval(
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ver, n_max, n_init, stg, ctypes.c_float(1.0),
            ctypes.c_uint64(seed_u64), 500,
            u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            spk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            nw, ctypes.byref(r_ift),
        )
        dfit  = abs(float(ref_out["fitness"]) - float(r_ift.fitness))
        dg    = abs(float(ref_out["g_inh_final"]) - float(r_ift.g_inh_final))
        ddeep = abs(float(ref_out["deep_interior_frac"]) - float(r_ift.deep_interior_frac))
        max_dfit = max(max_dfit, dfit); max_dg = max(max_dg, dg); max_ddeep = max(max_ddeep, ddeep)
        rows.append({
            "dna": fn, "ver": ver, "H": h, "stage": stg, "n_max": n_max,
            "ref_fit": round(float(ref_out["fitness"]), 4), "ift7_fit": round(float(r_ift.fitness), 4),
            "abs_dfit": dfit, "abs_dg": dg, "abs_ddeep": ddeep,
        })
        assert dfit == 0.0 and dg == 0.0 and ddeep == 0.0, f"Parity mismatch on {fn} v{ver}: {rows[-1]}"
    print(f"  Check 1 passed=True ({len(rows)}/{len(rows)} checks, v19 M1 + v17 H=32) | max|dfit|={max_dfit:.3e} | max|dg|={max_dg:.3e} | max|ddeep|={max_ddeep:.3e}", flush=True)
    return {"passed": True, "n_checks": len(rows), "max_abs_dfit": max_dfit, "max_abs_dg_inh": max_dg, "max_abs_ddeep": max_ddeep, "checks": rows}


def check_2_and_3_speed_and_deep_reachability(lib: ctypes.CDLL) -> dict:
    import numpy as np
    from data.language_streams import WikiCorpus
    print("=== [Check 2 & 3] Throughput (>=1,000 B/s) & Cold-Birth Deep Reachability @ N=262,144 NVMe ===", flush=True)
    wiki = WikiCorpus()
    chunks = []
    for sp in sorted(wiki.splits.keys()):
        for it in wiki.splits[sp]:
            txt = wiki.tok.decode(it["ids"]) if isinstance(it, dict) and "ids" in it else str(it)
            chunks.append(txt)
    raw = "\n".join(chunks).encode("utf-8", errors="ignore")
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    arr[arr == 0] = ord(" "); arr[arr >= 128] = ord(" ")
    u8 = np.ascontiguousarray(arr[:2000], dtype=np.uint8)

    probes = [
        ("v19_s1_s101_H16_dale0_262k",  "v19_dend_armC_s1_seed101_H16.bin", 2, 1, 1, 1),
        ("v19_s1_s101_H16_v19pv_262k",  "v19_dend_armC_s1_seed101_H16.bin", 3, 1, 1, 1),
        ("v17_s3_s101_H32_dale0_262k",  "v17_dend_armC_s3_seed101_H32.bin", 2, 1, 1, 0),
    ]
    out = {}
    nvme_tmp = Path("/tmp/ift7_gate0_262k_probe.bin")
    for label, fn, pv_m, eff_on, m1_on, v19_cc in probes:
        dna = np.ascontiguousarray(np.fromfile(DNA_DIR / fn, dtype=np.float32))
        h = infer_h(dna)
        r = DeepReachabilityResult7()
        rc = lib.ift7_probe_deep_and_speed(
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h,
            262144, pv_m, eff_on, m1_on, v19_cc, 12,
            str(nvme_tmp).encode("utf-8"), 20, 600,
            u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.byref(r),
        )
        if nvme_tmp.exists():
            nvme_tmp.unlink()
        assert rc == 0, f"Probe failed rc={rc} on {label}"
        print(
            f"  [{label:26s}] H={h:2d} pv={pv_m} m1={m1_on} | speed={r.bytes_per_sec:7.1f} B/s | "
            f"deep={100*r.deep_interior_frac:4.1f}% | mean|cd|={r.mean_abs_cur_deep:.5f} | "
            f"dF_20t={r.deep_firing_total:5d} dEP_20t={r.deep_elig_total:5d} | g=({r.g_inh_end:.2f},{r.g_inh_deep_end:.2f})",
            flush=True,
        )
        assert r.bytes_per_sec >= 1000.0, f"Check 2 FAILED on {label}: {r.bytes_per_sec:.1f} B/s < 1,000 B/s"
        assert r.mean_abs_cur_deep > 1e-3, f"Check 3 FAILED on {label}: mean|cur_deep|={r.mean_abs_cur_deep}"
        assert r.deep_firing_total > 0 and r.deep_elig_total > 0, f"Check 3 FAILED on {label}: dF20={r.deep_firing_total}"
        out[label] = {
            "H": h, "pv_mode": pv_m, "m1_cortical_eff": bool(m1_on),
            "bytes_per_sec": round(float(r.bytes_per_sec), 1),
            "deep_interior_frac": round(float(r.deep_interior_frac), 4),
            "mean_abs_cur_deep": round(float(r.mean_abs_cur_deep), 6),
            "deep_firing_20t": int(r.deep_firing_total),
            "deep_elig_20t": int(r.deep_elig_total),
            "g_inh_end": round(float(r.g_inh_end), 4),
            "g_inh_deep_end": round(float(r.g_inh_deep_end), 4),
        }
    print("  Check 2 & Check 3 PASSED (100%): Full N=262,144 >= 1,000 B/s (H=16 & H=32) & Cold-Birth Deep Live!", flush=True)
    return {"passed": True, "probes": out}


def run_all_gate0_checks() -> dict:
    c0 = check_0_static_anti_crutch()
    lib = compile_ift7_lib()
    c1 = check_1_exact_v19_and_v17_parity(lib)
    c23 = check_2_and_3_speed_and_deep_reachability(lib)
    return {
        "all_passed": True,
        "check0_static_anti_crutch": c0,
        "check1_exact_v19_and_v17_parity": c1,
        "check2_and_3_speed_and_deep_reachability": c23,
    }


if __name__ == "__main__":
    res = run_all_gate0_checks()
    res_dir = IFT7_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "gate0_ift7.json").write_text(json.dumps(res, indent=2))
    print("\n=== ALL IFT-7 GATE-0 CHECKS PASSED ===")
    print(json.dumps(res, indent=2))
