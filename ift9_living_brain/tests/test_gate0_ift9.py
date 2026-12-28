#!/usr/bin/env python3
"""
Starship IFT-9 Permanent Preventive Gate-0 Verification Suite (`test_gate0_ift9.py`)
====================================================================================
STRICTLY CPU + NVMe ONLY (CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=8).
PURE HOMOGENEOUS StreamLM v16 (H=16, 2,008 B, single-pool non-negative g_inh >= 0),
ZERO C++ CORE CHANGES vs IFT-8!

  Check 0: `tools/bitter_lesson_gate.py --mode pre-launch --target-dir ift9_living_brain`
           PASS (`ok: true`) + 0 banned crutch tokens + 0 personal path leaks.
  Check 1: Exact 0.000e+00 bit-for-bit parity against `streamlm_v16` across `v16_s1`,
           `v16_s3`, `v16_s4` at T=500, N=256 & 512 (6/6 checks!).
  Check 2: Full N = 262,144 (1.00 GiB NVMe, 8 threads) throughput & sub-500ms NVMe fork!
"""
import ctypes
import json
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"

REPO_ROOT = Path(__file__).resolve().parents[2]
IFT9_DIR  = REPO_ROOT / "ift9_living_brain"
DNA_DIR   = IFT9_DIR / "dna"
SO_DIR    = Path("/tmp/ift9_v16_so")
SO_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class ParityResult9(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float), ("cum_net_energy", ctypes.c_float),
        ("energy_final", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("deep_interior_frac", ctypes.c_float),
        ("ticks_alive", ctypes.c_int), ("repro_count", ctypes.c_int), ("awake_final", ctypes.c_int),
    ]


class NVMeProbeResult9(ctypes.Structure):
    _fields_ = [
        ("deep_interior_frac", ctypes.c_double),
        ("g_inh_end", ctypes.c_double),
        ("bytes_per_sec", ctypes.c_double),
        ("wall_sec", ctypes.c_double),
        ("fork_ms", ctypes.c_double),
        ("total_hid_firing", ctypes.c_longlong),
    ]


class StreamEvalMetrics9(ctypes.Structure):
    _fields_ = [
        ("acc_1hop", ctypes.c_float), ("acc_2hop", ctypes.c_float), ("acc_trust", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("mean_deep_hid", ctypes.c_float),
        ("g_inh_final", ctypes.c_float), ("w_sat_127_pct", ctypes.c_float),
        ("bytes_per_sec", ctypes.c_float), ("wall_sec", ctypes.c_float),
        ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int),
        ("q2_tot", ctypes.c_int), ("q2_ok", ctypes.c_int),
        ("qtr_tot", ctypes.c_int), ("qtr_ok", ctypes.c_int),
        ("unk_tot", ctypes.c_int), ("unk_sil", ctypes.c_int),
        ("prose_tot", ctypes.c_int), ("prose_sil", ctypes.c_int),
        ("repro_total", ctypes.c_int), ("resusc_total", ctypes.c_int),
    ]


class BrainInfo9(ctypes.Structure):
    _fields_ = [
        ("N_total", ctypes.c_int), ("M_ports", ctypes.c_int),
        ("H_c", ctypes.c_int), ("H_l", ctypes.c_int),
        ("n_deep_cells", ctypes.c_int), ("efference_on", ctypes.c_int),
        ("g_inh", ctypes.c_float), ("deep_interior_frac", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("w_nonzero_pct", ctypes.c_float),
        ("s2_consol_pct", ctypes.c_float), ("tick", ctypes.c_uint64),
    ]


def compile_ift9_lib() -> ctypes.CDLL:
    src = IFT9_DIR / "engine" / "ift9_engine.cpp"
    hdr = IFT9_DIR / "core" / "nvme_v16_ratchet_ift9.hpp"
    so  = SO_DIR / "libift9_v16_engine.so"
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
    i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.ift8_parity_eval.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int,
        u8_p, f32_p, i16_p, i8_p, u8_p, u8_p, ctypes.c_int,
        ctypes.POINTER(ParityResult9),
    ]
    lib.ift8_parity_eval.restype = ctypes.c_int

    lib.ift8_probe_nvme_speed_and_fork.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, u8_p, ctypes.POINTER(NVMeProbeResult9),
    ]
    lib.ift8_probe_nvme_speed_and_fork.restype = ctypes.c_int

    lib.ift8_brain_create.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_char_p,
    ]
    lib.ift8_brain_create.restype = ctypes.c_void_p
    lib.ift8_brain_fork.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    lib.ift8_brain_fork.restype  = ctypes.c_void_p
    lib.ift8_brain_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ift8_brain_load.restype  = ctypes.c_void_p
    lib.ift8_brain_free.argtypes = [ctypes.c_void_p]
    lib.ift8_brain_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.ift8_brain_save.restype  = ctypes.c_int
    lib.ift8_brain_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(BrainInfo9)]
    lib.ift8_brain_info.restype  = ctypes.c_int

    lib.ift8_brain_run_stream.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, f32_p, i32_p, i16_p, u8_p, u8_p, ctypes.c_int,
        ctypes.POINTER(StreamEvalMetrics9),
    ]
    lib.ift8_brain_run_stream.restype = ctypes.c_int

    lib.ift8_brain_query_seq.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.ift8_brain_query_seq.restype = ctypes.c_int

    lib.ift8_brain_hear_once.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.ift8_brain_verify_once.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
    ]
    lib.ift8_brain_verify_once.restype = ctypes.c_int

    lib.ift8_brain_teach_seq.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.POINTER(ctypes.c_float),
    ]
    lib.ift8_brain_teach_seq.restype = ctypes.c_int
    return lib


def infer_h(dna) -> int:
    n = len(dna)
    assert (n - 6) % 31 == 0, f"Unexpected DNA float count: {n}"
    return (n - 6) // 31


def check_0_bl_gate_and_privacy() -> dict:
    print("=== [Check 0] Bitter-Lesson Pre-Launch Gate + Anti-Crutch & Privacy Scan ===", flush=True)
    proc = subprocess.run(
        [sys.executable, "-IB", str(REPO_ROOT / "tools" / "bitter_lesson_gate.py"),
         "--mode", "pre-launch", "--target-dir", str(IFT9_DIR)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"bitter_lesson_gate pre-launch FAILED:\n{proc.stdout}\n{proc.stderr}"
    bl_out = json.loads(proc.stdout)
    assert bl_out.get("ok") is True, f"bitter_lesson_gate not ok: {bl_out}"

    # Verify zero C++ core drift vs IFT-8 pure v16 header
    h8 = (REPO_ROOT / "ift8_living_brain" / "core" / "nvme_v16_socratic_ift8.hpp").read_text(encoding="utf-8")
    h9 = (IFT9_DIR / "core" / "nvme_v16_ratchet_ift9.hpp").read_text(encoding="utf-8")
    assert h8 == h9, "IFT-9 C++ core header must be byte-identical to pure v16 IFT-8 header!"

    banned_code = [
        "is_plastic_edge", "g_pv_surf", "g_pv_deep", "g_inh_surf", "g_inh_deep",
        "G_PV_TONIC", "phi_normal", "erff(", "erf(",
        "measure_active_column_occupancy", "FILO_CNT", "PORTAL_NEURONS",
        "cortical_th_scale", "slm_cortical_th_scale",
        "cur_ff", "shunt_cc", "cort_plast_gate", "assoc_g",
        "phasic_bnd", "G_omega", "softmax", "cross_entropy",
    ]
    banned_paths = ["/" + "home/", "/" + "root/", "/" + "mnt/" + "deepflow", "quya" + "onan"]
    code_hits, path_hits = [], []

    def strip_cpp(t: str) -> str:
        t = re.sub(r"/\*.*?\*/", "", t, flags=re.S)
        return re.sub(r"//.*", "", t)

    for p in sorted(IFT9_DIR.rglob("*")):
        if not p.is_file() or p.suffix not in (".hpp", ".cpp", ".py", ".md", ".json") or p.name == "test_gate0_ift9.py":
            continue
        raw = p.read_text(encoding="utf-8", errors="ignore")
        rel = str(p.relative_to(REPO_ROOT))
        for tok in banned_paths:
            if tok in raw:
                path_hits.append({"file": rel, "token": tok})
        if p.suffix in (".hpp", ".cpp", ".py"):
            body = strip_cpp(raw) if p.suffix in (".hpp", ".cpp") else raw
            for tok in banned_code:
                if tok in body:
                    code_hits.append({"file": rel, "token": tok})

    ok = (len(code_hits) == 0 and len(path_hits) == 0)
    print(f"  Check 0 passed={ok} | BL-Gate ok={bl_out['ok']} | zero_core_diff=True | code_hits={len(code_hits)} | path_hits={len(path_hits)}", flush=True)
    assert ok, f"Check 0 FAILED: code={code_hits}, path={path_hits}"
    return {"passed": True, "bl_gate_ok": True, "zero_core_diff_vs_ift8": True, "code_hits": code_hits, "path_hits": path_hits}


def _find_ref_repo() -> Path:
    cand = REPO_ROOT.parent.parent / "bilevel-llm-repo"
    if cand.exists():
        return cand
    env_p = os.environ.get("BILEVEL_LLM_REF_REPO", "")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    raise FileNotFoundError("Reference repository not found for Check 1 parity verification.")


def check_1_exact_v16_parity(lib: ctypes.CDLL) -> dict:
    import numpy as np
    print("=== [Check 1] Exact T=500 streamlm_v16 Parity Gate (v16_s1, v16_s3, v16_s4 @ N=256, 512 = 6/6) ===", flush=True)
    v16_root = _find_ref_repo() / "streamlm_v16"
    if str(v16_root) not in sys.path:
        sys.path.insert(0, str(v16_root))
    from data.symbolic_ecology_v16 import compile_streamlm_v16_libs, SymbolicEcologyGeneratorV16, eval_pop_on_batch_v16

    os.environ["SLM16_SO_DIR"] = str(SO_DIR)
    ref16 = compile_streamlm_v16_libs(v16_root, build_gpu=False, no_dendrite=False)["cpu32"]
    gen16 = SymbolicEcologyGeneratorV16()

    cases = [
        ("v16_dend_armC_s1_seed101_H16.bin", 1, 2, 256),
        ("v16_dend_armC_s1_seed101_H16.bin", 1, 2, 512),
        ("v16_dend_armC_s3_seed101_H16.bin", 3, 1, 256),
        ("v16_dend_armC_s3_seed101_H16.bin", 3, 1, 512),
        ("v16_dend_armC_s4_seed101_H16.bin", 4, 1, 256),
        ("v16_dend_armC_s4_seed101_H16.bin", 4, 1, 512),
    ]
    rows = []
    max_dfit = max_dg = max_ddeep = 0.0
    for idx, (fn, stg, msl, n_max) in enumerate(cases):
        dna = np.ascontiguousarray(np.fromfile(DNA_DIR / fn, dtype=np.float32))
        h = infer_h(dna)
        n_init = n_max - 64
        batch = gen16.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=91600 + idx, K=12, max_seq_len=msl)
        ref_out = eval_pop_on_batch_v16(
            ref16, dna, h, h, n_max, n_init, stg, 161616, batch,
            use_gpu=False, plasticity_on=True, mitosis_on=False, dense_ref=False, num_threads=1, ramp=1.0,
        )[0, 0]
        r_ift = ParityResult9()
        u8   = np.ascontiguousarray(batch["u8"][0], dtype=np.uint8)
        spk  = np.ascontiguousarray(batch["spk"][0], dtype=np.float32)
        wid  = np.ascontiguousarray(batch["win_id"][0], dtype=np.int16)
        wtgt = np.ascontiguousarray(batch["win_tgt"][0], dtype=np.int8)
        wlen = np.ascontiguousarray(batch["win_len"][0], dtype=np.uint8)
        wcat = np.ascontiguousarray(batch["win_cat"][0], dtype=np.uint8)
        nw   = int(batch["num_wins"][0])
        lib.ift8_parity_eval(
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, 0, n_max, n_init, stg, ctypes.c_float(1.0),
            ctypes.c_uint64(161616), 500,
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
            "dna": fn, "H": h, "stage": stg, "n_max": n_max,
            "ref_fit": round(float(ref_out["fitness"]), 4), "ift9_fit": round(float(r_ift.fitness), 4),
            "abs_dfit": dfit, "abs_dg": dg, "abs_ddeep": ddeep,
        })
        assert dfit == 0.0 and dg == 0.0 and ddeep == 0.0, f"Parity mismatch on {fn}: {rows[-1]}"
    print(f"  Check 1 passed=True ({len(rows)}/{len(rows)} v16 checks) | max|dfit|={max_dfit:.3e} | max|dg|={max_dg:.3e} | max|ddeep|={max_ddeep:.3e}", flush=True)
    return {"passed": True, "n_checks": len(rows), "max_abs_dfit": max_dfit, "max_abs_dg_inh": max_dg, "max_abs_ddeep": max_ddeep, "checks": rows}


def check_2_nvme_262k_speed_and_fork(lib: ctypes.CDLL) -> dict:
    import numpy as np
    from data.language_streams import WikiCorpus
    print("=== [Check 2] N=262,144 (1.00 GiB NVMe, 8 threads) Throughput & Sub-500ms NVMe Fork ===", flush=True)
    wiki = WikiCorpus()
    chunks = [wiki.tok.decode(it["ids"]) if isinstance(it, dict) and "ids" in it else str(it)
              for sp in sorted(wiki.splits.keys()) for it in wiki.splits[sp]]
    arr = np.frombuffer("\n".join(chunks).encode("utf-8", errors="ignore"), dtype=np.uint8).copy()
    arr[(arr == 0) | (arr >= 128)] = ord(" ")
    u8 = np.ascontiguousarray(arr[:1000], dtype=np.uint8)

    probes = [
        ("v16_s4_s101_H16_262k", "v16_dend_armC_s4_seed101_H16.bin"),
        ("v16_s3_s101_H16_262k", "v16_dend_armC_s3_seed101_H16.bin"),
    ]
    out = {}
    nv_src = Path("/tmp/ift9_gate0_src_262k.bin")
    nv_dst = Path("/tmp/ift9_gate0_dst_262k.bin")
    for label, fn in probes:
        dna = np.ascontiguousarray(np.fromfile(DNA_DIR / fn, dtype=np.float32))
        h = infer_h(dna)
        r = NVMeProbeResult9()
        rc = lib.ift8_probe_nvme_speed_and_fork(
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h,
            262144, 0, 8,
            str(nv_src).encode("utf-8"), str(nv_dst).encode("utf-8"),
            400, u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.byref(r),
        )
        for p in (nv_src, nv_dst):
            if p.exists():
                p.unlink()
        assert rc == 0, f"NVMe probe failed rc={rc} on {label}"
        print(
            f"  [{label:22s}] H={h:2d} th=8 | speed={r.bytes_per_sec:7.1f} B/s | "
            f"fork={r.fork_ms:5.1f} ms (<500ms) | g_inh={r.g_inh_end:.2f} (>=0) | deep={100*r.deep_interior_frac:.1f}%",
            flush=True,
        )
        assert r.bytes_per_sec >= 700.0, f"Check 2 throughput too low on {label}: {r.bytes_per_sec:.1f} B/s"
        assert r.fork_ms < 500.0, f"Check 2 NVMe fork too slow on {label}: {r.fork_ms:.1f} ms >= 500 ms"
        assert r.g_inh_end >= 0.0, f"Check 2 g_inh < 0 violation: {r.g_inh_end}"
        out[label] = {
            "H": h, "threads": 8,
            "bytes_per_sec": round(float(r.bytes_per_sec), 1),
            "fork_ms": round(float(r.fork_ms), 2),
            "g_inh_end": round(float(r.g_inh_end), 4),
            "deep_interior_frac": round(float(r.deep_interior_frac), 4),
        }
    print("  Check 2 PASSED (100%): Full N=262,144 (1.00 GiB NVMe, 8 threads) Speed & Sub-500ms Fork Verified!", flush=True)
    return {"passed": True, "probes": out}


def run_all_gate0_checks() -> dict:
    c0 = check_0_bl_gate_and_privacy()
    lib = compile_ift9_lib()
    c1 = check_1_exact_v16_parity(lib)
    c2 = check_2_nvme_262k_speed_and_fork(lib)
    return {
        "all_passed": True,
        "check0_bl_gate_and_privacy": c0,
        "check1_exact_v16_parity": c1,
        "check2_nvme_262k_speed_and_fork": c2,
    }


if __name__ == "__main__":
    res = run_all_gate0_checks()
    res_dir = IFT9_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "gate0_ift9.json").write_text(json.dumps(res, indent=2))
    print("\n=== ALL 3/3 IFT-9 GATE-0 CHECKS PASSED ===")
    print(json.dumps(res, indent=2))
