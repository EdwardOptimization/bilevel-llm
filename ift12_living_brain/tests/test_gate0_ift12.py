#!/usr/bin/env python3
"""
Starship IFT-12 Permanent Gate-0 Suite (3/3 PASS mandatory before Stage flights):
  - Check 0: Bitter-Lesson Gate (`tools/bitter_lesson_gate.py --mode pre-launch`),
             18-DNA SHA-256 manifest verification (6 v16 + 6 v22 + 6 v23), 0 crutches, 0 path leaks.
  - Check 1: Exact 0.000e+00 bit-for-bit T=500 parity of StreamLM v23 (U_DIM=4: s1_101@256,
             s1_202@512, s3_101@256, s3_303@512) against official streamlm_v23 reference library,
             PLUS StreamLM v16 (U_DIM=1) exact parity (8/8 checks).
  - Check 2: Full N=262,144 (1.00 GiB NVMe, 8 CPU threads) throughput, <500ms fork_from(),
             and steady-state g_inh >= 0 comparison (v23 vs v22 vs v16).
"""
import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "8")

IFT12_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = IFT12_DIR.parent
DNA_DIR   = IFT12_DIR / "frozen_dna"
RES_DIR   = IFT12_DIR / "results"
SO_DIR    = Path("/tmp/ift12_so")
RES_DIR.mkdir(parents=True, exist_ok=True)
SO_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class ParityResult12(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float), ("cum_net_energy", ctypes.c_float),
        ("energy_final", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("deep_interior_frac", ctypes.c_float),
        ("ticks_alive", ctypes.c_int), ("repro_count", ctypes.c_int), ("awake_final", ctypes.c_int),
    ]


class NVMeProbeResult12(ctypes.Structure):
    _fields_ = [
        ("deep_interior_frac", ctypes.c_double), ("g_inh_end", ctypes.c_double),
        ("mean_active_hid", ctypes.c_double), ("bytes_per_sec", ctypes.c_double),
        ("wall_sec", ctypes.c_double), ("fork_ms", ctypes.c_double),
        ("total_hid_firing", ctypes.c_longlong),
    ]


class ChapterM96Metrics12(ctypes.Structure):
    _fields_ = [
        ("ch", ctypes.c_int), ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int),
        ("repro_ch", ctypes.c_int), ("resusc_ch", ctypes.c_int),
        ("acc_1hop", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("g_inh_end", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
    ]


class LateAsciiMetrics12(ctypes.Structure):
    _fields_ = [
        ("acc_1hop", ctypes.c_float), ("acc_2hop_late", ctypes.c_float),
        ("acc_3hop_late", ctypes.c_float), ("postmut_2hl", ctypes.c_float),
        ("postmut_3hl", ctypes.c_float), ("unknown_silence", ctypes.c_float),
        ("prose_silence", ctypes.c_float), ("mean_active_hid", ctypes.c_float),
        ("g_inh_final", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int),
        ("q2l_tot", ctypes.c_int), ("q2l_ok", ctypes.c_int),
        ("q3l_tot", ctypes.c_int), ("q3l_ok", ctypes.c_int),
        ("pm2l_tot", ctypes.c_int), ("pm2l_ok", ctypes.c_int),
        ("pm3l_tot", ctypes.c_int), ("pm3l_ok", ctypes.c_int),
    ]


class FirstShotSwapMetrics12(ctypes.Structure):
    _fields_ = [
        ("base_1hop_acc", ctypes.c_float), ("acc_1st_A", ctypes.c_float), ("acc_1st_B", ctypes.c_float),
        ("acc_1st_pooled", ctypes.c_float), ("acc_mask", ctypes.c_float),
        ("delta_swap", ctypes.c_float), ("d_joint", ctypes.c_float),
        ("rl4_q1_acc", ctypes.c_float), ("rl4_q4_acc", ctypes.c_float),
        ("speak_rate_A", ctypes.c_float), ("speak_rate_B", ctypes.c_float), ("speak_rate_mask", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("g_inh_final", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("exam_max_abs_blood_dE", ctypes.c_double),
        ("exam_max_queries_per_entity", ctypes.c_int), ("n_probes", ctypes.c_int),
        ("ok_A", ctypes.c_int), ("ok_B", ctypes.c_int), ("ok_mask", ctypes.c_int), ("joint_ok", ctypes.c_int),
    ]


class Ascii4CharMetrics12(ctypes.Structure):
    _fields_ = [
        ("acc_l1", ctypes.c_float), ("acc_l2", ctypes.c_float),
        ("acc_l3", ctypes.c_float), ("acc_l4", ctypes.c_float),
        ("late_acc_l3", ctypes.c_float), ("late_acc_l4", ctypes.c_float),
        ("acc_l4_p2", ctypes.c_float), ("acc_l4_p3", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("l1_tot", ctypes.c_int), ("l1_ok", ctypes.c_int),
        ("l2_tot", ctypes.c_int), ("l2_ok", ctypes.c_int),
        ("l3_tot", ctypes.c_int), ("l3_ok", ctypes.c_int),
        ("l4_tot", ctypes.c_int), ("l4_ok", ctypes.c_int),
        ("late_l3_tot", ctypes.c_int), ("late_l3_ok", ctypes.c_int),
        ("late_l4_tot", ctypes.c_int), ("late_l4_ok", ctypes.c_int),
        ("repro_total", ctypes.c_int),
    ]


class Comp2FacMetrics12(ctypes.Structure):
    _fields_ = [
        ("train_exact", ctypes.c_float), ("train_c1", ctypes.c_float), ("train_c2", ctypes.c_float),
        ("held_exact", ctypes.c_float), ("held_c1", ctypes.c_float), ("held_c2", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("tr_tot", ctypes.c_int), ("tr_ok", ctypes.c_int),
        ("h_tot", ctypes.c_int), ("h_ok", ctypes.c_int),
        ("h_c1_ok", ctypes.c_int), ("h_c2_ok", ctypes.c_int),
    ]


class ClosedLoopMetrics12(ctypes.Structure):
    _fields_ = [
        ("base_cue_acc", ctypes.c_float),
        ("closed_inspect_rate", ctypes.c_float), ("closed_inspect_and_harvest", ctypes.c_float),
        ("closed_harvest_given_inspect", ctypes.c_float),
        ("closed_late_inspect_rate", ctypes.c_float), ("closed_late_inspect_and_harvest", ctypes.c_float),
        ("yoked_inspect_rate", ctypes.c_float), ("yoked_harvest", ctypes.c_float),
        ("yoked_late_harvest", ctypes.c_float),
        ("agency_lift", ctypes.c_float), ("late_agency_lift", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("g_inh_final", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("n_episodes", ctypes.c_int), ("closed_insp_cnt", ctypes.c_int), ("closed_both_cnt", ctypes.c_int),
        ("yoked_insp_cnt", ctypes.c_int), ("yoked_harv_cnt", ctypes.c_int),
    ]


class BrainInfo12(ctypes.Structure):
    _fields_ = [
        ("N_total", ctypes.c_int), ("M_ports", ctypes.c_int), ("U_dim", ctypes.c_int),
        ("H_c", ctypes.c_int), ("H_l", ctypes.c_int), ("n_deep_cells", ctypes.c_int),
        ("g_inh", ctypes.c_float), ("deep_interior_frac", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("w_nonzero_pct", ctypes.c_float),
        ("s2_consol_pct", ctypes.c_float), ("tick", ctypes.c_uint64),
    ]


def infer_h_udim(dna) -> tuple:
    n = len(dna)
    for u_dim in (1, 4):
        c_in = 7 + u_dim
        c_out = 6 + 2 * u_dim
        denom = c_in + c_out + 15
        if (n - 6) % denom == 0:
            return (n - 6) // denom, u_dim
    raise ValueError(f"Unexpected DNA float count: {n}")


def load_dna_info(path: Path):
    arr = np.ascontiguousarray(np.fromfile(path, dtype=np.float32), dtype=np.float32)
    h, ud = infer_h_udim(arr)
    return arr, h, ud


def compile_ift12_lib() -> ctypes.CDLL:
    src = IFT12_DIR / "engine" / "ift12_engine.cpp"
    hdr = IFT12_DIR / "core" / "nvme_vecsoma_ift12.hpp"
    so  = SO_DIR / "libift12_engine.so"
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

    lib.ift12_parity_eval.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int,
        u8_p, f32_p, i16_p, i8_p, u8_p, u8_p, ctypes.c_int, ctypes.POINTER(ParityResult12),
    ]
    lib.ift12_parity_eval.restype = ctypes.c_int

    lib.ift12_probe_nvme_speed_and_fork.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, u8_p, ctypes.POINTER(NVMeProbeResult12),
    ]
    lib.ift12_probe_nvme_speed_and_fork.restype = ctypes.c_int

    lib.ift12_run_continual_m96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int, i32_p, ctypes.POINTER(ChapterM96Metrics12),
    ]
    lib.ift12_run_continual_m96.restype = ctypes.c_int

    lib.ift12_run_late_ascii96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, u8_p, ctypes.c_int, ctypes.POINTER(LateAsciiMetrics12),
    ]
    lib.ift12_run_late_ascii96.restype = ctypes.c_int

    lib.ift12_run_firstshot_edgeswap.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p, i16_p,
        ctypes.c_int, u8_p, ctypes.c_int, ctypes.POINTER(FirstShotSwapMetrics12),
    ]
    lib.ift12_run_firstshot_edgeswap.restype = ctypes.c_int

    lib.ift12_run_4char_ascii96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(Ascii4CharMetrics12),
    ]
    lib.ift12_run_4char_ascii96.restype = ctypes.c_int

    lib.ift12_run_comp2fac_ascii96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, u8_p, ctypes.c_int, ctypes.POINTER(Comp2FacMetrics12),
    ]
    lib.ift12_run_comp2fac_ascii96.restype = ctypes.c_int

    lib.ift12_run_closed_loop_inquiry.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p,
        ctypes.c_int, u8_p, i32_p, i16_p,
        ctypes.c_int, i32_p, i32_p, u8_p, ctypes.c_int, ctypes.POINTER(ClosedLoopMetrics12),
    ]
    lib.ift12_run_closed_loop_inquiry.restype = ctypes.c_int
    return lib


def check0_bl_gate_manifest_privacy() -> dict:
    print("=== [Check 0] Bitter-Lesson Gate + 18-DNA SHA-256 Manifest + Anti-Crutch & Privacy Scan ===", flush=True)
    gate_py = REPO_ROOT / "tools" / "bitter_lesson_gate.py"
    p = subprocess.run(
        [sys.executable, "-IB", str(gate_py), "--mode", "pre-launch", "--target-dir", str(IFT12_DIR)],
        capture_output=True, text=True, check=False,
    )
    bl_out = json.loads(p.stdout) if p.stdout.strip().startswith("{") else {"ok": False, "raw": p.stdout + p.stderr}
    bl_ok = bool(bl_out.get("ok", False)) and p.returncode == 0

    manifest = DNA_DIR / "SHA256SUMS.txt"
    verified = 0
    bad_dna = []
    for line in manifest.read_text().splitlines():
        if not line.strip(): continue
        expected_sha, fname = line.split()
        fp = DNA_DIR / fname
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest() if fp.exists() else "MISSING"
        if actual_sha == expected_sha: verified += 1
        else: bad_dna.append((fname, expected_sha, actual_sha))

    banned_code = [
        "is_plastic_edge", "g_pv_surf", "g_pv_deep", "g_inh_deep", "G_PV_TONIC",
        "measure_active_column_occupancy", "cortical_th_scale", "PORTAL_NEURONS",
        "cur_ff", "shunt_cc", "cort_plast_gate", "assoc_g", "G_omega", "softmax",
    ]
    banned_paths = ["/home/", "/root/", "/mnt/deepflow", "quyaonan"]
    code_hits, path_hits = [], []
    for fp in sorted(IFT12_DIR.rglob("*")):
        if not fp.is_file() or fp.suffix not in (".hpp", ".cpp", ".py", ".json", ".md"):
            continue
        txt = fp.read_text(errors="ignore")
        rel = str(fp.relative_to(IFT12_DIR))
        if fp.name != "test_gate0_ift12.py":
            for tok in banned_paths:
                if tok in txt: path_hits.append(f"{rel}:{tok}")
            if fp.suffix in (".hpp", ".cpp"):
                stripped = re.sub(r"//.*", "", re.sub(r"/\*.*?\*/", "", txt, flags=re.S))
                for tok in banned_code:
                    if tok in stripped: code_hits.append(f"{rel}:{tok}")

    passed = bl_ok and verified == 18 and len(bad_dna) == 0 and len(code_hits) == 0 and len(path_hits) == 0
    print(f"  Check 0 passed={passed} | BL-Gate ok={bl_ok} | dna_manifest={verified}/18 | code_hits={len(code_hits)} | path_hits={len(path_hits)}", flush=True)
    if not passed:
        raise AssertionError(f"Check 0 failed: bl={bl_out}, bad_dna={bad_dna}, code_hits={code_hits}, path_hits={path_hits}")
    return {"passed": passed, "bl_gate_ok": bl_ok, "dna_manifest_verified": verified, "code_hits": code_hits, "path_hits": path_hits}


def check1_exact_parity(lib: ctypes.CDLL) -> dict:
    print("=== [Check 1] Exact T=500 Parity Gate: streamlm_v16 (U_DIM=1) & streamlm_v23 (U_DIM=4) ===", flush=True)
    ref_root = REPO_ROOT.parent.parent / "bilevel-llm-repo"
    if not (ref_root / "streamlm_v23").exists():
        ref_root = Path(os.environ.get("STREAMLM_REF_REPO", str(REPO_ROOT)))
    v16_root = ref_root / "streamlm_v16"
    v23_root = ref_root / "streamlm_v23"
    for r in (str(v16_root), str(v23_root)):
        if r not in sys.path: sys.path.insert(0, r)
    from data.symbolic_ecology_v16 import compile_streamlm_v16_libs, SymbolicEcologyGeneratorV16, eval_pop_on_batch_v16
    from data.symbolic_ecology_v23 import compile_streamlm_v23_libs, SymbolicEcologyGeneratorV23, eval_pop_on_batch_v23

    os.environ["SLM16_SO_DIR"] = str(SO_DIR)
    os.environ["SLM23_SO_DIR"] = str(SO_DIR)
    ref16 = compile_streamlm_v16_libs(v16_root, build_gpu=False, no_dendrite=False)["cpu32"]
    ref23 = compile_streamlm_v23_libs(v23_root, build_gpu=False, no_dendrite=False, u_dim=4)["cpu32"]
    gen16 = SymbolicEcologyGeneratorV16()
    gen23 = SymbolicEcologyGeneratorV23()

    cases = [
        ("v16", 1, "v16_dend_armC_s1_seed101_H16.bin", 1, 2, 256),
        ("v16", 1, "v16_dend_armC_s1_seed202_H16.bin", 1, 2, 512),
        ("v16", 1, "v16_dend_armC_s3_seed101_H16.bin", 3, 1, 256),
        ("v16", 1, "v16_dend_armC_s3_seed303_H16.bin", 3, 1, 512),
        ("v23", 4, "v23_dend_armC_s1_seed101_H16.bin", 1, 2, 256),
        ("v23", 4, "v23_dend_armC_s1_seed202_H16.bin", 1, 2, 512),
        ("v23", 4, "v23_dend_armC_s3_seed101_H16.bin", 3, 1, 256),
        ("v23", 4, "v23_dend_armC_s3_seed303_H16.bin", 3, 1, 512),
    ]
    checks = []
    max_dfit = max_dg = max_dd = 0.0
    for idx, (fam, ud, fname, stg, msl, nmax) in enumerate(cases):
        arr, h, ud_det = load_dna_info(DNA_DIR / fname)
        assert ud_det == ud
        n_init = nmax - 64
        if fam == "v16":
            batch = gen16.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=12160 + idx, K=12, max_seq_len=msl)
            ref = eval_pop_on_batch_v16(ref16, arr, h, h, nmax, n_init, stg, 161616, batch, use_gpu=False, plasticity_on=True, mitosis_on=False, dense_ref=False, num_threads=1, ramp=1.0)[0, 0]
        else:
            batch = gen23.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=12230 + idx, K=12, max_seq_len=msl)
            ref = eval_pop_on_batch_v23(ref23, arr, h, h, nmax, n_init, stg, 161616, batch, use_gpu=False, plasticity_on=True, mitosis_on=False, dense_ref=False, num_threads=1, ramp=1.0)[0, 0]
        u8   = np.ascontiguousarray(batch["u8"][0], dtype=np.uint8)
        spk  = np.ascontiguousarray(batch["spk"][0], dtype=np.float32)
        wid  = np.ascontiguousarray(batch["win_id"][0], dtype=np.int16)
        wtgt = np.ascontiguousarray(batch["win_tgt"][0], dtype=np.int8)
        wlen = np.ascontiguousarray(batch["win_len"][0], dtype=np.uint8)
        wcat = np.ascontiguousarray(batch["win_cat"][0], dtype=np.uint8)
        nw   = int(batch["num_wins"][0])
        out  = ParityResult12()
        rc = lib.ift12_parity_eval(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud,
            nmax, n_init, stg, ctypes.c_float(1.0), ctypes.c_uint64(161616), 500,
            u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            spk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            nw, ctypes.byref(out),
        )
        assert rc == 0
        dfit = abs(float(ref["fitness"]) - float(out.fitness))
        dg   = abs(float(ref["g_inh_final"]) - float(out.g_inh_final))
        dd   = abs(float(ref["deep_interior_frac"]) - float(out.deep_interior_frac))
        max_dfit = max(max_dfit, dfit); max_dg = max(max_dg, dg); max_dd = max(max_dd, dd)
        checks.append({"family": fam, "u_dim": ud, "dna": fname, "n_max": nmax, "ref_fit": round(float(ref["fitness"]), 4), "ift12_fit": round(float(out.fitness), 4), "abs_dfit": dfit, "abs_dg": dg, "abs_ddeep": dd})
    passed = (max_dfit == 0.0 and max_dg == 0.0 and max_dd == 0.0)
    print(f"  Check 1 passed={passed} (8/8 checks, v16 U_DIM=1 & v23 U_DIM=4) | max|dfit|={max_dfit:.3e} | max|dg|={max_dg:.3e} | max|ddeep|={max_dd:.3e}", flush=True)
    if not passed:
        raise AssertionError(f"Parity drift: {checks}")
    return {"passed": passed, "n_checks": len(checks), "max_abs_dfit": max_dfit, "max_abs_dg_inh": max_dg, "max_abs_ddeep": max_dd, "checks": checks}


def check2_nvme_262k_probe(lib: ctypes.CDLL) -> dict:
    print("=== [Check 2] N=262,144 (1.00 GiB NVMe, 8 threads) Speed, <500ms Fork & g_inh Comparison (v23 vs v22 vs v16) ===", flush=True)
    u8 = np.frombuffer((b"the river flows across the quiet valley under a clear sky with cool wind " * 30), dtype=np.uint8).copy()
    specs = [
        ("v23_s3_s101", "v23_dend_armC_s3_seed101_H16.bin"),
        ("v23_s1_s101", "v23_dend_armC_s1_seed101_H16.bin"),
        ("v22_s3_s101", "v22_dend_armC_s3_seed101_H16.bin"),
        ("v16_s3_s101", "v16_dend_armC_s3_seed101_H16.bin"),
    ]
    probes = {}
    all_ok = True
    for tag, fn in specs:
        arr, h, ud = load_dna_info(DNA_DIR / fn)
        p_src = Path(f"/tmp/ift12_g0_{tag}_src.bin")
        p_dst = Path(f"/tmp/ift12_g0_{tag}_dst.bin")
        for p in (p_src, p_dst):
            if p.exists(): p.unlink()
        r = NVMeProbeResult12()
        rc = lib.ift12_probe_nvme_speed_and_fork(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, 262144, 8,
            str(p_src).encode("utf-8"), str(p_dst).encode("utf-8"),
            400, u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.byref(r),
        )
        for p in (p_src, p_dst):
            if p.exists(): p.unlink()
        assert rc == 0
        ok = (r.fork_ms < 500.0 and r.g_inh_end >= 0.0 and r.bytes_per_sec >= 500.0)
        all_ok &= ok
        probes[tag] = {
            "u_dim": ud, "H": h, "threads": 8,
            "bytes_per_sec": round(float(r.bytes_per_sec), 1),
            "fork_ms": round(float(r.fork_ms), 2),
            "g_inh_end": round(float(r.g_inh_end), 4),
            "mean_active_hid": round(float(r.mean_active_hid), 2),
            "deep_interior_frac": round(float(r.deep_interior_frac), 4),
        }
        print(
            f"  [{tag:12s}] K={ud} | speed={r.bytes_per_sec:7.1f} B/s | fork={r.fork_ms:5.1f} ms (<500ms) "
            f"| g_inh={r.g_inh_end:.3f} (>=0) | actH={r.mean_active_hid:5.1f} | deep={100*r.deep_interior_frac:.1f}%",
            flush=True,
        )
    assert all_ok, f"Check 2 failed: {probes}"
    print("  Check 2 PASSED (100%): Full N=262,144 (1.00 GiB NVMe) v23 vs v22 vs v16 Verified!", flush=True)
    return {"passed": all_ok, "probes": probes}


def run_all_gate0_checks() -> dict:
    c0 = check0_bl_gate_manifest_privacy()
    lib = compile_ift12_lib()
    c1 = check1_exact_parity(lib)
    c2 = check2_nvme_262k_probe(lib)
    out = {
        "all_passed": bool(c0["passed"] and c1["passed"] and c2["passed"]),
        "check0_bl_gate_manifest_privacy": c0,
        "check1_exact_v16_and_v23_parity": c1,
        "check2_nvme_262k_probe": c2,
    }
    (RES_DIR / "gate0_ift12.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== ALL 3/3 IFT-12 GATE-0 CHECKS PASSED ===", flush=True)
    return out


if __name__ == "__main__":
    run_all_gate0_checks()
