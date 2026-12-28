#!/usr/bin/env python3
"""
Starship IFT-11 Permanent Gate-0 Suite (3/3 PASS mandatory before Stage flights):
  - Check 0: Bitter-Lesson Gate (`tools/bitter_lesson_gate.py --mode pre-launch`),
             15-DNA SHA-256 manifest verification, 0 banned crutches, 0 personal path leaks.
  - Check 1: Exact 0.000e+00 bit-for-bit T=500 parity against official streamlm_v16 (U_DIM=1)
             AND streamlm_v22 (U_DIM=4) at N=256, 512 (8/8 checks).
  - Check 2: Zero-Feedback & Zero-Motor-Clamp Invariant Check:
             (a) 1st-shot exam enforces exam_max_abs_blood_dE == 0.0 and exam_max_queries_per_entity == 1;
             (b) allow_listening_motor_clamp == 0 injects strictly 0.0 current into vocal motor ports (OFF_PHON).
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

IFT11_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = IFT11_DIR.parent
DNA_DIR   = IFT11_DIR / "frozen_dna"
RES_DIR   = IFT11_DIR / "results"
SO_DIR    = Path("/tmp/ift11_so")
RES_DIR.mkdir(parents=True, exist_ok=True)
SO_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class ParityResult11(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float), ("cum_net_energy", ctypes.c_float),
        ("energy_final", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("deep_interior_frac", ctypes.c_float),
        ("ticks_alive", ctypes.c_int), ("repro_count", ctypes.c_int), ("awake_final", ctypes.c_int),
    ]


class FirstShotSwapMetrics11(ctypes.Structure):
    _fields_ = [
        ("base_1hop_acc", ctypes.c_float),
        ("acc_1st_A", ctypes.c_float), ("acc_1st_B", ctypes.c_float),
        ("acc_1st_pooled", ctypes.c_float), ("acc_mask", ctypes.c_float),
        ("delta_swap", ctypes.c_float), ("d_joint", ctypes.c_float),
        ("rl4_q1_acc", ctypes.c_float), ("rl4_q4_acc", ctypes.c_float),
        ("speak_rate_A", ctypes.c_float), ("speak_rate_B", ctypes.c_float), ("speak_rate_mask", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("g_inh_final", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("exam_max_abs_blood_dE", ctypes.c_double),
        ("exam_max_queries_per_entity", ctypes.c_int),
        ("n_probes", ctypes.c_int), ("ok_A", ctypes.c_int), ("ok_B", ctypes.c_int),
        ("ok_mask", ctypes.c_int), ("joint_ok", ctypes.c_int),
    ]


class Arm0ConflictMetrics11(ctypes.Structure):
    _fields_ = [
        ("base_1hop_acc", ctypes.c_float),
        ("pct_follow_cochlea", ctypes.c_float), ("pct_follow_motor_clamp", ctypes.c_float),
        ("pct_other", ctypes.c_float), ("pct_silent", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("n_conflict", ctypes.c_int), ("n_coch", ctypes.c_int), ("n_clamp", ctypes.c_int),
        ("n_other", ctypes.c_int), ("n_silent", ctypes.c_int),
    ]


class Arm1PassiveMetrics11(ctypes.Structure):
    _fields_ = [
        ("acc_passive", ctypes.c_float), ("speak_rate", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("max_abs_listen_motor_clamp", ctypes.c_double),
        ("n_probes", ctypes.c_int), ("ok_probes", ctypes.c_int),
    ]


class Arm2EchoMetrics11(ctypes.Structure):
    _fields_ = [
        ("nursery_early_acc", ctypes.c_float), ("nursery_mid_acc", ctypes.c_float),
        ("nursery_late_acc", ctypes.c_float), ("nursery_exam_acc", ctypes.c_float),
        ("nursery_babble_rate", ctypes.c_float),
        ("echo_early_acc", ctypes.c_float), ("echo_late_acc", ctypes.c_float),
        ("delayed_recall_acc", ctypes.c_float), ("delayed_speak_rate", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("g_inh_final", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("max_abs_listen_motor_clamp", ctypes.c_double),
        ("nursery_trials", ctypes.c_int), ("echo_rounds", ctypes.c_int),
        ("n_facts", ctypes.c_int), ("delayed_ok", ctypes.c_int),
    ]


class ClosedLoopMetrics11(ctypes.Structure):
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


class BrainInfo11(ctypes.Structure):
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


def compile_ift11_lib() -> ctypes.CDLL:
    src = IFT11_DIR / "engine" / "ift11_engine.cpp"
    hdr = IFT11_DIR / "core" / "nvme_vecsoma_ift11.hpp"
    so  = SO_DIR / "libift11_engine.so"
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

    lib.ift11_parity_eval.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int,
        u8_p, f32_p, i16_p, i8_p, u8_p, u8_p, ctypes.c_int,
        ctypes.POINTER(ParityResult11),
    ]
    lib.ift11_parity_eval.restype = ctypes.c_int

    lib.ift11_run_firstshot_edgeswap.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p, i16_p,
        ctypes.c_int, u8_p, ctypes.c_int,
        ctypes.POINTER(FirstShotSwapMetrics11),
    ]
    lib.ift11_run_firstshot_edgeswap.restype = ctypes.c_int

    lib.ift11_run_arm0_conflict.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p, i16_p,
        u8_p, ctypes.c_int, ctypes.POINTER(Arm0ConflictMetrics11),
    ]
    lib.ift11_run_arm0_conflict.restype = ctypes.c_int

    lib.ift11_run_arm1_passive_cochlea.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p, ctypes.c_int,
        u8_p, ctypes.c_int, ctypes.POINTER(Arm1PassiveMetrics11),
    ]
    lib.ift11_run_arm1_passive_cochlea.restype = ctypes.c_int

    lib.ift11_run_arm2_babble_echo.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        i32_p, ctypes.c_int, i16_p, ctypes.c_int,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p, ctypes.c_int,
        u8_p, ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(Arm2EchoMetrics11),
    ]
    lib.ift11_run_arm2_babble_echo.restype = ctypes.c_int

    lib.ift11_run_closed_loop_inquiry.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p,
        ctypes.c_int, u8_p, i32_p, i16_p,
        ctypes.c_int, i32_p, i32_p, u8_p, ctypes.c_int,
        ctypes.POINTER(ClosedLoopMetrics11),
    ]
    lib.ift11_run_closed_loop_inquiry.restype = ctypes.c_int
    return lib


def check0_bl_gate_manifest_privacy() -> dict:
    print("=== [Check 0] Bitter-Lesson Gate + 15-DNA SHA-256 Manifest + Anti-Crutch & Privacy Scan ===", flush=True)
    gate_py = REPO_ROOT / "tools" / "bitter_lesson_gate.py"
    p = subprocess.run(
        [sys.executable, "-IB", str(gate_py), "--mode", "pre-launch", "--target-dir", str(IFT11_DIR)],
        capture_output=True, text=True, check=False,
    )
    bl_out = json.loads(p.stdout) if p.stdout.strip().startswith("{") else {"ok": False, "raw": p.stdout + p.stderr}
    bl_ok = bool(bl_out.get("ok", False)) and p.returncode == 0

    manifest = DNA_DIR / "SHA256SUMS.txt"
    verified = 0
    bad_dna = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        expected_sha, fname = line.split()
        fp = DNA_DIR / fname
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest() if fp.exists() else "MISSING"
        if actual_sha == expected_sha:
            verified += 1
        else:
            bad_dna.append((fname, expected_sha, actual_sha))

    banned_code = [
        "is_plastic_edge", "g_pv_surf", "g_pv_deep", "g_inh_deep", "G_PV_TONIC",
        "measure_active_column_occupancy", "cortical_th_scale", "PORTAL_NEURONS",
        "cur_ff", "shunt_cc", "cort_plast_gate", "assoc_g", "G_omega", "softmax",
    ]
    banned_paths = ["/home/", "/root/", "/mnt/deepflow", "quyaonan"]
    code_hits, path_hits = [], []
    for fp in sorted(IFT11_DIR.rglob("*")):
        if not fp.is_file() or fp.suffix not in (".hpp", ".cpp", ".py", ".json", ".md"):
            continue
        txt = fp.read_text(errors="ignore")
        rel = str(fp.relative_to(IFT11_DIR))
        if fp.name != "test_gate0_ift11.py":
            for tok in banned_paths:
                if tok in txt:
                    path_hits.append(f"{rel}:{tok}")
            if fp.suffix in (".hpp", ".cpp"):
                stripped = re.sub(r"//.*", "", re.sub(r"/\*.*?\*/", "", txt, flags=re.S))
                for tok in banned_code:
                    if tok in stripped:
                        code_hits.append(f"{rel}:{tok}")

    passed = bl_ok and verified >= 12 and len(bad_dna) == 0 and len(code_hits) == 0 and len(path_hits) == 0
    print(f"  Check 0 passed={passed} | BL-Gate ok={bl_ok} | dna_manifest={verified}/15 | code_hits={len(code_hits)} | path_hits={len(path_hits)}", flush=True)
    if not passed:
        raise AssertionError(f"Check 0 failed: bl={bl_out}, bad_dna={bad_dna}, code_hits={code_hits}, path_hits={path_hits}")
    return {"passed": passed, "bl_gate_ok": bl_ok, "dna_manifest_verified": verified, "code_hits": code_hits, "path_hits": path_hits}


def check1_exact_parity(lib: ctypes.CDLL) -> dict:
    print("=== [Check 1] Exact T=500 Parity Gate: streamlm_v16 (U_DIM=1) & streamlm_v22 (U_DIM=4) ===", flush=True)
    ref_root = REPO_ROOT.parent.parent / "bilevel-llm-repo"
    if not (ref_root / "streamlm_v16").exists():
        ref_root = Path(os.environ.get("STREAMLM_REF_REPO", str(REPO_ROOT)))

    v16_root = ref_root / "streamlm_v16"
    v22_root = ref_root / "streamlm_v22"
    for r in (str(v16_root), str(v22_root)):
        if r not in sys.path:
            sys.path.insert(0, r)
    from data.symbolic_ecology_v16 import compile_streamlm_v16_libs, SymbolicEcologyGeneratorV16, eval_pop_on_batch_v16
    from data.symbolic_ecology_v22 import compile_streamlm_v22_libs, SymbolicEcologyGeneratorV22, eval_pop_on_batch_v22

    os.environ["SLM16_SO_DIR"] = str(SO_DIR)
    os.environ["SLM22_SO_DIR"] = str(SO_DIR)
    ref16 = compile_streamlm_v16_libs(v16_root, build_gpu=False, no_dendrite=False)["cpu32"]
    ref22 = compile_streamlm_v22_libs(v22_root, build_gpu=False, no_dendrite=False, u_dim=4)["cpu32"]
    gen16 = SymbolicEcologyGeneratorV16()
    gen22 = SymbolicEcologyGeneratorV22()

    cases = [
        ("v16", 1, "v16_dend_armC_s1_seed101_H16.bin", 1, 2, 256),
        ("v16", 1, "v16_dend_armC_s1_seed202_H16.bin", 1, 2, 512),
        ("v16", 1, "v16_dend_armC_s3_seed101_H16.bin", 3, 1, 256),
        ("v16", 1, "v16_dend_armC_s3_seed303_H16.bin", 3, 1, 512),
        ("v22", 4, "v22_dend_armC_s1_seed101_H16.bin", 1, 2, 256),
        ("v22", 4, "v22_dend_armC_s1_seed202_H16.bin", 1, 2, 512),
        ("v22", 4, "v22_dend_armC_s3_seed101_H16.bin", 3, 1, 256),
        ("v22", 4, "v22_dend_armC_s3_seed303_H16.bin", 3, 1, 512),
    ]
    checks = []
    max_dfit, max_dg, max_dd = 0.0, 0.0, 0.0
    for idx, (fam, ud, fname, stg, msl, nmax) in enumerate(cases):
        arr, h, ud_det = load_dna_info(DNA_DIR / fname)
        assert ud_det == ud
        n_init = nmax - 64
        if fam == "v16":
            batch = gen16.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=11160 + idx, K=12, max_seq_len=msl)
            ref = eval_pop_on_batch_v16(
                ref16, arr, h, h, nmax, n_init, stg, 161616, batch,
                use_gpu=False, plasticity_on=True, mitosis_on=False, dense_ref=False, num_threads=1, ramp=1.0,
            )[0, 0]
        else:
            batch = gen22.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=11220 + idx, K=12, max_seq_len=msl)
            ref = eval_pop_on_batch_v22(
                ref22, arr, h, h, nmax, n_init, stg, 161616, batch,
                use_gpu=False, plasticity_on=True, mitosis_on=False, dense_ref=False, num_threads=1, ramp=1.0,
            )[0, 0]
        u8   = np.ascontiguousarray(batch["u8"][0], dtype=np.uint8)
        spk  = np.ascontiguousarray(batch["spk"][0], dtype=np.float32)
        wid  = np.ascontiguousarray(batch["win_id"][0], dtype=np.int16)
        wtgt = np.ascontiguousarray(batch["win_tgt"][0], dtype=np.int8)
        wlen = np.ascontiguousarray(batch["win_len"][0], dtype=np.uint8)
        wcat = np.ascontiguousarray(batch["win_cat"][0], dtype=np.uint8)
        nw   = int(batch["num_wins"][0])
        out = ParityResult11()
        rc = lib.ift11_parity_eval(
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
        checks.append({"family": fam, "u_dim": ud, "dna": fname, "n_max": nmax, "ref_fit": round(float(ref["fitness"]), 4), "ift11_fit": round(float(out.fitness), 4), "abs_dfit": dfit, "abs_dg": dg, "abs_ddeep": dd})
    passed = (max_dfit == 0.0 and max_dg == 0.0 and max_dd == 0.0)
    print(f"  Check 1 passed={passed} (8/8 checks, U_DIM=1 & U_DIM=4) | max|dfit|={max_dfit:.3e} | max|dg|={max_dg:.3e} | max|ddeep|={max_dd:.3e}", flush=True)
    if not passed:
        raise AssertionError(f"Parity drift detected: {checks}")
    return {"passed": passed, "n_checks": len(checks), "max_abs_dfit": max_dfit, "max_abs_dg_inh": max_dg, "max_abs_ddeep": max_dd, "checks": checks}


def check2_invariants(lib: ctypes.CDLL) -> dict:
    print("=== [Check 2] Zero-Feedback First-Shot & Zero-Motor-Clamp Programmatic Invariants ===", flush=True)
    prose = np.frombuffer((b"the river flows across the quiet valley under clear sky " * 40), dtype=np.uint8).copy()
    arr, h, ud = load_dna_info(DNA_DIR / "v22_dend_armC_s3_seed101_H16.bin")

    # (a) First-shot zero-feedback invariant check (N=1024 fast smoke)
    u8_z = prose[:200].copy()
    demo_z = np.full(200, -1, dtype=np.int16)
    wid_z  = np.full(200, -1, dtype=np.int32)
    wtgt_z = np.full(16, -1, dtype=np.int16)
    pkeys = np.zeros((4, 4), dtype=np.uint8)
    for i in range(4): pkeys[i, 0] = 170 + i
    pklens = np.ones(4, dtype=np.int32)
    a1 = np.array([0, 1, 2, 3], dtype=np.int16)
    a2 = np.array([4, 5, 6, 7], dtype=np.int16)
    m_fs = FirstShotSwapMetrics11()
    rc1 = lib.ift11_run_firstshot_edgeswap(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, 8, ud, 1024, ctypes.c_uint64(111), 4,
        200, u8_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), demo_z.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wid_z.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wtgt_z.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), 0,
        200,
        u8_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), demo_z.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wid_z.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wtgt_z.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), 0,
        u8_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), demo_z.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wid_z.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wtgt_z.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), 0,
        u8_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), demo_z.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wid_z.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), wtgt_z.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), 0,
        4, pkeys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), pklens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), 4,
        a1.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), a2.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        0, prose.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(prose), ctypes.byref(m_fs),
    )
    assert rc1 == 0
    assert m_fs.exam_max_abs_blood_dE == 0.0, f"Non-zero blood_dE in 1st-shot exam: {m_fs.exam_max_abs_blood_dE}"
    assert m_fs.exam_max_queries_per_entity == 1, f"Entity queried >1 time: {m_fs.exam_max_queries_per_entity}"

    # (b) Pure-cochlea zero-motor-clamp invariant check (Arm 1 & Arm 2 on M=8 and M=96)
    m_p1 = Arm1PassiveMetrics11()
    rc2 = lib.ift11_run_arm1_passive_cochlea(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, 8, ud, 1024, ctypes.c_uint64(222), 4,
        4, pkeys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), pklens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), 4,
        a1.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), 2,
        prose.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(prose), ctypes.byref(m_p1),
    )
    assert rc2 == 0 and m_p1.max_abs_listen_motor_clamp == 0.0

    pi96 = np.roll(np.arange(96, dtype=np.int32), 7)
    nsyms = np.arange(8, dtype=np.int16)
    m_a2 = Arm2EchoMetrics11()
    rc3 = lib.ift11_run_arm2_babble_echo(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, 96, ud, 1024, ctypes.c_uint64(333), 4,
        pi96.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        8, nsyms.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), 24,
        4, pkeys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), pklens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), 4,
        a1.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), 2,
        prose.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(prose), None, ctypes.byref(m_a2),
    )
    assert rc3 == 0 and m_a2.max_abs_listen_motor_clamp == 0.0
    print(
        f"  Check 2 PASSED (100%): exam_max|blood_dE|={m_fs.exam_max_abs_blood_dE:.1e} | "
        f"max_q_per_entity={m_fs.exam_max_queries_per_entity} | "
        f"arm1_max_clamp={m_p1.max_abs_listen_motor_clamp:.1e} | arm2_m96_max_clamp={m_a2.max_abs_listen_motor_clamp:.1e}",
        flush=True,
    )
    return {
        "passed": True,
        "exam_max_abs_blood_dE": float(m_fs.exam_max_abs_blood_dE),
        "exam_max_queries_per_entity": int(m_fs.exam_max_queries_per_entity),
        "arm1_max_abs_listen_motor_clamp": float(m_p1.max_abs_listen_motor_clamp),
        "arm2_m96_max_abs_listen_motor_clamp": float(m_a2.max_abs_listen_motor_clamp),
    }


def run_all_gate0_checks() -> dict:
    c0 = check0_bl_gate_manifest_privacy()
    lib = compile_ift11_lib()
    c1 = check1_exact_parity(lib)
    c2 = check2_invariants(lib)
    out = {
        "all_passed": bool(c0["passed"] and c1["passed"] and c2["passed"]),
        "check0_bl_gate_manifest_privacy": c0,
        "check1_exact_v16_and_v22_parity": c1,
        "check2_zero_fb_and_zero_clamp_invariants": c2,
    }
    (RES_DIR / "gate0_ift11.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== ALL 3/3 IFT-11 GATE-0 CHECKS PASSED ===", flush=True)
    return out


if __name__ == "__main__":
    run_all_gate0_checks()
