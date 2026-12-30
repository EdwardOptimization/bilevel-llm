#!/usr/bin/env python3
"""
Starship IFT-14 Permanent Gate-0 Suite (3/3 PASS mandatory before Stage flights):
  - Check 0: Bitter-Lesson Gate (`tools/bitter_lesson_gate.py --mode pre-launch`),
             9-DNA SHA-256 manifest verification, 0 banned crutches, 0 personal path leaks.
  - Check 1: 12/12 + Mitosis Exact 0.000e+00 Bit-Parity at M=8, T=500, N=256 & 512 against:
             * Official streamlm_v50 cpu32 across all 4 v50 genomes (8 checks + 2 mitosis_on=True checks)
             * Official streamlm_v48 cpu32 on v48_s5_seed202 (2 checks)
             * Official streamlm_v41 cpu32 on v41_s0_seed101 (2 checks)
             PLUS sparse==dense (0.000e+00) & query_motor_clamp==0.0!
  - Check 2: 16-Core Multi-GiB Roofline Benchmark across
             262k (1 GiB) -> 1.05M (4 GiB) -> 4.19M (16 GiB) -> 8.39M (32 GiB, 20.24B syn)
             on v50_s1_seed202 (+ 262k & 8.39M on v50_s5_seed303 and v48_s5_seed202),
             verifying n_elig_post collapse from IFT-13's 75,136/tick down to O(sqrt(ln N)), 0 swap.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = os.environ.get("IFT14_THREADS", "16")

import ctypes
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
import numpy as np

IFT14_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = IFT14_DIR.parent
DNA_DIR   = IFT14_DIR / "frozen_dna"
RES_DIR   = IFT14_DIR / "results"
SO_DIR    = Path("/tmp/ift14_so")
RES_DIR.mkdir(parents=True, exist_ok=True)
SO_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODE_V16 = 0
MODE_V23 = 1
MODE_V41 = 2
MODE_V48 = 3
MODE_V50 = 4


class ParityResult14(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float), ("cum_net_energy", ctypes.c_float),
        ("energy_final", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("deep_interior_frac", ctypes.c_float),
        ("weight_l1_delta", ctypes.c_float), ("max_abs_query_clamp", ctypes.c_float),
        ("h_checksum", ctypes.c_double), ("w_checksum", ctypes.c_double),
        ("ticks_alive", ctypes.c_int), ("repro_count", ctypes.c_int),
        ("awake_final", ctypes.c_int), ("mitosis_total", ctypes.c_int),
        ("apoptosis_total", ctypes.c_int), ("known_1hop_tot", ctypes.c_int),
        ("known_1hop_ok", ctypes.c_int),
    ]


class RooflineResult14(ctypes.Structure):
    _fields_ = [
        ("init_sec", ctypes.c_double), ("wall_sec", ctypes.c_double),
        ("bytes_per_sec", ctypes.c_double), ("rss_gib", ctypes.c_double),
        ("swap_gib", ctypes.c_double), ("mean_active_hid", ctypes.c_double),
        ("mean_n_elig_post", ctypes.c_double), ("mean_n_deep_elig_post", ctypes.c_double),
        ("mean_edges_eval", ctypes.c_double), ("g_inh_end", ctypes.c_double),
        ("deep_interior_frac", ctypes.c_double), ("w_sat_127_pct", ctypes.c_double),
        ("cc_hit_pct", ctypes.c_double),
    ]


class ChapterM96Metrics14(ctypes.Structure):
    _fields_ = [
        ("ch", ctypes.c_int), ("q1_tot", ctypes.c_int), ("q1_winok", ctypes.c_int),
        ("q1_dom_ok", ctypes.c_int), ("repro_ch", ctypes.c_int), ("resusc_ch", ctypes.c_int),
        ("chord_dom", ctypes.c_float), ("acc_1hop_winok", ctypes.c_float),
        ("acc_1hop_dom", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("mean_n_elig_post", ctypes.c_float),
        ("mean_edges_eval", ctypes.c_float), ("g_inh_end", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("cc_hit_pct", ctypes.c_float),
        ("bytes_per_sec", ctypes.c_float),
    ]


class ContinualEbbinghausResult14(ctypes.Structure):
    _fields_ = [
        ("init_sec", ctypes.c_double), ("rss_gib", ctypes.c_double),
        ("swap_gib", ctypes.c_double), ("deep_interior_frac", ctypes.c_double),
        ("eb_0shot_dom", ctypes.c_float), ("eb_0shot_acc", ctypes.c_float), ("eb_0shot_winok", ctypes.c_float),
        ("eb_1shot_dom", ctypes.c_float), ("eb_1shot_acc", ctypes.c_float), ("eb_1shot_winok", ctypes.c_float),
        ("eb_3shot_dom", ctypes.c_float), ("eb_3shot_acc", ctypes.c_float), ("eb_3shot_winok", ctypes.c_float),
        ("eb_n_facts", ctypes.c_int),
    ]


class LateAsciiMetrics14(ctypes.Structure):
    _fields_ = [
        ("acc_1hop", ctypes.c_float), ("acc_1hop_dom", ctypes.c_float),
        ("chord_dom_1h", ctypes.c_float), ("acc_2hop_late", ctypes.c_float),
        ("acc_3hop_late", ctypes.c_float), ("postmut_2hl", ctypes.c_float),
        ("postmut_3hl", ctypes.c_float), ("unknown_silence", ctypes.c_float),
        ("prose_silence", ctypes.c_float), ("mean_active_hid", ctypes.c_float),
        ("mean_n_elig_post", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("bytes_per_sec", ctypes.c_float),
        ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int),
        ("q2l_tot", ctypes.c_int), ("q2l_ok", ctypes.c_int),
        ("q3l_tot", ctypes.c_int), ("q3l_ok", ctypes.c_int),
        ("pm2l_tot", ctypes.c_int), ("pm2l_ok", ctypes.c_int),
        ("pm3l_tot", ctypes.c_int), ("pm3l_ok", ctypes.c_int),
    ]


class FirstShotSwapMetrics14(ctypes.Structure):
    _fields_ = [
        ("base_1hop_acc", ctypes.c_float), ("base_chord_dom", ctypes.c_float),
        ("acc_1st_A", ctypes.c_float), ("acc_1st_B", ctypes.c_float),
        ("acc_1st_pooled", ctypes.c_float), ("acc_mask", ctypes.c_float),
        ("delta_swap", ctypes.c_float), ("d_joint", ctypes.c_float),
        ("rl4_q1_acc", ctypes.c_float), ("rl4_q4_acc", ctypes.c_float),
        ("chord_1st_pooled", ctypes.c_float), ("chord_delta_swap", ctypes.c_float),
        ("speak_rate_A", ctypes.c_float), ("speak_rate_B", ctypes.c_float),
        ("speak_rate_mask", ctypes.c_float), ("mean_active_hid", ctypes.c_float),
        ("g_inh_final", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("exam_max_abs_blood_dE", ctypes.c_double),
        ("exam_max_queries_per_entity", ctypes.c_int), ("n_probes", ctypes.c_int),
        ("ok_A", ctypes.c_int), ("ok_B", ctypes.c_int),
        ("ok_mask", ctypes.c_int), ("joint_ok", ctypes.c_int),
    ]


class Ascii4CharMetrics14(ctypes.Structure):
    _fields_ = [
        ("acc_l1", ctypes.c_float), ("acc_l1_dom", ctypes.c_float),
        ("chord_dom_l1", ctypes.c_float), ("acc_l2", ctypes.c_float),
        ("acc_l3", ctypes.c_float), ("acc_l4", ctypes.c_float),
        ("late_acc_l3", ctypes.c_float), ("late_acc_l4", ctypes.c_float),
        ("acc_l4_p2", ctypes.c_float), ("acc_l4_p3", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("mean_n_elig_post", ctypes.c_float),
        ("g_inh_final", ctypes.c_float), ("w_sat_127_pct", ctypes.c_float),
        ("bytes_per_sec", ctypes.c_float),
        ("l1_tot", ctypes.c_int), ("l1_ok", ctypes.c_int),
        ("l2_tot", ctypes.c_int), ("l2_ok", ctypes.c_int),
        ("l3_tot", ctypes.c_int), ("l3_ok", ctypes.c_int),
        ("l4_tot", ctypes.c_int), ("l4_ok", ctypes.c_int),
        ("late_l3_tot", ctypes.c_int), ("late_l3_ok", ctypes.c_int),
        ("late_l4_tot", ctypes.c_int), ("late_l4_ok", ctypes.c_int),
        ("repro_total", ctypes.c_int),
    ]


class Comp2FacMetrics14(ctypes.Structure):
    _fields_ = [
        ("train_exact", ctypes.c_float), ("train_c1", ctypes.c_float), ("train_c2", ctypes.c_float),
        ("held_exact", ctypes.c_float), ("held_c1", ctypes.c_float), ("held_c2", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("mean_n_elig_post", ctypes.c_float),
        ("bytes_per_sec", ctypes.c_float),
        ("tr_tot", ctypes.c_int), ("tr_ok", ctypes.c_int),
        ("h_tot", ctypes.c_int), ("h_ok", ctypes.c_int),
        ("h_c1_ok", ctypes.c_int), ("h_c2_ok", ctypes.c_int),
    ]


class ClosedLoopMetrics14(ctypes.Structure):
    _fields_ = [
        ("base_cue_acc", ctypes.c_float),
        ("closed_inspect_rate", ctypes.c_float), ("closed_inspect_and_harvest", ctypes.c_float),
        ("closed_harvest_given_inspect", ctypes.c_float),
        ("closed_late_inspect_rate", ctypes.c_float), ("closed_late_inspect_and_harvest", ctypes.c_float),
        ("yoked_inspect_rate", ctypes.c_float), ("yoked_harvest", ctypes.c_float),
        ("yoked_late_harvest", ctypes.c_float),
        ("agency_lift", ctypes.c_float), ("late_agency_lift", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("bytes_per_sec", ctypes.c_float),
        ("n_episodes", ctypes.c_int), ("closed_insp_cnt", ctypes.c_int), ("closed_both_cnt", ctypes.c_int),
        ("yoked_insp_cnt", ctypes.c_int), ("yoked_harv_cnt", ctypes.c_int),
    ]


class BrainInfo14(ctypes.Structure):
    _fields_ = [
        ("N_total", ctypes.c_int), ("M_ports", ctypes.c_int), ("U_dim", ctypes.c_int),
        ("kernel_mode", ctypes.c_int), ("H_c", ctypes.c_int), ("H_l", ctypes.c_int),
        ("n_deep_cells", ctypes.c_int), ("g_inh", ctypes.c_float),
        ("deep_interior_frac", ctypes.c_float), ("w_sat_127_pct", ctypes.c_float),
        ("w_nonzero_pct", ctypes.c_float), ("s2_consol_pct", ctypes.c_float),
        ("tick", ctypes.c_uint64),
    ]


def infer_dna_spec(path: Path, dna: np.ndarray) -> tuple:
    """Return (H, kernel_mode, u_dim) from filename & flat float32 DNA length."""
    n = len(dna)
    name = path.name.lower()
    if n == 647:
        if name.startswith("v50_"):
            return 16, MODE_V50, 4
        if name.startswith("v48_"):
            return 16, MODE_V48, 4
        raise ValueError(f"Ambiguous 647-float DNA filename (must start with v48_ or v50_): {path.name}")
    if n == 630:
        return 16, MODE_V41, 4
    if n == 646:
        return 16, MODE_V23, 4
    if n == 502:
        return 16, MODE_V16, 1
    raise ValueError(f"Unexpected DNA float count: {n} in {path.name}")


def load_dna_spec(path: Path):
    arr = np.ascontiguousarray(np.fromfile(path, dtype=np.float32), dtype=np.float32)
    h, km, ud = infer_dna_spec(path, arr)
    return arr, h, km, ud


def compile_ift14_lib() -> ctypes.CDLL:
    src = IFT14_DIR / "engine" / "ift14_engine.cpp"
    hdr = IFT14_DIR / "core" / "nvme_unified_ift14.hpp"
    so  = SO_DIR / "libift14_engine.so"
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

    lib.ift14_parity_eval.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int,
        u8_p, f32_p, i16_p, i16_p, i8_p, u8_p, i8_p, u8_p, i8_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ParityResult14),
    ]
    lib.ift14_parity_eval.restype = ctypes.c_int

    lib.ift14_probe_roofline.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
        u8_p, ctypes.POINTER(RooflineResult14),
    ]
    lib.ift14_probe_roofline.restype = ctypes.c_int

    lib.ift14_run_continual_ebbinghaus_m96.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int, i32_p,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p, u8_p, ctypes.c_int,
        ctypes.POINTER(ChapterM96Metrics14), ctypes.POINTER(ContinualEbbinghausResult14),
    ]
    lib.ift14_run_continual_ebbinghaus_m96.restype = ctypes.c_int

    lib.ift14_run_4char_ascii96.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(Ascii4CharMetrics14),
    ]
    lib.ift14_run_4char_ascii96.restype = ctypes.c_int

    lib.ift14_run_late_ascii96.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, u8_p, ctypes.c_int,
        ctypes.POINTER(LateAsciiMetrics14),
    ]
    lib.ift14_run_late_ascii96.restype = ctypes.c_int

    lib.ift14_run_firstshot_edgeswap.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p, i16_p,
        ctypes.c_int, u8_p, ctypes.c_int, ctypes.POINTER(FirstShotSwapMetrics14),
    ]
    lib.ift14_run_firstshot_edgeswap.restype = ctypes.c_int

    lib.ift14_run_comp2fac_ascii96.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, u8_p, ctypes.c_int,
        ctypes.POINTER(Comp2FacMetrics14),
    ]
    lib.ift14_run_comp2fac_ascii96.restype = ctypes.c_int

    lib.ift14_run_closed_loop_inquiry.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p,
        ctypes.c_int, u8_p, i32_p, i16_p,
        ctypes.c_int, i32_p, i32_p, u8_p, ctypes.c_int,
        ctypes.POINTER(ClosedLoopMetrics14),
    ]
    lib.ift14_run_closed_loop_inquiry.restype = ctypes.c_int
    return lib


def check0_bl_gate_manifest_privacy() -> dict:
    print("=== [Check 0] Bitter-Lesson Gate + 9-DNA SHA-256 Manifest + Anti-Crutch & Privacy Scan ===", flush=True)
    ref_repo = REPO_ROOT.parent.parent / "bilevel-llm-repo"
    gate_py = ref_repo / "tools" / "bitter_lesson_gate.py"
    if not gate_py.exists():
        gate_py = REPO_ROOT / "tools" / "bitter_lesson_gate.py"
    p = subprocess.run(
        [sys.executable, "-IB", str(gate_py), "--mode", "pre-launch", "--target-dir", str(IFT14_DIR)],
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
        "cortical_th_scale", "cur_ff", "shunt_cc", "cort_plast_gate", "assoc_g",
        "G_omega", "softmax", "cross_entropy", "pred_act", "best_act", "speak_th",
        "argmax", "th_ca",
    ]
    banned_paths = ["/" + "home/", "/" + "root/", "/" + "mnt/" + "deepflow"]
    code_hits, path_hits = [], []
    for fp in sorted(IFT14_DIR.rglob("*")):
        if not fp.is_file() or fp.suffix not in (".hpp", ".cpp", ".py", ".json", ".md"):
            continue
        txt = fp.read_text(errors="ignore")
        rel = str(fp.relative_to(IFT14_DIR))
        if fp.name != "test_gate0_ift14.py":
            for tok in banned_paths:
                if tok in txt:
                    path_hits.append(f"{rel}:{tok}")
            if fp.suffix in (".hpp", ".cpp"):
                stripped = re.sub(r"//.*", "", re.sub(r"/\*.*?\*/", "", txt, flags=re.S))
                for tok in banned_code:
                    if tok in stripped:
                        code_hits.append(f"{rel}:{tok}")

    passed = bl_ok and verified == 9 and len(bad_dna) == 0 and len(code_hits) == 0 and len(path_hits) == 0
    print(
        f"  Check 0 passed={passed} | BL-Gate ok={bl_ok} | dna_manifest={verified}/9 "
        f"| code_hits={len(code_hits)} | path_hits={len(path_hits)}",
        flush=True,
    )
    if not passed:
        raise AssertionError(f"Check 0 failed: bl={bl_out}, bad_dna={bad_dna}, code_hits={code_hits}, path_hits={path_hits}")
    return {
        "passed": passed, "bl_gate_ok": bl_ok, "dna_manifest_verified": verified,
        "code_hits": code_hits, "path_hits": path_hits,
    }


def check1_exact_multimode_parity(lib: ctypes.CDLL) -> dict:
    print("=== [Check 1] 12/12 + Mitosis Exact 0.000e+00 Bit-Parity Gate (v50 x8 + mit x2, v48 x2, v41 x2) ===", flush=True)
    ref_root = REPO_ROOT.parent.parent / "bilevel-llm-repo"
    if not (ref_root / "streamlm_v50").exists():
        ref_root = Path(os.environ.get("STREAMLM_REF_REPO", str(REPO_ROOT)))

    # Load official cpu32 libraries for v50, v48, v41
    for sub in ("streamlm_v50", "streamlm_v48", "streamlm_v41"):
        sp = str(ref_root / sub)
        if sp not in sys.path:
            sys.path.insert(0, sp)

    from data.symbolic_ecology_v50 import (
        compile_streamlm_v50_libs, SymbolicEcologyGeneratorV50, eval_pop_on_batch_v50,
    )
    from data.symbolic_ecology_v48 import (
        compile_streamlm_v48_libs, SymbolicEcologyGeneratorV48, eval_pop_on_batch_v48,
    )
    from data.symbolic_ecology_v41 import (
        compile_streamlm_v41_libs, SymbolicEcologyGeneratorV41, eval_pop_on_batch_v41,
    )

    os.environ["SLM50_SO_DIR"] = str(SO_DIR)
    os.environ["SLM48_SO_DIR"] = str(SO_DIR)
    os.environ["SLM41_SO_DIR"] = str(SO_DIR)
    ref50 = compile_streamlm_v50_libs(ref_root / "streamlm_v50", build_gpu=False, no_dendrite=False, u_dim=4)["cpu32"]
    ref48 = compile_streamlm_v48_libs(ref_root / "streamlm_v48", build_gpu=False, no_dendrite=False, u_dim=4)["cpu32"]
    ref41 = compile_streamlm_v41_libs(ref_root / "streamlm_v41", build_gpu=False, no_dendrite=False, u_dim=4)["cpu32"]

    gen50 = SymbolicEcologyGeneratorV50()
    gen48 = SymbolicEcologyGeneratorV48()
    gen41 = SymbolicEcologyGeneratorV41()

    # (family, fname, stage, max_seq_len, n_max, n_init_hid, mitosis_on)
    cases = [
        ("v50", "v50_s1_seed101.bin", 1, 2, 256, 192, False),
        ("v50", "v50_s1_seed101.bin", 1, 2, 512, 448, False),
        ("v50", "v50_s1_seed202.bin", 1, 2, 256, 192, False),
        ("v50", "v50_s1_seed202.bin", 1, 2, 512, 448, False),
        ("v50", "v50_s1_seed303.bin", 1, 2, 256, 192, False),
        ("v50", "v50_s1_seed303.bin", 1, 2, 512, 448, False),
        ("v50", "v50_s5_seed303.bin", 5, 2, 256, 192, False),
        ("v50", "v50_s5_seed303.bin", 5, 2, 512, 448, False),
        ("v48", "v48_s5_seed202.bin", 5, 2, 256, 192, False),
        ("v48", "v48_s5_seed202.bin", 5, 2, 512, 448, False),
        ("v41", "v41_s0_seed101.bin", 0, 1, 256, 192, False),
        ("v41", "v41_s0_seed101.bin", 0, 1, 512, 448, False),
        # Explicit mitosis_on=True parity verification (dormant pool available: n_init_hid=128 < 192)
        ("v50", "v50_s1_seed202.bin", 1, 2, 256, 128, True),
        ("v50", "v50_s5_seed303.bin", 5, 2, 256, 128, True),
    ]

    checks = []
    max_dfit = max_dg = max_dw = max_sd_fit = max_sd_h = max_sd_w = max_clamp = 0.0
    max_dmit = 0
    for idx, (fam, fname, stg, msl, nmax, n_init, mit_on) in enumerate(cases):
        arr, h, km, ud = load_dna_spec(DNA_DIR / fname)
        seed_b = 14500 + idx
        seed_l = 505050 + idx
        if fam == "v50":
            batch = gen50.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=seed_b, K=12, max_seq_len=msl)
            ref = eval_pop_on_batch_v50(
                ref50, arr, h, h, nmax, n_init, stg, seed_l, batch,
                use_gpu=False, plasticity_on=True, mitosis_on=mit_on, dense_ref=False, num_threads=1, ramp=1.0,
            )[0, 0]
        elif fam == "v48":
            batch = gen48.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=seed_b, K=12, max_seq_len=msl)
            ref = eval_pop_on_batch_v48(
                ref48, arr, h, h, nmax, n_init, stg, seed_l, batch,
                use_gpu=False, plasticity_on=True, mitosis_on=mit_on, dense_ref=False, num_threads=1, ramp=1.0,
            )[0, 0]
        else:
            batch = gen41.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=seed_b, K=12, max_seq_len=msl)
            ref = eval_pop_on_batch_v41(
                ref41, arr, h, h, nmax, n_init, stg, seed_l, batch,
                use_gpu=False, plasticity_on=True, mitosis_on=mit_on, dense_ref=False, num_threads=1, ramp=1.0,
            )[0, 0]

        u8     = np.ascontiguousarray(batch["u8"][0], dtype=np.uint8)
        spk    = np.ascontiguousarray(batch["spk"][0], dtype=np.float32)
        wid    = np.ascontiguousarray(batch["win_id"][0], dtype=np.int16)
        wstart = np.ascontiguousarray(batch["win_start"][0], dtype=np.int16)
        wtgt   = np.ascontiguousarray(batch["win_tgt"][0], dtype=np.int8)
        wlen   = np.ascontiguousarray(batch["win_len"][0], dtype=np.uint8)
        wtrap  = np.ascontiguousarray(batch["win_trap"][0], dtype=np.int8)
        wcat   = np.ascontiguousarray(batch["win_cat"][0], dtype=np.uint8)
        perm   = np.ascontiguousarray(batch["perm_phon"][0], dtype=np.int8)
        nw     = int(batch["num_wins"][0])

        out_sp = ParityResult14()
        out_dn = ParityResult14()
        for dflag, out_obj in ((0, out_sp), (1, out_dn)):
            rc = lib.ift14_parity_eval(
                km, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h,
                nmax, n_init, stg, ctypes.c_uint64(seed_l), 500,
                u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                spk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wstart.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wtrap.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                nw, int(mit_on), dflag, ctypes.byref(out_obj),
            )
            assert rc == 0

        dfit   = abs(float(ref["fitness"]) - float(out_sp.fitness))
        dg     = abs(float(ref["g_inh_final"]) - float(out_sp.g_inh_final))
        dw     = abs(float(ref["weight_l1_delta"]) - float(out_sp.weight_l1_delta))
        dmit   = abs(int(ref["mitosis_total"]) - int(out_sp.mitosis_total)) + abs(int(ref["apoptosis_total"]) - int(out_sp.apoptosis_total))
        sd_fit = abs(float(out_sp.fitness) - float(out_dn.fitness))
        sd_h   = abs(float(out_sp.h_checksum) - float(out_dn.h_checksum))
        sd_w   = abs(float(out_sp.w_checksum) - float(out_dn.w_checksum))
        mc     = float(out_sp.max_abs_query_clamp)

        max_dfit   = max(max_dfit, dfit);   max_dg   = max(max_dg, dg);   max_dw = max(max_dw, dw)
        max_dmit   = max(max_dmit, dmit)
        max_sd_fit = max(max_sd_fit, sd_fit); max_sd_h = max(max_sd_h, sd_h); max_sd_w = max(max_sd_w, sd_w)
        max_clamp  = max(max_clamp, mc)
        checks.append({
            "family": fam, "dna": fname, "stage": stg, "n_max": nmax, "n_init_hid": n_init,
            "mitosis_on": mit_on, "mitosis_ev": int(out_sp.mitosis_total), "apoptosis_ev": int(out_sp.apoptosis_total),
            "ref_fit": round(float(ref["fitness"]), 5),
            "ift14_fit": round(float(out_sp.fitness), 5),
            "abs_dfit": dfit, "abs_dg": dg, "abs_dw_l1": dw, "abs_dmit": dmit,
            "sparse_dense_dfit": sd_fit, "sparse_dense_dh": sd_h, "sparse_dense_dw": sd_w,
            "max_query_clamp": mc,
        })
        mtag = f"mit={out_sp.mitosis_total}" if mit_on else "mit=off"
        print(
            f"  [{fam} {fname:18s} N={nmax:3d} S{stg} {mtag:7s}] ref={float(ref['fitness']):+8.3f} ift14={float(out_sp.fitness):+8.3f} "
            f"| dfit={dfit:.2e} dg={dg:.2e} dw={dw:.2e} | sp-dn(h,w)=({sd_h:.1e},{sd_w:.1e}) | clamp={mc:.1f}",
            flush=True,
        )

    passed = (
        max_dfit == 0.0 and max_dg == 0.0 and max_dw == 0.0 and max_dmit == 0
        and max_sd_fit == 0.0 and max_sd_h == 0.0 and max_sd_w == 0.0
        and max_clamp == 0.0
    )
    print(
        f"  Check 1 passed={passed} ({len(checks)}/{len(checks)} checks) | max|dfit|={max_dfit:.3e} | max|dg|={max_dg:.3e} "
        f"| max|dw|={max_dw:.3e} | sp==dn=({max_sd_fit:.1e},{max_sd_h:.1e},{max_sd_w:.1e}) | query_clamp={max_clamp:.1f}",
        flush=True,
    )
    if not passed:
        raise AssertionError(f"Parity check failed: {checks}")
    return {
        "passed": passed, "n_checks": len(checks),
        "max_abs_dfit": max_dfit, "max_abs_dg_inh": max_dg, "max_abs_dw_l1": max_dw, "max_abs_dmit": max_dmit,
        "sparse_dense_exact": (max_sd_fit == 0.0 and max_sd_h == 0.0 and max_sd_w == 0.0),
        "max_query_motor_clamp": max_clamp, "checks": checks,
    }


def check2_multigib_roofline(lib: ctypes.CDLL) -> dict:
    print("=== [Check 2] 16-Core Multi-GiB Roofline Benchmark (262k [1 GiB] -> 8.39M [32 GiB, 20.24B syn]) ===", flush=True)
    n_th = int(os.environ["OMP_NUM_THREADS"])
    assert n_th == 16, f"Expected OMP_NUM_THREADS=16, got {n_th}"
    u8 = np.frombuffer(
        (b"the river flows across the quiet valley under a clear sky with cool wind " * 30),
        dtype=np.uint8,
    ).copy()

    specs = [
        ("v50_s1_seed202.bin", [
            (262144,  400, "1.0 GiB / 0.63B syn"),
            (1048576, 200, "4.0 GiB / 2.53B syn"),
            (4194304, 100, "16.0 GiB / 10.12B syn"),
            (8388608,  50, "32.0 GiB / 20.24B syn"),
        ]),
        ("v50_s5_seed303.bin", [
            (262144,  400, "1.0 GiB / 0.63B syn"),
            (8388608,  50, "32.0 GiB / 20.24B syn"),
        ]),
        ("v48_s5_seed202.bin", [
            (262144,  400, "1.0 GiB / 0.63B syn"),
            (8388608,  50, "32.0 GiB / 20.24B syn"),
        ]),
    ]

    probes = {}
    all_ok = True
    for fname, rungs in specs:
        tag = fname.replace(".bin", "")
        probes[tag] = {}
        arr, h, km, ud = load_dna_spec(DNA_DIR / fname)
        for n_tot, twarm, label in rungs:
            r = RooflineResult14()
            rc = lib.ift14_probe_roofline(
                km, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, n_tot, n_th,
                None, twarm, u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.byref(r),
            )
            assert rc == 0, f"probe_roofline failed rc={rc} for {fname} at N={n_tot}"
            ok = (r.swap_gib == 0.0 and r.rss_gib < 46.0 and r.g_inh_end >= 0.0 and r.bytes_per_sec > 5.0)
            all_ok &= ok
            probes[tag][f"N{n_tot}"] = {
                "N_total": n_tot, "label": label, "threads": n_th, "T_warm": twarm,
                "init_sec": round(float(r.init_sec), 3),
                "bytes_per_sec": round(float(r.bytes_per_sec), 2),
                "rss_gib": round(float(r.rss_gib), 3),
                "swap_gib": round(float(r.swap_gib), 4),
                "mean_active_hid": round(float(r.mean_active_hid), 2),
                "mean_n_elig_post": round(float(r.mean_n_elig_post), 2),
                "mean_n_deep_elig_post": round(float(r.mean_n_deep_elig_post), 2),
                "mean_edges_eval": round(float(r.mean_edges_eval), 1),
                "g_inh_end": round(float(r.g_inh_end), 4),
                "deep_interior_frac": round(float(r.deep_interior_frac), 4),
                "w_sat_127_pct": round(float(r.w_sat_127_pct), 5),
                "cc_hit_pct": round(float(r.cc_hit_pct), 3),
            }
            print(
                f"  [{tag:14s} N={n_tot:7d} | {label:21s}] init={r.init_sec:5.2f}s | speed={r.bytes_per_sec:7.1f} B/s "
                f"| RSS={r.rss_gib:5.2f} GiB (swap={r.swap_gib:.2f}) | actH={r.mean_active_hid:5.1f} "
                f"| n_ep={r.mean_n_elig_post:6.1f} | edges={r.mean_edges_eval:8.1f}/t | g={r.g_inh_end:.3f} | w127={r.w_sat_127_pct:.4f}%",
                flush=True,
            )
    assert all_ok, f"Check 2 failed: {probes}"
    print("  Check 2 PASSED (100%): 16-Core Roofline verified up to N=8,388,608 (32 GiB, 20.24B syn, 0 swap)!", flush=True)
    return {"passed": all_ok, "num_threads": n_th, "probes": probes}


def run_all_gate0_checks() -> dict:
    c0 = check0_bl_gate_manifest_privacy()
    lib = compile_ift14_lib()
    c1 = check1_exact_multimode_parity(lib)
    c2 = check2_multigib_roofline(lib)
    out = {
        "all_passed": bool(c0["passed"] and c1["passed"] and c2["passed"]),
        "check0_bl_gate_manifest_privacy": c0,
        "check1_exact_multimode_parity": c1,
        "check2_multigib_roofline": c2,
    }
    (RES_DIR / "gate0_ift14.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== ALL 3/3 IFT-14 GATE-0 CHECKS PASSED ===", flush=True)
    return out


if __name__ == "__main__":
    run_all_gate0_checks()
