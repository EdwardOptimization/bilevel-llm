#!/usr/bin/env python3
"""
Starship IFT-15 Permanent Gate-0 Suite (3/3 PASS mandatory before Stage flights):
  - Check 0: Bitter-Lesson Gate (`tools/bitter_lesson_gate.py --mode pre-launch`),
             10-DNA SHA-256 manifest verification, 0 banned crutches, 0 personal path leaks.
  - Check 1: 18/18 Exact 0.000e+00 Bit-Parity at M=8, T=500, N=256 & 512 against official cpu32:
             * streamlm_v53: v53_s1_seed101/202/303 & v53_s5_seed101 (8 checks) + v53_s1_seed101 mitosis (1)
             * streamlm_v52: v52_s1_seed101 (2 checks)
             * streamlm_v61: v61_s1_seed202 & v61_s1l1_seed202 (4 checks) + v61_s1_seed202 mitosis (1)
             * streamlm_v50: v50_s1_seed202 (2 checks)
             PLUS sparse==dense (0.000e+00) & query_motor_clamp==0.0!
  - Check 2: 16-Core Multi-GiB Roofline Benchmark across
             262k (1 GiB) -> 1.05M (4 GiB) -> 4.19M (16 GiB) -> 8.39M (32 GiB, 20.24B syn)
             -> 16.78M (64 GiB PCIe 5.0 NVMe, 40.48 Billion syn, 0.00 GiB swap!)
             on v53_s1_seed101, v61_s1_seed202 (lazy_soma=False vs lazy_soma=True), and v50_s1_seed202 (<=8.39M).
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = os.environ.get("IFT15_THREADS", "16")

import ctypes
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
import numpy as np

IFT15_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = IFT15_DIR.parent
DNA_DIR   = IFT15_DIR / "frozen_dna"
RES_DIR   = IFT15_DIR / "results"
BRAIN_DIR = Path(os.environ.get("IFT15_BRAIN_DIR", str(REPO_ROOT.parent / "persistent_brains")))
SO_DIR    = Path("/tmp/ift15_so")
RES_DIR.mkdir(parents=True, exist_ok=True)
BRAIN_DIR.mkdir(parents=True, exist_ok=True)
SO_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODE_V16 = 0
MODE_V50 = 1
MODE_V52 = 2
MODE_V53 = 3
MODE_V61 = 4


class ParityResult15(ctypes.Structure):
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


class RooflineResult15(ctypes.Structure):
    _fields_ = [
        ("init_sec", ctypes.c_double), ("wall_sec", ctypes.c_double),
        ("bytes_per_sec", ctypes.c_double), ("rss_gib", ctypes.c_double),
        ("swap_gib", ctypes.c_double), ("mean_active_hid", ctypes.c_double),
        ("mean_n_elig_post", ctypes.c_double), ("mean_n_deep_elig_post", ctypes.c_double),
        ("mean_edges_eval", ctypes.c_double),
        ("mean_soma_evals", ctypes.c_double), ("soma_skip_pct", ctypes.c_double),
        ("case_a_frac", ctypes.c_double), ("case_a_soma_skip_pct", ctypes.c_double),
        ("g_inh_end", ctypes.c_double), ("deep_interior_frac", ctypes.c_double),
        ("w_sat_127_pct", ctypes.c_double), ("cc_hit_pct", ctypes.c_double),
    ]


class ChapterM96Metrics15(ctypes.Structure):
    _fields_ = [
        ("ch", ctypes.c_int), ("q1_tot", ctypes.c_int), ("q1_winok", ctypes.c_int),
        ("q1_dom_ok", ctypes.c_int), ("repro_ch", ctypes.c_int), ("resusc_ch", ctypes.c_int),
        ("chord_dom", ctypes.c_float), ("acc_1hop_winok", ctypes.c_float),
        ("acc_1hop_dom", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("mean_n_elig_post", ctypes.c_float),
        ("mean_edges_eval", ctypes.c_float),
        ("mean_soma_evals", ctypes.c_float), ("soma_skip_pct", ctypes.c_float),
        ("g_inh_end", ctypes.c_float), ("w_sat_127_pct", ctypes.c_float),
        ("cc_hit_pct", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
    ]


class ContinualEbbinghausResult15(ctypes.Structure):
    _fields_ = [
        ("init_sec", ctypes.c_double), ("rss_gib", ctypes.c_double),
        ("swap_gib", ctypes.c_double), ("deep_interior_frac", ctypes.c_double),
        ("eb_0shot_dom", ctypes.c_float), ("eb_0shot_acc", ctypes.c_float), ("eb_0shot_winok", ctypes.c_float),
        ("eb_1shot_dom", ctypes.c_float), ("eb_1shot_acc", ctypes.c_float), ("eb_1shot_winok", ctypes.c_float),
        ("eb_3shot_dom", ctypes.c_float), ("eb_3shot_acc", ctypes.c_float), ("eb_3shot_winok", ctypes.c_float),
        ("eb_n_facts", ctypes.c_int),
    ]


class LateAsciiMetrics15(ctypes.Structure):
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


class FirstShotSwapMetrics15(ctypes.Structure):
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


class Ascii4CharMetrics15(ctypes.Structure):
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


class Comp2FacMetrics15(ctypes.Structure):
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


class ClosedLoopMetrics15(ctypes.Structure):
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


class LazyDeepSensCheck15(ctypes.Structure):
    _fields_ = [
        ("awake_cur_dense", ctypes.c_float), ("awake_cur_lazy", ctypes.c_float),
        ("awake_h_dense", ctypes.c_float), ("awake_h_lazy", ctypes.c_float),
        ("sleep_cur_dense", ctypes.c_float), ("sleep_cur_lazy", ctypes.c_float),
        ("sleep_h_dense", ctypes.c_float), ("sleep_h_lazy", ctypes.c_float),
        ("organic_max_w_q", ctypes.c_float), ("organic_cur_lazy", ctypes.c_float),
        ("organic_cur_dense", ctypes.c_float), ("organic_sens_cur_only", ctypes.c_float),
        ("organic_flag_set", ctypes.c_int), ("passed", ctypes.c_int),
    ]


class FrozenEbbinghausResult15(ctypes.Structure):
    _fields_ = [
        ("init_sec", ctypes.c_double), ("wall_sec", ctypes.c_double),
        ("rss_gib", ctypes.c_double), ("swap_gib", ctypes.c_double),
        ("ch_mean_dom_acc", ctypes.c_float), ("ch_mean_winok", ctypes.c_float),
        ("ch_mean_chord_dom", ctypes.c_float),
        ("f0_dom", ctypes.c_float), ("f0_acc", ctypes.c_float), ("f0_winok", ctypes.c_float),
        ("f1_dom", ctypes.c_float), ("f1_acc", ctypes.c_float), ("f1_winok", ctypes.c_float),
        ("f3_dom", ctypes.c_float), ("f3_acc", ctypes.c_float), ("f3_winok", ctypes.c_float),
        ("eb_n_facts", ctypes.c_int), ("frozen_weight_edits", ctypes.c_int),
    ]


class BrainInfo15(ctypes.Structure):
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
    if n == 615:
        if name.startswith("v52_"):
            return 16, MODE_V52, 4
        if name.startswith("v53_"):
            return 16, MODE_V53, 4
        raise ValueError(f"Ambiguous 615-float DNA filename (must start with v52_ or v53_): {path.name}")
    if n == 583:
        return 16, MODE_V61, 4
    if n == 647:
        return 16, MODE_V50, 4
    if n == 502:
        return 16, MODE_V16, 1
    raise ValueError(f"Unexpected DNA float count: {n} in {path.name}")


def load_dna_spec(path: Path):
    arr = np.ascontiguousarray(np.fromfile(path, dtype=np.float32), dtype=np.float32)
    h, km, ud = infer_dna_spec(path, arr)
    return arr, h, km, ud


def compile_ift15_lib() -> ctypes.CDLL:
    src = IFT15_DIR / "engine" / "ift15_engine.cpp"
    hdr = IFT15_DIR / "core" / "nvme_unified_ift15.hpp"
    so  = SO_DIR / "libift15_engine.so"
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

    lib.ift15_parity_eval.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int,
        u8_p, f32_p, i16_p, i16_p, i8_p, u8_p, i8_p, u8_p, i8_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ParityResult15),
    ]
    lib.ift15_parity_eval.restype = ctypes.c_int

    lib.ift15_probe_roofline.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        u8_p, ctypes.POINTER(RooflineResult15),
    ]
    lib.ift15_probe_roofline.restype = ctypes.c_int

    lib.ift15_run_continual_ebbinghaus_m96.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int, i32_p,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p, u8_p, ctypes.c_int,
        ctypes.POINTER(ChapterM96Metrics15), ctypes.POINTER(ContinualEbbinghausResult15),
    ]
    lib.ift15_run_continual_ebbinghaus_m96.restype = ctypes.c_int

    lib.ift15_run_4char_ascii96.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(Ascii4CharMetrics15),
    ]
    lib.ift15_run_4char_ascii96.restype = ctypes.c_int

    lib.ift15_run_late_ascii96.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, u8_p, ctypes.c_int,
        ctypes.POINTER(LateAsciiMetrics15),
    ]
    lib.ift15_run_late_ascii96.restype = ctypes.c_int

    lib.ift15_run_firstshot_edgeswap.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p, i16_p,
        ctypes.c_int, u8_p, ctypes.c_int, ctypes.POINTER(FirstShotSwapMetrics15),
    ]
    lib.ift15_run_firstshot_edgeswap.restype = ctypes.c_int

    lib.ift15_run_comp2fac_ascii96.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, u8_p, ctypes.c_int,
        ctypes.POINTER(Comp2FacMetrics15),
    ]
    lib.ift15_run_comp2fac_ascii96.restype = ctypes.c_int

    lib.ift15_run_closed_loop_inquiry.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p,
        ctypes.c_int, u8_p, i32_p, i16_p,
        ctypes.c_int, i32_p, i32_p, u8_p, ctypes.c_int,
        ctypes.POINTER(ClosedLoopMetrics15),
    ]
    lib.ift15_run_closed_loop_inquiry.restype = ctypes.c_int

    lib.ift15_test_lazy_deep_sens_boundary.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(LazyDeepSensCheck15),
    ]
    lib.ift15_test_lazy_deep_sens_boundary.restype = ctypes.c_int

    lib.ift15_run_ebbinghaus_frozen_m96.argtypes = [
        ctypes.c_int, f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int, i32_p,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p, u8_p, ctypes.c_int,
        ctypes.POINTER(FrozenEbbinghausResult15),
    ]
    lib.ift15_run_ebbinghaus_frozen_m96.restype = ctypes.c_int
    return lib


def check0_bl_gate_manifest_privacy() -> dict:
    print("=== [Check 0] Bitter-Lesson Gate + 10-DNA SHA-256 Manifest + Anti-Crutch & Privacy Scan ===", flush=True)
    gate_py = REPO_ROOT / "tools" / "bitter_lesson_gate.py"
    if not gate_py.exists():
        gate_py = REPO_ROOT.parent.parent / "bilevel-llm-repo" / "tools" / "bitter_lesson_gate.py"
    p = subprocess.run(
        [sys.executable, "-IB", str(gate_py), "--mode", "pre-launch", "--target-dir", str(IFT15_DIR)],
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
    for fp in sorted(IFT15_DIR.rglob("*")):
        if not fp.is_file() or fp.suffix not in (".hpp", ".cpp", ".py", ".json", ".md"):
            continue
        txt = fp.read_text(errors="ignore")
        rel = str(fp.relative_to(IFT15_DIR))
        if fp.name != "test_gate0_ift15.py":
            for tok in banned_paths:
                if tok in txt:
                    path_hits.append(f"{rel}:{tok}")
            if fp.suffix in (".hpp", ".cpp"):
                stripped = re.sub(r"//.*", "", re.sub(r"/\*.*?\*/", "", txt, flags=re.S))
                for tok in banned_code:
                    if tok in stripped:
                        code_hits.append(f"{rel}:{tok}")

    passed = bl_ok and verified == 10 and len(bad_dna) == 0 and len(code_hits) == 0 and len(path_hits) == 0
    print(
        f"  Check 0 passed={passed} | BL-Gate ok={bl_ok} | dna_manifest={verified}/10 "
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
    print("=== [Check 1] 18/18 Exact 0.000e+00 Bit-Parity Gate (v53 x9, v52 x2, v61 x5, v50 x2) ===", flush=True)
    ref_root = REPO_ROOT.parent.parent / "bilevel-llm-repo"
    if not (ref_root / "streamlm_v53").exists():
        ref_root = Path(os.environ.get("STREAMLM_REF_REPO", str(REPO_ROOT)))

    for sub in ("streamlm_v53", "streamlm_v52", "streamlm_v61", "streamlm_v50"):
        sp = str(ref_root / sub)
        if sp not in sys.path:
            sys.path.insert(0, sp)

    from data.symbolic_ecology_v53 import (
        compile_streamlm_v53_libs, SymbolicEcologyGeneratorV53, eval_pop_on_batch_v53,
    )
    from data.symbolic_ecology_v52 import (
        compile_streamlm_v52_libs, SymbolicEcologyGeneratorV52, eval_pop_on_batch_v52,
    )
    from data.symbolic_ecology_v61 import (
        compile_streamlm_v61_libs, SymbolicEcologyGeneratorV61, eval_pop_on_batch_v61,
    )
    from data.symbolic_ecology_v50 import (
        compile_streamlm_v50_libs, SymbolicEcologyGeneratorV50, eval_pop_on_batch_v50,
    )

    os.environ["SLM53_SO_DIR"] = str(SO_DIR)
    os.environ["SLM52_SO_DIR"] = str(SO_DIR)
    os.environ["SLM61_SO_DIR"] = str(SO_DIR)
    os.environ["SLM50_SO_DIR"] = str(SO_DIR)
    ref53 = compile_streamlm_v53_libs(ref_root / "streamlm_v53", build_gpu=False, no_dendrite=False, u_dim=4)["cpu32"]
    ref52 = compile_streamlm_v52_libs(ref_root / "streamlm_v52", build_gpu=False, no_dendrite=False, u_dim=4)["cpu32"]
    ref61 = compile_streamlm_v61_libs(ref_root / "streamlm_v61", build_gpu=False, no_dendrite=False, u_dim=4)["cpu32"]
    ref50 = compile_streamlm_v50_libs(ref_root / "streamlm_v50", build_gpu=False, no_dendrite=False, u_dim=4)["cpu32"]

    gen53 = SymbolicEcologyGeneratorV53()
    gen52 = SymbolicEcologyGeneratorV52()
    gen61 = SymbolicEcologyGeneratorV61()
    gen50 = SymbolicEcologyGeneratorV50()

    # Exact 18 parity cases: (family, fname, stage, max_seq_len, n_max, n_init_hid, mitosis_on)
    cases = [
        ("v53", "v53_s1_seed101.bin",   1, 2, 256, 192, False),
        ("v53", "v53_s1_seed101.bin",   1, 2, 512, 448, False),
        ("v53", "v53_s1_seed202.bin",   1, 2, 256, 192, False),
        ("v53", "v53_s1_seed202.bin",   1, 2, 512, 448, False),
        ("v53", "v53_s1_seed303.bin",   1, 2, 256, 192, False),
        ("v53", "v53_s1_seed303.bin",   1, 2, 512, 448, False),
        ("v53", "v53_s5_seed101.bin",   5, 2, 256, 192, False),
        ("v53", "v53_s5_seed101.bin",   5, 2, 512, 448, False),
        ("v53", "v53_s1_seed101.bin",   1, 2, 256, 128, True),
        ("v52", "v52_s1_seed101.bin",   1, 2, 256, 192, False),
        ("v52", "v52_s1_seed101.bin",   1, 2, 512, 448, False),
        ("v61", "v61_s1_seed202.bin",   1, 2, 256, 192, False),
        ("v61", "v61_s1_seed202.bin",   1, 2, 512, 448, False),
        ("v61", "v61_s1l1_seed202.bin", 1, 1, 256, 192, False),
        ("v61", "v61_s1l1_seed202.bin", 1, 1, 512, 448, False),
        ("v61", "v61_s1_seed202.bin",   1, 2, 256, 128, True),
        ("v50", "v50_s1_seed202.bin",   1, 2, 256, 192, False),
        ("v50", "v50_s1_seed202.bin",   1, 2, 512, 448, False),
    ]
    assert len(cases) == 18

    checks = []
    max_dfit = max_dg = max_dw = max_sd_fit = max_sd_h = max_sd_w = max_clamp = 0.0
    max_dmit = 0
    for idx, (fam, fname, stg, msl, nmax, n_init, mit_on) in enumerate(cases):
        arr, h, km, ud = load_dna_spec(DNA_DIR / fname)
        seed_b = 15500 + idx
        seed_l = 605050 + idx
        if fam == "v53":
            batch = gen53.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=seed_b, K=12, max_seq_len=msl)
            ref = eval_pop_on_batch_v53(
                ref53, arr, h, h, nmax, n_init, stg, seed_l, batch,
                use_gpu=False, plasticity_on=True, mitosis_on=mit_on, dense_ref=False, num_threads=1, ramp=1.0,
            )[0, 0]
        elif fam == "v52":
            batch = gen52.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=seed_b, K=12, max_seq_len=msl)
            ref = eval_pop_on_batch_v52(
                ref52, arr, h, h, nmax, n_init, stg, seed_l, batch,
                use_gpu=False, plasticity_on=True, mitosis_on=mit_on, dense_ref=False, num_threads=1, ramp=1.0,
            )[0, 0]
        elif fam == "v61":
            batch = gen61.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=seed_b, K=12, max_seq_len=msl)
            ref = eval_pop_on_batch_v61(
                ref61, arr, h, h, nmax, n_init, stg, seed_l, batch,
                use_gpu=False, plasticity_on=True, mitosis_on=mit_on, dense_ref=False, num_threads=1, ramp=1.0,
            )[0, 0]
        else:
            batch = gen50.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=seed_b, K=12, max_seq_len=msl)
            ref = eval_pop_on_batch_v50(
                ref50, arr, h, h, nmax, n_init, stg, seed_l, batch,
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

        out_sp = ParityResult15()
        out_dn = ParityResult15()
        for dflag, out_obj in ((0, out_sp), (1, out_dn)):
            rc = lib.ift15_parity_eval(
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
            "ift15_fit": round(float(out_sp.fitness), 5),
            "abs_dfit": dfit, "abs_dg": dg, "abs_dw_l1": dw, "abs_dmit": dmit,
            "sparse_dense_dfit": sd_fit, "sparse_dense_dh": sd_h, "sparse_dense_dw": sd_w,
            "max_query_clamp": mc,
        })
        mtag = f"mit={out_sp.mitosis_total}" if mit_on else "mit=off"
        print(
            f"  [{fam} {fname:20s} N={nmax:3d} S{stg} {mtag:7s}] ref={float(ref['fitness']):+8.3f} ift15={float(out_sp.fitness):+8.3f} "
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


def check1b_lazy_deep_sens_boundary(lib: ctypes.CDLL) -> dict:
    print("=== [Check 1b] Adversarial Lazy Deep-Block Boundary-to-Deep sens_w_q Regression Test ===", flush=True)
    n_th = int(os.environ["OMP_NUM_THREADS"])
    arr, h, km, ud = load_dna_spec(DNA_DIR / "v61_s1_seed202.bin")
    assert km == MODE_V61
    r = LazyDeepSensCheck15()
    rc = lib.ift15_test_lazy_deep_sens_boundary(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, 4096, n_th, ctypes.byref(r),
    )
    assert rc == 0, f"ift15_test_lazy_deep_sens_boundary failed rc={rc}"
    out = {
        "passed": bool(r.passed == 1),
        "awake_cur_dense": round(float(r.awake_cur_dense), 6),
        "awake_cur_lazy": round(float(r.awake_cur_lazy), 6),
        "awake_cur_abs_err": abs(float(r.awake_cur_lazy) - float(r.awake_cur_dense)),
        "awake_h_dense": round(float(r.awake_h_dense), 6),
        "awake_h_lazy": round(float(r.awake_h_lazy), 6),
        "sleep_cur_dense": round(float(r.sleep_cur_dense), 6),
        "sleep_cur_lazy": round(float(r.sleep_cur_lazy), 6),
        "sleep_cur_abs_err": abs(float(r.sleep_cur_lazy) - float(r.sleep_cur_dense)),
        "sleep_h_dense": round(float(r.sleep_h_dense), 6),
        "sleep_h_lazy": round(float(r.sleep_h_lazy), 6),
        "organic_max_w_q": round(float(r.organic_max_w_q), 1),
        "organic_flag_set": int(r.organic_flag_set),
        "organic_sens_cur_only": round(float(r.organic_sens_cur_only), 6),
        "organic_cur_dense": round(float(r.organic_cur_dense), 6),
        "organic_cur_lazy": round(float(r.organic_cur_lazy), 6),
        "organic_cur_abs_err": abs(float(r.organic_cur_lazy) - float(r.organic_cur_dense)),
    }
    print(
        f"  [Check 1b] passed={out['passed']} "
        f"| awake cur(dense={out['awake_cur_dense']:.4f}, lazy={out['awake_cur_lazy']:.4f}, err={out['awake_cur_abs_err']:.2e}) "
        f"h(d={out['awake_h_dense']:.4f}, l={out['awake_h_lazy']:.4f}) "
        f"| sleep cur(dense={out['sleep_cur_dense']:.4f}, lazy={out['sleep_cur_lazy']:.4f}, err={out['sleep_cur_abs_err']:.2e}) "
        f"h(d={out['sleep_h_dense']:.4f}, l={out['sleep_h_lazy']:.4f}) "
        f"| organic(max_wq={out['organic_max_w_q']:.0f}, flag={out['organic_flag_set']}, sens_only={out['organic_sens_cur_only']:+.5f}, "
        f"dense={out['organic_cur_dense']:+.5f}, lazy={out['organic_cur_lazy']:+.5f}, err={out['organic_cur_abs_err']:.2e})",
        flush=True,
    )
    if not out["passed"]:
        raise AssertionError(f"Check 1b failed: {out}")
    return out


def check2_multigib_roofline(lib: ctypes.CDLL) -> dict:
    print("=== [Check 2] 16-Core Multi-GiB Roofline up to N=16,777,216 (64 GiB NVMe, 40.48B syn, 0 swap!) ===", flush=True)
    n_th = int(os.environ["OMP_NUM_THREADS"])
    assert n_th == 16, f"Expected OMP_NUM_THREADS=16, got {n_th}"
    # Mixed prose + silence/query stream (50% prose/query bytes + 50% quiet/response silence ticks)
    unit = b"river valley ?A0" + (b"\x00" * 16) + b"clear wind ?B1  " + (b"\x00" * 16)
    u8 = np.frombuffer(unit * 20, dtype=np.uint8).copy()
    assert len(u8) >= 340

    tmp_nvme = BRAIN_DIR / "ift15_tmp_16m.nvme"
    rungs_16m = [
        (262144,   300, "1.0 GiB / 0.63B syn"),
        (1048576,  300, "4.0 GiB / 2.53B syn"),
        (4194304,  300, "16.0 GiB / 10.12B syn"),
        (8388608,  300, "32.0 GiB / 20.24B syn"),
        (16777216, 300, "64.0 GiB NVMe / 40.48B syn"),
    ]
    rungs_8m = rungs_16m[:-1]

    specs = [
        ("v53_s1_seed101",      "v53_s1_seed101.bin", 0, rungs_16m),
        ("v61_s1_seed202_dense","v61_s1_seed202.bin", 0, rungs_16m),
        ("v61_s1_seed202_lazy", "v61_s1_seed202.bin", 1, rungs_16m),
        ("v50_s1_seed202",      "v50_s1_seed202.bin", 0, rungs_8m),
    ]

    probes = {}
    all_ok = True
    for tag, fname, lazy_flag, rungs in specs:
        probes[tag] = {}
        arr, h, km, ud = load_dna_spec(DNA_DIR / fname)
        for n_tot, twarm, label in rungs:
            nvme_arg = str(tmp_nvme).encode("utf-8") if n_tot >= 16777216 else None
            r = RooflineResult15()
            try:
                rc = lib.ift15_probe_roofline(
                    km, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, n_tot, n_th,
                    nvme_arg, lazy_flag, twarm, u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.byref(r),
                )
            finally:
                if tmp_nvme.exists():
                    tmp_nvme.unlink()
            assert rc == 0, f"probe_roofline failed rc={rc} for {tag} at N={n_tot}"
            rss_lim = 61.0 if n_tot >= 16777216 else 46.0
            ok = (r.swap_gib == 0.0 and r.rss_gib < rss_lim and r.g_inh_end >= 0.0 and r.bytes_per_sec > 2.0)
            all_ok &= ok
            probes[tag][f"N{n_tot}"] = {
                "N_total": n_tot, "label": label, "threads": n_th, "lazy_soma": bool(lazy_flag), "T_warm": twarm,
                "init_sec": round(float(r.init_sec), 3),
                "bytes_per_sec": round(float(r.bytes_per_sec), 2),
                "rss_gib": round(float(r.rss_gib), 3),
                "swap_gib": round(float(r.swap_gib), 4),
                "mean_active_hid": round(float(r.mean_active_hid), 2),
                "mean_n_elig_post": round(float(r.mean_n_elig_post), 2),
                "mean_n_deep_elig_post": round(float(r.mean_n_deep_elig_post), 2),
                "mean_edges_eval": round(float(r.mean_edges_eval), 1),
                "mean_soma_evals": round(float(r.mean_soma_evals), 1),
                "soma_skip_pct": round(float(r.soma_skip_pct), 3),
                "case_a_frac": round(float(r.case_a_frac), 4),
                "case_a_soma_skip_pct": round(float(r.case_a_soma_skip_pct), 4),
                "g_inh_end": round(float(r.g_inh_end), 4),
                "deep_interior_frac": round(float(r.deep_interior_frac), 4),
                "w_sat_127_pct": round(float(r.w_sat_127_pct), 5),
                "cc_hit_pct": round(float(r.cc_hit_pct), 3),
            }
            print(
                f"  [{tag:20s} N={n_tot:8d} | {label:26s}] init={r.init_sec:5.2f}s | speed={r.bytes_per_sec:7.1f} B/s "
                f"| skip={r.soma_skip_pct:5.1f}% (CaseA={r.case_a_soma_skip_pct:6.2f}%) "
                f"| RSS={r.rss_gib:5.2f}G (swp={r.swap_gib:.2f}) | actH={r.mean_active_hid:5.1f} "
                f"| n_ep={r.mean_n_elig_post:5.1f} | edg={r.mean_edges_eval:7.1f}/t",
                flush=True,
            )

    speedups = {}
    for n_tot, _, _ in rungs_16m:
        nk = f"N{n_tot}"
        d_bps = probes["v61_s1_seed202_dense"][nk]["bytes_per_sec"]
        l_bps = probes["v61_s1_seed202_lazy"][nk]["bytes_per_sec"]
        sp = l_bps / max(1e-6, d_bps)
        speedups[nk] = round(sp, 3)
        print(
            f"  [v61 lazy_soma speedup @ N={n_tot:8d}] dense={d_bps:7.1f} B/s -> lazy={l_bps:7.1f} B/s "
            f"({sp:.2f}x | skip={probes['v61_s1_seed202_lazy'][nk]['soma_skip_pct']:.1f}% | "
            f"CaseA_skip={probes['v61_s1_seed202_lazy'][nk]['case_a_soma_skip_pct']:.2f}%)",
            flush=True,
        )
    assert not tmp_nvme.exists(), f"Leftover temporary NVMe arena not deleted: {tmp_nvme}"
    assert all_ok, f"Check 2 failed: {probes}"
    print("  Check 2 PASSED (100%): 16-Core Roofline verified up to N=16,777,216 (64 GiB NVMe, 40.48B syn, 0 swap)!", flush=True)
    return {"passed": all_ok, "num_threads": n_th, "probes": probes, "v61_lazy_speedup_vs_dense": speedups}


def run_all_gate0_checks() -> dict:
    c0 = check0_bl_gate_manifest_privacy()
    lib = compile_ift15_lib()
    c1 = check1_exact_multimode_parity(lib)
    c1b = check1b_lazy_deep_sens_boundary(lib)
    c2 = check2_multigib_roofline(lib)
    out = {
        "all_passed": bool(c0["passed"] and c1["passed"] and c1b["passed"] and c2["passed"]),
        "check0_bl_gate_manifest_privacy": c0,
        "check1_exact_multimode_parity": c1,
        "check1b_lazy_deep_sens_boundary": c1b,
        "check2_multigib_roofline": c2,
    }
    (RES_DIR / "gate0_ift15.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== ALL 4/4 IFT-15 GATE-0 CHECKS PASSED (Incl. Adversarial Check 1b!) ===", flush=True)
    return out


if __name__ == "__main__":
    run_all_gate0_checks()
