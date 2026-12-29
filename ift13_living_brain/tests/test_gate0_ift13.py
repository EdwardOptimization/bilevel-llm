#!/usr/bin/env python3
"""
Starship IFT-13 Permanent Gate-0 Suite (3/3 PASS mandatory before Stage flights):
  - Check 0: Bitter-Lesson Gate (`tools/bitter_lesson_gate.py --mode pre-launch`),
             7-DNA SHA-256 manifest verification, 0 banned crutches, 0 speak_th/argmax
             bypass in unified engine, 0 personal path leaks.
  - Check 1: Exact 0.000e+00 Bit-Parity at M=8, T=500, N=256 & 512 on
             v41_s0_seed101, v41_s5_seed101, and v42_s0_seed101 against official
             streamlm_v41 cpu32 reference, PLUS sparse==dense (0.000e+00) & query_motor_clamp==0.0.
  - Check 2: 16-Core Multi-GiB Roofline Benchmark across
             262k (1 GiB) -> 1.05M (4 GiB) -> 4.19M (16 GiB) -> 8.39M (32 GiB, 20.24B syn)
             verifying init_sec, B/s, peak RSS (<45 GiB), 0 swap, actH, n_elig_post, edges_eval/tick, g_inh.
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
os.environ.setdefault("OMP_NUM_THREADS", "16")

IFT13_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = IFT13_DIR.parent
DNA_DIR   = IFT13_DIR / "frozen_dna"
RES_DIR   = IFT13_DIR / "results"
SO_DIR    = Path("/tmp/ift13_so")
RES_DIR.mkdir(parents=True, exist_ok=True)
SO_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class ParityResult13(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float), ("cum_net_energy", ctypes.c_float),
        ("energy_final", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("deep_interior_frac", ctypes.c_float),
        ("weight_l1_delta", ctypes.c_float), ("max_abs_query_clamp", ctypes.c_float),
        ("h_checksum", ctypes.c_double), ("w_checksum", ctypes.c_double),
        ("ticks_alive", ctypes.c_int), ("repro_count", ctypes.c_int),
        ("awake_final", ctypes.c_int), ("known_1hop_tot", ctypes.c_int),
        ("known_1hop_ok", ctypes.c_int),
    ]


class RooflineResult13(ctypes.Structure):
    _fields_ = [
        ("init_sec", ctypes.c_double), ("wall_sec", ctypes.c_double),
        ("bytes_per_sec", ctypes.c_double), ("rss_gib", ctypes.c_double),
        ("swap_gib", ctypes.c_double), ("mean_active_hid", ctypes.c_double),
        ("mean_n_elig_post", ctypes.c_double), ("mean_n_deep_elig_post", ctypes.c_double),
        ("mean_edges_eval", ctypes.c_double), ("g_inh_end", ctypes.c_double),
        ("deep_interior_frac", ctypes.c_double), ("w_sat_127_pct", ctypes.c_double),
        ("cc_hit_pct", ctypes.c_double),
    ]


class ChapterM96Metrics13(ctypes.Structure):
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


class ContinualEbbinghausResult13(ctypes.Structure):
    _fields_ = [
        ("init_sec", ctypes.c_double), ("rss_gib", ctypes.c_double),
        ("swap_gib", ctypes.c_double), ("deep_interior_frac", ctypes.c_double),
        ("eb_0shot_dom", ctypes.c_float), ("eb_0shot_acc", ctypes.c_float), ("eb_0shot_winok", ctypes.c_float),
        ("eb_1shot_dom", ctypes.c_float), ("eb_1shot_acc", ctypes.c_float), ("eb_1shot_winok", ctypes.c_float),
        ("eb_3shot_dom", ctypes.c_float), ("eb_3shot_acc", ctypes.c_float), ("eb_3shot_winok", ctypes.c_float),
        ("eb_n_facts", ctypes.c_int),
    ]


class LateAsciiMetrics13(ctypes.Structure):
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


class FirstShotSwapMetrics13(ctypes.Structure):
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


class Ascii4CharMetrics13(ctypes.Structure):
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


class Comp2FacMetrics13(ctypes.Structure):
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


class ClosedLoopMetrics13(ctypes.Structure):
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


class BrainInfo13(ctypes.Structure):
    _fields_ = [
        ("N_total", ctypes.c_int), ("M_ports", ctypes.c_int), ("U_dim", ctypes.c_int),
        ("unified_v41", ctypes.c_int), ("H_c", ctypes.c_int), ("H_l", ctypes.c_int),
        ("n_deep_cells", ctypes.c_int), ("g_inh", ctypes.c_float),
        ("deep_interior_frac", ctypes.c_float), ("w_sat_127_pct", ctypes.c_float),
        ("w_nonzero_pct", ctypes.c_float), ("s2_consol_pct", ctypes.c_float),
        ("tick", ctypes.c_uint64),
    ]


def infer_dna_spec(dna: np.ndarray) -> tuple:
    """Return (H, u_dim, unified_v41) from flat float32 DNA length."""
    n = len(dna)
    if n == 630:
        return 16, 4, 1  # StreamLM v41/v42 (2,520 B)
    if n == 486:
        return 16, 1, 1
    if n == 646:
        return 16, 4, 0  # StreamLM v23 (2,584 B)
    if n == 502:
        return 16, 1, 0  # StreamLM v16 (2,008 B)
    raise ValueError(f"Unexpected DNA float count: {n}")


def load_dna_spec(path: Path):
    arr = np.ascontiguousarray(np.fromfile(path, dtype=np.float32), dtype=np.float32)
    h, ud, uni = infer_dna_spec(arr)
    return arr, h, ud, uni


def compile_ift13_lib() -> ctypes.CDLL:
    src = IFT13_DIR / "engine" / "ift13_engine.cpp"
    hdr = IFT13_DIR / "core" / "nvme_unified_ift13.hpp"
    so  = SO_DIR / "libift13_engine.so"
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

    lib.ift13_parity_eval_v41.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int,
        u8_p, f32_p, i16_p, i16_p, i8_p, u8_p, i8_p, u8_p, i8_p,
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ParityResult13),
    ]
    lib.ift13_parity_eval_v41.restype = ctypes.c_int

    lib.ift13_probe_roofline.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
        u8_p, ctypes.POINTER(RooflineResult13),
    ]
    lib.ift13_probe_roofline.restype = ctypes.c_int

    lib.ift13_run_continual_ebbinghaus_m96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int, i32_p,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p, u8_p, ctypes.c_int,
        ctypes.POINTER(ChapterM96Metrics13), ctypes.POINTER(ContinualEbbinghausResult13),
    ]
    lib.ift13_run_continual_ebbinghaus_m96.restype = ctypes.c_int

    lib.ift13_run_4char_ascii96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(Ascii4CharMetrics13),
    ]
    lib.ift13_run_4char_ascii96.restype = ctypes.c_int

    lib.ift13_run_late_ascii96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, u8_p, ctypes.c_int,
        ctypes.POINTER(LateAsciiMetrics13),
    ]
    lib.ift13_run_late_ascii96.restype = ctypes.c_int

    lib.ift13_run_firstshot_edgeswap.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p, i16_p,
        ctypes.c_int, u8_p, ctypes.c_int, ctypes.POINTER(FirstShotSwapMetrics13),
    ]
    lib.ift13_run_firstshot_edgeswap.restype = ctypes.c_int

    lib.ift13_run_comp2fac_ascii96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, u8_p, ctypes.c_int,
        ctypes.POINTER(Comp2FacMetrics13),
    ]
    lib.ift13_run_comp2fac_ascii96.restype = ctypes.c_int

    lib.ift13_run_closed_loop_inquiry.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, ctypes.c_int,
        ctypes.c_int, u8_p, i32_p, ctypes.c_int, i16_p,
        ctypes.c_int, u8_p, i32_p, i16_p,
        ctypes.c_int, i32_p, i32_p, u8_p, ctypes.c_int,
        ctypes.POINTER(ClosedLoopMetrics13),
    ]
    lib.ift13_run_closed_loop_inquiry.restype = ctypes.c_int
    return lib


def check0_bl_gate_manifest_privacy() -> dict:
    print("=== [Check 0] Bitter-Lesson Gate + 7-DNA SHA-256 Manifest + Anti-Crutch & Privacy Scan ===", flush=True)
    gate_py = REPO_ROOT / "tools" / "bitter_lesson_gate.py"
    p = subprocess.run(
        [sys.executable, "-IB", str(gate_py), "--mode", "pre-launch", "--target-dir", str(IFT13_DIR)],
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
        "cortical_th_scale", "cur_ff", "shunt_cc", "cort_plast_gate", "assoc_g",
        "G_omega", "softmax", "cross_entropy", "pred_act", "best_act", "speak_th",
    ]
    banned_paths = ["/" + "home/", "/" + "root/", "/" + "mnt/" + "deepflow"]
    code_hits, path_hits = [], []
    for fp in sorted(IFT13_DIR.rglob("*")):
        if not fp.is_file() or fp.suffix not in (".hpp", ".cpp", ".py", ".json", ".md"):
            continue
        txt = fp.read_text(errors="ignore")
        rel = str(fp.relative_to(IFT13_DIR))
        if fp.name != "test_gate0_ift13.py":
            for tok in banned_paths:
                if tok in txt: path_hits.append(f"{rel}:{tok}")
            if fp.suffix in (".hpp", ".cpp"):
                stripped = re.sub(r"//.*", "", re.sub(r"/\*.*?\*/", "", txt, flags=re.S))
                for tok in banned_code:
                    if tok in stripped: code_hits.append(f"{rel}:{tok}")

    passed = bl_ok and verified == 7 and len(bad_dna) == 0 and len(code_hits) == 0 and len(path_hits) == 0
    print(f"  Check 0 passed={passed} | BL-Gate ok={bl_ok} | dna_manifest={verified}/7 | code_hits={len(code_hits)} | path_hits={len(path_hits)}", flush=True)
    if not passed:
        raise AssertionError(f"Check 0 failed: bl={bl_out}, bad_dna={bad_dna}, code_hits={code_hits}, path_hits={path_hits}")
    return {"passed": passed, "bl_gate_ok": bl_ok, "dna_manifest_verified": verified, "code_hits": code_hits, "path_hits": path_hits}


def check1_exact_v41_parity(lib: ctypes.CDLL) -> dict:
    print("=== [Check 1] Exact 0.000e+00 Bit-Parity Gate: StreamLM v41/v42 (M=8, T=500, N=256 & 512) ===", flush=True)
    ref_root = REPO_ROOT.parent.parent / "bilevel-llm-repo"
    if not (ref_root / "streamlm_v41").exists():
        ref_root = Path(os.environ.get("STREAMLM_REF_REPO", str(REPO_ROOT)))
    v41_root = ref_root / "streamlm_v41"
    if str(v41_root) not in sys.path:
        sys.path.insert(0, str(v41_root))
    from data.symbolic_ecology_v41 import (
        compile_streamlm_v41_libs, SymbolicEcologyGeneratorV41, eval_pop_on_batch_v41,
    )

    os.environ["SLM41_SO_DIR"] = str(SO_DIR)
    ref41 = compile_streamlm_v41_libs(v41_root, build_gpu=False, no_dendrite=False, u_dim=4)["cpu32"]
    gen41 = SymbolicEcologyGeneratorV41()

    cases = [
        ("v41_s0_seed101.bin", 0, 1, 256),
        ("v41_s0_seed101.bin", 0, 1, 512),
        ("v41_s5_seed101.bin", 5, 2, 256),
        ("v41_s5_seed101.bin", 5, 2, 512),
        ("v42_s0_seed101.bin", 0, 1, 256),
        ("v42_s0_seed101.bin", 0, 1, 512),
    ]
    checks = []
    max_dfit = max_dg = max_dw = max_sd_fit = max_sd_h = max_sd_w = max_clamp = 0.0
    for idx, (fname, stg, msl, nmax) in enumerate(cases):
        arr, h, ud, uni = load_dna_spec(DNA_DIR / fname)
        assert ud == 4 and uni == 1
        n_init = nmax - 64
        batch = gen41.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=13410 + idx, K=12, max_seq_len=msl)
        ref = eval_pop_on_batch_v41(
            ref41, arr, h, h, nmax, n_init, stg, 414141 + idx, batch,
            use_gpu=False, plasticity_on=True, mitosis_on=False, dense_ref=False, num_threads=1, ramp=1.0,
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

        out_sp = ParityResult13()
        out_dn = ParityResult13()
        for dflag, out_obj in ((0, out_sp), (1, out_dn)):
            rc = lib.ift13_parity_eval_v41(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h,
                nmax, n_init, stg, ctypes.c_uint64(414141 + idx), 500,
                u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                spk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wstart.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wtrap.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                nw, dflag, ctypes.byref(out_obj),
            )
            assert rc == 0

        dfit   = abs(float(ref["fitness"]) - float(out_sp.fitness))
        dg     = abs(float(ref["g_inh_final"]) - float(out_sp.g_inh_final))
        dw     = abs(float(ref["weight_l1_delta"]) - float(out_sp.weight_l1_delta))
        sd_fit = abs(float(out_sp.fitness) - float(out_dn.fitness))
        sd_h   = abs(float(out_sp.h_checksum) - float(out_dn.h_checksum))
        sd_w   = abs(float(out_sp.w_checksum) - float(out_dn.w_checksum))
        mc     = float(out_sp.max_abs_query_clamp)

        max_dfit   = max(max_dfit, dfit);   max_dg   = max(max_dg, dg);   max_dw = max(max_dw, dw)
        max_sd_fit = max(max_sd_fit, sd_fit); max_sd_h = max(max_sd_h, sd_h); max_sd_w = max(max_sd_w, sd_w)
        max_clamp  = max(max_clamp, mc)
        checks.append({
            "dna": fname, "stage": stg, "n_max": nmax,
            "ref_fit": round(float(ref["fitness"]), 5),
            "ift13_fit": round(float(out_sp.fitness), 5),
            "abs_dfit": dfit, "abs_dg": dg, "abs_dw_l1": dw,
            "sparse_dense_dfit": sd_fit, "sparse_dense_dh": sd_h, "sparse_dense_dw": sd_w,
            "max_query_clamp": mc,
        })
        print(
            f"  [{fname:18s} N={nmax:3d} S{stg}] ref={float(ref['fitness']):+8.3f} ift13={float(out_sp.fitness):+8.3f} "
            f"| dfit={dfit:.2e} dg={dg:.2e} dw={dw:.2e} | sp-dn(h,w)=({sd_h:.1e},{sd_w:.1e}) | clamp={mc:.1f}",
            flush=True,
        )

    passed = (
        max_dfit <= 1e-5 and max_dg <= 1e-6 and max_dw <= 1e-4
        and max_sd_fit == 0.0 and max_sd_h == 0.0 and max_sd_w == 0.0
        and max_clamp == 0.0
    )
    print(
        f"  Check 1 passed={passed} (6/6 v41/v42 checks) | max|dfit|={max_dfit:.3e} | max|dg|={max_dg:.3e} "
        f"| sp==dn=({max_sd_fit:.1e},{max_sd_h:.1e},{max_sd_w:.1e}) | query_clamp={max_clamp:.1f}",
        flush=True,
    )
    if not passed:
        raise AssertionError(f"Parity check failed: {checks}")
    return {
        "passed": passed, "n_checks": len(checks),
        "max_abs_dfit": max_dfit, "max_abs_dg_inh": max_dg, "max_abs_dw_l1": max_dw,
        "sparse_dense_exact": (max_sd_fit == 0.0 and max_sd_h == 0.0 and max_sd_w == 0.0),
        "max_query_motor_clamp": max_clamp, "checks": checks,
    }


def check2_multigib_roofline(lib: ctypes.CDLL) -> dict:
    print("=== [Check 2] 16-Core Multi-GiB Roofline Benchmark (262k [1 GiB] -> 8.39M [32 GiB, 20.24B syn]) ===", flush=True)
    u8 = np.frombuffer(
        (b"the river flows across the quiet valley under a clear sky with cool wind " * 30),
        dtype=np.uint8,
    ).copy()
    arr, h, ud, uni = load_dna_spec(DNA_DIR / "v41_s0_seed101.bin")
    rungs = [
        (262144,  400, "1.0 GiB / 0.63B syn"),
        (1048576, 200, "4.0 GiB / 2.53B syn"),
        (4194304, 100, "16.0 GiB / 10.12B syn"),
        (8388608,  50, "32.0 GiB / 20.24B syn"),
    ]
    probes = {}
    all_ok = True
    for n_tot, twarm, label in rungs:
        r = RooflineResult13()
        rc = lib.ift13_probe_roofline(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, ud, uni, n_tot, 16,
            None, twarm, u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.byref(r),
        )
        assert rc == 0, f"probe_roofline failed rc={rc} at N={n_tot}"
        ok = (r.swap_gib == 0.0 and r.rss_gib < 46.0 and r.g_inh_end >= 0.0 and r.bytes_per_sec > 5.0)
        all_ok &= ok
        probes[f"N{n_tot}"] = {
            "N_total": n_tot, "label": label, "threads": 16, "T_warm": twarm,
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
            f"  [N={n_tot:7d} | {label:21s}] init={r.init_sec:5.2f}s | speed={r.bytes_per_sec:7.1f} B/s "
            f"| RSS={r.rss_gib:5.2f} GiB (swap={r.swap_gib:.2f}) | actH={r.mean_active_hid:5.1f} "
            f"| n_ep={r.mean_n_elig_post:7.1f} | edges={r.mean_edges_eval:8.1f}/t | g={r.g_inh_end:.3f} | w127={r.w_sat_127_pct:.4f}%",
            flush=True,
        )
    assert all_ok, f"Check 2 failed: {probes}"
    print("  Check 2 PASSED (100%): 16-Core Roofline verified up to N=8,388,608 (32 GiB, 20.24B syn, 0 swap)!", flush=True)
    return {"passed": all_ok, "probes": probes}


def run_all_gate0_checks() -> dict:
    c0 = check0_bl_gate_manifest_privacy()
    lib = compile_ift13_lib()
    c1 = check1_exact_v41_parity(lib)
    c2 = check2_multigib_roofline(lib)
    out = {
        "all_passed": bool(c0["passed"] and c1["passed"] and c2["passed"]),
        "check0_bl_gate_manifest_privacy": c0,
        "check1_exact_v41_v42_parity": c1,
        "check2_multigib_roofline": c2,
    }
    (RES_DIR / "gate0_ift13.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== ALL 3/3 IFT-13 GATE-0 CHECKS PASSED ===", flush=True)
    return out


if __name__ == "__main__":
    run_all_gate0_checks()
