#!/usr/bin/env python3
"""
Starship IFT-10 Permanent Preventive Gate-0 Verification Suite (`test_gate0_ift10.py`)
======================================================================================
STRICTLY CPU + NVMe ONLY (CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=8).
PURE HOMOGENEOUS StreamLM v16 (U_DIM=1, 2,008 B) & StreamLM v22 (U_DIM=4, 2,584 B),
STRICT SINGLE-POOL NON-NEGATIVE g_inh >= 0!

  Check 0: `tools/bitter_lesson_gate.py --mode pre-launch --target-dir ift10_living_brain`
           PASS (`ok: true`) + SHA-256 manifest verification of all 12 frozen DNA binaries +
           0 banned crutch tokens + 0 personal path leaks.
  Check 1: Exact 0.000e+00 bit-for-bit parity on BOTH U_DIM=1 (streamlm_v16) AND U_DIM=4
           (streamlm_v22) at T=500, N=256 & 512 across seeds 101, 202, 303 (8/8 checks!).
  Check 2: Full N = 262,144 (1.00 GiB NVMe, 8 threads) speed & sub-500ms NVMe fork on v22 (U_DIM=4)!
"""
import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"

REPO_ROOT = Path(__file__).resolve().parents[2]
IFT10_DIR = REPO_ROOT / "ift10_living_brain"
DNA_DIR   = IFT10_DIR / "frozen_dna"
SO_DIR    = Path("/tmp/ift10_v22_so")
SO_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class ParityResult10(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float), ("cum_net_energy", ctypes.c_float),
        ("energy_final", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("deep_interior_frac", ctypes.c_float),
        ("ticks_alive", ctypes.c_int), ("repro_count", ctypes.c_int), ("awake_final", ctypes.c_int),
    ]


class NVMeProbeResult10(ctypes.Structure):
    _fields_ = [
        ("deep_interior_frac", ctypes.c_double), ("g_inh_end", ctypes.c_double),
        ("bytes_per_sec", ctypes.c_double), ("wall_sec", ctypes.c_double), ("fork_ms", ctypes.c_double),
        ("total_hid_firing", ctypes.c_longlong),
    ]


class LateAsciiMetrics10(ctypes.Structure):
    _fields_ = [
        ("acc_1hop", ctypes.c_float), ("acc_2hop_late", ctypes.c_float), ("acc_3hop_late", ctypes.c_float),
        ("postmut_2hl", ctypes.c_float), ("postmut_3hl", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("g_inh_final", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int),
        ("q2l_tot", ctypes.c_int), ("q2l_ok", ctypes.c_int), ("q3l_tot", ctypes.c_int), ("q3l_ok", ctypes.c_int),
        ("pm2l_tot", ctypes.c_int), ("pm2l_ok", ctypes.c_int), ("pm3l_tot", ctypes.c_int), ("pm3l_ok", ctypes.c_int),
    ]


class DistractorWMMetrics10(ctypes.Structure):
    _fields_ = [
        ("acc_d0", ctypes.c_float), ("acc_d4", ctypes.c_float), ("acc_d8", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("g_inh_final", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("d0_tot", ctypes.c_int), ("d0_ok", ctypes.c_int), ("d4_tot", ctypes.c_int), ("d4_ok", ctypes.c_int),
        ("d8_tot", ctypes.c_int), ("d8_ok", ctypes.c_int), ("unk_tot", ctypes.c_int), ("unk_sil", ctypes.c_int),
    ]


class Comp2FacMetrics10(ctypes.Structure):
    _fields_ = [
        ("train_exact", ctypes.c_float), ("train_c1", ctypes.c_float), ("train_c2", ctypes.c_float),
        ("held_exact", ctypes.c_float), ("held_c1", ctypes.c_float), ("held_c2", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("tr_tot", ctypes.c_int), ("tr_ok", ctypes.c_int), ("h_tot", ctypes.c_int), ("h_ok", ctypes.c_int),
        ("h_c1_ok", ctypes.c_int), ("h_c2_ok", ctypes.c_int),
    ]


class Ascii4CharMetrics10(ctypes.Structure):
    _fields_ = [
        ("acc_l1", ctypes.c_float), ("acc_l2", ctypes.c_float), ("acc_l3", ctypes.c_float), ("acc_l4", ctypes.c_float),
        ("late_acc_l3", ctypes.c_float), ("late_acc_l4", ctypes.c_float),
        ("acc_l4_p2", ctypes.c_float), ("acc_l4_p3", ctypes.c_float),
        ("unknown_silence", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("g_inh_final", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
        ("l1_tot", ctypes.c_int), ("l1_ok", ctypes.c_int), ("l2_tot", ctypes.c_int), ("l2_ok", ctypes.c_int),
        ("l3_tot", ctypes.c_int), ("l3_ok", ctypes.c_int), ("l4_tot", ctypes.c_int), ("l4_ok", ctypes.c_int),
        ("late_l3_tot", ctypes.c_int), ("late_l3_ok", ctypes.c_int),
        ("late_l4_tot", ctypes.c_int), ("late_l4_ok", ctypes.c_int), ("repro_total", ctypes.c_int),
    ]


class ChapterM96Metrics10(ctypes.Structure):
    _fields_ = [
        ("ch", ctypes.c_int), ("q1_tot", ctypes.c_int), ("q1_ok", ctypes.c_int),
        ("repro_ch", ctypes.c_int), ("resusc_ch", ctypes.c_int),
        ("acc_1hop", ctypes.c_float), ("prose_silence", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float), ("g_inh_end", ctypes.c_float),
        ("w_sat_127_pct", ctypes.c_float), ("bytes_per_sec", ctypes.c_float),
    ]


class BrainInfo10(ctypes.Structure):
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


def compile_ift10_lib() -> ctypes.CDLL:
    src = IFT10_DIR / "engine" / "ift10_engine.cpp"
    hdr = IFT10_DIR / "core" / "nvme_v22_vecsoma_ift10.hpp"
    so  = SO_DIR / "libift10_v22_engine.so"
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

    lib.ift10_parity_eval.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_int,
        u8_p, f32_p, i16_p, i8_p, u8_p, u8_p, ctypes.c_int,
        ctypes.POINTER(ParityResult10),
    ]
    lib.ift10_parity_eval.restype = ctypes.c_int

    lib.ift10_probe_nvme_speed_and_fork.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, u8_p, ctypes.POINTER(NVMeProbeResult10),
    ]
    lib.ift10_probe_nvme_speed_and_fork.restype = ctypes.c_int

    lib.ift10_run_late_ascii96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, u8_p, ctypes.c_int, ctypes.POINTER(LateAsciiMetrics10),
    ]
    lib.ift10_run_late_ascii96.restype = ctypes.c_int

    lib.ift10_run_distractor_wm_ascii96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, ctypes.c_int, ctypes.POINTER(DistractorWMMetrics10),
    ]
    lib.ift10_run_distractor_wm_ascii96.restype = ctypes.c_int

    lib.ift10_run_comp2fac_ascii96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, u8_p, ctypes.c_int, ctypes.POINTER(Comp2FacMetrics10),
    ]
    lib.ift10_run_comp2fac_ascii96.restype = ctypes.c_int

    lib.ift10_run_4char_ascii96.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, u8_p, i16_p, i32_p, i16_p, u8_p, u8_p, ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(Ascii4CharMetrics10),
    ]
    lib.ift10_run_4char_ascii96.restype = ctypes.c_int

    lib.ift10_run_continual_m96_262k.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int, u8_p, i16_p, i32_p, i16_p, ctypes.c_int, i32_p,
        ctypes.POINTER(ChapterM96Metrics10),
    ]
    lib.ift10_run_continual_m96_262k.restype = ctypes.c_int

    lib.ift10_brain_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ift10_brain_load.restype  = ctypes.c_void_p
    lib.ift10_brain_free.argtypes = [ctypes.c_void_p]
    lib.ift10_brain_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(BrainInfo10)]
    lib.ift10_brain_info.restype  = ctypes.c_int
    lib.ift10_brain_query_seq.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.ift10_brain_query_seq.restype = ctypes.c_int
    return lib


def check_0_bl_gate_manifest_privacy() -> dict:
    print("=== [Check 0] Bitter-Lesson Gate + 12-DNA SHA-256 Manifest + Anti-Crutch & Privacy Scan ===", flush=True)
    proc = subprocess.run(
        [sys.executable, "-IB", str(REPO_ROOT / "tools" / "bitter_lesson_gate.py"),
         "--mode", "pre-launch", "--target-dir", str(IFT10_DIR)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"BL-Gate failed:\n{proc.stdout}\n{proc.stderr}"
    bl_out = json.loads(proc.stdout)
    assert bl_out.get("ok") is True

    # Verify all 12 frozen binaries against SHA256SUMS.txt
    manifest_lines = [ln.strip() for ln in (DNA_DIR / "SHA256SUMS.txt").read_text().splitlines() if ln.strip()]
    assert len(manifest_lines) == 12, f"Expected 12 DNA hashes, got {len(manifest_lines)}"
    for ln in manifest_lines:
        exp_h, fn = ln.split()
        act_h = hashlib.sha256((DNA_DIR / fn).read_bytes()).hexdigest()
        assert act_h == exp_h, f"SHA-256 mismatch on {fn}"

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

    for p in sorted(IFT10_DIR.rglob("*")):
        if not p.is_file() or p.suffix not in (".hpp", ".cpp", ".py", ".md", ".json") or p.name == "test_gate0_ift10.py":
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
    print(f"  Check 0 passed={ok} | BL-Gate ok=True | dna_manifest=12/12 | code_hits={len(code_hits)} | path_hits={len(path_hits)}", flush=True)
    assert ok, f"Check 0 FAILED: code={code_hits}, path={path_hits}"
    return {"passed": True, "bl_gate_ok": True, "dna_manifest_verified": 12, "code_hits": [], "path_hits": []}


def _find_ref_repo() -> Path:
    cand = REPO_ROOT.parent.parent / "bilevel-llm-repo"
    if cand.exists():
        return cand
    env_p = os.environ.get("BILEVEL_LLM_REF_REPO", "")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    raise FileNotFoundError("Reference repository not found for Check 1 parity verification.")


def check_1_exact_v16_and_v22_parity(lib: ctypes.CDLL) -> dict:
    import numpy as np
    print("=== [Check 1] Exact T=500 Parity Gate: streamlm_v16 (U_DIM=1) & streamlm_v22 (U_DIM=4) ===", flush=True)
    ref_root = _find_ref_repo()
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
    rows = []
    max_dfit = max_dg = max_ddeep = 0.0
    for idx, (fam, u_dim, fn, stg, msl, n_max) in enumerate(cases):
        dna = np.ascontiguousarray(np.fromfile(DNA_DIR / fn, dtype=np.float32))
        h, u_inf = infer_h_udim(dna)
        assert u_inf == u_dim
        n_init = n_max - 64
        if fam == "v16":
            batch = gen16.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=10160 + idx, K=12, max_seq_len=msl)
            ref_out = eval_pop_on_batch_v16(
                ref16, dna, h, h, n_max, n_init, stg, 161616, batch,
                use_gpu=False, plasticity_on=True, mitosis_on=False, dense_ref=False, num_threads=1, ramp=1.0,
            )[0, 0]
        else:
            batch = gen22.generate_batch("test", B=1, T=500, stage=stg, arm="C", seed=10220 + idx, K=12, max_seq_len=msl)
            ref_out = eval_pop_on_batch_v22(
                ref22, dna, h, h, n_max, n_init, stg, 161616, batch,
                use_gpu=False, plasticity_on=True, mitosis_on=False, dense_ref=False, num_threads=1, ramp=1.0,
            )[0, 0]

        r_ift = ParityResult10()
        u8   = np.ascontiguousarray(batch["u8"][0], dtype=np.uint8)
        spk  = np.ascontiguousarray(batch["spk"][0], dtype=np.float32)
        wid  = np.ascontiguousarray(batch["win_id"][0], dtype=np.int16)
        wtgt = np.ascontiguousarray(batch["win_tgt"][0], dtype=np.int8)
        wlen = np.ascontiguousarray(batch["win_len"][0], dtype=np.uint8)
        wcat = np.ascontiguousarray(batch["win_cat"][0], dtype=np.uint8)
        nw   = int(batch["num_wins"][0])
        rc = lib.ift10_parity_eval(
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, u_dim, n_max, n_init, stg, ctypes.c_float(1.0),
            ctypes.c_uint64(161616), 500,
            u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            spk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            wid.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            wtgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            wlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            wcat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            nw, ctypes.byref(r_ift),
        )
        assert rc == 0
        dfit  = abs(float(ref_out["fitness"]) - float(r_ift.fitness))
        dg    = abs(float(ref_out["g_inh_final"]) - float(r_ift.g_inh_final))
        ddeep = abs(float(ref_out["deep_interior_frac"]) - float(r_ift.deep_interior_frac))
        max_dfit = max(max_dfit, dfit); max_dg = max(max_dg, dg); max_ddeep = max(max_ddeep, ddeep)
        rows.append({
            "family": fam, "u_dim": u_dim, "dna": fn, "H": h, "stage": stg, "n_max": n_max,
            "ref_fit": round(float(ref_out["fitness"]), 4), "ift10_fit": round(float(r_ift.fitness), 4),
            "abs_dfit": dfit, "abs_dg": dg, "abs_ddeep": ddeep,
        })
        assert dfit == 0.0 and dg == 0.0 and ddeep == 0.0, f"Parity mismatch on {fn}: {rows[-1]}"
    print(f"  Check 1 passed=True ({len(rows)}/{len(rows)} checks, U_DIM=1 & U_DIM=4) | max|dfit|={max_dfit:.3e} | max|dg|={max_dg:.3e} | max|ddeep|={max_ddeep:.3e}", flush=True)
    return {"passed": True, "n_checks": len(rows), "max_abs_dfit": max_dfit, "max_abs_dg_inh": max_dg, "max_abs_ddeep": max_ddeep, "checks": rows}


def check_2_nvme_262k_v22(lib: ctypes.CDLL) -> dict:
    import numpy as np
    from data.language_streams import WikiCorpus
    print("=== [Check 2] N=262,144 (1.00 GiB NVMe, 8 threads) Speed & Sub-500ms Fork on v22 (U_DIM=4) & v16 (U_DIM=1) ===", flush=True)
    wiki = WikiCorpus()
    chunks = [wiki.tok.decode(it["ids"]) if isinstance(it, dict) and "ids" in it else str(it)
              for sp in sorted(wiki.splits.keys()) for it in wiki.splits[sp]]
    arr = np.frombuffer("\n".join(chunks).encode("utf-8", errors="ignore"), dtype=np.uint8).copy()
    arr[(arr == 0) | (arr >= 128)] = ord(" ")
    u8 = np.ascontiguousarray(arr[:1000], dtype=np.uint8)

    probes = [
        ("v22_s3_s101_K4_262k", "v22_dend_armC_s3_seed101_H16.bin", 4),
        ("v22_s1_s101_K4_262k", "v22_dend_armC_s1_seed101_H16.bin", 4),
        ("v16_s3_s101_K1_262k", "v16_dend_armC_s3_seed101_H16.bin", 1),
    ]
    out = {}
    nv_src = Path("/tmp/ift10_gate0_src_262k.bin")
    nv_dst = Path("/tmp/ift10_gate0_dst_262k.bin")
    for label, fn, u_dim in probes:
        dna = np.ascontiguousarray(np.fromfile(DNA_DIR / fn, dtype=np.float32))
        h, u_inf = infer_h_udim(dna)
        assert u_inf == u_dim
        r = NVMeProbeResult10()
        rc = lib.ift10_probe_nvme_speed_and_fork(
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, u_dim, 262144, 8,
            str(nv_src).encode("utf-8"), str(nv_dst).encode("utf-8"),
            400, u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.byref(r),
        )
        for p in (nv_src, nv_dst):
            if p.exists():
                p.unlink()
        assert rc == 0, f"NVMe probe failed rc={rc} on {label}"
        print(
            f"  [{label:20s}] K={u_dim} th=8 | speed={r.bytes_per_sec:7.1f} B/s | "
            f"fork={r.fork_ms:5.1f} ms (<500ms) | g_inh={r.g_inh_end:.2f} (>=0) | deep={100*r.deep_interior_frac:.1f}%",
            flush=True,
        )
        assert r.bytes_per_sec >= 500.0, f"Check 2 throughput too low on {label}: {r.bytes_per_sec:.1f} B/s"
        assert r.fork_ms < 500.0, f"Check 2 NVMe fork too slow on {label}: {r.fork_ms:.1f} ms >= 500 ms"
        assert r.g_inh_end >= 0.0, f"Check 2 g_inh < 0 violation: {r.g_inh_end}"
        out[label] = {
            "u_dim": u_dim, "H": h, "threads": 8,
            "bytes_per_sec": round(float(r.bytes_per_sec), 1),
            "fork_ms": round(float(r.fork_ms), 2),
            "g_inh_end": round(float(r.g_inh_end), 4),
            "deep_interior_frac": round(float(r.deep_interior_frac), 4),
        }
    print("  Check 2 PASSED (100%): Full N=262,144 (1.00 GiB NVMe, 8 threads) v22 (K=4) Speed & Sub-500ms Fork Verified!", flush=True)
    return {"passed": True, "probes": out}


def run_all_gate0_checks() -> dict:
    c0 = check_0_bl_gate_manifest_privacy()
    lib = compile_ift10_lib()
    c1 = check_1_exact_v16_and_v22_parity(lib)
    c2 = check_2_nvme_262k_v22(lib)
    return {
        "all_passed": True,
        "check0_bl_gate_manifest_privacy": c0,
        "check1_exact_v16_and_v22_parity": c1,
        "check2_nvme_262k_v22": c2,
    }


if __name__ == "__main__":
    res = run_all_gate0_checks()
    res_dir = IFT10_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "gate0_ift10.json").write_text(json.dumps(res, indent=2))
    print("\n=== ALL 3/3 IFT-10 GATE-0 CHECKS PASSED ===")
    print(json.dumps(res, indent=2))
