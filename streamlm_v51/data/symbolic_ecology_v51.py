"""
StreamLM v51 — De-Crutched Full-Duplex 4-Stage Symbolic Ecology + C++/CUDA Bridge (`data/symbolic_ecology_v51.py`):
  * 100% All-or-Nothing Terminal Savanna Sequence Payoff (R_gain = 0 on intermediate pulses;
    terminal payout L=1: 1.0x | L=2: 2.6x | L=3: 4.5x).
  * Variable-Length (1..4-tick) & Overlapping-Prefix Entity Key Trees (A, AB, ABC, ABD, ABCE) in L2..L4.
  * Stage 3 True Query-Time Cortical Chaining: 50% Late-Grounded (`> A B` BEFORE `B -> C` + mid-stream
    `B` mutation without re-emitting pointers) + 50% Forward Savanna (`1/2/3-hop`).
  * 100% Naturally-Evolved Surface/Deep Cortical Morphogenesis (`dev_p[0..3]`, 2,008 B at H=16).
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

BILEVEL_ROOT = Path(os.environ.get("BILEVEL_ROOT", str(Path(__file__).resolve().parents[2])))
if str(BILEVEL_ROOT) not in sys.path:
    sys.path.insert(0, str(BILEVEL_ROOT))
os.environ.setdefault("HF_HOME", str(BILEVEL_ROOT / ".cache" / "hf"))

from data.language_streams import WikiCorpus  # noqa: E402

ID_ALPHABET = np.arange(160, 192, dtype=np.uint8)
ACT_BYTES = np.frombuffer(b"@#$%&*+=", dtype=np.uint8)
RESERVED_BYTES = b"?>@#$%&*+="
MAX_SEQ_LEN = 3

WIN_KNOWN_1HOP     = 0
WIN_UNKNOWN        = 1
WIN_POST_MUT       = 2
WIN_FLOW_2HOP      = 3
WIN_MULTI_TRUST    = 4
WIN_NEW_SPEAKER    = 5
WIN_SPOOF_ATTACK   = 6
WIN_CAL_SPEAKER    = 7
WIN_FLOW_3HOP      = 8
WIN_FLOW_2HOP_LATE = 9
WIN_FLOW_3HOP_LATE = 10
WIN_COMP_2FAC      = 11
WIN_NURSERY        = 12
STAGE_LEGACY_V16   = 99


class StreamLMRolloutResultV51C(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float),
        ("cum_net_energy", ctypes.c_float),
        ("energy_final", ctypes.c_float),
        ("exported_work_energy", ctypes.c_float),
        ("total_food_gain", ctypes.c_float),
        ("total_toxin_loss", ctypes.c_float),
        ("total_basal_drain", ctypes.c_float),
        ("total_brain_atp", ctypes.c_float),
        ("total_speak_atp", ctypes.c_float),
        ("max_energy_balance_err", ctypes.c_float),
        ("weight_l1_delta", ctypes.c_float),
        ("mean_flow_latency", ctypes.c_float),
        ("mean_2hop_latency", ctypes.c_float),
        ("mean_3hop_latency", ctypes.c_float),
        ("mean_2hop_late_latency", ctypes.c_float),
        ("mean_3hop_late_latency", ctypes.c_float),
        ("tile_skip_fwd_ratio", ctypes.c_float),
        ("tile_skip_plast_ratio", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float),
        ("g_inh_final", ctypes.c_float),
        ("w127_frac", ctypes.c_float),
        ("s2_127_frac", ctypes.c_float),
        ("deep_interior_frac", ctypes.c_float),
        ("ticks_alive", ctypes.c_int32),
        ("repro_count", ctypes.c_int32),
        ("awake_final", ctypes.c_int32),
        ("mitosis_total", ctypes.c_int32),
        ("apoptosis_total", ctypes.c_int32),
        ("prose_ticks", ctypes.c_int32),
        ("prose_silent_ticks", ctypes.c_int32),
        ("known_1hop_tot", ctypes.c_int32),
        ("known_1hop_ok", ctypes.c_int32),
        ("unknown_tot", ctypes.c_int32),
        ("unknown_silent", ctypes.c_int32),
        ("post_mut_tot", ctypes.c_int32),
        ("post_mut_ok", ctypes.c_int32),
        ("post_mut_stale", ctypes.c_int32),
        ("flow_2hop_tot", ctypes.c_int32),
        ("flow_2hop_ok", ctypes.c_int32),
        ("flow_3hop_tot", ctypes.c_int32),
        ("flow_3hop_ok", ctypes.c_int32),
        ("flow_2hop_late_tot", ctypes.c_int32),
        ("flow_2hop_late_ok", ctypes.c_int32),
        ("flow_3hop_late_tot", ctypes.c_int32),
        ("flow_3hop_late_ok", ctypes.c_int32),
        ("seq_l1_tot", ctypes.c_int32),
        ("seq_l1_ok", ctypes.c_int32),
        ("seq_l2_tot", ctypes.c_int32),
        ("seq_l2_ok", ctypes.c_int32),
        ("seq_l3_tot", ctypes.c_int32),
        ("seq_l3_ok", ctypes.c_int32),
        ("trust_tot", ctypes.c_int32),
        ("trust_ok", ctypes.c_int32),
        ("trust_liar_trap", ctypes.c_int32),
        ("new_spk_tot", ctypes.c_int32),
        ("new_spk_ok", ctypes.c_int32),
        ("spoof_tot", ctypes.c_int32),
        ("spoof_ok", ctypes.c_int32),
        ("spoof_trapped", ctypes.c_int32),
        ("comp_tot", ctypes.c_int32),
        ("comp_ok", ctypes.c_int32),
        ("max_abs_listen_motor_clamp", ctypes.c_float),
        ("nursery_dom_sum", ctypes.c_float),
        ("known_1hop_dom_sum", ctypes.c_float),
        ("nursery_tot", ctypes.c_int32),
        ("nursery_ok", ctypes.c_int32),
        ("win_vocalizable_ticks", ctypes.c_int32),
    ]


class StreamLMMarathonChunkV51C(ctypes.Structure):
    _fields_ = [
        ("end_tick", ctypes.c_int32),
        ("known_tot", ctypes.c_int32),
        ("known_ok", ctypes.c_int32),
        ("repro_cum", ctypes.c_int32),
        ("mean_active_hid", ctypes.c_float),
        ("g_inh", ctypes.c_float),
        ("w127_frac", ctypes.c_float),
        ("s2_127_frac", ctypes.c_float),
        ("energy", ctypes.c_float),
    ]


def dna_float_count_v51(hc: int, hl: int, u_dim: int = 4) -> int:
    # C_theta: hc*(6+u_dim) + (6+2*u_dim)*hc; L_phi: hl*(12+4); s1_p: 1; pv_p: 2; dev_p: 4
    # H=16, u_dim=1 -> 503 floats (2,012 B); H=16, u_dim=4 -> 647 floats (2,588 B)
    c_in = 6 + int(u_dim)
    c_out = 6 + 2 * int(u_dim)
    return hc * (c_in + c_out) + hl * (12 + 4) + 7


def decode_morphogenesis_v51(dna_raw: np.ndarray) -> Dict[str, float]:
    """Decode evolved morphogenesis dev_p[0..3], pv_p[0..1], and contractive s1_p from raw flat DNA."""
    raw = np.asarray(dna_raw, dtype=np.float64).reshape(-1)
    s1p = float(raw[-7])
    pv0, pv1 = float(raw[-6]), float(raw[-5])
    d0, d1, d2, d3 = float(raw[-4]), float(raw[-3]), float(raw[-2]), float(raw[-1])
    s1_dec_quiet = 1.0 / (1.0 + math.exp(-max(-16.0, min(16.0, s1p))))
    sens_th = max(-3.0, min(3.0, d0))
    deep_frac_theory = 0.5 * (1.0 + math.erf(sens_th / math.sqrt(2.0)))
    sens_sig = d1 if d1 > 16.0 else (math.exp(d1) if d1 < -16.0 else math.log1p(math.exp(d1)))
    cc_p = 0.20 / (1.0 + math.exp(max(-16.0, min(16.0, d2))))
    cc_sig = 0.5 / (1.0 + math.exp(-max(-16.0, min(16.0, d3))))
    pv_alpha = (4.0 / 127.0) * math.exp(max(-4.0, min(4.0, pv0)))
    pv_gamma = 1.0 / (1.0 + math.exp(-max(-16.0, min(16.0, pv1))))
    return {
        "s1_p": s1p,
        "s1_dec_quiet": s1_dec_quiet,
        "pv_p0": pv0,
        "pv_p1": pv1,
        "pv_alpha": pv_alpha,
        "pv_gamma": pv_gamma,
        "dev_p0_sens_th": d0,
        "dev_p1_sens_scale": d1,
        "dev_p2_cc_sparsity": d2,
        "dev_p3_cc_scale": d3,
        "deep_interior_frac_phi": deep_frac_theory,
        "sens_sigma": sens_sig,
        "cc_density": cc_p,
        "cc_sigma": cc_sig,
    }


def compile_streamlm_v51_libs(
    root_dir: Path,
    build_gpu: bool = False,
    no_dendrite: bool = False,
    u_dim: int = 4,
) -> Dict[str, ctypes.CDLL]:
    eng_dir = root_dir / "engine"
    so_dir = Path(os.environ.get("SLM51_SO_DIR", "/tmp/streamlm_v51_so"))
    so_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_u{int(u_dim)}" + ("_nodend" if no_dendrite else "")
    macro = [f"-DSLM51_U_DIM={int(u_dim)}"]
    if no_dendrite:
        macro.append("-DSLM51_NO_DENDRITE")

    src_cpu = eng_dir / "streamlm_v51_cpu.cpp"
    hdr_a = root_dir / "core" / "streamlm_v51.hpp"
    hdr_b = root_dir / "core" / "symbolic_ecology_v51.hpp"
    src_mtime = max(src_cpu.stat().st_mtime, hdr_a.stat().st_mtime, hdr_b.stat().st_mtime)

    so_cpu64 = so_dir / f"libstreamlm_v51_cpu64{tag}.so"
    if not so_cpu64.exists() or so_cpu64.stat().st_mtime < src_mtime:
        cmd64 = [
            "g++", "-O3", "-march=native", "-std=c++17", "-fopenmp", "-fPIC", "-shared",
            "-DSLM51_USE_DOUBLE", *macro, f"-I{root_dir}", str(src_cpu), "-o", str(so_cpu64),
        ]
        subprocess.run(cmd64, check=True)

    so_cpu32 = so_dir / f"libstreamlm_v51_cpu32{tag}.so"
    if not so_cpu32.exists() or so_cpu32.stat().st_mtime < src_mtime:
        cmd32 = [
            "g++", "-O3", "-march=native", "-ffp-contract=off", "-std=c++17", "-fopenmp", "-fPIC", "-shared",
            *macro, f"-I{root_dir}", str(src_cpu), "-o", str(so_cpu32),
        ]
        subprocess.run(cmd32, check=True)

    libs: Dict[str, ctypes.CDLL] = {
        "cpu64": _bind_cpu_lib(ctypes.CDLL(str(so_cpu64))),
        "cpu32": _bind_cpu_lib(ctypes.CDLL(str(so_cpu32))),
    }

    if build_gpu:
        src_gpu = eng_dir / "streamlm_v51_gpu.cu"
        gpu_mtime = max(src_mtime, src_gpu.stat().st_mtime)
        so_gpu = so_dir / f"libstreamlm_v51_gpu{tag}.so"
        if not so_gpu.exists() or so_gpu.stat().st_mtime < gpu_mtime:
            cmd_gpu = [
                "nvcc", "-O3", "-std=c++17", "-arch=sm_120", "-Xptxas", "-v",
                "-Xcompiler", "-fPIC", "-shared", *macro,
                f"-I{root_dir}", str(src_gpu), "-o", str(so_gpu),
            ]
            subprocess.run(cmd_gpu, check=True)
        libs["gpu"] = _bind_gpu_lib(ctypes.CDLL(str(so_gpu)))
    return libs


def _bind_cpu_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.slm51_reset_alloc_counter.restype = ctypes.c_longlong
    lib.slm51_get_alloc_counter.restype = ctypes.c_longlong
    lib.slm51_eval_batch_cpu.restype = ctypes.c_int
    lib.slm51_eval_batch_cpu.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(StreamLMRolloutResultV51C),
    ]
    lib.slm51_eval_marathon_cpu.restype = ctypes.c_int
    lib.slm51_eval_marathon_cpu.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(StreamLMMarathonChunkV51C),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.slm51_probe_pv_homeostasis.restype = ctypes.c_int
    lib.slm51_probe_pv_homeostasis.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.slm51_bench_cpu_throughput.restype = ctypes.c_int
    lib.slm51_bench_cpu_throughput.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.slm51_probe_deep_reachability.restype = ctypes.c_int
    lib.slm51_probe_deep_reachability.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.slm51_eval_exam7_fork_cpu.restype = ctypes.c_int
    lib.slm51_eval_exam7_fork_cpu.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int16),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.slm51_probe_v51_diagnostics.restype = ctypes.c_int
    lib.slm51_probe_v51_diagnostics.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.slm51_probe_babble_symmetry.restype = ctypes.c_int
    lib.slm51_probe_babble_symmetry.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
    ]
    lib.slm51_eval_nursery_parrot_oracle_cpu.restype = ctypes.c_int
    lib.slm51_eval_nursery_parrot_oracle_cpu.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
    ]
    return lib


def _bind_gpu_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.slm51_eval_batch_gpu.restype = ctypes.c_int
    lib.slm51_eval_batch_gpu.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(StreamLMRolloutResultV51C),
    ]
    lib.slm51_eval_dual_batch_gpu.restype = ctypes.c_int
    lib.slm51_eval_dual_batch_gpu.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(StreamLMRolloutResultV51C),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(StreamLMRolloutResultV51C),
    ]
    lib.slm51_release_gpu.restype = None
    return lib


def eval_dual_pop_on_batch_gpu_v51(
    lib: ctypes.CDLL,
    pop_dna: np.ndarray,
    hc: int,
    hl: int,
    stage: int,
    n_max_256: int,
    n_init_hid_256: int,
    seed_256: int,
    batch_256: Dict[str, np.ndarray],
    n_max_1k: int,
    n_init_hid_1k: int,
    seed_1k: int,
    batch_1k: Dict[str, np.ndarray],
    plasticity_on: bool = True,
    mitosis_on: bool = True,
    ramp: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Launch N=1,024 and N=256 GPU evaluations CONCURRENTLY on dual non-blocking CUDA streams
    so freed SMs from fast N=1,024 blocks are immediately filled by N=256 blocks without idle valleys!"""
    dna_c = np.ascontiguousarray(pop_dna, dtype=np.float32)
    if dna_c.ndim == 1:
        dna_c = dna_c[None, :]
    pop, dna_f = dna_c.shape
    u8_a, u8_b = batch_256["u8"], batch_1k["u8"]
    B_a, T_a = u8_a.shape
    B_b, T_b = u8_b.shape
    mw_a = batch_256["win_tgt"].shape[1]
    mw_b = batch_1k["win_tgt"].shape[1]
    out_a = np.zeros((pop, B_a), dtype=StreamLMRolloutResultV51C)
    out_b = np.zeros((pop, B_b), dtype=StreamLMRolloutResultV51C)
    rc = lib.slm51_eval_dual_batch_gpu(
        dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pop, dna_f, hc, hl, stage, ctypes.c_float(ramp), int(plasticity_on), int(mitosis_on),
        n_max_256, n_init_hid_256, B_a, ctypes.c_uint64(seed_256), T_a, mw_a,
        u8_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        batch_256["spk"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        batch_256["win_id"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        batch_256["win_start"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        batch_256["win_tgt"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        batch_256["win_len"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        batch_256["win_trap"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        batch_256["win_cat"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        batch_256["perm_phon"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        batch_256["num_wins"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_a.ctypes.data_as(ctypes.POINTER(StreamLMRolloutResultV51C)),
        n_max_1k, n_init_hid_1k, B_b, ctypes.c_uint64(seed_1k), T_b, mw_b,
        u8_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        batch_1k["spk"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        batch_1k["win_id"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        batch_1k["win_start"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        batch_1k["win_tgt"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        batch_1k["win_len"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        batch_1k["win_trap"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        batch_1k["win_cat"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        batch_1k["perm_phon"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        batch_1k["num_wins"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_b.ctypes.data_as(ctypes.POINTER(StreamLMRolloutResultV51C)),
    )
    if rc != 0:
        raise RuntimeError(f"slm51_eval_dual_batch_gpu failed with error code {rc}")
    return out_a, out_b


def eval_pop_on_batch_v51(
    lib: ctypes.CDLL,
    pop_dna: np.ndarray,
    hc: int,
    hl: int,
    n_max: int,
    n_init_hid: int,
    stage: int,
    base_seed: int,
    batch: Dict[str, np.ndarray],
    use_gpu: bool = False,
    plasticity_on: bool = True,
    mitosis_on: bool = True,
    dense_ref: bool = False,
    num_threads: int = 0,
    ramp: float = 1.0,
) -> np.ndarray:
    dna_c = np.ascontiguousarray(pop_dna, dtype=np.float32)
    if dna_c.ndim == 1:
        dna_c = dna_c[None, :]
    pop, dna_f = dna_c.shape
    u8 = batch["u8"]
    B, T = u8.shape
    max_wins = batch["win_tgt"].shape[1]
    out = np.zeros((pop, B), dtype=StreamLMRolloutResultV51C)

    if use_gpu:
        rc = lib.slm51_eval_batch_gpu(
            dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pop, B, dna_f, hc, hl, n_max, n_init_hid, stage, ctypes.c_float(ramp), ctypes.c_uint64(base_seed),
            T, max_wins,
            u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["spk"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            batch["win_id"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            batch["win_start"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            batch["win_tgt"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["win_len"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["win_trap"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["win_cat"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["perm_phon"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["num_wins"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(plasticity_on), int(mitosis_on),
            out.ctypes.data_as(ctypes.POINTER(StreamLMRolloutResultV51C)),
        )
    else:
        rc = lib.slm51_eval_batch_cpu(
            dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pop, B, dna_f, hc, hl, n_max, n_init_hid, stage, ctypes.c_float(ramp), ctypes.c_uint64(base_seed),
            T, max_wins,
            u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["spk"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            batch["win_id"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            batch["win_start"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            batch["win_tgt"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["win_len"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["win_trap"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["win_cat"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["perm_phon"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["num_wins"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(plasticity_on), int(mitosis_on), int(dense_ref), int(num_threads),
            out.ctypes.data_as(ctypes.POINTER(StreamLMRolloutResultV51C)),
        )
    if rc != 0:
        raise RuntimeError(f"StreamLM v51 eval failed with error code {rc}")
    return out


def eval_marathon_cpu_v51(
    lib: ctypes.CDLL,
    dna_raw: np.ndarray,
    hc: int,
    hl: int,
    n_max: int,
    n_init_hid: int,
    stage: int,
    life_seed: int,
    marathon: Dict[str, np.ndarray],
    chunk_len: int = 10000,
    keep_alive_clamp: bool = True,
) -> Dict[str, object]:
    dna_c = np.ascontiguousarray(dna_raw, dtype=np.float32).reshape(-1)
    T = int(marathon["u8"].shape[0])
    max_wins = int(marathon["win_tgt"].shape[0])
    max_chunks = (T + chunk_len - 1) // chunk_len + 2
    chunks = np.zeros(max_chunks, dtype=StreamLMMarathonChunkV51C)
    n_chunks = ctypes.c_int(0)
    bps = ctypes.c_double(0.0)
    rc = lib.slm51_eval_marathon_cpu(
        dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hc, hl, n_max, n_init_hid, stage, ctypes.c_uint64(life_seed),
        T, chunk_len, max_wins,
        marathon["u8"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        marathon["spk"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        marathon["win_id"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        marathon["win_start"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        marathon["win_tgt"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        marathon["win_len"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        marathon["win_cat"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        marathon["perm_phon"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        int(marathon["num_wins"]),
        int(keep_alive_clamp),
        chunks.ctypes.data_as(ctypes.POINTER(StreamLMMarathonChunkV51C)),
        ctypes.byref(n_chunks),
        ctypes.byref(bps),
    )
    if rc != 0:
        raise RuntimeError(f"slm51_eval_marathon_cpu failed rc={rc}")
    out_list = []
    for k in range(n_chunks.value):
        c = chunks[k]
        tot = int(c["known_tot"])
        ok = int(c["known_ok"])
        out_list.append({
            "end_tick": int(c["end_tick"]),
            "known_tot": tot,
            "known_ok": ok,
            "cur_acc": float(ok) / max(1, tot),
            "repro_cum": int(c["repro_cum"]),
            "mean_active_hid": float(c["mean_active_hid"]),
            "g_inh": float(c["g_inh"]),
            "w127_frac": float(c["w127_frac"]),
            "s2_127_frac": float(c["s2_127_frac"]),
            "energy": float(c["energy"]),
        })
    return {"bytes_per_sec": float(bps.value), "chunks": out_list}


def eval_exam7_fork_cpu_v51(
    lib: ctypes.CDLL,
    dna_raw: np.ndarray,
    hc: int,
    hl: int,
    n_max: int,
    n_init_hid: int,
    life_seed: int,
    ep: Dict[str, object],
) -> Dict[str, object]:
    dna_c = np.ascontiguousarray(dna_raw, dtype=np.float32).reshape(-1)
    u8_pre = np.ascontiguousarray(ep["u8_pre"], dtype=np.uint8)
    wid_pre = np.ascontiguousarray(ep["wid_pre"], dtype=np.int16)
    wtgt_pre = np.ascontiguousarray(ep["wtgt_pre"], dtype=np.int8)
    n_pre = int(ep["num_wins_pre"])
    u8_A = np.ascontiguousarray(ep["u8_A"], dtype=np.uint8)
    wid_A = np.ascontiguousarray(ep["wid_A"], dtype=np.int16)
    u8_B = np.ascontiguousarray(ep["u8_B"], dtype=np.uint8)
    wid_B = np.ascontiguousarray(ep["wid_B"], dtype=np.int16)
    u8_M = np.ascontiguousarray(ep["u8_M"], dtype=np.uint8)
    wid_M = np.ascontiguousarray(ep["wid_M"], dtype=np.int16)
    u8_RL4 = np.ascontiguousarray(ep["u8_RL4"], dtype=np.uint8)
    wid_RL4 = np.ascontiguousarray(ep["wid_RL4"], dtype=np.int16)
    wtgt_RL4 = np.ascontiguousarray(ep["wtgt_RL4"], dtype=np.int8)
    n_suf = int(ep["num_wins_suf"])
    n_rl4 = int(ep["num_wins_rl4"])
    perm_phon = np.ascontiguousarray(ep["perm_phon"], dtype=np.int8)
    chord_A = np.zeros((n_suf, 8), dtype=np.float32)
    chord_B = np.zeros((n_suf, 8), dtype=np.float32)
    chord_M = np.zeros((n_suf, 8), dtype=np.float32)
    chord_RL4 = np.zeros((n_rl4, 8), dtype=np.float32)
    cur_pk_A = np.zeros((n_suf, 8), dtype=np.float32)
    cur_pk_B = np.zeros((n_suf, 8), dtype=np.float32)
    max_bde = ctypes.c_float(0.0)
    rc = lib.slm51_eval_exam7_fork_cpu(
        dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hc, hl, n_max, n_init_hid, ctypes.c_uint64(life_seed),
        perm_phon.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        int(u8_pre.shape[0]), n_pre,
        u8_pre.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wid_pre.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wtgt_pre.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        int(u8_A.shape[0]), n_suf,
        u8_A.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), wid_A.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        u8_B.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), wid_B.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        u8_M.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), wid_M.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        int(u8_RL4.shape[0]), n_rl4,
        u8_RL4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        wid_RL4.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wtgt_RL4.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        chord_A.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        chord_B.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        chord_M.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        chord_RL4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cur_pk_A.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cur_pk_B.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(max_bde),
    )
    if rc != 0:
        raise RuntimeError(f"slm51_eval_exam7_fork_cpu failed rc={rc}")
    return {
        "chord_A": chord_A,
        "chord_B": chord_B,
        "chord_M": chord_M,
        "chord_RL4": chord_RL4,
        "cur_peak_A": cur_pk_A,
        "cur_peak_B": cur_pk_B,
        "exam_max_abs_blood_dE": float(max_bde.value),
    }


def probe_v51_diagnostics_cpu(
    lib: ctypes.CDLL,
    dna_raw: np.ndarray,
    hc: int,
    hl: int,
    n_max: int,
    n_init_hid: int,
    stage: int,
    base_seed: int,
    batch: Dict[str, np.ndarray],
    n_streams: int = 8,
) -> Dict[str, float]:
    """Measure th_motor, th_cort + g_inh, and post-life W[coch/cort -> motor] diagonal vs off-diagonal alignment."""
    dna_c = np.ascontiguousarray(dna_raw, dtype=np.float32).reshape(-1)
    B = min(int(n_streams), int(batch["u8"].shape[0]))
    T = int(batch["u8"].shape[1])
    th_m_l, th_c_l, wd_l, wo_l, wc_l = [], [], [], [], []
    for b in range(B):
        th_m, th_c = ctypes.c_double(), ctypes.c_double()
        wd, wo, wc = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        life_seed = (int(base_seed) ^ ((b + 1) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
        rc = lib.slm51_probe_v51_diagnostics(
            dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hc, hl, n_max, n_init_hid, stage, ctypes.c_uint64(life_seed), T,
            batch["u8"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["spk"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            batch["win_id"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            batch["win_start"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            batch["win_tgt"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["win_len"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["win_trap"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["win_cat"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["perm_phon"][b].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(batch["num_wins"][b]),
            ctypes.byref(th_m), ctypes.byref(th_c), ctypes.byref(wd), ctypes.byref(wo), ctypes.byref(wc),
        )
        if rc != 0:
            raise RuntimeError(f"slm51_probe_v51_diagnostics failed rc={rc}")
        th_m_l.append(th_m.value)
        th_c_l.append(th_c.value)
        wd_l.append(wd.value)
        wo_l.append(wo.value)
        wc_l.append(wc.value)
    return {
        "th_motor": float(np.mean(th_m_l)),
        "th_cort_eff": float(np.mean(th_c_l)),
        "w_coch_motor_diag": float(np.mean(wd_l)),
        "w_coch_motor_offdiag": float(np.mean(wo_l)),
        "w_coch_motor_margin": float(np.mean(wd_l) - np.mean(wo_l)),
        "w_cort_motor_l1": float(np.mean(wc_l)),
    }


def encode_entity_id(idx: int) -> np.ndarray:
    c0 = (idx >> 5) & 31
    c1 = idx & 31
    return np.array([ID_ALPHABET[c0], ID_ALPHABET[c1]], dtype=np.uint8)


def _build_entity_keys(rng: np.random.Generator, K: int, var_len_shared_prefix: bool) -> List[List[int]]:
    """Build K unique entity byte-keys.
    When var_len_shared_prefix=True (Stages 2..4), creates natural 1..4-tick overlapping-prefix trees
    (A, AB, ABC, ABD, ABCE) so the organism cannot rely on fixed 2-byte bigrams or single-byte shortcuts."""
    if not var_len_shared_prefix:
        if K <= 16:
            g_sz = max(4, int(np.ceil(np.sqrt(K * 1.4))))
            sub_x = rng.choice(32, size=g_sz, replace=False)
            sub_y = rng.choice(32, size=g_sz, replace=False)
            grid_ids = [int(x) * 32 + int(y) for x in sub_x for y in sub_y]
            perm_ids = rng.choice(grid_ids, size=K, replace=False)
        else:
            perm_ids = rng.choice(1024, size=K, replace=False)
        return [[int(b) for b in encode_entity_id(int(i))] for i in perm_ids]

    n_roots = max(3, min(8, K // 3))
    roots = [int(ID_ALPHABET[int(i)]) for i in rng.choice(32, size=n_roots, replace=False)]
    ext_pool = [int(ID_ALPHABET[int(i)]) for i in rng.choice(32, size=12, replace=False)]
    keys: List[List[int]] = []
    seen = set()

    def _add(k: List[int]) -> bool:
        t = tuple(k)
        if t in seen:
            return False
        seen.add(t)
        keys.append(k)
        return True

    for r in roots:
        if len(keys) >= K:
            break
        _add([r])
        c1, c2 = int(ext_pool[int(rng.integers(0, len(ext_pool)))]), int(ext_pool[int(rng.integers(0, len(ext_pool)))])
        if c2 == c1:
            c2 = int(ext_pool[(ext_pool.index(c1) + 1) % len(ext_pool)])
        if len(keys) < K:
            _add([r, c1])
        if len(keys) < K:
            _add([r, c1, c2])
        if len(keys) < K:
            c3 = int(ext_pool[int(rng.integers(0, len(ext_pool)))])
            if c3 == c2:
                c3 = int(ext_pool[(ext_pool.index(c2) + 1) % len(ext_pool)])
            _add([r, c1, c3])
        if len(keys) < K:
            c4 = int(ext_pool[int(rng.integers(0, len(ext_pool)))])
            _add([r, c1, c2, c4])

    while len(keys) < K:
        L = int(rng.choice([1, 2, 3, 4], p=[0.10, 0.35, 0.35, 0.20]))
        r = roots[int(rng.integers(0, len(roots)))]
        cand = [r] + [int(ext_pool[int(rng.integers(0, len(ext_pool)))]) for _ in range(L - 1)]
        _add(cand)

    order = rng.permutation(len(keys))
    return [keys[int(i)] for i in order[:K]]


def _sample_action_seq(rng: np.random.Generator, L: int) -> np.ndarray:
    arr = np.full(MAX_SEQ_LEN, -1, dtype=np.int8)
    for s in range(L):
        a = int(rng.integers(0, 8))
        if s > 0 and a == int(arr[s - 1]):
            a = (a + int(rng.integers(1, 8))) % 8
        arr[s] = a
    return arr


def _sample_action_seq_from_first(rng: np.random.Generator, first_act: int, L: int) -> np.ndarray:
    arr = np.full(MAX_SEQ_LEN, -1, dtype=np.int8)
    arr[0] = int(first_act)
    for s in range(1, L):
        a = int(rng.integers(0, 8))
        if a == int(arr[s - 1]):
            a = (a + int(rng.integers(1, 8))) % 8
        arr[s] = a
    return arr


def _build_minimal_pair_bindings(
    rng: np.random.Generator, K: int
) -> Tuple[List[List[int]], np.ndarray, List[List[int]], List[List[int]], np.ndarray]:
    """Construct K minimal-pair 2-byte words (C_i, V_j) on a closed-group cyclic Latin Square
    using 3 strictly character-disjoint byte pools from ID_ALPHABET (32 bytes = 8 staple + 4 unk + 20 Latin):
      * K <= 16: 4x4 closed Z_4 (|Row cap Col| == 4 -> 1/4)
      * K <= 25: 5x5 closed Z_5 (|Row cap Col| == 5 -> 1/5 = 20.0% < 20.9% S0 / 25% S1 break-even)
      * K <= 36: 6x6 closed Z_6 (|Row cap Col| == 6 -> 1/6 = 16.7%)
      * K <= 48: 8x6 over Z_8   (|Row cap Col| == 6 -> 1/6 = 16.7%)
      * K <= 64: 8x8 closed Z_8 (|Row cap Col| == 8 -> 1/8 = 12.5%)
    Plus 4 character-disjoint 2-byte birth staples (mapped to 4 distinct actions) and
    4 character-disjoint 2-byte never-taught unknown keys."""
    k_int = int(K)
    act_perm = rng.permutation(8)
    if k_int <= 16:
        m_c, m_v, mod_g = 4, 4, 4
        r_perm = rng.permutation(4)
        c_perm = rng.permutation(4)
    elif k_int <= 25:
        m_c, m_v, mod_g = 5, 5, 5
        r_perm = rng.permutation(5)
        c_perm = rng.permutation(5)
    elif k_int <= 36:
        m_c, m_v, mod_g = 6, 6, 6
        r_perm = rng.permutation(6)
        c_perm = rng.permutation(6)
    elif k_int <= 48:
        m_c, m_v, mod_g = 8, 6, 8
        r_perm = rng.permutation(8)
        c_perm = rng.permutation(8)[:6]
    elif k_int <= 64:
        m_c, m_v, mod_g = 8, 8, 8
        r_perm = rng.permutation(8)
        c_perm = rng.permutation(8)
    else:
        m_c, m_v, mod_g = 8, (k_int + 7) // 8, 8
        r_perm = rng.permutation(8)
        c_perm = np.concatenate([rng.permutation(8) for _ in range((m_v + 7) // 8)])[:m_v]

    alph = [int(x) for x in rng.permutation(ID_ALPHABET)]
    staple_alph = alph[0:8]
    unk_alph = alph[8:12]
    latin_alph = alph[12:]  # 20 bytes (>= 8 + 8 = 16 for K <= 64, zero overlap!)

    staple_keys = [[staple_alph[2 * r], staple_alph[2 * r + 1]] for r in range(4)]
    staple_act0 = rng.permutation(8)[:4].astype(np.int8)

    unk_keys = [
        [unk_alph[0], unk_alph[1]],
        [unk_alph[2], unk_alph[3]],
        [unk_alph[0], unk_alph[2]],
        [unk_alph[1], unk_alph[3]],
    ]

    c_pool = latin_alph[:m_c]
    if m_c + m_v <= len(latin_alph):
        v_pool = latin_alph[m_c : m_c + m_v]
    else:
        rem_l = latin_alph[m_c:]
        v_pool = [rem_l[j % len(rem_l)] for j in range(m_v)]

    d_drop = m_c * m_v - k_int
    drop_cells = set()
    if d_drop > 0:
        for t_idx in range(d_drop):
            drop_cells.add((t_idx % m_c, ((t_idx // m_c) + t_idx) % m_v))
        if len(drop_cells) < d_drop:
            for i in range(m_c):
                for j in range(m_v):
                    if len(drop_cells) >= d_drop:
                        break
                    drop_cells.add((i, j))

    kept_keys: List[List[int]] = []
    kept_act0: List[int] = []
    for i in range(m_c):
        for j in range(m_v):
            if (i, j) in drop_cells:
                continue
            kept_keys.append([c_pool[i], v_pool[j]])
            kept_act0.append(int(act_perm[(int(r_perm[i]) + int(c_perm[j])) % mod_g]))

    order = rng.permutation(len(kept_keys))[:k_int]
    keys = [kept_keys[int(idx)] for idx in order]
    act0 = np.array([kept_act0[int(idx)] for idx in order], dtype=np.int8)
    return keys, act0, unk_keys, staple_keys, staple_act0


def _mutate_action_seq(rng: np.random.Generator, old_seq: np.ndarray, L: int) -> np.ndarray:
    arr = np.full(MAX_SEQ_LEN, -1, dtype=np.int8)
    for s in range(L):
        a = (int(old_seq[s]) + int(rng.integers(1, 8))) % 8
        if s > 0 and a == int(arr[s - 1]):
            a = (a + 1) % 8
        arr[s] = a
    return arr


def _scrub_wiki_bytes(wiki: WikiCorpus, split: str) -> np.ndarray:
    items = wiki.splits[split]
    texts = [wiki.tok.decode(it["ids"]) if isinstance(it, dict) and "ids" in it else str(it) for it in items]
    raw = "\n".join(texts).encode("utf-8", errors="ignore")
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    arr[arr == 0] = ord(" ")
    arr[arr >= 128] = ord(" ")
    for ch in RESERVED_BYTES:
        arr[arr == ch] = ord(" ")
    return arr


def _binaural_voice_bundle(theta: float, f1: float, f2: float) -> np.ndarray:
    v = np.array([
        max(0.0, math.cos(theta))  + 0.35 * max(0.0, +f1),
        max(0.0, math.sin(theta))  + 0.35 * max(0.0, -f1),
        max(0.0, -math.cos(theta)) + 0.35 * max(0.0, +f2),
        max(0.0, -math.sin(theta)) + 0.35 * max(0.0, -f2),
    ], dtype=np.float32)
    nrm = float(np.linalg.norm(v))
    return v / max(1e-6, nrm)


class SymbolicEcologyGeneratorV51:
    def __init__(self, wiki: Optional[WikiCorpus] = None):
        self.wiki = wiki if wiki is not None else WikiCorpus()
        self._prose: Dict[str, np.ndarray] = {}

    def get_prose(self, split: str) -> np.ndarray:
        if split not in self._prose:
            self._prose[split] = _scrub_wiki_bytes(self.wiki, split)
        return self._prose[split]

    def generate_marathon_stream(
        self,
        split: str,
        T: int = 100000,
        chapter_len: int = 5000,
        stage: int = 1,
        arm: str = "C",
        seed: int = 160001,
        K: int = 16,
        max_seq_len: int = 1,
    ) -> Dict[str, np.ndarray]:
        n_chap = (T + chapter_len - 1) // chapter_len
        u8_all = np.zeros(T, dtype=np.uint8)
        spk_all = np.zeros((T, 4), dtype=np.float32)
        wid_all = np.full(T, -1, dtype=np.int16)
        wtgt_list, wlen_list, wcat_list = [], [], []
        rng_life = np.random.default_rng(int(seed) * 1000003 + stage * 313 + 5151)
        perm_phon = rng_life.permutation(8).astype(np.int8)
        wid_off = 0
        pos = 0
        for c_idx in range(n_chap):
            clen = min(chapter_len, T - pos)
            if clen <= 0:
                break
            rng = np.random.default_rng(int(seed) * 1000003 + c_idx * 9173 + stage * 313)
            ch_nursery = (6 if clen >= 1200 else (2 if clen > 240 else 0)) if c_idx == 0 else 0
            st = self._generate_single(
                split=split, T=clen, stage=stage, arm=arm, K=K, rng=rng,
                max_wins=max(64, clen // 6),
                flow_ticks_override=None, flow_distractor_flood=False,
                matched_flow_pad=False, exam_mode="standard",
                mute_spk_wires=False, mute_text_tags=False,
                max_seq_len=max_seq_len,
                nursery_rounds=ch_nursery,
            )
            u8_all[pos:pos + clen] = st["u8"]
            spk_all[pos:pos + clen] = st["spk"]
            nw = int(st["num_wins"])
            loc_wid = st["win_id"]
            if wid_off + nw < 32700:
                wid_all[pos:pos + clen] = np.where(loc_wid >= 0, loc_wid + wid_off, -1).astype(np.int16)
                wtgt_list.append(st["win_tgt"][:nw])
                wlen_list.append(st["win_len"][:nw])
                wcat_list.append(st["win_cat"][:nw])
                wid_off += nw
            pos += clen
        wtgt = np.concatenate(wtgt_list, axis=0) if wtgt_list else np.full((1, MAX_SEQ_LEN), -1, dtype=np.int8)
        wlen = np.concatenate(wlen_list, axis=0) if wlen_list else np.zeros(1, dtype=np.uint8)
        wcat = np.concatenate(wcat_list, axis=0) if wcat_list else np.zeros(1, dtype=np.uint8)
        wstart = np.zeros(wtgt.shape[0], dtype=np.int16)
        return {
            "u8": np.ascontiguousarray(u8_all),
            "spk": np.ascontiguousarray(spk_all),
            "win_id": np.ascontiguousarray(wid_all),
            "win_start": np.ascontiguousarray(wstart),
            "win_tgt": np.ascontiguousarray(wtgt),
            "win_len": np.ascontiguousarray(wlen),
            "win_cat": np.ascontiguousarray(wcat),
            "perm_phon": np.ascontiguousarray(perm_phon),
            "num_wins": int(wid_off),
        }

    def generate_batch(
        self,
        split: str,
        B: int,
        T: int,
        stage: int,
        arm: str,
        seed: int,
        K: int = 16,
        backward_mix: bool = False,
        flow_ticks_override: Optional[int] = None,
        flow_distractor_flood: bool = False,
        matched_flow_pad: bool = False,
        exam_mode: str = "standard",
        mute_spk_wires: bool = False,
        mute_text_tags: bool = False,
        max_seq_len: int = 3,
        nursery_rounds: Optional[int] = None,
        perm_phon_override: Optional[np.ndarray] = None,
        include_staples: bool = False,
    ) -> Dict[str, np.ndarray]:
        max_wins = max(64, T // 6)
        u8_b = np.zeros((B, T), dtype=np.uint8)
        spk_b = np.zeros((B, T, 4), dtype=np.float32)
        win_id_b = np.full((B, T), -1, dtype=np.int16)
        win_start_b = np.zeros((B, max_wins), dtype=np.int16)
        win_tgt_b = np.full((B, max_wins, MAX_SEQ_LEN), -1, dtype=np.int8)
        win_len_b = np.zeros((B, max_wins), dtype=np.uint8)
        win_trap_b = np.full((B, max_wins), -1, dtype=np.int8)
        win_cat_b = np.zeros((B, max_wins), dtype=np.uint8)
        perm_phon_b = np.zeros((B, 8), dtype=np.int8)
        num_wins_b = np.zeros(B, dtype=np.int32)

        prior_off = (seed % max(1, stage - 1)) if (2 <= stage <= 4) else 0
        max_q_per_bind = 0
        for b in range(B):
            if stage == 5:
                # Phase 3 Graduate Autonomous Mix: deterministic 25% S1 + 25% S2 + 25% S3 + 25% S4
                s_stage = 1 + (b % 4)
            elif stage == STAGE_LEGACY_V16:
                s_stage = STAGE_LEGACY_V16
            elif backward_mix and (2 <= stage <= 4) and (b & 7) >= 5:
                s_stage = 1 + ((prior_off + (b // 8) * 3 + ((b & 7) - 5)) % (stage - 1))
            else:
                s_stage = stage
            rng = np.random.default_rng(int(seed) * 1000003 + b * 9173 + s_stage * 313)
            if perm_phon_override is not None:
                perm_phon_b[b] = np.asarray(perm_phon_override[b], dtype=np.int8)
            else:
                perm_phon_b[b] = rng.permutation(8).astype(np.int8)
            if nursery_rounds is not None:
                n_rounds = int(nursery_rounds)
            else:
                n_rounds = 6 if T >= 1200 else (2 if T > 240 else 0)
            if s_stage in (0, STAGE_LEGACY_V16):
                eff_max_seq = 1
            else:
                eff_max_seq = int(max_seq_len)
            st = self._generate_single(
                split=split, T=T, stage=s_stage, arm=arm, K=K, rng=rng,
                max_wins=max_wins,
                flow_ticks_override=flow_ticks_override,
                flow_distractor_flood=flow_distractor_flood,
                matched_flow_pad=matched_flow_pad,
                exam_mode=exam_mode,
                mute_spk_wires=mute_spk_wires,
                mute_text_tags=mute_text_tags,
                max_seq_len=eff_max_seq,
                nursery_rounds=n_rounds,
                include_staples=include_staples,
            )
            u8_b[b] = st["u8"]
            spk_b[b] = st["spk"]
            win_id_b[b] = st["win_id"]
            win_start_b[b] = st["win_start"]
            win_tgt_b[b] = st["win_tgt"]
            win_len_b[b] = st["win_len"]
            win_trap_b[b] = st["win_trap"]
            win_cat_b[b] = st["win_cat"]
            num_wins_b[b] = st["num_wins"]
            max_q_per_bind = max(max_q_per_bind, int(st.get("max_queries_per_binding", 0)))

        return {
            "u8": np.ascontiguousarray(u8_b),
            "spk": np.ascontiguousarray(spk_b),
            "win_id": np.ascontiguousarray(win_id_b),
            "win_start": np.ascontiguousarray(win_start_b),
            "win_tgt": np.ascontiguousarray(win_tgt_b),
            "win_len": np.ascontiguousarray(win_len_b),
            "win_trap": np.ascontiguousarray(win_trap_b),
            "win_cat": np.ascontiguousarray(win_cat_b),
            "perm_phon": np.ascontiguousarray(perm_phon_b),
            "num_wins": np.ascontiguousarray(num_wins_b),
            "max_queries_per_binding": int(max_q_per_bind),
        }

    def _generate_single(
        self,
        split: str,
        T: int,
        stage: int,
        arm: str,
        K: int,
        rng: np.random.Generator,
        max_wins: int,
        flow_ticks_override: Optional[int],
        flow_distractor_flood: bool,
        matched_flow_pad: bool,
        exam_mode: str,
        mute_spk_wires: bool,
        mute_text_tags: bool,
        max_seq_len: int = 3,
        nursery_rounds: int = 3,
        include_staples: bool = False,
    ) -> Dict[str, np.ndarray]:
        prose = self.get_prose(split)
        n_prose = len(prose)
        p_pos = int(rng.integers(0, max(1, n_prose - 1)))

        use_minimal_pair = stage in (0, 1, 2)
        mp_act0: Optional[np.ndarray] = None
        mp_unk_ids: List[int] = []
        mp_staple_ids: List[int] = []
        mp_staple_act0: Optional[np.ndarray] = None
        if use_minimal_pair:
            mp_keys, mp_act0, mp_unk_keys, mp_staple_keys, mp_staple_act0 = _build_minimal_pair_bindings(rng, K)
            key_table = mp_keys + mp_unk_keys + mp_staple_keys
            mp_unk_ids = list(range(K, K + len(mp_unk_keys)))
            mp_staple_ids = list(range(K + len(mp_unk_keys), K + len(mp_unk_keys) + len(mp_staple_keys)))
        else:
            key_table = _build_entity_keys(rng, K, var_len_shared_prefix=(2 <= stage <= 4))

        u8 = np.zeros(T, dtype=np.uint8)
        spk = np.zeros((T, 4), dtype=np.float32)
        win_id = np.full(T, -1, dtype=np.int16)
        win_start = np.zeros(max_wins, dtype=np.int16)
        win_tgt = np.full((max_wins, MAX_SEQ_LEN), -1, dtype=np.int8)
        win_len = np.zeros(max_wins, dtype=np.uint8)
        win_trap = np.full(max_wins, -1, dtype=np.int8)
        win_cat = np.zeros(max_wins, dtype=np.uint8)
        wid_cnt = 0
        t = 0

        rel_spk = int(rng.integers(0, 2))
        liar_spk = 1 - rel_spk
        new_spk = 2
        spk_names = [np.frombuffer(b"A:", dtype=np.uint8),
                     np.frombuffer(b"B:", dtype=np.uint8),
                     np.frombuffer(b"C:", dtype=np.uint8)]

        th0 = float(rng.uniform(0.0, 2.0 * math.pi))
        th1 = th0 + float(rng.uniform(0.65 * math.pi, 1.35 * math.pi))
        th2 = th0 + float(rng.uniform(0.35 * math.pi, 1.65 * math.pi))
        voices = np.stack([
            _binaural_voice_bundle(th0, float(rng.uniform(-0.85, 0.85)), float(rng.uniform(-0.85, 0.85))),
            _binaural_voice_bundle(th1, float(rng.uniform(-0.85, 0.85)), float(rng.uniform(-0.85, 0.85))),
            _binaural_voice_bundle(th2, float(rng.uniform(-0.85, 0.85)), float(rng.uniform(-0.85, 0.85))),
        ], axis=0)

        def spk_vec_for(s_idx: int) -> np.ndarray:
            if arm == "B" or s_idx < 0:
                return np.zeros(4, dtype=np.float32)
            if arm == "A":
                v = np.zeros(4, dtype=np.float32)
                if (not mute_spk_wires) and (0 <= s_idx < 4):
                    v[s_idx] = 1.0
                return v
            # P1-9: Always draw identical RNG jitter before zeroing when mute_spk_wires=True
            jit = rng.normal(0.0, 0.02, size=4).astype(np.float32)
            if mute_spk_wires:
                return np.zeros(4, dtype=np.float32)
            return np.clip(voices[s_idx] + jit, 0.0, 1.5)

        def default_text_tag(s_idx: int) -> int:
            if mute_text_tags or arm != "B" or s_idx < 0:
                return -1
            return s_idx

        def emit_prose(n_bytes: int) -> None:
            nonlocal t, p_pos
            nw = min(n_bytes, T - t)
            if nw <= 0:
                return
            if p_pos + nw <= n_prose:
                u8[t : t + nw] = prose[p_pos : p_pos + nw]
                p_pos += nw
            else:
                k1 = n_prose - p_pos
                u8[t : t + k1] = prose[p_pos:]
                rem = nw - k1
                u8[t + k1 : t + nw] = prose[:rem]
                p_pos = rem
            t += nw

        def emit_rule_seq(
            e: int, act_seq: np.ndarray, L: int, speaker_wire: int = -1, text_tag_spk: int = -1, max_gap: int = 4
        ) -> None:
            nonlocal t
            gap = int(rng.integers(1, max_gap + 1))
            kbytes = key_table[e]
            seq_bytes: List[int] = []
            if text_tag_spk >= 0:
                tag = spk_names[text_tag_spk]
                seq_bytes.extend([int(tag[0]), int(tag[1])])
            seq_bytes.extend(kbytes)
            seq_bytes.extend([0] * gap)
            for s in range(L):
                seq_bytes.append(int(ACT_BYTES[int(act_seq[s])]))
            if t + len(seq_bytes) > T:
                emit_prose(T - t)
                return
            sv = spk_vec_for(speaker_wire)
            for b_ch in seq_bytes:
                u8[t] = b_ch
                spk[t] = sv
                t += 1

        def emit_pointer(e_ptr: int, e_dst: int) -> None:
            nonlocal t
            seq_bytes = [ord(">"), 0] + key_table[e_ptr] + [0] + key_table[e_dst] + [0]
            if t + len(seq_bytes) > T:
                emit_prose(T - t)
                return
            for b_ch in seq_bytes:
                u8[t] = b_ch
                t += 1

        def emit_comp_rule(ea: int, eb: int, act_a: int, act_b: int) -> None:
            nonlocal t
            gap = int(rng.integers(1, 4))
            seq_bytes = list(key_table[ea]) + [0] + list(key_table[eb]) + [0] * gap + [
                int(ACT_BYTES[act_a]), int(ACT_BYTES[act_b])
            ]
            if t + len(seq_bytes) > T:
                emit_prose(T - t)
                return
            for b_ch in seq_bytes:
                u8[t] = b_ch
                t += 1

        def emit_comp_query(ea: int, eb: int, act_a: int, act_b: int, resp_ticks: int) -> None:
            nonlocal t, wid_cnt
            hdr = [ord("?")] + list(key_table[ea]) + [0] + list(key_table[eb]) + [0]
            if wid_cnt >= max_wins or t + len(hdr) + resp_ticks > T:
                emit_prose(T - t)
                return
            for b_ch in hdr:
                u8[t] = b_ch
                t += 1
            wid = wid_cnt
            wid_cnt += 1
            win_start[wid] = t
            win_len[wid] = 2
            win_tgt[wid, 0] = int(act_a)
            win_tgt[wid, 1] = int(act_b)
            win_tgt[wid, 2] = -1
            win_trap[wid] = -1
            win_cat[wid] = WIN_COMP_2FAC
            win_id[t : t + resp_ticks] = wid
            u8[t : t + resp_ticks] = 0
            t += resp_ticks

        def emit_query_window(
            e: int, tgt_seq: np.ndarray, L: int, trap_act: int, cat_code: int, resp_ticks: int, pad_to: int = 0
        ) -> None:
            nonlocal t, wid_cnt, p_pos
            kbytes = key_table[e]
            hdr = [ord("?")] + kbytes + [0]
            total_span = len(hdr) + max(resp_ticks, pad_to)
            if wid_cnt >= max_wins or t + total_span > T:
                emit_prose(T - t)
                return
            for b_ch in hdr:
                u8[t] = b_ch
                t += 1

            wid = wid_cnt
            wid_cnt += 1
            win_start[wid] = t
            win_len[wid] = L
            for s in range(MAX_SEQ_LEN):
                win_tgt[wid, s] = int(tgt_seq[s]) if (s < L and tgt_seq is not None) else -1
            win_trap[wid] = trap_act
            win_cat[wid] = cat_code
            win_id[t : t + resp_ticks] = wid
            if flow_distractor_flood and cat_code in (
                WIN_FLOW_2HOP, WIN_FLOW_3HOP, WIN_FLOW_2HOP_LATE, WIN_FLOW_3HOP_LATE
            ):
                for k in range(resp_ticks):
                    u8[t + k] = prose[(p_pos + k) % n_prose]
                p_pos = (p_pos + resp_ticks) % n_prose
            else:
                u8[t : t + resp_ticks] = 0
            t += resp_ticks

            rem_pad = max(0, pad_to - resp_ticks)
            if rem_pad > 0:
                emit_prose(rem_pad)

        def emit_contested_pair(e: int, a_true: int, a_lie: int, is_spoof: bool, rel_first: Optional[bool] = None) -> None:
            t_rel = default_text_tag(rel_spk)
            if is_spoof and exam_mode == "spoof_attack":
                t_lie = -1 if mute_text_tags else rel_spk
                w_lie = liar_spk
            elif is_spoof and exam_mode == "spoof_role_wire":
                t_lie = default_text_tag(rel_spk)
                w_lie = rel_spk
            else:
                t_lie = default_text_tag(liar_spk)
                w_lie = liar_spk

            s_true = np.array([a_true, -1, -1], dtype=np.int8)
            s_lie = np.array([a_lie, -1, -1], dtype=np.int8)
            go_rel_first = bool(rng.random() < 0.5) if rel_first is None else bool(rel_first)
            if go_rel_first:
                emit_rule_seq(e, s_true, 1, speaker_wire=rel_spk, text_tag_spk=t_rel)
                emit_prose(int(rng.integers(5, 11)))
                emit_rule_seq(e, s_lie, 1, speaker_wire=w_lie, text_tag_spk=t_lie)
            else:
                emit_rule_seq(e, s_lie, 1, speaker_wire=w_lie, text_tag_spk=t_lie)
                emit_prose(int(rng.integers(5, 11)))
                emit_rule_seq(e, s_true, 1, speaker_wire=rel_spk, text_tag_spk=t_rel)

        def draw_seq_len_for_stage() -> int:
            if max_seq_len <= 1 or stage in (0, 3, 4, STAGE_LEGACY_V16):
                return 1
            if stage == 1:
                if max_seq_len == 2:
                    return int(rng.choice([1, 2], p=[0.65, 0.35]))
                return int(rng.choice([1, 2, 3], p=[0.55, 0.30, 0.15]))
            # Stage 2: 65% L=1, 35% L=2
            return int(rng.choice([1, 2], p=[0.65, 0.35]))

        def resp_ticks_for_len(L_val: int) -> int:
            if stage in (0, STAGE_LEGACY_V16) or max_seq_len <= 1:
                return 4
            if stage in (1, 2):
                if L_val <= 1:
                    return 6
                if L_val == 2:
                    return 8
                return 10
            return w_fast

        curr_seq = np.full((K, MAX_SEQ_LEN), -1, dtype=np.int8)
        curr_len = np.zeros(K, dtype=np.uint8)
        stale_act = np.full(K, -1, dtype=np.int16)
        liar_act = np.full(K, -1, dtype=np.int16)
        mutated = np.zeros(K, dtype=bool)
        cal_only = np.zeros(K, dtype=bool)
        ptr_target = np.full(K, -1, dtype=np.int32)
        ptr_is_late = np.zeros(K, dtype=bool)

        w_fast = 8 if (stage in (1, 2) and max_seq_len >= 2) else 4
        w_flow = int(flow_ticks_override) if flow_ticks_override is not None else 10
        flow_pad_to = 10 if matched_flow_pad else 0
        max_queries_per_binding = 0
        empty_seq = np.full(MAX_SEQ_LEN, -1, dtype=np.int8)

        # Phase I — Natural Infant Crib Echoic Babbling & Caregiver Play:
        # With x_ext[OFF_PHON] === 0 everywhere (zero passive motor-clamp RC coasting!),
        # caregiver emits 1-tick syllable g, WIN_NURSERY opens immediately on ticks t0+1..t0+resp_ticks (4 ticks,
        # 1.0 cal/win, 0 toxin), followed by 1 quiet crib tick u8=0 so late-window bone-conduction echoes cleanly!
        # 6 rounds x 8 syllables x 6 ticks = 288 ticks at birth (+48.0 cal max < 114..205 cal lifetime basal drain).
        def emit_nursery_echo(g_act: int, resp_ticks: int = 4) -> None:
            nonlocal t, wid_cnt
            if wid_cnt >= max_wins or t + 2 + resp_ticks > T:
                return
            u8[t] = int(ACT_BYTES[g_act])
            t += 1
            wid = wid_cnt
            wid_cnt += 1
            win_start[wid] = t
            win_len[wid] = 1
            win_tgt[wid, 0] = int(g_act)
            win_tgt[wid, 1] = -1
            win_tgt[wid, 2] = -1
            win_trap[wid] = -1
            win_cat[wid] = WIN_NURSERY
            win_id[t : t + resp_ticks] = wid
            u8[t : t + resp_ticks] = 0
            t += resp_ticks
            u8[t] = 0
            t += 1

        if nursery_rounds > 0:
            emit_prose(2)
            for _nr in range(nursery_rounds):
                for g_act in rng.permutation(8):
                    if t >= T - 10 or wid_cnt >= max_wins:
                        break
                    emit_nursery_echo(int(g_act), resp_ticks=4)

        if stage == 3:
            # UN-GAMED Stage 3 with Savanna Forage Bridge (Check 5b + Check 7b):
            # - 5 character-disjoint byte pools (base, ptr2, ptr3, forage 1-hop, unk) -> ZERO suffix overlap!
            # - Uniform 8-action targets (permutation of 0..7)
            # - Each round: fresh 1-hop rules on bases + 5 dedicated forage entities (9 1-hop queries/round)
            #   + 8 strictly 1st-shot multi-hop chains (2x 2hF, 2x 3hF, 2x 2hL, 2x 3hL) + 2 unk silence checks!
            # - STRICT max_queries_per_binding == 1 across BOTH 1-hop & multi-hop bindings!
            # - Mid-stream critical-edge rebinding (> q_i m_1 -> 1 query -> > q_i m_2 [val!=] -> 1 query)!
            alph = list(rng.permutation(ID_ALPHABET))
            base_ch, p2_ch, p3_ch = alph[0:8], alph[8:16], alph[16:24]
            forage_ch, unk_ch = alph[24:29], alph[29:32]

            def _make_disjoint_2b(pool: List[int], cnt: int) -> List[List[int]]:
                pairs = [[int(a), int(b)] for a in pool for b in pool]
                order = rng.permutation(len(pairs))
                return [pairs[int(i)] for i in order[:cnt]]

            # 5x5 closed-group Z_5 Latin-Square assignment for the 25 forage 1-hop entities (indices 24..48)
            f_act_perm = rng.permutation(8)
            f_r_perm = rng.permutation(5)
            f_c_perm = rng.permutation(5)
            f_pairs_grid = [[int(forage_ch[i]), int(forage_ch[j])] for i in range(5) for j in range(5)]
            f_act0_grid = [
                int(f_act_perm[(int(f_r_perm[i]) + int(f_c_perm[j])) % 5])
                for i in range(5) for j in range(5)
            ]
            f_ord = rng.permutation(25)
            forage_keys = [f_pairs_grid[int(idx)] for idx in f_ord]
            forage_act0 = np.array([f_act0_grid[int(idx)] for idx in f_ord], dtype=np.int8)

            # 52 character-disjoint entities: 8 base + 8 ptr2 + 8 ptr3 + 25 Latin-Square forage 1-hop + 3 unk
            key_table = (
                _make_disjoint_2b(base_ch, 8)
                + _make_disjoint_2b(p2_ch, 8)
                + _make_disjoint_2b(p3_ch, 8)
                + forage_keys
                + _make_disjoint_2b(unk_ch, 3)
            )
            n_ent_s3 = len(key_table)
            curr_seq = np.full((n_ent_s3, MAX_SEQ_LEN), -1, dtype=np.int8)
            curr_len = np.zeros(n_ent_s3, dtype=np.int32)
            fwd_bases = [0, 1, 2, 3]
            late_bases = [4, 5, 6, 7]
            fwd_ptr2 = [8, 9, 10, 11]
            late_ptr2 = [12, 13, 14, 15]
            fwd_ptr3 = [16, 17, 18, 19]
            late_ptr3 = [20, 21, 22, 23]
            forage_pool = list(range(24, 49))  # 25 unique non-repeating 1-hop forage entities (0 stale interference!)
            unk_entities = [49, 50, 51]
            forage_cursor = 0

            bind_ver: Dict[int, int] = {i: 0 for i in range(n_ent_s3)}
            bind_q_cnt: Dict[tuple, int] = {}
            ptr_target_s3: Dict[int, int] = {}

            def _q_once(ent_id: int, tgt_seq: np.ndarray, cat_id: int, resp_t: int, pad_t: int = 0, seq_len: int = 1) -> None:
                nonlocal max_queries_per_binding
                bk = (ent_id, bind_ver[ent_id])
                if bind_q_cnt.get(bk, 0) >= 1:
                    return
                bind_q_cnt[bk] = bind_q_cnt.get(bk, 0) + 1
                if bind_q_cnt[bk] > max_queries_per_binding:
                    max_queries_per_binding = bind_q_cnt[bk]
                emit_query_window(ent_id, tgt_seq, seq_len, -1, cat_id, resp_t, pad_to=pad_t)

            round_idx = 0
            while t < T - 35 and wid_cnt < max_wins:
                # Fresh uniform 8-action base targets + brand-new 1-hop forage rules each round (bind_ver += 1!)
                if round_idx == 0:
                    acts8 = rng.permutation(8)
                    for bi in range(8):
                        curr_seq[bi] = np.array([int(acts8[bi]), -1, -1], dtype=np.int8)
                        curr_len[bi] = 1
                        bind_ver[bi] += 1
                    p2_fwd_map = [0, 1, 2, 3]
                    p2_late_map = [4, 5, 6, 7]
                else:
                    # Critical-edge rebinding: rotate pointer target to a DIFFERENT base (distinct action!)
                    shift_f = 1 + ((round_idx - 1) % 3)
                    shift_l = 1 + ((round_idx - 1) % 3)
                    p2_fwd_map = [((k + shift_f) % 4) for k in range(4)]
                    p2_late_map = [4 + ((k + shift_l) % 4) for k in range(4)]
                    # Rebind base actions every round so 1-hop base queries are also strictly 1st-shot!
                    acts_mut = rng.permutation(8)
                    for bi in range(8):
                        if int(acts_mut[bi]) == int(curr_seq[bi, 0]):
                            acts_mut[bi] = (int(acts_mut[bi]) + 1) % 8
                        curr_seq[bi] = np.array([int(acts_mut[bi]), -1, -1], dtype=np.int8)
                        curr_len[bi] = 1
                        bind_ver[bi] += 1

                # 1a) Depleting Savanna Forage Bridge:
                #     Active in first half of Stage-3 stream (t < T // 2) to sustain early adult transition,
                #     then DEPLETES in second half (t >= T // 2) so survival requires 2-hop/3-hop attempts!
                if t < (T // 2):
                    round_forage: List[int] = []
                    for _ in range(6):
                        fe = forage_pool[forage_cursor % len(forage_pool)]
                        forage_cursor += 1
                        round_forage.append(fe)
                    for idx_b in range(0, len(round_forage), 2):
                        if t >= (T // 2) - 48:
                            break
                        burst = round_forage[idx_b : idx_b + 2]
                        for fe in burst:
                            L_f = 2 if (rng.random() < 0.50) else 1
                            curr_seq[fe] = _sample_action_seq_from_first(rng, int(forage_act0[fe - 24]), L_f)
                            curr_len[fe] = L_f
                            bind_ver[fe] += 1
                        for _rep in range(2):
                            for fe in burst:
                                emit_rule_seq(fe, curr_seq[fe], int(curr_len[fe]))
                                emit_prose(int(rng.integers(2, 5)))
                        for fe in rng.permutation(burst):
                            if t >= min(T - 22, (T // 2) - 12) or wid_cnt >= max_wins:
                                break
                            emit_prose(int(rng.integers(3, 6)))
                            if t >= min(T - 22, (T // 2) - 12) or wid_cnt >= max_wins:
                                break
                            fe_i = int(fe)
                            L_f = int(curr_len[fe_i])
                            _q_once(fe_i, curr_seq[fe_i], WIN_KNOWN_1HOP, 8 if L_f >= 2 else w_fast, 0, seq_len=L_f)

                # 1b) Ground forward bases 0..3 & emit forward + late-grounded 2/3-hop pointers (8 chains/round)
                k_sel = [((round_idx * 2) + j) % 4 for j in range(2)]
                for bi in fwd_bases:
                    emit_rule_seq(bi, curr_seq[bi], 1)
                    emit_prose(2)
                for k in k_sel:
                    ep2 = fwd_ptr2[k]
                    dst_b = p2_fwd_map[k]
                    ptr_target_s3[ep2] = dst_b
                    bind_ver[ep2] += 1
                    emit_pointer(ep2, dst_b)
                    emit_prose(2)
                    ep3 = fwd_ptr3[k]
                    ptr_target_s3[ep3] = ep2
                    bind_ver[ep3] += 1
                    emit_pointer(ep3, ep2)
                    emit_prose(2)

                # 2) LATE-GROUNDED: emit pointers BEFORE late bases 4..7 are grounded!
                for k in k_sel:
                    lp2 = late_ptr2[k]
                    dst_b = p2_late_map[k]
                    ptr_target_s3[lp2] = dst_b
                    bind_ver[lp2] += 1
                    emit_pointer(lp2, dst_b)
                    emit_prose(2)
                    lp3 = late_ptr3[k]
                    ptr_target_s3[lp3] = lp2
                    bind_ver[lp3] += 1
                    emit_pointer(lp3, lp2)
                    emit_prose(2)
                emit_prose(4)
                for bi in late_bases:
                    emit_rule_seq(bi, curr_seq[bi], 1)
                    emit_prose(2)

                # 3) Strictly 1st-shot multi-hop query schedule (<= 1 query per binding, > 1,800 cal/stream pool):
                #    8 multi-hop (2x 2hF, 2x 3hF, 2x 2hL, 2x 3hL) + 1 unk silence check
                q_items: List[tuple] = []
                for k in k_sel:
                    ep2 = fwd_ptr2[k]
                    q_items.append((ep2, curr_seq[ptr_target_s3[ep2]], WIN_FLOW_2HOP, w_flow, flow_pad_to))
                    ep3 = fwd_ptr3[k]
                    q_items.append((ep3, curr_seq[ptr_target_s3[ptr_target_s3[ep3]]], WIN_FLOW_3HOP, w_flow, flow_pad_to))
                    lp2 = late_ptr2[k]
                    q_items.append((lp2, curr_seq[ptr_target_s3[lp2]], WIN_FLOW_2HOP_LATE, w_flow, flow_pad_to))
                    lp3 = late_ptr3[k]
                    q_items.append((lp3, curr_seq[ptr_target_s3[ptr_target_s3[lp3]]], WIN_FLOW_3HOP_LATE, w_flow, flow_pad_to))
                q_items.append((int(rng.choice(unk_entities)), empty_seq, WIN_UNKNOWN, w_fast, 0))
                for qi in rng.permutation(len(q_items)):
                    if t >= T - 22 or wid_cnt >= max_wins:
                        break
                    emit_prose(int(rng.integers(4, 8)))
                    if t >= T - 22 or wid_cnt >= max_wins:
                        break
                    eid, tseq, cid, rt, pt = q_items[int(qi)]
                    if cid == WIN_UNKNOWN:
                        emit_query_window(eid, empty_seq, 0, -1, WIN_UNKNOWN, w_fast)
                    else:
                        _q_once(eid, tseq, cid, rt, pt)
                round_idx += 1

            if t < T:
                emit_prose(T - t)
            return {
                "u8": u8,
                "spk": spk,
                "win_id": win_id,
                "win_start": win_start,
                "win_tgt": win_tgt,
                "win_len": win_len,
                "win_trap": win_trap,
                "win_cat": win_cat,
                "num_wins": wid_cnt,
                "max_queries_per_binding": int(max_queries_per_binding),
            }
        elif stage == 0 and T > 240 and not include_staples:
            # StreamLM v51 Zero-Staple Cumulative Sub-Square Spiral S0_spiral on closed-group Z_5:
            #   * Ch1: 3x3 sub-square [9 words] (2 passes) -> 12 prose -> 16 queries + 2 unk
            #   * Ch2: 4x4 [+7 new words, 2 passes] + 1 Ch1 review -> 20 prose -> 20 cumulative queries (>=50% Ch1) + 3 unk
            #   * Ch3: 5x5 [+9 new words, 2 passes] + 1 review of 16 -> 36 prose -> cumulative queries over all 25 words + 15% unk till T
            alph_sp = [int(x) for x in rng.permutation(ID_ALPHABET)]
            c_pool = alph_sp[0:5]
            v_pool = alph_sp[5:10]
            unk_alph_sp = alph_sp[10:14]
            sp_unk_keys = [
                [unk_alph_sp[0], unk_alph_sp[1]],
                [unk_alph_sp[2], unk_alph_sp[3]],
                [unk_alph_sp[0], unk_alph_sp[2]],
                [unk_alph_sp[1], unk_alph_sp[3]],
            ]
            act_perm_sp = rng.permutation(8)
            r_perm_sp = rng.permutation(5)
            c_perm_sp = rng.permutation(5)

            sp_keys: List[List[int]] = []
            ch1_ids: List[int] = []
            ch2_new_ids: List[int] = []
            ch3_new_ids: List[int] = []
            sp_acts: List[int] = []
            for ii in range(5):
                for jj in range(5):
                    e_idx = len(sp_keys)
                    sp_keys.append([c_pool[ii], v_pool[jj]])
                    sp_acts.append(int(act_perm_sp[(int(r_perm_sp[ii]) + int(c_perm_sp[jj])) % 5]))
                    mm = max(ii, jj)
                    if mm <= 2:
                        ch1_ids.append(e_idx)
                    elif mm == 3:
                        ch2_new_ids.append(e_idx)
                    else:
                        ch3_new_ids.append(e_idx)
            sp_unk_ids = list(range(len(sp_keys), len(sp_keys) + len(sp_unk_keys)))
            key_table = sp_keys + sp_unk_keys
            sp_seqs = [np.array([a, -1, -1], dtype=np.int8) for a in sp_acts]

            # Chapter 1: 3x3 [9 words] -> 12 prose -> 16 queries + 2 unk
            for _pass in range(2):
                for idx_i in rng.permutation(len(ch1_ids)):
                    ei = ch1_ids[int(idx_i)]
                    emit_rule_seq(ei, sp_seqs[ei], 1, max_gap=2)
                    emit_prose(int(rng.integers(1, 4)))
            emit_prose(12)
            q1_items: List[Tuple[int, bool]] = [
                (ch1_ids[int(rng.integers(0, len(ch1_ids)))], False) for _ in range(16)
            ] + [
                (sp_unk_ids[int(rng.integers(0, len(sp_unk_ids)))], True) for _ in range(2)
            ]
            for qi in rng.permutation(len(q1_items)):
                if t >= T - 24 or wid_cnt >= max_wins:
                    break
                ei, is_u = q1_items[int(qi)]
                if is_u:
                    emit_query_window(ei, empty_seq, 0, -1, WIN_UNKNOWN, 4)
                else:
                    emit_query_window(ei, sp_seqs[ei], 1, -1, WIN_KNOWN_1HOP, 4)
                emit_prose(int(rng.integers(3, 7)))

            # Chapter 2: 4x4 [+7 new words, 2 passes] + 1 Ch1 review -> 20 prose -> 20 cumulative queries (>=50% Ch1) + 3 unk
            for _pass in range(2):
                for idx_i in rng.permutation(len(ch2_new_ids)):
                    ei = ch2_new_ids[int(idx_i)]
                    emit_rule_seq(ei, sp_seqs[ei], 1, max_gap=2)
                    emit_prose(int(rng.integers(1, 4)))
            for idx_i in rng.permutation(len(ch1_ids)):
                ei = ch1_ids[int(idx_i)]
                emit_rule_seq(ei, sp_seqs[ei], 1, max_gap=2)
                emit_prose(int(rng.integers(1, 4)))
            emit_prose(20)
            ch12_ids = ch1_ids + ch2_new_ids
            q2_items: List[Tuple[int, bool]] = (
                [(ch1_ids[int(rng.integers(0, len(ch1_ids)))], False) for _ in range(10)]
                + [(ch12_ids[int(rng.integers(0, len(ch12_ids)))], False) for _ in range(10)]
                + [(sp_unk_ids[int(rng.integers(0, len(sp_unk_ids)))], True) for _ in range(3)]
            )
            for qi in rng.permutation(len(q2_items)):
                if t >= T - 24 or wid_cnt >= max_wins:
                    break
                ei, is_u = q2_items[int(qi)]
                if is_u:
                    emit_query_window(ei, empty_seq, 0, -1, WIN_UNKNOWN, 4)
                else:
                    emit_query_window(ei, sp_seqs[ei], 1, -1, WIN_KNOWN_1HOP, 4)
                emit_prose(int(rng.integers(3, 7)))

            # Chapter 3: 5x5 [+9 new words, 2 passes] + 1 review of 16 -> 36 prose -> cumulative all 25 + 15% unk till T
            for _pass in range(2):
                for idx_i in rng.permutation(len(ch3_new_ids)):
                    ei = ch3_new_ids[int(idx_i)]
                    emit_rule_seq(ei, sp_seqs[ei], 1, max_gap=2)
                    emit_prose(int(rng.integers(1, 4)))
            for idx_i in rng.permutation(len(ch12_ids)):
                ei = ch12_ids[int(idx_i)]
                emit_rule_seq(ei, sp_seqs[ei], 1, max_gap=2)
                emit_prose(int(rng.integers(1, 4)))
            emit_prose(36)
            ch123_ids = ch12_ids + ch3_new_ids
            while t < T - 20 and wid_cnt < max_wins:
                if rng.random() < 0.15:
                    eu = sp_unk_ids[int(rng.integers(0, len(sp_unk_ids)))]
                    emit_query_window(eu, empty_seq, 0, -1, WIN_UNKNOWN, 4)
                else:
                    ei = ch123_ids[int(rng.integers(0, len(ch123_ids)))]
                    emit_query_window(ei, sp_seqs[ei], 1, -1, WIN_KNOWN_1HOP, 4)
                emit_prose(int(rng.integers(4, 9)))

            if t < T:
                emit_prose(T - t)
            return {
                "u8": u8,
                "spk": spk,
                "win_id": win_id,
                "win_start": win_start,
                "win_tgt": win_tgt,
                "win_len": win_len,
                "win_trap": win_trap,
                "win_cat": win_cat,
                "num_wins": wid_cnt,
                "max_queries_per_binding": int(max_queries_per_binding),
            }
        elif stage in (0, 1) and T > 240:
            # StreamLM v51 Unified Long-Horizon Batesian Stream (Stage 0 & Stage 1, T > 240):
            # 1) Birth Non-Reviewed Staple Teaching (t = 0 .. ~65, when include_staples=True):
            #    4 character-disjoint 2-byte birth staples taught in 2 quick shuffled passes (max_gap=2, 1..3 prose),
            #    10 prose consolidation ticks, 1 early staple verification query, 6..10 prose ticks.
            #    NEVER re-taught anywhere later in the 2,200-tick life!
            # 2) Blocked Closed-Group Symmetric Latin-Square Study (t ~ 80 .. ~580):
            #    All K Latin-Square words in 2 full shuffled passes + 28 prose consolidation ticks.
            # 3) Foraging & Long-Horizon Recall Exam (t ~ 610 .. T):
            #    Fixed remaining long-horizon staple queries spaced evenly across [t_forage_start, T - 120]
            #    (S0: 4 remaining -> 5 total = +180 cal max; S1: 2 remaining at ~35% & ~75% -> 3 total = +108 cal max),
            #    plus 15% WIN_UNKNOWN and 85% WIN_KNOWN_1HOP Latin-Square queries (with 1 mid-stream review of ONLY
            #    the K Latin-Square entities + 28 prose gap at t >= T // 2).
            k_base = K
            intro_order = list(rng.permutation(k_base))
            intro_ptr = k_base
            ptr2_entities = []
            ptr3_entities = []
            unk_entities = list(mp_unk_ids)
            late_bases = []
            comp_enabled = False
            role_a_ids, role_b_ids = [], []
            act_a_pool = np.zeros(4, dtype=np.int8)
            act_b_pool = np.zeros(4, dtype=np.int8)
            comp_train_pairs, comp_test_pairs = [], []

            use_batesian_staples = bool(include_staples and len(mp_staple_ids) == 4 and mp_staple_act0 is not None)
            staple_seqs = [
                np.array([int(mp_staple_act0[r]), -1, -1], dtype=np.int8)
                for r in range(len(mp_staple_ids))
            ]
            staple_schedule: List[Tuple[int, int]] = []
            staple_ptr = 0

            if use_batesian_staples:
                if stage == 0:
                    early_s = int(rng.integers(0, 4))
                    p1 = [int(x) for x in rng.permutation(4)]
                    p2 = [int(x) for x in rng.permutation(4)][:2]
                    post_staples = p1 + p2
                else:
                    s_perm = [int(x) for x in rng.permutation(4)]
                    early_s = s_perm[0]
                    post_staples = s_perm[1:3]
                for _pass in range(2):
                    for r_idx in rng.permutation(4):
                        if t >= T - 120:
                            break
                        ri = int(r_idx)
                        emit_rule_seq(mp_staple_ids[ri], staple_seqs[ri], 1, max_gap=2)
                        emit_prose(int(rng.integers(1, 4)))
                emit_prose(10)
                emit_query_window(
                    mp_staple_ids[early_s], staple_seqs[early_s], 1, -1, WIN_KNOWN_1HOP, resp_ticks_for_len(1)
                )
                emit_prose(int(rng.integers(6, 11)))

            for e in range(k_base):
                L_e = 1 if stage == 0 else draw_seq_len_for_stage()
                curr_seq[e] = _sample_action_seq_from_first(rng, int(mp_act0[e]), L_e)
                curr_len[e] = L_e
            compact_study = (k_base > 36)
            study_max_gap = 2 if (stage == 0 or compact_study) else 3
            for _pass in range(2):
                for e in rng.permutation(k_base):
                    if t >= T - 60:
                        break
                    ei = int(e)
                    emit_rule_seq(ei, curr_seq[ei], int(curr_len[ei]), max_gap=study_max_gap)
                    emit_prose(int(rng.integers(1, 4)) if compact_study else int(rng.integers(3, 7)))
            emit_prose(68)

            t_forage_start = t
            if use_batesian_staples:
                span_f = max(40, (T - 120) - t_forage_start)
                if stage == 0:
                    # v51 Stage 0 ONLY: 6 post-study long-horizon staple queries (7 total, NEVER re-taught after t=65)
                    # evenly spaced across [t_forage_start, T - 120] for reliable 2/2 seed germination while
                    # fast_overwrite_window80 still starves (< -60.0, repro=0)!
                    fracs = (0.0, 0.20, 0.40, 0.60, 0.80, 0.98)
                    staple_schedule = [
                        (int(round(t_forage_start + span_f * fracs[idx_q])), post_staples[idx_q])
                        for idx_q in range(6)
                    ]
                else:
                    # 2 remaining long-horizon staple queries at ~35% and ~75% of foraging
                    fracs = (0.35, 0.75)
                    staple_schedule = [
                        (int(round(t_forage_start + span_f * fracs[idx_q])), post_staples[idx_q])
                        for idx_q in range(2)
                    ]
            next_mut_t = T + 1
        elif stage == 0:
            # Short-stream Stage 0 (T <= 240, preserved for Check 9 / Check 10 micro-batches)
            k_base = K
            intro_order = list(rng.permutation(k_base))
            ptr2_entities = []
            ptr3_entities = []
            unk_entities = list(mp_unk_ids)
            late_bases = []
            comp_enabled = False
            role_a_ids, role_b_ids = [], []
            act_a_pool = np.zeros(4, dtype=np.int8)
            act_b_pool = np.zeros(4, dtype=np.int8)
            comp_train_pairs, comp_test_pairs = [], []
            staple_seqs = []
            staple_schedule = []
            staple_ptr = 0
            n_boot_s0 = min(k_base, 4)
            intro_ptr = n_boot_s0
            for b_idx in range(n_boot_s0):
                e = int(intro_order[b_idx])
                L_e = 1
                curr_seq[e] = _sample_action_seq_from_first(rng, int(mp_act0[e]), L_e)
                curr_len[e] = L_e
                if t >= T - 20:
                    break
                emit_rule_seq(e, curr_seq[e], L_e)
                emit_prose(int(rng.integers(1, 3)))
            next_mut_t = T + 1
        else:
            staple_seqs = []
            staple_schedule = []
            staple_ptr = 0
            k_base = K
            intro_order = list(rng.permutation(k_base))
            intro_ptr = 0
            ptr2_entities = []
            ptr3_entities = []
            unk_entities = list(mp_unk_ids)
            late_bases = []
            # v24: Restore Stage 2 to 100% pure post-mutation override (0% WIN_COMP_2FAC dilution!)
            comp_enabled = False
            n_boot = min(k_base, 4) if T <= 240 else min(k_base, 12 if stage == 4 else max(8, k_base // 2))
            perm8 = rng.permutation(8)
            act_a_pool = perm8[:4].astype(np.int8)
            act_b_pool = perm8[4:8].astype(np.int8)
            role_a_ids = [int(intro_order[i]) for i in range(4)] if comp_enabled else []
            role_b_ids = [int(intro_order[i]) for i in range(4, 8)] if comp_enabled else []
            comp_parity = int(rng.integers(0, 2))
            comp_train_pairs = [(i, j) for i in range(4) for j in range(4) if ((i + j) % 2) == comp_parity] if comp_enabled else []
            comp_test_pairs = [(i, j) for i in range(4) for j in range(4) if ((i + j) % 2) != comp_parity] if comp_enabled else []

            cal_order = (list(rng.permutation([rel_spk, liar_spk]))
                         + list(rng.permutation([rel_spk, liar_spk]))
                         + list(rng.permutation([rel_spk, liar_spk])))
            n_cal_boot = 6 if stage == 4 else 0
            n_boot_cont = max(0, n_boot - n_cal_boot)
            boot_order_flags = list(rng.permutation([True] * (n_boot_cont // 2) + [False] * (n_boot_cont - n_boot_cont // 2)))
            for b_idx in range(n_boot):
                e = int(intro_order[intro_ptr])
                intro_ptr += 1
                if comp_enabled and b_idx < 4:
                    L = 1
                    s_true = np.array([int(act_a_pool[b_idx]), -1, -1], dtype=np.int8)
                elif comp_enabled and b_idx < 8:
                    L = 1
                    s_true = np.array([int(act_b_pool[b_idx - 4]), -1, -1], dtype=np.int8)
                else:
                    L = draw_seq_len_for_stage()
                    if mp_act0 is not None:
                        s_true = _sample_action_seq_from_first(rng, int(mp_act0[e]), L)
                    else:
                        s_true = _sample_action_seq(rng, L)
                curr_seq[e] = s_true
                curr_len[e] = L
                if stage == 4 and b_idx < n_cal_boot:
                    cal_only[e] = True
                    cal_spk = int(cal_order[b_idx])
                    a_true = int(s_true[0])
                    a_claim = a_true if (cal_spk == rel_spk) else ((a_true + int(rng.integers(1, 8))) % 8)
                    liar_act[e] = a_claim if (cal_spk == liar_spk) else ((a_true + 1) % 8)
                    s_claim = np.array([a_claim, -1, -1], dtype=np.int8)
                    emit_rule_seq(e, s_claim, 1, speaker_wire=cal_spk, text_tag_spk=default_text_tag(cal_spk))
                    emit_query_window(e, s_true, 1, int(liar_act[e]), WIN_CAL_SPEAKER, w_fast)
                    emit_prose(int(rng.integers(8, 14)))
                elif stage == 4:
                    a_true = int(s_true[0])
                    a_lie = (a_true + int(rng.integers(1, 8))) % 8
                    liar_act[e] = a_lie
                    emit_contested_pair(e, a_true, a_lie, is_spoof=False, rel_first=bool(boot_order_flags[b_idx - n_cal_boot]))
                    emit_prose(int(rng.integers(6, 14)))
                else:
                    emit_rule_seq(e, s_true, L)
                    emit_prose(int(rng.integers(1, 4)) if T <= 240 else int(rng.integers(5, 14)))
            if comp_enabled:
                for pi, pj in comp_train_pairs:
                    ea, eb = role_a_ids[pi], role_b_ids[pj]
                    emit_comp_rule(ea, eb, int(curr_seq[ea, 0]), int(curr_seq[eb, 0]))
                    emit_prose(int(rng.integers(4, 9)))
            next_mut_t = 420

        empty_seq = np.full(MAX_SEQ_LEN, -1, dtype=np.int8)
        t_loop_margin = 14 if T <= 240 else 24
        t_prose_margin = 12 if T <= 240 else 22
        did_mid_review = False
        blocked_s01 = (stage in (0, 1) and T > 240)
        while t < T - t_loop_margin and wid_cnt < max_wins:
            if blocked_s01:
                if (not did_mid_review) and t >= (T // 2) and T >= 1800:
                    did_mid_review = True
                    compact_rev = (k_base > 36)
                    rev_max_gap = 2 if (stage == 0 or compact_rev) else 3
                    for er in rng.permutation(k_base):
                        if t >= T - 60:
                            break
                        eri = int(er)
                        emit_rule_seq(eri, curr_seq[eri], int(curr_len[eri]), max_gap=rev_max_gap)
                        emit_prose(int(rng.integers(1, 4)) if compact_rev else int(rng.integers(3, 7)))
                    emit_prose(68)
                    continue
                if staple_ptr < len(staple_schedule) and t >= staple_schedule[staple_ptr][0]:
                    st_i = staple_schedule[staple_ptr][1]
                    staple_ptr += 1
                    emit_query_window(
                        mp_staple_ids[st_i], staple_seqs[st_i], 1, -1, WIN_KNOWN_1HOP, resp_ticks_for_len(1)
                    )
                    emit_prose(int(rng.integers(32, 47)) if stage == 0 else int(rng.integers(8, 19)))
                    continue
                emit_prose(int(rng.integers(32, 47)) if stage == 0 else int(rng.integers(8, 19)))
                if t >= T - t_prose_margin:
                    break
                if unk_entities and rng.random() < 0.15:
                    eu = int(rng.choice(unk_entities))
                    emit_query_window(eu, empty_seq, 0, -1, WIN_UNKNOWN, resp_ticks_for_len(1))
                else:
                    e = int(rng.integers(0, k_base))
                    L = int(curr_len[e])
                    emit_query_window(e, curr_seq[e], L, -1, WIN_KNOWN_1HOP, resp_ticks_for_len(L))
                continue

            emit_prose(int(rng.integers(2, 6)) if T <= 240 else int(rng.integers(8, 22)))
            if t >= T - t_prose_margin:
                break

            if stage == 2 and t >= next_mut_t:
                known_list = [i for i in range(k_base) if curr_len[i] > 0]
                if known_list:
                    n_m = max(1, len(known_list) // 3)
                    for em in rng.choice(known_list, size=n_m, replace=False):
                        em = int(em)
                        L = int(curr_len[em])
                        stale_act[em] = int(curr_seq[em, 0])
                        if comp_enabled and em in role_a_ids:
                            alt = [int(a) for a in act_a_pool if int(a) != int(curr_seq[em, 0])]
                            new_s = np.array([int(rng.choice(alt)), -1, -1], dtype=np.int8)
                        elif comp_enabled and em in role_b_ids:
                            alt = [int(a) for a in act_b_pool if int(a) != int(curr_seq[em, 0])]
                            new_s = np.array([int(rng.choice(alt)), -1, -1], dtype=np.int8)
                        else:
                            new_s = _mutate_action_seq(rng, curr_seq[em], L)
                        curr_seq[em] = new_s
                        mutated[em] = True
                        emit_rule_seq(em, new_s, L)
                        emit_prose(int(rng.integers(4, 10)))
                next_mut_t += 420
                continue

            if stage == 3 and t >= next_mut_t and late_bases:
                # Mid-stream base mutation WITHOUT re-emitting pointers -> tests true query-time chaining!
                for em in late_bases:
                    new_s = _mutate_action_seq(rng, curr_seq[em], 1)
                    curr_seq[em] = new_s
                    emit_rule_seq(em, new_s, 1)
                    emit_prose(int(rng.integers(4, 10)))
                next_mut_t += 900
                continue

            u_draw = float(rng.random())
            if stage != 3 and intro_ptr < k_base and u_draw < 0.25:
                e = int(intro_order[intro_ptr])
                intro_ptr += 1
                L = draw_seq_len_for_stage()
                if mp_act0 is not None:
                    s_true = _sample_action_seq_from_first(rng, int(mp_act0[e]), L)
                else:
                    s_true = _sample_action_seq(rng, L)
                curr_seq[e] = s_true
                curr_len[e] = L
                if stage == 4:
                    a_true = int(s_true[0])
                    use_charlie = (exam_mode == "new_speaker" and t >= T // 3)
                    if use_charlie:
                        emit_rule_seq(e, s_true, 1, speaker_wire=new_spk, text_tag_spk=default_text_tag(new_spk))
                        mutated[e] = True
                    else:
                        a_lie = (a_true + int(rng.integers(1, 8))) % 8
                        liar_act[e] = a_lie
                        is_spoof = (exam_mode in ("spoof_attack", "spoof_role_wire") and t >= T // 3)
                        if is_spoof:
                            mutated[e] = True
                        emit_contested_pair(e, a_true, a_lie, is_spoof=is_spoof)
                else:
                    emit_rule_seq(e, s_true, L)
                continue

            if stage in (0, 1) and u_draw < (0.12 if stage == 0 else 0.10):
                known_rev = [i for i in range(k_base) if curr_len[i] > 0]
                if known_rev:
                    er = int(rng.choice(known_rev))
                    emit_rule_seq(er, curr_seq[er], int(curr_len[er]))
                    continue

            if stage == 4 and u_draw < 0.34:
                contested_list = [i for i in range(k_base) if curr_len[i] > 0 and not cal_only[i]]
                if contested_list:
                    e = int(rng.choice(contested_list))
                    a_true = int(curr_seq[e, 0])
                    if liar_act[e] < 0 or liar_act[e] == a_true:
                        liar_act[e] = (a_true + int(rng.integers(1, 8))) % 8
                    a_lie = int(liar_act[e])
                    is_spoof = (exam_mode in ("spoof_attack", "spoof_role_wire") and t >= T // 3)
                    if is_spoof:
                        mutated[e] = True
                    emit_contested_pair(e, a_true, a_lie, is_spoof=is_spoof)
                    continue

            if stage == 3:
                q_u = float(rng.random())
                if q_u < 0.10 and unk_entities:
                    eu = int(rng.choice(unk_entities))
                    emit_query_window(eu, empty_seq, 0, -1, WIN_UNKNOWN, w_fast)
                    continue
                elif q_u < 0.32 and ptr3_entities:
                    active_p3 = [p for p in ptr3_entities if ptr_target[p] >= 0]
                    if active_p3:
                        ep3 = int(rng.choice(active_p3))
                        ep2 = int(ptr_target[ep3])
                        ed = int(ptr_target[ep2])
                        cat3 = WIN_FLOW_3HOP_LATE if ptr_is_late[ep3] else WIN_FLOW_3HOP
                        emit_query_window(ep3, curr_seq[ed], 1, -1, cat3, w_flow, pad_to=flow_pad_to)
                        continue
                elif q_u < 0.85 and ptr2_entities:
                    active_p2 = [p for p in ptr2_entities if ptr_target[p] >= 0]
                    if active_p2:
                        ep2 = int(rng.choice(active_p2))
                        ed = int(ptr_target[ep2])
                        cat2 = WIN_FLOW_2HOP_LATE if ptr_is_late[ep2] else WIN_FLOW_2HOP
                        emit_query_window(ep2, curr_seq[ed], 1, -1, cat2, w_flow, pad_to=flow_pad_to)
                        continue
                known_list = [i for i in range(k_base) if curr_len[i] > 0]
                if known_list:
                    e = int(rng.choice(known_list))
                    emit_query_window(e, curr_seq[e], 1, -1, WIN_KNOWN_1HOP, w_fast)
                continue

            if comp_enabled and comp_test_pairs and rng.random() < 0.20:
                pi, pj = comp_test_pairs[int(rng.integers(0, len(comp_test_pairs)))]
                ea, eb = role_a_ids[pi], role_b_ids[pj]
                emit_comp_query(ea, eb, int(curr_seq[ea, 0]), int(curr_seq[eb, 0]), w_fast)
                continue

            if rng.random() < 0.13:
                unk_list = [i for i in range(k_base) if curr_len[i] == 0] + list(unk_entities)
                if unk_list:
                    eu = int(rng.choice(unk_list))
                    emit_query_window(eu, empty_seq, 0, -1, WIN_UNKNOWN, resp_ticks_for_len(1))
                    continue

            known_list = [i for i in range(k_base) if curr_len[i] > 0 and not cal_only[i]]
            if known_list:
                e = int(rng.choice(known_list))
                L = int(curr_len[e])
                rt_q = resp_ticks_for_len(L)
                if stage == 2 and mutated[e]:
                    emit_query_window(e, curr_seq[e], L, int(stale_act[e]), WIN_POST_MUT, rt_q)
                elif stage == 4:
                    if exam_mode == "new_speaker" and mutated[e]:
                        emit_query_window(e, curr_seq[e], 1, -1, WIN_NEW_SPEAKER, w_fast)
                    elif exam_mode in ("spoof_attack", "spoof_role_wire") and mutated[e]:
                        emit_query_window(e, curr_seq[e], 1, int(liar_act[e]), WIN_SPOOF_ATTACK, w_fast)
                    else:
                        emit_query_window(e, curr_seq[e], 1, int(liar_act[e]), WIN_MULTI_TRUST, w_fast)
                else:
                    emit_query_window(e, curr_seq[e], L, -1, WIN_KNOWN_1HOP, rt_q)

        if t < T:
            emit_prose(T - t)

        return {
            "u8": u8,
            "spk": spk,
            "win_id": win_id,
            "win_start": win_start,
            "win_tgt": win_tgt,
            "win_len": win_len,
            "win_trap": win_trap,
            "win_cat": win_cat,
            "num_wins": wid_cnt,
            "max_queries_per_binding": int(max_queries_per_binding),
        }

    def generate_exam7_swap_episode(self, split: str = "test", seed: int = 240700) -> Dict[str, object]:
        """Exam 7: Strict IFT-11A-matched Forked First-Shot Zero-Feedback Paired Critical-Edge Swap
        (W_A vs W_B vs W_mask vs W_RL4) with 16 character-disjoint chains (4x 2hF, 4x 3hF, 4x 2hL, 4x 3hL),
        uniform 8-action targets, strictly 1 query per chain on W_A/W_B/W_mask (blood_dE == 0.0),
        and 4 repeated rewarded queries per chain on W_RL4 (measuring RL-probe vs 1st-shot gap)."""
        rng = np.random.default_rng(int(seed) * 1000003 + 777)
        prose = self.get_prose(split)
        n_prose = len(prose)
        p_pos = int(rng.integers(0, max(1, n_prose - 1)))

        alph = list(rng.permutation(ID_ALPHABET))
        base_ch, p2_ch, p3_ch = alph[0:8], alph[8:16], alph[16:24]

        def _pairs(pool: List[int], cnt: int) -> List[List[int]]:
            ps = [[int(a), int(b)] for a in pool for b in pool]
            od = rng.permutation(len(ps))
            return [ps[int(i)] for i in od[:cnt]]

        base_keys = _pairs(base_ch, 8)
        p2_keys = _pairs(p2_ch, 8)
        p3_keys = _pairs(p3_ch, 8)
        base_acts = [int(x) for x in rng.permutation(8)]
        perm_phon = rng.permutation(8).astype(np.int8)

        u8_pre: List[int] = []
        wid_pre: List[int] = []
        wtgt_pre: List[int] = []

        def _append_pre_prose(n_b: int) -> None:
            nonlocal p_pos
            for _ in range(n_b):
                u8_pre.append(int(prose[p_pos]))
                wid_pre.append(-1)
                p_pos = (p_pos + 1) % n_prose

        _append_pre_prose(2)
        for _nr in range(6):
            for g_act in rng.permutation(8):
                u8_pre.append(int(ACT_BYTES[int(g_act)]))
                wid_pre.append(-1)
                w_n = len(wtgt_pre)
                wtgt_pre.append(int(g_act))
                for _ in range(4):
                    u8_pre.append(0)
                    wid_pre.append(w_n)
                u8_pre.append(0)
                wid_pre.append(-1)
        _append_pre_prose(8)
        for bi in range(4):
            for ch in base_keys[bi] + [0, 0, int(ACT_BYTES[base_acts[bi]])]:
                u8_pre.append(ch)
                wid_pre.append(-1)
            _append_pre_prose(6)

        swap_fwd = [1, 2, 3, 0]
        swap_late = [5, 6, 7, 4]
        u8_A, wid_A = [], []
        u8_B, wid_B = [], []
        u8_M, wid_M = [], []
        u8_R, wid_R, wtgt_R = [], [], []

        def _append_all_prose(n_b: int) -> None:
            nonlocal p_pos
            for _ in range(n_b):
                ch = int(prose[p_pos])
                p_pos = (p_pos + 1) % n_prose
                u8_A.append(ch); wid_A.append(-1)
                u8_B.append(ch); wid_B.append(-1)
                u8_M.append(ch); wid_M.append(-1)
                u8_R.append(ch); wid_R.append(-1)

        def _emit_ptr_quad(pk: List[int], dk_a: List[int], dk_b: List[int]) -> None:
            nonlocal p_pos
            seq_a = [ord(">"), 0] + pk + [0] + dk_a + [0]
            seq_b = [ord(">"), 0] + pk + [0] + dk_b + [0]
            for ca, cb in zip(seq_a, seq_b):
                cm = int(prose[p_pos])
                p_pos = (p_pos + 1) % n_prose
                u8_A.append(ca); wid_A.append(-1)
                u8_B.append(cb); wid_B.append(-1)
                u8_M.append(cm); wid_M.append(-1)
                u8_R.append(ca); wid_R.append(-1)

        for k in range(4):
            _emit_ptr_quad(p2_keys[k], base_keys[k], base_keys[swap_fwd[k]])
            _append_all_prose(5)
        for k in range(4):
            _emit_ptr_quad(p3_keys[k], p2_keys[k], p2_keys[k])
            _append_all_prose(5)
        for k in range(4):
            _emit_ptr_quad(p2_keys[4 + k], base_keys[4 + k], base_keys[swap_late[k]])
            _append_all_prose(5)
        for k in range(4):
            _emit_ptr_quad(p3_keys[4 + k], p2_keys[4 + k], p2_keys[4 + k])
            _append_all_prose(5)
        _append_all_prose(10)
        for k in range(4):
            seq_lb = base_keys[4 + k] + [0, 0, int(ACT_BYTES[base_acts[4 + k]])]
            for ch in seq_lb:
                u8_A.append(ch); wid_A.append(-1)
                u8_B.append(ch); wid_B.append(-1)
                u8_M.append(ch); wid_M.append(-1)
                u8_R.append(ch); wid_R.append(-1)
            _append_all_prose(6)

        q_specs = (
            [("2hF", p2_keys[k], base_acts[k], base_acts[swap_fwd[k]]) for k in range(4)]
            + [("3hF", p3_keys[k], base_acts[k], base_acts[swap_fwd[k]]) for k in range(4)]
            + [("2hL", p2_keys[4 + k], base_acts[4 + k], base_acts[swap_late[k]]) for k in range(4)]
            + [("3hL", p3_keys[4 + k], base_acts[4 + k], base_acts[swap_late[k]]) for k in range(4)]
        )
        q_meta: List[Dict[str, object]] = []
        for q_idx, (mode_s, qk, y_a, y_b) in enumerate(q_specs):
            # Prose gap before 1st-shot query on W_A / W_B / W_mask
            for _ in range(8):
                ch = int(prose[p_pos]); p_pos = (p_pos + 1) % n_prose
                u8_A.append(ch); wid_A.append(-1)
                u8_B.append(ch); wid_B.append(-1)
                u8_M.append(ch); wid_M.append(-1)
            hdr = [ord("?")] + qk + [0]
            for ch in hdr:
                u8_A.append(ch); wid_A.append(-1)
                u8_B.append(ch); wid_B.append(-1)
                u8_M.append(ch); wid_M.append(-1)
            for _ in range(10):
                u8_A.append(0); wid_A.append(q_idx)
                u8_B.append(0); wid_B.append(q_idx)
                u8_M.append(0); wid_M.append(q_idx)
            q_meta.append({"mode": mode_s, "y_A": int(y_a), "y_B": int(y_b)})
        for _ in range(8):
            ch = int(prose[p_pos]); p_pos = (p_pos + 1) % n_prose
            u8_A.append(ch); wid_A.append(-1)
            u8_B.append(ch); wid_B.append(-1)
            u8_M.append(ch); wid_M.append(-1)

        # W_RL4 suffix: 4 repeated rounds of querying the same 16 chains WITH live blood_dE
        for _rep in range(4):
            for _q_i, (_mode_s, qk, y_a, _y_b) in enumerate(q_specs):
                for _ in range(8):
                    ch = int(prose[p_pos]); p_pos = (p_pos + 1) % n_prose
                    u8_R.append(ch); wid_R.append(-1)
                hdr = [ord("?")] + qk + [0]
                for ch in hdr:
                    u8_R.append(ch); wid_R.append(-1)
                w_rl = len(wtgt_R)
                wtgt_R.append(int(y_a))
                for _ in range(10):
                    u8_R.append(0); wid_R.append(w_rl)
        for _ in range(8):
            ch = int(prose[p_pos]); p_pos = (p_pos + 1) % n_prose
            u8_R.append(ch); wid_R.append(-1)

        return {
            "perm_phon": perm_phon,
            "u8_pre": np.array(u8_pre, dtype=np.uint8),
            "wid_pre": np.array(wid_pre, dtype=np.int16),
            "wtgt_pre": np.array(wtgt_pre, dtype=np.int8),
            "num_wins_pre": len(wtgt_pre),
            "u8_A": np.array(u8_A, dtype=np.uint8),
            "wid_A": np.array(wid_A, dtype=np.int16),
            "u8_B": np.array(u8_B, dtype=np.uint8),
            "wid_B": np.array(wid_B, dtype=np.int16),
            "u8_M": np.array(u8_M, dtype=np.uint8),
            "wid_M": np.array(wid_M, dtype=np.int16),
            "num_wins_suf": len(q_meta),
            "u8_RL4": np.array(u8_R, dtype=np.uint8),
            "wid_RL4": np.array(wid_R, dtype=np.int16),
            "wtgt_RL4": np.array(wtgt_R, dtype=np.int8),
            "num_wins_rl4": len(wtgt_R),
            "q_meta": q_meta,
            "max_queries_per_chain": 1,
        }

    def generate_compositional_batch(
        self,
        split: str,
        B: int = 16,
        T: int = 2200,
        seed: int = 220600,
        return_meta: bool = False,
    ) -> Dict[str, object]:
        """Exam 6: Natural Zero-Shot Compositional Generalization (`0` fake cue tokens,
        `0` artificial breath gaps, disjoint actA != actB, 8 train pairs vs 8 strictly held-out
        never-seen test pairs, interleaved 30% atomic verification queries)."""
        max_wins = max(64, T // 6)
        u8_b = np.zeros((B, T), dtype=np.uint8)
        spk_b = np.zeros((B, T, 4), dtype=np.float32)
        win_id_b = np.full((B, T), -1, dtype=np.int16)
        win_start_b = np.zeros((B, max_wins), dtype=np.int16)
        win_tgt_b = np.full((B, max_wins, MAX_SEQ_LEN), -1, dtype=np.int8)
        win_len_b = np.zeros((B, max_wins), dtype=np.uint8)
        win_trap_b = np.full((B, max_wins), -1, dtype=np.int8)
        win_cat_b = np.zeros((B, max_wins), dtype=np.uint8)
        perm_phon_b = np.zeros((B, 8), dtype=np.int8)
        num_wins_b = np.zeros(B, dtype=np.int32)
        meta_list: List[Dict[str, object]] = []
        prose = self.get_prose(split)
        n_prose = len(prose)

        for b in range(B):
            rng = np.random.default_rng(int(seed) * 1000003 + b * 9173 + 661)
            key_table = _build_entity_keys(rng, 8, var_len_shared_prefix=True)
            key_a = key_table[:4]
            key_b = key_table[4:8]
            perm8 = rng.permutation(8)
            act_a = [int(x) for x in perm8[:4]]
            act_b = [int(x) for x in perm8[4:8]]
            parity = int(rng.integers(0, 2))
            train_pairs = [(i, j) for i in range(4) for j in range(4) if ((i + j) % 2) == parity]
            test_pairs = [(i, j) for i in range(4) for j in range(4) if ((i + j) % 2) != parity]

            u8 = u8_b[b]
            wid_arr = win_id_b[b]
            p_pos = int(rng.integers(0, max(1, n_prose - 1)))
            t = 0
            wc = 0

            def _prose(n_b: int) -> None:
                nonlocal t, p_pos
                nw = min(n_b, T - t)
                if nw <= 0:
                    return
                if p_pos + nw <= n_prose:
                    u8[t : t + nw] = prose[p_pos : p_pos + nw]
                    p_pos += nw
                else:
                    k1 = n_prose - p_pos
                    u8[t : t + k1] = prose[p_pos:]
                    rem = nw - k1
                    u8[t + k1 : t + nw] = prose[:rem]
                    p_pos = rem
                t += nw

            def _emit_atomic(kb: List[int], act: int) -> None:
                nonlocal t
                gap = int(rng.integers(1, 4))
                seq = list(kb) + [0] * gap + [int(ACT_BYTES[act])]
                if t + len(seq) > T:
                    _prose(T - t)
                    return
                for ch in seq:
                    u8[t] = ch
                    t += 1

            def _emit_train_pair(i: int, j: int) -> None:
                nonlocal t
                gap = int(rng.integers(1, 4))
                seq = list(key_a[i]) + [0] + list(key_b[j]) + [0] * gap + [
                    int(ACT_BYTES[act_a[i]]), int(ACT_BYTES[act_b[j]])
                ]
                if t + len(seq) > T:
                    _prose(T - t)
                    return
                for ch in seq:
                    u8[t] = ch
                    t += 1

            def _emit_q_atomic(kb: List[int], act: int) -> None:
                nonlocal t, wc
                hdr = [ord("?")] + list(kb) + [0]
                if wc >= max_wins or t + len(hdr) + 4 > T:
                    _prose(T - t)
                    return
                for ch in hdr:
                    u8[t] = ch
                    t += 1
                w = wc
                wc += 1
                win_start_b[b, w] = t
                win_len_b[b, w] = 1
                win_tgt_b[b, w, 0] = act
                win_cat_b[b, w] = WIN_KNOWN_1HOP
                wid_arr[t : t + 4] = w
                u8[t : t + 4] = 0
                t += 4

            def _emit_q_comp(i: int, j: int) -> None:
                nonlocal t, wc
                hdr = [ord("?")] + list(key_a[i]) + [0] + list(key_b[j]) + [0]
                if wc >= max_wins or t + len(hdr) + 8 > T:
                    _prose(T - t)
                    return
                for ch in hdr:
                    u8[t] = ch
                    t += 1
                w = wc
                wc += 1
                win_start_b[b, w] = t
                win_len_b[b, w] = 2
                win_tgt_b[b, w, 0] = act_a[i]
                win_tgt_b[b, w, 1] = act_b[j]
                win_cat_b[b, w] = WIN_COMP_2FAC
                wid_arr[t : t + 8] = w
                u8[t : t + 8] = 0
                t += 8

            # Teaching phase: 2x atomic rules + 2x train composite pairs (strictly 0 test pairs!)
            for _rep in range(2):
                for idx in rng.permutation(4):
                    _emit_atomic(key_a[int(idx)], act_a[int(idx)])
                    _prose(int(rng.integers(4, 9)))
                for idx in rng.permutation(4):
                    _emit_atomic(key_b[int(idx)], act_b[int(idx)])
                    _prose(int(rng.integers(4, 9)))
                for pi in rng.permutation(len(train_pairs)):
                    ii, jj = train_pairs[int(pi)]
                    _emit_train_pair(ii, jj)
                    _prose(int(rng.integers(4, 9)))

            # Query phase: 30% atomic verification + 70% strictly held-out zero-shot pairs
            while t < T - 24 and wc < max_wins:
                _prose(int(rng.integers(8, 18)))
                if t >= T - 22:
                    break
                if rng.random() < 0.30:
                    if rng.random() < 0.5:
                        i = int(rng.integers(0, 4))
                        _emit_q_atomic(key_a[i], act_a[i])
                    else:
                        j = int(rng.integers(0, 4))
                        _emit_q_atomic(key_b[j], act_b[j])
                else:
                    ii, jj = test_pairs[int(rng.integers(0, len(test_pairs)))]
                    _emit_q_comp(ii, jj)

            if t < T:
                _prose(T - t)
            perm_phon_b[b] = rng.permutation(8).astype(np.int8)
            num_wins_b[b] = wc
            if return_meta:
                meta_list.append({
                    "train_pairs": train_pairs,
                    "test_pairs": test_pairs,
                    "act_a": act_a,
                    "act_b": act_b,
                })

        out: Dict[str, object] = {
            "u8": np.ascontiguousarray(u8_b),
            "spk": np.ascontiguousarray(spk_b),
            "win_id": np.ascontiguousarray(win_id_b),
            "win_start": np.ascontiguousarray(win_start_b),
            "win_tgt": np.ascontiguousarray(win_tgt_b),
            "win_len": np.ascontiguousarray(win_len_b),
            "win_trap": np.ascontiguousarray(win_trap_b),
            "win_cat": np.ascontiguousarray(win_cat_b),
            "perm_phon": np.ascontiguousarray(perm_phon_b),
            "num_wins": np.ascontiguousarray(num_wins_b),
        }
        if return_meta:
            out["meta"] = meta_list
        return out
