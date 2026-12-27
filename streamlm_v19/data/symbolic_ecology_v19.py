"""
StreamLM v19 — De-Crutched Full-Duplex 4-Stage Symbolic Ecology + C++/CUDA Bridge (`data/symbolic_ecology_v19.py`):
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
from typing import Dict, List, Optional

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


class StreamLMRolloutResultV19C(ctypes.Structure):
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
    ]


class StreamLMMarathonChunkV19C(ctypes.Structure):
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


def dna_float_count_v19(hc: int, hl: int) -> int:
    # C_theta: (hc*8)+(8*hc); L_phi: (hl*12)+(3*hl); pv_p: 2; dev_p: 4 -> 502 floats = 2,008 B at H=16
    return hc * (8 + 8) + hl * (12 + 3) + 6


def decode_morphogenesis_v19(dna_raw: np.ndarray) -> Dict[str, float]:
    """Decode evolved morphogenesis parameters dev_p[0..3] & pv_p[0..1] from raw flat DNA."""
    raw = np.asarray(dna_raw, dtype=np.float64).reshape(-1)
    pv0, pv1 = float(raw[-6]), float(raw[-5])
    d0, d1, d2, d3 = float(raw[-4]), float(raw[-3]), float(raw[-2]), float(raw[-1])
    sens_th = max(-3.0, min(3.0, d0))
    deep_frac_theory = 0.5 * (1.0 + math.erf(sens_th / math.sqrt(2.0)))
    sens_sig = d1 if d1 > 16.0 else (math.exp(d1) if d1 < -16.0 else math.log1p(math.exp(d1)))
    cc_p = 0.20 / (1.0 + math.exp(max(-16.0, min(16.0, d2))))
    cc_sig = 0.36 * (d3 if d3 > 16.0 else (math.exp(d3) if d3 < -16.0 else math.log1p(math.exp(d3))))
    pv_k_star = 16.0 * math.exp(max(-4.0, min(4.0, pv0)))
    pv_eta = 0.12 / (1.0 + math.exp(-max(-16.0, min(16.0, pv1))))
    return {
        "pv_p0": pv0,
        "pv_p1": pv1,
        "pv_k_star": pv_k_star,
        "pv_eta": pv_eta,
        "dev_p0_sens_th": d0,
        "dev_p1_sens_scale": d1,
        "dev_p2_cc_sparsity": d2,
        "dev_p3_cc_scale": d3,
        "deep_interior_frac_phi": deep_frac_theory,
        "sens_sigma": sens_sig,
        "cc_density": cc_p,
        "cc_sigma": cc_sig,
    }


def compile_streamlm_v19_libs(root_dir: Path, build_gpu: bool = False, no_dendrite: bool = False) -> Dict[str, ctypes.CDLL]:
    eng_dir = root_dir / "engine"
    so_dir = Path(os.environ.get("SLM19_SO_DIR", "/tmp/streamlm_v19_so"))
    so_dir.mkdir(parents=True, exist_ok=True)
    tag = "_nodend" if no_dendrite else ""
    macro = ["-DSLM19_NO_DENDRITE"] if no_dendrite else []

    src_cpu = eng_dir / "streamlm_v19_cpu.cpp"
    hdr_a = root_dir / "core" / "streamlm_v19.hpp"
    hdr_b = root_dir / "core" / "symbolic_ecology_v19.hpp"
    src_mtime = max(src_cpu.stat().st_mtime, hdr_a.stat().st_mtime, hdr_b.stat().st_mtime)

    so_cpu64 = so_dir / f"libstreamlm_v19_cpu64{tag}.so"
    if not so_cpu64.exists() or so_cpu64.stat().st_mtime < src_mtime:
        cmd64 = [
            "g++", "-O3", "-march=native", "-std=c++17", "-fopenmp", "-fPIC", "-shared",
            "-DSLM19_USE_DOUBLE", *macro, f"-I{root_dir}", str(src_cpu), "-o", str(so_cpu64),
        ]
        subprocess.run(cmd64, check=True)

    so_cpu32 = so_dir / f"libstreamlm_v19_cpu32{tag}.so"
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
        src_gpu = eng_dir / "streamlm_v19_gpu.cu"
        gpu_mtime = max(src_mtime, src_gpu.stat().st_mtime)
        so_gpu = so_dir / f"libstreamlm_v19_gpu{tag}.so"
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
    lib.slm19_reset_alloc_counter.restype = ctypes.c_longlong
    lib.slm19_get_alloc_counter.restype = ctypes.c_longlong
    lib.slm19_eval_batch_cpu.restype = ctypes.c_int
    lib.slm19_eval_batch_cpu.argtypes = [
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
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(StreamLMRolloutResultV19C),
    ]
    lib.slm19_eval_marathon_cpu.restype = ctypes.c_int
    lib.slm19_eval_marathon_cpu.argtypes = [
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
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(StreamLMMarathonChunkV19C),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.slm19_probe_pv_homeostasis.restype = ctypes.c_int
    lib.slm19_probe_pv_homeostasis.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.slm19_bench_cpu_throughput.restype = ctypes.c_int
    lib.slm19_bench_cpu_throughput.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.slm19_probe_deep_reachability.restype = ctypes.c_int
    lib.slm19_probe_deep_reachability.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.slm19_probe_lamina_pv.restype = ctypes.c_int
    lib.slm19_probe_lamina_pv.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    return lib


def _bind_gpu_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.slm19_eval_batch_gpu.restype = ctypes.c_int
    lib.slm19_eval_batch_gpu.argtypes = [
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
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(StreamLMRolloutResultV19C),
    ]
    lib.slm19_release_gpu.restype = None
    return lib


def eval_pop_on_batch_v19(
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
    out = np.zeros((pop, B), dtype=StreamLMRolloutResultV19C)

    if use_gpu:
        rc = lib.slm19_eval_batch_gpu(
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
            batch["num_wins"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(plasticity_on), int(mitosis_on),
            out.ctypes.data_as(ctypes.POINTER(StreamLMRolloutResultV19C)),
        )
    else:
        rc = lib.slm19_eval_batch_cpu(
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
            batch["num_wins"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(plasticity_on), int(mitosis_on), int(dense_ref), int(num_threads),
            out.ctypes.data_as(ctypes.POINTER(StreamLMRolloutResultV19C)),
        )
    if rc != 0:
        raise RuntimeError(f"StreamLM v19 eval failed with error code {rc}")
    return out


def eval_marathon_cpu_v19(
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
    chunks = np.zeros(max_chunks, dtype=StreamLMMarathonChunkV19C)
    n_chunks = ctypes.c_int(0)
    bps = ctypes.c_double(0.0)
    rc = lib.slm19_eval_marathon_cpu(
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
        int(marathon["num_wins"]),
        int(keep_alive_clamp),
        chunks.ctypes.data_as(ctypes.POINTER(StreamLMMarathonChunkV19C)),
        ctypes.byref(n_chunks),
        ctypes.byref(bps),
    )
    if rc != 0:
        raise RuntimeError(f"slm19_eval_marathon_cpu failed rc={rc}")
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


class SymbolicEcologyGeneratorV19:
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
        wid_off = 0
        pos = 0
        for c_idx in range(n_chap):
            clen = min(chapter_len, T - pos)
            if clen <= 0:
                break
            rng = np.random.default_rng(int(seed) * 1000003 + c_idx * 9173 + stage * 313)
            st = self._generate_single(
                split=split, T=clen, stage=stage, arm=arm, K=K, rng=rng,
                max_wins=max(64, clen // 6),
                flow_ticks_override=None, flow_distractor_flood=False,
                matched_flow_pad=False, exam_mode="standard",
                mute_spk_wires=False, mute_text_tags=False,
                max_seq_len=max_seq_len,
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
        num_wins_b = np.zeros(B, dtype=np.int32)

        prior_off = (seed % max(1, stage - 1)) if stage >= 2 else 0
        for b in range(B):
            if backward_mix and stage >= 2 and (b & 7) >= 5:
                s_stage = 1 + ((prior_off + (b // 8) * 3 + ((b & 7) - 5)) % (stage - 1))
            else:
                s_stage = stage
            rng = np.random.default_rng(int(seed) * 1000003 + b * 9173 + s_stage * 313)
            st = self._generate_single(
                split=split, T=T, stage=s_stage, arm=arm, K=K, rng=rng,
                max_wins=max_wins,
                flow_ticks_override=flow_ticks_override,
                flow_distractor_flood=flow_distractor_flood,
                matched_flow_pad=matched_flow_pad,
                exam_mode=exam_mode,
                mute_spk_wires=mute_spk_wires,
                mute_text_tags=mute_text_tags,
                max_seq_len=max_seq_len,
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

        return {
            "u8": np.ascontiguousarray(u8_b),
            "spk": np.ascontiguousarray(spk_b),
            "win_id": np.ascontiguousarray(win_id_b),
            "win_start": np.ascontiguousarray(win_start_b),
            "win_tgt": np.ascontiguousarray(win_tgt_b),
            "win_len": np.ascontiguousarray(win_len_b),
            "win_trap": np.ascontiguousarray(win_trap_b),
            "win_cat": np.ascontiguousarray(win_cat_b),
            "num_wins": np.ascontiguousarray(num_wins_b),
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
    ) -> Dict[str, np.ndarray]:
        prose = self.get_prose(split)
        n_prose = len(prose)
        p_pos = int(rng.integers(0, max(1, n_prose - 1)))

        key_table = _build_entity_keys(rng, K, var_len_shared_prefix=(stage >= 2))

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
            if mute_spk_wires or arm == "B" or s_idx < 0:
                return np.zeros(4, dtype=np.float32)
            if arm == "A":
                v = np.zeros(4, dtype=np.float32)
                if 0 <= s_idx < 4:
                    v[s_idx] = 1.0
                return v
            jit = rng.normal(0.0, 0.02, size=4).astype(np.float32)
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

        def emit_rule_seq(e: int, act_seq: np.ndarray, L: int, speaker_wire: int = -1, text_tag_spk: int = -1) -> None:
            nonlocal t
            gap = int(rng.integers(1, 5))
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
            if max_seq_len <= 1 or stage in (3, 4):
                return 1
            if stage == 1:
                if max_seq_len == 2:
                    return int(rng.choice([1, 2], p=[0.65, 0.35]))
                return int(rng.choice([1, 2, 3], p=[0.55, 0.30, 0.15]))
            # Stage 2: 65% L=1, 35% L=2
            return int(rng.choice([1, 2], p=[0.65, 0.35]))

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

        if stage == 3:
            # 50% Forward Savanna + 50% Late-Grounded (`> A B` BEFORE `B -> C` + mid-stream `B` mutation)
            k_unk = max(2, K // 8)
            k_base = max(4, K // 4)
            k_ptr2 = max(4, (K * 3) // 8)
            k_ptr3 = max(2, K - k_unk - k_base - k_ptr2)
            while k_unk + k_base + k_ptr2 + k_ptr3 > K:
                if k_ptr2 > 4:
                    k_ptr2 -= 1
                elif k_ptr3 > 2:
                    k_ptr3 -= 1
                else:
                    k_base -= 1
            k_fwd_base = max(2, k_base // 2)
            fwd_bases = list(range(0, k_fwd_base))
            late_bases = list(range(k_fwd_base, k_base))
            ptr2_entities = list(range(k_base, k_base + k_ptr2))
            ptr3_entities = list(range(k_base + k_ptr2, k_base + k_ptr2 + k_ptr3))
            unk_entities = list(range(k_base + k_ptr2 + k_ptr3, K))

            half_p2 = len(ptr2_entities) // 2
            fwd_ptr2 = ptr2_entities[:half_p2]
            late_ptr2 = ptr2_entities[half_p2:]
            half_p3 = len(ptr3_entities) // 2
            fwd_ptr3 = ptr3_entities[:half_p3]
            late_ptr3 = ptr3_entities[half_p3:]

            # 1) Ground forward bases first, then emit forward pointers 2x interleaved with prose
            for eb in fwd_bases:
                s = _sample_action_seq(rng, 1)
                curr_seq[eb] = s
                curr_len[eb] = 1
                emit_rule_seq(eb, s, 1)
                emit_prose(int(rng.integers(4, 10)))
            for ep2 in fwd_ptr2:
                ed = int(rng.choice(fwd_bases))
                ptr_target[ep2] = ed
                ptr_is_late[ep2] = False
            for ep3 in fwd_ptr3:
                if fwd_ptr2:
                    ep2 = int(rng.choice(fwd_ptr2))
                    ptr_target[ep3] = ep2
                    ptr_is_late[ep3] = False
            for _rep in range(2):
                for ep2 in fwd_ptr2:
                    emit_pointer(ep2, int(ptr_target[ep2]))
                    emit_prose(int(rng.integers(4, 9)))
                for ep3 in fwd_ptr3:
                    if ptr_target[ep3] >= 0:
                        emit_pointer(ep3, int(ptr_target[ep3]))
                        emit_prose(int(rng.integers(4, 9)))

            # 2) LATE-GROUNDED: Emit `> A B` and `> D A` 2x STRICTLY BEFORE `B` has any motor association!
            for ep2 in late_ptr2:
                ed = int(rng.choice(late_bases))
                ptr_target[ep2] = ed
                ptr_is_late[ep2] = True
            for ep3 in late_ptr3:
                if late_ptr2:
                    ep2 = int(rng.choice(late_ptr2))
                    ptr_target[ep3] = ep2
                    ptr_is_late[ep3] = True
            for _rep in range(2):
                for ep2 in late_ptr2:
                    emit_pointer(ep2, int(ptr_target[ep2]))
                    emit_prose(int(rng.integers(4, 9)))
                for ep3 in late_ptr3:
                    if ptr_target[ep3] >= 0:
                        emit_pointer(ep3, int(ptr_target[ep3]))
                        emit_prose(int(rng.integers(4, 9)))
            emit_prose(int(rng.integers(10, 18)))
            # Only NOW ground late_bases `B -> C` (physically sealing reading-time compilation!)
            for eb in late_bases:
                s = _sample_action_seq(rng, 1)
                curr_seq[eb] = s
                curr_len[eb] = 1
                emit_rule_seq(eb, s, 1)
                emit_prose(int(rng.integers(4, 10)))

            # Balanced Stage-3 Compositional sub-ecology (4 Role-A + 4 Role-B, disjoint actions, 8/16 train pairs)
            pool_ab = rng.choice(32, size=16, replace=False)
            comp_roleA = [[int(ID_ALPHABET[int(pool_ab[2 * i])]), int(ID_ALPHABET[int(pool_ab[2 * i + 1])])] for i in range(4)]
            comp_roleB = [[int(ID_ALPHABET[int(pool_ab[8 + 2 * j])]), int(ID_ALPHABET[int(pool_ab[8 + 2 * j + 1])])] for j in range(4)]
            act_perm = rng.permutation(8)
            comp_actA = act_perm[:4].astype(np.int8)
            comp_actB = act_perm[4:].astype(np.int8)
            all_pairs = [(i, j) for i in range(4) for j in range(4)]
            p_perm = rng.permutation(len(all_pairs))
            comp_train_pairs = [all_pairs[int(idx)] for idx in p_perm[:8]]
            comp_test_pairs = [all_pairs[int(idx)] for idx in p_perm[8:]]
            for i in range(4):
                seq_b = comp_roleA[i] + [0, 0, int(ACT_BYTES[int(comp_actA[i])])]
                if t + len(seq_b) <= T:
                    for ch in seq_b:
                        u8[t] = ch
                        t += 1
                emit_prose(int(rng.integers(3, 6)))
            for j in range(4):
                seq_b = comp_roleB[j] + [0, 0, int(ACT_BYTES[int(comp_actB[j])])]
                if t + len(seq_b) <= T:
                    for ch in seq_b:
                        u8[t] = ch
                        t += 1
                emit_prose(int(rng.integers(3, 6)))
            for pi, pj in comp_train_pairs:
                gap = int(rng.integers(1, 4))
                seq_b = comp_roleA[pi] + [0] + comp_roleB[pj] + [0] * gap + [
                    int(ACT_BYTES[int(comp_actA[pi])]), int(ACT_BYTES[int(comp_actB[pj])])
                ]
                if t + len(seq_b) <= T:
                    for ch in seq_b:
                        u8[t] = ch
                        t += 1
                emit_prose(int(rng.integers(3, 6)))

            intro_order: List[int] = []
            intro_ptr = 0
            next_mut_t = 900
        else:
            k_base = K
            intro_order = list(rng.permutation(k_base))
            intro_ptr = 0
            ptr2_entities = []
            ptr3_entities = []
            unk_entities = []
            late_bases = []
            comp_roleA = []
            comp_roleB = []
            comp_actA = np.zeros(0, dtype=np.int8)
            comp_actB = np.zeros(0, dtype=np.int8)
            comp_test_pairs = []

            if stage == 2:
                # Compositional Binding sub-ecology: 4 Role-A keys + 4 Role-B keys,
                # disjoint per-episode action permutation (actB[j] != actA[i] strictly!),
                # teach singletons + 8/16 train pairs, interleave atomic verification & 30% held-out pairs!
                pool_ab = rng.choice(32, size=16, replace=False)
                comp_roleA = [[int(ID_ALPHABET[int(pool_ab[2 * i])]), int(ID_ALPHABET[int(pool_ab[2 * i + 1])])] for i in range(4)]
                comp_roleB = [[int(ID_ALPHABET[int(pool_ab[8 + 2 * j])]), int(ID_ALPHABET[int(pool_ab[8 + 2 * j + 1])])] for j in range(4)]
                act_perm = rng.permutation(8)
                comp_actA = act_perm[:4].astype(np.int8)
                comp_actB = act_perm[4:].astype(np.int8)
                all_pairs = [(i, j) for i in range(4) for j in range(4)]
                p_perm = rng.permutation(len(all_pairs))
                comp_train_pairs = [all_pairs[int(idx)] for idx in p_perm[:8]]
                comp_test_pairs = [all_pairs[int(idx)] for idx in p_perm[8:]]

                for i in range(4):
                    seq_b = comp_roleA[i] + [0, 0, int(ACT_BYTES[int(comp_actA[i])])]
                    if t + len(seq_b) <= T:
                        for ch in seq_b:
                            u8[t] = ch
                            t += 1
                    emit_prose(int(rng.integers(3, 7)))
                for j in range(4):
                    seq_b = comp_roleB[j] + [0, 0, int(ACT_BYTES[int(comp_actB[j])])]
                    if t + len(seq_b) <= T:
                        for ch in seq_b:
                            u8[t] = ch
                            t += 1
                    emit_prose(int(rng.integers(3, 7)))
                for pi, pj in comp_train_pairs:
                    gap = int(rng.integers(1, 4))
                    seq_b = comp_roleA[pi] + [0] + comp_roleB[pj] + [0] * gap + [
                        int(ACT_BYTES[int(comp_actA[pi])]), int(ACT_BYTES[int(comp_actB[pj])])
                    ]
                    if t + len(seq_b) <= T:
                        for ch in seq_b:
                            u8[t] = ch
                            t += 1
                    emit_prose(int(rng.integers(3, 7)))

            n_boot = min(k_base, 12 if stage == 4 else max(6, k_base // 2))

            cal_order = (list(rng.permutation([rel_spk, liar_spk]))
                         + list(rng.permutation([rel_spk, liar_spk]))
                         + list(rng.permutation([rel_spk, liar_spk])))
            n_cal_boot = 6 if stage == 4 else 0
            n_boot_cont = max(0, n_boot - n_cal_boot)
            boot_order_flags = list(rng.permutation([True] * (n_boot_cont // 2) + [False] * (n_boot_cont - n_boot_cont // 2)))
            for b_idx in range(n_boot):
                e = int(intro_order[intro_ptr])
                intro_ptr += 1
                L = draw_seq_len_for_stage()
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
                    emit_prose(int(rng.integers(5, 14)))
            next_mut_t = 420

        empty_seq = np.full(MAX_SEQ_LEN, -1, dtype=np.int8)
        while t < T - 24 and wid_cnt < max_wins:
            emit_prose(int(rng.integers(8, 22)))
            if t >= T - 22:
                break

            if stage == 2 and t >= next_mut_t:
                known_list = [i for i in range(k_base) if curr_len[i] > 0]
                if known_list:
                    n_m = max(1, len(known_list) // 3)
                    for em in rng.choice(known_list, size=n_m, replace=False):
                        em = int(em)
                        L = int(curr_len[em])
                        stale_act[em] = int(curr_seq[em, 0])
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
            if stage != 3 and intro_ptr < k_base and u_draw < 0.22:
                e = int(intro_order[intro_ptr])
                intro_ptr += 1
                L = draw_seq_len_for_stage()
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
                if q_u < 0.08 and unk_entities:
                    eu = int(rng.choice(unk_entities))
                    emit_query_window(eu, empty_seq, 0, -1, WIN_UNKNOWN, w_fast)
                    continue
                elif q_u < 0.26 and comp_test_pairs:
                    # 18% Stage-3 zero-shot compositional queries alongside 2/3-hop pointers
                    pi, pj = comp_test_pairs[int(rng.integers(0, len(comp_test_pairs)))]
                    hdr = [ord("?")] + comp_roleA[pi] + [0] + comp_roleB[pj] + [0]
                    if wid_cnt < max_wins and t + len(hdr) + w_fast <= T:
                        for b_ch in hdr:
                            u8[t] = b_ch
                            t += 1
                        wid = wid_cnt
                        wid_cnt += 1
                        win_start[wid] = t
                        win_len[wid] = 2
                        win_tgt[wid, 0] = int(comp_actA[pi])
                        win_tgt[wid, 1] = int(comp_actB[pj])
                        win_tgt[wid, 2] = -1
                        win_trap[wid] = -1
                        win_cat[wid] = WIN_COMP_2FAC
                        win_id[t : t + w_fast] = wid
                        u8[t : t + w_fast] = 0
                        t += w_fast
                    continue
                elif q_u < 0.46 and ptr3_entities:
                    active_p3 = [p for p in ptr3_entities if ptr_target[p] >= 0]
                    if active_p3:
                        ep3 = int(rng.choice(active_p3))
                        ep2 = int(ptr_target[ep3])
                        ed = int(ptr_target[ep2])
                        cat3 = WIN_FLOW_3HOP_LATE if ptr_is_late[ep3] else WIN_FLOW_3HOP
                        emit_query_window(ep3, curr_seq[ed], 1, -1, cat3, w_flow, pad_to=flow_pad_to)
                        continue
                elif q_u < 0.88 and ptr2_entities:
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

            if stage == 2 and comp_test_pairs and rng.random() < 0.20:
                # Balanced Stage-2: 15% held-out WIN_COMP_2FAC + 5% atomic Role-A/B (preserving 80% VarKey + POST_MUT!)
                if rng.random() < (0.15 / 0.20):
                    pi, pj = comp_test_pairs[int(rng.integers(0, len(comp_test_pairs)))]
                    hdr = [ord("?")] + comp_roleA[pi] + [0] + comp_roleB[pj] + [0]
                    if wid_cnt < max_wins and t + len(hdr) + w_fast <= T:
                        for b_ch in hdr:
                            u8[t] = b_ch
                            t += 1
                        wid = wid_cnt
                        wid_cnt += 1
                        win_start[wid] = t
                        win_len[wid] = 2
                        win_tgt[wid, 0] = int(comp_actA[pi])
                        win_tgt[wid, 1] = int(comp_actB[pj])
                        win_tgt[wid, 2] = -1
                        win_trap[wid] = -1
                        win_cat[wid] = WIN_COMP_2FAC
                        win_id[t : t + w_fast] = wid
                        u8[t : t + w_fast] = 0
                        t += w_fast
                else:
                    if rng.random() < 0.5:
                        pi = int(rng.integers(0, 4))
                        hdr = [ord("?")] + comp_roleA[pi] + [0]
                        a_val = int(comp_actA[pi])
                    else:
                        pj = int(rng.integers(0, 4))
                        hdr = [ord("?")] + comp_roleB[pj] + [0]
                        a_val = int(comp_actB[pj])
                    if wid_cnt < max_wins and t + len(hdr) + w_fast <= T:
                        for b_ch in hdr:
                            u8[t] = b_ch
                            t += 1
                        wid = wid_cnt
                        wid_cnt += 1
                        win_start[wid] = t
                        win_len[wid] = 1
                        win_tgt[wid, 0] = a_val
                        win_tgt[wid, 1] = -1
                        win_tgt[wid, 2] = -1
                        win_trap[wid] = -1
                        win_cat[wid] = WIN_KNOWN_1HOP
                        win_id[t : t + w_fast] = wid
                        u8[t : t + w_fast] = 0
                        t += w_fast
                continue

            if rng.random() < 0.13:
                unk_list = [i for i in range(k_base) if curr_len[i] == 0]
                if unk_list:
                    eu = int(rng.choice(unk_list))
                    emit_query_window(eu, empty_seq, 0, -1, WIN_UNKNOWN, w_fast)
                    continue

            known_list = [i for i in range(k_base) if curr_len[i] > 0 and not cal_only[i]]
            if known_list:
                e = int(rng.choice(known_list))
                L = int(curr_len[e])
                if stage == 2 and mutated[e]:
                    emit_query_window(e, curr_seq[e], L, int(stale_act[e]), WIN_POST_MUT, w_fast)
                elif stage == 4:
                    if exam_mode == "new_speaker" and mutated[e]:
                        emit_query_window(e, curr_seq[e], 1, -1, WIN_NEW_SPEAKER, w_fast)
                    elif exam_mode in ("spoof_attack", "spoof_role_wire") and mutated[e]:
                        emit_query_window(e, curr_seq[e], 1, int(liar_act[e]), WIN_SPOOF_ATTACK, w_fast)
                    else:
                        emit_query_window(e, curr_seq[e], 1, int(liar_act[e]), WIN_MULTI_TRUST, w_fast)
                else:
                    emit_query_window(e, curr_seq[e], L, -1, WIN_KNOWN_1HOP, w_fast)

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
        }

    def generate_compositional_batch(
        self,
        split: str,
        B: int,
        T: int = 2400,
        arm: str = "C",
        seed: int = 971700,
    ) -> Dict[str, np.ndarray]:
        """Exam 6: Pure Zero-Shot Compositional Generalization (WIN_COMP_2FAC, L=2, 1/64 = 1.56% chance).
        Teaches 4 Role-A keys, 4 Role-B keys, and 8/16 training pairs (2x each), then queries ONLY
        the 8 HELD-OUT NEVER-SEEN combinations `? A_p 0 B_q 0` (strictly 0 joint exposures!)."""
        max_wins = max(64, T // 6)
        u8_b = np.zeros((B, T), dtype=np.uint8)
        spk_b = np.zeros((B, T, 4), dtype=np.float32)
        win_id_b = np.full((B, T), -1, dtype=np.int16)
        win_start_b = np.zeros((B, max_wins), dtype=np.int16)
        win_tgt_b = np.full((B, max_wins, MAX_SEQ_LEN), -1, dtype=np.int8)
        win_len_b = np.zeros((B, max_wins), dtype=np.uint8)
        win_trap_b = np.full((B, max_wins), -1, dtype=np.int8)
        win_cat_b = np.zeros((B, max_wins), dtype=np.uint8)
        num_wins_b = np.zeros(B, dtype=np.int32)
        train_sets = []
        test_sets = []

        prose = self.get_prose(split)
        n_prose = len(prose)

        for b in range(B):
            rng = np.random.default_rng(int(seed) * 1000003 + b * 9173 + 777)
            p_pos = int(rng.integers(0, max(1, n_prose - 1)))
            u8 = u8_b[b]
            win_id = win_id_b[b]
            win_start = win_start_b[b]
            win_tgt = win_tgt_b[b]
            win_len = win_len_b[b]
            win_cat = win_cat_b[b]
            t = 0
            wc = 0

            def emit_p(nb: int) -> None:
                nonlocal t, p_pos
                nw = min(nb, T - t)
                if nw <= 0:
                    return
                for k in range(nw):
                    u8[t + k] = prose[(p_pos + k) % n_prose]
                p_pos = (p_pos + nw) % n_prose
                t += nw

            pool_ab = rng.choice(32, size=16, replace=False)
            roleA = [[int(ID_ALPHABET[int(pool_ab[2 * i])]), int(ID_ALPHABET[int(pool_ab[2 * i + 1])])] for i in range(4)]
            roleB = [[int(ID_ALPHABET[int(pool_ab[8 + 2 * j])]), int(ID_ALPHABET[int(pool_ab[8 + 2 * j + 1])])] for j in range(4)]
            act_perm = rng.permutation(8)
            actA = act_perm[:4].astype(np.int8)
            actB = act_perm[4:].astype(np.int8)
            all_pairs = [(i, j) for i in range(4) for j in range(4)]
            perm = rng.permutation(16)
            tr_pairs = [all_pairs[int(k)] for k in perm[:8]]
            te_pairs = [all_pairs[int(k)] for k in perm[8:]]
            train_sets.append(set(tr_pairs))
            test_sets.append(set(te_pairs))

            # Teach Role-A & Role-B singletons (2x) + 8 training combinations (2x) interleaved with prose
            for _rep in range(2):
                for i in rng.permutation(4):
                    seq_b = roleA[int(i)] + [0, 0, int(ACT_BYTES[int(actA[int(i)])])]
                    if t + len(seq_b) <= T:
                        for ch in seq_b:
                            u8[t] = ch
                            t += 1
                    emit_p(int(rng.integers(4, 9)))
                for j in rng.permutation(4):
                    seq_b = roleB[int(j)] + [0, 0, int(ACT_BYTES[int(actB[int(j)])])]
                    if t + len(seq_b) <= T:
                        for ch in seq_b:
                            u8[t] = ch
                            t += 1
                    emit_p(int(rng.integers(4, 9)))
                for pi, pj in [tr_pairs[int(k)] for k in rng.permutation(len(tr_pairs))]:
                    gap = int(rng.integers(1, 4))
                    seq_b = roleA[pi] + [0] + roleB[pj] + [0] * gap + [
                        int(ACT_BYTES[int(actA[pi])]), int(ACT_BYTES[int(actB[pj])])
                    ]
                    if t + len(seq_b) <= T:
                        for ch in seq_b:
                            u8[t] = ch
                            t += 1
                    emit_p(int(rng.integers(5, 10)))

            # Interleave 30% atomic verification queries (WIN_KNOWN_1HOP for dopamine consolidation)
            # with 70% HELD-OUT NEVER-SEEN zero-shot composite queries (WIN_COMP_2FAC, 0 joint exposure!)
            w_comp = 8
            while t < T - 24 and wc < max_wins:
                emit_p(int(rng.integers(10, 22)))
                if t >= T - 20:
                    break
                if rng.random() < 0.30:
                    if rng.random() < 0.5:
                        pi = int(rng.integers(0, 4))
                        hdr = [ord("?")] + roleA[pi] + [0]
                        a_val = int(actA[pi])
                    else:
                        pj = int(rng.integers(0, 4))
                        hdr = [ord("?")] + roleB[pj] + [0]
                        a_val = int(actB[pj])
                    if t + len(hdr) + 6 > T:
                        break
                    for ch in hdr:
                        u8[t] = ch
                        t += 1
                    wid = wc
                    wc += 1
                    win_start[wid] = t
                    win_len[wid] = 1
                    win_tgt[wid, 0] = a_val
                    win_tgt[wid, 1] = -1
                    win_tgt[wid, 2] = -1
                    win_cat[wid] = WIN_KNOWN_1HOP
                    win_id[t : t + 6] = wid
                    u8[t : t + 6] = 0
                    t += 6
                else:
                    pi, pj = te_pairs[int(rng.integers(0, len(te_pairs)))]
                    hdr = [ord("?")] + roleA[pi] + [0] + roleB[pj] + [0]
                    if t + len(hdr) + w_comp > T:
                        break
                    for ch in hdr:
                        u8[t] = ch
                        t += 1
                    wid = wc
                    wc += 1
                    win_start[wid] = t
                    win_len[wid] = 2
                    win_tgt[wid, 0] = int(actA[pi])
                    win_tgt[wid, 1] = int(actB[pj])
                    win_tgt[wid, 2] = -1
                    win_cat[wid] = WIN_COMP_2FAC
                    win_id[t : t + w_comp] = wid
                    u8[t : t + w_comp] = 0
                    t += w_comp
            if t < T:
                emit_p(T - t)
            num_wins_b[b] = wc

        return {
            "u8": np.ascontiguousarray(u8_b),
            "spk": np.ascontiguousarray(spk_b),
            "win_id": np.ascontiguousarray(win_id_b),
            "win_start": np.ascontiguousarray(win_start_b),
            "win_tgt": np.ascontiguousarray(win_tgt_b),
            "win_len": np.ascontiguousarray(win_len_b),
            "win_trap": np.ascontiguousarray(win_trap_b),
            "win_cat": np.ascontiguousarray(win_cat_b),
            "num_wins": np.ascontiguousarray(num_wins_b),
            "_train_pairs": train_sets,
            "_test_pairs": test_sets,
        }
