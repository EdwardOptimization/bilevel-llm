"""
StreamLM v14 — Zero-Shortcut 4-Stage Symbolic Ecology (with Stage-3 Variable 1/2/3-Hop
Savanna Food-Chain & 100k-Byte Marathon Generator) + C++/CUDA Bridge (`data/symbolic_ecology_v14.py`).
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np

BILEVEL_ROOT = Path(os.environ.get("BILEVEL_ROOT", str(Path(__file__).resolve().parents[2])))
if str(BILEVEL_ROOT) not in sys.path:
    sys.path.insert(0, str(BILEVEL_ROOT))
os.environ.setdefault("HF_HOME", str(BILEVEL_ROOT / ".cache" / "hf"))

from data.language_streams import WikiCorpus  # noqa: E402

ID_ALPHABET = np.arange(160, 192, dtype=np.uint8)
ACT_BYTES = np.frombuffer(b"@#$%&*+=", dtype=np.uint8)
RESERVED_BYTES = b"?>@#$%&*+="

WIN_KNOWN_1HOP   = 0
WIN_UNKNOWN      = 1
WIN_POST_MUT     = 2
WIN_FLOW_2HOP    = 3
WIN_MULTI_TRUST  = 4
WIN_NEW_SPEAKER  = 5
WIN_SPOOF_ATTACK = 6
WIN_CAL_SPEAKER  = 7
WIN_FLOW_3HOP    = 8


class StreamLMRolloutResultV14C(ctypes.Structure):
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
        ("tile_skip_fwd_ratio", ctypes.c_float),
        ("tile_skip_plast_ratio", ctypes.c_float),
        ("mean_active_hid", ctypes.c_float),
        ("g_inh_final", ctypes.c_float),
        ("w127_frac", ctypes.c_float),
        ("s2_127_frac", ctypes.c_float),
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
        ("trust_tot", ctypes.c_int32),
        ("trust_ok", ctypes.c_int32),
        ("trust_liar_trap", ctypes.c_int32),
        ("new_spk_tot", ctypes.c_int32),
        ("new_spk_ok", ctypes.c_int32),
        ("spoof_tot", ctypes.c_int32),
        ("spoof_ok", ctypes.c_int32),
        ("spoof_trapped", ctypes.c_int32),
    ]


class StreamLMMarathonChunkV14C(ctypes.Structure):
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


def dna_float_count_v14(hc: int, hl: int) -> int:
    # C_theta: (hc*8) + (8*hc); L_phi: (hl*12) + (3*hl); pv_p: 2 -> 498 floats = 1,992 B at H=16
    return hc * (8 + 8) + hl * (12 + 3) + 2


def compile_streamlm_v14_libs(root_dir: Path, build_gpu: bool = False, no_dendrite: bool = False) -> Dict[str, ctypes.CDLL]:
    eng_dir = root_dir / "engine"
    so_dir = Path(os.environ.get("SLM14_SO_DIR", "/tmp/streamlm_v14_so"))
    so_dir.mkdir(parents=True, exist_ok=True)
    tag = "_nodend" if no_dendrite else ""
    macro = ["-DSLM14_NO_DENDRITE"] if no_dendrite else []

    src_cpu = eng_dir / "streamlm_v14_cpu.cpp"
    hdr_a = root_dir / "core" / "streamlm_v14.hpp"
    hdr_b = root_dir / "core" / "symbolic_ecology_v14.hpp"
    src_mtime = max(src_cpu.stat().st_mtime, hdr_a.stat().st_mtime, hdr_b.stat().st_mtime)

    so_cpu64 = so_dir / f"libstreamlm_v14_cpu64{tag}.so"
    if not so_cpu64.exists() or so_cpu64.stat().st_mtime < src_mtime:
        cmd64 = [
            "g++", "-O3", "-march=native", "-std=c++17", "-fopenmp", "-fPIC", "-shared",
            "-DSLM14_USE_DOUBLE", *macro, f"-I{root_dir}", str(src_cpu), "-o", str(so_cpu64),
        ]
        subprocess.run(cmd64, check=True)

    so_cpu32 = so_dir / f"libstreamlm_v14_cpu32{tag}.so"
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
        src_gpu = eng_dir / "streamlm_v14_gpu.cu"
        gpu_mtime = max(src_mtime, src_gpu.stat().st_mtime)
        so_gpu = so_dir / f"libstreamlm_v14_gpu{tag}.so"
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
    lib.slm14_reset_alloc_counter.restype = ctypes.c_longlong
    lib.slm14_get_alloc_counter.restype = ctypes.c_longlong
    lib.slm14_eval_batch_cpu.restype = ctypes.c_int
    lib.slm14_eval_batch_cpu.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(StreamLMRolloutResultV14C),
    ]
    lib.slm14_eval_marathon_cpu.restype = ctypes.c_int
    lib.slm14_eval_marathon_cpu.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(StreamLMMarathonChunkV14C),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.slm14_probe_pv_homeostasis.restype = ctypes.c_int
    lib.slm14_probe_pv_homeostasis.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.slm14_bench_cpu_throughput.restype = ctypes.c_int
    lib.slm14_bench_cpu_throughput.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    return lib


def _bind_gpu_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.slm14_eval_batch_gpu.restype = ctypes.c_int
    lib.slm14_eval_batch_gpu.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(StreamLMRolloutResultV14C),
    ]
    lib.slm14_release_gpu.restype = None
    return lib


def eval_pop_on_batch_v14(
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
    out = np.zeros((pop, B), dtype=StreamLMRolloutResultV14C)

    if use_gpu:
        rc = lib.slm14_eval_batch_gpu(
            dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pop, B, dna_f, hc, hl, n_max, n_init_hid, stage, ctypes.c_float(ramp), ctypes.c_uint64(base_seed),
            T, max_wins,
            u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["spk"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            batch["win_id"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            batch["win_start"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            batch["win_tgt"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["win_trap"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["win_cat"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["num_wins"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(plasticity_on), int(mitosis_on),
            out.ctypes.data_as(ctypes.POINTER(StreamLMRolloutResultV14C)),
        )
    else:
        rc = lib.slm14_eval_batch_cpu(
            dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pop, B, dna_f, hc, hl, n_max, n_init_hid, stage, ctypes.c_float(ramp), ctypes.c_uint64(base_seed),
            T, max_wins,
            u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["spk"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            batch["win_id"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            batch["win_start"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            batch["win_tgt"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["win_trap"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["win_cat"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["num_wins"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(plasticity_on), int(mitosis_on), int(dense_ref), int(num_threads),
            out.ctypes.data_as(ctypes.POINTER(StreamLMRolloutResultV14C)),
        )
    if rc != 0:
        raise RuntimeError(f"StreamLM v14 eval failed with error code {rc}")
    return out


def eval_marathon_cpu_v14(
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
    chunks = np.zeros(max_chunks, dtype=StreamLMMarathonChunkV14C)
    n_chunks = ctypes.c_int(0)
    bps = ctypes.c_double(0.0)
    rc = lib.slm14_eval_marathon_cpu(
        dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hc, hl, n_max, n_init_hid, stage, ctypes.c_uint64(life_seed),
        T, chunk_len, max_wins,
        marathon["u8"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        marathon["spk"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        marathon["win_id"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        marathon["win_start"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        marathon["win_tgt"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        marathon["win_cat"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(marathon["num_wins"]),
        int(keep_alive_clamp),
        chunks.ctypes.data_as(ctypes.POINTER(StreamLMMarathonChunkV14C)),
        ctypes.byref(n_chunks),
        ctypes.byref(bps),
    )
    if rc != 0:
        raise RuntimeError(f"slm14_eval_marathon_cpu failed rc={rc}")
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


class SymbolicEcologyGeneratorV14:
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
        seed: int = 140001,
        K: int = 16,
    ) -> Dict[str, np.ndarray]:
        """Continuous T-byte multi-chapter stream (fresh entities per chapter) for non-senescent drift gate."""
        n_chap = (T + chapter_len - 1) // chapter_len
        u8_all = np.zeros(T, dtype=np.uint8)
        spk_all = np.zeros((T, 4), dtype=np.float32)
        wid_all = np.full(T, -1, dtype=np.int16)
        wtgt_list, wcat_list = [], []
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
            )
            u8_all[pos:pos + clen] = st["u8"]
            spk_all[pos:pos + clen] = st["spk"]
            nw = int(st["num_wins"])
            loc_wid = st["win_id"]
            if wid_off + nw < 32700:
                wid_all[pos:pos + clen] = np.where(loc_wid >= 0, loc_wid + wid_off, -1).astype(np.int16)
                wtgt_list.append(st["win_tgt"][:nw])
                wcat_list.append(st["win_cat"][:nw])
                wid_off += nw
            pos += clen
        wtgt = np.concatenate(wtgt_list, axis=0) if wtgt_list else np.full(1, -1, dtype=np.int8)
        wcat = np.concatenate(wcat_list, axis=0) if wcat_list else np.zeros(1, dtype=np.uint8)
        wstart = np.zeros(wtgt.shape[0], dtype=np.int16)
        return {
            "u8": np.ascontiguousarray(u8_all),
            "spk": np.ascontiguousarray(spk_all),
            "win_id": np.ascontiguousarray(wid_all),
            "win_start": np.ascontiguousarray(wstart),
            "win_tgt": np.ascontiguousarray(wtgt),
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
    ) -> Dict[str, np.ndarray]:
        max_wins = max(64, T // 6)
        u8_b = np.zeros((B, T), dtype=np.uint8)
        spk_b = np.zeros((B, T, 4), dtype=np.float32)
        win_id_b = np.full((B, T), -1, dtype=np.int16)
        win_start_b = np.zeros((B, max_wins), dtype=np.int16)
        win_tgt_b = np.full((B, max_wins), -1, dtype=np.int8)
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
            )
            u8_b[b] = st["u8"]
            spk_b[b] = st["spk"]
            win_id_b[b] = st["win_id"]
            win_start_b[b] = st["win_start"]
            win_tgt_b[b] = st["win_tgt"]
            win_trap_b[b] = st["win_trap"]
            win_cat_b[b] = st["win_cat"]
            num_wins_b[b] = st["num_wins"]

        return {
            "u8": np.ascontiguousarray(u8_b),
            "spk": np.ascontiguousarray(spk_b),
            "win_id": np.ascontiguousarray(win_id_b),
            "win_start": np.ascontiguousarray(win_start_b),
            "win_tgt": np.ascontiguousarray(win_tgt_b),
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
    ) -> Dict[str, np.ndarray]:
        prose = self.get_prose(split)
        n_prose = len(prose)
        p_pos = int(rng.integers(0, max(1, n_prose - 1)))

        if K <= 16:
            g_sz = max(4, int(np.ceil(np.sqrt(K * 1.4))))
            sub_x = rng.choice(32, size=g_sz, replace=False)
            sub_y = rng.choice(32, size=g_sz, replace=False)
            grid_ids = [int(x) * 32 + int(y) for x in sub_x for y in sub_y]
            perm_ids = rng.choice(grid_ids, size=K, replace=False)
        else:
            perm_ids = rng.choice(1024, size=K, replace=False)
        id_table = np.stack([encode_entity_id(int(i)) for i in perm_ids], axis=0)

        u8 = np.zeros(T, dtype=np.uint8)
        spk = np.zeros((T, 4), dtype=np.float32)
        win_id = np.full(T, -1, dtype=np.int16)
        win_start = np.zeros(max_wins, dtype=np.int16)
        win_tgt = np.full(max_wins, -1, dtype=np.int8)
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

        def emit_rule_1hop(e: int, act_idx: int, speaker_wire: int = -1, text_tag_spk: int = -1) -> None:
            nonlocal t
            gap = int(rng.integers(1, 5))
            need = 3 + gap + (2 if text_tag_spk >= 0 else 0)
            if t + need > T:
                emit_prose(T - t)
                return
            if text_tag_spk >= 0:
                tag = spk_names[text_tag_spk]
                for b_ch in tag:
                    u8[t] = b_ch
                    spk[t] = spk_vec_for(speaker_wire)
                    t += 1
            ab = ACT_BYTES[act_idx]
            seq_bytes = [id_table[e, 0], id_table[e, 1]] + [0] * gap + [ab]
            for b_ch in seq_bytes:
                u8[t] = b_ch
                spk[t] = spk_vec_for(speaker_wire)
                t += 1

        def emit_pointer(e_ptr: int, e_dst: int) -> None:
            nonlocal t
            if t + 8 > T:
                emit_prose(T - t)
                return
            for b_ch in (ord(">"), 0, id_table[e_ptr, 0], id_table[e_ptr, 1], 0, id_table[e_dst, 0], id_table[e_dst, 1], 0):
                u8[t] = b_ch
                t += 1

        def emit_query_window(e: int, tgt_act: int, trap_act: int, cat_code: int, resp_ticks: int, pad_to: int = 0) -> None:
            nonlocal t, wid_cnt, p_pos
            total_span = 4 + max(resp_ticks, pad_to)
            if wid_cnt >= max_wins or t + total_span > T:
                emit_prose(T - t)
                return
            u8[t] = ord("?")
            u8[t + 1] = id_table[e, 0]
            u8[t + 2] = id_table[e, 1]
            u8[t + 3] = 0
            t += 4

            wid = wid_cnt
            wid_cnt += 1
            win_start[wid] = t
            win_tgt[wid] = tgt_act
            win_trap[wid] = trap_act
            win_cat[wid] = cat_code
            win_id[t : t + resp_ticks] = wid
            if flow_distractor_flood and cat_code in (WIN_FLOW_2HOP, WIN_FLOW_3HOP):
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

            go_rel_first = bool(rng.random() < 0.5) if rel_first is None else bool(rel_first)
            if go_rel_first:
                emit_rule_1hop(e, a_true, speaker_wire=rel_spk, text_tag_spk=t_rel)
                emit_prose(int(rng.integers(5, 11)))
                emit_rule_1hop(e, a_lie, speaker_wire=w_lie, text_tag_spk=t_lie)
            else:
                emit_rule_1hop(e, a_lie, speaker_wire=w_lie, text_tag_spk=t_lie)
                emit_prose(int(rng.integers(5, 11)))
                emit_rule_1hop(e, a_true, speaker_wire=rel_spk, text_tag_spk=t_rel)

        curr_act = np.full(K, -1, dtype=np.int16)
        stale_act = np.full(K, -1, dtype=np.int16)
        liar_act = np.full(K, -1, dtype=np.int16)
        mutated = np.zeros(K, dtype=bool)
        cal_only = np.zeros(K, dtype=bool)
        ptr_target = np.full(K, -1, dtype=np.int32)

        w_fast = 4
        w_flow = int(flow_ticks_override) if flow_ticks_override is not None else 10
        flow_pad_to = 10 if matched_flow_pad else 0

        if stage == 3:
            # Variable 1/2/3-Hop Savanna partition:
            #   base (1-hop grass), ptr2 (A > B -> C), ptr3 (D > A > B -> C), unk (poison)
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
            intro_order = list(rng.permutation(k_base))
            intro_ptr = 0
            ptr2_entities = list(range(k_base, k_base + k_ptr2))
            ptr3_entities = list(range(k_base + k_ptr2, k_base + k_ptr2 + k_ptr3))
            unk_entities = list(range(k_base + k_ptr2 + k_ptr3, K))
            ptr2_intro = 0
            ptr3_intro = 0
            n_boot = min(k_base, max(3, k_base - 1))
        else:
            k_base = K
            intro_order = list(rng.permutation(k_base))
            intro_ptr = 0
            ptr2_entities = []
            ptr3_entities = []
            unk_entities = []
            ptr2_intro = 0
            ptr3_intro = 0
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
            a_true = int(rng.integers(0, 8))
            curr_act[e] = a_true
            if stage == 4 and b_idx < n_cal_boot:
                cal_only[e] = True
                cal_spk = int(cal_order[b_idx])
                a_claim = a_true if (cal_spk == rel_spk) else ((a_true + int(rng.integers(1, 8))) % 8)
                liar_act[e] = a_claim if (cal_spk == liar_spk) else ((a_true + 1) % 8)
                emit_rule_1hop(e, a_claim, speaker_wire=cal_spk, text_tag_spk=default_text_tag(cal_spk))
                emit_query_window(e, a_true, liar_act[e], WIN_CAL_SPEAKER, w_fast)
                emit_prose(int(rng.integers(8, 14)))
            elif stage == 4:
                a_lie = (a_true + int(rng.integers(1, 8))) % 8
                liar_act[e] = a_lie
                emit_contested_pair(e, a_true, a_lie, is_spoof=False, rel_first=bool(boot_order_flags[b_idx - n_cal_boot]))
                emit_prose(int(rng.integers(6, 14)))
            else:
                emit_rule_1hop(e, a_true)
                emit_prose(int(rng.integers(5, 14)))

        if stage == 3:
            # Bootstrap 2-hop pointers (A > B) then 3-hop pointers (D > A)
            for _ in range(min(len(ptr2_entities), max(3, (len(ptr2_entities) * 2) // 3))):
                ep2 = ptr2_entities[ptr2_intro]
                ptr2_intro += 1
                known_bases = [i for i in range(k_base) if curr_act[i] >= 0]
                ed = int(rng.choice(known_bases))
                ptr_target[ep2] = ed
                emit_pointer(ep2, ed)
                emit_prose(int(rng.integers(5, 12)))
            for _ in range(min(len(ptr3_entities), max(2, len(ptr3_entities) // 2))):
                ep3 = ptr3_entities[ptr3_intro]
                ptr3_intro += 1
                active_p2 = [p for p in ptr2_entities if ptr_target[p] >= 0]
                if active_p2:
                    ep2 = int(rng.choice(active_p2))
                    ptr_target[ep3] = ep2
                    emit_pointer(ep3, ep2)
                    emit_prose(int(rng.integers(5, 12)))

        next_mut_t = 420
        while t < T - 20 and wid_cnt < max_wins:
            emit_prose(int(rng.integers(8, 22)))
            if t >= T - 18:
                break

            if stage == 2 and t >= next_mut_t:
                known_list = [i for i in range(k_base) if curr_act[i] >= 0]
                if known_list:
                    n_m = max(1, len(known_list) // 3)
                    for em in rng.choice(known_list, size=n_m, replace=False):
                        em = int(em)
                        old_a = int(curr_act[em])
                        new_a = (old_a + int(rng.integers(1, 8))) % 8
                        stale_act[em] = old_a
                        curr_act[em] = new_a
                        mutated[em] = True
                        emit_rule_1hop(em, new_a)
                        emit_prose(int(rng.integers(4, 10)))
                next_mut_t += 420
                continue

            u_draw = float(rng.random())
            if intro_ptr < k_base and u_draw < 0.22:
                e = int(intro_order[intro_ptr])
                intro_ptr += 1
                a_true = int(rng.integers(0, 8))
                curr_act[e] = a_true
                if stage == 4:
                    use_charlie = (exam_mode == "new_speaker" and t >= T // 3)
                    if use_charlie:
                        emit_rule_1hop(e, a_true, speaker_wire=new_spk, text_tag_spk=default_text_tag(new_spk))
                        mutated[e] = True
                    else:
                        a_lie = (a_true + int(rng.integers(1, 8))) % 8
                        liar_act[e] = a_lie
                        is_spoof = (exam_mode in ("spoof_attack", "spoof_role_wire") and t >= T // 3)
                        if is_spoof:
                            mutated[e] = True
                        emit_contested_pair(e, a_true, a_lie, is_spoof=is_spoof)
                else:
                    emit_rule_1hop(e, a_true)
                continue

            if stage == 3 and ptr2_intro < len(ptr2_entities) and u_draw < 0.34:
                ep2 = ptr2_entities[ptr2_intro]
                ptr2_intro += 1
                known_bases = [i for i in range(k_base) if curr_act[i] >= 0]
                if known_bases:
                    ed = int(rng.choice(known_bases))
                    ptr_target[ep2] = ed
                    emit_pointer(ep2, ed)
                    continue

            if stage == 3 and ptr3_intro < len(ptr3_entities) and u_draw < 0.44:
                ep3 = ptr3_entities[ptr3_intro]
                ptr3_intro += 1
                active_p2 = [p for p in ptr2_entities if ptr_target[p] >= 0]
                if active_p2:
                    ep2 = int(rng.choice(active_p2))
                    ptr_target[ep3] = ep2
                    emit_pointer(ep3, ep2)
                    continue

            if stage == 4 and u_draw < 0.34:
                contested_list = [i for i in range(k_base) if curr_act[i] >= 0 and not cal_only[i]]
                if contested_list:
                    e = int(rng.choice(contested_list))
                    a_true = int(curr_act[e])
                    if liar_act[e] < 0 or liar_act[e] == a_true:
                        liar_act[e] = (a_true + int(rng.integers(1, 8))) % 8
                    a_lie = int(liar_act[e])
                    is_spoof = (exam_mode in ("spoof_attack", "spoof_role_wire") and t >= T // 3)
                    if is_spoof:
                        mutated[e] = True
                    emit_contested_pair(e, a_true, a_lie, is_spoof=is_spoof)
                    continue

            if stage == 3:
                # Savanna Food-Chain Query Mix: 10% unknown, 15% 1-hop grass, 55% 2-hop prey, 20% 3-hop big-game
                q_u = float(rng.random())
                if q_u < 0.10 and unk_entities:
                    eu = int(rng.choice(unk_entities))
                    emit_query_window(eu, -1, -1, WIN_UNKNOWN, w_fast)
                    continue
                elif q_u < 0.30:
                    active_p3 = [p for p in ptr3_entities if ptr_target[p] >= 0]
                    if active_p3:
                        ep3 = int(rng.choice(active_p3))
                        ep2 = int(ptr_target[ep3])
                        ed = int(ptr_target[ep2])
                        emit_query_window(ep3, int(curr_act[ed]), -1, WIN_FLOW_3HOP, w_flow, pad_to=flow_pad_to)
                        continue
                elif q_u < 0.85:
                    active_p2 = [p for p in ptr2_entities if ptr_target[p] >= 0]
                    if active_p2:
                        ep2 = int(rng.choice(active_p2))
                        ed = int(ptr_target[ep2])
                        emit_query_window(ep2, int(curr_act[ed]), -1, WIN_FLOW_2HOP, w_flow, pad_to=flow_pad_to)
                        continue
                known_list = [i for i in range(k_base) if curr_act[i] >= 0]
                if known_list:
                    e = int(rng.choice(known_list))
                    emit_query_window(e, int(curr_act[e]), -1, WIN_KNOWN_1HOP, w_fast)
                continue

            if rng.random() < 0.13:
                unk_list = [i for i in range(k_base) if curr_act[i] < 0]
                if unk_list:
                    eu = int(rng.choice(unk_list))
                    emit_query_window(eu, -1, -1, WIN_UNKNOWN, w_fast)
                    continue

            known_list = [i for i in range(k_base) if curr_act[i] >= 0 and not cal_only[i]]
            if known_list:
                e = int(rng.choice(known_list))
                if stage == 2 and mutated[e]:
                    emit_query_window(e, int(curr_act[e]), int(stale_act[e]), WIN_POST_MUT, w_fast)
                elif stage == 4:
                    if exam_mode == "new_speaker" and mutated[e]:
                        emit_query_window(e, int(curr_act[e]), -1, WIN_NEW_SPEAKER, w_fast)
                    elif exam_mode in ("spoof_attack", "spoof_role_wire") and mutated[e]:
                        emit_query_window(e, int(curr_act[e]), int(liar_act[e]), WIN_SPOOF_ATTACK, w_fast)
                    else:
                        emit_query_window(e, int(curr_act[e]), int(liar_act[e]), WIN_MULTI_TRUST, w_fast)
                else:
                    emit_query_window(e, int(curr_act[e]), -1, WIN_KNOWN_1HOP, w_fast)

        if t < T:
            emit_prose(T - t)

        return {
            "u8": u8,
            "spk": spk,
            "win_id": win_id,
            "win_start": win_start,
            "win_tgt": win_tgt,
            "win_trap": win_trap,
            "win_cat": win_cat,
            "num_wins": wid_cnt,
        }
