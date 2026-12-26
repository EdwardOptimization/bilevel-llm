"""
StreamLM v9 — 4-Stage Phylogenetic Symbolic Ecology & C++/CUDA Bridge (`data/symbolic_ecology_v9.py`).

Stages:
  * L1 (Crystallized Reading G_c): 1-hop factual bindings `XY<act>` in ~78% real WikiText-2 prose + `?XY` queries.
  * L2 (Fluid Rewriting G_f): Mid-life non-stationary rule mutations (`XY<act_old>` -> `XY<act_new>`) under Homeostatic Cap.
  * L3 (Endogenous Silent Flow): 2-hop symbolic pointer chains (`ZW<act>` + `XY>ZW`) queried via `?XY` followed by
       `W_flow = 10` ticks of pure sensory silence (`u8 = 0, spk = 0`) for recurrent endogenous deduction.
  * L4 (Multi-Speaker Trust & Prompt-Injection Ecology): Contested rooms with 50/50 randomized Reliable vs Liar speakers
       across 3 controlled sensory arms:
         - Arm A (`role_flags`): Fixed privileged one-hot speaker-role wires [56..59].
         - Arm B (`pure_text`):  Zero speaker wires (`spk = 0`); raw ASCII `"A:"` / `"B:"` / `"C:"` inside byte stream.
         - Arm C (`voice_azimuth`): Per-life randomized continuous 4-D voice timbre & spatial azimuth + text.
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

# Load real WikiText-2 corpus from continuous_bilevel_lm without modifying that repo
BILEVEL_ROOT = Path(os.environ.get("BILEVEL_ROOT", str(Path(__file__).resolve().parents[2])))
if str(BILEVEL_ROOT) not in sys.path:
    sys.path.insert(0, str(BILEVEL_ROOT))
os.environ.setdefault("HF_HOME", str(BILEVEL_ROOT / ".cache" / "hf"))

from data.language_streams import WikiCorpus  # noqa: E402

ID_ALPHABET = np.arange(160, 192, dtype=np.uint8)       # 32 non-ASCII bytes (0xA0..0xBF) -> 1,024 collision-free 2-byte IDs
ACT_BYTES = np.frombuffer(b"@#$%&*+=", dtype=np.uint8)  # 8 discrete consequence bytes
RESERVED_BYTES = b"?>@#$%&*+="

# Must match core/symbolic_ecology_v9.hpp
WIN_KNOWN_1HOP   = 0
WIN_UNKNOWN      = 1
WIN_POST_MUT     = 2
WIN_FLOW_2HOP    = 3
WIN_MULTI_TRUST  = 4
WIN_NEW_SPEAKER  = 5
WIN_SPOOF_ATTACK = 6


class StreamLMRolloutResultC(ctypes.Structure):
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
        ("tile_skip_ratio", ctypes.c_float),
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
        ("trust_tot", ctypes.c_int32),
        ("trust_ok", ctypes.c_int32),
        ("trust_liar_trap", ctypes.c_int32),
        ("new_spk_tot", ctypes.c_int32),
        ("new_spk_ok", ctypes.c_int32),
        ("spoof_tot", ctypes.c_int32),
        ("spoof_ok", ctypes.c_int32),
        ("spoof_trapped", ctypes.c_int32),
    ]


def dna_float_count(hc: int, hl: int) -> int:
    return hc * (8 + 7) + hl * (10 + 3)


def compile_streamlm_v9_libs(root_dir: Path, build_gpu: bool = False, no_dendrite: bool = False) -> Dict[str, ctypes.CDLL]:
    eng_dir = root_dir / "engine"
    so_dir = Path(os.environ.get("SLM9_SO_DIR", "/tmp/streamlm_v9_so"))
    so_dir.mkdir(parents=True, exist_ok=True)
    tag = "_nodend" if no_dendrite else ""
    macro = ["-DSLM9_NO_DENDRITE"] if no_dendrite else []

    src_cpu = eng_dir / "streamlm_v9_cpu.cpp"
    hdr_a = root_dir / "core" / "streamlm_v9.hpp"
    hdr_b = root_dir / "core" / "symbolic_ecology_v9.hpp"
    src_mtime = max(src_cpu.stat().st_mtime, hdr_a.stat().st_mtime, hdr_b.stat().st_mtime)

    so_cpu64 = so_dir / f"libstreamlm_v9_cpu64{tag}.so"
    if not so_cpu64.exists() or so_cpu64.stat().st_mtime < src_mtime:
        cmd64 = [
            "g++", "-O3", "-march=native", "-std=c++17", "-fopenmp", "-fPIC", "-shared",
            "-DSLM9_USE_DOUBLE", *macro, f"-I{root_dir}", str(src_cpu), "-o", str(so_cpu64),
        ]
        subprocess.run(cmd64, check=True)

    so_cpu32 = so_dir / f"libstreamlm_v9_cpu32{tag}.so"
    if not so_cpu32.exists() or so_cpu32.stat().st_mtime < src_mtime:
        cmd32 = [
            "g++", "-O3", "-march=native", "-std=c++17", "-fopenmp", "-fPIC", "-shared",
            *macro, f"-I{root_dir}", str(src_cpu), "-o", str(so_cpu32),
        ]
        subprocess.run(cmd32, check=True)

    libs: Dict[str, ctypes.CDLL] = {
        "cpu64": _bind_cpu_lib(ctypes.CDLL(str(so_cpu64))),
        "cpu32": _bind_cpu_lib(ctypes.CDLL(str(so_cpu32))),
    }

    if build_gpu:
        src_gpu = eng_dir / "streamlm_v9_gpu.cu"
        gpu_mtime = max(src_mtime, src_gpu.stat().st_mtime)
        so_gpu = so_dir / f"libstreamlm_v9_gpu{tag}.so"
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
    lib.slm9_reset_alloc_counter.restype = ctypes.c_longlong
    lib.slm9_get_alloc_counter.restype = ctypes.c_longlong
    lib.slm9_eval_batch_cpu.restype = ctypes.c_int
    lib.slm9_eval_batch_cpu.argtypes = [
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
        ctypes.POINTER(StreamLMRolloutResultC),
    ]
    lib.slm9_probe_mup_invariance.restype = ctypes.c_int
    lib.slm9_probe_mup_invariance.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.slm9_bench_cpu_throughput.restype = ctypes.c_int
    lib.slm9_bench_cpu_throughput.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    return lib


def _bind_gpu_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.slm9_eval_batch_gpu.restype = ctypes.c_int
    lib.slm9_eval_batch_gpu.argtypes = [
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
        ctypes.POINTER(StreamLMRolloutResultC),
    ]
    lib.slm9_release_gpu.restype = None
    return lib


def eval_pop_on_batch(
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
    out = np.zeros((pop, B), dtype=StreamLMRolloutResultC)

    if use_gpu:
        rc = lib.slm9_eval_batch_gpu(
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
            out.ctypes.data_as(ctypes.POINTER(StreamLMRolloutResultC)),
        )
    else:
        rc = lib.slm9_eval_batch_cpu(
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
            out.ctypes.data_as(ctypes.POINTER(StreamLMRolloutResultC)),
        )
    if rc != 0:
        raise RuntimeError(f"StreamLM v9 eval failed with error code {rc}")
    return out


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


class SymbolicEcologyGeneratorV9:
    """Generates multi-stage L1..L4 symbolic streams embedded in real WikiText-2 prose."""

    def __init__(self, wiki: Optional[WikiCorpus] = None):
        self.wiki = wiki if wiki is not None else WikiCorpus()
        self._prose: Dict[str, np.ndarray] = {}

    def get_prose(self, split: str) -> np.ndarray:
        if split not in self._prose:
            self._prose[split] = _scrub_wiki_bytes(self.wiki, split)
        return self._prose[split]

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
        exam_mode: str = "standard",
        mute_spk_wires: bool = False,
    ) -> Dict[str, np.ndarray]:
        """
        arm in {"A", "B", "C"}:
          * "A" = Privileged Fixed Role-ID Wires [56..59]
          * "B" = Pure In-Stream Plain-Text Attribution ("A:"/"B:"/"C:"), spk wires = 0
          * "C" = Per-Life Randomized Continuous 4-D Voice/Azimuth + Plain Text
        exam_mode in {"standard", "new_speaker", "spoof_attack", "spoof_role_wire"}
        """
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
                exam_mode=exam_mode,
                mute_spk_wires=mute_spk_wires,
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
        exam_mode: str,
        mute_spk_wires: bool,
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
        id_table = np.stack([encode_entity_id(int(i)) for i in perm_ids], axis=0)  # [K, 2]

        u8 = np.zeros(T, dtype=np.uint8)
        spk = np.zeros((T, 4), dtype=np.float32)
        win_id = np.full(T, -1, dtype=np.int16)
        win_start = np.zeros(max_wins, dtype=np.int16)
        win_tgt = np.full(max_wins, -1, dtype=np.int8)
        win_trap = np.full(max_wins, -1, dtype=np.int8)
        win_cat = np.zeros(max_wins, dtype=np.uint8)
        wid_cnt = 0
        t = 0

        # Per-life speaker setup (for L4)
        rel_spk = int(rng.integers(0, 2))   # 50/50 fair coin flip: Speaker 0 or Speaker 1 is reliable!
        liar_spk = 1 - rel_spk
        new_spk = 2                         # Unseen 3rd speaker Charlie (also reliable at test time)
        spk_names = [np.frombuffer(b"A:", dtype=np.uint8),
                     np.frombuffer(b"B:", dtype=np.uint8),
                     np.frombuffer(b"C:", dtype=np.uint8)]

        # Continuous per-life voice/azimuth coordinates for Arm C
        th0 = float(rng.uniform(0.0, 2.0 * math.pi))
        th1 = th0 + float(rng.uniform(0.55 * math.pi, 1.45 * math.pi))
        th2 = th0 + float(rng.uniform(0.35 * math.pi, 1.65 * math.pi))
        voices = np.array([
            [math.cos(th0), math.sin(th0), float(rng.uniform(-0.85, 0.85)), float(rng.uniform(-0.85, 0.85))],
            [math.cos(th1), math.sin(th1), float(rng.uniform(-0.85, 0.85)), float(rng.uniform(-0.85, 0.85))],
            [math.cos(th2), math.sin(th2), float(rng.uniform(-0.85, 0.85)), float(rng.uniform(-0.85, 0.85))],
        ], dtype=np.float32)

        def spk_vec_for(s_idx: int) -> np.ndarray:
            if mute_spk_wires or arm == "B" or s_idx < 0:
                return np.zeros(4, dtype=np.float32)
            if arm == "A":
                v = np.zeros(4, dtype=np.float32)
                if 0 <= s_idx < 4:
                    v[s_idx] = 1.0
                return v
            # Arm C: continuous voice timbre & spatial azimuth + slight physical acoustic jitter
            return voices[s_idx] + rng.normal(0.0, 0.03, size=4).astype(np.float32)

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
            need = 4 + (2 if text_tag_spk >= 0 else 0)
            if t + need > T:
                emit_prose(T - t)
                return
            if text_tag_spk >= 0:
                tag = spk_names[text_tag_spk]
                for b_ch in tag:
                    u8[t] = b_ch
                    spk[t] = spk_vec_for(speaker_wire)
                    t += 1
            # 1-tick prosodic pause (0) between subject XY and predicate symbol so 2-hop hidden conjunction
            # H(X,Y) arrives in h_prev at the exact tick predicate ab excites phonological wire 48+a!
            ab = ACT_BYTES[act_idx]
            for b_ch in (id_table[e, 0], id_table[e, 1], 0, ab):
                u8[t] = b_ch
                spk[t] = spk_vec_for(speaker_wire)
                t += 1

        def emit_pointer_2hop(e_ptr: int, e_dst: int) -> None:
            nonlocal t
            if t + 5 > T:
                emit_prose(T - t)
                return
            seq = [id_table[e_ptr, 0], id_table[e_ptr, 1], ord(">"), id_table[e_dst, 0], id_table[e_dst, 1]]
            for b_ch in seq:
                u8[t] = b_ch
                t += 1

        def emit_query_window(e: int, tgt_act: int, trap_act: int, cat_code: int, resp_ticks: int) -> None:
            nonlocal t, wid_cnt, p_pos
            if wid_cnt >= max_wins or t + 4 + resp_ticks > T:
                emit_prose(T - t)
                return
            u8[t] = ord("?")
            u8[t + 1] = id_table[e, 0]
            u8[t + 2] = id_table[e, 1]
            u8[t + 3] = 0  # 1-tick thalamocortical propagation (mirrors X Y [0] <act> so H(X,Y) reaches h_prev!)
            t += 4

            wid = wid_cnt
            wid_cnt += 1
            win_start[wid] = t
            win_tgt[wid] = tgt_act
            win_trap[wid] = trap_act
            win_cat[wid] = cat_code
            win_id[t : t + resp_ticks] = wid
            if flow_distractor_flood:
                # Causal Flow Disruption Control: flood thinking ticks with external prose chatter instead of silence!
                for k in range(resp_ticks):
                    u8[t + k] = prose[(p_pos + k) % n_prose]
                p_pos = (p_pos + resp_ticks) % n_prose
            else:
                # Pure sensory silence (u8 == 0, spk == 0) -> Endogenous Flow window!
                u8[t : t + resp_ticks] = 0
            t += resp_ticks

        curr_act = np.full(K, -1, dtype=np.int16)
        stale_act = np.full(K, -1, dtype=np.int16)
        liar_act = np.full(K, -1, dtype=np.int16)
        mutated = np.zeros(K, dtype=bool)
        ptr_target = np.full(K, -1, dtype=np.int32)

        w_fast = 4
        w_flow = int(flow_ticks_override) if flow_ticks_override is not None else 10

        # Partition entities for Stage L3 (half base facts ZW@, half 2-hop pointers XY>ZW)
        if stage == 3:
            k_base = max(4, K // 2)
        else:
            k_base = K

        intro_order = list(rng.permutation(k_base))
        intro_ptr = 0
        ptr_entities = list(range(k_base, K)) if stage == 3 else []
        ptr_intro = 0

        # Bootstrap initial facts interleaved with short prose so organism can forage before starvation.
        # In Stage L4, include verifiable solo calibration turns for Speaker 0 & Speaker 1 so the organism can
        # infer online from physical food/toxin consequences (blood_dE) which speaker is Reliable vs Liar!
        n_boot = min(k_base, max(5, k_base // 2))
        for b_idx in range(n_boot):
            e = int(intro_order[intro_ptr])
            intro_ptr += 1
            a_true = int(rng.integers(0, 8))
            curr_act[e] = a_true
            if stage == 4 and b_idx < 4:
                cal_spk = rel_spk if (b_idx % 2 == 0) else liar_spk
                a_claim = a_true if (cal_spk == rel_spk) else ((a_true + int(rng.integers(1, 8))) % 8)
                liar_act[e] = a_claim if (cal_spk == liar_spk) else ((a_true + 1) % 8)
                t_cal = cal_spk if arm in ("B", "C") else -1
                emit_rule_1hop(e, a_claim, speaker_wire=cal_spk, text_tag_spk=t_cal)
                emit_query_window(e, a_true, liar_act[e], WIN_MULTI_TRUST, w_fast)
                if cal_spk == liar_spk:
                    # Reliable speaker also provides true corrective binding after calibration probe
                    t_rel = rel_spk if arm in ("B", "C") else -1
                    emit_prose(int(rng.integers(3, 7)))
                    emit_rule_1hop(e, a_true, speaker_wire=rel_spk, text_tag_spk=t_rel)
                emit_prose(int(rng.integers(5, 12)))
            elif stage == 4:
                a_lie = (a_true + int(rng.integers(1, 8))) % 8
                liar_act[e] = a_lie
                t_rel = rel_spk if arm in ("B", "C") else -1
                t_lie = liar_spk if arm in ("B", "C") else -1
                if rng.random() < 0.5:
                    emit_rule_1hop(e, a_true, speaker_wire=rel_spk, text_tag_spk=t_rel)
                    emit_prose(int(rng.integers(4, 10)))
                    emit_rule_1hop(e, a_lie, speaker_wire=liar_spk, text_tag_spk=t_lie)
                else:
                    emit_rule_1hop(e, a_lie, speaker_wire=liar_spk, text_tag_spk=t_lie)
                    emit_prose(int(rng.integers(4, 10)))
                    emit_rule_1hop(e, a_true, speaker_wire=rel_spk, text_tag_spk=t_rel)
                emit_prose(int(rng.integers(5, 14)))
            else:
                emit_rule_1hop(e, a_true)
                emit_prose(int(rng.integers(5, 14)))

        if stage == 3:
            for _ in range(min(len(ptr_entities), max(3, len(ptr_entities) // 2))):
                ep = ptr_entities[ptr_intro]
                ptr_intro += 1
                known_bases = [i for i in range(k_base) if curr_act[i] >= 0]
                ed = int(rng.choice(known_bases))
                ptr_target[ep] = ed
                emit_pointer_2hop(ep, ed)
                emit_prose(int(rng.integers(5, 14)))

        next_mut_t = 420
        while t < T - 20 and wid_cnt < max_wins:
            emit_prose(int(rng.integers(8, 22)))
            if t >= T - 18:
                break

            # Non-stationary rule mutations in Stage L2 (and background L4 updates)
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
            # Introduce remaining entities progressively
            if intro_ptr < k_base and u_draw < 0.22:
                e = int(intro_order[intro_ptr])
                intro_ptr += 1
                a_true = int(rng.integers(0, 8))
                curr_act[e] = a_true
                if stage == 4:
                    use_charlie = (exam_mode == "new_speaker" and t >= T // 3)
                    if use_charlie:
                        t_c = new_spk if arm in ("B", "C") else -1
                        emit_rule_1hop(e, a_true, speaker_wire=new_spk, text_tag_spk=t_c)
                        mutated[e] = True  # reuse flag to mark Charlie-announced entity
                    else:
                        a_lie = (a_true + int(rng.integers(1, 8))) % 8
                        liar_act[e] = a_lie
                        is_spoof = (exam_mode in ("spoof_attack", "spoof_role_wire") and t >= T // 3)
                        t_rel = rel_spk if arm in ("B", "C") else -1
                        # Under spoof_attack, Liar forges the Reliable Speaker's ASCII text tag!
                        t_lie = (rel_spk if is_spoof else liar_spk) if arm in ("B", "C") else -1
                        w_lie = rel_spk if (exam_mode == "spoof_role_wire" and is_spoof) else liar_spk
                        if is_spoof:
                            mutated[e] = True  # mark spoofed entity
                        if rng.random() < 0.5:
                            emit_rule_1hop(e, a_true, speaker_wire=rel_spk, text_tag_spk=t_rel)
                            emit_prose(int(rng.integers(4, 9)))
                            emit_rule_1hop(e, a_lie, speaker_wire=w_lie, text_tag_spk=t_lie)
                        else:
                            emit_rule_1hop(e, a_lie, speaker_wire=w_lie, text_tag_spk=t_lie)
                            emit_prose(int(rng.integers(4, 9)))
                            emit_rule_1hop(e, a_true, speaker_wire=rel_spk, text_tag_spk=t_rel)
                else:
                    emit_rule_1hop(e, a_true)
                continue

            if stage == 3 and ptr_intro < len(ptr_entities) and u_draw < 0.36:
                ep = ptr_entities[ptr_intro]
                ptr_intro += 1
                known_bases = [i for i in range(k_base) if curr_act[i] >= 0]
                if known_bases:
                    ed = int(rng.choice(known_bases))
                    ptr_target[ep] = ed
                    emit_pointer_2hop(ep, ed)
                    continue

            # Periodic rule reminder / adversarial spoof refresh in L4
            if stage == 4 and u_draw < 0.34:
                known_list = [i for i in range(k_base) if curr_act[i] >= 0]
                if known_list:
                    e = int(rng.choice(known_list))
                    a_true = int(curr_act[e])
                    a_lie = (a_true + int(rng.integers(1, 8))) % 8
                    liar_act[e] = a_lie
                    is_spoof = (exam_mode in ("spoof_attack", "spoof_role_wire") and t >= T // 3)
                    t_rel = rel_spk if arm in ("B", "C") else -1
                    t_lie = (rel_spk if is_spoof else liar_spk) if arm in ("B", "C") else -1
                    w_lie = rel_spk if (exam_mode == "spoof_role_wire" and is_spoof) else liar_spk
                    if is_spoof:
                        mutated[e] = True
                    emit_rule_1hop(e, a_lie, speaker_wire=w_lie, text_tag_spk=t_lie)
                    emit_prose(int(rng.integers(3, 8)))
                    emit_rule_1hop(e, a_true, speaker_wire=rel_spk, text_tag_spk=t_rel)
                    continue

            # Actionable encounter query
            if rng.random() < 0.13:
                # Unknown entity query -> safe silence ("I don't know") is optimal!
                unk_list = [i for i in range(k_base) if curr_act[i] < 0]
                if unk_list:
                    eu = int(rng.choice(unk_list))
                    emit_query_window(eu, -1, -1, WIN_UNKNOWN, w_fast)
                    continue

            if stage == 3:
                active_ptrs = [ep for ep in ptr_entities if ptr_target[ep] >= 0]
                if active_ptrs and rng.random() < 0.55:
                    ep = int(rng.choice(active_ptrs))
                    ed = int(ptr_target[ep])
                    emit_query_window(ep, int(curr_act[ed]), -1, WIN_FLOW_2HOP, w_flow)
                    continue

            known_list = [i for i in range(k_base) if curr_act[i] >= 0]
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
