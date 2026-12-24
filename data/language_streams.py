"""
Pure Continuous Language & Multimodal Interfaces + Strictly Disjoint Datasets.

ALL caches, temporary files, and data live strictly inside:
  /mnt/deepflow/continuous_bilevel_lm/

Two pure continuous interfaces on the EXACT SAME zero-Softmax ContinuousBrain:
  - Track A (Zero-Peripheral Raw Continuous Byte Stream, D_0 = 8):
      UTF-8 bytes <-> {-1, +1}^8 bipolar wires (ZERO tokenizer, ZERO vocab, ZERO Softmax!)
  - Track B (Thin Frozen Continuous Concept/Word Peripheral, D_0 = 32):
      Frozen non-neural PPMI-SVD (fitted ONLY on wiki_train, zero val/test leakage!)
      OR Random-Orthogonal unit vectors <-> cosine nearest-neighbor readout.
      Inside the brain: ZERO token IDs, ZERO vocab, ZERO Softmax!
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["HF_HOME"] = str(ROOT / ".cache" / "hf")
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")
os.environ["TMPDIR"] = str(ROOT / ".tmp")

import numpy as np
import torch
from tokenizers import Tokenizer

DATA_DIR = ROOT / "data"


# ============================================================================
# Track A: Zero-Peripheral Raw Continuous Byte Stream (D_0 = 8)
# ============================================================================
class RawByteInterface:
    """Lossless continuous bipolar 8-wire byte interface: byte <-> {-1, +1}^8."""

    D_0 = 8
    _BIT_SHIFTS = np.arange(8, dtype=np.uint8)

    @classmethod
    def encode_text(cls, text: str) -> np.ndarray:
        raw = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
        return cls.encode_bytes(raw)

    @classmethod
    def encode_bytes(cls, raw_u8: np.ndarray) -> np.ndarray:
        bits = ((raw_u8[:, None] >> cls._BIT_SHIFTS[None, :]) & 1).astype(np.float32)
        return bits * 2.0 - 1.0  # {-1.0, +1.0}^8

    @classmethod
    def decode_to_bytes(cls, vecs: np.ndarray) -> np.ndarray:
        bits = (vecs >= 0.0).astype(np.uint8)
        weights = (1 << cls._BIT_SHIFTS).astype(np.uint8)
        return (bits * weights[None, :]).sum(axis=-1).astype(np.uint8)

    @classmethod
    def metrics(cls, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
        """
        pred, target: [..., 8] tensors (target in {-1, +1}^8).
        Returns bit_acc, exact_byte_acc, cosine, mse, r2.
        """
        pred_f = pred.detach().float().reshape(-1, 8)
        targ_f = target.detach().float().reshape(-1, 8)
        pred_sign = torch.where(pred_f >= 0.0, 1.0, -1.0)
        bit_match = (pred_sign == targ_f).float()
        bit_acc = float(bit_match.mean().item())
        exact_byte_acc = float(bit_match.all(dim=-1).float().mean().item())
        mse = float(((pred_f - targ_f) ** 2).mean().item())
        var = float(((targ_f - targ_f.mean(dim=0, keepdim=True)) ** 2).mean().item()) + 1e-8
        r2 = 1.0 - mse / var
        cos = float(
            (
                (pred_f * targ_f).sum(dim=-1)
                / (torch.norm(pred_f, dim=-1) * torch.norm(targ_f, dim=-1) + 1e-8)
            )
            .mean()
            .item()
        )
        return {
            "bit_acc": bit_acc,
            "exact_byte_acc": exact_byte_acc,
            "cosine": cos,
            "mse": mse,
            "r2": r2,
        }


# ============================================================================
# Track B: Thin Frozen Continuous Vector Peripheral (D_0 = 32)
# ============================================================================
class ContinuousVectorPeripheral:
    """
    Frozen, non-neural peripheral outside the brain mapping discrete symbols/tokens
    <-> unit-norm continuous vectors in R^{D_0} via static PPMI-SVD (fitted strictly
    on wiki_train ONLY!) + cosine nearest-neighbor readout.

    NOT part of the brain! Never trained by backprop or bilevel outer loop!
    """

    def __init__(self, codebook: np.ndarray, token_strings: Optional[List[str]] = None):
        # codebook: [V, D_0], unit-norm float32
        cb = np.asarray(codebook, dtype=np.float32)
        norms = np.linalg.norm(cb, axis=-1, keepdims=True) + 1e-8
        self.codebook = cb / norms
        self.vocab_size, self.dim = self.codebook.shape
        self.token_strings = token_strings

    @classmethod
    def build_or_load_wiki_ppmi_svd(cls, dim: int = 32) -> "ContinuousVectorPeripheral":
        cache_path = DATA_DIR / f"peripheral_wiki_ppmi_svd_d{dim}.npz"
        tok = Tokenizer.from_file(str(DATA_DIR / "bpe_tokenizer.json"))
        vocab_size = tok.get_vocab_size()
        tok_strs = [tok.id_to_token(i) or "" for i in range(vocab_size)]

        if cache_path.exists():
            z = np.load(cache_path)
            return cls(z["codebook"], tok_strs)

        # Fit strictly on wiki_train.json ONLY (ZERO validation/test leakage!)
        train_arts = json.load(open(DATA_DIR / "wiki_train.json"))
        cooc = np.zeros((vocab_size, vocab_size), dtype=np.float64)
        for art in train_arts:
            ids = np.asarray(art["ids"], dtype=np.int64)
            # Symmetric local window +-2 co-occurrence
            for shift, w in ((1, 1.0), (2, 0.5)):
                if len(ids) > shift:
                    a, b = ids[:-shift], ids[shift:]
                    np.add.at(cooc, (a, b), w)
                    np.add.at(cooc, (b, a), w)

        total = cooc.sum() + 1e-8
        row_sum = cooc.sum(axis=1, keepdims=True) + 1e-8
        col_sum = cooc.sum(axis=0, keepdims=True) + 1e-8
        pmi = np.log((cooc * total) / (row_sum * col_sum) + 1e-12)
        ppmi = np.maximum(pmi, 0.0)

        # Truncated SVD (pure linear algebra, zero neural network, zero Softmax!)
        U, S, _ = np.linalg.svd(ppmi, full_matrices=False)
        emb = U[:, :dim] * np.sqrt(np.maximum(S[:dim], 1e-8))[None, :]

        # Add tiny deterministic orthogonal jitter for zero-count rare tokens so every token is distinct
        rng = np.random.default_rng(202601)
        row_norms = np.linalg.norm(emb, axis=-1)
        dead = row_norms < 1e-6
        if dead.any():
            emb[dead] = rng.standard_normal((int(dead.sum()), dim))
        # Blend 85% PPMI-SVD + 15% random-orthogonal signature for crisp nearest-neighbor separability
        rand_sig = rng.standard_normal((vocab_size, dim))
        rand_sig /= np.linalg.norm(rand_sig, axis=-1, keepdims=True) + 1e-8
        emb /= np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-8
        cb = (0.85 * emb + 0.15 * rand_sig).astype(np.float32)
        cb /= np.linalg.norm(cb, axis=-1, keepdims=True) + 1e-8

        np.savez(cache_path, codebook=cb)
        return cls(cb, tok_strs)

    def encode_ids(self, ids: np.ndarray | List[int]) -> np.ndarray:
        return self.codebook[np.asarray(ids, dtype=np.int64)]

    @torch.no_grad()
    def metrics(
        self,
        pred: torch.Tensor,
        target_vecs: torch.Tensor,
        target_ids: torch.Tensor,
        codebook_t: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Compute continuous MSE, R^2, cosine, and Top-1 / Top-5 cosine nearest-neighbor
        retrieval accuracy against the full vocabulary peripheral (ZERO Softmax!).
        """
        pred_f = pred.detach().float().reshape(-1, self.dim)
        targ_f = target_vecs.detach().float().reshape(-1, self.dim)
        tids = target_ids.detach().long().reshape(-1)

        mse = float(((pred_f - targ_f) ** 2).mean().item())
        var = float(((targ_f - targ_f.mean(dim=0, keepdim=True)) ** 2).mean().item()) + 1e-8
        r2 = 1.0 - mse / var
        pred_n = pred_f / (torch.norm(pred_f, dim=-1, keepdim=True) + 1e-8)
        targ_n = targ_f / (torch.norm(targ_f, dim=-1, keepdim=True) + 1e-8)
        cos = float((pred_n * targ_n).sum(dim=-1).mean().item())

        if codebook_t is None:
            cb = torch.from_numpy(self.codebook).to(pred_f.device)
        else:
            cb = codebook_t
        # Pure cosine dot-product retrieval (ZERO Softmax!)
        sims = pred_n @ cb.T  # [N, V]
        top5 = torch.topk(sims, k=5, dim=-1).indices  # [N, 5]
        top1_acc = float((top5[:, 0] == tids).float().mean().item())
        top5_acc = float((top5 == tids.unsqueeze(-1)).any(dim=-1).float().mean().item())
        return {
            "cosine": cos,
            "mse": mse,
            "r2": r2,
            "top1_acc": top1_acc,
            "top5_acc": top5_acc,
        }


# ============================================================================
# WikiText-2 Split Loader (Strictly Disjoint Train / Validation / Test)
# ============================================================================
class WikiCorpus:
    def __init__(self):
        self.tok = Tokenizer.from_file(str(DATA_DIR / "bpe_tokenizer.json"))
        self.splits: Dict[str, List[Dict]] = {}
        for sp in ("train", "validation", "test"):
            self.splits[sp] = json.load(open(DATA_DIR / f"wiki_{sp}.json"))

    def sample_byte_batch(
        self,
        split: str,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Returns [B, seq_len, 8] float32 in {-1, +1}^8."""
        arts = self.splits[split]
        out = np.zeros((batch_size, seq_len, 8), dtype=np.float32)
        for b in range(batch_size):
            for _ in range(20):
                art = arts[int(rng.integers(0, len(arts)))]
                txt = self.tok.decode(art["ids"])
                raw = np.frombuffer(txt.encode("utf-8"), dtype=np.uint8)
                if len(raw) >= seq_len + 1:
                    start = int(rng.integers(0, len(raw) - seq_len))
                    out[b] = RawByteInterface.encode_bytes(raw[start : start + seq_len])
                    break
        return out

    def sample_token_batch(
        self,
        split: str,
        batch_size: int,
        seq_len: int,
        peripheral: ContinuousVectorPeripheral,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (vecs [B, seq_len, D_0], ids [B, seq_len])."""
        arts = self.splits[split]
        ids_out = np.zeros((batch_size, seq_len), dtype=np.int64)
        for b in range(batch_size):
            for _ in range(20):
                art = arts[int(rng.integers(0, len(arts)))]
                ids = art["ids"]
                if len(ids) >= seq_len + 1:
                    start = int(rng.integers(0, len(ids) - seq_len))
                    ids_out[b] = ids[start : start + seq_len]
                    break
        vecs_out = peripheral.codebook[ids_out]
        return vecs_out, ids_out


# ============================================================================
# Synthetic Zero-Leakage Generators for Continual Absorption & Multimodal Diffusion
# ============================================================================
def sample_orthogonal_bank(batch_size: int, n_items: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate [B, n_items, dim] near-orthogonal unit vectors (exact QR when n_items <= dim).
    Fresh random basis per episode -> ZERO memorization in DNA!
    """
    out = np.zeros((batch_size, n_items, dim), dtype=np.float32)
    for b in range(batch_size):
        if n_items <= dim:
            q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
            out[b] = q[:n_items].astype(np.float32)
        else:
            v = rng.standard_normal((n_items, dim)).astype(np.float32)
            v /= np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8
            out[b] = v
    return out


def make_continual_episode(
    batch_size: int,
    dim: int,
    n_pairs_a: int,
    n_pairs_b: int,
    reps_a: int,
    reps_b: int,
    rng: np.random.Generator,
    conflict_frac: float = 0.0,
) -> Dict[str, np.ndarray]:
    """
    Gate 2 Episode:
      - Domain A: n_pairs_a distinct associations (cue_a[i] -> val_a[i])
      - Domain B: n_pairs_b distinct associations (cue_b[j] -> val_b[j])
      - Optional conflict_frac > 0: fraction of Domain B shares cues with Domain A
        (Wait: for clean anti-forgetting test, we test BOTH disjoint Domain A + Domain B
        where B has totally new cues AND high-interference overlapping-subspace B!)
    Returns stream_a, stream_b, queries_a (cue, target), queries_b (cue, target), codebook.
    """
    n_tot = 2 * (n_pairs_a + n_pairs_b)
    bank = sample_orthogonal_bank(batch_size, n_tot, dim, rng)
    cue_a = bank[:, :n_pairs_a]
    val_a = bank[:, n_pairs_a : 2 * n_pairs_a]
    cue_b = bank[:, 2 * n_pairs_a : 2 * n_pairs_a + n_pairs_b]
    val_b = bank[:, 2 * n_pairs_a + n_pairs_b : n_tot]

    if conflict_frac > 0.0:
        # Make cue_b partially correlated with cue_a (hard interference!) while keeping distinct identity
        n_conf = max(1, int(round(n_pairs_b * conflict_frac)))
        for j in range(min(n_conf, n_pairs_a)):
            mix = 0.55 * cue_a[:, j] + 0.835 * cue_b[:, j]
            mix /= np.linalg.norm(mix, axis=-1, keepdims=True) + 1e-8
            cue_b[:, j] = mix

    # Build streaming sequences [cue, val, sep_zero] repeated with shuffled order
    zero_sep = np.zeros((batch_size, 1, dim), dtype=np.float32)

    def build_stream(cues, vals, reps):
        n_p = cues.shape[1]
        if n_p == 0 or reps == 0:
            return np.zeros((batch_size, 0, dim), dtype=np.float32), []
        chunks = []
        lmask = []
        for _ in range(reps):
            order = rng.permutation(n_p)
            for idx in order:
                chunks.append(cues[:, idx : idx + 1])
                lmask.append(False)  # cue onset after gap: observe context without regressing from silence
                chunks.append(vals[:, idx : idx + 1])
                lmask.append(True)   # target arrival: learn cue -> val!
                chunks.append(zero_sep)
                lmask.append(False)  # silence gap: let fast dynamics settle without erasing val -> 0
        return np.concatenate(chunks, axis=1), lmask

    stream_a, learn_a = build_stream(cue_a, val_a, reps_a)
    stream_b, learn_b = build_stream(cue_b, val_b, reps_b)
    all_vals = np.concatenate([val_a, val_b], axis=1)  # [B, n_a + n_b, dim]

    return {
        "stream_a": stream_a,
        "learn_a": learn_a,
        "stream_b": stream_b,
        "learn_b": learn_b,
        "cue_a": cue_a,
        "val_a": val_a,
        "cue_b": cue_b,
        "val_b": val_b,
        "all_vals": all_vals,
    }


def make_multimodal_branching_episode(
    batch_size: int,
    dim: int,
    n_cues: int = 4,
    n_modes: int = 2,
    reps_per_mode: int = 4,
    rng: np.random.Generator = None,
) -> Dict[str, np.ndarray]:
    """
    Gate 4 Multimodal Predictive Diffusion Episode:
      Each cue c_i genuinely branches into `n_modes` equally valid, orthogonal
      continuous continuations {y_{i,0}, ..., y_{i,M-1}}!
      - 1-step deterministic MSE blurs into (1/M) * sum_m y_{i,m} (midpoint!)
      - Iterative Predictive Diffusion (K = 2, 4, 8) collapses sharply onto one
        valid mode y_{i,m} while covering all modes across random noise seeds!
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n_tot = n_cues * (1 + n_modes)
    bank = sample_orthogonal_bank(batch_size, n_tot, dim, rng)
    cues = bank[:, :n_cues]  # [B, n_cues, dim]
    modes = bank[:, n_cues:].reshape(batch_size, n_cues, n_modes, dim)  # [B, n_cues, M, dim]

    zero_sep = np.zeros((batch_size, 1, dim), dtype=np.float32)
    chunks = []
    learn_mask = []
    # Interleave all (cue, mode) pairs equally so empirical P(y | c) is strictly uniform 1/M!
    pairs = [(i, m) for _ in range(reps_per_mode) for i in range(n_cues) for m in range(n_modes)]
    rng.shuffle(pairs)
    for i, m in pairs:
        chunks.append(cues[:, i : i + 1])
        learn_mask.append(False)
        chunks.append(modes[:, i, m : m + 1])
        learn_mask.append(True)
        chunks.append(zero_sep)
        learn_mask.append(False)

    stream = np.concatenate(chunks, axis=1)
    return {
        "stream": stream,
        "learn_mask": learn_mask,
        "cues": cues,
        "modes": modes,
        "all_modes_flat": modes.reshape(batch_size, n_cues * n_modes, dim),
    }


def make_acoustic_formant_branching_episode(
    batch_size: int,
    dim: int = 32,
    n_cues: int = 4,
    n_modes: int = 2,
    reps_per_mode: int = 4,
    rng: np.random.Generator = None,
) -> Dict[str, np.ndarray]:
    """
    Continuous Multi-Formant Acoustic-like Branching Episode:
    Each cue & continuation is a smooth spectral-envelope Gaussian formant profile
    over `dim` log-frequency channels (unit L2 norm), where each acoustic prefix
    genuinely branches into `n_modes` distinct valid formant targets (e.g. two vowels
    /a/ vs /i/ following the same consonant onset)!
    1-step MSE blurs into an invalid double-humped midpoint spectrum;
    Iterative Predictive Diffusion sharpens onto a single valid formant mode!
    """
    if rng is None:
        rng = np.random.default_rng(0)
    freqs = np.linspace(0.0, 1.0, dim, dtype=np.float32)

    def formant_vec(centers: Sequence[float], width: float = 0.055) -> np.ndarray:
        v = np.zeros(dim, dtype=np.float32)
        for c in centers:
            v += np.exp(-0.5 * ((freqs - c) / width) ** 2)
        v -= v.mean()  # zero-mean bipolar spectral contrast
        v /= np.linalg.norm(v) + 1e-8
        return v

    cues = np.zeros((batch_size, n_cues, dim), dtype=np.float32)
    modes = np.zeros((batch_size, n_cues, n_modes, dim), dtype=np.float32)

    for b in range(batch_size):
        # Pick well-separated spectral formant templates per episode
        pool = np.linspace(0.10, 0.90, n_cues * (1 + n_modes))
        rng.shuffle(pool)
        idx = 0
        for i in range(n_cues):
            f1 = float(pool[idx]); idx += 1
            f2 = float((f1 + 0.37) % 0.85 + 0.08)
            cues[b, i] = formant_vec([f1, f2])
            for m in range(n_modes):
                mf1 = float(pool[idx]); idx += 1
                mf2 = float((mf1 + 0.29) % 0.85 + 0.08)
                modes[b, i, m] = formant_vec([mf1, mf2])

    zero_sep = np.zeros((batch_size, 1, dim), dtype=np.float32)
    pairs = [(i, m) for _ in range(reps_per_mode) for i in range(n_cues) for m in range(n_modes)]
    rng.shuffle(pairs)
    chunks = []
    learn_mask = []
    for i, m in pairs:
        chunks.append(cues[:, i : i + 1])
        learn_mask.append(False)
        chunks.append(modes[:, i, m : m + 1])
        learn_mask.append(True)
        chunks.append(zero_sep)
        learn_mask.append(False)

    return {
        "stream": np.concatenate(chunks, axis=1),
        "learn_mask": learn_mask,
        "cues": cues,
        "modes": modes,
        "all_modes_flat": modes.reshape(batch_size, n_cues * n_modes, dim),
    }
