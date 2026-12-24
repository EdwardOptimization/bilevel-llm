"""
Iteration 7 (v7) Benchmarks — Strictly Zero-Peripheral 256-Way Deterministic Raw-Byte Basis
& Provably Shallow-Unsolvable Multi-Timescale Context-Switching Benchmark.

1. `DeterministicByteBasisV7 (D_0 = 256)`:
   - ZERO learned embedding weights, ZERO Softmax inside the brain!
   - Exact 256-dim deterministic identity basis `E = I_256` (zero collisions across ALL 256 UTF-8 bytes!).
   - Exact 256-way scale-free simplex BPB readout (evaluation-only outside the brain, calibrated with
     2 global scalars `(eps, gamma)` strictly on `wiki_validation` and ZERO per-byte bias ->
     static `x_hat = 0` yields EXACT `8.0000 BPB`, 100% apples-to-apples with Small Transformer `3.130 BPB`!).

2. `make_multitimescale_context_v7`:
   - Provably shallow-unsolvable multi-timescale contextual disambiguation benchmark!
   - Presents slow context cue `CTX in {0, 1, 2, 3}` (4-way orthogonal cues), followed by `gap_len`
     (`16..24`) ticks of ACTIVE high-rate local cyclic sequence `A_0 -> A_1 -> A_2 -> A_3 -> A_0 ...`
     (where `L1` MUST actively predict every fast local transition `A_k -> A_{(k+1)%4}`!), followed by
     an identical ambiguous query `Q_amb` whose target `Target(CTX, Q_amb)` depends strictly on `CTX`!
   - `L = 2` (or `No-TD`) is strictly wall-blocked at `ctx_acc ~ 25%` (`joint = sqrt(fast * ctx) ~ 50%`).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from data.language_streams import WikiCorpus


class DeterministicByteBasisV7:
    """
    Deterministic non-learned 256-byte basis `E = I_256` (`D_0 = 256`):
      - ZERO learned weights, ZERO Softmax inside the brain!
      - Static zero prediction `x_hat = 0` yields EXACT `8.0000 BPB`.
    """

    DIM = 256
    VOCAB = 256

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device if device is not None else torch.device("cpu")

    def encode_u8(self, u8: torch.Tensor) -> torch.Tensor:
        return F.one_hot(u8.long().clamp(0, 255), num_classes=256).float()

    def sample_u8_batch(
        self,
        wiki_corpus: WikiCorpus,
        split: str,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        bip = wiki_corpus.sample_byte_batch(split, batch_size=batch_size, seq_len=seq_len, rng=rng)
        pow2 = (2 ** np.arange(7, -1, -1, dtype=np.int64)).reshape(1, 1, 8)
        return ((bip >= 0.0).astype(np.int64) * pow2).sum(axis=-1).astype(np.int64)

    @staticmethod
    def _simplex_probs(scores: torch.Tensor, eps: float, gamma: float) -> torch.Tensor:
        r = F.relu(scores)
        if gamma != 1.0:
            r = r.pow(gamma)
        rsum = r.sum(dim=-1, keepdim=True)
        norm = torch.where(rsum > 1e-12, r / (rsum + 1e-12), torch.full_like(r, 1.0 / 256.0))
        return (1.0 - eps) * norm + (eps / 256.0)

    @torch.no_grad()
    def calibrate_and_eval_bpb(
        self,
        val_xhat: torch.Tensor,
        val_u8: torch.Tensor,
        test_xhat: torch.Tensor,
        test_u8: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Exact 256-way scale-free simplex BPB calibrated strictly on `wiki_validation`
        (2 global scalars `eps, gamma`, ZERO per-byte bias -> x_hat = 0 gives EXACT 8.0000 BPB!).
        """
        sv = val_xhat.reshape(-1, 256)
        yv = val_u8.reshape(-1).long()
        st = test_xhat.reshape(-1, 256)
        yt = test_u8.reshape(-1).long()
        idx_v = torch.arange(len(yv), device=yv.device)
        idx_t = torch.arange(len(yt), device=yt.device)

        best_nll, best_eps, best_gam = 1e9, 0.15, 1.0
        for gam in (0.6, 0.8, 1.0, 1.25, 1.6, 2.0):
            rv = F.relu(sv).pow(gam)
            rsum = rv.sum(dim=-1, keepdim=True)
            norm_v = torch.where(rsum > 1e-12, rv / (rsum + 1e-12), torch.full_like(rv, 1.0 / 256.0))
            for eps in (0.01, 0.02, 0.04, 0.07, 0.11, 0.16, 0.22, 0.30):
                pp = (1.0 - eps) * norm_v + (eps / 256.0)
                nll = -torch.log(pp[idx_v, yv] + 1e-12).mean().item()
                if nll < best_nll:
                    best_nll, best_eps, best_gam = nll, float(eps), float(gam)

        pt = self._simplex_probs(st, best_eps, best_gam)
        bpb = -torch.log(pt[idx_t, yt] + 1e-12).mean().item() / math.log(2.0)

        preds = st.argmax(dim=-1)
        exact_byte = float((preds == yt).float().mean().item())
        top5 = torch.topk(st, k=5, dim=-1).indices
        top5_acc = float((top5 == yt.unsqueeze(-1)).any(dim=-1).float().mean().item())
        pow_sh = torch.arange(7, -1, -1, device=yt.device)
        bit_acc = float((((preds.unsqueeze(-1) >> pow_sh) & 1) == ((yt.unsqueeze(-1) >> pow_sh) & 1)).float().mean().item())

        B, T = test_u8.shape
        q = max(1, T // 4)
        pt_3d = pt.view(B, T, 256)
        p_q1 = pt_3d[:, :q].reshape(-1, 256)
        y_q1 = test_u8[:, :q].reshape(-1).long()
        p_q4 = pt_3d[:, -q:].reshape(-1, 256)
        y_q4 = test_u8[:, -q:].reshape(-1).long()
        bpb_q1 = -torch.log(p_q1[torch.arange(len(y_q1), device=yt.device), y_q1] + 1e-12).mean().item() / math.log(2.0)
        bpb_q4 = -torch.log(p_q4[torch.arange(len(y_q4), device=yt.device), y_q4] + 1e-12).mean().item() / math.log(2.0)
        return {
            "bpb": bpb,
            "bpb_q1": bpb_q1,
            "bpb_q4": bpb_q4,
            "exact_byte_acc": exact_byte,
            "top5_byte_acc": top5_acc,
            "bit_acc": bit_acc,
            "cal_eps": best_eps,
            "cal_gamma": best_gam,
        }


def make_multitimescale_context_v7(
    batch_size: int,
    dim: int = 32,
    n_ctx: int = 4,
    n_local_states: int = 4,
    gap_len: int = 16,
    reps: int = 3,
    rng: Optional[np.random.Generator] = None,
) -> Dict:
    if rng is None:
        rng = np.random.default_rng(7070)

    n_vecs = n_ctx + n_local_states + 1 + n_ctx
    assert n_vecs <= dim, f"Need dim >= {n_vecs}, got {dim}"

    seg_len = 1 + gap_len + 2 + 3
    n_events = reps * n_ctx
    T_stream = n_events * seg_len

    stream = np.zeros((batch_size, T_stream, dim), dtype=np.float32)
    learn_mask = [False] * T_stream
    ctx_targets = np.zeros((batch_size, n_ctx, dim), dtype=np.float32)
    local_vecs = np.zeros((batch_size, n_local_states, dim), dtype=np.float32)

    Q_len = 1 + gap_len + 1
    q_seqs = np.zeros((batch_size, n_ctx, Q_len, dim), dtype=np.float32)
    q_local_next_idx = np.zeros((batch_size, n_ctx, gap_len - 1), dtype=np.int64)
    q_ctx_idx = np.arange(n_ctx, dtype=np.int64)

    for b in range(batch_size):
        q, _ = np.linalg.qr(rng.standard_normal((dim, dim)).astype(np.float32))
        vecs = q[:n_vecs].astype(np.float32)
        ctxs = vecs[:n_ctx]
        locs = vecs[n_ctx : n_ctx + n_local_states]
        q_amb = vecs[n_ctx + n_local_states]
        targs = vecs[n_ctx + n_local_states + 1 :]
        ctx_targets[b] = targs
        local_vecs[b] = locs

        ev = [c for _ in range(reps) for c in range(n_ctx)]
        rng.shuffle(ev)
        pos = 0
        for c in ev:
            stream[b, pos] = ctxs[c]
            start_s = int(rng.integers(0, n_local_states))
            for k in range(gap_len):
                st_k = (start_s + k) % n_local_states
                stream[b, pos + 1 + k] = locs[st_k]
                if b == 0 and k >= 1:
                    learn_mask[pos + 1 + k] = True
            stream[b, pos + 1 + gap_len] = q_amb
            stream[b, pos + 2 + gap_len] = targs[c]
            if b == 0:
                learn_mask[pos + 2 + gap_len] = True
            pos += seg_len

        for c in range(n_ctx):
            q_seqs[b, c, 0] = ctxs[c]
            start_s = int(rng.integers(0, n_local_states))
            for k in range(gap_len):
                st_k = (start_s + k) % n_local_states
                q_seqs[b, c, 1 + k] = locs[st_k]
                if k < gap_len - 1:
                    q_local_next_idx[b, c, k] = (st_k + 1) % n_local_states
            q_seqs[b, c, 1 + gap_len] = q_amb

    return {
        "stream": stream,
        "learn_mask": learn_mask,
        "q_seqs": q_seqs,
        "q_local_next_idx": q_local_next_idx,
        "q_ctx_idx": q_ctx_idx,
        "ctx_targets": ctx_targets,
        "local_vecs": local_vecs,
        "gap_len": gap_len,
        "n_ctx": n_ctx,
    }
