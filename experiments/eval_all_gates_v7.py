"""
Iteration 7 (v7) — Strict `torch.no_grad()` Blind Audit Across ALL Priority B & Priority D Gates:
  - Unfiltered all-3-seed (`101, 202, 303`) aggregation with sample SD (`ddof = 1`),
    paired within-seed deltas, and full SHA-256 checkpoint manifest.
  - Gate B2: Zero-Peripheral 256-Way Raw WikiText-2 Bytes (`D_0 = 256`, `T = 1024`, `B = 16`):
      * Exact 256-way BPB (`all`, `Q1 -> Q4`), `exact_byte_acc`, `top5_byte_acc`, `bit_acc`
      * Depth scaling `L = 2, 3, 4` AND explicit `No-TD` causal ablation (`td_bpb_gain`)
      * Fair baselines on the EXACT SAME `D_0 = 256` byte basis & `wiki_test` split:
        Static (`8.000 BPB`), Tuned Online Delta, TTT-Linear, Gated DeltaNet (+ Transformer 3.130 BPB ref)
  - Gate B1: Shallow-Unsolvable Multi-Timescale Context-Switching (`gap = 16`, `B = 16`, `reps = 3`):
      * `L = 2, 3, 4, 6, 8` with explicit `No-TD` ablation at EVERY depth `L >= 3`
      * `fast_acc`, `ctx_acc`, `joint = sqrt(fast * ctx)`, `td_gain = Full - No-TD`
  - Gate 1 (`C64`), Gate 2a (64-Pair 4-Domain Conflict + Unbiased Active-Presynaptic `M` Audit),
    Gate 2b (Real 4-Doc Wiki Post-Wipe), Gate 3 (Zero-Retrain Width Scaling `D = 128..1024`, matched `B = 8`).
  - D1 Outer-Optimizer Comparison (`pure_pgpe pop=128` vs `pure_pgpe pop=256` vs `staged_ba` at `4kb` & `8kb`).
  - D2 5-Point Local-Optimizer Capacity Scaling Law (`1kb -> 2kb -> 4kb -> 8kb -> 16kb`, + `2kb no_m`)
    with parametric log-linear & power-law curve fits and R^2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["HF_HOME"] = str(ROOT / ".cache" / "hf")
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")
os.environ["TMPDIR"] = str(ROOT / ".tmp")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from core.continuous_brain_v7 import ContinuousBrainV7, DigitalDNAv7, DNA_SCALES_V7
from data.benchmarks_v2 import make_high_load_continual_episode
from data.benchmarks_v7 import DeterministicByteBasisV7, make_multitimescale_context_v7
from data.concept_peripheral_v4 import WikiConceptCorpusV4
from data.language_streams import WikiCorpus

CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
SEEDS = [101, 202, 303]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    an = a / (a.norm(dim=-1, keepdim=True) + 1e-8)
    bn = b / (b.norm(dim=-1, keepdim=True) + 1e-8)
    return (an * bn).sum(dim=-1)


def agg(vals: List[float]) -> Dict:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(len(arr))
    return {
        "mean": float(np.mean(arr)) if n else float("nan"),
        "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "min": float(np.min(arr)) if n else float("nan"),
        "max": float(np.max(arr)) if n else float("nan"),
        "n": n,
        "per_seed": [float(x) for x in arr],
    }


def agg_dicts(items: List[Dict]) -> Dict:
    if not items:
        return {}
    out = {}
    for k, v in items[0].items():
        if isinstance(v, (int, float)):
            out[k] = agg([float(x[k]) for x in items])
        elif isinstance(v, dict):
            out[k] = agg_dicts([x[k] for x in items])
    return out


# ============================================================================
# Gate B2 · Zero-Peripheral 256-Way Raw WikiText-2 Bytes (`T = 1024`, `B = 16`)
# ============================================================================
@torch.no_grad()
def eval_byte_bpb_brain(
    dna: DigitalDNAv7,
    mode: str,
    dims: List[int],
    basis: DeterministicByteBasisV7,
    u8_val: torch.Tensor,
    u8_test: torch.Tensor,
    device: torch.device,
    disable_td: bool = False,
    delta_lr: float = 0.02,
    eval_seed: int = 8100,
) -> Dict[str, float]:
    br = ContinuousBrainV7(dims, 16, device)
    xv, xt = basis.encode_u8(u8_val), basis.encode_u8(u8_test)
    B, T = u8_val.shape

    def run_split(x: torch.Tensor, s_off: int) -> Tuple[torch.Tensor, float]:
        rg = torch.Generator(device=device).manual_seed(eval_seed + s_off)
        st = br.init_state(B, eval_seed + s_off)
        preds = []
        for t in range(T - 1):
            st, _, xh, _, _ = br.step(
                dna, st, x[:, t], learn=True, mode=mode,
                delta_lr=delta_lr, disable_td=disable_td, track_stats=True, rng=rg,
            )
            preds.append(xh)
        skip = 1.0 - float(st.active_blocks_sum) / float(max(1, st.total_blocks_sum))
        return torch.stack(preds, dim=1), skip

    pv, _ = run_split(xv, 1)
    pt, skip_t = run_split(xt, 2)
    res = basis.calibrate_and_eval_bpb(pv, u8_val[:, 1:], pt, u8_test[:, 1:])
    res["skip_rate"] = skip_t
    return res


@torch.no_grad()
def eval_byte_baselines_256(
    basis: DeterministicByteBasisV7,
    u8_val: torch.Tensor,
    u8_test: torch.Tensor,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Fair baselines on the EXACT SAME D_0 = 256 deterministic byte basis & wiki_test split!"""
    B, T = u8_val.shape
    xv, xt = basis.encode_u8(u8_val), basis.encode_u8(u8_test)
    out: Dict[str, Dict[str, float]] = {}

    # 1. Static (zero prediction -> exact 8.0000 BPB)
    zv = torch.zeros(B, T - 1, 256, device=device)
    zt = torch.zeros(B, T - 1, 256, device=device)
    out["static_zero"] = basis.calibrate_and_eval_bpb(zv, u8_val[:, 1:], zt, u8_test[:, 1:])

    # 2. Tuned Online Delta on ContinuousBrainV7 ([256, 128, 128]) — tuned strictly on wiki_validation!
    dna0 = DigitalDNAv7(101, "2kb").to(device)
    best_dlr, best_dbpb = 0.02, 99.0
    for dlr in (0.005, 0.01, 0.015, 0.025, 0.04, 0.07):
        r = eval_byte_bpb_brain(dna0, "delta", [256, 128, 128], basis, u8_val, u8_val, device, delta_lr=dlr)
        if r["bpb"] < best_dbpb:
            best_dbpb = r["bpb"]; best_dlr = dlr
    out["online_delta_l3"] = {
        **eval_byte_bpb_brain(dna0, "delta", [256, 128, 128], basis, u8_val, u8_test, device, delta_lr=best_dlr),
        "tuned_lr": best_dlr,
    }
    out["online_delta_l2"] = {
        **eval_byte_bpb_brain(dna0, "delta", [256, 128], basis, u8_val, u8_test, device, delta_lr=best_dlr),
        "tuned_lr": best_dlr,
    }

    # 3. TTT-Linear (LayerNorm + online GD fast-weight matrix W: 256 -> 256)
    def run_ttt(x: torch.Tensor, lr: float) -> torch.Tensor:
        W = torch.zeros(B, 256, 256, device=device)
        preds = []
        for t in range(T - 1):
            k = F.layer_norm(x[:, t], (256,))
            yh = torch.bmm(W, k.unsqueeze(-1)).squeeze(-1)
            preds.append(yh)
            if t >= 1:
                k_prev = F.layer_norm(x[:, t - 1], (256,))
                err = x[:, t] - torch.bmm(W, k_prev.unsqueeze(-1)).squeeze(-1)
                W = (W + (lr / 256.0) * torch.bmm(err.unsqueeze(-1), k_prev.unsqueeze(1))).clamp(-2.0, 2.0)
        return torch.stack(preds, dim=1)

    best_tlr, best_tbpb = 0.5, 99.0
    for lr in (0.1, 0.25, 0.5, 1.0, 2.0):
        pv = run_ttt(xv, lr)
        r = basis.calibrate_and_eval_bpb(pv, u8_val[:, 1:], pv, u8_val[:, 1:])
        if r["bpb"] < best_tbpb:
            best_tbpb = r["bpb"]; best_tlr = lr
    out["ttt_linear"] = {
        **basis.calibrate_and_eval_bpb(run_ttt(xv, best_tlr), u8_val[:, 1:], run_ttt(xt, best_tlr), u8_test[:, 1:]),
        "tuned_lr": best_tlr,
    }

    # 4. Gated DeltaNet (decay-gated delta rule with L2-normalized keys)
    def run_gdn(x: torch.Tensor, lr: float, alpha: float) -> torch.Tensor:
        W = torch.zeros(B, 256, 256, device=device)
        preds = []
        for t in range(T - 1):
            k = x[:, t] / (x[:, t].norm(dim=-1, keepdim=True) + 1e-8)
            yh = torch.bmm(W, k.unsqueeze(-1)).squeeze(-1)
            preds.append(yh)
            if t >= 1:
                kp = x[:, t - 1] / (x[:, t - 1].norm(dim=-1, keepdim=True) + 1e-8)
                yh_p = torch.bmm(W, kp.unsqueeze(-1)).squeeze(-1)
                W = (alpha * W + lr * torch.bmm((x[:, t] - yh_p).unsqueeze(-1), kp.unsqueeze(1))).clamp(-2.0, 2.0)
        return torch.stack(preds, dim=1)

    best_g, best_gbpb = (0.3, 0.999), 99.0
    for lr in (0.1, 0.25, 0.5, 0.8):
        for alpha in (0.99, 0.997, 0.999, 1.0):
            pv = run_gdn(xv, lr, alpha)
            r = basis.calibrate_and_eval_bpb(pv, u8_val[:, 1:], pv, u8_val[:, 1:])
            if r["bpb"] < best_gbpb:
                best_gbpb = r["bpb"]; best_g = (lr, alpha)
    out["gated_deltanet"] = {
        **basis.calibrate_and_eval_bpb(run_gdn(xv, *best_g), u8_val[:, 1:], run_gdn(xt, *best_g), u8_test[:, 1:]),
        "tuned_lr": best_g[0], "tuned_alpha": best_g[1],
    }

    # 5. Reference from sealed reviewer_defusal_v6.json
    out["small_causal_transformer_ref"] = {
        "bpb": 3.1304,
        "params": 495104,
        "note": "Offline backprop 2-layer causal byte Transformer trained on wiki_train (from results/reviewer_defusal_v6.json)",
    }
    out["v6_8bit_byte_wall_ref"] = {
        "bpb": 6.071,
        "note": "v6 8-bit binary byte stream BPB ceiling (from results/reviewer_defusal_v6.json)",
    }
    return out


# ============================================================================
# Gate B1 · Shallow-Unsolvable Multi-Timescale Context-Switching (`L = 2..8`)
# ============================================================================
@torch.no_grad()
def eval_multitimescale_depth(
    dna: DigitalDNAv7,
    mode: str,
    device: torch.device,
    depths: Tuple[int, ...] = (2, 3, 4, 6, 8),
    gap_len: int = 16,
    batch_size: int = 16,
    reps: int = 3,
    eval_seed: int = 8200,
) -> Dict[str, Dict[str, float]]:
    ep = make_multitimescale_context_v7(batch_size, 32, 4, 4, gap_len=gap_len, reps=reps, rng=np.random.default_rng(eval_seed))
    sm = torch.from_numpy(ep["stream"]).to(device)
    q_seqs = torch.from_numpy(ep["q_seqs"]).to(device)
    q_loc_n = torch.from_numpy(ep["q_local_next_idx"]).to(device)
    loc_v = torch.from_numpy(ep["local_vecs"]).to(device)
    ctx_t = torch.from_numpy(ep["ctx_targets"]).to(device)
    Q_len = q_seqs.shape[2]

    def run_one(L: int, notd: bool) -> Dict[str, float]:
        dims = [32] + [128] * (L - 1)
        bm = ContinuousBrainV7(dims, 16, device)
        rg = torch.Generator(device=device).manual_seed(eval_seed + L * 17 + (1 if notd else 0))
        st = bm.init_state(batch_size, eval_seed + L * 13)
        for t, dl in enumerate(ep["learn_mask"]):
            st, _, _, _, _ = bm.step(dna, st, sm[:, t], learn=dl, mode=mode, disable_td=notd, rng=rg)
        stq = st.wipe_activations(q_mult=4)
        qf = q_seqs.reshape(batch_size * 4, Q_len, 32)
        fhs = []
        xh = torch.zeros(batch_size * 4, 32, device=device)
        for t in range(Q_len):
            stq, _, xh, _, _ = bm.step(dna, stq, qf[:, t], learn=False, mode=mode, disable_td=notd, rng=rg)
            if 1 <= t <= Q_len - 3:
                xv = xh.view(batch_size, 4, 32)
                xv = xv / (xv.norm(dim=-1, keepdim=True) + 1e-8)
                p_loc = torch.einsum("bcd,bld->bcl", xv, loc_v).argmax(dim=-1)
                fhs.append((p_loc == q_loc_n[:, :, t - 1]).float().mean().item())
        xc = xh.view(batch_size, 4, 32)
        xc_n = xc / (xc.norm(dim=-1, keepdim=True) + 1e-8)
        p_ctx = torch.einsum("bcd,bkd->bck", xc_n, ctx_t).argmax(dim=-1)
        ctx_acc = float((p_ctx == torch.arange(4, device=device).unsqueeze(0)).float().mean().item())
        fast_acc = float(np.mean(fhs))
        joint = math.sqrt(max(0.0, fast_acc * ctx_acc))
        return {"fast_acc": fast_acc, "ctx_acc": ctx_acc, "joint": joint}

    res: Dict[str, Dict[str, float]] = {}
    for L in depths:
        full_r = run_one(L, False)
        if L >= 3:
            notd_r = run_one(L, True)
            res[f"L{L}"] = {
                **full_r,
                "notd_fast_acc": notd_r["fast_acc"],
                "notd_ctx_acc": notd_r["ctx_acc"],
                "notd_joint": notd_r["joint"],
                "td_gain": full_r["joint"] - notd_r["joint"],
                "td_ctx_gain": full_r["ctx_acc"] - notd_r["ctx_acc"],
            }
        else:
            res[f"L{L}"] = {
                **full_r,
                "notd_fast_acc": full_r["fast_acc"],
                "notd_ctx_acc": full_r["ctx_acc"],
                "notd_joint": full_r["joint"],
                "td_gain": 0.0,
                "td_ctx_gain": 0.0,
            }
    return res


# ============================================================================
# Gates 1 (C64), 2a (Continual + Unbiased Active-Presynaptic M), 2b (4-Doc Wiki), 3 (Width)
# ============================================================================
@torch.no_grad()
def eval_c64_and_continual(
    dna: DigitalDNAv7,
    mode: str,
    concept_corpus: WikiConceptCorpusV4,
    device: torch.device,
    eval_seed: int = 8300,
) -> Dict:
    rng = np.random.default_rng(eval_seed)
    rg = torch.Generator(device=device).manual_seed(eval_seed + 7)
    br = ContinuousBrainV7([64, 128, 128], 16, device)

    # Gate 1: C64 (B=24, T=48)
    seq_c = torch.from_numpy(concept_corpus.sample_concept_batch("test", 24, 48, rng)).to(device)
    stc = br.init_state(24, eval_seed + 1)
    pc = []
    for t in range(47):
        stc, _, xh, _, _ = br.step(dna, stc, seq_c[:, t], learn=True, mode=mode, track_stats=True, rng=rg)
        pc.append(xh)
    Pc = torch.stack(pc, dim=1)
    c64_cos = float(cos_sim(Pc[:, 12:], seq_c[:, 13:]).mean().item())
    c64_q1 = float(cos_sim(Pc[:, :12], seq_c[:, 1:13]).mean().item())
    c64_q4 = float(cos_sim(Pc[:, 35:], seq_c[:, 36:]).mean().item())
    c64_skip = 1.0 - float(stc.active_blocks_sum) / float(max(1, stc.total_blocks_sum))

    # Gate 2a: 64-pair 4-Domain Continual Conflict + Unbiased Active-Presynaptic M Audit
    ep = make_high_load_continual_episode(8, 64, 4, 16, 4, 0.65, np.random.default_rng(eval_seed + 2))
    st = br.init_state(8, eval_seed + 2)
    # Stream Domain 0
    s0 = torch.from_numpy(ep["streams"][0]).to(device)
    for t, dl in enumerate(ep["learn_masks"][0]):
        st, _, _, _, _ = br.step(dna, st, s0[:, t], learn=dl, mode=mode, rng=rg)
    w_after_a = st.W_td[0].clone()
    m_after_a = st.M_td[0].clone()
    hi_mask = m_after_a > 0.45
    lo_mask = ~hi_mask

    # Stream Domains 1..3 while tracking active-presynaptic mask (`|h_prev| > 1e-4` in BOTH groups!)
    active_pre = torch.zeros_like(w_after_a, dtype=torch.bool)
    for di in range(1, 4):
        sd_t = torch.from_numpy(ep["streams"][di]).to(device)
        for t, dl in enumerate(ep["learn_masks"][di]):
            if dl:
                hp = (st.h[1].abs() > 1e-4).unsqueeze(-1).expand_as(w_after_a)
                active_pre = active_pre | hp
            st, _, _, _, _ = br.step(dna, st, sd_t[:, t], learn=dl, mode=mode, rng=rg)

    dw = (st.W_td[0] - w_after_a).abs()
    hi_act = hi_mask & active_pre
    lo_act = lo_mask & active_pre
    hi_cnt = int(hi_act.sum().item())
    lo_cnt = int(lo_act.sum().item())
    drift_hi = float(dw[hi_act].mean().item()) if hi_cnt > 0 else float("nan")
    drift_lo = float(dw[lo_act].mean().item()) if lo_cnt > 0 else float("nan")
    m_ratio = float(drift_lo / drift_hi) if (hi_cnt > 0 and lo_cnt > 0 and drift_hi > 1e-9) else 1.0

    # Recall Domains 0..3 after activation wipe
    c_all = torch.stack([torch.from_numpy(c).to(device) for c in ep["cues"]], dim=1)  # [8, 4, 16, 64]
    v_all = torch.stack([torch.from_numpy(v).to(device) for v in ep["vals"]], dim=1)
    _, _, xh_q, _, _ = br.step(dna, st.wipe_activations(q_mult=64), c_all.reshape(512, 64), learn=False, mode=mode, rng=rg)
    xh_q = xh_q.view(8, 4, 16, 64)
    dom_cos = [float(cos_sim(xh_q[:, d], v_all[:, d]).mean().item()) for d in range(4)]
    all_v = v_all.reshape(8, 64, 64)
    dom_top1 = []
    for d in range(4):
        sims = torch.einsum("bqd,bmd->bqm", xh_q[:, d] / (xh_q[:, d].norm(dim=-1, keepdim=True) + 1e-8), all_v)
        tgt = torch.arange(d * 16, (d + 1) * 16, device=device).unsqueeze(0).expand(8, -1)
        dom_top1.append(float((sims.argmax(dim=-1) == tgt).float().mean().item()))

    # Gate 2b: Real 4-Doc WikiText-2 Post-Wipe (`B = 12, 4 docs x 16 clauses`)
    d4 = torch.from_numpy(concept_corpus.sample_multidoc_batch("test", 12, 4, 16, np.random.default_rng(eval_seed + 3))).to(device)
    stw = br.init_state(12, eval_seed + 3)
    for di in range(4):
        for _ in range(2):
            for t in range(16):
                stw, _, _, _, _ = br.step(dna, stw, d4[:, di, t], learn=True, mode=mode, rng=rg)
    sq = stw.wipe_activations(q_mult=4)
    df = d4.reshape(48, 16, 64)
    pw = []
    for t in range(15):
        sq, _, xh, _, _ = br.step(dna, sq, df[:, t], learn=False, mode=mode, rng=rg)
        pw.append(xh)
    Pw = torch.stack(pw, dim=1).view(12, 4, 15, 64)
    w4_docs = [float(cos_sim(Pw[:, d], d4[:, d, 1:]).mean().item()) for d in range(4)]

    return {
        "gate1_c64": {"cos": c64_cos, "q1": c64_q1, "q4": c64_q4, "skip_rate": c64_skip},
        "gate2a_conflict": {
            "A_cos": dom_cos[0], "B_cos": dom_cos[1], "C_cos": dom_cos[2], "D_cos": dom_cos[3],
            "mean_cos": float(np.mean(dom_cos)),
            "A_top1": dom_top1[0], "mean_top1": float(np.mean(dom_top1)),
            "m_active_drift_ratio": m_ratio,
            "m_hi_active_frac": float(hi_cnt) / float(max(1, int(hi_mask.sum().item()))),
            "m_lo_active_frac": float(lo_cnt) / float(max(1, int(lo_mask.sum().item()))),
            "m_hi_count": hi_cnt,
        },
        "gate2b_4doc_wiki": {
            "doc1": w4_docs[0], "doc2": w4_docs[1], "doc3": w4_docs[2], "doc4": w4_docs[3],
            "mean_cos": float(np.mean(w4_docs)),
        },
    }


@torch.no_grad()
def eval_width_scaling_matched_b8(
    dna: DigitalDNAv7,
    mode: str,
    device: torch.device,
    widths: Tuple[int, ...] = (128, 256, 512, 1024),
    eval_seed: int = 8400,
) -> Dict[str, Dict[str, float]]:
    """Gate 3 Zero-Retrain Width Scaling (D = 128..1024) on exact matched B = 8 episodes!"""
    ep = make_high_load_continual_episode(8, 64, 4, 16, 4, 0.65, np.random.default_rng(eval_seed))
    out: Dict[str, Dict[str, float]] = {}
    for D in widths:
        mb = 4 if D >= 1024 else 8
        br = ContinuousBrainV7([64, D, D], 16, device)
        a_cos_l, m_cos_l, m_t1_l, sk_l = [], [], [], []
        for s0 in range(0, 8, mb):
            s1 = s0 + mb
            rg = torch.Generator(device=device).manual_seed(eval_seed + D + s0)
            st = br.init_state(mb, eval_seed + s0)
            for s_np, lm in zip(ep["streams"], ep["learn_masks"]):
                st_t = torch.from_numpy(s_np[s0:s1]).to(device)
                for t, dl in enumerate(lm):
                    st, _, _, _, _ = br.step(dna, st, st_t[:, t], learn=dl, mode=mode, track_stats=True, rng=rg)
            c_all = torch.stack([torch.from_numpy(c[s0:s1]).to(device) for c in ep["cues"]], dim=1)
            v_all = torch.stack([torch.from_numpy(v[s0:s1]).to(device) for v in ep["vals"]], dim=1)
            _, _, xh_q, _, _ = br.step(dna, st.wipe_activations(q_mult=64), c_all.reshape(mb * 64, 64), learn=False, mode=mode, rng=rg)
            xh_q = xh_q.view(mb, 4, 16, 64)
            a_cos_l.append(float(cos_sim(xh_q[:, 0], v_all[:, 0]).mean().item()))
            m_cos_l.append(float(cos_sim(xh_q, v_all).mean().item()))
            all_v = v_all.reshape(mb, 64, 64)
            t1s = []
            for d in range(4):
                sims = torch.einsum("bqd,bmd->bqm", xh_q[:, d] / (xh_q[:, d].norm(dim=-1, keepdim=True) + 1e-8), all_v)
                tgt = torch.arange(d * 16, (d + 1) * 16, device=device).unsqueeze(0).expand(mb, -1)
                t1s.append(float((sims.argmax(dim=-1) == tgt).float().mean().item()))
            m_t1_l.append(float(np.mean(t1s)))
            sk_l.append(1.0 - float(st.active_blocks_sum) / float(max(1, st.total_blocks_sum)))
        out[f"D{D}"] = {
            "A_cos": float(np.mean(a_cos_l)),
            "mean_cos": float(np.mean(m_cos_l)),
            "mean_top1": float(np.mean(m_t1_l)),
            "skip_rate": float(np.mean(sk_l)),
        }
    return out


def fit_capacity_scaling(kb_pts: List[float], y_pts: List[float], lower_is_better: bool = False) -> Dict[str, float]:
    """Fit log-linear y = a + b * log2(KB) and saturating power-law y = y_inf +/- c * KB^(-alpha)."""
    x = np.asarray(kb_pts, dtype=np.float64)
    y = np.asarray(y_pts, dtype=np.float64)
    lx = np.log2(x)
    b, a = np.polyfit(lx, y, 1)
    y_lin = a + b * lx
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-12
    r2_lin = 1.0 - float(np.sum((y - y_lin) ** 2)) / ss_tot

    # Grid search saturating power law
    best_r2, best_p = -1e9, (float(y[-1]), 0.0, 0.5)
    for alpha in np.linspace(0.15, 2.0, 75):
        z = x ** (-alpha)
        c, y_inf = np.polyfit(z, y, 1)
        if (lower_is_better and c < 0) or ((not lower_is_better) and c > 0):
            continue
        yp = y_inf + c * z
        r2 = 1.0 - float(np.sum((y - yp) ** 2)) / ss_tot
        if r2 > best_r2:
            best_r2 = r2; best_p = (float(y_inf), float(c), float(alpha))
    return {
        "log2_slope": float(b),
        "log2_intercept": float(a),
        "log2_r2": float(r2_lin),
        "power_y_inf": best_p[0],
        "power_c": best_p[1],
        "power_alpha": best_p[2],
        "power_r2": float(best_r2),
    }


def audit_group(
    name: str,
    scale: str,
    mode: str,
    tag_prefix: str,
    basis: DeterministicByteBasisV7,
    u8_val: torch.Tensor,
    u8_test: torch.Tensor,
    concept_corpus: WikiConceptCorpusV4,
    device: torch.device,
    run_width: bool = False,
    manifest: Dict[str, Dict] = None,
) -> Optional[Dict]:
    seed_results = []
    for sd in SEEDS:
        p = CKPT_DIR / f"{tag_prefix}v7_{scale}_dna_{mode}_seed{sd}.bin"
        if not p.exists():
            print(f"  [SKIP] Missing checkpoint: {p}")
            return None
        dna = DigitalDNAv7(sd, scale).to(device)
        dna.load_bin(p)
        if manifest is not None:
            manifest[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p), "scale": scale, "mode": mode, "seed": sd}

        b_l2 = eval_byte_bpb_brain(dna, mode, [256, 128], basis, u8_val, u8_test, device, eval_seed=8100 + sd)
        b_l3 = eval_byte_bpb_brain(dna, mode, [256, 128, 128], basis, u8_val, u8_test, device, eval_seed=8100 + sd)
        b_l3_notd = eval_byte_bpb_brain(dna, mode, [256, 128, 128], basis, u8_val, u8_test, device, disable_td=True, eval_seed=8100 + sd)
        b_l4 = eval_byte_bpb_brain(dna, mode, [256, 128, 128, 128], basis, u8_val, u8_test, device, eval_seed=8100 + sd)
        b_l4_notd = eval_byte_bpb_brain(dna, mode, [256, 128, 128, 128], basis, u8_val, u8_test, device, disable_td=True, eval_seed=8100 + sd)

        mt = eval_multitimescale_depth(dna, mode, device, depths=(2, 3, 4, 6, 8), gap_len=16, batch_size=16, reps=3, eval_seed=8200 + sd)
        cc = eval_c64_and_continual(dna, mode, concept_corpus, device, eval_seed=8300 + sd)

        rec = {
            "byte_256": {
                "L2": b_l2,
                "L3": {**b_l3, "notd_bpb": b_l3_notd["bpb"], "td_bpb_gain": b_l3_notd["bpb"] - b_l3["bpb"]},
                "L4": {**b_l4, "notd_bpb": b_l4_notd["bpb"], "td_bpb_gain": b_l4_notd["bpb"] - b_l4["bpb"]},
            },
            "multitimescale_b1": mt,
            **cc,
        }
        if run_width:
            rec["gate3_width"] = eval_width_scaling_matched_b8(dna, mode, device, eval_seed=8400 + sd)
        seed_results.append(rec)
        print(
            f"  [{name:18s} s={sd}] Byte256 L3={b_l3['bpb']:.3f}(Q4={b_l3['bpb_q4']:.2f},b={b_l3['exact_byte_acc']*100:.1f}%,TD={b_l3_notd['bpb']-b_l3['bpb']:+.3f}) "
            f"L4={b_l4['bpb']:.3f} | MT L2={mt['L2']['joint']*100:.1f}% L3={mt['L3']['joint']*100:.1f}%(TD={mt['L3']['td_gain']*100:+.1f}pp) "
            f"L4={mt['L4']['joint']*100:.1f}%(TD={mt['L4']['td_gain']*100:+.1f}pp) L6={mt['L6']['joint']*100:.1f}% L8={mt['L8']['joint']*100:.1f}% | "
            f"2a_A={cc['gate2a_conflict']['A_cos']:.3f}(M={cc['gate2a_conflict']['m_active_drift_ratio']:.2f}x) 2b_W4={cc['gate2b_4doc_wiki']['mean_cos']:.3f}",
            flush=True,
        )

    return {
        "scale": scale,
        "dna_bytes": DNA_SCALES_V7[scale],
        "num_bytes": int(DigitalDNAv7(101, scale).num_bytes()),
        "mode": mode,
        "tag_prefix": tag_prefix,
        "summary": agg_dicts(seed_results),
    }


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--d2-prefix", type=str, default="", help="Checkpoint prefix of winning D2 arm (e.g. '' or 'd1_pure128_')")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    wiki = WikiCorpus()
    basis = DeterministicByteBasisV7(device)
    concept_corpus = WikiConceptCorpusV4()

    # Exact fixed held-out wiki_validation & wiki_test 256-way byte batches (`B = 16, T = 1024`)
    u8_val = torch.from_numpy(basis.sample_u8_batch(wiki, "validation", 16, 1024, np.random.default_rng(97001))).to(device)
    u8_test = torch.from_numpy(basis.sample_u8_batch(wiki, "test", 16, 1024, np.random.default_rng(97002))).to(device)

    print("=== Gate B2 · Fair Baselines on Exact D_0 = 256 Deterministic Byte Basis (`B=16, T=1024`) ===")
    byte_baselines = eval_byte_baselines_256(basis, u8_val, u8_test, device)
    for k, v in byte_baselines.items():
        if "bpb_q4" in v:
            print(f"  Baseline {k:20s}: BPB={v['bpb']:.3f} (Q1={v['bpb_q1']:.2f} -> Q4={v['bpb_q4']:.2f}), byte={v['exact_byte_acc']*100:.1f}%, top5={v['top5_byte_acc']*100:.1f}%")
        else:
            print(f"  Baseline {k:20s}: BPB={v['bpb']:.4f}")

    manifest: Dict[str, Dict] = {}

    print("\n=== Phase 2 D1 · Controlled Outer-Optimizer Comparison (`4kb` & `8kb`, 3 Seeds, ddof=1) ===")
    d1_arms = {}
    for arm_key, sc, pref in [
        ("4kb_pure_pgpe_128", "4kb", "d1_pure128_"),
        ("4kb_pure_pgpe_256", "4kb", "d1_pure256_"),
        ("4kb_staged_ba", "4kb", ""),
        ("8kb_pure_pgpe_128", "8kb", "d1_pure128_"),
        ("8kb_staged_ba", "8kb", ""),
    ]:
        r = audit_group(arm_key, sc, "full", pref, basis, u8_val, u8_test, concept_corpus, device, run_width=False, manifest=manifest)
        if r is not None:
            d1_arms[arm_key] = r

    print("\n=== Phase 2 D2 · Full 5-Point Local-Optimizer Capacity Scaling (`1kb -> 16kb` + `2kb no_m`, 3 Seeds, ddof=1) ===")
    d2_scales = {}
    for sc in ("1kb", "2kb", "4kb", "8kb", "16kb"):
        run_w = sc in ("2kb", "16kb")
        r = audit_group(f"d2_{sc}", sc, "full", args.d2_prefix, basis, u8_val, u8_test, concept_corpus, device, run_width=run_w, manifest=manifest)
        if r is not None:
            d2_scales[sc] = r
    no_m_2kb = audit_group("d2_2kb_no_m", "2kb", "no_m", args.d2_prefix, basis, u8_val, u8_test, concept_corpus, device, run_width=False, manifest=manifest)

    # Parametric 5-point DNA-capacity fits
    scaling_fits = {}
    if all(sc in d2_scales for sc in ("1kb", "2kb", "4kb", "8kb", "16kb")):
        kbs = [d2_scales[sc]["num_bytes"] / 1024.0 for sc in ("1kb", "2kb", "4kb", "8kb", "16kb")]
        scaling_fits["byte256_l3_bpb"] = fit_capacity_scaling(
            kbs, [d2_scales[sc]["summary"]["byte_256"]["L3"]["bpb"]["mean"] for sc in ("1kb", "2kb", "4kb", "8kb", "16kb")], lower_is_better=True
        )
        scaling_fits["byte256_l3_exact_acc"] = fit_capacity_scaling(
            kbs, [d2_scales[sc]["summary"]["byte_256"]["L3"]["exact_byte_acc"]["mean"] for sc in ("1kb", "2kb", "4kb", "8kb", "16kb")], lower_is_better=False
        )
        scaling_fits["mt_l3_joint"] = fit_capacity_scaling(
            kbs, [d2_scales[sc]["summary"]["multitimescale_b1"]["L3"]["joint"]["mean"] for sc in ("1kb", "2kb", "4kb", "8kb", "16kb")], lower_is_better=False
        )
        scaling_fits["gate2a_A_cos"] = fit_capacity_scaling(
            kbs, [d2_scales[sc]["summary"]["gate2a_conflict"]["A_cos"]["mean"] for sc in ("1kb", "2kb", "4kb", "8kb", "16kb")], lower_is_better=False
        )
        scaling_fits["gate2b_4doc_mean"] = fit_capacity_scaling(
            kbs, [d2_scales[sc]["summary"]["gate2b_4doc_wiki"]["mean_cos"]["mean"] for sc in ("1kb", "2kb", "4kb", "8kb", "16kb")], lower_is_better=False
        )

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    payload = {
        "meta": {
            "version": "v7",
            "seeds": SEEDS,
            "sd_ddof": 1,
            "d2_prefix": args.d2_prefix,
            "elapsed_sec": round(time.time() - t0, 2),
            "peak_vram_mb": round(peak_mb, 1),
            "n_checkpoints_hashed": len(manifest),
        },
        "checkpoint_sha256_manifest": manifest,
        "byte_256_baselines": byte_baselines,
        "d1_outer_optimizer_battle": d1_arms,
        "d2_capacity_scaling": d2_scales,
        "d2_2kb_no_m_control": no_m_2kb,
        "d2_parametric_fits": scaling_fits,
    }
    out_path = RES_DIR / "summary_v7.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\n[DONE] Saved {out_path} in {time.time()-t0:.1f}s (Peak GPU VRAM: {peak_mb:.1f} MB, {len(manifest)} checkpoints SHA-256 hashed)")


if __name__ == "__main__":
    main()
