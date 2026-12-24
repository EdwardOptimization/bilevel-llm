"""
Ultra-Wide Zero-Retrain Deployment Scaling Sweep (`D in {64, 128, 256, 512, 1024, 2048, 4096}` — 64x over D=64 training width!).
Strictly `torch.no_grad()` deployment ONLY — ZERO retraining — using locked frozen `v7 2 KB` and `v7 4 KB` `.bin` rules
(`n = 3` seeds `101, 202, 303`, unfiltered means ± sample SD `ddof = 1`, SHA-256 checkpoint manifest).

Hard, Unsaturated Deployment Stress Benchmarks (identical episodes across ALL 7 widths via micro-batching):
  1a. 256-Pair 4-Domain Conflicting Continual Memory (post-wipe `u = h = 0`)
  1b. 512-Pair 4-Domain Conflicting Continual Memory (post-wipe `u = h = 0`)
  2.  16-Doc Real WikiText-2 Continual Recall (4x harder than Gate 2b; post-wipe `u = h = 0`)
  3.  Unseen `wiki_test` Streaming C64 (`cos`) & Zero-Peripheral 256-Way Raw-Byte `BPB` (`T = 1024`)
      + exact synchronized `ms/tick` (learn & infer), `peak_vram_mb`, and `block_skip_rate` at every width!
  4.  Saturating Power-Law Fits `y(D) = y_inf - c * D^(-alpha)` (`R^2`) across all 7 widths
      + Held-Out Extrapolation Check: fit strictly on `D = 64..1024`, predict held-out `D = 2048, 4096`!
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
from typing import Dict, List, Tuple

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["HF_HOME"] = str(ROOT / ".cache" / "hf")
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")
os.environ["TMPDIR"] = str(ROOT / ".tmp")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from core.continuous_brain_v7 import ContinuousBrainV7, DigitalDNAv7
from data.benchmarks_v2 import make_high_load_continual_episode
from data.benchmarks_v7 import DeterministicByteBasisV7
from data.concept_peripheral_v4 import WikiConceptCorpusV4
from data.language_streams import WikiCorpus

CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
PART_DIR = RES_DIR / "ultrawide_parts"
PART_DIR.mkdir(parents=True, exist_ok=True)

WIDTHS = [64, 128, 256, 512, 1024, 2048, 4096]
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


def mb_for_width(D: int, max_mb: int) -> int:
    if D >= 4096:
        return 1
    if D >= 2048:
        return min(2, max_mb)
    return max_mb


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
# 1. Hard Conflicting Continual Memory (`256-pair` & `512-pair`, post-wipe)
# ============================================================================
@torch.no_grad()
def eval_hard_continual(
    dna: DigitalDNAv7,
    D: int,
    n_pairs_total: int,
    ep: Dict,
    device: torch.device,
    eval_seed: int,
) -> Dict[str, float]:
    n_ep = ep["streams"][0].shape[0]
    n_dom = len(ep["streams"])
    ppd = n_pairs_total // n_dom
    mb = mb_for_width(D, n_ep)
    br = ContinuousBrainV7([64, D, D], 16, device)

    a_cos_l, m_cos_l, a_t1_l, m_t1_l, sk_l = [], [], [], [], []
    for s0 in range(0, n_ep, mb):
        s1 = min(n_ep, s0 + mb)
        b_cur = s1 - s0
        rg = torch.Generator(device=device).manual_seed(eval_seed + D + s0)
        st = br.init_state(b_cur, eval_seed + s0)
        for s_np, lm in zip(ep["streams"], ep["learn_masks"]):
            st_t = torch.from_numpy(s_np[s0:s1]).to(device)
            for t, dl in enumerate(lm):
                st, _, _, _, _ = br.step(dna, st, st_t[:, t], learn=dl, mode="full", track_stats=True, rng=rg)
        c_all = torch.stack([torch.from_numpy(c[s0:s1]).to(device) for c in ep["cues"]], dim=1)  # [b, 4, ppd, 64]
        v_all = torch.stack([torch.from_numpy(v[s0:s1]).to(device) for v in ep["vals"]], dim=1)
        # Chunk query if b_cur * n_pairs_total is large at D=4096
        q_chunk = 256 if D >= 2048 else n_pairs_total
        c_flat = c_all.reshape(b_cur, n_pairs_total, 64)
        xh_parts = []
        for q0 in range(0, n_pairs_total, q_chunk):
            q1 = min(n_pairs_total, q0 + q_chunk)
            qn = q1 - q0
            _, _, xhq, _, _ = br.step(
                dna, st.wipe_activations(q_mult=qn),
                c_flat[:, q0:q1].reshape(b_cur * qn, 64),
                learn=False, mode="full", rng=rg,
            )
            xh_parts.append(xhq.view(b_cur, qn, 64))
        xh_q = torch.cat(xh_parts, dim=1).view(b_cur, n_dom, ppd, 64)
        a_cos_l.append(float(cos_sim(xh_q[:, 0], v_all[:, 0]).mean().item()))
        m_cos_l.append(float(cos_sim(xh_q, v_all).mean().item()))
        all_v = v_all.reshape(b_cur, n_pairs_total, 64)
        dom_t1 = []
        for d in range(n_dom):
            xn = xh_q[:, d] / (xh_q[:, d].norm(dim=-1, keepdim=True) + 1e-8)
            sims = torch.einsum("bqd,bmd->bqm", xn, all_v)
            tgt = torch.arange(d * ppd, (d + 1) * ppd, device=device).unsqueeze(0).expand(b_cur, -1)
            dom_t1.append(float((sims.argmax(dim=-1) == tgt).float().mean().item()))
        a_t1_l.append(dom_t1[0])
        m_t1_l.append(float(np.mean(dom_t1)))
        sk_l.append(1.0 - float(st.active_blocks_sum) / float(max(1, st.total_blocks_sum)))

    return {
        "A_cos": float(np.mean(a_cos_l)),
        "mean_cos": float(np.mean(m_cos_l)),
        "A_top1": float(np.mean(a_t1_l)),
        "mean_top1": float(np.mean(m_t1_l)),
        "skip_rate": float(np.mean(sk_l)),
        "mb": int(mb),
        "n_episodes": int(n_ep),
    }


# ============================================================================
# 2. 16-Doc Real WikiText-2 Continual Recall (post-wipe `u = h = 0`)
# ============================================================================
@torch.no_grad()
def eval_16doc_wiki(
    dna: DigitalDNAv7,
    D: int,
    d16_np: np.ndarray,
    device: torch.device,
    eval_seed: int,
) -> Dict[str, float]:
    n_ep, n_docs, T_doc, D0 = d16_np.shape
    mb = mb_for_width(D, n_ep)
    br = ContinuousBrainV7([D0, D, D], 16, device)

    mean_l, doc1_l, doc16_l, e4_l, sk_l = [], [], [], [], []
    for s0 in range(0, n_ep, mb):
        s1 = min(n_ep, s0 + mb)
        b_cur = s1 - s0
        d_t = torch.from_numpy(d16_np[s0:s1]).to(device)  # [b, 16, 16, 64]
        rg = torch.Generator(device=device).manual_seed(eval_seed + D + s0)
        st = br.init_state(b_cur, eval_seed + s0)
        for di in range(n_docs):
            for _ in range(2):
                for t in range(T_doc):
                    st, _, _, _, _ = br.step(dna, st, d_t[:, di, t], learn=True, mode="full", track_stats=True, rng=rg)
        # Query all 16 docs in parallel after hard activation wipe (chunk by 8 docs at D>=2048)
        d_chunk = 8 if D >= 2048 else n_docs
        doc_cos = []
        for dc0 in range(0, n_docs, d_chunk):
            dc1 = min(n_docs, dc0 + d_chunk)
            dn = dc1 - dc0
            sq = st.wipe_activations(q_mult=dn)
            df = d_t[:, dc0:dc1].reshape(b_cur * dn, T_doc, D0)
            pw = []
            for t in range(T_doc - 1):
                sq, _, xh, _, _ = br.step(dna, sq, df[:, t], learn=False, mode="full", rng=rg)
                pw.append(xh)
            Pw = torch.stack(pw, dim=1).view(b_cur, dn, T_doc - 1, D0)
            for j in range(dn):
                doc_cos.append(float(cos_sim(Pw[:, j], d_t[:, dc0 + j, 1:]).mean().item()))
        mean_l.append(float(np.mean(doc_cos)))
        doc1_l.append(doc_cos[0])
        doc16_l.append(doc_cos[-1])
        e4_l.append(float(np.mean(doc_cos[:4])))
        sk_l.append(1.0 - float(st.active_blocks_sum) / float(max(1, st.total_blocks_sum)))

    return {
        "mean_16doc_cos": float(np.mean(mean_l)),
        "doc1_cos": float(np.mean(doc1_l)),
        "doc16_cos": float(np.mean(doc16_l)),
        "earliest4_cos": float(np.mean(e4_l)),
        "skip_rate": float(np.mean(sk_l)),
        "mb": int(mb),
        "n_episodes": int(n_ep),
    }


# ============================================================================
# 3. Unseen wiki_test Streaming C64 & 256-Way Raw-Byte BPB + Exact Timing/VRAM
# ============================================================================
@torch.no_grad()
def eval_c64_and_byte256_and_timing(
    dna: DigitalDNAv7,
    D: int,
    c64_np: np.ndarray,
    u8_val: torch.Tensor,
    u8_test: torch.Tensor,
    basis: DeterministicByteBasisV7,
    device: torch.device,
    eval_seed: int,
) -> Dict:
    # A. Exact B=1 synchronized ms/tick (learn=True & learn=False) and peak VRAM on [64, D, D]
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    br_t = ContinuousBrainV7([64, D, D], 16, device)
    st_t = br_t.init_state(1, eval_seed)
    x_t = torch.randn(1, 64, device=device)
    x_t = x_t / (x_t.norm(dim=-1, keepdim=True) + 1e-8)
    rg_t = torch.Generator(device=device).manual_seed(eval_seed)
    # Warmup
    st_t, _, _, _, _ = br_t.step(dna, st_t, x_t, learn=True, rng=rg_t)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        st_t, _, _, _, _ = br_t.step(dna, st_t, x_t, learn=True, rng=rg_t)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_learn = (time.time() - t0) * 100.0

    t0 = time.time()
    for _ in range(10):
        st_t, _, _, _, _ = br_t.step(dna, st_t, x_t, learn=False, rng=rg_t)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_infer = (time.time() - t0) * 100.0
    peak_vram_b1_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    # B. Streaming C64 (`N_ep = 4, T = 64`)
    n_c, T_c, _ = c64_np.shape
    mb_c = mb_for_width(D, n_c)
    cos_l, q1_l, q4_l, sk_c_l = [], [], [], []
    for s0 in range(0, n_c, mb_c):
        s1 = min(n_c, s0 + mb_c)
        b_cur = s1 - s0
        seq_t = torch.from_numpy(c64_np[s0:s1]).to(device)
        rg = torch.Generator(device=device).manual_seed(eval_seed + 10 + s0)
        st = br_t.init_state(b_cur, eval_seed + 10 + s0)
        pc = []
        for t in range(T_c - 1):
            st, _, xh, _, _ = br_t.step(dna, st, seq_t[:, t], learn=True, track_stats=True, rng=rg)
            pc.append(xh)
        Pc = torch.stack(pc, dim=1)
        cos_l.append(float(cos_sim(Pc[:, 12:], seq_t[:, 13:]).mean().item()))
        q1_l.append(float(cos_sim(Pc[:, :16], seq_t[:, 1:17]).mean().item()))
        q4_l.append(float(cos_sim(Pc[:, -16:], seq_t[:, -16:]).mean().item()))
        sk_c_l.append(1.0 - float(st.active_blocks_sum) / float(max(1, st.total_blocks_sum)))

    # C. Zero-Peripheral 256-Way Raw-Byte BPB (`N_ep = 2, T = 1024`, calibrated strictly on wiki_validation)
    n_b, T_b = u8_test.shape
    mb_b = mb_for_width(D, n_b)
    br_b = ContinuousBrainV7([256, D, D], 16, device)
    xv, xt = basis.encode_u8(u8_val), basis.encode_u8(u8_test)

    def run_byte(x_in: torch.Tensor, s_off: int) -> Tuple[torch.Tensor, float]:
        preds_all, sks = [], []
        for s0 in range(0, n_b, mb_b):
            s1 = min(n_b, s0 + mb_b)
            b_cur = s1 - s0
            rg = torch.Generator(device=device).manual_seed(eval_seed + s_off + s0)
            st = br_b.init_state(b_cur, eval_seed + s_off + s0)
            ps = []
            for t in range(T_b - 1):
                st, _, xh, _, _ = br_b.step(dna, st, x_in[s0:s1, t], learn=True, track_stats=True, rng=rg)
                ps.append(xh)
            preds_all.append(torch.stack(ps, dim=1))
            sks.append(1.0 - float(st.active_blocks_sum) / float(max(1, st.total_blocks_sum)))
        return torch.cat(preds_all, dim=0), float(np.mean(sks))

    pv, _ = run_byte(xv, 100)
    pt, sk_b = run_byte(xt, 200)
    rb = basis.calibrate_and_eval_bpb(pv, u8_val[:, 1:], pt, u8_test[:, 1:])
    rb["skip_rate"] = sk_b
    rb["mb"] = int(mb_b)
    rb["n_episodes"] = int(n_b)

    peak_vram_all_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    return {
        "timing": {
            "ms_per_tick_learn_b1": float(ms_learn),
            "ms_per_tick_infer_b1": float(ms_infer),
            "peak_vram_b1_mb": float(peak_vram_b1_mb),
            "peak_vram_all_mb": float(peak_vram_all_mb),
            "mb_used_c64": int(mb_c),
            "mb_used_byte": int(mb_b),
        },
        "c64_stream": {
            "cos": float(np.mean(cos_l)),
            "q1": float(np.mean(q1_l)),
            "q4": float(np.mean(q4_l)),
            "skip_rate": float(np.mean(sk_c_l)),
        },
        "byte256": rb,
    }


# ============================================================================
# 4. Saturating Power-Law Fits + Held-Out Extrapolation Check (`64..1024 -> 2048, 4096`)
# ============================================================================
def fit_power_law(D_pts: List[int], y_pts: List[float], lower_is_better: bool = False) -> Dict[str, float]:
    """Fit y(D) = y_inf - c * D^(-alpha) (or + c for lower_is_better) via exact closed-form LS over fine alpha grid."""
    x = np.asarray(D_pts, dtype=np.float64)
    y = np.asarray(y_pts, dtype=np.float64)
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-12

    best = {"r2": -1e9, "y_inf": float(y[-1]), "c": 0.0, "alpha": 0.5}
    for alpha in np.linspace(0.05, 2.50, 491):
        z = x ** (-alpha)
        slope, intercept = np.polyfit(z, y, 1)
        # y = intercept + slope * D^(-alpha)
        # Higher is better => slope <= 0 (so c = -slope >= 0, y = y_inf - c * D^(-alpha))
        # Lower is better  => slope >= 0 (so c = +slope >= 0, y = y_inf + c * D^(-alpha))
        if (not lower_is_better and slope > 0.0) or (lower_is_better and slope < 0.0):
            continue
        yp = intercept + slope * z
        r2 = 1.0 - float(np.sum((y - yp) ** 2)) / ss_tot
        if r2 > best["r2"]:
            best = {
                "r2": float(r2),
                "y_inf": float(intercept),
                "c": float(slope if lower_is_better else -slope),
                "alpha": float(alpha),
            }
    return best


def fit_and_extrapolate(D_all: List[int], y_all: List[float], lower_is_better: bool = False) -> Dict:
    full_fit = fit_power_law(D_all, y_all, lower_is_better=lower_is_better)
    # Held-out extrapolation: fit strictly on D <= 1024 (first 5 points), predict D = 2048 & 4096!
    tr_idx = [i for i, d in enumerate(D_all) if d <= 1024]
    ho_idx = [i for i, d in enumerate(D_all) if d > 1024]
    D_tr = [D_all[i] for i in tr_idx]
    y_tr = [y_all[i] for i in tr_idx]
    ho_fit = fit_power_law(D_tr, y_tr, lower_is_better=lower_is_better)

    def pred(fit_d: Dict, D: int) -> float:
        sign = 1.0 if lower_is_better else -1.0
        return float(fit_d["y_inf"] + sign * fit_d["c"] * (float(D) ** (-fit_d["alpha"])))

    preds = {}
    errs, apes = [], []
    for i in ho_idx:
        d = D_all[i]
        act = float(y_all[i])
        pr = pred(ho_fit, d)
        err = pr - act
        errs.append(abs(err))
        apes.append(abs(err) / (abs(act) + 1e-8) * 100.0)
        preds[f"D{d}"] = {"pred": pr, "actual": act, "signed_err": err, "abs_err": abs(err)}

    return {
        "full_7pt_fit": full_fit,
        "train_64_to_1024_fit": ho_fit,
        "heldout_predictions": preds,
        "heldout_mae": float(np.mean(errs)) if errs else 0.0,
        "heldout_mape_pct": float(np.mean(apes)) if apes else 0.0,
    }


def run_worker(scale: str, seed: int, device: torch.device) -> Path:
    t0 = time.time()
    p_ckpt = CKPT_DIR / f"v7_{scale}_dna_full_seed{seed}.bin"
    assert p_ckpt.exists(), f"Missing checkpoint: {p_ckpt}"
    dna = DigitalDNAv7(seed, scale).to(device)
    dna.load_bin(p_ckpt)

    wiki = WikiCorpus()
    basis = DeterministicByteBasisV7(device)
    concept_corpus = WikiConceptCorpusV4()

    # Exact fixed evaluation datasets shared identically across ALL 7 widths (`64..4096`)!
    ep256 = make_high_load_continual_episode(2, 64, 4, 64, reps=2, conflict_frac=0.65, rng=np.random.default_rng(98100 + seed))
    ep512 = make_high_load_continual_episode(2, 64, 4, 128, reps=2, conflict_frac=0.65, rng=np.random.default_rng(98200 + seed))
    d16_np = concept_corpus.sample_multidoc_batch("test", 2, 16, 16, np.random.default_rng(98300 + seed))
    c64_np = concept_corpus.sample_concept_batch("test", 4, 64, np.random.default_rng(98400 + seed))
    u8_val = torch.from_numpy(basis.sample_u8_batch(wiki, "validation", 2, 1024, np.random.default_rng(98500 + seed))).to(device)
    u8_test = torch.from_numpy(basis.sample_u8_batch(wiki, "test", 2, 1024, np.random.default_rng(98600 + seed))).to(device)

    per_width = {}
    for D in WIDTHS:
        tw0 = time.time()
        r256 = eval_hard_continual(dna, D, 256, ep256, device, eval_seed=91000 + seed)
        r512 = eval_hard_continual(dna, D, 512, ep512, device, eval_seed=92000 + seed)
        r16d = eval_16doc_wiki(dna, D, d16_np, device, eval_seed=93000 + seed)
        rcb = eval_c64_and_byte256_and_timing(dna, D, c64_np, u8_val, u8_test, basis, device, eval_seed=94000 + seed)
        per_width[f"D{D}"] = {
            "D": D,
            "mem_256pair": r256,
            "mem_512pair": r512,
            "wiki_16doc": r16d,
            **rcb,
            "width_elapsed_sec": round(time.time() - tw0, 2),
        }
        print(
            f"[UW {scale:3s} s={seed} D={D:4d}] 256p: cos={r256['mean_cos']:.3f} top1={r256['mean_top1']*100:5.1f}% | "
            f"512p: cos={r512['mean_cos']:.3f} top1={r512['mean_top1']*100:5.1f}% | "
            f"16Doc: mean={r16d['mean_16doc_cos']:.3f} doc1={r16d['doc1_cos']:.3f} | "
            f"C64={rcb['c64_stream']['cos']:.3f} BPB={rcb['byte256']['bpb']:.3f}(Q4={rcb['byte256']['bpb_q4']:.2f}) | "
            f"ms(L/I)={rcb['timing']['ms_per_tick_learn_b1']:.2f}/{rcb['timing']['ms_per_tick_infer_b1']:.2f} "
            f"VRAM={rcb['timing']['peak_vram_all_mb']:.0f}MB ({time.time()-tw0:.1f}s)",
            flush=True,
        )

    out_obj = {
        "scale": scale,
        "seed": seed,
        "checkpoint": p_ckpt.name,
        "bytes": p_ckpt.stat().st_size,
        "sha256": sha256_file(p_ckpt),
        "elapsed_sec": round(time.time() - t0, 2),
        "widths": per_width,
    }
    out_p = PART_DIR / f"uw_{scale}_s{seed}.json"
    out_p.write_text(json.dumps(out_obj, indent=2))
    print(f"[WORKER DONE] {out_p} in {time.time()-t0:.1f}s", flush=True)
    return out_p


def merge_all(scales: List[str]) -> None:
    manifest = {}
    results_by_scale = {}
    for sc in scales:
        parts = []
        for sd in SEEDS:
            p = PART_DIR / f"uw_{sc}_s{sd}.json"
            assert p.exists(), f"Missing part file: {p}"
            obj = json.loads(p.read_text())
            parts.append(obj)
            manifest[obj["checkpoint"]] = {"bytes": obj["bytes"], "sha256": obj["sha256"], "scale": sc, "seed": sd}

        width_agg = {}
        for D in WIDTHS:
            dk = f"D{D}"
            width_agg[dk] = agg_dicts([pt["widths"][dk] for pt in parts])

        # Saturating power-law fits & held-out extrapolation (64..1024 -> 2048, 4096)
        fits = {
            "mem_256pair_mean_top1": fit_and_extrapolate(WIDTHS, [width_agg[f"D{D}"]["mem_256pair"]["mean_top1"]["mean"] for D in WIDTHS], False),
            "mem_256pair_mean_cos": fit_and_extrapolate(WIDTHS, [width_agg[f"D{D}"]["mem_256pair"]["mean_cos"]["mean"] for D in WIDTHS], False),
            "mem_512pair_mean_top1": fit_and_extrapolate(WIDTHS, [width_agg[f"D{D}"]["mem_512pair"]["mean_top1"]["mean"] for D in WIDTHS], False),
            "mem_512pair_mean_cos": fit_and_extrapolate(WIDTHS, [width_agg[f"D{D}"]["mem_512pair"]["mean_cos"]["mean"] for D in WIDTHS], False),
            "wiki_16doc_mean_cos": fit_and_extrapolate(WIDTHS, [width_agg[f"D{D}"]["wiki_16doc"]["mean_16doc_cos"]["mean"] for D in WIDTHS], False),
            "wiki_16doc_doc1_cos": fit_and_extrapolate(WIDTHS, [width_agg[f"D{D}"]["wiki_16doc"]["doc1_cos"]["mean"] for D in WIDTHS], False),
            "c64_stream_cos": fit_and_extrapolate(WIDTHS, [width_agg[f"D{D}"]["c64_stream"]["cos"]["mean"] for D in WIDTHS], False),
            "byte256_bpb": fit_and_extrapolate(WIDTHS, [width_agg[f"D{D}"]["byte256"]["bpb"]["mean"] for D in WIDTHS], True),
        }

        results_by_scale[sc] = {
            "num_bytes": parts[0]["bytes"],
            "widths": width_agg,
            "power_law_fits": fits,
        }

    payload = {
        "meta": {
            "experiment": "ultrawide_64x_zero_retrain_deployment_scaling_v7",
            "widths": WIDTHS,
            "training_width": 64,
            "max_scaling_factor": 64,
            "seeds": SEEDS,
            "sd_ddof": 1,
            "strict_no_grad": True,
            "scales_audited": scales,
        },
        "checkpoint_sha256_manifest": manifest,
        "scales": results_by_scale,
    }
    out_path = RES_DIR / "ultrawide_scaling_v7.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[MERGED] Saved {out_path} ({len(manifest)} checkpoints SHA-256 hashed)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, default="worker", choices=["worker", "merge"])
    ap.add_argument("--scale", type=str, default="2kb", choices=["2kb", "4kb"])
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--scales", type=str, nargs="+", default=["2kb", "4kb"])
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    if args.mode == "worker":
        run_worker(args.scale, args.seed, device)
    else:
        merge_all(args.scales)


if __name__ == "__main__":
    main()
