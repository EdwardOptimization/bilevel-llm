#!/usr/bin/env python3
"""
Tier-1A Audit Fixes for Bilevel-LM (100% CPU, < 20s):
  1. Re-fit all 7-point D = 64..4,096 ultra-wide curves in results/ultrawide_scaling_v7.json
     with STRICT PHYSICAL BOUNDS (y_inf <= 1.0 for bounded accuracy/cosine), plus pure error
     power law (1 - y(D) = c * D^(-alpha)) and log-linear (a + b * ln D) comparison, with
     held-out D <= 1024 -> {2048, 4096} extrapolation MAE/MAPE.
  2. Evaluate blank-born Online Byte Unigram and Bigram (Dirichlet/interpolated smoothed,
     hyperparameters tuned strictly on wiki_validation) on the EXACT held-out u8_test
     (B = 16, T = 1024, seed 97001/97002) split from eval_all_gates_v7.py.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
sys.path.insert(0, str(REPO_ROOT))
if WORK_ROOT.exists():
    sys.path.insert(0, str(WORK_ROOT))

from data.benchmarks_v7 import DeterministicByteBasisV7
from data.language_streams import WikiCorpus


def fit_constrained_power_law(D: np.ndarray, y: np.ndarray, y_upper: float = 1.0) -> dict:
    """Fit y(D) = y_inf - c * D^(-alpha) with strict physical bound y_inf <= y_upper."""
    D = np.asarray(D, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-15

    # 1. Constrained saturating power law: y_inf in [max(y) + 1e-4, y_upper], alpha in [0.05, 3.0]
    best = {"sse": 1e18}
    y_lo = min(y_upper, float(np.max(y)))
    y_grid = np.linspace(max(y_lo, float(np.max(y))), y_upper, 80) if y_lo < y_upper else np.array([y_upper])
    a_grid = np.linspace(0.05, 2.50, 246)
    for alpha in a_grid:
        x = D ** (-alpha)
        # Closed-form optimal (y_inf, c) via OLS, then project y_inf <= y_upper
        xm, ym = x.mean(), y.mean()
        denom = float(np.sum((x - xm) ** 2)) + 1e-15
        c_ols = -float(np.sum((x - xm) * (y - ym))) / denom
        yinf_ols = ym + c_ols * xm
        if c_ols > 0.0 and yinf_ols <= y_upper:
            yhat = yinf_ols - c_ols * x
            sse = float(np.sum((y - yhat) ** 2))
            if sse < best["sse"]:
                best = {"sse": sse, "y_inf": float(yinf_ols), "c": float(c_ols), "alpha": float(alpha)}
        # Boundary y_inf = y_upper (pure error power law: y_upper - y = c * D^(-alpha))
        c_bnd = float(np.sum((y_upper - y) * x)) / (float(np.sum(x * x)) + 1e-15)
        if c_bnd > 0.0:
            yhat = y_upper - c_bnd * x
            sse = float(np.sum((y - yhat) ** 2))
            if sse < best["sse"]:
                best = {"sse": sse, "y_inf": float(y_upper), "c": float(c_bnd), "alpha": float(alpha)}

    r2_constrained = 1.0 - best["sse"] / ss_tot

    # 2. Pure error power law with fixed y_inf = 1.0: 1 - y = c * D^(-alpha)
    best_err = {"sse": 1e18}
    for alpha in a_grid:
        x = D ** (-alpha)
        c_bnd = float(np.sum((1.0 - y) * x)) / (float(np.sum(x * x)) + 1e-15)
        if c_bnd > 0.0:
            yhat = 1.0 - c_bnd * x
            sse = float(np.sum((y - yhat) ** 2))
            if sse < best_err["sse"]:
                best_err = {"sse": sse, "y_inf": 1.0, "c": float(c_bnd), "alpha": float(alpha)}
    r2_err = 1.0 - best_err["sse"] / ss_tot

    # 3. Log-linear reference: y = a + b * ln(D)
    lx = np.log(D)
    b_log, a_log = np.polyfit(lx, y, 1)
    yhat_log = a_log + b_log * lx
    r2_log = 1.0 - float(np.sum((y - yhat_log) ** 2)) / ss_tot

    # 4. Held-out extrapolation: fit strictly on D <= 1024, predict D in {2048, 4096}
    tr = D <= 1024
    te = D > 1024
    D_tr, y_tr = D[tr], y[tr]
    D_te, y_te = D[te], y[te]

    def _fit_tr(y_cap: float):
        b = {"sse": 1e18}
        for alpha in a_grid:
            x = D_tr ** (-alpha)
            xm, ym = x.mean(), y_tr.mean()
            denom = float(np.sum((x - xm) ** 2)) + 1e-15
            c_ols = -float(np.sum((x - xm) * (y_tr - ym))) / denom
            yinf_ols = ym + c_ols * xm
            if c_ols > 0.0 and yinf_ols <= y_cap:
                sse = float(np.sum((y_tr - (yinf_ols - c_ols * x)) ** 2))
                if sse < b["sse"]:
                    b = {"sse": sse, "y_inf": float(yinf_ols), "c": float(c_ols), "alpha": float(alpha)}
            c_bnd = float(np.sum((y_cap - y_tr) * x)) / (float(np.sum(x * x)) + 1e-15)
            if c_bnd > 0.0:
                sse = float(np.sum((y_tr - (y_cap - c_bnd * x)) ** 2))
                if sse < b["sse"]:
                    b = {"sse": sse, "y_inf": float(y_cap), "c": float(c_bnd), "alpha": float(alpha)}
        preds = b["y_inf"] - b["c"] * (D_te ** (-b["alpha"]))
        mae = float(np.mean(np.abs(preds - y_te)))
        mape = float(np.mean(np.abs(preds - y_te) / (np.abs(y_te) + 1e-12)) * 100.0)
        return {**b, "heldout_preds": [float(v) for v in preds], "heldout_actual": [float(v) for v in y_te], "mae": mae, "mape_pct": mape}

    extrap_con = _fit_tr(y_upper)

    return {
        "constrained_yinf_le_1": {
            "y_inf": best["y_inf"],
            "c": best["c"],
            "alpha": best["alpha"],
            "r2_7pt": r2_constrained,
            "heldout_D2048_4096": extrap_con,
        },
        "error_power_law_yinf_1": {
            "y_inf": 1.0,
            "c": best_err["c"],
            "alpha": best_err["alpha"],
            "r2_7pt": r2_err,
        },
        "log_linear": {
            "a": float(a_log),
            "b": float(b_log),
            "r2_7pt": r2_log,
        },
    }


def eval_online_ngram_bpb(u8_val: np.ndarray, u8_test: np.ndarray) -> dict:
    """
    Strictly blank-born single-pass online byte N-gram counters (zero pretraining,
    zero offline vocabulary prior, exact same B=16, T=1024 held-out wiki_test split):
      - Online Byte Unigram: P(b_t | b_<t) = (c(b) + alpha) / (t + 256*alpha)
      - Online Byte Bigram (interpolated with Unigram):
        P(b_t | b_{t-1}, b_<t) = (c(b_{t-1}, b) + alpha2 * P_uni(b)) / (c(b_{t-1}) + alpha2)
      - Online Byte Trigram (interpolated Bigram -> Unigram):
        P(b_t | b_{t-2}, b_{t-1}) = (c(b_{t-2}, b_{t-1}, b) + alpha3 * P_bi(b)) / (c(b_{t-2}, b_{t-1}) + alpha3)
    Smoothing hyperparameters tuned strictly on u8_val!
    """
    def run_unigram(arr: np.ndarray, alpha: float) -> dict:
        B, T = arr.shape
        nll = np.zeros((B, T - 1), dtype=np.float64)
        exact = 0
        top5 = 0
        for b in range(B):
            cnt = np.zeros(256, dtype=np.float64)
            tot = 0.0
            for t in range(T - 1):
                cnt[arr[b, t]] += 1.0
                tot += 1.0
                p = (cnt + alpha) / (tot + 256.0 * alpha)
                y = int(arr[b, t + 1])
                nll[b, t] = -math.log2(max(p[y], 1e-12))
                if int(np.argmax(p)) == y:
                    exact += 1
                if y in np.argpartition(p, -5)[-5:]:
                    top5 += 1
        q = (T - 1) // 4
        return {
            "bpb": float(nll.mean()),
            "bpb_q1": float(nll[:, :q].mean()),
            "bpb_q4": float(nll[:, -q:].mean()),
            "exact_byte_acc": exact / float(B * (T - 1)),
            "top5_byte_acc": top5 / float(B * (T - 1)),
            "alpha": alpha,
        }

    def run_bigram(arr: np.ndarray, alpha1: float, alpha2: float) -> dict:
        B, T = arr.shape
        nll = np.zeros((B, T - 1), dtype=np.float64)
        exact = 0
        top5 = 0
        for b in range(B):
            u_cnt = np.zeros(256, dtype=np.float64)
            bi_cnt = np.zeros((256, 256), dtype=np.float64)
            bi_tot = np.zeros(256, dtype=np.float64)
            tot = 0.0
            for t in range(T - 1):
                cur = int(arr[b, t])
                if t >= 1:
                    prev = int(arr[b, t - 1])
                    bi_cnt[prev, cur] += 1.0
                    bi_tot[prev] += 1.0
                u_cnt[cur] += 1.0
                tot += 1.0
                p_uni = (u_cnt + alpha1) / (tot + 256.0 * alpha1)
                p = (bi_cnt[cur] + alpha2 * p_uni) / (bi_tot[cur] + alpha2)
                y = int(arr[b, t + 1])
                nll[b, t] = -math.log2(max(p[y], 1e-12))
                if int(np.argmax(p)) == y:
                    exact += 1
                if y in np.argpartition(p, -5)[-5:]:
                    top5 += 1
        q = (T - 1) // 4
        return {
            "bpb": float(nll.mean()),
            "bpb_q1": float(nll[:, :q].mean()),
            "bpb_q4": float(nll[:, -q:].mean()),
            "exact_byte_acc": exact / float(B * (T - 1)),
            "top5_byte_acc": top5 / float(B * (T - 1)),
            "alpha1": alpha1,
            "alpha2": alpha2,
        }

    def run_trigram(arr: np.ndarray, alpha1: float, alpha2: float, alpha3: float) -> dict:
        B, T = arr.shape
        nll = np.zeros((B, T - 1), dtype=np.float64)
        exact = 0
        top5 = 0
        for b in range(B):
            u_cnt = np.zeros(256, dtype=np.float64)
            bi_cnt = np.zeros((256, 256), dtype=np.float64)
            bi_tot = np.zeros(256, dtype=np.float64)
            tri_cnt = {}
            tri_tot = {}
            tot = 0.0
            for t in range(T - 1):
                cur = int(arr[b, t])
                if t >= 1:
                    p1 = int(arr[b, t - 1])
                    bi_cnt[p1, cur] += 1.0
                    bi_tot[p1] += 1.0
                if t >= 2:
                    key = (int(arr[b, t - 2]), int(arr[b, t - 1]))
                    if key not in tri_cnt:
                        tri_cnt[key] = np.zeros(256, dtype=np.float64)
                        tri_tot[key] = 0.0
                    tri_cnt[key][cur] += 1.0
                    tri_tot[key] += 1.0
                u_cnt[cur] += 1.0
                tot += 1.0
                p_uni = (u_cnt + alpha1) / (tot + 256.0 * alpha1)
                p_bi = (bi_cnt[cur] + alpha2 * p_uni) / (bi_tot[cur] + alpha2)
                if t >= 1:
                    qkey = (int(arr[b, t - 1]), cur)
                    if qkey in tri_cnt:
                        p = (tri_cnt[qkey] + alpha3 * p_bi) / (tri_tot[qkey] + alpha3)
                    else:
                        p = p_bi
                else:
                    p = p_bi
                y = int(arr[b, t + 1])
                nll[b, t] = -math.log2(max(p[y], 1e-12))
                if int(np.argmax(p)) == y:
                    exact += 1
                if y in np.argpartition(p, -5)[-5:]:
                    top5 += 1
        q = (T - 1) // 4
        return {
            "bpb": float(nll.mean()),
            "bpb_q1": float(nll[:, :q].mean()),
            "bpb_q4": float(nll[:, -q:].mean()),
            "exact_byte_acc": exact / float(B * (T - 1)),
            "top5_byte_acc": top5 / float(B * (T - 1)),
            "alpha1": alpha1,
            "alpha2": alpha2,
            "alpha3": alpha3,
        }

    # Tune strictly on u8_val
    best_a1, best_u = 0.1, 99.0
    for a1 in (0.01, 0.03, 0.1, 0.3, 0.5, 1.0):
        r = run_unigram(u8_val, a1)
        if r["bpb"] < best_u:
            best_u, best_a1 = r["bpb"], a1
    best_a2, best_b = 1.0, 99.0
    for a2 in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        r = run_bigram(u8_val, best_a1, a2)
        if r["bpb"] < best_b:
            best_b, best_a2 = r["bpb"], a2
    best_a3, best_t = 1.0, 99.0
    for a3 in (0.25, 0.5, 1.0, 2.0, 4.0):
        r = run_trigram(u8_val, best_a1, best_a2, a3)
        if r["bpb"] < best_t:
            best_t, best_a3 = r["bpb"], a3

    return {
        "online_unigram": run_unigram(u8_test, best_a1),
        "online_bigram": run_bigram(u8_test, best_a1, best_a2),
        "online_trigram": run_trigram(u8_test, best_a1, best_a2, best_a3),
    }


def main() -> None:
    uw_path = REPO_ROOT / "results/ultrawide_scaling_v7.json"
    with open(uw_path) as f:
        uw = json.load(f)

    widths = [64, 128, 256, 512, 1024, 2048, 4096]
    D = np.array(widths, dtype=np.float64)
    refits = {}
    for sc in ("2kb", "4kb"):
        refits[sc] = {}
        wdict = uw["scales"][sc]["widths"]
        series = {
            "mem_256pair_top1": [wdict[f"D{w}"]["mem_256pair"]["mean_top1"]["mean"] for w in widths],
            "mem_256pair_cos":  [wdict[f"D{w}"]["mem_256pair"]["mean_cos"]["mean"] for w in widths],
            "mem_512pair_top1": [wdict[f"D{w}"]["mem_512pair"]["mean_top1"]["mean"] for w in widths],
            "mem_512pair_cos":  [wdict[f"D{w}"]["mem_512pair"]["mean_cos"]["mean"] for w in widths],
            "wiki_16doc_cos":   [wdict[f"D{w}"]["wiki_16doc"]["mean_16doc_cos"]["mean"] for w in widths],
        }
        print(f"\n=== Constrained Power-Law Refits (y_inf <= 1.0) — {sc} ===")
        for name, vals in series.items():
            rf = fit_constrained_power_law(D, np.array(vals), y_upper=1.0)
            refits[sc][name] = rf
            c = rf["constrained_yinf_le_1"]
            ex = c["heldout_D2048_4096"]
            ll = rf["log_linear"]
            print(
                f"  {name:18s}: y_inf={c['y_inf']:.3f}, alpha={c['alpha']:.3f}, R2_con={c['r2_7pt']:.4f} "
                f"(err_R2={rf['error_power_law_yinf_1']['r2_7pt']:.4f}, log_R2={ll['r2_7pt']:.4f}) | "
                f"heldout MAE={ex['mae']:.4f} MAPE={ex['mape_pct']:.2f}%"
            )

    # Exact u8_val / u8_test split from eval_all_gates_v7.py
    wiki = WikiCorpus()
    basis = DeterministicByteBasisV7(torch.device("cpu"))
    u8_val = basis.sample_u8_batch(wiki, "validation", 16, 1024, np.random.default_rng(97001))
    u8_test = basis.sample_u8_batch(wiki, "test", 16, 1024, np.random.default_rng(97002))
    ngram_res = eval_online_ngram_bpb(u8_val, u8_test)

    print("\n=== Blank-Born Online Byte N-Gram Baselines (Exact B=16, T=1024 u8_test) ===")
    for k, v in ngram_res.items():
        print(
            f"  {k:16s}: BPB={v['bpb']:.3f} (Q1={v['bpb_q1']:.2f} -> Q4={v['bpb_q4']:.2f}) | "
            f"exact={v['exact_byte_acc']*100:.1f}% top5={v['top5_byte_acc']*100:.1f}%"
        )

    out_path = REPO_ROOT / "results/tier1_powerlaw_and_ngram_v7.json"
    out = {
        "schema": "bilevel_lm_v7_tier1_constrained_powerlaws_and_online_ngram",
        "constrained_power_law_refits": refits,
        "online_byte256_ngram_baselines": ngram_res,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
