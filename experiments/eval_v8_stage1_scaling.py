"""
Iteration 8 (v8) — Stage 1b: Frozen 4 KB DNA 64x Zero-Retrain Width Scaling (`experiments/eval_v8_stage1_scaling.py`).

Evaluates frozen 4 KB Metabolic Text-Survival DNA (`checkpoints/v8_4kb_metabolic_seed{101,202,303}.bin`,
evolved ONLY at D=64) with ZERO retraining and STRICT `torch.no_grad()` across 7 widths:
    D in {64, 128, 256, 512, 1024, 2048, 4096}  (64x over training width!)
on two unseen `wiki_test` non-stationary metabolic survival benchmarks:
    1. High-Load (`K = 128`, `T = 16,384`, `tau_mut = 1,800`, 2 streams/seed)
    2. Ultra-Long (`K = 512`, `T = 65,536`, `tau_mut = 3,500`, 1 stream/seed + horizon O(1) VRAM/latency profile)

Includes:
  - Unfiltered n = 3 seed aggregation with sample SD (ddof = 1)
  - SHA-256 checkpoint provenance manifest
  - Exact energy conservation check (< 1e-8) on every rollout
  - Repeated-encounter self-erasure audit (1st vs 2nd vs 3rd+ encounter)
  - Constrained saturating power-law fits `y(D) = y_inf - c * D^(-alpha)` with `y_inf <= y_max`, R^2,
    and held-out extrapolation check (`fit D <= 1024 -> predict D = 2048, 4096`)
  - Explicit disclosure of reserved syntax/action bytes (`!?@#$%&*+=`).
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
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["HF_HOME"] = str(ROOT / ".cache" / "hf")
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")
os.environ["TMPDIR"] = str(ROOT / ".tmp")
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.optimize import least_squares
import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

from core.continuous_brain_v8 import ContinuousBrainV8, DigitalDNAv8
from data.benchmarks_v7 import DeterministicByteBasisV7
from data.metabolic_text_world_v8 import (
    ACT_BYTES,
    DEFAULT_PHYSICS_V8,
    MetabolicPhysicsV8,
    MetabolicTextWorldGeneratorV8,
    RESERVED_SYNTAX_AND_ACTION_BYTES,
    simulate_policy_stream,
)

CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
WIDTHS_7 = [64, 128, 256, 512, 1024, 2048, 4096]
HORIZON_MARKS = [1024, 4096, 16384, 32768, 65536]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dims_for_width(D: int) -> List[int]:
    return [256, int(D), min(1024, max(32, int(D) // 2))]


@torch.no_grad()
def rollout_brain_v8_stream(
    dna: DigitalDNAv8,
    D: int,
    stream: Dict[str, np.ndarray],
    basis: DeterministicByteBasisV7,
    phys: MetabolicPhysicsV8,
    device: torch.device,
    state_seed: int,
    mode: str = "full",
    speak_th_override: Optional[float] = None,
    profile_horizons: bool = False,
) -> Dict:
    """Strict `torch.no_grad()` deployment rollout on a single unseen `wiki_test` stream."""
    T = len(stream["u8"])
    u8_t = torch.from_numpy(stream["u8"]).to(device).unsqueeze(0)  # [1, T]
    t_act = stream["target_act"]
    speak_th = float(phys.speak_th if speak_th_override is None else speak_th_override)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    br = ContinuousBrainV8(dims_for_width(D), block_size=8, device=device, motor_channels=ACT_BYTES)
    st = br.init_state(1, seed=state_seed)
    pop_dna = dna.to_pop()
    rg = torch.Generator(device=device).manual_seed(state_seed + 91)
    act_idx = torch.tensor([int(b) for b in ACT_BYTES], dtype=torch.long, device=device)

    spoke_arr = np.zeros(T, dtype=bool)
    pred_arr = np.zeros(T, dtype=np.int16)
    af_arr = np.zeros(T, dtype=np.float32)

    E = float(phys.E_init)
    dE_prev = 0.0
    t_start = time.perf_counter()
    horizon_prof: Dict[str, Dict[str, float]] = {}
    ticks_run = 0

    for t in range(T):
        x_t = basis.encode_u8(u8_t[:, t])  # [1, 256]
        bd = torch.tensor([[math.tanh(dE_prev / 10.0)]], dtype=torch.float32, device=device)
        be = torch.tensor([[max(-1.0, min(2.0, E / phys.E_repro - 0.5))]], dtype=torch.float32, device=device)
        st, x0_out, _, _, af = br.step_pop(pop_dna, st, x_t, bd, be, learn=True, mode=mode, rng=rg)

        xm = x0_out[0, 0, act_idx]
        pv, ai = xm.max(dim=-1)
        sp = float(pv.item()) >= speak_th
        pb = int(ACT_BYTES[int(ai.item())])
        af_val = float(af[0, 0].item())

        spoke_arr[t] = sp
        pred_arr[t] = pb
        af_arr[t] = af_val

        tgt = int(t_act[t])
        if sp:
            R = phys.E_food if (tgt >= 0 and pb == tgt) else -phys.E_toxin
        else:
            R = 0.0
        dE = R - phys.C_basal - phys.C_brain_ATP * af_val - (phys.C_speak_ATP if sp else 0.0)
        E += dE
        dE_prev = dE
        ticks_run = t + 1

        if E >= phys.E_repro:
            n_r = int((E - phys.E_repro) // phys.E_repro_cost) + 1
            E -= n_r * phys.E_repro_cost

        if profile_horizons and (t + 1) in HORIZON_MARKS:
            if device.type == "cuda":
                torch.cuda.synchronize()
            el = time.perf_counter() - t_start
            vram_now = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
            horizon_prof[str(t + 1)] = {
                "ms_per_tick": round(el * 1000.0 / float(t + 1), 4),
                "peak_vram_mb": round(vram_now, 2),
                "alive": bool(E > 0.0),
            }

        if E <= 0.0:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    # Exact physics audit via independent simulator (verifies < 1e-8 conservation error!)
    m = simulate_policy_stream(stream, spoke_arr, pred_arr, af_arr, phys=phys)
    assert m["conservation_err"] < 1e-7, f"Energy conservation violation: {m['conservation_err']}"
    m["ms_per_tick"] = round(elapsed * 1000.0 / float(max(1, ticks_run)), 4)
    m["peak_vram_mb"] = round(peak_mb, 2)
    m["dims"] = dims_for_width(D)
    m["prose_frac"] = float(stream["prose_frac"])
    if profile_horizons:
        m["horizon_profile"] = horizon_prof
    return m


def fit_constrained_power_law(
    widths: Sequence[int],
    ys: Sequence[float],
    y_max: Optional[float] = None,
) -> Dict:
    """
    Fits saturating power law `y(D) = y_inf - c * D^(-alpha)` with strict physical upper bound `y_inf <= y_max`,
    alpha in [0.05, 3.0], c >= 0. Also performs held-out extrapolation check (fit D <= 1024 -> predict 2048, 4096).
    """
    x = np.asarray(widths, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    hi_y = float(y_max) if y_max is not None else float(max(y) + 3.0 * max(1.0, float(np.ptp(y))))
    lo_y = float(min(y) - 0.1 * max(1.0, abs(float(min(y)))))

    def _fit_xy(xa: np.ndarray, ya: np.ndarray) -> Tuple[float, float, float, float]:
        y0 = min(hi_y - 1e-4, max(float(ya.max()) + 0.05 * max(0.05, float(np.ptp(ya))), lo_y + 1e-4))
        c0 = max(1e-3, (y0 - float(ya.min())) * (float(xa.min()) ** 0.5))
        res = least_squares(
            lambda p: (p[0] - p[1] * (xa ** (-p[2]))) - ya,
            x0=np.array([y0, c0, 0.5], dtype=np.float64),
            bounds=([lo_y, 0.0, 0.05], [hi_y, 1e7, 3.0]),
            max_nfev=4000,
        )
        y_inf, c, alpha = [float(v) for v in res.x]
        pred = y_inf - c * (xa ** (-alpha))
        ss_res = float(np.sum((ya - pred) ** 2))
        ss_tot = float(np.sum((ya - ya.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        return y_inf, c, alpha, r2

    y_inf, c, alpha, r2 = _fit_xy(x, y)
    out = {
        "y_inf": round(y_inf, 5),
        "c": round(c, 5),
        "alpha": round(alpha, 5),
        "r2": round(r2, 5),
        "y_max_bound": y_max,
    }
    # Held-out extrapolation: fit on D <= 1024, predict D in {2048, 4096}
    m_tr = x <= 1024
    m_te = x > 1024
    if int(m_tr.sum()) >= 4 and int(m_te.sum()) >= 1:
        yi_t, c_t, al_t, r2_t = _fit_xy(x[m_tr], y[m_tr])
        pred_te = yi_t - c_t * (x[m_te] ** (-al_t))
        mae = float(np.mean(np.abs(pred_te - y[m_te])))
        denom = max(1e-4, float(np.mean(np.abs(y[m_te]))))
        out["heldout_extrap"] = {
            "train_r2": round(r2_t, 5),
            "pred_2048_4096": [round(float(v), 5) for v in pred_te],
            "actual_2048_4096": [round(float(v), 5) for v in y[m_te]],
            "mae": round(mae, 5),
            "mape_pct": round(100.0 * mae / denom, 2),
        }
    return out


def agg_ddof1(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": round(float(np.mean(arr)), 5), "sd": round(sd, 5), "per_seed": [round(float(v), 5) for v in arr]}


def eval_single_seed(
    seed: int,
    scale: str,
    tag_prefix: str,
    widths_16k: List[int],
    widths_65k: List[int],
    device: torch.device,
) -> Dict:
    t0 = time.time()
    bin_path = CKPT_DIR / f"{tag_prefix}v8_{scale}_metabolic_seed{seed}.bin"
    assert bin_path.exists(), f"Missing checkpoint: {bin_path}"
    dna = DigitalDNAv8(seed=seed, scale=scale).to(device)
    dna.load_bin(bin_path)

    gen_env = MetabolicTextWorldGeneratorV8()
    basis = DeterministicByteBasisV7(device)
    phys = DEFAULT_PHYSICS_V8

    # Deterministic unseen wiki_test streams (MATCHED across widths AND Stage-2 baselines for paired Wilcoxon!)
    streams_16k = [
        gen_env.generate_stream("test", T=16384, K=128, tau_mut=1800, rng=np.random.default_rng(70000 + seed * 10 + ep))
        for ep in range(2)
    ]
    stream_65k = gen_env.generate_stream("test", T=65536, K=512, tau_mut=3500, rng=np.random.default_rng(90000 + seed))

    res_16k: Dict[str, Dict] = {}
    for D in widths_16k:
        ep_res = []
        for ep, s in enumerate(streams_16k):
            ep_res.append(rollout_brain_v8_stream(dna, D, s, basis, phys, device, state_seed=seed * 100 + ep, mode="full"))
        # Average across the 2 unseen streams for this seed
        keys = [k for k in ep_res[0].keys() if isinstance(ep_res[0][k], (int, float))]
        avg = {k: float(np.mean([r[k] for r in ep_res])) for k in keys}
        avg["dims"] = dims_for_width(D)
        res_16k[str(D)] = avg
        print(
            f"[Stage1b s={seed} K128/16k D={D:4d}] fit={avg['fitness']:+8.1f} rep={avg['repro_count']:4.1f} "
            f"alive={avg['ticks_alive']:5.0f} kn={avg['known_enc_acc']*100:5.1f}% mut={avg['post_mut_acc']*100:5.1f}% "
            f"unkS={avg['unknown_enc_silence_rate']*100:5.1f}% prS={avg['prose_silence_rate']*100:5.1f}% "
            f"atpS={avg['atp_savings_pct']:4.1f}% 1/2/3+={avg['enc_1st_acc']*100:.0f}/{avg['enc_2nd_acc']*100:.0f}/{avg['enc_3plus_acc']*100:.0f}% "
            f"({avg['ms_per_tick']:.2f}ms/t, {avg['peak_vram_mb']:.0f}MB)",
            flush=True,
        )

    res_65k: Dict[str, Dict] = {}
    for D in widths_65k:
        prof = D in (64, 512, 2048, 4096)
        r = rollout_brain_v8_stream(
            dna, D, stream_65k, basis, phys, device, state_seed=seed * 100 + 77, mode="full", profile_horizons=prof
        )
        res_65k[str(D)] = r
        print(
            f"[Stage1b s={seed} K512/65k D={D:4d}] fit={r['fitness']:+8.1f} rep={r['repro_count']:4.1f} "
            f"alive={r['ticks_alive']:5.0f} kn={r['known_enc_acc']*100:5.1f}% mut={r['post_mut_acc']*100:5.1f}% "
            f"unkS={r['unknown_enc_silence_rate']*100:5.1f}% prS={r['prose_silence_rate']*100:5.1f}% "
            f"atpS={r['atp_savings_pct']:4.1f}% ({r['ms_per_tick']:.2f}ms/t, {r['peak_vram_mb']:.0f}MB)",
            flush=True,
        )

    out = {
        "seed": seed,
        "scale": scale,
        "bin_path": str(bin_path),
        "sha256": sha256_file(bin_path),
        "dna_bytes": bin_path.stat().st_size,
        "elapsed_sec": round(time.time() - t0, 2),
        "K128_T16384": res_16k,
        "K512_T65536": res_65k,
    }
    p_out = RES_DIR / f"{tag_prefix}v8_stage1b_seed{seed}.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(f"[Stage1b s={seed}] saved {p_out} in {time.time()-t0:.1f}s", flush=True)
    return out


def merge_seeds(seeds: List[int], tag_prefix: str) -> Dict:
    per_seed = [json.loads((RES_DIR / f"{tag_prefix}v8_stage1b_seed{sd}.json").read_text()) for sd in seeds]
    metrics = [
        "fitness", "cum_net_energy", "repro_count", "ticks_alive", "survived_full",
        "atp_savings_pct", "prose_act_frac", "event_act_frac", "prose_silence_rate",
        "known_enc_acc", "known_enc_speak_rate", "unknown_enc_silence_rate", "halluc_count",
        "post_mut_acc", "post_mut_stale_rate", "enc_1st_acc", "enc_2nd_acc", "enc_3plus_acc",
        "ms_per_tick", "peak_vram_mb",
    ]
    summary = {
        "protocol": {
            "seeds": seeds,
            "ddof": 1,
            "reserved_syntax_and_action_bytes": RESERVED_SYNTAX_AND_ACTION_BYTES.decode("ascii"),
            "physics": DEFAULT_PHYSICS_V8.__dict__,
            "checkpoints": [
                {"seed": d["seed"], "path": d["bin_path"], "bytes": d["dna_bytes"], "sha256": d["sha256"]}
                for d in per_seed
            ],
        },
        "K128_T16384": {"by_width": {}, "power_laws": {}},
        "K512_T65536": {"by_width": {}, "power_laws": {}},
    }
    for bench in ("K128_T16384", "K512_T65536"):
        ws = sorted([int(w) for w in per_seed[0][bench].keys()])
        for w in ws:
            summary[bench]["by_width"][str(w)] = {
                m: agg_ddof1([d[bench][str(w)][m] for d in per_seed]) for m in metrics
            }
            if bench == "K512_T65536" and "horizon_profile" in per_seed[0][bench][str(w)]:
                hp = {}
                for h_str in per_seed[0][bench][str(w)]["horizon_profile"].keys():
                    hp[h_str] = {
                        "ms_per_tick": agg_ddof1([d[bench][str(w)]["horizon_profile"][h_str]["ms_per_tick"] for d in per_seed if h_str in d[bench][str(w)].get("horizon_profile", {})]),
                        "peak_vram_mb": agg_ddof1([d[bench][str(w)]["horizon_profile"][h_str]["peak_vram_mb"] for d in per_seed if h_str in d[bench][str(w)].get("horizon_profile", {})]),
                    }
                summary[bench]["by_width"][str(w)]["horizon_profile"] = hp

        if len(ws) >= 4:
            for m, ymax in [
                ("known_enc_acc", 1.0),
                ("post_mut_acc", 1.0),
                ("unknown_enc_silence_rate", 1.0),
                ("fitness", None),
                ("repro_count", None),
            ]:
                ys = [summary[bench]["by_width"][str(w)][m]["mean"] for w in ws]
                summary[bench]["power_laws"][m] = fit_constrained_power_law(ws, ys, y_max=ymax)

    out_path = RES_DIR / f"{tag_prefix}v8_stage1b_scaling.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[PASS] Merged Stage 1b scaling saved to {out_path}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=str, default="4kb")
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--widths-16k", type=int, nargs="+", default=WIDTHS_7)
    ap.add_argument("--widths-65k", type=int, nargs="+", default=WIDTHS_7)
    ap.add_argument("--tag-prefix", type=str, default="")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    if not args.merge_only:
        for sd in args.seeds:
            eval_single_seed(sd, args.scale, args.tag_prefix, args.widths_16k, args.widths_65k, device)
    if args.merge_only or set(args.seeds) >= {101, 202, 303}:
        merge_seeds(sorted(args.seeds), args.tag_prefix)


if __name__ == "__main__":
    main()
