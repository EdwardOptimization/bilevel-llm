"""
StreamLM v22 — Stage 1 Factorized 3-Axis Bitter-Lesson Phase-0 Tournament (`experiments/probe_phase0_v22.py`).
Controlled, matched-wall-time (120s GPU training per arm = 60s/seed x seeds [101, 202]) tournament
testing 3 genuine Bitter-Lesson axes (0 core/ branch growth, 0 core/ float growth):
  - Axis S (Outer Search): S_bilevel (unfiltered N=256 Stage-A Meta-BPTT -> pop=96 CUDA Sep-CMA-ES)
                           vs S_pure (0 lines of PyTorch STE: 4,096-draw GPU Soup -> pop=384 CUDA Sep-CMA-ES)
  - Axis M (Remove Scaffold): M_v16 (coch_only=0) vs M_coch_direct (coch_only=1) vs M_coch_explore (coch_only=2)
  - Axis U (Intracellular State Bandwidth): U_scalar1 (K=1, 2,008 B) vs U_vec4 (K=4, 2,584 B)
Evaluated strictly on blind FP64 validation across:
  L1 (N=256 & N=4,096 zero-retrain scaling slope), L2 + Exam 6 (natural zero-shot compositional), L3 (2h/3hL).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.symbolic_ecology_v22 import (  # noqa: E402
    SymbolicEcologyGeneratorV22,
    compile_streamlm_v22_libs,
    decode_morphogenesis_v22,
    dna_float_count_v22,
    eval_pop_on_batch_v22,
)
from experiments.evolve_streamlm_v22 import (  # noqa: E402
    SepCMAES,
    init_decrutched_dna_v22,
    summarize_res_v22,
)
from experiments.meta_warmup_v22 import (  # noqa: E402
    Pure2CellDNAv22,
    eval_cpp_multistage_val,
    generate_micro_batch_v22,
    metabolic_meta_bptt_loss,
)


def run_stage_a_timed(
    libs: Dict[str, Any],
    gen: SymbolicEcologyGeneratorV22,
    seed: int,
    hc: int,
    hl: int,
    u_dim: int,
    coch_only: int,
    n_max: int,
    n_init_hid: int,
    time_budget_sec: float,
    device: torch.device,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    t_start = time.monotonic()
    torch.manual_seed(seed * 1009 + ord("C"))
    rng = np.random.default_rng(seed * 7919 + ord("C"))
    lr = 2.0e-3

    # 1) Unfiltered N=128 Primordial Screen (4..6 zygotes x 10 steps, ~18s, leaving ~64s for ~85+ main BPTT steps at N=192!)
    screen_n = 128
    bptt_n = 192
    screen_mbs = [
        generate_micro_batch_v22(
            gen, arm="C", seed=seed * 300007 + k * 4099 + ord("C") * 71,
            B=6, T=80, stage_counts=(6, 0, 0, 0),
        )
        for k in range(10)
    ]
    best_t0_E, best_t0_dna = -1e18, None
    best_t1_E, best_t1_dna = -1e18, None
    best_fb_E, best_fb_dna = -1e18, init_decrutched_dna_v22(hc, hl, rng, weight_std=0.22, u_dim=u_dim)
    n_tested = 0
    for z_idx in range(6):
        if z_idx >= 3 and (time.monotonic() - t_start) >= 0.24 * time_budget_sec:
            break
        n_tested += 1
        cand = init_decrutched_dna_v22(hc, hl, rng, weight_std=0.22, u_dim=u_dim)
        m_z = Pure2CellDNAv22(hc, hl, init_flat=cand, u_dim=u_dim).to(device)
        opt_z = torch.optim.AdamW(m_z.parameters(), lr=lr, weight_decay=1e-4)
        last_e, last_gn, last_hit = -1e18, 0.0, 0.0
        for ks in range(10):
            opt_z.zero_grad(set_to_none=True)
            l_z, info_z = metabolic_meta_bptt_loss(
                m_z, screen_mbs[ks], N=screen_n, base_seed=seed * 300007 + ks * 31 + z_idx,
                toxin_scale=0.25, hard_alpha=0.0, device=device, q_alpha=0.0,
                beta_hn=4.5 + 1.0 * (ks / 9.0), beta_spk=6.0, explore_decay=1.0,
                post_ca_cut=0.04, enable_self_hear=False, coch_only=coch_only,
            )
            l_z.backward()
            gn_z = float(torch.nn.utils.clip_grad_norm_(m_z.parameters(), 1.5).item())
            if math.isfinite(gn_z) and torch.isfinite(l_z):
                opt_z.step()
            last_e = info_z["surr_E_all"]
            last_gn = gn_z if math.isfinite(gn_z) else 0.0
            last_hit = float(info_z.get("win_hit_rate", 0.0))
        if math.isfinite(last_e):
            if last_gn > 1e-2 and last_hit > 0.05 and last_e > 0.0 and last_e > best_t0_E:
                best_t0_E, best_t0_dna = last_e, m_z.export_flat_np().copy()
            if last_gn > 1e-2 and last_e > -25.0 and last_e > best_t1_E:
                best_t1_E, best_t1_dna = last_e, m_z.export_flat_np().copy()
            if last_e > best_fb_E:
                best_fb_E, best_fb_dna = last_e, m_z.export_flat_np().copy()
        if n_tested >= 4 and best_t0_dna is not None:
            break

    init_dna = best_t0_dna if best_t0_dna is not None else (best_t1_dna if best_t1_dna is not None else best_fb_dna)
    model = Pure2CellDNAv22(hc, hl, init_flat=init_dna, u_dim=u_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    max_steps = 110

    def _lr_mult(ep: int) -> float:
        if ep < 8:
            return 0.25 + 0.75 * (float(ep + 1) / 8.0)
        prog_c = float(ep - 8) / max(1.0, float(max_steps - 8))
        return 0.15 + 0.425 * (1.0 + math.cos(math.pi * min(1.0, prog_c)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    val_batches = {
        stg: gen.generate_batch("validation", B=8, T=2200, stage=stg, arm="C",
                                seed=700000 + seed * 37 + stg * 19, K=16)
        for stg in (1, 2, 3, 4)
    }

    best_dna = model.export_flat_np()
    best_val = eval_cpp_multistage_val(libs["gpu"], best_dna, hc, hl, val_batches, seed, n_max, n_init_hid, use_gpu=True)
    best_score = float(best_val["composite_score"])
    steps_done = 0

    for step in range(1, max_steps + 1):
        if (time.monotonic() - t_start) >= time_budget_sec - 1.2:
            break
        prog = min(1.0, (step - 1) / max(1.0, float(max_steps * 0.72)))
        toxin_scale = 0.25 + 0.50 * prog
        explore_decay = max(0.15, 1.0 - 0.85 * prog)
        q_alpha = 0.0 if step <= 20 else min(1.0, float(step - 20) / 40.0)
        post_ca_cut = 0.04 + 0.12 * q_alpha
        enable_self_hear = (step > 42)
        beta_hn = 5.5 + 2.5 * prog
        beta_spk = 6.0 + 12.0 * prog

        if step <= 42:
            T_step, s_counts = 85, (8, 0, 0, 0)
        elif step <= 65:
            T_step, s_counts = 95, (4, 4, 0, 0)
        else:
            T_step, s_counts = 100, (2, 2, 4, 0)

        b_seed = seed * 200003 + step * 9173 + ord("C") * 131
        mbatch = generate_micro_batch_v22(gen, arm="C", seed=b_seed, B=8, T=T_step, stage_counts=s_counts)
        opt.zero_grad(set_to_none=True)
        loss, _ = metabolic_meta_bptt_loss(
            model, mbatch, N=bptt_n, base_seed=b_seed + 17,
            toxin_scale=toxin_scale, hard_alpha=0.0, device=device, q_alpha=q_alpha,
            beta_hn=beta_hn, beta_spk=beta_spk, explore_decay=explore_decay,
            post_ca_cut=post_ca_cut, enable_self_hear=enable_self_hear, coch_only=coch_only,
        )
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5).item())
        if math.isfinite(gn) and torch.isfinite(loss):
            opt.step()
        sched.step()
        steps_done = step

        if step in (45, 65, 85, max_steps):
            cand_dna = model.export_flat_np()
            vrep = eval_cpp_multistage_val(libs["gpu"], cand_dna, hc, hl, val_batches, seed, n_max, n_init_hid, use_gpu=True)
            if float(vrep["composite_score"]) > best_score:
                best_score = float(vrep["composite_score"])
                best_dna = cand_dna.copy()

    # Final check if stopped mid-cycle
    cand_dna = model.export_flat_np()
    vrep = eval_cpp_multistage_val(libs["gpu"], cand_dna, hc, hl, val_batches, seed, n_max, n_init_hid, use_gpu=True)
    if float(vrep["composite_score"]) > best_score:
        best_score = float(vrep["composite_score"])
        best_dna = cand_dna.copy()

    return best_dna, {
        "screen_tested": n_tested,
        "bptt_steps": steps_done,
        "stageA_sec": round(time.monotonic() - t_start, 2),
        "best_metab": round(best_score, 2),
    }


def run_primordial_soup_4096(
    libs: Dict[str, Any],
    gen: SymbolicEcologyGeneratorV22,
    seed: int,
    hc: int,
    hl: int,
    u_dim: int,
    n_max: int,
    n_init_hid: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    t0 = time.monotonic()
    rng = np.random.default_rng(seed * 7717 + u_dim * 131)
    soup_b = gen.generate_batch("train", B=4, T=2200, stage=1, arm="C", seed=seed * 7717 + ord("C"), K=16)
    cands_top: List[Tuple[float, np.ndarray]] = []
    n_alive_total = 0
    for ch in range(8):
        soup = np.stack([init_decrutched_dna_v22(hc, hl, rng, weight_std=0.28, u_dim=u_dim) for _ in range(512)], axis=0)
        r = eval_pop_on_batch_v22(libs["gpu"], soup, hc, hl, n_max, n_init_hid, 1, seed * 7723 + ch, soup_b, use_gpu=True, ramp=0.0)
        f = r["fitness"].mean(axis=1)
        fd = r["total_food_gain"].mean(axis=1)
        wl = r["weight_l1_delta"].mean(axis=1)
        prs = r["prose_silent_ticks"].sum(axis=1) / np.maximum(1.0, r["prose_ticks"].sum(axis=1))
        alive = (prs >= 0.75) & (fd >= 15.0) & (wl >= 5.0)
        n_alive_total += int(alive.sum())
        sc = np.where(alive, f, np.where((prs >= 0.75) & (fd > 0.0), f - 250.0, f - 600.0))
        for idx in np.argsort(-sc)[:4]:
            cands_top.append((float(sc[idx]), soup[idx].copy()))
    cands_top.sort(key=lambda x: -x[0])
    top16 = np.stack([x[1] for x in cands_top[:16]], axis=0)
    soup_b2 = gen.generate_batch("train", B=16, T=2200, stage=1, arm="C", seed=seed * 7753 + ord("C"), K=16)
    r2 = eval_pop_on_batch_v22(libs["gpu"], top16, hc, hl, n_max, n_init_hid, 1, seed * 7757, soup_b2, use_gpu=True, ramp=0.0)
    prs2 = r2["prose_silent_ticks"].sum(axis=1) / np.maximum(1.0, r2["prose_ticks"].sum(axis=1))
    fd2 = r2["total_food_gain"].mean(axis=1)
    f2 = np.where((prs2 >= 0.75) & (fd2 >= 15.0), r2["fitness"].mean(axis=1), r2["fitness"].mean(axis=1) - 500.0)
    best_i = int(np.argmax(f2))
    return top16[best_i].copy(), {
        "soup_draws": 4096,
        "soup_alive_strict": n_alive_total,
        "soup_best_fit": round(float(r2["fitness"].mean(axis=1)[best_i]), 2),
        "soup_best_food": round(float(fd2[best_i]), 1),
        "soup_best_prs": round(float(prs2[best_i]), 3),
        "soup_sec": round(time.monotonic() - t0, 2),
    }


def run_stage_b_timed(
    libs: Dict[str, Any],
    gen: SymbolicEcologyGeneratorV22,
    stage: int,
    seed: int,
    init_dna: np.ndarray,
    hc: int,
    hl: int,
    popsize: int,
    n_max: int,
    n_init_hid: int,
    time_budget_sec: float,
    sigma_init: float,
    ramp_s1: bool = False,
) -> Tuple[np.ndarray, int]:
    t0 = time.monotonic()
    rng = np.random.default_rng(seed * 1009 + stage * 97 + ord("C"))
    bmix = (stage >= 2)
    val_hold = gen.generate_batch("validation", B=16, T=2200, stage=stage, arm="C",
                                  seed=seed * 31 + stage * 701, K=16, backward_mix=False)
    r0 = eval_pop_on_batch_v22(libs["gpu"], init_dna, hc, hl, n_max, n_init_hid, stage,
                               seed * 71 + stage * 19, val_hold, use_gpu=True, ramp=1.0)
    hof_fit = float(r0["fitness"].mean())
    hof_dna = init_dna.copy()
    es = SepCMAES(init_dna, sigma_init=sigma_init, popsize=popsize)

    g = 0
    while (time.monotonic() - t0) < time_budget_sec:
        g_seed = seed * 100003 + stage * 10007 + g * 9173
        pop, z = es.ask(rng)
        if stage == 3:
            ramp_g = min(1.0, 0.35 + 0.65 * ((time.monotonic() - t0) / max(1.0, time_budget_sec)))
        elif stage == 1 and ramp_s1:
            ramp_g = min(1.0, (time.monotonic() - t0) / max(1.0, 0.50 * time_budget_sec))
        else:
            ramp_g = 1.0
        tr_b = gen.generate_batch("train", B=8, T=2200, stage=stage, arm="C", seed=g_seed, K=16, backward_mix=bmix)
        res_tr = eval_pop_on_batch_v22(libs["gpu"], pop, hc, hl, n_max, n_init_hid, stage, g_seed + 17, tr_b, use_gpu=True, ramp=ramp_g)
        fit_sc = res_tr["fitness"].mean(axis=1)
        top_k = np.argsort(-fit_sc)[:12]
        cf_b = gen.generate_batch("train", B=16, T=2200, stage=stage, arm="C", seed=g_seed + 5003, K=16, backward_mix=bmix)
        res_cf = eval_pop_on_batch_v22(libs["gpu"], pop[top_k], hc, hl, n_max, n_init_hid, stage, g_seed + 5021, cf_b, use_gpu=True, ramp=ramp_g)
        fit_cf = res_cf["fitness"].mean(axis=1)

        fit_rank = fit_sc.copy()
        best_top = top_k[int(np.argmax(fit_cf))]
        for ri, ci in enumerate(top_k):
            fit_rank[ci] = 0.25 * fit_sc[ci] + 0.75 * fit_cf[ri]
        es.tell(pop, z, fit_rank)
        g += 1

        if (g % 3 == 0) or ((time.monotonic() - t0) >= time_budget_sec):
            cand = np.vstack([pop[best_top][None, :], es.mean.astype(np.float32)[None, :]])
            rv = eval_pop_on_batch_v22(libs["gpu"], cand, hc, hl, n_max, n_init_hid, stage,
                                       seed * 71 + stage * 19, val_hold, use_gpu=True, ramp=1.0)
            fv = rv["fitness"].mean(axis=1)
            jb = int(np.argmax(fv))
            if float(fv[jb]) > hof_fit + 0.25:
                hof_fit = float(fv[jb])
                hof_dna = cand[jb].copy()

    return hof_dna, g


def eval_arm_blind_fp64(
    libs: Dict[str, Any],
    gen: SymbolicEcologyGeneratorV22,
    dna_s1: np.ndarray,
    dna_s2: np.ndarray,
    dna_s3: np.ndarray,
    hc: int,
    hl: int,
    seed: int,
) -> Dict[str, Any]:
    lib64 = libs["cpu64"]
    b_l1_256 = gen.generate_batch("validation", B=32, T=2200, stage=1, arm="C", seed=920100 + seed, K=16)
    b_l1_4k = gen.generate_batch("validation", B=8, T=2200, stage=1, arm="C", seed=920400 + seed, K=48)
    b_l2 = gen.generate_batch("validation", B=32, T=2200, stage=2, arm="C", seed=920200 + seed, K=16)
    b_ex6 = gen.generate_compositional_batch("validation", B=16, T=2200, seed=920600 + seed)
    b_l3 = gen.generate_batch("validation", B=32, T=2200, stage=3, arm="C", seed=920300 + seed, K=16)

    r_l1_256 = eval_pop_on_batch_v22(lib64, dna_s1, hc, hl, 256, 160, 1, 930100 + seed, b_l1_256, use_gpu=False, num_threads=16)
    r_l1_4k = eval_pop_on_batch_v22(lib64, dna_s1, hc, hl, 4096, 4032, 1, 930400 + seed, b_l1_4k, use_gpu=False, num_threads=16)
    r_l2 = eval_pop_on_batch_v22(lib64, dna_s2, hc, hl, 256, 160, 2, 930200 + seed, b_l2, use_gpu=False, num_threads=16)
    r_ex6 = eval_pop_on_batch_v22(lib64, dna_s2, hc, hl, 256, 160, 2, 930600 + seed, b_ex6, use_gpu=False, num_threads=16)
    r_l3 = eval_pop_on_batch_v22(lib64, dna_s3, hc, hl, 256, 160, 3, 930300 + seed, b_l3, use_gpu=False, num_threads=16)
    r_l3_np = eval_pop_on_batch_v22(lib64, dna_s3, hc, hl, 256, 160, 3, 930300 + seed, b_l3, use_gpu=False, plasticity_on=False, num_threads=16)

    s1_256 = summarize_res_v22(r_l1_256[0])
    s1_4k = summarize_res_v22(r_l1_4k[0])
    s2 = summarize_res_v22(r_l2[0])
    sex6 = summarize_res_v22(r_ex6[0])
    s3 = summarize_res_v22(r_l3[0])
    s3_np = summarize_res_v22(r_l3_np[0])

    slope = (s1_4k["fitness_mean"] - s1_256["fitness_mean"]) / 4.0  # per 2x scale doubling (256 -> 4096 = 4 doublings)
    return {
        "L1_256_fit": round(s1_256["fitness_mean"], 2),
        "L1_256_repro": round(s1_256["repro_mean"], 3),
        "L1_256_seq1": round(s1_256["seq_l1_acc"], 4),
        "L1_256_seq2": round(s1_256["seq_l2_acc"], 4),
        "L1_256_prs": round(s1_256["prose_silence"], 4),
        "L1_256_actH": round(s1_256["mean_active_hid"], 2),
        "L1_256_deep": round(s1_256["deep_interior_frac"], 4),
        "L1_4096_fit": round(s1_4k["fitness_mean"], 2),
        "L1_4096_repro": round(s1_4k["repro_mean"], 3),
        "L1_4096_seq1": round(s1_4k["seq_l1_acc"], 4),
        "L1_4096_actH": round(s1_4k["mean_active_hid"], 2),
        "scaling_slope_per_2x": round(slope, 2),
        "L2_fit": round(s2["fitness_mean"], 2),
        "L2_mut_acc": round(s2["post_mut_acc"], 4),
        "L2_seq2": round(s2["seq_l2_acc"], 4),
        "L2_comp": round(s2["comp_zeroshot_acc"], 4),
        "Exam6_fit": round(sex6["fitness_mean"], 2),
        "Exam6_atomic": round(sex6["known_1hop_acc"], 4),
        "Exam6_comp_zeroshot": round(sex6["comp_zeroshot_acc"], 4),
        "L3_fit": round(s3["fitness_mean"], 2),
        "L3_dL_phi": round(s3["fitness_mean"] - s3_np["fitness_mean"], 2),
        "L3_2hF": round(s3["flow_2hop_acc"], 4),
        "L3_2hL": round(s3["flow_2hop_late_acc"], 4),
        "L3_3hF": round(s3["flow_3hop_acc"], 4),
        "L3_3hL": round(s3["flow_3hop_late_acc"], 4),
        "morph_s1": decode_morphogenesis_v22(dna_s1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-per-seed", type=float, default=120.0)
    ap.add_argument("--seeds", type=str, default="101,202")
    ap.add_argument("--hc", type=int, default=16)
    ap.add_argument("--hl", type=int, default=16)
    ap.add_argument("--out-dir", type=str, default="results/streamlm_v22")
    args = ap.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = SymbolicEcologyGeneratorV22()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    arms = [
        {"name": "A0_S_bilevel_M_v16_U_scalar1",     "search": "bilevel", "coch_only": 0, "u_dim": 1},
        {"name": "A1_S_pure_M_v16_U_scalar1",        "search": "pure",    "coch_only": 0, "u_dim": 1},
        {"name": "A2_S_bilevel_M_coch_direct_U1",    "search": "bilevel", "coch_only": 1, "u_dim": 1},
        {"name": "A3_S_bilevel_M_coch_explore_U1",   "search": "bilevel", "coch_only": 2, "u_dim": 1},
        {"name": "A4_S_bilevel_M_v16_U_vec4",        "search": "bilevel", "coch_only": 0, "u_dim": 4},
        {"name": "A5_S_pure_M_v16_U_vec4",           "search": "pure",    "coch_only": 0, "u_dim": 4},
    ]

    lib_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
    results: Dict[str, Any] = {
        "budget_per_seed_sec": args.budget_per_seed,
        "budget_per_arm_sec": args.budget_per_seed * len(seeds),
        "seeds": seeds,
        "arms": {},
    }
    t_all = time.monotonic()

    for arm in arms:
        aname = arm["name"]
        if aname == "A5_S_pure_M_v16_U_vec4":
            a1 = results["arms"].get("A1_S_pure_M_v16_U_scalar1", {}).get("mean", {})
            if a1.get("L1_256_fit", -999.0) <= -50.0:
                print(f"\n=== [Skip {aname}] A1 S_pure stayed in Silent Stone basin (L1@256={a1.get('L1_256_fit')}) ===", flush=True)
                continue
        key = (arm["u_dim"], arm["coch_only"])
        if key not in lib_cache:
            lib_cache[key] = compile_streamlm_v22_libs(ROOT, build_gpu=True, u_dim=arm["u_dim"], coch_only=arm["coch_only"])
        libs = lib_cache[key]
        dna_bytes = dna_float_count_v22(args.hc, args.hl, u_dim=arm["u_dim"]) * 4
        print(f"\n=== [Phase-0 Arm: {aname}] search={arm['search']} coch={arm['coch_only']} u_dim={arm['u_dim']} ({dna_bytes} B) ===", flush=True)

        seed_reps: Dict[str, Any] = {}
        for seed in seeds:
            t_s = time.monotonic()
            if arm["search"] == "bilevel":
                stage_a_budget = 0.68 * args.budget_per_seed
                dna0, info0 = run_stage_a_timed(
                    libs, gen, seed, args.hc, args.hl, arm["u_dim"], arm["coch_only"],
                    256, 160, stage_a_budget, device,
                )
                popsize = 96
                sig_s1, sig_later = 0.025, 0.035
                ramp_s1 = False
            else:
                dna0, info0 = run_primordial_soup_4096(
                    libs, gen, seed, args.hc, args.hl, arm["u_dim"], 256, 160,
                )
                popsize = 384
                sig_s1, sig_later = 0.060, 0.050
                ramp_s1 = True

            rem = max(8.0, args.budget_per_seed - (time.monotonic() - t_s))
            dna_s1, g1 = run_stage_b_timed(libs, gen, 1, seed, dna0, args.hc, args.hl, popsize, 256, 160, 0.45 * rem, sig_s1, ramp_s1=ramp_s1)
            dna_s2, g2 = run_stage_b_timed(libs, gen, 2, seed, dna_s1, args.hc, args.hl, popsize, 256, 160, 0.25 * rem, sig_later)
            dna_s3, g3 = run_stage_b_timed(libs, gen, 3, seed, dna_s2, args.hc, args.hl, popsize, 256, 160, 0.30 * rem, sig_later)
            train_sec = time.monotonic() - t_s

            t_ev = time.monotonic()
            ev = eval_arm_blind_fp64(libs, gen, dna_s1, dna_s2, dna_s3, args.hc, args.hl, seed)
            ev_sec = time.monotonic() - t_ev
            seed_reps[str(seed)] = {
                "init_info": info0,
                "gens_s1_s2_s3": [g1, g2, g3],
                "train_sec": round(train_sec, 2),
                "eval_sec": round(ev_sec, 2),
                "metrics": ev,
            }
            print(f"  [seed={seed}] train={train_sec:.1f}s (init={info0}, gens={g1}/{g2}/{g3}) | "
                  f"L1@256={ev['L1_256_fit']:+6.1f} -> L1@4k={ev['L1_4096_fit']:+7.1f} (slope={ev['scaling_slope_per_2x']:+6.1f}) | "
                  f"L2={ev['L2_fit']:+6.1f} (mut={ev['L2_mut_acc']:.1%}, seq2={ev['L2_seq2']:.1%}) | "
                  f"Ex6=(at={ev['Exam6_atomic']:.1%}, comp={ev['Exam6_comp_zeroshot']:.1%}) | "
                  f"L3={ev['L3_fit']:+6.1f} (2hF/L={ev['L3_2hF']:.1%}/{ev['L3_2hL']:.1%}, 3hL={ev['L3_3hL']:.1%})",
                  flush=True)

        # Mean across seeds
        keys_avg = [
            "L1_256_fit", "L1_4096_fit", "scaling_slope_per_2x", "L1_256_seq1", "L1_256_seq2",
            "L1_256_prs", "L1_4096_actH", "L1_256_deep",
            "L2_fit", "L2_mut_acc", "L2_seq2", "L2_comp",
            "Exam6_fit", "Exam6_atomic", "Exam6_comp_zeroshot",
            "L3_fit", "L3_dL_phi", "L3_2hF", "L3_2hL", "L3_3hF", "L3_3hL",
        ]
        agg = {
            k: round(float(np.mean([seed_reps[str(s)]["metrics"][k] for s in seeds])), 4)
            for k in keys_avg
        }
        results["arms"][aname] = {
            "config": arm,
            "dna_bytes": dna_bytes,
            "mean": agg,
            "seeds": seed_reps,
        }
        print(f"  ==> [MEAN {aname}] L1@256={agg['L1_256_fit']:+6.1f} | L1@4k={agg['L1_4096_fit']:+7.1f} "
              f"(slope={agg['scaling_slope_per_2x']:+6.1f}) | L2={agg['L2_fit']:+6.1f} | "
              f"Ex6=(at={agg['Exam6_atomic']:.1%}, comp={agg['Exam6_comp_zeroshot']:.1%}) | "
              f"L3={agg['L3_fit']:+6.1f} (2hL={agg['L3_2hL']:.1%}, 3hL={agg['L3_3hL']:.1%})", flush=True)
        (out_dir / "phase0_bitter_lesson_ablation.json").write_text(json.dumps(results, indent=2))

    # Pick overall winner by N=4,096 scaling fitness + L2/Exam6/L3 survival
    ranked = sorted(
        results["arms"].items(),
        key=lambda kv: (
            kv[1]["mean"]["L1_4096_fit"]
            + 0.5 * kv[1]["mean"]["L1_256_fit"]
            + 0.5 * kv[1]["mean"]["L2_fit"]
            + 1.0 * kv[1]["mean"]["L3_fit"]
            + 200.0 * kv[1]["mean"]["Exam6_comp_zeroshot"]
        ),
        reverse=True,
    )
    results["winner"] = ranked[0][0]
    results["ranking"] = [k for k, _ in ranked]
    results["total_elapsed_sec"] = round(time.monotonic() - t_all, 1)

    out_path = out_dir / "phase0_bitter_lesson_ablation.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[Phase-0 Tournament Done in {results['total_elapsed_sec']:.1f}s] Winner = {results['winner']} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
