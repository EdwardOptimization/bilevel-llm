"""
StreamLM v34 — Native C++17 FP64 Blind Battery, Dual-Ruler Scaling Audit (v34 Event-ATP Bus-Conserved
AND Exact Legacy v16 c_hid_maint=0.012, E_toxin=12 Ruler), Deterministic 2-Seed Germination Gate,
Cortical Survival & Mechanistic Diagnostics, and 100k Non-Senescent Marathon (`experiments/audit_streamlm_v34.py`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.streamlm_harness import summarize_rollout_res  # noqa: E402
from data.symbolic_ecology_v34 import (  # noqa: E402
    STAGE_LEGACY_V16,
    SymbolicEcologyGeneratorV34,
    compile_streamlm_v34_libs,
    decode_morphogenesis_v34,
    eval_marathon_cpu_v34,
    eval_pop_on_batch_v34,
    probe_v34_diagnostics_cpu,
)


def summarize_res_v34(res: np.ndarray) -> Dict[str, float]:
    out = summarize_rollout_res(res)
    n_tot = int(res["nursery_tot"].sum())
    n_ok = int(res["nursery_ok"].sum())
    k1_tot = int(res["known_1hop_tot"].sum())
    out["nursery_acc"] = float(n_ok) / max(1, n_tot)
    out["nursery_chord_dom"] = float(res["nursery_dom_sum"].sum()) / max(1, n_tot)
    out["known_1hop_chord_dom"] = float(res["known_1hop_dom_sum"].sum()) / max(1, k1_tot)
    out["max_abs_listen_motor_clamp"] = float(res["max_abs_listen_motor_clamp"].max())
    out["max_abs_query_motor_clamp"] = out["max_abs_listen_motor_clamp"]
    out["win_vocalizable_ticks"] = int(res["win_vocalizable_ticks"].sum())
    return out


def mean_sd(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()) if arr.size else 0.0,
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "per_seed": [float(x) for x in vals],
    }


def eval_champion_blind_battery_v34(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV34,
    dna: np.ndarray,
    hc: int,
    hl: int,
    seed: int,
    arm: str = "C",
    n_max: int = 256,
    n_init_hid: int = 160,
    T: int = 2200,
    n_streams: int = 64,
    threads: int = 12,
    tag: str = "",
) -> Dict[str, Any]:
    """Run full blind FP64 (B=64) evaluation across Stages 0..5 + N=256/1024/4096 L1(K=48)
    dual-ruler scaling (v34 event-ATP bus-conserved AND exact legacy v16 c_hid_maint=0.012, E_toxin=12 ruler)
    + mechanistic diagnostics (W_cortM_L1 vs W_coch_diag) & cortical survival (awake_final, apoptosis_total, actH)."""
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]

    stages_rep: Dict[str, Any] = {}
    for stg in (0, 1, 2, 3, 4, 5):
        b_test = gen.generate_batch(
            "test", B=n_streams, T=T, stage=stg, arm=arm,
            seed=900000 + seed * 131 + stg * 17, K=16, backward_mix=False,
        )
        r_pl = eval_pop_on_batch_v34(
            lib64, dna, hc, hl, n_max, n_init_hid, stg,
            800000 + seed * 131 + stg, b_test, use_gpu=False, plasticity_on=True, num_threads=threads,
        )
        r_np = eval_pop_on_batch_v34(
            lib64, dna, hc, hl, n_max, n_init_hid, stg,
            800000 + seed * 131 + stg, b_test, use_gpu=False, plasticity_on=False, num_threads=threads,
        )
        st = summarize_res_v34(r_pl[0])
        st_np = summarize_res_v34(r_np[0])
        st["no_plast_fitness"] = st_np["fitness_mean"]
        st["delta_L_phi"] = st["fitness_mean"] - st_np["fitness_mean"]
        stages_rep[f"S{stg}"] = st
        print(
            f"    [BLIND FP64 {tag} S{stg} seed={seed}] Fit={st['fitness_mean']:+7.2f} "
            f"(noP={st['no_plast_fitness']:+6.2f}, dL={st['delta_L_phi']:+6.2f}) | "
            f"Repro={st['repro_mean']:.2f} | 1h_dom={st['known_1hop_chord_dom']:.1%} (acc={st['known_1hop_acc']:.1%}) | "
            f"L1/2/3=({st['seq_l1_acc']:.0%}/{st['seq_l2_acc']:.0%}/{st['seq_l3_acc']:.0%}) | "
            f"mut={st['post_mut_acc']:.1%} | 2h={st['flow_2hop_acc']:.1%}/{st['flow_2hop_late_acc']:.1%} | "
            f"trust={st['trust_acc']:.1%} | awake={st['awake_final']:.1f} apop={st['apoptosis_total']:.1f} actH={st['mean_active_hid']:.1f}",
            flush=True,
        )

    b_diag = gen.generate_batch(
        "test", B=16, T=T, stage=1, arm=arm,
        seed=900000 + seed * 131 + 17, K=16, backward_mix=False,
    )
    diag = probe_v34_diagnostics_cpu(
        lib64, dna, hc, hl, n_max, n_init_hid, 1,
        800000 + seed * 131 + 1, b_diag, n_streams=8,
    )
    print(
        f"    [Diag {tag} S1 seed={seed}] W_cortM_L1={diag['w_cort_motor_l1']:.2f} | "
        f"W_coch_diag={diag['w_coch_motor_diag']:+.4f} vs off={diag['w_coch_motor_offdiag']:+.4f} "
        f"(margin={diag['w_coch_motor_margin']:+.4f}) | th_m={diag['th_motor']:.3f}, th_c={diag['th_cort_eff']:.3f}",
        flush=True,
    )

    scaling_dual: Dict[str, Any] = {}
    for nm, nh, b_cnt, n_thr in [(256, 192, 16, threads), (1024, 960, 16, threads), (4096, 4032, 8, min(threads, 8))]:
        lib_sc = lib64 if nm <= 1024 else lib32
        b_v34 = gen.generate_batch("test", B=b_cnt, T=3200, stage=1, arm=arm, seed=962500 + seed, K=48, max_seq_len=1)
        r_v34 = eval_pop_on_batch_v34(lib_sc, dna, hc, hl, nm, nh, 1, 862500 + seed, b_v34,
                                      plasticity_on=True, mitosis_on=True, num_threads=n_thr)
        sr_v34 = summarize_res_v34(r_v34[0])

        b_v16 = gen.generate_batch("test", B=b_cnt, T=3200, stage=STAGE_LEGACY_V16, arm=arm, seed=962500 + seed, K=48, max_seq_len=1)
        r_v16 = eval_pop_on_batch_v34(lib_sc, dna, hc, hl, nm, nh, STAGE_LEGACY_V16, 862500 + seed, b_v16,
                                      plasticity_on=True, mitosis_on=True, num_threads=n_thr)
        sr_v16 = summarize_res_v34(r_v16[0])

        scaling_dual[f"N{nm}_H{nh}"] = {
            "n_max": nm,
            "n_hid": nh,
            "v34_fitness": sr_v34["fitness_mean"],
            "v34_known_acc": sr_v34["known_1hop_acc"],
            "v34_1h_dom": sr_v34["known_1hop_chord_dom"],
            "v34_actH": sr_v34["mean_active_hid"],
            "v34_awake": sr_v34["awake_final"],
            "v34_apop": sr_v34["apoptosis_total"],
            "v34_g_inh": sr_v34["g_inh_final"],
            "v34_deep": sr_v34["deep_interior_frac"],
            "legacy_v16_fitness": sr_v16["fitness_mean"],
            "legacy_v16_known_acc": sr_v16["known_1hop_acc"],
            "legacy_v16_1h_dom": sr_v16["known_1hop_chord_dom"],
            "legacy_v16_actH": sr_v16["mean_active_hid"],
        }
        print(
            f"    [Scale {tag} N={nm:4d} K=48] v34_Fit={sr_v34['fitness_mean']:+7.1f} "
            f"(acc={sr_v34['known_1hop_acc']:.1%}, dom={sr_v34['known_1hop_chord_dom']:.1%}) | "
            f"legacy_v16_Fit={sr_v16['fitness_mean']:+7.1f} (acc={sr_v16['known_1hop_acc']:.1%}) | "
            f"actH={sr_v34['mean_active_hid']:.1f} awake={sr_v34['awake_final']:.0f} deep={sr_v34['deep_interior_frac']:.1%}",
            flush=True,
        )

    s1 = stages_rep["S1"]
    takeoff = bool((s1["fitness_mean"] > 10.0) and (s1["known_1hop_chord_dom"] >= 0.25))
    return {
        "stages": stages_rep,
        "scaling_L1_K48_dual": scaling_dual,
        "diagnostics": diag,
        "morphogenesis": decode_morphogenesis_v34(dna),
        "takeoff_passed": takeoff,
    }


def _battery_germinated(bat: Dict[str, Any]) -> Dict[str, Any]:
    s0 = bat.get("stages", {}).get("S0", {})
    s1 = bat.get("stages", {}).get("S1", {})
    diag = bat.get("diagnostics", {})
    apop = float(s1.get("apoptosis_total", 999.0))
    wcort = float(diag.get("w_cort_motor_l1", 0.0))
    s0_dl = float(s0.get("delta_L_phi", 0.0))
    s1_dl = float(s1.get("delta_L_phi", 0.0))
    max_dl = max(s0_dl, s1_dl)
    ok = bool((apop == 0.0) and (wcort > 0.5) and (max_dl > 15.0))
    return {
        "germinated": ok,
        "apoptosis_total": apop,
        "w_cort_motor_l1": wcort,
        "S0_fit": float(s0.get("fitness_mean", -1e9)),
        "S0_dL_phi": s0_dl,
        "S1_fit": float(s1.get("fitness_mean", -1e9)),
        "S1_dL_phi": s1_dl,
        "max_S0_S1_dL_phi": max_dl,
        "S1_1h_dom": float(s1.get("known_1hop_chord_dom", 0.0)),
    }


def check_2seed_germination(res_dir: Path, seeds: List[int]) -> Dict[str, Any]:
    """Deterministic germination gate across seeds (default [101, 202]):
    BOTH seeds must satisfy `apoptosis_total == 0 AND W_cortM_L1 > 0.5 AND max(S0_dL_phi, S1_dL_phi) > 15.0`
    on either `phase2_S1` or `phase5_S5`."""
    per_seed: Dict[str, Any] = {}
    passes: List[bool] = []
    for sd in seeds:
        rp = res_dir / f"seed{sd}_report.json"
        if not rp.is_file():
            passes.append(False)
            per_seed[str(sd)] = {"missing": True, "germinated": False}
            continue
        obj = json.loads(rp.read_text(encoding="utf-8"))
        g_s1 = _battery_germinated(obj.get("blind_battery_phase2_S1", {}))
        g_s5 = _battery_germinated(obj.get("blind_battery", {}))
        ok = bool(g_s1["germinated"] or g_s5["germinated"])
        passes.append(ok)
        per_seed[str(sd)] = {
            "germinated": ok,
            "phase2_S1": g_s1,
            "phase5_S5": g_s5,
        }
    passed_all = len(passes) >= 2 and all(passes)
    return {
        "seeds": seeds,
        "passed_all": passed_all,
        "n_germinated": int(sum(1 for x in passes if x)),
        "per_seed": per_seed,
    }


def _aggregate_batteries(per_seed: Dict[str, Any], bat_key: str) -> Dict[str, Any]:
    present_seeds = sorted(per_seed.keys(), key=int)
    stage_agg: Dict[str, Any] = {}
    scale_agg: Dict[str, Any] = {}
    diag_agg: Dict[str, Any] = {}
    for stg_k in ("S0", "S1", "S2", "S3", "S4", "S5"):
        if not present_seeds:
            continue
        stage_agg[stg_k] = {
            "fitness": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["fitness_mean"] for s in present_seeds]),
            "delta_L_phi": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["delta_L_phi"] for s in present_seeds]),
            "repro": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["repro_mean"] for s in present_seeds]),
            "known_1hop_acc": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["known_1hop_acc"] for s in present_seeds]),
            "known_1hop_chord_dom": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["known_1hop_chord_dom"] for s in present_seeds]),
            "nursery_acc": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["nursery_acc"] for s in present_seeds]),
            "nursery_chord_dom": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["nursery_chord_dom"] for s in present_seeds]),
            "seq_l1_acc": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["seq_l1_acc"] for s in present_seeds]),
            "seq_l2_acc": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["seq_l2_acc"] for s in present_seeds]),
            "seq_l3_acc": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["seq_l3_acc"] for s in present_seeds]),
            "post_mut_acc": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["post_mut_acc"] for s in present_seeds]),
            "flow_2hop_acc": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["flow_2hop_acc"] for s in present_seeds]),
            "flow_2hop_late_acc": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["flow_2hop_late_acc"] for s in present_seeds]),
            "trust_acc": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["trust_acc"] for s in present_seeds]),
            "awake_final": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["awake_final"] for s in present_seeds]),
            "apoptosis_total": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["apoptosis_total"] for s in present_seeds]),
            "mean_active_hid": mean_sd([per_seed[s][bat_key]["stages"][stg_k]["mean_active_hid"] for s in present_seeds]),
        }
    for rk in ("N256_H192", "N1024_H960", "N4096_H4032"):
        if not present_seeds:
            continue
        scale_agg[rk] = {
            "v34_fitness": mean_sd([per_seed[s][bat_key]["scaling_L1_K48_dual"][rk]["v34_fitness"] for s in present_seeds]),
            "v34_known_acc": mean_sd([per_seed[s][bat_key]["scaling_L1_K48_dual"][rk]["v34_known_acc"] for s in present_seeds]),
            "v34_1h_dom": mean_sd([per_seed[s][bat_key]["scaling_L1_K48_dual"][rk]["v34_1h_dom"] for s in present_seeds]),
            "legacy_v16_fitness": mean_sd([per_seed[s][bat_key]["scaling_L1_K48_dual"][rk]["legacy_v16_fitness"] for s in present_seeds]),
            "legacy_v16_known_acc": mean_sd([per_seed[s][bat_key]["scaling_L1_K48_dual"][rk]["legacy_v16_known_acc"] for s in present_seeds]),
        }
    if present_seeds:
        for dk in ("w_cort_motor_l1", "w_coch_motor_diag", "w_coch_motor_offdiag", "w_coch_motor_margin", "th_motor", "th_cort_eff"):
            diag_agg[dk] = mean_sd([per_seed[s][bat_key]["diagnostics"][dk] for s in present_seeds])
    return {
        "n_seeds": len(present_seeds),
        "stages_agg": stage_agg,
        "scaling_L1_K48_dual_agg": scale_agg,
        "diagnostics_agg": diag_agg,
    }


def build_seeds_summary_v34(res_dir: Path, seeds: List[int], write_as_main_summary: bool = False) -> Dict[str, Any]:
    per_seed: Dict[str, Any] = {}
    for sd in seeds:
        rp = res_dir / f"seed{sd}_report.json"
        if rp.is_file():
            per_seed[str(sd)] = json.loads(rp.read_text(encoding="utf-8"))
    comp: Dict[str, Any] = {
        "version": "StreamLM v34",
        "seeds": seeds,
        "anchor_baseline": "v16",
        "n_evol_rungs": [256, 1024],
        "blind_extrapolation_rungs": [2048, 4096, 16384],
        "germination_gate": check_2seed_germination(res_dir, seeds[:2] if len(seeds) >= 2 else seeds),
        "phase2_S1_agg": _aggregate_batteries(per_seed, "blind_battery_phase2_S1"),
        "phase5_S5_agg": _aggregate_batteries(per_seed, "blind_battery"),
    }
    (res_dir / "seeds_comparison_v34.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    if write_as_main_summary:
        (res_dir / "summary_streamlm_v34.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    return comp


def run_full_scaling_audit_v34(
    res_dir: Path,
    seeds: List[int],
    arm: str = "C",
    u_dim: int = 4,
    threads: int = 16,
) -> Dict[str, Any]:
    """Full 16-core FP64/FP32 blind scaling audit N=80..16,384 (BOTH v34 event-ATP bus-conserved AND
    exact legacy v16 c_hid_maint=0.012, E_toxin=12 ruler!) + 100k marathon -> writes summary_streamlm_v34.json."""
    libs = compile_streamlm_v34_libs(ROOT, build_gpu=False, u_dim=u_dim)
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]
    gen = SymbolicEcologyGeneratorV34()
    lib64.slm34_reset_alloc_counter()

    comp = build_seeds_summary_v34(res_dir, seeds, write_as_main_summary=False)

    scale_points = [
        (80,    16,    16, threads),
        (128,   64,    16, threads),
        (192,   128,   16, threads),
        (256,   192,   16, threads),
        (512,   448,   16, threads),
        (1024,  960,   16, threads),
        (2048,  1984,  12, min(threads, 12)),
        (4096,  4032,  8,  min(threads, 8)),
        (16384, 16320, 4,  min(threads, 4)),
    ]

    summary: Dict[str, Any] = {
        "version": "v34",
        "seeds": seeds,
        "anchor_baseline": "v16",
        "n_evol_rungs": [256, 1024],
        "blind_extrapolation_rungs": [2048, 4096, 16384],
        "germination_gate": comp["germination_gate"],
        "phase2_S1_agg": comp["phase2_S1_agg"],
        "phase5_S5_agg": comp["phase5_S5_agg"],
        "zero_retrain_scaling_armC": {},
        "zero_retrain_scaling_v34_bus_armC": {},
        "marathon_100k_non_senescent": {},
        "max_energy_balance_err": 0.0,
        "max_abs_listen_motor_clamp": 0.0,
        "runtime_heap_allocs": 0,
    }
    max_e_err = 0.0
    max_clamp = 0.0

    for nm, nh, b_cnt, n_thr in scale_points:
        v34_fits, v34_accs, v34_doms, v34_acth, v34_ginh, v34_deep = [], [], [], [], [], []
        v16_fits, v16_accs, v16_doms = [], [], []
        lib_sc = lib64 if nm <= 1024 else lib32
        for sd in seeds:
            rep = json.loads((res_dir / f"seed{sd}_report.json").read_text(encoding="utf-8"))
            bin_p = res_dir / rep["final_champion"]["file"]
            hc = int(rep["final_champion"]["hc"])
            hl = int(rep["final_champion"]["hl"])
            dna = np.frombuffer(bin_p.read_bytes(), dtype=np.float32).copy()

            b_v34 = gen.generate_batch("test", B=b_cnt, T=3200, stage=1, arm=arm, seed=962500 + sd, K=48, max_seq_len=1)
            r_v34 = eval_pop_on_batch_v34(lib_sc, dna, hc, hl, nm, nh, 1, 862500 + sd, b_v34,
                                          plasticity_on=True, mitosis_on=True, num_threads=n_thr)
            sr_v34 = summarize_res_v34(r_v34[0])

            b_v16 = gen.generate_batch("test", B=b_cnt, T=3200, stage=STAGE_LEGACY_V16, arm=arm, seed=962500 + sd, K=48, max_seq_len=1)
            r_v16 = eval_pop_on_batch_v34(lib_sc, dna, hc, hl, nm, nh, STAGE_LEGACY_V16, 862500 + sd, b_v16,
                                          plasticity_on=True, mitosis_on=True, num_threads=n_thr)
            sr_v16 = summarize_res_v34(r_v16[0])

            if nm <= 1024:
                max_e_err = max(max_e_err, sr_v34["max_energy_err"], sr_v16["max_energy_err"])
            max_clamp = max(max_clamp, sr_v34["max_abs_listen_motor_clamp"], sr_v16["max_abs_listen_motor_clamp"])

            v34_fits.append(sr_v34["fitness_mean"])
            v34_accs.append(sr_v34["known_1hop_acc"])
            v34_doms.append(sr_v34["known_1hop_chord_dom"])
            v34_acth.append(sr_v34["mean_active_hid"])
            v34_ginh.append(sr_v34["g_inh_final"])
            v34_deep.append(sr_v34["deep_interior_frac"])

            v16_fits.append(sr_v16["fitness_mean"])
            v16_accs.append(sr_v16["known_1hop_acc"])
            v16_doms.append(sr_v16["known_1hop_chord_dom"])

        summary["zero_retrain_scaling_armC"][f"N{nm}_H{nh}"] = {
            "n_max": nm, "n_hid": nh, "synapses_total": nm * nm,
            "fitness": mean_sd(v16_fits),
            "known_acc_K48": mean_sd(v16_accs),
            "known_1hop_chord_dom": mean_sd(v16_doms),
            "mean_active_hid": mean_sd(v34_acth),
            "g_inh_final": mean_sd(v34_ginh),
            "deep_interior_frac": mean_sd(v34_deep),
        }
        summary["zero_retrain_scaling_v34_bus_armC"][f"N{nm}_H{nh}"] = {
            "n_max": nm, "n_hid": nh, "synapses_total": nm * nm,
            "fitness": mean_sd(v34_fits),
            "known_acc_K48": mean_sd(v34_accs),
            "known_1hop_chord_dom": mean_sd(v34_doms),
            "mean_active_hid": mean_sd(v34_acth),
            "g_inh_final": mean_sd(v34_ginh),
            "deep_interior_frac": mean_sd(v34_deep),
        }
        print(
            f"  [Full Scale v34 N={nm:5d}] v34_Fit={np.mean(v34_fits):+7.1f} (acc={np.mean(v34_accs):.1%}) | "
            f"legacy_v16_Fit={np.mean(v16_fits):+7.1f} (acc={np.mean(v16_accs):.1%}) | "
            f"actH={np.mean(v34_acth):5.1f} (gInh={np.mean(v34_ginh):.2f}) | deep={np.mean(v34_deep):.1%}",
            flush=True,
        )

    marathon_stream = gen.generate_marathon_stream("test", T=100000, chapter_len=5000, stage=1, arm=arm, seed=982500, K=16, max_seq_len=1)
    for sd in seeds:
        rep = json.loads((res_dir / f"seed{sd}_report.json").read_text(encoding="utf-8"))
        dna = np.frombuffer((res_dir / rep["final_champion"]["file"]).read_bytes(), dtype=np.float32).copy()
        hc, hl = int(rep["final_champion"]["hc"]), int(rep["final_champion"]["hl"])
        mrep = eval_marathon_cpu_v34(lib32, dna, hc, hl, 1024, 960, 1, 882500 + sd, marathon_stream, chunk_len=10000, keep_alive_clamp=True)
        c0, c_end = mrep["chunks"][0], mrep["chunks"][-1]
        summary["marathon_100k_non_senescent"][f"seed{sd}"] = {
            "bytes_per_sec": round(mrep["bytes_per_sec"], 1),
            "chunk0_acc": c0["cur_acc"], "chunk_end_acc": c_end["cur_acc"],
            "chunk0_actH": c0["mean_active_hid"], "chunk_end_actH": c_end["mean_active_hid"],
            "final_w127_frac": c_end["w127_frac"], "final_s2_127_frac": c_end["s2_127_frac"],
            "repro_cum": c_end["repro_cum"],
        }

    summary["max_energy_balance_err"] = max_e_err
    summary["max_abs_listen_motor_clamp"] = max_clamp
    summary["runtime_heap_allocs"] = int(lib64.slm34_get_alloc_counter())
    out_json = res_dir / "summary_streamlm_v34.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    bl_v = subprocess.run(
        [sys.executable, "-IB", str(REPO_ROOT / "tools" / "bitter_lesson_gate.py"),
         "--mode", "audit-verdict", "--summary", str(out_json)],
        capture_output=True, text=True, check=False,
    )
    if bl_v.stdout.strip().startswith("{"):
        summary["bitter_lesson_verdict"] = json.loads(bl_v.stdout)
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[BL-Gate-3 Verdict (legacy v16 ruler)] {bl_v.stdout.strip()}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res-dir", type=str, default="results/streamlm_v34")
    ap.add_argument("--seeds", type=str, default="101,202")
    ap.add_argument("--mode", type=str, default="seeds-summary", choices=["check-germination", "seeds-summary", "2seed-final", "full-scaling"])
    ap.add_argument("--u-dim", type=int, default=4)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    res_dir = ROOT / args.res_dir
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    if args.mode == "check-germination":
        rep = check_2seed_germination(res_dir, seeds)
        print(json.dumps(rep, indent=2))
        sys.exit(0 if rep["passed_all"] else 2)
    elif args.mode == "seeds-summary":
        comp = build_seeds_summary_v34(res_dir, seeds, write_as_main_summary=False)
        print(json.dumps(comp, indent=2))
    elif args.mode == "2seed-final":
        comp = build_seeds_summary_v34(res_dir, seeds, write_as_main_summary=True)
        print(json.dumps(comp, indent=2))
    elif args.mode == "full-scaling":
        run_full_scaling_audit_v34(res_dir, seeds, u_dim=args.u_dim, threads=args.threads)


if __name__ == "__main__":
    main()
