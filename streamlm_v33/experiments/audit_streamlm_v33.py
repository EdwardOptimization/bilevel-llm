"""
StreamLM v33 — Native C++17 FP64 Blind Battery, Dual-Ruler Scaling Audit (v33 Event-ATP Bus-Conserved
AND Exact Legacy v16 c_hid_maint=0.012, E_toxin=12 Ruler), Cortical Survival & Mechanistic Diagnostics,
and Arm 1 vs Arm 2 Strong-Inference Summary (`experiments/audit_streamlm_v33.py`).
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
from data.symbolic_ecology_v33 import (  # noqa: E402
    STAGE_LEGACY_V16,
    SymbolicEcologyGeneratorV33,
    compile_streamlm_v33_libs,
    decode_morphogenesis_v33,
    eval_marathon_cpu_v33,
    eval_pop_on_batch_v33,
    probe_v33_diagnostics_cpu,
)


def summarize_res_v33(res: np.ndarray) -> Dict[str, float]:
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


def eval_champion_blind_battery_v33(
    libs: Dict[str, ctypes.CDLL],
    gen: SymbolicEcologyGeneratorV33,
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
    dual-ruler scaling (v33 event-ATP bus-conserved AND exact legacy v16 c_hid_maint=0.012, E_toxin=12 ruler)
    + mechanistic diagnostics (W_cortM_L1 vs W_coch_diag) & cortical survival (awake_final, apoptosis_total, actH)."""
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]

    stages_rep: Dict[str, Any] = {}
    for stg in (0, 1, 2, 3, 4, 5):
        b_test = gen.generate_batch(
            "test", B=n_streams, T=T, stage=stg, arm=arm,
            seed=900000 + seed * 131 + stg * 17, K=16, backward_mix=False,
        )
        r_pl = eval_pop_on_batch_v33(
            lib64, dna, hc, hl, n_max, n_init_hid, stg,
            800000 + seed * 131 + stg, b_test, use_gpu=False, plasticity_on=True, num_threads=threads,
        )
        r_np = eval_pop_on_batch_v33(
            lib64, dna, hc, hl, n_max, n_init_hid, stg,
            800000 + seed * 131 + stg, b_test, use_gpu=False, plasticity_on=False, num_threads=threads,
        )
        st = summarize_res_v33(r_pl[0])
        st_np = summarize_res_v33(r_np[0])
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
    diag = probe_v33_diagnostics_cpu(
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
        b_v33 = gen.generate_batch("test", B=b_cnt, T=3200, stage=1, arm=arm, seed=962500 + seed, K=48, max_seq_len=1)
        r_v33 = eval_pop_on_batch_v33(lib_sc, dna, hc, hl, nm, nh, 1, 862500 + seed, b_v33,
                                      plasticity_on=True, mitosis_on=True, num_threads=n_thr)
        sr_v33 = summarize_res_v33(r_v33[0])

        b_v16 = gen.generate_batch("test", B=b_cnt, T=3200, stage=STAGE_LEGACY_V16, arm=arm, seed=962500 + seed, K=48, max_seq_len=1)
        r_v16 = eval_pop_on_batch_v33(lib_sc, dna, hc, hl, nm, nh, STAGE_LEGACY_V16, 862500 + seed, b_v16,
                                      plasticity_on=True, mitosis_on=True, num_threads=n_thr)
        sr_v16 = summarize_res_v33(r_v16[0])

        scaling_dual[f"N{nm}_H{nh}"] = {
            "n_max": nm,
            "n_hid": nh,
            "v33_fitness": sr_v33["fitness_mean"],
            "v33_known_acc": sr_v33["known_1hop_acc"],
            "v33_1h_dom": sr_v33["known_1hop_chord_dom"],
            "v33_actH": sr_v33["mean_active_hid"],
            "v33_awake": sr_v33["awake_final"],
            "v33_apop": sr_v33["apoptosis_total"],
            "v33_g_inh": sr_v33["g_inh_final"],
            "v33_deep": sr_v33["deep_interior_frac"],
            "legacy_v16_fitness": sr_v16["fitness_mean"],
            "legacy_v16_known_acc": sr_v16["known_1hop_acc"],
            "legacy_v16_1h_dom": sr_v16["known_1hop_chord_dom"],
            "legacy_v16_actH": sr_v16["mean_active_hid"],
        }
        print(
            f"    [Scale {tag} N={nm:4d} K=48] v33_Fit={sr_v33['fitness_mean']:+7.1f} "
            f"(acc={sr_v33['known_1hop_acc']:.1%}, dom={sr_v33['known_1hop_chord_dom']:.1%}) | "
            f"legacy_v16_Fit={sr_v16['fitness_mean']:+7.1f} (acc={sr_v16['known_1hop_acc']:.1%}) | "
            f"actH={sr_v33['mean_active_hid']:.1f} awake={sr_v33['awake_final']:.0f} deep={sr_v33['deep_interior_frac']:.1%}",
            flush=True,
        )

    s1 = stages_rep["S1"]
    takeoff = bool((s1["fitness_mean"] > 10.0) and (s1["known_1hop_chord_dom"] >= 0.25))
    return {
        "stages": stages_rep,
        "scaling_L1_K48_dual": scaling_dual,
        "diagnostics": diag,
        "morphogenesis": decode_morphogenesis_v33(dna),
        "takeoff_passed": takeoff,
    }


def check_2seed_takeoff(res_dir: Path, seeds: List[int]) -> Dict[str, Any]:
    """Check whether either Arm 1 or Arm 2 achieves 2/2 adult S1 Fit > +10.0 & 1h_dom >= 0.25."""
    out: Dict[str, Any] = {"seeds": seeds, "arm1": {}, "arm2": {}, "any_arm_passed_2of2": False, "winning_arm": ""}
    best_arm = ""
    best_s1_mean = -1e18
    for arm_key in ("arm1", "arm2"):
        passes = []
        s1_fits = []
        per_s = {}
        for sd in seeds:
            rp = res_dir / f"{arm_key}_seed{sd}_report.json"
            if not rp.is_file():
                passes.append(False)
                per_s[str(sd)] = {"missing": True}
                continue
            obj = json.loads(rp.read_text(encoding="utf-8"))
            bat = obj.get("blind_battery", {})
            s1 = bat.get("stages", {}).get("S1", {})
            ok = bool((float(s1.get("fitness_mean", -1e9)) > 10.0) and (float(s1.get("known_1hop_chord_dom", 0.0)) >= 0.25))
            passes.append(ok)
            s1_fits.append(float(s1.get("fitness_mean", -1e9)))
            per_s[str(sd)] = {
                "takeoff_passed": ok,
                "S1_fit": s1.get("fitness_mean"),
                "S1_dL": s1.get("delta_L_phi"),
                "S1_1h_dom": s1.get("known_1hop_chord_dom"),
                "S1_awake_final": s1.get("awake_final"),
                "S1_apoptosis_total": s1.get("apoptosis_total"),
                "S1_actH": s1.get("mean_active_hid"),
            }
        passed_all = len(passes) >= 2 and all(passes)
        out[arm_key] = {"passed_all": passed_all, "per_seed": per_s}
        if passed_all:
            out["any_arm_passed_2of2"] = True
            m_fit = float(np.mean(s1_fits)) if s1_fits else -1e18
            if m_fit > best_s1_mean:
                best_s1_mean = m_fit
                best_arm = arm_key
    out["winning_arm"] = best_arm
    return out


def build_arms_comparison_summary(res_dir: Path, seeds: List[int]) -> Dict[str, Any]:
    comp: Dict[str, Any] = {"version": "StreamLM v33", "seeds": seeds, "arms": {}}
    for arm_key in ("arm1", "arm2"):
        per_seed: Dict[str, Any] = {}
        stage_agg: Dict[str, Any] = {}
        scale_agg: Dict[str, Any] = {}
        diag_agg: Dict[str, Any] = {}
        for sd in seeds:
            rp = res_dir / f"{arm_key}_seed{sd}_report.json"
            if rp.is_file():
                per_seed[str(sd)] = json.loads(rp.read_text(encoding="utf-8"))
        present_seeds = sorted(per_seed.keys(), key=int)
        for stg_k in ("S0", "S1", "S2", "S3", "S4", "S5"):
            if not present_seeds:
                continue
            stage_agg[stg_k] = {
                "fitness": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["fitness_mean"] for s in present_seeds]),
                "delta_L_phi": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["delta_L_phi"] for s in present_seeds]),
                "repro": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["repro_mean"] for s in present_seeds]),
                "known_1hop_acc": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["known_1hop_acc"] for s in present_seeds]),
                "known_1hop_chord_dom": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["known_1hop_chord_dom"] for s in present_seeds]),
                "nursery_acc": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["nursery_acc"] for s in present_seeds]),
                "nursery_chord_dom": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["nursery_chord_dom"] for s in present_seeds]),
                "seq_l1_acc": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["seq_l1_acc"] for s in present_seeds]),
                "seq_l2_acc": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["seq_l2_acc"] for s in present_seeds]),
                "seq_l3_acc": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["seq_l3_acc"] for s in present_seeds]),
                "post_mut_acc": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["post_mut_acc"] for s in present_seeds]),
                "flow_2hop_acc": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["flow_2hop_acc"] for s in present_seeds]),
                "flow_2hop_late_acc": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["flow_2hop_late_acc"] for s in present_seeds]),
                "trust_acc": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["trust_acc"] for s in present_seeds]),
                "awake_final": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["awake_final"] for s in present_seeds]),
                "apoptosis_total": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["apoptosis_total"] for s in present_seeds]),
                "mean_active_hid": mean_sd([per_seed[s]["blind_battery"]["stages"][stg_k]["mean_active_hid"] for s in present_seeds]),
            }
        for rk in ("N256_H192", "N1024_H960", "N4096_H4032"):
            if not present_seeds:
                continue
            scale_agg[rk] = {
                "v33_fitness": mean_sd([per_seed[s]["blind_battery"]["scaling_L1_K48_dual"][rk]["v33_fitness"] for s in present_seeds]),
                "v33_known_acc": mean_sd([per_seed[s]["blind_battery"]["scaling_L1_K48_dual"][rk]["v33_known_acc"] for s in present_seeds]),
                "v33_1h_dom": mean_sd([per_seed[s]["blind_battery"]["scaling_L1_K48_dual"][rk]["v33_1h_dom"] for s in present_seeds]),
                "legacy_v16_fitness": mean_sd([per_seed[s]["blind_battery"]["scaling_L1_K48_dual"][rk]["legacy_v16_fitness"] for s in present_seeds]),
                "legacy_v16_known_acc": mean_sd([per_seed[s]["blind_battery"]["scaling_L1_K48_dual"][rk]["legacy_v16_known_acc"] for s in present_seeds]),
            }
        if present_seeds:
            for dk in ("w_cort_motor_l1", "w_coch_motor_diag", "w_coch_motor_offdiag", "w_coch_motor_margin", "th_motor", "th_cort_eff"):
                diag_agg[dk] = mean_sd([per_seed[s]["blind_battery"]["diagnostics"][dk] for s in present_seeds])
        comp["arms"][arm_key] = {
            "n_seeds": len(present_seeds),
            "stages_agg": stage_agg,
            "scaling_L1_K48_dual_agg": scale_agg,
            "diagnostics_agg": diag_agg,
        }
    (res_dir / "arms_comparison_v33.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    return comp


def run_full_scaling_audit_v33(
    res_dir: Path,
    seeds: List[int],
    arm_key: str = "arm2",
    arm: str = "C",
    u_dim: int = 4,
    threads: int = 16,
) -> Dict[str, Any]:
    """Full 16-core FP64/FP32 blind scaling audit N=80..16,384 (BOTH v33 event-ATP bus-conserved AND
    exact legacy v16 c_hid_maint=0.012, E_toxin=12 ruler!) + 100k marathon -> writes summary_streamlm_v33.json."""
    libs = compile_streamlm_v33_libs(ROOT, build_gpu=False, u_dim=u_dim)
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]
    gen = SymbolicEcologyGeneratorV33()
    lib64.slm33_reset_alloc_counter()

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
        "version": "v33",
        "audited_arm": arm_key,
        "seeds": seeds,
        "anchor_baseline": "v16",
        "n_evol_rungs": [256, 1024],
        "blind_extrapolation_rungs": [2048, 4096, 16384],
        "zero_retrain_scaling_armC": {},
        "zero_retrain_scaling_v33_bus_armC": {},
        "marathon_100k_non_senescent": {},
        "max_energy_balance_err": 0.0,
        "max_abs_listen_motor_clamp": 0.0,
        "runtime_heap_allocs": 0,
    }
    max_e_err = 0.0
    max_clamp = 0.0

    for nm, nh, b_cnt, n_thr in scale_points:
        v33_fits, v33_accs, v33_doms, v33_acth, v33_ginh, v33_deep = [], [], [], [], [], []
        v16_fits, v16_accs, v16_doms = [], [], []
        lib_sc = lib64 if nm <= 1024 else lib32
        for sd in seeds:
            rep = json.loads((res_dir / f"{arm_key}_seed{sd}_report.json").read_text(encoding="utf-8"))
            bin_p = res_dir / rep["final_champion"]["file"]
            hc = int(rep["final_champion"]["hc"])
            hl = int(rep["final_champion"]["hl"])
            dna = np.frombuffer(bin_p.read_bytes(), dtype=np.float32).copy()

            b_v33 = gen.generate_batch("test", B=b_cnt, T=3200, stage=1, arm=arm, seed=962500 + sd, K=48, max_seq_len=1)
            r_v33 = eval_pop_on_batch_v33(lib_sc, dna, hc, hl, nm, nh, 1, 862500 + sd, b_v33,
                                          plasticity_on=True, mitosis_on=True, num_threads=n_thr)
            sr_v33 = summarize_res_v33(r_v33[0])

            b_v16 = gen.generate_batch("test", B=b_cnt, T=3200, stage=STAGE_LEGACY_V16, arm=arm, seed=962500 + sd, K=48, max_seq_len=1)
            r_v16 = eval_pop_on_batch_v33(lib_sc, dna, hc, hl, nm, nh, STAGE_LEGACY_V16, 862500 + sd, b_v16,
                                          plasticity_on=True, mitosis_on=True, num_threads=n_thr)
            sr_v16 = summarize_res_v33(r_v16[0])

            if nm <= 1024:
                max_e_err = max(max_e_err, sr_v33["max_energy_err"], sr_v16["max_energy_err"])
            max_clamp = max(max_clamp, sr_v33["max_abs_listen_motor_clamp"], sr_v16["max_abs_listen_motor_clamp"])

            v33_fits.append(sr_v33["fitness_mean"])
            v33_accs.append(sr_v33["known_1hop_acc"])
            v33_doms.append(sr_v33["known_1hop_chord_dom"])
            v33_acth.append(sr_v33["mean_active_hid"])
            v33_ginh.append(sr_v33["g_inh_final"])
            v33_deep.append(sr_v33["deep_interior_frac"])

            v16_fits.append(sr_v16["fitness_mean"])
            v16_accs.append(sr_v16["known_1hop_acc"])
            v16_doms.append(sr_v16["known_1hop_chord_dom"])

        summary["zero_retrain_scaling_armC"][f"N{nm}_H{nh}"] = {
            "n_max": nm, "n_hid": nh, "synapses_total": nm * nm,
            "fitness": mean_sd(v16_fits),
            "known_acc_K48": mean_sd(v16_accs),
            "known_1hop_chord_dom": mean_sd(v16_doms),
            "mean_active_hid": mean_sd(v33_acth),
            "g_inh_final": mean_sd(v33_ginh),
            "deep_interior_frac": mean_sd(v33_deep),
        }
        summary["zero_retrain_scaling_v33_bus_armC"][f"N{nm}_H{nh}"] = {
            "n_max": nm, "n_hid": nh, "synapses_total": nm * nm,
            "fitness": mean_sd(v33_fits),
            "known_acc_K48": mean_sd(v33_accs),
            "known_1hop_chord_dom": mean_sd(v33_doms),
            "mean_active_hid": mean_sd(v33_acth),
            "g_inh_final": mean_sd(v33_ginh),
            "deep_interior_frac": mean_sd(v33_deep),
        }
        print(
            f"  [Full Scale {arm_key} N={nm:5d}] v33_Fit={np.mean(v33_fits):+7.1f} (acc={np.mean(v33_accs):.1%}) | "
            f"legacy_v16_Fit={np.mean(v16_fits):+7.1f} (acc={np.mean(v16_accs):.1%}) | "
            f"actH={np.mean(v33_acth):5.1f} (gInh={np.mean(v33_ginh):.2f}) | deep={np.mean(v33_deep):.1%}",
            flush=True,
        )

    marathon_stream = gen.generate_marathon_stream("test", T=100000, chapter_len=5000, stage=1, arm=arm, seed=982500, K=16, max_seq_len=1)
    for sd in seeds:
        rep = json.loads((res_dir / f"{arm_key}_seed{sd}_report.json").read_text(encoding="utf-8"))
        dna = np.frombuffer((res_dir / rep["final_champion"]["file"]).read_bytes(), dtype=np.float32).copy()
        hc, hl = int(rep["final_champion"]["hc"]), int(rep["final_champion"]["hl"])
        mrep = eval_marathon_cpu_v33(lib32, dna, hc, hl, 1024, 960, 1, 882500 + sd, marathon_stream, chunk_len=10000, keep_alive_clamp=True)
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
    summary["runtime_heap_allocs"] = int(lib64.slm33_get_alloc_counter())
    out_json = res_dir / "summary_streamlm_v33.json"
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
    ap.add_argument("--res-dir", type=str, default="results/streamlm_v33")
    ap.add_argument("--seeds", type=str, default="101,202")
    ap.add_argument("--mode", type=str, default="arms-summary", choices=["check-takeoff", "arms-summary", "full-scaling"])
    ap.add_argument("--arm-key", type=str, default="arm2", choices=["arm1", "arm2"])
    ap.add_argument("--u-dim", type=int, default=4)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    res_dir = ROOT / args.res_dir
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    if args.mode == "check-takeoff":
        rep = check_2seed_takeoff(res_dir, seeds)
        print(json.dumps(rep, indent=2))
        sys.exit(0 if rep["any_arm_passed_2of2"] else 2)
    elif args.mode == "arms-summary":
        comp = build_arms_comparison_summary(res_dir, seeds)
        print(json.dumps(comp, indent=2))
    elif args.mode == "full-scaling":
        build_arms_comparison_summary(res_dir, seeds)
        run_full_scaling_audit_v33(res_dir, seeds, arm_key=args.arm_key, u_dim=args.u_dim, threads=args.threads)


if __name__ == "__main__":
    main()
