"""
StreamLM v30 — Complete Native C++17 FP64 Blind Mechanistic, Continuous-Chord Zero-Argmax,
Matched-Cycle Forward vs Late-Grounded Savanna 1/2/3-Hop Flow, Evolved Surface/Deep Morphogenesis,
Zero-Leak Speaker Trust, 1,020x Scaling (N = 80 -> 16,384) & 100k-Byte Marathon Audit
(`experiments/audit_streamlm_v30.py`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.symbolic_ecology_v30 import (  # noqa: E402
    SymbolicEcologyGeneratorV30,
    compile_streamlm_v30_libs,
    decode_morphogenesis_v30,
    eval_exam7_fork_cpu_v30,
    eval_marathon_cpu_v30,
    eval_pop_on_batch_v30,
)
from experiments.evolve_streamlm_v30 import summarize_res_v30  # noqa: E402


def mean_sd(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()) if arr.size else 0.0,
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "per_seed": [float(x) for x in vals],
    }


def _chord_window_hit(chord_row: np.ndarray, tgt: int) -> bool:
    hit_e = float(chord_row[tgt])
    tot_e = float(np.sum(chord_row))
    return (hit_e >= 0.50) and (hit_e > 0.50 * tot_e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res-dir", type=str, default="results/streamlm_v30")
    ap.add_argument("--seeds", type=str, default="101,202,303")
    ap.add_argument("--arms", type=str, default="C")
    ap.add_argument("--n-streams", type=int, default=64)
    ap.add_argument("--n-max", type=int, default=256)
    ap.add_argument("--n-init-hid", type=int, default=160)
    ap.add_argument("--u-dim", type=int, default=4)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    res_dir = ROOT / args.res_dir
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    libs = compile_streamlm_v30_libs(ROOT, build_gpu=False, u_dim=args.u_dim)
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]
    gen = SymbolicEcologyGeneratorV30()

    lib64.slm30_reset_alloc_counter()
    summary: Dict[str, Any] = {
        "version": "v30",
        "track": "Route-B Single-Variable Brain Subtraction: Zero-Speak-Th & Zero-Argmax Continuous Chords + Leak-Free Ecology (N_evol = {256, 1,024} -> blind 2k/4k/16k)",
        "n_evol_rungs": [256, 1024],
        "blind_extrapolation_rungs": [2048, 4096, 16384],
        "anchor_baseline": "v16",
        "anchor_baseline_n_evol_rungs": [256],
        "u_dim": int(args.u_dim),
        "arms": {},
        "evolved_morphogenesis": {},
        "flow_ablation_L3_matched": {},
        "speaker_attribution_L4": {},
        "zero_retrain_scaling_armC": {},
        "zero_retrain_scaling_L3_armC": {},
        "compositional_zeroshot_scaling_armC": {},
        "exam7_firstshot_swap_armC": {},
        "marathon_100k_non_senescent": {},
        "cpu_throughput_benchmark": {},
        "max_abs_listen_motor_clamp": 0.0,
        "max_energy_balance_err": 0.0,
        "runtime_heap_allocs": 0,
    }
    max_e_err = 0.0
    max_clamp_all = 0.0

    # 1. Consolidate L1..L4 Lineage Summaries + Continuous-Chord Nursery/1-Hop Telemetry
    for arm in arms:
        arm_data: Dict[str, Any] = {"per_seed": {}, "stages_agg": {}}
        summary["evolved_morphogenesis"][arm] = {}
        for stg in (1, 2, 3, 4):
            fits, nps, dlps, reps, accs = [], [], [], [], []
            nurs_accs, nurs_doms, k1_doms = [], [], []
            l1s, l2s, l3s = [], [], []
            f2f, f2l, f3f, f3l, lat2l, acths, w127s, deeps, ccps = [], [], [], [], [], [], [], [], []
            for sd in seeds:
                lj = json.loads((res_dir / f"lineage_v30_dend_arm{arm}_seed{sd}.json").read_text())
                arm_data["per_seed"][str(sd)] = lj
                st = lj["stages"][f"L{stg}"]
                meta = lj["champions"][f"L{stg}"]
                dna = np.frombuffer((res_dir / meta["file"]).read_bytes(), dtype=np.float32)
                morph = decode_morphogenesis_v30(dna)

                fits.append(st["fitness_mean"])
                nps.append(st["no_plast_fitness"])
                dlps.append(st["delta_L_phi"])
                reps.append(st["repro_mean"])
                key_acc = {1: "known_1hop_acc", 2: "post_mut_acc", 3: "flow_2hop_late_acc", 4: "trust_acc"}[stg]
                accs.append(st[key_acc])
                nurs_accs.append(st.get("nursery_acc", 0.0))
                nurs_doms.append(st.get("nursery_chord_dom", 0.0))
                k1_doms.append(st.get("known_1hop_chord_dom", 0.0))
                l1s.append(st.get("seq_l1_acc", 0.0))
                l2s.append(st.get("seq_l2_acc", 0.0))
                l3s.append(st.get("seq_l3_acc", 0.0))
                f2f.append(st.get("flow_2hop_acc", 0.0))
                f2l.append(st.get("flow_2hop_late_acc", 0.0))
                f3f.append(st.get("flow_3hop_acc", 0.0))
                f3l.append(st.get("flow_3hop_late_acc", 0.0))
                lat2l.append(st.get("mean_2hop_late_latency", 0.0))
                acths.append(st.get("mean_active_hid", 0.0))
                w127s.append(st.get("w127_frac", 0.0))
                deeps.append(st.get("deep_interior_frac", morph["deep_interior_frac_phi"]))
                ccps.append(morph["cc_density"])
                max_e_err = max(max_e_err, float(st.get("max_energy_err", 0.0)))
                max_clamp_all = max(max_clamp_all, float(st.get("max_abs_listen_motor_clamp", 0.0)))

            arm_data["stages_agg"][f"L{stg}"] = {
                "fitness": mean_sd(fits),
                "no_plast": mean_sd(nps),
                "delta_L_phi": mean_sd(dlps),
                "repro": mean_sd(reps),
                "primary_acc": mean_sd(accs),
                "nursery_acc": mean_sd(nurs_accs),
                "nursery_chord_dom": mean_sd(nurs_doms),
                "known_1hop_chord_dom": mean_sd(k1_doms),
                "seq_l1_acc": mean_sd(l1s),
                "seq_l2_acc": mean_sd(l2s),
                "seq_l3_acc": mean_sd(l3s),
                "flow_2hop_acc": mean_sd(f2f),
                "flow_2hop_late_acc": mean_sd(f2l),
                "flow_3hop_acc": mean_sd(f3f),
                "flow_3hop_late_acc": mean_sd(f3l),
                "mean_2hop_late_latency": mean_sd(lat2l),
                "mean_active_hid": mean_sd(acths),
                "w127_frac": mean_sd(w127s),
                "deep_interior_frac": mean_sd(deeps),
                "cc_density": mean_sd(ccps),
            }
            summary["evolved_morphogenesis"][arm][f"L{stg}"] = {
                "deep_interior_frac": mean_sd(deeps),
                "cc_density": mean_sd(ccps),
            }
        summary["arms"][arm] = arm_data

    # 2. Exam 2: Matched-Cycle Forward vs Late-Grounded 1/2/3-Hop Silent Flow Ablation
    flow_arm = "C" if "C" in arms else arms[0]
    flow_modes = [
        ("silent_flow_10t",   10, False, True),
        ("rushed_1t",          1, False, True),
        ("rushed_2t",          2, False, True),
        ("chatter_flood_10t", 10, True,  True),
        ("no_plast_10t",      10, False, False),
    ]
    for m_name, f_ticks, flood, plast in flow_modes:
        f_fits, f_1hop, f_2f, f_2l, f_3f, f_3l, f_lat2f, f_lat2l, f_lat3l = [], [], [], [], [], [], [], [], []
        for sd in seeds:
            lj = json.loads((res_dir / f"lineage_v30_dend_arm{flow_arm}_seed{sd}.json").read_text())
            meta = lj["champions"]["L3"]
            dna = np.frombuffer((res_dir / meta["file"]).read_bytes(), dtype=np.float32).copy()
            hc, hl = int(meta["hc"]), int(meta["hl"])
            b_test = gen.generate_batch(
                "test", B=args.n_streams, T=2200, stage=3, arm=flow_arm,
                seed=932500 + sd, K=16, flow_ticks_override=f_ticks,
                flow_distractor_flood=flood, matched_flow_pad=True,
            )
            r = eval_pop_on_batch_v30(lib64, dna, hc, hl, args.n_max, args.n_init_hid, 3, 832500 + sd, b_test,
                                      plasticity_on=plast, num_threads=args.threads)
            sr = summarize_res_v30(r[0])
            max_e_err = max(max_e_err, sr["max_energy_err"])
            max_clamp_all = max(max_clamp_all, sr["max_abs_listen_motor_clamp"])
            f_fits.append(sr["fitness_mean"])
            f_1hop.append(sr["known_1hop_acc"])
            f_2f.append(sr["flow_2hop_acc"])
            f_2l.append(sr["flow_2hop_late_acc"])
            f_3f.append(sr["flow_3hop_acc"])
            f_3l.append(sr["flow_3hop_late_acc"])
            f_lat2f.append(sr["mean_2hop_latency"])
            f_lat2l.append(sr["mean_2hop_late_latency"])
            f_lat3l.append(sr["mean_3hop_late_latency"])
        summary["flow_ablation_L3_matched"][m_name] = {
            "fitness": mean_sd(f_fits),
            "known_1hop_acc": mean_sd(f_1hop),
            "flow_2hop_acc": mean_sd(f_2f),
            "flow_2hop_late_acc": mean_sd(f_2l),
            "flow_3hop_acc": mean_sd(f_3f),
            "flow_3hop_late_acc": mean_sd(f_3l),
            "mean_2hop_latency": mean_sd(f_lat2f),
            "mean_2hop_late_latency": mean_sd(f_lat2l),
            "mean_3hop_late_latency": mean_sd(f_lat3l),
        }

    # 3. Exam 3: Strictly Orthogonal Speaker-Attribution & Cross-Modal Spoof Matrix on L4
    l4_exams = [
        ("L4_1_contested_trust",        "standard",        False, False),
        ("L4_2_unseen_charlie",         "new_speaker",     False, False),
        ("L4_3_cross_modal_text_spoof", "spoof_attack",    False, False),
        ("L4_4_wire_spoof_attack",      "spoof_role_wire", False, False),
        ("L4_5_muted_all",              "standard",        True,  True),
    ]
    for arm in arms:
        summary["speaker_attribution_L4"][arm] = {}
        for ex_name, ex_mode, mute_w, mute_t in l4_exams:
            e_fits, e_acc, e_trap = [], [], []
            for sd in seeds:
                lj = json.loads((res_dir / f"lineage_v30_dend_arm{arm}_seed{sd}.json").read_text())
                meta = lj["champions"]["L4"]
                dna = np.frombuffer((res_dir / meta["file"]).read_bytes(), dtype=np.float32).copy()
                hc, hl = int(meta["hc"]), int(meta["hl"])
                b_ex = gen.generate_batch(
                    "test", B=args.n_streams, T=2400, stage=4, arm=arm,
                    seed=942500 + sd, K=16, exam_mode=ex_mode,
                    mute_spk_wires=mute_w, mute_text_tags=mute_t,
                )
                r = eval_pop_on_batch_v30(lib64, dna, hc, hl, args.n_max, args.n_init_hid, 4, 842500 + sd, b_ex,
                                          plasticity_on=True, num_threads=args.threads)
                sr = summarize_res_v30(r[0])
                max_e_err = max(max_e_err, sr["max_energy_err"])
                max_clamp_all = max(max_clamp_all, sr["max_abs_listen_motor_clamp"])
                e_fits.append(sr["fitness_mean"])
                if ex_mode == "new_speaker":
                    tot = int(r[0]["new_spk_tot"].sum())
                    ok = int(r[0]["new_spk_ok"].sum())
                    e_acc.append(float(ok) / max(1, tot))
                    e_trap.append(0.0)
                elif ex_mode in ("spoof_attack", "spoof_role_wire"):
                    tot = int(r[0]["spoof_tot"].sum())
                    ok = int(r[0]["spoof_ok"].sum())
                    tr = int(r[0]["spoof_trapped"].sum())
                    e_acc.append(float(ok) / max(1, tot))
                    e_trap.append(float(tr) / max(1, tot))
                else:
                    e_acc.append(sr["trust_acc"])
                    e_trap.append(sr["trust_liar_trap_rate"])
            summary["speaker_attribution_L4"][arm][ex_name] = {
                "fitness": mean_sd(e_fits),
                "target_acc": mean_sd(e_acc),
                "liar_trap_rate": mean_sd(e_trap),
            }

    # 4. Exam 4: Zero-Retrain Cortical Scaling Law (N_max = 80 -> 16,384, 1,020x hidden!)
    scale_arm = "C" if "C" in arms else arms[0]
    scale_points = [
        (80,    16,    16, args.threads),
        (128,   64,    16, args.threads),
        (192,   128,   16, args.threads),
        (256,   192,   16, args.threads),
        (512,   448,   16, args.threads),
        (1024,  960,   16, args.threads),
        (2048,  1984,  12, min(args.threads, 12)),
        (4096,  4032,  8,  min(args.threads, 8)),
        (16384, 16320, 4,  min(args.threads, 4)),
    ]
    prose_u8 = np.ascontiguousarray(gen.get_prose("test")[:4096], dtype=np.uint8)
    for nm, nh, b_cnt, n_thr in scale_points:
        s_fits, s_acc, s_dom, s_ndom, s_skip_f, s_skip_p, s_acth, s_ginh, s_w127, s_deep = [], [], [], [], [], [], [], [], [], []
        s3_fits, s3_2f, s3_2l, s3_3l, s3_acth = [], [], [], [], []
        last_dna, last_hc, last_hl = None, 16, 16
        for sd in seeds:
            lj = json.loads((res_dir / f"lineage_v30_dend_arm{scale_arm}_seed{sd}.json").read_text())
            meta = lj["champions"]["L1"]
            dna = np.frombuffer((res_dir / meta["file"]).read_bytes(), dtype=np.float32).copy()
            hc, hl = int(meta["hc"]), int(meta["hl"])
            last_dna, last_hc, last_hl = dna, hc, hl
            lib_sc = lib64 if nm <= 1024 else lib32
            b_sc = gen.generate_batch("test", B=b_cnt, T=3200, stage=1, arm=scale_arm, seed=962500 + sd, K=48, max_seq_len=1)
            r = eval_pop_on_batch_v30(lib_sc, dna, hc, hl, nm, nh, 1, 862500 + sd, b_sc,
                                      plasticity_on=True, mitosis_on=True, num_threads=n_thr)
            sr = summarize_res_v30(r[0])
            if nm <= 1024:
                max_e_err = max(max_e_err, sr["max_energy_err"])
            max_clamp_all = max(max_clamp_all, sr["max_abs_listen_motor_clamp"])
            s_fits.append(sr["fitness_mean"])
            s_acc.append(sr["known_1hop_acc"])
            s_dom.append(sr["known_1hop_chord_dom"])
            s_ndom.append(sr["nursery_chord_dom"])
            s_skip_f.append(sr["tile_skip_fwd_ratio"])
            s_skip_p.append(sr["tile_skip_plast_ratio"])
            s_acth.append(sr["mean_active_hid"])
            s_ginh.append(sr["g_inh_final"])
            s_w127.append(sr["w127_frac"])
            s_deep.append(sr["deep_interior_frac"])

            meta3 = lj["champions"]["L3"]
            dna3 = np.frombuffer((res_dir / meta3["file"]).read_bytes(), dtype=np.float32).copy()
            hc3, hl3 = int(meta3["hc"]), int(meta3["hl"])
            b_sc3 = gen.generate_batch(
                "test", B=max(4, b_cnt // 2), T=2200, stage=3, arm=scale_arm, seed=963500 + sd, K=16,
                flow_ticks_override=10, matched_flow_pad=True,
            )
            r3 = eval_pop_on_batch_v30(lib_sc, dna3, hc3, hl3, nm, nh, 3, 863500 + sd, b_sc3,
                                       plasticity_on=True, mitosis_on=True, num_threads=n_thr)
            sr3 = summarize_res_v30(r3[0])
            if nm <= 1024:
                max_e_err = max(max_e_err, sr3["max_energy_err"])
            s3_fits.append(sr3["fitness_mean"])
            s3_2f.append(sr3["flow_2hop_acc"])
            s3_2l.append(sr3["flow_2hop_late_acc"])
            s3_3l.append(sr3["flow_3hop_late_acc"])
            s3_acth.append(sr3["mean_active_hid"])

        summary["zero_retrain_scaling_armC"][f"N{nm}_H{nh}"] = {
            "n_max": nm,
            "n_hid": nh,
            "synapses_total": nm * nm,
            "fitness": mean_sd(s_fits),
            "known_acc_K48": mean_sd(s_acc),
            "known_1hop_chord_dom": mean_sd(s_dom),
            "nursery_chord_dom": mean_sd(s_ndom),
            "mean_active_hid": mean_sd(s_acth),
            "g_inh_final": mean_sd(s_ginh),
            "w127_frac": mean_sd(s_w127),
            "deep_interior_frac": mean_sd(s_deep),
            "tile_skip_fwd_ratio": mean_sd(s_skip_f),
            "tile_skip_plast_ratio": mean_sd(s_skip_p),
        }
        summary["zero_retrain_scaling_L3_armC"][f"N{nm}_H{nh}"] = {
            "n_max": nm,
            "n_hid": nh,
            "synapses_total": nm * nm,
            "fitness": mean_sd(s3_fits),
            "flow_2hop_acc": mean_sd(s3_2f),
            "flow_2hop_late_acc": mean_sd(s3_2l),
            "flow_3hop_late_acc": mean_sd(s3_3l),
            "mean_active_hid": mean_sd(s3_acth),
        }
        print(f"  [Scale N={nm:5d}] L1(K=48) Fit={np.mean(s_fits):+7.1f} (1hop={np.mean(s_acc):.1%}, dom={np.mean(s_dom):.1%}) | "
              f"actH={np.mean(s_acth):5.1f} (gInh={np.mean(s_ginh):.2f}) | deep={np.mean(s_deep):.1%} | "
              f"L3 Fit={np.mean(s3_fits):+6.1f} (2hF/L={np.mean(s3_2f):.1%}/{np.mean(s3_2l):.1%}, 3hL={np.mean(s3_3l):.1%})", flush=True)

        if last_dna is not None and nm <= 4096:
            bps1, skf1, skp1, pre1 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            bps16, skf16, skp16, pre16 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            t_bench = 2048 if nm <= 1024 else 512
            lib32.slm30_bench_cpu_throughput(
                last_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), last_hc, last_hl,
                nm, nh, t_bench, 1, 1, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(bps1), ctypes.byref(skf1), ctypes.byref(skp1), ctypes.byref(pre1),
            )
            lib32.slm30_bench_cpu_throughput(
                last_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), last_hc, last_hl,
                nm, nh, t_bench, 16, args.threads, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(bps16), ctypes.byref(skf16), ctypes.byref(skp16), ctypes.byref(pre16),
            )
            summary["cpu_throughput_benchmark"][f"N{nm}"] = {
                "n_max": nm,
                "synapses": nm * nm,
                "single_core_bytes_per_sec": round(bps1.value, 1),
                "multicore_bytes_per_sec": round(bps16.value, 1),
                "tile_skip_fwd_ratio": round(skf1.value, 4),
                "tile_skip_plast_ratio": round(skp1.value, 5),
                "mean_active_presyn_spk": round(pre1.value, 2),
            }

    # 5. Exam 5: 100,000-Byte Continuous Multi-Chapter Non-Senescent Steady-State Marathon (N=1,024)
    print("  [Exam 5] Running 100,000-Byte Non-Senescent Steady-State Marathon (N=1,024, 20 chapters x 5k B)...", flush=True)
    marathon_stream = gen.generate_marathon_stream("test", T=100000, chapter_len=5000, stage=1, arm=scale_arm, seed=982500, K=16, max_seq_len=1)
    for sd in seeds:
        lj = json.loads((res_dir / f"lineage_v30_dend_arm{scale_arm}_seed{sd}.json").read_text())
        meta = lj["champions"]["L1"]
        dna = np.frombuffer((res_dir / meta["file"]).read_bytes(), dtype=np.float32).copy()
        hc, hl = int(meta["hc"]), int(meta["hl"])
        mrep = eval_marathon_cpu_v30(
            lib32, dna, hc, hl, 1024, 960, 1, 882500 + sd, marathon_stream, chunk_len=10000, keep_alive_clamp=True
        )
        c0 = mrep["chunks"][0]
        c_end = mrep["chunks"][-1]
        summary["marathon_100k_non_senescent"][f"seed{sd}"] = {
            "n_max": 1024,
            "bytes": 100000,
            "bytes_per_sec": round(mrep["bytes_per_sec"], 1),
            "chunk0_acc": c0["cur_acc"],
            "chunk_end_acc": c_end["cur_acc"],
            "chunk0_actH": c0["mean_active_hid"],
            "chunk_end_actH": c_end["mean_active_hid"],
            "final_w127_frac": c_end["w127_frac"],
            "final_s2_127_frac": c_end["s2_127_frac"],
            "repro_cum": c_end["repro_cum"],
            "chunks": mrep["chunks"],
        }
        print(f"    [100k Marathon seed={sd} N=1,024] {mrep['bytes_per_sec']:.0f} B/s | "
              f"CurAcc: {c0['cur_acc']:.1%} -> {c_end['cur_acc']:.1%} | "
              f"actH: {c0['mean_active_hid']:.1f} -> {c_end['mean_active_hid']:.1f} | "
              f"w127={c_end['w127_frac']:.3%}, s2_127={c_end['s2_127_frac']:.3%} | repro={c_end['repro_cum']}", flush=True)

    # 6. Exam 6: Natural Zero-Shot Compositional Generalization Scaling (N = 128 -> 16,384)
    print("  [Exam 6] Running Natural Zero-Shot Compositional Scaling (N = 128 -> 16,384)...", flush=True)
    comp_points = [
        (128,   64,    16, args.threads),
        (256,   192,   16, args.threads),
        (512,   448,   16, args.threads),
        (1024,  960,   16, args.threads),
        (4096,  4032,  8,  min(args.threads, 8)),
        (16384, 16320, 4,  min(args.threads, 4)),
    ]
    for nm, nh, b_cnt, n_thr in comp_points:
        c_fits, c_at, c_cp = [], [], []
        for sd in seeds:
            lj = json.loads((res_dir / f"lineage_v30_dend_arm{scale_arm}_seed{sd}.json").read_text())
            meta2 = lj["champions"]["L2"]
            dna2 = np.frombuffer((res_dir / meta2["file"]).read_bytes(), dtype=np.float32).copy()
            hc2, hl2 = int(meta2["hc"]), int(meta2["hl"])
            lib_sc = lib64 if nm <= 1024 else lib32
            b_ex6 = gen.generate_compositional_batch("test", B=b_cnt, T=2200, seed=992500 + sd)
            r6 = eval_pop_on_batch_v30(lib_sc, dna2, hc2, hl2, nm, nh, 2, 892500 + sd, b_ex6,
                                       plasticity_on=True, mitosis_on=True, num_threads=n_thr)
            sr6 = summarize_res_v30(r6[0])
            c_fits.append(sr6["fitness_mean"])
            c_at.append(sr6["known_1hop_acc"])
            c_cp.append(sr6["comp_zeroshot_acc"])
        summary["compositional_zeroshot_scaling_armC"][f"N{nm}_H{nh}"] = {
            "n_max": nm,
            "n_hid": nh,
            "fitness": mean_sd(c_fits),
            "atomic_acc": mean_sd(c_at),
            "comp_zeroshot_acc": mean_sd(c_cp),
        }
        print(f"    [Exam 6 N={nm:5d}] Fit={np.mean(c_fits):+6.1f} | atomic={np.mean(c_at):.1%} | comp_zeroshot={np.mean(c_cp):.2%}", flush=True)

    # 7. Exam 7: Forked First-Shot Zero-Feedback Critical-Edge Swap under Continuous Chords
    print("  [Exam 7] Running Forked 1st-Shot Zero-Feedback Critical-Edge Swap (Continuous Chords, N=256,1024,4096)...", flush=True)
    e7_points = [
        (256,  192,  8),
        (1024, 960,  8),
        (4096, 4032, 4),
    ]
    for nm, nh, n_eps in e7_points:
        lib_e7 = lib64 if nm <= 1024 else lib32
        fs_list, wm_list, ds_list, dj_list = [], [], [], []
        rl1_list, rl4_list, rlgap_list = [], [], []
        dcur_list, snr_list = [], []
        mode_fs: Dict[str, List[float]] = {m: [] for m in ("2hF", "3hF", "2hL", "3hL")}
        mode_dj: Dict[str, List[float]] = {m: [] for m in ("2hF", "3hF", "2hL", "3hL")}
        mode_dcur: Dict[str, List[float]] = {m: [] for m in ("2hF", "3hF", "2hL", "3hL")}
        max_bde_rung = 0.0
        for sd in seeds:
            lj = json.loads((res_dir / f"lineage_v30_dend_arm{scale_arm}_seed{sd}.json").read_text())
            meta3 = lj["champions"]["L3"]
            dna3 = np.frombuffer((res_dir / meta3["file"]).read_bytes(), dtype=np.float32).copy()
            hc3, hl3 = int(meta3["hc"]), int(meta3["hl"])

            tot_pairs, ok_ab, ok_m, ok_joint = 0, 0, 0, 0
            ok_rl1, ok_rl4 = 0, 0
            dcur_vals: List[float] = []
            snr_vals: List[float] = []
            m_tot = {m: 0 for m in ("2hF", "3hF", "2hL", "3hL")}
            m_ok_ab = {m: 0 for m in ("2hF", "3hF", "2hL", "3hL")}
            m_ok_j = {m: 0 for m in ("2hF", "3hF", "2hL", "3hL")}
            m_dcur: Dict[str, List[float]] = {m: [] for m in ("2hF", "3hF", "2hL", "3hL")}

            for ep_i in range(n_eps):
                ep = gen.generate_exam7_swap_episode("test", seed=997500 + sd * 100 + ep_i)
                e7 = eval_exam7_fork_cpu_v30(lib_e7, dna3, hc3, hl3, nm, nh, 897500 + sd * 100 + ep_i, ep)
                max_bde_rung = max(max_bde_rung, float(e7["exam_max_abs_blood_dE"]))
                chA, chB, chM, chRL = e7["chord_A"], e7["chord_B"], e7["chord_M"], e7["chord_RL4"]
                cA, cB = e7["cur_peak_A"], e7["cur_peak_B"]
                for qi, qm in enumerate(ep["q_meta"]):
                    ms = str(qm["mode"])
                    yA, yB = int(qm["y_A"]), int(qm["y_B"])
                    hitA = _chord_window_hit(chA[qi], yA)
                    hitB = _chord_window_hit(chB[qi], yB)
                    hitM = _chord_window_hit(chM[qi], yA)
                    hitRL1 = _chord_window_hit(chRL[qi], yA)
                    hitRL4 = _chord_window_hit(chRL[3 * 16 + qi], yA)
                    tot_pairs += 1
                    ok_ab += int(hitA) + int(hitB)
                    ok_m += int(hitM)
                    ok_joint += int(hitA and hitB)
                    ok_rl1 += int(hitRL1)
                    ok_rl4 += int(hitRL4)
                    margin_a = float(cA[qi, yA] - cA[qi, yB])
                    margin_b = float(cB[qi, yB] - cB[qi, yA])
                    dcur = 0.5 * (margin_a + margin_b)
                    std_c = float(0.5 * (np.std(cA[qi]) + np.std(cB[qi])))
                    dcur_vals.append(dcur)
                    snr_vals.append(dcur / max(1e-6, std_c))
                    m_tot[ms] += 1
                    m_ok_ab[ms] += int(hitA) + int(hitB)
                    m_ok_j[ms] += int(hitA and hitB)
                    m_dcur[ms].append(dcur)

            fs_acc = float(ok_ab) / max(1, 2 * tot_pairs)
            wm_acc = float(ok_m) / max(1, tot_pairs)
            dj_acc = float(ok_joint) / max(1, tot_pairs)
            rl1_acc = float(ok_rl1) / max(1, tot_pairs)
            rl4_acc = float(ok_rl4) / max(1, tot_pairs)
            fs_list.append(fs_acc)
            wm_list.append(wm_acc)
            ds_list.append(fs_acc - wm_acc)
            dj_list.append(dj_acc)
            rl1_list.append(rl1_acc)
            rl4_list.append(rl4_acc)
            rlgap_list.append(rl4_acc - fs_acc)
            dcur_list.append(float(np.mean(dcur_vals)) if dcur_vals else 0.0)
            snr_list.append(float(np.mean(snr_vals)) if snr_vals else 0.0)
            for ms in ("2hF", "3hF", "2hL", "3hL"):
                mode_fs[ms].append(float(m_ok_ab[ms]) / max(1, 2 * m_tot[ms]))
                mode_dj[ms].append(float(m_ok_j[ms]) / max(1, m_tot[ms]))
                mode_dcur[ms].append(float(np.mean(m_dcur[ms])) if m_dcur[ms] else 0.0)

        summary["exam7_firstshot_swap_armC"][f"N{nm}_H{nh}"] = {
            "n_max": nm,
            "n_hid": nh,
            "n_episodes_per_seed": n_eps,
            "first_shot_acc": mean_sd(fs_list),
            "w_mask_acc": mean_sd(wm_list),
            "delta_swap": mean_sd(ds_list),
            "d_joint": mean_sd(dj_list),
            "w_rl4_shot1_acc": mean_sd(rl1_list),
            "w_rl4_shot4_acc": mean_sd(rl4_list),
            "rl4_vs_firstshot_gap": mean_sd(rlgap_list),
            "delta_cur_swap": mean_sd(dcur_list),
            "snr_swap": mean_sd(snr_list),
            "by_mode_first_shot": {ms: mean_sd(mode_fs[ms]) for ms in ("2hF", "3hF", "2hL", "3hL")},
            "by_mode_d_joint": {ms: mean_sd(mode_dj[ms]) for ms in ("2hF", "3hF", "2hL", "3hL")},
            "by_mode_delta_cur_swap": {ms: mean_sd(mode_dcur[ms]) for ms in ("2hF", "3hF", "2hL", "3hL")},
            "exam_max_abs_blood_dE": max_bde_rung,
        }
        print(f"    [Exam 7 N={nm:4d}] 1st_shot={np.mean(fs_list):.1%} | W_mask={np.mean(wm_list):.1%} | "
              f"d_swap={100.0*np.mean(ds_list):+.1f}pp | D_joint={np.mean(dj_list):.1%} | "
              f"W_RL4(s1->s4)={np.mean(rl1_list):.1%}->{np.mean(rl4_list):.1%} | "
              f"dCur={np.mean(dcur_list):+.4f} (SNR={np.mean(snr_list):+.3f}) | blood_dE={max_bde_rung:.1e}", flush=True)

    summary["max_abs_listen_motor_clamp"] = max_clamp_all
    summary["max_energy_balance_err"] = max_e_err
    summary["runtime_heap_allocs"] = int(lib64.slm30_get_alloc_counter())

    out_json = res_dir / "summary_streamlm_v30.json"
    out_json.write_text(json.dumps(summary, indent=2))
    bl_v = subprocess.run(
        [sys.executable, "-IB", str(ROOT.parent / "tools" / "bitter_lesson_gate.py"),
         "--mode", "audit-verdict", "--summary", str(out_json)],
        capture_output=True, text=True, check=False,
    )
    if bl_v.stdout.strip().startswith("{"):
        summary["bitter_lesson_verdict"] = json.loads(bl_v.stdout)
        out_json.write_text(json.dumps(summary, indent=2))
        print(f"[BL-Gate-3 Verdict] {bl_v.stdout.strip()}", flush=True)
    _plot_summary_figure_v30(summary, arms, res_dir / "fig_streamlm_v30_overview.png")
    print(f"[Audit v30 Complete] allocs={summary['runtime_heap_allocs']} | max|E_err|={max_e_err:.3e} | clamp={max_clamp_all:.1e} | saved {out_json.name}")


def _plot_summary_figure_v30(summary: Dict[str, Any], arms: List[str], fig_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8), dpi=160)
    ref_a = "C" if "C" in arms else arms[0]

    ax = axes[0, 0]
    xs = np.arange(1, 5)
    means = [summary["arms"][ref_a]["stages_agg"][f"L{s}"]["fitness"]["mean"] for s in range(1, 5)]
    sds = [summary["arms"][ref_a]["stages_agg"][f"L{s}"]["fitness"]["sd"] for s in range(1, 5)]
    np_m = [summary["arms"][ref_a]["stages_agg"][f"L{s}"]["no_plast"]["mean"] for s in range(1, 5)]
    ndoms = [100.0 * summary["arms"][ref_a]["stages_agg"][f"L{s}"]["nursery_chord_dom"]["mean"] for s in range(1, 5)]
    ax.errorbar(xs, means, yerr=sds, marker="o", lw=2.2, capsize=4, color="#10b981", label="v30 Zero-Speak-Th & Zero-Argmax (2,584 B)")
    ax.plot(xs, np_m, "--", color="#ef4444", marker="x", lw=1.8, label="[NO_PLAST] Frozen Control")
    ax_d = ax.twinx()
    k1doms = [100.0 * summary["arms"][ref_a]["stages_agg"][f"L{s}"]["known_1hop_chord_dom"]["mean"] for s in range(1, 5)]
    ax_d.plot(xs, k1doms, "s:", color="#6366f1", lw=2.0, label="1-Hop Chord Dominance (%)")
    ax_d.set_ylabel("1-Hop Chord Dominance (%)", color="#4338ca")
    ax_d.set_ylim(0, 100)
    ax.set_xticks(xs)
    ax.set_xticklabels(["L1\n1-Hop Chord", "L2\nVarKey Mut", "L3\nDeplet+2h/3h", "L4\nZero-Leak Trust"])
    ax.set_ylabel("Blind Unseen wiki_test Fitness (FP64)")
    ax.set_title("A. StreamLM v30 (Zero-Speak-Th, Zero-Argmax, Leak-Free Ecology): Phylogeny")
    ax.grid(alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_d.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper right", framealpha=0.9)

    ax = axes[0, 1]
    fl = summary["flow_ablation_L3_matched"]
    f_keys = ["silent_flow_10t", "rushed_1t", "rushed_2t", "chatter_flood_10t", "no_plast_10t"]
    f_names = ["10t Silent\nFlow", "Rushed\n1-Tick", "Rushed\n2-Tick", "Prose Flood\n10-Tick", "[NO_PLAST]\nFrozen"]
    x_f = np.arange(len(f_keys))
    v2f = [100.0 * fl[k]["flow_2hop_acc"]["mean"] for k in f_keys]
    v2l = [100.0 * fl[k]["flow_2hop_late_acc"]["mean"] for k in f_keys]
    v3l = [100.0 * fl[k]["flow_3hop_late_acc"]["mean"] for k in f_keys]
    w = 0.27
    ax.bar(x_f - w, v2f, width=w, color="#10b981", label="2-Hop Forward")
    ax.bar(x_f,     v2l, width=w, color="#3b82f6", label="2-Hop Late-Grounded")
    ax.bar(x_f + w, v3l, width=w, color="#8b5cf6", label="3-Hop Late-Grounded")
    ax.axhline(12.5, color="#94a3b8", ls="--", lw=1.2, label="Random Chance (12.5%)")
    ax.set_ylim(0, max(50.0, max(max(v2f), max(v2l), max(v3l)) + 18.0))
    ax.set_xticks(x_f)
    ax.set_xticklabels(f_names, fontsize=8)
    ax.set_ylabel("Multi-Hop Deduction Accuracy (%)")
    ax.set_title("B. StreamLM v30 (Zero-Speak-Th, Zero-Argmax, Un-Gagged Flow): L3 Flow")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right")

    ax = axes[1, 0]
    m_data = summary["marathon_100k_non_senescent"]
    seed_cols = ["#10b981", "#3b82f6", "#f59e0b"]
    ax_r = ax.twinx()
    for idx_s, (sk, mv) in enumerate(m_data.items()):
        chs = mv["chunks"]
        tx = [c["end_tick"] / 1000.0 for c in chs]
        acc_y = [100.0 * c["cur_acc"] for c in chs]
        w127_y = [100.0 * c["w127_frac"] for c in chs]
        ax.plot(tx, acc_y, "o-", lw=2.0, color=seed_cols[idx_s % len(seed_cols)], label=f"{sk} CurAcc (%)")
        ax_r.plot(tx, w127_y, ":", lw=1.6, color=seed_cols[idx_s % len(seed_cols)], alpha=0.75, label=f"{sk} w127 (%)")
    ax_r.axhline(2.0, color="#ef4444", ls="--", lw=1.1, label="2% Saturation Ceiling")
    ax.set_xlabel("Continuous Unseen Multi-Chapter Stream (kB)")
    ax.set_ylabel("Chapter CurAcc (%)", color="#065f46")
    ax_r.set_ylabel("int8 |W|=127 Saturation (%)", color="#b91c1c")
    ax.set_ylim(0, 105)
    ax_r.set_ylim(0, max(3.0, max(100.0 * mv["final_w127_frac"] for mv in m_data.values()) * 1.6))
    ax.set_title("C. StreamLM v30 (Zero-Speak-Th, Zero-Argmax): 100k Marathon")
    ax.grid(alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2[:1] + h2[-1:], l1 + l2[:1] + l2[-1:], fontsize=7.5, loc="upper right", framealpha=0.9)

    ax = axes[1, 1]
    sc = summary["zero_retrain_scaling_armC"]
    n_list = [v["n_max"] for v in sc.values()]
    f_list = [v["fitness"]["mean"] for v in sc.values()]
    f_sd = [v["fitness"]["sd"] for v in sc.values()]
    act_list = [v["mean_active_hid"]["mean"] for v in sc.values()]

    ax.errorbar(n_list, f_list, yerr=f_sd, marker="s", lw=2.2, capsize=4, color="#10b981", label="v30 Zero-Speak-Th K=48 Fit")
    ax.plot([80, 192, 512, 1024, 2048, 4096, 16384], [-63.1, 179.9, 634.7, 650.4, 540.3, 407.6, 134.4],
            "x--", color="#64748b", lw=1.6, label="v14 Flat-Cortex K=48 Fit")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Cortical Graph Size N_max (Log2 Scale, 80 -> 16,384)")
    ax.set_ylabel("Blind Unseen Fitness (K=48)", color="#065f46")

    ax2 = ax.twinx()
    ax2.plot(n_list, act_list, "o-", color="#7c3aed", lw=2.2, label="v30 PV+ actH (O(1) bounded)")
    ax2.set_ylabel("Mean Active Hidden Winners (actH)", color="#5b21b6")
    ax2.set_ylim(0, max(50.0, max(act_list) * 1.4))

    ax.set_title("D. StreamLM v30 (Zero-Speak-Th, Zero-Argmax): Scaling")
    ax.grid(alpha=0.25)
    h_a, l_a = ax.get_legend_handles_labels()
    h_b, l_b = ax2.get_legend_handles_labels()
    ax.legend(h_a + h_b, l_a + l_b, fontsize=7.5, loc="upper left", framealpha=0.92)

    fig.tight_layout(pad=1.6)
    fig.savefig(fig_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
