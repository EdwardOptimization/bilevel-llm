#!/usr/bin/env python3
"""
Starship IFT-15 Pit-Stop Audit Addendum (`run_ift15_audit_addendum.py`):
  * Action B: Run missing `v53_s1_303 @ N = 8,388,608` (`15A-25k`, matched `seed=20261402`)
              and update unfiltered 3-founder `v53_s1_3seed_mean_sd` through `8,388,608`!
  * Action C: Run frozen non-plastic forked Ebbinghaus retention control (`15A-Ebbinghaus-Frozen`,
              `plasticity_on=False`, zero reward feedback during evaluation, fast-state restored
              between 0-shot / 1-shot / 3-shot branches, mechanically verifying `frozen_weight_edits == 0`)
              on `v53_s1_{101,202,303}` and `v61_s1_202` across `N = 65,536` and `N = 1,048,576`.
  * Merges all results + fresh `gate0_ift15.json` cleanly into `results/summary_ift15_flight_test.json`.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = os.environ.get("IFT15_THREADS", "16")

import ctypes
import json
import sys
import time
from pathlib import Path
import numpy as np

IFT15_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = IFT15_DIR.parent
RES_DIR   = IFT15_DIR / "results"
DNA_DIR   = IFT15_DIR / "frozen_dna"

for p in (str(REPO_ROOT), str(IFT15_DIR / "tests"), str(IFT15_DIR / "experiments")):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_gate0_ift15 import (
    FrozenEbbinghausResult15,
    compile_ift15_lib,
    load_dna_spec,
)
from run_ift15_flight_test import (
    DNA_MAP,
    V53_S1_SEEDS,
    aggregate_v53_s1_dict,
    build_continual_k16_to_80_chapters,
    load_clean_prose,
    run_one_continual,
)

os.environ["OMP_NUM_THREADS"] = os.environ.get("IFT15_THREADS", "16")
NUM_THREADS = int(os.environ["OMP_NUM_THREADS"])
assert NUM_THREADS == 16, f"Expected 16 threads, got {NUM_THREADS}"


def run_one_frozen_ebbinghaus(lib, dna_tag: str, N: int, bundle: dict, prose: np.ndarray, seed: int = 140201) -> dict:
    arr, h, km, ud = load_dna_spec(DNA_DIR / DNA_MAP[dna_tag])
    u8_all, demo_all = bundle["u8_all"], bundle["demo_all"]
    wid_all, wtgt_all = bundle["wid_all"], bundle["wtgt_all"]
    num_ch, ch_len = u8_all.shape
    out = FrozenEbbinghausResult15()
    rc = lib.ift15_run_ebbinghaus_frozen_m96(
        km, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), h, h, N,
        ctypes.c_uint64(seed), NUM_THREADS, 0,
        num_ch, ch_len,
        u8_all.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        demo_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        wid_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        wtgt_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        bundle["max_wins_ch"], bundle["nw_ch"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        bundle["eb_n"], bundle["eb_keys"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        bundle["eb_klens"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        bundle["eb_kstride"], bundle["eb_tgts"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        prose.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(prose),
        ctypes.byref(out),
    )
    assert rc == 0, f"frozen ebbinghaus failed rc={rc} for {dna_tag} N={N}"
    assert out.frozen_weight_edits == 0, f"Nonzero weight edits during frozen eval: {out.frozen_weight_edits}"
    return {
        "dna": DNA_MAP[dna_tag], "kernel_mode": km, "N_total": N,
        "init_sec": round(float(out.init_sec), 3),
        "wall_sec": round(float(out.wall_sec), 2),
        "rss_gib": round(float(out.rss_gib), 3),
        "swap_gib": round(float(out.swap_gib), 4),
        "ch_mean_dom_acc": round(float(out.ch_mean_dom_acc), 6),
        "ch_mean_winok": round(float(out.ch_mean_winok), 6),
        "ch_mean_chord_dom": round(float(out.ch_mean_chord_dom), 6),
        "n_facts": int(out.eb_n_facts),
        "frozen_weight_edits": int(out.frozen_weight_edits),
        "shot0_dom": round(float(out.f0_dom), 6),
        "shot0_acc": round(float(out.f0_acc), 6),
        "shot0_winok": round(float(out.f0_winok), 6),
        "shot1_dom": round(float(out.f1_dom), 6),
        "shot1_acc": round(float(out.f1_acc), 6),
        "shot1_winok": round(float(out.f1_winok), 6),
        "shot3_dom": round(float(out.f3_dom), 6),
        "shot3_acc": round(float(out.f3_acc), 6),
        "shot3_winok": round(float(out.f3_winok), 6),
        "sav_1vs0_acc_pp": round(100.0 * float(out.f1_acc - out.f0_acc), 2),
        "sav_3vs0_acc_pp": round(100.0 * float(out.f3_acc - out.f0_acc), 2),
        "sav_1vs0_winok_pp": round(100.0 * float(out.f1_winok - out.f0_winok), 2),
        "sav_3vs0_winok_pp": round(100.0 * float(out.f3_winok - out.f0_winok), 2),
    }


def main():
    t0 = time.time()
    sum_path = RES_DIR / "summary_ift15_flight_test.json"
    summary = json.loads(sum_path.read_text())
    gate0_path = RES_DIR / "gate0_ift15.json"
    if gate0_path.exists():
        summary["gate0"] = json.loads(gate0_path.read_text())

    lib = compile_ift15_lib()
    prose = load_clean_prose()
    b_ultra = build_continual_k16_to_80_chapters(prose, num_ch=5, ch_len=5000, seed=20261402)

    # Action B: Missing v53_s1_303 @ N = 8,388,608 (15A-25k)
    print("\n=== [Action B] Missing Unfiltered 3-Founder Run: v53_s1_303 @ N=8,388,608 (15A-25k) ===", flush=True)
    rec303 = run_one_continual(lib, "v53_s1_303", 8388608, b_ultra, prose, seed=140201, lazy_soma=False)
    summary["stage_15a_ultrascale_25kB"]["v53_s1_303"]["N8388608"] = rec303
    eb = rec303["ebbinghaus"]
    print(
        f"  [15A-25k v53_s1_303      N= 8388608] chDom={100*rec303['mean_chord_dom']:5.1f}% "
        f"domAcc={100*rec303['mean_acc_1hop_dom']:5.1f}% winOk={100*rec303['mean_acc_1hop_winok']:5.1f}% "
        f"(Ch5={100*rec303['ch_last_acc_1hop_dom']:5.1f}%) prSil={100*rec303['mean_prose_silence']:5.1f}% "
        f"| Eb(0->1->3)={100*eb['shot0_acc']:4.1f}->{100*eb['shot1_acc']:4.1f}->{100*eb['shot3_acc']:4.1f}% "
        f"| actH={rec303['actH_ch1']:4.1f}->{rec303['actH_ch_last']:4.1f} ({rec303['actH_ratio']:.2f}x) "
        f"| n_ep={rec303['mean_n_elig_post']:5.1f} | RSS={rec303['rss_gib']:5.2f}G (swp={rec303['swap_gib']:.2f}) "
        f"{rec303['mean_bytes_per_sec']:6.1f} B/s ({rec303['wall_sec']:.1f}s)",
        flush=True,
    )
    summary["stage_15a_ultrascale_25kB"]["v53_s1_3seed_mean_sd"] = aggregate_v53_s1_dict(
        summary["stage_15a_ultrascale_25kB"],
        [65536, 262144, 1048576, 4194304, 8388608],
        ["mean_chord_dom", "mean_acc_1hop_dom", "mean_acc_1hop_winok", "ch_last_acc_1hop_dom",
         "mean_prose_silence", "mean_n_elig_post", "g_inh_end"],
    )
    sum_path.write_text(json.dumps(summary, indent=2) + "\n")

    # Action C: Frozen Non-Plastic Forked Ebbinghaus Retention Control (15A-Ebbinghaus-Frozen)
    print("\n=== [Action C] Frozen Non-Plastic Forked Ebbinghaus Control (15A-Ebbinghaus-Frozen, 25kB stream) ===", flush=True)
    frozen_section = {
        "protocol": (
            "Matched 5x5,000 B (K:16->80, seed=20261402) study stream followed by isolated non-plastic "
            "(plasticity_on=False, blood_dE=0, zero reward/toxin) forked branches: "
            "Branch 0 (0-shot pure retention), Branch 1 (restore post-Ch5 fast state -> 1 study-only teach pass -> frozen test), "
            "Branch 3 (restore post-1shot fast state -> 2 more study-only teach passes -> frozen test)."
        ),
        "rungs": [65536, 1048576],
    }
    for tag in ("v53_s1_101", "v53_s1_202", "v53_s1_303", "v61_s1_202"):
        frozen_section[tag] = {}
        for N in (65536, 1048576):
            rec = run_one_frozen_ebbinghaus(lib, tag, N, b_ultra, prose, seed=140201)
            # Attach direct interactive comparison from 15A-25k for apples-to-apples inspection
            inter_eb = summary["stage_15a_ultrascale_25kB"][tag][f"N{N}"]["ebbinghaus"]
            rec["interactive_ebbinghaus_ref"] = {
                "shot0_acc": inter_eb["shot0_acc"], "shot1_acc": inter_eb["shot1_acc"], "shot3_acc": inter_eb["shot3_acc"],
                "shot0_winok": inter_eb["shot0_winok"], "shot1_winok": inter_eb["shot1_winok"], "shot3_winok": inter_eb["shot3_winok"],
            }
            frozen_section[tag][f"N{N}"] = rec
            print(
                f"  [15A-EbFrozen {tag:10s} N={N:7d}] "
                f"FROZEN domAcc(0->1->3)={100*rec['shot0_acc']:5.1f}->{100*rec['shot1_acc']:5.1f}->{100*rec['shot3_acc']:5.1f}% "
                f"| FROZEN winOk(0->1->3)={100*rec['shot0_winok']:5.1f}->{100*rec['shot1_winok']:5.1f}->{100*rec['shot3_winok']:5.1f}% "
                f"| INTERACTIVE domAcc={100*inter_eb['shot0_acc']:5.1f}->{100*inter_eb['shot1_acc']:5.1f}->{100*inter_eb['shot3_acc']:5.1f}% "
                f"| edits={rec['frozen_weight_edits']} ({rec['wall_sec']:.1f}s)",
                flush=True,
            )
            summary["stage_15a_ebbinghaus_frozen"] = frozen_section
            sum_path.write_text(json.dumps(summary, indent=2) + "\n")

    frozen_section["v53_s1_3seed_mean_sd"] = aggregate_v53_s1_dict(
        frozen_section, [65536, 1048576],
        ["shot0_acc", "shot1_acc", "shot3_acc", "shot0_winok", "shot1_winok", "shot3_winok", "shot0_dom", "shot1_dom", "shot3_dom"],
    )
    summary["stage_15a_ebbinghaus_frozen"] = frozen_section
    summary["meta"]["audit_addendum_wall_sec"] = round(time.time() - t0, 2)
    sum_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== [IFT-15 AUDIT ADDENDUM COMPLETE] Merged into {sum_path} in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
