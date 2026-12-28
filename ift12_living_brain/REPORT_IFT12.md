# Starship IFT-12 Flight Report: Pure `256×` OOD Scaling-Law Extrapolation Audit of Multiscale-Evolved `StreamLM v23` vs. `v22` & `v16` Anchor on `M = 96` Printable ASCII & `1.00 GiB` NVMe

- **Branch**: `research/ift12-v23-multiscale-262k-nvme-scaling`
- **Mission Scope**: Zero-DNA-edit, zero-evolution, zero-C++-physics-change **`256×` OOD scaling audit** comparing unfiltered **3-seed (`101, 202, 303`, `ddof = 1` mean $\pm$ SE)** frozen **`StreamLM v23` (`2,584 B`, $K = 4$, dual-scale $N_{\text{evol}} = \{256, 1024\}$ + `20%` `S2` comp)** head-to-head against **`StreamLM v22` (`2,584 B`, $K = 4$, $N_{\text{evol}} = \{256\}$)** and locked **`StreamLM v16` (`2,008 B`, $K = 1$)** across `N = 4,096 -> 16,384 -> 65,536 -> 262,144` (`1.00 GiB` NVMe) on `M = 96` printable ASCII (`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 nice -n 10`).
- **Bitter-Lesson Compliance**: `[BL-Gate-1/2/3]` `PROPOSAL.json` (`change_category: "scale_search_or_state"`, `anchor_baseline: "v16"`, `core_branch_delta: 0`, `core_float_delta: 0`) verified `ok: true` by `tools/bitter_lesson_gate.py --mode pre-launch`.
- **Canonical Artifacts**: `ift12_living_brain/results/summary_ift12_flight_test.json`, `ift12_living_brain/results/fig_ift12_v23_nvme_scaling.png`, `ift12_living_brain/results/ift12_demo_transcript.json` (all numbers below match `summary_ift12_flight_test.json` 100%).

---

## 0. Executive Summary & Strong-Inference Verdict (3-Way Unfiltered `n = 3` Seeds)

| Flight Benchmark (`M = 96` Printable ASCII, `g_inh >= 0`) | `v16` (`K=1`, `2,008 B`) | `v22` (`K=4`, `N={256}`) | `v23` (`K=4`, `N={256,1024}`) | Verdict (`v23` vs. `v22` / `v16`) |
|---|---:|---:|---:|---|
| **Gate-0 Exact Bit-Parity (`T=500`, `N=256, 512`)** | `4/4` (`0.000e+00`) | — | `4/4` (`0.000e+00`) | **PASS (`8/8` exact)** |
| **Gate-0 `262k` (`1.00 GiB` NVMe, 8 th) Fork / Speed** | `292.5 ms` / `1,061 B/s` | `196.0 ms` / `1,455 B/s` | **`186–210 ms`** / `1,367–1,387 B/s` | **PASS (`< 500 ms` fork)** |
| **`12A` `262k` NVMe `125kB` (`s3`): `Mean 1H` / `Ch5 1H`** | `21.25%` / `22.94%` | **`35.43 ± 5.09%`** / **`37.65%`** | `26.49 ± 7.32%` / `21.37%` | **MIXED (`v23 > v16` `+5.2 pp`, `v23 < v22` `-8.9 pp`)** |
| **`12A` `262k` NVMe (`s3`): `actH` Ratio / `Ch5 g_inh`** | `0.44 ± 0.25×` / `0.214` | `1.05 ± 0.24×` / **`0.137`** | **`1.16 ± 0.34×`** / `0.624` | **`actH` non-senescent (`3/3`), `g_inh` `4.5×` higher!** |
| **`12A` `262k` NVMe (`s1`): `Mean 1H` / `Ch5 g_inh`** | `24.53%` (`s101` only) / `0.574` | `19.28%` / `1.252` | `17.18%` / **`0.632`** | **`s1` halves `g_inh` (`1.25 -> 0.63`), `-2.1 pp` vs `v22`** |
| **`12B-1a` Late Multi-Hop (`s3 @ 16k`): `1H` / `pm-2hL`** | `23.21%` / `1.09%` | **`52.70%`** / **`11.06%`** | `46.25%` / `7.01%` | **`v23 > v16` (`6.4×` `pm-2hL`), trails `v22`** |
| **`12B-1b` Strict `1st-Shot` Edge Swap (`M=96`, `65k`)** | `Δswap = -5.2..0.0 pp` | `Δswap = -1.0..+4.2 pp` | `Δswap = 0.0..+3.1 pp`, `D_jnt <= 2.1%` | **`NOT_PROVEN` (confirms `v24` ecology needed)** |
| **`12B-2a` Unseen `L = 4` Words (`s1 @ 16k`, `1/84.9M`)** | `0.48 ± 0.41%` (`409kx`) | `0.77 ± 0.13%` (`655kx`) | **`1.06 ± 0.38%` (`900kx`, `3/3 > 0`)** | **`v23` #1 (`2.2×` `v16`, `1.4×` `v22`, peak `1.47Mx`)!** |
| **`12B-2b` `6`-Tick Comp `held_exact` (`s3 @ 16k` / `65k`)** | `0.45%` / `0.15%` | `0.45%` / `0.15%` | **`1.34%` (`123.7×`) / `0.52%` (`48.1×`)** | **`v23` #1 (`3.0–3.5×` both `v22` & `v16`)!** |
| **`12B-2b` `6`-Tick Comp `s1 @ 16k`: `hc1` / `held_exact`** | `6.04%` / `0.22%` | `22.22%` / `1.34%` | **`28.34%`** / **`1.42%` (`130.6×`, `3/3 > 0`)** | **`v23` #1 (`6.4×` `v16`)!** |
| **`12B-3` Closed-Loop `grounded_tool` (`M=96`, `65k`)** | `29.38%` (`+27.71 pp`) | **`48.96%` (`+36.04 pp`)** | `36.67 ± 17.68%` (`+30.42 ± 16.51 pp`) | **`v23 > v16`, scales `4k->65k`, trails `v22`** |

**Headline Scientific Verdict**: Dual-scale `N_evol = {256, 1,024}` + `20%` `S2` compositional selection in **`StreamLM v23`** does **NOT** uniformly dominate single-scale `v22` when extrapolated `256×` out-of-distribution onto `M = 96` printable ASCII `1.00 GiB` NVMe (`N = 262,144`):
- **Where `v23` clearly wins (#1 across all 3 families)**: `v23`'s `S2` compositional exposure transfers directly zero-retrain to `M = 96`, lifting **`6`-tick `? Noun Verb` `held_exact` by `3.0–3.5×`** on `s3` (`1.34% = 123.7×` chance @ `16k`; `0.52% = 48.1×` @ `65k`) and reaching **`1.42%` (`130.6×`, `3/3 > 0`)** on `s1 @ 16k`, while also taking **#1 on `s1` unseen `L = 4` (`1/84.9M` chance) ASCII words** (`0.96%` @ `4k`, `1.06%` = `900,078×` @ `16k`, `3/3 > 0`) and maintaining **`1.16 ± 0.34×` non-senescent `actH`** at `N = 262,144`.
- **Honest Falsification (Where `v23` loses to `v22`)**: On `125,000`-byte `M = 96` continual learning (`K: 12 -> 60`), **`v23 (s3)` trails `v22 (s3)` at every rung (`-5.4` to `-8.9 pp`; `26.49%` vs. `35.43%` at `262k`)** and actually drives **higher steady-state `g_inh` (`0.624` vs. `v22` `0.137`)** at `262k` (falsifying the prediction that `M = 8` upward `pv_k*` lowers `M = 96` `262k` `g_inh`!). Mechanistically, higher `pv_k*` evolved on `M = 8` (`12` facts) caused `v23 s3 seed 202` to over-recruit (`actH = 73–120` at `65k–262k`) and `seed 101` to climb to `g_inh = 1.24`, increasing cross-chapter interference (`Ch1 -> Ch5`: `35% -> 10%` and `28% -> 6%`, whereas `v23 s3 seed 303` thrived at `41.0%` / `Ch5 = 48.0%`).

---

## 1. Gate-0 Verification (`3/3` PASS)

- **Check 0 (`BL-Gate + 18-DNA Manifest + Privacy`)**: `tools/bitter_lesson_gate.py --mode pre-launch` returned `ok: true` (`core_branch_delta: 0`, `core_float_delta: 0`), `18/18` frozen DNA binaries (`6` `v16` + `6` `v22` + `6` `v23`) verified against `frozen_dna/SHA256SUMS.txt`, `0` crutches, `0` personal path leaks.
- **Check 1 (`Exact Bit-Parity at T = 500`)**: `8/8` checks (`4` `v16` `U_DIM = 1` + `4` `v23` `U_DIM = 4` at `N = 256, 512`) achieved **`max|dfit| = 0.000e+00`, `max|dg_inh| = 0.000e+00`, `max|ddeep| = 0.000e+00`** against official `streamlm_v16` and `streamlm_v23` C++ reference libraries.
- **Check 2 (`N = 262,144` `1.00 GiB` NVMe, `8` Threads)**:
  - `v23_s3_s101`: `1,386.5 B/s`, fork **`209.6 ms`** (`< 500 ms`), `g_inh = 1.078`, `actH = 15.8`, `deep = 37.1%`.
  - `v23_s1_s101`: `1,366.9 B/s`, fork **`186.2 ms`** (`< 500 ms`), `g_inh = 1.062`, `actH = 16.0`, `deep = 41.7%`.
  - `v22_s3_s101`: `1,454.5 B/s`, fork **`196.0 ms`** (`< 500 ms`), `g_inh = 0.751`, `actH = 16.3`, `deep = 41.9%`.
  - `v16_s3_s101`: `1,060.7 B/s`, fork **`292.5 ms`** (`< 500 ms`), `g_inh = 1.067`, `actH = 20.4`, `deep = 35.6%`.

---

## 2. Stage `IFT-12A`: `4k -> 16k -> 65k -> 262k` (`1.00 GiB` NVMe) `125k` B `M = 96` Continual Scaling

| Size (`s3`, `125k` B) | Family | `Mean 1H (%)` | `Ch5 1H (%)` | `actH` (`Ch5/Ch1`) | `Ch5 g_inh` | `Repro` | `B/s` |
|---|---|---:|---:|---:|---:|---:|---:|
| `4,096` | `v16` / `v22` / `v23` | `17.49` / **`35.23`** / `29.81` | `20.47` / **`38.24`** / `24.34` | `0.53×` / `0.51×` / `0.60×` | `0.000` / `0.077` / `0.373` | `70.0` / `60.7` / `24.0` | `15,859` / `8,765` / `6,018` |
| `16,384` | `v16` / `v22` / `v23` | `20.27` / **`32.10`** / `26.75` | `20.92` / **`34.91`** / `25.69` | `0.41×` / `0.67×` / `0.69×` | `0.008` / `0.097` / `0.388` | `87.7` / `53.3` / `6.0` | `10,187` / `6,243` / `3,142` |
| `65,536` | `v16` / `v22` / `v23` | `19.95` / **`32.40`** / `28.11` | `22.72` / **`30.54`** / `25.69` | `0.43×` / `1.04×` / **`1.17×`** | `0.160` / `0.143` / `0.371` | `70.7` / `49.7` / `12.7` | `4,140` / `2,690` / `2,071` |
| **`262,144` (NVMe)** | **`v16`** | `21.25 ± 15.67` | `22.94 ± 18.18` | `0.44 ± 0.25×` | `0.214` | `79.3` | `1,859` |
| **`262,144` (NVMe)** | **`v22`** | **`35.43 ± 5.09`** | **`37.65 ± 6.51`** | `1.05 ± 0.24×` | **`0.137`** | `73.7` | `1,185` |
| **`262,144` (NVMe)** | **`v23`** | `26.49 ± 7.32` | `21.37 ± 13.39` | **`1.16 ± 0.34×`** | `0.624` | `10.0` | `994` |

- **Bonus `s1 @ N = 262,144` (`1.00 GiB` NVMe, `125k` B)**: `v16 = 24.53 ± 16.57%` (`g = 0.574`, seed 303 dead `0.0%`), `v22 = 19.28 ± 7.02%` (`g = 1.252`), `v23 = 17.18 ± 5.30%` (`g = 0.632` — `v23 s1` cut steady `g_inh` in half relative to `v22 s1`, especially seed 303 `2.74 -> 0.71`, while `mean 1H` stayed `-2.1 pp` below `v22`).

---

## 3. Stage `IFT-12B`: `M = 96` Cognitive Suite (`4k -> 16k -> 65k`) & Cold Disk Reload

- **CRN Exact Reproduction Verified**: Live check of `v22 s3 seed 101 @ 4k` against `IFT-10A` differed by `4.54e-07` (`100%` exact FP32 reproducibility).
- **`12B-1a` (`pm-2hL`) & `12B-1b` (`Strict 1st-Shot blood_dE=0 Edge Swap`)**:
  - `v23` hits `pm-2hL = 6.39% (4k), 7.01% (16k), 5.61% (65k)` (`6.4×` `v16`'s `1.09%` @ `16k`, below `v22`'s `11.06%`).
  - On strict `1st-shot` zero-feedback critical-edge swap (`2hF/2hL/3hF/3hL`), `v23` sits squarely on `W_mask` (`4.2–9.4%` vs `2.1–9.4%`, $\Delta_{\text{swap}} \in [-3.1, +5.2]\text{ pp}$, $D_{\text{joint}} \le 2.1\%$ — **`NOT_PROVEN`**, confirming `v24` 1st-shot ecology is required).
- **`12B-2a` (`L = 1..4` ASCII Words) & `12B-2b` (`6`-Tick Compositional `2`-Factor)**:
  - **`v23 (s1)` takes #1 on unseen `L = 4` (`1/84.9M` chance)** at `4k` (`0.96 ± 0.43%` = `818kx`) and `16k` (`1.06 ± 0.38%` = `900,078×`, `3/3 > 0`, seed 303 peak **`1.73%` = `1,472,855×`**), and #1 on `L = 3` (`s1` `4k–65k`: `2.99%, 1.90%, 1.50%`).
  - **`v23` takes #1 on `6`-tick `? Noun Verb -> c(Noun) c(Verb)` (`1/9,216` chance)**: `s3 @ 16k` reaches **`held_exact = 1.34 ± 0.67%` (`123.7×` chance, `3.0×` `v22`/`v16`, `s101 = 2.68%` = `247.4×`)**, `s3 @ 65k` reaches **`0.52%` (`48.1×`, `3.5×` `v22`/`v16`)**, and `s1 @ 16k` reaches **`held_c1 = 28.34%`, `held_exact = 1.42 ± 0.52%` (`130.6×`, `3/3 > 0`)**.
- **`12B-3` (Closed-Loop `grounded_tool` `R_step1 = 0`, `M = 96`)**: `v23` scales cleanly `16.67% (4k, +6.04 pp) -> 22.71% (16k, +15.62 pp) -> 36.67 ± 17.68% (65k, +30.42 ± 16.51 pp, h|i = 71.6%)`, beating `v16` (`29.38%`) while trailing `v22` (`48.96%`).
- **Cold Disk Reload (`talk_to_brain_v12.py --demo`)**: Reloaded `adult_ift12_v23_ascii96_N16384.brain` (`71.67 MiB`, `v23_s3_seed101`, `g_inh = 0.858`, `w127 = 0.003%`) honestly scored `0/20` exact cold-reload matches (`?Ag -> 'oSli'`, `?Au -> 'vlol'`, `?6+7 -> 'v3'`) with immediate `lat = 0` over-vocalization (`pv = 1.9–4.1`), directly reflecting `v23_s3_seed101`'s high `g_inh` / over-active readout on `M = 96`.
