# Starship IFT-11 Flight Report: Single-Individual Cognitive Baseline Audit — First-Shot Edge Swap (`D`), Pure-Cochlea Echo Schooling & Closed-Loop Active Inquiry

- **Branch**: `research/ift11-firstshot-edgeswap-echo-schooling`
- **Mission Scope**: Zero-DNA-edit, zero-evolution, zero-weight-copy, zero-C++-physics-change **3-Pillar Single-Individual Cognitive Baseline Audit** across all **3 unfiltered seeds (`101, 202, 303`, `ddof = 1` mean $\pm$ SE)** of frozen **`StreamLM v16` ($K = 1$, `2,008 B`)** vs. **`StreamLM v22` ($K = 4$, `2,584 B`)** across `N = 4,096 -> 16,384 -> 65,536` on both `M = 8` and `M = 96` printable ASCII (`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 nice -n 10`).
- **Bitter-Lesson Compliance**: `[BL-Gate-1/2/3]` `PROPOSAL.json` (`change_category: "natural_ecology_pressure"`, `anchor_baseline: "v16"`, `core_branch_delta: 0`, `core_float_delta: 0`) verified `ok: true` by `tools/bitter_lesson_gate.py --mode pre-launch`.
- **Canonical Artifacts**: `ift11_living_brain/results/summary_ift11_flight_test.json`, `ift11_living_brain/results/fig_ift11_firstshot_echo.png`, `ift11_living_brain/results/ift11_demo_transcript.json` (all numbers below match `summary_ift11_flight_test.json` 100%).

---

## 0. Executive Summary & Strong-Inference Verdicts (Un-Gamed Baselines for `StreamLM v24`)

| Single-Individual Cognitive Pillar (Unfiltered `n = 3` Seeds `101, 202, 303`) | `StreamLM v16` ($K = 1$, `2,008 B`) | `StreamLM v22` ($K = 4$, `2,584 B`) | Verdict |
|---|---:|---:|---|
| **Gate-0 Exact Bit-Parity (`T = 500`, `N = 256, 512`) & Invariants** | `4/4` (`0.000e+00`) | `4/4` (`0.000e+00`) | **PASS (`8/8`, `blood_dE=0`, `clamp=0`)** |
| **`IFT-11A` First-Shot Zero-FB Multi-Hop `2hF/2hL/3hF/3hL` (`M = 8`, `65k`)** | `1st = 4.2–8.3%`, `Δswap = -2.1..+2.1 pp` | `1st = 4.2–13.5%` (`W_mask = 7.3–12.5%`), `Δswap = -6.2..+6.2 pp` | **`NOT_PROVEN`** (`W_RL4` lifts `v22` to `18.8–22.9%`!) |
| **`IFT-11A` First-Shot Zero-FB Multi-Hop (`M = 96` disjoint keys, `65k`)** | `1st = 0.0–1.0%`, `Δswap = -5.2..0.0 pp` | `1st = 6.2–8.3%` (`W_mask = 4.2–7.3%`), `Δswap = -1.0..+4.2 pp` | **`NOT_PROVEN`** (`D_joint = 0.0–4.2%`) |
| **`IFT-11B` Arm 0 Mirror-Clamp Conflict (`M = 96`, `16k`: `coch` vs `clamp`)** | `s1`: `0.0%` vs `66.7%` · `s4`: `0.0%` vs `50.0%` | `s1`: `0.0%` vs **`100.0%`** · `s3`: `4.2%` vs **`87.5%`** | **CONFIRMED CRUTCH (`42–100%` clamp reliance)** |
| **`IFT-11B` Arm 1 Pure-Cochlea Passive (`allow_clamp = 0`, all 24 cells)** | **`0.0%`** | **`0.0%`** | **`NOT_PROVEN` (`0.0%` everywhere)** |
| **`IFT-11B` Arm 2 Pure-Cochlea Babbling Nursery ($\pi \in S_M$) + `1:1` Echo** | `s1/s4`: **`0.0%` mute** (`0.0%` babble) | `s1`: `0.0%` mute · `s3`: **`11–29%` babble**, `M=8 65k` `del=12.5%` (chance) | **`NOT_PROVEN` on frozen DNA (`v22_s3` babbles only)** |
| **`IFT-11C` Closed-Loop `grounded_tool` (`R_step1 = 0`, `65k`, `M=8` / `M=96`)** | `24.4%` (`+20.6 pp`) / `29.4%` (`+27.7 pp`) | **`47.1 ± 4.8%` (`+36.5 ± 2.7 pp`)** / **`49.0 ± 15.9%` (`+36.0 ± 13.7 pp`)** | **CONFIRMED & SCALING WITH $N$ (`3/3` seeds!)** |
| **`IFT-11C` Closed-Loop `uncued_discovery` (`0` tool demos, `R_step1 = 0`)** | `0.0%` (`-4.2..-8.3 pp` vs Yoked) | `0.0%` (`4k/16k`), `2.3%` (`M=8 65k`), `0.4%` (`M=96 65k`) | **`NOT_PROVEN` (zero exploratory babbling)** |

**Headline Scientific Takeaway**: `Starship IFT-11` cleanly un-games three core cognitive capabilities for GPU `StreamLM v24`:
1. Prior `Stage 3` `20–26%` multi-hop numbers came overwhelmingly from **repeated-query RL trial-and-error** (`W_RL4: 6–12% -> 19–23%`), NOT strict 1st-shot zero-feedback relational propagation (`1st-shot ≈ W_mask`, $\Delta_{\text{swap}} \approx 0$ across all 48 `M=8`/`M=96` cells).
2. Prior `1-hop` learning relied **`41.7%–100.0%`** on the external listening motor-clamp scaffold `x_ext[OFF_PHON + act_demo] = 1.0` (`Arm 0` conflict), dropping to **`0.0%`** passive under `allow_listening_motor_clamp = 0` (`Arm 1`), while `v16_s1/s4` and `v22_s1` stay `0.0%` mute in Arm 2 and only `v22_s3` spontaneously babbles (`11–29%`).
3. Closed-loop active inquiry ($a_t \to o_{t+1}$) splits cleanly: **grounded two-step instrumental tool execution (`R_step1 = 0`) ALREADY WORKS AND SCALES WITH $N$** (`v22`: `47.1%` / `+36.5 pp` over Yoked on `M = 8` and `49.0%` / `+36.0 pp` on `M = 96` at `65k`), whereas **uncued exploratory discovery (`0` tool demos)** fails (`0.0–2.3%`) from the exact same lack of intrinsic exploratory vocal babbling.

---

## 1. Gate-0 Verification (`3/3` PASS)

- **Check 0 (`BL-Gate + 15-DNA Manifest + Privacy`)**: `tools/bitter_lesson_gate.py --mode pre-launch` returned `ok: true` (`core_branch_delta: 0`, `core_float_delta: 0`), `15/15` frozen DNA files (`v16 s1/s3/s4` + `v22 s1/s3`, seeds `101, 202, 303`) verified against `frozen_dna/SHA256SUMS.txt`, `0` banned crutches, `0` personal path leaks.
- **Check 1 (`Exact Bit-Parity at T = 500`)**: `8/8` checks across `streamlm_v16` (`U_DIM = 1`) and `streamlm_v22` (`U_DIM = 4`) at `N = 256, 512` achieved **`max|dfit| = 0.000e+00`, `max|dg_inh| = 0.000e+00`, `max|ddeep| = 0.000e+00`**.
- **Check 2 (`Programmatic Zero-Feedback & Zero-Motor-Clamp Invariants`)**: Verified `exam_max|blood_dE| == 0.0e+00`, `exam_max_queries_per_entity == 1`, and `max_abs_listen_motor_clamp == 0.0e+00` across both `M = 8` and `M = 96` (and continuously re-asserted across every single `IFT-11A` and `IFT-11B` run!).

---

## 2. Stage `IFT-11A`: Strict First-Shot Zero-Feedback Multi-Hop & Critical-Edge Swap (`D`)

Across `16` base facts with uniform action diversity, `W_A`, `W_B` (critical edge swapped so $a(m_2) \neq a(m_1)$), and `W_mask` (pointer statements replaced by equal-length neutral prose) are forked from an identical pre-pointer individual via `fork_from()`, then examined with **strictly `1` query per entity and `blood_dE == 0.0`**, compared directly against `W_RL4` (`4` repeated rewarded queries). All `M = 96` entity pools (`base`, `ptr2`, `mid`, `ptr3`, targets) are **100% character-disjoint** (note: during initial prototyping, a 2nd-char suffix overlap `Q0`/`M0` was immediately caught by `W_mask = 38.5%` and $\Delta_{\text{swap}} \approx 0$ and eliminated before collecting the clean `M = 96` table below!).

| Alphabet / Mode (`N = 65,536`, `s3`) | Family | `1st-Shot (%)` | `W_mask (%)` | **`Δ_swap (pp)`** | `D_joint (%)` | `W_RL4: q1 -> q4 (%)` |
|---|---|---:|---:|---:|---:|---:|
| `M = 8` `2hF` (`12.5%` ch.) | `v16` / `v22` | `6.25 ± 3.12` / `4.17 ± 2.76` | `3.12` / `7.29` | `+2.08 ± 2.08` / `-6.25 ± 6.25` | `0.00` / `0.00` | `4.2->6.2` / `6.2->6.2` |
| `M = 8` `2hL` (`12.5%` ch.) | `v16` / `v22` | `4.17 ± 2.76` / `9.38 ± 1.80` | `3.12` / `11.46` | `+2.08 ± 1.04` / `-3.12 ± 1.80` | `0.00` / `0.00` | `8.3->8.3` / **`12.5->18.8`** |
| `M = 8` `3hF` (`12.5%` ch.) | `v16` / `v22` | `8.33 ± 4.54` / `13.54 ± 4.54` | `6.25` / `12.50` | `-2.08 ± 2.08` / `+6.25 ± 6.25` | `0.00` / `2.08` | `8.3->10.4` / `12.5->12.5` |
| `M = 8` `3hL` (`12.5%` ch.) | `v16` / `v22` | `5.21 ± 2.76` / `13.54 ± 4.17` | `5.21` / `9.38` | `-1.04 ± 1.04` / `+0.00 ± 4.77` | `0.00` / `4.17` | `6.2->8.3` / **`12.5->22.9`** |
| `M = 96` `2hF` (`1.04%` ch.) | `v16` / `v22` | `1.04 ± 1.04` / `8.33 ± 5.21` | `1.04` / `4.17` | `-3.12 ± 3.12` / `+3.12 ± 6.51` | `0.00` / `4.17` | `0.0->0.0` / `6.2->8.3` |
| `M = 96` `2hL` (`1.04%` ch.) | `v16` / `v22` | `0.00 ± 0.00` / `7.29 ± 1.04` | `1.04` / `7.29` | `-5.21 ± 5.21` / `+2.08 ± 3.76` | `0.00` / `0.00` | `0.0->0.0` / `4.2->0.0` |
| `M = 96` `3hF` (`1.04%` ch.) | `v16` / `v22` | `1.04 ± 1.04` / `7.29 ± 2.08` | `2.08` / `7.29` | `-2.08 ± 1.04` / `-1.04 ± 1.04` | `0.00` / `0.00` | `2.1->0.0` / `4.2->4.2` |
| `M = 96` `3hL` (`1.04%` ch.) | `v16` / `v22` | `1.04 ± 1.04` / `6.25 ± 1.80` | `3.12` / `5.21` | `+0.00 ± 1.80` / `+4.17 ± 2.08` | `0.00` / `0.00` | `0.0->2.1` / `2.1->4.2` |

- **Diagnostic Verdict (`NOT_PROVEN`)**: Across all 48 `(M, mode, fam, N)` cells, `1st-shot` sits statistically on top of `W_mask` (active-subset random guess is `1/8 = 12.5%` on `M=8` and `1/16 = 6.25%` on `M=96`), and $\Delta_{\text{swap}}$ never exceeds noise (`-7.3` to `+6.2 pp`, `D_joint <= 4.2%`). In sharp contrast, `W_RL4` pushes `v22` on `M = 8` `2hL/3hL` from `6.2–12.5%` (`q1`) up to `18.8–22.9%` (`q4`) across `4k/16k/65k`, isolating the exact repeated-query RL shortcut that `StreamLM v24` must eliminate via 1st-shot exam fitness.

---

## 3. Stage `IFT-11B`: Pure-Cochlea (`allow_clamp = 0`), Channel-Conflict & Babbling + `1:1` Echo Schooling

| Alphabet / Model (`N = 16,384` / `65,536`) | Arm 0 `follow_cochlea` | **Arm 0 `follow_motor_clamp`** | Arm 1 `passive (clamp=0)` | Arm 2 `babble (%)` | Arm 2 `nursery late (%)` | Arm 2 `1:1 echo late (%)` | Arm 2 `delayed recall (%)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M = 8` `v16_s1` (`16k` / `65k`) | `0.0%` / `0.0%` | `58.3%` / `41.7%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` |
| `M = 8` `v16_s4` (`16k` / `65k`) | `4.2%` / `0.0%` | `20.8%` / `20.8%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` |
| `M = 8` `v22_s1` (`16k` / `65k`) | `0.0%` / `0.0%` | **`91.7%`** / **`83.3%`** | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` |
| `M = 8` **`v22_s3`** (`16k` / `65k`) | `4.2%` / `0.0%` | `58.3%` / `70.8%` | `0.0%` / `0.0%` | **`18.7%`** / **`17.3%`** | `3.1%` / **`6.9%`** | `8.3%` / **`12.5%`** | `12.5 ± 12.5%` / `12.5 ± 7.2%` |
| `M = 96` `v16_s1` (`16k` / `65k`) | `0.0%` / `0.0%` | `66.7%` / `58.3%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` |
| `M = 96` `v16_s4` (`16k` / `65k`) | `0.0%` / `0.0%` | `50.0%` / `41.7%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` |
| `M = 96` `v22_s1` (`16k` / `65k`) | `0.0%` / `0.0%` | **`100.0%`** / **`100.0%`** | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` |
| `M = 96` **`v22_s3`** (`16k` / `65k`) | `4.2%` / `4.2%` | `87.5%` / `79.2%` | `0.0%` / `0.0%` | **`29.1%`** / **`25.2%`** | `0.0%` / `0.3%` | `4.2%` / `0.0%` | `0.0%` / **`4.2 ± 4.2%`** (`4.0×` ch.) |

- **Root-Cause Diagnosis**: (1) `Arm 0` Channel-Conflict proves conclusively that unmodified `v16`/`v22` relies `41.7–100.0%` on the external `x_ext[OFF_PHON]` listening clamp (`0.0–4.2%` cochlea); (2) `Arm 1` passive pure-cochlea is identically `0.0%`; (3) in `Arm 2` (`allow_clamp = 0`, random derangement $\pi \in S_M$), `v16_s1/s4` and `v22_s1` remain **`0.0%` mute** because zero motor-port excitation prevents `cur[OFF_PHON]` from crossing the speak threshold (`0.32`), whereas **`v22_s3` spontaneously babbles (`11.1–29.1%`)** via its evolved embryonic `dev_p` projections and shows an upward nursery curve on `M = 8` (`65k: 2.1% -> 6.9%`, `echoL = 12.5%`, `delayed = 12.5%`), though unfiltered 3-seed delayed recall remains at chance (`NOT_PROVEN` until `v24` evolves directly under `allow_listening_motor_clamp = 0`).
- **Pure-Cochlea CLI Demo (`talk_to_brain_v11.py --demo --pure-cochlea`)**: Reloaded `adult_ift11_pure_cochlea_M8_N16384.brain` (`v22_s3` best seed, `pi = [6, 0, 1, 4, 3, 7, 2, 5]`, `max_abs_listen_motor_clamp = 0.0e+00`): achieved **`3/8` (`37.5%`) exact cold-reload hits** (`Fact_3 -> '%'`, `Fact_6 -> '+'`, `Fact_7 -> '='`) with `0/4` cold echo hits and `0/2` unseen silence.

---

## 4. Stage `IFT-11C`: Single-Individual Closed-Loop Active Inquiry ($a_t \to o_{t+1}$) vs. Open-Loop Yoked Replay

Every episode presents a locked container `Box_k` hiding a randomly sampled `Cue_j -> a*(Cue_j)` (`4` boxes, `4` cues, `160` episodes, **strictly `R_step1 = 0`**). Emitting `act_inspect(Box_k)` at Step 1 causally unlocks `?Cue_j` at $t + 1$, enabling Step-2 harvest (`+56` food); Open-Loop Yoked Replay shifts the identical marginal unlock schedule by 1 episode so $o_{t+1}$ is 100% independent of Step-1 action.

| Alphabet / Regime | Family | `N = 4,096` `Both (%)` (`Lift`) | `N = 16,384` `Both (%)` (`Lift`) | **`N = 65,536` `Both (%)` (`Lift` vs. Yoked)** | `65k` `Insp (%)` / `Harv\|Insp (%)` |
|---|---|---:|---:|---:|---:|
| `M = 8` **`grounded_tool`** | `v16` | `24.58 ± 16.86` (`+21.67 pp`) | `25.62 ± 13.47` (`+22.29 pp`) | `24.38 ± 21.62` (`+20.62 ± 21.89 pp`) | `35.0%` / `41.5%` |
| `M = 8` **`grounded_tool`** | **`v22`** | **`40.21 ± 12.26` (`+29.58 pp`)** | **`43.96 ± 12.55` (`+31.87 pp`)** | **`47.08 ± 4.76` (`+36.46 ± 2.71 pp`)** | **`66.0%` / `71.0%`** |
| `M = 96` **`grounded_tool`** | `v16` | `15.00 ± 10.66` (`+11.25 pp`) | `26.88 ± 20.66` (`+22.92 pp`) | `29.38 ± 24.55` (`+27.71 ± 24.65 pp`) | `42.9%` / `39.9%` |
| `M = 96` **`grounded_tool`** | **`v22`** | **`33.33 ± 16.90` (`+24.17 pp`)** | **`36.67 ± 6.00` (`+27.29 pp`)** | **`48.96 ± 15.94` (`+36.04 ± 13.71 pp`)** | **`73.3%` / `66.0%`** |
| `M = 8` `uncued_discovery` | `v16` / `v22` | `0.00` / `0.00` | `0.00` / `0.00` | `0.00` (`-7.92 pp`) / `2.29 ± 2.29` (`-5.21 pp`) | `0.0%` / `5.6%` (`13.6%`) |
| `M = 96` `uncued_discovery` | `v16` / `v22` | `0.00` / `0.00` | `0.00` / `0.00` | `0.00` (`-4.17 pp`) / `0.42 ± 0.42` (`-5.62 pp`) | `0.0%` / `0.4%` (`33.3%`) |

- **Verdict**: Under `grounded_tool`, unmodified `v22 (K=4)` achieves **monotonically scaling closed-loop two-step agency (`4k -> 16k -> 65k`)** with `R_step1 = 0`, beating Open-Loop Yoked Replay by **`+36.46 ± 2.71 pp`** on `M = 8` (`LCB90 > +31 pp`) and **`+36.04 ± 13.71 pp`** on `M = 96` (`47.1×` chance). Under `uncued_discovery` (zero tool demos), both families stall at `0.0–2.3%` (`NOT_PROVEN`), directly paralleling `IFT-11B`'s missing exploratory babbling drive.
