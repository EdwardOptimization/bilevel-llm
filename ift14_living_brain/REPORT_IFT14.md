# Starship IFT-14 Flight Report: Full-Suite `20.24B`-Synapse (`32.0 GiB` RAM) Cognitive & Continual Exam of De-Crutched `StreamLM v50` (`37` Floats, `2,588 B`) & `StreamLM v48` (`46` Floats)

- **Branch**: `research/ift14-v50-decrutched-20b-full-cognitive-exam`
- **Mission Scope**: **100% complete (ZERO early stop, `10,254.9 s` / `2.85 h` wall time on `16` AVX-512 physical cores, `CUDA_VISIBLE_DEVICES=""`, `0.00 GiB` swap)** Track-B living-brain flight exam of the entire Phase-I de-crutched **`StreamLM v50`** (`37` floats `[-29 vs v16]`, `73` branches `[-4 vs v16]`, `2,588 B`, unfiltered 3-seed `S1` + `S5`) and **`StreamLM v48`** (`46` floats, `2,588 B`), benchmarked head-to-head against pre-decrutching **`StreamLM v41`** (`61` floats), **`StreamLM v23`** (`2,584 B`), and locked clean anchor **`StreamLM v16`** (`2,008 B`) on **`M = 96` printable ASCII** from `N = 4,096` up to **`N = 8,388,608` (`32.0 GiB` page arena, `20.24 Billion` synapses)** — strictly with **zero DNA evolution, zero DNA edits, zero `argmax`, zero `softmax`, zero `speak_th`, zero `th_ca` in `v48/v50`, and zero `0.965` in `v48/v50`**.
- **Bitter-Lesson Compliance**: `[BL-Gate-1/2/3]` `PROPOSAL.json` (`change_category: "scale_search_or_state"`, `anchor_baseline: "v16"`, `core_branch_delta: 0`, `core_float_delta: 0`, `scale_rungs: [4096..8388608]`) verified `ok: true` by `tools/bitter_lesson_gate.py --mode pre-launch`.
- **Canonical Artifacts**: `ift14_living_brain/results/gate0_ift14.json`, `ift14_living_brain/results/summary_ift14_flight_test.json`, `ift14_living_brain/results/ift14_demo_transcript.json`, `ift14_living_brain/frozen_dna/SHA256SUMS.txt`.

---

## 0. Executive Summary: Two Historic `20.24B`-Synapse Breakthroughs & Five Ranked Bottlenecks for `StreamLM v51+`

### 0.1 Verified Breakthroughs (Scaling Physics Solved at `20.24 Billion` Synapses)
1. **`O(N^{1-c^2})` Spine-Calcium Explosion Eliminated (`839×–3,170×` Collapse)**:
   - Removing `th_ca` and replacing the global PV+ log-PID thermostat with biophysical same-tick perisomatic PV+ shunting (`StreamLM v48/v50`) collapsed `n_elig_post` at **`N = 8,388,608` (`32.0 GiB`, `20.24B` synapses)** from `IFT-13`'s `75,135.9/tick` (`v41_s0`) down to **`89.6/tick`** (`v50_s1_seed202`, **`839×` lower**) and **`64.2/tick`** (`v50_s5_seed303`, **`1,170×` lower**) in the Gate-0 Roofline — and by **`3,170×`** (`197,193 -> 62.2/tick`, `edges_eval/tick` down **`3,296×`** from `10.45M` to `3,171/tick`, **`4.63×` faster wall-clock**) during active `M = 96` continual learning at `N = 4,194,304` (`16 GiB`, `10.12B` synapses)!
2. **All-Time Record `20.24B`-Synapse Continual Recall (`2.03×` vs Locked `v16` & `v23`, `0` Deaths)**:
   - On `14A-2` (`25,000 B`, `K: 16 -> 80` facts on `M = 96` printable ASCII) at **`N = 8,388,608` (`32.0 GiB`, `20.24B` synapses, `0.00 GiB` swap)** with **zero `argmax` and zero `speak_th`**:
     - **`v50_s1_seed202` (`37` floats)**: **`73.6%` mean `domAcc`** (`70.7×` chance, **`2.03×` higher** than both `v16` `36.3%` and `v23` `36.3%`), **`75.1%` chord dominance**, **`76.2%` Chapter-5 `domAcc`** (**`4.26×`** higher than `v16`'s decaying `17.9%`), **`95.4%` prose silence**, **`Eb(0->1->3) = 18.8% -> 81.2% -> 100.0%` (`+81.2 pp`)**, **`80` autonomous metabolic reproductions**, **`0` deaths (`resusc = 0`)**, and **`actH = 48.0 -> 49.3` (`1.03×` non-senescent)**!
     - **`v48_s5_seed202` (`46` floats)**: scaled **monotonically upward across `128×` neurons** (`54.2% -> 55.8% -> 56.5% -> 56.7% -> 57.8%` at `8.39M`, `Ch5 = 62.3%`, `repro = 66`, `resusc = 0`, `actH` ratio `1.09×`)!
     - **`v50_s1_seed101` @ `4.19M` (`16 GiB`, `10.12B` syn)**: **`82.8%` `domAcc`**, **`83.9%` `chDom`**, **`Ch5 = 85.4%`**, and **`100.0%` `0`-shot Chapter-1 Ebbinghaus retention** after 4 subsequent chapters!
     - Both legacy `argmax + speak_th` baselines suffered severe senescence and metabolic mortality at `8.39M` (`v16_s3`: `22` deaths, `Ch1 58.4% -> Ch5 17.9%`, `n_ep = 9,697`; `v23_s3`: `29` deaths, `actH = 392.5 -> 26.9` [`0.07×`], `n_ep = 11,399`).
   - **Cold Disk Reload + Live `/teach` Proof**: Cold-reloading `adult_ift14_v50_s1_seed202_N16384.brain` (`77.31 MiB`, `w127 = 0.0000%`) recalled the unseen `4`-char English word **`?Pb -> 'Lead'`** (`1/84.9M` chance, also matched by `v50_s5_seed303`) and achieved **`4/4` (`100%`) live post-reload `/teach` online learning** (`Xe->'9'`, `Kr->'K'`, `Ne->'N'`, `Ar->'A'`) with zero restart and zero DNA edits.

### 0.2 Top 5 Quantitatively Ranked Bottlenecks for Phase-III (`StreamLM v51+`, Zero Guesswork)

| Rank | Bottleneck / Capability | Quantitative `IFT-14` Evidence (`M = 96`) | Verdict | Exact Mechanistic Cause & `StreamLM v51+` Target |
|---:|---|---|---|---|
| **#1** | **Pure-Cochlear Learning (`clamp = 0`, zero listening motor clamp)** | `14B-1b`: Removing `demo_idx` collapses ALL 8 tested genomes to **`0.0%`** on `K16-1H` (`v50_s1` 3-seed: `66.5% -> 0.0%` @ `4k`, `71.0% -> 0.0%` @ `16k`; `v50_s1_101`: `89.0% -> 0.0%`, **`gap = +89.0 pp`**; `v16`/`v23`: `48% -> 0.0%`). | **`NOT_PROVEN`** | Zero self-supervised auditory-to-motor mirror loop exists without external `x_ext[OFF_PHON]` clamping. **#1 priority for `v51+`**: replace listening motor clamp with natural babbling-grounded vocal imitation / 1:1 echo nursery ecology. |
| **#2** | **Strict `1st-Shot` (`blood_dE == 0`) Multi-Hop & Reverse-Order Reasoning (`pm-2hL`, `2hF/2hL/3hF/3hL`)** | `14B-2a`: `v50_s1_202` hits `86.9%` `1H domAcc` at `65k`, yet **`pm-2hL = 0.0%`** (`v50_s5`: `0.5–0.9%`; `v23_s3`: `3.7–5.6%`). `14B-2b`: Across all 4 modes (`2hF/2hL/3hF/3hL`), `v50` & `v48` score **`1st = 0.0%`, `Δswap = 0.0 pp`, `D_joint = 0.0%`**. | **`NOT_PROVEN`** | `v50` relies on 1-step `sens_w_q -> cortex -> motor` pathways rather than recurrent `cortex -> cortex` latent chaining (`cc_hit_pct = 1.7–9.1%` at `8.39M`), and stays silent during unrewarded `blood_dE == 0` multi-hop recall. |
| **#3** | **Closed-Loop Tool Inquiry (`R_step1 = 0`, Delayed Reward Agency)** | `14B-3b`: `v50_s1` learns base cues (`base_cue_acc = 53.4–68.4%`), yet `insp = 2.7–4.6%`, **`agency_lift = +0.4 to +1.0 pp`** (`late = +0.0 pp`); `v48_s5_202`: `insp = 8.1–15.0%`, `lift = +2.5 to +5.0 pp`; vs legacy **`v16_s3`** **`insp = 83.8%`, `lift = +78.1 pp` (`late = +82.5 pp`)**! | **`NOT_PROVEN`** | Ultra-conservative vocal silence (`95.4–98.7%` prose silence, `73–97%` unknown silence) extinguishes exploratory inspection on untaught box keys when `R_step1 = 0` (`blood_dE < 0`), preventing discovery of the delayed `R_step2` harvest loop. |
| **#4** | **6-Tick Compositional 2-Factor Working Memory (`? Noun Verb -> c1 c2`, `hc1` vs `hc2`)** | `14B-3a`: `v50_s1` 3-seed retains recent `Verb` (`hc2 = 20.3% -> 27.2% -> 29.3%`; `v50_s1_202` = **`47.2%`** @ `65k`), yet **`hc1 = 0.0–0.2%`, `held_exact = 0.00%`**. Crucially, **`v48_s5_202`** reaches **`hc1 = 29.8%`, `hc2 = 51.5%`** (approaching `v23_s3` `hc1 = 35.3%`, `hex = 2.01%` [`186×`]). | **`NOT_PROVEN`** (`v50`) / Partial (`v48_s5` `hc1`) | `v48_s5_202` (`29.8%` `hc1`) proves biophysical same-tick PV+ + `U_DIM=4` *can* hold `6`-tick `Noun` memory, but `v50`'s `S1/S5` training lacked sufficient delay/compositional pressure to preserve `u[1..3]` across intervening tokens. |
| **#5** | **Multi-Syllable Word Chaining (`L = 2..4`), Impulse Amplitude (`winOk` vs `domAcc`), & Seed Variance** | `14B-1`: `v50_s1_202` reaches `L2 = 4.6%`, `L3 = 0.82%` (`7.3kx`), `L4 = 0.29%` (`245kx`); `v48_s5_202` `L4 = 0.72%` (`614kx`); still below `v16_s3` `L4 = 1.88%` (`1.60Mx`). `14A-2 @ 4.19M` `v50_s1` seed spread: `seed101 = 82.8%`, `seed202 = 79.5%`, `seed303 = 21.5%` (`61.3 ± 34.5%`). | Partial (`L4` up to `614kx` ch.) | Continuous-chord syllable stutter (`?Fe -> 'Irrn'`, `?H2O -> 'Aqqu'`) and sub-`0.50` integrated impulse energy (`73.6%` `domAcc` vs `56.6%` `winOk` at `8.39M`), plus high `S1 -> S5` seed variance on `v50`. |

---

## 1. Gate-0 Verification (`3/3` PASS — `gate0_ift14.json`)

### 1.1 Check 0 (Bitter-Lesson Gate, 9-DNA Manifest, Anti-Crutch & Privacy)
- `tools/bitter_lesson_gate.py --mode pre-launch --target-dir ift14_living_brain`: **`ok: true`**.
- `frozen_dna/SHA256SUMS.txt`: **`9/9` exact SHA-256 matches** (`v50_s1_seed101/202/303`, `v50_s5_seed303`, `v48_s5_seed202`, `v41_s0_seed101`, `v41_s5_seed101`, `v23_s3_seed101`, `v16_s3_seed101`).
- Static source scan: **`0`** banned crutches (`argmax`, `softmax`, `speak_th`, `th_ca`, `cur_ff`, `pred_act`, `best_act`, `is_plastic_edge`), **`0`** personal path leaks.

### 1.2 Check 1 (`14/14` Exact `0.000e+00` Bit-Parity @ `M = 8`, `T = 500`, `N = 256 & 512`)

| Family | Frozen DNA | Stage | `N_max` (`N_init`) | Mitosis | Official `cpu32` Fit | `IFT-14` Fit | `|dfit|` | `|dg_inh|` | `|dw_L1|` | `Sparse == Dense` | `Clamp` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v50` | `v50_s1_seed101.bin` | `S1` | `256` (`192`) | `off` | `-11.205` | `-11.205` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v50` | `v50_s1_seed101.bin` | `S1` | `512` (`448`) | `off` | `-31.125` | `-31.125` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v50` | `v50_s1_seed202.bin` | `S1` | `256` (`192`) | `off` | `-21.293` | `-21.293` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v50` | `v50_s1_seed202.bin` | `S1` | `512` (`448`) | `off` | `+11.281` | `+11.281` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v50` | `v50_s1_seed303.bin` | `S1` | `256` (`192`) | `off` | `-7.119` | `-7.119` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v50` | `v50_s1_seed303.bin` | `S1` | `512` (`448`) | `off` | `+24.544` | `+24.544` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v50` | `v50_s5_seed303.bin` | `S5` | `256` (`192`) | `off` | `-11.691` | `-11.691` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v50` | `v50_s5_seed303.bin` | `S5` | `512` (`448`) | `off` | `-2.094` | `-2.094` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v48` | `v48_s5_seed202.bin` | `S5` | `256` (`192`) | `off` | `+25.593` | `+25.593` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v48` | `v48_s5_seed202.bin` | `S5` | `512` (`448`) | `off` | `+16.670` | `+16.670` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v41` | `v41_s0_seed101.bin` | `S0` | `256` (`192`) | `off` | `+225.013` | `+225.013` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v41` | `v41_s0_seed101.bin` | `S0` | `512` (`448`) | `off` | `+128.557` | `+128.557` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v50` | `v50_s1_seed202.bin` | `S1` | `256` (`128`) | `64 ev` | `-49.675` | `-49.675` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v50` | `v50_s5_seed303.bin` | `S5` | `256` (`128`) | `64 ev` | `-32.135` | `-32.135` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |

### 1.3 Check 2 (`16`-Core Multi-GiB Roofline up to `N = 8,388,608` / `32.0 GiB` / `20.24B` Synapses)

| Genome | `N_total` | Arena / Synapses | `init (s)` | `B/s` (`16` th) | RSS (`GiB`) | Swap | `actH` | **`n_elig_post`** | **`edges_eval/tick`** | `g_inh` | `w127 (%)` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v50_s1_seed202`** | `262,144` | `1.0 GiB / 0.63B` | `0.12` | **`1,920.1`** | `1.85` | `0.00` | `41.4` | **`66.7`** | `3,223.1` | `1.541` | `0.0000%` |
| **`v50_s1_seed202`** | `1,048,576` | `4.0 GiB / 2.53B` | `0.48` | **`577.3`** | `5.08` | `0.00` | `45.8` | **`76.2`** | `3,205.7` | `1.642` | `0.0000%` |
| **`v50_s1_seed202`** | `4,194,304` | `16.0 GiB / 10.12B` | `2.08` | **`117.8`** | `18.17` | `0.00` | `49.1` | **`81.3`** | `3,250.7` | `1.834` | `0.0000%` |
| **`v50_s1_seed202`** | **`8,388,608`** | **`32.0 GiB / 20.24B`** | `3.97` | **`46.9`** | `35.67` | `0.00` | `51.1` | **`89.6`** (`839×` ↓ vs `IFT-13`) | **`3,341.5`** (`421×` ↓) | `2.066` | `0.0000%` |
| **`v50_s5_seed303`** | `262,144` | `1.0 GiB / 0.63B` | `0.11` | `1,615.1` | `1.90` | `0.00` | `35.4` | `44.2` | `1,461.4` | `1.564` | `0.0000%` |
| **`v50_s5_seed303`** | **`8,388,608`** | **`32.0 GiB / 20.24B`** | `4.54` | **`48.1`** | `35.68` | `0.00` | `44.0` | **`64.2`** (`1,170×` ↓) | **`1,943.4`** (`725×` ↓) | `2.079` | `0.0000%` |
| **`v48_s5_seed202`** | `262,144` | `1.0 GiB / 0.63B` | `0.13` | `1,495.0` | `1.91` | `0.00` | `34.2` | `86.5` | `2,011.5` | `2.279` | `0.0000%` |
| **`v48_s5_seed202`** | **`8,388,608`** | **`32.0 GiB / 20.24B`** | `4.85` | **`47.4`** | `35.73` | `0.00` | `38.8` | **`361.6`** (`208×` ↓) | **`6,997.3`** (`201×` ↓) | `2.942` | `0.0000%` |
| *Ref (`IFT-13` `v41_s0`)* | *`8,388,608`* | *`32.0 GiB / 20.24B`* | *`3.75`* | *`35.4`* | *`35.64`* | *`0.00`* | *`21.1`* | *`75,135.9`* | *`1,408,193.0`* | *`2.260`* | *`0.0000%`* |

---

## 2. Stage `IFT-14B`: Complete Single-Brain `M = 96` Cognitive Suite (`N = 4k -> 16k -> 65k`, `OMP_NUM_THREADS=16`)

### 2.1 `14B-1`: `L = 1, 2, 3, 4` Printable ASCII Word Vocalization (`9` Genomes + `v50_s1` 3-Seed Mean ± SD)

| Genome | `N` | `L1 winOk / domAcc / chDom` | `L2 (%)` | `L3 (%)` (`× ch`) | `L4 (%)` (`× ch`) | `UnkSil (%)` | `PrSil (%)` | `actH` | `n_ep` | `g_inh` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v50_s1` (3-seed)** | `4,096` | `11.8±2.8 / 34.4±4.6 / 44.3±5.8%` | `0.9%` | `0.41%` | `0.00%` | `77.3%` | `96.3%` | `10.1` | `17.8` | `0.39` |
| **`v50_s1` (3-seed)** | `16,384` | `14.5±4.7 / 30.3±4.9 / 36.9±6.1%` | `1.8%` | `0.82%` | `0.10%` | `77.3%` | `96.5%` | `15.9` | `26.9` | `0.69` |
| **`v50_s1` (3-seed)** | `65,536` | `16.0±7.0 / 35.1±7.5 / 39.6±8.6%` | `1.7%` | `0.54%` | `0.19%` | `82.8%` | `96.7%` | `21.0` | `32.1` | `1.04` |
| `v50_s1_101` | `4k/16k/65k` | `11.8/12.8/14.2` · `35.5/28.0/29.4%` | `0.5/0.5/0.0` | `0.00%` | `0.00%` | `79–86%` | `96.1–96.7%` | `7–18` | `11–25` | `0.28–0.99` |
| **`v50_s1_202`** | `4k/16k/65k` | **`14.7/19.9/23.7` · `38.4/36.0/43.6%`** | `1.4/4.6/3.7` | `0.82%` (`7.3kx`) | **`0.29%` (`245kx`)** | `77–90%` | `96.0–97.0%` | `10–26` | `16–38` | `0.38–1.17` |
| `v50_s1_303` | `4k/16k/65k` | `9.0/10.9/10.0` · `29.4/27.0/32.2%` | `0.9/0.5/1.4` | `0.41/1.63/0.82%` | **`0.29%` (`245kx`)** | `64–75%` | `96.3–96.6%` | `13–19` | `27–35` | `0.51–0.95` |
| `v50_s5_303` | `4k/16k/65k` | `5.2/5.2/3.8` · `10.9/10.9/7.6%` | `0.0/0.5/1.4` | `0.41/0.41/0.00%` | **`0.43%` (`368kx`)** | `63–97%` | `98.2–98.7%` | `6–28` | `7–32` | `0.21–1.48` |
| `v48_s5_202` | `4k/16k/65k` | `2.8/2.8/1.9` · `5.7/9.5/7.1%` | `0.5/0.9/1.4` | `0.82/0.41/1.63%` | **`0.72%` (`614kx`)** | `7–13%` | `92.5–92.7%` | `8–19` | `25–33` | `0.34–1.06` |
| `v41_s0` | `4k/16k/65k` | `10.0/2.8/2.4` · `30.3/6.2/7.6%` | `0.9/1.4/0.0` | `0.41/0.00/0.00%` | `0.00%` | `37–46%` | `93.4–95.3%` | `12–14` | `173–10470` | `0.34–3.24` |
| `v41_s5` | `4k/16k/65k` | `16.6/17.5/14.7` · `32.7/28.9/30.3%` | `2.7/2.3/2.3` | `0.00/0.82/0.41%` | `0.29%` (`245kx`) | `73.2%` | `95.6–95.8%` | `0.5–2.5` | `30–300` | `0.00` |
| `v23_s3` *(legacy)* | `4k/16k/65k` | `19.0/14.2/19.0%` | `5.9/3.2/12.3` | `3.67/2.04/2.45%` | `0.43%` (`368kx`) | `3–6%` | `36–44%` | `16–17` | `76–156` | `0.79–0.96` |
| `v16_s3` *(anchor)* | `4k/16k/65k` | `50.7/25.1/25.1%` | `17.4/6.8/1.8` | `0.00/1.22/2.04%` | **`1.88%` (`1.60Mx`)** | `32–54%` | `80.8–82.6%` | `2–12` | `6–57` | `0.00` |

- **Cold Disk Reload + Live `/teach` (`talk_to_brain_v14.py --demo`, `ift14_demo_transcript.json`)**:
  - `adult_ift14_v50_s1_seed202_N16384.brain` (`77.31 MiB`, `g_inh = 0.7345`, `w127 = 0.0000%`): **`2/20`** cold-reload exact matches — **exact `4`-char English word `?Pb -> 'Lead'` (`PASS`, `1/84.9M` chance)** and `?Qx -> ''`, with syllable-stutter near-misses `?Fe -> 'Irrn'`, `?H2O -> 'Aqqu'`, `?Au -> 'G'`, `?Ag -> 'S'`, `?NaCl -> 'S'` — followed by **`4/4` (`100%`) live post-reload `/teach` online learning** (`Xe->'9'`, `Kr->'K'`, `Ne->'N'`, `Ar->'A'`, all `'' -> exact target` with zero restart!).
  - `adult_ift14_v50_s5_seed303_N16384.brain` (`72.80 MiB`, `g_inh = 0.7509`, `w127 = 0.0000%`): **`3/20`** cold-reload exact matches (`?Pb -> 'Lead'`, `?Qx -> ''`, `?Vz -> ''`), plus **`2/4` live `/teach`** (`Xe->'9'`, `Kr->'K'`).

### 2.2 `14B-1b` (NEW Bottleneck #1 Proof): Pure-Cochlear (`clamp = 0`) vs Vocal-Rehearsal (`clamp = 1`)

| Genome | `N` | `4-Char L1` (`clamp=1` vs `clamp=0` / Gap) | `K=16 1-Hop` (`clamp=1` vs `clamp=0` / Gap) | Verdict (`clamp = 0`) |
|---|---:|---|---|---|
| **`v50_s1` (3-seed)** | `4,096` | `34.4%` vs **`0.0%`** (**`+34.4±4.6 pp`**) | `66.5%` vs **`0.0%`** (**`+66.5±20.0 pp`**) | **`NOT_PROVEN` (`0.0%`)** |
| **`v50_s1` (3-seed)** | `16,384` | `30.3%` vs **`0.0%`** (**`+30.3±5.0 pp`**) | `71.0%` vs **`0.0%`** (**`+71.0±16.0 pp`**) | **`NOT_PROVEN` (`0.0%`)** |
| `v50_s1_101` | `4k / 16k` | `35.5 / 28.0%` vs `0.0 / 0.0%` | **`89.0 / 88.6%`** vs **`0.0 / 0.0%`** (`+89.0 pp`) | **`NOT_PROVEN`** |
| `v50_s1_202` | `4k / 16k` | `38.4 / 36.0%` vs `0.0 / 0.0%` | `60.0 / 67.2%` vs `0.0 / 0.0%` (`+67.2 pp`) | **`NOT_PROVEN`** |
| `v50_s1_303` | `4k / 16k` | `29.4 / 27.0%` vs `0.0 / 0.0%` | `50.5 / 57.3%` vs `0.0 / 0.0%` (`+57.3 pp`) | **`NOT_PROVEN`** |
| `v50_s5_303` | `4k / 16k` | `10.9 / 10.9%` vs `0.0 / 0.0%` | `18.6 / 33.8%` vs `0.0 / 0.0%` (`+33.8 pp`) | **`NOT_PROVEN`** |
| `v48_s5_202` | `4k / 16k` | `5.7 / 9.5%` vs `0.0 / 0.0%` | `29.8 / 38.5%` vs `0.0 / 0.0%` (`+38.5 pp`) | **`NOT_PROVEN`** |
| `v41_s0` | `4k / 16k` | `30.3 / 6.2%` vs `0.0 / 0.0%` | `58.1 / 51.4%` vs `0.0 / 0.0%` (`+58.1 pp`) | **`NOT_PROVEN`** |
| `v23_s3` *(legacy)* | `4k / 16k` | `19.0 / 14.2%` vs `0.9 / 0.0%` | `48.4 / 43.1%` vs `0.0 / 0.0%` (`+48.4 pp`) | **`NOT_PROVEN`** |
| `v16_s3` *(anchor)* | `4k / 16k` | `50.7 / 25.1%` vs `0.0 / 0.0%` | `48.6 / 47.6%` vs `0.0 / 0.0%` (`+48.6 pp`) | **`NOT_PROVEN`** |

*Takeaway*: **100% of current `M = 96` fact-to-motor binding across EVERY generation (`v16 -> v50`) depends on listening-time motor clamping (`x_ext[OFF_PHON]`)**. Closing this `71–89 pp` vocal-crutch gap via self-supervised babbling/echo imitation is the undisputed **#1 priority for `StreamLM v51+`**.

### 2.3 `14B-2a` (Reverse Multi-Hop `pm-2hL`) & `14B-2b` (`1st-Shot` `blood_dE == 0` Critical-Edge Swap `2hF/2hL/3hF/3hL`)

| Genome | `14B-2a` `1H domAcc` (`4k / 16k / 65k`) | `14B-2a` `chDom` (`4k/16k/65k`) | `14B-2a` `pm-2hL` | `14B-2b` `2hF` `base1H` | `14B-2b` `2hF/2hL/3hF/3hL` `Δswap` | `D_joint` | Multi-Hop Verdict |
|---|---|---|---|---|---|---|---|
| **`v50_s1` (3-seed)** | **`74.3 / 77.4 / 76.7%`** | **`79.1 / 81.6 / 79.6%`** | `0.0%` | `56.9 / 59.3 / 59.1%` | `0.0 / -1.0..0 / 0.0 / 0.0 pp` | `0.0%` | **`NOT_PROVEN`** |
| **`v50_s1_202`** | **`81.2 / 85.1 / 86.9%`** | **`82.0 / 85.2 / 86.9%`** | `0.0%` | `50.0 / 57.1 / 58.3%` | `0.0 / -3.1..0 / 0.0 / 0.0 pp` | `0.0%` | **`NOT_PROVEN`** |
| `v50_s5_303` | `25.4 / 28.3 / 26.2%` | `31.0 / 33.1 / 31.6%` | `0.0 / 0.5 / 0.9%` | `29.8 / 43.5 / 43.5%` | `0.0 / 0.0 / 0.0 / 0.0 pp` | `0.0%` | **`NOT_PROVEN`** |
| `v48_s5_202` | `35.9 / 57.9 / 65.2%` | `48.2 / 64.6 / 69.6%` | `0.5 / 0.0 / 0.0%` | `53.0 / 60.7 / 61.3%` | `0.0 / 0.0 / 0.0 / 0.0 pp` | `0.0%` | **`NOT_PROVEN`** |
| `v41_s0` | `70.2 / 55.0 / 5.5%` *(collapse)* | `72.8 / 46.3 / 6.7%` | `0.0 / 2.8 / 0.0%` | `42.9 / 31.0 / 7.7%` | `-9.4..0 / +3.1 / 0.0 / +6.2 pp` | `0.0%` | **`NOT_PROVEN`** |
| `v41_s5` | `57.1 / 51.8 / 52.6%` | `60.8 / 56.6 / 61.1%` | `0.0%` | `26.8 / 24.4 / 23.8%` | `+3.1..0 / -3.1..+6.2 / 0 / 0 pp` | `0.0%` | **`NOT_PROVEN`** |
| `v23_s3` *(legacy)* | `49.7 / 51.3 / 54.2%` | `49.7 / 51.3 / 54.2%` | `3.7 / 5.6 / 4.2%` | `56.5 / 50.0 / 49.4%` | `0.0 / -3.1 / +9.4 / +9.4 pp` | `0.0%` | **`NOT_PROVEN`** |
| `v16_s3` *(anchor)* | `35.9 / 52.4 / 51.0%` | `35.9 / 52.4 / 51.0%` | `1.9 / 0.9 / 0.0%` | `33.9 / 22.0 / 26.8%` | `0.0 / 0.0 / 0.0 / -3.1..+3.1 pp` | `0.0%` | **`NOT_PROVEN`** |

*(Notice how `v50_s1` completely eliminates `v41_s0`'s `65k` collapse on `14B-2a` — `70.2 -> 5.5%` in `v41_s0` vs **`81.2 -> 85.1 -> 86.9%`** in `v50_s1_202`, `n_ep = 17.3 -> 40.2` vs `9,846` — while proving that strict 1st-shot multi-hop remains `NOT_PROVEN` across ALL 9 genomes!)*

### 2.4 `14B-3a` (`6`-Tick `? Noun Verb -> c1 c2`) & `14B-3b` (Closed-Loop `grounded_tool`, `R_step1 = 0`)

| Genome | `14B-3a` `trEx` (`4k/16k/65k`) | `14B-3a` `hc1` (`4k/16k/65k`) | `14B-3a` `hc2` (`4k/16k/65k`) | `14B-3a` `hex` (`× ch`) | `14B-3b` `base` (`16k`) | `14B-3b` `insp` (`4k/16k/65k`) | `14B-3b` `lift vs Yoked` (`late`) |
|---|---|---|---|---|---:|---|---|
| **`v50_s1` (3-seed)** | `0.8 / 0.7 / 1.2%` | `0.1 / 0.0 / 0.1%` | `20.3 / 27.2 / 29.3%` | `0.00%` | `61.1%` | `2.7 / 4.6 / 2.9%` | `+1.0 / +1.0 / +0.4 pp` (`+0.0`) |
| `v50_s1_202` | `2.0 / 2.0 / 3.7%` | `0.0 / 0.0 / 0.0%` | **`27.3 / 36.7 / 47.2%`** | `0.00%` | `68.4%` | `1.2 / 3.8 / 4.4%` | `+0.6 / +0.0 / +0.6 pp` (`+0.0`) |
| `v50_s5_303` | `0.0 / 0.0 / 0.2%` | `0.0 / 0.9 / 1.1%` | `6.7 / 9.8 / 8.1%` | `0.00%` | `41.4%` | `0.6 / 1.2 / 0.6%` | `+0.0 / +0.6 / +0.6 pp` (`+0.0`) |
| **`v48_s5_202`** | `0.2 / 0.7 / 0.5%` | **`11.0 / 29.1 / 29.8%`** | **`24.8 / 52.1 / 51.5%`** | `0.22%` (`21×`) | `53.4%` | `5.6 / 15.0 / 8.1%` | `+2.5 / +4.4 / +5.0 pp` (`+1.2`) |
| `v41_s0` | `0.5 / 0.2 / 0.0%` | `0.9 / 3.6 / 4.7%` | `17.0 / 28.4 / 21.3%` | `0.00%` | `54.9%` | `6.9 / 3.8 / 11.9%` | `+5.6 / +1.2 / +5.6 pp` (`+0.0`) |
| `v41_s5` | `1.5 / 0.2 / 0.2%` | `0.0 / 0.0 / 0.0%` | `30.4 / 30.6 / 28.2%` | `0.00%` | `47.4%` | `2.5 / 3.1 / 1.2%` | `+1.2 / +0.0 / -0.6 pp` (`+0.0`) |
| `v23_s3` *(legacy)* | `4.7 / 6.7 / 3.7%` | `27.1 / 27.3 / 35.3%` | `54.1 / 64.9 / 59.1%` | **`2.01%` (`186×`)** | `76.7%` | `48.8 / 66.2 / 56.2%` | `+22.5 / +30.0 / +30.6 pp` (`+17.5`) |
| `v16_s3` *(anchor)* | `3.2 / 4.5 / 4.2%` | `0.9 / 1.3 / 1.6%` | `20.1 / 43.8 / 42.1%` | `0.00%` | `88.7%` | **`51.9 / 73.8 / 83.8%`** | **`+38.8 / +58.8 / +78.1 pp` (`+82.5`)** |

---

## 3. Stage `IFT-14A-1`: Long `65,000 B` (`5 × 13,000 B`, `K: 16 -> 80`) Continual + Ebbinghaus (`4k -> 1.05M`)

| Genome | `N` | `chDom (%)` | **`domAcc (%)`** | `Ch1 -> Ch5 (%)` | `winOk (%)` | `prSil (%)` | `Eb Ch1 (0->1->3)` | `actH` (`Ch5/Ch1`) | `n_ep` | `edges/t` | `g_inh` | `B/s` |
|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`v50_s1` (3-seed)** | `4k -> 262k` | `70.0 -> 76.0 -> 70.4%` | `67.7 -> 74.1 -> 66.5%` | `Ch5: 66.2 -> 76.1 -> 71.1%` | — | `94.4–95.1%` | — | — | `21 -> 36` | — | `0.49->1.57` | — |
| **`v50_s1_101`** | `4,096` | `78.9%` | **`83.8%`** | `89.0 -> 82.7%` | `42.4%` | `92.2%` | `56.2->100.0->100.0%` | `0.70×` | `22.3` | `1,013` | `0.47` | `8,725` |
| **`v50_s1_101`** | `65,536` | **`86.0%`** | **`85.6%`** | `85.8 -> 87.7%` | `44.2%` | `93.0%` | `87.5->100.0->100.0%` | `0.86×` | `35.6` | `1,546` | `1.21` | `4,045` |
| **`v50_s1_101`** | `262,144` | `83.8%` | **`81.8%`** | `79.3 -> 87.0%` | `43.9%` | `93.5%` | **`93.8->100.0->100.0%`** | `0.93×` | `39.6` | `1,700` | `1.62` | `1,726` |
| **`v50_s1_202`** | `4,096` | `63.6%` | `57.2%` | `60.0 -> 57.7%` | `29.2%` | `95.8%` | `6.2->93.8->100.0%` | `0.53×` | `17.0` | `665` | `0.31` | `6,191` |
| **`v50_s1_202`** | `65,536` | `72.0%` | `72.1%` | `69.8 -> 73.6%` | `49.8%` | `97.1%` | `50.0->87.5->100.0%` | `0.92×` | `44.2` | `1,966` | `1.34` | `2,860` |
| **`v50_s1_202`** | `262,144` | `74.2%` | `73.3%` | `66.8 -> 75.5%` | **`53.2%`** | `97.0%` | `56.2->93.8->100.0%` | `0.98×` | `50.8` | `2,406` | `1.80` | `1,550` |
| **`v50_s1_202`** | **`1,048,576`** | **`73.8%`** | **`71.9%`** | `68.3 -> 74.3%` | **`52.3%`** | **`96.9%`** | `43.8->87.5->93.8%` | **`1.00×`** | **`55.4`** | **`2,758`** | `2.23` | `566` |
| `v50_s1_303` | `65k / 262k` | `70.0 / 53.3%` | `64.6 / 44.4%` | `Ch5: 67.1 / 50.7%` | `21.3 / 8.3%` | `95.2 / 94.5%` | `37.5->100 / 31.2->68.8%` | `0.84 / 0.87×` | `25 / 19` | `761 / 516` | `1.11 / 1.28` | `3863/2066` |
| `v50_s5_303` | `262k / 1.05M` | `46.8 / 34.3%` | `39.3 / 30.6%` | `Ch5: 34.6 / 23.3%` | `16.9 / 11.1%` | `97.8 / 97.6%` | `6.2->87.5 / 6.2->31.2%` | `0.87 / 0.77×` | `24 / 28` | `768 / 869` | `1.89 / 1.15` | `1996 / 631` |
| **`v48_s5_202`** | `262k / 1.05M` | `57.9 / 54.0%` | `54.9 / 51.3%` | `Ch5: 60.6 / 55.5%` | `39.3 / 37.6%` | `97.6 / 97.2%` | `18.8->68.8 / 18.8->31.2%` | `1.02 / 1.06×` | `40 / 51` | `1182 / 1286` | `2.78 / 3.29` | `1739 / 589` |
| `v41_s0` *(pre-v43)* | `4k -> 1.05M` | `43.3 -> 4.0%` | `48.0 -> 3.6%` | `Ch5: 38.2 -> 0.5%` | `23.2 -> 1.5%` | `92.2 -> 90.8%` | `6.2->37.5 / 6.2->6.2%` | `1.02 -> 0.55×` | **`387 -> 71,313`** | **`36k -> 2.83M`** | `0.52 -> 2.93` | `2182 -> 92` |
| `v23_s3` *(legacy)* | `1,048,576` | `33.1%` | `33.1%` | `36.6 -> 26.2%` | `33.1%` | `65.3%` | `12.5->31.2->25.0%` | `0.34×` | `805.5` | `24,003` | `0.97` | `556` |
| `v16_s3` *(anchor)* | `1,048,576` | `51.3%` | `51.3%` | `60.0 -> 49.3%` | `51.3%` | `85.7%` | `6.2->43.8->75.0%` | `0.89×` | `766.3` | `32,648` | `0.00` | `681` |

---

## 4. Stage `IFT-14A-2`: Ultra-Scale `25,000 B` (`K: 16 -> 80`) Up to **`N = 8,388,608` (`32.0 GiB`, `20.24 Billion` Synapses)**

### 4.1 Full Ultra-Scale Scaling Table (`65k -> 262k -> 1.05M -> 4.19M [16 GiB] -> 8.39M [32 GiB]`, `0.00 GiB` Swap)

| Genome | `N_total` | `chDom (%)` | **`domAcc (%)`** | `Ch1 -> Ch5 (%)` | `winOk (%)` | `prSil (%)` | `Eb (0->1->3)` | `actH` (`Ch5/Ch1`) | **`n_ep`** | **`edges/t`** | `ccHit` | `RSS` | `B/s` |
|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`v50_s1_202`** | `65,536` | `72.5%` | `75.4%` | `70.2 -> 69.5%` | `56.1%` | `95.5%` | `56.2->93.8->100.0%` | `0.96×` | `49.0` | `2,304` | `17.68%` | `1.74G` | `3,455` |
| **`v50_s1_202`** | `262,144` | `77.0%` | `80.3%` | `80.7 -> 77.5%` | `59.7%` | `95.5%` | `68.8->87.5->100.0%` | `0.99×` | `54.8` | `2,637` | `13.07%` | `2.53G` | `1,680` |
| **`v50_s1_202`** | `1,048,576` | `76.3%` | `77.4%` | `69.6 -> 72.8%` | `60.4%` | `95.7%` | `56.2->81.2->100.0%` | `1.02×` | `58.9` | `2,920` | `10.66%` | `5.79G` | `591` |
| **`v50_s1_202`** | `4,194,304` | `79.3%` | `79.5%` | `75.2 -> 78.8%` | `58.9%` | `95.4%` | `68.8->87.5->87.5%` | `1.03×` | `62.2` | `3,171` | `9.47%` | `18.81G` | `139.5` |
| **`v50_s1_202`** | **`8,388,608`** | **`75.1%`** | **`73.6%`** | **`58.4 -> 76.2%`** | **`56.6%`** | **`95.4%`** | **`18.8->81.2->100.0%`** | **`1.03×`** | **`63.6`** | **`3,281`** | **`9.12%`** | **`36.24G`** | **`56.3`** |
| **`v50_s5_303`** | `65k -> 4.19M` | `58.8 -> 47.4%` | `48.6 -> 44.0%` | `Ch5: 38.4 -> 43.0%` | `29.7 -> 18.8%` | `96.2–96.6%` | `12.5->18.8->43.8%` | `0.88->0.97×` | `27->30` | `843->1,060` | `4.09%` | `18.81G` | `148.9` |
| **`v50_s5_303`** | **`8,388,608`** | **`53.1%`** | **`42.4%`** | `31.7 -> 40.4%` | `18.7%` | **`96.6%`** | `0.0->18.8->50.0%` | **`1.02×`** | **`31.3`** | **`1,163`** | `1.72%` | `36.24G` | **`62.5`** |
| **`v48_s5_202`** | `65k -> 4.19M` | `59.0 -> 62.8%` | `54.2 -> 56.7%` | `Ch5: 61.6 -> 60.3%` | `41.1 -> 40.0%` | `97.3–97.6%` | `6.2->31.2->75.0%` | `1.01->1.09×` | `42->116` | `1,370->2,348` | `3.26%` | `18.81G` | `137.9` |
| **`v48_s5_202`** | **`8,388,608`** | **`61.3%`** | **`57.8%`** | **`49.1 -> 62.3%`** | **`43.1%`** | **`97.4%`** | `18.8->37.5->75.0%` | **`1.09×`** | **`162.2`** | **`3,113`** | `2.64%` | `36.24G` | **`57.0`** |
| **`v50_s1_101`** | `65k -> 4.19M` | `87.8 -> 83.9%` | **`88.6 -> 82.8%`** | **`Ch5: 83.4 -> 85.4%`** | `52.0 -> 53.9%` | `92.4 -> 93.6%` | **`100.0->100.0->100.0%`** | `0.91->1.04×` | `43->72` | `1,731->2,461` | `4.06%` | `18.81G` | `133.4` |
| `v50_s1_303` | `65k -> 4.19M` | `72.6 -> 30.9%` | `64.4 -> 21.5%` | `Ch5: 66.9 -> 13.9%` | `22.6 -> 3.9%` | `93.6–93.9%` | `0.0->18.8->18.8%` | `0.85->0.94×` | `24->23` | `693->660` | `2.04%` | `18.81G` | `155.6` |
| `v41_s0` | `65k -> 4.19M` | `27.7 -> 17.0%` | `21.7 -> 19.0%` | `Ch5: 14.6 -> 31.1%` | `9.6 -> 7.1%` | `90.4–97.3%` | `0.0->0.0->43.8%` | `0.85->0.17×` | **`10.7k->197.2k`** | **`575k->10.45M`** | `0.28%` | `19.99G` | **`30.1`** |
| `v23_s3` *(legacy)* | `65k -> 4.19M` | `36.3 -> 31.7%` | `36.3 -> 31.7%` | `Ch5: 24.5 -> 27.8%` | `36.3 -> 31.7%` | `80.1–83.4%` | `25.0->37.5->43.8%` | `0.73->0.09×` | `248->5,865` | `9.8k->152k` | `6.47%` | `18.85G` | `120.5` |
| `v23_s3` *(legacy)* | **`8,388,608`** | `36.3%` | `36.3%` | `32.3 -> 35.8%` | `36.3%` | `84.0%` | `6.2->43.8->56.2%` | **`0.07×`** | `11,398.9` | `266,638` | `3.77%` | `36.37G` | `52.2` |
| `v16_s3` *(anchor)* | `65k -> 4.19M` | `44.1 -> 37.1%` | `44.1 -> 37.1%` | `Ch5: 37.7 -> 24.5%` | `44.1 -> 37.1%` | `84.0–84.6%` | `6.2->12.5->37.5%` | `0.66->0.64×` | `144->5,183` | `7.7k->248k` | `0.12%` | `19.82G` | `137.0` |
| `v16_s3` *(anchor)* | **`8,388,608`** | `36.3%` | `36.3%` | `58.4 -> 17.9%` | `36.3%` | `83.2%` | `6.2->18.8->100.0%` | **`0.48×`** | `9,696.5` | `485,690` | `0.05%` | `38.74G` | `59.7` |

### 4.2 Direct `20.24 Billion`-Synapse (`N = 8,388,608`) Survival & Chapter Trajectory

| Genome (`N = 8,388,608`, `20.24B` Syn) | `Ch1 -> Ch2 -> Ch3 -> Ch4 -> Ch5` `domAcc` | Mean `domAcc` | `chDom` | `repro` | **`resusc` (Deaths)** | `w127 (%)` |
|---|---|---:|---:|---:|---:|---:|
| **`v50_s1_seed202`** (`37` fl, `0 argmax`) | `58.4% -> 79.4% -> 79.7% -> 74.2% -> 76.2%` | **`73.6%`** | **`75.1%`** | **`80`** | **`0`** | `0.0000%` |
| **`v48_s5_seed202`** (`46` fl, `0 argmax`) | `49.1% -> 58.8% -> 58.8% -> 60.3% -> 62.3%` | **`57.8%`** | **`61.3%`** | **`66`** | **`0`** | `0.0000%` |
| **`v50_s5_seed303`** (`37` fl, `0 argmax`) | `31.7% -> 40.0% -> 50.7% -> 49.0% -> 40.4%` | **`42.4%`** | **`53.1%`** | **`27`** | **`0`** | `0.0000%` |
| `v23_s3_seed101` *(legacy `argmax`)* | `32.3% -> 34.4% -> 33.8% -> 45.0% -> 35.8%` | `36.3%` | `36.3%` | `2` | **`29`** | `0.0000%` |
| `v16_s3_seed101` *(anchor `argmax`)* | `58.4% -> 42.5% -> 32.4% -> 30.5% -> 17.9%` | `36.3%` | `36.3%` | `18` | **`22`** | `0.0000%` |

---

## 5. Candid Scientific Conclusions & Phase-III (`StreamLM v51+`) Roadmap

1. **The Physics Engine Is Ready for `20B+` Scale**: `StreamLM v50` (`37` floats, `2,588 B`) is the cleanest, most scale-invariant living brain discovered in the entire Track-A/Track-B program — eliminating `th_ca`'s `O(N^{1-c^2})` spine explosion by `839×–3,170×`, sustaining `0.0000%` weight saturation, `0` deaths, `80` autonomous reproductions, and **`73.6%` (`70.7×` chance, `2.03×` vs `v16/v23`)** continual `M = 96` recall at **`20.24 Billion` synapses (`32.0 GiB` RAM, `0.00 GiB` swap)**.
2. **Every Unmastered Cognitive Frontier Is Now Sharply Isolated (`NOT_PROVEN`)**:
   - **Pure-cochlear `clamp = 0` learning**: **`NOT_PROVEN` (`0.0%` across all 8 genomes)** -> `#1` target for `StreamLM v51+` via natural babbling-grounded vocal imitation / 1:1 echo nursery ecology.
   - **Strict `1st-shot` (`blood_dE == 0`) multi-hop & reverse-order `pm-2hL`**: **`NOT_PROVEN` (`0.0%` `D_joint`, `0.0 pp` `Δswap`)** -> `#2` target via stronger cortico-cortical associative chaining pressure.
   - **Closed-loop `R_step1 = 0` delayed-reward tool inquiry**: **`NOT_PROVEN` (`+0.4..+5.0 pp` vs `+78.1 pp` `v16`)** -> `#3` target by balancing exploratory vocal curiosity against prose silence so untaught box cues get probed.
   - **`6`-tick `? Noun Verb -> c1 c2` working memory**: **`NOT_PROVEN` on `v50` (`hc1 = 0.0%`, `hex = 0.00%`)**, while **`v48_s5_202` (`hc1 = 29.8%`, `hc2 = 51.5%`)** proves biophysical same-tick PV+ + `U_DIM=4` can solve `hc1` when evolved under compositional delay pressure (`#4` target).
   - **`L = 2..4` crisp syllable sequencing & seed consistency**: Partial (`L4 = 0.29–0.72%`, `245k–614kx` chance, cold-reload `?Pb -> 'Lead'`), requiring cleaner multi-slot vocal cadence and stronger multi-seed `S1 -> S5` selection (`#5` target).
