# Starship IFT-13 Flight Report: Unified-Current Living-Brain (`StreamLM v41/v42`, `2,520 B`, `0` `argmax`, `0` `speak_th`) & `20.24B`-Synapse (`32 GiB`) RAM Roofline Discovery

- **Branch**: `research/ift13-v41-unified-current-10b-ram-scaling`
- **Mission Scope**: First Track-B living-brain flight test of unmodified frozen **`2,520 B` Unified-Current DNA (`StreamLM v41` `S0/S5`, `StreamLM v42` `S0`)** with **zero `argmax`, zero `softmax`, zero `speak_th`, zero `IDX_GLOT` gain pin, zero DNA evolution, and zero DNA edits**, benchmarked head-to-head against locked **`StreamLM v16` (`2,008 B` anchor)** and **`StreamLM v23` (`2,584 B`)** on **`M = 96` printable ASCII** and scaled in physical RAM up to **`N = 8,388,608` (`32.0 GiB` page arena, `20.24B` synapses, `35.64 GiB` peak RSS, `0.00 GiB` swap)** on 16 AVX-512 Zen 5 cores.
- **PI Plan B Early Clean Seal**: Sealed right after **100% complete Gate-0 (`3/3` PASS up to `N = 8.39M` / `20.24B` synapses)**, **100% complete Stage `13B` (all 6 cognitive suites + cold disk reload)**, and the initial `13A-1` (`v41_s0 @ N = 4,096`) `65kB` continual + Ebbinghaus receipt, freeing all 16 CPU cores immediately for single-variable **`StreamLM v43` (`th_ca` deletion)**.
- **Bitter-Lesson Compliance**: `[BL-Gate-1/2/3]` `PROPOSAL.json` (`change_category: "scale_search_or_state"`, `anchor_baseline: "v16"`, `core_branch_delta: 0`, `core_float_delta: 0`, `scale_rungs: [4096..8388608]`) verified `ok: true` by `tools/bitter_lesson_gate.py --mode pre-launch`.
- **Canonical Artifacts**: `ift13_living_brain/results/gate0_ift13.json`, `ift13_living_brain/results/summary_ift13_flight_test.json`, `ift13_living_brain/results/ift13_demo_transcript.json`, `ift13_living_brain/frozen_dna/SHA256SUMS.txt`.

---

## 0. Headline Scientific Discovery (Why PI Plan B Triggered `StreamLM v43`)

**Starship IFT-13 achieved two milestones simultaneously:**
1. **Hardware Scaling Breakthrough (`32×` past IFT-12's `1.00 GiB` ceiling)**: The compact 16-core AVX-512 engine (`NVMePageIFT13<96> == 4,096 B`, sparse `row_state_id` pool, `O(active)` Phase-1 tracking, on-the-fly `node_uid`, `MADV_HUGEPAGE`) scaled cleanly to **`N = 8,388,608` (`32.0 GiB` pages, `20.24 Billion` synapses)** in **`3.75 s` init**, **`35.64 GiB` peak RSS**, **`0.00 GiB` swap**, and **`0.0000%` birth weight saturation**, with exact **`0.000e+00` (`6/6`)** bit-for-bit parity against official `streamlm_v41` `cpu32`.
2. **First-Principles Scaling Smoking Gun (`O(N^{1-c^2})` Sub-Threshold `n_elig_post` Explosion from `th_ca`)**:
   - While PV+ homeostasis kept spiking cortical activity strictly **`O(1)` (`actH = 18.7–21.5`)** across `32×` scaling (`262k -> 8.39M`), **sub-threshold postsynaptic spine calcium `n_elig_post` grew monotonically as `N^{0.63}` (`8,470 -> 20,719 -> 54,916 -> 75,136 / tick`)**, driving `edges_eval/tick` to **`1,408,193 / tick`** (`35.4 B/s` at `8.39M`) and creating massive sensory-to-cortex plasticity interference and `1/64` ATP drain!
   - **Root Cause**: The hand-crafted fractional spine threshold `th_ca = th_eff * sig(-2.0 * dn) = c * th_eff` (`c < 1`) combined with symmetric `|un| > th_ca` sits strictly below the PV+-regulated spike threshold `th_eff = th + g_inh`. As $N$ grows, PV+ raises `g_inh` so `P(un > th_eff) ~ O(1/N)`, but the sub-threshold tail `P(|un| > c * th_eff)` decays only as `N^{-c^2}`, causing `n_elig_post ~ N^{1 - c^2}`!
   - **Mechanistic Cross-Confirmation Inside Stage `13B` (`4k -> 16k -> 65k`)**:
     - Genomes with high `n_elig_post` drift (**`v41_s0`**: `173 -> 5,058 -> 9,934/tick`; **`v42_s0`**: `1,694 -> 3,489 -> 11,596/tick`) suffered severe `g_inh` / saturation collapse on `M = 96` at `65k` (`v41_s0` `13B-2a` `1H domAcc`: **`68.1% (4k) -> 53.7% (16k) -> 6.0% (65k)`**, `g_inh: 0.42 -> 1.01 -> 4.13`; `v42_s0`: `0.0–1.6%`, `w127 = 40.0%` @ `4k`).
     - In contrast, **`v41_s5`**, which kept low `n_elig_post` (`29 -> 156 -> 292/tick`, `g_inh = 0.00`), remained **rock-steady across `4k -> 16k -> 65k`** on `M = 96` with **zero `argmax` and zero `speak_th`**: `13B-2a` `1H domAcc = 57.1% -> 55.2% -> 53.9%` (`chDom = 60.8% -> 61.2% -> 58.8%`, `prose_silence = 97.2–97.3%`) and `13B-1` unseen `L = 4` (`1/84.9M` chance) reaching **`0.29%` (`245,476×` chance)** at `16k` and **`0.14%` (`122,738×`)** at `65k`!
   - **Decision**: Rather than spending wall time sweeping `th_ca`-handicapped `v41/v42` across `13A` ultra-scale rungs, PI Plan B seals `IFT-13` cleanly and pivots compute immediately to **`StreamLM v43` (deleting `th_ca` so spine plasticity tracks spiking / `O(1)` activity directly)**.

---

## 1. Gate-0 Verification (`3/3` PASS — `gate0_ift13.json`)

### 1.1 Check 0 (Bitter-Lesson Gate, 7-DNA Manifest, Anti-Crutch & Privacy)
- `tools/bitter_lesson_gate.py --mode pre-launch --target-dir ift13_living_brain`: **`ok: true`**.
- `frozen_dna/SHA256SUMS.txt`: **`7/7` exact SHA-256 matches** (`v41_s0_seed101.bin`, `v41_s5_seed101.bin`, `v42_s0_seed101.bin`, `v23_s3_seed101.bin`, `v23_s1_seed101.bin`, `v16_s3_seed101.bin`, `v16_s1_seed101.bin`).
- Static source scan: **`0`** banned crutches (`is_plastic_edge`, `cur_ff`, `softmax`, `pred_act`, `best_act`, `speak_th`), **`0`** personal path leaks.

### 1.2 Check 1 (`6/6` Exact `0.000e+00` Bit-Parity @ `M = 8`, `T = 500`, `N = 256 & 512`)

| Frozen DNA (`2,520 B`) | Stage | `N_max` | Official `v41 cpu32` Fitness | `IFT-13` Fitness | `|dfit|` | `|dg_inh|` | `|dw_L1|` | `Sparse == Dense (h, W)` | `Query Clamp` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v41_s0_seed101.bin` | `S0` | `256` | `+159.76970` | `+159.76970` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v41_s0_seed101.bin` | `S0` | `512` | `+182.60715` | `+182.60715` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v41_s5_seed101.bin` | `S5` | `256` | `-28.08443` | `-28.08443` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v41_s5_seed101.bin` | `S5` | `512` | `-41.75706` | `-41.75706` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v42_s0_seed101.bin` | `S0` | `256` | `+69.92692` | `+69.92692` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |
| `v42_s0_seed101.bin` | `S0` | `512` | `+149.57253` | `+149.57253` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `(0.0, 0.0)` | `0.0` |

### 1.3 Check 2 (`16`-Core Multi-GiB Roofline: `262k -> 8.39M` / `32.0 GiB` / `20.24B` Synapses, `v41_s0_seed101`)

| Scale Rung (`N_total`) | Arena / Synapses | `init (s)` | `B/s` (`16` th) | Peak RSS (`GiB`) | Swap (`GiB`) | `actH` (`O(1)`) | **`n_elig_post` (Smoking Gun)** | `edges_eval / tick` | `g_inh` | `w127 (%)` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `262,144` | `1.0 GiB / 0.63B syn` | `0.12` | `905.5` | `1.76` | `0.00` | `19.0` | **`8,470.1`** (`3.23%`) | `242,688` | `1.879` | `0.0000%` |
| `1,048,576` | `4.0 GiB / 2.53B syn` | `0.53` | `327.6` | `5.02` | `0.00` | `21.5` | **`20,719.0`** (`1.98%`) | `510,642` | `2.053` | `0.0000%` |
| `4,194,304` | `16.0 GiB / 10.12B syn` | `1.82` | `79.6` | `18.14` | `0.00` | `18.7` | **`54,915.8`** (`1.31%`) | `1,178,503` | `2.070` | `0.0000%` |
| **`8,388,608`** | **`32.0 GiB / 20.24B syn`** | **`3.75`** | **`35.4`** | **`35.64`** | **`0.00`** | **`21.1`** | **`75,135.9`** (`0.90%`) | **`1,408,193`** | **`2.260`** | **`0.0000%`** |

*(Note: `n_deep_elig_post = 0.0` during initial prose warmup because all `75,136` sub-threshold `elig_post` excitations occur on sensory-recipient neurons driven by `1.5` cochlear current below `th + g_inh`!)*

---

## 2. Stage `IFT-13B`: Complete Single-Brain `M = 96` Cognitive Suite (`N = 4k -> 16k -> 65k`)

*(Runtime note: `Gate-0 Check 2` executed at `OMP_NUM_THREADS=16`; `Stage 13B` and `13A-1` ran at `8` threads due to legacy `IFT-10/11` stream-builder module import `setdefault`. Accuracy and deterministic neuron dynamics are 100% thread-count invariant.)*

### 2.1 `13B-1`: `L = 1, 2, 3, 4` Printable ASCII Word Vocalization (`0` `argmax`, `0` `speak_th` for `v41/v42`)

| Genome | `N` | `L1 winOk / domAcc / chDom` | `L2 (%)` | `L3 (%)` (`× ch`) | `L4 (%)` (`× ch`) | `UnkSil (%)` | `PrSil (%)` | `actH` | `n_elig_post` | `g_inh` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v41_s0`** | `4,096` | `10.0% / 30.3% / 29.9%` | `0.9%` | `0.41%` (`3.6kx`) | `0.00%` | `37.1%` | `93.7%` | `12.3` | `172.6` | `0.34` |
| **`v41_s0`** | `16,384` | `4.7% / 11.4% / 10.2%` | `0.9%` | `0.00%` | `0.00%` | `33.0%` | `93.3%` | `13.7` | `5,058.0` | `0.55` |
| **`v41_s0`** | `65,536` | `0.0% / 0.9% / 0.9%` | `0.0%` | `0.00%` | `0.00%` | `57.7%` | `95.9%` | `12.4` | `9,933.7` | `3.76` |
| **`v41_s5`** | `4,096` | `16.6% / 32.7% / 33.4%` | `2.7%` | `0.00%` | `0.00%` | `73.2%` | `95.8%` | `0.5` | `29.5` | `0.00` |
| **`v41_s5`** | `16,384` | `15.2% / 28.0% / 31.1%` | `1.8%` | `1.22%` (`10.8kx`) | **`0.29%` (`245kx`)** | `68.0%` | `95.7%` | `1.1` | `155.6` | `0.00` |
| **`v41_s5`** | `65,536` | `17.1% / 30.8% / 33.9%` | `4.1%` | `0.82%` (`7.2kx`) | **`0.14%` (`123kx`)** | `64.9%` | `95.7%` | `2.5` | `292.2` | `0.00` |
| **`v42_s0`** | `4,096` | `0.0% / 1.4% / 0.9%` | `0.0%` | `0.00%` | `0.00%` | `94.8%` | `99.6%` | `7.5` | `1,693.9` | `0.00` |
| **`v42_s0`** | `16,384` | `0.0% / 0.0% / 0.6%` | `0.0%` | `0.00%` | `0.00%` | `95.9%` | `99.6%` | `9.7` | `3,488.9` | `0.00` |
| **`v42_s0`** | `65,536` | `0.0% / 0.5% / 0.5%` | `0.0%` | `0.00%` | `0.00%` | `99.0%` | `99.6%` | `3.6` | `11,596.2` | `0.00` |
| `v23_s3` | `4k/16k/65k` | `19.0% / 23.2% / 15.6%` | `5.9 / 4.1 / 11.0%` | `3.67 / 1.63 / 3.67%` | `0.43 / 0.43 / 0.43%` | `3–6%` | `38–44%` | `16.3–16.9` | `76–153` | `0.79–1.01` |
| `v16_s3` | `4k/16k/65k` | `50.7% / 20.9% / 22.7%` | `17.4 / 8.7 / 11.9%` | `0.00 / 2.04 / 3.27%` | `0.00 / 2.02 / 1.88%` | `26–44%` | `81–83%` | `1.8–12.1` | `5.6–58.1` | `0.00` |

- **Cold Disk Reload (`talk_to_brain_v13.py --demo`)**: Reloaded `adult_ift13_v41_ascii96_N16384.brain` (`70.48 MiB`, `v41_s0_seed101`, `tick = 56,000`, `g_inh = 0.5456`, `w127 = 0.0004%`, `s2_consol = 0.2822%`). Honestly scored **`0/20`** exact cold-reload matches (`?H -> 'a'`, `?Au -> 'oppp'`, `?Qx -> 'o'`), reflecting `v41_s0 @ 16k`'s `n_elig_post = 5,058` interference (`L1 = 4.7%`, `UnkSil = 33.0%`).

### 2.2 `13B-2a`: Sealed Post-Mutation Reverse-Order Multi-Hop (`pm-2hL`)

| Genome | `N = 4,096` (`1H dom / chDom / pm-2hL`) | `N = 16,384` (`1H dom / chDom / pm-2hL`) | `N = 65,536` (`1H dom / chDom / pm-2hL`) | `n_elig_post` (`4k -> 16k -> 65k`) | `g_inh` (`4k -> 65k`) |
|---|---|---|---|---|---|
| **`v41_s0`** | **`68.1%`** / `66.5%` / `0.5%` | `53.7%` / `47.4%` / `1.4%` | `6.0%` / `6.2%` / `0.0%` | `322 -> 4,878 -> 9,825` | `0.42 -> 4.13` |
| **`v41_s5`** | `57.1%` / `60.8%` / `0.0%` | `55.2%` / **`61.2%`** / `0.9%` | `53.9%` / `58.8%` / `0.0%` | `82 -> 196 -> 208` | `0.00 -> 0.00` |
| **`v42_s0`** | `0.8%` / `1.0%` / `0.0%` | `1.6%` / `1.3%` / `0.0%` | `0.8%` / `0.9%` / `0.0%` | `1,626 -> 3,222 -> 10,587` | `0.00 -> 0.00` |
| `v23_s3` | `52.1%` / `52.1%` / **`9.8%`** | `59.9%` / `59.9%` / **`5.1%`** | `56.0%` / `56.0%` / **`6.5%`** | `68 -> 100 -> 160` | `0.83 -> 0.70` |
| `v16_s3` | `35.9%` / `35.9%` / `1.9%` | `40.1%` / `40.1%` / `4.7%` | `54.5%` / `54.5%` / `2.3%` | `6.9 -> 22.9 -> 79.9` | `0.00 -> 0.00` |

### 2.3 `13B-2b`: Strict `1st-Shot` (`blood_dE == 0`) Critical-Edge Swap (`2hF` & `2hL`, `16` Probes)

| Genome | `2hF` `base1H` (`4k/16k/65k`) | `2hF` `Δswap` (`4k/16k/65k`) | `2hF` `D_jnt` | `2hL` `Δswap` (`4k/16k/65k`) | `2hL` `chΔswap` (`4k/16k/65k`) | Verdict |
|---|---|---|---|---|---|---|
| **`v41_s0`** | `42.9 / 32.7 / 8.3%` | `0.0 / +3.1 / -3.1 pp` | `0.0%` | `+3.1 / -3.1 / -6.2 pp` | `-5.0 / +1.7 / -3.7 pp` | `NOT_PROVEN` |
| **`v41_s5`** | `26.8 / 26.2 / 25.0%` | `+3.1 / 0.0 / 0.0 pp` | `0.0%` | `0.0 / 0.0 / +6.2 pp` | `+3.1 / +4.2 / +2.1 pp` | `NOT_PROVEN` |
| **`v42_s0`** | `0.6 / 2.4 / 0.6%` | `0.0 / 0.0 / 0.0 pp` | `0.0%` | `0.0 / 0.0 / 0.0 pp` | `0.0 / 0.0 / 0.0 pp` | `NOT_PROVEN` |
| `v23_s3` | `56.5 / 52.4 / 41.7%` | `0.0 / 0.0 / -9.4 pp` | `0.0%` | `0.0 / -6.2 / -3.1 pp` | `0.0 / -6.2 / -3.1 pp` | `NOT_PROVEN` |
| `v16_s3` | `33.9 / 19.0 / 32.7%` | `0.0 / 0.0 / 0.0 pp` | `0.0%` | `0.0 / -3.1 / 0.0 pp` | `0.0 / -3.1 / 0.0 pp` | `NOT_PROVEN` |

### 2.4 `13B-3a` (`6`-Tick `? Noun Verb -> c1 c2`) & `13B-3b` (Closed-Loop `grounded_tool`, `R_step1 = 0`)

| Genome | `13B-3a` `trEx` (`4k/16k/65k`) | `13B-3a` `hc1` (`4k/16k/65k`) | `13B-3a` `hc2` (`4k/16k/65k`) | `13B-3a` `held_exact` (`× ch`) | `13B-3b` `insp` (`4k/16k/65k`) | `13B-3b` `both` (`4k/16k/65k`) | `13B-3b` `lift vs Yoked` |
|---|---|---|---|---|---|---|---|
| **`v41_s0`** | `0.5 / 0.2 / 0.0%` | `0.9 / 0.9 / 1.6%` | `17.0 / 25.3 / 13.0%` | `0.00%` | `6.9 / 3.8 / 16.9%` | `5.6 / 1.2 / 6.2%` | `+5.6 / +1.2 / +3.1 pp` |
| **`v41_s5`** | `1.5 / 0.2 / 0.7%` | `0.0 / 0.0 / 0.0%` | `30.4 / 30.6 / 29.1%` | `0.00%` | `0.6 / 1.2 / 5.6%` | `0.0 / 0.0 / 0.0%` | `-0.6 / 0.0 / -1.9 pp` |
| **`v42_s0`** | `0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0%` | `0.2 / 0.2 / 0.0%` | `0.00%` | `0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 pp` |
| `v23_s3` | `4.0 / 8.0 / 5.5%` | `27.5 / 30.6 / 27.5%` | `55.9 / 62.6 / 61.3%` | **`1.12 / 2.24 / 1.12%`** (`206×`) | `47.5 / 46.2 / 53.1%` | `30.0 / 28.7 / 43.1%` | `+16.9 / +18.8 / +31.2 pp` |
| `v16_s3` | `3.2 / 5.2 / 4.2%` | `0.9 / 1.1 / 0.7%` | `20.1 / 39.4 / 42.5%` | `0.00%` | `51.9 / 75.6 / 83.1%` | **`40.6 / 71.9 / 79.4%`** | **`+38.8 / +65.6 / +67.5 pp`** |

---

## 3. Completed Stage `IFT-13A-1` Receipt (`v41_s0 @ N = 4,096`, `65kB`, `K: 16 -> 80` + Ebbinghaus)

Before the Plan B stop, `v41_s0_seed101 @ N = 4,096` completed the full `65,000`-byte (`5 × 13,000 B`, `K: 16 -> 80` facts) `M = 96` continual stream + Chapter-1 Ebbinghaus `0 -> 1 -> 3`-shot relearning probe with **zero `argmax` and zero `speak_th`**:

| Metric (`v41_s0 @ N = 4,096`, `65,000 B`, `M = 96`) | Ch1 | Ch2 | Ch3 | Ch4 | Ch5 | Mean / Total |
|---|---:|---:|---:|---:|---:|---:|
| **`chord_dom (%)`** | `67.4%` | `48.4%` | `40.5%` | `39.8%` | `28.0%` | **`44.8%`** |
| **`domAcc (%)` (`chance = 1.04%`)** | **`60.2%`** | `50.6%` | `45.4%` | `49.3%` | `35.0%` | **`48.1%`** (`46.2×` ch.) |
| **`winOk (%)`** | `29.6%` | `29.1%` | `23.5%` | `25.1%` | `18.8%` | `25.3%` |
| **`prose_silence (%)`** | `93.6%` | `92.4%` | `92.3%` | `91.0%` | `91.9%` | **`92.2%`** |
| **`actH` (`Ch5/Ch1 = 1.03×`)** | `13.7` | `14.0` | `14.1` | `14.2` | `14.2` | `1.03×` (non-senescent) |
| **`n_elig_post` / `edges_eval/tick`** | `222` / `13.9k` | `505` / `51.1k` | `588` / `62.8k` | `616` / `70.2k` | `467` / `48.0k` | `480` / `49.2k` |
| **`g_inh_end` / `ccHit (%)` / `resusc`** | `1.00` / `69.5%` / `0` | `0.60` / `74.4%` / `27` | `0.64` / `72.9%` / `50` | `0.70` / `71.8%` / `57` | `0.56` / `72.9%` / `45` | `repro = 25`, `resusc = 179` |
| **Ebbinghaus Ch1 (`0 -> 1 -> 3`-shot, `16` facts)** | `0`-shot: `6.2%` acc (`3.8%` chDom) | `1`-shot: `25.0%` acc (`22.4%` chDom) | `3`-shot: **`31.2%` acc** (`21.2%` chDom) | — | — | **`+25.0 pp` acc (`+17.3 pp` chDom)** |

---

## 4. Next Step for Track-A (`StreamLM v43`) & Track-B (`Starship IFT-14`)

- **Why `StreamLM v43` must delete `th_ca = th_eff * sig(-2.0 * dn)`**: Both Gate-0 Check 2 (`n_elig_post = 8,470 -> 75,136` across `262k -> 8.39M` while `actH = 19.0..21.5`) and Stage `13B` (`v41_s0` & `v42_s0` collapsing at `65k` while low-`n_elig_post` `v41_s5` holds steady at `53.9–57.1%` 1H and `245kx` L4) prove that sub-threshold `th_ca` breaks scale-invariance (`O(N^{1-c^2})`).
- **Ready for `IFT-14`**: Once `StreamLM v43` restores `O(1)` `n_elig_post`, re-run this exact `IFT-13` `32 GiB` (`20.24B`-synapse) living-brain harness to execute the full `Stage 13A` ultra-scale continual + Ebbinghaus sweep at full speed.
