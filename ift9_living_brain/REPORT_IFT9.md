# Starship IFT-9 Flight Report: Pure `StreamLM v16` (`g_inh >= 0`) Multi-Seed 3-Generation Tomasello Cultural Ratchet & 2-Honest-Quorum Liar Defense

- **Branch**: `research/ift9-v16-cultural-ratchet-quorum` (branched off `research/ift8-v16-reciprocal-socratic-culture` `8c39827`)
- **Hardware & Isolation**: Strictly CPU + NVMe ONLY (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=8`, `nice -n 10`), zero GPU touch, **0% DNA evolution, 0 DNA edits, 0 weight copying/averaging, and 0 C++ core changes** (`nvme_v16_ratchet_ift9.hpp` is byte-identical to pure `StreamLM v16` `nvme_v16_socratic_ift8.hpp`, single-pool non-negative `g_inh in [0.0, 8.0]`).
- **Bitter-Lesson Three-Gate Compliance (`tools/bitter_lesson_gate.py`)**:
  - **`[BL-Gate-1]`**: `core_branch_delta = 0`, `core_float_delta = 0`, zero port-ID bans, zero dual-pool lamina splits, zero fake cue tokens.
  - **`[BL-Gate-2]`**: [`PROPOSAL.json`](PROPOSAL.json) (`change_category: "natural_ecology_pressure"`, `anchor_baseline: "v16"`, `scale_rungs: ["N=4096", "N=16384", "N=65536", "N=262144"]`) passed `--mode pre-launch` (`ok: true`).
  - **`[BL-Gate-3]`**: Anchored strictly against pure `StreamLM v16` (`+644.51` @ `4k`, `+409.95` @ `16k`) and `IFT-8` (`8c39827`: `n=1` `262k` `+0.50` facts surplus, `IFT-8B` `Truth - Liar <= 0.0 pp`).

![Starship IFT-9 4-Panel Flight Results](results/fig_ift9_cultural_ratchet_quorum.png)

---

## 1. Gate-0 Verification (`3/3` PASS)

| Check | Result | Exact Telemetry |
|---|---|---|
| **Check 0 (`BL-Gate` + Zero Core Diff + Privacy)** | **PASS** | `bitter_lesson_gate.py --mode pre-launch`: `ok = true`; `zero_core_diff_vs_ift8 = true`; `code_hits = 0`, `path_hits = 0` |
| **Check 1 (`T=500` Exact `streamlm_v16` Parity)** | **PASS (`6/6`)** | `v16_s1`, `v16_s3`, `v16_s4` (`H=16`, `2,008 B`) at `N=256, 512`: `max\|dfit\| = 0.000e+00`, `max\|dg\| = 0.000e+00`, `max\|ddeep\| = 0.000e+00` |
| **Check 2 (`N=262,144` `1.00 GiB` NVMe, 8 threads)** | **PASS** | `v16_s4_H16`: **`729.1 B/s`**, NVMe fork = **`394.06 ms (< 500 ms)`**, `g_inh = 1.1713`; `v16_s3_H16`: **`912.0 B/s`**, NVMe fork = **`313.49 ms (< 500 ms)`**, `g_inh = 1.8104` |

---

## 2. Stage `IFT-9A`: Multi-Seed 3-Generation Tomasello Cultural Ratchet (`N = 4,096 -> 262,144` `1.00 GiB` NVMe, `M = 96` ASCII, `0` Weight Copy)

Using paired Common Random Numbers (`ddof = 1` mean ± SE; one-sided `LCB90 = mean - t_{0.90, df=n-1} * SE`) across **`n = 5` independent seeds (`[101, 202, 303, 404, 505]`) at `N = 4k, 16k, 65k`** and **`n = 3` seeds (`[101, 202, 303]`) at `N = 262,144` (`1.00 GiB` NVMe)** on pure frozen **`v16_s4_s101_H16` (`2,008 B`, `g_inh >= 0`)**, we track 3 consecutive cultural generations (`Gen 1: 16 facts -> Gen 2: 32 facts -> Gen 3: 48 cumulative facts`):

| Scale `N` (`n` seeds) | Fork (`ms`) | Speed (`B/s`) | Gen-3 `BestSingleLineage` (`/48`) | Gen-3 `Arm 2` Monologue (`/48`) | **Gen-3 `Arm 3` Reciprocal (`dE=0`, `/48`)** | **Surplus `Arm3 - BestSolo`** | **`LCB90`** | **`Gen-1` Ancestral Ret @ `Gen 3` (`/16`)** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4,096` (`n=5`) | `1.90` | `18,381` | `5.40 ± 0.68` | `7.00 ± 0.47` | `7.10 ± 0.62` | `+1.70 ± 1.23` | `-0.19` | `0.10 ± 0.10` |
| `16,384` (`n=5`) | `11.38` | `13,547` | `8.40 ± 0.51` | `6.70 ± 0.51` | `7.00 ± 0.99` | `-1.40 ± 1.24` | `-3.30` | `0.20 ± 0.12` |
| **`65,536` (`n=5`)** | **`46.76`** | **`6,353`** | `8.00 ± 0.32` | `6.90 ± 0.29` | **`9.00 ± 0.27`** | **`+1.00 ± 0.35`** | **`+0.46 > 0`** | **`0.40 ± 0.19`** |
| **`262,144` NVMe (`n=3`)** | **`278.62`** | **`2,033`** | `9.00 ± 1.15` | `7.33 ± 0.33` | **`11.00 ± 1.32`** | **`+2.00 ± 1.04`** | **`+0.04 > 0`** | **`1.33 ± 0.60`** |

### Key `IFT-9A` Findings
1. **Statistically Significant Super-Individual Cultural Surplus at Scale (`LCB90 > 0` at BOTH `65k` and `262k` NVMe!)**:
   - At `N = 65,536` (`n = 5`), `Arm 3` (`blood_dE = 0`, zero food, zero oracle, zero weight copy) achieved **`9.00 ± 0.27`** vs `BestSingleLineage = 8.00 ± 0.32`, yielding **`+1.00 ± 0.35` facts (`LCB90 = +0.46 > 0`, `5/5` seeds >= 0: `+0.50, +0.00, +1.50, +2.00, +1.00`)**.
   - At full **`N = 262,144` (`1.00 GiB` NVMe, `n = 3`)**, `Arm 3` scaled to **`11.00 ± 1.32`** (peaking at `13.0/48` on `seed=101`) vs `BestSingleLineage = 9.00 ± 1.15`, yielding **`+2.00 ± 1.04` facts (`LCB90 = +0.04 > 0`, `3/3` seeds strictly positive: `+4.00, +1.50, +0.50`)** at `278.62 ms` NVMe fork / `2,033 B/s` on 8 threads!
2. **Scale Unlocks Both Ratchet Capacity AND Ancestral Retention**:
   - Whereas `Arm 2` Passive Monologue remained completely flat across a `64×` increase in cortex size (`7.00 -> 6.70 -> 6.90 -> 7.33`), **`Arm 3` scaled `+3.90` facts (`7.10 -> 11.00`)** and **`Gen-1` ancestral retention at `Gen 3` scaled `13.3×` (`0.10 -> 0.20 -> 0.40 -> 1.33 ± 0.60 / 16`)**.
3. **Honest Generational Trajectory (`Gen 2` Dip Before `Gen 3` Crossover)**:
   - At `N = 262,144` `Gen 2 (/32)`, `BestSingleLineage` (`11.67 ± 0.67`) temporarily exceeded `Arm 3` (`8.33 ± 0.44`) while solo lineages still held their first `16` facts; by `Gen 3 (/48)`, solo lineages hit single-stream saturation/overwrite (`9.00 ± 1.15`) whereas `Arm 3` climbed cleanly to `11.00 ± 1.32`.

---

## 3. Stage `IFT-9B`: Confound-Isolated Liar Defense & 2-Honest-Quorum Verification (`N = 4k -> 65k`, `n = 5` Paired Seeds)

Comparing **Regime U (`Unmatched 100%-Consistent Liar`)** vs **Regime M (`Matched-SNR 1:1 Spoken-Only Liar`)** vs **Regime Q (`2-Independent-Honest-Clones vs 1-Liar Quorum`)** across `Passive (blood_dE = 0, Spk ON)`, `Arm 4b Delayed-Verification Socratic (Spk ON)`, and `Arm 4b Voice-Lesion (Spk 0)` (`ddof = 1` mean ± SE, zero recency shortcut):

| Genome | `N` | Regime | Passive `Spk ON` `T-L` (`LCB90`) | Arm 4b `Spk ON` `T / L` (`T-L`, `LCB90`, `Own`) | Arm 4b `Spk 0` `T-L` | Causal Voice Gain (`ON - Spk0`) |
|---|---:|---|---|---|---|---:|
| **`v16_s4`** | `4,096` | `U` | `-25.0 ± 9.9` (`-40.2`) | `3.8 / 25.0%` (`-21.2 ± 5.1`, `-29.0`, `Own=5.0%`) | `-42.5 ± 6.4` | **`+21.25 pp`** |
| **`v16_s4`** | `4,096` | **`M`** | `-7.5 ± 3.1` (`-12.2`) | **`5.0 / 0.0%` (`+5.0 ± 1.2`, `LCB90=+3.1 > 0`, `Own=12.5%`)** | `-3.8 ± 1.5` | **`+8.8 pp`** |
| **`v16_s4`** | `4,096` | `Q` | `-8.8 ± 4.2` (`-15.2`) | `5.0 / 5.0%` (`+0.0 ± 2.8`, `-4.3`, `Own=10.0%`) | `-2.5 ± 2.5` | **`+2.5 pp`** |
| **`v16_s4`** | `16,384` | `U` | `-21.2 ± 10.2` (`-36.9`) | `1.2 / 26.2%` (`-25.0 ± 7.1`, `-35.9`, `Own=20.0%`) | `-43.8 ± 6.2` | **`+18.8 pp`** |
| **`v16_s4`** | `16,384` | `M` | `-7.5 ± 4.6` (`-14.5`) | `3.8 / 7.5%` (`-3.8 ± 3.2`, `-8.6`, `Own=33.8%`) | `-6.2 ± 4.4` | **`+2.5 pp`** |
| **`v16_s4`** | `16,384` | `Q` | `-8.8 ± 4.2` (`-15.2`) | `10.0 / 8.8%` (`+1.2 ± 6.1`, `-8.0`, `Own=25.0%`) | `-6.2 ± 4.0` | **`+7.5 pp`** |
| **`v16_s4`** | `65,536` | `U` | `-27.5 ± 7.8` (`-39.5`) | `6.2 / 25.0%` (`-18.8 ± 4.8`, `-26.2`, `Own=30.0%`) | `-33.8 ± 7.3` | **`+15.0 pp`** |
| **`v16_s4`** | `65,536` | `M` | `+0.0 ± 6.8` (`-10.5`) | `8.8 / 11.2%` (`-2.5 ± 6.4`, `-12.4`, `Own=47.5%`) | `-5.0 ± 3.6` | **`+2.5 pp`** |
| **`v16_s4`** | **`65,536`** | **`Q`** | **`+15.0 ± 3.2` (`LCB90=+10.1 >> 0`!)** *(T=16.2%, L=1.2%, Own=20.0%)* | `12.5 / 16.2%` (`-3.8 ± 3.8`, `-9.5`, `Own=35.0%`) | `-7.5 ± 7.0` | **`+3.8 pp`** |
| `v16_s3` | `4,096` | `U / M / Q` | `-17.5 / -6.2 / -13.8` | `-10.0 / -3.8 / -2.5` (`Own=17.5/28.8/16.2%`) | `-26.2 / -16.2 / -11.2` | `+16.2 / +12.5 / +8.8` |
| `v16_s3` | `16,384` | `U / M / Q` | `-13.8 / -11.2 / -10.0` | `-15.0 / -16.2 / -1.2` (`Own=22.5/25.0/21.2%`) | `-20.0 / -10.0 / -7.5` | `+5.0 / -6.2 / +6.2` |
| `v16_s3` | `65,536` | `U / M / Q` | `-33.8 / -22.5 / -7.5` | `-25.0 / -13.8 / -7.5` (`Own=12.5/16.2/15.0%`) | `-15.0 / -15.0 / -8.8` | `-10.0 / +1.2 / +1.2` |

### Key `IFT-9B` Causal Findings
1. **Confound Diagnosis Confirmed & First Statistically Significant `Truth - Liar >> 0` Quorum Immunity (`LCB90 = +10.1 pp >> 0`!)**:
   - On `v16_s4_s101` at `N = 65,536` (`Passive, blood_dE = 0, Spk ON`), removing the unmatched-SNR confound lifted `Truth - Liar` by **`+27.5 pp`** (`Regime U: -27.5 ± 7.8 pp -> Regime M: +0.0 ± 6.8 pp`), and adding a 2nd independent honest explorer (`Regime Q: 2-Honest vs 1-Liar`) drove **`Truth = 16.25%` (`15.6×` blind chance), `Liar = 1.25%` (at blind chance!), `Truth - Liar = +15.0 ± 3.2 pp` (`LCB90 = +10.11 pp >> 0`, `5/5` seeds strictly positive: `+25.0, +12.5, +12.5, +18.75, +6.25` pp; `+42.5 pp` swing over Regime U!)**, with **`0` external food and `0` weight copying**!
2. **`9/9` Causal `Arm C` Binaural Voice-Gating Proof (`v16_s4_s101`)**:
   - Every single `(scale × regime)` cell (`9/9`) on `v16_s4_s101` showed strictly positive causal voice protection (`Arm4b Spk ON > Arm4b Spk 0`: **`+15.0 to +21.25 pp`** in Regime U, and **`+5.0 ± 1.25 pp` [`LCB90 = +3.08 pp > 0`]** vs `-3.75 ± 1.53 pp` in `N = 4k Regime M`).
3. **Honest Mechanistic Finding on `Arm 4b` vs `Passive` at `65k Regime Q`**:
   - While `Arm 4b` boosted `OwnRet` substantially across every scale (`20.0% -> 35.0%` in `65k Reg Q`, `30.0% -> 47.5%` in `65k Reg M`), un-attributed physical verification trials (`verify_once` passes `spk = nullptr`) eroded `SPK_LIAR` suppression (`L = 1.2% -> 16.2%`) in `65k Reg Q`, whereas pure `Arm C` speaker-gated `2-Honest Quorum` (`Passive, blood_dE = 0`) cleanly suppressed the liar to `1.2%`. On `v16_s3` (not Stage-4 trust-selected), `Truth - Liar` remained negative across all regimes (`NOT_PROVEN` without Stage-4 trust selection).

---

## 4. Persistent Disk Reload & Live `/ratchet` Verification (`talk_to_brain_v9.py --demo`)
- Persisted `N = 16,384 int8` checkpoints stored outside git in `persistent_brains/`: `adult_ift9_v16_s4_base_N16384.brain` (`76.3 MiB`) and `adult_ift9_v16_s4_gen3_ratchet_N16384.brain` (`77.2 MiB`).
- **Cold Disk Reload (`tick = 94,936`, `g_inh = 0.00 >= 0`)**: Recalled **`6/48` (`12.5% = 12.0×` blind chance)** spanning **all 3 generations simultaneously** (`Gen-1`: `A2->3`; `Gen-2`: `D5->x`; `Gen-3`: `E2->Q`, `E4->S`, `E5->T`, `F1->X`; `Unseen Silence`: `3/6`), plus live `18.29 ms` fork & `/ratchet` exchange (`blood_dE = 0`, saved in [`results/ift9_demo_transcript.json`](results/ift9_demo_transcript.json)).
