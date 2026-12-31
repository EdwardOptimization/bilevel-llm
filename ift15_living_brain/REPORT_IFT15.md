# Starship IFT-15 Flight Test Report: `1-Byte/Synapse` (`40.48B` Nominal Weight Slots, `64.0 GiB` PCIe 5.0 NVMe) & `O(f_surf·N + active)` Lazy-Soma Living-Brain Exam

**Date**: 2026-12-31  
**Branch**: `research/ift15-v53-1byte-oactive-40b-full-exam`  
**Compute Envelope**: Local CPU-only (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=16`, 16 AVX-512 physical cores, `62 GiB` physical RAM, `64.0 GiB` PCIe 5.0 NVMe backing for `N = 16,777,216`, **`0.00 GiB` swap** across every single run).  
**Governance**: Zero DNA evolution, zero DNA edits (`10/10` SHA-256 locked `.bin` checkpoints), `[BL-Gate-1/2/3/4]` PASS (`tools/bitter_lesson_gate.py --mode pre-launch --target-dir ift15_living_brain` -> `ok: true`), `0` banned crutches, `0` personal path leaks, `ZERO` early stop (`9,371.0 s` main flight exam + `662.5 s` Pit-Stop Red-Team Audit Addendum).  
**Artifacts**:
- `ift15_living_brain/results/gate0_ift15.json` (`4/4` PASS: Check 0, Check 1 `18/18` bit-parity, adversarial Check 1b, Check 2 `16.78M` roofline)
- `ift15_living_brain/results/summary_ift15_flight_test.json` (all Stage `15B`, `15A-1`, `15A-2`, `15A-Ebbinghaus-Frozen`, and cold-reload demo records)
- `ift15_living_brain/results/ift15_demo_transcript.json` (cold disk reload + live `/teach` transcript)

---

## 1. Executive Verdict: Proven Gains vs. `NOT_PROVEN` / Falsified Claims

### What Is **PROVEN** in IFT-15
1. **Exact Multi-Mode Engine Parity (`18/18` `0.000e+00`) & Adversarial Deep-Boundary Fix (`Check 1b`, `0.00e+00`)**:
   - `DenseParityBrain15` reproduces official `cpu32` references for `StreamLM v53` (`×9`, incl. `mitosis=64`), `v52` (`×2`), `v61` (`×5`, incl. `mitosis=64`), and `v50` (`×2`) to **`0.000e+00`** on fitness, `g_inh`, weight L1 delta, sparse-vs-dense parity, and `query_motor_clamp = 0.0`.
   - Following an independent Pit-Stop Red-Team Audit, a reachable boundary-to-deep `sens_w_q` omission in `MODE_V61` `lazy_soma` was fixed via per-64-block `block_has_sens_w` + `deep_sens_blocks` tracking and verified to **`0.00e+00` error** on awake deep blocks, sleeping deep blocks, and organic `L_phi` boundary plasticity growth onto deep `!sens_rec` neurons (`Check 1b`).
2. **True `1-Byte/Synapse` Memory Elimination & `40.48 Billion` Nominal Page Weight Slots (`N = 16,777,216`, `0.00 GiB` Swap)**:
   - Dropping `sens_s2_q` and the per-edge `s2_q` byte in `v52/v53/v61` saves **`-1.20 GiB` RSS at `8.39M`** (`35.07 GiB` vs `36.27 GiB` for `v50`) and enables stable execution at **`N = 16,777,216` neurons** backed by a `64.0 GiB` `MAP_SHARED` PCIe 5.0 NVMe page arena (`MADV_SEQUENTIAL` init -> `MADV_RANDOM` runtime -> auto-`unlink` on release) with **`0.00 GiB` Linux swap** and **`0` resuscitations**.
   - **Exact Storage Accounting**: Each `4,096 B` `NVMePageIFT15<96>` page holds `2,413` `int8` nominal weight slots (`104` boundary motor + `30 × 64 = 1,920` cortical tiles + `389` dynamic growth-cone slots), giving **`40.483 Billion` nominal page weight slots** (`1.6975 B/nominal slot` including page metadata/indices) plus a **`2.375 GiB`** dense boundary matrix `sens_w_q` (`152 × 16,777,216` bytes) at `N = 16.78M`.
3. **Single-Pass `L_phi` + Depolarization-Only Spine-Ca (`v53`) Throughput & Top-Founder Stability vs `v52` and `v50`**:
   - At `N = 8,388,608` (`15A-25k`), `v53_s1_101` achieves **`94.19% domAcc / 82.67% winOk`** (`repro=141, resusc=0, 72.2 B/s, -45%` plastic edges/tick vs `v50`), beating `v52_s1_101` (`62.28% domAcc / 51.96% winOk`, `+31.91 pp domAcc / +30.71 pp winOk`) and maintaining **`93.14% domAcc / 83.67% winOk`** (`repro=141, resusc=0, 30.4 B/s, 51.54 GiB RSS, 0.00 GiB swap`) at **`N = 16,777,216`**.
4. **Approximate `O(f_surf·N + active)` Fast Backend (`MODE_V61` `lazy_soma`)**:
   - Exploiting `v61`'s `0× blood_dE/blood_E` somatic equilibrium (`u* = [-0.1641, -0.0992, +0.1561, +0.1429]`, `margin = -0.8372`, `>116σ` below threshold), 64-neuron block AVX-512 lazy evaluation achieves **`1.90×–2.70×` speedup** on the 50%-silence Gate-0 roofline (`99.23%–99.59%` Case-A soma skip) and **`1.18×` actual flight speedup** on the prose-heavy `15A-25k @ 8.39M` workload (`91.7` vs `77.8 B/s`, `26.5%` total soma skip, `62.49% vs 62.95% domAcc`, `40.68% vs 39.27% winOk`), reaching **`40.4 B/s`** at `16.78M` (`41.19 GiB` RSS, `0.00 GiB` swap, `63.25% domAcc / 40.61% winOk`).
   - **Important Qualification**: `lazy_soma` is an **approximate `O(f_surf·N + active)` fast backend**, not an exact bit-identical surrogate: Case B still sweeps the contiguous superficial block (`f_surf ≈ 75.2%` of cortex), Case A suppresses resting thermal noise variance (`eps = 0` on silent quiescent blocks), and superficial/deep block grouping permutes cortical index locality. **Dense execution remains the exact scientific reference.**
5. **Genuine Non-Plastic Frozen 1-Shot Ebbinghaus Savings on `seed202` Genomes (`15A-Ebbinghaus-Frozen`)**:
   - With `plasticity_on=False`, `blood_dE=0`, zero reward/toxin feedback, fast state restored between branches, and mechanically verified **`frozen_weight_edits == 0`**, `v53_s1_202 @ 1.05M` improves **`50.0% -> 100.0% domAcc`** (**`25.0% -> 93.8% winOk`**) after a single study-only pass, and `v61_s1_202 @ 1.05M` improves **`75.0% -> 100.0% domAcc`** (**`50.0% -> 93.8% winOk`**). `v53_s1_101 @ 1.05M` also demonstrates genuine `0-shot` frozen retention (**`93.8% domAcc / 68.8% winOk`** after 4 intervening chapters).
6. **Closed-Loop Grounded Tool Agency (`15B-3b`) on Select `v53` Founders**:
   - `v53_s5_101` (`+73.1 pp` agency lift @ `65k`), `v53_s1_303` (`+62.5 pp`), and `v53_s1_101` (`+43.1 pp`) substantially outperform `v50_s1_202` (`+0.6 pp`) and `v52_s1_101` (`+3.1 pp`), though `v53_s1_202` fails (`+0.0 pp`) and `v16_s3` still leads at `+78.1 pp`.

### What Is **`NOT_PROVEN`** or **FALSIFIED** in IFT-15
1. **Central Scientific Conjecture (*"fewer experiences to learn unfamiliar regularities when scaled"*) — `NOT_PROVEN`**:
   - Across all three unfiltered `v53` `S1` founders (`{101, 202, 303}`), **mean `domAcc` drops from `78.57 ± 15.27% @ 65k` to `63.07 ± 45.33% @ 8.39M`** (`winOk: 63.92% -> 47.32%`) because `v53_s1_303` suffers catastrophic scale collapse (`64.88% @ 65k -> 13.69% @ 1.05M -> 11.35% @ 4.19M -> 11.06% @ 8.39M`). Even on the strongest single founder (`v53_s1_101`), scaling `256×` from `65k` to `16.78M` preserves accuracy (`95.04% -> 93.14%`) rather than demonstrating fewer-shot sample efficiency gains.
2. **Strict `winOk` Superiority of `v53` Over `v50` on Matched Founder `seed202` — `NOT_PROVEN`**:
   - On the directly comparable `seed202 @ 8.39M` (`15A-25k`), `v53_s1_202` wins on `domAcc` (`83.96%` vs `73.56%`, `+10.40 pp`) and `chordDom` (`79.94%` vs `75.12%`), **but `v50_s1_202` beats `v53_s1_202` on stricter `winOk` (`56.57%` vs `51.89%`, `-4.68 pp`)**, reflecting broader motor chord dispersion in `v53_s1_202`.
3. **Interactive Ebbinghaus Unconfoundedness — FALSIFIED on `v53_s1_101`**:
   - On `v53_s1_101 @ 1.05M`, the interactive Ebbinghaus probe (`plasticity=True` + quiz reward) rises `93.8% -> 100.0% -> 100.0%`, **but under frozen non-plastic evaluation (`edits=0`), `1->3-shot` study-only passes degrade performance (`93.8% -> 93.8% -> 75.0% domAcc`, `68.8% -> 25.0% -> 43.8% winOk`)**, proving that interactive `1->3-shot` recovery in `v53_s1_101` was confounded by test-time reward plasticity.
4. **Pure-Cochlear (`clamp = 0`) Learning (`15B-1b`) — `NOT_PROVEN` (`0.0%` on `10/10` Genomes)**:
   - Removing the `demo_idx` vocal rehearsal clamp drops every single genome (all `v53`, `v52`, `v61`, `v50`, `v16`) to **`0.0%`** on both `4char-L1` and `K16-1H`.
5. **Multi-Hop Reasoning (`15B-2a` `pm-2hL` & `15B-2b` Strict `1st-Shot` Swap) — `NOT_PROVEN`**:
   - `pm-2hL = 0.0%` across all `v53/v61/v50` runs (`0.9%` max on `v52_s1_101`); strict `1st-shot` (`blood_dE == 0`) critical-edge swap yields `dSwap = +0.0 pp` and `D_joint = 0.0%` across all 4 modes (`2hF, 2hL, 3hF, 3hL`) and all 10 genomes.
6. **6-Tick Compositional 2-Factor Working Memory (`15B-3a`) — `NOT_PROVEN`**:
   - Depolarization-only spine-Ca did **not** restore `hc1` (`0.0%` across `v53`, `v52`, `v61`, `v50`; `held_exact = 0.00%`). Genomes read out the immediate Verb (`hc2` up to `94.2%` on `v53_s1_303` and `68.5%` on `v53_s1_101`) but cannot maintain the earlier Noun across 6 ticks.
7. **Multi-Character `L = 3, 4` Unseen Word Vocalization (`15B-1`) — `NOT_PROVEN`**:
   - `L4 <= 0.72%` (`v53_s1_202`) and `L3 <= 5.71%` (`v53_s1_303 @ 65k`). Cold-reload probes confirm `v53_s1_101` & `v53_s5_101` mostly vocalize 1-character prefixes (`Au->Gl`, `H2O->Auua/Aquu`, `Pb->Leaa`) while live `/teach` succeeds `3/4` on 1-character associations.

---

## 2. Gate-0 Verification (`4/4` PASS) & Exact Roofline (`N = 262k -> 16.78M`)

- **Check 0**: `bitter_lesson_gate.py --mode pre-launch --target-dir ift15_living_brain` -> `ok: true`; `10/10` `SHA256SUMS.txt` match; `0` banned crutches; `0` personal path leaks.
- **Check 1 (`18/18` Bit-Parity @ `M = 8`, `T = 500`)**: `max|dfit| = 0.000e+00`, `max|dg_inh| = 0.000e+00`, `max|dw_L1| = 0.000e+00`, `sparse == dense = (0.0e+00, 0.0e+00, 0.0e+00)`, `max_query_clamp = 0.0` (including `mitosis = 64` on both `v53_s1_seed101` and `v61_s1_seed202`).
- **Check 1b (Adversarial Lazy Deep-Block `sens_w_q` Regression Test @ `N = 4,096`, `MODE_V61`)**:
  - Awake deep block (injected `sens_w_q = +127`): `cur_dense = 6.6761`, `cur_lazy = 6.6761` (**`err = 0.00e+00`**), `h_dense = 1.0000`, `h_lazy = 1.0000`.
  - Sleeping deep block (injected `sens_w_q = +127`): `cur_dense = 6.6761`, `cur_lazy = 6.6761` (**`err = 0.00e+00`**), `h_dense = 1.0000`, `h_lazy = 1.0000`.
  - Organic `L_phi` plasticity growth onto deep `!sens_rec` neuron (`max_wq = 79`, `block_has_sens_w = 1` auto-flagged), relaxed 25 quiet ticks, then probed with `'B'`: `sens_only = -4.04846`, `cur_dense = -4.04845`, `cur_lazy = -4.04845` (**`err = 0.00e+00`**).

### Check 2: 16-Core Multi-GiB Roofline (`T = 300`, 50% Prose / 50% Silence Microbenchmark)

| Genome / Backend | `N = 262k` (`1 GiB`) | `N = 1.05M` (`4 GiB`) | `N = 4.19M` (`16 GiB`) | `N = 8.39M` (`32 GiB`, `20.24B` slots) | `N = 16.78M` (`64 GiB` NVMe, `40.48B` slots) | `Case-A` Skip (`16.78M`) | Swap (`16.78M`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v53_s1_seed101` (1B/syn, dense) | `2,070.2 B/s` | `663.5 B/s` | `170.9 B/s` | `68.4 B/s` (`34.49G`) | `23.9 B/s` (`50.49G`) | `0.00%` | `0.00 GiB` |
| `v61_s1_seed202` (1B/syn, dense) | `2,501.5 B/s` | `711.4 B/s` | `176.7 B/s` | `72.1 B/s` (`34.55G`) | `29.9 B/s` (`49.34G`) | `0.00%` | `0.00 GiB` |
| **`v61_s1_seed202` (`lazy_soma`)** | **`3,663.0 B/s` (`1.46×`)** | **`1,297.9 B/s` (`1.82×`)** | **`381.1 B/s` (`2.16×`)** | **`177.3 B/s` (`2.46×`, `34.56G`)** | **`56.9 B/s` (`1.90×`, `49.41G`)** | **`99.59%` (`63.6%` tot)** | **`0.00 GiB`** |
| `v50_s1_seed202` (2B/syn, dense) | `2,184.3 B/s` | `668.8 B/s` | `174.7 B/s` | `73.4 B/s` (`35.75G`) | *N/A (`>64 GiB` w/ S2)* | `0.00%` | `0.00 GiB` |

*(Note: On the initial pre-addendum Gate-0 run before `Check 1b`, `v61_lazy` measured `69.0 B/s` vs `25.6 B/s` dense [`2.70×`] at `16.78M`; on the post-`Check 1b` Gate-0 re-run above, `v61_lazy` measured `56.9 B/s` vs `29.9 B/s` dense [`1.90×`] at `16.78M` and `177.3 B/s` vs `72.1 B/s` [`2.46×`] at `8.39M`, with `0.0%` dynamics drift: `actH = 17.1 vs 17.2`, `n_ep = 14.8 vs 14.8`, `edg = 328.1 vs 327.6/t`.)*

---

## 3. Physiological Comparability Disclosure (`v50+` Unified vs. Legacy `v16` Anchor)

Per `[BL-Gate-3]` and audit transparency standards, `v16_s3` is evaluated under its authentic native legacy physics rather than altered equations. Direct numeric comparisons between `v50+` (`v50/v52/v53/v61`) and `v16_s3` MUST account for these exact structural differences:

| Physiological Parameter | `v50 / v52 / v53 / v61` (Unified Chord) | `v16_s3` (Locked Clean Anchor) |
|---|---|---|
| Basal metabolic tax `C_basal` | `0.064` / tick | `0.052` / tick |
| Listening rehearsal clamp (`demo_idx`) | `1.5` (on `OFF_PHON + demo`) | `1.0` (on `OFF_PHON + demo`) |
| Vocal readout & settlement | Continuous motor chord (`domAcc`: dominant wire `>= 0.10`; stricter `winOk`: full chord integrity & dominance) | Single-port first-hit threshold (`legacy_th`; `domAcc == winOk == chordDom`) |
| ATP denominator | `N_total` (`c_hid_maint > 0`) | `64` (`c_hid_maint = 0` legacy scaling) |
| Metabolic resuscitations (`15A-25k`) | **`0`** across all `v50+` genomes up to `16.78M` | **`14–22`** resuscitations per run (`65k -> 8.39M`) |

---

## 4. Stage `IFT-15A-2`: Ultra-Scale Continual (`25,000 B`, `K: 16 -> 80`, `seed = 20261402`) Through `40.48 Billion` Nominal Weight Slots

### 4.1 Unfiltered 3-Founder `StreamLM v53 S1` Curve (`65k -> 8.39M`) — Complete Founder Retention

| Scale `N` | `v53_s1_101` (`domAcc / winOk`) | `v53_s1_202` (`domAcc / winOk`) | `v53_s1_303` (`domAcc / winOk`) | **Unfiltered 3-Founder Mean ± SD (`domAcc`)** | **Unfiltered 3-Founder Mean ± SD (`winOk`)** |
|---:|---:|---:|---:|---:|---:|
| `65,536` | `95.04% / 82.35%` | `75.78% / 52.66%` | `64.88% / 56.74%` | **`78.57 ± 15.27%`** | **`63.92 ± 16.09%`** |
| `262,144` | `94.45% / 81.89%` | `79.34% / 55.96%` | `54.02% / 46.54%` | **`75.94 ± 20.43%`** | **`61.46 ± 18.31%`** |
| `1,048,576` | `95.78% / 84.75%` | `83.19% / 55.54%` | `13.69% / 9.26%` | **`64.22 ± 44.21%`** | **`49.85 ± 38.07%`** |
| `4,194,304` | `93.74% / 81.90%` | `81.77% / 54.07%` | `11.35% / 7.29%` | **`62.29 ± 44.52%`** | **`47.75 ± 37.70%`** |
| **`8,388,608`** | **`94.19% / 82.67%`** | **`83.96% / 51.89%`** | **`11.06% / 7.41%`** | **`63.07 ± 45.33%`** | **`47.32 ± 37.84%`** |

> **Diagnosis of `v53_s1_303` Scale Collapse**: At `65k` and `262k`, `v53_s1_303` exhibits extreme late-chapter cortical quieting (`actH: 10.8 -> 0.1`, `n_ep = 5.5`), yet by `1.05M–8.39M` its `n_ep` jumps to `27.9–30.8` while prose silence saturates at `99.2%` and motor firing nearly extinguishes (`domAcc = 11.06%`, `repro = 0`). Thus `v53` did **not** eliminate `v50`'s founder-dependent scale fragility; it widened the separation between top founders (`94.2%`, `84.0%`) and collapsed founders (`11.1%`).

### 4.2 Full Head-to-Head Comparison at `N = 8,388,608` (`20.24B` Slots, RAM) & `N = 16,777,216` (`40.48B` Slots, `64 GiB` NVMe)

| Model / Backend | `N` | `domAcc` | **`winOk`** | `chordDom` | `Ch5 domAcc` | `prSil` | `repro / resusc` | `n_ep` | `skip%` | `B/s` | `RSS / Swap` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v53_s1_101`** (1B/syn) | `8,388,608` | **`94.19%`** | **`82.67%`** | **`88.16%`** | `96.7%` | `93.0%` | `141 / 0` | `46.4` | `0.0%` | `72.2` | `35.07G / 0.00` |
| `v53_s1_202` (1B/syn) | `8,388,608` | `83.96%` | `51.89%` | `79.94%` | `81.5%` | `92.3%` | `89 / 0` | `48.6` | `0.0%` | `61.5` | `35.07G / 0.00` |
| `v53_s1_303` (1B/syn) | `8,388,608` | `11.06%` | `7.41%` | `12.23%` | `11.9%` | `99.2%` | `0 / 0` | `30.8` | `0.0%` | `60.4` | `34.44G / 0.00` |
| `v53_s5_101` (1B/syn) | `8,388,608` | `61.06%` | `41.77%` | `65.11%` | `70.2%` | `93.5%` | `67 / 0` | `33.3` | `0.0%` | `65.7` | `35.07G / 0.00` |
| `v52_s1_101` (1B/syn, 2-pass) | `8,388,608` | `62.28%` | `51.96%` | `56.55%` | `55.6%` | `93.1%` | `74 / 0` | `47.0` | `0.0%` | `73.5` | `35.09G / 0.00` |
| `v61_s1_202` (dense ref) | `8,388,608` | `62.95%` | `39.27%` | `68.23%` | `71.5%` | `95.1%` | `61 / 0` | `19.6` | `0.0%` | `77.8` | `35.09G / 0.00` |
| `v61_s1_202` (`lazy_soma`) | `8,388,608` | `62.49%` | `40.68%` | `66.47%` | `74.2%` | `95.2%` | `62 / 0` | `19.6` | `26.5%` | **`91.7` (`1.18×`)** | `35.09G / 0.00` |
| `v50_s1_202` (`IFT-14`, 2B/syn) | `8,388,608` | `73.56%` | `56.57%` | `75.12%` | `76.2%` | `95.4%` | `80 / 0` | `63.6` | `0.0%` | `59.0` | `36.27G / 0.00` |
| `v16_s3` (locked anchor) | `8,388,608` | `36.33%` | `36.33%` | `36.33%` | `17.9%` | `83.2%` | `18 / 22` | `9,696.5` | `0.0%` | `64.2` | `38.74G / 0.00` |
| **`v53_s1_101` (`40.48B` NVMe)** | **`16,777,216`** | **`93.14%`** | **`83.67%`** | **`87.95%`** | **`93.4%`** | **`93.0%`** | **`141 / 0`** | **`46.8`** | `0.0%` | `30.4` | **`51.54G / 0.00`** |
| **`v61_s1_202` (`lazy`, `40.48B`)** | **`16,777,216`** | **`63.25%`** | **`40.61%`** | **`65.52%`** | **`76.2%`** | **`95.3%`** | **`64 / 0`** | **`19.8`** | **`26.8%`** | **`40.4`** | **`41.19G / 0.00`** |

- **Why `lazy_soma` achieves `1.18×` on `15A-25k` vs `1.90×–2.70×` on Gate-0 Check 2**: In `15A-25k`, continuous prose + query/fact bytes drive nonzero boundary spikes on `~73%` of ticks (Case B sweeps `f_surf = 75.2%` of cortex), leaving `~27%` quiet/response ticks (Case A) where `>99%` of cortex is skipped (`26.5%–26.8%` overall soma skip -> `1.18×` wall-clock gain at `8.39M`, plus `-10.35 GiB` lower working-set RSS at `16.78M` vs `v53` dense because sleeping deep blocks avoid dirtying NVMe/DRAM cache lines).

---

## 5. Stage `IFT-15A-1` (`65,000 B`, `K: 16 -> 80`, `seed = 20261401`) & Frozen Non-Plastic Ebbinghaus Control (`15A-Ebbinghaus-Frozen`)

### 5.1 Long `65,000 B` Continual Scaling (`N = 4k -> 1.05M`, `domAcc / winOk`)

| Model | `N = 4,096` | `N = 16,384` | `N = 65,536` | `N = 262,144` | `N = 1,048,576` | `repro / resusc` (`max N`) |
|---|---:|---:|---:|---:|---:|---:|
| **`v53_s1_101`** | `90.28% / 75.88%` | `94.78% / 82.15%` | `96.21% / 87.31%` | `96.22% / 88.81%` | **`96.43% / 88.34%`** | `423 / 0` |
| `v53_s1_202` | `64.73% / 40.21%` | `66.08% / 45.33%` | `68.88% / 48.18%` | `70.81% / 49.00%` | *—* | `226 / 0` |
| `v53_s1_303` | `71.65% / 69.26%` | `69.17% / 67.49%` | `68.44% / 65.88%` | `68.15% / 64.80%` | *—* | `285 / 0` |
| **Unfiltered `v53_s1` 3-Seed Mean ± SD** | `75.55±13.22% / 61.79±18.97%` | `76.68±15.75% / 64.99±18.54%` | `77.84±15.91% / 67.12±19.59%` | `78.39±15.49% / 67.54±20.04%` | *—* | *—* |
| `v53_s5_101` | `56.04% / 26.41%` | `87.44% / 62.19%` | `91.83% / 79.64%` | `90.32% / 78.52%` | `84.58% / 73.47%` | `337 / 0` |
| `v52_s1_101` | `84.90% / 64.69%` | `79.07% / 63.74%` | `75.02% / 61.89%` | `68.80% / 55.64%` | `58.52% / 48.56%` | `192 / 0` |
| `v61_s1_202` (dense) | `75.53% / 38.19%` | `74.59% / 49.15%` | `74.14% / 50.78%` | `75.98% / 51.53%` | `73.51% / 50.27%` | `225 / 0` |
| `v61_s1_202` (`lazy_soma`) | `74.61% / 38.42%` | `73.55% / 49.58%` | `75.30% / 51.30%` | `75.75% / 50.40%` | `73.52% / 49.29%` | `220 / 0` |
| `v50_s1_202` (`IFT-14`) | `57.21% / 29.19%` | `63.31% / 40.61%` | `72.05% / 49.82%` | `73.29% / 53.23%` | `71.90% / 52.33%` | `217 / 0` |
| `v16_s3` (anchor) | `47.17% / 47.17%` | `44.89% / 44.89%` | `47.00% / 47.00%` | `47.73% / 47.73%` | `51.34% / 51.34%` | `116 / 16` |

### 5.2 Interactive vs. Frozen Non-Plastic Forked Ebbinghaus Control (`15A-Ebbinghaus-Frozen`, `25kB`, `edits == 0`)

| Model | `N` | **FROZEN `domAcc` (`0->1->3`)** | **FROZEN `winOk` (`0->1->3`)** | Interactive `domAcc` (`0->1->3`) | Frozen Weight Edits | Diagnosis |
|---|---:|---:|---:|---:|---:|---|
| `v53_s1_101` | `65,536` | `87.5 -> 87.5 -> 62.5%` | `43.8 -> 31.2 -> 25.0%` | `87.5 -> 100.0 -> 100.0%` | `0` | **Confounds exposed**: strong 0-shot retention (`87.5%`), but interactive `1->3` relied on quiz reward! |
| `v53_s1_101` | `1,048,576` | **`93.8` -> `93.8` -> `75.0%`** | **`68.8` -> `25.0` -> `43.8%`** | `93.8 -> 100.0 -> 100.0%` | `0` | **Strong 0-shot retention**, but reward-free study degrades `winOk`; interactive `100%` was test-time RL. |
| `v53_s1_202` | `65,536` | `56.2 -> 100.0 -> 87.5%` | `37.5 -> 75.0 -> 81.2%` | `56.2 -> 100.0 -> 100.0%` | `0` | **Genuine frozen 1-shot savings** (`+43.8 pp domAcc / +37.5 pp winOk`). |
| **`v53_s1_202`** | **`1,048,576`** | **`50.0 -> 100.0 -> 100.0%`** | **`25.0 -> 93.8 -> 93.8%`** | `62.5 -> 100.0 -> 100.0%` | **`0`** | **Genuine frozen 1-shot savings** (`+50.0 pp domAcc / +68.8 pp winOk`, zero quiz-time learning!). |
| `v53_s1_303` | `65,536` | `68.8 -> 68.8 -> 68.8%` | `68.8 -> 68.8 -> 68.8%` | `68.8 -> 68.8 -> 62.5%` | `0` | Flat retention; no savings. |
| `v53_s1_303` | `1,048,576` | `0.0 -> 25.0 -> 31.2%` | `0.0 -> 18.8 -> 25.0%` | `6.2 -> 12.5 -> 31.2%` | `0` | Scale-collapsed founder. |
| `v61_s1_202` | `65,536` | `56.2 -> 100.0 -> 100.0%` | `25.0 -> 87.5 -> 93.8%` | `93.8 -> 100.0 -> 100.0%` | `0` | **Genuine frozen 1-shot savings** (`+43.8 pp domAcc / +62.5 pp winOk`). |
| **`v61_s1_202`** | **`1,048,576`** | **`75.0 -> 100.0 -> 100.0%`** | **`50.0 -> 93.8 -> 87.5%`** | `62.5 -> 100.0 -> 93.8%` | **`0`** | **Genuine frozen 1-shot savings** (`+25.0 pp domAcc / +43.8 pp winOk`). |

---

## 6. Stage `IFT-15B`: Complete `M = 96` Cognitive Suite (`N = 4k -> 16k -> 65k`, All 10 Genomes)

| Genome (`N = 65,536` unless noted) | `15B-1` `L1 winOk / dom` | `15B-1` `L2 / L3 / L4` | `15B-1b` `clamp=0` (`16k`) | `15B-2a` `1H dom / pm-2hL` | `15B-2b` `dSwap` (4 modes) | `15B-3a` `hc1 / hc2 / hex` | `15B-3b` Agency Lift |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v53_s1_101` | `26.5% / 40.3%` | `2.7% / 0.41% / 0.00%` | `0.0%` | `91.4% / 0.0%` | `+0.0 pp` | `0.0% / 68.5% / 0.00%` | `+43.1 pp` |
| `v53_s1_202` | `14.7% / 35.1%` | `7.3% / 1.22% / 0.72%` | `0.0%` | `74.9% / 0.0%` | `+0.0 pp` | `0.0% / 41.4% / 0.00%` | `+0.0 pp` |
| `v53_s1_303` | `25.6% / 26.1%` | `1.4% / 5.71% / 0.00%` | `0.0%` | `83.0% / 0.0%` | `+0.0 pp` | `0.0% / 92.6% / 0.00%` | `+62.5 pp` |
| **`v53_s1` 3-Seed Mean ± SD** | `22.3±6.6% / 33.8±7.2%` | `3.8% / 2.45% / 0.24%` | **`0.0%`** | `83.1% / 0.0%` | **`+0.0 pp`** | `0.0% / 67.5% / 0.00%` | `+35.2 ± 32.0 pp` |
| `v53_s5_101` | `27.0% / 34.6%` | `3.7% / 0.00% / 0.00%` | `0.0%` | `82.2% / 0.0%` | `+0.0 pp` | `0.2% / 51.9% / 0.00%` | **`+73.1 pp`** |
| `v53_s5_202` | `13.7% / 29.4%` | `7.8% / 0.41% / 0.43%` | `0.0%` | `67.0% / 0.0%` | `+0.0 pp` | `0.0% / 35.8% / 0.00%` | `+0.6 pp` |
| `v52_s1_101` | `14.2% / 25.1%` | `0.0% / 0.00% / 0.00%` | `0.0%` | `55.0% / 0.9%` | `+0.0 pp` | `0.7% / 24.6% / 0.00%` | `+3.1 pp` |
| `v61_s1_202` | `23.7% / 31.3%` | `2.3% / 0.00% / 0.00%` | `0.0%` | `80.9% / 0.0%` | `+0.0 pp` | `0.0% / 36.2% / 0.00%` | `+4.4 pp` |
| `v61_s1l1_202` | `24.6% / 39.3%` | `3.2% / 0.00% / 0.00%` | `0.0%` | `83.8% / 0.0%` | `+0.0 pp` | `0.0% / 32.2% / 0.00%` | `+5.6 pp` |
| `v50_s1_202` (`IFT-14`) | `19.4% / 39.3%` | `5.0% / 0.00% / 0.00%` | `0.0%` | `86.9% / 0.0%` | `+0.0 pp` | `0.0% / 47.2% / 0.00%` | `+0.6 pp` |
| `v16_s3` (locked anchor) | `24.2% / 24.2%` | `5.0% / 0.41% / 0.00%` | `0.0%` | `51.0% / 0.0%` | `+0.0 pp` | `1.6% / 42.1% / 0.00%` | **`+78.1 pp`** |

- **Cold Disk Reload + Live `/teach` (`talk_to_brain_v15.py --demo`, `N = 16,384`, `67 MB` checkpoints)**:
  - `adult_ift15_v53_s1_101_N16384.brain`: `3/20` pre-trained exact matches (`2+3->5`, `Qx->""`, `9*9->""`; L2–L4 emitted partial prefixes like `Au->Gl`, `H2O->Auua`, `Sn->Tt`) and **`3/4` exact live `/teach`** (`Xe->9`, `Kr->K`, `Ar->A`; missed `Ne->N`).
  - `adult_ift15_v53_s5_seed101_N16384.brain`: `4/20` pre-trained exact matches (`2+3->5`, `Qx->""`, `Vz->""`, `9*9->""`; L4 emitted `Pb->Leaa`, `H2O->Aquu`) and **`3/4` exact live `/teach`** (`Kr->K`, `Ne->N`, `Ar->A`; missed `Xe->9`).

---

## 7. Scientific Takeaways & Next-Phase Recommendations

1. **Systems & Plasticity Scaling Architecture Is Ready (`40.48B` Nominal Slots, `0` Swap, `1-Byte/Synapse`)**: `v53`'s single-pass `L_phi` + depol-only spine-Ca + 1-byte/synapse eliminates `sens_s2_q` overhead and scales cleanly on NVMe to `16.78M` neurons (`93.14% domAcc / 83.67% winOk` on `v53_s1_101`), while `v61`'s `C_IN = 8` resting equilibrium enables `O(f_surf·N + active)` lazy soma evaluation (`1.18×` live prose flight speedup, `1.90×–2.70×` half-silence speedup, exact `0.00e+00` deep boundary handling).
2. **Cognitive Bottlenecks Remain Unsolved by Scale Alone (`NOT_PROVEN`)**: Scaling a fixed 1-hop-evolved DNA (`v53` / `v61`) from `4k` to `16.78M` neurons does **not** spontaneously unlock pure-cochlear learning (`0.0%`), 6-tick compositional working memory (`hc1 = 0.0%`), multi-hop counterfactual inference (`0.0%`), or founder-invariant scaling (`v53_s1_303` collapses to `11.06%`). Future Track-A evolution must directly pressure pure-cochlear self-supervised association, multi-tick working-memory maintenance, and multi-scale founder invariance rather than scaling 1-hop genomes alone.
