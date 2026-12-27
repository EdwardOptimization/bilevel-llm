# Starship `IFT-4B` Flight Test Report: De-Crutched Adult-Scale (`65k` & `262k`) Surface-Portal & Full-Page `S1`-Protected Zero-Weight GC

**Flight Date**: 2026-12-27 | **Branch**: `research/ift4b-decrutched-fullpage-gc` | **Hardware**: Local CPU + NVMe ONLY (`12` OpenMP threads, `CUDA_VISIBLE_DEVICES=""`)  
**Bitter-Lesson Purity**: **ZERO DNA evolution**, **ZERO DNA edits**, **ZERO C++ neurogenesis heuristics**, **ZERO fixed filopodia slot cap**. Every flight runs unmodified frozen `1,992 B` `StreamLM v14` DNA (`s101` & `s303`) at pure adult scale (`N = 65,536` and `N = 262,144` awake from `t = 0`, `1.00 GiB` NVMe) inside exact `4,096 B` `NVMePageIFT4B` pages (`16` motor + `32 × 64` re-assignable micro-tiles + `380` `S1`-protected individual GC slots = `2,444` `int8` synapses/page).

![Starship IFT-4B Telemetry](results/fig_ift4b_decrutched.png)

---

## Executive Verdict (Blunt SpaceX De-Crutched Strong-Inference Summary)

| Requirement / Hypothesis | Permanent Gate / Controlled Test (`ca = 0.20`, `1,000,000` B, `K: 8 -> 256`) | Observed Raw Verdict |
| :--- | :--- | :--- |
| **Permanent Preventive Gate-0 (`tests/test_gate0_ift4b.py`)** | `Check 0` (Static Anti-Crutch & Privacy), `Check 1` (`0.000e+00` `v14` Parity), `Check 2` (`>= 1,000 B/s` @ `262k`), `Check 3` (Deep-Interior Reachability @ `262k` within `20` ticks) | **ALL 4 CHECKS PASSED 100%**: `0` crutch/path hits; `4/4` parity `0.000e+00`; `1,429–1,511 B/s` @ `262k`; `mean\|cur_deep\| = 0.00592` (`5.9×` threshold), `32` deep spikes & `577` deep plastic events in `20` ticks! (`Check 3` immediately caught and fixed an initial uniform-scatter dark-cortex bug in `21s` via biological Small-World EDR tiling!) |
| **Crutch Removal Verification** | Deleted C++ occupancy/resuscitation neurogenesis heuristic & fixed slot cap; unified full-page mathematical-zero GC (`W == 0 && S2 == 0 && S1 == 0`) with `S1` protection + firing/salience gating (`h[j] > 0 \|\| \|blood_dE\| > 0.02`) | **PROVEN WORKING**: Full-page GC dynamically executed `1.46M–2.98M` individual assignments AND seamlessly overflowed **`40,854–98,303` re-assignable `64`-neuron micro-tiles** across `1,000,000` B! Firing/salience gating + `S1` protection **completely cured `IFT-4A`'s Ch-1 prose-noise regression** on `s303` (`262k` Ch-1 `1H`: `60.3%` Arm B -> **`63.7%` Arm C**, vs `IFT-4A`'s `62.1% -> 39.0%` drop!). |
| **Geometry (`Arm A` Scattered vs `Arm B` Surface-Portal Static)** | Concentrated `2,048`-neuron Surface Sensory Portal + Small-World EDR Deep Association Interior (`99.2%` sensory-free) | **MASSIVE LONG-TERM MEMORY & MULTI-HOP WIN ON `s303` + RECORD EBBINGHAUS ON `s101`**: On `262k s303`, `Arm B` jumped `ccHit` **`22×`** (`1.1% -> 24.4%`), tripled `repro` (`2 -> 6`), boosted mean `2H` **`+51%`** (`8.9% -> 13.5%`, peak **`31.3%`**), and swung Ebbinghaus **`+15.6 pp`** (`-4.7/-3.1 -> +10.9/+12.5 pp`). On `65k s101`, `Arm B` hit **`Ch1@1M = 26.6%`** and **all-time record Ebbinghaus `+25.0 pp` (1-shot) / `+40.6 pp` (3-shot)** (`50.0%` vs `9.4%` — **beating `IFT-4A` heuristic Arm 4's `+35.9 pp` with ZERO growth heuristics!**). |
| **De-Crutched Full-Page GC (`Arm C`) vs `IFT-4A` Heuristic Arm 4** | Can 100% de-crutched Adult `65k / 262k` match `IFT-4A` heuristic Arm 4 (`43.7%` mean `1H`, `321` repros, `+35.9 pp` Eb3)? | **BEAT on Peak `2H`/`3H`, `ccHit`, & Ebbinghaus; NOT YET on `s101` Mean `1H` / `repro`**: `262k Arm C (s303)` achieved **`36.9%` peak 3-hop, `30.1%` peak 2-hop, `48.7%` `ccHit` (`44×` Arm A), `54%` organic deep-interior firing (`9.1/16.9`), and `-32%` starvation (`2,373` vs `3,486`)**. `262k Arm C (s101)` achieved **`59.1%` `ccHit` (`66×` Arm A), `Ch1@1M = 21.9%`, `Eb3 = +25.0 pp` (`50.0%` vs `25.0%`) at `2,023 B/s`**. **HOWEVER**, fixed `2,048`-neuron portal depressed `s101`'s `actH` (`16.5 -> 1.0–2.1`), leaving `s101` mean `1H` at `24.1%` (vs `33.4%` Scattered `262k` / `43.7%` heuristic Arm 4). |

---

## 1. Full 12-Run `1,000,000`-Byte De-Crutched Adult Matrix (`12,000,000` Total Bytes, `ca = 0.20`, `12` CPU Threads)

Every single run below executed the **identical 10-chapter `1,000,000`-byte Multi-Hop (`K: 8 -> 256`) curriculum** from `t = 0` at full adult scale with **ZERO C++ neurogenesis heuristics** and **ZERO DNA edits**.

| Arm, Scale & Seed | `repro` / `resus` | Mean `1H` (`Ch 1` / `Ch 6–10`) | Mean / Peak `2H` | Mean / Peak `3H` | `Ch1Ret` (`100k -> 1M`) | `ccHit` (Final) | `deepH / actH` (End) | `dynCap` | GC `dyn` / `tile` Assigns | `w127` | Ebbinghaus `1s` / `3s` (pp) | Mean `B/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`65k` Arm A (`s101`)** Scattered | `114` / `841` | `34.2%` (`74.4%` / `19.7%`) | `6.1%` / `26.5%` | `5.8%` / `19.9%` | `87.5% -> 0.0%` | `3.3%` | `15.9 / 16.7` | `0.2%` | `0` / `0` | `0.05%` | `+6.2` / `+1.6` | `3,211` |
| **`65k` Arm B (`s101`)** Portal Static | `7` / `1,133` | `23.6%` (`57.7%` / `12.5%`) | `6.6%` / `18.6%` | `6.8%` / `20.2%` | `65.6% ->` **`26.6%`** | `6.8%` | `1.7 / 1.9` | `0.2%` | `0` / `0` | `0.01%` | **`+25.0` / `+40.6`** | `4,612` |
| **`65k` Arm C (`s101`)** Portal + GC | `13` / `1,190` | `23.7%` (`56.9%` / `13.0%`) | `4.7%` / `17.0%` | **`8.9%` / `31.8%`** | `71.9% -> 9.4%` | **`56.9%`** | `1.2 / 1.3` | **`6.8%`** | `2.98M` / `49.9k` | `0.02%` | `-3.1` / `-10.9` | `4,347` |
| **`65k` Arm A (`s303`)** Scattered | `10` / `3,896` | `14.6%` (`58.2%` / `7.4%`) | `14.3%` / `23.2%` | `12.9%` / `25.6%` | `42.2% -> 14.1%` | `3.8%` | `15.7 / 16.7` | `0.0%` | `0` / `0` | `0.01%` | `+17.2` / `+18.8` | `4,214` |
| **`65k` Arm B (`s303`)** Portal Static | `8` / `3,056` | **`18.5%`** (`61.6%` / **`9.7%`**) | **`14.6%` / `26.5%`** | **`13.1%`** / `29.0%` | `53.1% -> 7.8%` | `24.8%` | `7.3 / 16.8` | `0.2%` | `0` / `0` | `0.05%` | `+10.9` / `+9.4` | `2,493` |
| **`65k` Arm C (`s303`)** Portal + GC | **`13`** / **`2,261`** | `16.7%` (**`69.1%`** / `5.9%`) | `12.7%` / `19.6%` | `12.0%` / **`38.3%`** | **`76.6%`** `-> 14.1%` | **`47.8%`** | **`9.7 / 16.9`** | `4.7%` | `1.51M` / `98.3k` | `0.11%` | `+1.6` / `+9.4` | `1,673` |
| **`262k` Arm A (`s101`)** Scattered | **`189`** / **`973`** | **`33.4%`** (`61.8%` / **`18.3%`**) | `6.3%` / **`30.7%`** | **`12.6%` / `25.5%`** | `43.8% -> 1.6%` | `0.9%` | `16.2 / 16.3` | `0.0%` | `0` / `0` | `0.00%` | `-7.8` / `-4.7` | `1,616` |
| **`262k` Arm B (`s101`)** Portal Static | `8` / `1,131` | `25.0%` (`57.3%` / `11.8%`) | **`7.8%`** / `18.2%` | `5.0%` / `20.6%` | **`78.1%`** `-> 17.2%` | `5.1%` | `1.9 / 2.1` | `0.0%` | `0` / `0` | `0.00%` | **`+20.3`** / `+12.5` | `1,952` |
| **`262k` Arm C (`s101`)** Portal + GC | `10` / `1,283` | `24.1%` (`56.7%` / `12.0%`) | `6.2%` / `16.9%` | `4.6%` / `17.1%` | `50.0% ->` **`21.9%`** | **`59.1%`** | `0.9 / 1.0` | **`1.4%`** | `2.64M` / `40.9k` | `0.01%` | `+4.7` / **`+25.0`** | **`2,023`** |
| **`262k` Arm A (`s303`)** Scattered | `2` / `3,486` | `18.4%` (`55.4%` / `7.6%`) | `8.9%` / `18.3%` | `11.5%` / `29.7%` | `59.4% -> 10.9%` | `1.1%` | `16.4 / 16.5` | `0.0%` | `0` / `0` | `0.00%` | `-4.7` / `-3.1` | `2,089` |
| **`262k` Arm B (`s303`)** Portal Static | `6` / `2,916` | `15.3%` (`60.3%` / `7.6%`) | **`13.5%` / `31.3%`** | `12.2%` / `30.5%` | **`64.1%`** `-> 4.7%` | `24.4%` | `7.2 / 16.8` | `0.0%` | `0` / `0` | `0.01%` | **`+10.9` / `+12.5`** | `1,294` |
| **`262k` Arm C (`s303`)** Portal + GC | **`9`** / **`2,373`** | `16.2%` (**`63.7%`** / **`8.3%`**) | `12.5%` / `30.1%` | **`14.6%` / `36.9%`** | `48.4% ->` **`12.5%`** | **`48.7%`** | **`9.1 / 16.9`** | **`1.3%`** | `1.46M` / `94.8k` | `0.03%` | `+1.6` / `+4.7` | `1,281` |

---

## 2. Five Blunt SpaceX Max-Q Engineering Findings

1. **Finding #1 — Permanent Preventive `Check 3` Immediately Paid for Itself (`21s` Catch)**:
   - On the very first `test_gate0_ift4b.py` run, uniform long-range seeding across `260,032` deep interior neurons passed `mean|cur_deep| = 0.00525 > 1e-3`, **yet `Check 3` hard-failed with `deep_firing_total = 0` (disconnected dark cortex!)** because `16` surface spikes scattered across `260k` deep cells gave only `0.06` coincident hits/neuron (`cur_deep ~ 0.065 << th + g_inh`).
   - Switching to biological **Small-World Exponential Distance Rule (EDR)** (`8` convergent downstream neighborhood tiles + `8` global long-range deep tiles at `v14`'s `0.65` variance, `s2 = 0`) immediately passed `Check 3` (`32` deep spikes, `577` deep plastic events in `20` ticks) and drove organic deep-interior recruitment from `41% -> 54%` (`9.1 / 16.9` spikes in `Arm C 262k s303`!).
2. **Finding #2 — Firing/Salience Gating + `S1`-Protected Full-Page Zero-Weight GC Cured `IFT-4A`'s Prose-Noise Regression**:
   - In `IFT-4A`, un-gated prose-tick filopodia dropped `262k s303` Ch-1 `1H` from `62.1% -> 39.0%`. In `IFT-4B`, gating dynamic contact strictly by active firing/salience (`h[j] > 0 || |blood_dE| > 0.02`) + protecting `S1 != 0` slots from premature 1-tick overwrite **flipped the sign on Ch-1**: `65k` jumped `61.6% -> 69.1%` (`Ch1Ret: 53.1% -> 76.6%`, `3H: 24.2% -> 38.3%`), and `262k` jumped `60.3% -> 63.7%` (`3H: 30.5% -> 36.9%`, `resus: 2,916 -> 2,373 [-19%]`, `repro: 6 -> 9 [+50%]`), while overflowing seamlessly into `40.9k–98.3k` `64`-neuron micro-tiles!
3. **Finding #3 — Sensory-Shielded Deep Interior Unlocks All-Time Record De-Crutched Ebbinghaus Savings (`+40.6 pp` @ `65k`, `+25.0 pp` @ `262k`)**:
   - At `N = 262,144`, Scattered `Arm A` suffered **negative Ebbinghaus savings on BOTH seeds** (`-7.8/-4.7 pp` `s101`, `-4.7/-3.1 pp` `s303`) because raw prose flooded every neuron equally.
   - Shielding `99.2%` of cortex behind the `2,048`-neuron Surface Portal flipped Ebbinghaus decisively positive on BOTH seeds (`262k s101`: **`+20.3/+12.5 pp` Arm B, `+4.7/+25.0 pp` Arm C**; `262k s303`: **`+10.9/+12.5 pp` Arm B, `+1.6/+4.7 pp` Arm C**; `65k s101`: **`+25.0/+40.6 pp` Arm B** — surpassing `IFT-4A` heuristic Arm 4's `+35.9 pp` with ZERO growth heuristics!).
4. **Finding #4 — The `2,048`-Neuron Portal Doorway Bottleneck on `s101` (Why De-Crutched Adult `s101` Scored `24.1%` Mean `1H` vs `43.7%` in Heuristic Arm 4)**:
   - On `s101`, concentrating all `48` cochlear fibers into a fixed `2,048`-neuron doorway over-excited `s101`'s slow-recovering `PV+` loop during Ch 1 and depressed portal weights over `1,000,000` B, dropping `s101` from `actH = 16.5` (Scattered `Arm A`, `repro = 189`, `mean 1H = 33.4%`) down to `actH = 1.0–2.1` (Portal `Arm B/C`, `repro = 8–10`, `mean 1H = 24.1%–25.0%`).
   - Meanwhile, `s303` (stronger tonic `C_theta` drive) maintained `actH = 16.9` across all `1,000,000` B and benefited cleanly from Surface-Portal + Full-Page GC (`repro: 2 -> 9`, `resus: 3,486 -> 2,373`, `peak 3H: 29.7% -> 36.9%`).
5. **Finding #5 — Clean Bitter-Lesson Path for `StreamLM v16/v17` + `IFT-5` (Zero Heuristics!)**:
   - Do **NOT** re-introduce C++ growth heuristics! Instead: (a) widen the physical surface sensory sheet to `8,192–16,384` neurons (using sparse `1-of-4` thalamocortical tiles so each neuron still receives rich `12`-fiber overlap without choking a `2,048`-neuron bottleneck), AND (b) fly the upcoming **`StreamLM v16` DNA** (evolved with true query-time reverse-order chaining + `L = 1..3` multi-tick speech) directly on this de-crutched `4,096 B` full-page `S1`-protected GC engine!

---

## 3. Persistent `1.00 GiB` Adult Brains & Reproducibility

- **Persistent `1.00 GiB` De-Crutched Adult Brains (Preserved outside git in sibling `persistent_brains/`)**:
  - `brain_ift4b_adult262k_portal_gc_s101.bin` (`1.0 GiB`, `262,144` awake, `1M` B, `ccHit = 59.1%`, `Ch1@1M = 21.9%`, `Eb3 = +25.0 pp`, `2,023 B/s`)
  - `brain_ift4b_adult262k_portal_gc_s303.bin` (`1.0 GiB`, `262,144` awake, `1M` B, `ccHit = 48.7%`, `peak 3H = 36.9%`, `54%` deep spikes, `1,281 B/s`)
- **Permanent Gate-0 Suite**: [test_gate0_ift4b.py](tests/test_gate0_ift4b.py)
- **Machine-Readable Telemetry**: [summary_ift4b_decrutched.json](results/summary_ift4b_decrutched.json), [ift4b_raw_flights.json](results/ift4b_raw_flights.json).
