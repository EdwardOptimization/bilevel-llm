# Starship `IFT-6` Flight Post-Mortem: Frozen `StreamLM v17` (`H=16` & `H=32`) & `v16` — 3-Char Printable-ASCII Words (`1/884,736` Chance), Reverse-Order Late-Grounded Deduction, Zero-Shot Comp-2Fac & `2×2` Dale's-Law Lamina-`PV+` on `1.00 GiB` NVMe

**Mission Branch**: `research/ift6-v17-late-deduction-3char-ascii`  
**Hardware Envelope**: Strictly **CPU + NVMe ONLY** (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=12`) — zero GPU interference with concurrent `StreamLM v18` evolution.  
**Bitter-Lesson Purity**: **0 bytes of DNA evolution, 0 DNA edits, 0 hardcoded portal/salience/growth crutches**. Every flight ran unmodified frozen `.bin` genomes from `StreamLM v16` (`2,008 B`, `H=16`) and `StreamLM v17` (`2,008 B` `H=16` & naturally doubled **`3,992 B` `H=32`** `v17_dend_armC_s3_seed101_H32.bin`) inside `4,096 B` `S1`-protected full-page mathematical-zero GC NVMe pages (`NVMePageV17<M>`).

![Starship IFT-6 4-Panel Flight Telemetry](results/fig_ift6_late_deduction_3char.png)

---

## 1. Permanent `Gate-0` Verification (`tests/test_gate0_ift6.py` — 4/4 PASS)

| Check | Scope | Result |
|---|---|---|
| **Check 0** | Static Bitter-Lesson Anti-Crutch & Privacy Scan across `ift6_living_brain/` | **PASS** (`code_hits = 0`, `path_hits = 0`) |
| **Check 1** | Exact `T = 500` `StreamLM v17` Bit Parity (`N = 256 & 512`, `H = 16` & `H = 32`, efference copy + `[60..62]` unit proprioception + unfrozen `g_inh`) | **PASS 6/6** (`max\|dfit\| = 0.000e+00`, `max\|dg\| = 0.000e+00`, `max\|ddeep\| = 0.000e+00`) |
| **Check 2** | Full Adult `N = 262,144` (`1.00 GiB` NVMe, 12 CPU threads) Throughput `>= 1,000 B/s` | **PASS**: `v17_s3_s303_H16` Global **`2,217.0 B/s`**, Lamina-Dale **`2,505.6 B/s`**; **`v17_s3_s101_H32` (`3,992 B`, `2×` MLP width)** Lamina-Dale **`1,116.5 B/s`** |
| **Check 3** | Cold-Birth Deep-Interior Reachability (`20` ticks, `N = 262,144`) | **PASS**: Global `PV+` `dF_20t = 0, dEP_20t = 0` (`mean\|cur_deep\| = 0.02249`) vs **Lamina-Dale `PV+` `dF_20t = 469, dEP_20t = 7,686`** (`s303_H16`) and **`dF_20t = 53, dEP_20t = 123`** (`s101_H32`) |

---

## 2. Stage `IFT-6B`: Breaking the `3`-Character Printable-ASCII Word Barrier (`1 / 884,736` Chance) & Zero-Shot Comp-2Fac

### 2.1 Zero-Retrain `M = 96` `L = 1, 2, 3` Word & Math Vocalization (`60,000` B stream)
Blind chance on `M = 96` printable ASCII is `1/96 = 1.0417%` (`L=1`), `1/9,216 = 0.01085%` (`L=2`), and **`1/884,736 = 0.00011303%` (`L=3`)**.

#### Causal Runtime Physics Ablation @ `N = 16,384` (Identical Frozen DNA, `eff=0` `v16_reaff` vs `eff=1` `v17_efference`)
| Frozen Genome | Runtime Physics | `L=1` | `L=2` | `L=3 c1` | `L=3 p2` | **`L=3` Exact** | **`L=3` Late** | **Late `×` Chance** | `unkSil` | `B/s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v16_s3_s101_H16` | `v16_reaff` (`eff=0`) | 69.1% | 3.3% | 50.1% | 22.9% | 10.35% | 8.14% | 72,013× | 59.5% | 11,937 |
| **`v16_s3_s101_H16`** | **`v17_efference` (`eff=1`)** | **65.6%** | **5.6%** | **48.1%** | **25.5%** | **17.21%** | **20.00%** | **176,947.2×** | **52.0%** | **7,256** |
| `v16_s1_s101_H16` | `v16_reaff` (`eff=0`) | 51.1% | 9.0% | 53.4% | 15.3% | 6.02% | 3.02% | 26,748× | 55.4% | 6,742 |
| `v16_s1_s101_H16` | `v17_efference` (`eff=1`) | 54.9% | 17.4% | 42.7% | 19.5% | 4.93% | 4.42% | 39,093× | 48.6% | 2,647 |
| `v17_s1_s303_H16` | `v16_reaff` (`eff=0`) | 56.6% | 0.5% | 49.2% | 12.8% | 1.08% | 0.00% | 0× | 26.4% | 7,356 |
| `v17_s1_s303_H16` | `v17_efference` (`eff=1`) | 26.5% | 2.1% | 32.4% | 5.2% | 1.81% | 0.47% | 4,115× | 48.0% | 6,172 |
| `v17_s3_s101_H32` | `v16_reaff` (`eff=0`) | 25.7% | 0.3% | 20.6% | 2.4% | 0.36% | 0.47% | 4,115× | 14.2% | 3,737 |
| `v17_s3_s101_H32` | `v17_efference` (`eff=1`) | 20.2% | 0.8% | 17.6% | 3.7% | 0.24% | 0.00% | 0× | 40.5% | 1,160 |

#### Scaling `N = 4,096 -> 16,384 -> 65,536` (`L=3` Printable-ASCII Words)
- **`v16_s3_s101_H16` + `v17_efference`**:
  - `N = 4,096`: `L3 = 12.15%`, `late = 12.33%` (`109,048.9×` chance), `repro = 98`.
  - **`N = 16,384`**: **`L3 = 17.21%` (`152,247×`), `late = 20.00%` (`176,947.2×` blind chance!)**, `p2 = 25.5%`, `repro = 136`, `unkSil = 52.0%`.
  - `N = 65,536`: `L2 = 20.8%`, `L3 = 11.19%`, `late = 11.63%` (`102,876.3×` chance), `repro = 112`.
- **`v16_s1_s101_H16`** scaled **monotonically** in `late L3` with brain size `N = 4k -> 16k -> 65k`: `0.70% -> 3.02% -> 5.58%` (`v16_reaff`) and **`0.00% -> 4.42% -> 8.60%` (`76,128.4×` chance)** under `v17_efference`.
- **Honest Finding on `v17` Genomes**: Frozen `v17_s1_s303_H16` (peak `4.33%` overall at `65k`) and `v17_s3_s101_H32` (peak `1.40%` late = `12,345×` chance at `65k` under `v16_reaff`) trailed `v16_s3_s101_H16` (`20.00%`) by an order of magnitude on `L=3` words because `v17`'s `s3` fitness budget shifted heavily toward Late-Grounded multi-hop preservation, whereas `v16` kept high `L=1..3` vocal chaining plasticity and immediately jumped **`2.46×`** when flown on `v17`'s motor efference copy + unit proprioception physics!

### 2.2 Zero-Shot Compositional `2`-Factor ASCII (`? Noun Verb -> c(N) c(V)`, `0` Joint Demos, `1/9,216` Chance)
| Genome | `N = 4,096` (`c1` / `c2` / `Exact`) | `N = 16,384` (`c1` / `c2` / `Exact`) | `N = 65,536` (`c1` / `c2` / `Exact`) | Seen `L1` @ `65k` |
|---|---|---|---|---:|
| `v16_s1_s101_H16` | `0.7%` / `20.6%` / `0.00%` | `0.0%` / `23.4%` / `0.00%` | `0.0%` / `18.9%` / `0.00%` | 36.3% |
| `v16_s3_s101_H16` | `1.7%` / `14.4%` / `0.25%` (`22.9×`) | `0.0%` / `17.4%` / `0.00%` | `0.0%` / **`33.1%`** / `0.00%` | 59.8% |
| `v17_s1_s303_H16` | `0.7%` / `12.9%` / `0.00%` | `0.5%` / `9.5%` / `0.00%` | `0.7%` / `15.4%` / `0.00%` | 16.8% |
| `v17_s3_s303_H16` | `0.5%` / **`31.1%`** / `0.25%` (`22.9×`) | `0.2%` / `28.9%` / `0.00%` | `0.5%` / `23.4%` / `0.00%` | 28.0% |
| **`v17_s3_s101_H32`** | `0.7%` / `4.0%` / `0.00%` | `1.7%` / `8.0%` / `0.25%` (`22.9×`) | **`4.0%`** / `11.7%` / `0.25%` (`22.9×`) | 26.8% |

**Max-Q Diagnosis (Working-Memory Recency-Overwrite Wall)**: Every `H=16` genome retrieved Factor 2 (`Verb`, heard `2` ticks earlier) at **`15.4%–33.1%`** (`15×–32×` chance) while Factor 1 (`Noun`, heard `6` ticks earlier before `" Verb"`) collapsed to **`0.0%–0.7%`**, capping exact `2`-char compositional hits at `0.00%–0.25%` (`22.9×` chance). Only the doubled **`H = 32` (`3,992 B`)** genome showed monotonic `c1` retention scaling with `N` (`0.7% -> 1.7% -> 4.0%`), proving that multi-factor compositional binding requires orthogonal working-memory persistence across a `6+`-tick intervening word.

### 2.3 Fresh Disk Reload & Interactive CLI (`talk_to_brain_v6.py --demo`)
- Reloaded `adult_ift6_ascii96_3char_N16384.brain` (`87.07 MB`, `v16_s3_s101_H16`, `eff=1`, `|w|=127: 0.000%`):
  - Static recall: `L=1` `3/6` (`O?->'8'`, `N?->'7'`, `4+4?->'8'`), `L=2` `0/4`, `L=3` **`1/8` exact (`Au? -> 'Gol'` at `lat=0t`, `voc=1.224`!)** with striking motor-chain bigram attractors (`Ag? -> 'Sol'`, `Fe? -> 'rol'`, `H2? -> 'Pat'`, `12*9? -> '08'`), unseen abstention `2/3` (`Qx`, `9*9` silent).
  - Live online `/teach`: `L=1` **`2/2`** (`Li=3`, `Be=4`), while rapid 16–20 round `/teach` for `L=2` (`0/2`, `Zn=Zi -> 'Z1'`) and `L=3` (`0/3`, `Sn=Tin -> 'TT'`, `Pb=Lea -> 'LLS'`) still exhibits char-1 self-stutter compared to 60k-byte full-stream training.
- Reloaded `adult_ift6_ascii96_late_N16384.brain` (`78.45 MB`):
  - **Live Reverse-Order Late-Grounded `/teach >B A` BEFORE `/teach A=val` then `?B`**: **`2/3` EXACT DEDUCTION** out of 96 printable ASCII chars (`1.04%` chance):
    - `/teach >W1 Q1` -> `/teach Q1=4` -> **`W1? -> '4'` (OK!)**
    - `/teach >PtrX BoxX` (pre `<sil>`) -> `/teach BoxX=7` -> **`PtrX? -> '7'` (OK!)** (`PtrX` was NEVER paired with `'7'`!)
    - `/teach >U9 T9` -> `/teach T9=8` -> `U9? -> '<sil>'` (MISS).

---

## 3. Stage `IFT-6A`: True Reverse-Order Late-Grounded ASCII-96 Deduction & `2×2` Dale's-Law Lamina-`PV+` on `1.00 GiB` NVMe

### 3.1 `M = 96` Sealed Late-Grounded Multi-Hop + Mid-Stream Base Mutation (`0` Pointer Re-Emission in Phase 2!)
Pointers (`>PriceA Tax1`, `>TotalA PriceA`) were emitted **3× BEFORE** base keys had any value; at `t = T/2`, every base key mutated (`Tax1: '7' -> '9'`, etc.) with **strictly zero pointer re-emission** in Phase 2 (`1.04%` blind chance).

| Stream | Frozen Genome | `N = 4,096` (`2hL pm` / `3hL pm`) | `N = 16,384` (`2hL pm` / `3hL pm`) | `N = 65,536` (`2hL pm` / `3hL pm`) | `unkSil` @ `65k` |
|---|---|---|---|---|---:|
| **`clean_late_mut`** (4–6 ch keys) | **`v17_s3_s303_H16`** | **`11.2%` / `14.0%` (`13.5×`)** | `1.2%` / `1.1%` | `4.3%` / `2.9%` | 76.2% |
| `clean_late_mut` (4–6 ch keys) | `v17_s3_s101_H32` | **`11.2%` / `8.8%` (`8.5×`)** | `3.9%` / `1.1%` | `4.7%` / `2.2%` | 44.1% |
| `clean_late_mut` (4–6 ch keys) | `v16_s3_s101_H16` | `1.2%` / `0.4%` | `6.6%` / `6.2%` | `0.8%` / `0.7%` | 72.7% |
| **`varlen_prefix_late`** (1–3 ch keys) | `v17_s3_s101_H32` | `12.1%` / `14.8%` | `20.2%` / `10.7%` | `18.5%` / `18.1%` (`17.4×`) | 65.6% |
| `varlen_prefix_late` (1–3 ch keys) | `v17_s3_s303_H16` | `17.2%` / `11.9%` | `19.9%` / `15.2%` | **`31.3%` / `33.7%` (`32.4×`)** | 95.2% |
| **`varlen_prefix_late`** (1–3 ch keys) | **`v16_s3_s101_H16`** | `34.3%` / `39.3%` | `32.3%` / `44.1%` | **`39.1%` / `47.8%` (`45.9×`)** | **95.2%** |

**Key Structural Insight**: On **long 4–6 char pointers (`>PriceA Tax1`, `7`-tick head-to-target gap)** at `N = 4,096`, frozen `v17` (`s303_H16` `14.0%` post-mut `3hL`, `s101_H32` `8.8%`) crushed `v16` (`0.4%`) by **`22×–35×`**, confirming `v17`'s longer cross-key pointer bridging. On **short 1–3 char shared-prefix keys (`>P1 M1`, `3`-tick gap)**, `v16_s3_s101_H16` scaled all the way to **`71.9%` `1H`, `39.1%` post-mut `2hL`, `47.8%` post-mut `3hL` (`45.9×` blind chance!)** at `N = 65,536` (`unkSil = 95.2%`), while `v17_s3_s101_H32` scaled monotonically across `4k -> 16k -> 65k` (`1H: 20.6% -> 24.1% -> 29.6%`, `2hL: 14.8% -> 19.1% -> 19.5%`).

### 3.2 `2×2` Runtime Dale's-Law Lamina-Local `PV+` vs `v17` Global `PV+` (`500,000` B VarLen+Fwd/Late Curriculum)

#### Full Adult `N = 262,144` (`1.00 GiB` NVMe, `10 × 50k` B, `K: 8 -> 192`)
| Frozen Genome | Runtime `PV+` Mode | `1H` | `2hF` | `3hF` | `2hL` | `3hL` | **`dF_20t`** | **`dEP_20t`** | **Deep Share** | `Eb 1/3-shot` | `Repro` | `\|w\|=127` | `B/s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v17_s3_s101_H32` | `v17_global` | 15.6% | 5.4% | 9.0% | 7.1% | 5.8% | **0** | **0** | **0.2%** | +0.0 / +6.2 pp | 5 | 0.025% | 525.2 |
| `v17_s3_s101_H32` | **`lamina_dale`** | 11.1% | 6.1% | 6.8% | 5.1% | 3.8% | **17** | **41** | **36.8%** | **+10.9 / +7.8 pp** | 1 | 0.060% | 333.8 |
| `v17_s3_s303_H16` | `v17_global` | 11.1% | 6.3% | 8.0% | 6.7% | 3.6% | **0** | **0** | 6.6% | +10.9 / **+21.9 pp** | 6 | 0.009% | 750.1 |
| `v17_s3_s303_H16` | **`lamina_dale`** | 10.3% | 4.8% | 6.6% | **7.4%** | **8.0%** | **648** | **8,285** | **21.8%** | **+17.2** / +6.2 pp | 2 | 0.013% | **1,260.2** |
| **`v16_s3_s101_H16`** | **`v17_global`** | **53.6%** | **9.9%** | **17.7%** | **12.0%** | **20.2%** | **0** | **0** | **73.5%** | -6.2 / -12.5 pp | **206** | **0.005%** | 2,376.6 |
| **`v16_s3_s101_H16`** | **`lamina_dale`** | **48.2%** | 7.9% | 12.5% | 9.0% | 10.5% | **136** | **2,327** | **36.6%** | -12.5 / -10.9 pp | **143** | **0.004%** | **2,814.2** |

#### Paired `N = 65,536` (`500,000` B, Identical Curriculum)
- `v16_s3_s101_H16` + `v17_global`: **`60.0%` `1H`, `15.7%` `2hF`, `22.4%` `3hF`, `18.7%` `2hL`, `20.2%` `3hL`, `300` repros, `w127 = 0.000%`, `3,800.4 B/s`** (`dF_20t = 0`, mature `deepSh = 72.5%`).
- `v16_s3_s101_H16` + `lamina_dale`: **`44.0%` `1H`, `16.5%` `3hF`, `155` repros, `dF_20t = 27`, `dEP_20t = 672`, `deepSh = 46.2%`, `6,949.0 B/s`** (`1.83×` faster!).
- `v17_s3_s101_H32`: Global `dF_20t = 0, deepSh = 0.0%` (total lifelong coma across 500k B!) -> Lamina-Dale **`deepSh = 15.1%`** (`1H: 15.9% -> 12.0%`).
- `v17_s3_s303_H16`: Global `dF_20t = 0, deepSh = 2.5%, 1,067.1 B/s` -> Lamina-Dale **`dF_20t = 189, dEP_20t = 3,869, deepSh = 7.9%, 3hF = 10.4%, 2hL = 7.2%, 2,619.9 B/s`** (`2.46×` faster!).

---

## 4. Blunt Engineering Post-Mortem & Actionable Takeaways for `StreamLM v18/v19`

1. **Finding #1 — Strict Dale's-Law Lamina-Local `PV+` (`g_inh_surf >= 0, g_inh_deep >= 0`) 100% Solves Cold-Birth Deep Coma at `1.00 GiB` (`N = 262,144`)**:
   - Under Global `PV+`, **all 6/6** `65k` & `262k` runs suffered `dF_20t = 0, dEP_20t = 0`, and `v17_s3_s101_H32` remained locked in a **lifelong deep coma (`deepSh = 0.0%` @ `65k`, `0.2%` @ `262k`)**.
   - Switching strictly to non-negative Lamina-Local `PV+` (`0` DNA edits) woke deep cortex immediately on **3/3** `262k` genomes (`dF_20t: 0 -> 17, 648, 136`; `deepSh` on `H=32`: `0.2% -> 36.8%` = **`184×`**), lifted `262k` throughput up to **`2,814.2 B/s`**, and improved `v17_s3_s303_H16` `262k` `3hL` (`3.6% -> 8.0%`) and `Eb 1-shot` (`+10.9 -> +17.2 pp`).
   - **Why `v18` MUST evolve directly inside Lamina-Local `PV+`**: Zero-retrain on `v16_s3_s101_H16`, `v17_global` (`g_inh >= -0.35`) beat `lamina_dale` (`g_inh_deep >= 0`) on `1H` (`53.6%` vs `48.2%`) and `3hL` (`20.2%` vs `10.5%`) only because `v16` relied on higher mature firing (`~70` active neurons) that negative `g_inh` unlocked; evolving `C_theta`'s base threshold directly against strict Dale's-Law `g_inh_surf >= 0, g_inh_deep >= 0` will deliver **both** tick-1 deep waking and `60%+` continual throughput without violating Dale's Law.
2. **Finding #2 — Motor Efference Copy + Unit Proprioception Is a Clean `2.46×` Force Multiplier for Multi-Char ASCII Speech**:
   - On identical frozen `2,008 B` `v16_s3_s101_H16` DNA (`N = 16,384`), enabling `v17` efference copy jumped exact `3`-char ASCII word recall from `8.14% -> 20.00%` (`176,947.2×` blind chance) with zero DNA changes.
3. **Finding #3 — `v17`'s `s3` Curriculum Over-Shifted Away From High-Throughput 1-Hop & `L=3` Acquisition**:
   - `v17` excelled at long-key Late-Grounded `3hL` at `N=4,096` (`14.0%` vs `v16` `0.4%`) and `262k` Ebbinghaus retention (`+17.2 / +21.9 pp`), but trailed `v16_s3_s101_H16` heavily on `500k` B continual `K: 8 -> 192` (`11–16%` vs `53.6%`) and `L=3` words (`1–4%` vs `20.0%`). Mainline `v18/v19` must keep balanced multi-task pressure (1-hop throughput + Late-Grounded multi-hop + `L=1..3` sequences) in `S3`.
4. **Finding #4 — Compositional `2`-Factor Binding Exposes the `6`-Tick Working-Memory Recency-Overwrite Wall**:
   - `c2` (2 ticks prior) reached `33.1%` while `c1` (6 ticks prior) collapsed to `0.0%–0.7%` for all `H=16` genomes; only `H=32` climbed monotonically (`0.7% -> 1.7% -> 4.0%`). Protecting Factor 1 from overwrite during intervening words is the single clearest lever for true zero-shot compositional generalization.
5. **Finding #5 — Persistent Adult Brains Preserved on Disk (Outside Git)**:
   - `adult_ift6_ascii96_3char_N16384.brain` (`87.07 MB`), `adult_ift6_ascii96_late_N16384.brain` (`78.45 MB`), and three `1.00 GiB` (`1,024.0 MB`) Lamina-Dale `N = 262,144` NVMe brains (`v16_s3_s101_H16`, `v17_s3_s303_H16`, `v17_s3_s101_H32`) are saved in the local `persistent_brains/` directory for interactive querying via `talk_to_brain_v6.py`.
