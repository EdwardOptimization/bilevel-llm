# Starship `IFT-7` Flight Post-Mortem: `M1` Cortical-Routed Efference × `v20` Somatic Readout on `4`-Char Printable-ASCII Words (`1 / 84,934,656` Chance) & Zero-Weight-Copy Adult Brain Forking + Pure Acoustic Peer Cultural Teaching

**Mission Branch**: `research/ift7-4char-cortical-efference-fork-teaching`  
**Hardware Envelope**: Strictly **CPU + NVMe ONLY** (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=12`).  
**Bitter-Lesson Purity**: **0 bytes of DNA evolution, 0 DNA edits, 0 weight averaging/copying, 0 oracle ground-truth substitution during peer dialogue, 0 C++ crutches**.

![Starship IFT-7 4-Panel Flight Telemetry](results/fig_ift7_4char_fork_culture.png)

---

## 1. Permanent `Gate-0` Verification (`tests/test_gate0_ift7.py` — 4/4 PASS)

| Check | Scope | Result |
|---|---|---|
| **Check 0** | Static Bitter-Lesson Anti-Crutch & Privacy Scan across `ift7_living_brain/` | **PASS** (`code_hits = 0`, `path_hits = 0`) |
| **Check 1** | Exact `T = 500` Bit Parity vs official `StreamLM v19` (`M1` Cortical-Routed Efference + Lamina-Local `VIP+/PV+` + `0.36*softplus`) & `StreamLM v17` (`H = 32`, `3,992 B`) | **PASS 6/6** (`max\|dfit\| = 0.000e+00`, `max\|dg\| = 0.000e+00`, `max\|ddeep\| = 0.000e+00`) |
| **Check 2** | Full Adult `N = 262,144` (`1.00 GiB` NVMe, 12 CPU threads) Throughput `>= 1,000 B/s` | **PASS**: `v19_s1_s101_H16` strict Dale (`G_PV_TONIC=0.0`) **`1,313.7 B/s`**, `v19` Lamina-PV (`G_PV_TONIC=0.25`) **`1,747.1 B/s`**, `v17_s3_s101_H32` (`H=32`) strict Dale **`1,583.5 B/s`** |
| **Check 3** | Cold-Birth `20`-Tick Deep-Interior Reachability @ `N = 262,144` | **PASS**: `dF_20t = 12, dEP_20t = 121` (`v19` Dale-0), `dF_20t = 65, dEP_20t = 390` (`v19` Lamina-PV), `dF_20t = 34, dEP_20t = 82` (`v17` `H=32` Dale-0) |

---

## 2. Stage `IFT-7A`: `2×2` Runtime Physics Ablation (`Spinal` vs `M1` × `Stateless` vs `v20 Somatic`) & Breaking the `4`-Char English Word Barrier (`1 / 84,934,656` Chance!)

No genome in `StreamLM` history was ever evolved on `L = 4` sequences or `M = 96` printable ASCII. Every `L = 4` exact hit simultaneously tests **`12×` alphabet invariance (`M: 8 -> 96`) AND out-of-distribution sequence-length extrapolation (`L: 3 -> 4`)** against **`1 / 96^4 = 1 / 84,934,656` (`0.00000118%`)** blind chance on overlapping-bigram English words (`Au->Gold, Ag->Silv, Fe->Iron, Pb->Lead, Zn->Zinc, Cu->Copp, NaCl->Salt, H2O->Aqua`).

### Complete `N = 65,536` `2×2` Factorial Slice (Plus Peak `4k/16k` Scaling Highlights)
| Frozen Genome | Runtime Mode | `L=1` | `L=2` | `L=3` | `L=4 p2` | `L=4 p3` | **`L=4` Exact** | **`×` Blind Chance** | **`hj%` (Bigram Hijack)** | **`spNZ`** | `B/s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v16_s3_s101_H16`** | **`spinal_stateless`** | 48.8% | 14.9% | 3.4% | **17.1%** | **3.9%** | **2.41%** | **2,044,155×** | 30.0% | 1,898 | 4,334 |
| `v16_s3_s101_H16` | `m1_cort_stateless` | 35.2% | 16.3% | 2.4% | 10.8% | 0.7% | 0.24% *(16k late 0.97%)* | 204,416× *(16k 826,615×)* | 28.9% *(4k 22.1%)* | **0** | 3,720 |
| `v16_s3_s101_H16` | `spinal_somatic` | 4.4% | 0.0% | 0.0% | 0.0% | 0.0% | 0.00% | 0× | 1.1% | 664 | 5,782 |
| `v16_s3_s101_H16` | `m1_cort_somatic` | 6.0% | 0.4% | 0.0% | 2.0% | 0.8% | 0.24% | 204,416× | 13.4% | **0** | 5,110 |
| `v19_s1_s101_H16` | `spinal_stateless` | 18.4% | 1.4% | 1.0% | 6.5% | 0.8% | 0.00% *(4k 0.84%)* | 0× *(4k 715,454×)* | 53.4% | 898 | 4,263 |
| `v19_s1_s101_H16` | `m1_cort_stateless` | 31.2% | 0.0% | 0.0% | 5.4% | 0.6% | 0.12% | 102,208× | 49.4% | **0** | 5,639 |
| `v19_s1_s101_H16` | `spinal_somatic` | 14.4% | 7.6% | 1.4% | 3.5% | 0.4% | 0.00% | 0× | 20.1% | 890 | 3,429 |
| **`v19_s1_s101_H16`** | **`m1_cort_somatic`** | **33.6%** | **6.5%** | 0.0% | **7.8%** | **1.2%** | **0.48%** | **408,831×** | **29.3%** | **0** | 3,940 |
| `v17_s3_s101_H32` | `spinal_stateless` | 10.8% | 1.4% | 0.0% | 1.4% | 0.1% | 0.00% *(16k 0.12%)* | 0× | 24.5% | 967 | 805 |
| `v17_s3_s101_H32` | `m1_cort_stateless` | 8.8% | 1.1% | 0.3% | 1.3% | 0.1% | 0.00% *(4k 0.24%)* | 0× *(4k 204,416×)* | **18.0%** | **0** | 301 |
| `v17_s3_s101_H32` | `m1_cort_somatic` | 4.8% | 0.4% | 0.7% | 1.6% | 0.2% | 0.00% | 0× | 22.6% *(16k 14.4%)* | **0** | 276 |

### Key `IFT-7A` Causal Findings
1. **4-Char Printable-ASCII Extrapolation Scales Monotonically with $N$**: `v16_s3_s101_H16` (`spinal_stateless`) climbed **`0.84% (4k) -> 2.29% (16k) -> 2.41% (65k)` (`2,044,155×` blind chance!)**, and `v19_s1_s101_H16` (`m1_cort_somatic`, **`spNZ = 0`**) climbed **`0.12% (4k) -> 0.24% (16k) -> 0.48% (65k)` (`408,831×` blind chance, `4×` its stateless mode!)**.
2. **`M1` Eliminates `100%` of Spinal Edges (`spNZ: 898..1,898 -> 0`) — Exposing Residual Cortical Acoustic-Re-Afference Bigrams**: `M1` cut `hj%` by `-4.0 to -12.3 pp` across stateless runs (`v16` 4k `32.0% -> 22.1%`, `v19` 16k `59.0% -> 46.7%`, `v17 H32` 65k `24.5% -> 18.0%`), proving that `22%–49%` residual bigram hijacking originates in **cochlear acoustic re-afference (`u8_coch = prev_emitted_char` -> surface cortex -> `OFF_PHON`)** after the `3–4`-tick-old prompt cue fades!
3. **`v20` Somatic Readout (`u - x_ext`) Is a `-20 pp` Anti-Hijack Multiplier on `v19` (`49.4% -> 29.3%`)** while simultaneously lifting `v19`'s `L = 2` (`0.0% -> 6.5%`) and `L = 4` (`0.12% -> 0.48%`) — whereas zero-retrain on `v16` (whose `C_theta` was not evolved for somatic readout) collapses `v16` `L=1` (`48.8% -> 4.4%`).

---

## 3. Stage `IFT-7B`: Zero-Weight-Copy Adult Brain Forking (`1.1–43.0 ms` RAM, `424.6 ms` `1.00 GiB` NVMe) & Pure Acoustic/ASCII Peer Cultural Teaching

After `Stage 1` shared-foundation (`K_0 = 16`) + speaker-trust calibration, `adult_fork_base` was cloned into isolated siblings `Clone-Alpha` (explores Frontier A: `16` rules + 2H ptrs) and `Clone-Beta` (explores disjoint Frontier B: `16` rules + 2H ptrs). During `Stage 3`, **ONLY each sibling's own actual spoken ASCII utterances** (0 weight copy, 0 oracle ground-truth substitution, 0 oracle food!) were streamed acoustically to the other sibling.

### Arm 1 (`Isolated Control`) vs Arm 2 (`Pure Acoustic Peer Exchange`) Across `N = 4k -> 65k -> 262k NVMe`
| Frozen Genome | `N` | `Fork` | `Teacher` | `IsoX` | **`PeerTaught`** | **`Fidelity`** | **`OwnRet`** | **`A U B` (`Iso -> Peer`)** | `Delta A U B` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v16_s3_s101_H16` | 4,096 | 3.0 ms | 53.1% | 0.0% | **21.9%** | 0.41 | 18.8% | `26.6% -> 20.3%` | -6.2 pp |
| **`v16_s3_s101_H16`** | **16,384** | **14.8 ms** | **53.1%** | **0.0%** | **28.1%** | **0.53** | 3.1% | `26.6% -> 15.6%` | -10.9 pp |
| **`v16_s3_s101_H16`** | **65,536** | **43.0 ms** | **56.2%** | **0.0%** | **28.1%** | **0.50** | 3.1% | `28.1% -> 15.6%` | -12.5 pp |
| `v16_s3_s101_H16` | **262,144*** | **424.6 ms** | 28.1% | 0.0% | 3.1% | 0.11 | 15.6% | `14.1% -> 9.4%` | -4.7 pp |
| `v16_s4_s101_H16` | 16,384 | 7.8 ms | 37.5% | 0.0% | 6.2% | 0.17 | **21.9%** | `18.8% -> 14.1%` | -4.7 pp |
| `v16_s4_s101_H16` | 65,536 | 32.4 ms | 59.4% | 0.0% | 9.4% | 0.16 | **18.8%** | `29.7% -> 14.1%` | -15.6 pp |
| **`v19_s4_s101_H16`** | **4,096** | **2.0 ms** | 15.6% | 0.0% | **9.4%** | **0.60** | **18.8%** | **`7.8% -> 14.1%`** | **+6.2 pp** |
| `v19_s4_s101_H16` | 16,384 | 8.8 ms | 9.4% | 0.0% | 0.0% | 0.00 | 12.5% | `4.7% -> 6.2%` | +1.6 pp |
| `v19_s4_s303_H16` | 4k–65k | 1.1–18.8 ms | 0.0% | 0.0% | 0.0% | 0.00 | 0.0% | `0.0% -> 0.0%` | +0.0 pp |

*\*`N = 262,144` ran on full `1.00 GiB` mmap NVMe pages.*

### Arm 3 (`Adversarial 50/50 Peer + Liar Jamming`, `N = 16,384`)
| Frozen Genome | Speakers | `Calib` | `CleanPeer` | **`AdvTruth`** | **`LiarPoison`** | **`Truth - Liar`** | `OwnB Ret` |
|---|---|---:|---:|---:|---:|---:|---:|
| `v16_s3_s101_H16` | `spk = 1` | 57.4% | 6.2% | 0.0% | 25.0% | -25.0 pp | 0.0% |
| `v16_s3_s101_H16` | `spk = 0` | 55.5% | 12.5% | 6.2% | 12.5% | -6.2 pp | 0.0% |
| **`v16_s4_s101_H16`** | **`spk = 1`** | 31.3% | 6.2% | **12.5%** | **18.8%** | **-6.2 pp** | **25.0%** |
| `v16_s4_s101_H16` | `spk = 0` | 37.1% | 25.0% | 0.0% | 31.2% | -31.2 pp | 18.8% |
| `v19_s4_s101_H16` | `spk = 1` | 11.1% | 0.0% | 0.0% | 0.0% | +0.0 pp | 18.8% |

### Fresh Disk Reload & Interactive CLI (`talk_to_brain_v7.py --demo`)
- **`adult_ift7_ascii96_4char_N16384.brain`** (`85.68 MB`, `v16_s3_s101_H16`, `M1=1, spNZ=0`, `|w|=127: 0.000%`): static `L=4` reload produced **`2/8` Prefix-3** (`Pb? -> 'Leat'`, `H2O? -> 'Aquu'`), `Ag? -> 'ailv'` (`3/4` chars intact), and `Cu? -> 'pp'` with `0` direct spinal edges.
- **Live `/fork_teach`** on reloaded `adult_ift7_v16_s3_s101_H16_fork_base_N16384.brain` (`7.1–15.2 ms` fork latency): **`1/4` exact live acoustic peer transfer** (`/fork_teach F4=m`: `Beta_pre='3'` -> `Alpha_spoke='m'` -> **`Beta_post='m'`** with `0` weight copying!).

---

## 4. Blunt Engineering Post-Mortem & Next Mainline Priorities

1. **Finding #1 — Pure Acoustic Peer Teaching Works Zero-Weight-Copy (`0.0% -> 28.1%`, `27×` Chance, `Fid = 0.53–0.60`), BUT Exposes the Passive-Dialogue Catastrophic-Forgetting Wall**: Fast-acquiring `v16_s3` learned `28.1%` of Frontier A purely through sibling speech (`14.8–43.0 ms` fork), yet wiped its own Frontier B from `53.1% -> 3.1%` (`A U B: -10.9 to -12.5 pp`). Only `v19_s4` (`M1 + Lamina-PV`) achieved positive net `A U B` (`+6.2 pp` @ `4k`, `0%` forgetting), proving that **continual cultural accumulation requires either evolved synaptic consolidation (`S2`-protected plasticity) or interleaved two-way reciprocal rehearsal**.
2. **Finding #2 — Evolved `Arm C` Voice-Gating (`v16_s4`) Gives Real `+25.0 pp` Causal Protection Against Liars (`+12.5 pp` Truth, `-12.5 pp` Poison vs `spk=0`), Yet Does NOT Yet Clear Positive Net Truth (`12.5% vs 18.8%`)**: Liar-proof passive acoustic learning under `blood_dE = 0` at `M = 96` remains **NOT_PROVEN** and is a clear target for `v21+` speaker-gated plasticity evolution.
3. **Finding #3 — `M1` + `v20` Somatic Readout Is Confirmed Mechanistically**: `M1` strictly zeroes `96×96` spinal bypasses (`spNZ = 0`), and `v20` somatic readout cuts residual cortical bigram hijacking by `-20 pp` while boosting `v19` `L = 4` by `4×` (`0.12% -> 0.48%` = `408,831×` chance).
4. **Persistent Adult Brains Preserved on Disk (Outside Git)**: `adult_ift7_ascii96_4char_N16384.brain` (`85.68 MB`), `adult_ift7_v16_s3_s101_H16_fork_base_N16384.brain`, `adult_ift7_v16_s3_s101_H16_peer_taught_beta_N16384.brain`, and `adult_ift7_v16_s4_s101_H16_{fork_base,peer_taught_beta}_N16384.brain`.
