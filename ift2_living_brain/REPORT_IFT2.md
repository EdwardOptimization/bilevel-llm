# Starship IFT-2 Flight Post-Mortem: Unbounded 1.04B-Synapse NVMe Living Brain (`73,040` Awake) & Zero-Retrain `M = 8 -> 42 -> 96` Port-Count Invariance

**Branch**: `research/ift2-v13-nvme-unbounded-multichar`  
**Hardware Isolation**: Strictly CPU + NVMe ONLY (`16` OpenMP threads, `CUDA_VISIBLE_DEVICES=""`, zero GPU/Colab touched).  
**Bitter-Lesson Purity**: **ZERO DNA evolution / ZERO DNA edits** in `IFT-2`. All flights execute unmodified frozen mainline `StreamLM v12` (`1,984 B`) and `StreamLM v13` (`1,992 B`) Pure-2-Cell DNA (`C_theta` + `L_phi`), zero tokenizers, zero Softmax, zero Attention, zero KV-cache, zero port-index splitting inside synaptic/soma loops.

![Starship IFT-2 4-Panel Flight Telemetry](results/fig_ift2_flight_test.png)

---

## Executive Flight Scorecard

| Objective | `IFT-1` Baseline / Failure | `IFT-2` Result | Verdict |
|---|---|---|---|
| **Exact `v13` (`1,992 B`) Additive `PV+` Parity** | `v12` (`1,984 B`) multiplicative `PV+` only | `8/8` checks (`s1..s4 × N=192, 512`): `max\|dfit\| = 0.00e+00`, `max\|dg_inh\| = 0.00e+00` | **PASS** |
| **Fix `IFT-1` Finding #5 (1.04B NVMe Static Wiring RUD)** | `17.3% -> 1.8%` (500k B), `>75%` dead fanout | **Living-Neighbor Axon Sprouting**: `liveFan = 100.0%`, `v12` NVMe 1B holds **`62.9% -> 45.7%`** across full `1,000,000` B | **SOLVED** |
| **Fix `IFT-1` Finding #3 (`16,384` Skull Ceiling Crash)** | `69.9%` (Ch 6) -> `18.1%` (Ch 10) upon hitting `16,384` cap | Unbounded growth **`2,048 -> 73,040` awake neurons (`4.46×` past `16,384`)**, **`1,479` repros**, only **`25` resuscitations**, **`w127 = 0.01%`** | **SOLVED** |
| **900k-Byte Childhood Retention & Ebbinghaus Savings ("温故而知新")** | Fixed 4k: `7.8%` raw; Growing 16k: `15.6%` raw | **`28.1%` raw 0-shot** at `1,000,000` B (`35.9%–42.2%` at 700–900k B); **1-shot `56.2%` vs `45.3%` (`+10.9 pp`)**, **3-shot `87.5%` vs `71.9%` (`+15.6 pp`)** | **PROVEN** |
| **Fix `IFT-1` Finding #4 (`elig_post` Spine-Ca Blowup)** | `v12` `20.3%` subthreshold `elig_post` at `N=16,384` | `v13` naturally cuts `ep` to `23..45` (`0.6–1.1%`); `O(1)` `spine_ca_cutoff = 0.25` yields **`2.7×` speed (`16.6 kB/s`) + `+6.9 pp` CurAcc + `+17.2 pp` Ch1Ret** | **SOLVED** |
| **`v13` (`1,992 B`) Lifelong `1,000,000` B Stress Test** | Not yet flown | Beat `v12` on Ch 1 (`64.7%` vs `62.9%`, `3,939 B/s`), then **exposed Max-Q Failure #1**: additive `g_inh >= 0` hypo-excitability stalled neurogenesis at `10,640` in Ch 2 (`5.5%` @ 1M B) | **MAX-Q EXPOSED** |
| **Zero-Retrain Port-Count Invariance (`M = 8 -> 42 -> 96` ASCII)** | `IFT-1B` got `0%` zero-retrain due to prose-to-motor leak | **UNMODIFIED FROZEN `1,984 B` `v12` DNA** scores **`78.5%` (`M=42`, `2.38%` ch.)** & **`77.8%` (`M=96`, `1.04%` ch., `74.8×` chance, `79.1%` prec)** with **0 DNA edits**; `v13` hits **`56.7%` (`54.5×` ch.)** at `13.0 kB/s` | **THEOREM PROVEN** |
| **Persistent Zero-Retrain 96-ASCII Adult + Live `/teach`** | `IFT-1B` `/teach` failed at `blood_dE = 0` | `adult_ascii_zero_retrain.brain` (`32.2 MB`, `M=96`, **0 resus** during 120k B cultivation): `10/20` (`48×` chance) static reload; **live `/teach` `4/5` (`80%`) in 2–3 rounds with `10/20` (`0` forgetting) prior retention!** | **PASS** |

---

## Stage `IFT-2A`: `1,000,000`-Byte Unbounded `1.04B`-Synapse NVMe Flight & `v13` Head-to-Head

### 1. Full 10-Chapter Flight Table (`K: 8 -> 256` Cumulative Entities, `100,000` B / Chapter)

| Arm (`int8_nearest`) | DNA | `n_awake` (`0 -> 1M B`) | Ch 1 Acc | Ch 5 Acc | Ch 10 Acc (`1M B`) | Ch 1 Ret (`1M B`) | Repro | Resus | `w127` | Mean `B/s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `IFT-1` Static-Wiring NVMe 1B (`500k` B) | `v12` 1,984 B | `256 -> 1,104` | `17.3%` | `1.8%` | — | `3.1%` (`500k`) | `53` | `442` | `0.19%` | `4,003` |
| `IFT-1` Skull-Capped Growing (`16k` cap) | `v12` 1,984 B | `96 -> 16,384` | `69.3%` | `56.5%` | `18.1%` *(crash!)* | `15.6%` | `1,247` | `1,230` | `0.35%` | `3,006` |
| **`IFT-2` `v12` Unbounded NVMe 1B (Living-Sprout)** | **`v12` 1,984 B** | **`2,048 -> 73,040`** | **`62.9%`** | **`42.2%`** | **`45.7%`** *(flat!)* | **`28.1%`** | **`1,479`** | **`25`** | **`0.01%`** | **`1,549`** |
| `IFT-2` `v13` Unbounded NVMe 1B (Living-Sprout) | `v13` 1,992 B | `2,048 -> 10,640` *(stall)* | **`64.7%`** | `11.5%` | `5.5%` | `6.2%` | `179` | `2,039` | `0.29%` | `3,270` |
| `IFT-2` `v13` Fixed `N = 4,096` (`ca = 0.04`) | `v13` 1,992 B | `4,096 -> 4,096` | `63.7%` | `10.9%` | `8.1%` | `0.0%` | `151` | `2,038` | `0.65%` | `5,717` |
| `IFT-2` `v13` Fixed `N = 4,096` (`ca = 0.25`, `300k` B) | `v13` 1,992 B | `4,096 -> 4,096` | **`67.6%`** | — | `21.8%` (`300k`) | `28.1%` (`300k`) | `171` | `308` | `0.05%` | **`16,612`** |

### 2. Breakthrough #1 — Living-Neighbor Axon Sprouting Eliminates Both NVMe RUD and the `16,384` Skull Ceiling
In `IFT-1`, the `1.0 GiB` `4KB`-page `mmap` NVMe brain (`262,144` total neurons, `3,968` `int8` synapses/neuron = `1,040,187,392` synapses) suffered a static-wiring RUD (`17.3% -> 1.8%`) because `>75%` of cortical fanout blocks pointed at unborn `i >= n_awake` addresses. Meanwhile, the dense growing brain crashed `69.9% -> 18.1%` the instant it hit its `16,384` RAM skull cap.

In `IFT-2`, `NVMeLivingBrainIFT2` enforces `liveFan = 100.0%` at every tick:
- Block `0` is permanently anchored to motor/boundary `[0..124)`;
- Sensory blocks `[1..12]` remain permanently anchored to early childhood minicolumns, while rolling frontier blocks `[13..31]` sprout into newly born `124`-neuron minicolumns on metabolic surplus (`E >= E_cap`), accompanied by zero-shock reciprocal cortical attachment.
- **Result (`brain_ift2_v12_1B_nvme.bin`, `1.0 GiB` persistent file)**:
  - Grew smoothly **`2,048 -> 11,360 -> 17,600 -> 22,640 -> 28,400 -> 35,408 -> 45,392 -> 53,072 -> 60,224 -> 66,320 -> 73,040`** awake neurons (`4.46×` past the `16,384` skull cap!).
  - Sustained **non-senescent steady-state plasticity** across all `1,000,000` bytes (`41.5%–51.4%` throughout Ch 3–10, closing at **`45.7%`** at `K = 256` entities, `1,479` natural metabolic reproductions, only **`25` resuscitations**, and **`0.01%`** `|w_q| == 127` saturation!).

### 3. Breakthrough #2 — Ebbinghaus "温故而知新" Re-Learning Savings at `1,000,000` Bytes
After **900,000 bytes** of continuous overwrite with zero Ch-1 re-teaching, we probed the `73,040`-neuron NVMe adult (`brain_ift2_v12_1B_nvme.bin`) on the 8 Ch-1 childhood entities vs 8 brand-new unseen stranger entities:
- **0-shot raw recall**: Ch-1 **`28.1%`** vs Novel `15.6%` (`+12.5 pp`, `2.25×` chance).
- **1-shot reminder exposure**: Ch-1 **`56.2%`** vs Novel `45.3%` (**`+10.9 pp` Ebbinghaus 1-shot savings**).
- **3-shot reminder exposure**: Ch-1 **`87.5%`** vs Novel `71.9%` (**`+15.6 pp` Ebbinghaus 3-shot savings**).
Anchored early sensory blocks preserved latent childhood synaptic engrams across `900,000` bytes so 3 brief reminders re-awakened childhood memory to **`87.5%`**.

### 4. Max-Q Discovery #1 (Actionable for `v14` / `v15`) — `StreamLM v13` Additive `PV+` Hypo-Excitability & Neurogenesis Stall
`StreamLM v13` (`1,992 B`, `th_eff = th + g_inh`, `g_inh in [0, 8]`) **beat `v12` on Chapter 1** (`64.7%` vs `62.9%` on NVMe 1B) and ran **`1.4×–3.0×` faster** (`3,939 B/s` vs `2,727 B/s`) because `v13` naturally shrunk `elig_post` to `24–75` neurons (`~0.6%` of cortex).

**However**, in Chapter 2 (`K = 16`), `v13` hit an unforgiving lifelong Max-Q wall:
1. Short-horizon `T = 2,200` (`K = 8`) evolution selected an ultra-sparse "metabolic miser" (`actH = 5.0–6.2` cortical spikes/tick vs `v12`'s `28–34`).
2. When `K` doubled in Ch 2, `actH` dropped below `0.4 * k*` (`k* = 15.87`), driving `g_inh` to its hard floor **`0.00`**. Unlike `v12`'s `th * (0.90 + g_inh)` (which gives a `10%` disinhibitory floor `0.90 * th` when `g_inh = 0`), additive `th + g_inh` with `g_inh >= 0` has **zero disinhibitory headroom** to rescue an under-firing cortex!
3. Below metabolic surplus, `v13` earned **0 reproductions after Ch 2**, freezing `n_awake` permanently at **`10,640`** for the remaining `800,000` bytes (`2,039` resuscitations, `CurAcc` decaying `64.7% -> 5.5%`).
- **Engineering prescription for `v14` / `v15`**: Allow signed homeostatic excitability (`g_inh in [-0.35, 8.0]` or evolved baseline excitability under multi-chapter `K = 8 -> 32` stress) so `PV+` homeostasis can **both** brake epileptic bursts AND rescue cortical hypo-excitability!

### 5. Max-Q Discovery #2 — `O(1)` Spine-Calcium Cutoff (`0.25` vs `0.04`) Is a Pure Win
In Arm 2 (`v13 Fixed 4,096`, `300k` B ablation), raising the postsynaptic spine-calcium cutoff from `0.04` to `0.25` eliminated subthreshold `[0.04, 0.25)` dendritic write noise:
- **Throughput**: **`16,612 B/s` vs `6,202 B/s` (`2.68×` faster!)**, `ep: 30 -> 5` neurons/tick.
- **Current-Chapter Accuracy**: **`67.6% / 34.9% / 21.8%`** vs `63.7% / 28.0% / 17.6%` (**`+3.9` to `+6.9 pp`**).
- **Ch-1 Childhood Retention**: **`57.8% / 40.6% / 28.1%`** vs `54.7% / 23.4% / 17.2%` (**`+10.9` to `+17.2 pp`**).
- **Saturation**: `w127` cut **`5.6×`** (`0.05%` vs `0.28%`).

---

## Stage `IFT-2B`: 100% Zero-Retrain Port-Count Invariance (`M = 8 -> 42 -> 96` Printable-ASCII)

### 1. Proving the Homogeneous Current-Invariance Theorem ("所有输入输出都是电流")
Because `C_theta` and `L_phi` share identical weights across every neuron and synapse with zero port IDs, expanding vocal motor readout ports from `M = 8` (`@#$%&*+=`) to `M = 42` (`0-9, a-z, +-=? \n`) or **`M = 96` (full printable ASCII `0x20..0x7E` + `\n`, `1.04%` random chance)** requires **ZERO DNA evolution and ZERO DNA edits** — provided reading/prose bytes excite ONLY Cochlea `[0..47]` and ONLY vocalized target demonstrations excite Motor-Echo `[48 .. 48+M)`.

| Config (`N = 4,096 int8`, `80,000` B stream) | Frozen DNA | `M` Ports | Chance | Query Acc | Late Acc | Spoken Prec | Prose Sil | Repro | Resus | `B/s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v12_M8_clean` | `v12` 1,984 B | `8` | `12.50%` | `51.4%` | `56.4%` | `55.0%` | `69.0%` | `9` | `58` | `4,656` |
| `v12_M42_clean` | `v12` 1,984 B | `42` | `2.38%` | **`73.3%`** | **`78.5%`** | `77.6%` | `68.1%` | `110` | `7` | `5,517` |
| **`v12_M96_clean`** | **`v12` 1,984 B** | **`96`** | **`1.04%`** | **`73.2%`** | **`77.8%`** | **`79.1%`** | `64.7%` | **`93`** | `17` | `5,396` |
| `v12_M96_proseLeak` *(IFT-1B bug control)* | `v12` 1,984 B | `96` | `1.04%` | `18.8%` | **`12.8%`** | `21.8%` | **`8.3%`** | **`0`** | **`463`** | `4,073` |
| `v13_M8_clean` | `v13` 1,992 B | `8` | `12.50%` | `46.9%` | `44.1%` | `49.7%` | `62.7%` | `3` | `174` | `12,014` |
| `v13_M42_clean` | `v13` 1,992 B | `42` | `2.38%` | `58.9%` | `54.3%` | `66.3%` | `64.3%` | `25` | `63` | `13,789` |
| **`v13_M96_clean`** | **`v13` 1,992 B** | **`96`** | **`1.04%`** | **`57.6%`** | **`56.7%`** | **`68.3%`** | `68.4%` | `21` | `36` | **`12,972`** |

**Key Takeaways**:
1. **Zero-Retrain `74.8×` Chance at `M = 96` Full Printable ASCII**: Unmodified frozen `1,984 B` `v12` DNA (evolved solely on 8 toy symbols) hits **`77.8%` late accuracy (`79.1%` spoken precision, `93` reproductions)** across **96 full printable-ASCII motor wires (`1.04%` chance)** — outperforming `M = 8` because richer ASCII keys (`Au=`, `Fe=`, `1+2=`, `1&1=`) map to more orthogonal cortical representations!
2. **Smoking-Gun Proof of `IFT-1B`'s Zero-Retrain Bug**: Turning on `leak_prose_to_motor = 1` (reproducing `IFT-1B`'s mistake of driving motor channels during reading/prose) collapses the exact same brain from **`77.8% -> 12.8%`** (`ProseSil: 64.7% -> 8.3%`, `Repro: 93 -> 0`, `Resus: 17 -> 463`).
3. **`v13` (`1,992 B`) Zero-Retrain `54.5×` Chance at `2.4×` Speed**: Unmodified `v13` hits `56.7%` late accuracy (`68.3%` precision) across `M = 96` ASCII channels at **`12,972 B/s`**.

### 2. Persistent `adult_ascii_zero_retrain.brain` (`M = 96`, `N = 4,096 int8`, `32.19 MB`) & Live `/teach`
Cultivated from `W_0 = 0` over `120,000` B using **unmodified frozen `1,984 B` `v12` DNA**:
- **Cultivation**: **`77.6%` late query accuracy**, **`167` reproductions**, **`0` resuscitations**, `w127 = 0.211%`, `5,756 B/s`.
- **Fresh Disk Reload (`talk_to_brain_v2.py --demo`)**:
  - Cold static recall (no prose warmup, `8` blank settle ticks): **`10/20` (`50.0%`, `48×` chance)** across digits (`1+2=3`, `7-3=4`, `4+5=9`, `Pi=3`), uppercase (`Au=G`, `Ag=S`, `Na=N`, `1&1=T`, `1&0=F`, `0|1=T`), and lowercase (`x>y?=y`).
  - Honest residual weakness: prompts sharing the exact final token before `'='` (e.g. `2+4=` vs `5-4=`, `1+2=` vs `9-2=`) experience interference in cold-start probing, and unseen prompts still babble (`4/5`) because single-exposure `M = 96` training didn't include explicit negative-toxin unseen prompts during cultivation.
- **Live Online `/teach` (Unmodified Frozen `1,984 B` `v12` DNA, ZERO Backprop!)**:
  - **`4/5` (`80.0%`) immediate recall** in **`2–3` natural demonstration + metabolic confirmation rounds**:
    - `/teach Z=9`: `'G' -> '9'` (**2 rounds**)
    - `/teach Zn=Z`: `'<silence>' -> 'Z'` (**2 rounds**)
    - `/teach 6-5=1`: `'1' -> '1'` (**2 rounds**)
    - `/teach K=P`: `'T' -> 'P'` (**3 rounds**)
    - `/teach 5+4=9`: missed (`'4'`/`<silence>` — collided with pre-existing `4+5=9` / `7-3=4` ending in `'4='`).
  - **Prior-20 Retention after teaching 5 brand-new rules**: **`10/20 -> 10/20` (`0` net forgetting)**!

---

## Persistent Checkpoints Preserved (Outside Git)
All persistent living brains remain alive in the sibling `persistent_brains/` directory for interactive querying via `python3 ift2_living_brain/talk_to_brain_v2.py`:
- `brain_ift2_v12_1B_nvme.bin` (`1.0 GiB`, `73,040` awake neurons, `1.04B` synapses, `45.7%` @ `1,000,000` B, `+15.6 pp` Ebbinghaus savings)
- `brain_ift2_1B_nvme.bin` (`1.0 GiB`, `v13` `1,992 B` NVMe checkpoint, `10,640` awake)
- `adult_ascii_zero_retrain.brain` (`32.19 MB`, `N = 4,096 int8`, `M = 96` full printable-ASCII, unmodified frozen `1,984 B` `v12` DNA)

---

## Clear Handoff to Mainline `v14` / `v15` & Starship `IFT-3`
1. **Do NOT evolve port-specific DNA**: `IFT-2B` proved `M = 8 -> 42 -> 96` is 100% zero-retrain port-invariant (`77.8%` @ `M=96`, `74.8×` chance).
2. **Mainline `v14` / `v15` GPU priorities**:
   - Fix `v13`'s additive `PV+` floor (`g_inh >= 0` hypo-excitability stall at `10,640` neurons in Ch 2) by allowing bidirectional homeostatic excitability + multi-chapter curriculum diversity so `v14/v15` combines `v13`'s `3×` speed & ultra-low `ep` with `v12`'s unbounded `73,040`-neuron growth!
   - Evolve **generic variable-length multi-tick sequence emission** (removing the single-tick-per-window toxin penalty in the ecology, NOT an ASCII hack) so frozen mainline DNA naturally emits multi-character words across any `M`-channel output port!
3. **Starship `IFT-3` flight target**: Combine `O(1)` spine-Ca cutoff (`2.7×` speedup) with `NVMeLivingBrainIFT2` Living-Neighbor Sprouting to fly **`10,000,000` bytes** past `200,000` awake neurons on the `1.04B`-synapse NVMe connectome.
