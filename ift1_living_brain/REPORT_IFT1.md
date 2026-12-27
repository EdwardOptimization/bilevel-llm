# Starship IFT-1 Flight Test Post-Mortem: Persistent Growing `int8` + NVMe Block-Sparse Living Brain & Printable-ASCII Mouth

> **Flight Profile**: Strictly CPU + NVMe ONLY (`OMP_NUM_THREADS=16`, `CUDA_VISIBLE_DEVICES=""`, zero GPU/CUDA, zero Colab).  
> **DNA**: Homogeneous `1,984 B` Pure-2-Cell (`C_theta: 8->16->8`, `L_phi: 12->16->3`), zero tokenizers, zero Softmax, zero Attention, zero KV-cache, zero global `N_hid` threshold scaling (`StreamLM v12` local `PV+` somatic shunting homeostasis `g_inh` verified at exact `max|dfit| = 0.000e+00`, `max|dg_inh| = 1.45e-07` vs `v12` at `T = 500`).  
> **Verdict**: **Cleared the launch tower, cleared Max-Q in `int8` and 42-channel ASCII emergence, and exposed 6 exact lifelong scaling walls that never appear in short `T = 2,200` runs.**

![Starship IFT-1 4-Panel Flight Telemetry](results/fig_ift1_flight_test.png)

---

## 1. Executive Scorecard (What Cleared Max-Q vs. What Broke)

| System / Flight Milestone | Status | Hard Telemetry |
|---|---|---|
| `v12` Zero-`N_hid` `PV+` Homeostasis Parity (`T=500`) | **PASS** | `max|dfit| = 0.000e+00`, `max|dg_inh| = 1.45e-07` across `N=192..512`, `init=32..448` |
| `IFT-1A` `int8_nearest` vs `FP32` at `N=4,096` (`1M` B) | **PASS (`int8` crushes `FP32`)** | `int8`: `1,563` repros, `0.61%` `|w|=127`, `13,725 B/s` (`27.4×` faster) vs `FP32`: `423` repros, `15.88%` sat, `500 B/s`, `3,211` resuscitations |
| `IFT-1A` Growing `96 -> 16,384` Neurogenesis (`1M` B) | **PASS thru Ch 6 -> CEILING WALL** | Holds `55.6%–69.9%` `CurAcc` & `0.05%–0.06%` sat across `600k` B while growing; plunges `69.9% -> 34.7% -> 18.1%` the instant it hits `16,384` |
| `IFT-1A` Childhood Retention at `1,000,000` B (No Re-Teach) | **PARTIAL PASS** | Fixed `N=16,384 int8` holds **`37.5%`** (`3.0×` above `12.5%` chance) after `900,000` B of new chapters; `N=4,096 int8` suffers active overwrite (`7.8%`, `spk=77%`) |
| `IFT-1A` `1.0 GiB` 4KB-Page NVMe/mmap `1B`-Synapse Brain | **ENGINE PASS / WIRING RUD** | Exact `1,073,741,824 B` (`1.04B` syn) `mmap` runs real online `L_phi` at `3,780–4,619 B/s` (`500k` B), but static fanout wastes `>75%` slots while `n_awake=256->1,104` (`CurAcc: 17.3% -> 1.8%`) |
| `IFT-1B` 42-Ch Printable-ASCII Pure-2-Cell Emergence | **SINGLE-CHAR PASS / MULTI-CHAR WALL** | CPU `Sep-CMA-ES` (`300` gens, pure metabolic fitness): `valFit -98.2 -> +2,373.7`, `1ch=57.1%`, `multi 1st-char=88.2%`, `char-align=49.3%`. Reloaded `adult_ascii_brain.bin` (`32.2 MB`): `90%` spoken precision on 1ch (`8/20` exact, `10` silent), `100%` spoken / `75%` total 1st-char (`au=->g`, `h2o=->w`), **`0/12` full-word multi-char exact**, `87.5%` unseen silence |

---

## 2. Stage `IFT-1A`: 1,000,000-Byte Marathon & `1.04B`-Synapse NVMe Flight

All 7 arms used the **exact same frozen `1,984 B` `v12` DNA** (`v12_dend_armC_s1_seed303_H16.bin`, zero retraining) on a single 10-chapter continuous curriculum (`10 × 100,000 B = 1,000,000 B`, accumulating `K = 8 -> 24 -> 48 -> 72 -> 96 -> 128 -> 160 -> 192 -> 224 -> 256` deterministic mappings embedded in clean English prose). Chapter 1's 8 childhood mappings were **never re-taught after `100k` B** and were probed non-destructively (`FastStateSnapshot` clone, `plasticity_on=False`) at every `100k` checkpoint.

| Arm | Bytes | `n_awake` (`0 -> end`) | Ch 1 Acc | Ch 6 Acc (`600k`) | Ch 10 Acc (`1M`) | Ch1 Ret (`100k -> 500k -> end`) | Total Repro | Resusc. | `\|w\|=127` Final | `S2>=1` Final | Final `B/s` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **0. Unmodified Infant (native `v12` mitosis)** | `1,000k` | `96 -> 96` (`0` mitoses) | `58.4%` | `12.1%` | `7.4%` | `51.6% -> 25.0% -> 18.8%` | `166` | `759` | `40.36%` | `72.97%` | `59,362` |
| **1. Fixed Pool `N=256` (`int8_nearest`)** | `1,000k` | `256 -> 256` | `59.5%` | `15.9%` | `9.1%` | `32.8% -> 12.5% -> 4.7%` | `314` | `983` | `13.85%` | `53.48%` | `20,803` |
| **2. Fixed Pool `N=4,096` (`FP32`)** | `1,000k` | `4,096 -> 4,096` | `76.8%` | `10.1%` | `13.4%` | `57.8% -> 34.4% -> 20.3%` | `423` | `3,211` | `15.88%` | `58.24%` | `500` |
| **3. Fixed Pool `N=4,096` (`int8_nearest`)** | `1,000k` | `4,096 -> 4,096` | `76.0%` | `52.1%` | `21.1%` | `82.8% -> 14.1% -> 7.8%` | **`1,563`** | **`284`** | `0.61%` | `18.13%` | **`13,726`** |
| **4. Growing `96 -> 16,384` (`+16/surplus`, `int8`)** | `1,000k` | `96 -> 16,384` | `69.3%` | **`69.9%`** | `18.1%` | `67.2% -> 3.1% -> 15.6%` | `1,247` | `1,230` | **`0.35%`** | **`9.24%`** | `1,207` |
| **5. Fixed Pool `N=16,384` (`int8`, `268.4M` syn)** | `1,000k` | `16,384 -> 16,384` | `63.2%` | `27.9%` | `16.7%` | `59.4% -> 51.6% ->` **`37.5%`** | `1,038` | `1,561` | `0.48%` | `11.44%` | `578` |
| **6. NVMe `1B` `mmap` (`N=262,144`, `1.04B` syn)** | `500k` | `256 -> 1,104` | `17.3%` | `—` | `1.8%` (`500k`) | `0.0% -> 3.1%` (`500k`) | `53` | `442` | `0.19%` | `10.23%` | `3,780` |

---

## 3. Six Blunt Max-Q Findings (Real Lifelong Bottlenecks Exposed)

### Finding #1 — Frozen Short-Horizon `v12` DNA Never Triggers Native Mitosis
- **Evidence**: Across `1,000,000` bytes in Arm 0 (`native_mitosis_on=True`), `max_trophic_seen` peaked at `+0.1665` (well below the `0.5` mitosis threshold). **Total native mitoses = `0`**; the infant stayed locked at `n_awake = 96`, saturated **`40.36%`** of synapses at `|w_q| == 127` (`S2 = 72.97%`), suffered cortical excitability death (`actH: 0.3 -> 0.0`), and collapsed to `4.4%–12.1%` accuracy (`759` resuscitations).
- **Root Cause**: Evolving on short `T = 2,200`-byte lives rewards dodging `c_hid_maint` by clamping `trophic < 0.5`.
- **IFT-2 Fix**: Either evolve DNA over multi-chapter horizons where fixed small pools starve, or tie neurogenesis directly to metabolic surplus / local synaptic saturation pressure.

### Finding #2 — `int8_nearest` Beats `FP32` by `27.4×` in Speed and `3.7×` in Reproductions Over `1,000,000` Bytes
- **Evidence**: At `N = 4,096`, `FP32` and `int8_nearest` start nearly tied in Ch 1 (`76.8%` vs `76.0%`). By Ch 3 (`300k` B), `FP32` experiences **catastrophic lifelong arteriosclerosis**: sub-LSB prose drift pushes `|w| >= 3.984` saturation to `6.44% -> 15.88%` (`26×` higher than `int8`'s `0.61%`), `S2 >= 1` explodes to `58.24%`, `g_inh` surges to `3.24`, `CurAcc` dies at `10.1%–14.5%` (`3,211` resuscitations), and persistent `S1` tag bloat crashes CPU throughput **`8.2×` (`4,104 -> 500 B/s`)**.
- **Mechanism**: `int8_nearest`'s `±0.5 LSB` (`±0.01575`) quantization dead-zone acts as a **zero-cost metaplastic noise gate** that kills low-amplitude prose weight drift, holding `w127` at `0.61%`, keeping `CurAcc` at `78.2% -> 72.5% -> 66.1% -> 54.2% -> 52.1%` through `600k` B, and running **`27.4×` faster (`13,726 B/s` vs `500 B/s`)** at `1,000k` B.

### Finding #3 — Neurogenesis Prevents Aging Until the Hardware Skull Ceiling, While Fixed Large Pools Win Childhood Retention
- **Evidence**: Arm 4 (`Growing 96 -> 16,384`, `+16/surplus`) sustains `55.6%–69.9%` `CurAcc` across all 6 growth chapters (`100k..600k` B) while fresh minicolumns dilute saturation down to **`0.05%–0.06%`** (`24` resuscitations total through `600k` B). **The very chapter after hitting `N_max = 16,384` in Ch 6 (`69.9%`), neurogenesis stops and `CurAcc` plunges `69.9% -> 34.7% -> 19.0% -> 18.1%`** (`w127` jumps `6×` from `0.06% -> 0.35%`).
- **Complementary Trade-Off**: Fixed `N = 16,384` (Arm 5) loses current-chapter accuracy earlier (Ch 5: `27.4%` vs Growing `56.6%`), **yet dominates Chapter-1 Childhood Retention (`59.4% -> 43.8% -> 54.7% -> 34.4% -> 51.6% -> 40.6% -> 37.5%` at `1,000k` B)** because Chapter 1's engrams were distributed across `16,384` orthogonal neurons from birth, whereas Arm 4 squeezed Chapter 1 into infant neurons `[64..4,544)` that were heavily reused later.
- **IFT-2 Fix**: Combine **unbounded NVMe neurogenesis** (no `16,384` skull cap!) with **synaptic aging / metaplastic protection of high-`S2` childhood assemblies** so older neurons stop getting overwritten once fresh columns awaken.

### Finding #4 — Subthreshold Dendritic Spine Calcium (`elig_post`) Causes a `33×` Plasticity Edge Blowup at Scale
- **Evidence**: Profiling `N = 16,384` revealed that while `PV+` homeostasis keeps spikes sparse (`fire = 52.6`, `elig_pre = 93.9`), `v12`'s dendritic spine calcium threshold `th_ca = th_eff * sig(-2 * dend)` drops below the subthreshold membrane floor whenever `dend > 0`, activating `elig_post` on **`3,325` neurons (`20.3%` of cortex)** and forcing `L_phi` to evaluate **`288,177` edges/tick** (`33×` larger than `elig_pre^2`).
- **IFT-2 Fix**: Tie `th_ca` to a local homeostatic postsynaptic calcium budget (or raise the `0.04` spine cutoff / evolve `C_theta` with explicit plasticity-ATP cost) so `elig_post` scales `O(1)` alongside `fire` rather than `O(0.2 * N)`.

### Finding #5 — 4KB-Page NVMe `1B`-Synapse Brain: Engine Flew (`3.8–4.6 kB/s`), Static Developmental Wiring Starved
- **Evidence**: `../persistent_brains/brain_1B_nvme.bin` (`1,073,741,824 B` exact = `262,144` 4KB pages × `3,968` `int8` synapses = `1.04B` synapses) executed real online `L_phi` plasticity directly on `mmap(MAP_SHARED)` pages over `500,000` bytes at **`3,780–4,619 B/s`** with rock-steady `PV+` homeostasis (`actH = 11.0–12.6`, `w127 = 0.19%`).
- **Why Learning Stalled (`17.3% -> 1.8%`, `n_awake = 256 -> 1,104`)**: Pre-assigning static multiscale block addresses across `[0..262,144)` meant that while `n_awake = 256..1,104`, **`>75%` of each neuron's `3,968` outgoing slots pointed into dormant/unborn cortex (`i >= n_awake`)**, AND local cortical blocks overlapped near the low-index boundary—starving recurrent assembly formation.
- **IFT-2 Fix**: **Activity-guided developmental axon sprouting**—initialize every newly awakened neuron's 31 cortical block headers to point ONLY into currently awake minicolumns (`[0..n_awake)`), and dynamically rewire unused/zero-weight blocks onto newly born columns during sleep consolidation.

### Finding #6 — Stage `IFT-1B` Printable-ASCII Brain: Clean Single-Char & 1st-Char Emergence, Multi-Char Auditory-Loop Wall
- **Evolution & Escape from Mutism**: Ripping off `@#$%&*+=` and replacing them with **42 direct printable-ASCII motor-echo channels** (`0-9`, `a-z`, `+`, `-`, `=`, `?`, ` `, `\n` + glottis gate + self-emitted auditory feedback loop, `N_BND = 96`, exact `1,984 B` Pure-2-Cell DNA) initially exposed two immediate failure modes:
  1. Feeding Wikipedia prose onto the same 42 motor-echo channels drowned out Q&A facts `100:1` (`sil = 3.8%` babbling -> instant `Sep-CMA-ES` collapse to `100%` mutism).
  2. Standard `mu = 16/32` averaging blended `2` speaking explorers with `14` mutes, pulling the population back into silence.
  Switching to a clean conversational Q&A stream with `2*len+3` auditory-loop response windows, `v12`-style metabolic ramp (`E_toxin: 1.5 -> 14.0`), and **elitist `mu = 6` CPU `Sep-CMA-ES` (`300` gens, `16` CPU threads, pure metabolic fitness)** broke cleanly out of mutism:
  - Zero-Retrain `v12` DNA: `valFit = -98.2`, `1ch = 0.0%`, `multi 1st-char = 0.0%`, `sil = 11.6%`
  - Evolved Gen 150 (`N=384`): `valFit = +761.8`, `1ch = 24.7%`, `multi 1st-char = 56.3%`, `char-align = 16.1%`
  - Evolved Gen 300 (`N=384`): **`valFit = +2,373.7`**, **`1ch = 57.1%`** (`24×` chance), **`multi 1st-char = 88.2%`** (`37×` chance), **`char-align = 49.3%`**, `multi exact = 1.4%`, `listen_sil = 75.1%–78.6%`
- **Honest Adult Persistent Disk Brain Reload (`../persistent_brains/adult_ascii_brain.bin`, `32.2 MB`, `N=4,096 int8`, grown `3,072 -> 4,096` over `24,000` B at `8,340 B/s`, `76` reproductions)**:
  - **Seen Single-Char Arithmetic (`20` prompts)**: **`8/20` (`40.0%`) exact** (`2+4=->'6'`, `7-3=->'4'`, `4+5=->'9'`, `2+5=->'7'`, `3+6=->'9'`, `9-8=->'1'`, `4+4=->'8'`, `8-1=->'7'`), `1/20` stutter (`6-6=->'00'`), `10/20` silent, only `1/20` wrong char (`h=->'o'`, cross-association from `h2o=`). **Spoken precision: `9/10` (`90.0%`)!**
  - **Seen Multi-Char Factual Q&A (`12` prompts)**: **`9/12` (`75.0%`) exact 1st character (`100%` spoken precision!)**: `au= -> 'g'`, `h2o= -> 'w'`, `ag= -> 's'`, `na= -> 's'`, `o2= -> 'a'`, `sun= -> 's'`, `sky= -> 'bb'`, `red= -> 'f'`, `cat= -> 'p'`, `fe=/ice=/pi= -> ''`. **Full-word multi-char exact: `0/12` (`0.0%`)!**
  - **Unseen Held-Out Prompts (`8` prompts)**: **`7/8` (`87.5%`) silent** (`5+4=`, `9-2=`, `1+8=`, `cu=`, `co2=`, `moon=`, `dog=` -> `''`; only `6-1= -> '0'`).
  - **Live Passive Teaching (`12` reps at `blood_dE = 0`)**: `0/2` immediate recall (`teach('5+4=9') -> ''`, `teach('cu=copper') -> ''`), confirming `L_phi` evolved **3-factor reward-gated consolidation** (weak consolidation without dopamine/food `blood_dE` feedback).
- **Exact Diagnosis of the Multi-Char Autoregressive Wall**:
  1. **Self-Auditory Signal Attenuation**: Prompt cues (`"au="`) recruit a multi-character cortical assembly that pushes `cur[motor('g')]` to `0.49 > speak_th (0.32)`. After `'g'` is self-emitted, feeding `'g'` back through cochlea alone (with zero external motor-echo boost) yields `cur[motor('o')] ~ 0.18–0.28 < 0.32`, terminating emission after 1 character at `N = 4,096`.
  2. **Shared-Prefix State Ambiguity**: Even at `N = 384` (where `char-align = 49.3%` reaches ~2 chars/word), `'s'` begins `'silver'`, `'salt'`, and `'star'`. Without a persistent recurrent word-plan attractor (slow cortical state surviving across the 4–6 tick utterance), self-hearing `'s'` alone cannot select `'i'` vs `'a'` vs `'t'`.
  3. **Delimiter Saturation on Long Horizons**: Training `120k` B on a small `256`-neuron pool saturated `motor('=')` to `+127` because `'='` appeared in 100% of facts (`'======='` runaway).

---

## 4. Persistent Disk Brains Kept Alive for Interactive Use

All persistent brains are stored outside git in `../persistent_brains/` (kept alive, never auto-deleted):

| Persistent Brain File | Size | Architecture | Lifecycle |
|---|---:|---|---|
| `adult_ascii_brain.bin` | `32.2 MB` | `N=4,096 int8_nearest`, 42-ch Printable-ASCII mouth | Grown `3,072 -> 4,096` (`24k` B, `76` repros) — **ready for `talk_to_brain.py`** |
| `brain_1B_nvme.bin` (+ `.meta`) | `1.0 GiB` | `N=262,144` 4KB-page `mmap`, `3,968` `int8` fanout (`1.04B` syn) | `500,000` B online `L_phi` plasticity (`256 -> 1,104` awake) |
| `brain_growing_96_to_16384_int8.brain` | `513 MB` | `N=16,384 int8_nearest` (`268.4M` syn) | `1,000,000` B marathon (`96 -> 16,384`, `1,247` repros) |
| `brain_fixed_16384_int8.brain` | `513 MB` | `N=16,384 int8_nearest` (`268.4M` syn) | `1,000,000` B marathon (`37.5%` Ch-1 childhood retention at `1M` B) |
| `brain_fixed_4096_int8.brain` | `33 MB` | `N=4,096 int8_nearest` (`16.8M` syn) | `1,000,000` B marathon (`1,563` repros, `13.7 kB/s`) |

### Talk to the Persistent ASCII Brain
```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16
# Non-interactive honest demo transcript (seen single-char, multi-char, unseen, live teach):
python3 ift1_living_brain/talk_to_brain.py --demo

# Interactive REPL (try: 2+4=, 7-3=, 4+5=, au=, h2o=, ag=, red=, /teach, /info, /save):
python3 ift1_living_brain/talk_to_brain.py
```

---

## 5. `IFT-2` Engineering Action Plan (Fixing All 6 Max-Q Bottlenecks)

1. **Activity-Guided Axon Sprouting for `1B` NVMe Brains**: Point all 31 cortical block headers of every newly awakened neuron strictly into `[0..n_awake)` and rewire zero-weight blocks into newly born minicolumns during sleep consolidation so `1B` NVMe brains match or exceed dense `N=16,384` accuracy with `O(1)` 4KB paging.
2. **Postsynaptic Spine Calcium Homeostasis**: Constrain `elig_post` density to `O(1)` (`~2–3×` spike count, not `20%` of cortex) so `L_phi` stays strictly `O(K^2)` at `N = 65,536..262,144`.
3. **Unbounded NVMe Neurogenesis + `S2`-Protected Engrams**: Eliminate the `16,384` skull cap by pairing surplus neurogenesis with the `1B` NVMe substrate so Ch 7–10 never hit a ceiling, while evolving `L_phi` over multi-chapter childhood-retention objectives so high-`S2` childhood assemblies resist overwriting.
4. **Multi-Character Recurrent Speech (`IFT-2B`)**: Evolve Pure-2-Cell DNA with explicit multi-word disambiguation (shared prefixes like `sa`/`si`/`st`) and self-echo gain calibration (or `Meta-BPTT` warmup -> `CMA-ES` on CPU/GPU once `RTX 5080` is free) so multi-character completions chain cleanly past character 1 (`au= -> gold`, `h2o= -> water`) and stop on `\n`.
