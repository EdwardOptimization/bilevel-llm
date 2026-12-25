# Bilevel-LM: Zero-Softmax Continuous Local-Optimizer Language Brain

📄 **Technical Report**: [**PDF (`paper/bilevel_lm_streaming_language.pdf`)**](paper/bilevel_lm_streaming_language.pdf) · [**Markdown (`paper/bilevel_lm_streaming_language.md`)**](paper/bilevel_lm_streaming_language.md) · [**LaTeX (`paper/bilevel_lm_streaming_language.tex`)**](paper/bilevel_lm_streaming_language.tex) · **Full `v1 → v7` Experimental History**: branch [`research/experiments`](../../tree/research/experiments)

### 4-Repository Research Program
| Role | Repository | Core Focus |
|---|---|---|
| **Flagship Paper** | [**`scaling-local-optimizers-up`**](https://github.com/EdwardOptimization/scaling-local-optimizers-up) | *Scaling Local Optimizers Up: From Zero-Retrain Deployment Power Laws to Minimal Digital Phylogeny* |
| **Embodied Phylogeny Paper** | [**`streamdna`**](https://github.com/EdwardOptimization/streamdna) | *StreamDNA*: `Pure-2-Cell` (`1–8 KB`) 6-stage physical digital phylogeny (`v9.1`), neutral gene duplication, zero-shot 3D & AV exams |
| **Language Technical Report (This Repo)** | [**`bilevel-llm`**](https://github.com/EdwardOptimization/bilevel-llm) | Streaming language (`1–16 KB`), `64×` (`D = 64 → 4,096`) width power laws ($R^2 = 0.9981$), peripheral-free `Byte-256` (`4.432 BPB`) |
| **3D Body & Speech Technical Report** | [**`basic-mind`**](https://github.com/EdwardOptimization/basic-mind) | `252–552 B` 3D MuJoCo self-healing bodies (`30 s` amputation $p = 5.02\times 10^{-5}$), `24-DoF` dexterous hands, `16 kHz` inner speech |

---

## Overview

`Bilevel-LM` tests whether a **compact, backprop-free, Softmax-free *local* optimizer (`1.04–16.2 KB` of immutable rule parameters)** can learn to train blank/random neural networks online on streaming language—and scale across runtime width (`D = 64 → 4,096`, `64×`), depth (`L = 2 → 8`), autonomous output stopping, and rule capacity itself (`1 → 2 → 4 → 8 → 16 KB`).

Inside the plastic brain core (`core/continuous_brain_v5.py`, `core/continuous_brain_v6.py`, `core/continuous_brain_v7.py`), there is strictly **zero backpropagation (`torch.no_grad()` deployment)**, **zero Softmax**, **zero attention**, **zero token embeddings**, and **zero NLMS**. Every neuron and synapse executes one shared **3-cell local plasticity program**:
1. **$C_\theta$ (`9 → h_c → 6`)**: Neuron dynamics, input coupling gate `beta_in`, block-local competition thresholds, and spontaneous noise.
2. **$L_\phi$ (`8 → h_l → 3`)**: Strictly presynaptic-local 3-factor metaplastic rule updating synaptic weights $w$ and consolidation traces $m \in [0, 0.96]$ via $(1 - m)$ protection.
3. **$G_\omega$ (`6 → h_g → 1`)**: Branchless scalar output gate $g_{\text{out}} \in [0, 1)$.

> **Full Peripheral Disclosure**: The **raw byte tracks** (`D_0 = 8` binary bits in `v6` and `D_0 = 256` 1-hot bytes in `v7`) are 100% peripheral-free and Softmax-free end-to-end. The **64D sentence-concept track** (`D_0 = 64`) uses an *external, frozen* backprop-trained Transformer autoencoder (`data/concept_peripheral_v4.py`) strictly to map English text to/from isotropic unit-sphere vectors $\mathbf{z} \in S^{63}$, cleanly outside the plastic core.

---

## Branch Structure

- **`main` (this branch)**: Clean zero-crutch release (`v5` vectorized BPTT + `v6` end-to-end backprop-free PGPE + `v7` Staged `B → A` `1–16 KB` & `64×` `D = 64 → 4,096` ultra-wide deployment sweep + 5-part baseline/defusal suite, all SHA-256-verified frozen `.bin` rules, automated verification gates, and blind-audit JSONs/figures).
- **`research/experiments`**: Full chronological evolution across **`v1 → v2 → v3 → v4 → v5 → v6 → v7-defusal → v8 (v7 1–16 KB & 64× ultra-wide)`** (preserving all earlier prototypes, cone-collapse diagnostics, and dead-seed failures transparently).

---

## Key Empirical Results (All-3-Seed Unfiltered Means ± Sample SD `ddof = 1`, `torch.no_grad()`)

![v5 BPTT vs v6 PGPE Across 4 Scaling Axes](media/fig6_bptt_vs_pgpe_scaling.png)

### 1. Zero-Retrain 8× Width Scaling & Power-Law Fits (`v6 Base 2.03 KB`, Trained at `D = 64`, Matched `B = 8`)

| Runtime Width | 64-Pair Continual `Cos` | 64-Pair `Top-1` | Unseen `wiki_test` Gate 4c `Cos` | Gate 4c Open-Ended `Token F1` (No Bank) | Gate 4c `ExactNN` |
|---:|---:|---:|---:|---:|---:|
| `D = 128` | `+0.643 ± 0.048` | `79.0 ± 18.7%` | `+0.844 ± 0.091` | `42.9 ± 11.7%` | `79.9 ± 17.3%` |
| `D = 256` | `+0.769 ± 0.029` | `92.8 ± 10.8%` | `+0.897` | `53.8 ± 4.5%` | `93.8%` |
| `D = 512` | `+0.864 ± 0.016` | `99.2 ± 1.5%` | `+0.933 ± 0.021` | `66.2 ± 0.7%` | `95.8 ± 5.5%` |
| **`D = 1024`** | **`+0.902 ± 0.019`** | **`99.7 ± 0.2%`** | **`+0.948`** | **`66.6 ± 5.4%`** | **`97.2%`** |
| **Power-Law Fit** | $0.984 - 10.70 D^{-0.709}$ (**$R^2=0.9973$**) | $R^2=0.9963$ | $0.974 - 6.21 D^{-0.796}$ (**$R^2=0.9983$**) | $R^2=0.9648$ | **$R^2=0.9980$** |

*Qualitative example (unseen `wiki_test`, post-wipe `u = h = 0`, zero candidate bank, `s101`):*
- Cue `"Boulter is an English film ,"` → GT `"television and theatre actor ."`
  - `D = 128`: `"television series the rolemugor ."` (`F1 = 0.40`)
  - **`D = 512` (zero retrain)**: **`"television and theatre actor ."` (`F1 = 1.00`, verbatim)**

### 2. Local-Optimizer Capacity Scaling (`1.04 KB → 2.03 KB → 4.02 KB`) & Zero-Order PGPE vs. BPTT

| System / Rule Size | Live Seeds | Gate 1 `C64` (`cos`) | Gate 1 `A8` Raw Bytes (`bit` / `BPB`) | Gate 2a `Earliest A` (`cos` / `Top-1`) | Unbiased Active `M` Ratio | Gate 2b `4-Doc Wiki` (`mean` / `Doc 1`) |
|---|---:|---:|---:|---:|---:|---:|
| `Static` | `3/3` | `+0.000` | `43.7%` / — | `+0.000` / `6.2%` | — | `+0.000` / `+0.000` |
| `Tuned Delta (lr=0.08)` | `3/3` | **`+0.279`** | **`73.6%`** / `5.97` | `+0.615` / `81.9%` | — | `+0.571` / `+0.542` |
| `v6 Base no_m (m==0)` | `3/3` | `+0.252` | `71.6%` / — | `+0.506` / `60.4%` | `1.00×` | `+0.490` / `+0.363` |
| **`v6 Small (1.04 KB)`** | **`3/3`** | `+0.233` | **`73.6%`** / `6.07` | `+0.512` / `49.8%` | `2.08 ± 0.57×` | **`+0.711`** / **`+0.776`** |
| **`v6 Base (2.03 KB)`** | **`3/3`** | `+0.254` | `73.5%` / `6.22` | **`+0.776`** / **`95.0 ± 2.0%`** | `2.36 ± 0.68×` | `+0.576` / `+0.654` |
| **`v6 Large (4.02 KB)`** | **`3/3`** | `+0.271` | `73.5%` / `6.15` | `+0.733` / **`95.0 ± 6.0%`** | **`3.12 ± 1.52×`** | `+0.537` / `+0.581` |
| *Ref: `v5 Base (BPTT)`* | `3/3` | `+0.268` | `69.5%` / — | `+0.556` / `69.4%` | — | `+0.329` / `+0.258` |

### 3. Strengthening Suite: Modern Baselines, Always-Learning, Controlled Multimodal `M=1..4` & Quantization (`results/reviewer_defusal_v6.json`)

![5-Part Reviewer Defusal & Strengthening Suite](media/fig7_reviewer_defusal.png)

- **Head-to-Head Modern Baselines (Same Peripheral & Raw Bytes)**:
  - **`v6 Base (2.03 KB)` outperforms both `TTT-Linear` and `Gated DeltaNet`** on `C64` (`+0.254` vs. `+0.238 / +0.236`), raw bytes (`73.5%` vs. `72.5% / 72.8%`), Gate 2a Earliest A (`+0.776` vs. `+0.585 / +0.510`), and Gate 4c unseen Wiki OpenGen (`66.2%` F1 vs. `26.4% / 44.7%`).
  - **Honest boundaries**: Second-order $O(D^2)$ non-local `Online RLS` wins linear-associative recall (`+0.827` / `89.2%` F1) while collapsing on streaming text (`+0.141`, `6.59 BPB`); an offline backprop causal Transformer (`422K–495K` static params) wins static byte prediction (`3.13 BPB`) yet drops to `0.0%` ExactNN (`7.1%` F1) after context reset because frozen weights cannot learn online.
- **Always-Learning Control (`learn = True` on Every Tick, Zero External Oracle Mask)**: `v6 Base` retains `+0.666` on Earliest A—still beating Always-Learning `Delta` (`+0.494`) and Oracle-Mask `Delta` (`+0.615`), with Gate 2b unchanged (`+0.579`).
- **True Gated Emission Rate (Zero Fallback)**: `100.0%` on Gate 4a (`det` and `amb`).
- **Controlled Multimodal Ambiguity Cost (`M = 1 → 4`, zero pretrained encoder confound)**: Passes to `80%` Top-1 drop `>16 → 10.6 → 7.5 → 6.3` (`>2.7×` faster), and post-wipe Top-1 climbs **`37.9% → 69.7% → 74.9% → 78.1%` (`+40.2 pp`)**.
- **Low-Precision Plasticity (`FP32 / FP16 / BF16 / INT8 / INT4 ± Stochastic Rounding`)**: `FP16/BF16` are **100% lossless**; **`INT8` (+ SR)** retains `73.5%` raw bytes and `76.5%` Top-1 (`INT8-RN` Earliest A `+0.769`); post-hoc `INT4` fails on 64D metaplasticity (while `INT4-SR` rescues raw bytes `50.5% → 70.5%`), motivating quantization-aware outer evolution (QA-PGPE).
- **Honest Negative on Depth Attribution**: Across `L = 2..8`, `v6 Base` reaches `63.9–68.1%` on `gap = 6` (`s101` `97.2%`), but `No-TD` ablation is statistically identical (`td_gain ≈ 0`), showing shallow membrane persistence solves this benchmark rather than multi-hop top-down modulation.

### 4. `v7` Staged `B → A` (`1 → 16 KB`), Raw `Byte-256 BPB` & **`64×` Ultra-Wide Zero-Retrain Deployment (`D = 64 → 4,096`)** (`results/summary_v7.json`, `results/ultrawide_scaling_v7.json`)

![v7 Deep Byte-256 BPB & 1-16 KB Capacity Scaling](media/fig8_v7_deep_bpb_and_16kb_scaling.png)
![v7 64x Ultra-Wide Zero-Retrain Deployment Scaling D=64..4096](media/fig9_ultrawide_64x_scaling.png)

- **Raw `Byte-256` Online `BPB` (`0` Softmax, `0` Backprop)**: Lifting the raw-byte boundary from `8-bit` binary to `256`-way 1-hot continuous streams drops single-pass online `BPB` from `v6`'s `6.071` to **`4.544 ± 0.036`** (`L3`, `Q4 = 4.172`) on **`v7 4 KB`** — reaching **`4.432` (`Q4 = 4.03`)** at `D = 256` (`131K` plastic `W_td` synapses) and **`4.475` (`Q4 = 4.02`)** at `D = 512` (`393K` plastic synapses, apples-to-apples with the `495K`-param offline Transformer's `3.130 BPB`), beating blank-born projection-free **`TTT-Linear` (`5.131`)**, **`Gated DeltaNet` (`5.129`)**, and blank-born **Online Byte Unigram (`4.800 BPB`, `Q4 = 4.63`)** while honestly trailing symbolic **Online Byte Bigram (`4.293 BPB`) / Trigram (`4.136 BPB`)** (`results/tier1_powerlaw_and_ngram_v7.json`).
- **Honest `1 → 16 KB` Fixed-Environment Saturation Boundary**: Under a fixed text-stream complexity and from-scratch search, `1 → 2 → 4 KB` improves monotonically (`L3 BPB: 4.691 → 4.627 → 4.544`, Gate 2a `mean_top1: 60.5% → 69.1% → 83.8% → 85.6%` at `8 KB`), whereas `8 → 16 KB` saturates with higher outer-search seed variance (`8 KB Staged`: `4.693 ± 0.303` due to 1 outlier seed `5.042` vs `4.529/4.507` on `S202/S303`; `8 KB pure PGPE`: `4.570 ± 0.031`; `16 KB`: `4.722`).
- **`64×` Ultra-Wide Zero-Retrain Scaling (`D = 64 → 4,096`, Frozen `v7 4 KB` Trained ONLY at `D = 64`, `n = 3`, `ddof = 1`, Physically Constrained $y_\infty \le 1.0$ Fits in `results/tier1_powerlaw_and_ngram_v7.json`)**:
  - **`256-Pair` 4-Domain Conflicting Memory (`u = h = 0` wipe)**: `30.9% → 46.5% → 61.3% → 71.7% → 81.6% → 94.1% →` **`99.5 ± 0.1%` Top-1** (constrained $y_\infty = 1.000$ $R^2_{\text{con}} = 0.9614$, log-linear `0.9850`; cosine `0.310 → 0.781`, **$R^2_{\text{con}} = 0.9915$**, held-out MAE `0.029` / MAPE `3.80%`).
  - **`512-Pair` 4-Domain Conflicting Memory**: `16.5% → 27.5% → 42.1% → 51.4% → 58.6% → 68.1% →` **`81.6 ± 15.4%` Top-1** (`Earliest A = 99.2%`, constrained **$R^2_{\text{con}} = 0.9752$**, cosine **$R^2_{\text{con}} = 0.9855$**).
  - **`16-Doc` Real `WikiText-2` Continual Memory (`4×` Gate 2b)**: `4 KB` scales `0.343 → 0.672` (**$y_\infty = 0.890$, $R^2_{\text{con}} = 0.9982$**, held-out extrapolation MAE **`0.010` / `1.47%` MAPE**, beating log-linear `0.9793`); `2 KB` scales `0.296 →` **`0.725 ± 0.020`** ($R^2_{\text{con}} = 0.9863$, log-linear `0.9961`).
  - **Honest Short-Horizon Trade-Off**: On a single `T = 1,024`-tick raw-byte pass, `BPB` reaches its optimum at `D = 256–512` (`4.432`, `Q4 4.02`) and incurs a mild warm-up tax at `D = 2048–4096` (`4.640 / 4.717`) as `4M–16.8M` plastic synapses require longer streams to saturate.

---

## Quick Verification & Reproduction

```bash
# 1. Run automated anti-crutch, smoothness, permutation-equivariance & parity gates
python3 tests/test_anti_crutch_lm.py
python3 tests/test_anti_crutch_v7.py

# 2. (Optional) Rebuild WikiText-2 data & frozen concept peripheral locally (~571 MB, excluded from git)
python3 data/language_streams.py
python3 data/concept_peripheral_v4.py

# 3. Re-run strict torch.no_grad() blind audits using locked 1-16 KB .bin rules
python3 experiments/eval_all_gates_v6.py
python3 experiments/reviewer_defusal_suite.py
python3 experiments/eval_all_gates_v7.py
python3 experiments/ultrawide_scaling_v7.py
```

All frozen `.bin` rules (`v5`, `v6`, and `v7`, `1.04–16.2 KB`) are verified against SHA-256 manifests inside [`results/reviewer_defusal_v6.json`](results/reviewer_defusal_v6.json), [`results/summary_v7.json`](results/summary_v7.json), and [`results/ultrawide_scaling_v7.json`](results/ultrawide_scaling_v7.json).

---

## License

MIT License — see [`LICENSE`](LICENSE).
