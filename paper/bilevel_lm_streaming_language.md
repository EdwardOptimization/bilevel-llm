# Scaling Backprop-Free Local Optimizers in Continuous Streaming Language

**Technical Report (Streaming Language Wing) — `EdwardOptimization/bilevel-llm`**

> **Part of the 4-Repository Research Program:**
> - **Flagship Paper**: [`scaling-local-optimizers-up`](https://github.com/EdwardOptimization/scaling-local-optimizers-up)
> - **Embodied Phylogeny Paper**: [`streamdna`](https://github.com/EdwardOptimization/streamdna)
> - **Language Technical Report (This Report)**: [`bilevel-llm`](https://github.com/EdwardOptimization/bilevel-llm)
> - **3D Body & Speech Technical Report**: [`basic-mind`](https://github.com/EdwardOptimization/basic-mind)

---

## Abstract

We investigate whether a **compact, backprop-free, Softmax-free *local* optimizer (`1.04–16.04 KB` of immutable rule parameters)** can train blank/random neural networks strictly online (`torch.no_grad()`) on streaming language, and obey predictable deployment scaling laws without retraining the rule. Using a single 3-cell predictive-coding plasticity family ($C_\theta$ neuron dynamics & block routing, $L_\phi$ presynaptic-local 3-factor metaplasticity with $(1-m)$ consolidation, and $G_\omega$ continuous output gating) evaluated across peripheral-free raw byte streams ($D_0 \in \{8, 256\}$) and an external frozen unit-sphere sentence-concept peripheral ($\mathbf{z} \in S^{63}$), we report five empirical findings across unfiltered 3-seed blind audits (`ddof = 1`):
1. **Zero-Order PGPE & `Staged B → A` Eliminate Meta-Gradient Collapse**: Replacing truncated BPTT (`v5`) with zero-order PGPE (`v6`) eliminates dead-seed collapses (`9/9` live) and lifts unseen Wikipedia open-ended clause reconstruction (`Gate 4c`, no candidate bank) by **`+37.5 pp` Token F1** (`28.7% → 66.2%`, `95.8%` ExactNN). Combining brief meta-gradient warm-start with PGPE (`v7 Staged B → A`) unlocks `8–16 KB` rule search.
2. **`64×` Ultra-Wide Zero-Retrain Deployment Power Laws (`D = 64 → 4,096`, Physically Constrained $y_\infty \le 1.0$)**: Freezing `v7 4 KB` (trained solely at `D = 64`) and widening runtime width `64×` scales `256-Pair` 4-domain conflicting recall **`30.9% → 99.5 ± 0.1%`** (cosine `0.310 → 0.781`, constrained $R^2_{\text{con}} = 0.9915$, held-out MAPE `3.80%`; Top-1 $R^2_{\text{con}} = 0.9614$, log-linear `0.9850`), `512-Pair` **`16.5% → 81.6 ± 15.4%`** ($R^2_{\text{con}} = 0.9752$), and `16-Doc` real `WikiText-2` continual memory **`0.343 → 0.672`** ($y_\infty = 0.890$, $R^2_{\text{con}} = 0.9982$, held-out extrapolation MAPE **`1.47%`**, with `2 KB` reaching `0.725`).
3. **Outperforming Projection-Free Online Fast-Weight Layers & Online Byte Unigram**: On matched single-pass streams, frozen `2–4 KB` local rules beat blank-born projection-free `TTT-Linear` and `Gated DeltaNet` across streaming `C64` (`+0.276` vs `+0.238 / +0.236`), Earliest-Domain retention (`+0.822` vs `+0.585 / +0.510`), Gate 4c OpenGen (`66.2%` vs `26.4% / 44.7%` F1), and peripheral-free `Byte-256` (**`4.432 BPB` at `D = 256` / `4.475 BPB, Q4 = 4.02` at `D = 512` vs `5.131 / 5.129 BPB` and Online Byte Unigram `4.800 BPB`**), remaining superior to `Delta` under `Always-Learning`, while honestly trailing symbolic Online Byte Bigram (`4.293 BPB`) / Trigram (`4.136 BPB`) and offline Transformer (`3.130 BPB`).
4. **Fixed-Environment Rule-Capacity Saturation (`1 → 16 KB`)**: Under fixed single-stream task complexity, scaling `1 → 2 → 4 KB` monotonically lowers `L3 BPB` (`4.691 → 4.627 → 4.544`) and lifts conflict retention (`60.5% → 85.6%` at `8 KB`), whereas `8 → 16 KB` saturates with higher outer-search variance (`8 KB Staged`: `4.693 ± 0.303` due to 1 outlier seed `5.042` vs `4.529 / 4.507`; `8 KB pure PGPE`: `4.570 ± 0.031`; `16 KB`: `4.722`).
5. **Multimodal Grounding & Hardware Quantization**: Adding correlated continuous sensory channels (`M = 1 → 4`, zero encoder confound) cuts passes-to-80% by `>2.7×` and lifts post-wipe Top-1 **`+40.2 pp` (`37.9% → 78.1%`)**; live `(W, M)` plasticity is **100% lossless in `FP16/BF16`** and viable out-of-the-box in **`INT8 (+SR)`** (`73.5%` raw bytes, `76.5%` Top-1), while post-hoc `INT4` collapses.

---

## 1. Architecture & Anti-Crutch Verification

Inside `core/continuous_brain_v5.py`, `v6.py`, and `v7.py`, networks of widths $[D_0, D_1, \dots, D_{L-1}]$ initialize with random unit-norm bottom-up matrices $W_{\text{bu}}^{(l)}$ and strictly zero top-down temporal predictors $W_{\text{td}}^{(l)} = 0$, executing strictly under `torch.no_grad()` at deployment with zero Softmax, zero attention, zero token embeddings, and zero Layer-0 feedback loopback. Automated verification suites (`tests/test_anti_crutch_lm.py` `6/6 PASS`, `tests/test_anti_crutch_v7.py` `7/7 PASS`) confirm AST purity, external-only fitness, smooth boundary Lipschitz bounds (`2.49–3.20`), exact sensory permutation equivariance (`< 3e-8` FP32), and `0.00e+00` serialization/deployment parity.

---

## 2. Core Empirical Results (`n = 3` Seeds `101, 202, 303`, Unfiltered `ddof = 1`)

### 2.1 `64×` Zero-Retrain Ultra-Wide Deployment Scaling (`D = 64 → 4,096`)

| Width `D` | Plastic `W_td` Weights | `v7 4KB` `256-Pair` Top-1 / Cos | `v7 4KB` `512-Pair` Top-1 | `v7 2KB` `16-Doc Wiki` | `v7 4KB` `Byte-256` BPB (`Q4`) | Learn / Infer (`ms/t`) | Peak VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `64` | `12.3K` | `30.9 ± 9.3%` / `0.310` | `16.5 ± 2.3%` | `0.296 ± 0.057` | `4.483` (`4.10`) | `5.7 / 3.9` | `36 MB` |
| `128` | `49.2K` | `46.5 ± 18.4%` / `0.398` | `27.5 ± 7.6%` | `0.365 ± 0.054` | `4.435` (`4.05`) | `5.7 / 3.8` | `57 MB` |
| `256` | `131.1K` | `61.3 ± 27.8%` / `0.488` | `42.1 ± 24.1%` | `0.440 ± 0.044` | **`4.432`** (`4.03`) | `5.3 / 3.5` | `166 MB` |
| `512` | **`393.2K`** | `71.7 ± 24.4%` / `0.580` | `51.4 ± 35.7%` | `0.522 ± 0.037` | `4.475` (**`4.02`**) | `7.5 / 4.5` | `631 MB` |
| `1024` | `1.31M` | `81.6 ± 16.1%` / `0.661` | `58.6 ± 35.4%` | `0.606 ± 0.026` | `4.566` (`4.07`) | `15.8 / 8.7` | `1.48 GB` |
| `2048` | `4.72M` | `94.1 ± 4.7%` / `0.731` | `68.1 ± 27.3%` | `0.677 ± 0.017` | `4.640` (`4.09`) | `43.6 / 11.6` | `2.46 GB` |
| **`4096`** | **`17.83M`** | **`99.5 ± 0.1%` / `0.781`** | **`81.6 ± 15.4%`** | **`0.725 ± 0.020`** | `4.717` (`4.19`) | `133.8 / 15.8` | `4.91 GB` |

![64x Ultra-Wide Zero-Retrain Scaling](../media/fig9_ultrawide_64x_scaling.png)

### 2.2 Rule-Capacity Scaling (`1 → 16 KB`) & Modern Baselines

| System | Paradigm | `C64` Cos | Raw Byte BPB (`D_0=8 / 256`) | Gate 2a Earliest A | Gate 2b `4-Doc` | Gate 4c OpenGen F1 / ExactNN |
|---|---|---:|---:|---:|---:|---:|
| **`v6 Base (2.03 KB)`** | Learned local (`no_grad`) | `+0.254` | `6.22` / — | **`+0.776`** (`95.0%`) | `+0.576` (`1KB: +0.711`) | **`66.2%` / `95.8%`** |
| **`v7 4 KB (4.04 KB)`** | `Staged B → A` (`no_grad`) | **`+0.276`** | — / **`4.544`** (`D256: 4.432`) | **`+0.822`** (`99.7%`) | `+0.666` (`8KB: +0.707`) | — |
| `v7 8 KB / 16 KB` | `Staged B → A` (`no_grad`) | `+0.267` | — / `4.693` / `4.722` | `+0.845 / +0.825` | **`+0.707`** / `+0.699` | — |
| `TTT-Linear` | Hand-designed inner GD | `+0.238` | `6.02` / `5.131` | `+0.585` | `+0.551` | `26.4%` / `87.5%` |
| `Gated DeltaNet` | Hand-designed gated delta | `+0.236` | `6.15` / `5.129` | `+0.510` | `+0.603` | `44.7%` / `100.0%` |
| `Online RLS` | $O(D^2)$ non-local inv. cov. | `+0.141` | `6.59` / — | **`+0.827`** | `+0.702` | **`89.2%` / `100.0%`** |
| `Transformer (495K)` | Offline global backprop | **`+0.333`** | **`3.130`** | `-0.006` *(post-reset)* | `+0.312` | `7.1%` / `0.0%` *(post-reset)* |

---

## 3. Honest Boundaries Disclosed
1. **Static Offline BPB & External Concept Peripheral**: Single-pass online `Byte-256` (`4.432 BPB`, `Q4 = 4.02`) beats online `TTT-Linear` / `Gated DeltaNet` by `0.70 BPB` yet still trails an offline multi-epoch `495K`-param backprop Transformer (`3.130 BPB`), and the 64D concept track relies on an external frozen Transformer autoencoder outside the plastic core.
2. **Short-Horizon Ultra-Wide Warm-Up Tax**: On a 1,024-byte single pass, `D = 2048–4096` incurs a mild warm-up tax (`4.640–4.717 BPB`) because millions of blank synapses require longer streams to saturate.
3. **Depth Top-Down Attribution (`L = 2..8`)**: While frozen rules transfer stably to `L = 8`, `No-TD` ablations yield `td_gain ≈ 0` (`[-1.4%, +1.6%]`), showing shallow membrane persistence solves current depth probes.
4. **Stationary-Task Rule Saturation**: Cold-starting `8 → 16 KB` on a fixed text task saturates, motivating co-scaling ecological complexity with neutral gene duplication (explored in Companion Paper 3, [`streamdna`](https://github.com/EdwardOptimization/streamdna)).
