# Honest Description-Length & Inductive-Bias Ledger (`PRIORS_LEDGER.md`)

> **Why this file exists**
> Claiming a "`1.9–2.0 KB` self-growing language brain" without itemizing every fixed primitive in the C++17 substrate interpreter violates scientific honesty and *The Bitter Lesson*. Every evolved gene byte, every fixed physical equation, every permanently banned crutch, and every remaining scaffold scheduled for future removal is disclosed here.

---

## 1. Evolved Digital DNA (`Pure-2-Cell`: `C_theta` + `L_phi` ONLY, `1,984 B` at `H=16`)

- **Zero layer IDs, zero neuron coordinates, zero `G_omega` gate cell, zero learned static token embeddings, zero KV-cache, zero separate resting bias vector, zero hand-picked resting offsets, zero hand-wired input-feature logic gates.**
- **100% Pure Zero-Mean Cold Start**: Every single float of `c_w1, c_w2, l_w1, l_w2` initializes i.i.d. from `N(0, sigma)` (`x[7] = 1.0` inside `C_theta` serves as the homogeneous bias input).
- **Vertex Cell `C_theta` (`8 -> H_c -> 8`)**: Shared identically across all `N_max` nodes (`[u_old, cur_i, x_in_i, h_prev_i, rate_i, blood_dE, blood_E, 1] -> H_c -> [leak, drive, th, noise, rdec, trophic, dend, ca_dec]`). Pure Hodgkin-Huxley / Kirchhoff membrane current conservation (`un = clamp((1 - leak)*u_old + cur_i + x_in + drive + noise*eps, -5, 5)`), evolved firing-rate decay `rdec`, bidirectional dendritic spine $\text{Ca}^{2+}$ threshold `th_ca = th_eff * sig(-2 * dend)` (`0.5 * th_eff` at `dend=0`, facilitating down to `0.12 * th_eff` for `dend > 0` and vetoing up to `0.88 * th_eff` for `dend < 0`), and single fast calcium decay `ca_dec ∈ (0, 0.85)`.
- **Signed Edge Cell `L_phi` (`12 -> H_l -> 3`)**: Shared identically across all plastic directed synapses `(j -> i)` (`[h_pre, elig_pre, ep_scale*h_post, ep_scale*elig_post, ep_scale*u_post, ep_scale*cur_post, ep_scale*dend_post, w_ij, s1_ij, s2_ij, blood_dE, 1] -> H_l -> [dw, ds1, ds2]`, with exact zero-drift resting subtraction `xr`).
- **Optimization Origin (`v11`)**: Discovered strictly by general compute — **Stage-A Differentiable Metabolic Meta-BPTT** (maximizing universal tick-level physical expected metabolic energy with zero exam-category peeking and zero diagnostic accuracy in checkpoint selection) followed by **Stage-B Discrete C++/CUDA Darwinian `Sep-CMA-ES`** (`cum_net_energy + 25.0 * repro_count + 0.005 * ticks_alive`).

---

## 2. Fixed Physical & Computational Primitives in `core/streamlm_v11.hpp`

1. **Kirchhoff Membrane Current Conservation (`+ cur[i] + x_in`) & Complete Activity-Normalized $\mu$P (`1 / sqrt(e_pre + 1)` & fast single-assembly `1 / sqrt(e_elig_pre + 1)`)**: Unit-coefficient capacitor current conservation $C\,dV/dt = -g_L V + I_{\text{syn}} + I_{\text{ext}} + I_{\text{ion}}$ identical on all `N_max` nodes (zero magic coefficients, zero port splits, zero outer NMDA bypass — empirically outperforming outer Jahr-Stevens NMDA in controlled 90s A/B: `Pure SiLU 1,984 B` hit `85.0%` `T=100` / `58.7%` `T=2,200` `L1` and `184.7×` `N=4,096` CPU speedup vs NMDA `0.0%` collapse), paired with $\mu$P normalization preserving $O(1)$ postsynaptic current RMS and $O(1)$ 1-shot intracortical plasticity amplitude across `252×` cortical scaling (`N = 80 -> 4,096`, `16.78M` synapses).
2. **Frey & Morris (1997) Synapse-Local Tagging & Capture (`S1_ij`) + Row-Aligned 2-Level Bitset**:
   - Forward propagation skips inactive 16-neuron presynaptic spike tiles (`tile_spk_nz`).
   - Each neuron maintains ONE fast calcium trace (`ca_dec ∈ (0, 0.85)`, bridging `gap = 1..4` ticks cleanly from `0`-init) while each synapse maintains local tag `S1_T[j, i]` decaying by `0.95` per tick (truncated to `0` at `< 0.04`, clearing within `<= 63` ticks).
   - `L_phi` executes iff `(elig_pre[j] != 0 && elig_post[i] != 0) || (S1_T[j, i] != 0)`, tracked via zero-malloc row-aligned bitset `s1_row_bits` + summary `s1_row_nz` (`0.000000e+00` exact parity vs dense reference, $O(K^2)$ always-learning CPU throughput at `N = 4,096`).
3. **Zero-Shock Mitosis & Attwell-Laughlin Event-Driven Brain ATP**: Dormant neurons (`[64..N_max)`) awaken (`trophic > 0.5`) with zero outgoing weights (`0.00e+00` motor shock) and $O(1)$ sensory-only symmetry-breaking input jitter; metabolic drain scales with pool-normalized maintenance, spike rate, and vesicle release.

---

## 3. Permanently Banned Crutches (Enforced Mechanically by `test_gate0_v11.py` Check 0)

- **BANNED**: Port-index current/plasticity splitting (`cur_ff` vs `cur`), hand-coded sensory shunts (`shunt_cc`, `cort_plast_gate`), region gain multipliers (`assoc_g`), `if (|blood_dE| >= ...)` piecewise hacks (`pre_gain`, `phasic_bnd`), hardcoded AHP constants (`- 1.5 * hn`), dual slow neuron calcium traces (`elig_slow`, `elig_post_slow`, `ca_slow`), outer soma bypasses (`g_nmda`, `mg_unblock`), hand-picked resting bias arrays (`c_b2`, `cb2`), and hand-wired warm-start feature gates (`24.0 * x_in - 18`).
- **BANNED**: Softmax / Attention / KV-cache inside the brain, inner-loop gradient/NLMS/`x - cur` subtraction, `G_omega`, `(1 - m)` consolidation multipliers, external listen/think mode flags, and exam-category/accuracy peeking inside Stage-A Meta-BPTT loss or checkpoint selection.

---

## 4. Remaining Disclosed Anatomical Scaffolds (Tracked for Subsequent De-Crutching)

1. **Developmental Cortical Pool Sparsity Multiplier (`sqrt(ln(N_hid / 2) / ln(64))`)**: Analytical Gaussian extreme-value threshold law keeping active cortical winner count $O(1)$ across `N = 80..4,096` so cortical recurrent energy `e_pre` never drowns 4-wire sensory input. *(Scheduled future ablation: replace global `N_hid` constant with local fast-spiking `PV+` inhibitory interneuron feedback).*
2. **Unidirectional Sensory Receptors & Embryonic Cochlear Random Projection**: Boundary receptors `[0..47]` (sparse 4-of-48 cochlear tuning) and `[56..62]` (voice/role/proprioception) are non-plastic postsynaptic targets; `[0..47] -> [64..N_max)` carry embryonic `0.65 * N(0, 1)` receptive fields tagged `s2 = 1.0`. *(Scheduled future ablation: `perm_all` full port scrambling & self-organized receptive fields).*
3. **Auditory-Vocal Phonological Echo Channels (`[48..55]` + Glottis `[63]`)**: Action bytes `@#$%&*+=` directly excite motor-echo boundary nodes `[48..55]` during reading (`allow_listening_motor_clamp = 1`) and serve as vocal readout `cur[48..55] * (1 + h[63])`.
   - **`Starship IFT-11` Empirical Disclosure (`research/ift11-firstshot-edgeswap-echo-schooling`)**:
     - `IFT-11B` Arm 0 Channel-Conflict (`cochlea = c_A` vs. `motor_clamp = c_B != c_A`, unfiltered `3` seeds) proved that frozen `StreamLM v16` (`K = 1`) and `StreamLM v22` (`K = 4`) rely **`41.7%–100.0%`** on the external `x_ext[OFF_PHON]` listening motor clamp vs. `0.0%–4.2%` on cochlear ears (`OFF_COCH`), collapsing to **`0.0%`** under passive pure-cochlea (`allow_listening_motor_clamp = 0`, Arm 1). Under `allow_listening_motor_clamp = 0` + random motor permutation $\pi \in S_M$ + Babbling Nursery + `1:1` Echo Schooling (Arm 2), `v16_s1/s4` and `v22_s1` remained **`0.0%` mute**, while only `v22_s3` spontaneously babbled (`11.1–29.1%`, delayed recall bounded at `12.5%` chance on `M = 8` and `4.2%` on `M = 96` — **`NOT_PROVEN`** on unmodified frozen DNA).
     - `IFT-11A` Paired Critical-Edge Swap (`W_A` vs. `W_B` vs. `W_mask`, strictly `1` query/entity, `blood_dE = 0.0`) proved that unmodified `v16`/`v22` exhibit **`NOT_PROVEN`** 1st-shot zero-feedback relational pointer propagation ($\Delta_{\text{swap}} \approx 0\text{ pp}$, `1st-shot ≈ W_mask`), whereas 4-query rewarded RL (`W_RL4`) lifted `v22` on `M = 8` `2hL/3hL` from `6.2–12.5%` to `18.8–22.9%`.
     - `IFT-11C` Closed-Loop Active Inquiry ($a_t \to o_{t+1}$, `R_step1 = 0`) confirmed monotonically scaling **grounded two-step instrumental tool execution** (`v22 @ 65k`: `47.1%` / `+36.5 pp` over Open-Loop Yoked on `M = 8`; `49.0%` / `+36.0 pp` on `M = 96`), while **uncued exploratory discovery** (`0` tool demos) remained **`NOT_PROVEN`** (`0.0–2.3%`).
   - *(Scheduled `StreamLM v24+` removal target: evolve natively under `allow_listening_motor_clamp = 0` with spontaneous vocal babbling, `1:1` echo schooling, strict 1st-shot zero-feedback relational exams, and uncued closed-loop inquiry).*
   - **`Starship IFT-12` `256×` OOD Scaling Finding (`research/ift12-v23-multiscale-262k-nvme-scaling`)**: Dual-scale `StreamLM v23` ($N_{\text{evol}} = \{256, 1024\}$ + `20%` `S2` comp, identical `2,584 B` physics) took #1 on zero-retrain `M = 96` `6`-tick compositional `held_exact` (`s3 @ 16k = 1.34%` = `3.0×` `v22`/`v16`) and `s1` unseen `L = 4` words (`1.06% = 900kx` @ `16k`), while preserving `1.16×` non-senescent `actH` at `N = 262,144` (`1.00 GiB` NVMe); however, `v23 (s3)` trailed `v22 (s3)` on `125k` B `M = 96` continual learning (`26.49%` vs. `35.43%` @ `262k`, `g_ch5 = 0.624` vs. `0.137`) due to `M = 8`-tuned `pv_k*` over-recruitment on `96` ports (`NOT_PROVEN` for uniform `256×` `M = 96` dominance over `v22`), and remained `NOT_PROVEN` on strict 1st-shot edge swap ($\Delta_{\text{swap}} \approx 0\text{ pp}$).
