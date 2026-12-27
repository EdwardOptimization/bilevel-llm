# Honest Description-Length & Inductive-Bias Ledger (`PRIORS_LEDGER.md`)

> **Why this file exists**
> Claiming a "`1.9–2.0 KB` self-growing language brain" without itemizing every fixed primitive in the C++17 substrate interpreter violates scientific honesty and *The Bitter Lesson*. Every evolved gene byte, every fixed physical equation, every permanently banned crutch, and every remaining scaffold scheduled for future removal is disclosed here.

---

## 1. Evolved Digital DNA (`Pure-2-Cell`: `C_theta` + `L_phi` ONLY, `1,984 B` at `H=16`)

- **Zero layer IDs, zero neuron coordinates, zero `G_omega` gate cell, zero learned static token embeddings, zero KV-cache, zero separate resting bias vector, zero hand-picked resting offsets, zero hand-wired input-feature logic gates.**
- **100% Pure Zero-Mean Cold Start**: Every single float of `c_w1, c_w2, l_w1, l_w2` initializes i.i.d. from `N(0, sigma)` (`x[7] = 1.0` inside `C_theta` serves as the homogeneous bias input).
- **Vertex Cell `C_theta` (`8 -> H_c -> 8`)**: Shared identically across all `N_max` nodes (`[u_old, cur_i, x_in_i, h_prev_i, rate_i, blood_dE, blood_E, 1] -> H_c -> [leak, drive, th, noise, rdec, trophic, dend, ca_dec]`). Pure Hodgkin-Huxley / Kirchhoff membrane current conservation (`un = clamp((1 - leak)*u_old + cur_i + x_in + drive + noise*eps, -5, 5)`), evolved firing-rate decay `rdec`, bidirectional dendritic spine $\text{Ca}^{2+}$ threshold `th_ca = th_eff * sig(-2 * dend)` (`0.5 * th_eff` at `dend=0`, facilitating down to `0.12 * th_eff` for `dend > 0` and vetoing up to `0.88 * th_eff` for `dend < 0`), and single fast calcium decay `ca_dec ∈ (0, 0.90)` (`v12`; `0.85` in `v11`).
- **Signed Edge Cell `L_phi` (`12 -> H_l -> 3`)**: Shared identically across all plastic directed synapses `(j -> i)` (`[h_pre, elig_pre, ep_scale*h_post, ep_scale*elig_post, ep_scale*u_post, ep_scale*cur_post, ep_scale*dend_post, w_ij, s1_ij, s2_ij, blood_dE, 1] -> H_l -> [dw, ds1, ds2]`, with exact zero-drift resting subtraction `xr`).
- **Optimization Origin (`v11` / `v12`)**: Discovered strictly by general compute — **Stage-A Differentiable Metabolic Meta-BPTT** (`N=192` in `v12`, maximizing universal tick-level physical expected metabolic energy with zero exam-category peeking and zero diagnostic accuracy in checkpoint selection) followed by **Stage-B Discrete C++/CUDA Darwinian `Sep-CMA-ES`** (`cum_net_energy + 25.0 * repro_count + 0.005 * ticks_alive`).

---

## 2. Fixed Physical & Computational Primitives in `core/streamlm_v12.hpp`

1. **Kirchhoff Membrane Current Conservation (`+ cur[i] + x_in`) & Complete Activity-Normalized $\mu$P (`1 / sqrt(e_pre + 1)` & fast single-assembly `1 / sqrt(e_elig_pre + 1)`)**: Unit-coefficient capacitor current conservation $C\,dV/dt = -g_L V + I_{\text{syn}} + I_{\text{ext}} + I_{\text{ion}}$ identical on all `N_max` nodes (zero magic coefficients, zero port splits, zero outer NMDA bypass), paired with $\mu$P normalization preserving $O(1)$ postsynaptic current RMS and $O(1)$ 1-shot intracortical plasticity amplitude across `1,020×` cortical scaling (`N = 80 -> 16,384`, `268.4M` synapses).
2. **Local Presynaptically-Gated `PV+` Somatic Shunting Homeostasis (`g_inh >= 0`, Vogels et al. 2011) — Zero Reads of Global `N_hid` (`v12`)**:
   - Eliminates `v10`/`v11` Crutch #1 (`slm_cortical_th_scale(N_hid)`).
   - Cortical interneurons aggregate smooth Michaelis-Menten somatic drive `a_pv = sum_{i >= 64} hn / (hn + 0.02)` and update strictly non-negative GABAergic shunting conductance `g_inh = clamp(g_inh + clamp(0.06 * log((a_pv + 0.5) / 12.5), -0.12, 0.35), 0.0, 8.0)` whenever `e_pre > 0`, applying `th_eff = th * (0.90 + g_inh)` on cortical neurons without ever reading `N_hid` or `N_max`.
3. **Frey & Morris (1997) Synapse-Local Tagging & Capture (`S1_ij`) + Row-Aligned 2-Level Bitset**:
   - Forward propagation skips inactive 16-neuron presynaptic spike tiles (`tile_spk_nz`).
   - Each neuron maintains ONE fast calcium trace (`ca_dec ∈ (0, 0.90)`) while each synapse maintains local tag `S1_T[j, i]` decaying by `0.965` per tick (`v12`; `0.95` in `v11`, truncated to `0` at `< 0.04`).
   - `L_phi` executes iff `(elig_pre[j] != 0 && elig_post[i] != 0) || (S1_T[j, i] != 0)`, tracked via zero-malloc row-aligned bitset `s1_row_bits` + summary `s1_row_nz` (`0.000000e+00` exact parity vs dense reference, `3,894.7 B/s` Gate-0 / `1,641.1 B/s` evolved champion 16-core CPU throughput at `N = 4,096`).
4. **Zero-Shock Mitosis & Attwell-Laughlin Event-Driven Brain ATP**: Dormant neurons (`[64..N_max)`) awaken (`trophic > 0.5`) with zero outgoing weights (`0.00e+00` motor shock) and $O(1)$ sensory-only symmetry-breaking input jitter; metabolic drain scales with pool-normalized maintenance, spike rate, and vesicle release.

---

## 3. Permanently Banned Crutches (Enforced Mechanically by `test_gate0_v12.py` Check 0)

- **BANNED**: Global pool-size threshold crutches (`cortical_th_scale`), port-index current/plasticity splitting (`cur_ff` vs `cur`), hand-coded sensory shunts (`shunt_cc`, `cort_plast_gate`), region gain multipliers (`assoc_g`), `if (|blood_dE| >= ...)` piecewise hacks (`pre_gain`, `phasic_bnd`), hardcoded AHP constants (`- 1.5 * hn`), dual slow neuron calcium traces (`elig_slow`, `elig_post_slow`, `ca_slow`), outer soma bypasses (`g_nmda`, `mg_unblock`), hand-picked resting bias arrays (`c_b2`, `cb2`), and hand-wired warm-start feature gates (`24.0 * x_in - 18`).
- **BANNED**: Softmax / Attention / KV-cache inside the brain, inner-loop gradient/NLMS/`x - cur` subtraction, `G_omega`, `(1 - m)` consolidation multipliers, external listen/think mode flags, and exam-category/accuracy peeking inside Stage-A Meta-BPTT loss or checkpoint selection.

---

## 4. Eliminated & Remaining Disclosed Anatomical Scaffolds (Tracked for Subsequent De-Crutching)

- ~~**ELIMINATED in `v12`**: Developmental Cortical Pool Sparsity Multiplier (`sqrt(ln(N_hid / 2) / ln(64))`)~~ — **100% deleted** and banned in `Check 0`; replaced by local presynaptically-gated `PV+` somatic shunting homeostasis (`g_inh >= 0`, `0` reads of `N_hid`). *(Honest `v12` finding for `v13`: multiplicative `th * (0.90 + g_inh)` smoothly scaled `seed=303` to `+1,309.4` at `N=4,096` and `+1,082.8` at `N=16,384` with `g_inh=1.03`, whereas `seed=101` with small evolved `th` saturated `g_inh -> 7.84` at `N >= 1,024`; additive/divisive shunting `th + g_inh` is the clean next ablation).*

1. **Unidirectional Sensory Receptors & Embryonic Sensory Random Projections (`[0..47]` Cochlear + `[56..59]` Binaural/Speaker `-> [64..N_max)`)**: Boundary receptors `[0..47]` (sparse 4-of-48 cochlear tuning) and `[56..62]` (voice/role/proprioception) are non-plastic postsynaptic targets; `[0..47]` and (`v12`) `[56..59]` carry embryonic `0.65 * N(0, 1)` receptive fields into cortex tagged `s2 = 1.0`. *(Scheduled future ablation: `perm_all` full port scrambling & self-organized receptive fields).*
2. **Auditory-Vocal Phonological Echo Channels (`[48..55]` + Glottis `[63]`)**: Action bytes `@#$%&*+=` directly excite motor-echo boundary nodes `[48..55]` during reading and serve as vocal readout `cur[48..55] * (1 + h[63])`. *(Scheduled future ablation: decoupled motor-auditory self-babbling & direct `Byte-256` open emission).*
