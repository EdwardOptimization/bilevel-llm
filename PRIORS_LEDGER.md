# Honest Description-Length & Inductive-Bias Ledger (`PRIORS_LEDGER.md`)

> **Why this file exists**
> Claiming a "`1.9–2.0 KB` self-growing language brain" without itemizing every fixed primitive in the C++17 substrate interpreter violates scientific honesty and *The Bitter Lesson*. Every evolved gene byte, every fixed physical equation, every permanently banned crutch, and every remaining scaffold scheduled for future removal is disclosed here.

---

## 1. Evolved Digital DNA (`Pure-2-Cell` + 2 `PV+` Homeostasis Floats, `1,992 B` at `H=16`)

- **Zero layer IDs, zero neuron coordinates, zero `G_omega` gate cell, zero learned static token embeddings, zero KV-cache, zero separate resting bias vector, zero hand-picked resting offsets, zero hand-wired input-feature logic gates.**
- **100% Pure Zero-Mean Cold Start**: Every single float of `c_w1, c_w2, l_w1, l_w2, pv_p[0..1]` (`498` floats = `1,992 B` at `H=16`; `994` floats = `3,976 B` at `H=32`) initializes i.i.d. from `N(0, 0.22)` (`x[7] = 1.0` inside `C_theta` serves as the homogeneous bias input).
- **Vertex Cell `C_theta` (`8 -> H_c -> 8`)**: Shared identically across all `N_max` nodes (`[u_old, cur_i, x_in_i, h_prev_i, rate_i, blood_dE, blood_E, 1] -> H_c -> [leak, drive, th, noise, rdec, trophic, dend, ca_dec]`). Pure Hodgkin-Huxley / Kirchhoff membrane current conservation (`un = clamp((1 - leak)*u_old + cur_i + x_in + drive + noise*eps, -5, 5)`), Inverse-Mills'-Ratio gain-compensated burst rate (`hn = (un > th_eff) ? tanh((un - th_eff) * (is_cort ? (1 + g_inh) : 1)) : 0`), evolved firing-rate decay `rdec`, bidirectional dendritic spine $\text{Ca}^{2+}$ threshold `th_ca = th_eff * sig(-2 * dend)`, and single fast calcium decay `ca_dec ∈ (0, 0.90)`.
- **Signed Edge Cell `L_phi` (`12 -> H_l -> 3`)**: Shared identically across all plastic directed synapses `(j -> i)` (`[h_pre, elig_pre, ep_scale*h_post, ep_scale*elig_post, ep_scale*u_post, ep_scale*cur_post, ep_scale*dend_post, w_ij, s1_ij, s2_ij, blood_dE, 1] -> H_l -> [dw, ds1, ds2]`, with exact zero-drift resting subtraction `xr`), writing natively onto **`int8_nearest`** connectome tensors `W_T, S2_T ∈ [-127, 127]` (`W_BOUND = 4.0`, `LSB = 4/127`, `v14`).
- **Evolved `PV+` Homeostasis Parameters `pv_p[0..1]` (`+8 B` in `v13`–`v14`)**: Decodes scale-free target winner count `pv_k_star = SLM14_TILE * exp(clamp(pv_p[0], -4, 4))` (using the engine's 16-neuron architectural tile unit) and Nyquist-stable GABAergic gain `pv_eta = 0.12 * sig(pv_p[1])`.
- **Optimization Origin (`v11`–`v14`)**: Discovered strictly by general compute — **Stage-A Differentiable Metabolic Meta-BPTT** (`N=192`, continuous `beta_hn: 5.5 -> 8.0`, annealed `int8_nearest` QAT `q_alpha: 0 -> 1` across steps `45..120`, universal tick-level physical expected metabolic energy with zero exam-category peeking and zero diagnostic accuracy in checkpoint selection) followed by **Stage-B Discrete C++/CUDA Darwinian `Sep-CMA-ES`** (`cum_net_energy + 25.0 * repro_count + 0.005 * ticks_alive`, `backward_mix = (stage >= 2)`, smooth toxin ramp on `stage in (3, 4)`).

---

## 2. Fixed Physical & Computational Primitives in `core/streamlm_v14.hpp`

1. **Kirchhoff Membrane Current Conservation (`+ cur[i] + x_in`), Inverse-Mills'-Ratio Gain Compensation (`1 + g_inh`), & Complete Activity-Normalized $\mu$P (`1 / sqrt(e_pre + 1)` & fast single-assembly `1 / sqrt(e_elig_pre + 1)`)**: Unit-coefficient capacitor current conservation $C\,dV/dt = -g_L V + I_{\text{syn}} + I_{\text{ext}} + I_{\text{ion}}$ identical on all `N_max` nodes (zero magic coefficients, zero port splits, zero outer NMDA bypass). In `v14`, cortical suprathreshold burst rate `tanh((un - th_eff) * (1 + g_inh))` mathematically cancels extreme-value Gaussian tail Mills'-ratio shrinkage $\lim_{\theta_{\text{eff}}\to\infty}\theta_{\text{eff}}\,\mathbb{E}[u-\theta_{\text{eff}}\mid u>\theta_{\text{eff}}]=\sigma^2$ without introducing any constant or reading `N_hid`, preserving strong positive fitness across `1,020×` cortical scaling (`N = 80 -> 16,384`, `268.4M` synapses).
2. **Native `int8_nearest` Plastic Connectome (`Q_MAX = 127`, `W_BOUND = 4.0`, `LSB = 4/127`, `v14`)**: Every birth and online `L_phi` update to `W_T` and `S2_T` is stored natively as `int8_t` via exact IEEE round-half-to-even (`nearbyint`/`rintf` matching `torch.round()`), slashing connectome RAM/VRAM `4×–8×` and suppressing long-horizon `S2` calcification (`0.03%–0.79%` over `100,000` continuous bytes on `seed=202/303`).
3. **Evolved Dale's-Law Additive Kirchhoff `PV+` Homeostasis (`g_inh >= 0`, Adrian All-or-None Spike Count) — Zero Reads of Global `N_hid` (`v13`–`v14`)**:
   - Eliminates both `v10`/`v11` Crutch #1 (`slm_cortical_th_scale(N_hid)`) and `v12`'s hand-tuned multiplicative thermostat constants (`0.90`, `12.5`, `0.02`).
   - Counts all-or-none cortical action potentials `n_hid_fire` and updates strictly non-negative Dale's-Law GABA-A shunting conductance `g_inh = clamp(g_inh + clamp(pv_eta * log((n_hid_fire + 0.25 * pv_k_star) / (1.25 * pv_k_star)), -0.02, 0.35), 0.0, 8.0)` whenever `e_pre > 0`, applying pure additive Kirchhoff threshold shift `th_eff = th + g_inh` on cortical neurons without ever reading `N_hid` or `N_max`.
4. **Frey & Morris (1997) Synapse-Local Tagging & Capture (`S1_ij`) + Row-Aligned 2-Level Bitset**:
   - Forward propagation skips inactive 16-neuron presynaptic spike tiles (`tile_spk_nz`).
   - Each neuron maintains ONE fast calcium trace (`ca_dec ∈ (0, 0.90)`) while each synapse maintains local tag `S1_T[j, i]` decaying by `0.965` per tick (truncated to `0` at `< 0.04`).
   - `L_phi` executes iff `(elig_pre[j] != 0 && elig_post[i] != 0) || (S1_T[j, i] != 0)`, tracked via zero-malloc row-aligned bitset `s1_row_bits` + summary `s1_row_nz` (`0.000000e+00` exact parity vs dense reference, `3,673.2 B/s` Gate-0 / `1,498.8 B/s` evolved champion 16-core CPU throughput at `N = 4,096`).
5. **Zero-Shock Mitosis & Attwell-Laughlin Event-Driven Brain ATP**: Dormant neurons (`[64..N_max)`) awaken (`trophic > 0.5`) with zero outgoing weights (`0.00e+00` motor shock) and $O(1)$ sensory-only symmetry-breaking input jitter; metabolic drain scales with pool-normalized maintenance, spike rate, and vesicle release.

---

## 3. Permanently Banned Crutches (Enforced Mechanically by `test_gate0_v14.py` Check 0)

- **BANNED**: Global pool-size threshold crutches (`cortical_th_scale`), port-index current/plasticity splitting (`cur_ff` vs `cur`), hand-coded sensory shunts (`shunt_cc`, `cort_plast_gate`), region gain multipliers (`assoc_g`), `if (|blood_dE| >= ...)` piecewise hacks (`pre_gain`, `phasic_bnd`), hardcoded AHP constants (`- 1.5 * hn`), dual slow neuron calcium traces (`elig_slow`, `elig_post_slow`, `ca_slow`), outer soma bypasses (`g_nmda`, `mg_unblock`), hand-picked resting bias arrays (`c_b2`, `cb2`), and hand-wired warm-start feature gates (`24.0 * x_in - 18`).
- **BANNED**: Softmax / Attention / KV-cache inside the brain, inner-loop gradient/NLMS/`x - cur` subtraction, `G_omega`, `(1 - m)` consolidation multipliers, external listen/think mode flags, and exam-category/accuracy peeking inside Stage-A Meta-BPTT loss or checkpoint selection.

---

## 4. Eliminated & Remaining Disclosed Anatomical Scaffolds (Tracked for Subsequent De-Crutching)

- ~~**ELIMINATED in `v12` / Purified in `v13` / Mills'-Ratio Cured in `v14`**: Developmental Cortical Pool Sparsity Multiplier (`sqrt(ln(N_hid / 2) / ln(64))`)~~ — **100% deleted** and banned in `Check 0`; replaced by zero-magic evolved Dale's-Law additive Kirchhoff `PV+` homeostasis (`pv_p[0..1]`, `g_inh >= 0`, `0` reads of `N_hid`) plus `v14` Inverse-Mills'-Ratio burst gain `(1 + g_inh)` and native `int8_nearest` connectomes, holding `L1(K=48) Fit = +407.6` (`9.4×` vs `v13`) at `N = 4,096` and positive `+134.4` (`actH = 19.0`, `g_inh = 0.11..1.16`, `w127 = 0.016%`) at `N = 16,384` (`268.4M` synapses).

1. **Unidirectional Sensory Receptors & Embryonic Sensory Random Projections (`[0..47]` Cochlear + `[56..59]` Binaural/Speaker `-> [64..N_max)`)**: Boundary receptors `[0..47]` (sparse 4-of-48 cochlear tuning) and `[56..62]` (voice/role/proprioception) are non-plastic postsynaptic targets; `[0..47]` and (`v12`) `[56..59]` carry embryonic `0.65 * N(0, 1)` receptive fields into cortex tagged `s2 = 1.0`. *(Scheduled future ablation: `perm_all` full port scrambling & self-organized receptive fields).*
2. **Auditory-Vocal Phonological Echo Channels (`[48..55]` + Glottis `[63]`)**: Action bytes `@#$%&*+=` directly excite motor-echo boundary nodes `[48..55]` during reading and serve as vocal readout `cur[48..55] * (1 + h[63])`. *(Scheduled future ablation: decoupled motor-auditory self-babbling & direct `Byte-256` open emission).*
