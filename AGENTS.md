# Bilevel-LLM / StreamLM Research & Bitter-Lesson Constitution (`AGENTS.md`)

**Mission**: Discover a minimal, scale-ready digital DNA (`~1–4 KB`, homogeneous `Pure-2-Cell`: `C_theta` vertex cell + `L_phi` signed synapse cell) that grows general continual language & reasoning intelligence under **homeostatic metabolic survival + paid reproduction work**—strictly obeying **The Bitter Lesson** so every gain comes from **general search (`Stage-A Metabolic Meta-BPTT` + `Stage-B Darwinian Evolution`) and scale (`N = 80 -> 4,096+`)**, NEVER human-crafted C++ crutches.

Before resuming after context compaction, proposing edits, or reviewing results, run `python3 -IB wiki/tools/wiki.py focus` in the repository root and check `PRIORS_LEDGER.md`.

---

## 1. The `core/` Constitution (6 Hard Red Lines — Zero Exceptions)

Treat `core/streamlm_v*.hpp` like fundamental physics: **minimal, homogeneous, branchless-ready, and frozen against task hacks**.

1. **Zero Port-Index or Pathway-Splitting Branches Inside Synaptic / Membrane Loops**:
   - **NEVER** split synaptic currents or plasticity gates by hardcoded channel slices (e.g. `j < 48` `cur_ff` vs `j >= 48` `cur`, speaker-specific decay rules, or `phasic_bnd = (!is_cort) && ...`).
   - All active synapses `(j -> i)` must aggregate through ONE unified synaptic current `cur[i]` (with Complete Activity-muP `1 / sqrt(e_pre + 1)`) and ONE shared `L_phi` plasticity cell.
2. **No "Neuroscience / Physics Disguise" for Hand-Crafted `if/else` Gating Hacks (One-Patch Stop Rule)**:
   - **NEVER** invent ad-hoc global or local algebraic damping formulas with magic constants (e.g. `shunt_cc = 1 / (1 + 4.0 * e_coch)`, `cort_plast_gate = 1 / (1 + 30.0 * e_coch_now)`, `assoc_g = is_cort ? 2.2 : 1.0`, `(|blood_dE| >= 0.25) ? sqrt(elig_pre) : elig_pre`, or hardcoded `- 1.5 * hn` AHP branches) disguised under neuroscience buzzwords ("Buzsáki SWR", "thalamocortical shunt").
   - If `C_theta` or `L_phi` needs refractory dynamics, sensory gating, or 3-factor neuromodulation, **the `C_theta` / `L_phi` neural weights themselves MUST learn it via general optimization (`Meta-BPTT` + `CMA-ES`)** from their standard local inputs!
   - **One-Patch Stop Rule**: If a `core/` equation fails Phase-0 and tempts you to add a 2nd patch or magic constant, **STOP and REVERT `core/`**—upgrade the outer search (`Stage-A Metabolic Meta-BPTT` -> `Stage-B CMA-ES`), curriculum diversity, or `H_c / H_l` capacity instead.
3. **Zero Hand-Wired Feature-Logic Warm-Start Gates**:
   - **NEVER** initialize `C_theta` or `L_phi` with hand-engineered input-feature logic gates (e.g. `24 * x_in - 18` or `lw1[:, 0] = +2.0`). Initialize weights from symmetric zero-mean distributions (`N(0, sigma)`) and let general gradient + evolutionary search discover the circuit.
4. **Permanently Banned Legacy LLM & Plasticity Crutches**:
   - Zero Softmax / Attention / KV-cache / Tokenizers / Learned Static Embeddings inside the brain;
   - Zero inner-loop Backprop / NLMS / explicit `x_ext - cur` error subtraction;
   - Zero `G_omega` third gating cell, zero `(1 - m)` hand-coded consolidation multiplier, zero external mode switches (`if (listen) / if (think)`).
5. **Never Water Down Audits & Enforce Zero-Leak Oracles**:
   - **NEVER** weaken `audit_*.py` or leave order/frequency shortcuts in `symbolic_ecology_*.py`.
   - Every multi-speaker / contested-trust benchmark (`L4`) MUST pass an automated **Speaker-Blind Recency & Frequency Oracle Gate (`<= 52.0%` accuracy and `<= 0` reproductions)**.
   - Every multi-hop silent-flow benchmark (`L3`) MUST use **matched query-cycle lengths** across `silent_flow`, `rushed_1t`, `rushed_2t`, and `chatter_flood` so window counts cannot confound fitness.
6. **Mandatory Static Source-Code Anti-Crutch Gate (`tests/test_gate0_v*.py`)**:
   - Every `test_gate0_v*.py` MUST strip C++ comments from `core/streamlm_v*.hpp` and `experiments/evolve_*.py` and mechanically assert **0 occurrences** of banned crutch tokens (`cur_ff`, `shunt_cc`, `cort_plast_gate`, `assoc_g`, `pre_gain`, `phasic_bnd`, `cortical_th_scale`, `G_omega`, `softmax`, `attention`, `cross_entropy`, `24.0`, or any local workstation paths / SSH credentials) BEFORE any GPU run starts!

---

## 2. Outer Optimization & Fitness Purity Constitution

1. **Pure Metabolic Consequences Only**:
   - Stage-B Darwinian selection fitness is strictly `cum_net_energy + 25.0 * repro_count + 0.005 * ticks_alive` (zero Cross-Entropy, zero internal `.u[` / `.h[` / `.W[` state peeking).
   - Stage-A Differentiable Meta-Gradient warmup (`Meta-BPTT`) differentiates **only smooth expected metabolic net energy** over observable vocal motor energy (`+E_food`, `-E_toxin`, `-C_speak_ATP`, `-brain_ATP`), never per-byte Next-Token Cross-Entropy, and must hand off 100% cleanly (`< 1e-5` forward parity) to Stage-B discrete C++/CUDA Darwinian `Sep-CMA-ES`.
2. **Exact Hardware & Algebraic Invariants**:
   - `runtime_heap_allocs == 0` across all C++17 rollouts;
   - `max_energy_balance_err < 1e-10` in IEEE FP64;
   - `sparse_tile_skip == dense_reference` exact `0.000000e+00` parity;
   - `neutral_2x_duplication` exact `0.000000e+00` parity;
   - Live RTX 5080 (`sm_120`) CUDA FP32 <-> CPU FP32/FP64 `6/6` parity verified before evolution.
3. **Transparent `PRIORS_LEDGER.md` & Federated `wiki/` Sync**:
   - Every remaining structural prior (such as anatomical boundary port blocks `[0..63]`, after `slm_cortical_th_scale(N_hid)` was eliminated in `v12` and replaced by local `PV+` somatic shunting homeostasis) MUST be honestly disclosed in `PRIORS_LEDGER.md` and SHA-256-verified via `python3 -IB wiki/tools/wiki.py check`.
4. **Hardware, Isolation & Exploration-Phase Scope Discipline**:
   - Use **ONLY Local `RTX 5080`** (launch multi-minute jobs via `systemd-run --user`); NEVER touch Cloud `RTX 5090` or any Google Colab GPU session.
   - **Exploration-Phase Mainline Rule (`2026-12-27+`)**: During iterative exploration versions (`v12+`), execute **ONLY mainline `Arm C × 3 seeds (101, 202, 303)`** (pure binaural voice/azimuth + text); reserve full 3-arm (`A, B, C`) grids exclusively for final paper-freeze milestones.
