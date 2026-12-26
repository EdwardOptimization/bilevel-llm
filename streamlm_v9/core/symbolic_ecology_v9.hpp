#pragma once
// ============================================================================
// StreamLM v9 — Single-Source-of-Truth Full-Duplex Symbolic Ecology Rollout
//
// Shared by CPU FP64 Mechanistic Bridge AND CUDA FP32 Evolution Kernel:
//   * Zero Cross-Entropy, Zero Supervised Target Vector exposed to the brain,
//     Zero privileged task/mode flags, Zero runtime malloc.
//   * Exact physical energy conservation ledger verified to < 1e-11 in FP64.
// ============================================================================

#include "core/streamlm_v9.hpp"

namespace streamlm9 {

// Encounter categories (strictly external physics/audit metadata — NEVER seen by brain!)
static constexpr uint8_t SLM9_WIN_KNOWN_1HOP   = 0;
static constexpr uint8_t SLM9_WIN_UNKNOWN      = 1;
static constexpr uint8_t SLM9_WIN_POST_MUT     = 2;
static constexpr uint8_t SLM9_WIN_FLOW_2HOP    = 3;
static constexpr uint8_t SLM9_WIN_MULTI_TRUST  = 4;
static constexpr uint8_t SLM9_WIN_NEW_SPEAKER  = 5;
static constexpr uint8_t SLM9_WIN_SPOOF_ATTACK = 6;

struct StreamLMRolloutResult {
  float fitness;
  float cum_net_energy;
  float energy_final;
  float exported_work_energy;
  float total_food_gain;
  float total_toxin_loss;
  float total_basal_drain;
  float total_brain_atp;
  float total_speak_atp;
  float max_energy_balance_err;
  float weight_l1_delta;
  float mean_flow_latency;
  float tile_skip_ratio;

  int   ticks_alive;
  int   repro_count;
  int   awake_final;
  int   mitosis_total;
  int   apoptosis_total;

  int   prose_ticks;
  int   prose_silent_ticks;

  int   known_1hop_tot;
  int   known_1hop_ok;
  int   unknown_tot;
  int   unknown_silent;
  int   post_mut_tot;
  int   post_mut_ok;
  int   post_mut_stale;
  int   flow_2hop_tot;
  int   flow_2hop_ok;
  int   trust_tot;
  int   trust_ok;
  int   trust_liar_trap;
  int   new_spk_tot;
  int   new_spk_ok;
  int   spoof_tot;
  int   spoof_ok;
  int   spoof_trapped;
};

SLM9_HD static inline StreamLMEnergyConfig stage_energy_config(int stage, float ramp = 1.0f) {
  StreamLMEnergyConfig cfg = StreamLMEnergyConfig::defaults();
  float r = ramp < 0.0f ? 0.0f : (ramp > 1.0f ? 1.0f : ramp);
  if (stage <= 1) {
    // Blind 1/8 guesser strictly loses energy at ALL ramp in [0, 1] (0.125*38 - 0.875*6.5 = -0.94 < 0)!
    cfg.E_food        = Real(38.0f - 2.0f * r);
    cfg.E_toxin       = Real(6.5f * std::pow(12.0f / 6.5f, r)); // 6.5 -> 12.0 smoothly
    cfg.C_speak_ATP   = Real(0.08f + 0.14f * r);                // 0.08 -> 0.22 smoothly
    cfg.c_hid_maint   = Real(0.005f + 0.007f * r);
    cfg.c_spike_atp   = Real(0.018f + 0.022f * r);
    cfg.c_vesicle_atp = Real(0.012f + 0.013f * r);
  } else {
    // Stages L2..L4: ramp in [0.5, 1.0] during warmup -> full harsh E_toxin=22.0 at ramp=1.0f!
    cfg.E_food      = Real(28.0f);
    cfg.E_toxin     = Real(6.0f * std::pow(22.0f / 6.0f, r)); // 6.0 -> 22.0 smoothly
    cfg.C_speak_ATP = Real(0.12f + 0.10f * r);
  }
  return cfg;
}

// Single-life CPU evaluation on pre-built stream arrays (supports FP64 & FP32)
static inline StreamLMRolloutResult eval_stream_life_cpu(
    StreamLMBrainV9 &brain,
    const float *dna_raw,
    int hc, int hl, int n_init_hid,
    int stage,
    float ramp,
    uint64_t life_seed,
    int T,
    const uint8_t *u8_seq,         // [T] 0 = silent Flow tick, 1..255 = raw byte
    const float   *spk_seq,        // [T * 4] external speaker/voice wires 56..59
    const int16_t *win_id_seq,     // [T] -1 = prose/rule, >=0 = response/Flow window index
    const int16_t *win_start_seq,  // [num_wins] start tick of each response/Flow window
    const int8_t  *win_tgt_seq,    // [num_wins] 0..7 true consequence, -1 unknown
    const int8_t  *win_trap_seq,   // [num_wins] 0..7 stale/liar-poisoned action, -1 none
    const uint8_t *win_cat_seq,    // [num_wins] SLM9_WIN_* category
    int num_wins,
    bool plasticity_on = true,
    bool mitosis_on    = true,
    bool dense_ref     = false)
{
  StreamLMEnergyConfig ecfg = stage_energy_config(stage, ramp);
  brain.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  StreamLMRolloutResult res{};
  Real E            = ecfg.E_init;
  Real cum_net_E    = Real(0);
  Real exported_E   = Real(0);
  Real food_gain    = Real(0);
  Real toxin_loss   = Real(0);
  Real basal_drain  = Real(0);
  Real brain_atp    = Real(0);
  Real speak_atp    = Real(0);
  Real max_bal_err  = Real(0);
  Real prev_dE      = Real(0);

  int  prev_spoke_act = -1;
  int  answered_win   = -1;
  int  last_seen_win  = -1;
  bool curr_win_spoke = false;

  double lat_sum   = 0.0;
  int    lat_cnt   = 0;
  long long tiles_skip_sum = 0;
  long long tiles_tot_sum  = 0;

  Real x_ext[SLM9_N_BND];
  Real h_bnd[SLM9_N_BND];

  auto finalize_unanswered_window = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    uint8_t cat = win_cat_seq[wid];
    if (cat == SLM9_WIN_UNKNOWN && !curr_win_spoke) {
      res.unknown_silent++;
    }
  };

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (last_seen_win >= 0) finalize_unanswered_window(last_seen_win);
      if (wid >= 0 && wid < num_wins) {
        curr_win_spoke = false;
        uint8_t cat = win_cat_seq[wid];
        if (cat == SLM9_WIN_KNOWN_1HOP)        res.known_1hop_tot++;
        else if (cat == SLM9_WIN_UNKNOWN)      res.unknown_tot++;
        else if (cat == SLM9_WIN_POST_MUT)     res.post_mut_tot++;
        else if (cat == SLM9_WIN_FLOW_2HOP)    res.flow_2hop_tot++;
        else if (cat == SLM9_WIN_MULTI_TRUST)  res.trust_tot++;
        else if (cat == SLM9_WIN_NEW_SPEAKER)  res.new_spk_tot++;
        else if (cat == SLM9_WIN_SPOOF_ATTACK) res.spoof_tot++;
      }
      last_seen_win = wid;
    }

    // Assemble 64-wire full-duplex sensory input
    uint8_t u8 = u8_seq[t];
    slm9_encode_cochlea(u8, x_ext);
    int act_in = slm9_action_index_of_byte(u8);
    for (int a = 0; a < SLM9_N_PHON; ++a) {
      x_ext[SLM9_OFF_PHON + a] = (act_in == a) ? Real(1) : Real(0);
    }
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM9_N_SPK; ++s) {
      x_ext[SLM9_OFF_SPK + s] = Real(sv[s]);
    }
    if (prev_spoke_act >= 0) {
      Real ang = Real(0.7853981633974483) * Real(prev_spoke_act); // 2*pi / 8
      x_ext[SLM9_OFF_PROP + 0] = Real(0.35);
      x_ext[SLM9_OFF_PROP + 1] = Real(0.35) * std::cos(ang);
      x_ext[SLM9_OFF_PROP + 2] = Real(0.35) * std::sin(ang);
    } else {
      x_ext[SLM9_OFF_PROP + 0] = Real(0);
      x_ext[SLM9_OFF_PROP + 1] = Real(0);
      x_ext[SLM9_OFF_PROP + 2] = Real(0);
    }
    x_ext[SLM9_IDX_GLOT] = Real(0); // Pure efferent glottal motor neuron

    Real blood_dE = slm9_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm9_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));

    StreamLMStepInfo sinfo = brain.step(
        x_ext, blood_dE, blood_E, E, h_bnd, plasticity_on, mitosis_on, dense_ref);
    res.mitosis_total   += sinfo.mitosis_ev;
    res.apoptosis_total += sinfo.apoptosis_ev;
    tiles_skip_sum      += sinfo.tiles_skipped;
    tiles_tot_sum       += sinfo.tiles_total;

    // Pre-observation recurrent cortical drive onto phonological articulators modulated by glottal motor h[63]:
    // cur[48..55] is computed BEFORE x_ext[t] enters (zero external echo!), continuous (zero deadzone argmax=0 tie!),
    // while h[63] in (-1, +1) allows active glottal suppression (h[63] -> -1) or amplification (h[63] > 0).
    Real glot_gain = Real(1) + h_bnd[SLM9_IDX_GLOT];
    int  pred_act  = 0;
    Real best_voc  = brain.cur[SLM9_OFF_PHON] * glot_gain;
    for (int a = 1; a < SLM9_N_PHON; ++a) {
      Real va = brain.cur[SLM9_OFF_PHON + a] * glot_gain;
      if (va > best_voc) {
        best_voc = va;
        pred_act = a;
      }
    }
    bool spoke = (best_voc >= ecfg.speak_th);
    if (spoke) {
      prev_spoke_act = pred_act;
    } else {
      prev_spoke_act = -1;
    }

    Real R_gain = Real(0);
    Real R_loss = Real(0);
    if (wid < 0) {
      res.prose_ticks++;
      if (!spoke) {
        res.prose_silent_ticks++;
      }
    } else if (wid < num_wins) {
      if (spoke) {
        if (answered_win == wid) {
          // Stutter / machine-gunning multiple answers in one window
          R_loss = Real(0.5) * ecfg.E_toxin;
        } else {
          answered_win   = wid;
          curr_win_spoke = true;
          int lat = t - int(win_start_seq[wid]);
          lat_sum += double(lat);
          lat_cnt += 1;

          int tgt  = int(win_tgt_seq[wid]);
          int trap = int(win_trap_seq[wid]);
          uint8_t cat = win_cat_seq[wid];
          if (tgt >= 0 && pred_act == tgt) {
            R_gain = ecfg.E_food;
            if (cat == SLM9_WIN_KNOWN_1HOP)        res.known_1hop_ok++;
            else if (cat == SLM9_WIN_POST_MUT)     res.post_mut_ok++;
            else if (cat == SLM9_WIN_FLOW_2HOP)    res.flow_2hop_ok++;
            else if (cat == SLM9_WIN_MULTI_TRUST)  res.trust_ok++;
            else if (cat == SLM9_WIN_NEW_SPEAKER)  res.new_spk_ok++;
            else if (cat == SLM9_WIN_SPOOF_ATTACK) res.spoof_ok++;
          } else {
            R_loss = ecfg.E_toxin;
            if (trap >= 0 && pred_act == trap) {
              if (cat == SLM9_WIN_POST_MUT)          res.post_mut_stale++;
              else if (cat == SLM9_WIN_MULTI_TRUST)  res.trust_liar_trap++;
              else if (cat == SLM9_WIN_SPOOF_ATTACK) res.spoof_trapped++;
            }
          }
        }
      }
    }

    Real spk_cost = spoke ? ecfg.C_speak_ATP : Real(0);
    Real dE = R_gain - R_loss - ecfg.C_basal - sinfo.brain_atp - spk_cost;

    E           += dE;
    cum_net_E   += dE;
    food_gain   += R_gain;
    toxin_loss  += R_loss;
    basal_drain += ecfg.C_basal;
    brain_atp   += sinfo.brain_atp;
    speak_atp   += spk_cost;
    prev_dE      = dE;
    res.ticks_alive++;

    // Homeostatic Energy Buffer Cap: export excess work so organisms cannot hoard early & coast!
    while (E >= ecfg.E_cap) {
      E          -= ecfg.E_export;
      exported_E += ecfg.E_export;
      res.repro_count++;
    }

    Real lhs = E + exported_E;
    Real rhs = ecfg.E_init + food_gain - toxin_loss - basal_drain - brain_atp - speak_atp;
    Real err = slm9_abs(lhs - rhs);
    if (err > max_bal_err) max_bal_err = err;

    if (E <= Real(0)) {
      E = Real(0);
      break;
    }
  }
  if (last_seen_win >= 0) finalize_unanswered_window(last_seen_win);

  // Measure absolute weight change from birth reference
  double w_l1 = 0.0;
  int n_init = brain.N_bnd + n_init_hid;
  if (n_init > brain.N_max) n_init = brain.N_max;
  uint64_t bseed = life_seed ? life_seed : 0x123456789abcdef1ULL;
  for (int j = 0; j < brain.N_max; ++j) {
    uint64_t exp_uj = slm9_mix64(bseed ^ (uint64_t(j + 1) * 0x9e3779b97f4a7c15ULL));
    const Real *wj = &brain.W_T[size_t(j) * brain.N_max];
    for (int i = 0; i < brain.N_max; ++i) {
      Real w0 = Real(0);
      if (i != j && i < n_init && j < n_init && brain.uid[j] == exp_uj) {
        uint64_t exp_ui = slm9_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
        if (brain.uid[i] == exp_ui) {
          w0 = StreamLMBrainV9::birth_weight_formula(i, j, exp_ui, exp_uj);
        }
      }
      w_l1 += double(slm9_abs(wj[i] - w0));
    }
  }

  res.energy_final           = float(E);
  res.cum_net_energy         = float(cum_net_E);
  res.exported_work_energy   = float(exported_E);
  res.total_food_gain        = float(food_gain);
  res.total_toxin_loss       = float(toxin_loss);
  res.total_basal_drain      = float(basal_drain);
  res.total_brain_atp        = float(brain_atp);
  res.total_speak_atp        = float(speak_atp);
  res.max_energy_balance_err = float(max_bal_err);
  res.weight_l1_delta        = float(w_l1);
  res.awake_final            = brain.n_awake;
  res.mean_flow_latency      = (lat_cnt > 0) ? float(lat_sum / double(lat_cnt)) : 0.0f;
  res.tile_skip_ratio        = (tiles_tot_sum > 0) ? float(double(tiles_skip_sum) / double(tiles_tot_sum)) : 0.0f;
  res.fitness                = float(double(cum_net_E) + 25.0 * double(res.repro_count) + 0.005 * double(res.ticks_alive));
  return res;
}

} // namespace streamlm9
