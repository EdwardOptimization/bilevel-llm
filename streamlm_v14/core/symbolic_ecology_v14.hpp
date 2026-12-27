#pragma once
// ============================================================================
// StreamLM v14 — Single-Source-of-Truth Full-Duplex Symbolic Ecology Rollout
//   * Stage 3 Savanna Food-Chain Outcome Pricing:
//     - Adult basal respiration C_basal = 0.082
//     - 1-hop grass: 14.0 cal | 2-hop prey: 42.0 cal | 3-hop big-game: 64.0 cal
//     - Toxin ramp: 6.0 -> 14.0 (strictly starves 12.5% blind guessing & 1-hop coasting)
//   * Native int8_nearest saturation tracking (w127_frac, s2_127_frac)
// ============================================================================

#include "core/streamlm_v14.hpp"

namespace streamlm14 {

static constexpr uint8_t SLM14_WIN_KNOWN_1HOP   = 0;
static constexpr uint8_t SLM14_WIN_UNKNOWN      = 1;
static constexpr uint8_t SLM14_WIN_POST_MUT     = 2;
static constexpr uint8_t SLM14_WIN_FLOW_2HOP    = 3;
static constexpr uint8_t SLM14_WIN_MULTI_TRUST  = 4;
static constexpr uint8_t SLM14_WIN_NEW_SPEAKER  = 5;
static constexpr uint8_t SLM14_WIN_SPOOF_ATTACK = 6;
static constexpr uint8_t SLM14_WIN_CAL_SPEAKER  = 7;
static constexpr uint8_t SLM14_WIN_FLOW_3HOP    = 8;

struct StreamLMRolloutResultV14 {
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
  float mean_2hop_latency;
  float mean_3hop_latency;
  float tile_skip_fwd_ratio;
  float tile_skip_plast_ratio;
  float mean_active_hid;
  float g_inh_final;
  float w127_frac;
  float s2_127_frac;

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
  int   flow_3hop_tot;
  int   flow_3hop_ok;
  int   trust_tot;
  int   trust_ok;
  int   trust_liar_trap;
  int   new_spk_tot;
  int   new_spk_ok;
  int   spoof_tot;
  int   spoof_ok;
  int   spoof_trapped;
};

SLM14_HD static inline StreamLMEnergyConfigV14 stage_energy_config_v14(int stage, float ramp = 1.0f) {
  StreamLMEnergyConfigV14 cfg = StreamLMEnergyConfigV14::defaults();
  float r = ramp < 0.0f ? 0.0f : (ramp > 1.0f ? 1.0f : ramp);
  if (stage <= 1) {
    cfg.E_food        = Real(38.0f - 2.0f * r);
    cfg.E_food_2hop   = cfg.E_food;
    cfg.E_food_3hop   = cfg.E_food;
    cfg.E_toxin       = Real(6.5f * std::pow(12.0f / 6.5f, r));
    cfg.C_speak_ATP   = Real(0.08f + 0.14f * r);
    cfg.c_hid_maint   = Real(0.005f + 0.007f * r);
    cfg.c_spike_atp   = Real(0.018f + 0.022f * r);
    cfg.c_vesicle_atp = Real(0.012f + 0.013f * r);
  } else if (stage == 3) {
    // Variable 1/2/3-Hop Savanna Food-Chain Ecology (pure outcome pricing by prey species)
    cfg.C_basal       = Real(0.082f);
    cfg.E_food        = Real(14.0f);  // 1-hop grass (cannot coast to reproduction)
    cfg.E_food_2hop   = Real(42.0f);  // 2-hop prey
    cfg.E_food_3hop   = Real(64.0f);  // 3-hop big-game prey
    cfg.E_toxin       = Real(6.0f * std::pow(14.0f / 6.0f, r));
    cfg.C_speak_ATP   = Real(0.12f + 0.10f * r);
  } else if (stage == 4) {
    cfg.E_cap         = Real(480.0f);
    cfg.E_food        = Real(24.0f);
    cfg.E_food_2hop   = Real(24.0f);
    cfg.E_food_3hop   = Real(24.0f);
    cfg.E_toxin       = Real(6.0f * std::pow(30.0f / 6.0f, r));
    cfg.C_speak_ATP   = Real(0.12f + 0.10f * r);
  } else {
    cfg.E_food        = Real(28.0f);
    cfg.E_food_2hop   = Real(28.0f);
    cfg.E_food_3hop   = Real(28.0f);
    cfg.E_toxin       = Real(6.0f * std::pow(22.0f / 6.0f, r));
    cfg.C_speak_ATP   = Real(0.12f + 0.10f * r);
  }
  return cfg;
}

SLM14_HD static inline Real food_for_window_cat_v14(const StreamLMEnergyConfigV14 &ecfg, uint8_t cat) {
  if (cat == SLM14_WIN_FLOW_2HOP) return ecfg.E_food_2hop;
  if (cat == SLM14_WIN_FLOW_3HOP) return ecfg.E_food_3hop;
  return ecfg.E_food;
}

static inline StreamLMRolloutResultV14 eval_stream_life_cpu_v14(
    StreamLMBrainV14 &brain,
    const float *dna_raw,
    int hc, int hl, int n_init_hid,
    int stage,
    float ramp,
    uint64_t life_seed,
    int T,
    const uint8_t *u8_seq,
    const float   *spk_seq,
    const int16_t *win_id_seq,
    const int16_t *win_start_seq,
    const int8_t  *win_tgt_seq,
    const int8_t  *win_trap_seq,
    const uint8_t *win_cat_seq,
    int num_wins,
    bool plasticity_on = true,
    bool mitosis_on    = true,
    bool dense_ref     = false)
{
  StreamLMEnergyConfigV14 ecfg = stage_energy_config_v14(stage, ramp);
  brain.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  StreamLMRolloutResultV14 res{};
  Real E           = ecfg.E_init;
  Real cum_net_E   = Real(0);
  Real exported_E  = Real(0);
  Real food_gain   = Real(0);
  Real toxin_loss  = Real(0);
  Real basal_drain = Real(0);
  Real brain_atp   = Real(0);
  Real speak_atp   = Real(0);
  Real max_bal_err = Real(0);
  Real prev_dE     = Real(0);

  int  prev_spoke_act = -1;
  int  answered_win   = -1;
  int  last_seen_win  = -1;
  bool curr_win_spoke = false;

  double lat_sum        = 0.0;
  int    lat_cnt        = 0;
  double lat_2hop_sum   = 0.0;
  int    lat_2hop_cnt   = 0;
  double lat_3hop_sum   = 0.0;
  int    lat_3hop_cnt   = 0;
  long long skip_fwd_sum    = 0;
  long long tiles_tot_sum   = 0;
  long long plast_eval_sum  = 0;
  long long plast_tot_sum   = 0;
  long long hid_fire_sum    = 0;

  Real x_ext[SLM14_N_BND];
  Real h_bnd[SLM14_N_BND];

  auto finalize_unanswered_window = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    if (win_cat_seq[wid] == SLM14_WIN_UNKNOWN && !curr_win_spoke) {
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
        if (cat == SLM14_WIN_KNOWN_1HOP)        res.known_1hop_tot++;
        else if (cat == SLM14_WIN_UNKNOWN)      res.unknown_tot++;
        else if (cat == SLM14_WIN_POST_MUT)     res.post_mut_tot++;
        else if (cat == SLM14_WIN_FLOW_2HOP)    res.flow_2hop_tot++;
        else if (cat == SLM14_WIN_FLOW_3HOP)    res.flow_3hop_tot++;
        else if (cat == SLM14_WIN_MULTI_TRUST)  res.trust_tot++;
        else if (cat == SLM14_WIN_NEW_SPEAKER)  res.new_spk_tot++;
        else if (cat == SLM14_WIN_SPOOF_ATTACK) res.spoof_tot++;
      }
      last_seen_win = wid;
    }

    uint8_t u8 = u8_seq[t];
    slm14_encode_cochlea(u8, x_ext);
    int act_in = slm14_action_index_of_byte(u8);
    for (int a = 0; a < SLM14_N_PHON; ++a) {
      x_ext[SLM14_OFF_PHON + a] = (act_in == a) ? Real(1) : Real(0);
    }
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM14_N_SPK; ++s) {
      x_ext[SLM14_OFF_SPK + s] = Real(sv[s]);
    }
    if (prev_spoke_act >= 0) {
      Real ang = Real(0.7853981633974483) * Real(prev_spoke_act);
      x_ext[SLM14_OFF_PROP + 0] = Real(0.35);
      x_ext[SLM14_OFF_PROP + 1] = Real(0.35) * std::cos(ang);
      x_ext[SLM14_OFF_PROP + 2] = Real(0.35) * std::sin(ang);
    } else {
      x_ext[SLM14_OFF_PROP + 0] = Real(0);
      x_ext[SLM14_OFF_PROP + 1] = Real(0);
      x_ext[SLM14_OFF_PROP + 2] = Real(0);
    }
    x_ext[SLM14_IDX_GLOT] = Real(0);

    Real blood_dE = slm14_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm14_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));

    StreamLMStepInfoV14 sinfo = brain.step(
        x_ext, blood_dE, blood_E, E, h_bnd, plasticity_on, mitosis_on, dense_ref);
    res.mitosis_total   += sinfo.mitosis_ev;
    res.apoptosis_total += sinfo.apoptosis_ev;
    skip_fwd_sum        += sinfo.tiles_skipped_fwd;
    tiles_tot_sum       += sinfo.tiles_total;
    plast_eval_sum      += sinfo.plast_edges_eval;
    plast_tot_sum       += sinfo.plast_edges_total;
    hid_fire_sum        += sinfo.n_hid_firing;

    Real glot_gain = Real(1) + h_bnd[SLM14_IDX_GLOT];
    int  pred_act  = 0;
    Real best_voc  = brain.cur[SLM14_OFF_PHON] * glot_gain;
    for (int a = 1; a < SLM14_N_PHON; ++a) {
      Real va = brain.cur[SLM14_OFF_PHON + a] * glot_gain;
      if (va > best_voc) {
        best_voc = va;
        pred_act = a;
      }
    }
    bool spoke = (best_voc >= ecfg.speak_th);
    prev_spoke_act = spoke ? pred_act : -1;

    Real R_gain = Real(0);
    Real R_loss = Real(0);
    if (wid < 0) {
      res.prose_ticks++;
      if (!spoke) res.prose_silent_ticks++;
    } else if (wid < num_wins) {
      if (spoke) {
        if (answered_win == wid) {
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
          if (cat == SLM14_WIN_FLOW_2HOP) {
            lat_2hop_sum += double(lat);
            lat_2hop_cnt += 1;
          } else if (cat == SLM14_WIN_FLOW_3HOP) {
            lat_3hop_sum += double(lat);
            lat_3hop_cnt += 1;
          }
          if (tgt >= 0 && pred_act == tgt) {
            R_gain = food_for_window_cat_v14(ecfg, cat);
            if (cat == SLM14_WIN_KNOWN_1HOP)        res.known_1hop_ok++;
            else if (cat == SLM14_WIN_POST_MUT)     res.post_mut_ok++;
            else if (cat == SLM14_WIN_FLOW_2HOP)    res.flow_2hop_ok++;
            else if (cat == SLM14_WIN_FLOW_3HOP)    res.flow_3hop_ok++;
            else if (cat == SLM14_WIN_MULTI_TRUST)  res.trust_ok++;
            else if (cat == SLM14_WIN_NEW_SPEAKER)  res.new_spk_ok++;
            else if (cat == SLM14_WIN_SPOOF_ATTACK) res.spoof_ok++;
          } else {
            R_loss = ecfg.E_toxin;
            if (trap >= 0 && pred_act == trap) {
              if (cat == SLM14_WIN_POST_MUT)          res.post_mut_stale++;
              else if (cat == SLM14_WIN_MULTI_TRUST)  res.trust_liar_trap++;
              else if (cat == SLM14_WIN_SPOOF_ATTACK) res.spoof_trapped++;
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

    while (E >= ecfg.E_cap) {
      E          -= ecfg.E_export;
      exported_E += ecfg.E_export;
      res.repro_count++;
    }

    Real lhs = E + exported_E;
    Real rhs = ecfg.E_init + food_gain - toxin_loss - basal_drain - brain_atp - speak_atp;
    Real err = slm14_abs(lhs - rhs);
    if (err > max_bal_err) max_bal_err = err;

    if (E <= Real(0)) {
      E = Real(0);
      break;
    }
  }
  if (last_seen_win >= 0) finalize_unanswered_window(last_seen_win);

  double w_l1 = 0.0;
  long long w127_cnt = 0, s2_127_cnt = 0;
  int n_init = brain.N_bnd + n_init_hid;
  if (n_init > brain.N_max) n_init = brain.N_max;
  uint64_t bseed = life_seed ? life_seed : 0x123456789abcdef1ULL;
  for (int j = 0; j < brain.N_max; ++j) {
    uint64_t exp_uj = slm14_mix64(bseed ^ (uint64_t(j + 1) * 0x9e3779b97f4a7c15ULL));
    const int8_t *wj  = &brain.W_T[size_t(j) * brain.N_max];
    const int8_t *s2j = &brain.S2_T[size_t(j) * brain.N_max];
    for (int i = 0; i < brain.N_max; ++i) {
      int8_t w0q = int8_t(0);
      if (i != j && i < n_init && j < n_init && brain.uid[j] == exp_uj) {
        uint64_t exp_ui = slm14_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
        if (brain.uid[i] == exp_ui) {
          w0q = StreamLMBrainV14::birth_weight_q(i, j, exp_ui, exp_uj);
        }
      }
      int diff_q = int(wj[i]) - int(w0q);
      if (diff_q < 0) diff_q = -diff_q;
      w_l1 += double(diff_q) * (4.0 / 127.0);
      if (wj[i] == SLM14_Q_MAX || wj[i] == -SLM14_Q_MAX) w127_cnt++;
      if (s2j[i] == SLM14_Q_MAX || s2j[i] == -SLM14_Q_MAX) s2_127_cnt++;
    }
  }
  double nn_tot = double(size_t(brain.N_max) * size_t(brain.N_max));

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
  res.mean_2hop_latency      = (lat_2hop_cnt > 0) ? float(lat_2hop_sum / double(lat_2hop_cnt)) : 0.0f;
  res.mean_3hop_latency      = (lat_3hop_cnt > 0) ? float(lat_3hop_sum / double(lat_3hop_cnt)) : 0.0f;
  res.tile_skip_fwd_ratio    = (tiles_tot_sum > 0) ? float(double(skip_fwd_sum) / double(tiles_tot_sum)) : 0.0f;
  res.tile_skip_plast_ratio  = (plast_tot_sum > 0) ? float(1.0 - double(plast_eval_sum) / double(plast_tot_sum)) : 1.0f;
  res.mean_active_hid        = (res.ticks_alive > 0) ? float(double(hid_fire_sum) / double(res.ticks_alive)) : 0.0f;
  res.g_inh_final            = float(brain.g_inh);
  res.w127_frac              = float(double(w127_cnt) / nn_tot);
  res.s2_127_frac            = float(double(s2_127_cnt) / nn_tot);
  res.fitness                = float(double(cum_net_E) + 25.0 * double(res.repro_count) + 0.005 * double(res.ticks_alive));
  return res;
}

} // namespace streamlm14
