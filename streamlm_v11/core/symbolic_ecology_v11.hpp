#pragma once
// ============================================================================
// StreamLM v11 — Single-Source-of-Truth Full-Duplex Symbolic Ecology Rollout
// ============================================================================

#include "core/streamlm_v11.hpp"

namespace streamlm11 {

static constexpr uint8_t SLM11_WIN_KNOWN_1HOP   = 0;
static constexpr uint8_t SLM11_WIN_UNKNOWN      = 1;
static constexpr uint8_t SLM11_WIN_POST_MUT     = 2;
static constexpr uint8_t SLM11_WIN_FLOW_2HOP    = 3;
static constexpr uint8_t SLM11_WIN_MULTI_TRUST  = 4;
static constexpr uint8_t SLM11_WIN_NEW_SPEAKER  = 5;
static constexpr uint8_t SLM11_WIN_SPOOF_ATTACK = 6;
static constexpr uint8_t SLM11_WIN_CAL_SPEAKER  = 7; // separate calibration entities in L4 boot (excluded from contested trust_acc!)

struct StreamLMRolloutResultV11 {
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
  float tile_skip_fwd_ratio;
  float tile_skip_plast_ratio; // Dual-sided 2D spine-skip ratio: 1 - (eval_edges / N_awake^2)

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

SLM11_HD static inline StreamLMEnergyConfigV11 stage_energy_config_v11(int stage, float ramp = 1.0f) {
  StreamLMEnergyConfigV11 cfg = StreamLMEnergyConfigV11::defaults();
  float r = ramp < 0.0f ? 0.0f : (ramp > 1.0f ? 1.0f : ramp);
  if (stage <= 1) {
    cfg.E_food        = Real(38.0f - 2.0f * r);
    cfg.E_toxin       = Real(6.5f * std::pow(12.0f / 6.5f, r));
    cfg.C_speak_ATP   = Real(0.08f + 0.14f * r);
    cfg.c_hid_maint   = Real(0.005f + 0.007f * r);
    cfg.c_spike_atp   = Real(0.018f + 0.022f * r);
    cfg.c_vesicle_atp = Real(0.012f + 0.013f * r);
  } else if (stage == 4) {
    // Stage 4 calibrated zero-recency-profit physics (p* = 30/54 = 55.6%):
    // 50% Recency Oracle loses 0.5*24 - 0.5*30 = -3.0/query (<0 live F-T, <0.04 repro/stream),
    // while >=56% speaker-trust learners immediately beat Silent Stone (-91.3)!
    cfg.E_cap       = Real(460.0f);
    cfg.E_food      = Real(24.0f);
    cfg.E_toxin     = Real(6.0f * std::pow(30.0f / 6.0f, r));
    cfg.C_speak_ATP = Real(0.12f + 0.10f * r);
  } else {
    cfg.E_food      = Real(28.0f);
    cfg.E_toxin     = Real(6.0f * std::pow(22.0f / 6.0f, r));
    cfg.C_speak_ATP = Real(0.12f + 0.10f * r);
  }
  return cfg;
}

static inline StreamLMRolloutResultV11 eval_stream_life_cpu_v11(
    StreamLMBrainV11 &brain,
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
  StreamLMEnergyConfigV11 ecfg = stage_energy_config_v11(stage, ramp);
  brain.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  StreamLMRolloutResultV11 res{};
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
  long long skip_fwd_sum    = 0;
  long long tiles_tot_sum   = 0;
  long long plast_eval_sum  = 0;
  long long plast_tot_sum   = 0;

  Real x_ext[SLM11_N_BND];
  Real h_bnd[SLM11_N_BND];

  auto finalize_unanswered_window = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    if (win_cat_seq[wid] == SLM11_WIN_UNKNOWN && !curr_win_spoke) {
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
        if (cat == SLM11_WIN_KNOWN_1HOP)        res.known_1hop_tot++;
        else if (cat == SLM11_WIN_UNKNOWN)      res.unknown_tot++;
        else if (cat == SLM11_WIN_POST_MUT)     res.post_mut_tot++;
        else if (cat == SLM11_WIN_FLOW_2HOP)    res.flow_2hop_tot++;
        else if (cat == SLM11_WIN_MULTI_TRUST)  res.trust_tot++;
        else if (cat == SLM11_WIN_NEW_SPEAKER)  res.new_spk_tot++;
        else if (cat == SLM11_WIN_SPOOF_ATTACK) res.spoof_tot++;
      }
      last_seen_win = wid;
    }

    uint8_t u8 = u8_seq[t];
    slm11_encode_cochlea(u8, x_ext);
    int act_in = slm11_action_index_of_byte(u8);
    for (int a = 0; a < SLM11_N_PHON; ++a) {
      x_ext[SLM11_OFF_PHON + a] = (act_in == a) ? Real(1) : Real(0);
    }
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM11_N_SPK; ++s) {
      x_ext[SLM11_OFF_SPK + s] = Real(sv[s]);
    }
    if (prev_spoke_act >= 0) {
      Real ang = Real(0.7853981633974483) * Real(prev_spoke_act);
      x_ext[SLM11_OFF_PROP + 0] = Real(0.35);
      x_ext[SLM11_OFF_PROP + 1] = Real(0.35) * std::cos(ang);
      x_ext[SLM11_OFF_PROP + 2] = Real(0.35) * std::sin(ang);
    } else {
      x_ext[SLM11_OFF_PROP + 0] = Real(0);
      x_ext[SLM11_OFF_PROP + 1] = Real(0);
      x_ext[SLM11_OFF_PROP + 2] = Real(0);
    }
    x_ext[SLM11_IDX_GLOT] = Real(0);

    Real blood_dE = slm11_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm11_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));

    StreamLMStepInfoV11 sinfo = brain.step(
        x_ext, blood_dE, blood_E, E, h_bnd, plasticity_on, mitosis_on, dense_ref);
    res.mitosis_total   += sinfo.mitosis_ev;
    res.apoptosis_total += sinfo.apoptosis_ev;
    skip_fwd_sum        += sinfo.tiles_skipped_fwd;
    tiles_tot_sum       += sinfo.tiles_total;
    plast_eval_sum      += sinfo.plast_edges_eval;
    plast_tot_sum       += sinfo.plast_edges_total;

    Real glot_gain = Real(1) + h_bnd[SLM11_IDX_GLOT];
    int  pred_act  = 0;
    Real best_voc  = brain.cur[SLM11_OFF_PHON] * glot_gain;
    for (int a = 1; a < SLM11_N_PHON; ++a) {
      Real va = brain.cur[SLM11_OFF_PHON + a] * glot_gain;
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
          if (cat == SLM11_WIN_FLOW_2HOP) {
            lat_2hop_sum += double(lat);
            lat_2hop_cnt += 1;
          }
          if (tgt >= 0 && pred_act == tgt) {
            R_gain = ecfg.E_food;
            if (cat == SLM11_WIN_KNOWN_1HOP)        res.known_1hop_ok++;
            else if (cat == SLM11_WIN_POST_MUT)     res.post_mut_ok++;
            else if (cat == SLM11_WIN_FLOW_2HOP)    res.flow_2hop_ok++;
            else if (cat == SLM11_WIN_MULTI_TRUST)  res.trust_ok++;
            else if (cat == SLM11_WIN_NEW_SPEAKER)  res.new_spk_ok++;
            else if (cat == SLM11_WIN_SPOOF_ATTACK) res.spoof_ok++;
          } else {
            R_loss = ecfg.E_toxin;
            if (trap >= 0 && pred_act == trap) {
              if (cat == SLM11_WIN_POST_MUT)          res.post_mut_stale++;
              else if (cat == SLM11_WIN_MULTI_TRUST)  res.trust_liar_trap++;
              else if (cat == SLM11_WIN_SPOOF_ATTACK) res.spoof_trapped++;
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
    Real err = slm11_abs(lhs - rhs);
    if (err > max_bal_err) max_bal_err = err;

    if (E <= Real(0)) {
      E = Real(0);
      break;
    }
  }
  if (last_seen_win >= 0) finalize_unanswered_window(last_seen_win);

  double w_l1 = 0.0;
  int n_init = brain.N_bnd + n_init_hid;
  if (n_init > brain.N_max) n_init = brain.N_max;
  uint64_t bseed = life_seed ? life_seed : 0x123456789abcdef1ULL;
  for (int j = 0; j < brain.N_max; ++j) {
    uint64_t exp_uj = slm11_mix64(bseed ^ (uint64_t(j + 1) * 0x9e3779b97f4a7c15ULL));
    const Real *wj = &brain.W_T[size_t(j) * brain.N_max];
    for (int i = 0; i < brain.N_max; ++i) {
      Real w0 = Real(0);
      if (i != j && i < n_init && j < n_init && brain.uid[j] == exp_uj) {
        uint64_t exp_ui = slm11_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
        if (brain.uid[i] == exp_ui) {
          w0 = StreamLMBrainV11::birth_weight_formula(i, j, exp_ui, exp_uj);
        }
      }
      w_l1 += double(slm11_abs(wj[i] - w0));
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
  res.mean_2hop_latency      = (lat_2hop_cnt > 0) ? float(lat_2hop_sum / double(lat_2hop_cnt)) : 0.0f;
  res.tile_skip_fwd_ratio    = (tiles_tot_sum > 0) ? float(double(skip_fwd_sum) / double(tiles_tot_sum)) : 0.0f;
  res.tile_skip_plast_ratio  = (plast_tot_sum > 0) ? float(1.0 - double(plast_eval_sum) / double(plast_tot_sum)) : 1.0f;
  res.fitness                = float(double(cum_net_E) + 25.0 * double(res.repro_count) + 0.005 * double(res.ticks_alive));
  return res;
}

} // namespace streamlm11
