#pragma once
// ============================================================================
// StreamLM v29 — Accurate, Leak-Free Continuous Physical Chord Ecology:
//   * ZERO argmax / softmax action selector; peripheral vocal-muscle mechanical slack:
//     a_m = (u[OFF_PHON+m, 0] > ecfg.speak_th) ? tanh((u[OFF_PHON+m, 0] - ecfg.speak_th) * max(0, 1 + h[IDX_GLOT])) : 0
//     whenever (u8 == 0) || in_win (P0-8: chatter_flood distractors during open windows never gag vocal output).
//   * Reversible v25a-style listening rehearsal drive on [48..55] ONLY when (!in_win && u8 != 0);
//     strictly 0.0 motor clamp inside ALL open query-response windows and silence.
//   * P0-1 Terminal Window Settlement: zero target food/dissonance paid mid-window;
//     accumulated target reward/dissonance settles strictly at window close (win_rem == 1).
//   * P0-3 Smooth Proprioception: 0.35 * tanh(a_sum), 0.35 * sum(a_m * cos_m), 0.35 * sum(a_m * sin_m).
// ============================================================================

#include "core/streamlm_v29.hpp"

namespace streamlm27 {

static constexpr uint8_t SLM29_WIN_KNOWN_1HOP      = 0;
static constexpr uint8_t SLM29_WIN_UNKNOWN         = 1;
static constexpr uint8_t SLM29_WIN_POST_MUT        = 2;
static constexpr uint8_t SLM29_WIN_FLOW_2HOP       = 3;
static constexpr uint8_t SLM29_WIN_MULTI_TRUST     = 4;
static constexpr uint8_t SLM29_WIN_NEW_SPEAKER     = 5;
static constexpr uint8_t SLM29_WIN_SPOOF_ATTACK    = 6;
static constexpr uint8_t SLM29_WIN_CAL_SPEAKER     = 7;
static constexpr uint8_t SLM29_WIN_FLOW_3HOP       = 8;
static constexpr uint8_t SLM29_WIN_FLOW_2HOP_LATE  = 9;
static constexpr uint8_t SLM29_WIN_FLOW_3HOP_LATE  = 10;
static constexpr uint8_t SLM29_WIN_COMP_2FAC       = 11;
static constexpr uint8_t SLM29_WIN_NURSERY         = 12;

struct StreamLMRolloutResultV29 {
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
  float mean_2hop_late_latency;
  float mean_3hop_late_latency;
  float tile_skip_fwd_ratio;
  float tile_skip_plast_ratio;
  float mean_active_hid;
  float g_inh_final;
  float w127_frac;
  float s2_127_frac;
  float deep_interior_frac;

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
  int   flow_2hop_late_tot;
  int   flow_2hop_late_ok;
  int   flow_3hop_late_tot;
  int   flow_3hop_late_ok;
  int   seq_l1_tot;
  int   seq_l1_ok;
  int   seq_l2_tot;
  int   seq_l2_ok;
  int   seq_l3_tot;
  int   seq_l3_ok;
  int   trust_tot;
  int   trust_ok;
  int   trust_liar_trap;
  int   new_spk_tot;
  int   new_spk_ok;
  int   spoof_tot;
  int   spoof_ok;
  int   spoof_trapped;
  int   comp_tot;
  int   comp_ok;

  // v29 continuous-chord & query-window vocalization telemetry
  float max_abs_listen_motor_clamp;
  float nursery_dom_sum;
  float known_1hop_dom_sum;
  int   nursery_tot;
  int   nursery_ok;
  int   win_vocalizable_ticks;
};

SLM29_HD static inline StreamLMEnergyConfigV29 stage_energy_config_v29(int stage, float ramp = 1.0f) {
  StreamLMEnergyConfigV29 cfg = StreamLMEnergyConfigV29::defaults();
  float r = ramp < 0.0f ? 0.0f : (ramp > 1.0f ? 1.0f : ramp);
  if (stage == 0) {
    if (r < 0.5f) {
      // Stage 0A: Stationary Toxin-Free Non-Saturating Purity Nursery (ramp = 0.0 FIXED)
      cfg.E_food        = Real(38.0f);
      cfg.E_food_2hop   = cfg.E_food;
      cfg.E_food_3hop   = cfg.E_food;
      cfg.E_toxin       = Real(0.0f);
      cfg.C_basal       = Real(0.042f);
      cfg.C_speak_ATP   = Real(0.07f);
      cfg.c_hid_maint   = Real(0.004f);
      cfg.c_spike_atp   = Real(0.012f);
      cfg.c_vesicle_atp = Real(0.008f);
      cfg.c_plast_atp   = Real(0.0025f);
    } else {
      // Stage 0B: Stationary Gentle-Dissonance & L=1..2 Bridging (ramp = 1.0 FIXED)
      cfg.E_food        = Real(37.0f);
      cfg.E_food_2hop   = cfg.E_food;
      cfg.E_food_3hop   = cfg.E_food;
      cfg.E_toxin       = Real(4.0f);
      cfg.C_basal       = Real(0.048f);
      cfg.C_speak_ATP   = Real(0.12f);
      cfg.c_hid_maint   = Real(0.007f);
      cfg.c_spike_atp   = Real(0.020f);
      cfg.c_vesicle_atp = Real(0.013f);
      cfg.c_plast_atp   = Real(0.004f);
    }
  } else if (stage == 1) {
    cfg.E_food        = Real(38.0f - 2.0f * r);
    cfg.E_food_2hop   = cfg.E_food;
    cfg.E_food_3hop   = cfg.E_food;
    cfg.E_toxin       = Real(12.0f * r);
    cfg.C_speak_ATP   = Real(0.12f + 0.06f * r);
    cfg.c_hid_maint   = Real(0.005f + 0.007f * r);
    cfg.c_spike_atp   = Real(0.018f + 0.022f * r);
    cfg.c_vesicle_atp = Real(0.012f + 0.013f * r);
  } else if (stage == 3) {
    cfg.C_basal       = Real(0.082f);
    cfg.E_food        = Real(14.0f);
    cfg.E_food_2hop   = Real(52.0f);
    cfg.E_food_3hop   = Real(84.0f);
    cfg.E_toxin       = Real(6.0f * std::pow(14.0f / 6.0f, r));
    cfg.C_speak_ATP   = Real(0.12f + 0.06f * r);
  } else if (stage == 4) {
    cfg.E_cap         = Real(520.0f);
    cfg.E_food        = Real(24.0f);
    cfg.E_food_2hop   = Real(24.0f);
    cfg.E_food_3hop   = Real(24.0f);
    cfg.E_toxin       = Real(6.0f * std::pow(32.0f / 6.0f, r));
    cfg.C_speak_ATP   = Real(0.12f + 0.06f * r);
  } else {
    cfg.E_food        = Real(28.0f);
    cfg.E_food_2hop   = Real(28.0f);
    cfg.E_food_3hop   = Real(28.0f);
    cfg.E_toxin       = Real(6.0f * std::pow(22.0f / 6.0f, r));
    cfg.C_speak_ATP   = Real(0.12f + 0.06f * r);
  }
  return cfg;
}

SLM29_HD static inline Real food_for_window_cat_v29(const StreamLMEnergyConfigV29 &ecfg, uint8_t cat) {
  if (cat == SLM29_WIN_NURSERY) return Real(3.3);
  if (cat == SLM29_WIN_FLOW_2HOP || cat == SLM29_WIN_FLOW_2HOP_LATE) return ecfg.E_food_2hop;
  if (cat == SLM29_WIN_FLOW_3HOP || cat == SLM29_WIN_FLOW_3HOP_LATE) return ecfg.E_food_3hop;
  return ecfg.E_food;
}

SLM29_HD static inline Real seq_terminal_food_v29(Real e_base, int L) {
  if (L <= 1) return e_base;
  if (L == 2) return Real(3.2) * e_base;
  return Real(6.0) * e_base;
}

// Continuous chord dissonance rate per unit off-target muscle energy
SLM29_HD static inline Real dissonance_rate_v29(
    const StreamLMEnergyConfigV29 &ecfg, uint8_t cat, int L, int stage = 1, float ramp = 1.0f) {
  float r = ramp < 0.0f ? 0.0f : (ramp > 1.0f ? 1.0f : ramp);
  if (cat == SLM29_WIN_NURSERY) return Real(0.0);
  if (stage == 0) {
    if (r < 0.5f) return Real(0.0);
    return (L >= 2) ? Real(5.0) : ecfg.E_toxin;
  }
  Real e_base = food_for_window_cat_v29(ecfg, cat);
  if (L >= 2) {
    Real e_step = seq_terminal_food_v29(e_base, L) / Real(L);
    Real floor_d = Real(0.25) * e_step;
    Real raw_d = (floor_d > Real(2.0)) ? floor_d : Real(2.0);
    return (stage == 1) ? (raw_d * Real(r)) : raw_d;
  }
  if (cat == SLM29_WIN_FLOW_2HOP || cat == SLM29_WIN_FLOW_2HOP_LATE) return Real(7.8);
  if (cat == SLM29_WIN_FLOW_3HOP || cat == SLM29_WIN_FLOW_3HOP_LATE) return Real(12.2);
  Real floor_1 = (stage == 1) ? (Real(0.25) * e_base * Real(r)) : (Real(0.25) * e_base);
  return ecfg.E_toxin > floor_1 ? ecfg.E_toxin : floor_1;
}

SLM29_HD static inline Real extra_babble_loss_v29(
    const StreamLMEnergyConfigV29 &ecfg, int L, int stage = 1, float ramp = 1.0f) {
  float r = ramp < 0.0f ? 0.0f : (ramp > 1.0f ? 1.0f : ramp);
  if (L >= 2) {
    if (stage == 0) return (r < 0.5f) ? Real(0.0) : Real(1.0);
    return (stage == 1) ? (Real(2.0) * Real(r)) : Real(2.0);
  }
  return Real(0.5) * ecfg.E_toxin;
}

// Peripheral vocal-fold muscle mechanical slack transducer (zero argmax/softmax):
//   a_m = (u_m > speak_th) ? tanh((u_m - speak_th) * glot_gain) : 0
SLM29_HD static inline Real slm27_vocal_chord_amp(Real u_m, Real speak_th, Real glot_gain) {
  return (u_m > speak_th) ? slm27_tanh((u_m - speak_th) * glot_gain) : Real(0);
}

// Shared-air acoustic superposition: y_air = min(1.5, sum_{m=0..7} prev_a[m] * psi_{perm_phon[m]})
SLM29_HD static inline void slm27_encode_cochlea_chord(
    const Real *prev_a, const int8_t *perm_phon, Real *x_coch48) {
  for (int c = 0; c < SLM29_N_COCH; ++c) x_coch48[c] = Real(0);
  for (int m = 0; m < SLM29_N_PHON; ++m) {
    Real am = prev_a[m];
    if (am <= Real(0)) continue;
    uint8_t u8 = slm27_action_byte_of_index(int(perm_phon[m]));
    uint64_t h = slm27_mix64(uint64_t(u8) * 0x9e3779b97f4a7c15ULL ^ 0x517cc1b727220a95ULL);
    for (int b = 0; b < 4; ++b) {
      uint64_t hb = slm27_mix64(h + uint64_t(b) * 0xbf58476d1ce4e5b9ULL);
      int idx = b * 12 + int(hb % 12ULL);
      x_coch48[idx] += am;
    }
  }
  for (int c = 0; c < SLM29_N_COCH; ++c) {
    if (x_coch48[c] > Real(1.5)) x_coch48[c] = Real(1.5);
  }
}

// Smooth continuous chord proprioception on [60..62] (P0-3: no 1/(a_sum+1e-4) singularity!)
SLM29_HD static inline void slm27_encode_chord_prop(const Real *prev_a, Real *x_prop3) {
  Real a_sum = Real(0);
  Real c_sum = Real(0);
  Real s_sum = Real(0);
  for (int m = 0; m < SLM29_N_PHON; ++m) {
    Real am = prev_a[m];
    a_sum += am;
    Real ang = Real(0.7853981633974483) * Real(m);
#if defined(__CUDA_ARCH__) && !defined(SLM29_USE_DOUBLE)
    c_sum = __fmaf_rn(am, cosf(ang), c_sum);
    s_sum = __fmaf_rn(am, sinf(ang), s_sum);
#else
    c_sum = std::fma(am, std::cos(ang), c_sum);
    s_sum = std::fma(am, std::sin(ang), s_sum);
#endif
  }
  x_prop3[0] = Real(0.35) * slm27_tanh(a_sum);
  x_prop3[1] = Real(0.35) * c_sum;
  x_prop3[2] = Real(0.35) * s_sum;
}

static inline StreamLMRolloutResultV29 eval_stream_life_cpu_v29(
    StreamLMBrainV29 &brain,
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
    const uint8_t *win_len_seq,
    const int8_t  *win_trap_seq,
    const uint8_t *win_cat_seq,
    const int8_t  *perm_phon,
    int num_wins,
    bool plasticity_on = true,
    bool mitosis_on    = true,
    bool dense_ref     = false)
{
  StreamLMEnergyConfigV29 ecfg = stage_energy_config_v29(stage, ramp);
  brain.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  int8_t inv_perm[SLM29_N_PHON];
  for (int m = 0; m < SLM29_N_PHON; ++m) inv_perm[m] = int8_t(m);
  for (int m = 0; m < SLM29_N_PHON; ++m) {
    int g = int(perm_phon[m]);
    if (g >= 0 && g < SLM29_N_PHON) inv_perm[g] = int8_t(m);
  }

  StreamLMRolloutResultV29 res{};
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
  Real max_clamp   = Real(0);

  Real prev_a[SLM29_N_PHON];
  for (int m = 0; m < SLM29_N_PHON; ++m) prev_a[m] = Real(0);

  int  last_seen_win    = -1;
  int  curr_win_step    = 0;
  Real step_prog        = Real(0);
  Real win_tox_used     = Real(0);
  Real win_pending_gain = Real(0);
  Real win_pending_loss = Real(0);
  Real win_hit_energy   = Real(0);
  Real win_tot_energy   = Real(0);
  Real win_trap_energy  = Real(0);
  bool curr_win_spoke   = false;

  double lat_sum           = 0.0;
  int    lat_cnt           = 0;
  double lat_2hop_sum      = 0.0;
  int    lat_2hop_cnt      = 0;
  double lat_3hop_sum      = 0.0;
  int    lat_3hop_cnt      = 0;
  double lat_2hop_late_sum = 0.0;
  int    lat_2hop_late_cnt = 0;
  double lat_3hop_late_sum = 0.0;
  int    lat_3hop_late_cnt = 0;
  double nursery_dom_sum   = 0.0;
  double known1h_dom_sum   = 0.0;
  long long skip_fwd_sum   = 0;
  long long tiles_tot_sum  = 0;
  long long plast_eval_sum = 0;
  long long plast_tot_sum  = 0;
  long long hid_fire_sum   = 0;

  Real x_ext[SLM29_N_BND];
  Real h_bnd[SLM29_N_BND];

  auto finalize_window = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    uint8_t cat = win_cat_seq[wid];
    int L = int(win_len_seq[wid]);
    if (cat == SLM29_WIN_UNKNOWN) {
      if (win_tot_energy < Real(0.15)) res.unknown_silent++;
      return;
    }
    double dom = (win_tot_energy > Real(1e-6)) ? double(win_hit_energy / win_tot_energy) : 0.0;
    if (cat == SLM29_WIN_NURSERY) nursery_dom_sum += dom;
    else if (cat == SLM29_WIN_KNOWN_1HOP) known1h_dom_sum += dom;

    bool win_ok = false;
    if (L == 1) {
      win_ok = (win_hit_energy >= Real(0.50)) && (win_hit_energy > Real(0.50) * win_tot_energy);
    } else if (L >= 2) {
      win_ok = (curr_win_step == L) && (win_hit_energy > Real(0.50) * win_tot_energy);
    }
    if (win_ok) {
      if (cat == SLM29_WIN_NURSERY)              res.nursery_ok++;
      else if (cat == SLM29_WIN_KNOWN_1HOP)      res.known_1hop_ok++;
      else if (cat == SLM29_WIN_POST_MUT)        res.post_mut_ok++;
      else if (cat == SLM29_WIN_FLOW_2HOP)       res.flow_2hop_ok++;
      else if (cat == SLM29_WIN_FLOW_3HOP)       res.flow_3hop_ok++;
      else if (cat == SLM29_WIN_FLOW_2HOP_LATE)  res.flow_2hop_late_ok++;
      else if (cat == SLM29_WIN_FLOW_3HOP_LATE)  res.flow_3hop_late_ok++;
      else if (cat == SLM29_WIN_MULTI_TRUST)     res.trust_ok++;
      else if (cat == SLM29_WIN_NEW_SPEAKER)     res.new_spk_ok++;
      else if (cat == SLM29_WIN_SPOOF_ATTACK)    res.spoof_ok++;
      else if (cat == SLM29_WIN_COMP_2FAC)       res.comp_ok++;
      if (cat == SLM29_WIN_KNOWN_1HOP || cat == SLM29_WIN_POST_MUT) {
        if (L == 1) res.seq_l1_ok++;
        else if (L == 2) res.seq_l2_ok++;
        else if (L == 3) res.seq_l3_ok++;
      }
    } else if (win_trap_energy >= Real(0.50) && win_trap_energy > Real(0.50) * win_tot_energy) {
      if (cat == SLM29_WIN_POST_MUT)          res.post_mut_stale++;
      else if (cat == SLM29_WIN_MULTI_TRUST)  res.trust_liar_trap++;
      else if (cat == SLM29_WIN_SPOOF_ATTACK) res.spoof_trapped++;
    }
  };

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (last_seen_win >= 0) finalize_window(last_seen_win);
      if (wid >= 0 && wid < num_wins) {
        curr_win_step    = 0;
        step_prog        = Real(0);
        win_tox_used     = Real(0);
        win_pending_gain = Real(0);
        win_pending_loss = Real(0);
        win_hit_energy   = Real(0);
        win_tot_energy   = Real(0);
        win_trap_energy  = Real(0);
        curr_win_spoke   = false;
        uint8_t cat = win_cat_seq[wid];
        int L = int(win_len_seq[wid]);
        if (cat == SLM29_WIN_NURSERY)              res.nursery_tot++;
        else if (cat == SLM29_WIN_KNOWN_1HOP)      res.known_1hop_tot++;
        else if (cat == SLM29_WIN_UNKNOWN)         res.unknown_tot++;
        else if (cat == SLM29_WIN_POST_MUT)        res.post_mut_tot++;
        else if (cat == SLM29_WIN_FLOW_2HOP)       res.flow_2hop_tot++;
        else if (cat == SLM29_WIN_FLOW_3HOP)       res.flow_3hop_tot++;
        else if (cat == SLM29_WIN_FLOW_2HOP_LATE)  res.flow_2hop_late_tot++;
        else if (cat == SLM29_WIN_FLOW_3HOP_LATE)  res.flow_3hop_late_tot++;
        else if (cat == SLM29_WIN_MULTI_TRUST)     res.trust_tot++;
        else if (cat == SLM29_WIN_NEW_SPEAKER)     res.new_spk_tot++;
        else if (cat == SLM29_WIN_SPOOF_ATTACK)    res.spoof_tot++;
        else if (cat == SLM29_WIN_COMP_2FAC)       res.comp_tot++;
        if (cat == SLM29_WIN_KNOWN_1HOP || cat == SLM29_WIN_POST_MUT) {
          if (L == 1) res.seq_l1_tot++;
          else if (L == 2) res.seq_l2_tot++;
          else if (L == 3) res.seq_l3_tot++;
        }
      }
      last_seen_win = wid;
    }

    bool in_win = (wid >= 0 && wid < num_wins);
    uint8_t u8 = u8_seq[t];
    if (u8 != 0) {
      slm27_encode_cochlea(u8, x_ext);
    } else {
      slm27_encode_cochlea_chord(prev_a, perm_phon, x_ext);
    }
    // Reversible v25a-style listening rehearsal ONLY outside open response windows (!in_win && u8 != 0);
    // strictly ZERO motor clamp during ALL open query-response windows and silence (in_win || u8 == 0)!
    int act_in = (!in_win && u8 != 0) ? slm27_action_index_of_byte(u8) : -1;
    int m_rehear = (act_in >= 0) ? int(inv_perm[act_in]) : -1;
    for (int m = 0; m < SLM29_N_PHON; ++m) {
      x_ext[SLM29_OFF_PHON + m] = (m_rehear == m) ? Real(1) : Real(0);
      if (in_win || u8 == 0) {
        Real ac = slm27_abs(x_ext[SLM29_OFF_PHON + m]);
        if (ac > max_clamp) max_clamp = ac;
      }
    }
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM29_N_SPK; ++s) {
      x_ext[SLM29_OFF_SPK + s] = Real(sv[s]);
    }
    slm27_encode_chord_prop(prev_a, &x_ext[SLM29_OFF_PROP]);
    x_ext[SLM29_IDX_GLOT] = Real(0);

    Real blood_dE = slm27_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm27_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));

    StreamLMStepInfoV29 sinfo = brain.step(
        x_ext, blood_dE, blood_E, E, h_bnd, plasticity_on, mitosis_on, dense_ref);
    res.mitosis_total   += sinfo.mitosis_ev;
    res.apoptosis_total += sinfo.apoptosis_ev;
    skip_fwd_sum        += sinfo.tiles_skipped_fwd;
    tiles_tot_sum       += sinfo.tiles_total;
    plast_eval_sum      += sinfo.plast_edges_eval;
    plast_tot_sum       += sinfo.plast_edges_total;
    hid_fire_sum        += sinfo.n_hid_firing;

    // Peripheral vocal-fold chord transducer whenever (u8 == 0 || in_win)
    // (ZERO argmax/softmax; P0-8: chatter_flood distractors never gag mouth!)
    bool can_speak = (u8 == 0) || in_win;
    if (in_win && can_speak) res.win_vocalizable_ticks++;
    Real glot_raw  = Real(1) + h_bnd[SLM29_IDX_GLOT];
    Real glot_gain = (glot_raw > Real(0)) ? glot_raw : Real(0);
    Real a_sum     = Real(0);
    for (int m = 0; m < SLM29_N_PHON; ++m) {
      Real u_m = brain.u[(SLM29_OFF_PHON + m) * SLM29_U_DIM];
      Real am  = can_speak ? slm27_vocal_chord_amp(u_m, ecfg.speak_th, glot_gain) : Real(0);
      prev_a[m] = am;
      a_sum += am;
    }

    Real R_gain = Real(0);
    Real R_loss = Real(0);
    if (!in_win) {
      res.prose_ticks++;
      if (a_sum < Real(0.05)) res.prose_silent_ticks++;
    } else {
      win_tot_energy += a_sum;
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      if (!curr_win_spoke && a_sum >= Real(0.10)) {
        curr_win_spoke = true;
        int lat = t - int(win_start_seq[wid]);
        lat_sum += double(lat);
        lat_cnt += 1;
        if (cat == SLM29_WIN_FLOW_2HOP) {
          lat_2hop_sum += double(lat); lat_2hop_cnt += 1;
        } else if (cat == SLM29_WIN_FLOW_3HOP) {
          lat_3hop_sum += double(lat); lat_3hop_cnt += 1;
        } else if (cat == SLM29_WIN_FLOW_2HOP_LATE) {
          lat_2hop_late_sum += double(lat); lat_2hop_late_cnt += 1;
        } else if (cat == SLM29_WIN_FLOW_3HOP_LATE) {
          lat_3hop_late_sum += double(lat); lat_3hop_late_cnt += 1;
        }
      }

      Real tick_gain = Real(0);
      Real tick_loss = Real(0);
      if (L == 0) {
        if (ecfg.E_toxin > Real(0)) {
          Real rem_tox = ecfg.E_toxin - win_tox_used;
          if (rem_tox < Real(0)) rem_tox = Real(0);
          Real tox_this = ecfg.E_toxin * a_sum;
          if (tox_this > rem_tox) tox_this = rem_tox;
          win_tox_used += tox_this;
          tick_loss = tox_this;
        } else {
          tick_gain = Real(0);
          tick_loss = Real(0);
        }
      } else if (L == 1) {
        int tgt_g = int(win_tgt_seq[wid * SLM29_MAX_SEQ_LEN + 0]);
        int m_star = (tgt_g >= 0 && tgt_g < SLM29_N_PHON) ? int(inv_perm[tgt_g]) : -1;
        Real a_hit = (m_star >= 0) ? prev_a[m_star] : Real(0);
        Real a_off = a_sum - a_hit;
        if (a_off < Real(0)) a_off = Real(0);
        win_hit_energy += a_hit;
        int trap_g = int(win_trap_seq[wid]);
        if (trap_g >= 0 && trap_g < SLM29_N_PHON) {
          win_trap_energy += prev_a[int(inv_perm[trap_g])];
        }
        Real e_win = food_for_window_cat_v29(ecfg, cat);
        Real d_rate = dissonance_rate_v29(ecfg, cat, 1, stage, ramp);
        if (stage == 0 && ramp < 0.5f) {
          Real rem = Real(1) - step_prog;
          if (rem > Real(1e-6)) {
            Real purity = a_hit / (a_sum + Real(0.10));
            Real a_cap  = (Real(2.0) * a_hit < Real(1)) ? (Real(2.0) * a_hit) : Real(1);
            Real fu     = Real(0.28) * purity * a_cap;
            if (fu > rem) fu = rem;
            step_prog += fu;
            tick_gain = e_win * fu;
          }
          tick_loss = ecfg.E_toxin * a_off;
        } else if (cat == SLM29_WIN_NURSERY) {
          Real rem_frac = Real(1) - step_prog;
          if (rem_frac > Real(1e-6)) {
            Real purity = a_hit / (a_sum + Real(0.10));
            Real a_cap  = (Real(2.0) * a_hit < Real(1)) ? (Real(2.0) * a_hit) : Real(1);
            Real frac_used = purity * a_cap;
            if (frac_used > rem_frac) frac_used = rem_frac;
            step_prog += frac_used;
            tick_gain = e_win * frac_used;
          }
          tick_loss = Real(0);
        } else {
          Real rem = Real(1) - step_prog;
          if (rem > Real(1e-6)) {
            Real hit_used = (a_hit < rem) ? a_hit : rem;
            step_prog += hit_used;
            tick_gain = e_win * hit_used;
            tick_loss = d_rate * a_off;
          } else {
            tick_loss = Real(0.5) * d_rate * a_sum;
          }
        }
      } else {
        Real e_win = food_for_window_cat_v29(ecfg, cat);
        Real d_rate = dissonance_rate_v29(ecfg, cat, L, stage, ramp);
        if (curr_win_step < L) {
          int tgt_g = int(win_tgt_seq[wid * SLM29_MAX_SEQ_LEN + curr_win_step]);
          int m_star = (tgt_g >= 0 && tgt_g < SLM29_N_PHON) ? int(inv_perm[tgt_g]) : -1;
          Real a_hit = (m_star >= 0) ? prev_a[m_star] : Real(0);
          Real a_off = a_sum - a_hit;
          if (a_off < Real(0)) a_off = Real(0);
          win_hit_energy += a_hit;
          if (stage == 0 && ramp < 0.5f) {
            Real purity = a_hit / (a_sum + Real(0.10));
            step_prog += purity * a_hit;
            tick_loss = ecfg.E_toxin * a_off;
          } else {
            step_prog += a_hit;
            tick_loss = d_rate * a_off;
          }
          if (step_prog >= Real(1)) {
            curr_win_step++;
            step_prog = Real(0);
            if (curr_win_step == L) {
              tick_gain = seq_terminal_food_v29(e_win, L);
            }
          }
        } else {
          tick_loss = extra_babble_loss_v29(ecfg, L, stage, ramp) * a_sum;
        }
      }
      // P0-1 Terminal Window Settlement: zero target reward/dissonance leaked mid-window!
      win_pending_gain += tick_gain;
      win_pending_loss += tick_loss;
      bool is_win_end = (t + 1 == T) || (int(win_id_seq[t + 1]) != wid);
      if (is_win_end) {
        R_gain = win_pending_gain;
        R_loss = win_pending_loss;
        win_pending_gain = Real(0);
        win_pending_loss = Real(0);
      }
    }

    Real spk_cost = ecfg.C_speak_ATP * a_sum;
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
    Real err = slm27_abs(lhs - rhs);
    if (err > max_bal_err) max_bal_err = err;

    if (E <= Real(0)) {
      E = Real(0);
      break;
    }
  }
  if (last_seen_win >= 0) finalize_window(last_seen_win);

  double w_l1 = 0.0;
  long long w127_cnt = 0, s2_127_cnt = 0;
  int n_init = brain.N_bnd + n_init_hid;
  if (n_init > brain.N_max) n_init = brain.N_max;
  uint64_t bseed = life_seed ? life_seed : 0x123456789abcdef1ULL;

  int cort_alive = 0, cort_deep = 0;
  for (int i = brain.N_bnd; i < brain.N_max; ++i) {
    if (brain.alive[i]) {
      cort_alive++;
      if (!brain.sens_rec[i]) cort_deep++;
    }
  }

  for (int j = 0; j < brain.N_max; ++j) {
    uint64_t exp_uj = slm27_mix64(bseed ^ (uint64_t(j + 1) * 0x9e3779b97f4a7c15ULL));
    bool j_orig = (j < n_init && brain.uid[j] == exp_uj);
    const int8_t *wj  = &brain.W_T[size_t(j) * brain.N_max];
    const int8_t *s2j = &brain.S2_T[size_t(j) * brain.N_max];
    for (int i = 0; i < brain.N_max; ++i) {
      int8_t w0q = int8_t(0);
      if (j_orig && i != j && i < n_init && slm27_is_plastic_post(i)) {
        uint64_t exp_ui = slm27_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
        if (brain.uid[i] == exp_ui) {
          w0q = brain.dna.birth_weight_q(i, j, exp_ui, exp_uj, brain.sens_rec[i] != 0);
        }
      }
      int diff_q = int(wj[i]) - int(w0q);
      if (diff_q < 0) diff_q = -diff_q;
      w_l1 += double(diff_q) * (4.0 / 127.0);
      if (wj[i] == SLM29_Q_MAX || wj[i] == -SLM29_Q_MAX) w127_cnt++;
      if (s2j[i] == SLM29_Q_MAX || s2j[i] == -SLM29_Q_MAX) s2_127_cnt++;
    }
  }
  double nn_tot = double(size_t(brain.N_max) * size_t(brain.N_max));

  res.energy_final               = float(E);
  res.cum_net_energy             = float(cum_net_E);
  res.exported_work_energy       = float(exported_E);
  res.total_food_gain            = float(food_gain);
  res.total_toxin_loss           = float(toxin_loss);
  res.total_basal_drain          = float(basal_drain);
  res.total_brain_atp            = float(brain_atp);
  res.total_speak_atp            = float(speak_atp);
  res.max_energy_balance_err     = float(max_bal_err);
  res.weight_l1_delta            = float(w_l1);
  res.awake_final                = brain.n_awake;
  res.mean_flow_latency          = (lat_cnt > 0) ? float(lat_sum / double(lat_cnt)) : 0.0f;
  res.mean_2hop_latency          = (lat_2hop_cnt > 0) ? float(lat_2hop_sum / double(lat_2hop_cnt)) : 0.0f;
  res.mean_3hop_latency          = (lat_3hop_cnt > 0) ? float(lat_3hop_sum / double(lat_3hop_cnt)) : 0.0f;
  res.mean_2hop_late_latency     = (lat_2hop_late_cnt > 0) ? float(lat_2hop_late_sum / double(lat_2hop_late_cnt)) : 0.0f;
  res.mean_3hop_late_latency     = (lat_3hop_late_cnt > 0) ? float(lat_3hop_late_sum / double(lat_3hop_late_cnt)) : 0.0f;
  res.tile_skip_fwd_ratio        = (tiles_tot_sum > 0) ? float(double(skip_fwd_sum) / double(tiles_tot_sum)) : 0.0f;
  res.tile_skip_plast_ratio      = (plast_tot_sum > 0) ? float(1.0 - double(plast_eval_sum) / double(plast_tot_sum)) : 1.0f;
  res.mean_active_hid            = (res.ticks_alive > 0) ? float(double(hid_fire_sum) / double(res.ticks_alive)) : 0.0f;
  res.g_inh_final                = float(brain.g_inh);
  res.w127_frac                  = float(double(w127_cnt) / nn_tot);
  res.s2_127_frac                = float(double(s2_127_cnt) / nn_tot);
  res.deep_interior_frac         = (cort_alive > 0) ? float(double(cort_deep) / double(cort_alive)) : 0.0f;
  res.max_abs_listen_motor_clamp = float(max_clamp);
  res.nursery_dom_sum            = float(nursery_dom_sum);
  res.known_1hop_dom_sum         = float(known1h_dom_sum);
  res.fitness                    = float(double(cum_net_E) + 25.0 * double(res.repro_count) + 0.005 * double(res.ticks_alive));
  return res;
}

} // namespace streamlm27
