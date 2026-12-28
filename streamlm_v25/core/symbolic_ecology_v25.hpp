#pragma once
// ============================================================================
// StreamLM v25 — Zero-Argmax Continuous Physical Chord Vocalization Ecology (v25a)
//   * ZERO external argmax / softmax action selector:
//     Graded post-soma vocal-fold muscle transducer during vocalization silence (u8 == 0):
//     a_m = (u[OFF_PHON+m, 0] > ecfg.speak_th) ? tanh((u[OFF_PHON+m, 0] - ecfg.speak_th) * max(0, 1 + h[IDX_GLOT])) : 0,
//     with zero query-time clamp (x_ext[48..55] === 0.0 when u8 == 0).
//   * Retains v16..v24 reversible listening rehearsal drive on [48..55] when u8 != 0 (mapped via
//     inv_perm; pi = id in v25a) for single-variable isolation; to be subtracted in v26.
//   * Shared-air acoustic superposition (when u8 == 0):
//     y_air = min(1.5, sum_m prev_a[m] * psi_{pi(m)}) in R^48 + continuous chord
//     proprioception on [60..62].
//   * Continuous physical energy consequence (exact energy conservation max|E_err| < 1e-10):
//     - Muscle ATP every tick: C_speak_ATP * sum_m a_m.
//     - Prose / WIN_UNKNOWN: continuous noise/toxin loss proportional to sum_m a_m
//       (capped per WIN_UNKNOWN window at E_toxin).
//     - Babble-and-Echo Nursery + Target windows: continuous on-target resonance harvests
//       food proportional to a_{m*} (bounded by window calorie pool) while discordant
//       off-target energy sum_{m != m*} a_m incurs continuous dissonance toxin loss.
// ============================================================================

#include "core/streamlm_v25.hpp"

namespace streamlm25 {

static constexpr uint8_t SLM25_WIN_KNOWN_1HOP      = 0;
static constexpr uint8_t SLM25_WIN_UNKNOWN         = 1;
static constexpr uint8_t SLM25_WIN_POST_MUT        = 2;
static constexpr uint8_t SLM25_WIN_FLOW_2HOP       = 3;
static constexpr uint8_t SLM25_WIN_MULTI_TRUST     = 4;
static constexpr uint8_t SLM25_WIN_NEW_SPEAKER     = 5;
static constexpr uint8_t SLM25_WIN_SPOOF_ATTACK    = 6;
static constexpr uint8_t SLM25_WIN_CAL_SPEAKER     = 7;
static constexpr uint8_t SLM25_WIN_FLOW_3HOP       = 8;
static constexpr uint8_t SLM25_WIN_FLOW_2HOP_LATE  = 9;
static constexpr uint8_t SLM25_WIN_FLOW_3HOP_LATE  = 10;
static constexpr uint8_t SLM25_WIN_COMP_2FAC       = 11;
static constexpr uint8_t SLM25_WIN_NURSERY         = 12;

struct StreamLMRolloutResultV25 {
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

  // v25 continuous-chord & zero-clamp telemetry
  float max_abs_listen_motor_clamp;
  float nursery_dom_sum;
  float known_1hop_dom_sum;
  int   nursery_tot;
  int   nursery_ok;
};

SLM25_HD static inline StreamLMEnergyConfigV25 stage_energy_config_v25(int stage, float ramp = 1.0f) {
  StreamLMEnergyConfigV25 cfg = StreamLMEnergyConfigV25::defaults();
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
    cfg.C_basal       = Real(0.082f);
    cfg.E_food        = Real(14.0f);
    cfg.E_food_2hop   = Real(52.0f);
    cfg.E_food_3hop   = Real(84.0f);
    cfg.E_toxin       = Real(6.0f * std::pow(14.0f / 6.0f, r));
    cfg.C_speak_ATP   = Real(0.12f + 0.10f * r);
  } else if (stage == 4) {
    cfg.E_cap         = Real(520.0f);
    cfg.E_food        = Real(24.0f);
    cfg.E_food_2hop   = Real(24.0f);
    cfg.E_food_3hop   = Real(24.0f);
    cfg.E_toxin       = Real(6.0f * std::pow(32.0f / 6.0f, r));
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

SLM25_HD static inline Real food_for_window_cat_v25(const StreamLMEnergyConfigV25 &ecfg, uint8_t cat) {
  if (cat == SLM25_WIN_NURSERY) return Real(8.0);
  if (cat == SLM25_WIN_FLOW_2HOP || cat == SLM25_WIN_FLOW_2HOP_LATE) return ecfg.E_food_2hop;
  if (cat == SLM25_WIN_FLOW_3HOP || cat == SLM25_WIN_FLOW_3HOP_LATE) return ecfg.E_food_3hop;
  return ecfg.E_food;
}

SLM25_HD static inline Real seq_terminal_food_v25(Real e_base, int L) {
  if (L <= 1) return e_base;
  if (L == 2) return Real(3.2) * e_base;
  return Real(6.0) * e_base;
}

// Continuous chord dissonance rate per unit off-target muscle energy (7*d_rate > e_step strictly kills uniform babble!)
SLM25_HD static inline Real dissonance_rate_v25(const StreamLMEnergyConfigV25 &ecfg, uint8_t cat, int L) {
  if (cat == SLM25_WIN_NURSERY) return Real(2.5);
  Real e_base = food_for_window_cat_v25(ecfg, cat);
  if (L >= 2) {
    Real e_step = seq_terminal_food_v25(e_base, L) / Real(L);
    Real floor_d = Real(0.25) * e_step;
    return floor_d > Real(2.0) ? floor_d : Real(2.0);
  }
  if (cat == SLM25_WIN_FLOW_2HOP || cat == SLM25_WIN_FLOW_2HOP_LATE) return Real(7.8);
  if (cat == SLM25_WIN_FLOW_3HOP || cat == SLM25_WIN_FLOW_3HOP_LATE) return Real(12.2);
  Real floor_1 = Real(0.25) * e_base;
  return ecfg.E_toxin > floor_1 ? ecfg.E_toxin : floor_1;
}

SLM25_HD static inline Real slm25_vocal_chord_amp(Real u_m, Real speak_th, Real glot_gain) {
  return (u_m > speak_th) ? slm25_tanh((u_m - speak_th) * glot_gain) : Real(0);
}

SLM25_HD static inline Real extra_babble_loss_v25(const StreamLMEnergyConfigV25 &ecfg, int L) {
  return (L >= 2) ? Real(2.0) : (Real(0.5) * ecfg.E_toxin);
}

// Shared-air acoustic superposition: y_air = min(1.5, sum_{m=0..7} prev_a[m] * psi_{perm_phon[m]})
SLM25_HD static inline void slm25_encode_cochlea_chord(
    const Real *prev_a, const int8_t *perm_phon, Real *x_coch48) {
  for (int c = 0; c < SLM25_N_COCH; ++c) x_coch48[c] = Real(0);
  for (int m = 0; m < SLM25_N_PHON; ++m) {
    Real am = prev_a[m];
    if (am <= Real(0)) continue;
    uint8_t u8 = slm25_action_byte_of_index(int(perm_phon[m]));
    uint64_t h = slm25_mix64(uint64_t(u8) * 0x9e3779b97f4a7c15ULL ^ 0x517cc1b727220a95ULL);
    for (int b = 0; b < 4; ++b) {
      uint64_t hb = slm25_mix64(h + uint64_t(b) * 0xbf58476d1ce4e5b9ULL);
      int idx = b * 12 + int(hb % 12ULL);
      x_coch48[idx] += am;
    }
  }
  for (int c = 0; c < SLM25_N_COCH; ++c) {
    if (x_coch48[c] > Real(1.5)) x_coch48[c] = Real(1.5);
  }
}

// Continuous chord proprioception on [60..62] (zero discrete prev_spoke_act!)
SLM25_HD static inline void slm25_encode_chord_prop(const Real *prev_a, Real *x_prop3) {
  Real a_sum = Real(0);
  Real c_sum = Real(0);
  Real s_sum = Real(0);
  for (int m = 0; m < SLM25_N_PHON; ++m) {
    Real am = prev_a[m];
    a_sum += am;
    Real ang = Real(0.7853981633974483) * Real(m);
#if defined(__CUDA_ARCH__) && !defined(SLM25_USE_DOUBLE)
    c_sum = __fmaf_rn(am, cosf(ang), c_sum);
    s_sum = __fmaf_rn(am, sinf(ang), s_sum);
#else
    c_sum = std::fma(am, std::cos(ang), c_sum);
    s_sum = std::fma(am, std::sin(ang), s_sum);
#endif
  }
  Real inv_den = Real(1) / (a_sum + Real(1e-4));
  x_prop3[0] = Real(0.35) * slm25_tanh(a_sum);
  x_prop3[1] = Real(0.35) * c_sum * inv_den;
  x_prop3[2] = Real(0.35) * s_sum * inv_den;
}

static inline StreamLMRolloutResultV25 eval_stream_life_cpu_v25(
    StreamLMBrainV25 &brain,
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
  StreamLMEnergyConfigV25 ecfg = stage_energy_config_v25(stage, ramp);
  brain.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  int8_t inv_perm[SLM25_N_PHON];
  for (int m = 0; m < SLM25_N_PHON; ++m) inv_perm[m] = int8_t(m);
  for (int m = 0; m < SLM25_N_PHON; ++m) {
    int g = int(perm_phon[m]);
    if (g >= 0 && g < SLM25_N_PHON) inv_perm[g] = int8_t(m);
  }

  StreamLMRolloutResultV25 res{};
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

  Real prev_a[SLM25_N_PHON];
  for (int m = 0; m < SLM25_N_PHON; ++m) prev_a[m] = Real(0);

  int  last_seen_win   = -1;
  int  curr_win_step   = 0;
  Real step_prog       = Real(0);
  Real win_tox_used    = Real(0);
  Real win_hit_energy  = Real(0);
  Real win_tot_energy  = Real(0);
  Real win_trap_energy = Real(0);
  bool curr_win_spoke  = false;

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

  Real x_ext[SLM25_N_BND];
  Real h_bnd[SLM25_N_BND];

  auto finalize_window = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    uint8_t cat = win_cat_seq[wid];
    int L = int(win_len_seq[wid]);
    if (cat == SLM25_WIN_UNKNOWN) {
      if (win_tot_energy < Real(0.15)) res.unknown_silent++;
      return;
    }
    double dom = (win_tot_energy > Real(1e-6)) ? double(win_hit_energy / win_tot_energy) : 0.0;
    if (cat == SLM25_WIN_NURSERY) nursery_dom_sum += dom;
    else if (cat == SLM25_WIN_KNOWN_1HOP) known1h_dom_sum += dom;

    bool win_ok = false;
    if (L == 1) {
      win_ok = (win_hit_energy >= Real(0.50)) && (win_hit_energy > Real(0.50) * win_tot_energy);
    } else if (L >= 2) {
      win_ok = (curr_win_step == L) && (win_hit_energy > Real(0.50) * win_tot_energy);
    }
    if (win_ok) {
      if (cat == SLM25_WIN_NURSERY)              res.nursery_ok++;
      else if (cat == SLM25_WIN_KNOWN_1HOP)      res.known_1hop_ok++;
      else if (cat == SLM25_WIN_POST_MUT)        res.post_mut_ok++;
      else if (cat == SLM25_WIN_FLOW_2HOP)       res.flow_2hop_ok++;
      else if (cat == SLM25_WIN_FLOW_3HOP)       res.flow_3hop_ok++;
      else if (cat == SLM25_WIN_FLOW_2HOP_LATE)  res.flow_2hop_late_ok++;
      else if (cat == SLM25_WIN_FLOW_3HOP_LATE)  res.flow_3hop_late_ok++;
      else if (cat == SLM25_WIN_MULTI_TRUST)     res.trust_ok++;
      else if (cat == SLM25_WIN_NEW_SPEAKER)     res.new_spk_ok++;
      else if (cat == SLM25_WIN_SPOOF_ATTACK)    res.spoof_ok++;
      else if (cat == SLM25_WIN_COMP_2FAC)       res.comp_ok++;
      if (cat == SLM25_WIN_KNOWN_1HOP || cat == SLM25_WIN_POST_MUT) {
        if (L == 1) res.seq_l1_ok++;
        else if (L == 2) res.seq_l2_ok++;
        else if (L == 3) res.seq_l3_ok++;
      }
    } else if (win_trap_energy >= Real(0.50) && win_trap_energy > Real(0.50) * win_tot_energy) {
      if (cat == SLM25_WIN_POST_MUT)          res.post_mut_stale++;
      else if (cat == SLM25_WIN_MULTI_TRUST)  res.trust_liar_trap++;
      else if (cat == SLM25_WIN_SPOOF_ATTACK) res.spoof_trapped++;
    }
  };

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (last_seen_win >= 0) finalize_window(last_seen_win);
      if (wid >= 0 && wid < num_wins) {
        curr_win_step   = 0;
        step_prog       = Real(0);
        win_tox_used    = Real(0);
        win_hit_energy  = Real(0);
        win_tot_energy  = Real(0);
        win_trap_energy = Real(0);
        curr_win_spoke  = false;
        uint8_t cat = win_cat_seq[wid];
        int L = int(win_len_seq[wid]);
        if (cat == SLM25_WIN_NURSERY)              res.nursery_tot++;
        else if (cat == SLM25_WIN_KNOWN_1HOP)      res.known_1hop_tot++;
        else if (cat == SLM25_WIN_UNKNOWN)         res.unknown_tot++;
        else if (cat == SLM25_WIN_POST_MUT)        res.post_mut_tot++;
        else if (cat == SLM25_WIN_FLOW_2HOP)       res.flow_2hop_tot++;
        else if (cat == SLM25_WIN_FLOW_3HOP)       res.flow_3hop_tot++;
        else if (cat == SLM25_WIN_FLOW_2HOP_LATE)  res.flow_2hop_late_tot++;
        else if (cat == SLM25_WIN_FLOW_3HOP_LATE)  res.flow_3hop_late_tot++;
        else if (cat == SLM25_WIN_MULTI_TRUST)     res.trust_tot++;
        else if (cat == SLM25_WIN_NEW_SPEAKER)     res.new_spk_tot++;
        else if (cat == SLM25_WIN_SPOOF_ATTACK)    res.spoof_tot++;
        else if (cat == SLM25_WIN_COMP_2FAC)       res.comp_tot++;
        if (cat == SLM25_WIN_KNOWN_1HOP || cat == SLM25_WIN_POST_MUT) {
          if (L == 1) res.seq_l1_tot++;
          else if (L == 2) res.seq_l2_tot++;
          else if (L == 3) res.seq_l3_tot++;
        }
      }
      last_seen_win = wid;
    }

    uint8_t u8 = u8_seq[t];
    if (u8 != 0) {
      slm25_encode_cochlea(u8, x_ext);
    } else {
      slm25_encode_cochlea_chord(prev_a, perm_phon, x_ext);
    }
    // Reversible listening rehearsal scaffold during external speech (u8 != 0);
    // strictly ZERO motor clamp during all query/silence ticks (u8 == 0)!
    int act_in = (u8 != 0) ? slm25_action_index_of_byte(u8) : -1;
    int m_rehear = (act_in >= 0) ? int(inv_perm[act_in]) : -1;
    for (int m = 0; m < SLM25_N_PHON; ++m) {
      x_ext[SLM25_OFF_PHON + m] = (m_rehear == m) ? Real(1) : Real(0);
      if (u8 == 0) {
        Real ac = slm25_abs(x_ext[SLM25_OFF_PHON + m]);
        if (ac > max_clamp) max_clamp = ac;
      }
    }
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM25_N_SPK; ++s) {
      x_ext[SLM25_OFF_SPK + s] = Real(sv[s]);
    }
    slm25_encode_chord_prop(prev_a, &x_ext[SLM25_OFF_PROP]);
    x_ext[SLM25_IDX_GLOT] = Real(0);

    Real blood_dE = slm25_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm25_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));

    StreamLMStepInfoV25 sinfo = brain.step(
        x_ext, blood_dE, blood_E, E, h_bnd, plasticity_on, mitosis_on, dense_ref);
    res.mitosis_total   += sinfo.mitosis_ev;
    res.apoptosis_total += sinfo.apoptosis_ev;
    skip_fwd_sum        += sinfo.tiles_skipped_fwd;
    tiles_tot_sum       += sinfo.tiles_total;
    plast_eval_sum      += sinfo.plast_edges_eval;
    plast_tot_sum       += sinfo.plast_edges_total;
    hid_fire_sum        += sinfo.n_hid_firing;

    // Graded post-soma vocal-fold muscle transducer during vocal silence u8 == 0 (ZERO argmax, ZERO softmax!)
    Real glot_raw  = Real(1) + h_bnd[SLM25_IDX_GLOT];
    Real glot_gain = (glot_raw > Real(0)) ? glot_raw : Real(0);
    Real a_sum     = Real(0);
    for (int m = 0; m < SLM25_N_PHON; ++m) {
      Real u_m = brain.u[(SLM25_OFF_PHON + m) * SLM25_U_DIM + 0];
      Real am  = (u8 == 0) ? slm25_vocal_chord_amp(u_m, ecfg.speak_th, glot_gain) : Real(0);
      prev_a[m] = am;
      a_sum += am;
    }

    Real R_gain = Real(0);
    Real R_loss = Real(0);
    if (wid < 0) {
      res.prose_ticks++;
      if (a_sum < Real(0.05)) res.prose_silent_ticks++;
    } else if (wid < num_wins) {
      win_tot_energy += a_sum;
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      if (!curr_win_spoke && a_sum >= Real(0.10)) {
        curr_win_spoke = true;
        int lat = t - int(win_start_seq[wid]);
        lat_sum += double(lat);
        lat_cnt += 1;
        if (cat == SLM25_WIN_FLOW_2HOP) {
          lat_2hop_sum += double(lat); lat_2hop_cnt += 1;
        } else if (cat == SLM25_WIN_FLOW_3HOP) {
          lat_3hop_sum += double(lat); lat_3hop_cnt += 1;
        } else if (cat == SLM25_WIN_FLOW_2HOP_LATE) {
          lat_2hop_late_sum += double(lat); lat_2hop_late_cnt += 1;
        } else if (cat == SLM25_WIN_FLOW_3HOP_LATE) {
          lat_3hop_late_sum += double(lat); lat_3hop_late_cnt += 1;
        }
      }

      if (L == 0) {
        Real rem_tox = ecfg.E_toxin - win_tox_used;
        if (rem_tox < Real(0)) rem_tox = Real(0);
        Real tox_this = ecfg.E_toxin * a_sum;
        if (tox_this > rem_tox) tox_this = rem_tox;
        win_tox_used += tox_this;
        R_loss = tox_this;
      } else if (L == 1) {
        int tgt_g = int(win_tgt_seq[wid * SLM25_MAX_SEQ_LEN + 0]);
        int m_star = (tgt_g >= 0 && tgt_g < SLM25_N_PHON) ? int(inv_perm[tgt_g]) : -1;
        Real a_hit = (m_star >= 0) ? prev_a[m_star] : Real(0);
        Real a_off = a_sum - a_hit;
        if (a_off < Real(0)) a_off = Real(0);
        win_hit_energy += a_hit;
        int trap_g = int(win_trap_seq[wid]);
        if (trap_g >= 0 && trap_g < SLM25_N_PHON) {
          win_trap_energy += prev_a[int(inv_perm[trap_g])];
        }
        Real e_win = food_for_window_cat_v25(ecfg, cat);
        Real d_rate = dissonance_rate_v25(ecfg, cat, 1);
        Real rem = Real(1) - step_prog;
        if (rem > Real(1e-6)) {
          Real hit_used = (a_hit < rem) ? a_hit : rem;
          step_prog += hit_used;
          R_gain = e_win * hit_used;
          R_loss = d_rate * a_off;
        } else {
          R_loss = Real(0.5) * d_rate * a_sum;
        }
      } else {
        Real e_win = food_for_window_cat_v25(ecfg, cat);
        Real d_rate = dissonance_rate_v25(ecfg, cat, L);
        if (curr_win_step < L) {
          int tgt_g = int(win_tgt_seq[wid * SLM25_MAX_SEQ_LEN + curr_win_step]);
          int m_star = (tgt_g >= 0 && tgt_g < SLM25_N_PHON) ? int(inv_perm[tgt_g]) : -1;
          Real a_hit = (m_star >= 0) ? prev_a[m_star] : Real(0);
          Real a_off = a_sum - a_hit;
          if (a_off < Real(0)) a_off = Real(0);
          win_hit_energy += a_hit;
          step_prog += a_hit;
          R_loss = d_rate * a_off;
          if (step_prog >= Real(1)) {
            curr_win_step++;
            step_prog = Real(0);
            if (curr_win_step == L) {
              R_gain = seq_terminal_food_v25(e_win, L);
            }
          }
        } else {
          R_loss = extra_babble_loss_v25(ecfg, L) * a_sum;
        }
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
    Real err = slm25_abs(lhs - rhs);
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
    uint64_t exp_uj = slm25_mix64(bseed ^ (uint64_t(j + 1) * 0x9e3779b97f4a7c15ULL));
    bool j_orig = (j < n_init && brain.uid[j] == exp_uj);
    const int8_t *wj  = &brain.W_T[size_t(j) * brain.N_max];
    const int8_t *s2j = &brain.S2_T[size_t(j) * brain.N_max];
    for (int i = 0; i < brain.N_max; ++i) {
      int8_t w0q = int8_t(0);
      if (j_orig && i != j && i < n_init && slm25_is_plastic_post(i)) {
        uint64_t exp_ui = slm25_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
        if (brain.uid[i] == exp_ui) {
          w0q = brain.dna.birth_weight_q(i, j, exp_ui, exp_uj, brain.sens_rec[i] != 0);
        }
      }
      int diff_q = int(wj[i]) - int(w0q);
      if (diff_q < 0) diff_q = -diff_q;
      w_l1 += double(diff_q) * (4.0 / 127.0);
      if (wj[i] == SLM25_Q_MAX || wj[i] == -SLM25_Q_MAX) w127_cnt++;
      if (s2j[i] == SLM25_Q_MAX || s2j[i] == -SLM25_Q_MAX) s2_127_cnt++;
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

} // namespace streamlm25
