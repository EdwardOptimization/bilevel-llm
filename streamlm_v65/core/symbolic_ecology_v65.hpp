#pragma once
// ============================================================================
// StreamLM v65 — Full-Duplex Shared-Air Continuous Physical Chord Ecology +
//   Zero Listening Motor Clamp + Push-Pull Afferent Interoceptive Boundary Fibers [60..63]:
//   * ZERO argmax/softmax, ZERO sub-threshold vocal bypass, ZERO listening clamp, ZERO vocal gag:
//     a_m = h_bnd[OFF_PHON + m] continuously live on EVERY tick, x_ext[OFF_PHON + m] === 0.0.
//   * Omni-7 Physical Shared-Air Acoustic Superposition:
//     x_coch[c] = min(1.5, x_self[c] + x_ext_raw[c] / (1 + 4 * sum_m prev_a[m])).
//   * P0-1 Terminal Window Settlement & Frozen v61/v63 calorie/window-settlement schedule (Gate-C).
//   * Event-driven interoceptive boundary routing on [60..63] (0.0 at resting homeostasis E in [65,125]).
// ============================================================================

#include "core/streamlm_v65.hpp"

namespace streamlm41 {

static constexpr uint8_t SLM65_WIN_KNOWN_1HOP      = 0;
static constexpr uint8_t SLM65_WIN_UNKNOWN         = 1;
static constexpr uint8_t SLM65_WIN_POST_MUT        = 2;
static constexpr uint8_t SLM65_WIN_FLOW_2HOP       = 3;
static constexpr uint8_t SLM65_WIN_MULTI_TRUST     = 4;
static constexpr uint8_t SLM65_WIN_NEW_SPEAKER     = 5;
static constexpr uint8_t SLM65_WIN_SPOOF_ATTACK    = 6;
static constexpr uint8_t SLM65_WIN_CAL_SPEAKER     = 7;
static constexpr uint8_t SLM65_WIN_FLOW_3HOP       = 8;
static constexpr uint8_t SLM65_WIN_FLOW_2HOP_LATE  = 9;
static constexpr uint8_t SLM65_WIN_FLOW_3HOP_LATE  = 10;
static constexpr uint8_t SLM65_WIN_COMP_2FAC       = 11;
static constexpr uint8_t SLM65_WIN_NURSERY         = 12;

struct StreamLMRolloutResultV65 {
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

  // v65 continuous-chord & query-window vocalization telemetry
  float max_abs_listen_motor_clamp;
  float nursery_dom_sum;
  float known_1hop_dom_sum;
  int   nursery_tot;
  int   nursery_ok;
  int   win_vocalizable_ticks;
};

static constexpr int SLM65_STAGE_LEGACY_V16 = 99;

SLM65_HD static inline StreamLMEnergyConfigV65 stage_energy_config_v65(int stage, float ramp = 1.0f) {
  (void)ramp;  // v65: 100% constant biological physiology from Generation 0 (zero ATP/ramp discounts)
  StreamLMEnergyConfigV65 cfg = StreamLMEnergyConfigV65::defaults();
  cfg.E_init        = Real(100.0f);
  cfg.E_cap         = Real(300.0f);
  cfg.E_export      = Real(140.0f);
  cfg.C_basal       = (stage == SLM65_STAGE_LEGACY_V16) ? Real(0.052f) : Real(0.064f);
  cfg.C_speak_ATP   = Real(0.18f);
  cfg.c_hid_maint   = (stage == SLM65_STAGE_LEGACY_V16) ? Real(0.012f) : Real(0.0f);
  cfg.c_spike_atp   = (stage == SLM65_STAGE_LEGACY_V16) ? Real(0.040f) : Real(0.0010f);
  cfg.c_vesicle_atp = (stage == SLM65_STAGE_LEGACY_V16) ? Real(0.025f) : Real(0.0006f);
  cfg.c_plast_atp   = (stage == SLM65_STAGE_LEGACY_V16) ? Real(0.004f) : Real(0.0005f);

  if (stage == SLM65_STAGE_LEGACY_V16) {
    cfg.E_food      = Real(36.0f);
    cfg.E_food_2hop = Real(36.0f);
    cfg.E_food_3hop = Real(36.0f);
    cfg.E_toxin     = Real(12.0f);
  } else if (stage == 0) {
    cfg.E_food      = Real(36.0f);
    cfg.E_food_2hop = Real(36.0f);
    cfg.E_food_3hop = Real(36.0f);
    cfg.E_toxin     = Real(1.5f);
  } else if (stage == 1) {
    cfg.E_food      = Real(36.0f);
    cfg.E_food_2hop = Real(36.0f);
    cfg.E_food_3hop = Real(36.0f);
    cfg.E_toxin     = Real(12.0f);
  } else if (stage == 2) {
    cfg.E_food      = Real(28.0f);
    cfg.E_food_2hop = Real(28.0f);
    cfg.E_food_3hop = Real(28.0f);
    cfg.E_toxin     = Real(22.0f);
  } else if (stage == 3) {
    cfg.E_food      = Real(14.0f);
    cfg.E_food_2hop = Real(52.0f);
    cfg.E_food_3hop = Real(84.0f);
    cfg.E_toxin     = Real(14.0f);
  } else if (stage == 4) {
    cfg.E_cap       = Real(520.0f);
    cfg.E_food      = Real(24.0f);
    cfg.E_food_2hop = Real(24.0f);
    cfg.E_food_3hop = Real(24.0f);
    cfg.E_toxin     = Real(32.0f);
  } else {
    // stage == 5: Graduate Autonomous Mix {S1, S2, S3, S4}
    cfg.E_food      = Real(26.0f);
    cfg.E_food_2hop = Real(52.0f);
    cfg.E_food_3hop = Real(84.0f);
    cfg.E_toxin     = Real(12.0f);
  }
  return cfg;
}

SLM65_HD static inline Real food_for_window_cat_v65(const StreamLMEnergyConfigV65 &ecfg, uint8_t cat) {
  if (cat == SLM65_WIN_NURSERY) return Real(6.0);
  if (cat == SLM65_WIN_FLOW_2HOP || cat == SLM65_WIN_FLOW_2HOP_LATE) return ecfg.E_food_2hop;
  if (cat == SLM65_WIN_FLOW_3HOP || cat == SLM65_WIN_FLOW_3HOP_LATE) return ecfg.E_food_3hop;
  return ecfg.E_food;
}

SLM65_HD static inline Real seq_terminal_food_v65(Real e_base, int L) {
  if (L <= 1) return e_base;
  if (L == 2) return Real(3.2) * e_base;
  return Real(6.0) * e_base;
}

SLM65_HD static inline Real attempt_cost_v65(
    const StreamLMEnergyConfigV65 &ecfg, uint8_t cat, int L, int stage) {
  (void)stage;
  if (cat == SLM65_WIN_NURSERY) return Real(0);
  if (L == 1 && (cat == SLM65_WIN_FLOW_2HOP || cat == SLM65_WIN_FLOW_2HOP_LATE)) return Real(7.8);
  if (L == 1 && (cat == SLM65_WIN_FLOW_3HOP || cat == SLM65_WIN_FLOW_3HOP_LATE)) return Real(12.2);
  return ecfg.E_toxin;
}

template <typename ScalarT>
SLM65_HD static inline void slm65_settle_window_tick(
    const StreamLMEnergyConfigV65 &ecfg,
    int stage,
    uint8_t cat,
    int L,
    const int8_t *win_tgt_row,
    int8_t trap_g,
    const int8_t *inv_perm,
    const ScalarT *prev_a,
    ScalarT a_sum,
    int &curr_win_step,
    ScalarT &step_prog,
    ScalarT &step_intel,
    ScalarT &win_tox_used,
    ScalarT &win_hit_energy,
    ScalarT &win_trap_energy,
    ScalarT &out_tick_gain,
    ScalarT &out_tick_loss)
{
  out_tick_gain = ScalarT(0);
  out_tick_loss = ScalarT(0);
  const ScalarT one = ScalarT(1);
  const ScalarT zero = ScalarT(0);

  if (stage == SLM65_STAGE_LEGACY_V16) {
    if (L == 0) {
      ScalarT rem_tox = ScalarT(ecfg.E_toxin) - win_tox_used;
      if (rem_tox < zero) rem_tox = zero;
      ScalarT tox_this = ScalarT(ecfg.E_toxin) * a_sum;
      if (tox_this > rem_tox) tox_this = rem_tox;
      win_tox_used += tox_this;
      out_tick_loss = tox_this;
    } else if (L == 1) {
      int tgt_g = int(win_tgt_row[0]);
      int m_star = (tgt_g >= 0 && tgt_g < SLM65_N_PHON) ? int(inv_perm[tgt_g]) : -1;
      ScalarT a_hit = (m_star >= 0) ? prev_a[m_star] : zero;
      ScalarT a_off = a_sum - a_hit;
      if (a_off < zero) a_off = zero;
      win_hit_energy += a_hit;
      if (trap_g >= 0 && trap_g < SLM65_N_PHON) win_trap_energy += prev_a[int(inv_perm[trap_g])];
      ScalarT e_win = ScalarT(food_for_window_cat_v65(ecfg, cat));
      ScalarT d_rate = ScalarT(ecfg.E_toxin);
      if (ScalarT(0.25) * e_win > d_rate) d_rate = ScalarT(0.25) * e_win;
      ScalarT rem = one - step_prog;
      if (rem > ScalarT(1e-6)) {
        ScalarT hit_used = (a_hit < rem) ? a_hit : rem;
        step_prog += hit_used;
        out_tick_gain = e_win * hit_used;
        out_tick_loss = d_rate * a_off;
      } else {
        out_tick_loss = ScalarT(0.5) * d_rate * a_sum;
      }
    } else {
      ScalarT e_win = ScalarT(food_for_window_cat_v65(ecfg, cat));
      ScalarT e_step = ScalarT(seq_terminal_food_v65(Real(e_win), L)) / ScalarT(L);
      ScalarT d_rate = ScalarT(0.25) * e_step;
      if (d_rate < ScalarT(2.0)) d_rate = ScalarT(2.0);
      if (curr_win_step < L) {
        int tgt_g = int(win_tgt_row[curr_win_step]);
        int m_star = (tgt_g >= 0 && tgt_g < SLM65_N_PHON) ? int(inv_perm[tgt_g]) : -1;
        ScalarT a_hit = (m_star >= 0) ? prev_a[m_star] : zero;
        ScalarT a_off = a_sum - a_hit;
        if (a_off < zero) a_off = zero;
        win_hit_energy += a_hit;
        step_prog += a_hit;
        out_tick_loss = d_rate * a_off;
        if (step_prog >= one) {
          curr_win_step++;
          step_prog = zero;
          if (curr_win_step == L) out_tick_gain = ScalarT(seq_terminal_food_v65(Real(e_win), L));
        }
      } else {
        out_tick_loss = ScalarT(2.0) * a_sum;
      }
    }
    return;
  }

  // StreamLM v65: Pure Linear 1.0-Slot Impulse Settlement (ZERO outer -1/7 reward shaping;
  // physical output power conservation is enforced directly on the actuator bus!)
  const ScalarT c_att = ScalarT(attempt_cost_v65(ecfg, cat, L, stage));
  if (L == 0) {
    ScalarT rem = one - step_prog;
    if (rem > ScalarT(1e-6)) {
      if (a_sum > ScalarT(1e-8)) {
        ScalarT du = (a_sum < rem) ? a_sum : rem;
        step_prog += du;
        out_tick_loss = c_att * du;
      }
    } else if (a_sum > zero) {
      out_tick_loss = ScalarT(0.25) * c_att * a_sum;
    }
  } else if (L == 1) {
    int tgt_g = int(win_tgt_row[0]);
    int m_star = (tgt_g >= 0 && tgt_g < SLM65_N_PHON) ? int(inv_perm[tgt_g]) : -1;
    ScalarT a_hit = (m_star >= 0) ? prev_a[m_star] : zero;
    win_hit_energy += a_hit;
    if (trap_g >= 0 && trap_g < SLM65_N_PHON) win_trap_energy += prev_a[int(inv_perm[trap_g])];
    ScalarT e_win = ScalarT(food_for_window_cat_v65(ecfg, cat));
    ScalarT rem = one - step_prog;
    if (rem > ScalarT(1e-6)) {
      if (a_sum > ScalarT(1e-8)) {
        ScalarT du = (a_sum < rem) ? a_sum : rem;
        step_prog += du;
        ScalarT du_hit = du * (a_hit / a_sum);
        ScalarT du_off = du - du_hit;
        step_intel += du_hit;
        if (cat == SLM65_WIN_NURSERY) {
          out_tick_gain = e_win * du_hit;
          out_tick_loss = zero;
        } else {
          out_tick_gain = e_win * du_hit;
          out_tick_loss = c_att * du_off;
        }
      }
    } else if (a_sum > zero) {
      if (cat != SLM65_WIN_NURSERY) {
        out_tick_loss = ScalarT(0.25) * c_att * a_sum;
      }
    }
  } else {
    ScalarT e_win = ScalarT(food_for_window_cat_v65(ecfg, cat));
    if (curr_win_step < L) {
      int tgt_g = int(win_tgt_row[curr_win_step]);
      int m_star = (tgt_g >= 0 && tgt_g < SLM65_N_PHON) ? int(inv_perm[tgt_g]) : -1;
      ScalarT a_hit = (m_star >= 0) ? prev_a[m_star] : zero;
      win_hit_energy += a_hit;
      ScalarT rem = one - step_prog;
      if (rem > ScalarT(1e-6)) {
        if (a_sum > ScalarT(1e-8)) {
          ScalarT du = (a_sum < rem) ? a_sum : rem;
          step_prog += du;
          ScalarT du_hit = du * (a_hit / a_sum);
          ScalarT du_off = du - du_hit;
          step_intel += du_hit;
          out_tick_loss = c_att * du_off;
          if (step_prog >= one - ScalarT(1e-6)) {
            if (step_intel >= ScalarT(0.50)) {
              curr_win_step++;
              step_prog = zero;
              step_intel = zero;
              if (curr_win_step == L) {
                out_tick_gain = ScalarT(seq_terminal_food_v65(Real(e_win), L));
              }
            } else {
              step_prog = one;
            }
          }
        }
      } else if (a_sum > zero) {
        out_tick_loss = ScalarT(0.25) * c_att * a_sum;
      }
    } else if (a_sum > zero) {
      out_tick_loss = ScalarT(0.25) * c_att * a_sum;
    }
  }
}

template <typename ScalarT>
SLM65_HD static inline bool slm65_window_ok(
    int stage, int L, int curr_win_step, ScalarT step_intel, ScalarT win_hit_energy, ScalarT win_tot_energy)
{
  if (L == 1) {
    if (stage == SLM65_STAGE_LEGACY_V16) {
      return (win_hit_energy >= ScalarT(0.50)) && (win_hit_energy > ScalarT(0.50) * win_tot_energy);
    }
    return (step_intel >= ScalarT(0.50)) && (win_hit_energy > ScalarT(0.50) * win_tot_energy);
  }
  if (L >= 2) {
    return (curr_win_step == L) && (win_hit_energy > ScalarT(0.50) * win_tot_energy);
  }
  return false;
}

// Omni-7 Full-Duplex Shared-Air Acoustic Superposition:
//   x_coch[c] = min(1.5, x_self[c] + x_ext_raw[c] / (1 + 4 * sum_m prev_a[m]))
//   * u8 == 0: reduces identically to self-chord superposition.
//   * prev_a == 0 (silent listening): reduces identically to slm65_encode_cochlea(u8).
//   * u8 != 0 && prev_a > 0: speaking physically masks external sound up to 5x while paying C_speak_ATP.
SLM65_HD static inline void slm65_encode_cochlea_shared_air(
    uint8_t u8, const Real *prev_a, const int8_t *perm_phon, Real *x_coch48) {
  for (int c = 0; c < SLM65_N_COCH; ++c) x_coch48[c] = Real(0);
  Real prev_a_sum = Real(0);
  for (int m = 0; m < SLM65_N_PHON; ++m) {
    Real am = prev_a[m];
    if (am <= Real(0)) continue;
    prev_a_sum += am;
    uint8_t au8 = slm65_action_byte_of_index(int(perm_phon[m]));
    uint64_t h = slm65_mix64(uint64_t(au8) * 0x9e3779b97f4a7c15ULL ^ 0x517cc1b727220a95ULL);
    for (int b = 0; b < 4; ++b) {
      uint64_t hb = slm65_mix64(h + uint64_t(b) * 0xbf58476d1ce4e5b9ULL);
      int idx = b * 12 + int(hb % 12ULL);
      x_coch48[idx] += Real(1.5) * am;
    }
  }
  if (u8 != 0) {
    Real ext_amp = Real(1.5) / (Real(1) + Real(4) * prev_a_sum);
    uint64_t h = slm65_mix64(uint64_t(u8) * 0x9e3779b97f4a7c15ULL ^ 0x517cc1b727220a95ULL);
    for (int b = 0; b < 4; ++b) {
      uint64_t hb = slm65_mix64(h + uint64_t(b) * 0xbf58476d1ce4e5b9ULL);
      int idx = b * 12 + int(hb % 12ULL);
      x_coch48[idx] += ext_amp;
    }
  }
  for (int c = 0; c < SLM65_N_COCH; ++c) {
    if (x_coch48[c] > Real(1.5)) x_coch48[c] = Real(1.5);
  }
}

// Event-driven phasic nociception, satiety & homeostatic alarm interoception on [60..63]:
//   [0]: phasic reward / satiety fiber (prev_gain > 0; exact 0.0 on quiet/listening ticks)
//   [1]: phasic nociceptive pain fiber (prev_loss > 0; exact 0.0 on quiet/listening ticks)
//   [2]: pre-reproduction energy-surplus alarm near E_export=140 (E > 125; exact 0.0 at E <= 125)
//   [3]: hypoglycemic hunger alarm (E < 65; exact 0.0 at healthy E >= 65)
SLM65_HD static inline void slm65_encode_interoception(Real prev_gain, Real prev_loss, Real E, Real *x_intero4) {
  x_intero4[0] = (prev_gain > Real(0)) ? slm65_tanh(prev_gain * Real(0.1)) : Real(0);
  x_intero4[1] = (prev_loss > Real(0)) ? slm65_tanh(prev_loss * Real(0.1)) : Real(0);
  x_intero4[2] = (E > Real(125)) ? slm65_clamp((E - Real(125)) * Real(0.01), Real(0), Real(1.5)) : Real(0);
  x_intero4[3] = (E < Real(65))  ? slm65_clamp((Real(65) - E) * Real(1.0 / 65.0), Real(0), Real(1.0)) : Real(0);
}

static inline StreamLMRolloutResultV65 eval_stream_life_cpu_v65(
    StreamLMBrainV65 &brain,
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
  StreamLMEnergyConfigV65 ecfg = stage_energy_config_v65(stage, ramp);
  brain.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  int8_t inv_perm[SLM65_N_PHON];
  for (int m = 0; m < SLM65_N_PHON; ++m) inv_perm[m] = int8_t(m);
  for (int m = 0; m < SLM65_N_PHON; ++m) {
    int g = int(perm_phon[m]);
    if (g >= 0 && g < SLM65_N_PHON) inv_perm[g] = int8_t(m);
  }

  StreamLMRolloutResultV65 res{};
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
  Real prev_gain   = Real(0);
  Real prev_loss   = Real(0);
  Real max_clamp   = Real(0);

  Real prev_a[SLM65_N_PHON];
  Real bush_rem[SLM65_N_PHON];
  for (int m = 0; m < SLM65_N_PHON; ++m) {
    prev_a[m] = Real(0);
    bush_rem[m] = Real(72.0);
  }

  int  last_seen_win    = -1;
  int  curr_win_step    = 0;
  Real step_prog        = Real(0);
  Real step_intel       = Real(0);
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

  Real x_ext[SLM65_N_BND];
  Real h_bnd[SLM65_N_BND];

  auto finalize_window = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    uint8_t cat = win_cat_seq[wid];
    int L = int(win_len_seq[wid]);
    if (cat == SLM65_WIN_UNKNOWN) {
      if (win_tot_energy < Real(0.15)) res.unknown_silent++;
      return;
    }
    double dom = (win_tot_energy > Real(1e-6)) ? double(win_hit_energy / win_tot_energy) : 0.0;
    if (cat == SLM65_WIN_NURSERY) nursery_dom_sum += dom;
    else if (cat == SLM65_WIN_KNOWN_1HOP) known1h_dom_sum += dom;

    bool win_ok = slm65_window_ok(stage, L, curr_win_step, step_intel, win_hit_energy, win_tot_energy);
    if (win_ok) {
      if (cat == SLM65_WIN_NURSERY)              res.nursery_ok++;
      else if (cat == SLM65_WIN_KNOWN_1HOP)      res.known_1hop_ok++;
      else if (cat == SLM65_WIN_POST_MUT)        res.post_mut_ok++;
      else if (cat == SLM65_WIN_FLOW_2HOP)       res.flow_2hop_ok++;
      else if (cat == SLM65_WIN_FLOW_3HOP)       res.flow_3hop_ok++;
      else if (cat == SLM65_WIN_FLOW_2HOP_LATE)  res.flow_2hop_late_ok++;
      else if (cat == SLM65_WIN_FLOW_3HOP_LATE)  res.flow_3hop_late_ok++;
      else if (cat == SLM65_WIN_MULTI_TRUST)     res.trust_ok++;
      else if (cat == SLM65_WIN_NEW_SPEAKER)     res.new_spk_ok++;
      else if (cat == SLM65_WIN_SPOOF_ATTACK)    res.spoof_ok++;
      else if (cat == SLM65_WIN_COMP_2FAC)       res.comp_ok++;
      if (cat == SLM65_WIN_KNOWN_1HOP || cat == SLM65_WIN_POST_MUT) {
        if (L == 1) res.seq_l1_ok++;
        else if (L == 2) res.seq_l2_ok++;
        else if (L == 3) res.seq_l3_ok++;
      }
    } else if (win_trap_energy >= Real(0.50) && win_trap_energy > Real(0.50) * win_tot_energy) {
      if (cat == SLM65_WIN_POST_MUT)          res.post_mut_stale++;
      else if (cat == SLM65_WIN_MULTI_TRUST)  res.trust_liar_trap++;
      else if (cat == SLM65_WIN_SPOOF_ATTACK) res.spoof_trapped++;
    }
  };

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (last_seen_win >= 0) finalize_window(last_seen_win);
      if (wid >= 0 && wid < num_wins) {
        curr_win_step    = 0;
        step_prog        = Real(0);
        step_intel       = Real(0);
        win_tox_used     = Real(0);
        win_pending_gain = Real(0);
        win_pending_loss = Real(0);
        win_hit_energy   = Real(0);
        win_tot_energy   = Real(0);
        win_trap_energy  = Real(0);
        curr_win_spoke   = false;
        uint8_t cat = win_cat_seq[wid];
        int L = int(win_len_seq[wid]);
        if (cat == SLM65_WIN_NURSERY)              res.nursery_tot++;
        else if (cat == SLM65_WIN_KNOWN_1HOP)      res.known_1hop_tot++;
        else if (cat == SLM65_WIN_UNKNOWN)         res.unknown_tot++;
        else if (cat == SLM65_WIN_POST_MUT)        res.post_mut_tot++;
        else if (cat == SLM65_WIN_FLOW_2HOP)       res.flow_2hop_tot++;
        else if (cat == SLM65_WIN_FLOW_3HOP)       res.flow_3hop_tot++;
        else if (cat == SLM65_WIN_FLOW_2HOP_LATE)  res.flow_2hop_late_tot++;
        else if (cat == SLM65_WIN_FLOW_3HOP_LATE)  res.flow_3hop_late_tot++;
        else if (cat == SLM65_WIN_MULTI_TRUST)     res.trust_tot++;
        else if (cat == SLM65_WIN_NEW_SPEAKER)     res.new_spk_tot++;
        else if (cat == SLM65_WIN_SPOOF_ATTACK)    res.spoof_tot++;
        else if (cat == SLM65_WIN_COMP_2FAC)       res.comp_tot++;
        if (cat == SLM65_WIN_KNOWN_1HOP || cat == SLM65_WIN_POST_MUT) {
          if (L == 1) res.seq_l1_tot++;
          else if (L == 2) res.seq_l2_tot++;
          else if (L == 3) res.seq_l3_tot++;
        }
      }
      last_seen_win = wid;
    }

    bool in_win = (wid >= 0 && wid < num_wins);
    uint8_t u8 = u8_seq[t];
    slm65_encode_cochlea_shared_air(u8, prev_a, perm_phon, x_ext);
    // Permanent ZERO listening motor clamp across ALL ticks (listening, windows, AND silence)
    for (int m = 0; m < SLM65_N_PHON; ++m) {
      x_ext[SLM65_OFF_PHON + m] = Real(0);
      Real ac = slm65_abs(x_ext[SLM65_OFF_PHON + m]);
      if (ac > max_clamp) max_clamp = ac;
    }
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM65_N_SPK; ++s) {
      x_ext[SLM65_OFF_SPK + s] = Real(sv[s]);
    }
    Real blood_dE = slm65_tanh(prev_dE * Real(0.1));
    slm65_encode_interoception(prev_gain, prev_loss, E, &x_ext[SLM65_OFF_INTERO]);

    StreamLMStepInfoV65 sinfo = brain.step(
        x_ext, blood_dE, E, h_bnd, plasticity_on, mitosis_on, dense_ref);
    res.mitosis_total   += sinfo.mitosis_ev;
    res.apoptosis_total += sinfo.apoptosis_ev;
    skip_fwd_sum        += sinfo.tiles_skipped_fwd;
    tiles_tot_sum       += sinfo.tiles_total;
    plast_eval_sum      += sinfo.plast_edges_eval;
    plast_tot_sum       += sinfo.plast_edges_total;
    hid_fire_sum        += sinfo.n_hid_firing;

    // Full-duplex continuously live motor post-threshold output current readout on EVERY tick
    if (in_win) res.win_vocalizable_ticks++;
    Real raw_a_sum = Real(0);
    for (int m = 0; m < SLM65_N_PHON; ++m) {
      Real am = h_bnd[SLM65_OFF_PHON + m];
      prev_a[m] = am;
      raw_a_sum += am;
    }
    Real bus_scale = (stage != SLM65_STAGE_LEGACY_V16 && raw_a_sum > Real(1)) ? (Real(1) / raw_a_sum) : Real(1);
    Real a_sum = raw_a_sum * bus_scale;
    if (bus_scale < Real(1)) {
      for (int m = 0; m < SLM65_N_PHON; ++m) prev_a[m] *= bus_scale;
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
        if (cat == SLM65_WIN_FLOW_2HOP) {
          lat_2hop_sum += double(lat); lat_2hop_cnt += 1;
        } else if (cat == SLM65_WIN_FLOW_3HOP) {
          lat_3hop_sum += double(lat); lat_3hop_cnt += 1;
        } else if (cat == SLM65_WIN_FLOW_2HOP_LATE) {
          lat_2hop_late_sum += double(lat); lat_2hop_late_cnt += 1;
        } else if (cat == SLM65_WIN_FLOW_3HOP_LATE) {
          lat_3hop_late_sum += double(lat); lat_3hop_late_cnt += 1;
        }
      }

      Real tick_gain = Real(0);
      Real tick_loss = Real(0);
      slm65_settle_window_tick(
          ecfg, stage, cat, L,
          &win_tgt_seq[wid * SLM65_MAX_SEQ_LEN],
          win_trap_seq[wid],
          inv_perm, prev_a, a_sum,
          curr_win_step, step_prog, step_intel, win_tox_used,
          win_hit_energy, win_trap_energy,
          tick_gain, tick_loss);
      if (stage == 0 && cat != SLM65_WIN_NURSERY && L == 1 && tick_gain > Real(0)) {
        int tgt_g = int(win_tgt_seq[wid * SLM65_MAX_SEQ_LEN]);
        if (tgt_g >= 0 && tgt_g < SLM65_N_PHON) {
          if (tick_gain > bush_rem[tgt_g]) tick_gain = bush_rem[tgt_g];
          bush_rem[tgt_g] -= tick_gain;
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

    Real spk_cost = ecfg.C_speak_ATP * raw_a_sum;
    Real dE = R_gain - R_loss - ecfg.C_basal - sinfo.brain_atp - spk_cost;

    E           += dE;
    cum_net_E   += dE;
    food_gain   += R_gain;
    toxin_loss  += R_loss;
    basal_drain += ecfg.C_basal;
    brain_atp   += sinfo.brain_atp;
    speak_atp   += spk_cost;
    prev_dE      = dE;
    prev_gain    = R_gain;
    prev_loss    = R_loss;
    res.ticks_alive++;

    while (E >= ecfg.E_cap) {
      E          -= ecfg.E_export;
      exported_E += ecfg.E_export;
      res.repro_count++;
    }

    Real lhs = E + exported_E;
    Real rhs = ecfg.E_init + food_gain - toxin_loss - basal_drain - brain_atp - speak_atp;
    Real err = slm65_abs(lhs - rhs);
    if (err > max_bal_err) max_bal_err = err;

    if (E <= Real(0)) {
      E = Real(0);
      break;
    }
  }
  if (last_seen_win >= 0) finalize_window(last_seen_win);

  double w_l1 = 0.0;
  long long w127_cnt = 0;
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
    uint64_t exp_uj = slm65_mix64(bseed ^ (uint64_t(j + 1) * 0x9e3779b97f4a7c15ULL));
    bool j_orig = (j < n_init && brain.uid[j] == exp_uj);
    const int8_t *wj  = &brain.W_T[size_t(j) * brain.N_max];
    for (int i = 0; i < brain.N_max; ++i) {
      int8_t w0q = int8_t(0);
      if (j_orig && i != j && i < n_init && slm65_is_plastic_post(i)) {
        uint64_t exp_ui = slm65_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
        if (brain.uid[i] == exp_ui) {
          w0q = brain.dna.birth_weight_q(exp_ui, exp_uj, brain.sens_rec[i] != 0);
        }
      }
      int diff_q = int(wj[i]) - int(w0q);
      if (diff_q < 0) diff_q = -diff_q;
      w_l1 += double(diff_q) * (4.0 / 127.0);
      if (wj[i] == SLM65_Q_MAX || wj[i] == -SLM65_Q_MAX) w127_cnt++;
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
  res.s2_127_frac                = 0.0f;
  res.deep_interior_frac         = (cort_alive > 0) ? float(double(cort_deep) / double(cort_alive)) : 0.0f;
  res.max_abs_listen_motor_clamp = float(max_clamp);
  res.nursery_dom_sum            = float(nursery_dom_sum);
  res.known_1hop_dom_sum         = float(known1h_dom_sum);
  res.fitness                    = float(double(cum_net_E) + 25.0 * double(res.repro_count) + 0.005 * double(res.ticks_alive));
  return res;
}

} // namespace streamlm41
