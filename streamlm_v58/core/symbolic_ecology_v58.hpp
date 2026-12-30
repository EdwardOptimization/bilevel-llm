#pragma once
// ============================================================================
// StreamLM v58 — Universal 8D O(8)-Rotated UTF-8 Byte-Wave Bus Ecology:
//   * PERMANENT ZERO VOCAL CLAMP: x_ext[16..31] === 0 on EVERY tick 0..T-1
//     across ALL stages (0..5 & 99); 0x vocal rehearsal clamp anywhere.
//   * UNIVERSAL UTF-8 BYTE <-> S^7 WAVE PHYSICS:
//     Every nonzero byte u8 in {1..255} maps bijectively without hashing to
//     w_ext[k] = (+/- 1 / sqrt(8)) in S^7 (||w_ext||_2 == 1.0), u8 == 0 -> 0.
//   * PER-LIFE INDEPENDENT HAAR-O(8) ROTATIONS (Q_ear, Q_mouth in O(8)):
//     Shared-air superposition w_air = w_self + w_ext / (1 + 4 * a_mag)
//     -> r_ear = Q_ear @ w_air -> 8D Receptor AGC * -6dB MOC reflex 1/(1 + 1.25 * a_mag) -> [0..15] differential bipolar (+sk, -sk) ear.
//   * FULL-DUPLEX AGONIST-ANTAGONIST VOCAL ARTICULATORS ([16..31], 0 can_speak):
//     a_raw[k] = ap - am, raw_effort = sum(ap + am), unit-ball a_tilde,
//     w_self = Q_mouth @ a_tilde, Malus-law resonance P_par = max(0, cos)^2.
// ============================================================================

#include "core/streamlm_v58.hpp"

namespace streamlm41 {

static constexpr uint8_t SLM58_WIN_KNOWN_1HOP      = 0;
static constexpr uint8_t SLM58_WIN_UNKNOWN         = 1;
static constexpr uint8_t SLM58_WIN_POST_MUT        = 2;
static constexpr uint8_t SLM58_WIN_FLOW_2HOP       = 3;
static constexpr uint8_t SLM58_WIN_MULTI_TRUST     = 4;
static constexpr uint8_t SLM58_WIN_NEW_SPEAKER     = 5;
static constexpr uint8_t SLM58_WIN_SPOOF_ATTACK    = 6;
static constexpr uint8_t SLM58_WIN_CAL_SPEAKER     = 7;
static constexpr uint8_t SLM58_WIN_FLOW_3HOP       = 8;
static constexpr uint8_t SLM58_WIN_FLOW_2HOP_LATE  = 9;
static constexpr uint8_t SLM58_WIN_FLOW_3HOP_LATE  = 10;
static constexpr uint8_t SLM58_WIN_COMP_2FAC       = 11;
static constexpr uint8_t SLM58_WIN_CONTACT_ECHO    = 12;

static constexpr int SLM58_STAGE_LEGACY_V16 = 99;
static constexpr Real SLM58_INV_SQRT8 = Real(0.35355339059327373);

template <typename ScalarT>
SLM58_HD static inline double slm58_compute_rho_vocal(const ScalarT *w_p, const ScalarT *w_Q) {
  double Z = 0.0;
  for (int i = 0; i < SLM58_WAVE_DIM; ++i) Z += double(w_Q[i * SLM58_WAVE_DIM + i]);
  if (Z <= 1e-8) return 0.0;
  const double inv_Z = 1.0 / Z;
  double tr_sig = 0.0;
  double frob_sq = 0.0;
  for (int i = 0; i < SLM58_WAVE_DIM; ++i) {
    const double mi = double(w_p[i]) * inv_Z;
    for (int j = 0; j < SLM58_WAVE_DIM; ++j) {
      const double mj = double(w_p[j]) * inv_Z;
      const double s_ij = double(w_Q[i * SLM58_WAVE_DIM + j]) * inv_Z - mi * mj;
      if (i == j) tr_sig += s_ij;
      frob_sq += s_ij * s_ij;
    }
  }
  if (tr_sig <= 1e-12) return 0.0;
  double d_eff = (tr_sig * tr_sig) / (frob_sq + 1e-12);
  double iso = (d_eff - 1.0) / 3.5;
  if (iso <= 0.0) return 0.0;
  if (iso > 1.0) iso = 1.0;
#if defined(__CUDA_ARCH__)
  double z_gate = tanh(0.5 * Z);
#else
  double z_gate = std::tanh(0.5 * Z);
#endif
  return iso * z_gate;
}

SLM58_HD static inline float slm58_compute_fitness(
    int stage, double cum_net_E, double food_gain, double toxin_loss,
    double brain_atp, double speak_atp, int repro_count, int ticks_alive,
    double rho_vocal = 1.0) {
  if (stage == SLM58_STAGE_LEGACY_V16) {
    return float(cum_net_E + 25.0 * double(repro_count) + 0.005 * double(ticks_alive));
  }
  const double net_harvest = food_gain - toxin_loss;
  const double active_atp  = brain_atp + speak_atp;
  if (net_harvest > 0.0) {
    const double base_pos = net_harvest / (1.0 + 0.06 * active_atp) + 25.0 * double(repro_count);
    return float(rho_vocal * base_pos);
  }
  return float(net_harvest - 0.05 * active_atp);
}

struct StreamLMRolloutResultV58 {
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

  // v58 zero-clamp continuous 8D byte-wave telemetry
  float max_abs_listen_motor_clamp;
  float known_1hop_dom_sum;
  int   win_vocalizable_ticks;
  int   active_muscles_mask;
  int   contact_echo_tot;
  int   contact_echo_ok;
  float rho_vocal;
};

SLM58_HD static inline StreamLMEnergyConfigV58 stage_energy_config_v58(int stage, float ramp = 1.0f) {
  (void)ramp;  // 100% constant biological physiology from Generation 0 (zero ATP/ramp discounts)
  StreamLMEnergyConfigV58 cfg = StreamLMEnergyConfigV58::defaults();
  cfg.E_init        = Real(100.0f);
  cfg.E_cap         = Real(300.0f);
  cfg.E_export      = Real(140.0f);

  if (stage == SLM58_STAGE_LEGACY_V16) {
    cfg.C_basal       = Real(0.052f);
    cfg.C_speak_ATP   = Real(0.18f);
    cfg.c_hid_maint   = Real(0.012f);
    cfg.c_spike_atp   = Real(0.040f);
    cfg.c_vesicle_atp = Real(0.025f);
    cfg.c_plast_atp   = Real(0.004f);
    cfg.E_food        = Real(36.0f);
    cfg.E_food_2hop   = Real(36.0f);
    cfg.E_food_3hop   = Real(36.0f);
    cfg.E_toxin       = Real(12.0f);
  } else {
    // ONE immutable physical energy law across ALL live stages (0..5): ZERO per-stage switches!
    cfg.C_basal       = Real(0.064f);
    cfg.C_speak_ATP   = Real(0.030f);
    cfg.c_hid_maint   = Real(0.0f);
    cfg.c_spike_atp   = Real(0.0010f);
    cfg.c_vesicle_atp = Real(0.0006f);
    cfg.c_plast_atp   = Real(0.0005f);
    cfg.E_food        = Real(36.0f);
    cfg.E_food_2hop   = Real(52.0f);
    cfg.E_food_3hop   = Real(84.0f);
    cfg.E_toxin       = Real(12.0f);
  }
  return cfg;
}

SLM58_HD static inline Real food_for_window_cat_v58(const StreamLMEnergyConfigV58 &ecfg, int stage, uint8_t cat) {
  (void)stage;
  if (cat == SLM58_WIN_CONTACT_ECHO) return Real(8.0);
  if (cat == SLM58_WIN_FLOW_2HOP || cat == SLM58_WIN_FLOW_2HOP_LATE) return ecfg.E_food_2hop;
  if (cat == SLM58_WIN_FLOW_3HOP || cat == SLM58_WIN_FLOW_3HOP_LATE) return ecfg.E_food_3hop;
  return ecfg.E_food;
}

SLM58_HD static inline Real seq_terminal_food_v58(Real e_base, int L) {
  if (L <= 1) return e_base;
  if (L == 2) return Real(3.2) * e_base;
  return Real(6.0) * e_base;
}

SLM58_HD static inline Real attempt_cost_v58(
    const StreamLMEnergyConfigV58 &ecfg, uint8_t cat, int L, int stage) {
  (void)L;
  if (stage == 0) {
    if (cat == SLM58_WIN_CONTACT_ECHO) return Real(0.0);
    if (cat == SLM58_WIN_UNKNOWN)      return Real(6.0);
    return Real(3.0);
  }
  if (cat == SLM58_WIN_CONTACT_ECHO) return Real(3.0);
  return ecfg.E_toxin;
}

// Universal bijective UTF-8 byte -> unit 7-sphere hypercube direction w_ext(u8) in S^7 (||w||_2 == 1.0), u8 == 0 -> 0.
template <typename ScalarT>
SLM58_HD static inline void slm58_byte_to_wave8(uint8_t u8, ScalarT *w8) {
  if (u8 == 0) {
    for (int k = 0; k < SLM58_WAVE_DIM; ++k) w8[k] = ScalarT(0);
    return;
  }
  const ScalarT inv_s8 = ScalarT(0.35355339059327373);
  for (int k = 0; k < SLM58_WAVE_DIM; ++k) {
    w8[k] = ((u8 >> k) & 1) ? inv_s8 : -inv_s8;
  }
}

// Smooth 8D Malus-law wave resonance P_par = max(0, cos(theta))^2 for ANY target UTF-8 byte u8 in 1..255.
template <typename ScalarT>
SLM58_HD static inline ScalarT slm58_malus_p_par(uint8_t tgt_u8, const ScalarT *w_self, ScalarT a_mag) {
  if (tgt_u8 == 0 || a_mag <= ScalarT(1e-8)) return ScalarT(0);
  const ScalarT inv_s8 = ScalarT(0.35355339059327373);
  ScalarT dot = ScalarT(0);
  for (int j = 0; j < SLM58_WAVE_DIM; ++j) {
    ScalarT wj = ((tgt_u8 >> j) & 1) ? inv_s8 : -inv_s8;
    dot = static_cast<ScalarT>(slm58_fma(Real(w_self[j]), Real(wj), Real(dot)));
  }
  ScalarT cos_h = dot / a_mag;
  if (cos_h > ScalarT(1)) cos_h = ScalarT(1);
  if (cos_h <= ScalarT(0)) return ScalarT(0);
  return cos_h * cos_h;
}

template <typename ScalarT>
SLM58_HD static inline void slm58_settle_window_tick(
    const StreamLMEnergyConfigV58 &ecfg,
    int stage,
    uint8_t cat,
    int L,
    const uint8_t *win_tgt_row,
    uint8_t trap_u8,
    const ScalarT *w_self,
    ScalarT a_mag,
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

  // Locked v16 settlement formula on STAGE_LEGACY_V16 using continuous 8D Malus resonance
  if (stage == SLM58_STAGE_LEGACY_V16) {
    if (L == 0) {
      ScalarT rem_tox = ScalarT(ecfg.E_toxin) - win_tox_used;
      if (rem_tox < zero) rem_tox = zero;
      ScalarT tox_this = ScalarT(ecfg.E_toxin) * a_mag;
      if (tox_this > rem_tox) tox_this = rem_tox;
      win_tox_used += tox_this;
      out_tick_loss = tox_this;
    } else if (L == 1) {
      ScalarT p_par = slm58_malus_p_par(win_tgt_row[0], w_self, a_mag);
      ScalarT a_hit = a_mag * p_par;
      ScalarT a_off = a_mag - a_hit;
      if (a_off < zero) a_off = zero;
      win_hit_energy += a_hit;
      if (trap_u8 != 0) win_trap_energy += a_mag * slm58_malus_p_par(trap_u8, w_self, a_mag);
      ScalarT e_win = ScalarT(food_for_window_cat_v58(ecfg, stage, cat));
      ScalarT d_rate = ScalarT(ecfg.E_toxin);
      if (ScalarT(0.25) * e_win > d_rate) d_rate = ScalarT(0.25) * e_win;
      ScalarT rem = one - step_prog;
      if (rem > ScalarT(1e-6)) {
        ScalarT hit_used = (a_hit < rem) ? a_hit : rem;
        step_prog += hit_used;
        out_tick_gain = e_win * hit_used;
        out_tick_loss = d_rate * a_off;
      } else {
        out_tick_loss = ScalarT(0.5) * d_rate * a_mag;
      }
    } else {
      ScalarT e_win = ScalarT(food_for_window_cat_v58(ecfg, stage, cat));
      ScalarT e_step = ScalarT(seq_terminal_food_v58(Real(e_win), L)) / ScalarT(L);
      ScalarT d_rate = ScalarT(0.25) * e_step;
      if (d_rate < ScalarT(2.0)) d_rate = ScalarT(2.0);
      if (curr_win_step < L) {
        ScalarT p_par = slm58_malus_p_par(win_tgt_row[curr_win_step], w_self, a_mag);
        ScalarT a_hit = a_mag * p_par;
        ScalarT a_off = a_mag - a_hit;
        if (a_off < zero) a_off = zero;
        win_hit_energy += a_hit;
        step_prog += a_hit;
        out_tick_loss = d_rate * a_off;
        if (step_prog >= one) {
          curr_win_step++;
          step_prog = zero;
          if (curr_win_step == L) out_tick_gain = ScalarT(seq_terminal_food_v58(Real(e_win), L));
        }
      } else {
        out_tick_loss = ScalarT(2.0) * a_mag;
      }
    }
    return;
  }

  // StreamLM v58: Pure Linear 1.0-Slot Impulse Settlement with Malus-Law Wave Resonance
  const ScalarT c_att = ScalarT(attempt_cost_v58(ecfg, cat, L, stage));
  if (L == 0) {
    ScalarT rem = one - step_prog;
    if (rem > ScalarT(1e-6)) {
      if (a_mag > ScalarT(1e-8)) {
        ScalarT du = (a_mag < rem) ? a_mag : rem;
        step_prog += du;
        out_tick_loss = c_att * du;
      }
    } else if (a_mag > zero) {
      out_tick_loss = ScalarT(0.25) * c_att * a_mag;
    }
  } else if (L == 1) {
    ScalarT p_par = slm58_malus_p_par(win_tgt_row[0], w_self, a_mag);
    ScalarT a_hit = a_mag * p_par;
    win_hit_energy += a_hit;
    if (trap_u8 != 0) win_trap_energy += a_mag * slm58_malus_p_par(trap_u8, w_self, a_mag);
    ScalarT e_win = ScalarT(food_for_window_cat_v58(ecfg, stage, cat));
    ScalarT rem = one - step_prog;
    if (rem > ScalarT(1e-6)) {
      if (a_mag > ScalarT(1e-8)) {
        ScalarT du = (a_mag < rem) ? a_mag : rem;
        step_prog += du;
        ScalarT du_hit = du * p_par;
        ScalarT du_off = du - du_hit;
        step_intel += du_hit;
        out_tick_gain = e_win * du_hit;
        out_tick_loss = c_att * du_off;
      }
    } else if (a_mag > zero) {
      out_tick_loss = ScalarT(0.25) * c_att * a_mag;
    }
  } else {
    ScalarT e_win = ScalarT(food_for_window_cat_v58(ecfg, stage, cat));
    if (curr_win_step < L) {
      ScalarT p_par = slm58_malus_p_par(win_tgt_row[curr_win_step], w_self, a_mag);
      ScalarT a_hit = a_mag * p_par;
      win_hit_energy += a_hit;
      ScalarT rem = one - step_prog;
      if (rem > ScalarT(1e-6)) {
        if (a_mag > ScalarT(1e-8)) {
          ScalarT du = (a_mag < rem) ? a_mag : rem;
          step_prog += du;
          ScalarT du_hit = du * p_par;
          ScalarT du_off = du - du_hit;
          step_intel += du_hit;
          out_tick_loss = c_att * du_off;
          if (step_prog >= one - ScalarT(1e-6)) {
            if (step_intel >= ScalarT(0.50)) {
              curr_win_step++;
              step_prog = zero;
              step_intel = zero;
              if (curr_win_step == L) {
                out_tick_gain = ScalarT(seq_terminal_food_v58(Real(e_win), L));
              }
            } else {
              step_prog = one;
            }
          }
        }
      } else if (a_mag > zero) {
        out_tick_loss = ScalarT(0.25) * c_att * a_mag;
      }
    } else if (a_mag > zero) {
      out_tick_loss = ScalarT(0.25) * c_att * a_mag;
    }
  }
}

template <typename ScalarT>
SLM58_HD static inline bool slm58_window_ok(
    int stage, uint8_t cat, int L, int curr_win_step, ScalarT step_intel, ScalarT win_hit_energy, ScalarT win_tot_energy)
{
  (void)cat;
  if (L == 1) {
    if (stage == SLM58_STAGE_LEGACY_V16) {
      return (win_hit_energy >= ScalarT(0.50)) && (win_hit_energy > ScalarT(0.50) * win_tot_energy);
    }
    return (step_intel >= ScalarT(0.50)) && (win_hit_energy > ScalarT(0.50) * win_tot_energy);
  }
  if (L >= 2) {
    return (curr_win_step == L) && (win_hit_energy > ScalarT(0.50) * win_tot_energy);
  }
  return false;
}

// Physical organ-boundary 8D Zero-Preserving RMS Receptor AGC:
// Signed rotated wave axis r_ear[k] -> RMS-normalized s_k in [-1.5, +1.5] (exact 0.0 on silence).
SLM58_HD static inline Real slm58_apply_cochlea_agc(Real raw_val, Real &var_st) {
  const Real a_var = Real(0.02);
  var_st = slm58_fma(Real(1) - a_var, var_st, a_var * (raw_val * raw_val));
#if defined(__CUDA_ARCH__) && !defined(SLM58_USE_DOUBLE)
  return Real(1.5) * slm58_tanh(raw_val / sqrtf(var_st + 0.04f));
#else
  return Real(1.5) * slm58_tanh(raw_val / std::sqrt(var_st + Real(0.04)));
#endif
}

// Identity unrotated push-pull byte-wave drive at realistic AGC amplitude (for isolated CPU substrate unit probes).
SLM58_HD static inline void slm58_encode_byte_cochlea_id(uint8_t u8, Real *x_coch16) {
  Real w_ext[SLM58_WAVE_DIM];
  slm58_byte_to_wave8(u8, w_ext);
  for (int k = 0; k < SLM58_WAVE_DIM; ++k) {
    Real sk = Real(1.5) * slm58_tanh(w_ext[k] * Real(4.0));
    x_coch16[2 * k]     = sk;
    x_coch16[2 * k + 1] = -sk;
  }
}

// Full-duplex shared-air 8D superposition + Q_ear rotation + 8D Zero-Preserving RMS AGC -> [0..15] push-pull ear.
SLM58_HD static inline void slm58_encode_cochlea_v58(
    uint8_t u8,
    const Real *prev_w_self,
    Real prev_a_mag,
    const float *q_ear,
    Real *agc_var8,
    Real *x_coch16)
{
  Real w_ext[SLM58_WAVE_DIM];
  slm58_byte_to_wave8(u8, w_ext);
  Real ext_atten = Real(1) / slm58_fma(Real(4), prev_a_mag, Real(1));
  Real w_air[SLM58_WAVE_DIM];
  for (int j = 0; j < SLM58_WAVE_DIM; ++j) {
    w_air[j] = slm58_fma(ext_atten, w_ext[j], prev_w_self[j]);
  }
  Real moc_atten = Real(1) / slm58_fma(Real(1.25), prev_a_mag, Real(1));
  for (int k = 0; k < SLM58_WAVE_DIM; ++k) {
    Real rk = Real(0);
    for (int j = 0; j < SLM58_WAVE_DIM; ++j) {
      rk = slm58_fma(Real(q_ear[k * SLM58_WAVE_DIM + j]), w_air[j], rk);
    }
    Real sk = moc_atten * slm58_apply_cochlea_agc(rk, agc_var8[k]);
    x_coch16[2 * k]     = sk;
    x_coch16[2 * k + 1] = -sk;
  }
}

// Full-duplex agonist-antagonist vocal readout on [16..31] -> unit-ball 8D wave w_self = Q_mouth @ a_tilde.
SLM58_HD static inline void slm58_readout_vocal_wave(
    const Real *h_bnd,
    const float *q_mouth,
    Real *out_w_self,
    Real &out_a_mag,
    Real &out_raw_effort,
    int &io_active_mask)
{
  Real raw_effort = Real(0);
  Real a_raw[SLM58_WAVE_DIM];
  Real a_sq = Real(0);
  for (int k = 0; k < SLM58_WAVE_DIM; ++k) {
    Real ap = h_bnd[SLM58_OFF_PHON + 2 * k];
    Real am = h_bnd[SLM58_OFF_PHON + 2 * k + 1];
    raw_effort += (ap + am);
    Real ak = ap - am;
    a_raw[k] = ak;
    a_sq = slm58_fma(ak, ak, a_sq);
  }
#if defined(__CUDA_ARCH__) && !defined(SLM58_USE_DOUBLE)
  Real a_norm = sqrtf(a_sq);
#else
  Real a_norm = std::sqrt(a_sq);
#endif
  Real bus_scale = (a_norm > Real(1)) ? (Real(1) / a_norm) : Real(1);
  Real a_tilde[SLM58_WAVE_DIM];
  for (int k = 0; k < SLM58_WAVE_DIM; ++k) {
    Real at = a_raw[k] * bus_scale;
    a_tilde[k] = at;
    if (slm58_abs(at) >= Real(0.15)) io_active_mask |= (1 << k);
  }
  for (int j = 0; j < SLM58_WAVE_DIM; ++j) {
    Real ws = Real(0);
    for (int k = 0; k < SLM58_WAVE_DIM; ++k) {
      ws = slm58_fma(Real(q_mouth[j * SLM58_WAVE_DIM + k]), a_tilde[k], ws);
    }
    out_w_self[j] = ws;
  }
  out_a_mag = a_norm * bus_scale;
  out_raw_effort = raw_effort;
}

static inline StreamLMRolloutResultV58 eval_stream_life_cpu_v58(
    StreamLMBrainV58 &brain,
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
    const uint8_t *win_tgt_seq,
    const uint8_t *win_len_seq,
    const uint8_t *win_trap_seq,
    const uint8_t *win_cat_seq,
    const float   *q_ear,
    const float   *q_mouth,
    int num_wins,
    bool plasticity_on = true,
    bool mitosis_on    = true,
    bool dense_ref     = false)
{
  StreamLMEnergyConfigV58 ecfg = stage_energy_config_v58(stage, ramp);
  brain.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  StreamLMRolloutResultV58 res{};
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

  Real prev_w_self[SLM58_WAVE_DIM];
  Real agc_var[SLM58_WAVE_DIM];
  Real w_p[SLM58_WAVE_DIM];
  Real w_Q[SLM58_WAVE_DIM * SLM58_WAVE_DIM];
  for (int k = 0; k < SLM58_WAVE_DIM; ++k) {
    prev_w_self[k] = Real(0);
    agc_var[k]     = Real(0);
    w_p[k]         = Real(0);
    for (int j = 0; j < SLM58_WAVE_DIM; ++j) w_Q[k * SLM58_WAVE_DIM + j] = Real(0);
  }
  Real prev_a_mag = Real(0);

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
  int  active_muscles_mask = 0;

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
  double known1h_dom_sum   = 0.0;
  long long skip_fwd_sum   = 0;
  long long tiles_tot_sum  = 0;
  long long plast_eval_sum = 0;
  long long plast_tot_sum  = 0;
  long long hid_fire_sum   = 0;

  Real x_ext[SLM58_N_BND];
  Real h_bnd[SLM58_N_BND];

  auto finalize_window = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    uint8_t cat = win_cat_seq[wid];
    int L = int(win_len_seq[wid]);
    if (cat == SLM58_WIN_UNKNOWN) {
      if (win_tot_energy < Real(0.15)) res.unknown_silent++;
      return;
    }
    double dom = (win_tot_energy > Real(1e-6)) ? double(win_hit_energy / win_tot_energy) : 0.0;
    if (cat == SLM58_WIN_KNOWN_1HOP) known1h_dom_sum += dom;

    bool win_ok = slm58_window_ok(stage, cat, L, curr_win_step, step_intel, win_hit_energy, win_tot_energy);
    if (win_ok) {
      if (cat == SLM58_WIN_KNOWN_1HOP)           res.known_1hop_ok++;
      else if (cat == SLM58_WIN_CONTACT_ECHO)    res.contact_echo_ok++;
      else if (cat == SLM58_WIN_POST_MUT)        res.post_mut_ok++;
      else if (cat == SLM58_WIN_FLOW_2HOP)       res.flow_2hop_ok++;
      else if (cat == SLM58_WIN_FLOW_3HOP)       res.flow_3hop_ok++;
      else if (cat == SLM58_WIN_FLOW_2HOP_LATE)  res.flow_2hop_late_ok++;
      else if (cat == SLM58_WIN_FLOW_3HOP_LATE)  res.flow_3hop_late_ok++;
      else if (cat == SLM58_WIN_MULTI_TRUST)     res.trust_ok++;
      else if (cat == SLM58_WIN_NEW_SPEAKER)     res.new_spk_ok++;
      else if (cat == SLM58_WIN_SPOOF_ATTACK)    res.spoof_ok++;
      else if (cat == SLM58_WIN_COMP_2FAC)       res.comp_ok++;
      if (cat == SLM58_WIN_KNOWN_1HOP || cat == SLM58_WIN_POST_MUT) {
        if (L == 1) res.seq_l1_ok++;
        else if (L == 2) res.seq_l2_ok++;
        else if (L == 3) res.seq_l3_ok++;
      }
    } else if (win_trap_energy >= Real(0.50) && win_trap_energy > Real(0.50) * win_tot_energy) {
      if (cat == SLM58_WIN_POST_MUT)          res.post_mut_stale++;
      else if (cat == SLM58_WIN_MULTI_TRUST)  res.trust_liar_trap++;
      else if (cat == SLM58_WIN_SPOOF_ATTACK) res.spoof_trapped++;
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
        if (cat == SLM58_WIN_KNOWN_1HOP)           res.known_1hop_tot++;
        else if (cat == SLM58_WIN_CONTACT_ECHO)    res.contact_echo_tot++;
        else if (cat == SLM58_WIN_UNKNOWN)         res.unknown_tot++;
        else if (cat == SLM58_WIN_POST_MUT)        res.post_mut_tot++;
        else if (cat == SLM58_WIN_FLOW_2HOP)       res.flow_2hop_tot++;
        else if (cat == SLM58_WIN_FLOW_3HOP)       res.flow_3hop_tot++;
        else if (cat == SLM58_WIN_FLOW_2HOP_LATE)  res.flow_2hop_late_tot++;
        else if (cat == SLM58_WIN_FLOW_3HOP_LATE)  res.flow_3hop_late_tot++;
        else if (cat == SLM58_WIN_MULTI_TRUST)     res.trust_tot++;
        else if (cat == SLM58_WIN_NEW_SPEAKER)     res.new_spk_tot++;
        else if (cat == SLM58_WIN_SPOOF_ATTACK)    res.spoof_tot++;
        else if (cat == SLM58_WIN_COMP_2FAC)       res.comp_tot++;
        if (cat == SLM58_WIN_KNOWN_1HOP || cat == SLM58_WIN_POST_MUT) {
          if (L == 1) res.seq_l1_tot++;
          else if (L == 2) res.seq_l2_tot++;
          else if (L == 3) res.seq_l3_tot++;
        }
      }
      last_seen_win = wid;
    }

    bool in_win = (wid >= 0 && wid < num_wins);
    uint8_t u8 = u8_seq[t];
    slm58_encode_cochlea_v58(u8, prev_w_self, prev_a_mag, q_ear, agc_var, x_ext);

    // PERMANENT ZERO VOCAL CLAMP: x_ext[16..31] === 0 on EVERY tick t = 0 .. T - 1!
    for (int m = 0; m < SLM58_N_PHON; ++m) {
      x_ext[SLM58_OFF_PHON + m] = Real(0);
      Real ac = slm58_abs(x_ext[SLM58_OFF_PHON + m]);
      if (ac > max_clamp) max_clamp = ac;
    }
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM58_N_SPK; ++s) {
      x_ext[SLM58_OFF_SPK + s] = Real(sv[s]);
    }
    for (int k = SLM58_OFF_SPK + SLM58_N_SPK; k < SLM58_N_BND; ++k) {
      x_ext[k] = Real(0);
    }

    Real blood_dE = slm58_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm58_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));

    StreamLMStepInfoV58 sinfo = brain.step(
        x_ext, blood_dE, blood_E, E, h_bnd, plasticity_on, mitosis_on, dense_ref);
    res.mitosis_total   += sinfo.mitosis_ev;
    res.apoptosis_total += sinfo.apoptosis_ev;
    skip_fwd_sum        += sinfo.tiles_skipped_fwd;
    tiles_tot_sum       += sinfo.tiles_total;
    plast_eval_sum      += sinfo.plast_edges_eval;
    plast_tot_sum       += sinfo.plast_edges_total;
    hid_fire_sum        += sinfo.n_hid_firing;

    // True full-duplex agonist-antagonist 8D vocal readout on EVERY tick 0..T-1 (0 mouth-gag!)
    if (in_win) res.win_vocalizable_ticks++;
    Real a_mag = Real(0);
    Real raw_effort = Real(0);
    slm58_readout_vocal_wave(h_bnd, q_mouth, prev_w_self, a_mag, raw_effort, active_muscles_mask);
    prev_a_mag = a_mag;
    for (int r = 0; r < SLM58_WAVE_DIM; ++r) {
      w_p[r] = slm58_fma(a_mag, prev_w_self[r], w_p[r]);
      for (int c = 0; c < SLM58_WAVE_DIM; ++c) {
        w_Q[r * SLM58_WAVE_DIM + c] = slm58_fma(prev_w_self[r], prev_w_self[c], w_Q[r * SLM58_WAVE_DIM + c]);
      }
    }

    Real R_gain = Real(0);
    Real R_loss = Real(0);
    if (!in_win) {
      res.prose_ticks++;
      if (a_mag < Real(0.05)) res.prose_silent_ticks++;
    } else {
      win_tot_energy += a_mag;
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      if (!curr_win_spoke && a_mag >= Real(0.10)) {
        curr_win_spoke = true;
        int lat = t - int(win_start_seq[wid]);
        lat_sum += double(lat);
        lat_cnt += 1;
        if (cat == SLM58_WIN_FLOW_2HOP) {
          lat_2hop_sum += double(lat); lat_2hop_cnt += 1;
        } else if (cat == SLM58_WIN_FLOW_3HOP) {
          lat_3hop_sum += double(lat); lat_3hop_cnt += 1;
        } else if (cat == SLM58_WIN_FLOW_2HOP_LATE) {
          lat_2hop_late_sum += double(lat); lat_2hop_late_cnt += 1;
        } else if (cat == SLM58_WIN_FLOW_3HOP_LATE) {
          lat_3hop_late_sum += double(lat); lat_3hop_late_cnt += 1;
        }
      }

      Real tick_gain = Real(0);
      Real tick_loss = Real(0);
      slm58_settle_window_tick(
          ecfg, stage, cat, L,
          &win_tgt_seq[wid * SLM58_MAX_SEQ_LEN],
          win_trap_seq[wid],
          prev_w_self, a_mag,
          curr_win_step, step_prog, step_intel, win_tox_used,
          win_hit_energy, win_trap_energy,
          tick_gain, tick_loss);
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

    Real spk_cost = (stage == SLM58_STAGE_LEGACY_V16)
                  ? (ecfg.C_speak_ATP * (raw_effort * SLM58_INV_SQRT8))
                  : (ecfg.C_speak_ATP * raw_effort);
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
    Real err = slm58_abs(lhs - rhs);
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
    uint64_t exp_uj = slm58_mix64(bseed ^ (uint64_t(j + 1) * 0x9e3779b97f4a7c15ULL));
    bool j_orig = (j < n_init && brain.uid[j] == exp_uj);
    const int8_t *wj  = &brain.W_T[size_t(j) * brain.N_max];
    for (int i = 0; i < brain.N_max; ++i) {
      int8_t w0q = int8_t(0);
      if (j_orig && i != j && i < n_init && slm58_is_plastic_post(i)) {
        uint64_t exp_ui = slm58_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
        if (brain.uid[i] == exp_ui) {
          w0q = brain.dna.birth_weight_q(i, j, exp_ui, exp_uj, brain.sens_rec[i] != 0);
        }
      }
      int diff_q = int(wj[i]) - int(w0q);
      if (diff_q < 0) diff_q = -diff_q;
      w_l1 += double(diff_q) * (4.0 / 127.0);
      if (wj[i] == SLM58_Q_MAX || wj[i] == -SLM58_Q_MAX) w127_cnt++;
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
  res.known_1hop_dom_sum         = float(known1h_dom_sum);
  res.active_muscles_mask        = active_muscles_mask;
  const double rho_vocal         = slm58_compute_rho_vocal(w_p, w_Q);
  res.rho_vocal                  = float(rho_vocal);
  res.fitness                    = slm58_compute_fitness(
      stage, double(cum_net_E), double(food_gain), double(toxin_loss),
      double(brain_atp), double(speak_atp), res.repro_count, res.ticks_alive,
      rho_vocal);
  return res;
}

} // namespace streamlm41
