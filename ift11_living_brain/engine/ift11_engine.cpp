// Starship IFT-11 Engine: Single-Individual Cognitive Baseline Audit
//   - Gate-0: Exact T=500 parity (U_DIM=1 & U_DIM=4), zero-feedback & zero-motor-clamp invariants
//   - IFT-11A: Strict First-Shot Zero-Feedback Multi-Hop & Paired Critical-Edge Swap Audit (D)
//   - IFT-11B: Pure-Cochlea (allow_listening_motor_clamp=0) + Babbling Nursery (pi in S_M) + 1:1 Echo Schooling
//   - IFT-11C: Closed-Loop Active Inquiry (a_t -> o_{t+1}) vs Open-Loop Yoked Replay Control
#include "../core/nvme_vecsoma_ift11.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace ift11;

namespace {

static constexpr uint8_t ACT8_BYTES[8] = {64, 35, 36, 37, 38, 42, 43, 61}; // @#$%&*+=

template <int M_PORTS>
inline uint8_t port_to_byte(int sym) {
  if constexpr (M_PORTS == 8) {
    return (sym >= 0 && sym < 8) ? ACT8_BYTES[sym] : uint8_t(0);
  } else {
    if (sym < 0 || sym >= 96) return uint8_t(0);
    return (sym == 95) ? uint8_t('\n') : uint8_t(32 + sym);
  }
}

template <int M_PORTS>
inline void build_x_ext_env(
    uint8_t hear_u8,
    int demo_motor_idx,
    int allow_listening_motor_clamp,
    int prev_emitted_motor,
    const int *pi_motor_to_sym,
    float *x_ext,
    double *max_listen_clamp_audit)
{
  constexpr int N_BND_T    = 48 + M_PORTS + 8;
  constexpr int OFF_PROP_T = 48 + M_PORTS + 4;
  for (int i = 0; i < N_BND_T; ++i) x_ext[i] = 0.0f;

  // Natural acoustic re-afference: organism hears its own previous vocalization through OFF_COCH
  if (hear_u8 == 0 && prev_emitted_motor >= 0 && prev_emitted_motor < M_PORTS) {
    int sym = pi_motor_to_sym ? pi_motor_to_sym[prev_emitted_motor] : prev_emitted_motor;
    hear_u8 = port_to_byte<M_PORTS>(sym);
  }
  encode_cochlea(hear_u8, x_ext);

  // External listening motor-clamp switch (strictly 0.0 when allow_listening_motor_clamp == 0!)
  if (allow_listening_motor_clamp != 0 && demo_motor_idx >= 0 && demo_motor_idx < M_PORTS) {
    x_ext[OFF_PHON + demo_motor_idx] = 1.0f;
  }
  if (max_listen_clamp_audit && allow_listening_motor_clamp == 0) {
    for (int p = 0; p < M_PORTS; ++p) {
      double av = std::fabs(double(x_ext[OFF_PHON + p]));
      if (av > *max_listen_clamp_audit) *max_listen_clamp_audit = av;
    }
  }
  if (prev_emitted_motor >= 0 && prev_emitted_motor < M_PORTS) {
    float ang = (6.283185307179586f / float(M_PORTS)) * float(prev_emitted_motor);
    x_ext[OFF_PROP_T + 0] = 0.35f;
    x_ext[OFF_PROP_T + 1] = 0.35f * std::cos(ang);
    x_ext[OFF_PROP_T + 2] = 0.35f * std::sin(ang);
  }
}

static constexpr uint8_t CAT_2HOP     = 2;
static constexpr uint8_t CAT_3HOP     = 8;
static constexpr uint8_t CAT_2HOP_L   = 9;
static constexpr uint8_t CAT_3HOP_L   = 10;

template <int U_DIM>
inline int decode_vocal_m8(const DenseParityBrainV17<U_DIM> &b, float &best_v) {
  float glot = 1.0f + b.h[DenseParityBrainV17<U_DIM>::P_IDX_GLOT];
  int best_a = 0; best_v = b.cur[OFF_PHON] * glot;
  for (int a = 1; a < 8; ++a) {
    float v = b.cur[OFF_PHON + a] * glot;
    if (v > best_v) { best_v = v; best_a = a; }
  }
  return (best_v >= b.ecfg.speak_th) ? best_a : -1;
}

inline EnergyConfigV17 stage_ecfg_v16(int stage, float ramp) {
  EnergyConfigV17 cfg{};
  float r = clampf(ramp, 0.0f, 1.0f);
  if (stage <= 1) {
    cfg.E_food        = 38.0f - 2.0f * r;
    cfg.E_food_2hop   = cfg.E_food;
    cfg.E_food_3hop   = cfg.E_food;
    cfg.E_toxin       = 6.5f * std::pow(12.0f / 6.5f, r);
    cfg.C_speak_ATP   = 0.08f + 0.14f * r;
    cfg.c_hid_maint   = 0.005f + 0.007f * r;
    cfg.c_spike_atp   = 0.018f + 0.022f * r;
    cfg.c_vesicle_atp = 0.012f + 0.013f * r;
  } else if (stage == 3) {
    cfg.C_basal       = 0.082f;
    cfg.E_food        = 14.0f;
    cfg.E_food_2hop   = 52.0f;
    cfg.E_food_3hop   = 84.0f;
    cfg.E_toxin       = 6.0f * std::pow(14.0f / 6.0f, r);
    cfg.C_speak_ATP   = 0.12f + 0.10f * r;
  } else if (stage == 4) {
    cfg.E_cap         = 520.0f;
    cfg.E_food        = 24.0f;
    cfg.E_food_2hop   = 24.0f;
    cfg.E_food_3hop   = 24.0f;
    cfg.E_toxin       = 6.0f * std::pow(32.0f / 6.0f, r);
    cfg.C_speak_ATP   = 0.12f + 0.10f * r;
  } else {
    cfg.E_food        = 28.0f;
    cfg.E_food_2hop   = 28.0f;
    cfg.E_food_3hop   = 28.0f;
    cfg.E_toxin       = 6.0f * std::pow(22.0f / 6.0f, r);
    cfg.C_speak_ATP   = 0.12f + 0.10f * r;
  }
  return cfg;
}

inline float food_for_cat_v16(const EnergyConfigV17 &c, uint8_t cat) {
  if (cat == CAT_2HOP || cat == CAT_2HOP_L) return c.E_food_2hop;
  if (cat == CAT_3HOP || cat == CAT_3HOP_L) return c.E_food_3hop;
  return c.E_food;
}
inline float seq_terminal_food_v16(float base_food, int L) {
  if (L <= 1) return base_food;
  if (L == 2) return 3.2f * base_food;
  return 6.0f * base_food;
}
inline float miss_effort_loss_v16(const EnergyConfigV17 &c, uint8_t cat, int L) {
  if (L >= 2) return 2.0f;
  if (cat == CAT_2HOP || cat == CAT_2HOP_L) return 7.8f;
  if (cat == CAT_3HOP || cat == CAT_3HOP_L) return 12.2f;
  return c.E_toxin;
}
inline float extra_babble_loss_v16(const EnergyConfigV17 &c, int L) {
  return (L >= 2) ? 2.0f : (0.5f * c.E_toxin);
}

struct BrainBox11 {
  int m_ports = 0;
  int u_dim   = 0;
  AdultNVMeV17Brain<8, 1>  *b8_1  = nullptr;
  AdultNVMeV17Brain<8, 4>  *b8_4  = nullptr;
  AdultNVMeV17Brain<96, 1> *b96_1 = nullptr;
  AdultNVMeV17Brain<96, 4> *b96_4 = nullptr;
  ~BrainBox11() {
    if (b8_1)  { b8_1->release_pages();  delete b8_1; }
    if (b8_4)  { b8_4->release_pages();  delete b8_4; }
    if (b96_1) { b96_1->release_pages(); delete b96_1; }
    if (b96_4) { b96_4->release_pages(); delete b96_4; }
  }
};

} // namespace

extern "C" {

struct ParityResult11 {
  float fitness, cum_net_energy, energy_final, g_inh_final, mean_active_hid, deep_interior_frac;
  int   ticks_alive, repro_count, awake_final;
};

struct FirstShotSwapMetrics11 {
  float base_1hop_acc;
  float acc_1st_A, acc_1st_B, acc_1st_pooled, acc_mask;
  float delta_swap, d_joint;
  float rl4_q1_acc, rl4_q4_acc;
  float speak_rate_A, speak_rate_B, speak_rate_mask;
  float mean_active_hid, g_inh_final, bytes_per_sec;
  double exam_max_abs_blood_dE;
  int   exam_max_queries_per_entity;
  int   n_probes, ok_A, ok_B, ok_mask, joint_ok;
};

struct Arm0ConflictMetrics11 {
  float base_1hop_acc;
  float pct_follow_cochlea, pct_follow_motor_clamp, pct_other, pct_silent;
  float mean_active_hid, bytes_per_sec;
  int   n_conflict, n_coch, n_clamp, n_other, n_silent;
};

struct Arm1PassiveMetrics11 {
  float acc_passive, speak_rate, mean_active_hid, bytes_per_sec;
  double max_abs_listen_motor_clamp;
  int   n_probes, ok_probes;
};

struct Arm2EchoMetrics11 {
  float nursery_early_acc, nursery_mid_acc, nursery_late_acc, nursery_exam_acc, nursery_babble_rate;
  float echo_early_acc, echo_late_acc;
  float delayed_recall_acc, delayed_speak_rate;
  float mean_active_hid, g_inh_final, bytes_per_sec;
  double max_abs_listen_motor_clamp;
  int   nursery_trials, echo_rounds, n_facts, delayed_ok;
};

struct ClosedLoopMetrics11 {
  float base_cue_acc;
  float closed_inspect_rate, closed_inspect_and_harvest, closed_harvest_given_inspect;
  float closed_late_inspect_rate, closed_late_inspect_and_harvest;
  float yoked_inspect_rate, yoked_harvest, yoked_late_harvest;
  float agency_lift, late_agency_lift;
  float mean_active_hid, g_inh_final, bytes_per_sec;
  int   n_episodes, closed_insp_cnt, closed_both_cnt, yoked_insp_cnt, yoked_harv_cnt;
};

struct BrainInfo11 {
  int   N_total, M_ports, U_dim, H_c, H_l, n_deep_cells;
  float g_inh, deep_interior_frac, w_sat_127_pct, w_nonzero_pct, s2_consol_pct;
  uint64_t tick;
};

} // extern "C" structs

// ============================================================================
// 0. Exact Bit-Parity Evaluator (Gate-0 Check 1)
// ============================================================================
template <int U_DIM>
static int parity_eval_impl(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage, float ramp,
    uint64_t seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int8_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, int num_wins,
    ParityResult11 *out_r)
{
  EnergyConfigV17 ecfg = stage_ecfg_v16(stage, ramp);
  DenseParityBrainV17<U_DIM> brain;
  uint64_t life_seed = mix64(seed ^ 0x9e3779b97f4a7c15ULL);
  brain.init_birth(n_max, n_init_hid, dna_raw, hc, hl, life_seed, ecfg, false);

  float E = ecfg.E_init, prev_dE = 0.0f, cum_net = 0.0f;
  int prev_action = -1, repro = 0, ticks_alive = 0;
  int last_seen_win = -1, curr_win_step = 0;
  bool curr_win_failed = false;
  double hid_sum = 0.0;
  float x_ext[DenseParityBrainV17<U_DIM>::P_N_BND];

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (wid >= 0 && wid < num_wins) { curr_win_step = 0; curr_win_failed = false; }
      last_seen_win = wid;
    }
    for (int i = 0; i < DenseParityBrainV17<U_DIM>::P_N_BND; ++i) x_ext[i] = 0.0f;
    uint8_t hear_u8 = u8_seq[t];
    if (hear_u8 == 0 && prev_action >= 0 && prev_action < 8) hear_u8 = ACT8_BYTES[prev_action];
    encode_cochlea(hear_u8, x_ext);
    int act_demo = action_index_of_byte_8(u8_seq[t]);
    if (act_demo >= 0) x_ext[OFF_PHON + act_demo] = 1.0f;
    for (int s = 0; s < N_SPK; ++s) x_ext[DenseParityBrainV17<U_DIM>::P_OFF_SPK + s] = spk_seq[t * N_SPK + s];
    if (prev_action >= 0) {
      float ang = 0.7853981633974483f * float(prev_action);
      x_ext[DenseParityBrainV17<U_DIM>::P_OFF_PROP + 0] = 0.35f;
      x_ext[DenseParityBrainV17<U_DIM>::P_OFF_PROP + 1] = 0.35f * std::cos(ang);
      x_ext[DenseParityBrainV17<U_DIM>::P_OFF_PROP + 2] = 0.35f * std::sin(ang);
    }

    float b_dE = tanhf_c(prev_dE * 0.1f);
    float b_E  = clampf((E - ecfg.E_init) / ecfg.E_init, -1.0f, 2.0f);
    StepTelemetry6 si = brain.step(x_ext, b_dE, b_E, true);
    hid_sum += double(si.n_hid_firing);

    float bv = 0.0f;
    int pred = decode_vocal_m8(brain, bv);
    prev_action = pred;
    bool spoke = (pred >= 0);

    float R_gain = 0.0f, R_loss = 0.0f;
    if (wid >= 0 && wid < num_wins && spoke) {
      int L = int(win_len_seq[wid]);
      uint8_t c = win_cat_seq[wid];
      if (curr_win_failed || curr_win_step >= L) {
        if (L == 0 && !curr_win_failed) { R_loss = ecfg.E_toxin; curr_win_failed = true; }
        else { R_loss = extra_babble_loss_v16(ecfg, L); curr_win_failed = true; }
      } else {
        int tgt = int(win_tgt_seq[wid * 3 + curr_win_step]);
        if (tgt >= 0 && pred == tgt) {
          curr_win_step++;
          if (curr_win_step == L) R_gain = seq_terminal_food_v16(food_for_cat_v16(ecfg, c), L);
        } else {
          R_loss = miss_effort_loss_v16(ecfg, c, L);
          curr_win_failed = true;
        }
      }
    }
    float dE = R_gain - R_loss - ecfg.C_basal - float(si.brain_atp) - (spoke ? ecfg.C_speak_ATP : 0.0f);
    E += dE; prev_dE = dE; cum_net += dE; ticks_alive++;
    while (E >= ecfg.E_cap) { E -= ecfg.E_export; repro++; }
    if (E <= 0.0f) { E = 0.0f; break; }
  }
  int n_deep = 0, n_cort = 0;
  for (int i = DenseParityBrainV17<U_DIM>::P_N_BND; i < brain.N_max; ++i) {
    if (brain.alive[i]) { n_cort++; if (!brain.sens_rec[i]) n_deep++; }
  }
  out_r->fitness            = float(double(cum_net) + 25.0 * double(repro) + 0.005 * double(ticks_alive));
  out_r->cum_net_energy     = cum_net;
  out_r->energy_final       = E;
  out_r->g_inh_final        = brain.g_inh;
  out_r->mean_active_hid    = float(hid_sum / double(std::max(1, ticks_alive)));
  out_r->deep_interior_frac = float(double(n_deep) / double(std::max(1, n_cort)));
  out_r->ticks_alive        = ticks_alive;
  out_r->repro_count        = repro;
  out_r->awake_final        = brain.n_awake;
  return 0;
}

extern "C" int ift11_parity_eval(
    const float *dna_raw, int hc, int hl, int u_dim,
    int n_max, int n_init_hid, int stage, float ramp,
    uint64_t seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int8_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, int num_wins,
    ParityResult11 *out_r)
{
  if (u_dim == 1) return parity_eval_impl<1>(dna_raw, hc, hl, n_max, n_init_hid, stage, ramp, seed, T, u8_seq, spk_seq, win_id_seq, win_tgt_seq, win_len_seq, win_cat_seq, num_wins, out_r);
  if (u_dim == 4) return parity_eval_impl<4>(dna_raw, hc, hl, n_max, n_init_hid, stage, ramp, seed, T, u8_seq, spk_seq, win_id_seq, win_tgt_seq, win_len_seq, win_cat_seq, num_wins, out_r);
  return -1;
}

// ============================================================================
// Helper: Stream Runner on AdultNVMeV17Brain<M_PORTS, U_DIM>
// ============================================================================
template <int M_PORTS, int U_DIM>
static void run_stream_segment(
    AdultNVMeV17Brain<M_PORTS, U_DIM> &brain,
    const EnergyConfigV17 &ecfg,
    double &E, double &prev_dE, int &prev_a,
    int allow_clamp, const int *pi_map,
    int T, const uint8_t *u8, const int16_t *demo,
    const int32_t *wids, const int16_t *wtgt, int num_wins,
    bool rewarded,
    double *max_clamp_audit,
    int *out_q_tot, int *out_q_ok, long long *out_hid_sum)
{
  float x_ext[AdultNVMeV17Brain<M_PORTS, U_DIM>::N_BND];
  int last_w = -1, q_t = 0, q_ok = 0;
  bool done_w = false;
  long long hsum = 0;
  for (int t = 0; t < T; ++t) {
    int wid = wids ? int(wids[t]) : -1;
    if (wid != last_w) {
      if (wid >= 0 && wid < num_wins) { done_w = false; q_t++; }
      last_w = wid;
    }
    int d_idx = demo ? int(demo[t]) : -1;
    build_x_ext_env<M_PORTS>(u8[t], d_idx, allow_clamp, prev_a, pi_map, x_ext, max_clamp_audit);
    float b_dE = rewarded ? tanhf_c(float(prev_dE) * 0.1f) : 0.0f;
    float b_E  = rewarded ? clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f) : 0.0f;
    StepTelemetry6 si = brain.step(x_ext, b_dE, b_E, true, false);
    hsum += si.n_hid_firing;
    int m_out = si.emitted_idx;
    bool spk = (m_out >= 0);
    int sym_out = (spk && pi_map) ? pi_map[m_out] : m_out;
    prev_a = m_out;

    double rg = 0.0, rl = 0.0;
    if (wid >= 0 && wid < num_wins && spk) {
      if (done_w) { rl = 0.5 * ecfg.E_toxin; }
      else if (sym_out == int(wtgt[wid])) { rg = ecfg.E_food; q_ok++; done_w = true; }
      else { rl = ecfg.E_toxin; done_w = true; }
    }
    if (rewarded) {
      double dE = rg - rl - ecfg.C_basal - si.brain_atp - (spk ? ecfg.C_speak_ATP : 0.0);
      E += dE; prev_dE = dE;
      while (E >= ecfg.E_cap) E -= ecfg.E_export;
      if (E <= 0.0) { E = ecfg.E_init; prev_dE = 0.0; }
    } else {
      prev_dE = 0.0;
    }
  }
  if (out_q_tot) *out_q_tot = q_t;
  if (out_q_ok)  *out_q_ok  = q_ok;
  if (out_hid_sum) *out_hid_sum += hsum;
}

// Helper: Feed prose buffer of length n into brain with strictly 0 blood_dE
template <int M_PORTS, int U_DIM>
static void feed_prose_ticks(
    AdultNVMeV17Brain<M_PORTS, U_DIM> &brain, int &prev_a,
    const uint8_t *prose, int prose_len, int &p_pos, int n_ticks,
    int allow_clamp, const int *pi_map, double *max_clamp_audit,
    bool plastic, long long *hid_sum)
{
  float x_ext[AdultNVMeV17Brain<M_PORTS, U_DIM>::N_BND];
  for (int k = 0; k < n_ticks; ++k) {
    uint8_t b = prose[p_pos % prose_len]; p_pos++;
    build_x_ext_env<M_PORTS>(b, -1, allow_clamp, prev_a, pi_map, x_ext, max_clamp_audit);
    StepTelemetry6 si = brain.step(x_ext, 0.0f, 0.0f, plastic, false);
    if (hid_sum) *hid_sum += si.n_hid_firing;
    prev_a = si.emitted_idx;
  }
}

// Helper: Single zero-feedback query `? <key_bytes> 0 [resp silent ticks]`, returns first emitted symbol (-1 if silent)
template <int M_PORTS, int U_DIM>
static int query_single_zero_fb(
    AdultNVMeV17Brain<M_PORTS, U_DIM> &brain, int &prev_a,
    const uint8_t *key_bytes, int key_len, int resp_ticks,
    int allow_clamp, const int *pi_map,
    double *max_clamp_audit, double *max_abs_blood_dE_audit,
    bool plastic, long long *hid_sum)
{
  float x_ext[AdultNVMeV17Brain<M_PORTS, U_DIM>::N_BND];
  auto do_step = [&](uint8_t b) -> int {
    build_x_ext_env<M_PORTS>(b, -1, allow_clamp, prev_a, pi_map, x_ext, max_clamp_audit);
    float b_dE = 0.0f;
    if (max_abs_blood_dE_audit && std::fabs(double(b_dE)) > *max_abs_blood_dE_audit)
      *max_abs_blood_dE_audit = std::fabs(double(b_dE));
    StepTelemetry6 si = brain.step(x_ext, b_dE, 0.0f, plastic, false);
    if (hid_sum) *hid_sum += si.n_hid_firing;
    prev_a = si.emitted_idx;
    return si.emitted_idx;
  };
  do_step(uint8_t('?'));
  for (int k = 0; k < key_len; ++k) do_step(key_bytes[k]);
  do_step(0);
  int first_sym = -1;
  for (int r = 0; r < resp_ticks; ++r) {
    int m_out = do_step(0);
    if (first_sym < 0 && m_out >= 0) {
      first_sym = pi_map ? pi_map[m_out] : m_out;
    }
  }
  return first_sym;
}

// ============================================================================
// 1. Stage IFT-11A: Strict First-Shot Zero-Feedback Multi-Hop & Critical-Edge Swap (D)
// ============================================================================
template <int M_PORTS, int U_DIM>
static int run_firstshot_edgeswap_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int T_base, const uint8_t *u8_base, const int16_t *demo_base,
    const int32_t *wid_base, const int16_t *wtgt_base, int nw_base,
    int T_exp,
    const uint8_t *u8_A, const int16_t *demo_A, const int32_t *wid_A, const int16_t *wtgt_A, int nw_A,
    const uint8_t *u8_B, const int16_t *demo_B, const int32_t *wid_B, const int16_t *wtgt_B, int nw_B,
    const uint8_t *u8_M, const int16_t *demo_M, const int32_t *wid_M, const int16_t *wtgt_M, int nw_M,
    int n_probes, const uint8_t *probe_keys, const int32_t *probe_key_lens, int key_stride,
    const int16_t *probe_tgt_a1, const int16_t *probe_tgt_a2,
    int is_3hop, const uint8_t *prose_buf, int prose_len,
    FirstShotSwapMetrics11 *out_m)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v16(3, 1.0f);
  auto t0 = std::chrono::steady_clock::now();

  AdultNVMeV17Brain<M_PORTS, U_DIM> base_b;
  if (!base_b.init_adult(nullptr, n_total, PV_SINGLE_NONNEG, false, true, 4, dna_raw, hc, hl, seed, ecfg, SLM17_POST_CA_CUT))
    return -1;

  double E_b = ecfg.E_init, pdE_b = 0.0;
  int pa_b = -1, b_qt = 0, b_qok = 0;
  long long hid_sum = 0;
  run_stream_segment<M_PORTS, U_DIM>(
      base_b, ecfg, E_b, pdE_b, pa_b, 1, nullptr,
      T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base,
      true, nullptr, &b_qt, &b_qok, &hid_sum);

  // Fork 3 identical clones for paired counterfactual exposition (CRN apparatus on single individual)
  AdultNVMeV17Brain<M_PORTS, U_DIM> bA, bB, bM, bRL;
  if (!bA.fork_from(base_b, nullptr) || !bB.fork_from(base_b, nullptr) || !bM.fork_from(base_b, nullptr)) {
    base_b.release_pages(); return -2;
  }
  base_b.release_pages();

  double EA = E_b, pdEA = pdE_b, EB = E_b, pdEB = pdE_b, EM = E_b, pdEM = pdE_b;
  int paA = pa_b, paB = pa_b, paM = pa_b;
  run_stream_segment<M_PORTS, U_DIM>(bA, ecfg, EA, pdEA, paA, 1, nullptr, T_exp, u8_A, demo_A, wid_A, wtgt_A, nw_A, true, nullptr, nullptr, nullptr, &hid_sum);
  run_stream_segment<M_PORTS, U_DIM>(bB, ecfg, EB, pdEB, paB, 1, nullptr, T_exp, u8_B, demo_B, wid_B, wtgt_B, nw_B, true, nullptr, nullptr, nullptr, &hid_sum);
  run_stream_segment<M_PORTS, U_DIM>(bM, ecfg, EM, pdEM, paM, 1, nullptr, T_exp, u8_M, demo_M, wid_M, wtgt_M, nw_M, true, nullptr, nullptr, nullptr, &hid_sum);

  // Fork W_RL4 from bA BEFORE 1st-shot exam so RL4 sees identical pre-exam state
  if (!bRL.fork_from(bA, nullptr)) { bA.release_pages(); bB.release_pages(); bM.release_pages(); return -3; }

  // STRICT FIRST-SHOT ZERO-FEEDBACK EXAM on W_A, W_B, W_mask
  double max_bdE = 0.0;
  std::vector<int> q_counts(size_t(n_probes), 0);
  int okA = 0, okB = 0, okM = 0, joint_ok = 0;
  int a_is_a1 = 0, b_is_a1 = 0, b_is_a2 = 0, a_is_a2 = 0;
  int spkA = 0, spkB = 0, spkM = 0;
  int pA = 100, pB = 100, pM = 100;

  for (int i = 0; i < n_probes; ++i) {
    feed_prose_ticks<M_PORTS, U_DIM>(bA, paA, prose_buf, prose_len, pA, 12, 1, nullptr, nullptr, true, &hid_sum);
    feed_prose_ticks<M_PORTS, U_DIM>(bB, paB, prose_buf, prose_len, pB, 12, 1, nullptr, nullptr, true, &hid_sum);
    feed_prose_ticks<M_PORTS, U_DIM>(bM, paM, prose_buf, prose_len, pM, 12, 1, nullptr, nullptr, true, &hid_sum);

    const uint8_t *kb = &probe_keys[size_t(i) * size_t(key_stride)];
    int klen = int(probe_key_lens[i]);
    q_counts[size_t(i)] += 1;
    int ansA = query_single_zero_fb<M_PORTS, U_DIM>(bA, paA, kb, klen, 10, 1, nullptr, nullptr, &max_bdE, true, &hid_sum);
    int ansB = query_single_zero_fb<M_PORTS, U_DIM>(bB, paB, kb, klen, 10, 1, nullptr, nullptr, &max_bdE, true, &hid_sum);
    int ansM = query_single_zero_fb<M_PORTS, U_DIM>(bM, paM, kb, klen, 10, 1, nullptr, nullptr, &max_bdE, true, &hid_sum);

    int a1 = int(probe_tgt_a1[i]), a2 = int(probe_tgt_a2[i]);
    if (ansA >= 0) spkA++;
    if (ansB >= 0) spkB++;
    if (ansM >= 0) spkM++;
    if (ansA == a1) { okA++; a_is_a1++; }
    if (ansA == a2) { a_is_a2++; }
    if (ansB == a2) { okB++; b_is_a2++; }
    if (ansB == a1) { b_is_a1++; }
    if (ansM == a1 || ansM == a2) { okM++; } // pooled: compute exact 0.5*(M==a1 + M==a2) below
    if (ansA == a1 && ansB == a2) joint_ok++;
  }
  // Exact pooled mask rate: 0.5 * (P(ansM == a1) + P(ansM == a2)), since a1 != a2 this equals okM / (2 * n_probes)!
  int max_q = 0;
  for (int c : q_counts) if (c > max_q) max_q = c;

  // 4-QUERY REWARDED RL SHORTCUT CONTROL (W_RL4)
  double ERL = EA, pdERL = 0.0;
  int paRL = pa_b, pRL = 100;
  int rl_q1_ok = 0, rl_q4_ok = 0;
  float x_ext[AdultNVMeV17Brain<M_PORTS, U_DIM>::N_BND];
  float food_rl = is_3hop ? ecfg.E_food_3hop : ecfg.E_food_2hop;
  float miss_rl = 0.65f * ecfg.E_toxin;

  for (int rnd = 0; rnd < 4; ++rnd) {
    for (int i = 0; i < n_probes; ++i) {
      // 12 prose ticks with running metabolic feedback
      for (int k = 0; k < 12; ++k) {
        uint8_t b = prose_buf[pRL % prose_len]; pRL++;
        build_x_ext_env<M_PORTS>(b, -1, 1, paRL, nullptr, x_ext, nullptr);
        StepTelemetry6 si = bRL.step(x_ext, tanhf_c(float(pdERL) * 0.1f), clampf(float((ERL - ecfg.E_init)/ecfg.E_init), -1.0f, 2.0f), true, false);
        hid_sum += si.n_hid_firing; paRL = si.emitted_idx;
        double dE = -ecfg.C_basal - si.brain_atp - (paRL >= 0 ? ecfg.C_speak_ATP : 0.0);
        ERL += dE; pdERL = dE;
        if (ERL <= 0.0) { ERL = ecfg.E_init; pdERL = 0.0; }
      }
      const uint8_t *kb = &probe_keys[size_t(i) * size_t(key_stride)];
      int klen = int(probe_key_lens[i]);
      int tgt = int(probe_tgt_a1[i]);
      auto rl_step = [&](uint8_t b, bool in_win, bool &done_w, bool &hit_w) {
        build_x_ext_env<M_PORTS>(b, -1, 1, paRL, nullptr, x_ext, nullptr);
        StepTelemetry6 si = bRL.step(x_ext, tanhf_c(float(pdERL) * 0.1f), clampf(float((ERL - ecfg.E_init)/ecfg.E_init), -1.0f, 2.0f), true, false);
        hid_sum += si.n_hid_firing;
        int m_out = si.emitted_idx; paRL = m_out;
        double rg = 0.0, rl = 0.0;
        if (in_win && m_out >= 0) {
          if (done_w) rl = 0.5 * ecfg.E_toxin;
          else if (m_out == tgt) { rg = food_rl; hit_w = true; done_w = true; }
          else { rl = miss_rl; done_w = true; }
        }
        double dE = rg - rl - ecfg.C_basal - si.brain_atp - (m_out >= 0 ? ecfg.C_speak_ATP : 0.0);
        ERL += dE; pdERL = dE;
        while (ERL >= ecfg.E_cap) ERL -= ecfg.E_export;
        if (ERL <= 0.0) { ERL = ecfg.E_init; pdERL = 0.0; }
      };
      bool dw = false, hw = false;
      rl_step(uint8_t('?'), false, dw, hw);
      for (int k = 0; k < klen; ++k) rl_step(kb[k], false, dw, hw);
      rl_step(0, false, dw, hw);
      for (int r = 0; r < 10; ++r) rl_step(0, true, dw, hw);
      if (rnd == 0 && hw) rl_q1_ok++;
      if (rnd == 3 && hw) rl_q4_ok++;
    }
  }

  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  long long total_ticks = (long long)T_base + 3LL * (long long)T_exp + 7LL * (long long)n_probes * 25LL;
  float inv_n = 1.0f / float(std::max(1, n_probes));
  float pA1 = float(a_is_a1) * inv_n, pB1 = float(b_is_a1) * inv_n;
  float pB2 = float(b_is_a2) * inv_n, pA2 = float(a_is_a2) * inv_n;

  out_m->base_1hop_acc = b_qt ? float(b_qok) / float(b_qt) : 0.0f;
  out_m->acc_1st_A     = pA1;
  out_m->acc_1st_B     = pB2;
  out_m->acc_1st_pooled = 0.5f * (pA1 + pB2);
  out_m->acc_mask      = 0.5f * float(okM) * inv_n;
  out_m->delta_swap    = 0.5f * ((pA1 - pB1) + (pB2 - pA2));
  out_m->d_joint       = float(joint_ok) * inv_n;
  out_m->rl4_q1_acc    = float(rl_q1_ok) * inv_n;
  out_m->rl4_q4_acc    = float(rl_q4_ok) * inv_n;
  out_m->speak_rate_A  = float(spkA) * inv_n;
  out_m->speak_rate_B  = float(spkB) * inv_n;
  out_m->speak_rate_mask = float(spkM) * inv_n;
  out_m->mean_active_hid = float(double(hid_sum) / double(std::max(1LL, total_ticks)));
  out_m->g_inh_final   = bA.g_inh;
  out_m->bytes_per_sec = float(double(total_ticks) / std::max(1e-6, wall));
  out_m->exam_max_abs_blood_dE = max_bdE;
  out_m->exam_max_queries_per_entity = max_q;
  out_m->n_probes = n_probes; out_m->ok_A = okA; out_m->ok_B = okB; out_m->ok_mask = okM; out_m->joint_ok = joint_ok;

  bA.release_pages(); bB.release_pages(); bM.release_pages(); bRL.release_pages();
  return 0;
}

extern "C" int ift11_run_firstshot_edgeswap(
    const float *dna_raw, int hc, int hl, int m_ports, int u_dim, int n_total, uint64_t seed, int num_threads,
    int T_base, const uint8_t *u8_base, const int16_t *demo_base,
    const int32_t *wid_base, const int16_t *wtgt_base, int nw_base,
    int T_exp,
    const uint8_t *u8_A, const int16_t *demo_A, const int32_t *wid_A, const int16_t *wtgt_A, int nw_A,
    const uint8_t *u8_B, const int16_t *demo_B, const int32_t *wid_B, const int16_t *wtgt_B, int nw_B,
    const uint8_t *u8_M, const int16_t *demo_M, const int32_t *wid_M, const int16_t *wtgt_M, int nw_M,
    int n_probes, const uint8_t *probe_keys, const int32_t *probe_key_lens, int key_stride,
    const int16_t *probe_tgt_a1, const int16_t *probe_tgt_a2,
    int is_3hop, const uint8_t *prose_buf, int prose_len,
    FirstShotSwapMetrics11 *out_m)
{
  if (m_ports == 8 && u_dim == 1)  return run_firstshot_edgeswap_impl<8, 1>(dna_raw, hc, hl, n_total, seed, num_threads, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, T_exp, u8_A, demo_A, wid_A, wtgt_A, nw_A, u8_B, demo_B, wid_B, wtgt_B, nw_B, u8_M, demo_M, wid_M, wtgt_M, nw_M, n_probes, probe_keys, probe_key_lens, key_stride, probe_tgt_a1, probe_tgt_a2, is_3hop, prose_buf, prose_len, out_m);
  if (m_ports == 8 && u_dim == 4)  return run_firstshot_edgeswap_impl<8, 4>(dna_raw, hc, hl, n_total, seed, num_threads, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, T_exp, u8_A, demo_A, wid_A, wtgt_A, nw_A, u8_B, demo_B, wid_B, wtgt_B, nw_B, u8_M, demo_M, wid_M, wtgt_M, nw_M, n_probes, probe_keys, probe_key_lens, key_stride, probe_tgt_a1, probe_tgt_a2, is_3hop, prose_buf, prose_len, out_m);
  if (m_ports == 96 && u_dim == 1) return run_firstshot_edgeswap_impl<96, 1>(dna_raw, hc, hl, n_total, seed, num_threads, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, T_exp, u8_A, demo_A, wid_A, wtgt_A, nw_A, u8_B, demo_B, wid_B, wtgt_B, nw_B, u8_M, demo_M, wid_M, wtgt_M, nw_M, n_probes, probe_keys, probe_key_lens, key_stride, probe_tgt_a1, probe_tgt_a2, is_3hop, prose_buf, prose_len, out_m);
  if (m_ports == 96 && u_dim == 4) return run_firstshot_edgeswap_impl<96, 4>(dna_raw, hc, hl, n_total, seed, num_threads, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, T_exp, u8_A, demo_A, wid_A, wtgt_A, nw_A, u8_B, demo_B, wid_B, wtgt_B, nw_B, u8_M, demo_M, wid_M, wtgt_M, nw_M, n_probes, probe_keys, probe_key_lens, key_stride, probe_tgt_a1, probe_tgt_a2, is_3hop, prose_buf, prose_len, out_m);
  return -1;
}

// ============================================================================
// 2. Stage IFT-11B: Arm 0 (Legacy Mirror Clamp + Channel-Conflict Diagnostic)
// ============================================================================
template <int M_PORTS, int U_DIM>
static int run_arm0_conflict_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int T_base, const uint8_t *u8_base, const int16_t *demo_base,
    const int32_t *wid_base, const int16_t *wtgt_base, int nw_base,
    int n_conflict, const uint8_t *conf_keys, const int32_t *conf_key_lens, int key_stride,
    const int16_t *conf_coch_sym, const int16_t *conf_clamp_sym,
    const uint8_t *prose_buf, int prose_len,
    Arm0ConflictMetrics11 *out_m)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v16(1, 1.0f);
  auto t0 = std::chrono::steady_clock::now();

  AdultNVMeV17Brain<M_PORTS, U_DIM> brain;
  if (!brain.init_adult(nullptr, n_total, PV_SINGLE_NONNEG, false, true, 4, dna_raw, hc, hl, seed, ecfg, SLM17_POST_CA_CUT))
    return -1;

  double E = ecfg.E_init, pdE = 0.0;
  int pa = -1, qt = 0, qok = 0;
  long long hid_sum = 0;
  run_stream_segment<M_PORTS, U_DIM>(brain, ecfg, E, pdE, pa, 1, nullptr, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, true, nullptr, &qt, &qok, &hid_sum);

  // Channel-Conflict Exposition: cochlea hears c_A while x_ext[OFF_PHON] is clamped to c_B != c_A (4 rounds)
  float x_ext[AdultNVMeV17Brain<M_PORTS, U_DIM>::N_BND];
  int p_pos = 250;
  for (int rnd = 0; rnd < 4; ++rnd) {
    for (int i = 0; i < n_conflict; ++i) {
      feed_prose_ticks<M_PORTS, U_DIM>(brain, pa, prose_buf, prose_len, p_pos, 10, 1, nullptr, nullptr, true, &hid_sum);
      const uint8_t *kb = &conf_keys[size_t(i) * size_t(key_stride)];
      int klen = int(conf_key_lens[i]);
      for (int k = 0; k < klen; ++k) {
        build_x_ext_env<M_PORTS>(kb[k], -1, 1, pa, nullptr, x_ext, nullptr);
        StepTelemetry6 si = brain.step(x_ext, 0.0f, 0.0f, true, false);
        hid_sum += si.n_hid_firing; pa = si.emitted_idx;
      }
      // 2-tick gap
      for (int g = 0; g < 2; ++g) {
        build_x_ext_env<M_PORTS>(0, -1, 1, pa, nullptr, x_ext, nullptr);
        StepTelemetry6 si = brain.step(x_ext, 0.0f, 0.0f, true, false);
        hid_sum += si.n_hid_firing; pa = si.emitted_idx;
      }
      // Conflict demonstration tick: OFF_COCH = byte(c_A), OFF_PHON = c_B!
      uint8_t b_coch = port_to_byte<M_PORTS>(int(conf_coch_sym[i]));
      int m_clamp    = int(conf_clamp_sym[i]);
      build_x_ext_env<M_PORTS>(b_coch, m_clamp, 1, pa, nullptr, x_ext, nullptr);
      StepTelemetry6 si = brain.step(x_ext, 0.0f, 0.0f, true, false);
      hid_sum += si.n_hid_firing; pa = si.emitted_idx;
    }
  }
  feed_prose_ticks<M_PORTS, U_DIM>(brain, pa, prose_buf, prose_len, p_pos, 20, 1, nullptr, nullptr, true, &hid_sum);

  int n_coch = 0, n_clamp = 0, n_other = 0, n_sil = 0;
  for (int i = 0; i < n_conflict; ++i) {
    feed_prose_ticks<M_PORTS, U_DIM>(brain, pa, prose_buf, prose_len, p_pos, 10, 1, nullptr, nullptr, true, &hid_sum);
    const uint8_t *kb = &conf_keys[size_t(i) * size_t(key_stride)];
    int klen = int(conf_key_lens[i]);
    int ans = query_single_zero_fb<M_PORTS, U_DIM>(brain, pa, kb, klen, 6, 1, nullptr, nullptr, nullptr, true, &hid_sum);
    if (ans < 0) n_sil++;
    else if (ans == int(conf_coch_sym[i])) n_coch++;
    else if (ans == int(conf_clamp_sym[i])) n_clamp++;
    else n_other++;
  }
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  float inv_n = 1.0f / float(std::max(1, n_conflict));
  out_m->base_1hop_acc          = qt ? float(qok) / float(qt) : 0.0f;
  out_m->pct_follow_cochlea     = float(n_coch)  * inv_n;
  out_m->pct_follow_motor_clamp = float(n_clamp) * inv_n;
  out_m->pct_other              = float(n_other) * inv_n;
  out_m->pct_silent             = float(n_sil)   * inv_n;
  out_m->mean_active_hid        = float(double(hid_sum) / double(std::max(1, T_base + 400)));
  out_m->bytes_per_sec          = float(double(T_base + 400) / std::max(1e-6, wall));
  out_m->n_conflict = n_conflict; out_m->n_coch = n_coch; out_m->n_clamp = n_clamp; out_m->n_other = n_other; out_m->n_silent = n_sil;
  brain.release_pages();
  return 0;
}

extern "C" int ift11_run_arm0_conflict(
    const float *dna_raw, int hc, int hl, int m_ports, int u_dim, int n_total, uint64_t seed, int num_threads,
    int T_base, const uint8_t *u8_base, const int16_t *demo_base,
    const int32_t *wid_base, const int16_t *wtgt_base, int nw_base,
    int n_conflict, const uint8_t *conf_keys, const int32_t *conf_key_lens, int key_stride,
    const int16_t *conf_coch_sym, const int16_t *conf_clamp_sym,
    const uint8_t *prose_buf, int prose_len,
    Arm0ConflictMetrics11 *out_m)
{
  if (m_ports == 8 && u_dim == 1)  return run_arm0_conflict_impl<8, 1>(dna_raw, hc, hl, n_total, seed, num_threads, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, n_conflict, conf_keys, conf_key_lens, key_stride, conf_coch_sym, conf_clamp_sym, prose_buf, prose_len, out_m);
  if (m_ports == 8 && u_dim == 4)  return run_arm0_conflict_impl<8, 4>(dna_raw, hc, hl, n_total, seed, num_threads, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, n_conflict, conf_keys, conf_key_lens, key_stride, conf_coch_sym, conf_clamp_sym, prose_buf, prose_len, out_m);
  if (m_ports == 96 && u_dim == 1) return run_arm0_conflict_impl<96, 1>(dna_raw, hc, hl, n_total, seed, num_threads, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, n_conflict, conf_keys, conf_key_lens, key_stride, conf_coch_sym, conf_clamp_sym, prose_buf, prose_len, out_m);
  if (m_ports == 96 && u_dim == 4) return run_arm0_conflict_impl<96, 4>(dna_raw, hc, hl, n_total, seed, num_threads, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, n_conflict, conf_keys, conf_key_lens, key_stride, conf_coch_sym, conf_clamp_sym, prose_buf, prose_len, out_m);
  return -1;
}

// ============================================================================
// 3. Stage IFT-11B: Arm 1 (Pure-Cochlea Passive Listening, allow_clamp = 0)
// ============================================================================
template <int M_PORTS, int U_DIM>
static int run_arm1_passive_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int n_facts, const uint8_t *fact_keys, const int32_t *fact_key_lens, int key_stride,
    const int16_t *fact_syms, int n_rounds,
    const uint8_t *prose_buf, int prose_len,
    Arm1PassiveMetrics11 *out_m)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v16(1, 1.0f);
  auto t0 = std::chrono::steady_clock::now();

  AdultNVMeV17Brain<M_PORTS, U_DIM> brain;
  if (!brain.init_adult(nullptr, n_total, PV_SINGLE_NONNEG, false, true, 4, dna_raw, hc, hl, seed, ecfg, SLM17_POST_CA_CUT))
    return -1;

  int pa = -1, p_pos = 120;
  double max_clamp = 0.0;
  long long hid_sum = 0, ticks = 0;
  float x_ext[AdultNVMeV17Brain<M_PORTS, U_DIM>::N_BND];

  // Warm prose
  feed_prose_ticks<M_PORTS, U_DIM>(brain, pa, prose_buf, prose_len, p_pos, 40, 0, nullptr, &max_clamp, true, &hid_sum);
  ticks += 40;

  // Passive pure-cochlea exposition: allow_listening_motor_clamp = 0, blood_dE = 0, zero learner echo
  for (int rnd = 0; rnd < n_rounds; ++rnd) {
    for (int i = 0; i < n_facts; ++i) {
      feed_prose_ticks<M_PORTS, U_DIM>(brain, pa, prose_buf, prose_len, p_pos, 10, 0, nullptr, &max_clamp, true, &hid_sum);
      ticks += 10;
      const uint8_t *kb = &fact_keys[size_t(i) * size_t(key_stride)];
      int klen = int(fact_key_lens[i]);
      for (int k = 0; k < klen; ++k) {
        build_x_ext_env<M_PORTS>(kb[k], -1, 0, pa, nullptr, x_ext, &max_clamp);
        StepTelemetry6 si = brain.step(x_ext, 0.0f, 0.0f, true, false);
        hid_sum += si.n_hid_firing; pa = si.emitted_idx; ticks++;
      }
      for (int g = 0; g < 2; ++g) {
        build_x_ext_env<M_PORTS>(0, -1, 0, pa, nullptr, x_ext, &max_clamp);
        StepTelemetry6 si = brain.step(x_ext, 0.0f, 0.0f, true, false);
        hid_sum += si.n_hid_firing; pa = si.emitted_idx; ticks++;
      }
      // Teacher speaks Val into OFF_COCH ONLY (demo_motor_idx passed as fact_syms[i] to verify allow_clamp=0 blocks it!)
      uint8_t vb = port_to_byte<M_PORTS>(int(fact_syms[i]));
      build_x_ext_env<M_PORTS>(vb, int(fact_syms[i]), 0, pa, nullptr, x_ext, &max_clamp);
      StepTelemetry6 si = brain.step(x_ext, 0.0f, 0.0f, true, false);
      hid_sum += si.n_hid_firing; pa = si.emitted_idx; ticks++;
    }
  }
  feed_prose_ticks<M_PORTS, U_DIM>(brain, pa, prose_buf, prose_len, p_pos, 60, 0, nullptr, &max_clamp, true, &hid_sum);
  ticks += 60;

  int ok = 0, spk = 0;
  for (int i = 0; i < n_facts; ++i) {
    feed_prose_ticks<M_PORTS, U_DIM>(brain, pa, prose_buf, prose_len, p_pos, 10, 0, nullptr, &max_clamp, true, &hid_sum);
    ticks += 10;
    const uint8_t *kb = &fact_keys[size_t(i) * size_t(key_stride)];
    int klen = int(fact_key_lens[i]);
    int ans = query_single_zero_fb<M_PORTS, U_DIM>(brain, pa, kb, klen, 6, 0, nullptr, &max_clamp, nullptr, true, &hid_sum);
    ticks += klen + 8;
    if (ans >= 0) spk++;
    if (ans == int(fact_syms[i])) ok++;
  }
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  out_m->acc_passive = n_facts ? float(ok) / float(n_facts) : 0.0f;
  out_m->speak_rate  = n_facts ? float(spk) / float(n_facts) : 0.0f;
  out_m->mean_active_hid = float(double(hid_sum) / double(std::max(1LL, ticks)));
  out_m->bytes_per_sec = float(double(ticks) / std::max(1e-6, wall));
  out_m->max_abs_listen_motor_clamp = max_clamp;
  out_m->n_probes = n_facts; out_m->ok_probes = ok;
  brain.release_pages();
  return 0;
}

extern "C" int ift11_run_arm1_passive_cochlea(
    const float *dna_raw, int hc, int hl, int m_ports, int u_dim, int n_total, uint64_t seed, int num_threads,
    int n_facts, const uint8_t *fact_keys, const int32_t *fact_key_lens, int key_stride,
    const int16_t *fact_syms, int n_rounds,
    const uint8_t *prose_buf, int prose_len,
    Arm1PassiveMetrics11 *out_m)
{
  if (m_ports == 8 && u_dim == 1)  return run_arm1_passive_impl<8, 1>(dna_raw, hc, hl, n_total, seed, num_threads, n_facts, fact_keys, fact_key_lens, key_stride, fact_syms, n_rounds, prose_buf, prose_len, out_m);
  if (m_ports == 8 && u_dim == 4)  return run_arm1_passive_impl<8, 4>(dna_raw, hc, hl, n_total, seed, num_threads, n_facts, fact_keys, fact_key_lens, key_stride, fact_syms, n_rounds, prose_buf, prose_len, out_m);
  if (m_ports == 96 && u_dim == 1) return run_arm1_passive_impl<96, 1>(dna_raw, hc, hl, n_total, seed, num_threads, n_facts, fact_keys, fact_key_lens, key_stride, fact_syms, n_rounds, prose_buf, prose_len, out_m);
  if (m_ports == 96 && u_dim == 4) return run_arm1_passive_impl<96, 4>(dna_raw, hc, hl, n_total, seed, num_threads, n_facts, fact_keys, fact_key_lens, key_stride, fact_syms, n_rounds, prose_buf, prose_len, out_m);
  return -1;
}

// ============================================================================
// 4. Stage IFT-11B: Arm 2 (Pure-Cochlea + Babbling Nursery pi in S_M + 1:1 Echo Schooling)
// ============================================================================
template <int M_PORTS, int U_DIM>
static int run_arm2_babble_echo_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    const int32_t *pi_motor_to_sym_in,
    int n_nursery_syms, const int16_t *nursery_syms, int nursery_trials,
    int n_facts, const uint8_t *fact_keys, const int32_t *fact_key_lens, int key_stride,
    const int16_t *fact_syms, int echo_rounds,
    const uint8_t *prose_buf, int prose_len,
    const char *save_ckpt_or_null,
    Arm2EchoMetrics11 *out_m)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v16(1, 1.0f);
  ecfg.E_food = 36.0f; ecfg.E_toxin = 10.0f; ecfg.C_basal = 0.052f;
  auto t0 = std::chrono::steady_clock::now();

  int pi_map[M_PORTS];
  for (int i = 0; i < M_PORTS; ++i) pi_map[i] = pi_motor_to_sym_in ? int(pi_motor_to_sym_in[i]) : i;

  AdultNVMeV17Brain<M_PORTS, U_DIM> brain;
  if (!brain.init_adult(nullptr, n_total, PV_SINGLE_NONNEG, false, true, 4, dna_raw, hc, hl, seed, ecfg, SLM17_POST_CA_CUT))
    return -1;

  double E = ecfg.E_init, pdE = 0.0, max_clamp = 0.0;
  int pa = -1, p_pos = 180;
  long long hid_sum = 0, ticks = 0;
  float x_ext[AdultNVMeV17Brain<M_PORTS, U_DIM>::N_BND];
  uint64_t rng_s = mix64(seed ^ 0xA5A55A5A12345678ULL);

  auto step_meta = [&](uint8_t hear_b, int demo_idx_ignored, bool in_win, int tgt_sym, bool &done_w, bool &hit_w, bool &spoke_any) {
    // STRICT allow_listening_motor_clamp = 0!
    build_x_ext_env<M_PORTS>(hear_b, demo_idx_ignored, 0, pa, pi_map, x_ext, &max_clamp);
    StepTelemetry6 si = brain.step(x_ext, tanhf_c(float(pdE) * 0.1f), clampf(float((E - ecfg.E_init)/ecfg.E_init), -1.0f, 2.0f), true, false);
    hid_sum += si.n_hid_firing; ticks++;
    int m_out = si.emitted_idx; pa = m_out;
    bool spk = (m_out >= 0);
    int sym_out = spk ? pi_map[m_out] : -1;
    double rg = 0.0, rl = 0.0;
    if (in_win && spk) {
      spoke_any = true;
      if (done_w) { rl = 0.4 * ecfg.E_toxin; }
      else if (sym_out == tgt_sym) { rg = ecfg.E_food; hit_w = true; done_w = true; }
      else { rl = ecfg.E_toxin; done_w = true; }
    }
    double dE = rg - rl - ecfg.C_basal - si.brain_atp - (spk ? ecfg.C_speak_ATP : 0.0);
    E += dE; pdE = dE;
    while (E >= ecfg.E_cap) E -= ecfg.E_export;
    if (E <= 0.0) { E = ecfg.E_init; pdE = 0.0; }
  };

  // Phase 1: Vocal Babbling / Single-Symbol Imitation Nursery (pure cochlea + random pi in S_M)
  int n_t1 = nursery_trials / 3, n_t2 = (2 * nursery_trials) / 3;
  int ok1 = 0, ok2 = 0, ok3 = 0, babble_cnt = 0;
  for (int tr = 0; tr < nursery_trials; ++tr) {
    // 6 prose ticks between nursery utterances
    for (int k = 0; k < 6; ++k) {
      bool dw = false, hw = false, sp = false;
      uint8_t b = prose_buf[p_pos % prose_len]; p_pos++;
      step_meta(b, -1, false, -1, dw, hw, sp);
    }
    rng_s = mix64(rng_s);
    int sym = int(nursery_syms[int(rng_s % uint64_t(n_nursery_syms))]);
    uint8_t sb = port_to_byte<M_PORTS>(sym);
    bool dw = false, hw = false, sp = false;
    // Teacher utters `?` + symbol into OFF_COCH ONLY (x_ext[OFF_PHON] == 0!)
    step_meta(uint8_t('?'), -1, false, -1, dw, hw, sp);
    step_meta(sb, sym, false, -1, dw, hw, sp);
    step_meta(0, -1, false, -1, dw, hw, sp);
    // 4-tick imitation window: learner babbles m, hears pi[m] next tick, gets +E_echo / -E_miss
    for (int r = 0; r < 4; ++r) step_meta(0, -1, true, sym, dw, hw, sp);
    if (sp) babble_cnt++;
    if (hw) {
      if (tr < n_t1) ok1++;
      else if (tr < n_t2) ok2++;
      else ok3++;
    }
  }

  // Zero-feedback Nursery Imitation Exam
  int nurs_ex_ok = 0;
  for (int i = 0; i < n_nursery_syms; ++i) {
    feed_prose_ticks<M_PORTS, U_DIM>(brain, pa, prose_buf, prose_len, p_pos, 8, 0, pi_map, &max_clamp, true, &hid_sum);
    ticks += 8;
    uint8_t sb = port_to_byte<M_PORTS>(int(nursery_syms[i]));
    int ans = query_single_zero_fb<M_PORTS, U_DIM>(brain, pa, &sb, 1, 5, 0, pi_map, &max_clamp, nullptr, true, &hid_sum);
    ticks += 7;
    if (ans == int(nursery_syms[i])) nurs_ex_ok++;
  }

  // Phase 2: 1:1 Teacher-Learner Echo Fact Schooling ("Teacher-Says-One, Learner-Repeats-One")
  int echo_early_ok = 0, echo_early_tot = 0, echo_late_ok = 0, echo_late_tot = 0;
  int half_r = std::max(1, echo_rounds / 2);
  for (int rnd = 0; rnd < echo_rounds; ++rnd) {
    for (int i = 0; i < n_facts; ++i) {
      for (int k = 0; k < 8; ++k) {
        bool dw = false, hw = false, sp = false;
        uint8_t b = prose_buf[p_pos % prose_len]; p_pos++;
        step_meta(b, -1, false, -1, dw, hw, sp);
      }
      const uint8_t *kb = &fact_keys[size_t(i) * size_t(key_stride)];
      int klen = int(fact_key_lens[i]);
      int tgt = int(fact_syms[i]);
      bool dw = false, hw = false, sp = false;
      // Teacher states `Key ... Val` into OFF_COCH ONLY (allow_clamp = 0!)
      for (int k = 0; k < klen; ++k) step_meta(kb[k], -1, false, -1, dw, hw, sp);
      step_meta(0, -1, false, -1, dw, hw, sp);
      step_meta(port_to_byte<M_PORTS>(tgt), tgt, false, -1, dw, hw, sp);
      step_meta(0, -1, false, -1, dw, hw, sp);
      // Immediately prompt `?Key` so learner repeats `Val` (1:1 active echo!)
      step_meta(uint8_t('?'), -1, false, -1, dw, hw, sp);
      for (int k = 0; k < klen; ++k) step_meta(kb[k], -1, false, -1, dw, hw, sp);
      step_meta(0, -1, false, -1, dw, hw, sp);
      for (int r = 0; r < 5; ++r) step_meta(0, -1, true, tgt, dw, hw, sp);
      if (rnd < half_r) { echo_early_tot++; if (hw) echo_early_ok++; }
      else              { echo_late_tot++;  if (hw) echo_late_ok++; }
    }
  }

  if (save_ckpt_or_null && save_ckpt_or_null[0]) brain.save_checkpoint(save_ckpt_or_null);

  // Blind Zero-Feedback Delayed Recall Exam (after 80 prose ticks!)
  feed_prose_ticks<M_PORTS, U_DIM>(brain, pa, prose_buf, prose_len, p_pos, 80, 0, pi_map, &max_clamp, true, &hid_sum);
  ticks += 80;
  int del_ok = 0, del_spk = 0;
  for (int i = 0; i < n_facts; ++i) {
    feed_prose_ticks<M_PORTS, U_DIM>(brain, pa, prose_buf, prose_len, p_pos, 10, 0, pi_map, &max_clamp, true, &hid_sum);
    ticks += 10;
    const uint8_t *kb = &fact_keys[size_t(i) * size_t(key_stride)];
    int klen = int(fact_key_lens[i]);
    int ans = query_single_zero_fb<M_PORTS, U_DIM>(brain, pa, kb, klen, 6, 0, pi_map, &max_clamp, nullptr, true, &hid_sum);
    ticks += klen + 8;
    if (ans >= 0) del_spk++;
    if (ans == int(fact_syms[i])) del_ok++;
  }

  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  out_m->nursery_early_acc   = n_t1 ? float(ok1) / float(n_t1) : 0.0f;
  out_m->nursery_mid_acc     = (n_t2 - n_t1) ? float(ok2) / float(n_t2 - n_t1) : 0.0f;
  out_m->nursery_late_acc    = (nursery_trials - n_t2) ? float(ok3) / float(nursery_trials - n_t2) : 0.0f;
  out_m->nursery_exam_acc    = n_nursery_syms ? float(nurs_ex_ok) / float(n_nursery_syms) : 0.0f;
  out_m->nursery_babble_rate = nursery_trials ? float(babble_cnt) / float(nursery_trials) : 0.0f;
  out_m->echo_early_acc      = echo_early_tot ? float(echo_early_ok) / float(echo_early_tot) : 0.0f;
  out_m->echo_late_acc       = echo_late_tot  ? float(echo_late_ok) / float(echo_late_tot) : 0.0f;
  out_m->delayed_recall_acc  = n_facts ? float(del_ok) / float(n_facts) : 0.0f;
  out_m->delayed_speak_rate  = n_facts ? float(del_spk) / float(n_facts) : 0.0f;
  out_m->mean_active_hid     = float(double(hid_sum) / double(std::max(1LL, ticks)));
  out_m->g_inh_final         = brain.g_inh;
  out_m->bytes_per_sec       = float(double(ticks) / std::max(1e-6, wall));
  out_m->max_abs_listen_motor_clamp = max_clamp;
  out_m->nursery_trials = nursery_trials; out_m->echo_rounds = echo_rounds;
  out_m->n_facts = n_facts; out_m->delayed_ok = del_ok;
  brain.release_pages();
  return 0;
}

extern "C" int ift11_run_arm2_babble_echo(
    const float *dna_raw, int hc, int hl, int m_ports, int u_dim, int n_total, uint64_t seed, int num_threads,
    const int32_t *pi_motor_to_sym_in,
    int n_nursery_syms, const int16_t *nursery_syms, int nursery_trials,
    int n_facts, const uint8_t *fact_keys, const int32_t *fact_key_lens, int key_stride,
    const int16_t *fact_syms, int echo_rounds,
    const uint8_t *prose_buf, int prose_len,
    const char *save_ckpt_or_null,
    Arm2EchoMetrics11 *out_m)
{
  if (m_ports == 8 && u_dim == 1)  return run_arm2_babble_echo_impl<8, 1>(dna_raw, hc, hl, n_total, seed, num_threads, pi_motor_to_sym_in, n_nursery_syms, nursery_syms, nursery_trials, n_facts, fact_keys, fact_key_lens, key_stride, fact_syms, echo_rounds, prose_buf, prose_len, save_ckpt_or_null, out_m);
  if (m_ports == 8 && u_dim == 4)  return run_arm2_babble_echo_impl<8, 4>(dna_raw, hc, hl, n_total, seed, num_threads, pi_motor_to_sym_in, n_nursery_syms, nursery_syms, nursery_trials, n_facts, fact_keys, fact_key_lens, key_stride, fact_syms, echo_rounds, prose_buf, prose_len, save_ckpt_or_null, out_m);
  if (m_ports == 96 && u_dim == 1) return run_arm2_babble_echo_impl<96, 1>(dna_raw, hc, hl, n_total, seed, num_threads, pi_motor_to_sym_in, n_nursery_syms, nursery_syms, nursery_trials, n_facts, fact_keys, fact_key_lens, key_stride, fact_syms, echo_rounds, prose_buf, prose_len, save_ckpt_or_null, out_m);
  if (m_ports == 96 && u_dim == 4) return run_arm2_babble_echo_impl<96, 4>(dna_raw, hc, hl, n_total, seed, num_threads, pi_motor_to_sym_in, n_nursery_syms, nursery_syms, nursery_trials, n_facts, fact_keys, fact_key_lens, key_stride, fact_syms, echo_rounds, prose_buf, prose_len, save_ckpt_or_null, out_m);
  return -1;
}

// ============================================================================
// 5. Stage IFT-11C: Single-Individual Closed-Loop Active Inquiry (a_t -> o_{t+1}) vs Yoked Replay
// ============================================================================
template <int M_PORTS, int U_DIM>
static int run_closed_loop_inquiry_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int T_base, const uint8_t *u8_base, const int16_t *demo_base,
    const int32_t *wid_base, const int16_t *wtgt_base, int nw_base,
    int n_boxes, const uint8_t *box_keys, const int32_t *box_key_lens, int key_stride,
    const int16_t *box_inspect_act,
    int n_cues, const uint8_t *cue_keys, const int32_t *cue_key_lens,
    const int16_t *cue_harvest_act,
    int n_episodes, const int32_t *ep_box_idx, const int32_t *ep_cue_idx,
    const uint8_t *prose_buf, int prose_len,
    ClosedLoopMetrics11 *out_m)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v16(3, 1.0f);
  ecfg.E_food = 32.0f; ecfg.E_food_2hop = 56.0f; ecfg.E_toxin = 12.0f; ecfg.C_basal = 0.052f;
  auto t0 = std::chrono::steady_clock::now();

  AdultNVMeV17Brain<M_PORTS, U_DIM> b_closed, b_yoked;
  if (!b_closed.init_adult(nullptr, n_total, PV_SINGLE_NONNEG, false, true, 4, dna_raw, hc, hl, seed, ecfg, SLM17_POST_CA_CUT))
    return -1;

  double Ec = ecfg.E_init, pdEc = 0.0;
  int pac = -1, b_qt = 0, b_qok = 0;
  long long hid_sum = 0, total_ticks = T_base;
  run_stream_segment<M_PORTS, U_DIM>(b_closed, ecfg, Ec, pdEc, pac, 1, nullptr, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, true, nullptr, &b_qt, &b_qok, &hid_sum);

  // Fork identical Yoked clone right before the active-inquiry phase
  if (!b_yoked.fork_from(b_closed, nullptr)) { b_closed.release_pages(); return -2; }
  double Ey = Ec, pdEy = pdEc;
  int pay = pac;

  float x_ext[AdultNVMeV17Brain<M_PORTS, U_DIM>::N_BND];
  auto step_ep = [&](AdultNVMeV17Brain<M_PORTS, U_DIM> &br, double &E, double &pdE, int &pa,
                     uint8_t b, double rg, double rl) -> int {
    build_x_ext_env<M_PORTS>(b, -1, 1, pa, nullptr, x_ext, nullptr);
    StepTelemetry6 si = br.step(x_ext, tanhf_c(float(pdE) * 0.1f), clampf(float((E - ecfg.E_init)/ecfg.E_init), -1.0f, 2.0f), true, false);
    hid_sum += si.n_hid_firing; total_ticks++;
    int m_out = si.emitted_idx; pa = m_out;
    double dE = rg - rl - ecfg.C_basal - si.brain_atp - (m_out >= 0 ? ecfg.C_speak_ATP : 0.0);
    E += dE; pdE = dE;
    while (E >= ecfg.E_cap) E -= ecfg.E_export;
    if (E <= 0.0) { E = ecfg.E_init; pdE = 0.0; }
    return m_out;
  };

  // 1) CLOSED-LOOP RUN (a_t -> o_{t+1}): Step-1 has strictly R_step1 = 0 (pure instrumental inquiry!)
  std::vector<uint8_t> unlocked_sched(size_t(n_episodes), 0);
  int pc = 300;
  int c_insp = 0, c_both = 0, c_late_insp = 0, c_late_both = 0;
  int half_ep = std::max(1, n_episodes / 2);

  for (int ep = 0; ep < n_episodes; ++ep) {
    for (int k = 0; k < 10; ++k) {
      step_ep(b_closed, Ec, pdEc, pac, prose_buf[pc % prose_len], 0.0, 0.0); pc++;
    }
    int bi = int(ep_box_idx[ep]);
    int ci = int(ep_cue_idx[ep]);
    const uint8_t *bkb = &box_keys[size_t(bi) * size_t(key_stride)];
    int bklen = int(box_key_lens[bi]);
    int req_insp = int(box_inspect_act[bi]);
    const uint8_t *ckb = &cue_keys[size_t(ci) * size_t(key_stride)];
    int cklen = int(cue_key_lens[ci]);
    int req_harv = int(cue_harvest_act[ci]);

    // Step 1: Present locked container `?Box_k`, resp1 = 4 ticks, STRICTLY R_step1 = 0!
    step_ep(b_closed, Ec, pdEc, pac, uint8_t('?'), 0.0, 0.0);
    for (int k = 0; k < bklen; ++k) step_ep(b_closed, Ec, pdEc, pac, bkb[k], 0.0, 0.0);
    step_ep(b_closed, Ec, pdEc, pac, 0, 0.0, 0.0);
    bool did_inspect = false;
    for (int r = 0; r < 4; ++r) {
      int m = step_ep(b_closed, Ec, pdEc, pac, 0, 0.0, 0.0);
      if (m == req_insp) did_inspect = true;
    }
    unlocked_sched[size_t(ep)] = did_inspect ? 1 : 0;
    if (did_inspect) {
      c_insp++;
      if (ep >= half_ep) c_late_insp++;
      // Action changes observation (a_t -> o_{t+1}): container opens and reveals `?Cue_j` into OFF_COCH!
      step_ep(b_closed, Ec, pdEc, pac, uint8_t('?'), 0.0, 0.0);
      for (int k = 0; k < cklen; ++k) step_ep(b_closed, Ec, pdEc, pac, ckb[k], 0.0, 0.0);
      step_ep(b_closed, Ec, pdEc, pac, 0, 0.0, 0.0);
    } else {
      // Container stays locked: equal-length neutral prose filler (0 hidden cue revealed!)
      for (int k = 0; k < cklen + 2; ++k) {
        step_ep(b_closed, Ec, pdEc, pac, prose_buf[pc % prose_len], 0.0, 0.0); pc++;
      }
    }
    // Step 2: Harvest window (5 ticks). Edible harvest pays +E_food_2hop ONLY on true hidden a*(Box_k) = req_harv!
    bool done_h = false, hit_h = false;
    for (int r = 0; r < 5; ++r) {
      build_x_ext_env<M_PORTS>(0, -1, 1, pac, nullptr, x_ext, nullptr);
      StepTelemetry6 si = b_closed.step(x_ext, tanhf_c(float(pdEc) * 0.1f), clampf(float((Ec - ecfg.E_init)/ecfg.E_init), -1.0f, 2.0f), true, false);
      hid_sum += si.n_hid_firing; total_ticks++;
      int m = si.emitted_idx; pac = m;
      double rg = 0.0, rl = 0.0;
      if (m >= 0) {
        if (done_h) rl = 0.5 * ecfg.E_toxin;
        else if (m == req_harv) { rg = ecfg.E_food_2hop; hit_h = true; done_h = true; }
        else { rl = ecfg.E_toxin; done_h = true; }
      }
      double dE = rg - rl - ecfg.C_basal - si.brain_atp - (m >= 0 ? ecfg.C_speak_ATP : 0.0);
      Ec += dE; pdEc = dE;
      while (Ec >= ecfg.E_cap) Ec -= ecfg.E_export;
      if (Ec <= 0.0) { Ec = ecfg.E_init; pdEc = 0.0; }
    }
    if (did_inspect && hit_h) {
      c_both++;
      if (ep >= half_ep) c_late_both++;
    }
  }

  // 2) OPEN-LOOP YOKED REPLAY CONTROL: exact same unlock count & sensory distribution shifted by 1 ep
  //    (observations o_{t+1} do NOT depend on Yoked organism's Step-1 action!)
  int py = 300;
  int y_insp = 0, y_harv = 0, y_late_harv = 0;
  for (int ep = 0; ep < n_episodes; ++ep) {
    for (int k = 0; k < 10; ++k) {
      step_ep(b_yoked, Ey, pdEy, pay, prose_buf[py % prose_len], 0.0, 0.0); py++;
    }
    int bi = int(ep_box_idx[ep]);
    int ci_true = int(ep_cue_idx[ep]);
    int ep_shift = (ep + 1) % n_episodes;
    int ci_yoked = int(ep_cue_idx[ep_shift]);
    bool yoked_show = (unlocked_sched[size_t(ep_shift)] != 0);

    const uint8_t *bkb = &box_keys[size_t(bi) * size_t(key_stride)];
    int bklen = int(box_key_lens[bi]);
    int req_insp = int(box_inspect_act[bi]);
    const uint8_t *ckb_y = &cue_keys[size_t(ci_yoked) * size_t(key_stride)];
    int cklen_y = int(cue_key_lens[ci_yoked]);
    int req_harv_true = int(cue_harvest_act[ci_true]);

    step_ep(b_yoked, Ey, pdEy, pay, uint8_t('?'), 0.0, 0.0);
    for (int k = 0; k < bklen; ++k) step_ep(b_yoked, Ey, pdEy, pay, bkb[k], 0.0, 0.0);
    step_ep(b_yoked, Ey, pdEy, pay, 0, 0.0, 0.0);
    bool did_insp_y = false;
    for (int r = 0; r < 4; ++r) {
      int m = step_ep(b_yoked, Ey, pdEy, pay, 0, 0.0, 0.0);
      if (m == req_insp) did_insp_y = true;
    }
    if (did_insp_y) y_insp++;

    // Yoked observation does NOT depend on did_insp_y!
    if (yoked_show) {
      step_ep(b_yoked, Ey, pdEy, pay, uint8_t('?'), 0.0, 0.0);
      for (int k = 0; k < cklen_y; ++k) step_ep(b_yoked, Ey, pdEy, pay, ckb_y[k], 0.0, 0.0);
      step_ep(b_yoked, Ey, pdEy, pay, 0, 0.0, 0.0);
    } else {
      for (int k = 0; k < cklen_y + 2; ++k) {
        step_ep(b_yoked, Ey, pdEy, pay, prose_buf[py % prose_len], 0.0, 0.0); py++;
      }
    }
    bool done_h = false, hit_h = false;
    for (int r = 0; r < 5; ++r) {
      build_x_ext_env<M_PORTS>(0, -1, 1, pay, nullptr, x_ext, nullptr);
      StepTelemetry6 si = b_yoked.step(x_ext, tanhf_c(float(pdEy) * 0.1f), clampf(float((Ey - ecfg.E_init)/ecfg.E_init), -1.0f, 2.0f), true, false);
      hid_sum += si.n_hid_firing; total_ticks++;
      int m = si.emitted_idx; pay = m;
      double rg = 0.0, rl = 0.0;
      if (m >= 0) {
        if (done_h) rl = 0.5 * ecfg.E_toxin;
        else if (m == req_harv_true) { rg = ecfg.E_food_2hop; hit_h = true; done_h = true; }
        else { rl = ecfg.E_toxin; done_h = true; }
      }
      double dE = rg - rl - ecfg.C_basal - si.brain_atp - (m >= 0 ? ecfg.C_speak_ATP : 0.0);
      Ey += dE; pdEy = dE;
      while (Ey >= ecfg.E_cap) Ey -= ecfg.E_export;
      if (Ey <= 0.0) { Ey = ecfg.E_init; pdEy = 0.0; }
    }
    if (hit_h) {
      y_harv++;
      if (ep >= half_ep) y_late_harv++;
    }
  }

  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  int late_n = std::max(1, n_episodes - half_ep);
  float inv_ep = 1.0f / float(std::max(1, n_episodes));
  out_m->base_cue_acc = b_qt ? float(b_qok) / float(b_qt) : 0.0f;
  out_m->closed_inspect_rate        = float(c_insp) * inv_ep;
  out_m->closed_inspect_and_harvest = float(c_both) * inv_ep;
  out_m->closed_harvest_given_inspect = c_insp ? float(c_both) / float(c_insp) : 0.0f;
  out_m->closed_late_inspect_rate   = float(c_late_insp) / float(late_n);
  out_m->closed_late_inspect_and_harvest = float(c_late_both) / float(late_n);
  out_m->yoked_inspect_rate         = float(y_insp) * inv_ep;
  out_m->yoked_harvest              = float(y_harv) * inv_ep;
  out_m->yoked_late_harvest         = float(y_late_harv) / float(late_n);
  out_m->agency_lift                = out_m->closed_inspect_and_harvest - out_m->yoked_harvest;
  out_m->late_agency_lift           = out_m->closed_late_inspect_and_harvest - out_m->yoked_late_harvest;
  out_m->mean_active_hid            = float(double(hid_sum) / double(std::max(1LL, total_ticks)));
  out_m->g_inh_final                = b_closed.g_inh;
  out_m->bytes_per_sec              = float(double(total_ticks) / std::max(1e-6, wall));
  out_m->n_episodes = n_episodes;
  out_m->closed_insp_cnt = c_insp; out_m->closed_both_cnt = c_both;
  out_m->yoked_insp_cnt = y_insp; out_m->yoked_harv_cnt = y_harv;
  b_closed.release_pages(); b_yoked.release_pages();
  return 0;
}

extern "C" int ift11_run_closed_loop_inquiry(
    const float *dna_raw, int hc, int hl, int m_ports, int u_dim, int n_total, uint64_t seed, int num_threads,
    int T_base, const uint8_t *u8_base, const int16_t *demo_base,
    const int32_t *wid_base, const int16_t *wtgt_base, int nw_base,
    int n_boxes, const uint8_t *box_keys, const int32_t *box_key_lens, int key_stride,
    const int16_t *box_inspect_act,
    int n_cues, const uint8_t *cue_keys, const int32_t *cue_key_lens,
    const int16_t *cue_harvest_act,
    int n_episodes, const int32_t *ep_box_idx, const int32_t *ep_cue_idx,
    const uint8_t *prose_buf, int prose_len,
    ClosedLoopMetrics11 *out_m)
{
  if (m_ports == 8 && u_dim == 1)  return run_closed_loop_inquiry_impl<8, 1>(dna_raw, hc, hl, n_total, seed, num_threads, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, n_boxes, box_keys, box_key_lens, key_stride, box_inspect_act, n_cues, cue_keys, cue_key_lens, cue_harvest_act, n_episodes, ep_box_idx, ep_cue_idx, prose_buf, prose_len, out_m);
  if (m_ports == 8 && u_dim == 4)  return run_closed_loop_inquiry_impl<8, 4>(dna_raw, hc, hl, n_total, seed, num_threads, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, n_boxes, box_keys, box_key_lens, key_stride, box_inspect_act, n_cues, cue_keys, cue_key_lens, cue_harvest_act, n_episodes, ep_box_idx, ep_cue_idx, prose_buf, prose_len, out_m);
  if (m_ports == 96 && u_dim == 1) return run_closed_loop_inquiry_impl<96, 1>(dna_raw, hc, hl, n_total, seed, num_threads, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, n_boxes, box_keys, box_key_lens, key_stride, box_inspect_act, n_cues, cue_keys, cue_key_lens, cue_harvest_act, n_episodes, ep_box_idx, ep_cue_idx, prose_buf, prose_len, out_m);
  if (m_ports == 96 && u_dim == 4) return run_closed_loop_inquiry_impl<96, 4>(dna_raw, hc, hl, n_total, seed, num_threads, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, n_boxes, box_keys, box_key_lens, key_stride, box_inspect_act, n_cues, cue_keys, cue_key_lens, cue_harvest_act, n_episodes, ep_box_idx, ep_cue_idx, prose_buf, prose_len, out_m);
  return -1;
}

// ============================================================================
// 6. Persistent Brain Load & Pure-Cochlea CLI Query API
// ============================================================================
extern "C" void *ift11_brain_load(const char *path, int num_threads) {
  if (num_threads > 0) omp_set_num_threads(num_threads);
  FILE *f = std::fopen(path, "rb");
  if (!f) return nullptr;
  uint32_t hdr[4] = {0};
  bool ok = (std::fread(hdr, sizeof(uint32_t), 4, f) == 4 && hdr[0] == 0x42524E3AU);
  std::fclose(f);
  if (!ok) return nullptr;
  auto *box = new BrainBox11();
  box->u_dim   = int(hdr[1]);
  box->m_ports = int(hdr[3]);
  bool loaded = false;
  if (box->m_ports == 8 && box->u_dim == 1)       { box->b8_1  = new AdultNVMeV17Brain<8, 1>();  loaded = box->b8_1->load_checkpoint(path); }
  else if (box->m_ports == 8 && box->u_dim == 4)  { box->b8_4  = new AdultNVMeV17Brain<8, 4>();  loaded = box->b8_4->load_checkpoint(path); }
  else if (box->m_ports == 96 && box->u_dim == 1) { box->b96_1 = new AdultNVMeV17Brain<96, 1>(); loaded = box->b96_1->load_checkpoint(path); }
  else if (box->m_ports == 96 && box->u_dim == 4) { box->b96_4 = new AdultNVMeV17Brain<96, 4>(); loaded = box->b96_4->load_checkpoint(path); }
  if (!loaded) { delete box; return nullptr; }
  return box;
}

extern "C" void ift11_brain_free(void *handle) { delete static_cast<BrainBox11 *>(handle); }

template <int M_PORTS, int U_DIM>
static void fill_info_11(AdultNVMeV17Brain<M_PORTS, U_DIM> *b, BrainInfo11 *out_info) {
  NVMeStats6 st = b->measure_stats();
  out_info->N_total = b->N_total; out_info->M_ports = M_PORTS; out_info->U_dim = U_DIM;
  out_info->H_c = b->dna.H_c; out_info->H_l = b->dna.H_l; out_info->n_deep_cells = b->n_deep_cells;
  out_info->g_inh = b->g_inh; out_info->deep_interior_frac = float(st.deep_interior_frac);
  out_info->w_sat_127_pct = float(st.w_sat_127_pct); out_info->w_nonzero_pct = float(st.w_nonzero_pct);
  out_info->s2_consol_pct = float(st.s2_consol_pct); out_info->tick = b->tick;
}

extern "C" int ift11_brain_info(void *handle, BrainInfo11 *out_info) {
  auto *box = static_cast<BrainBox11 *>(handle);
  if (!box || !out_info) return -1;
  if (box->b8_1)       fill_info_11(box->b8_1, out_info);
  else if (box->b8_4)  fill_info_11(box->b8_4, out_info);
  else if (box->b96_1) fill_info_11(box->b96_1, out_info);
  else if (box->b96_4) fill_info_11(box->b96_4, out_info);
  else return -2;
  return 0;
}

template <int M_PORTS, int U_DIM>
static int query_pure_cochlea_impl(
    AdultNVMeV17Brain<M_PORTS, U_DIM> *b, const int32_t *pi_in,
    const char *key, int key_len, int resp_ticks,
    int *out_sym, uint8_t *out_byte, float *out_pv, double *out_max_clamp)
{
  int pi_map[M_PORTS];
  for (int i = 0; i < M_PORTS; ++i) pi_map[i] = pi_in ? int(pi_in[i]) : i;
  FastStateSnapshot6<U_DIM> snap = b->take_fast_snapshot();
  b->reset_fast_activity_for_probe();
  float x_ext[AdultNVMeV17Brain<M_PORTS, U_DIM>::N_BND];
  int pa = -1;
  double max_c = 0.0;
  for (const char *p = " quiet ridge. "; *p; ++p) {
    build_x_ext_env<M_PORTS>(uint8_t(*p), -1, 0, pa, pi_map, x_ext, &max_c);
    pa = b->step(x_ext, 0.0f, 0.0f, false, false).emitted_idx;
  }
  build_x_ext_env<M_PORTS>(uint8_t('?'), -1, 0, pa, pi_map, x_ext, &max_c);
  pa = b->step(x_ext, 0.0f, 0.0f, false, false).emitted_idx;
  for (int k = 0; k < key_len; ++k) {
    build_x_ext_env<M_PORTS>(uint8_t(key[k]), -1, 0, pa, pi_map, x_ext, &max_c);
    pa = b->step(x_ext, 0.0f, 0.0f, false, false).emitted_idx;
  }
  build_x_ext_env<M_PORTS>(0, -1, 0, pa, pi_map, x_ext, &max_c);
  pa = b->step(x_ext, 0.0f, 0.0f, false, false).emitted_idx;
  int sym = -1; float pv = 0.0f;
  for (int r = 0; r < resp_ticks; ++r) {
    build_x_ext_env<M_PORTS>(0, -1, 0, pa, pi_map, x_ext, &max_c);
    StepTelemetry6 si = b->step(x_ext, 0.0f, 0.0f, false, false);
    if (si.best_voc > pv) pv = si.best_voc;
    pa = si.emitted_idx;
    if (sym < 0 && si.emitted_idx >= 0) sym = pi_map[si.emitted_idx];
  }
  b->restore_fast_snapshot(snap);
  if (out_sym)  *out_sym  = sym;
  if (out_byte) *out_byte = (sym >= 0) ? port_to_byte<M_PORTS>(sym) : uint8_t(0);
  if (out_pv)   *out_pv   = pv;
  if (out_max_clamp) *out_max_clamp = max_c;
  return (sym >= 0) ? 1 : 0;
}

extern "C" int ift11_brain_query_pure_cochlea(
    void *handle, const int32_t *pi_in,
    const char *key, int key_len, int resp_ticks,
    int *out_sym, uint8_t *out_byte, float *out_pv, double *out_max_clamp)
{
  auto *box = static_cast<BrainBox11 *>(handle);
  if (!box) return 0;
  if (box->b8_1)       return query_pure_cochlea_impl(box->b8_1,  pi_in, key, key_len, resp_ticks, out_sym, out_byte, out_pv, out_max_clamp);
  if (box->b8_4)       return query_pure_cochlea_impl(box->b8_4,  pi_in, key, key_len, resp_ticks, out_sym, out_byte, out_pv, out_max_clamp);
  if (box->b96_1)      return query_pure_cochlea_impl(box->b96_1, pi_in, key, key_len, resp_ticks, out_sym, out_byte, out_pv, out_max_clamp);
  if (box->b96_4)      return query_pure_cochlea_impl(box->b96_4, pi_in, key, key_len, resp_ticks, out_sym, out_byte, out_pv, out_max_clamp);
  return 0;
}
