// ============================================================================
// Starship IFT-6 C++17 Engine — Frozen H={16,32} StreamLM v17 & v16 Flights:
//   - Check 1: Exact 0.000e+00 v17 Parity (H=16 & H=32, efference + prop + g_inh)
//   - Check 2 & 3: >= 1,000 B/s & Deep-Interior Reachability @ N=262,144 NVMe
//   - IFT-6A: True Reverse-Order Late-Grounded Multi-Hop + Mid-Stream Mutation
//             on M=96 ASCII & 2x2 Runtime Dale's-Law Lamina-PV NVMe (65k / 262k)
//   - IFT-6B: 3-Char Printable-ASCII Words (L=3, 1/884,736 chance) + Zero-Shot
//             Compositional 2-Factor ASCII + Interactive `talk_to_brain_v6.py`
// Strictly CPU + NVMe ONLY (OMP_NUM_THREADS=12). Zero DNA Evolution/Edits.
// ============================================================================

#include "../core/nvme_v17_living_brain_ift6.hpp"
#include <chrono>
#include <string>

using namespace ift6;

static constexpr uint8_t CAT_1HOP      = 0;
static constexpr uint8_t CAT_UNKNOWN   = 1;
static constexpr uint8_t CAT_POST_MUT  = 2;
static constexpr uint8_t CAT_2HOP      = 3;
static constexpr uint8_t CAT_3HOP      = 8;
static constexpr uint8_t CAT_2HOP_LATE = 9;
static constexpr uint8_t CAT_3HOP_LATE = 10;
static constexpr uint8_t CAT_COMP_2FAC = 11;

struct ParityResult6 {
  float fitness;
  float cum_net_energy;
  float energy_final;
  float g_inh_final;
  float mean_active_hid;
  float deep_interior_frac;
  int   ticks_alive;
  int   repro_count;
  int   awake_final;
};

struct DeepReachabilityResult6 {
  double deep_interior_frac;
  double mean_abs_cur_deep;
  double max_abs_cur_deep;
  long long deep_firing_total;
  long long deep_elig_total;
  long long total_hid_firing;
  double g_inh_end;
  double g_inh_deep_end;
  double bytes_per_sec;
  double wall_sec;
};

struct ChapterMetrics6 {
  int       chapter_idx;
  int       cum_bytes;
  int       n_awake;
  int       repro_in_chapter;
  int       repro_cum;
  int       resusc_in_chapter;
  int       resusc_cum;
  int       q1_tot, q1_ok;
  int       q2f_tot, q2f_ok;
  int       q3f_tot, q3f_ok;
  int       q2l_tot, q2l_ok;
  int       q3l_tot, q3l_ok;
  int       ch1_probe_tot, ch1_probe_ok;
  float     acc_1hop;
  float     acc_2hop_fwd;
  float     acc_3hop_fwd;
  float     acc_2hop_late;
  float     acc_3hop_late;
  float     acc_all;
  float     ch1_retention_acc;
  float     prose_silence;
  float     g_inh_end;
  float     g_inh_deep_end;
  float     deep_interior_frac;
  float     mean_active_hid;
  float     mean_deep_hid;
  float     w_sat_127_pct;
  float     s2_consol_pct;
  float     cc_coact_hit_rate;
  float     bytes_per_sec;
  float     wall_sec;
};

struct EbbinghausResult6 {
  float ch1_0shot_acc, ch1_1shot_acc, ch1_3shot_acc;
  float novel_0shot_acc, novel_1shot_acc, novel_3shot_acc;
  float savings_1shot, savings_3shot;
  int   ch1_probe_tot, novel_probe_tot;
};

struct Ascii96Metrics6 {
  float acc_1hop, acc_2hop_fwd, acc_3hop_fwd, acc_2hop_late, acc_3hop_late;
  float postmut_2hl, postmut_3hl;
  float acc_l1, acc_l2, acc_l2_char1;
  float acc_l3, acc_l3_char1, acc_l3_prefix2;
  float late_acc_l1, late_acc_l2, late_acc_l3, late_acc_l3_prefix2;
  float acc_comp_2fac, acc_comp_c1, acc_comp_c2;
  float unknown_silence, prose_silence;
  float deep_interior_frac, mean_active_hid, mean_deep_hid;
  float g_inh_final, g_inh_deep_final;
  float w_sat_127_pct, s2_consol_pct;
  float bytes_per_sec, wall_sec;
  int   q1_tot, q1_ok, q2f_tot, q2f_ok, q3f_tot, q3f_ok;
  int   q2l_tot, q2l_ok, q3l_tot, q3l_ok;
  int   pm2l_tot, pm2l_ok, pm3l_tot, pm3l_ok;
  int   l1_tot, l1_ok, l2_tot, l2_ok, l2_c1_ok;
  int   l3_tot, l3_ok, l3_c1_ok, l3_p2_ok;
  int   comp_tot, comp_ok, comp_c1_ok, comp_c2_ok;
  int   unk_tot, unk_sil;
  int   repro_total, resusc_total;
};

static inline EnergyConfigV17 stage_ecfg_v17(int stage, float ramp) {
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

static inline float food_for_cat_v17(const EnergyConfigV17 &ecfg, uint8_t cat) {
  if (cat == CAT_2HOP || cat == CAT_2HOP_LATE) return ecfg.E_food_2hop;
  if (cat == CAT_3HOP || cat == CAT_3HOP_LATE) return ecfg.E_food_3hop;
  return ecfg.E_food;
}
static inline float seq_terminal_food_v17(float e_base, int L) {
  if (L <= 1) return e_base;
  if (L == 2) return 3.2f * e_base;
  return 6.0f * e_base;
}
static inline float miss_effort_loss_v17(const EnergyConfigV17 &ecfg, uint8_t cat, int L) {
  if (L >= 2) return 2.0f;
  if (cat == CAT_2HOP || cat == CAT_2HOP_LATE) return 7.8f;
  if (cat == CAT_3HOP || cat == CAT_3HOP_LATE) return 12.2f;
  return ecfg.E_toxin;
}
static inline float extra_babble_loss_v17(const EnergyConfigV17 &ecfg, int L) {
  return (L >= 2) ? 2.0f : (0.5f * ecfg.E_toxin);
}

static inline void build_x_ext_m8(uint8_t u8, const float *spk4, int prev_spoke_act, bool eff_v17, float *x_ext) {
  uint8_t u8_coch = (u8 == 0 && prev_spoke_act >= 0) ? port_idx_to_char(prev_spoke_act, 8) : u8;
  encode_cochlea(u8_coch, x_ext);
  int act_in = action_index_of_byte_8(u8);
  for (int a = 0; a < 8; ++a) x_ext[OFF_PHON + a] = (act_in == a) ? 1.0f : 0.0f;
  if (spk4) { for (int s = 0; s < N_SPK; ++s) x_ext[56 + s] = spk4[s]; }
  else      { for (int s = 0; s < N_SPK; ++s) x_ext[56 + s] = 0.0f; }
  float p_amp = eff_v17 ? 1.0f : 0.35f;
  if (prev_spoke_act >= 0) {
    float ang = 0.7853981633974483f * float(prev_spoke_act);
    x_ext[60] = p_amp;
    x_ext[61] = p_amp * std::cos(ang);
    x_ext[62] = p_amp * std::sin(ang);
  } else {
    x_ext[60] = x_ext[61] = x_ext[62] = 0.0f;
  }
  x_ext[63] = 0.0f;
}

static inline void build_x_ext_m96(uint8_t u8, int demo_motor_idx, int prev_spoke_act, bool eff_v17, float *x_ext) {
  std::memset(x_ext, 0, size_t(AdultNVMeV17Brain<96>::N_BND) * sizeof(float));
  uint8_t u8_coch = (u8 == 0 && prev_spoke_act >= 0) ? port_idx_to_char(prev_spoke_act, 96) : u8;
  if (u8_coch != 0) encode_cochlea(u8_coch, x_ext);
  if (demo_motor_idx >= 0 && demo_motor_idx < 96) x_ext[OFF_PHON + demo_motor_idx] = 1.0f;
  float p_amp = eff_v17 ? 1.0f : 0.35f;
  if (prev_spoke_act >= 0 && prev_spoke_act < 96) {
    float ang = (6.28318530718f / 96.0f) * float(prev_spoke_act);
    x_ext[AdultNVMeV17Brain<96>::OFF_PROP + 0] = p_amp;
    x_ext[AdultNVMeV17Brain<96>::OFF_PROP + 1] = p_amp * std::cos(ang);
    x_ext[AdultNVMeV17Brain<96>::OFF_PROP + 2] = p_amp * std::sin(ang);
  }
}

static inline void run_probe_m8(
    AdultNVMeV17Brain<8> &brain, bool eff_v17,
    int T_probe, const uint8_t *u8_probe,
    const int32_t *win_id_probe, const int8_t *win_tgt_probe,
    int num_probe_wins, int &out_tot, int &out_ok)
{
  auto snap = brain.take_fast_snapshot();
  brain.reset_fast_activity_for_probe();
  int prev_spoke_act = -1, answered_win = -1, last_seen_win = -1;
  int tot = 0, ok = 0;
  float x_ext[64];
  for (int t = 0; t < T_probe; ++t) {
    int wid = win_id_probe[t];
    if (wid != last_seen_win) {
      if (wid >= 0 && wid < num_probe_wins) tot++;
      last_seen_win = wid;
    }
    build_x_ext_m8(u8_probe[t], nullptr, prev_spoke_act, eff_v17, x_ext);
    StepTelemetry6 si = brain.step(x_ext, 0.0f, 0.0f, false, false);
    bool spoke = (si.emitted_idx >= 0);
    prev_spoke_act = si.emitted_idx;
    if (wid >= 0 && wid < num_probe_wins && spoke && answered_win != wid) {
      answered_win = wid;
      if (si.emitted_idx == int(win_tgt_probe[wid])) ok++;
    }
  }
  brain.restore_fast_snapshot(snap);
  out_tot = tot; out_ok = ok;
}

static inline void run_reminder_m8(AdultNVMeV17Brain<8> &brain, bool eff_v17, int T_rem, const uint8_t *u8_rem) {
  brain.reset_fast_activity_for_probe();
  int prev_spoke_act = -1;
  float x_ext[64];
  for (int t = 0; t < T_rem; ++t) {
    build_x_ext_m8(u8_rem[t], nullptr, prev_spoke_act, eff_v17, x_ext);
    prev_spoke_act = brain.step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
  }
}

extern "C" {

// Check 1: Exact T=500 StreamLM v17 Parity Gate (H=16 & H=32, 0.000e+00!)
int ift6_parity_eval(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage, float ramp,
    uint64_t base_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int8_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq,
    int num_wins, ParityResult6 *out_res)
{
  EnergyConfigV17 ecfg = stage_ecfg_v17(stage, ramp);
  uint64_t s0_seed = mix64(base_seed ^ 0x9e3779b97f4a7c15ULL);
  DenseParityBrainV17 brain;
  brain.init_birth(n_max, n_init_hid, dna_raw, hc, hl, s0_seed, ecfg);

  float E = ecfg.E_init, cum_net_E = 0.0f, prev_dE = 0.0f;
  int repro = 0, ticks_alive = 0, prev_spoke_act = -1, last_seen_win = -1;
  int curr_win_step = 0;
  bool curr_win_failed = false;
  long long hid_fire_sum = 0;
  float x_ext[64];

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      curr_win_step = 0; curr_win_failed = false; last_seen_win = wid;
    }
    build_x_ext_m8(u8_seq[t], &spk_seq[size_t(t) * 4], prev_spoke_act, true, x_ext);
    float b_dE = tanhf_c(prev_dE * 0.1f);
    float b_E  = clampf((E - ecfg.E_init) / ecfg.E_init, -1.0f, 2.0f);
    StepTelemetry6 sinfo = brain.step(x_ext, b_dE, b_E, true);
    hid_fire_sum += sinfo.n_hid_firing;

    float glot = 1.0f + brain.h[63];
    int pred = 0; float best_v = brain.cur[OFF_PHON] * glot;
    for (int a = 1; a < 8; ++a) {
      float va = brain.cur[OFF_PHON + a] * glot;
      if (va > best_v) { best_v = va; pred = a; }
    }
    bool spoke = (best_v >= ecfg.speak_th);
    if (spoke) {
      int m_id = OFF_PHON + pred;
      float m_spk = tanhf_c(best_v);
      if (brain.h[m_id] < m_spk) brain.h[m_id] = m_spk;
    }
    prev_spoke_act = spoke ? pred : -1;

    float R_gain = 0.0f, R_loss = 0.0f;
    if (wid >= 0 && wid < num_wins && spoke) {
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      if (curr_win_failed || curr_win_step >= L) {
        if (L == 0 && !curr_win_failed) { R_loss = ecfg.E_toxin; curr_win_failed = true; }
        else { R_loss = extra_babble_loss_v17(ecfg, L); curr_win_failed = true; }
      } else {
        int tgt = int(win_tgt_seq[wid * MAX_SEQ_LEN + curr_win_step]);
        if (tgt >= 0 && pred == tgt) {
          curr_win_step++;
          if (curr_win_step == L) R_gain = seq_terminal_food_v17(food_for_cat_v17(ecfg, cat), L);
        } else {
          R_loss = miss_effort_loss_v17(ecfg, cat, L);
          curr_win_failed = true;
        }
      }
    }
    float spk_cost = spoke ? ecfg.C_speak_ATP : 0.0f;
    float dE = R_gain - R_loss - ecfg.C_basal - float(sinfo.brain_atp) - spk_cost;
    E += dE; cum_net_E += dE; prev_dE = dE; ticks_alive++;
    while (E >= ecfg.E_cap) { E -= ecfg.E_export; repro++; }
    if (E <= 0.0f) { E = 0.0f; break; }
  }
  int cort_alive = 0, cort_deep = 0;
  for (int i = 64; i < n_max; ++i) {
    if (brain.alive[i]) { cort_alive++; if (!brain.sens_rec[i]) cort_deep++; }
  }
  ParityResult6 r{};
  r.fitness            = float(double(cum_net_E) + 25.0 * double(repro) + 0.005 * double(ticks_alive));
  r.cum_net_energy     = cum_net_E;
  r.energy_final       = E;
  r.g_inh_final        = brain.g_inh;
  r.mean_active_hid    = ticks_alive > 0 ? float(double(hid_fire_sum) / double(ticks_alive)) : 0.0f;
  r.deep_interior_frac = cort_alive > 0 ? float(double(cort_deep) / double(cort_alive)) : 0.0f;
  r.ticks_alive        = ticks_alive;
  r.repro_count        = repro;
  r.awake_final        = brain.n_awake;
  *out_res = r;
  return 0;
}

// Check 2 & 3: Dynamic Throughput (>= 1,000 B/s) & Deep-Interior Reachability @ N=262,144
int ift6_probe_deep_and_speed(
    const float *dna_raw, int hc, int hl,
    int n_total, int pv_mode, int eff_on, int num_threads,
    const char *nvme_path, int T_reach, int T_speed,
    const uint8_t *u8_seq, DeepReachabilityResult6 *out_r)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v17(3, 1.0f);
  ecfg.C_basal = 0.052f; ecfg.E_food = 28.0f; ecfg.E_food_2hop = 52.0f; ecfg.E_food_3hop = 84.0f; ecfg.E_toxin = 14.0f;

  AdultNVMeV17Brain<8> brain;
  if (!brain.init_adult(nvme_path, n_total, pv_mode, eff_on != 0, true, 4,
                        dna_raw, hc, hl, 20260601ULL, ecfg, SLM17_POST_CA_CUT))
    return -1;

  float x_ext[64];
  double sum_deep_cur = 0.0, max_deep_cur = 0.0;
  long long deep_fire = 0, deep_ep = 0, tot_fire = 0;

  for (int t = 0; t < T_reach; ++t) {
    build_x_ext_m8(u8_seq[t], nullptr, -1, eff_on != 0, x_ext);
    StepTelemetry6 si = brain.step(x_ext, 0.0f, 0.0f, true, true);
    sum_deep_cur += si.mean_abs_cur_deep;
    if (si.mean_abs_cur_deep > max_deep_cur) max_deep_cur = si.mean_abs_cur_deep;
    deep_fire += si.n_deep_firing;
    deep_ep   += si.n_deep_elig_post;
    tot_fire  += si.n_hid_firing;
  }

  const int T_warm = 300;
  for (int t = T_reach; t < T_reach + T_warm; ++t) {
    build_x_ext_m8(u8_seq[t], nullptr, -1, eff_on != 0, x_ext);
    brain.step(x_ext, 0.0f, 0.0f, true, false);
  }
  auto t0 = std::chrono::steady_clock::now();
  for (int t = T_reach + T_warm; t < T_reach + T_warm + T_speed; ++t) {
    build_x_ext_m8(u8_seq[t], nullptr, -1, eff_on != 0, x_ext);
    brain.step(x_ext, 0.0f, 0.0f, true, false);
  }
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  DeepReachabilityResult6 r{};
  r.deep_interior_frac = double(brain.n_deep_cells) / double(std::max(1, n_total - 64));
  r.mean_abs_cur_deep  = T_reach > 0 ? (sum_deep_cur / double(T_reach)) : 0.0;
  r.max_abs_cur_deep   = max_deep_cur;
  r.deep_firing_total  = deep_fire;
  r.deep_elig_total    = deep_ep;
  r.total_hid_firing   = tot_fire;
  r.g_inh_end          = double(brain.g_inh);
  r.g_inh_deep_end     = double(brain.g_inh_deep);
  r.wall_sec           = wall;
  r.bytes_per_sec      = double(T_speed) / std::max(1e-6, wall);
  *out_r = r;
  brain.release_pages();
  return 0;
}

// IFT-6A Part 2: 2x2 Runtime Dale's-Law Lamina-PV vs v17 Global PV NVMe Flight (65k / 262k)
int ift6_run_nvme_2x2_flight(
    const float *dna_raw, int hc, int hl,
    int n_total, int pv_mode, int eff_on,
    uint64_t life_seed, int num_threads,
    const char *nvme_path, const char *meta_path,
    int num_chapters, int chapter_len,
    const uint8_t *u8_all, const int32_t *win_id_all,
    const int8_t *win_tgt_all, const uint8_t *win_cat_all,
    int max_wins_per_ch, const int32_t *num_wins_ch,
    int T_p1, const uint8_t *u8_p1, const int32_t *wid_p1, const int8_t *wtgt_p1, int nw_p1,
    int T_r1, const uint8_t *u8_r1,
    int T_pn, const uint8_t *u8_pn, const int32_t *wid_pn, const int8_t *wtgt_pn, int nw_pn,
    int T_rn, const uint8_t *u8_rn,
    ChapterMetrics6 *out_metrics, EbbinghausResult6 *out_eb,
    long long *out_deep_fire_20t, long long *out_deep_elig_20t)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v17(3, 1.0f);
  ecfg.C_basal = 0.052f; ecfg.E_food = 28.0f; ecfg.E_food_2hop = 52.0f; ecfg.E_food_3hop = 84.0f; ecfg.E_toxin = 14.0f;

  AdultNVMeV17Brain<8> brain;
  if (!brain.init_adult(nvme_path, n_total, pv_mode, eff_on != 0, true, 4,
                        dna_raw, hc, hl, life_seed, ecfg, SLM17_POST_CA_CUT))
    return -1;

  double E = ecfg.E_init, prev_dE = 0.0;
  int repro_cum = 0, resusc_cum = 0, prev_spoke_act = -1;
  long long df20 = 0, de20 = 0;
  float x_ext[64];

  for (int ch = 0; ch < num_chapters; ++ch) {
    const uint8_t *u8_seq   = &u8_all[size_t(ch) * size_t(chapter_len)];
    const int32_t *wid_seq  = &win_id_all[size_t(ch) * size_t(chapter_len)];
    const int8_t  *wtgt_seq = &win_tgt_all[size_t(ch) * size_t(max_wins_per_ch)];
    const uint8_t *wcat_seq = &win_cat_all[size_t(ch) * size_t(max_wins_per_ch)];
    const int n_wins = num_wins_ch[ch];

    int repro_ch = 0, resusc_ch = 0;
    int q1_t = 0, q1_ok = 0, q2f_t = 0, q2f_ok = 0, q3f_t = 0, q3f_ok = 0;
    int q2l_t = 0, q2l_ok = 0, q3l_t = 0, q3l_ok = 0;
    int prose_t = 0, prose_sil = 0, answered_win = -1, last_seen_win = -1;
    long long hid_sum = 0, deep_sum = 0, cc_chk = 0, cc_conn = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < chapter_len; ++t) {
      int wid = wid_seq[t];
      if (wid != last_seen_win) {
        if (wid >= 0 && wid < n_wins) {
          uint8_t cat = wcat_seq[wid];
          if (cat == CAT_1HOP)           q1_t++;
          else if (cat == CAT_2HOP)      q2f_t++;
          else if (cat == CAT_3HOP)      q3f_t++;
          else if (cat == CAT_2HOP_LATE) q2l_t++;
          else if (cat == CAT_3HOP_LATE) q3l_t++;
        }
        last_seen_win = wid;
      }
      build_x_ext_m8(u8_seq[t], nullptr, prev_spoke_act, eff_on != 0, x_ext);
      float b_dE = tanhf_c(float(prev_dE) * 0.1f);
      float b_E  = clampf(float((E - double(ecfg.E_init)) / double(ecfg.E_init)), -1.0f, 2.0f);
      StepTelemetry6 sinfo = brain.step(x_ext, b_dE, b_E, true, false);
      if (ch == 0 && t < 20) { df20 += sinfo.n_deep_firing; de20 += sinfo.n_deep_elig_post; }
      hid_sum += sinfo.n_hid_firing; deep_sum += sinfo.n_deep_firing;
      cc_chk += sinfo.cc_pairs_checked; cc_conn += sinfo.cc_pairs_connected;

      bool spoke = (sinfo.emitted_idx >= 0);
      prev_spoke_act = sinfo.emitted_idx;

      double R_gain = 0.0, R_loss = 0.0;
      if (wid < 0) { prose_t++; if (!spoke) prose_sil++; }
      else if (wid < n_wins && spoke) {
        if (answered_win == wid) R_loss = 0.5 * double(ecfg.E_toxin);
        else {
          answered_win = wid;
          uint8_t cat = wcat_seq[wid];
          if (sinfo.emitted_idx == int(wtgt_seq[wid])) {
            R_gain = double(food_for_cat_v17(ecfg, cat));
            if (cat == CAT_1HOP)           q1_ok++;
            else if (cat == CAT_2HOP)      q2f_ok++;
            else if (cat == CAT_3HOP)      q3f_ok++;
            else if (cat == CAT_2HOP_LATE) q2l_ok++;
            else if (cat == CAT_3HOP_LATE) q3l_ok++;
          } else {
            R_loss = double(miss_effort_loss_v17(ecfg, cat, 1));
          }
        }
      }
      double dE = R_gain - R_loss - double(ecfg.C_basal) - sinfo.brain_atp - (spoke ? double(ecfg.C_speak_ATP) : 0.0);
      E += dE; prev_dE = dE;
      while (E >= double(ecfg.E_cap)) { E -= double(ecfg.E_export); repro_ch++; repro_cum++; }
      if (E <= 0.0) { resusc_ch++; resusc_cum++; E = double(ecfg.E_init); prev_dE = 0.0; }
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    int pt = 0, po = 0;
    run_probe_m8(brain, eff_on != 0, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, pt, po);
    NVMeStats6 st = brain.measure_stats();
    brain.sync_to_nvme(meta_path);

    int qall_t = q1_t + q2f_t + q3f_t + q2l_t + q3l_t;
    int qall_o = q1_ok + q2f_ok + q3f_ok + q2l_ok + q3l_ok;
    ChapterMetrics6 cm{};
    cm.chapter_idx = ch + 1; cm.cum_bytes = (ch + 1) * chapter_len; cm.n_awake = brain.N_total;
    cm.repro_in_chapter = repro_ch; cm.repro_cum = repro_cum;
    cm.resusc_in_chapter = resusc_ch; cm.resusc_cum = resusc_cum;
    cm.q1_tot = q1_t; cm.q1_ok = q1_ok; cm.q2f_tot = q2f_t; cm.q2f_ok = q2f_ok;
    cm.q3f_tot = q3f_t; cm.q3f_ok = q3f_ok; cm.q2l_tot = q2l_t; cm.q2l_ok = q2l_ok;
    cm.q3l_tot = q3l_t; cm.q3l_ok = q3l_ok; cm.ch1_probe_tot = pt; cm.ch1_probe_ok = po;
    cm.acc_1hop = q1_t ? float(q1_ok) / float(q1_t) : 0.0f;
    cm.acc_2hop_fwd = q2f_t ? float(q2f_ok) / float(q2f_t) : 0.0f;
    cm.acc_3hop_fwd = q3f_t ? float(q3f_ok) / float(q3f_t) : 0.0f;
    cm.acc_2hop_late = q2l_t ? float(q2l_ok) / float(q2l_t) : 0.0f;
    cm.acc_3hop_late = q3l_t ? float(q3l_ok) / float(q3l_t) : 0.0f;
    cm.acc_all = qall_t ? float(qall_o) / float(qall_t) : 0.0f;
    cm.ch1_retention_acc = pt ? float(po) / float(pt) : 0.0f;
    cm.prose_silence = prose_t ? float(prose_sil) / float(prose_t) : 1.0f;
    cm.g_inh_end = brain.g_inh; cm.g_inh_deep_end = brain.g_inh_deep;
    cm.deep_interior_frac = float(st.deep_interior_frac);
    cm.mean_active_hid = float(double(hid_sum) / double(chapter_len));
    cm.mean_deep_hid   = float(double(deep_sum) / double(chapter_len));
    cm.w_sat_127_pct   = float(st.w_sat_127_pct);
    cm.s2_consol_pct   = float(st.s2_consol_pct);
    cm.cc_coact_hit_rate = cc_chk ? float(double(cc_conn) / double(cc_chk)) : 0.0f;
    cm.bytes_per_sec = float(double(chapter_len) / std::max(1e-6, wall));
    cm.wall_sec = float(wall);
    out_metrics[ch] = cm;

    std::printf(
        "    [ift6 pv=%d H=%2d N=%6d] Ch%2d (%3dkB) 1H=%5.1f%% 2hF=%5.1f%% 2hL=%5.1f%% 3hL=%5.1f%% Ch1=%5.1f%% "
        "deepH=%4.1f/%4.1f g=(%.2f,%.2f) rep=%3d res=%3d %.0f B/s\n",
        pv_mode, hc, brain.N_total, ch + 1, (ch + 1) * chapter_len / 1000,
        100.0f * cm.acc_1hop, 100.0f * cm.acc_2hop_fwd, 100.0f * cm.acc_2hop_late,
        100.0f * cm.acc_3hop_late, 100.0f * cm.ch1_retention_acc,
        cm.mean_deep_hid, cm.mean_active_hid, cm.g_inh_end, cm.g_inh_deep_end,
        repro_cum, resusc_cum, cm.bytes_per_sec);
    std::fflush(stdout);
  }
  if (out_deep_fire_20t) *out_deep_fire_20t = df20;
  if (out_deep_elig_20t) *out_deep_elig_20t = de20;

  if (out_eb) {
    EbbinghausResult6 eb{};
    int t1, o1, tn, on;
    run_probe_m8(brain, eff_on != 0, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, t1, o1);
    run_probe_m8(brain, eff_on != 0, T_pn, u8_pn, wid_pn, wtgt_pn, nw_pn, tn, on);
    eb.ch1_probe_tot = t1; eb.novel_probe_tot = tn;
    eb.ch1_0shot_acc = t1 ? float(o1) / float(t1) : 0.0f;
    eb.novel_0shot_acc = tn ? float(on) / float(tn) : 0.0f;
    run_reminder_m8(brain, eff_on != 0, T_r1, u8_r1);
    run_probe_m8(brain, eff_on != 0, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, t1, o1);
    eb.ch1_1shot_acc = t1 ? float(o1) / float(t1) : 0.0f;
    run_reminder_m8(brain, eff_on != 0, T_rn, u8_rn);
    run_probe_m8(brain, eff_on != 0, T_pn, u8_pn, wid_pn, wtgt_pn, nw_pn, tn, on);
    eb.novel_1shot_acc = tn ? float(on) / float(tn) : 0.0f;
    for (int r = 0; r < 2; ++r) run_reminder_m8(brain, eff_on != 0, T_r1, u8_r1);
    run_probe_m8(brain, eff_on != 0, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, t1, o1);
    eb.ch1_3shot_acc = t1 ? float(o1) / float(t1) : 0.0f;
    for (int r = 0; r < 2; ++r) run_reminder_m8(brain, eff_on != 0, T_rn, u8_rn);
    run_probe_m8(brain, eff_on != 0, T_pn, u8_pn, wid_pn, wtgt_pn, nw_pn, tn, on);
    eb.novel_3shot_acc = tn ? float(on) / float(tn) : 0.0f;
    eb.savings_1shot = eb.ch1_1shot_acc - eb.novel_1shot_acc;
    eb.savings_3shot = eb.ch1_3shot_acc - eb.novel_3shot_acc;
    *out_eb = eb;
  }
  brain.release_pages();
  return 0;
}

// ============================================================================
// M=96 Printable-ASCII Runner (IFT-6A Late-Grounded + IFT-6B L=1..3 & Comp2Fac)
// ============================================================================
int ift6_run_ascii96_stream(
    const float *dna_raw, int hc, int hl,
    int n_total, int pv_mode, int eff_on, uint64_t seed, int num_threads,
    int T,
    const uint8_t *u8_seq,
    const int16_t *demo_idx,
    const int32_t *win_id_seq,
    const int16_t *win_tgt_seq, // [num_wins * 3]
    const uint8_t *win_len_seq,
    const uint8_t *win_cat_seq,
    const uint8_t *win_postmut_seq, // 1 if window occurs after mid-stream base mutation
    int num_wins,
    const char *save_ckpt_or_null,
    Ascii96Metrics6 *out_m)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v17(3, 1.0f);
  ecfg.C_basal = 0.052f; ecfg.E_food = 28.0f; ecfg.E_food_2hop = 52.0f; ecfg.E_food_3hop = 84.0f; ecfg.E_toxin = 14.0f;

  AdultNVMeV17Brain<96> brain;
  if (!brain.init_adult(nullptr, n_total, pv_mode, eff_on != 0, true, 4,
                        dna_raw, hc, hl, seed, ecfg, SLM17_POST_CA_CUT))
    return -1;

  auto t0 = std::chrono::steady_clock::now();
  double E = ecfg.E_init, prev_dE = 0.0;
  int prev_action = -1, repro = 0, resusc = 0;
  int last_seen_win = -1, curr_win_step = 0;
  bool curr_win_failed = false, curr_win_spoke = false, curr_win_late = false;
  int curr_comp_emitted[2] = {-1, -1};
  int curr_comp_n = 0;

  int q1_t=0, q1_ok=0, q2f_t=0, q2f_ok=0, q3f_t=0, q3f_ok=0;
  int q2l_t=0, q2l_ok=0, q3l_t=0, q3l_ok=0;
  int pm2l_t=0, pm2l_ok=0, pm3l_t=0, pm3l_ok=0;
  int sl1_t=0, sl1_ok=0, sl2_t=0, sl2_ok=0, sl2_c1=0;
  int sl3_t=0, sl3_ok=0, sl3_c1=0, sl3_p2=0;
  int l_sl1_t=0, l_sl1_ok=0, l_sl2_t=0, l_sl2_ok=0, l_sl3_t=0, l_sl3_ok=0, l_sl3_p2=0;
  int comp_t=0, comp_ok=0, comp_c1=0, comp_c2=0;
  int unk_t=0, unk_sil=0, prose_t=0, prose_sil=0;
  long long hid_sum = 0, deep_sum = 0;
  float x_ext[AdultNVMeV17Brain<96>::N_BND];

  auto finish_win = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    uint8_t c = win_cat_seq[wid];
    if (c == CAT_UNKNOWN && !curr_win_spoke) unk_sil++;
    if (c == CAT_COMP_2FAC) {
      int t0_c = int(win_tgt_seq[wid * MAX_SEQ_LEN + 0]);
      int t1_c = int(win_tgt_seq[wid * MAX_SEQ_LEN + 1]);
      if (curr_comp_n >= 1 && curr_comp_emitted[0] == t0_c) comp_c1++;
      if (curr_comp_n >= 2 && curr_comp_emitted[1] == t1_c) comp_c2++;
    }
  };

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (last_seen_win >= 0) finish_win(last_seen_win);
      if (wid >= 0 && wid < num_wins) {
        curr_win_step = 0; curr_win_failed = false; curr_win_spoke = false;
        curr_win_late = (t >= T / 2);
        curr_comp_emitted[0] = curr_comp_emitted[1] = -1; curr_comp_n = 0;
        uint8_t c = win_cat_seq[wid];
        int L = int(win_len_seq[wid]);
        bool pm = (win_postmut_seq && win_postmut_seq[wid] != 0);
        if (c == CAT_UNKNOWN) unk_t++;
        else if (c == CAT_COMP_2FAC) comp_t++;
        else if (c == CAT_1HOP) {
          q1_t++;
          if (L == 1) { sl1_t++; if (curr_win_late) l_sl1_t++; }
          else if (L == 2) { sl2_t++; if (curr_win_late) l_sl2_t++; }
          else if (L == 3) { sl3_t++; if (curr_win_late) l_sl3_t++; }
        } else if (c == CAT_2HOP) q2f_t++;
        else if (c == CAT_3HOP) q3f_t++;
        else if (c == CAT_2HOP_LATE) { q2l_t++; if (pm) pm2l_t++; }
        else if (c == CAT_3HOP_LATE) { q3l_t++; if (pm) pm3l_t++; }
      }
      last_seen_win = wid;
    }

    build_x_ext_m96(u8_seq[t], int(demo_idx[t]), prev_action, eff_on != 0, x_ext);
    float b_dE = tanhf_c(float(prev_dE) * 0.1f);
    float b_E  = clampf(float((E - double(ecfg.E_init)) / double(ecfg.E_init)), -1.0f, 2.0f);
    StepTelemetry6 si = brain.step(x_ext, b_dE, b_E, true, false);
    hid_sum += si.n_hid_firing; deep_sum += si.n_deep_firing;

    bool spoke = (si.emitted_idx >= 0);
    prev_action = si.emitted_idx;

    double R_gain = 0.0, R_loss = 0.0;
    if (wid < 0) { prose_t++; if (!spoke) prose_sil++; }
    else if (wid < num_wins && spoke) {
      curr_win_spoke = true;
      int L = int(win_len_seq[wid]);
      uint8_t c = win_cat_seq[wid];
      bool pm = (win_postmut_seq && win_postmut_seq[wid] != 0);
      if (c == CAT_COMP_2FAC && curr_comp_n < 2) curr_comp_emitted[curr_comp_n++] = si.emitted_idx;
      if (curr_win_failed || curr_win_step >= L) {
        if (L == 0 && !curr_win_failed) { R_loss = double(ecfg.E_toxin); curr_win_failed = true; }
        else { R_loss = double(extra_babble_loss_v17(ecfg, L)); curr_win_failed = true; }
      } else {
        int tgt = int(win_tgt_seq[wid * MAX_SEQ_LEN + curr_win_step]);
        if (tgt >= 0 && si.emitted_idx == tgt) {
          if (c == CAT_1HOP && L == 2 && curr_win_step == 0) sl2_c1++;
          if (c == CAT_1HOP && L == 3 && curr_win_step == 0) sl3_c1++;
          if (c == CAT_1HOP && L == 3 && curr_win_step == 1) { sl3_p2++; if (curr_win_late) l_sl3_p2++; }
          curr_win_step++;
          if (curr_win_step == L) {
            R_gain = double(seq_terminal_food_v17(food_for_cat_v17(ecfg, c), L));
            if (c == CAT_COMP_2FAC) comp_ok++;
            else if (c == CAT_1HOP) {
              q1_ok++;
              if (L == 1) { sl1_ok++; if (curr_win_late) l_sl1_ok++; }
              else if (L == 2) { sl2_ok++; if (curr_win_late) l_sl2_ok++; }
              else if (L == 3) { sl3_ok++; if (curr_win_late) l_sl3_ok++; }
            } else if (c == CAT_2HOP) q2f_ok++;
            else if (c == CAT_3HOP) q3f_ok++;
            else if (c == CAT_2HOP_LATE) { q2l_ok++; if (pm) pm2l_ok++; }
            else if (c == CAT_3HOP_LATE) { q3l_ok++; if (pm) pm3l_ok++; }
          }
        } else {
          R_loss = double(miss_effort_loss_v17(ecfg, c, L));
          curr_win_failed = true;
        }
      }
    }
    double dE = R_gain - R_loss - double(ecfg.C_basal) - si.brain_atp - (spoke ? double(ecfg.C_speak_ATP) : 0.0);
    E += dE; prev_dE = dE;
    while (E >= double(ecfg.E_cap)) { E -= double(ecfg.E_export); repro++; }
    if (E <= 0.0) { resusc++; E = double(ecfg.E_init); prev_dE = 0.0; }
  }
  if (last_seen_win >= 0) finish_win(last_seen_win);

  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  NVMeStats6 st = brain.measure_stats();
  if (save_ckpt_or_null && save_ckpt_or_null[0] != '\0') {
    brain.reset_fast_activity_for_probe();
    if (!brain.save_checkpoint(save_ckpt_or_null)) return -2;
  }

  if (out_m) {
    Ascii96Metrics6 m{};
    m.acc_1hop           = q1_t ? float(q1_ok) / float(q1_t) : 0.0f;
    m.acc_2hop_fwd       = q2f_t ? float(q2f_ok) / float(q2f_t) : 0.0f;
    m.acc_3hop_fwd       = q3f_t ? float(q3f_ok) / float(q3f_t) : 0.0f;
    m.acc_2hop_late      = q2l_t ? float(q2l_ok) / float(q2l_t) : 0.0f;
    m.acc_3hop_late      = q3l_t ? float(q3l_ok) / float(q3l_t) : 0.0f;
    m.postmut_2hl        = pm2l_t ? float(pm2l_ok) / float(pm2l_t) : 0.0f;
    m.postmut_3hl        = pm3l_t ? float(pm3l_ok) / float(pm3l_t) : 0.0f;
    m.acc_l1             = sl1_t ? float(sl1_ok) / float(sl1_t) : 0.0f;
    m.acc_l2             = sl2_t ? float(sl2_ok) / float(sl2_t) : 0.0f;
    m.acc_l2_char1       = sl2_t ? float(sl2_c1) / float(sl2_t) : 0.0f;
    m.acc_l3             = sl3_t ? float(sl3_ok) / float(sl3_t) : 0.0f;
    m.acc_l3_char1       = sl3_t ? float(sl3_c1) / float(sl3_t) : 0.0f;
    m.acc_l3_prefix2     = sl3_t ? float(sl3_p2) / float(sl3_t) : 0.0f;
    m.late_acc_l1        = l_sl1_t ? float(l_sl1_ok) / float(l_sl1_t) : 0.0f;
    m.late_acc_l2        = l_sl2_t ? float(l_sl2_ok) / float(l_sl2_t) : 0.0f;
    m.late_acc_l3        = l_sl3_t ? float(l_sl3_ok) / float(l_sl3_t) : 0.0f;
    m.late_acc_l3_prefix2= l_sl3_t ? float(l_sl3_p2) / float(l_sl3_t) : 0.0f;
    m.acc_comp_2fac      = comp_t ? float(comp_ok) / float(comp_t) : 0.0f;
    m.acc_comp_c1        = comp_t ? float(comp_c1) / float(comp_t) : 0.0f;
    m.acc_comp_c2        = comp_t ? float(comp_c2) / float(comp_t) : 0.0f;
    m.unknown_silence    = unk_t ? float(unk_sil) / float(unk_t) : 1.0f;
    m.prose_silence      = prose_t ? float(prose_sil) / float(prose_t) : 1.0f;
    m.deep_interior_frac = float(st.deep_interior_frac);
    m.mean_active_hid    = float(double(hid_sum) / double(std::max(1, T)));
    m.mean_deep_hid      = float(double(deep_sum) / double(std::max(1, T)));
    m.g_inh_final        = brain.g_inh;
    m.g_inh_deep_final   = brain.g_inh_deep;
    m.w_sat_127_pct      = float(st.w_sat_127_pct);
    m.s2_consol_pct      = float(st.s2_consol_pct);
    m.bytes_per_sec      = float(double(T) / std::max(1e-6, wall));
    m.wall_sec           = float(wall);
    m.q1_tot=q1_t; m.q1_ok=q1_ok; m.q2f_tot=q2f_t; m.q2f_ok=q2f_ok; m.q3f_tot=q3f_t; m.q3f_ok=q3f_ok;
    m.q2l_tot=q2l_t; m.q2l_ok=q2l_ok; m.q3l_tot=q3l_t; m.q3l_ok=q3l_ok;
    m.pm2l_tot=pm2l_t; m.pm2l_ok=pm2l_ok; m.pm3l_tot=pm3l_t; m.pm3l_ok=pm3l_ok;
    m.l1_tot=sl1_t; m.l1_ok=sl1_ok; m.l2_tot=sl2_t; m.l2_ok=sl2_ok; m.l2_c1_ok=sl2_c1;
    m.l3_tot=sl3_t; m.l3_ok=sl3_ok; m.l3_c1_ok=sl3_c1; m.l3_p2_ok=sl3_p2;
    m.comp_tot=comp_t; m.comp_ok=comp_ok; m.comp_c1_ok=comp_c1; m.comp_c2_ok=comp_c2;
    m.unk_tot=unk_t; m.unk_sil=unk_sil; m.repro_total=repro; m.resusc_total=resusc;
    *out_m = m;
  }
  return 0;
}

// ============================================================================
// Interactive Persistent Adult ASCII-96 Brain C-ABI (`talk_to_brain_v6.py`)
// Supports 1/2/3-char words AND Late-Grounded `/teach >B A` BEFORE `/teach A=val`!
// ============================================================================
void *ift6_brain_load(const char *path, int num_threads) {
  if (num_threads > 0) omp_set_num_threads(num_threads);
  auto *b = new AdultNVMeV17Brain<96>();
  if (!b->load_checkpoint(path)) { delete b; return nullptr; }
  return static_cast<void *>(b);
}
void ift6_brain_free(void *handle) {
  if (handle) delete static_cast<AdultNVMeV17Brain<96> *>(handle);
}
int ift6_brain_save(void *handle, const char *path) {
  auto *b = static_cast<AdultNVMeV17Brain<96> *>(handle);
  if (!b) return 0;
  b->reset_fast_activity_for_probe();
  return b->save_checkpoint(path) ? 1 : 0;
}
void ift6_brain_info(void *handle, int *out_n, int *out_h, int *out_pv, int *out_eff,
                     uint64_t *out_tick, float *out_ginh, float *out_deep_frac, float *out_w127) {
  auto *b = static_cast<AdultNVMeV17Brain<96> *>(handle);
  if (!b) return;
  NVMeStats6 st = b->measure_stats();
  if (out_n)         *out_n         = b->N_total;
  if (out_h)         *out_h         = b->dna.H_c;
  if (out_pv)        *out_pv        = b->pv_mode;
  if (out_eff)       *out_eff       = b->efference_on ? 1 : 0;
  if (out_tick)      *out_tick      = b->tick;
  if (out_ginh)      *out_ginh      = b->g_inh;
  if (out_deep_frac) *out_deep_frac = float(st.deep_interior_frac);
  if (out_w127)      *out_w127      = float(st.w_sat_127_pct);
}

int ift6_brain_query_seq(void *handle, const char *key, int key_len,
                         int resp_ticks, int max_chars, int plasticity_on, int reset_fast,
                         char *out_buf, float *out_peak_voc, int *out_first_lat) {
  auto *b = static_cast<AdultNVMeV17Brain<96> *>(handle);
  if (!b) return 0;
  float x_ext[AdultNVMeV17Brain<96>::N_BND];
  if (reset_fast) {
    b->reset_fast_activity_for_probe();
    const char *warmup = " quiet valley water. ";
    for (const char *p = warmup; *p; ++p) {
      build_x_ext_m96(uint8_t(*p), -1, -1, b->efference_on, x_ext);
      b->step(x_ext, 0.0f, 0.0f, false, false);
    }
  }
  int prev_a = -1;
  build_x_ext_m96(uint8_t('?'), -1, prev_a, b->efference_on, x_ext);
  prev_a = b->step(x_ext, 0.0f, 0.0f, plasticity_on != 0, false).emitted_idx;
  for (int k = 0; k < key_len; ++k) {
    build_x_ext_m96(uint8_t(key[k]), -1, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, plasticity_on != 0, false).emitted_idx;
  }
  build_x_ext_m96(0, -1, prev_a, b->efference_on, x_ext);
  prev_a = b->step(x_ext, 0.0f, 0.0f, plasticity_on != 0, false).emitted_idx;

  std::string out;
  float peak_v = 0.0f;
  int first_lat = -1;
  int rt = std::max(1, std::min(resp_ticks, 16));
  int mc = std::max(1, std::min(max_chars, 8));
  for (int w = 0; w < rt; ++w) {
    build_x_ext_m96(0, -1, prev_a, b->efference_on, x_ext);
    StepTelemetry6 si = b->step(x_ext, 0.0f, 0.0f, plasticity_on != 0, false);
    if (si.best_voc > peak_v) peak_v = si.best_voc;
    prev_a = si.emitted_idx;
    if (si.emitted_idx >= 0) {
      if (first_lat < 0) first_lat = w;
      out.push_back(char(si.emitted_byte));
      if (int(out.size()) >= mc) break;
    }
  }
  int n = int(out.size());
  if (out_buf && n > 0) std::memcpy(out_buf, out.data(), size_t(n));
  if (out_buf) out_buf[n] = '\0';
  if (out_peak_voc)  *out_peak_voc  = peak_v;
  if (out_first_lat) *out_first_lat = first_lat;
  return n;
}

int ift6_brain_teach_seq(void *handle, const char *key, int key_len,
                         const char *val, int val_len, int max_rounds,
                         int *out_rounds_used, char *out_recall_buf, float *out_peak_voc) {
  auto *b = static_cast<AdultNVMeV17Brain<96> *>(handle);
  if (!b || val_len <= 0 || val_len > MAX_SEQ_LEN) return 0;
  int tgt[MAX_SEQ_LEN];
  for (int s = 0; s < val_len; ++s) {
    tgt[s] = char_to_port_idx(uint8_t(val[s]), 96);
    if (tgt[s] < 0) return 0;
  }
  double E = b->ecfg.E_init;
  int used = 0, consec_ok = 0;
  const char *sep = " steady ridge light. ";
  float x_ext[AdultNVMeV17Brain<96>::N_BND];
  int resp_w = (val_len >= 2) ? 10 : 4;

  for (int r = 0; r < max_rounds; ++r) {
    used = r + 1;
    b->reset_fast_activity_for_probe();
    int prev_a = -1;
    for (const char *p = sep; *p; ++p) {
      build_x_ext_m96(uint8_t(*p), -1, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    for (int k = 0; k < key_len; ++k) {
      build_x_ext_m96(uint8_t(key[k]), -1, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    for (int g = 0; g < 2; ++g) {
      build_x_ext_m96(0, -1, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    for (int s = 0; s < val_len; ++s) {
      build_x_ext_m96(uint8_t(val[s]), tgt[s], prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    for (const char *p = " calm wind. "; *p; ++p) {
      build_x_ext_m96(uint8_t(*p), -1, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    build_x_ext_m96(uint8_t('?'), -1, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    for (int k = 0; k < key_len; ++k) {
      build_x_ext_m96(uint8_t(key[k]), -1, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    build_x_ext_m96(0, -1, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;

    double prev_dE = 0.0;
    int step_ok = 0;
    bool failed = false, completed = false;
    for (int w = 0; w < resp_w; ++w) {
      build_x_ext_m96(0, -1, prev_a, b->efference_on, x_ext);
      float b_dE = tanhf_c(float(prev_dE) * 0.1f);
      float b_E  = clampf(float((E - b->ecfg.E_init) / b->ecfg.E_init), -1.0f, 2.0f);
      StepTelemetry6 si = b->step(x_ext, b_dE, b_E, true, false);
      prev_a = si.emitted_idx;
      double dE = -double(b->ecfg.C_basal) - si.brain_atp;
      if (si.emitted_idx >= 0) {
        dE -= double(b->ecfg.C_speak_ATP);
        if (failed || step_ok >= val_len) {
          dE -= double(extra_babble_loss_v17(b->ecfg, val_len)); failed = true;
        } else if (si.emitted_idx == tgt[step_ok]) {
          step_ok++;
          if (step_ok == val_len) { dE += double(seq_terminal_food_v17(28.0f, val_len)); completed = true; }
        } else {
          dE -= double(miss_effort_loss_v17(b->ecfg, CAT_1HOP, val_len)); failed = true;
        }
      }
      E = std::min(double(b->ecfg.E_cap), std::max(10.0, E + dE));
      prev_dE = dE;
    }
    for (int s = 0; s < 3; ++s) {
      build_x_ext_m96(uint8_t(' '), -1, prev_a, b->efference_on, x_ext);
      float b_dE = tanhf_c(float(prev_dE) * 0.1f);
      float b_E  = clampf(float((E - b->ecfg.E_init) / b->ecfg.E_init), -1.0f, 2.0f);
      prev_a = b->step(x_ext, b_dE, b_E, true, false).emitted_idx;
      prev_dE = 0.0;
    }
    if (completed) { consec_ok++; if (consec_ok >= 2) break; }
    else consec_ok = 0;
  }

  char buf[16] = {0}; float pv = 0.0f; int lat = -1;
  int n = ift6_brain_query_seq(handle, key, key_len, resp_w, val_len, 0, 1, buf, &pv, &lat);
  if (out_rounds_used) *out_rounds_used = used;
  if (out_recall_buf) std::memcpy(out_recall_buf, buf, size_t(n + 1));
  if (out_peak_voc)   *out_peak_voc = pv;
  return (n == val_len && std::memcmp(buf, val, size_t(val_len)) == 0) ? 1 : 0;
}

void ift6_brain_teach_pointer(void *handle, const char *ptr_key, int ptr_len,
                              const char *dst_key, int dst_len, int repeats) {
  auto *b = static_cast<AdultNVMeV17Brain<96> *>(handle);
  if (!b) return;
  const char *sep = " quiet river stone. ";
  float x_ext[AdultNVMeV17Brain<96>::N_BND];
  int rep = std::max(1, std::min(repeats, 20));
  for (int r = 0; r < rep; ++r) {
    b->reset_fast_activity_for_probe();
    int prev_a = -1;
    for (const char *p = sep; *p; ++p) {
      build_x_ext_m96(uint8_t(*p), -1, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    build_x_ext_m96(uint8_t('>'), -1, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    build_x_ext_m96(0, -1, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    for (int k = 0; k < ptr_len; ++k) {
      build_x_ext_m96(uint8_t(ptr_key[k]), -1, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    build_x_ext_m96(0, -1, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    for (int k = 0; k < dst_len; ++k) {
      build_x_ext_m96(uint8_t(dst_key[k]), -1, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    build_x_ext_m96(0, -1, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    for (const char *p = " clear sky. "; *p; ++p) {
      build_x_ext_m96(uint8_t(*p), -1, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
  }
}

} // extern "C"
