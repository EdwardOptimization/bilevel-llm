// ============================================================================
// Starship IFT-7 C++17 Engine — Frozen H={16,32} StreamLM v19 / v17 / v16:
//   - Check 1: Exact 0.000e+00 Bit Parity vs StreamLM v19 (M1 + Lamina-PV) & v17
//   - Check 2 & 3: >= 1,000 B/s & Cold-Birth Deep Reachability @ N=262,144 NVMe
//   - IFT-7A: 2x2 Runtime Physics Ablation (Spinal vs M1 Cortical-Routed Efference
//             x Stateless vs v20 Somatic Readout) on M=96 L=1..4 ASCII Words
//             (1/84,934,656 blind chance!) + Shared-Bigram Collision Telemetry
//   - IFT-7B: Zero-Weight-Copy Adult Brain Forking (< 0.1s) & Pure Acoustic/ASCII
//             Peer-to-Peer Cultural Teaching + Adversarial Liar Jamming
// Strictly CPU + NVMe ONLY (OMP_NUM_THREADS=12). Zero DNA Evolution/Edits.
// ============================================================================

#include "../core/nvme_v19_living_brain_ift7.hpp"
#include <chrono>
#include <string>

using namespace ift7;

static constexpr uint8_t CAT_1HOP      = 0;
static constexpr uint8_t CAT_UNKNOWN   = 1;
static constexpr uint8_t CAT_POST_MUT  = 2;
static constexpr uint8_t CAT_2HOP      = 3;
static constexpr uint8_t CAT_MULTI_TR  = 4;
static constexpr uint8_t CAT_3HOP      = 8;
static constexpr uint8_t CAT_2HOP_LATE = 9;
static constexpr uint8_t CAT_3HOP_LATE = 10;

struct ParityResult7 {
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

struct DeepReachabilityResult7 {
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

struct Ascii4CharMetrics7 {
  float acc_l1, acc_l2, acc_l3, acc_l4;
  float late_acc_l1, late_acc_l2, late_acc_l3, late_acc_l4;
  float acc_l3_c1, acc_l3_p2;
  float acc_l4_c1, acc_l4_p2, acc_l4_p3;
  float late_acc_l4_p2, late_acc_l4_p3;
  float bigram_hijack_rate;      // fraction of L=3/4 misses hijacked by a competitor bigram
  float bigram_hijack_all_rate;  // fraction of all L=3/4 queries hijacked by competitor bigram
  float unknown_silence, prose_silence;
  float deep_interior_frac, mean_active_hid, mean_deep_hid;
  float g_inh_final, g_inh_deep_final;
  float w_sat_127_pct, s2_consol_pct;
  float spinal_edges_l1;
  float bytes_per_sec, wall_sec;
  int   spinal_edges_nonzero;
  int   l1_tot, l1_ok, l2_tot, l2_ok;
  int   l3_tot, l3_ok, l3_c1_ok, l3_p2_ok;
  int   l4_tot, l4_ok, l4_c1_ok, l4_p2_ok, l4_p3_ok;
  int   late_l4_tot, late_l4_ok, late_l4_p2_ok, late_l4_p3_ok;
  int   hijack_hits, hijack_miss_denom, hijack_all_denom;
  int   unk_tot, unk_sil;
  int   repro_total, resusc_total;
};

struct StreamEvalMetrics7 {
  float acc_1hop, acc_2hop, acc_trust, unknown_silence, prose_silence;
  float mean_active_hid, mean_deep_hid, g_inh_final, g_inh_deep_final;
  float w_sat_127_pct, bytes_per_sec, wall_sec;
  int   q1_tot, q1_ok, q2_tot, q2_ok, qtr_tot, qtr_ok;
  int   unk_tot, unk_sil, repro_total, resusc_total;
};

static inline EnergyConfigV17 stage_ecfg_v19(int stage, float ramp) {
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

static inline float food_for_cat_v19(const EnergyConfigV17 &ecfg, uint8_t cat) {
  if (cat == CAT_2HOP || cat == CAT_2HOP_LATE) return ecfg.E_food_2hop;
  if (cat == CAT_3HOP || cat == CAT_3HOP_LATE) return ecfg.E_food_3hop;
  return ecfg.E_food;
}
static inline float seq_terminal_food_v19(float e_base, int L) {
  if (L <= 1) return e_base;
  if (L == 2) return 3.2f * e_base;
  if (L == 3) return 6.0f * e_base;
  return 9.5f * e_base; // L == 4 terminal word payoff
}
static inline float miss_effort_loss_v19(const EnergyConfigV17 &ecfg, uint8_t cat, int L) {
  if (L >= 2) return 2.0f;
  if (cat == CAT_2HOP || cat == CAT_2HOP_LATE) return 7.8f;
  if (cat == CAT_3HOP || cat == CAT_3HOP_LATE) return 12.2f;
  return ecfg.E_toxin;
}
static inline float extra_babble_loss_ver(const EnergyConfigV17 &ecfg, int L, int ver_mode) {
  if (ver_mode == 19) return (L >= 2) ? 2.5f : (0.35f * ecfg.E_toxin);
  return (L >= 2) ? 2.0f : (0.5f * ecfg.E_toxin);
}

static inline void build_x_ext_m8(uint8_t u8, const float *spk4, int prev_spoke_act, bool eff_on, float *x_ext) {
  uint8_t u8_coch = (u8 == 0 && prev_spoke_act >= 0) ? port_idx_to_char(prev_spoke_act, 8) : u8;
  encode_cochlea(u8_coch, x_ext);
  int act_in = action_index_of_byte_8(u8);
  for (int a = 0; a < 8; ++a) x_ext[OFF_PHON + a] = (act_in == a) ? 1.0f : 0.0f;
  if (spk4) { for (int s = 0; s < N_SPK; ++s) x_ext[56 + s] = spk4[s]; }
  else      { for (int s = 0; s < N_SPK; ++s) x_ext[56 + s] = 0.0f; }
  float p_amp = eff_on ? 1.0f : 0.35f;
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

static inline void build_x_ext_m96(uint8_t u8, int demo_motor_idx, const float *spk4,
                                   int prev_spoke_act, bool eff_on, float *x_ext) {
  std::memset(x_ext, 0, size_t(AdultNVMeV19Brain<96>::N_BND) * sizeof(float));
  uint8_t u8_coch = (u8 == 0 && prev_spoke_act >= 0) ? port_idx_to_char(prev_spoke_act, 96) : u8;
  if (u8_coch != 0) encode_cochlea(u8_coch, x_ext);
  if (demo_motor_idx >= 0 && demo_motor_idx < 96) x_ext[OFF_PHON + demo_motor_idx] = 1.0f;
  if (spk4) {
    for (int s = 0; s < N_SPK; ++s) x_ext[AdultNVMeV19Brain<96>::OFF_SPK + s] = spk4[s];
  }
  float p_amp = eff_on ? 1.0f : 0.35f;
  if (prev_spoke_act >= 0 && prev_spoke_act < 96) {
    float ang = (6.28318530718f / 96.0f) * float(prev_spoke_act);
    x_ext[AdultNVMeV19Brain<96>::OFF_PROP + 0] = p_amp;
    x_ext[AdultNVMeV19Brain<96>::OFF_PROP + 1] = p_amp * std::cos(ang);
    x_ext[AdultNVMeV19Brain<96>::OFF_PROP + 2] = p_amp * std::sin(ang);
  }
}

extern "C" {

// Check 1: Exact T=500 StreamLM v19 & v17 Parity Gate (0.000e+00!)
int ift7_parity_eval(
    const float *dna_raw, int hc, int hl, int ver_mode,
    int n_max, int n_init_hid, int stage, float ramp,
    uint64_t base_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int8_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq,
    int num_wins, ParityResult7 *out_res)
{
  EnergyConfigV17 ecfg = stage_ecfg_v19(stage, ramp);
  uint64_t s0_seed = mix64(base_seed ^ 0x9e3779b97f4a7c15ULL);
  DenseParityBrainV19 brain;
  brain.init_birth(n_max, n_init_hid, dna_raw, hc, hl, s0_seed, ecfg, ver_mode);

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
        else { R_loss = extra_babble_loss_ver(ecfg, L, ver_mode); curr_win_failed = true; }
      } else {
        // NOTE: v17/v19 reference buffers use stride 3 for win_tgt_seq
        int tgt = int(win_tgt_seq[wid * 3 + curr_win_step]);
        if (tgt >= 0 && pred == tgt) {
          curr_win_step++;
          if (curr_win_step == L) R_gain = seq_terminal_food_v19(food_for_cat_v19(ecfg, cat), L);
        } else {
          R_loss = miss_effort_loss_v19(ecfg, cat, L);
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
  ParityResult7 r{};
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

// Check 2 & 3: Dynamic Throughput (>= 1,000 B/s) & Cold-Birth Deep Reachability @ N=262,144 NVMe
int ift7_probe_deep_and_speed(
    const float *dna_raw, int hc, int hl,
    int n_total, int pv_mode, int eff_on, int m1_on, int v19_cc, int num_threads,
    const char *nvme_path, int T_reach, int T_speed,
    const uint8_t *u8_seq, DeepReachabilityResult7 *out_r)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v19(3, 1.0f);
  ecfg.C_basal = 0.052f; ecfg.E_food = 28.0f; ecfg.E_food_2hop = 52.0f; ecfg.E_food_3hop = 84.0f; ecfg.E_toxin = 14.0f;

  AdultNVMeV19Brain<8> brain;
  if (!brain.init_adult(nvme_path, n_total, pv_mode, eff_on != 0, m1_on != 0, false, v19_cc != 0,
                        true, 4, dna_raw, hc, hl, 20260701ULL, ecfg, SLM17_POST_CA_CUT))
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

  const int T_warm = 250;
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

  DeepReachabilityResult7 r{};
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

// ============================================================================
// IFT-7A: 2x2 Runtime Physics Ablation on M=96 L=1..4 Printable-ASCII Words
//         + Shared-Bigram Collision & Spinal-Edge Diagnostics!
// ============================================================================
int ift7_run_4char_ablation(
    const float *dna_raw, int hc, int hl,
    int n_total, int pv_mode, int eff_on, int m1_on, int som_on, int v19_cc,
    uint64_t seed, int num_threads,
    int T,
    const uint8_t *u8_seq,
    const int16_t *demo_idx,
    const int32_t *win_id_seq,
    const int16_t *win_tgt_seq, // [num_wins * 4]
    const uint8_t *win_len_seq,
    const uint8_t *win_cat_seq,
    int num_wins,
    int num_comp_bigrams,
    const int16_t *comp_bigrams, // [num_comp_bigrams * 2] shared competitor bigrams (port indices)
    const char *save_ckpt_or_null,
    Ascii4CharMetrics7 *out_m)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v19(1, 1.0f);
  ecfg.C_basal = 0.052f; ecfg.E_food = 28.0f; ecfg.E_toxin = 14.0f;

  AdultNVMeV19Brain<96> brain;
  if (!brain.init_adult(nullptr, n_total, pv_mode, eff_on != 0, m1_on != 0, som_on != 0, v19_cc != 0,
                        true, 4, dna_raw, hc, hl, seed, ecfg, SLM17_POST_CA_CUT))
    return -1;

  auto t0 = std::chrono::steady_clock::now();
  double E = ecfg.E_init, prev_dE = 0.0;
  int prev_action = -1, repro = 0, resusc = 0;
  int last_seen_win = -1, curr_win_step = 0;
  bool curr_win_failed = false, curr_win_spoke = false, curr_win_late = false, curr_win_exact = false;
  int curr_emitted[8]; int curr_emitted_n = 0;

  int l1_t=0, l1_ok=0, l2_t=0, l2_ok=0;
  int l3_t=0, l3_ok=0, l3_c1=0, l3_p2=0;
  int l4_t=0, l4_ok=0, l4_c1=0, l4_p2=0, l4_p3=0;
  int ll1_t=0, ll1_ok=0, ll2_t=0, ll2_ok=0, ll3_t=0, ll3_ok=0;
  int ll4_t=0, ll4_ok=0, ll4_p2=0, ll4_p3=0;
  int hj_hits=0, hj_miss_den=0, hj_all_den=0;
  int unk_t=0, unk_sil=0, prose_t=0, prose_sil=0;
  long long hid_sum = 0, deep_sum = 0;
  float x_ext[AdultNVMeV19Brain<96>::N_BND];

  auto contains_bigram_in_tgt = [&](int wid, int L, int b0, int b1) -> bool {
    for (int s = 0; s + 1 < L; ++s) {
      if (int(win_tgt_seq[wid * MAX_SEQ_LEN + s]) == b0 &&
          int(win_tgt_seq[wid * MAX_SEQ_LEN + s + 1]) == b1) return true;
    }
    return false;
  };

  auto finish_win = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    uint8_t c = win_cat_seq[wid];
    int L = int(win_len_seq[wid]);
    if (c == CAT_UNKNOWN && !curr_win_spoke) unk_sil++;
    if (c == CAT_1HOP && L >= 3) {
      hj_all_den++;
      if (!curr_win_exact) {
        hj_miss_den++;
        bool hijacked = false;
        for (int s = 0; s + 1 < curr_emitted_n && !hijacked; ++s) {
          int e0 = curr_emitted[s], e1 = curr_emitted[s + 1];
          // A competitor bigram hijack occurs when the brain emits a known interior bigram
          // from ANOTHER word (not present in this window's own target!)
          for (int k = 0; k < num_comp_bigrams; ++k) {
            int b0 = int(comp_bigrams[k * 2 + 0]);
            int b1 = int(comp_bigrams[k * 2 + 1]);
            if (e0 == b0 && e1 == b1 && !contains_bigram_in_tgt(wid, L, b0, b1)) {
              hijacked = true; break;
            }
          }
        }
        if (hijacked) hj_hits++;
      }
    }
  };

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (last_seen_win >= 0) finish_win(last_seen_win);
      if (wid >= 0 && wid < num_wins) {
        curr_win_step = 0; curr_win_failed = false; curr_win_spoke = false; curr_win_exact = false;
        curr_win_late = (t >= T / 2);
        curr_emitted_n = 0;
        uint8_t c = win_cat_seq[wid];
        int L = int(win_len_seq[wid]);
        if (c == CAT_UNKNOWN) unk_t++;
        else if (c == CAT_1HOP) {
          if (L == 1)      { l1_t++; if (curr_win_late) ll1_t++; }
          else if (L == 2) { l2_t++; if (curr_win_late) ll2_t++; }
          else if (L == 3) { l3_t++; if (curr_win_late) ll3_t++; }
          else if (L == 4) { l4_t++; if (curr_win_late) ll4_t++; }
        }
      }
      last_seen_win = wid;
    }

    build_x_ext_m96(u8_seq[t], int(demo_idx[t]), nullptr, prev_action, eff_on != 0, x_ext);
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
      if (curr_emitted_n < 8) curr_emitted[curr_emitted_n++] = si.emitted_idx;
      int L = int(win_len_seq[wid]);
      uint8_t c = win_cat_seq[wid];
      if (curr_win_failed || curr_win_step >= L) {
        if (L == 0 && !curr_win_failed) { R_loss = double(ecfg.E_toxin); curr_win_failed = true; }
        else { R_loss = double(extra_babble_loss_ver(ecfg, L, m1_on ? 19 : 17)); curr_win_failed = true; }
      } else {
        int tgt = int(win_tgt_seq[wid * MAX_SEQ_LEN + curr_win_step]);
        if (tgt >= 0 && si.emitted_idx == tgt) {
          if (c == CAT_1HOP && L == 3) {
            if (curr_win_step == 0) l3_c1++;
            if (curr_win_step == 1) l3_p2++;
          } else if (c == CAT_1HOP && L == 4) {
            if (curr_win_step == 0) l4_c1++;
            if (curr_win_step == 1) { l4_p2++; if (curr_win_late) ll4_p2++; }
            if (curr_win_step == 2) { l4_p3++; if (curr_win_late) ll4_p3++; }
          }
          curr_win_step++;
          if (curr_win_step == L) {
            curr_win_exact = true;
            R_gain = double(seq_terminal_food_v19(food_for_cat_v19(ecfg, c), L));
            if (c == CAT_1HOP) {
              if (L == 1)      { l1_ok++; if (curr_win_late) ll1_ok++; }
              else if (L == 2) { l2_ok++; if (curr_win_late) ll2_ok++; }
              else if (L == 3) { l3_ok++; if (curr_win_late) ll3_ok++; }
              else if (L == 4) { l4_ok++; if (curr_win_late) ll4_ok++; }
            }
          }
        } else {
          R_loss = double(miss_effort_loss_v19(ecfg, c, L));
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
  double sp_l1 = 0.0;
  int sp_nz = brain.count_spinal_bigram_edges(&sp_l1);
  if (save_ckpt_or_null && save_ckpt_or_null[0] != '\0') {
    brain.reset_fast_activity_for_probe();
    if (!brain.save_checkpoint(save_ckpt_or_null)) return -2;
  }

  if (out_m) {
    Ascii4CharMetrics7 m{};
    m.acc_l1        = l1_t  ? float(l1_ok)  / float(l1_t)  : 0.0f;
    m.acc_l2        = l2_t  ? float(l2_ok)  / float(l2_t)  : 0.0f;
    m.acc_l3        = l3_t  ? float(l3_ok)  / float(l3_t)  : 0.0f;
    m.acc_l4        = l4_t  ? float(l4_ok)  / float(l4_t)  : 0.0f;
    m.late_acc_l1   = ll1_t ? float(ll1_ok) / float(ll1_t) : 0.0f;
    m.late_acc_l2   = ll2_t ? float(ll2_ok) / float(ll2_t) : 0.0f;
    m.late_acc_l3   = ll3_t ? float(ll3_ok) / float(ll3_t) : 0.0f;
    m.late_acc_l4   = ll4_t ? float(ll4_ok) / float(ll4_t) : 0.0f;
    m.acc_l3_c1     = l3_t  ? float(l3_c1)  / float(l3_t)  : 0.0f;
    m.acc_l3_p2     = l3_t  ? float(l3_p2)  / float(l3_t)  : 0.0f;
    m.acc_l4_c1     = l4_t  ? float(l4_c1)  / float(l4_t)  : 0.0f;
    m.acc_l4_p2     = l4_t  ? float(l4_p2)  / float(l4_t)  : 0.0f;
    m.acc_l4_p3     = l4_t  ? float(l4_p3)  / float(l4_t)  : 0.0f;
    m.late_acc_l4_p2 = ll4_t ? float(ll4_p2) / float(ll4_t) : 0.0f;
    m.late_acc_l4_p3 = ll4_t ? float(ll4_p3) / float(ll4_t) : 0.0f;
    m.bigram_hijack_rate     = hj_miss_den ? float(hj_hits) / float(hj_miss_den) : 0.0f;
    m.bigram_hijack_all_rate = hj_all_den  ? float(hj_hits) / float(hj_all_den)  : 0.0f;
    m.unknown_silence    = unk_t ? float(unk_sil) / float(unk_t) : 1.0f;
    m.prose_silence      = prose_t ? float(prose_sil) / float(prose_t) : 1.0f;
    m.deep_interior_frac = float(st.deep_interior_frac);
    m.mean_active_hid    = float(double(hid_sum) / double(std::max(1, T)));
    m.mean_deep_hid      = float(double(deep_sum) / double(std::max(1, T)));
    m.g_inh_final        = brain.g_inh;
    m.g_inh_deep_final   = brain.g_inh_deep;
    m.w_sat_127_pct      = float(st.w_sat_127_pct);
    m.s2_consol_pct      = float(st.s2_consol_pct);
    m.spinal_edges_nonzero = sp_nz;
    m.spinal_edges_l1      = float(sp_l1);
    m.bytes_per_sec      = float(double(T) / std::max(1e-6, wall));
    m.wall_sec           = float(wall);
    m.l1_tot=l1_t; m.l1_ok=l1_ok; m.l2_tot=l2_t; m.l2_ok=l2_ok;
    m.l3_tot=l3_t; m.l3_ok=l3_ok; m.l3_c1_ok=l3_c1; m.l3_p2_ok=l3_p2;
    m.l4_tot=l4_t; m.l4_ok=l4_ok; m.l4_c1_ok=l4_c1; m.l4_p2_ok=l4_p2; m.l4_p3_ok=l4_p3;
    m.late_l4_tot=ll4_t; m.late_l4_ok=ll4_ok; m.late_l4_p2_ok=ll4_p2; m.late_l4_p3_ok=ll4_p3;
    m.hijack_hits=hj_hits; m.hijack_miss_denom=hj_miss_den; m.hijack_all_denom=hj_all_den;
    m.unk_tot=unk_t; m.unk_sil=unk_sil; m.repro_total=repro; m.resusc_total=resusc;
    *out_m = m;
  }
  return 0;
}

// ============================================================================
// Persistent Adult Brain Lifecycle, Instant Fork (< 0.1s), Stream Execution,
// Peer-to-Peer Cultural Teaching & Interactive CLI (`talk_to_brain_v7.py`)
// ============================================================================
void *ift7_brain_create(
    const float *dna_raw, int hc, int hl,
    int n_total, int pv_mode, int eff_on, int m1_on, int som_on, int v19_cc,
    uint64_t seed, int num_threads, const char *nvme_path_or_null)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v19(3, 1.0f);
  ecfg.C_basal = 0.052f; ecfg.E_food = 28.0f; ecfg.E_food_2hop = 52.0f; ecfg.E_food_3hop = 84.0f; ecfg.E_toxin = 14.0f;
  auto *b = new AdultNVMeV19Brain<96>();
  if (!b->init_adult(nvme_path_or_null, n_total, pv_mode, eff_on != 0, m1_on != 0, som_on != 0, v19_cc != 0,
                     true, 4, dna_raw, hc, hl, seed, ecfg, SLM17_POST_CA_CUT)) {
    delete b; return nullptr;
  }
  return static_cast<void *>(b);
}

void *ift7_brain_fork(void *src_handle, const char *nvme_path_or_null, int num_threads, double *out_fork_sec) {
  if (!src_handle) return nullptr;
  if (num_threads > 0) omp_set_num_threads(num_threads);
  auto *src = static_cast<AdultNVMeV19Brain<96> *>(src_handle);
  auto t0 = std::chrono::steady_clock::now();
  auto *dst = new AdultNVMeV19Brain<96>();
  if (!dst->fork_from(*src, nvme_path_or_null)) { delete dst; return nullptr; }
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (out_fork_sec) *out_fork_sec = wall;
  return static_cast<void *>(dst);
}

void *ift7_brain_load(const char *path, int num_threads) {
  if (num_threads > 0) omp_set_num_threads(num_threads);
  auto *b = new AdultNVMeV19Brain<96>();
  if (!b->load_checkpoint(path)) { delete b; return nullptr; }
  return static_cast<void *>(b);
}
void ift7_brain_free(void *handle) {
  if (handle) delete static_cast<AdultNVMeV19Brain<96> *>(handle);
}
int ift7_brain_save(void *handle, const char *path) {
  auto *b = static_cast<AdultNVMeV19Brain<96> *>(handle);
  if (!b) return 0;
  b->reset_fast_activity_for_probe();
  return b->save_checkpoint(path) ? 1 : 0;
}
void ift7_brain_info(void *handle, int *out_n, int *out_h, int *out_pv, int *out_flags,
                     uint64_t *out_tick, float *out_ginh, float *out_deep_frac, float *out_w127,
                     int *out_spinal_nz) {
  auto *b = static_cast<AdultNVMeV19Brain<96> *>(handle);
  if (!b) return;
  NVMeStats6 st = b->measure_stats();
  if (out_n)         *out_n         = b->N_total;
  if (out_h)         *out_h         = b->dna.H_c;
  if (out_pv)        *out_pv        = b->pv_mode;
  if (out_flags)     *out_flags     = (b->efference_on ? 1 : 0) | (b->m1_cortical_eff ? 2 : 0) | (b->somatic_readout ? 4 : 0);
  if (out_tick)      *out_tick      = b->tick;
  if (out_ginh)      *out_ginh      = b->g_inh;
  if (out_deep_frac) *out_deep_frac = float(st.deep_interior_frac);
  if (out_w127)      *out_w127      = float(st.w_sat_127_pct);
  if (out_spinal_nz) *out_spinal_nz = b->count_spinal_bigram_edges();
}

// Run any continuous M=96 stream (with optional 4-speaker channels & plasticity toggle) on a live brain
int ift7_brain_run_stream(
    void *handle, int num_threads, int plasticity_on, int reset_fast_before,
    int T,
    const uint8_t *u8_seq,
    const int16_t *demo_idx,
    const float   *spk_seq, // nullable; if non-null, [T * 4]
    const int32_t *win_id_seq,
    const int16_t *win_tgt_seq, // [num_wins * 4]
    const uint8_t *win_len_seq,
    const uint8_t *win_cat_seq,
    int num_wins,
    StreamEvalMetrics7 *out_m)
{
  auto *b = static_cast<AdultNVMeV19Brain<96> *>(handle);
  if (!b) return -1;
  if (num_threads > 0) omp_set_num_threads(num_threads);

  FastStateSnapshot6 snap;
  if (!plasticity_on) snap = b->take_fast_snapshot();
  if (reset_fast_before || !plasticity_on) b->reset_fast_activity_for_probe();

  auto t0 = std::chrono::steady_clock::now();
  double E = b->ecfg.E_init, prev_dE = 0.0;
  int prev_action = -1, repro = 0, resusc = 0;
  int last_seen_win = -1, curr_win_step = 0;
  bool curr_win_failed = false, curr_win_spoke = false;
  int q1_t=0, q1_ok=0, q2_t=0, q2_ok=0, qtr_t=0, qtr_ok=0, unk_t=0, unk_sil=0, prose_t=0, prose_sil=0;
  long long hid_sum = 0, deep_sum = 0;
  float x_ext[AdultNVMeV19Brain<96>::N_BND];

  for (int t = 0; t < T; ++t) {
    int wid = win_id_seq ? int(win_id_seq[t]) : -1;
    if (wid != last_seen_win) {
      if (last_seen_win >= 0 && last_seen_win < num_wins && win_cat_seq[last_seen_win] == CAT_UNKNOWN && !curr_win_spoke)
        unk_sil++;
      if (wid >= 0 && wid < num_wins) {
        curr_win_step = 0; curr_win_failed = false; curr_win_spoke = false;
        uint8_t c = win_cat_seq[wid];
        if (c == CAT_UNKNOWN) unk_t++;
        else if (c == CAT_1HOP) q1_t++;
        else if (c == CAT_2HOP || c == CAT_2HOP_LATE) q2_t++;
        else if (c == CAT_MULTI_TR) qtr_t++;
      }
      last_seen_win = wid;
    }
    const float *sp = spk_seq ? &spk_seq[size_t(t) * 4] : nullptr;
    build_x_ext_m96(u8_seq[t], demo_idx ? int(demo_idx[t]) : -1, sp, prev_action, b->efference_on, x_ext);
    float b_dE = plasticity_on ? tanhf_c(float(prev_dE) * 0.1f) : 0.0f;
    float b_E  = plasticity_on ? clampf(float((E - double(b->ecfg.E_init)) / double(b->ecfg.E_init)), -1.0f, 2.0f) : 0.0f;
    StepTelemetry6 si = b->step(x_ext, b_dE, b_E, plasticity_on != 0, false);
    hid_sum += si.n_hid_firing; deep_sum += si.n_deep_firing;

    bool spoke = (si.emitted_idx >= 0);
    prev_action = si.emitted_idx;

    double R_gain = 0.0, R_loss = 0.0;
    if (wid < 0) { prose_t++; if (!spoke) prose_sil++; }
    else if (wid < num_wins && spoke) {
      curr_win_spoke = true;
      int L = int(win_len_seq[wid]);
      uint8_t c = win_cat_seq[wid];
      if (curr_win_failed || curr_win_step >= L) {
        if (L == 0 && !curr_win_failed) { R_loss = double(b->ecfg.E_toxin); curr_win_failed = true; }
        else { R_loss = double(extra_babble_loss_ver(b->ecfg, L, b->m1_cortical_eff ? 19 : 17)); curr_win_failed = true; }
      } else {
        int tgt = int(win_tgt_seq[wid * MAX_SEQ_LEN + curr_win_step]);
        if (tgt >= 0 && si.emitted_idx == tgt) {
          curr_win_step++;
          if (curr_win_step == L) {
            R_gain = double(seq_terminal_food_v19(food_for_cat_v19(b->ecfg, c), L));
            if (c == CAT_1HOP) q1_ok++;
            else if (c == CAT_2HOP || c == CAT_2HOP_LATE) q2_ok++;
            else if (c == CAT_MULTI_TR) qtr_ok++;
          }
        } else {
          R_loss = double(miss_effort_loss_v19(b->ecfg, c, L));
          curr_win_failed = true;
        }
      }
    }
    if (plasticity_on) {
      double dE = R_gain - R_loss - double(b->ecfg.C_basal) - si.brain_atp - (spoke ? double(b->ecfg.C_speak_ATP) : 0.0);
      E += dE; prev_dE = dE;
      while (E >= double(b->ecfg.E_cap)) { E -= double(b->ecfg.E_export); repro++; }
      if (E <= 0.0) { resusc++; E = double(b->ecfg.E_init); prev_dE = 0.0; }
    }
  }
  if (last_seen_win >= 0 && last_seen_win < num_wins && win_cat_seq[last_seen_win] == CAT_UNKNOWN && !curr_win_spoke)
    unk_sil++;

  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (!plasticity_on) b->restore_fast_snapshot(snap);

  if (out_m) {
    NVMeStats6 st = b->measure_stats();
    StreamEvalMetrics7 m{};
    m.acc_1hop        = q1_t ? float(q1_ok) / float(q1_t) : 0.0f;
    m.acc_2hop        = q2_t ? float(q2_ok) / float(q2_t) : 0.0f;
    m.acc_trust       = qtr_t ? float(qtr_ok) / float(qtr_t) : 0.0f;
    m.unknown_silence = unk_t ? float(unk_sil) / float(unk_t) : 1.0f;
    m.prose_silence   = prose_t ? float(prose_sil) / float(prose_t) : 1.0f;
    m.mean_active_hid = float(double(hid_sum) / double(std::max(1, T)));
    m.mean_deep_hid   = float(double(deep_sum) / double(std::max(1, T)));
    m.g_inh_final     = b->g_inh;
    m.g_inh_deep_final= b->g_inh_deep;
    m.w_sat_127_pct   = float(st.w_sat_127_pct);
    m.bytes_per_sec   = float(double(T) / std::max(1e-6, wall));
    m.wall_sec        = float(wall);
    m.q1_tot=q1_t; m.q1_ok=q1_ok; m.q2_tot=q2_t; m.q2_ok=q2_ok;
    m.qtr_tot=qtr_t; m.qtr_ok=qtr_ok; m.unk_tot=unk_t; m.unk_sil=unk_sil;
    m.repro_total=repro; m.resusc_total=resusc;
    *out_m = m;
  }
  return 0;
}

int ift7_brain_query_seq(void *handle, const char *key, int key_len,
                         int resp_ticks, int max_chars, int plasticity_on, int reset_fast,
                         char *out_buf, float *out_peak_voc, int *out_first_lat) {
  auto *b = static_cast<AdultNVMeV19Brain<96> *>(handle);
  if (!b) return 0;
  FastStateSnapshot6 snap;
  if (!plasticity_on) snap = b->take_fast_snapshot();
  float x_ext[AdultNVMeV19Brain<96>::N_BND];
  if (reset_fast) {
    b->reset_fast_activity_for_probe();
    const char *warmup = " quiet valley water. ";
    for (const char *p = warmup; *p; ++p) {
      build_x_ext_m96(uint8_t(*p), -1, nullptr, -1, b->efference_on, x_ext);
      b->step(x_ext, 0.0f, 0.0f, false, false);
    }
  }
  int prev_a = -1;
  build_x_ext_m96(uint8_t('?'), -1, nullptr, prev_a, b->efference_on, x_ext);
  prev_a = b->step(x_ext, 0.0f, 0.0f, plasticity_on != 0, false).emitted_idx;
  for (int k = 0; k < key_len; ++k) {
    build_x_ext_m96(uint8_t(key[k]), -1, nullptr, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, plasticity_on != 0, false).emitted_idx;
  }
  build_x_ext_m96(0, -1, nullptr, prev_a, b->efference_on, x_ext);
  prev_a = b->step(x_ext, 0.0f, 0.0f, plasticity_on != 0, false).emitted_idx;

  std::string out;
  float peak_v = 0.0f;
  int first_lat = -1;
  int rt = std::max(1, std::min(resp_ticks, 16));
  int mc = std::max(1, std::min(max_chars, 8));
  for (int w = 0; w < rt; ++w) {
    build_x_ext_m96(0, -1, nullptr, prev_a, b->efference_on, x_ext);
    StepTelemetry6 si = b->step(x_ext, 0.0f, 0.0f, plasticity_on != 0, false);
    if (si.best_voc > peak_v) peak_v = si.best_voc;
    prev_a = si.emitted_idx;
    if (si.emitted_idx >= 0) {
      if (first_lat < 0) first_lat = w;
      out.push_back(char(si.emitted_byte));
      if (int(out.size()) >= mc) break;
    }
  }
  if (!plasticity_on) b->restore_fast_snapshot(snap);
  int n = int(out.size());
  if (out_buf && n > 0) std::memcpy(out_buf, out.data(), size_t(n));
  if (out_buf) out_buf[n] = '\0';
  if (out_peak_voc)  *out_peak_voc  = peak_v;
  if (out_first_lat) *out_first_lat = first_lat;
  return n;
}

// Pure passive acoustic listening to a peer's spoken ASCII utterance (ZERO oracle food, ZERO weight copy!)
void ift7_brain_listen_utterance(void *handle, const char *key, int key_len,
                                 const char *val, int val_len, int spk_id, int repeats) {
  auto *b = static_cast<AdultNVMeV19Brain<96> *>(handle);
  if (!b || val_len <= 0 || val_len > MAX_SEQ_LEN) return;
  float spk4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (spk_id >= 0 && spk_id < 4) spk4[spk_id] = 1.0f;
  const float *sp = (spk_id >= 0 && spk_id < 4) ? spk4 : nullptr;
  const char *sep = " steady ridge light. ";
  float x_ext[AdultNVMeV19Brain<96>::N_BND];
  int rep = std::max(1, std::min(repeats, 30));
  for (int r = 0; r < rep; ++r) {
    int prev_a = -1;
    for (const char *p = sep; *p; ++p) {
      build_x_ext_m96(uint8_t(*p), -1, nullptr, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    for (int k = 0; k < key_len; ++k) {
      build_x_ext_m96(uint8_t(key[k]), -1, sp, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    for (int g = 0; g < 2; ++g) {
      build_x_ext_m96(0, -1, sp, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    for (int s = 0; s < val_len; ++s) {
      int pidx = char_to_port_idx(uint8_t(val[s]), 96);
      build_x_ext_m96(uint8_t(val[s]), pidx, sp, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    for (const char *p = " calm wind. "; *p; ++p) {
      build_x_ext_m96(uint8_t(*p), -1, nullptr, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
  }
}

int ift7_brain_teach_seq(void *handle, const char *key, int key_len,
                         const char *val, int val_len, int max_rounds,
                         int *out_rounds_used, char *out_recall_buf, float *out_peak_voc) {
  auto *b = static_cast<AdultNVMeV19Brain<96> *>(handle);
  if (!b || val_len <= 0 || val_len > MAX_SEQ_LEN) return 0;
  int tgt[MAX_SEQ_LEN];
  for (int s = 0; s < val_len; ++s) {
    tgt[s] = char_to_port_idx(uint8_t(val[s]), 96);
    if (tgt[s] < 0) return 0;
  }
  double E = b->ecfg.E_init;
  int used = 0, consec_ok = 0;
  const char *sep = " steady ridge light. ";
  float x_ext[AdultNVMeV19Brain<96>::N_BND];
  int resp_w = (val_len >= 3) ? 12 : ((val_len == 2) ? 8 : 4);

  for (int r = 0; r < max_rounds; ++r) {
    used = r + 1;
    b->reset_fast_activity_for_probe();
    int prev_a = -1;
    for (const char *p = sep; *p; ++p) {
      build_x_ext_m96(uint8_t(*p), -1, nullptr, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    for (int k = 0; k < key_len; ++k) {
      build_x_ext_m96(uint8_t(key[k]), -1, nullptr, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    for (int g = 0; g < 2; ++g) {
      build_x_ext_m96(0, -1, nullptr, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    for (int s = 0; s < val_len; ++s) {
      build_x_ext_m96(uint8_t(val[s]), tgt[s], nullptr, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    for (const char *p = " calm wind. "; *p; ++p) {
      build_x_ext_m96(uint8_t(*p), -1, nullptr, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    build_x_ext_m96(uint8_t('?'), -1, nullptr, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    for (int k = 0; k < key_len; ++k) {
      build_x_ext_m96(uint8_t(key[k]), -1, nullptr, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    build_x_ext_m96(0, -1, nullptr, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;

    double prev_dE = 0.0;
    int step_ok = 0;
    bool failed = false, completed = false;
    for (int w = 0; w < resp_w; ++w) {
      build_x_ext_m96(0, -1, nullptr, prev_a, b->efference_on, x_ext);
      float b_dE = tanhf_c(float(prev_dE) * 0.1f);
      float b_E  = clampf(float((E - b->ecfg.E_init) / b->ecfg.E_init), -1.0f, 2.0f);
      StepTelemetry6 si = b->step(x_ext, b_dE, b_E, true, false);
      prev_a = si.emitted_idx;
      double dE = -double(b->ecfg.C_basal) - si.brain_atp;
      if (si.emitted_idx >= 0) {
        dE -= double(b->ecfg.C_speak_ATP);
        if (failed || step_ok >= val_len) {
          dE -= double(extra_babble_loss_ver(b->ecfg, val_len, b->m1_cortical_eff ? 19 : 17)); failed = true;
        } else if (si.emitted_idx == tgt[step_ok]) {
          step_ok++;
          if (step_ok == val_len) { dE += double(seq_terminal_food_v19(28.0f, val_len)); completed = true; }
        } else {
          dE -= double(miss_effort_loss_v19(b->ecfg, CAT_1HOP, val_len)); failed = true;
        }
      }
      E = std::min(double(b->ecfg.E_cap), std::max(10.0, E + dE));
      prev_dE = dE;
    }
    for (int s = 0; s < 3; ++s) {
      build_x_ext_m96(uint8_t(' '), -1, nullptr, prev_a, b->efference_on, x_ext);
      float b_dE = tanhf_c(float(prev_dE) * 0.1f);
      float b_E  = clampf(float((E - b->ecfg.E_init) / b->ecfg.E_init), -1.0f, 2.0f);
      prev_a = b->step(x_ext, b_dE, b_E, true, false).emitted_idx;
      prev_dE = 0.0;
    }
    if (completed) { consec_ok++; if (consec_ok >= 2) break; }
    else consec_ok = 0;
  }

  char buf[16] = {0}; float pv = 0.0f; int lat = -1;
  int n = ift7_brain_query_seq(handle, key, key_len, resp_w, val_len, 0, 1, buf, &pv, &lat);
  if (out_rounds_used) *out_rounds_used = used;
  if (out_recall_buf) std::memcpy(out_recall_buf, buf, size_t(n + 1));
  if (out_peak_voc)   *out_peak_voc = pv;
  return (n == val_len && std::memcmp(buf, val, size_t(val_len)) == 0) ? 1 : 0;
}

void ift7_brain_teach_pointer(void *handle, const char *ptr_key, int ptr_len,
                              const char *dst_key, int dst_len, int repeats) {
  auto *b = static_cast<AdultNVMeV19Brain<96> *>(handle);
  if (!b) return;
  const char *sep = " quiet river stone. ";
  float x_ext[AdultNVMeV19Brain<96>::N_BND];
  int rep = std::max(1, std::min(repeats, 20));
  for (int r = 0; r < rep; ++r) {
    b->reset_fast_activity_for_probe();
    int prev_a = -1;
    for (const char *p = sep; *p; ++p) {
      build_x_ext_m96(uint8_t(*p), -1, nullptr, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    build_x_ext_m96(uint8_t('>'), -1, nullptr, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    build_x_ext_m96(0, -1, nullptr, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    for (int k = 0; k < ptr_len; ++k) {
      build_x_ext_m96(uint8_t(ptr_key[k]), -1, nullptr, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    build_x_ext_m96(0, -1, nullptr, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    for (int k = 0; k < dst_len; ++k) {
      build_x_ext_m96(uint8_t(dst_key[k]), -1, nullptr, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
    build_x_ext_m96(0, -1, nullptr, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    for (const char *p = " clear sky. "; *p; ++p) {
      build_x_ext_m96(uint8_t(*p), -1, nullptr, prev_a, b->efference_on, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
    }
  }
}

} // extern "C"
