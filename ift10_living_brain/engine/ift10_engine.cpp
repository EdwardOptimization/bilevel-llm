// ============================================================================
// Starship IFT-10 Engine: Pure Homogeneous StreamLM v16 (U_DIM=1, 2,008 B) &
//                         StreamLM v22 (U_DIM=4, 2,584 B) Adult NVMe Brain
//                         Strict Single-Pool Non-Negative g_inh >= 0!
// ============================================================================
#include "../core/nvme_v22_vecsoma_ift10.hpp"

#include <chrono>
#include <cstring>
#include <string>

using namespace ift10;

namespace {

static constexpr uint8_t CAT_1HOP     = 0;
static constexpr uint8_t CAT_UNKNOWN  = 1;
static constexpr uint8_t CAT_MUT      = 2;
static constexpr uint8_t CAT_2HOP     = 3;
static constexpr uint8_t CAT_MULTI_TR = 4;
static constexpr uint8_t CAT_3HOP     = 8;
static constexpr uint8_t CAT_2HOP_L   = 9;
static constexpr uint8_t CAT_3HOP_L   = 10;
static constexpr uint8_t CAT_COMP2F   = 11;
static constexpr int     SEQ_CAP      = 4;

static inline EnergyConfigV17 stage_ecfg_v16(int stage, float ramp) {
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

static inline float food_for_cat_v16(const EnergyConfigV17 &e, uint8_t cat) {
  if (cat == CAT_2HOP || cat == CAT_2HOP_L) return e.E_food_2hop;
  if (cat == CAT_3HOP || cat == CAT_3HOP_L) return e.E_food_3hop;
  return e.E_food;
}

static inline float seq_terminal_food_v16(float base_food, int L) {
  if (L <= 1) return base_food;
  if (L == 2) return 3.2f * base_food;
  return 6.0f * base_food;
}

static inline float miss_effort_loss_v16(const EnergyConfigV17 &e, uint8_t cat, int L) {
  if (L >= 2) return 2.0f;
  if (cat == CAT_2HOP || cat == CAT_2HOP_L) return 7.8f;
  if (cat == CAT_3HOP || cat == CAT_3HOP_L) return 12.2f;
  return e.E_toxin;
}

static inline float extra_babble_loss_v16(const EnergyConfigV17 &e, int L) {
  return (L >= 2) ? 2.0f : (0.5f * e.E_toxin);
}

static inline int char_to_port96(uint8_t ch) {
  if (ch >= 32 && ch <= 127) return int(ch) - 32;
  return -1;
}

// Pure v16/v22 acoustic re-afference (0 spinal motor-port writeback: eff_on = false!)
static inline void build_x_ext_m96_pure(uint8_t u8, int demo_idx, int prev_action, float *x_ext) {
  static constexpr int N_BND    = AdultNVMeV17Brain<96, 1>::N_BND;
  static constexpr int OFF_PROP = AdultNVMeV17Brain<96, 1>::OFF_PROP;
  for (int i = 0; i < N_BND; ++i) x_ext[i] = 0.0f;
  uint8_t hear_u8 = u8;
  if (hear_u8 == 0 && prev_action >= 0 && prev_action < 96) hear_u8 = uint8_t(32 + prev_action);
  encode_cochlea(hear_u8, x_ext);
  if (demo_idx >= 0 && demo_idx < 96) x_ext[OFF_PHON + demo_idx] = 1.0f;
  if (prev_action >= 0 && prev_action < 96) {
    float ang = 6.28318530718f * (float(prev_action) / 96.0f);
    x_ext[OFF_PROP + 0] = 0.35f;
    x_ext[OFF_PROP + 1] = 0.35f * std::cos(ang);
    x_ext[OFF_PROP + 2] = 0.35f * std::sin(ang);
  }
}

template <int U_DIM>
static inline int decode_vocal_m8(const DenseParityBrainV17<U_DIM> &b, float &best_voc) {
  float glot_gain = 1.0f + b.h[DenseParityBrainV17<U_DIM>::P_IDX_GLOT];
  int best = 0;
  float bv = b.cur[OFF_PHON] * glot_gain;
  for (int a = 1; a < 8; ++a) {
    float v = b.cur[OFF_PHON + a] * glot_gain;
    if (v > bv) { bv = v; best = a; }
  }
  best_voc = bv;
  return (bv >= b.ecfg.speak_th) ? best : -1;
}

struct BrainBox10 {
  int u_dim = 1;
  AdultNVMeV17Brain<96, 1> *b1 = nullptr;
  AdultNVMeV17Brain<96, 4> *b4 = nullptr;
  ~BrainBox10() {
    if (b1) { b1->release_pages(); delete b1; }
    if (b4) { b4->release_pages(); delete b4; }
  }
};

} // namespace

extern "C" {

struct ParityResult10 {
  float fitness, cum_net_energy, energy_final, g_inh_final, mean_active_hid, deep_interior_frac;
  int   ticks_alive, repro_count, awake_final;
};

struct NVMeProbeResult10 {
  double deep_interior_frac, g_inh_end, bytes_per_sec, wall_sec, fork_ms;
  long long total_hid_firing;
};

struct LateAsciiMetrics10 {
  float acc_1hop, acc_2hop_late, acc_3hop_late, postmut_2hl, postmut_3hl;
  float unknown_silence, prose_silence, mean_active_hid, g_inh_final, bytes_per_sec;
  int   q1_tot, q1_ok, q2l_tot, q2l_ok, q3l_tot, q3l_ok, pm2l_tot, pm2l_ok, pm3l_tot, pm3l_ok;
};

struct DistractorWMMetrics10 {
  float acc_d0, acc_d4, acc_d8, unknown_silence, prose_silence, mean_active_hid, g_inh_final, bytes_per_sec;
  int   d0_tot, d0_ok, d4_tot, d4_ok, d8_tot, d8_ok, unk_tot, unk_sil;
};

struct Comp2FacMetrics10 {
  float train_exact, train_c1, train_c2, held_exact, held_c1, held_c2;
  float unknown_silence, prose_silence, mean_active_hid, bytes_per_sec;
  int   tr_tot, tr_ok, h_tot, h_ok, h_c1_ok, h_c2_ok;
};

struct Ascii4CharMetrics10 {
  float acc_l1, acc_l2, acc_l3, acc_l4, late_acc_l3, late_acc_l4, acc_l4_p2, acc_l4_p3;
  float unknown_silence, prose_silence, mean_active_hid, g_inh_final, w_sat_127_pct, bytes_per_sec;
  int   l1_tot, l1_ok, l2_tot, l2_ok, l3_tot, l3_ok, l4_tot, l4_ok, late_l3_tot, late_l3_ok, late_l4_tot, late_l4_ok, repro_total;
};

struct ChapterM96Metrics10 {
  int   ch, q1_tot, q1_ok, repro_ch, resusc_ch;
  float acc_1hop, prose_silence, mean_active_hid, g_inh_end, w_sat_127_pct, bytes_per_sec;
};

struct BrainInfo10 {
  int   N_total, M_ports, U_dim, H_c, H_l, n_deep_cells;
  float g_inh, deep_interior_frac, w_sat_127_pct, w_nonzero_pct, s2_consol_pct;
  uint64_t tick;
};

} // extern "C" structs

template <int U_DIM>
static int parity_eval_impl(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage, float ramp,
    uint64_t seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int8_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, int num_wins,
    ParityResult10 *out_r)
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
    static constexpr uint8_t ACT8[8] = {64, 35, 36, 37, 38, 42, 43, 61};
    if (hear_u8 == 0 && prev_action >= 0 && prev_action < 8) hear_u8 = ACT8[prev_action];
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

extern "C" int ift10_parity_eval(
    const float *dna_raw, int hc, int hl, int u_dim,
    int n_max, int n_init_hid, int stage, float ramp,
    uint64_t seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int8_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, int num_wins,
    ParityResult10 *out_r)
{
  if (u_dim == 1) return parity_eval_impl<1>(dna_raw, hc, hl, n_max, n_init_hid, stage, ramp, seed, T, u8_seq, spk_seq, win_id_seq, win_tgt_seq, win_len_seq, win_cat_seq, num_wins, out_r);
  if (u_dim == 4) return parity_eval_impl<4>(dna_raw, hc, hl, n_max, n_init_hid, stage, ramp, seed, T, u8_seq, spk_seq, win_id_seq, win_tgt_seq, win_len_seq, win_cat_seq, num_wins, out_r);
  return -1;
}

template <int U_DIM>
static int probe_nvme_impl(
    const float *dna_raw, int hc, int hl, int n_total, int num_threads,
    const char *nvme_src, const char *nvme_dst, int T_warm, const uint8_t *u8_seq, NVMeProbeResult10 *out_r)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v16(3, 1.0f);
  AdultNVMeV17Brain<96, U_DIM> brain;
  if (!brain.init_adult(nvme_src, n_total, PV_SINGLE_NONNEG, false, true, 4, dna_raw, hc, hl, 101010ULL, ecfg, SLM17_POST_CA_CUT))
    return -1;
  float x_ext[AdultNVMeV17Brain<96, U_DIM>::N_BND];
  int prev_a = -1;
  for (int t = 0; t < 40; ++t) {
    build_x_ext_m96_pure(u8_seq[t], -1, prev_a, x_ext);
    prev_a = brain.step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
  }
  long long hf = 0;
  auto t0 = std::chrono::steady_clock::now();
  for (int t = 0; t < T_warm; ++t) {
    build_x_ext_m96_pure(u8_seq[40 + t], -1, prev_a, x_ext);
    StepTelemetry6 si = brain.step(x_ext, 0.0f, 0.0f, true, false);
    hf += si.n_hid_firing; prev_a = si.emitted_idx;
  }
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  AdultNVMeV17Brain<96, U_DIM> clone;
  auto tf0 = std::chrono::steady_clock::now();
  bool ok_f = clone.fork_from(brain, nvme_dst);
  double fms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
  NVMeStats6 st = brain.measure_stats();
  out_r->deep_interior_frac = st.deep_interior_frac;
  out_r->g_inh_end          = double(brain.g_inh);
  out_r->bytes_per_sec      = double(T_warm) / std::max(1e-6, wall);
  out_r->wall_sec           = wall;
  out_r->fork_ms            = fms;
  out_r->total_hid_firing   = hf;
  clone.release_pages(); brain.release_pages();
  return ok_f ? 0 : -2;
}

extern "C" int ift10_probe_nvme_speed_and_fork(
    const float *dna_raw, int hc, int hl, int u_dim, int n_total, int num_threads,
    const char *nvme_src, const char *nvme_dst, int T_warm, const uint8_t *u8_seq, NVMeProbeResult10 *out_r)
{
  if (u_dim == 1) return probe_nvme_impl<1>(dna_raw, hc, hl, n_total, num_threads, nvme_src, nvme_dst, T_warm, u8_seq, out_r);
  if (u_dim == 4) return probe_nvme_impl<4>(dna_raw, hc, hl, n_total, num_threads, nvme_src, nvme_dst, T_warm, u8_seq, out_r);
  return -1;
}

// IFT-10A (1): Sealed Post-Mutation Reverse-Order Multi-Hop @ M=96
template <int U_DIM>
static int run_late_ascii96_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int T, const uint8_t *u8_seq, const int16_t *demo_idx,
    const int32_t *win_id_seq, const int16_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, const uint8_t *win_pm_seq, int num_wins,
    LateAsciiMetrics10 *out_m)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v16(3, 1.0f);
  ecfg.E_food = 26.0f; ecfg.E_food_2hop = 52.0f; ecfg.E_food_3hop = 84.0f; ecfg.E_toxin = 14.0f; ecfg.C_basal = 0.052f;
  AdultNVMeV17Brain<96, U_DIM> brain;
  if (!brain.init_adult(nullptr, n_total, PV_SINGLE_NONNEG, false, true, 4, dna_raw, hc, hl, seed, ecfg, SLM17_POST_CA_CUT))
    return -1;

  auto t0 = std::chrono::steady_clock::now();
  double E = ecfg.E_init, prev_dE = 0.0;
  int prev_a = -1, last_win = -1, step_k = 0;
  bool failed = false, spoke_w = false;
  int q1_t=0, q1_ok=0, q2_t=0, q2_ok=0, q3_t=0, q3_ok=0, pm2_t=0, pm2_ok=0, pm3_t=0, pm3_ok=0;
  int unk_t=0, unk_s=0, pr_t=0, pr_s=0;
  long long hid_sum = 0;
  float x_ext[AdultNVMeV17Brain<96, U_DIM>::N_BND];

  auto fin = [&](int w) {
    if (w >= 0 && w < num_wins && win_cat_seq[w] == CAT_UNKNOWN && !spoke_w) unk_s++;
  };
  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_win) {
      if (last_win >= 0) fin(last_win);
      if (wid >= 0 && wid < num_wins) {
        step_k = 0; failed = false; spoke_w = false;
        uint8_t c = win_cat_seq[wid]; bool pm = (win_pm_seq[wid] != 0);
        if (c == CAT_1HOP) q1_t++;
        else if (c == CAT_2HOP_L) { q2_t++; if (pm) pm2_t++; }
        else if (c == CAT_3HOP_L) { q3_t++; if (pm) pm3_t++; }
        else if (c == CAT_UNKNOWN) unk_t++;
      }
      last_win = wid;
    }
    build_x_ext_m96_pure(u8_seq[t], int(demo_idx[t]), prev_a, x_ext);
    StepTelemetry6 si = brain.step(x_ext, tanhf_c(float(prev_dE) * 0.1f), clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f), true, false);
    hid_sum += si.n_hid_firing;
    bool spk = (si.emitted_idx >= 0); prev_a = si.emitted_idx;
    double rg = 0.0, rl = 0.0;
    if (wid < 0) { pr_t++; if (!spk) pr_s++; }
    else if (wid < num_wins && spk) {
      spoke_w = true; int L = int(win_len_seq[wid]); uint8_t c = win_cat_seq[wid]; bool pm = (win_pm_seq[wid] != 0);
      if (failed || step_k >= L) { rl = (L == 0 && !failed) ? ecfg.E_toxin : extra_babble_loss_v16(ecfg, L); failed = true; }
      else if (si.emitted_idx == int(win_tgt_seq[wid * SEQ_CAP + step_k])) {
        step_k++;
        if (step_k == L) {
          rg = food_for_cat_v16(ecfg, c);
          if (c == CAT_1HOP) q1_ok++;
          else if (c == CAT_2HOP_L) { q2_ok++; if (pm) pm2_ok++; }
          else if (c == CAT_3HOP_L) { q3_ok++; if (pm) pm3_ok++; }
        }
      } else { rl = miss_effort_loss_v16(ecfg, c, L); failed = true; }
    }
    double dE = rg - rl - ecfg.C_basal - si.brain_atp - (spk ? ecfg.C_speak_ATP : 0.0);
    E += dE; prev_dE = dE;
    while (E >= ecfg.E_cap) E -= ecfg.E_export;
    if (E <= 0.0) { E = ecfg.E_init; prev_dE = 0.0; }
  }
  if (last_win >= 0) fin(last_win);
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  out_m->acc_1hop        = q1_t  ? float(q1_ok)/float(q1_t) : 0.0f;
  out_m->acc_2hop_late   = q2_t  ? float(q2_ok)/float(q2_t) : 0.0f;
  out_m->acc_3hop_late   = q3_t  ? float(q3_ok)/float(q3_t) : 0.0f;
  out_m->postmut_2hl     = pm2_t ? float(pm2_ok)/float(pm2_t) : 0.0f;
  out_m->postmut_3hl     = pm3_t ? float(pm3_ok)/float(pm3_t) : 0.0f;
  out_m->unknown_silence = unk_t ? float(unk_s)/float(unk_t) : 1.0f;
  out_m->prose_silence   = pr_t  ? float(pr_s)/float(pr_t) : 1.0f;
  out_m->mean_active_hid = float(double(hid_sum)/double(std::max(1, T)));
  out_m->g_inh_final     = brain.g_inh;
  out_m->bytes_per_sec   = float(double(T)/std::max(1e-6, wall));
  out_m->q1_tot=q1_t; out_m->q1_ok=q1_ok; out_m->q2l_tot=q2_t; out_m->q2l_ok=q2_ok;
  out_m->q3l_tot=q3_t; out_m->q3l_ok=q3_ok; out_m->pm2l_tot=pm2_t; out_m->pm2l_ok=pm2_ok;
  out_m->pm3l_tot=pm3_t; out_m->pm3l_ok=pm3_ok;
  brain.release_pages();
  return 0;
}

extern "C" int ift10_run_late_ascii96(
    const float *dna_raw, int hc, int hl, int u_dim, int n_total, uint64_t seed, int num_threads,
    int T, const uint8_t *u8_seq, const int16_t *demo_idx,
    const int32_t *win_id_seq, const int16_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, const uint8_t *win_pm_seq, int num_wins,
    LateAsciiMetrics10 *out_m)
{
  if (u_dim == 1) return run_late_ascii96_impl<1>(dna_raw, hc, hl, n_total, seed, num_threads, T, u8_seq, demo_idx, win_id_seq, win_tgt_seq, win_len_seq, win_cat_seq, win_pm_seq, num_wins, out_m);
  if (u_dim == 4) return run_late_ascii96_impl<4>(dna_raw, hc, hl, n_total, seed, num_threads, T, u8_seq, demo_idx, win_id_seq, win_tgt_seq, win_len_seq, win_cat_seq, win_pm_seq, num_wins, out_m);
  return -1;
}

// IFT-10A (2): Distractor-Bridged Multi-Tick Working Memory (d in {0, 4, 8}, 0 fake cue tokens!)
// win_cat encodes: 0->d=0, 1->unknown, 2->d=4, 3->d=8
template <int U_DIM>
static int run_distractor_wm_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int T, const uint8_t *u8_seq, const int16_t *demo_idx,
    const int32_t *win_id_seq, const int16_t *win_tgt_seq,
    const uint8_t *win_cat_seq, int num_wins, DistractorWMMetrics10 *out_m)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v16(1, 1.0f);
  ecfg.E_food = 32.0f; ecfg.E_toxin = 12.0f; ecfg.C_basal = 0.052f;
  AdultNVMeV17Brain<96, U_DIM> brain;
  if (!brain.init_adult(nullptr, n_total, PV_SINGLE_NONNEG, false, true, 4, dna_raw, hc, hl, seed, ecfg, SLM17_POST_CA_CUT))
    return -1;

  auto t0 = std::chrono::steady_clock::now();
  double E = ecfg.E_init, prev_dE = 0.0;
  int prev_a = -1, last_win = -1;
  bool done_w = false, spoke_w = false;
  int d0_t=0, d0_ok=0, d4_t=0, d4_ok=0, d8_t=0, d8_ok=0, unk_t=0, unk_s=0, pr_t=0, pr_s=0;
  long long hid_sum = 0;
  float x_ext[AdultNVMeV17Brain<96, U_DIM>::N_BND];

  auto fin = [&](int w) {
    if (w >= 0 && w < num_wins && win_cat_seq[w] == 1 && !spoke_w) unk_s++;
  };
  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_win) {
      if (last_win >= 0) fin(last_win);
      if (wid >= 0 && wid < num_wins) {
        done_w = false; spoke_w = false;
        uint8_t c = win_cat_seq[wid];
        if (c == 0) d0_t++; else if (c == 1) unk_t++; else if (c == 2) d4_t++; else if (c == 3) d8_t++;
      }
      last_win = wid;
    }
    build_x_ext_m96_pure(u8_seq[t], int(demo_idx[t]), prev_a, x_ext);
    StepTelemetry6 si = brain.step(x_ext, tanhf_c(float(prev_dE) * 0.1f), clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f), true, false);
    hid_sum += si.n_hid_firing;
    bool spk = (si.emitted_idx >= 0); prev_a = si.emitted_idx;
    double rg = 0.0, rl = 0.0;
    if (wid < 0) { pr_t++; if (!spk) pr_s++; }
    else if (wid < num_wins && spk) {
      spoke_w = true; uint8_t c = win_cat_seq[wid]; int tgt = int(win_tgt_seq[wid]);
      if (done_w) { rl = 0.5 * ecfg.E_toxin; }
      else if (c == 1) { rl = ecfg.E_toxin; done_w = true; }
      else if (si.emitted_idx == tgt) {
        rg = (c == 3) ? 56.0 : ((c == 2) ? 44.0 : double(ecfg.E_food));
        if (c == 0) d0_ok++; else if (c == 2) d4_ok++; else if (c == 3) d8_ok++;
        done_w = true;
      } else { rl = (c >= 2) ? 8.0 : double(ecfg.E_toxin); done_w = true; }
    }
    double dE = rg - rl - ecfg.C_basal - si.brain_atp - (spk ? ecfg.C_speak_ATP : 0.0);
    E += dE; prev_dE = dE;
    while (E >= ecfg.E_cap) E -= ecfg.E_export;
    if (E <= 0.0) { E = ecfg.E_init; prev_dE = 0.0; }
  }
  if (last_win >= 0) fin(last_win);
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  out_m->acc_d0 = d0_t ? float(d0_ok)/float(d0_t) : 0.0f;
  out_m->acc_d4 = d4_t ? float(d4_ok)/float(d4_t) : 0.0f;
  out_m->acc_d8 = d8_t ? float(d8_ok)/float(d8_t) : 0.0f;
  out_m->unknown_silence = unk_t ? float(unk_s)/float(unk_t) : 1.0f;
  out_m->prose_silence   = pr_t  ? float(pr_s)/float(pr_t) : 1.0f;
  out_m->mean_active_hid = float(double(hid_sum)/double(std::max(1, T)));
  out_m->g_inh_final     = brain.g_inh;
  out_m->bytes_per_sec   = float(double(T)/std::max(1e-6, wall));
  out_m->d0_tot=d0_t; out_m->d0_ok=d0_ok; out_m->d4_tot=d4_t; out_m->d4_ok=d4_ok;
  out_m->d8_tot=d8_t; out_m->d8_ok=d8_ok; out_m->unk_tot=unk_t; out_m->unk_sil=unk_s;
  brain.release_pages();
  return 0;
}

extern "C" int ift10_run_distractor_wm_ascii96(
    const float *dna_raw, int hc, int hl, int u_dim, int n_total, uint64_t seed, int num_threads,
    int T, const uint8_t *u8_seq, const int16_t *demo_idx,
    const int32_t *win_id_seq, const int16_t *win_tgt_seq,
    const uint8_t *win_cat_seq, int num_wins, DistractorWMMetrics10 *out_m)
{
  if (u_dim == 1) return run_distractor_wm_impl<1>(dna_raw, hc, hl, n_total, seed, num_threads, T, u8_seq, demo_idx, win_id_seq, win_tgt_seq, win_cat_seq, num_wins, out_m);
  if (u_dim == 4) return run_distractor_wm_impl<4>(dna_raw, hc, hl, n_total, seed, num_threads, T, u8_seq, demo_idx, win_id_seq, win_tgt_seq, win_cat_seq, num_wins, out_m);
  return -1;
}

// IFT-10A (3): 6-Tick Compositional 2-Factor Working Memory (`? Noun Verb -> c(Noun) c(Verb)`, 1/9,216 chance)
template <int U_DIM>
static int run_comp2fac_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int T, const uint8_t *u8_seq, const int16_t *demo_idx,
    const int32_t *win_id_seq, const int16_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, const uint8_t *win_held_seq, int num_wins,
    Comp2FacMetrics10 *out_m)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v16(1, 1.0f);
  ecfg.E_food = 30.0f; ecfg.E_toxin = 12.0f; ecfg.C_basal = 0.052f;
  AdultNVMeV17Brain<96, U_DIM> brain;
  if (!brain.init_adult(nullptr, n_total, PV_SINGLE_NONNEG, false, true, 4, dna_raw, hc, hl, seed, ecfg, SLM17_POST_CA_CUT))
    return -1;

  auto t0 = std::chrono::steady_clock::now();
  double E = ecfg.E_init, prev_dE = 0.0;
  int prev_a = -1, last_win = -1, step_k = 0;
  bool failed = false, spoke_w = false, got_c1 = false, got_c2 = false;
  int tr_t=0, tr_ok=0, tr_c1=0, tr_c2=0, h_t=0, h_ok=0, h_c1=0, h_c2=0, unk_t=0, unk_s=0, pr_t=0, pr_s=0;
  long long hid_sum = 0;
  float x_ext[AdultNVMeV17Brain<96, U_DIM>::N_BND];

  auto fin = [&](int w) {
    if (w < 0 || w >= num_wins) return;
    if (win_cat_seq[w] == CAT_UNKNOWN && !spoke_w) unk_s++;
    if (win_cat_seq[w] == CAT_COMP2F) {
      if (win_held_seq[w]) { if (got_c1) h_c1++; if (got_c2) h_c2++; }
      else                 { if (got_c1) tr_c1++; if (got_c2) tr_c2++; }
    }
  };
  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_win) {
      if (last_win >= 0) fin(last_win);
      if (wid >= 0 && wid < num_wins) {
        step_k = 0; failed = false; spoke_w = false; got_c1 = false; got_c2 = false;
        if (win_cat_seq[wid] == CAT_UNKNOWN) unk_t++;
        else if (win_cat_seq[wid] == CAT_COMP2F) { if (win_held_seq[wid]) h_t++; else tr_t++; }
      }
      last_win = wid;
    }
    build_x_ext_m96_pure(u8_seq[t], int(demo_idx[t]), prev_a, x_ext);
    StepTelemetry6 si = brain.step(x_ext, tanhf_c(float(prev_dE) * 0.1f), clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f), true, false);
    hid_sum += si.n_hid_firing;
    bool spk = (si.emitted_idx >= 0); prev_a = si.emitted_idx;
    double rg = 0.0, rl = 0.0;
    if (wid < 0) { pr_t++; if (!spk) pr_s++; }
    else if (wid < num_wins && spk) {
      spoke_w = true; int L = int(win_len_seq[wid]); uint8_t c = win_cat_seq[wid];
      if (c == CAT_COMP2F) {
        if (si.emitted_idx == int(win_tgt_seq[wid * 3 + 0])) got_c1 = true;
        if (si.emitted_idx == int(win_tgt_seq[wid * 3 + 1])) got_c2 = true;
      }
      if (failed || step_k >= L) { rl = (L == 0 && !failed) ? ecfg.E_toxin : extra_babble_loss_v16(ecfg, L); failed = true; }
      else if (si.emitted_idx == int(win_tgt_seq[wid * 3 + step_k])) {
        step_k++;
        if (step_k == L) {
          rg = seq_terminal_food_v16(ecfg.E_food, L);
          if (c == CAT_COMP2F) { if (win_held_seq[wid]) h_ok++; else tr_ok++; }
        }
      } else { rl = miss_effort_loss_v16(ecfg, c, L); failed = true; }
    }
    double dE = rg - rl - ecfg.C_basal - si.brain_atp - (spk ? ecfg.C_speak_ATP : 0.0);
    E += dE; prev_dE = dE;
    while (E >= ecfg.E_cap) E -= ecfg.E_export;
    if (E <= 0.0) { E = ecfg.E_init; prev_dE = 0.0; }
  }
  if (last_win >= 0) fin(last_win);
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  out_m->train_exact     = tr_t ? float(tr_ok)/float(tr_t) : 0.0f;
  out_m->train_c1        = tr_t ? float(tr_c1)/float(tr_t) : 0.0f;
  out_m->train_c2        = tr_t ? float(tr_c2)/float(tr_t) : 0.0f;
  out_m->held_exact      = h_t  ? float(h_ok)/float(h_t) : 0.0f;
  out_m->held_c1         = h_t  ? float(h_c1)/float(h_t) : 0.0f;
  out_m->held_c2         = h_t  ? float(h_c2)/float(h_t) : 0.0f;
  out_m->unknown_silence = unk_t ? float(unk_s)/float(unk_t) : 1.0f;
  out_m->prose_silence   = pr_t  ? float(pr_s)/float(pr_t) : 1.0f;
  out_m->mean_active_hid = float(double(hid_sum)/double(std::max(1, T)));
  out_m->bytes_per_sec   = float(double(T)/std::max(1e-6, wall));
  out_m->tr_tot=tr_t; out_m->tr_ok=tr_ok; out_m->h_tot=h_t; out_m->h_ok=h_ok; out_m->h_c1_ok=h_c1; out_m->h_c2_ok=h_c2;
  brain.release_pages();
  return 0;
}

extern "C" int ift10_run_comp2fac_ascii96(
    const float *dna_raw, int hc, int hl, int u_dim, int n_total, uint64_t seed, int num_threads,
    int T, const uint8_t *u8_seq, const int16_t *demo_idx,
    const int32_t *win_id_seq, const int16_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, const uint8_t *win_held_seq, int num_wins,
    Comp2FacMetrics10 *out_m)
{
  if (u_dim == 1) return run_comp2fac_impl<1>(dna_raw, hc, hl, n_total, seed, num_threads, T, u8_seq, demo_idx, win_id_seq, win_tgt_seq, win_len_seq, win_cat_seq, win_held_seq, num_wins, out_m);
  if (u_dim == 4) return run_comp2fac_impl<4>(dna_raw, hc, hl, n_total, seed, num_threads, T, u8_seq, demo_idx, win_id_seq, win_tgt_seq, win_len_seq, win_cat_seq, win_held_seq, num_wins, out_m);
  return -1;
}

// IFT-10B (1): M=96 L=1..4 ASCII Words (pure v16/v22 acoustic re-afference, 0 spinal writeback!)
template <int U_DIM>
static int run_4char_ascii96_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int T, const uint8_t *u8_seq, const int16_t *demo_idx,
    const int32_t *win_id_seq, const int16_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, int num_wins,
    const char *save_ckpt_or_null, Ascii4CharMetrics10 *out_m)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v16(1, 1.0f);
  ecfg.E_food = 36.0f; ecfg.E_toxin = 12.0f; ecfg.C_basal = 0.052f;
  AdultNVMeV17Brain<96, U_DIM> brain;
  if (!brain.init_adult(nullptr, n_total, PV_SINGLE_NONNEG, false, true, 4, dna_raw, hc, hl, seed, ecfg, SLM17_POST_CA_CUT))
    return -1;

  auto t0 = std::chrono::steady_clock::now();
  double E = ecfg.E_init, prev_dE = 0.0;
  int prev_a = -1, last_win = -1, step_k = 0, repro = 0;
  bool failed = false, spoke_w = false, is_late = false;
  int l1_t=0, l1_ok=0, l2_t=0, l2_ok=0, l3_t=0, l3_ok=0, l4_t=0, l4_ok=0, l4_p2=0, l4_p3=0;
  int ll3_t=0, ll3_ok=0, ll4_t=0, ll4_ok=0, unk_t=0, unk_s=0, pr_t=0, pr_s=0;
  long long hid_sum = 0;
  float x_ext[AdultNVMeV17Brain<96, U_DIM>::N_BND];

  auto fin = [&](int w) {
    if (w >= 0 && w < num_wins && win_cat_seq[w] == CAT_UNKNOWN && !spoke_w) unk_s++;
  };
  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_win) {
      if (last_win >= 0) fin(last_win);
      if (wid >= 0 && wid < num_wins) {
        step_k = 0; failed = false; spoke_w = false; is_late = (t >= T / 2);
        uint8_t c = win_cat_seq[wid]; int L = int(win_len_seq[wid]);
        if (c == CAT_UNKNOWN) unk_t++;
        else if (c == CAT_1HOP) {
          if (L == 1) l1_t++; else if (L == 2) l2_t++;
          else if (L == 3) { l3_t++; if (is_late) ll3_t++; }
          else if (L == 4) { l4_t++; if (is_late) ll4_t++; }
        }
      }
      last_win = wid;
    }
    build_x_ext_m96_pure(u8_seq[t], int(demo_idx[t]), prev_a, x_ext);
    StepTelemetry6 si = brain.step(x_ext, tanhf_c(float(prev_dE) * 0.1f), clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f), true, false);
    hid_sum += si.n_hid_firing;
    bool spk = (si.emitted_idx >= 0); prev_a = si.emitted_idx;
    double rg = 0.0, rl = 0.0;
    if (wid < 0) { pr_t++; if (!spk) pr_s++; }
    else if (wid < num_wins && spk) {
      spoke_w = true; int L = int(win_len_seq[wid]); uint8_t c = win_cat_seq[wid];
      if (failed || step_k >= L) { rl = (L == 0 && !failed) ? ecfg.E_toxin : extra_babble_loss_v16(ecfg, L); failed = true; }
      else if (si.emitted_idx == int(win_tgt_seq[wid * SEQ_CAP + step_k])) {
        if (c == CAT_1HOP && L == 4) { if (step_k == 1) l4_p2++; if (step_k == 2) l4_p3++; }
        step_k++;
        if (step_k == L) {
          rg = seq_terminal_food_v16(ecfg.E_food, L);
          if (c == CAT_1HOP) {
            if (L == 1) l1_ok++; else if (L == 2) l2_ok++;
            else if (L == 3) { l3_ok++; if (is_late) ll3_ok++; }
            else if (L == 4) { l4_ok++; if (is_late) ll4_ok++; }
          }
        }
      } else { rl = miss_effort_loss_v16(ecfg, c, L); failed = true; }
    }
    double dE = rg - rl - ecfg.C_basal - si.brain_atp - (spk ? ecfg.C_speak_ATP : 0.0);
    E += dE; prev_dE = dE;
    while (E >= ecfg.E_cap) { E -= ecfg.E_export; repro++; }
    if (E <= 0.0) { E = ecfg.E_init; prev_dE = 0.0; }
  }
  if (last_win >= 0) fin(last_win);
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (save_ckpt_or_null && save_ckpt_or_null[0]) brain.save_checkpoint(save_ckpt_or_null);
  NVMeStats6 st = brain.measure_stats();
  out_m->acc_l1 = l1_t ? float(l1_ok)/float(l1_t) : 0.0f;
  out_m->acc_l2 = l2_t ? float(l2_ok)/float(l2_t) : 0.0f;
  out_m->acc_l3 = l3_t ? float(l3_ok)/float(l3_t) : 0.0f;
  out_m->acc_l4 = l4_t ? float(l4_ok)/float(l4_t) : 0.0f;
  out_m->late_acc_l3 = ll3_t ? float(ll3_ok)/float(ll3_t) : 0.0f;
  out_m->late_acc_l4 = ll4_t ? float(ll4_ok)/float(ll4_t) : 0.0f;
  out_m->acc_l4_p2 = l4_t ? float(l4_p2)/float(l4_t) : 0.0f;
  out_m->acc_l4_p3 = l4_t ? float(l4_p3)/float(l4_t) : 0.0f;
  out_m->unknown_silence = unk_t ? float(unk_s)/float(unk_t) : 1.0f;
  out_m->prose_silence   = pr_t  ? float(pr_s)/float(pr_t) : 1.0f;
  out_m->mean_active_hid = float(double(hid_sum)/double(std::max(1, T)));
  out_m->g_inh_final     = brain.g_inh;
  out_m->w_sat_127_pct   = float(st.w_sat_127_pct);
  out_m->bytes_per_sec   = float(double(T)/std::max(1e-6, wall));
  out_m->l1_tot=l1_t; out_m->l1_ok=l1_ok; out_m->l2_tot=l2_t; out_m->l2_ok=l2_ok;
  out_m->l3_tot=l3_t; out_m->l3_ok=l3_ok; out_m->l4_tot=l4_t; out_m->l4_ok=l4_ok;
  out_m->late_l3_tot=ll3_t; out_m->late_l3_ok=ll3_ok; out_m->late_l4_tot=ll4_t; out_m->late_l4_ok=ll4_ok;
  out_m->repro_total = repro;
  brain.release_pages();
  return 0;
}

extern "C" int ift10_run_4char_ascii96(
    const float *dna_raw, int hc, int hl, int u_dim, int n_total, uint64_t seed, int num_threads,
    int T, const uint8_t *u8_seq, const int16_t *demo_idx,
    const int32_t *win_id_seq, const int16_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, int num_wins,
    const char *save_ckpt_or_null, Ascii4CharMetrics10 *out_m)
{
  if (u_dim == 1) return run_4char_ascii96_impl<1>(dna_raw, hc, hl, n_total, seed, num_threads, T, u8_seq, demo_idx, win_id_seq, win_tgt_seq, win_len_seq, win_cat_seq, num_wins, save_ckpt_or_null, out_m);
  if (u_dim == 4) return run_4char_ascii96_impl<4>(dna_raw, hc, hl, n_total, seed, num_threads, T, u8_seq, demo_idx, win_id_seq, win_tgt_seq, win_len_seq, win_cat_seq, num_wins, save_ckpt_or_null, out_m);
  return -1;
}

// IFT-10B (2): Full N=262,144 (1.00 GiB NVMe) 100k+ Multi-Chapter M=96 Continual Stability
template <int U_DIM>
static int run_continual_m96_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    const char *nvme_path, int num_ch, int ch_len,
    const uint8_t *u8_all, const int16_t *demo_all,
    const int32_t *wid_all, const int16_t *wtgt_all, int max_wins_ch, const int32_t *nw_ch,
    ChapterM96Metrics10 *out_ch)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v16(1, 1.0f);
  ecfg.E_food = 36.0f; ecfg.E_toxin = 12.0f; ecfg.C_basal = 0.052f;
  AdultNVMeV17Brain<96, U_DIM> brain;
  if (!brain.init_adult(nvme_path, n_total, PV_SINGLE_NONNEG, false, true, 4, dna_raw, hc, hl, seed, ecfg, SLM17_POST_CA_CUT))
    return -1;

  double E = ecfg.E_init, prev_dE = 0.0;
  int prev_a = -1;
  float x_ext[AdultNVMeV17Brain<96, U_DIM>::N_BND];

  for (int ch = 0; ch < num_ch; ++ch) {
    const uint8_t *u8   = &u8_all[size_t(ch) * size_t(ch_len)];
    const int16_t *demo = &demo_all[size_t(ch) * size_t(ch_len)];
    const int32_t *wids = &wid_all[size_t(ch) * size_t(ch_len)];
    const int16_t *wtgt = &wtgt_all[size_t(ch) * size_t(max_wins_ch)];
    int nw = nw_ch[ch];
    int last_win = -1, q1_t = 0, q1_ok = 0, pr_t = 0, pr_s = 0, repro_ch = 0, resusc_ch = 0;
    bool done_w = false;
    long long hid_sum = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < ch_len; ++t) {
      int wid = int(wids[t]);
      if (wid != last_win) {
        if (wid >= 0 && wid < nw) { done_w = false; q1_t++; }
        last_win = wid;
      }
      build_x_ext_m96_pure(u8[t], int(demo[t]), prev_a, x_ext);
      StepTelemetry6 si = brain.step(x_ext, tanhf_c(float(prev_dE) * 0.1f), clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f), true, false);
      hid_sum += si.n_hid_firing;
      bool spk = (si.emitted_idx >= 0); prev_a = si.emitted_idx;
      double rg = 0.0, rl = 0.0;
      if (wid < 0) { pr_t++; if (!spk) pr_s++; }
      else if (wid < nw && spk) {
        if (done_w) rl = 0.5 * ecfg.E_toxin;
        else if (si.emitted_idx == int(wtgt[wid])) { rg = ecfg.E_food; q1_ok++; done_w = true; }
        else { rl = ecfg.E_toxin; done_w = true; }
      }
      double dE = rg - rl - ecfg.C_basal - si.brain_atp - (spk ? ecfg.C_speak_ATP : 0.0);
      E += dE; prev_dE = dE;
      while (E >= ecfg.E_cap) { E -= ecfg.E_export; repro_ch++; }
      if (E <= 0.0) { resusc_ch++; E = ecfg.E_init; prev_dE = 0.0; }
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    NVMeStats6 st = brain.measure_stats();
    out_ch[ch] = {
      ch + 1, q1_t, q1_ok, repro_ch, resusc_ch,
      q1_t ? float(q1_ok)/float(q1_t) : 0.0f,
      pr_t ? float(pr_s)/float(pr_t) : 1.0f,
      float(double(hid_sum)/double(ch_len)),
      brain.g_inh, float(st.w_sat_127_pct),
      float(double(ch_len)/std::max(1e-6, wall)),
    };
  }
  brain.release_pages();
  return 0;
}

extern "C" int ift10_run_continual_m96_262k(
    const float *dna_raw, int hc, int hl, int u_dim, int n_total, uint64_t seed, int num_threads,
    const char *nvme_path, int num_ch, int ch_len,
    const uint8_t *u8_all, const int16_t *demo_all,
    const int32_t *wid_all, const int16_t *wtgt_all, int max_wins_ch, const int32_t *nw_ch,
    ChapterM96Metrics10 *out_ch)
{
  if (u_dim == 1) return run_continual_m96_impl<1>(dna_raw, hc, hl, n_total, seed, num_threads, nvme_path, num_ch, ch_len, u8_all, demo_all, wid_all, wtgt_all, max_wins_ch, nw_ch, out_ch);
  if (u_dim == 4) return run_continual_m96_impl<4>(dna_raw, hc, hl, n_total, seed, num_threads, nvme_path, num_ch, ch_len, u8_all, demo_all, wid_all, wtgt_all, max_wins_ch, nw_ch, out_ch);
  return -1;
}

// Persistent Brain Load & Query CLI API (auto-detects U_DIM in {1, 4} from header!)
extern "C" void *ift10_brain_load(const char *path, int num_threads) {
  if (num_threads > 0) omp_set_num_threads(num_threads);
  FILE *f = std::fopen(path, "rb");
  if (!f) return nullptr;
  uint32_t hdr[4] = {0};
  bool ok = (std::fread(hdr, sizeof(uint32_t), 4, f) == 4 && hdr[0] == 0x42524E3AU);
  std::fclose(f);
  if (!ok) return nullptr;
  auto *box = new BrainBox10();
  box->u_dim = int(hdr[1]);
  if (box->u_dim == 1) {
    box->b1 = new AdultNVMeV17Brain<96, 1>();
    if (!box->b1->load_checkpoint(path)) { delete box; return nullptr; }
  } else if (box->u_dim == 4) {
    box->b4 = new AdultNVMeV17Brain<96, 4>();
    if (!box->b4->load_checkpoint(path)) { delete box; return nullptr; }
  } else {
    delete box; return nullptr;
  }
  return box;
}

extern "C" void ift10_brain_free(void *handle) { delete static_cast<BrainBox10 *>(handle); }

template <int U_DIM>
static void fill_info_impl(AdultNVMeV17Brain<96, U_DIM> *b, BrainInfo10 *out_info) {
  NVMeStats6 st = b->measure_stats();
  out_info->N_total = b->N_total; out_info->M_ports = 96; out_info->U_dim = U_DIM;
  out_info->H_c = b->dna.H_c; out_info->H_l = b->dna.H_l; out_info->n_deep_cells = b->n_deep_cells;
  out_info->g_inh = b->g_inh; out_info->deep_interior_frac = float(st.deep_interior_frac);
  out_info->w_sat_127_pct = float(st.w_sat_127_pct); out_info->w_nonzero_pct = float(st.w_nonzero_pct);
  out_info->s2_consol_pct = float(st.s2_consol_pct); out_info->tick = b->tick;
}

extern "C" int ift10_brain_info(void *handle, BrainInfo10 *out_info) {
  auto *box = static_cast<BrainBox10 *>(handle);
  if (!box || !out_info) return -1;
  if (box->b1) fill_info_impl(box->b1, out_info);
  else if (box->b4) fill_info_impl(box->b4, out_info);
  else return -2;
  return 0;
}

template <int U_DIM>
static int query_seq_impl(AdultNVMeV17Brain<96, U_DIM> *b, const char *key, int key_len,
                          int distractor_len, const char *distractor_str,
                          int resp_ticks, int max_chars, char *out_buf, float *out_pv, int *out_lat)
{
  FastStateSnapshot6<U_DIM> snap = b->take_fast_snapshot();
  b->reset_fast_activity_for_probe();
  float x_ext[AdultNVMeV17Brain<96, U_DIM>::N_BND];
  int prev_a = -1;
  for (const char *p = " quiet ridge. "; *p; ++p) {
    build_x_ext_m96_pure(uint8_t(*p), -1, prev_a, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, false, false).emitted_idx;
  }
  build_x_ext_m96_pure(uint8_t('?'), -1, prev_a, x_ext);
  prev_a = b->step(x_ext, 0.0f, 0.0f, false, false).emitted_idx;
  for (int k = 0; k < key_len; ++k) {
    build_x_ext_m96_pure(uint8_t(key[k]), -1, prev_a, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, false, false).emitted_idx;
  }
  if (distractor_len > 0 && distractor_str) {
    for (int d = 0; d < distractor_len; ++d) {
      build_x_ext_m96_pure(uint8_t(distractor_str[d]), -1, prev_a, x_ext);
      prev_a = b->step(x_ext, 0.0f, 0.0f, false, false).emitted_idx;
    }
  }
  build_x_ext_m96_pure(0, -1, prev_a, x_ext);
  prev_a = b->step(x_ext, 0.0f, 0.0f, false, false).emitted_idx;
  std::string out; float pv = 0.0f; int lat = -1;
  for (int w = 0; w < resp_ticks; ++w) {
    build_x_ext_m96_pure(0, -1, prev_a, x_ext);
    StepTelemetry6 si = b->step(x_ext, 0.0f, 0.0f, false, false);
    if (si.best_voc > pv) pv = si.best_voc;
    prev_a = si.emitted_idx;
    if (si.emitted_idx >= 0) {
      if (lat < 0) lat = w;
      if (int(out.size()) < max_chars) out.push_back(char(si.emitted_byte));
    }
  }
  b->restore_fast_snapshot(snap);
  int n = int(out.size());
  if (out_buf && n > 0) std::memcpy(out_buf, out.data(), size_t(n));
  if (out_buf) out_buf[n] = '\0';
  if (out_pv) *out_pv = pv;
  if (out_lat) *out_lat = lat;
  return n;
}

extern "C" int ift10_brain_query_seq(void *handle, const char *key, int key_len, int distractor_len, const char *distractor_str,
                          int resp_ticks, int max_chars, char *out_buf, float *out_pv, int *out_lat)
{
  auto *box = static_cast<BrainBox10 *>(handle);
  if (!box) return 0;
  if (box->b1) return query_seq_impl(box->b1, key, key_len, distractor_len, distractor_str, resp_ticks, max_chars, out_buf, out_pv, out_lat);
  if (box->b4) return query_seq_impl(box->b4, key, key_len, distractor_len, distractor_str, resp_ticks, max_chars, out_buf, out_pv, out_lat);
  return 0;
}
