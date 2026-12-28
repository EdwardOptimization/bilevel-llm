// ============================================================================
// Starship IFT-8 Engine: Pure Homogeneous StreamLM v16 (H=16, 2,008 B) & v17
//                        Pure-Efference (H=32, 3,992 B) Adult NVMe Brain C ABI
//                        Strict Single-Pool Non-Negative g_inh >= 0!
// ============================================================================
#include "../core/nvme_v16_socratic_ift8.hpp"

#include <chrono>
#include <cstring>
#include <string>

using namespace ift8;

namespace {

static constexpr uint8_t CAT_1HOP     = 0;
static constexpr uint8_t CAT_UNKNOWN  = 1;
static constexpr uint8_t CAT_MUT      = 2;
static constexpr uint8_t CAT_2HOP     = 3;
static constexpr uint8_t CAT_MULTI_TR = 4;
static constexpr uint8_t CAT_3HOP     = 8;
static constexpr uint8_t CAT_2HOP_L   = 9;
static constexpr uint8_t CAT_3HOP_L   = 10;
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

static inline void build_x_ext_m96(
    uint8_t u8, int demo_idx, const float *spk4_or_null,
    int prev_action, bool eff_on, float *x_ext)
{
  static constexpr int N_BND    = AdultNVMeV17Brain<96>::N_BND;
  static constexpr int OFF_SPK  = AdultNVMeV17Brain<96>::OFF_SPK;
  static constexpr int OFF_PROP = AdultNVMeV17Brain<96>::OFF_PROP;
  for (int i = 0; i < N_BND; ++i) x_ext[i] = 0.0f;

  uint8_t hear_u8 = u8;
  if (hear_u8 == 0 && prev_action >= 0 && prev_action < 96) {
    hear_u8 = uint8_t(32 + prev_action);
  }
  encode_cochlea(hear_u8, x_ext);

  if (demo_idx >= 0 && demo_idx < 96) {
    x_ext[OFF_PHON + demo_idx] = 1.0f;
  }
  if (spk4_or_null) {
    for (int s = 0; s < N_SPK; ++s) x_ext[OFF_SPK + s] = spk4_or_null[s];
  }
  if (prev_action >= 0 && prev_action < 96) {
    float ang = 6.28318530718f * (float(prev_action) / 96.0f);
    x_ext[OFF_PROP + 0] = 0.35f;
    x_ext[OFF_PROP + 1] = 0.35f * std::cos(ang);
    x_ext[OFF_PROP + 2] = 0.35f * std::sin(ang);
    if (eff_on && demo_idx < 0) {
      x_ext[OFF_PHON + prev_action] = 0.65f;
    }
  }
}

static inline int decode_vocal_m8(const DenseParityBrainV17 &b, float &best_voc) {
  float glot_gain = 1.0f + b.h[DenseParityBrainV17::P_IDX_GLOT];
  int best = 0;
  float bv = b.cur[OFF_PHON] * glot_gain;
  for (int a = 1; a < 8; ++a) {
    float v = b.cur[OFF_PHON + a] * glot_gain;
    if (v > bv) { bv = v; best = a; }
  }
  best_voc = bv;
  return (bv >= b.ecfg.speak_th) ? best : -1;
}

} // namespace

extern "C" {

struct ParityResult8 {
  float fitness, cum_net_energy, energy_final, g_inh_final, mean_active_hid, deep_interior_frac;
  int   ticks_alive, repro_count, awake_final;
};

struct NVMeProbeResult8 {
  double deep_interior_frac;
  double g_inh_end;
  double bytes_per_sec;
  double wall_sec;
  double fork_ms;
  long long total_hid_firing;
};

struct StreamEvalMetrics8 {
  float acc_1hop, acc_2hop, acc_trust, unknown_silence, prose_silence;
  float mean_active_hid, mean_deep_hid, g_inh_final, w_sat_127_pct;
  float bytes_per_sec, wall_sec;
  int   q1_tot, q1_ok, q2_tot, q2_ok, qtr_tot, qtr_ok;
  int   unk_tot, unk_sil, prose_tot, prose_sil;
  int   repro_total, resusc_total;
};

struct BrainInfo8 {
  int   N_total, M_ports, H_c, H_l, n_deep_cells, efference_on;
  float g_inh, deep_interior_frac, w_sat_127_pct, w_nonzero_pct, s2_consol_pct;
  uint64_t tick;
};

// Check 1: Exact T=500 Parity Evaluation against StreamLM v16 (H=16 & H=32, single-pool g_inh >= 0!)
int ift8_parity_eval(
    const float *dna_raw, int hc, int hl, int eff_on,
    int n_max, int n_init_hid, int stage, float ramp,
    uint64_t seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int8_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, int num_wins,
    ParityResult8 *out_r)
{
  EnergyConfigV17 ecfg = stage_ecfg_v16(stage, ramp);
  DenseParityBrainV17 brain;
  uint64_t life_seed = mix64(seed ^ 0x9e3779b97f4a7c15ULL);
  brain.init_birth(n_max, n_init_hid, dna_raw, hc, hl, life_seed, ecfg, eff_on != 0);

  float E = ecfg.E_init, prev_dE = 0.0f, cum_net = 0.0f;
  int prev_action = -1, repro = 0, ticks_alive = 0;
  int last_seen_win = -1, curr_win_step = 0;
  bool curr_win_failed = false;
  double hid_sum = 0.0;
  float x_ext[DenseParityBrainV17::P_N_BND];

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (wid >= 0 && wid < num_wins) { curr_win_step = 0; curr_win_failed = false; }
      last_seen_win = wid;
    }
    for (int i = 0; i < DenseParityBrainV17::P_N_BND; ++i) x_ext[i] = 0.0f;
    uint8_t hear_u8 = u8_seq[t];
    static constexpr uint8_t ACT8[8] = {64, 35, 36, 37, 38, 42, 43, 61};
    if (hear_u8 == 0 && prev_action >= 0 && prev_action < 8) hear_u8 = ACT8[prev_action];
    encode_cochlea(hear_u8, x_ext);
    int act_demo = action_index_of_byte_8(u8_seq[t]);
    if (act_demo >= 0) x_ext[OFF_PHON + act_demo] = 1.0f;
    for (int s = 0; s < N_SPK; ++s) x_ext[DenseParityBrainV17::P_OFF_SPK + s] = spk_seq[t * N_SPK + s];
    if (prev_action >= 0) {
      float ang = 0.7853981633974483f * float(prev_action);
      x_ext[DenseParityBrainV17::P_OFF_PROP + 0] = 0.35f;
      x_ext[DenseParityBrainV17::P_OFF_PROP + 1] = 0.35f * std::cos(ang);
      x_ext[DenseParityBrainV17::P_OFF_PROP + 2] = 0.35f * std::sin(ang);
    }

    float b_dE = tanhf_c(prev_dE * 0.1f);
    float b_E  = clampf((E - ecfg.E_init) / ecfg.E_init, -1.0f, 2.0f);
    StepTelemetry6 si = brain.step(x_ext, b_dE, b_E, true);
    hid_sum += double(si.n_hid_firing);

    float bv = 0.0f;
    int pred = decode_vocal_m8(brain, bv);
    if (eff_on != 0 && pred >= 0) {
      float eff_h = tanhf_c(bv);
      if (eff_h > brain.h[OFF_PHON + pred]) brain.h[OFF_PHON + pred] = eff_h;
    }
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
  for (int i = DenseParityBrainV17::P_N_BND; i < brain.N_max; ++i) {
    if (brain.alive[i]) { n_cort++; if (!brain.sens_rec[i]) n_deep++; }
  }
  out_r->fitness            = float(double(cum_net) + 25.0 * double(repro) + 0.005 * double(ticks_alive));
  out_r->cum_net_energy     = float(cum_net);
  out_r->energy_final       = float(E);
  out_r->g_inh_final        = brain.g_inh;
  out_r->mean_active_hid    = float(hid_sum / double(std::max(1, ticks_alive)));
  out_r->deep_interior_frac = float(double(n_deep) / double(std::max(1, n_cort)));
  out_r->ticks_alive        = ticks_alive;
  out_r->repro_count        = repro;
  out_r->awake_final        = brain.n_awake;
  return 0;
}

// Check 2: Full N=262,144 (1.00 GiB NVMe, 10 threads) Throughput & Sub-500ms NVMe Fork Check
int ift8_probe_nvme_speed_and_fork(
    const float *dna_raw, int hc, int hl,
    int n_total, int eff_on, int num_threads,
    const char *nvme_src, const char *nvme_dst,
    int T_warm, const uint8_t *u8_seq, NVMeProbeResult8 *out_r)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v16(3, 1.0f);
  AdultNVMeV17Brain<96> brain;
  if (!brain.init_adult(nvme_src, n_total, PV_SINGLE_NONNEG, eff_on != 0, true, 4,
                        dna_raw, hc, hl, 80808ULL, ecfg, SLM17_POST_CA_CUT))
    return -1;

  float x_ext[AdultNVMeV17Brain<96>::N_BND];
  int prev_a = -1;
  // Burn in 40 ticks so g_inh settles from 0.0 -> homeostatic equilibrium before timing steady-state throughput
  for (int t = 0; t < 40; ++t) {
    build_x_ext_m96(u8_seq[t], -1, nullptr, prev_a, eff_on != 0, x_ext);
    prev_a = brain.step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
  }
  long long hf = 0;
  auto t0 = std::chrono::steady_clock::now();
  for (int t = 0; t < T_warm; ++t) {
    build_x_ext_m96(u8_seq[40 + t], -1, nullptr, prev_a, eff_on != 0, x_ext);
    StepTelemetry6 si = brain.step(x_ext, 0.0f, 0.0f, true, false);
    hf += si.n_hid_firing;
    prev_a = si.emitted_idx;
  }
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  // Measure NVMe connectome fork latency
  AdultNVMeV17Brain<96> clone;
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

  clone.release_pages();
  brain.release_pages();
  return ok_f ? 0 : -2;
}

// ============================================================================
// Persistent Adult M=96 Brain Lifecycle & Socratic Dialogue C API
// ============================================================================
void *ift8_brain_create(
    const float *dna_raw, int hc, int hl,
    int n_total, int eff_on, uint64_t seed, int num_threads, const char *nvme_path_or_null)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV17 ecfg = stage_ecfg_v16(3, 1.0f);
  auto *b = new AdultNVMeV17Brain<96>();
  const char *nv = (nvme_path_or_null && nvme_path_or_null[0]) ? nvme_path_or_null : nullptr;
  if (!b->init_adult(nv, n_total, PV_SINGLE_NONNEG, eff_on != 0, true, 4,
                     dna_raw, hc, hl, seed, ecfg, SLM17_POST_CA_CUT)) {
    delete b;
    return nullptr;
  }
  return b;
}

void *ift8_brain_fork(void *src_handle, const char *nvme_path_or_null, int num_threads, double *out_fork_sec) {
  if (!src_handle) return nullptr;
  if (num_threads > 0) omp_set_num_threads(num_threads);
  auto *src = static_cast<AdultNVMeV17Brain<96> *>(src_handle);
  auto *dst = new AdultNVMeV17Brain<96>();
  const char *nv = (nvme_path_or_null && nvme_path_or_null[0]) ? nvme_path_or_null : nullptr;
  auto t0 = std::chrono::steady_clock::now();
  bool ok = dst->fork_from(*src, nv);
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (out_fork_sec) *out_fork_sec = sec;
  if (!ok) { delete dst; return nullptr; }
  return dst;
}

void *ift8_brain_load(const char *path, int num_threads) {
  if (num_threads > 0) omp_set_num_threads(num_threads);
  auto *b = new AdultNVMeV17Brain<96>();
  if (!b->load_checkpoint(path)) { delete b; return nullptr; }
  return b;
}

void ift8_brain_free(void *handle) {
  if (!handle) return;
  auto *b = static_cast<AdultNVMeV17Brain<96> *>(handle);
  b->release_pages();
  delete b;
}

int ift8_brain_save(void *handle, const char *path) {
  if (!handle || !path) return -1;
  return static_cast<AdultNVMeV17Brain<96> *>(handle)->save_checkpoint(path) ? 0 : -2;
}

int ift8_brain_info(void *handle, BrainInfo8 *out_info) {
  if (!handle || !out_info) return -1;
  auto *b = static_cast<AdultNVMeV17Brain<96> *>(handle);
  NVMeStats6 st = b->measure_stats();
  out_info->N_total            = b->N_total;
  out_info->M_ports            = 96;
  out_info->H_c                = b->dna.H_c;
  out_info->H_l                = b->dna.H_l;
  out_info->n_deep_cells       = b->n_deep_cells;
  out_info->efference_on       = b->efference_on ? 1 : 0;
  out_info->g_inh              = b->g_inh;
  out_info->deep_interior_frac = float(st.deep_interior_frac);
  out_info->w_sat_127_pct      = float(st.w_sat_127_pct);
  out_info->w_nonzero_pct      = float(st.w_nonzero_pct);
  out_info->s2_consol_pct      = float(st.s2_consol_pct);
  out_info->tick               = b->tick;
  return 0;
}

int ift8_brain_run_stream(
    void *handle, int num_threads, int plasticity_on, int reset_fast,
    int T, const uint8_t *u8_seq, const int16_t *demo_idx, const float *spk_seq,
    const int32_t *win_id_seq, const int16_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, int num_wins,
    StreamEvalMetrics8 *out_m)
{
  if (!handle) return -1;
  if (num_threads > 0) omp_set_num_threads(num_threads);
  auto *b = static_cast<AdultNVMeV17Brain<96> *>(handle);
  if (reset_fast) b->reset_fast_activity_for_probe();

  auto t0 = std::chrono::steady_clock::now();
  double E = b->ecfg.E_init, prev_dE = 0.0;
  int prev_action = -1, repro = 0, resusc = 0;
  int last_seen_win = -1, curr_win_step = 0;
  bool curr_win_failed = false, curr_win_spoke = false;
  int q1_t=0, q1_ok=0, q2_t=0, q2_ok=0, qtr_t=0, qtr_ok=0, unk_t=0, unk_sil=0, pr_t=0, pr_sil=0;
  long long hid_sum = 0, deep_sum = 0;
  float x_ext[AdultNVMeV17Brain<96>::N_BND];

  auto finish_win = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    if (win_cat_seq[wid] == CAT_UNKNOWN && !curr_win_spoke) unk_sil++;
  };

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (last_seen_win >= 0) finish_win(last_seen_win);
      if (wid >= 0 && wid < num_wins) {
        curr_win_step = 0; curr_win_failed = false; curr_win_spoke = false;
        uint8_t c = win_cat_seq[wid];
        if (c == CAT_1HOP) q1_t++;
        else if (c == CAT_2HOP) q2_t++;
        else if (c == CAT_MULTI_TR) qtr_t++;
        else if (c == CAT_UNKNOWN) unk_t++;
      }
      last_seen_win = wid;
    }
    const float *sp = spk_seq ? &spk_seq[size_t(t) * N_SPK] : nullptr;
    build_x_ext_m96(u8_seq[t], int(demo_idx[t]), sp, prev_action, b->efference_on, x_ext);
    float b_dE = tanhf_c(float(prev_dE) * 0.1f);
    float b_E  = clampf(float((E - double(b->ecfg.E_init)) / double(b->ecfg.E_init)), -1.0f, 2.0f);
    StepTelemetry6 si = b->step(x_ext, b_dE, b_E, plasticity_on != 0, false);
    hid_sum += si.n_hid_firing; deep_sum += si.n_deep_firing;
    bool spoke = (si.emitted_idx >= 0);
    prev_action = si.emitted_idx;

    double R_gain = 0.0, R_loss = 0.0;
    if (wid < 0) {
      pr_t++; if (!spoke) pr_sil++;
    } else if (wid < num_wins && spoke) {
      curr_win_spoke = true;
      int L = int(win_len_seq[wid]); uint8_t c = win_cat_seq[wid];
      if (curr_win_failed || curr_win_step >= L) {
        if (L == 0 && !curr_win_failed) { R_loss = double(b->ecfg.E_toxin); curr_win_failed = true; }
        else { R_loss = double(extra_babble_loss_v16(b->ecfg, L)); curr_win_failed = true; }
      } else {
        int tgt = int(win_tgt_seq[wid * SEQ_CAP + curr_win_step]);
        if (tgt >= 0 && si.emitted_idx == tgt) {
          curr_win_step++;
          if (curr_win_step == L) {
            R_gain = double(seq_terminal_food_v16(food_for_cat_v16(b->ecfg, c), L));
            if (c == CAT_1HOP) q1_ok++;
            else if (c == CAT_2HOP) q2_ok++;
            else if (c == CAT_MULTI_TR) qtr_ok++;
          }
        } else {
          R_loss = double(miss_effort_loss_v16(b->ecfg, c, L));
          curr_win_failed = true;
        }
      }
    }
    double dE = R_gain - R_loss - double(b->ecfg.C_basal) - si.brain_atp - (spoke ? double(b->ecfg.C_speak_ATP) : 0.0);
    E += dE; prev_dE = (wid >= 0 || R_gain > 0.0 || R_loss > 0.0) ? dE : 0.0;
    while (E >= double(b->ecfg.E_cap)) { E -= double(b->ecfg.E_export); repro++; }
    if (E <= 0.0) { resusc++; E = double(b->ecfg.E_init); prev_dE = 0.0; }
  }
  if (last_seen_win >= 0) finish_win(last_seen_win);
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  if (out_m) {
    NVMeStats6 st = b->measure_stats();
    out_m->acc_1hop        = q1_t  ? float(q1_ok)/float(q1_t) : 0.0f;
    out_m->acc_2hop        = q2_t  ? float(q2_ok)/float(q2_t) : 0.0f;
    out_m->acc_trust       = qtr_t ? float(qtr_ok)/float(qtr_t) : 0.0f;
    out_m->unknown_silence = unk_t ? float(unk_sil)/float(unk_t) : 1.0f;
    out_m->prose_silence   = pr_t  ? float(pr_sil)/float(pr_t) : 1.0f;
    out_m->mean_active_hid = float(double(hid_sum)/double(std::max(1, T)));
    out_m->mean_deep_hid   = float(double(deep_sum)/double(std::max(1, T)));
    out_m->g_inh_final     = b->g_inh;
    out_m->w_sat_127_pct   = float(st.w_sat_127_pct);
    out_m->bytes_per_sec   = float(double(T)/std::max(1e-6, wall));
    out_m->wall_sec        = float(wall);
    out_m->q1_tot=q1_t; out_m->q1_ok=q1_ok; out_m->q2_tot=q2_t; out_m->q2_ok=q2_ok;
    out_m->qtr_tot=qtr_t; out_m->qtr_ok=qtr_ok; out_m->unk_tot=unk_t; out_m->unk_sil=unk_sil;
    out_m->prose_tot=pr_t; out_m->prose_sil=pr_sil;
    out_m->repro_total=repro; out_m->resusc_total=resusc;
  }
  return 0;
}

int ift8_brain_query_seq(
    void *handle, const char *key, int key_len,
    int resp_ticks, int max_chars, int plasticity_on, int reset_fast,
    char *out_buf, float *out_peak_voc, int *out_first_lat)
{
  auto *b = static_cast<AdultNVMeV17Brain<96> *>(handle);
  if (!b) return 0;
  FastStateSnapshot6 snap;
  if (!plasticity_on) snap = b->take_fast_snapshot();
  if (reset_fast) b->reset_fast_activity_for_probe();

  float x_ext[AdultNVMeV17Brain<96>::N_BND];
  int prev_a = -1;
  const char *pre = " quiet ridge. ";
  for (const char *p = pre; *p; ++p) {
    build_x_ext_m96(uint8_t(*p), -1, nullptr, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, plasticity_on != 0, false).emitted_idx;
  }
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
  for (int w = 0; w < resp_ticks; ++w) {
    build_x_ext_m96(0, -1, nullptr, prev_a, b->efference_on, x_ext);
    StepTelemetry6 si = b->step(x_ext, 0.0f, 0.0f, plasticity_on != 0, false);
    if (si.best_voc > peak_v) peak_v = si.best_voc;
    prev_a = si.emitted_idx;
    if (si.emitted_idx >= 0) {
      if (first_lat < 0) first_lat = w;
      if (int(out.size()) < max_chars) out.push_back(char(si.emitted_byte));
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

// Hear ONE peer acoustic utterance `key <gap=2> val` on spk_id (strictly blood_dE = 0, ZERO weight copy!)
void ift8_brain_hear_once(void *handle, const char *key, int key_len,
                          const char *val, int val_len, int spk_id)
{
  auto *b = static_cast<AdultNVMeV17Brain<96> *>(handle);
  if (!b || val_len <= 0 || val_len > SEQ_CAP) return;
  float spk4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (spk_id >= 0 && spk_id < 4) spk4[spk_id] = 1.0f;
  const float *sp = (spk_id >= 0 && spk_id < 4) ? spk4 : nullptr;
  const char *pre = " steady ridge. ";
  const char *pst = " calm wind. ";
  float x_ext[AdultNVMeV17Brain<96>::N_BND];
  int prev_a = -1;
  for (const char *p = pre; *p; ++p) {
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
    int pidx = char_to_port96(uint8_t(val[s]));
    build_x_ext_m96(uint8_t(val[s]), pidx, sp, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
  }
  for (const char *p = pst; *p; ++p) {
    build_x_ext_m96(uint8_t(*p), -1, nullptr, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, 0.0f, 0.0f, true, false).emitted_idx;
  }
}

// Physical environment verification trial on `?key`: brain speaks, environment delivers natural metabolic blood_dE (+food / -toxin)!
int ift8_brain_verify_once(void *handle, const char *key, int key_len,
                           const char *true_val, int val_len, int resp_ticks, char *out_buf)
{
  auto *b = static_cast<AdultNVMeV17Brain<96> *>(handle);
  if (!b || val_len <= 0 || val_len > SEQ_CAP) return 0;
  int tgt[SEQ_CAP];
  for (int s = 0; s < val_len; ++s) {
    tgt[s] = char_to_port96(uint8_t(true_val[s]));
    if (tgt[s] < 0) return 0;
  }
  float x_ext[AdultNVMeV17Brain<96>::N_BND];
  int prev_a = -1;
  const char *pre = " steady ridge. ";
  for (const char *p = pre; *p; ++p) {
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

  double E = b->ecfg.E_init, prev_dE = 0.0;
  int step_ok = 0;
  bool failed = false, completed = false;
  std::string out;
  for (int w = 0; w < resp_ticks; ++w) {
    build_x_ext_m96(0, -1, nullptr, prev_a, b->efference_on, x_ext);
    float b_dE = tanhf_c(float(prev_dE) * 0.1f);
    float b_E  = clampf(float((E - b->ecfg.E_init) / b->ecfg.E_init), -1.0f, 2.0f);
    StepTelemetry6 si = b->step(x_ext, b_dE, b_E, true, false);
    prev_a = si.emitted_idx;
    double dE = -double(b->ecfg.C_basal) - si.brain_atp;
    if (si.emitted_idx >= 0) {
      if (int(out.size()) < val_len) out.push_back(char(si.emitted_byte));
      dE -= double(b->ecfg.C_speak_ATP);
      if (failed || step_ok >= val_len) {
        dE -= double(extra_babble_loss_v16(b->ecfg, val_len)); failed = true;
      } else if (si.emitted_idx == tgt[step_ok]) {
        step_ok++;
        if (step_ok == val_len) { dE += double(seq_terminal_food_v16(b->ecfg.E_food, val_len)); completed = true; }
      } else {
        dE -= double(miss_effort_loss_v16(b->ecfg, CAT_1HOP, val_len)); failed = true;
      }
    }
    E = std::min(double(b->ecfg.E_cap), std::max(10.0, E + dE));
    prev_dE = dE;
  }
  const char *pst = " calm wind. ";
  for (const char *p = pst; *p; ++p) {
    build_x_ext_m96(uint8_t(*p), -1, nullptr, prev_a, b->efference_on, x_ext);
    prev_a = b->step(x_ext, tanhf_c(float(prev_dE) * 0.1f), clampf(float((E - b->ecfg.E_init) / b->ecfg.E_init), -1.0f, 2.0f), true, false).emitted_idx;
    prev_dE = 0.0;
  }
  if (out_buf) {
    int n = int(out.size());
    if (n > 0) std::memcpy(out_buf, out.data(), size_t(n));
    out_buf[n] = '\0';
  }
  return completed ? 1 : 0;
}

int ift8_brain_teach_seq(void *handle, const char *key, int key_len,
                         const char *val, int val_len, int max_rounds,
                         int *out_rounds_used, char *out_recall_buf, float *out_peak_voc)
{
  auto *b = static_cast<AdultNVMeV17Brain<96> *>(handle);
  if (!b || val_len <= 0 || val_len > SEQ_CAP) return 0;
  int used = 0, consec_ok = 0;
  int resp_w = (val_len >= 3) ? 12 : ((val_len == 2) ? 8 : 6);
  char vbuf[16] = {0};
  for (int r = 0; r < max_rounds; ++r) {
    used = r + 1;
    b->reset_fast_activity_for_probe();
    ift8_brain_hear_once(handle, key, key_len, val, val_len, -1);
    int ok = ift8_brain_verify_once(handle, key, key_len, val, val_len, resp_w, vbuf);
    if (ok) { consec_ok++; if (consec_ok >= 2) break; } else consec_ok = 0;
  }
  char buf[16] = {0}; float pv = 0.0f; int lat = -1;
  int n = ift8_brain_query_seq(handle, key, key_len, resp_w, val_len, 0, 1, buf, &pv, &lat);
  if (out_rounds_used) *out_rounds_used = used;
  if (out_recall_buf) std::memcpy(out_recall_buf, buf, size_t(n + 1));
  if (out_peak_voc)   *out_peak_voc = pv;
  return (n == val_len && std::memcmp(buf, val, size_t(val_len)) == 0) ? 1 : 0;
}

} // extern "C"
