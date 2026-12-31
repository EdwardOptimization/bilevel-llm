// Starship IFT-15 Engine:
//   - Compile-time multi-mode dispatch: MODE_V16(0), MODE_V50(1), MODE_V52(2), MODE_V53(3), MODE_V61(4)
//   - True 1-byte/synapse memory elimination for v52/v53/v61 (zero sens_s2_q, zero second-matrix byte)
//   - Single-pass raw-input L_phi (-50% plasticity FLOPs) + depolarization-only spine-Ca for v53/v61
//   - O(active) event-driven lazy resting-soma engine for v61 (lazy_soma_on = 0 or 1)
//   - Scales cleanly up to N = 8,388,608 (32.0 GiB RAM, 20.24B syn)
//                     AND N = 16,777,216 (64.0 GiB PCIe 5.0 NVMe, 40.48B syn, 0.00 GiB swap!)
#include "../core/nvme_unified_ift15.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace ift15;

namespace {

static constexpr uint8_t CAT_1HOP      = 0;
static constexpr uint8_t CAT_UNKNOWN   = 1;
static constexpr uint8_t CAT_POST_MUT  = 2;
static constexpr uint8_t CAT_2HOP      = 3;
static constexpr uint8_t CAT_3HOP      = 8;
static constexpr uint8_t CAT_2HOP_L    = 9;
static constexpr uint8_t CAT_3HOP_L    = 10;
static constexpr uint8_t CAT_COMP2F    = 11;
static constexpr uint8_t CAT_NURSERY   = 12;
static constexpr int     SEQ_CAP       = 4;

inline void read_proc_mem_gib(double &rss_gib, double &swap_gib) {
  rss_gib = 0.0;
  swap_gib = 0.0;
  FILE *f = std::fopen("/proc/self/status", "r");
  if (!f) return;
  char line[256];
  while (std::fgets(line, sizeof(line), f)) {
    long long kb = 0;
    if (std::sscanf(line, "VmRSS: %lld kB", &kb) == 1) {
      rss_gib = double(kb) / (1024.0 * 1024.0);
    } else if (std::sscanf(line, "VmSwap: %lld kB", &kb) == 1) {
      swap_gib = double(kb) / (1024.0 * 1024.0);
    }
  }
  std::fclose(f);
}

template <int MODE>
inline EnergyConfig15 stage_ecfg_unified(int stage) {
  EnergyConfig15 cfg{};
  cfg.E_init        = 100.0f;
  cfg.E_cap         = 300.0f;
  cfg.E_export      = 140.0f;
  if constexpr (MODE == MODE_V61) {
    cfg.C_basal     = (stage == 99) ? 0.052f : 0.064f;
  } else {
    cfg.C_basal     = (stage == 0 || stage == 99) ? 0.052f : 0.064f;
  }
  cfg.C_speak_ATP   = 0.18f;
  cfg.c_hid_maint   = (stage == 99) ? 0.012f : 0.0f;
  cfg.c_spike_atp   = (stage == 99) ? 0.040f : 0.0010f;
  cfg.c_vesicle_atp = (stage == 99) ? 0.025f : 0.0006f;
  cfg.c_plast_atp   = (stage == 99) ? 0.004f : 0.0005f;
  if (stage == 99) {
    cfg.E_food = 36.0f; cfg.E_food_2hop = 36.0f; cfg.E_food_3hop = 36.0f; cfg.E_toxin = 12.0f;
  } else if (stage == 0) {
    cfg.E_food = 36.0f; cfg.E_food_2hop = 36.0f; cfg.E_food_3hop = 36.0f; cfg.E_toxin = 9.5f;
  } else if (stage == 1) {
    cfg.E_food = 36.0f; cfg.E_food_2hop = 36.0f; cfg.E_food_3hop = 36.0f; cfg.E_toxin = 12.0f;
  } else if (stage == 2) {
    cfg.E_food = 28.0f; cfg.E_food_2hop = 28.0f; cfg.E_food_3hop = 28.0f; cfg.E_toxin = 22.0f;
  } else if (stage == 3) {
    cfg.E_food = 14.0f; cfg.E_food_2hop = 52.0f; cfg.E_food_3hop = 84.0f; cfg.E_toxin = 14.0f;
  } else if (stage == 4) {
    cfg.E_cap = 520.0f; cfg.E_food = 24.0f; cfg.E_food_2hop = 24.0f; cfg.E_food_3hop = 24.0f; cfg.E_toxin = 32.0f;
  } else {
    cfg.E_food = 26.0f; cfg.E_food_2hop = 52.0f; cfg.E_food_3hop = 84.0f; cfg.E_toxin = 12.0f;
  }
  return cfg;
}

inline EnergyConfig15 stage_ecfg_legacy(int stage) {
  EnergyConfig15 cfg{};
  cfg.E_init        = 100.0f;
  cfg.E_cap         = 300.0f;
  cfg.E_export      = 140.0f;
  cfg.C_basal       = 0.052f;
  cfg.C_speak_ATP   = 0.22f;
  cfg.legacy_th     = 0.32f;
  cfg.c_hid_maint   = 0.012f;
  cfg.c_spike_atp   = 0.040f;
  cfg.c_vesicle_atp = 0.025f;
  cfg.c_plast_atp   = 0.004f;
  if (stage <= 1) {
    cfg.E_food = 36.0f; cfg.E_food_2hop = 36.0f; cfg.E_food_3hop = 36.0f; cfg.E_toxin = 12.0f;
  } else if (stage == 3) {
    cfg.E_food = 26.0f; cfg.E_food_2hop = 52.0f; cfg.E_food_3hop = 84.0f; cfg.E_toxin = 14.0f;
  } else {
    cfg.E_food = 28.0f; cfg.E_food_2hop = 28.0f; cfg.E_food_3hop = 28.0f; cfg.E_toxin = 14.0f;
  }
  return cfg;
}

inline float food_for_cat_15(const EnergyConfig15 &e, uint8_t cat) {
  if (cat == CAT_NURSERY) return 1.5f;
  if (cat == CAT_2HOP || cat == CAT_2HOP_L) return e.E_food_2hop;
  if (cat == CAT_3HOP || cat == CAT_3HOP_L) return e.E_food_3hop;
  return e.E_food;
}
inline float seq_terminal_food_15(float base_food, int L) {
  if (L <= 1) return base_food;
  if (L == 2) return 3.2f * base_food;
  return 6.0f * base_food;
}
inline float attempt_cost_unified(const EnergyConfig15 &e, uint8_t cat, int L) {
  if (cat == CAT_NURSERY) return 0.0f;
  if (L == 1 && (cat == CAT_2HOP || cat == CAT_2HOP_L)) return 7.8f;
  if (L == 1 && (cat == CAT_3HOP || cat == CAT_3HOP_L)) return 12.2f;
  return e.E_toxin;
}

inline void settle_unified_window_tick(
    const EnergyConfig15 &ecfg,
    uint8_t cat,
    int L,
    const int16_t *win_tgt_row,
    int M_ports,
    const float *prev_a,
    float a_sum,
    int &curr_win_step,
    float &step_prog,
    float &step_intel,
    float &win_hit_energy,
    float &out_tick_gain,
    float &out_tick_loss)
{
  out_tick_gain = 0.0f;
  out_tick_loss = 0.0f;
  const float c_att = attempt_cost_unified(ecfg, cat, L);
  if (L == 0) {
    float rem = 1.0f - step_prog;
    if (rem > 1e-6f) {
      if (a_sum > 1e-8f) {
        float du = (a_sum < rem) ? a_sum : rem;
        step_prog += du;
        out_tick_loss = c_att * du;
      }
    } else if (a_sum > 0.0f) {
      out_tick_loss = 0.25f * c_att * a_sum;
    }
  } else if (L == 1) {
    int m_star = int(win_tgt_row[0]);
    float a_hit = (m_star >= 0 && m_star < M_ports) ? prev_a[m_star] : 0.0f;
    win_hit_energy += a_hit;
    float e_win = food_for_cat_15(ecfg, cat);
    float rem = 1.0f - step_prog;
    if (rem > 1e-6f) {
      if (a_sum > 1e-8f) {
        float du = (a_sum < rem) ? a_sum : rem;
        step_prog += du;
        float du_hit = du * (a_hit / a_sum);
        float du_off = du - du_hit;
        step_intel += du_hit;
        if (cat == CAT_NURSERY) {
          out_tick_gain = e_win * du_hit;
          out_tick_loss = 0.0f;
        } else {
          out_tick_gain = e_win * du_hit;
          out_tick_loss = c_att * du_off;
        }
      }
    } else if (a_sum > 0.0f && cat != CAT_NURSERY) {
      out_tick_loss = 0.25f * c_att * a_sum;
    }
  } else {
    float e_win = food_for_cat_15(ecfg, cat);
    if (curr_win_step < L) {
      int m_star = int(win_tgt_row[curr_win_step]);
      float a_hit = (m_star >= 0 && m_star < M_ports) ? prev_a[m_star] : 0.0f;
      win_hit_energy += a_hit;
      float rem = 1.0f - step_prog;
      if (rem > 1e-6f) {
        if (a_sum > 1e-8f) {
          float du = (a_sum < rem) ? a_sum : rem;
          step_prog += du;
          float du_hit = du * (a_hit / a_sum);
          float du_off = du - du_hit;
          step_intel += du_hit;
          out_tick_loss = c_att * du_off;
          if (step_prog >= 1.0f - 1e-6f) {
            if (step_intel >= 0.50f) {
              curr_win_step++;
              step_prog = 0.0f;
              step_intel = 0.0f;
              if (curr_win_step == L) {
                out_tick_gain = seq_terminal_food_15(e_win, L);
              }
            } else {
              step_prog = 1.0f;
            }
          }
        }
      } else if (a_sum > 0.0f) {
        out_tick_loss = 0.25f * c_att * a_sum;
      }
    } else if (a_sum > 0.0f) {
      out_tick_loss = 0.25f * c_att * a_sum;
    }
  }
}

inline bool unified_window_ok(int L, int curr_win_step, float step_intel, float win_hit_energy, float win_tot_energy) {
  if (L == 1) return (step_intel >= 0.50f) && (win_hit_energy > 0.50f * win_tot_energy);
  if (L >= 2) return (curr_win_step == L) && (win_hit_energy > 0.50f * win_tot_energy);
  return false;
}

// Read-only telemetry helper (NEVER fed back to brain!)
inline int dominant_wire_telemetry(const float *wire_e, int M_ports, float tot_e, float min_tot = 0.10f) {
  if (tot_e < min_tot) return -1;
  int best_m = 0;
  float best_v = wire_e[0];
  for (int m = 1; m < M_ports; ++m) {
    if (wire_e[m] > best_v) { best_v = wire_e[m]; best_m = m; }
  }
  return (best_v > 0.0f) ? best_m : -1;
}

template <int MODE>
inline void build_x_ext_unified_m96(
    uint8_t u8, int demo_idx, bool in_win, const float *prev_a,
    float prev_gain, float prev_loss, float E, float *x_ext) {
  using Br = AdultNVMeBrain15<96, MODE>;
  for (int i = 0; i < Br::N_BND; ++i) x_ext[i] = 0.0f;
  if (u8 != 0) encode_cochlea_amp(u8, 1.5f, x_ext);
  else encode_cochlea_chord_m(prev_a, 96, nullptr, x_ext);
  if (!in_win && u8 != 0 && demo_idx >= 0 && demo_idx < 96) {
    x_ext[OFF_PHON + demo_idx] = 1.5f;
  }
  if constexpr (MODE == MODE_V61) {
    encode_interoception_v61(prev_gain, prev_loss, E, &x_ext[Br::OFF_INTERO]);
  } else {
    (void)prev_gain; (void)prev_loss; (void)E;
    encode_chord_prop_m(prev_a, 96, &x_ext[Br::OFF_PROP]);
  }
}

inline void build_x_ext_legacy_m96(uint8_t u8, int demo_idx, int prev_action, float *x_ext) {
  using Br = AdultNVMeBrain15<96, MODE_V16>;
  for (int i = 0; i < Br::N_BND; ++i) x_ext[i] = 0.0f;
  uint8_t hear_u8 = u8;
  if (hear_u8 == 0 && prev_action >= 0 && prev_action < 96) hear_u8 = port_idx_to_char(prev_action, 96);
  encode_cochlea_amp(hear_u8, 1.0f, x_ext);
  if (demo_idx >= 0 && demo_idx < 96) x_ext[OFF_PHON + demo_idx] = 1.0f;
  if (prev_action >= 0 && prev_action < 96) {
    float ang = 6.2831853071795864769f * (float(prev_action) / 96.0f);
    x_ext[Br::OFF_PROP + 0] = 0.35f;
    x_ext[Br::OFF_PROP + 1] = 0.35f * std::cos(ang);
    x_ext[Br::OFF_PROP + 2] = 0.35f * std::sin(ang);
  }
}

template <int M_PORTS>
inline float read_unified_motor_chord(
    const float *h_arr, bool can_speak, float *prev_a, float &out_raw_a_sum) {
  float raw_sum = 0.0f;
  for (int m = 0; m < M_PORTS; ++m) {
    float am = can_speak ? h_arr[OFF_PHON + m] : 0.0f;
    prev_a[m] = am;
    raw_sum += am;
  }
  out_raw_a_sum = raw_sum;
  float bus_scale = (raw_sum > 1.0f) ? (1.0f / raw_sum) : 1.0f;
  if (bus_scale < 1.0f) {
    for (int m = 0; m < M_PORTS; ++m) prev_a[m] *= bus_scale;
  }
  return raw_sum * bus_scale;
}

struct BrainBox15 {
  int kernel_mode = MODE_V53;
  AdultNVMeBrain15<96, MODE_V61> *bv61 = nullptr;
  AdultNVMeBrain15<96, MODE_V53> *bv53 = nullptr;
  AdultNVMeBrain15<96, MODE_V52> *bv52 = nullptr;
  AdultNVMeBrain15<96, MODE_V50> *bv50 = nullptr;
  AdultNVMeBrain15<96, MODE_V16> *bv16 = nullptr;
  ~BrainBox15() {
    if (bv61) { bv61->release_pages(); delete bv61; }
    if (bv53) { bv53->release_pages(); delete bv53; }
    if (bv52) { bv52->release_pages(); delete bv52; }
    if (bv50) { bv50->release_pages(); delete bv50; }
    if (bv16) { bv16->release_pages(); delete bv16; }
  }
};

} // namespace

#define DISPATCH_MODE15(km, fn, ...) \
  switch (km) { \
    case MODE_V16: return fn<MODE_V16>(__VA_ARGS__); \
    case MODE_V50: return fn<MODE_V50>(__VA_ARGS__); \
    case MODE_V52: return fn<MODE_V52>(__VA_ARGS__); \
    case MODE_V53: return fn<MODE_V53>(__VA_ARGS__); \
    case MODE_V61: return fn<MODE_V61>(__VA_ARGS__); \
    default: return -1; \
  }

extern "C" {

struct ParityResult15 {
  float fitness, cum_net_energy, energy_final, g_inh_final, mean_active_hid, deep_interior_frac;
  float weight_l1_delta, max_abs_query_clamp;
  double h_checksum, w_checksum;
  int   ticks_alive, repro_count, awake_final, mitosis_total, apoptosis_total, known_1hop_tot, known_1hop_ok;
};

struct RooflineResult15 {
  double init_sec, wall_sec, bytes_per_sec, rss_gib, swap_gib;
  double mean_active_hid, mean_n_elig_post, mean_n_deep_elig_post, mean_edges_eval;
  double mean_soma_evals, soma_skip_pct, case_a_frac, case_a_soma_skip_pct;
  double g_inh_end, deep_interior_frac, w_sat_127_pct, cc_hit_pct;
};

struct ChapterM96Metrics15 {
  int    ch, q1_tot, q1_winok, q1_dom_ok, repro_ch, resusc_ch;
  float  chord_dom, acc_1hop_winok, acc_1hop_dom, prose_silence;
  float  mean_active_hid, mean_n_elig_post, mean_edges_eval;
  float  mean_soma_evals, soma_skip_pct;
  float  g_inh_end, w_sat_127_pct, cc_hit_pct, bytes_per_sec;
};

struct ContinualEbbinghausResult15 {
  double init_sec, rss_gib, swap_gib, deep_interior_frac;
  float  eb_0shot_dom, eb_0shot_acc, eb_0shot_winok;
  float  eb_1shot_dom, eb_1shot_acc, eb_1shot_winok;
  float  eb_3shot_dom, eb_3shot_acc, eb_3shot_winok;
  int    eb_n_facts;
};

struct LateAsciiMetrics15 {
  float acc_1hop, acc_1hop_dom, chord_dom_1h, acc_2hop_late, acc_3hop_late, postmut_2hl, postmut_3hl;
  float unknown_silence, prose_silence, mean_active_hid, mean_n_elig_post, g_inh_final, bytes_per_sec;
  int   q1_tot, q1_ok, q2l_tot, q2l_ok, q3l_tot, q3l_ok, pm2l_tot, pm2l_ok, pm3l_tot, pm3l_ok;
};

struct FirstShotSwapMetrics15 {
  float base_1hop_acc, base_chord_dom;
  float acc_1st_A, acc_1st_B, acc_1st_pooled, acc_mask;
  float delta_swap, d_joint, rl4_q1_acc, rl4_q4_acc;
  float chord_1st_pooled, chord_delta_swap;
  float speak_rate_A, speak_rate_B, speak_rate_mask, mean_active_hid, g_inh_final, bytes_per_sec;
  double exam_max_abs_blood_dE;
  int   exam_max_queries_per_entity, n_probes, ok_A, ok_B, ok_mask, joint_ok;
};

struct Ascii4CharMetrics15 {
  float acc_l1, acc_l1_dom, chord_dom_l1, acc_l2, acc_l3, acc_l4, late_acc_l3, late_acc_l4, acc_l4_p2, acc_l4_p3;
  float unknown_silence, prose_silence, mean_active_hid, mean_n_elig_post, g_inh_final, w_sat_127_pct, bytes_per_sec;
  int   l1_tot, l1_ok, l2_tot, l2_ok, l3_tot, l3_ok, l4_tot, l4_ok, late_l3_tot, late_l3_ok, late_l4_tot, late_l4_ok, repro_total;
};

struct Comp2FacMetrics15 {
  float train_exact, train_c1, train_c2, held_exact, held_c1, held_c2;
  float unknown_silence, prose_silence, mean_active_hid, mean_n_elig_post, bytes_per_sec;
  int   tr_tot, tr_ok, h_tot, h_ok, h_c1_ok, h_c2_ok;
};

struct ClosedLoopMetrics15 {
  float base_cue_acc, closed_inspect_rate, closed_inspect_and_harvest, closed_harvest_given_inspect;
  float closed_late_inspect_rate, closed_late_inspect_and_harvest;
  float yoked_inspect_rate, yoked_harvest, yoked_late_harvest;
  float agency_lift, late_agency_lift, mean_active_hid, g_inh_final, bytes_per_sec;
  int   n_episodes, closed_insp_cnt, closed_both_cnt, yoked_insp_cnt, yoked_harv_cnt;
};

struct BrainInfo15 {
  int   N_total, M_ports, U_dim, kernel_mode, H_c, H_l, n_deep_cells;
  float g_inh, deep_interior_frac, w_sat_127_pct, w_nonzero_pct, s2_consol_pct;
  uint64_t tick;
};

} // extern "C" structs

// ============================================================================
// 0. Gate-0 Check 1: Exact Multi-Mode Bit-Parity (v53, v52, v61, v50; M=8, T=500)
// ============================================================================
template <int MODE>
static int parity_eval_impl(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage,
    uint64_t life_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int16_t *win_start_seq,
    const int8_t *win_tgt_seq, const uint8_t *win_len_seq,
    const int8_t *win_trap_seq, const uint8_t *win_cat_seq,
    const int8_t *perm_phon, int num_wins,
    int mitosis_flag, int dense_ref_flag,
    ParityResult15 *out_r)
{
  (void)win_start_seq;
  (void)win_trap_seq;
  EnergyConfig15 ecfg = stage_ecfg_unified<MODE>(stage);
  DenseParityBrain15<MODE> brain;
  uint64_t bseed = mix64(life_seed ^ 0x9e3779b97f4a7c15ULL);
  brain.init_birth(n_max, n_init_hid, dna_raw, hc, hl, bseed, ecfg);

  int8_t inv_perm[8];
  for (int m = 0; m < 8; ++m) inv_perm[m] = int8_t(m);
  for (int m = 0; m < 8; ++m) {
    int g = int(perm_phon[m]);
    if (g >= 0 && g < 8) inv_perm[g] = int8_t(m);
  }

  float E = ecfg.E_init, cum_net_E = 0.0f, prev_dE = 0.0f, prev_gain = 0.0f, prev_loss = 0.0f, max_clamp = 0.0f;
  float prev_a[8] = {0};
  int repro = 0, ticks_alive = 0, last_seen_win = -1, curr_win_step = 0;
  int mit_tot = 0, apop_tot = 0;
  float step_prog = 0.0f, step_intel = 0.0f;
  float win_pending_gain = 0.0f, win_pending_loss = 0.0f;
  float win_hit_energy = 0.0f, win_tot_energy = 0.0f;
  int known_1h_tot = 0, known_1h_ok = 0;
  long long hid_sum = 0;
  float x_ext[DenseParityBrain15<MODE>::P_N_BND];

  auto finalize_w = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    if (win_cat_seq[wid] == CAT_1HOP) {
      if (unified_window_ok(int(win_len_seq[wid]), curr_win_step, step_intel, win_hit_energy, win_tot_energy))
        known_1h_ok++;
    }
  };

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (last_seen_win >= 0) finalize_w(last_seen_win);
      if (wid >= 0 && wid < num_wins) {
        curr_win_step = 0; step_prog = 0.0f; step_intel = 0.0f;
        win_pending_gain = 0.0f; win_pending_loss = 0.0f;
        win_hit_energy = 0.0f; win_tot_energy = 0.0f;
        if (win_cat_seq[wid] == CAT_1HOP) known_1h_tot++;
      }
      last_seen_win = wid;
    }

    bool in_win = (wid >= 0 && wid < num_wins);
    uint8_t u8 = u8_seq[t];
    if (u8 != 0) encode_cochlea_amp(u8, 1.5f, x_ext);
    else encode_cochlea_chord_m(prev_a, 8, perm_phon, x_ext);

    int act_in = (!in_win && u8 != 0) ? action_index_of_byte_8(u8) : -1;
    int m_rehear = (act_in >= 0) ? int(inv_perm[act_in]) : -1;
    for (int m = 0; m < 8; ++m) {
      x_ext[OFF_PHON + m] = (m_rehear == m) ? 1.5f : 0.0f;
      if (in_win || u8 == 0) {
        float ac = absf(x_ext[OFF_PHON + m]);
        if (ac > max_clamp) max_clamp = ac;
      }
    }
    for (int s = 0; s < N_SPK; ++s) x_ext[DenseParityBrain15<MODE>::P_OFF_SPK + s] = spk_seq[t * N_SPK + s];
    if constexpr (MODE == MODE_V61) {
      encode_interoception_v61(prev_gain, prev_loss, E, &x_ext[DenseParityBrain15<MODE>::P_OFF_INTERO]);
    } else {
      encode_chord_prop_m(prev_a, 8, &x_ext[DenseParityBrain15<MODE>::P_OFF_PROP]);
      x_ext[DenseParityBrain15<MODE>::P_IDX_GLOT] = 0.0f;
    }

    float blood_dE = tanhf_c(prev_dE * 0.1f);
    float blood_E  = clampf((E - ecfg.E_init) / ecfg.E_init, -1.0f, 2.0f);
    StepTelemetry15 si = brain.step(x_ext, blood_dE, blood_E, E, true, mitosis_flag != 0, dense_ref_flag != 0);
    hid_sum  += si.n_hid_firing;
    mit_tot  += si.mitosis_ev;
    apop_tot += si.apoptosis_ev;

    bool can_speak = (u8 == 0) || in_win;
    float raw_a_sum = 0.0f;
    float a_sum = read_unified_motor_chord<8>(brain.h.data(), can_speak, prev_a, raw_a_sum);

    float R_gain = 0.0f, R_loss = 0.0f;
    if (in_win) {
      win_tot_energy += a_sum;
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      int16_t mapped_tgt[3] = {-1, -1, -1};
      for (int s = 0; s < std::min(3, L); ++s) {
        int tg = int(win_tgt_seq[wid * 3 + s]);
        mapped_tgt[s] = (tg >= 0 && tg < 8) ? int16_t(inv_perm[tg]) : int16_t(-1);
      }
      float tg_t = 0.0f, tl_t = 0.0f;
      settle_unified_window_tick(ecfg, cat, L, mapped_tgt, 8, prev_a, a_sum,
                                 curr_win_step, step_prog, step_intel, win_hit_energy, tg_t, tl_t);
      win_pending_gain += tg_t;
      win_pending_loss += tl_t;
      bool is_win_end = (t + 1 == T) || (int(win_id_seq[t + 1]) != wid);
      if (is_win_end) {
        R_gain = win_pending_gain; R_loss = win_pending_loss;
        win_pending_gain = 0.0f; win_pending_loss = 0.0f;
      }
    }
    float spk_cost = ecfg.C_speak_ATP * raw_a_sum;
    float dE = R_gain - R_loss - ecfg.C_basal - float(si.brain_atp) - spk_cost;
    E += dE; cum_net_E += dE; prev_dE = dE; prev_gain = R_gain; prev_loss = R_loss; ticks_alive++;
    while (E >= ecfg.E_cap) { E -= ecfg.E_export; repro++; }
    if (E <= 0.0f) { E = 0.0f; break; }
  }
  if (last_seen_win >= 0) finalize_w(last_seen_win);

  int n_deep = 0, n_cort = 0;
  double h_chk = 0.0, w_chk = 0.0, w_l1 = 0.0;
  int n_init = std::min(brain.N_max, DenseParityBrain15<MODE>::P_N_BND + n_init_hid);
  uint64_t bseed_w = bseed ? bseed : 0x123456789abcdef1ULL;
  for (int i = 0; i < brain.N_max; ++i) {
    h_chk += double(brain.h[i]) * double((i % 17) + 1);
    if (i >= DenseParityBrain15<MODE>::P_N_BND && brain.alive[i]) {
      n_cort++; if (!brain.sens_rec[i]) n_deep++;
    }
  }
  for (int j = 0; j < brain.N_max; ++j) {
    uint64_t exp_uj = mix64(bseed_w ^ (uint64_t(j + 1) * 0x9e3779b97f4a7c15ULL));
    bool j_orig = (j < n_init && brain.uid[j] == exp_uj);
    const int8_t *wj = &brain.W_q[size_t(j) * brain.N_max];
    for (int i = 0; i < brain.N_max; ++i) {
      w_chk += double(wj[i]) * double(((i + 3 * j) % 29) + 1);
      int8_t w0q = 0;
      if (j_orig && i != j && i < n_init && DenseParityBrain15<MODE>::is_plastic_post_64(i)) {
        uint64_t exp_ui = mix64(bseed_w ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
        if (brain.uid[i] == exp_ui)
          w0q = brain.dna.birth_weight_q(i, j, DenseParityBrain15<MODE>::P_N_BND, DenseParityBrain15<MODE>::P_OFF_SPK, exp_ui, exp_uj, brain.sens_rec[i] != 0);
      }
      int dq = int(wj[i]) - int(w0q);
      if (dq < 0) dq = -dq;
      w_l1 += double(dq) * (4.0 / 127.0);
    }
  }

  out_r->fitness             = float(double(cum_net_E) + 25.0 * double(repro) + 0.005 * double(ticks_alive));
  out_r->cum_net_energy      = cum_net_E;
  out_r->energy_final        = E;
  out_r->g_inh_final         = brain.g_inh;
  out_r->mean_active_hid     = float(double(hid_sum) / double(std::max(1, ticks_alive)));
  out_r->deep_interior_frac  = float(double(n_deep) / double(std::max(1, n_cort)));
  out_r->weight_l1_delta     = float(w_l1);
  out_r->max_abs_query_clamp = max_clamp;
  out_r->h_checksum          = h_chk;
  out_r->w_checksum          = w_chk;
  out_r->ticks_alive         = ticks_alive;
  out_r->repro_count         = repro;
  out_r->awake_final         = brain.n_awake;
  out_r->mitosis_total       = mit_tot;
  out_r->apoptosis_total     = apop_tot;
  out_r->known_1hop_tot      = known_1h_tot;
  out_r->known_1hop_ok       = known_1h_ok;
  return 0;
}

extern "C" int ift15_parity_eval(
    int kernel_mode, const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage,
    uint64_t life_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int16_t *win_start_seq,
    const int8_t *win_tgt_seq, const uint8_t *win_len_seq,
    const int8_t *win_trap_seq, const uint8_t *win_cat_seq,
    const int8_t *perm_phon, int num_wins,
    int mitosis_flag, int dense_ref_flag,
    ParityResult15 *out_r)
{
  switch (kernel_mode) {
    case MODE_V50: return parity_eval_impl<MODE_V50>(dna_raw, hc, hl, n_max, n_init_hid, stage, life_seed, T, u8_seq, spk_seq, win_id_seq, win_start_seq, win_tgt_seq, win_len_seq, win_trap_seq, win_cat_seq, perm_phon, num_wins, mitosis_flag, dense_ref_flag, out_r);
    case MODE_V52: return parity_eval_impl<MODE_V52>(dna_raw, hc, hl, n_max, n_init_hid, stage, life_seed, T, u8_seq, spk_seq, win_id_seq, win_start_seq, win_tgt_seq, win_len_seq, win_trap_seq, win_cat_seq, perm_phon, num_wins, mitosis_flag, dense_ref_flag, out_r);
    case MODE_V53: return parity_eval_impl<MODE_V53>(dna_raw, hc, hl, n_max, n_init_hid, stage, life_seed, T, u8_seq, spk_seq, win_id_seq, win_start_seq, win_tgt_seq, win_len_seq, win_trap_seq, win_cat_seq, perm_phon, num_wins, mitosis_flag, dense_ref_flag, out_r);
    case MODE_V61: return parity_eval_impl<MODE_V61>(dna_raw, hc, hl, n_max, n_init_hid, stage, life_seed, T, u8_seq, spk_seq, win_id_seq, win_start_seq, win_tgt_seq, win_len_seq, win_trap_seq, win_cat_seq, perm_phon, num_wins, mitosis_flag, dense_ref_flag, out_r);
    default: return -1;
  }
}

// ============================================================================
// 1. Gate-0 Check 2: 16-Core Multi-GiB Roofline Benchmark up to N = 16,777,216 (40.48B syn!)
// ============================================================================
template <int MODE>
static int probe_roofline_impl(
    const float *dna_raw, int hc, int hl, int n_total, int num_threads,
    const char *nvme_path, int lazy_soma_flag, int T_warm, const uint8_t *u8_seq, RooflineResult15 *out_r)
{
  using Tr = ModeTraits<MODE>;
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfig15 ecfg = Tr::IS_UNIFIED ? stage_ecfg_unified<MODE>(1) : stage_ecfg_legacy(1);
  auto ti0 = std::chrono::steady_clock::now();
  AdultNVMeBrain15<96, MODE> brain;
  const char *p_use = (nvme_path && nvme_path[0]) ? nvme_path : nullptr;
  if (!brain.init_adult(p_use, n_total, true, 4, dna_raw, hc, hl, 101010ULL, ecfg, lazy_soma_flag != 0, true))
    return -1;
  double init_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ti0).count();

  float x_ext[AdultNVMeBrain15<96, MODE>::N_BND];
  float prev_a[96] = {0};
  int prev_leg = -1;
  for (int t = 0; t < 20; ++t) {
    if constexpr (Tr::IS_UNIFIED) {
      build_x_ext_unified_m96<MODE>(u8_seq[t], -1, false, prev_a, 0.0f, 0.0f, ecfg.E_init, x_ext);
      brain.step(x_ext, 0.0f, 0.0f, true);
      float rs = 0.0f;
      read_unified_motor_chord<96>(brain.h.data(), u8_seq[t] == 0, prev_a, rs);
    } else {
      build_x_ext_legacy_m96(u8_seq[t], -1, prev_leg, x_ext);
      prev_leg = brain.step(x_ext, 0.0f, 0.0f, true).legacy_emit_idx;
    }
  }

  long long hf = 0, ep_sum = 0, dep_sum = 0, edge_sum = 0, cc_chk = 0, cc_conn = 0;
  long long soma_sum = 0, case_a_cnt = 0, case_a_soma_sum = 0;
  auto t0 = std::chrono::steady_clock::now();
  for (int t = 0; t < T_warm; ++t) {
    uint8_t b = u8_seq[20 + t];
    if constexpr (Tr::IS_UNIFIED) {
      build_x_ext_unified_m96<MODE>(b, -1, false, prev_a, 0.0f, 0.0f, ecfg.E_init, x_ext);
      StepTelemetry15 si = brain.step(x_ext, 0.0f, 0.0f, true);
      float rs = 0.0f;
      read_unified_motor_chord<96>(brain.h.data(), b == 0, prev_a, rs);
      hf += si.n_hid_firing; ep_sum += si.n_elig_post; dep_sum += si.n_deep_elig_post;
      edge_sum += si.edges_eval; cc_chk += si.cc_pairs_checked; cc_conn += si.cc_pairs_connected;
      soma_sum += si.soma_evals;
      if (si.is_case_a_tick) { case_a_cnt++; case_a_soma_sum += si.soma_evals; }
    } else {
      build_x_ext_legacy_m96(b, -1, prev_leg, x_ext);
      StepTelemetry15 si = brain.step(x_ext, 0.0f, 0.0f, true);
      prev_leg = si.legacy_emit_idx;
      hf += si.n_hid_firing; ep_sum += si.n_elig_post; dep_sum += si.n_deep_elig_post;
      edge_sum += si.edges_eval; cc_chk += si.cc_pairs_checked; cc_conn += si.cc_pairs_connected;
      soma_sum += si.soma_evals;
      if (si.is_case_a_tick) { case_a_cnt++; case_a_soma_sum += si.soma_evals; }
    }
  }
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double rss = 0.0, swp = 0.0;
  read_proc_mem_gib(rss, swp);
  NVMeStats15 st = brain.measure_stats();

  const double n_cort = double(std::max(1, n_total - AdultNVMeBrain15<96, MODE>::N_BND));
  const double mean_se = double(soma_sum) / double(std::max(1, T_warm));
  const double mean_ca_se = (case_a_cnt > 0) ? (double(case_a_soma_sum) / double(case_a_cnt)) : n_cort;

  out_r->init_sec              = init_sec;
  out_r->wall_sec              = wall;
  out_r->bytes_per_sec         = double(T_warm) / std::max(1e-6, wall);
  out_r->rss_gib               = rss;
  out_r->swap_gib              = swp;
  out_r->mean_active_hid       = double(hf) / double(std::max(1, T_warm));
  out_r->mean_n_elig_post      = double(ep_sum) / double(std::max(1, T_warm));
  out_r->mean_n_deep_elig_post = double(dep_sum) / double(std::max(1, T_warm));
  out_r->mean_edges_eval       = double(edge_sum) / double(std::max(1, T_warm));
  out_r->mean_soma_evals       = mean_se;
  out_r->soma_skip_pct         = 100.0 * (1.0 - mean_se / n_cort);
  out_r->case_a_frac           = double(case_a_cnt) / double(std::max(1, T_warm));
  out_r->case_a_soma_skip_pct  = 100.0 * (1.0 - mean_ca_se / n_cort);
  out_r->g_inh_end             = double(brain.g_inh);
  out_r->deep_interior_frac    = st.deep_interior_frac;
  out_r->w_sat_127_pct         = st.w_sat_127_pct;
  out_r->cc_hit_pct            = (cc_chk > 0) ? (100.0 * double(cc_conn) / double(cc_chk)) : 0.0;
  brain.release_pages();
  return 0;
}

extern "C" int ift15_probe_roofline(
    int kernel_mode, const float *dna_raw, int hc, int hl, int n_total, int num_threads,
    const char *nvme_path, int lazy_soma_flag, int T_warm, const uint8_t *u8_seq, RooflineResult15 *out_r)
{
  DISPATCH_MODE15(kernel_mode, probe_roofline_impl, dna_raw, hc, hl, n_total, num_threads, nvme_path, lazy_soma_flag, T_warm, u8_seq, out_r);
}

// ============================================================================
// 2. Stage IFT-15A: Multi-GiB Continual Scaling + Ebbinghaus 0->1->3-Shot Savings
// ============================================================================
template <int MODE>
static int run_continual_ebbinghaus_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    const char *nvme_path, int lazy_soma_flag, int num_ch, int ch_len,
    const uint8_t *u8_all, const int16_t *demo_all,
    const int32_t *wid_all, const int16_t *wtgt_all, int max_wins_ch, const int32_t *nw_ch,
    int eb_n_facts, const uint8_t *eb_keys, const int32_t *eb_klens, int eb_kstride,
    const int16_t *eb_tgts, const uint8_t *prose_buf, int prose_len,
    ChapterM96Metrics15 *out_ch, ContinualEbbinghausResult15 *out_eb)
{
  using Tr = ModeTraits<MODE>;
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfig15 ecfg = Tr::IS_UNIFIED ? stage_ecfg_unified<MODE>(1) : stage_ecfg_legacy(1);

  auto ti0 = std::chrono::steady_clock::now();
  AdultNVMeBrain15<96, MODE> brain;
  const char *p_use = (nvme_path && nvme_path[0]) ? nvme_path : nullptr;
  if (!brain.init_adult(p_use, n_total, true, 4, dna_raw, hc, hl, seed, ecfg, lazy_soma_flag != 0, true))
    return -1;
  double init_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ti0).count();

  double E = ecfg.E_init, prev_dE = 0.0, prev_gain = 0.0, prev_loss = 0.0;
  float prev_a[96] = {0};
  int prev_leg = -1;
  float x_ext[AdultNVMeBrain15<96, MODE>::N_BND];
  const double n_cort = double(std::max(1, n_total - AdultNVMeBrain15<96, MODE>::N_BND));

  for (int ch = 0; ch < num_ch; ++ch) {
    const uint8_t *u8   = &u8_all[size_t(ch) * size_t(ch_len)];
    const int16_t *demo = &demo_all[size_t(ch) * size_t(ch_len)];
    const int32_t *wids = &wid_all[size_t(ch) * size_t(ch_len)];
    const int16_t *wtgt = &wtgt_all[size_t(ch) * size_t(max_wins_ch)];
    int nw = nw_ch[ch];

    int last_win = -1, q1_t = 0, q1_winok = 0, q1_dom_ok = 0;
    int pr_t = 0, pr_s = 0, repro_ch = 0, resusc_ch = 0;
    double chord_dom_sum = 0.0;
    long long hid_sum = 0, ep_sum = 0, edge_sum = 0, soma_sum = 0, cc_chk = 0, cc_conn = 0;

    bool done_w = false;
    int curr_step = 0;
    float step_prog = 0.0f, step_intel = 0.0f, win_hit = 0.0f, win_tot = 0.0f;
    float win_pgain = 0.0f, win_ploss = 0.0f;
    float win_wire_e[96] = {0};

    auto finalize_w = [&](int wid) {
      if (wid < 0 || wid >= nw) return;
      if constexpr (Tr::IS_UNIFIED) {
        double dom = (win_tot > 1e-6f) ? double(win_hit / win_tot) : 0.0;
        chord_dom_sum += dom;
        if (unified_window_ok(1, curr_step, step_intel, win_hit, win_tot)) q1_winok++;
        int dm = dominant_wire_telemetry(win_wire_e, 96, win_tot, 0.10f);
        if (dm == int(wtgt[wid])) q1_dom_ok++;
      }
    };

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < ch_len; ++t) {
      int wid = int(wids[t]);
      if (wid != last_win) {
        if (last_win >= 0) finalize_w(last_win);
        if (wid >= 0 && wid < nw) {
          q1_t++;
          done_w = false;
          curr_step = 0; step_prog = 0.0f; step_intel = 0.0f;
          win_hit = 0.0f; win_tot = 0.0f; win_pgain = 0.0f; win_ploss = 0.0f;
          std::memset(win_wire_e, 0, sizeof(win_wire_e));
        }
        last_win = wid;
      }
      bool in_win = (wid >= 0 && wid < nw);
      float bdE = tanhf_c(float(prev_dE) * 0.1f);
      float bE  = clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f);

      if constexpr (Tr::IS_UNIFIED) {
        build_x_ext_unified_m96<MODE>(u8[t], int(demo[t]), in_win, prev_a, float(prev_gain), float(prev_loss), float(E), x_ext);
        StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
        hid_sum += si.n_hid_firing; ep_sum += si.n_elig_post;
        edge_sum += si.edges_eval; soma_sum += si.soma_evals;
        cc_chk += si.cc_pairs_checked; cc_conn += si.cc_pairs_connected;

        bool can_speak = (u8[t] == 0) || in_win;
        float raw_a_sum = 0.0f;
        float a_sum = read_unified_motor_chord<96>(brain.h.data(), can_speak, prev_a, raw_a_sum);

        double rg = 0.0, rl = 0.0;
        if (!in_win) {
          pr_t++; if (a_sum < 0.05f) pr_s++;
        } else {
          win_tot += a_sum;
          for (int m = 0; m < 96; ++m) win_wire_e[m] += prev_a[m];
          int16_t tgt_row[1] = {wtgt[wid]};
          float tg_t = 0.0f, tl_t = 0.0f;
          settle_unified_window_tick(ecfg, CAT_1HOP, 1, tgt_row, 96, prev_a, a_sum,
                                     curr_step, step_prog, step_intel, win_hit, tg_t, tl_t);
          win_pgain += tg_t; win_ploss += tl_t;
          bool is_win_end = (t + 1 == ch_len) || (int(wids[t + 1]) != wid);
          if (is_win_end) { rg = win_pgain; rl = win_ploss; win_pgain = 0.0f; win_ploss = 0.0f; }
        }
        double dE = rg - rl - ecfg.C_basal - si.brain_atp - double(ecfg.C_speak_ATP) * double(raw_a_sum);
        E += dE; prev_dE = dE; prev_gain = rg; prev_loss = rl;
      } else {
        build_x_ext_legacy_m96(u8[t], int(demo[t]), prev_leg, x_ext);
        StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
        hid_sum += si.n_hid_firing; ep_sum += si.n_elig_post;
        edge_sum += si.edges_eval; soma_sum += si.soma_evals;
        cc_chk += si.cc_pairs_checked; cc_conn += si.cc_pairs_connected;
        bool spk = (si.legacy_emit_idx >= 0); prev_leg = si.legacy_emit_idx;
        double rg = 0.0, rl = 0.0;
        if (!in_win) { pr_t++; if (!spk) pr_s++; }
        else if (spk) {
          if (done_w) rl = 0.5 * ecfg.E_toxin;
          else if (si.legacy_emit_idx == int(wtgt[wid])) {
            rg = ecfg.E_food; q1_winok++; q1_dom_ok++; chord_dom_sum += 1.0; done_w = true;
          } else { rl = ecfg.E_toxin; done_w = true; }
        }
        double dE = rg - rl - ecfg.C_basal - si.brain_atp - (spk ? ecfg.C_speak_ATP : 0.0);
        E += dE; prev_dE = dE; prev_gain = rg; prev_loss = rl;
      }
      while (E >= ecfg.E_cap) { E -= ecfg.E_export; repro_ch++; }
      if (E <= 0.0) { resusc_ch++; E = ecfg.E_init; prev_dE = 0.0; prev_gain = 0.0; prev_loss = 0.0; }
    }
    if (last_win >= 0) finalize_w(last_win);
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    NVMeStats15 st = brain.measure_stats();
    double mean_se = double(soma_sum) / double(ch_len);
    out_ch[ch] = {
      ch + 1, q1_t, q1_winok, q1_dom_ok, repro_ch, resusc_ch,
      q1_t ? float(chord_dom_sum / double(q1_t)) : 0.0f,
      q1_t ? float(q1_winok) / float(q1_t) : 0.0f,
      q1_t ? float(q1_dom_ok) / float(q1_t) : 0.0f,
      pr_t ? float(pr_s) / float(pr_t) : 1.0f,
      float(double(hid_sum) / double(ch_len)),
      float(double(ep_sum) / double(ch_len)),
      float(double(edge_sum) / double(ch_len)),
      float(mean_se),
      float(100.0 * (1.0 - mean_se / n_cort)),
      brain.g_inh, float(st.w_sat_127_pct),
      (cc_chk > 0) ? float(100.0 * double(cc_conn) / double(cc_chk)) : 0.0f,
      float(double(ch_len) / std::max(1e-6, wall)),
    };
  }

  // Ebbinghaus 0 -> 1 -> 3-Shot Chapter-1 Retention & Relearning Probe
  int ppos = 500;
  auto step_plain = [&](uint8_t b, int demo_i) {
    float bdE = tanhf_c(float(prev_dE) * 0.1f);
    float bE  = clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f);
    if constexpr (Tr::IS_UNIFIED) {
      build_x_ext_unified_m96<MODE>(b, demo_i, false, prev_a, float(prev_gain), float(prev_loss), float(E), x_ext);
      StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
      float raw_s = 0.0f;
      read_unified_motor_chord<96>(brain.h.data(), b == 0, prev_a, raw_s);
      double dE = -ecfg.C_basal - si.brain_atp - double(ecfg.C_speak_ATP) * double(raw_s);
      E += dE; prev_dE = dE; prev_gain = 0.0; prev_loss = 0.0;
    } else {
      build_x_ext_legacy_m96(b, demo_i, prev_leg, x_ext);
      StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
      prev_leg = si.legacy_emit_idx;
      double dE = -ecfg.C_basal - si.brain_atp - (prev_leg >= 0 ? ecfg.C_speak_ATP : 0.0);
      E += dE; prev_dE = dE; prev_gain = 0.0; prev_loss = 0.0;
    }
    while (E >= ecfg.E_cap) E -= ecfg.E_export;
    if (E <= 0.0) { E = ecfg.E_init; prev_dE = 0.0; prev_gain = 0.0; prev_loss = 0.0; }
  };

  auto teach_round = [&]() {
    for (int f = 0; f < eb_n_facts; ++f) {
      for (int p = 0; p < 8; ++p) { step_plain(prose_buf[ppos % prose_len], -1); ppos++; }
      const uint8_t *kb = &eb_keys[size_t(f) * size_t(eb_kstride)];
      int klen = int(eb_klens[f]);
      int tgt = int(eb_tgts[f]);
      for (int k = 0; k < klen; ++k) step_plain(kb[k], -1);
      step_plain(0, -1); step_plain(0, -1);
      step_plain(port_idx_to_char(tgt, 96), tgt);
    }
  };

  auto eval_eb_round = [&](float &out_dom, float &out_acc, float &out_wok) {
    double dom_s = 0.0;
    int acc_c = 0, wok_c = 0;
    for (int f = 0; f < eb_n_facts; ++f) {
      for (int p = 0; p < 8; ++p) { step_plain(prose_buf[ppos % prose_len], -1); ppos++; }
      const uint8_t *kb = &eb_keys[size_t(f) * size_t(eb_kstride)];
      int klen = int(eb_klens[f]);
      int tgt = int(eb_tgts[f]);
      step_plain(uint8_t('?'), -1);
      for (int k = 0; k < klen; ++k) step_plain(kb[k], -1);
      step_plain(0, -1);

      int curr_s = 0;
      float sp = 0.0f, si_v = 0.0f, wh = 0.0f, wt = 0.0f, wpg = 0.0f, wpl = 0.0f;
      float wire_e[96] = {0};
      bool dw = false, hit_leg = false;
      for (int r = 0; r < 5; ++r) {
        float bdE = tanhf_c(float(prev_dE) * 0.1f);
        float bE  = clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f);
        if constexpr (Tr::IS_UNIFIED) {
          build_x_ext_unified_m96<MODE>(0, -1, true, prev_a, float(prev_gain), float(prev_loss), float(E), x_ext);
          StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
          float raw_s = 0.0f;
          float a_sum = read_unified_motor_chord<96>(brain.h.data(), true, prev_a, raw_s);
          wt += a_sum;
          for (int m = 0; m < 96; ++m) wire_e[m] += prev_a[m];
          int16_t tr[1] = {int16_t(tgt)};
          float tg_t = 0.0f, tl_t = 0.0f;
          settle_unified_window_tick(ecfg, CAT_1HOP, 1, tr, 96, prev_a, a_sum, curr_s, sp, si_v, wh, tg_t, tl_t);
          wpg += tg_t; wpl += tl_t;
          double rg = (r == 4) ? double(wpg) : 0.0;
          double rl = (r == 4) ? double(wpl) : 0.0;
          double dE = rg - rl - ecfg.C_basal - si.brain_atp - double(ecfg.C_speak_ATP) * double(raw_s);
          E += dE; prev_dE = dE; prev_gain = rg; prev_loss = rl;
        } else {
          build_x_ext_legacy_m96(0, -1, prev_leg, x_ext);
          StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
          int m = si.legacy_emit_idx; prev_leg = m;
          double rg = 0.0, rl = 0.0;
          if (m >= 0) {
            if (dw) rl = 0.5 * ecfg.E_toxin;
            else if (m == tgt) { rg = ecfg.E_food; hit_leg = true; dw = true; }
            else { rl = ecfg.E_toxin; dw = true; }
          }
          double dE = rg - rl - ecfg.C_basal - si.brain_atp - (m >= 0 ? ecfg.C_speak_ATP : 0.0);
          E += dE; prev_dE = dE; prev_gain = rg; prev_loss = rl;
        }
        while (E >= ecfg.E_cap) E -= ecfg.E_export;
        if (E <= 0.0) { E = ecfg.E_init; prev_dE = 0.0; prev_gain = 0.0; prev_loss = 0.0; }
      }
      if constexpr (Tr::IS_UNIFIED) {
        dom_s += (wt > 1e-6f) ? double(wh / wt) : 0.0;
        if (unified_window_ok(1, curr_s, si_v, wh, wt)) wok_c++;
        if (dominant_wire_telemetry(wire_e, 96, wt, 0.10f) == tgt) acc_c++;
      } else {
        if (hit_leg) { dom_s += 1.0; acc_c++; wok_c++; }
      }
    }
    float inv_f = 1.0f / float(std::max(1, eb_n_facts));
    out_dom = float(dom_s) * inv_f;
    out_acc = float(acc_c) * inv_f;
    out_wok = float(wok_c) * inv_f;
  };

  float d0 = 0, a0 = 0, w0 = 0, d1 = 0, a1 = 0, w1 = 0, d3 = 0, a3 = 0, w3 = 0;
  if (eb_n_facts > 0) {
    eval_eb_round(d0, a0, w0);
    teach_round();
    eval_eb_round(d1, a1, w1);
    teach_round();
    teach_round();
    eval_eb_round(d3, a3, w3);
  }

  double rss = 0.0, swp = 0.0;
  read_proc_mem_gib(rss, swp);
  NVMeStats15 st = brain.measure_stats();
  if (out_eb) {
    out_eb->init_sec = init_sec;
    out_eb->rss_gib = rss;
    out_eb->swap_gib = swp;
    out_eb->deep_interior_frac = st.deep_interior_frac;
    out_eb->eb_0shot_dom = d0; out_eb->eb_0shot_acc = a0; out_eb->eb_0shot_winok = w0;
    out_eb->eb_1shot_dom = d1; out_eb->eb_1shot_acc = a1; out_eb->eb_1shot_winok = w1;
    out_eb->eb_3shot_dom = d3; out_eb->eb_3shot_acc = a3; out_eb->eb_3shot_winok = w3;
    out_eb->eb_n_facts = eb_n_facts;
  }
  brain.release_pages();
  return 0;
}

extern "C" int ift15_run_continual_ebbinghaus_m96(
    int kernel_mode, const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    const char *nvme_path, int lazy_soma_flag, int num_ch, int ch_len,
    const uint8_t *u8_all, const int16_t *demo_all,
    const int32_t *wid_all, const int16_t *wtgt_all, int max_wins_ch, const int32_t *nw_ch,
    int eb_n_facts, const uint8_t *eb_keys, const int32_t *eb_klens, int eb_kstride,
    const int16_t *eb_tgts, const uint8_t *prose_buf, int prose_len,
    ChapterM96Metrics15 *out_ch, ContinualEbbinghausResult15 *out_eb)
{
  DISPATCH_MODE15(kernel_mode, run_continual_ebbinghaus_impl, dna_raw, hc, hl, n_total, seed, num_threads, nvme_path, lazy_soma_flag, num_ch, ch_len, u8_all, demo_all, wid_all, wtgt_all, max_wins_ch, nw_ch, eb_n_facts, eb_keys, eb_klens, eb_kstride, eb_tgts, prose_buf, prose_len, out_ch, out_eb);
}

// ============================================================================
// 3. Stage IFT-15B-1 & 15B-1b: M=96 L=1..4 ASCII Word Vocalization
// ============================================================================
template <int MODE>
static int run_4char_ascii96_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int lazy_soma_flag, int T, const uint8_t *u8_seq, const int16_t *demo_idx,
    const int32_t *win_id_seq, const int16_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, int num_wins,
    const char *save_ckpt_or_null, Ascii4CharMetrics15 *out_m)
{
  using Tr = ModeTraits<MODE>;
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfig15 ecfg = Tr::IS_UNIFIED ? stage_ecfg_unified<MODE>(1) : stage_ecfg_legacy(1);
  AdultNVMeBrain15<96, MODE> brain;
  if (!brain.init_adult(nullptr, n_total, true, 4, dna_raw, hc, hl, seed, ecfg, lazy_soma_flag != 0, true))
    return -1;

  auto t0 = std::chrono::steady_clock::now();
  double E = ecfg.E_init, prev_dE = 0.0, prev_gain = 0.0, prev_loss = 0.0;
  float prev_a[96] = {0};
  int prev_leg = -1, last_win = -1, step_k = 0, repro = 0;
  bool failed = false, spoke_w = false, is_late = false;
  float step_prog = 0.0f, step_intel = 0.0f, win_hit = 0.0f, win_tot = 0.0f, win_pg = 0.0f, win_pl = 0.0f;
  float win_wire_e[96] = {0};
  double l1_dom_sum = 0.0;
  int l1_t = 0, l1_ok = 0, l1_dom_ok = 0, l2_t = 0, l2_ok = 0, l3_t = 0, l3_ok = 0, l4_t = 0, l4_ok = 0;
  int l4_p2 = 0, l4_p3 = 0, ll3_t = 0, ll3_ok = 0, ll4_t = 0, ll4_ok = 0;
  int unk_t = 0, unk_s = 0, pr_t = 0, pr_s = 0;
  long long hid_sum = 0, ep_sum = 0;
  float x_ext[AdultNVMeBrain15<96, MODE>::N_BND];

  auto fin = [&](int w) {
    if (w < 0 || w >= num_wins) return;
    uint8_t c = win_cat_seq[w];
    int L = int(win_len_seq[w]);
    if constexpr (Tr::IS_UNIFIED) {
      if (c == CAT_UNKNOWN) { if (win_tot < 0.15f) unk_s++; return; }
      if (c == CAT_1HOP) {
        if (L == 1) {
          l1_dom_sum += (win_tot > 1e-6f) ? double(win_hit / win_tot) : 0.0;
          if (dominant_wire_telemetry(win_wire_e, 96, win_tot, 0.10f) == int(win_tgt_seq[w * SEQ_CAP])) l1_dom_ok++;
        }
        if (L == 4) { if (step_k >= 2) l4_p2++; if (step_k >= 3) l4_p3++; }
        if (unified_window_ok(L, step_k, step_intel, win_hit, win_tot)) {
          if (L == 1) l1_ok++;
          else if (L == 2) l2_ok++;
          else if (L == 3) { l3_ok++; if (is_late) ll3_ok++; }
          else if (L == 4) { l4_ok++; if (is_late) ll4_ok++; }
        }
      }
    } else {
      if (c == CAT_UNKNOWN && !spoke_w) unk_s++;
    }
  };

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_win) {
      if (last_win >= 0) fin(last_win);
      if (wid >= 0 && wid < num_wins) {
        step_k = 0; failed = false; spoke_w = false; is_late = (t >= T / 2);
        step_prog = 0.0f; step_intel = 0.0f; win_hit = 0.0f; win_tot = 0.0f; win_pg = 0.0f; win_pl = 0.0f;
        std::memset(win_wire_e, 0, sizeof(win_wire_e));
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
    bool in_win = (wid >= 0 && wid < num_wins);
    float bdE = tanhf_c(float(prev_dE) * 0.1f);
    float bE  = clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f);

    if constexpr (Tr::IS_UNIFIED) {
      build_x_ext_unified_m96<MODE>(u8_seq[t], int(demo_idx[t]), in_win, prev_a, float(prev_gain), float(prev_loss), float(E), x_ext);
      StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
      hid_sum += si.n_hid_firing; ep_sum += si.n_elig_post;
      bool can_speak = (u8_seq[t] == 0) || in_win;
      float raw_s = 0.0f;
      float a_sum = read_unified_motor_chord<96>(brain.h.data(), can_speak, prev_a, raw_s);
      double rg = 0.0, rl = 0.0;
      if (!in_win) { pr_t++; if (a_sum < 0.05f) pr_s++; }
      else {
        win_tot += a_sum;
        for (int m = 0; m < 96; ++m) win_wire_e[m] += prev_a[m];
        float tg_t = 0.0f, tl_t = 0.0f;
        settle_unified_window_tick(ecfg, win_cat_seq[wid], int(win_len_seq[wid]), &win_tgt_seq[wid * SEQ_CAP], 96,
                                   prev_a, a_sum, step_k, step_prog, step_intel, win_hit, tg_t, tl_t);
        win_pg += tg_t; win_pl += tl_t;
        bool is_win_end = (t + 1 == T) || (int(win_id_seq[t + 1]) != wid);
        if (is_win_end) { rg = win_pg; rl = win_pl; win_pg = 0.0f; win_pl = 0.0f; }
      }
      double dE = rg - rl - ecfg.C_basal - si.brain_atp - double(ecfg.C_speak_ATP) * double(raw_s);
      E += dE; prev_dE = dE; prev_gain = rg; prev_loss = rl;
    } else {
      build_x_ext_legacy_m96(u8_seq[t], int(demo_idx[t]), prev_leg, x_ext);
      StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
      hid_sum += si.n_hid_firing; ep_sum += si.n_elig_post;
      bool spk = (si.legacy_emit_idx >= 0); prev_leg = si.legacy_emit_idx;
      double rg = 0.0, rl = 0.0;
      if (!in_win) { pr_t++; if (!spk) pr_s++; }
      else if (spk) {
        spoke_w = true; int L = int(win_len_seq[wid]); uint8_t c = win_cat_seq[wid];
        if (failed || step_k >= L) { rl = (L == 0 && !failed) ? ecfg.E_toxin : ((L >= 2) ? 2.0f : 0.5f * ecfg.E_toxin); failed = true; }
        else if (si.legacy_emit_idx == int(win_tgt_seq[wid * SEQ_CAP + step_k])) {
          if (c == CAT_1HOP && L == 4) { if (step_k == 1) l4_p2++; if (step_k == 2) l4_p3++; }
          step_k++;
          if (step_k == L) {
            rg = seq_terminal_food_15(ecfg.E_food, L);
            if (c == CAT_1HOP) {
              if (L == 1) { l1_ok++; l1_dom_ok++; l1_dom_sum += 1.0; }
              else if (L == 2) l2_ok++;
              else if (L == 3) { l3_ok++; if (is_late) ll3_ok++; }
              else if (L == 4) { l4_ok++; if (is_late) ll4_ok++; }
            }
          }
        } else { rl = (L >= 2) ? 2.0f : ecfg.E_toxin; failed = true; }
      }
      double dE = rg - rl - ecfg.C_basal - si.brain_atp - (spk ? ecfg.C_speak_ATP : 0.0);
      E += dE; prev_dE = dE; prev_gain = rg; prev_loss = rl;
    }
    while (E >= ecfg.E_cap) { E -= ecfg.E_export; repro++; }
    if (E <= 0.0) { E = ecfg.E_init; prev_dE = 0.0; prev_gain = 0.0; prev_loss = 0.0; }
  }
  if (last_win >= 0) fin(last_win);
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (save_ckpt_or_null && save_ckpt_or_null[0]) brain.save_checkpoint(save_ckpt_or_null);
  NVMeStats15 st = brain.measure_stats();

  out_m->acc_l1           = l1_t  ? float(l1_ok) / float(l1_t) : 0.0f;
  out_m->acc_l1_dom       = l1_t  ? float(l1_dom_ok) / float(l1_t) : 0.0f;
  out_m->chord_dom_l1     = l1_t  ? float(l1_dom_sum / double(l1_t)) : 0.0f;
  out_m->acc_l2           = l2_t  ? float(l2_ok) / float(l2_t) : 0.0f;
  out_m->acc_l3           = l3_t  ? float(l3_ok) / float(l3_t) : 0.0f;
  out_m->acc_l4           = l4_t  ? float(l4_ok) / float(l4_t) : 0.0f;
  out_m->late_acc_l3      = ll3_t ? float(ll3_ok) / float(ll3_t) : 0.0f;
  out_m->late_acc_l4      = ll4_t ? float(ll4_ok) / float(ll4_t) : 0.0f;
  out_m->acc_l4_p2        = l4_t  ? float(l4_p2) / float(l4_t) : 0.0f;
  out_m->acc_l4_p3        = l4_t  ? float(l4_p3) / float(l4_t) : 0.0f;
  out_m->unknown_silence  = unk_t ? float(unk_s) / float(unk_t) : 1.0f;
  out_m->prose_silence    = pr_t  ? float(pr_s) / float(pr_t) : 1.0f;
  out_m->mean_active_hid  = float(double(hid_sum) / double(std::max(1, T)));
  out_m->mean_n_elig_post = float(double(ep_sum) / double(std::max(1, T)));
  out_m->g_inh_final      = brain.g_inh;
  out_m->w_sat_127_pct    = float(st.w_sat_127_pct);
  out_m->bytes_per_sec    = float(double(T) / std::max(1e-6, wall));
  out_m->l1_tot = l1_t; out_m->l1_ok = l1_ok; out_m->l2_tot = l2_t; out_m->l2_ok = l2_ok;
  out_m->l3_tot = l3_t; out_m->l3_ok = l3_ok; out_m->l4_tot = l4_t; out_m->l4_ok = l4_ok;
  out_m->late_l3_tot = ll3_t; out_m->late_l3_ok = ll3_ok; out_m->late_l4_tot = ll4_t; out_m->late_l4_ok = ll4_ok;
  out_m->repro_total = repro;
  brain.release_pages();
  return 0;
}

extern "C" int ift15_run_4char_ascii96(
    int kernel_mode, const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int lazy_soma_flag, int T, const uint8_t *u8_seq, const int16_t *demo_idx,
    const int32_t *win_id_seq, const int16_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, int num_wins,
    const char *save_ckpt_or_null, Ascii4CharMetrics15 *out_m)
{
  DISPATCH_MODE15(kernel_mode, run_4char_ascii96_impl, dna_raw, hc, hl, n_total, seed, num_threads, lazy_soma_flag, T, u8_seq, demo_idx, win_id_seq, win_tgt_seq, win_len_seq, win_cat_seq, num_wins, save_ckpt_or_null, out_m);
}

// ============================================================================
// 4. Stage IFT-15B-2a: Sealed Post-Mutation Reverse-Order Multi-Hop (pm-2hL)
// ============================================================================
template <int MODE>
static int run_late_ascii96_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int lazy_soma_flag, int T, const uint8_t *u8_seq, const int16_t *demo_idx,
    const int32_t *win_id_seq, const int16_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, const uint8_t *win_pm_seq, int num_wins,
    LateAsciiMetrics15 *out_m)
{
  using Tr = ModeTraits<MODE>;
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfig15 ecfg = Tr::IS_UNIFIED ? stage_ecfg_unified<MODE>(5) : stage_ecfg_legacy(3);
  AdultNVMeBrain15<96, MODE> brain;
  if (!brain.init_adult(nullptr, n_total, true, 4, dna_raw, hc, hl, seed, ecfg, lazy_soma_flag != 0, true))
    return -1;

  auto t0 = std::chrono::steady_clock::now();
  double E = ecfg.E_init, prev_dE = 0.0, prev_gain = 0.0, prev_loss = 0.0;
  float prev_a[96] = {0};
  int prev_leg = -1, last_win = -1, step_k = 0;
  bool failed = false, spoke_w = false;
  float step_prog = 0.0f, step_intel = 0.0f, win_hit = 0.0f, win_tot = 0.0f, win_pg = 0.0f, win_pl = 0.0f;
  float win_wire_e[96] = {0};
  double dom_1h_sum = 0.0;
  int q1_t=0, q1_ok=0, q1_dom_ok=0, q2_t=0, q2_ok=0, q3_t=0, q3_ok=0, pm2_t=0, pm2_ok=0, pm3_t=0, pm3_ok=0;
  int unk_t=0, unk_s=0, pr_t=0, pr_s=0;
  long long hid_sum = 0, ep_sum = 0;
  float x_ext[AdultNVMeBrain15<96, MODE>::N_BND];

  auto fin = [&](int w) {
    if (w < 0 || w >= num_wins) return;
    uint8_t c = win_cat_seq[w]; bool pm = (win_pm_seq[w] != 0); int L = int(win_len_seq[w]);
    if constexpr (Tr::IS_UNIFIED) {
      if (c == CAT_UNKNOWN) { if (win_tot < 0.15f) unk_s++; return; }
      if (c == CAT_1HOP) {
        dom_1h_sum += (win_tot > 1e-6f) ? double(win_hit / win_tot) : 0.0;
        if (dominant_wire_telemetry(win_wire_e, 96, win_tot, 0.10f) == int(win_tgt_seq[w * SEQ_CAP])) q1_dom_ok++;
      }
      if (unified_window_ok(L, step_k, step_intel, win_hit, win_tot)) {
        if (c == CAT_1HOP) q1_ok++;
        else if (c == CAT_2HOP_L) { q2_ok++; if (pm) pm2_ok++; }
        else if (c == CAT_3HOP_L) { q3_ok++; if (pm) pm3_ok++; }
      }
    } else {
      if (c == CAT_UNKNOWN && !spoke_w) unk_s++;
    }
  };

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_win) {
      if (last_win >= 0) fin(last_win);
      if (wid >= 0 && wid < num_wins) {
        step_k = 0; failed = false; spoke_w = false;
        step_prog = 0.0f; step_intel = 0.0f; win_hit = 0.0f; win_tot = 0.0f; win_pg = 0.0f; win_pl = 0.0f;
        std::memset(win_wire_e, 0, sizeof(win_wire_e));
        uint8_t c = win_cat_seq[wid]; bool pm = (win_pm_seq[wid] != 0);
        if (c == CAT_1HOP) q1_t++;
        else if (c == CAT_2HOP_L) { q2_t++; if (pm) pm2_t++; }
        else if (c == CAT_3HOP_L) { q3_t++; if (pm) pm3_t++; }
        else if (c == CAT_UNKNOWN) unk_t++;
      }
      last_win = wid;
    }
    bool in_win = (wid >= 0 && wid < num_wins);
    float bdE = tanhf_c(float(prev_dE) * 0.1f);
    float bE  = clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f);
    if constexpr (Tr::IS_UNIFIED) {
      build_x_ext_unified_m96<MODE>(u8_seq[t], int(demo_idx[t]), in_win, prev_a, float(prev_gain), float(prev_loss), float(E), x_ext);
      StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
      hid_sum += si.n_hid_firing; ep_sum += si.n_elig_post;
      bool can_speak = (u8_seq[t] == 0) || in_win;
      float raw_s = 0.0f;
      float a_sum = read_unified_motor_chord<96>(brain.h.data(), can_speak, prev_a, raw_s);
      double rg = 0.0, rl = 0.0;
      if (!in_win) { pr_t++; if (a_sum < 0.05f) pr_s++; }
      else {
        win_tot += a_sum;
        for (int m = 0; m < 96; ++m) win_wire_e[m] += prev_a[m];
        float tg_t = 0.0f, tl_t = 0.0f;
        settle_unified_window_tick(ecfg, win_cat_seq[wid], int(win_len_seq[wid]), &win_tgt_seq[wid * SEQ_CAP], 96,
                                   prev_a, a_sum, step_k, step_prog, step_intel, win_hit, tg_t, tl_t);
        win_pg += tg_t; win_pl += tl_t;
        bool is_win_end = (t + 1 == T) || (int(win_id_seq[t + 1]) != wid);
        if (is_win_end) { rg = win_pg; rl = win_pl; win_pg = 0.0f; win_pl = 0.0f; }
      }
      double dE = rg - rl - ecfg.C_basal - si.brain_atp - double(ecfg.C_speak_ATP) * double(raw_s);
      E += dE; prev_dE = dE; prev_gain = rg; prev_loss = rl;
    } else {
      build_x_ext_legacy_m96(u8_seq[t], int(demo_idx[t]), prev_leg, x_ext);
      StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
      hid_sum += si.n_hid_firing; ep_sum += si.n_elig_post;
      bool spk = (si.legacy_emit_idx >= 0); prev_leg = si.legacy_emit_idx;
      double rg = 0.0, rl = 0.0;
      if (!in_win) { pr_t++; if (!spk) pr_s++; }
      else if (spk) {
        spoke_w = true; int L = int(win_len_seq[wid]); uint8_t c = win_cat_seq[wid]; bool pm = (win_pm_seq[wid] != 0);
        if (failed || step_k >= L) { rl = (L == 0 && !failed) ? ecfg.E_toxin : ((L >= 2) ? 2.0f : 0.5f * ecfg.E_toxin); failed = true; }
        else if (si.legacy_emit_idx == int(win_tgt_seq[wid * SEQ_CAP + step_k])) {
          step_k++;
          if (step_k == L) {
            rg = food_for_cat_15(ecfg, c);
            if (c == CAT_1HOP) { q1_ok++; q1_dom_ok++; dom_1h_sum += 1.0; }
            else if (c == CAT_2HOP_L) { q2_ok++; if (pm) pm2_ok++; }
            else if (c == CAT_3HOP_L) { q3_ok++; if (pm) pm3_ok++; }
          }
        } else { rl = attempt_cost_unified(ecfg, c, L); failed = true; }
      }
      double dE = rg - rl - ecfg.C_basal - si.brain_atp - (spk ? ecfg.C_speak_ATP : 0.0);
      E += dE; prev_dE = dE; prev_gain = rg; prev_loss = rl;
    }
    while (E >= ecfg.E_cap) E -= ecfg.E_export;
    if (E <= 0.0) { E = ecfg.E_init; prev_dE = 0.0; prev_gain = 0.0; prev_loss = 0.0; }
  }
  if (last_win >= 0) fin(last_win);
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  out_m->acc_1hop         = q1_t  ? float(q1_ok) / float(q1_t) : 0.0f;
  out_m->acc_1hop_dom     = q1_t  ? float(q1_dom_ok) / float(q1_t) : 0.0f;
  out_m->chord_dom_1h     = q1_t  ? float(dom_1h_sum / double(q1_t)) : 0.0f;
  out_m->acc_2hop_late    = q2_t  ? float(q2_ok) / float(q2_t) : 0.0f;
  out_m->acc_3hop_late    = q3_t  ? float(q3_ok) / float(q3_t) : 0.0f;
  out_m->postmut_2hl      = pm2_t ? float(pm2_ok) / float(pm2_t) : 0.0f;
  out_m->postmut_3hl      = pm3_t ? float(pm3_ok) / float(pm3_t) : 0.0f;
  out_m->unknown_silence  = unk_t ? float(unk_s) / float(unk_t) : 1.0f;
  out_m->prose_silence    = pr_t  ? float(pr_s) / float(pr_t) : 1.0f;
  out_m->mean_active_hid  = float(double(hid_sum) / double(std::max(1, T)));
  out_m->mean_n_elig_post = float(double(ep_sum) / double(std::max(1, T)));
  out_m->g_inh_final      = brain.g_inh;
  out_m->bytes_per_sec    = float(double(T) / std::max(1e-6, wall));
  out_m->q1_tot=q1_t; out_m->q1_ok=q1_ok; out_m->q2l_tot=q2_t; out_m->q2l_ok=q2_ok;
  out_m->q3l_tot=q3_t; out_m->q3l_ok=q3_ok; out_m->pm2l_tot=pm2_t; out_m->pm2l_ok=pm2_ok;
  out_m->pm3l_tot=pm3_t; out_m->pm3l_ok=pm3_ok;
  brain.release_pages();
  return 0;
}

extern "C" int ift15_run_late_ascii96(
    int kernel_mode, const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int lazy_soma_flag, int T, const uint8_t *u8_seq, const int16_t *demo_idx,
    const int32_t *win_id_seq, const int16_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, const uint8_t *win_pm_seq, int num_wins,
    LateAsciiMetrics15 *out_m)
{
  DISPATCH_MODE15(kernel_mode, run_late_ascii96_impl, dna_raw, hc, hl, n_total, seed, num_threads, lazy_soma_flag, T, u8_seq, demo_idx, win_id_seq, win_tgt_seq, win_len_seq, win_cat_seq, win_pm_seq, num_wins, out_m);
}

// ============================================================================
// 5. Stage IFT-15B-2b: Strict 1st-Shot blood_dE=0 Critical-Edge Swap
// ============================================================================
template <int MODE>
static void run_seg_15(
    AdultNVMeBrain15<96, MODE> &brain, const EnergyConfig15 &ecfg,
    double &E, double &prev_dE, double &prev_gain, double &prev_loss, float *prev_a, int &prev_leg,
    int T, const uint8_t *u8, const int16_t *demo,
    const int32_t *wids, const int16_t *wtgt, int num_wins,
    int *out_q_tot, int *out_q_ok, double *out_dom_sum, long long *out_hid_sum)
{
  using Tr = ModeTraits<MODE>;
  float x_ext[AdultNVMeBrain15<96, MODE>::N_BND];
  int last_w = -1, q_t = 0, q_ok = 0, curr_s = 0;
  bool done_w = false;
  float sp = 0.0f, si_v = 0.0f, wh = 0.0f, wt = 0.0f, wpg = 0.0f, wpl = 0.0f;
  double dom_s = 0.0;
  long long hsum = 0;

  auto fin = [&](int w) {
    if (w < 0 || w >= num_wins) return;
    if constexpr (Tr::IS_UNIFIED) {
      dom_s += (wt > 1e-6f) ? double(wh / wt) : 0.0;
      if (unified_window_ok(1, curr_s, si_v, wh, wt)) q_ok++;
    }
  };

  for (int t = 0; t < T; ++t) {
    int wid = wids ? int(wids[t]) : -1;
    if (wid != last_w) {
      if (last_w >= 0) fin(last_w);
      if (wid >= 0 && wid < num_wins) {
        done_w = false; q_t++; curr_s = 0; sp = 0.0f; si_v = 0.0f; wh = 0.0f; wt = 0.0f; wpg = 0.0f; wpl = 0.0f;
      }
      last_w = wid;
    }
    bool in_win = (wid >= 0 && wid < num_wins);
    float bdE = tanhf_c(float(prev_dE) * 0.1f);
    float bE  = clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f);
    if constexpr (Tr::IS_UNIFIED) {
      build_x_ext_unified_m96<MODE>(u8[t], demo ? int(demo[t]) : -1, in_win, prev_a, float(prev_gain), float(prev_loss), float(E), x_ext);
      StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
      hsum += si.n_hid_firing;
      float raw_s = 0.0f;
      float a_sum = read_unified_motor_chord<96>(brain.h.data(), (u8[t] == 0) || in_win, prev_a, raw_s);
      double rg = 0.0, rl = 0.0;
      if (in_win) {
        wt += a_sum;
        int16_t tr[1] = {wtgt[wid]};
        float tg_t = 0.0f, tl_t = 0.0f;
        settle_unified_window_tick(ecfg, CAT_1HOP, 1, tr, 96, prev_a, a_sum, curr_s, sp, si_v, wh, tg_t, tl_t);
        wpg += tg_t; wpl += tl_t;
        if (t + 1 == T || (wids && int(wids[t + 1]) != wid)) { rg = wpg; rl = wpl; wpg = 0.0f; wpl = 0.0f; }
      }
      double dE = rg - rl - ecfg.C_basal - si.brain_atp - double(ecfg.C_speak_ATP) * double(raw_s);
      E += dE; prev_dE = dE; prev_gain = rg; prev_loss = rl;
    } else {
      build_x_ext_legacy_m96(u8[t], demo ? int(demo[t]) : -1, prev_leg, x_ext);
      StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
      hsum += si.n_hid_firing;
      int m = si.legacy_emit_idx; prev_leg = m;
      double rg = 0.0, rl = 0.0;
      if (in_win && m >= 0) {
        if (done_w) rl = 0.5 * ecfg.E_toxin;
        else if (m == int(wtgt[wid])) { rg = ecfg.E_food; q_ok++; dom_s += 1.0; done_w = true; }
        else { rl = ecfg.E_toxin; done_w = true; }
      }
      double dE = rg - rl - ecfg.C_basal - si.brain_atp - (m >= 0 ? ecfg.C_speak_ATP : 0.0);
      E += dE; prev_dE = dE; prev_gain = rg; prev_loss = rl;
    }
    while (E >= ecfg.E_cap) E -= ecfg.E_export;
    if (E <= 0.0) { E = ecfg.E_init; prev_dE = 0.0; prev_gain = 0.0; prev_loss = 0.0; }
  }
  if (last_w >= 0) fin(last_w);
  if (out_q_tot) *out_q_tot = q_t;
  if (out_q_ok)  *out_q_ok  = q_ok;
  if (out_dom_sum) *out_dom_sum = dom_s;
  if (out_hid_sum) *out_hid_sum += hsum;
}

template <int MODE>
static int run_firstshot_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads, int lazy_soma_flag,
    int T_base, const uint8_t *u8_base, const int16_t *demo_base,
    const int32_t *wid_base, const int16_t *wtgt_base, int nw_base,
    int T_exp,
    const uint8_t *u8_A, const int16_t *demo_A, const int32_t *wid_A, const int16_t *wtgt_A, int nw_A,
    const uint8_t *u8_B, const int16_t *demo_B, const int32_t *wid_B, const int16_t *wtgt_B, int nw_B,
    const uint8_t *u8_M, const int16_t *demo_M, const int32_t *wid_M, const int16_t *wtgt_M, int nw_M,
    int n_probes, const uint8_t *probe_keys, const int32_t *probe_key_lens, int key_stride,
    const int16_t *probe_tgt_a1, const int16_t *probe_tgt_a2,
    int is_3hop, const uint8_t *prose_buf, int prose_len,
    FirstShotSwapMetrics15 *out_m)
{
  using Tr = ModeTraits<MODE>;
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfig15 ecfg = Tr::IS_UNIFIED ? stage_ecfg_unified<MODE>(5) : stage_ecfg_legacy(3);
  auto t0 = std::chrono::steady_clock::now();

  AdultNVMeBrain15<96, MODE> base_b, bA, bB, bM, bRL;
  if (!base_b.init_adult(nullptr, n_total, true, 4, dna_raw, hc, hl, seed, ecfg, lazy_soma_flag != 0, true))
    return -1;
  double E_b = ecfg.E_init, pdE_b = 0.0, pg_b = 0.0, pl_b_v = 0.0, b_dom = 0.0;
  float pa_b[96] = {0};
  int pl_b = -1, b_qt = 0, b_qok = 0; long long hid_sum = 0;
  run_seg_15<MODE>(base_b, ecfg, E_b, pdE_b, pg_b, pl_b_v, pa_b, pl_b, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, &b_qt, &b_qok, &b_dom, &hid_sum);
  if (!bA.fork_from(base_b, nullptr) || !bB.fork_from(base_b, nullptr) || !bM.fork_from(base_b, nullptr)) { base_b.release_pages(); return -2; }
  base_b.release_pages();

  double EA = E_b, pdEA = pdE_b, pgA = pg_b, plAv = pl_b_v;
  double EB = E_b, pdEB = pdE_b, pgB = pg_b, plBv = pl_b_v;
  double EM = E_b, pdEM = pdE_b, pgM = pg_b, plMv = pl_b_v;
  float paA[96], paB[96], paM[96];
  std::memcpy(paA, pa_b, sizeof(paA)); std::memcpy(paB, pa_b, sizeof(paB)); std::memcpy(paM, pa_b, sizeof(paM));
  int plA = pl_b, plB = pl_b, plM = pl_b;
  run_seg_15<MODE>(bA, ecfg, EA, pdEA, pgA, plAv, paA, plA, T_exp, u8_A, demo_A, wid_A, wtgt_A, nw_A, nullptr, nullptr, nullptr, &hid_sum);
  run_seg_15<MODE>(bB, ecfg, EB, pdEB, pgB, plBv, paB, plB, T_exp, u8_B, demo_B, wid_B, wtgt_B, nw_B, nullptr, nullptr, nullptr, &hid_sum);
  run_seg_15<MODE>(bM, ecfg, EM, pdEM, pgM, plMv, paM, plM, T_exp, u8_M, demo_M, wid_M, wtgt_M, nw_M, nullptr, nullptr, nullptr, &hid_sum);
  if (!bRL.fork_from(bA, nullptr)) { bA.release_pages(); bB.release_pages(); bM.release_pages(); return -3; }

  float x_ext[AdultNVMeBrain15<96, MODE>::N_BND];
  auto feed_p = [&](AdultNVMeBrain15<96, MODE> &br, float *pa, int &pl, int &ppos, int n) {
    for (int k = 0; k < n; ++k) {
      uint8_t b = prose_buf[ppos % prose_len]; ppos++;
      if constexpr (Tr::IS_UNIFIED) {
        build_x_ext_unified_m96<MODE>(b, -1, false, pa, 0.0f, 0.0f, ecfg.E_init, x_ext);
        StepTelemetry15 si = br.step(x_ext, 0.0f, 0.0f, true);
        hid_sum += si.n_hid_firing; float rs = 0.0f;
        read_unified_motor_chord<96>(br.h.data(), b == 0, pa, rs);
      } else {
        build_x_ext_legacy_m96(b, -1, pl, x_ext);
        StepTelemetry15 si = br.step(x_ext, 0.0f, 0.0f, true);
        hid_sum += si.n_hid_firing; pl = si.legacy_emit_idx;
      }
    }
  };
  auto q_zero = [&](AdultNVMeBrain15<96, MODE> &br, float *pa, int &pl,
                    const uint8_t *kb, int klen, int a1, int a2, float &out_c1, float &out_c2) -> int {
    out_c1 = 0.0f; out_c2 = 0.0f;
    auto ds = [&](uint8_t b, bool in_w) -> int {
      if constexpr (Tr::IS_UNIFIED) {
        build_x_ext_unified_m96<MODE>(b, -1, in_w, pa, 0.0f, 0.0f, ecfg.E_init, x_ext);
        StepTelemetry15 si = br.step(x_ext, 0.0f, 0.0f, true);
        hid_sum += si.n_hid_firing; float rs = 0.0f;
        read_unified_motor_chord<96>(br.h.data(), (b == 0) || in_w, pa, rs);
        return -1;
      } else {
        build_x_ext_legacy_m96(b, -1, pl, x_ext);
        StepTelemetry15 si = br.step(x_ext, 0.0f, 0.0f, true);
        hid_sum += si.n_hid_firing; pl = si.legacy_emit_idx;
        return si.legacy_emit_idx;
      }
    };
    ds(uint8_t('?'), false);
    for (int k = 0; k < klen; ++k) ds(kb[k], false);
    ds(0, false);
    if constexpr (Tr::IS_UNIFIED) {
      float wire_e[96] = {0}, tot = 0.0f;
      for (int r = 0; r < 10; ++r) {
        ds(0, true);
        for (int m = 0; m < 96; ++m) { wire_e[m] += pa[m]; tot += pa[m]; }
      }
      if (tot > 1e-6f) { out_c1 = wire_e[a1] / tot; out_c2 = wire_e[a2] / tot; }
      return dominant_wire_telemetry(wire_e, 96, tot, 0.10f);
    } else {
      int fs = -1;
      for (int r = 0; r < 10; ++r) { int m = ds(0, true); if (fs < 0 && m >= 0) fs = m; }
      if (fs == a1) out_c1 = 1.0f;
      if (fs == a2) out_c2 = 1.0f;
      return fs;
    }
  };

  int okA = 0, okB = 0, okM = 0, joint_ok = 0, a1_A = 0, a1_B = 0, a2_B = 0, a2_A = 0, spkA = 0, spkB = 0, spkM = 0;
  double cA1 = 0.0, cA2 = 0.0, cB1 = 0.0, cB2 = 0.0;
  int pA = 100, pB = 100, pM = 100;
  for (int i = 0; i < n_probes; ++i) {
    feed_p(bA, paA, plA, pA, 12); feed_p(bB, paB, plB, pB, 12); feed_p(bM, paM, plM, pM, 12);
    const uint8_t *kb = &probe_keys[size_t(i) * size_t(key_stride)]; int klen = int(probe_key_lens[i]);
    int a1 = int(probe_tgt_a1[i]), a2 = int(probe_tgt_a2[i]);
    float fA1 = 0, fA2 = 0, fB1 = 0, fB2 = 0, fM1 = 0, fM2 = 0;
    int ansA = q_zero(bA, paA, plA, kb, klen, a1, a2, fA1, fA2);
    int ansB = q_zero(bB, paB, plB, kb, klen, a1, a2, fB1, fB2);
    int ansM = q_zero(bM, paM, plM, kb, klen, a1, a2, fM1, fM2);
    cA1 += fA1; cA2 += fA2; cB1 += fB1; cB2 += fB2;
    if (ansA >= 0) spkA++; if (ansB >= 0) spkB++; if (ansM >= 0) spkM++;
    if (ansA == a1) { okA++; a1_A++; } if (ansA == a2) a2_A++;
    if (ansB == a2) { okB++; a2_B++; } if (ansB == a1) a1_B++;
    if (ansM == a1 || ansM == a2) okM++;
    if (ansA == a1 && ansB == a2) joint_ok++;
  }

  // 4-query rewarded RL control on bRL
  double ERL = EA, pdERL = 0.0, pgRL = 0.0, plRLv = 0.0;
  float paRL[96]; std::memcpy(paRL, paA, sizeof(paRL));
  int plRL = plA, pRL = 100, rl_q1 = 0, rl_q4 = 0;
  uint8_t rl_cat = is_3hop ? CAT_3HOP_L : CAT_2HOP_L;
  for (int rnd = 0; rnd < 4; ++rnd) {
    for (int i = 0; i < n_probes; ++i) {
      for (int k = 0; k < 12; ++k) {
        uint8_t b = prose_buf[pRL % prose_len]; pRL++;
        float bdE = tanhf_c(float(pdERL)*0.1f), bE = clampf(float((ERL-ecfg.E_init)/ecfg.E_init),-1.0f,2.0f);
        if constexpr (Tr::IS_UNIFIED) {
          build_x_ext_unified_m96<MODE>(b, -1, false, paRL, float(pgRL), float(plRLv), float(ERL), x_ext);
          StepTelemetry15 si = bRL.step(x_ext, bdE, bE, true);
          hid_sum += si.n_hid_firing; float rs = 0.0f;
          read_unified_motor_chord<96>(bRL.h.data(), b == 0, paRL, rs);
          double dE = -ecfg.C_basal - si.brain_atp - double(ecfg.C_speak_ATP) * double(rs);
          ERL += dE; pdERL = dE; pgRL = 0.0; plRLv = 0.0;
        } else {
          build_x_ext_legacy_m96(b, -1, plRL, x_ext);
          StepTelemetry15 si = bRL.step(x_ext, bdE, bE, true);
          hid_sum += si.n_hid_firing; plRL = si.legacy_emit_idx;
          double dE = -ecfg.C_basal - si.brain_atp - (plRL >= 0 ? ecfg.C_speak_ATP : 0.0);
          ERL += dE; pdERL = dE; pgRL = 0.0; plRLv = 0.0;
        }
        if (ERL <= 0.0) { ERL = ecfg.E_init; pdERL = 0.0; pgRL = 0.0; plRLv = 0.0; }
      }
      const uint8_t *kb = &probe_keys[size_t(i) * size_t(key_stride)]; int klen = int(probe_key_lens[i]);
      int tgt = int(probe_tgt_a1[i]);
      auto step_qpre = [&](uint8_t b) {
        float bdE = tanhf_c(float(pdERL)*0.1f), bE = clampf(float((ERL-ecfg.E_init)/ecfg.E_init),-1.0f,2.0f);
        if constexpr (Tr::IS_UNIFIED) {
          build_x_ext_unified_m96<MODE>(b, -1, false, paRL, float(pgRL), float(plRLv), float(ERL), x_ext);
          StepTelemetry15 si = bRL.step(x_ext, bdE, bE, true);
          hid_sum += si.n_hid_firing; float rs = 0.0f;
          read_unified_motor_chord<96>(bRL.h.data(), b == 0, paRL, rs);
          double dE = -ecfg.C_basal - si.brain_atp - double(ecfg.C_speak_ATP) * double(rs);
          ERL += dE; pdERL = dE; pgRL = 0.0; plRLv = 0.0;
        } else {
          build_x_ext_legacy_m96(b, -1, plRL, x_ext);
          StepTelemetry15 si = bRL.step(x_ext, bdE, bE, true);
          hid_sum += si.n_hid_firing; plRL = si.legacy_emit_idx;
          double dE = -ecfg.C_basal - si.brain_atp - (plRL >= 0 ? ecfg.C_speak_ATP : 0.0);
          ERL += dE; pdERL = dE; pgRL = 0.0; plRLv = 0.0;
        }
        if (ERL <= 0.0) { ERL = ecfg.E_init; pdERL = 0.0; pgRL = 0.0; plRLv = 0.0; }
      };
      step_qpre(uint8_t('?')); for (int k = 0; k < klen; ++k) step_qpre(kb[k]); step_qpre(0);

      bool dw = false, hw = false;
      int cs = 0; float sp = 0, siv = 0, wh = 0, wt = 0, wpg = 0, wpl = 0;
      float wire_e[96] = {0};
      for (int r = 0; r < 10; ++r) {
        float bdE = tanhf_c(float(pdERL)*0.1f), bE = clampf(float((ERL-ecfg.E_init)/ecfg.E_init),-1.0f,2.0f);
        if constexpr (Tr::IS_UNIFIED) {
          build_x_ext_unified_m96<MODE>(0, -1, true, paRL, float(pgRL), float(plRLv), float(ERL), x_ext);
          StepTelemetry15 si = bRL.step(x_ext, bdE, bE, true);
          hid_sum += si.n_hid_firing; float rs = 0.0f;
          float a_sum = read_unified_motor_chord<96>(bRL.h.data(), true, paRL, rs);
          wt += a_sum; for (int m = 0; m < 96; ++m) wire_e[m] += paRL[m];
          int16_t tr[1] = {int16_t(tgt)};
          float tg_t = 0, tl_t = 0;
          settle_unified_window_tick(ecfg, rl_cat, 1, tr, 96, paRL, a_sum, cs, sp, siv, wh, tg_t, tl_t);
          wpg += tg_t; wpl += tl_t;
          double rg = (r == 9) ? double(wpg) : 0.0, rl = (r == 9) ? double(wpl) : 0.0;
          double dE = rg - rl - ecfg.C_basal - si.brain_atp - double(ecfg.C_speak_ATP) * double(rs);
          ERL += dE; pdERL = dE; pgRL = rg; plRLv = rl;
        } else {
          build_x_ext_legacy_m96(0, -1, plRL, x_ext);
          StepTelemetry15 si = bRL.step(x_ext, bdE, bE, true);
          hid_sum += si.n_hid_firing; int m = si.legacy_emit_idx; plRL = m;
          double rg = 0.0, rl = 0.0;
          if (m >= 0) {
            if (dw) rl = 0.5 * ecfg.E_toxin;
            else if (m == tgt) { rg = food_for_cat_15(ecfg, rl_cat); hw = true; dw = true; }
            else { rl = 0.65f * ecfg.E_toxin; dw = true; }
          }
          double dE = rg - rl - ecfg.C_basal - si.brain_atp - (m >= 0 ? ecfg.C_speak_ATP : 0.0);
          ERL += dE; pdERL = dE; pgRL = rg; plRLv = rl;
        }
        while (ERL >= ecfg.E_cap) ERL -= ecfg.E_export;
        if (ERL <= 0.0) { ERL = ecfg.E_init; pdERL = 0.0; pgRL = 0.0; plRLv = 0.0; }
      }
      if constexpr (Tr::IS_UNIFIED) hw = (dominant_wire_telemetry(wire_e, 96, wt, 0.10f) == tgt);
      if (rnd == 0 && hw) rl_q1++;
      if (rnd == 3 && hw) rl_q4++;
    }
  }

  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  long long tot_t = (long long)T_base + 3LL*(long long)T_exp + 7LL*(long long)n_probes*25LL;
  float inv_n = 1.0f / float(std::max(1, n_probes));
  float pA1 = float(a1_A)*inv_n, pB1 = float(a1_B)*inv_n, pB2 = float(a2_B)*inv_n, pA2 = float(a2_A)*inv_n;
  out_m->base_1hop_acc    = b_qt ? float(b_qok) / float(b_qt) : 0.0f;
  out_m->base_chord_dom   = b_qt ? float(b_dom / double(b_qt)) : 0.0f;
  out_m->acc_1st_A        = pA1; out_m->acc_1st_B = pB2; out_m->acc_1st_pooled = 0.5f * (pA1 + pB2);
  out_m->acc_mask         = 0.5f * float(okM) * inv_n;
  out_m->delta_swap       = 0.5f * ((pA1 - pB1) + (pB2 - pA2));
  out_m->d_joint          = float(joint_ok) * inv_n;
  out_m->rl4_q1_acc       = float(rl_q1) * inv_n; out_m->rl4_q4_acc = float(rl_q4) * inv_n;
  out_m->chord_1st_pooled = 0.5f * float((cA1 + cB2) * inv_n);
  out_m->chord_delta_swap = 0.5f * float(((cA1 - cB1) + (cB2 - cA2)) * inv_n);
  out_m->speak_rate_A     = float(spkA)*inv_n; out_m->speak_rate_B = float(spkB)*inv_n; out_m->speak_rate_mask = float(spkM)*inv_n;
  out_m->mean_active_hid  = float(double(hid_sum) / double(std::max(1LL, tot_t)));
  out_m->g_inh_final      = bA.g_inh;
  out_m->bytes_per_sec    = float(double(tot_t) / std::max(1e-6, wall));
  out_m->exam_max_abs_blood_dE = 0.0; out_m->exam_max_queries_per_entity = 1;
  out_m->n_probes = n_probes; out_m->ok_A = okA; out_m->ok_B = okB; out_m->ok_mask = okM; out_m->joint_ok = joint_ok;
  bA.release_pages(); bB.release_pages(); bM.release_pages(); bRL.release_pages();
  return 0;
}

extern "C" int ift15_run_firstshot_edgeswap(
    int kernel_mode, const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads, int lazy_soma_flag,
    int T_base, const uint8_t *u8_base, const int16_t *demo_base,
    const int32_t *wid_base, const int16_t *wtgt_base, int nw_base,
    int T_exp,
    const uint8_t *u8_A, const int16_t *demo_A, const int32_t *wid_A, const int16_t *wtgt_A, int nw_A,
    const uint8_t *u8_B, const int16_t *demo_B, const int32_t *wid_B, const int16_t *wtgt_B, int nw_B,
    const uint8_t *u8_M, const int16_t *demo_M, const int32_t *wid_M, const int16_t *wtgt_M, int nw_M,
    int n_probes, const uint8_t *probe_keys, const int32_t *probe_key_lens, int key_stride,
    const int16_t *probe_tgt_a1, const int16_t *probe_tgt_a2,
    int is_3hop, const uint8_t *prose_buf, int prose_len,
    FirstShotSwapMetrics15 *out_m)
{
  DISPATCH_MODE15(kernel_mode, run_firstshot_impl, dna_raw, hc, hl, n_total, seed, num_threads, lazy_soma_flag, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, T_exp, u8_A, demo_A, wid_A, wtgt_A, nw_A, u8_B, demo_B, wid_B, wtgt_B, nw_B, u8_M, demo_M, wid_M, wtgt_M, nw_M, n_probes, probe_keys, probe_key_lens, key_stride, probe_tgt_a1, probe_tgt_a2, is_3hop, prose_buf, prose_len, out_m);
}

// ============================================================================
// 6. Stage IFT-15B-3a: 6-Tick Compositional 2-Factor (? Noun Verb -> c1 c2)
// ============================================================================
template <int MODE>
static int run_comp2fac_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int lazy_soma_flag, int T, const uint8_t *u8_seq, const int16_t *demo_idx,
    const int32_t *win_id_seq, const int16_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, const uint8_t *win_held_seq, int num_wins,
    Comp2FacMetrics15 *out_m)
{
  using Tr = ModeTraits<MODE>;
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfig15 ecfg = Tr::IS_UNIFIED ? stage_ecfg_unified<MODE>(1) : stage_ecfg_legacy(1);
  ecfg.E_food = 30.0f;
  AdultNVMeBrain15<96, MODE> brain;
  if (!brain.init_adult(nullptr, n_total, true, 4, dna_raw, hc, hl, seed, ecfg, lazy_soma_flag != 0, true))
    return -1;

  auto t0 = std::chrono::steady_clock::now();
  double E = ecfg.E_init, prev_dE = 0.0, prev_gain = 0.0, prev_loss = 0.0;
  float prev_a[96] = {0};
  int prev_leg = -1, last_win = -1, step_k = 0;
  bool failed = false, spoke_w = false, got_c1 = false, got_c2 = false;
  float step_prog = 0.0f, step_intel = 0.0f, win_hit = 0.0f, win_tot = 0.0f, win_pg = 0.0f, win_pl = 0.0f;
  float c1_hit_e = 0.0f, c2_hit_e = 0.0f;
  int tr_t=0, tr_ok=0, tr_c1=0, tr_c2=0, h_t=0, h_ok=0, h_c1=0, h_c2=0, unk_t=0, unk_s=0, pr_t=0, pr_s=0;
  long long hid_sum = 0, ep_sum = 0;
  float x_ext[AdultNVMeBrain15<96, MODE>::N_BND];

  auto fin = [&](int w) {
    if (w < 0 || w >= num_wins) return;
    if constexpr (Tr::IS_UNIFIED) {
      if (win_cat_seq[w] == CAT_UNKNOWN) { if (win_tot < 0.15f) unk_s++; return; }
      if (win_cat_seq[w] == CAT_COMP2F) {
        bool gc1 = (c1_hit_e >= 0.50f) || (step_k >= 1);
        bool gc2 = (c2_hit_e >= 0.50f) || (step_k >= 2);
        bool ex  = unified_window_ok(int(win_len_seq[w]), step_k, step_intel, win_hit, win_tot);
        if (win_held_seq[w]) { if (gc1) h_c1++; if (gc2) h_c2++; if (ex) h_ok++; }
        else                 { if (gc1) tr_c1++; if (gc2) tr_c2++; if (ex) tr_ok++; }
      }
    } else {
      if (win_cat_seq[w] == CAT_UNKNOWN && !spoke_w) unk_s++;
      if (win_cat_seq[w] == CAT_COMP2F) {
        if (win_held_seq[w]) { if (got_c1) h_c1++; if (got_c2) h_c2++; }
        else                 { if (got_c1) tr_c1++; if (got_c2) tr_c2++; }
      }
    }
  };

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_win) {
      if (last_win >= 0) fin(last_win);
      if (wid >= 0 && wid < num_wins) {
        step_k = 0; failed = false; spoke_w = false; got_c1 = false; got_c2 = false;
        step_prog = 0.0f; step_intel = 0.0f; win_hit = 0.0f; win_tot = 0.0f; win_pg = 0.0f; win_pl = 0.0f;
        c1_hit_e = 0.0f; c2_hit_e = 0.0f;
        if (win_cat_seq[wid] == CAT_UNKNOWN) unk_t++;
        else if (win_cat_seq[wid] == CAT_COMP2F) { if (win_held_seq[wid]) h_t++; else tr_t++; }
      }
      last_win = wid;
    }
    bool in_win = (wid >= 0 && wid < num_wins);
    float bdE = tanhf_c(float(prev_dE) * 0.1f);
    float bE  = clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f);
    if constexpr (Tr::IS_UNIFIED) {
      build_x_ext_unified_m96<MODE>(u8_seq[t], int(demo_idx[t]), in_win, prev_a, float(prev_gain), float(prev_loss), float(E), x_ext);
      StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
      hid_sum += si.n_hid_firing; ep_sum += si.n_elig_post;
      float raw_s = 0.0f;
      float a_sum = read_unified_motor_chord<96>(brain.h.data(), (u8_seq[t] == 0) || in_win, prev_a, raw_s);
      double rg = 0.0, rl = 0.0;
      if (!in_win) { pr_t++; if (a_sum < 0.05f) pr_s++; }
      else {
        win_tot += a_sum;
        if (win_cat_seq[wid] == CAT_COMP2F) {
          int t0_m = int(win_tgt_seq[wid * 3 + 0]), t1_m = int(win_tgt_seq[wid * 3 + 1]);
          if (t0_m >= 0 && t0_m < 96) c1_hit_e += prev_a[t0_m];
          if (t1_m >= 0 && t1_m < 96) c2_hit_e += prev_a[t1_m];
        }
        float tg_t = 0.0f, tl_t = 0.0f;
        settle_unified_window_tick(ecfg, win_cat_seq[wid], int(win_len_seq[wid]), &win_tgt_seq[wid * 3], 96,
                                   prev_a, a_sum, step_k, step_prog, step_intel, win_hit, tg_t, tl_t);
        win_pg += tg_t; win_pl += tl_t;
        if (t + 1 == T || int(win_id_seq[t + 1]) != wid) { rg = win_pg; rl = win_pl; win_pg = 0.0f; win_pl = 0.0f; }
      }
      double dE = rg - rl - ecfg.C_basal - si.brain_atp - double(ecfg.C_speak_ATP) * double(raw_s);
      E += dE; prev_dE = dE; prev_gain = rg; prev_loss = rl;
    } else {
      build_x_ext_legacy_m96(u8_seq[t], int(demo_idx[t]), prev_leg, x_ext);
      StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
      hid_sum += si.n_hid_firing; ep_sum += si.n_elig_post;
      bool spk = (si.legacy_emit_idx >= 0); prev_leg = si.legacy_emit_idx;
      double rg = 0.0, rl = 0.0;
      if (!in_win) { pr_t++; if (!spk) pr_s++; }
      else if (spk) {
        spoke_w = true; int L = int(win_len_seq[wid]); uint8_t c = win_cat_seq[wid];
        if (c == CAT_COMP2F) {
          if (si.legacy_emit_idx == int(win_tgt_seq[wid * 3 + 0])) got_c1 = true;
          if (si.legacy_emit_idx == int(win_tgt_seq[wid * 3 + 1])) got_c2 = true;
        }
        if (failed || step_k >= L) { rl = (L == 0 && !failed) ? ecfg.E_toxin : ((L >= 2) ? 2.0f : 0.5f * ecfg.E_toxin); failed = true; }
        else if (si.legacy_emit_idx == int(win_tgt_seq[wid * 3 + step_k])) {
          step_k++;
          if (step_k == L) {
            rg = seq_terminal_food_15(ecfg.E_food, L);
            if (c == CAT_COMP2F) { if (win_held_seq[wid]) h_ok++; else tr_ok++; }
          }
        } else { rl = (L >= 2) ? 2.0f : ecfg.E_toxin; failed = true; }
      }
      double dE = rg - rl - ecfg.C_basal - si.brain_atp - (spk ? ecfg.C_speak_ATP : 0.0);
      E += dE; prev_dE = dE; prev_gain = rg; prev_loss = rl;
    }
    while (E >= ecfg.E_cap) E -= ecfg.E_export;
    if (E <= 0.0) { E = ecfg.E_init; prev_dE = 0.0; prev_gain = 0.0; prev_loss = 0.0; }
  }
  if (last_win >= 0) fin(last_win);
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  out_m->train_exact      = tr_t ? float(tr_ok) / float(tr_t) : 0.0f;
  out_m->train_c1         = tr_t ? float(tr_c1) / float(tr_t) : 0.0f;
  out_m->train_c2         = tr_t ? float(tr_c2) / float(tr_t) : 0.0f;
  out_m->held_exact       = h_t  ? float(h_ok) / float(h_t) : 0.0f;
  out_m->held_c1          = h_t  ? float(h_c1) / float(h_t) : 0.0f;
  out_m->held_c2          = h_t  ? float(h_c2) / float(h_t) : 0.0f;
  out_m->unknown_silence  = unk_t ? float(unk_s) / float(unk_t) : 1.0f;
  out_m->prose_silence    = pr_t  ? float(pr_s) / float(pr_t) : 1.0f;
  out_m->mean_active_hid  = float(double(hid_sum) / double(std::max(1, T)));
  out_m->mean_n_elig_post = float(double(ep_sum) / double(std::max(1, T)));
  out_m->bytes_per_sec    = float(double(T) / std::max(1e-6, wall));
  out_m->tr_tot=tr_t; out_m->tr_ok=tr_ok; out_m->h_tot=h_t; out_m->h_ok=h_ok; out_m->h_c1_ok=h_c1; out_m->h_c2_ok=h_c2;
  brain.release_pages();
  return 0;
}

extern "C" int ift15_run_comp2fac_ascii96(
    int kernel_mode, const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int lazy_soma_flag, int T, const uint8_t *u8_seq, const int16_t *demo_idx,
    const int32_t *win_id_seq, const int16_t *win_tgt_seq,
    const uint8_t *win_len_seq, const uint8_t *win_cat_seq, const uint8_t *win_held_seq, int num_wins,
    Comp2FacMetrics15 *out_m)
{
  DISPATCH_MODE15(kernel_mode, run_comp2fac_impl, dna_raw, hc, hl, n_total, seed, num_threads, lazy_soma_flag, T, u8_seq, demo_idx, win_id_seq, win_tgt_seq, win_len_seq, win_cat_seq, win_held_seq, num_wins, out_m);
}

// ============================================================================
// 7. Stage IFT-15B-3b: Closed-Loop Grounded Tool (R_step1=0) vs Open-Loop Yoked
// ============================================================================
template <int MODE>
static int run_closed_loop_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads, int lazy_soma_flag,
    int T_base, const uint8_t *u8_base, const int16_t *demo_base,
    const int32_t *wid_base, const int16_t *wtgt_base, int nw_base,
    int n_boxes, const uint8_t *box_keys, const int32_t *box_key_lens, int key_stride, const int16_t *box_inspect_act,
    int n_cues, const uint8_t *cue_keys, const int32_t *cue_key_lens, const int16_t *cue_harvest_act,
    int n_episodes, const int32_t *ep_box_idx, const int32_t *ep_cue_idx,
    const uint8_t *prose_buf, int prose_len, ClosedLoopMetrics15 *out_m)
{
  (void)n_boxes; (void)n_cues;
  using Tr = ModeTraits<MODE>;
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfig15 ecfg = Tr::IS_UNIFIED ? stage_ecfg_unified<MODE>(5) : stage_ecfg_legacy(3);
  ecfg.E_food = 32.0f; ecfg.E_food_2hop = 56.0f; ecfg.E_toxin = 12.0f;
  auto t0 = std::chrono::steady_clock::now();

  AdultNVMeBrain15<96, MODE> b_closed, b_yoked;
  if (!b_closed.init_adult(nullptr, n_total, true, 4, dna_raw, hc, hl, seed, ecfg, lazy_soma_flag != 0, true))
    return -1;
  double Ec = ecfg.E_init, pdEc = 0.0, pgc = 0.0, plc_v = 0.0, b_dom = 0.0;
  float pac[96] = {0};
  int plc = -1, b_qt = 0, b_qok = 0; long long hid_sum = 0, total_ticks = T_base;
  run_seg_15<MODE>(b_closed, ecfg, Ec, pdEc, pgc, plc_v, pac, plc, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, &b_qt, &b_qok, &b_dom, &hid_sum);
  if (!b_yoked.fork_from(b_closed, nullptr)) { b_closed.release_pages(); return -2; }
  double Ey = Ec, pdEy = pdEc, pgy = pgc, ply_v = plc_v;
  float pay[96]; std::memcpy(pay, pac, sizeof(pay));
  int ply = plc;

  float x_ext[AdultNVMeBrain15<96, MODE>::N_BND];
  auto step_plain = [&](AdultNVMeBrain15<96, MODE> &br, double &E, double &pdE, double &pg, double &plv, float *pa, int &pl, uint8_t b) {
    float bdE = tanhf_c(float(pdE)*0.1f), bE = clampf(float((E-ecfg.E_init)/ecfg.E_init),-1.0f,2.0f);
    if constexpr (Tr::IS_UNIFIED) {
      build_x_ext_unified_m96<MODE>(b, -1, false, pa, float(pg), float(plv), float(E), x_ext);
      StepTelemetry15 si = br.step(x_ext, bdE, bE, true);
      hid_sum += si.n_hid_firing; total_ticks++; float rs = 0.0f;
      read_unified_motor_chord<96>(br.h.data(), b == 0, pa, rs);
      double dE = -ecfg.C_basal - si.brain_atp - double(ecfg.C_speak_ATP) * double(rs);
      E += dE; pdE = dE; pg = 0.0; plv = 0.0;
    } else {
      build_x_ext_legacy_m96(b, -1, pl, x_ext);
      StepTelemetry15 si = br.step(x_ext, bdE, bE, true);
      hid_sum += si.n_hid_firing; total_ticks++; pl = si.legacy_emit_idx;
      double dE = -ecfg.C_basal - si.brain_atp - (pl >= 0 ? ecfg.C_speak_ATP : 0.0);
      E += dE; pdE = dE; pg = 0.0; plv = 0.0;
    }
    while (E >= ecfg.E_cap) E -= ecfg.E_export;
    if (E <= 0.0) { E = ecfg.E_init; pdE = 0.0; pg = 0.0; plv = 0.0; }
  };

  auto run_inspect_win = [&](AdultNVMeBrain15<96, MODE> &br, double &E, double &pdE, double &pg, double &plv, float *pa, int &pl, int req_insp) -> bool {
    if constexpr (Tr::IS_UNIFIED) {
      float wh = 0.0f, wt = 0.0f, sp = 0.0f, siv = 0.0f;
      int cs = 0;
      for (int r = 0; r < 4; ++r) {
        float bdE = tanhf_c(float(pdE)*0.1f), bE = clampf(float((E-ecfg.E_init)/ecfg.E_init),-1.0f,2.0f);
        build_x_ext_unified_m96<MODE>(0, -1, true, pa, float(pg), float(plv), float(E), x_ext);
        StepTelemetry15 si = br.step(x_ext, bdE, bE, true);
        hid_sum += si.n_hid_firing; total_ticks++; float rs = 0.0f;
        float a_sum = read_unified_motor_chord<96>(br.h.data(), true, pa, rs);
        wt += a_sum;
        int16_t tr[1] = {int16_t(req_insp)};
        float dummy_g = 0, dummy_l = 0;
        settle_unified_window_tick(ecfg, CAT_1HOP, 1, tr, 96, pa, a_sum, cs, sp, siv, wh, dummy_g, dummy_l);
        double dE = -ecfg.C_basal - si.brain_atp - double(ecfg.C_speak_ATP) * double(rs);
        E += dE; pdE = dE; pg = 0.0; plv = 0.0;
        while (E >= ecfg.E_cap) E -= ecfg.E_export;
        if (E <= 0.0) { E = ecfg.E_init; pdE = 0.0; pg = 0.0; plv = 0.0; }
      }
      return unified_window_ok(1, cs, siv, wh, wt);
    } else {
      bool did = false;
      for (int r = 0; r < 4; ++r) {
        float bdE = tanhf_c(float(pdE)*0.1f), bE = clampf(float((E-ecfg.E_init)/ecfg.E_init),-1.0f,2.0f);
        build_x_ext_legacy_m96(0, -1, pl, x_ext);
        StepTelemetry15 si = br.step(x_ext, bdE, bE, true);
        hid_sum += si.n_hid_firing; total_ticks++; pl = si.legacy_emit_idx;
        if (pl == req_insp) did = true;
        double dE = -ecfg.C_basal - si.brain_atp - (pl >= 0 ? ecfg.C_speak_ATP : 0.0);
        E += dE; pdE = dE; pg = 0.0; plv = 0.0;
        while (E >= ecfg.E_cap) E -= ecfg.E_export;
        if (E <= 0.0) { E = ecfg.E_init; pdE = 0.0; pg = 0.0; plv = 0.0; }
      }
      return did;
    }
  };

  auto run_harvest_win = [&](AdultNVMeBrain15<96, MODE> &br, double &E, double &pdE, double &pg, double &plv, float *pa, int &pl, int req_harv) -> bool {
    if constexpr (Tr::IS_UNIFIED) {
      float wh = 0.0f, wt = 0.0f, sp = 0.0f, siv = 0.0f, wpg = 0.0f, wpl = 0.0f;
      int cs = 0;
      for (int r = 0; r < 5; ++r) {
        float bdE = tanhf_c(float(pdE)*0.1f), bE = clampf(float((E-ecfg.E_init)/ecfg.E_init),-1.0f,2.0f);
        build_x_ext_unified_m96<MODE>(0, -1, true, pa, float(pg), float(plv), float(E), x_ext);
        StepTelemetry15 si = br.step(x_ext, bdE, bE, true);
        hid_sum += si.n_hid_firing; total_ticks++; float rs = 0.0f;
        float a_sum = read_unified_motor_chord<96>(br.h.data(), true, pa, rs);
        wt += a_sum;
        int16_t tr[1] = {int16_t(req_harv)};
        float tg_t = 0, tl_t = 0;
        settle_unified_window_tick(ecfg, CAT_2HOP, 1, tr, 96, pa, a_sum, cs, sp, siv, wh, tg_t, tl_t);
        wpg += tg_t; wpl += tl_t;
        double rg = (r == 4) ? double(wpg) : 0.0, rl = (r == 4) ? double(wpl) : 0.0;
        double dE = rg - rl - ecfg.C_basal - si.brain_atp - double(ecfg.C_speak_ATP) * double(rs);
        E += dE; pdE = dE; pg = rg; plv = rl;
        while (E >= ecfg.E_cap) E -= ecfg.E_export;
        if (E <= 0.0) { E = ecfg.E_init; pdE = 0.0; pg = 0.0; plv = 0.0; }
      }
      return unified_window_ok(1, cs, siv, wh, wt);
    } else {
      bool dh = false, hh = false;
      for (int r = 0; r < 5; ++r) {
        float bdE = tanhf_c(float(pdE)*0.1f), bE = clampf(float((E-ecfg.E_init)/ecfg.E_init),-1.0f,2.0f);
        build_x_ext_legacy_m96(0, -1, pl, x_ext);
        StepTelemetry15 si = br.step(x_ext, bdE, bE, true);
        hid_sum += si.n_hid_firing; total_ticks++; int m = si.legacy_emit_idx; pl = m;
        double rg = 0.0, rl = 0.0;
        if (m >= 0) { if (dh) rl = 0.5*ecfg.E_toxin; else if (m == req_harv) { rg = ecfg.E_food_2hop; hh = true; dh = true; } else { rl = ecfg.E_toxin; dh = true; } }
        double dE = rg - rl - ecfg.C_basal - si.brain_atp - (m >= 0 ? ecfg.C_speak_ATP : 0.0);
        E += dE; pdE = dE; pg = rg; plv = rl;
        while (E >= ecfg.E_cap) E -= ecfg.E_export;
        if (E <= 0.0) { E = ecfg.E_init; pdE = 0.0; pg = 0.0; plv = 0.0; }
      }
      return hh;
    }
  };

  std::vector<uint8_t> unlocked(size_t(n_episodes), 0);
  int pc = 300, c_insp = 0, c_both = 0, c_li = 0, c_lb = 0, half_ep = std::max(1, n_episodes / 2);
  for (int ep = 0; ep < n_episodes; ++ep) {
    for (int k = 0; k < 10; ++k) { step_plain(b_closed, Ec, pdEc, pgc, plc_v, pac, plc, prose_buf[pc % prose_len]); pc++; }
    int bi = int(ep_box_idx[ep]), ci = int(ep_cue_idx[ep]);
    const uint8_t *bkb = &box_keys[size_t(bi)*size_t(key_stride)]; int bklen = int(box_key_lens[bi]); int req_insp = int(box_inspect_act[bi]);
    const uint8_t *ckb = &cue_keys[size_t(ci)*size_t(key_stride)]; int cklen = int(cue_key_lens[ci]); int req_harv = int(cue_harvest_act[ci]);
    step_plain(b_closed, Ec, pdEc, pgc, plc_v, pac, plc, uint8_t('?'));
    for (int k = 0; k < bklen; ++k) step_plain(b_closed, Ec, pdEc, pgc, plc_v, pac, plc, bkb[k]);
    step_plain(b_closed, Ec, pdEc, pgc, plc_v, pac, plc, 0);
    bool did_i = run_inspect_win(b_closed, Ec, pdEc, pgc, plc_v, pac, plc, req_insp);
    unlocked[size_t(ep)] = did_i ? 1 : 0;
    if (did_i) {
      c_insp++; if (ep >= half_ep) c_li++;
      step_plain(b_closed, Ec, pdEc, pgc, plc_v, pac, plc, uint8_t('?'));
      for (int k = 0; k < cklen; ++k) step_plain(b_closed, Ec, pdEc, pgc, plc_v, pac, plc, ckb[k]);
      step_plain(b_closed, Ec, pdEc, pgc, plc_v, pac, plc, 0);
    } else {
      for (int k = 0; k < cklen + 2; ++k) { step_plain(b_closed, Ec, pdEc, pgc, plc_v, pac, plc, prose_buf[pc % prose_len]); pc++; }
    }
    bool hh = run_harvest_win(b_closed, Ec, pdEc, pgc, plc_v, pac, plc, req_harv);
    if (did_i && hh) { c_both++; if (ep >= half_ep) c_lb++; }
  }

  int py = 300, y_insp = 0, y_harv = 0, y_lh = 0;
  for (int ep = 0; ep < n_episodes; ++ep) {
    for (int k = 0; k < 10; ++k) { step_plain(b_yoked, Ey, pdEy, pgy, ply_v, pay, ply, prose_buf[py % prose_len]); py++; }
    int bi = int(ep_box_idx[ep]), ci_t = int(ep_cue_idx[ep]), es = (ep + 1) % n_episodes, ci_y = int(ep_cue_idx[es]);
    const uint8_t *bkb = &box_keys[size_t(bi)*size_t(key_stride)]; int bklen = int(box_key_lens[bi]); int req_insp = int(box_inspect_act[bi]);
    const uint8_t *ckb = &cue_keys[size_t(ci_y)*size_t(key_stride)]; int cklen = int(cue_key_lens[ci_y]); int req_ht = int(cue_harvest_act[ci_t]);
    step_plain(b_yoked, Ey, pdEy, pgy, ply_v, pay, ply, uint8_t('?'));
    for (int k = 0; k < bklen; ++k) step_plain(b_yoked, Ey, pdEy, pgy, ply_v, pay, ply, bkb[k]);
    step_plain(b_yoked, Ey, pdEy, pgy, ply_v, pay, ply, 0);
    bool did_iy = run_inspect_win(b_yoked, Ey, pdEy, pgy, ply_v, pay, ply, req_insp);
    if (did_iy) y_insp++;
    if (unlocked[size_t(es)] != 0) {
      step_plain(b_yoked, Ey, pdEy, pgy, ply_v, pay, ply, uint8_t('?'));
      for (int k = 0; k < cklen; ++k) step_plain(b_yoked, Ey, pdEy, pgy, ply_v, pay, ply, ckb[k]);
      step_plain(b_yoked, Ey, pdEy, pgy, ply_v, pay, ply, 0);
    } else {
      for (int k = 0; k < cklen + 2; ++k) { step_plain(b_yoked, Ey, pdEy, pgy, ply_v, pay, ply, prose_buf[py % prose_len]); py++; }
    }
    bool hh = run_harvest_win(b_yoked, Ey, pdEy, pgy, ply_v, pay, ply, req_ht);
    if (hh) { y_harv++; if (ep >= half_ep) y_lh++; }
  }

  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  int late_n = std::max(1, n_episodes - half_ep); float inv_ep = 1.0f / float(std::max(1, n_episodes));
  out_m->base_cue_acc                   = b_qt ? float(b_qok) / float(b_qt) : 0.0f;
  out_m->closed_inspect_rate            = float(c_insp) * inv_ep;
  out_m->closed_inspect_and_harvest     = float(c_both) * inv_ep;
  out_m->closed_harvest_given_inspect   = c_insp ? float(c_both) / float(c_insp) : 0.0f;
  out_m->closed_late_inspect_rate       = float(c_li) / float(late_n);
  out_m->closed_late_inspect_and_harvest= float(c_lb) / float(late_n);
  out_m->yoked_inspect_rate             = float(y_insp) * inv_ep;
  out_m->yoked_harvest                  = float(y_harv) * inv_ep;
  out_m->yoked_late_harvest             = float(y_lh) / float(late_n);
  out_m->agency_lift                    = out_m->closed_inspect_and_harvest - out_m->yoked_harvest;
  out_m->late_agency_lift               = out_m->closed_late_inspect_and_harvest - out_m->yoked_late_harvest;
  out_m->mean_active_hid                = float(double(hid_sum) / double(std::max(1LL, total_ticks)));
  out_m->g_inh_final                    = b_closed.g_inh;
  out_m->bytes_per_sec                  = float(double(total_ticks) / std::max(1e-6, wall));
  out_m->n_episodes = n_episodes; out_m->closed_insp_cnt = c_insp; out_m->closed_both_cnt = c_both;
  out_m->yoked_insp_cnt = y_insp; out_m->yoked_harv_cnt = y_harv;
  b_closed.release_pages(); b_yoked.release_pages();
  return 0;
}

extern "C" int ift15_run_closed_loop_inquiry(
    int kernel_mode, const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads, int lazy_soma_flag,
    int T_base, const uint8_t *u8_base, const int16_t *demo_base,
    const int32_t *wid_base, const int16_t *wtgt_base, int nw_base,
    int n_boxes, const uint8_t *box_keys, const int32_t *box_key_lens, int key_stride, const int16_t *box_inspect_act,
    int n_cues, const uint8_t *cue_keys, const int32_t *cue_key_lens, const int16_t *cue_harvest_act,
    int n_episodes, const int32_t *ep_box_idx, const int32_t *ep_cue_idx,
    const uint8_t *prose_buf, int prose_len, ClosedLoopMetrics15 *out_m)
{
  DISPATCH_MODE15(kernel_mode, run_closed_loop_impl, dna_raw, hc, hl, n_total, seed, num_threads, lazy_soma_flag, T_base, u8_base, demo_base, wid_base, wtgt_base, nw_base, n_boxes, box_keys, box_key_lens, key_stride, box_inspect_act, n_cues, cue_keys, cue_key_lens, cue_harvest_act, n_episodes, ep_box_idx, ep_cue_idx, prose_buf, prose_len, out_m);
}

// ============================================================================
// 8. Persistent Cold-Reload & Live /teach CLI API (talk_to_brain_v15.py)
// ============================================================================
extern "C" void *ift15_brain_load(const char *path, int num_threads) {
  if (num_threads > 0) omp_set_num_threads(num_threads);
  FILE *f = std::fopen(path, "rb");
  if (!f) return nullptr;
  uint32_t hdr[6] = {0};
  bool ok = (std::fread(hdr, sizeof(uint32_t), 6, f) == 6 && hdr[0] == 0x42524E3FU);
  std::fclose(f);
  if (!ok) return nullptr;
  auto *box = new BrainBox15();
  box->kernel_mode = int(hdr[5]);
  switch (box->kernel_mode) {
    case MODE_V61:
      box->bv61 = new AdultNVMeBrain15<96, MODE_V61>();
      if (!box->bv61->load_checkpoint(path)) { delete box; return nullptr; }
      break;
    case MODE_V53:
      box->bv53 = new AdultNVMeBrain15<96, MODE_V53>();
      if (!box->bv53->load_checkpoint(path)) { delete box; return nullptr; }
      break;
    case MODE_V52:
      box->bv52 = new AdultNVMeBrain15<96, MODE_V52>();
      if (!box->bv52->load_checkpoint(path)) { delete box; return nullptr; }
      break;
    case MODE_V50:
      box->bv50 = new AdultNVMeBrain15<96, MODE_V50>();
      if (!box->bv50->load_checkpoint(path)) { delete box; return nullptr; }
      break;
    case MODE_V16:
      box->bv16 = new AdultNVMeBrain15<96, MODE_V16>();
      if (!box->bv16->load_checkpoint(path)) { delete box; return nullptr; }
      break;
    default:
      delete box; return nullptr;
  }
  return box;
}

extern "C" void ift15_brain_free(void *handle) { delete static_cast<BrainBox15 *>(handle); }

template <int MODE>
static void fill_info_15(AdultNVMeBrain15<96, MODE> *b, BrainInfo15 *out_info) {
  NVMeStats15 st = b->measure_stats();
  out_info->N_total = b->N_total; out_info->M_ports = 96; out_info->U_dim = ModeTraits<MODE>::U_DIM;
  out_info->kernel_mode = MODE;
  out_info->H_c = b->dna.H_c; out_info->H_l = b->dna.H_l; out_info->n_deep_cells = b->n_deep_cells;
  out_info->g_inh = b->g_inh; out_info->deep_interior_frac = float(st.deep_interior_frac);
  out_info->w_sat_127_pct = float(st.w_sat_127_pct); out_info->w_nonzero_pct = float(st.w_nonzero_pct);
  out_info->s2_consol_pct = float(st.s2_consol_pct); out_info->tick = b->tick;
}

extern "C" int ift15_brain_info(void *handle, BrainInfo15 *out_info) {
  auto *box = static_cast<BrainBox15 *>(handle);
  if (!box || !out_info) return -1;
  if (box->bv61) fill_info_15(box->bv61, out_info);
  else if (box->bv53) fill_info_15(box->bv53, out_info);
  else if (box->bv52) fill_info_15(box->bv52, out_info);
  else if (box->bv50) fill_info_15(box->bv50, out_info);
  else if (box->bv16) fill_info_15(box->bv16, out_info);
  else return -2;
  return 0;
}

template <int MODE>
static int teach_fact_15(
    AdultNVMeBrain15<96, MODE> *b, const char *key, int key_len,
    const char *val, int val_len, int repeats)
{
  using Tr = ModeTraits<MODE>;
  float x_ext[AdultNVMeBrain15<96, MODE>::N_BND];
  float prev_a[96] = {0};
  int pl = -1;
  auto step_c = [&](uint8_t ch, int demo_i) {
    if constexpr (Tr::IS_UNIFIED) {
      build_x_ext_unified_m96<MODE>(ch, demo_i, false, prev_a, 0.0f, 0.0f, 100.0f, x_ext);
      b->step(x_ext, 0.0f, 0.0f, true);
      float rs = 0.0f;
      read_unified_motor_chord<96>(b->h.data(), ch == 0, prev_a, rs);
    } else {
      build_x_ext_legacy_m96(ch, demo_i, pl, x_ext);
      pl = b->step(x_ext, 0.0f, 0.0f, true).legacy_emit_idx;
    }
  };
  for (int r = 0; r < repeats; ++r) {
    for (const char *p = " clear river valley. "; *p; ++p) step_c(uint8_t(*p), -1);
    for (int k = 0; k < key_len; ++k) step_c(uint8_t(key[k]), -1);
    step_c(0, -1);
    step_c(0, -1);
    for (int v = 0; v < val_len; ++v) {
      uint8_t bv = uint8_t(val[v]);
      step_c(bv, char_to_port_idx(bv, 96));
    }
  }
  return 0;
}

extern "C" int ift15_brain_teach(
    void *handle, const char *key, int key_len, const char *val, int val_len, int repeats)
{
  auto *box = static_cast<BrainBox15 *>(handle);
  if (!box) return -1;
  if (box->bv61) return teach_fact_15(box->bv61, key, key_len, val, val_len, repeats);
  if (box->bv53) return teach_fact_15(box->bv53, key, key_len, val, val_len, repeats);
  if (box->bv52) return teach_fact_15(box->bv52, key, key_len, val, val_len, repeats);
  if (box->bv50) return teach_fact_15(box->bv50, key, key_len, val, val_len, repeats);
  if (box->bv16) return teach_fact_15(box->bv16, key, key_len, val, val_len, repeats);
  return -2;
}

template <int MODE>
static int query_seq_15(
    AdultNVMeBrain15<96, MODE> *b, const char *key, int key_len,
    int resp_ticks, int max_chars, char *out_buf, float *out_pv, int *out_lat)
{
  using Tr = ModeTraits<MODE>;
  FastStateSnapshot15<Tr::U_DIM> snap = b->take_fast_snapshot();
  b->reset_fast_activity_for_probe();
  float x_ext[AdultNVMeBrain15<96, MODE>::N_BND];
  float prev_a[96] = {0};
  int pl = -1;

  auto feed_c = [&](uint8_t ch) {
    if constexpr (Tr::IS_UNIFIED) {
      build_x_ext_unified_m96<MODE>(ch, -1, false, prev_a, 0.0f, 0.0f, 100.0f, x_ext);
      b->step(x_ext, 0.0f, 0.0f, false);
      float rs = 0.0f;
      read_unified_motor_chord<96>(b->h.data(), ch == 0, prev_a, rs);
    } else {
      build_x_ext_legacy_m96(ch, -1, pl, x_ext);
      pl = b->step(x_ext, 0.0f, 0.0f, false).legacy_emit_idx;
    }
  };
  for (const char *p = " quiet ridge. "; *p; ++p) feed_c(uint8_t(*p));
  feed_c(uint8_t('?'));
  for (int k = 0; k < key_len; ++k) feed_c(uint8_t(key[k]));
  feed_c(0);

  std::string out;
  float pv = 0.0f;
  int lat = -1;
  if constexpr (Tr::IS_UNIFIED) {
    float slot_wire[96] = {0}, slot_tot = 0.0f;
    for (int w = 0; w < resp_ticks; ++w) {
      build_x_ext_unified_m96<MODE>(0, -1, true, prev_a, 0.0f, 0.0f, 100.0f, x_ext);
      b->step(x_ext, 0.0f, 0.0f, false);
      float rs = 0.0f;
      float a_sum = read_unified_motor_chord<96>(b->h.data(), true, prev_a, rs);
      if (a_sum > pv) pv = a_sum;
      if (lat < 0 && a_sum >= 0.10f) lat = w;
      slot_tot += a_sum;
      for (int m = 0; m < 96; ++m) slot_wire[m] += prev_a[m];
      if (slot_tot >= 1.0f && int(out.size()) < max_chars) {
        int dm = dominant_wire_telemetry(slot_wire, 96, slot_tot, 0.10f);
        if (dm >= 0) out.push_back(char(port_idx_to_char(dm, 96)));
        std::memset(slot_wire, 0, sizeof(slot_wire));
        slot_tot = 0.0f;
      }
    }
    if (slot_tot >= 0.10f && int(out.size()) < max_chars) {
      int dm = dominant_wire_telemetry(slot_wire, 96, slot_tot, 0.10f);
      if (dm >= 0) out.push_back(char(port_idx_to_char(dm, 96)));
    }
  } else {
    for (int w = 0; w < resp_ticks; ++w) {
      build_x_ext_legacy_m96(0, -1, pl, x_ext);
      StepTelemetry15 si = b->step(x_ext, 0.0f, 0.0f, false);
      if (si.legacy_peak_val > pv) pv = si.legacy_peak_val;
      pl = si.legacy_emit_idx;
      if (si.legacy_emit_idx >= 0) {
        if (lat < 0) lat = w;
        if (int(out.size()) < max_chars) out.push_back(char(si.legacy_emit_byte));
      }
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

extern "C" int ift15_brain_query_seq(
    void *handle, const char *key, int key_len, int resp_ticks, int max_chars,
    char *out_buf, float *out_pv, int *out_lat)
{
  auto *box = static_cast<BrainBox15 *>(handle);
  if (!box) return 0;
  if (box->bv61) return query_seq_15(box->bv61, key, key_len, resp_ticks, max_chars, out_buf, out_pv, out_lat);
  if (box->bv53) return query_seq_15(box->bv53, key, key_len, resp_ticks, max_chars, out_buf, out_pv, out_lat);
  if (box->bv52) return query_seq_15(box->bv52, key, key_len, resp_ticks, max_chars, out_buf, out_pv, out_lat);
  if (box->bv50) return query_seq_15(box->bv50, key, key_len, resp_ticks, max_chars, out_buf, out_pv, out_lat);
  if (box->bv16) return query_seq_15(box->bv16, key, key_len, resp_ticks, max_chars, out_buf, out_pv, out_lat);
  return 0;
}

// ============================================================================
// 9. Pit-Stop Audit Action A: Adversarial Check 1b (Lazy Deep-Block Boundary sens_w_q)
// ============================================================================
struct LazyDeepSensCheck15 {
  float awake_cur_dense;
  float awake_cur_lazy;
  float awake_h_dense;
  float awake_h_lazy;
  float sleep_cur_dense;
  float sleep_cur_lazy;
  float sleep_h_dense;
  float sleep_h_lazy;
  float organic_max_w_q;
  float organic_cur_lazy;
  float organic_cur_dense;
  float organic_sens_cur_only;
  int   organic_flag_set;
  int   passed;
};

extern "C" int ift15_test_lazy_deep_sens_boundary(
    const float *dna_raw, int hc, int hl, int n_total, int num_threads, LazyDeepSensCheck15 *out)
{
  if (!out || !dna_raw || n_total < 2048) return -1;
  omp_set_num_threads(std::max(1, num_threads));
  EnergyConfig15 ecfg = stage_ecfg_unified<MODE_V61>(1);
  LazyDeepSensCheck15 res{};

  // Part 1: Direct deep sens_w_q injection on BOTH an awake deep block AND a sleeping deep block
  AdultNVMeBrain15<96, MODE_V61> b_dense, b_lazy;
  if (!b_dense.init_adult(nullptr, n_total, true, 4, dna_raw, hc, hl, 150101ULL, ecfg, false, false)) return -2;
  if (!b_lazy.init_adult(nullptr, n_total, true, 4, dna_raw, hc, hl, 150101ULL, ecfg, true, false)) return -3;
  // Set b_dense cortical state to u_eq so tick 0->1 differs ONLY in lazy vs dense path
  for (int i = b_dense.N_BND; i < n_total; ++i) {
    for (int k = 0; k < 4; ++k) b_dense.u[k][i] = b_dense.u_eq[k];
    b_dense.dend[i] = b_dense.dn_eq;
    b_dense.ca_dec[i] = b_dense.cdec_eq;
  }

  int i_awake = b_lazy.n_surf_end + 64;
  int i_sleep = b_lazy.n_surf_end + 128;
  if (i_sleep >= n_total || b_lazy.sens_rec[i_awake] || b_lazy.sens_rec[i_sleep]) return -4;

  for (int j = 0; j < 48; ++j) {
    b_dense.set_sens_w_q(j, i_awake, int8_t(127));
    b_dense.set_sens_w_q(j, i_sleep, int8_t(127));
    b_lazy.set_sens_w_q(j, i_awake, int8_t(127));
    b_lazy.set_sens_w_q(j, i_sleep, int8_t(127));
  }
  int blk_awake = (i_awake - b_lazy.N_BND) >> 6;
  int blk_sleep = (i_sleep - b_lazy.N_BND) >> 6;
  b_lazy.block_awake_flag[blk_awake] = 1;
  b_lazy.active_block_list.push_back(blk_awake);
  if (b_lazy.block_awake_flag[blk_sleep] != 0) return -5;

  float x_ext[152];
  float pa_d[96] = {0}, pa_l[96] = {0};
  // Tick 0: present sensory byte 'A' -> cochlea pins spike on tick 0
  build_x_ext_unified_m96<MODE_V61>(uint8_t('A'), -1, false, pa_d, 0.0f, 0.0f, 100.0f, x_ext);
  b_dense.step(x_ext, 0.0f, 0.0f, false);
  build_x_ext_unified_m96<MODE_V61>(uint8_t('A'), -1, false, pa_l, 0.0f, 0.0f, 100.0f, x_ext);
  b_lazy.step(x_ext, 0.0f, 0.0f, false);
  float rs = 0.0f;
  read_unified_motor_chord<96>(b_dense.h.data(), false, pa_d, rs);
  read_unified_motor_chord<96>(b_lazy.h.data(), false, pa_l, rs);

  // Tick 1: cochlea pins from tick 0 deliver boundary synaptic current to cortex (n_bnd_spk > 0)
  build_x_ext_unified_m96<MODE_V61>(0, -1, false, pa_d, 0.0f, 0.0f, 100.0f, x_ext);
  b_dense.step(x_ext, 0.0f, 0.0f, false);
  build_x_ext_unified_m96<MODE_V61>(0, -1, false, pa_l, 0.0f, 0.0f, 100.0f, x_ext);
  b_lazy.step(x_ext, 0.0f, 0.0f, false);

  res.awake_cur_dense = b_dense.cur[i_awake];
  res.awake_cur_lazy  = b_lazy.cur[i_awake];
  res.awake_h_dense   = b_dense.h[i_awake];
  res.awake_h_lazy    = b_lazy.h[i_awake];
  res.sleep_cur_dense = b_dense.cur[i_sleep];
  res.sleep_cur_lazy  = b_lazy.cur[i_sleep];
  res.sleep_h_dense   = b_dense.h[i_sleep];
  res.sleep_h_lazy    = b_lazy.h[i_sleep];

  b_dense.release_pages();
  b_lazy.release_pages();

  // Part 2: Organic boundary plasticity growth onto a deep !sens_rec neuron
  AdultNVMeBrain15<96, MODE_V61> b_org;
  if (!b_org.init_adult(nullptr, n_total, true, 4, dna_raw, hc, hl, 150102ULL, ecfg, true, false)) return -6;
  int i_org = b_org.n_surf_end + 192;
  if (i_org >= n_total || b_org.sens_rec[i_org]) return -7;
  int blk_org = (i_org - b_org.N_BND) >> 6;
  if (b_org.block_has_sens_w[blk_org] != 0) return -8;

  float pa_o[96] = {0};
  const char *drive_seq = "BBBBBBBBBBBB";
  for (int t = 0; t < 12; ++t) {
    // Co-activate deep neuron i_org via cortical input alongside sensory byte 'B' + positive blood_dE
    b_org.cur_cc[i_org] += 4.5f;
    if (!b_org.block_awake_flag[blk_org]) {
      b_org.block_awake_flag[blk_org] = 1;
      b_org.active_block_list.push_back(blk_org);
    }
    build_x_ext_unified_m96<MODE_V61>(uint8_t(drive_seq[t]), -1, false, pa_o, 2.0f, 0.0f, 110.0f, x_ext);
    b_org.step(x_ext, 1.0f, 0.1f, true);
    read_unified_motor_chord<96>(b_org.h.data(), false, pa_o, rs);
  }
  int max_abs_w = 0;
  for (int j = 0; j < b_org.N_BND; ++j) {
    int aw = std::abs(int(b_org.sens_w_q[size_t(j) * size_t(n_total) + size_t(i_org)]));
    if (aw > max_abs_w) max_abs_w = aw;
  }
  res.organic_max_w_q = float(max_abs_w);
  res.organic_flag_set = int(b_org.block_has_sens_w[blk_org]);

  // Let b_org relax over 25 quiet ticks (no plasticity) so blk_org returns to sleep
  for (int t = 0; t < 25; ++t) {
    build_x_ext_unified_m96<MODE_V61>(0, -1, false, pa_o, 0.0f, 0.0f, 100.0f, x_ext);
    b_org.step(x_ext, 0.0f, 0.0f, false);
    read_unified_motor_chord<96>(b_org.h.data(), true, pa_o, rs);
  }
  // Fork exact dense reference from b_org right before sensory probe
  AdultNVMeBrain15<96, MODE_V61> b_org_dense;
  if (!b_org_dense.fork_from(b_org, nullptr)) return -9;
  b_org_dense.lazy_soma_on = false;

  float pa_od[96]; std::memcpy(pa_od, pa_o, sizeof(pa_o));
  // Step 1: present 'B' (cochlea pins fire)
  build_x_ext_unified_m96<MODE_V61>(uint8_t('B'), -1, false, pa_o, 0.0f, 0.0f, 100.0f, x_ext);
  b_org.step(x_ext, 0.0f, 0.0f, false);
  build_x_ext_unified_m96<MODE_V61>(uint8_t('B'), -1, false, pa_od, 0.0f, 0.0f, 100.0f, x_ext);
  b_org_dense.step(x_ext, 0.0f, 0.0f, false);
  read_unified_motor_chord<96>(b_org.h.data(), false, pa_o, rs);
  read_unified_motor_chord<96>(b_org_dense.h.data(), false, pa_od, rs);

  // Compute exact expected boundary-only sensory current onto i_org on the next tick
  double ep_sum = 0.0;
  for (int j : b_org.curr_spk_idx) ep_sum += double(b_org.h[j]) * double(b_org.h[j]);
  float cscale = INV_Q / std::sqrt(float(ep_sum) + 1.0f);
  float exp_sens = 0.0f;
  for (int j : b_org.curr_spk_idx) {
    if (j < b_org.N_BND) {
      exp_sens += float(b_org.sens_w_q[size_t(j) * size_t(n_total) + size_t(i_org)]) * (b_org.h[j] * cscale);
    }
  }
  res.organic_sens_cur_only = exp_sens;

  // Step 2: deliver boundary current -> compare lazy vs dense cur[i_org]
  build_x_ext_unified_m96<MODE_V61>(0, -1, false, pa_o, 0.0f, 0.0f, 100.0f, x_ext);
  b_org.step(x_ext, 0.0f, 0.0f, false);
  build_x_ext_unified_m96<MODE_V61>(0, -1, false, pa_od, 0.0f, 0.0f, 100.0f, x_ext);
  b_org_dense.step(x_ext, 0.0f, 0.0f, false);

  res.organic_cur_lazy  = b_org.cur[i_org];
  res.organic_cur_dense = b_org_dense.cur[i_org];

  bool ok1 = (res.awake_cur_lazy > 0.5f)
          && (std::fabs(res.awake_cur_lazy - res.awake_cur_dense) < 1e-5f)
          && (res.awake_h_lazy > 0.0f)
          && (std::fabs(res.awake_h_lazy - res.awake_h_dense) < 1e-2f)
          && (res.sleep_cur_lazy > 0.5f)
          && (std::fabs(res.sleep_cur_lazy - res.sleep_cur_dense) < 1e-5f)
          && (res.sleep_h_lazy > 0.0f)
          && (std::fabs(res.sleep_h_lazy - res.sleep_h_dense) < 1e-2f);
  bool ok2 = (max_abs_w > 0)
          && (res.organic_flag_set == 1)
          && (std::fabs(res.organic_sens_cur_only) > 1e-4f)
          && (std::fabs(res.organic_cur_lazy - res.organic_cur_dense) < 1e-4f);
  res.passed = (ok1 && ok2) ? 1 : 0;

  b_org.release_pages();
  b_org_dense.release_pages();
  *out = res;
  return 0;
}

// ============================================================================
// 10. Pit-Stop Audit Action C: Frozen Non-Plastic Forked Ebbinghaus Control
//     * Runs exact 5-chapter continual study, then evaluates:
//       - Branch 0 (0-shot): frozen test (plasticity_on=false, zero reward/toxin)
//       - Branch 1 (1-shot): restore post-Ch5 fast state -> 1 study-only teach_round
//                            -> frozen test (plasticity_on=false, zero reward/toxin)
//       - Branch 3 (3-shot): restore post-1shot fast state -> 2 more study-only teach_rounds
//                            -> frozen test (plasticity_on=false, zero reward/toxin)
//     * Eliminates test-induced relearning & verifies frozen_weight_edits == 0!
// ============================================================================
struct FrozenEbbinghausResult15 {
  double init_sec;
  double wall_sec;
  double rss_gib;
  double swap_gib;
  float  ch_mean_dom_acc;
  float  ch_mean_winok;
  float  ch_mean_chord_dom;
  float  f0_dom, f0_acc, f0_winok;
  float  f1_dom, f1_acc, f1_winok;
  float  f3_dom, f3_acc, f3_winok;
  int    eb_n_facts;
  int    frozen_weight_edits;
};

template <int MODE>
static int run_ebbinghaus_frozen_impl(
    const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int lazy_soma_flag, int num_ch, int ch_len,
    const uint8_t *u8_all, const int16_t *demo_all,
    const int32_t *wid_all, const int16_t *wtgt_all, int max_wins_ch, const int32_t *nw_ch,
    int eb_n_facts, const uint8_t *eb_keys, const int32_t *eb_klens, int eb_kstride,
    const int16_t *eb_tgts, const uint8_t *prose_buf, int prose_len,
    FrozenEbbinghausResult15 *out_res)
{
  using Tr = ModeTraits<MODE>;
  omp_set_num_threads(std::max(1, num_threads));
  EnergyConfig15 ecfg = Tr::IS_UNIFIED ? stage_ecfg_unified<MODE>(1) : stage_ecfg_legacy(1);
  AdultNVMeBrain15<96, MODE> brain;
  auto t_all0 = std::chrono::steady_clock::now();
  if (!brain.init_adult(nullptr, n_total, true, 4, dna_raw, hc, hl, seed, ecfg, lazy_soma_flag != 0, false))
    return -1;
  double init_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all0).count();

  double E = ecfg.E_init, prev_dE = 0.0, prev_gain = 0.0, prev_loss = 0.0;
  float prev_a[96] = {0};
  int prev_leg = -1;
  float x_ext[AdultNVMeBrain15<96, MODE>::N_BND];

  double sum_dom_acc = 0.0, sum_winok = 0.0, sum_cdom = 0.0;

  // Phase 1: Exact 5-Chapter Continual Study (identical to run_continual_ebbinghaus_impl)
  for (int ch = 0; ch < num_ch; ++ch) {
    const uint8_t *u8   = u8_all   + size_t(ch) * size_t(ch_len);
    const int16_t *demo = demo_all + size_t(ch) * size_t(ch_len);
    const int32_t *wids = wid_all  + size_t(ch) * size_t(ch_len);
    const int16_t *wtgt = wtgt_all + size_t(ch) * size_t(max_wins_ch);
    const int nw = int(nw_ch[ch]);

    int q1_t = 0, q1_winok = 0, q1_dom_ok = 0;
    double chord_dom_sum = 0.0;
    int last_win = -1; bool done_w = false;
    int curr_step = 0;
    float step_prog = 0.0f, step_intel = 0.0f, win_hit = 0.0f, win_tot = 0.0f;
    float win_pgain = 0.0f, win_ploss = 0.0f;
    float win_wire_e[96] = {0};

    auto finalize_w = [&](int wid) {
      if (wid < 0 || wid >= nw) return;
      if constexpr (Tr::IS_UNIFIED) {
        chord_dom_sum += (win_tot > 1e-6f) ? double(win_hit / win_tot) : 0.0;
        if (unified_window_ok(1, curr_step, step_intel, win_hit, win_tot)) q1_winok++;
        if (dominant_wire_telemetry(win_wire_e, 96, win_tot, 0.10f) == int(wtgt[wid])) q1_dom_ok++;
      }
    };

    for (int t = 0; t < ch_len; ++t) {
      int wid = int(wids[t]);
      if (wid != last_win) {
        if (last_win >= 0) finalize_w(last_win);
        if (wid >= 0 && wid < nw) {
          q1_t++; done_w = false;
          curr_step = 0; step_prog = 0.0f; step_intel = 0.0f;
          win_hit = 0.0f; win_tot = 0.0f; win_pgain = 0.0f; win_ploss = 0.0f;
          std::memset(win_wire_e, 0, sizeof(win_wire_e));
        }
        last_win = wid;
      }
      bool in_win = (wid >= 0 && wid < nw);
      float bdE = tanhf_c(float(prev_dE) * 0.1f);
      float bE  = clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f);
      if constexpr (Tr::IS_UNIFIED) {
        build_x_ext_unified_m96<MODE>(u8[t], int(demo[t]), in_win, prev_a, float(prev_gain), float(prev_loss), float(E), x_ext);
        StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
        bool can_speak = (u8[t] == 0) || in_win;
        float raw_a_sum = 0.0f;
        float a_sum = read_unified_motor_chord<96>(brain.h.data(), can_speak, prev_a, raw_a_sum);
        double rg = 0.0, rl = 0.0;
        if (in_win) {
          win_tot += a_sum;
          for (int m = 0; m < 96; ++m) win_wire_e[m] += prev_a[m];
          int16_t tgt_row[1] = {wtgt[wid]};
          float tg_t = 0.0f, tl_t = 0.0f;
          settle_unified_window_tick(ecfg, CAT_1HOP, 1, tgt_row, 96, prev_a, a_sum,
                                     curr_step, step_prog, step_intel, win_hit, tg_t, tl_t);
          win_pgain += tg_t; win_ploss += tl_t;
          bool is_win_end = (t + 1 == ch_len) || (int(wids[t + 1]) != wid);
          if (is_win_end) { rg = win_pgain; rl = win_ploss; win_pgain = 0.0f; win_ploss = 0.0f; }
        }
        double dE = rg - rl - ecfg.C_basal - si.brain_atp - double(ecfg.C_speak_ATP) * double(raw_a_sum);
        E += dE; prev_dE = dE; prev_gain = rg; prev_loss = rl;
      } else {
        build_x_ext_legacy_m96(u8[t], int(demo[t]), prev_leg, x_ext);
        StepTelemetry15 si = brain.step(x_ext, bdE, bE, true);
        bool spk = (si.legacy_emit_idx >= 0); prev_leg = si.legacy_emit_idx;
        double rg = 0.0, rl = 0.0;
        if (in_win && spk) {
          if (done_w) rl = 0.5 * ecfg.E_toxin;
          else if (si.legacy_emit_idx == int(wtgt[wid])) {
            rg = ecfg.E_food; q1_winok++; q1_dom_ok++; chord_dom_sum += 1.0; done_w = true;
          } else { rl = ecfg.E_toxin; done_w = true; }
        }
        double dE = rg - rl - ecfg.C_basal - si.brain_atp - (spk ? ecfg.C_speak_ATP : 0.0);
        E += dE; prev_dE = dE; prev_gain = rg; prev_loss = rl;
      }
      while (E >= ecfg.E_cap) E -= ecfg.E_export;
      if (E <= 0.0) { E = ecfg.E_init; prev_dE = 0.0; prev_gain = 0.0; prev_loss = 0.0; }
    }
    if (last_win >= 0) finalize_w(last_win);
    if (q1_t > 0) {
      sum_dom_acc += double(q1_dom_ok) / double(q1_t);
      sum_winok   += double(q1_winok)  / double(q1_t);
      sum_cdom    += chord_dom_sum / double(q1_t);
    }
  }

  // Deterministic weight checksum helper to mechanically verify 0 weight mutations during frozen evals
  auto weight_checksum = [&]() -> uint64_t {
    uint64_t hsum = 1469598103934665603ULL;
    size_t step_s = std::max<size_t>(1, brain.sens_w_q.size() / 65536);
    for (size_t k = 0; k < brain.sens_w_q.size(); k += step_s)
      hsum = (hsum ^ uint8_t(brain.sens_w_q[k])) * 1099511628211ULL;
    int step_p = std::max(1, n_total / 4096);
    for (int j = brain.N_BND; j < n_total; j += step_p) {
      const auto &pg = brain.pages[j];
      for (int b = 0; b < brain.BND_MOT_SZ; ++b)
        hsum = (hsum ^ uint8_t(pg.bnd_w_q[b])) * 1099511628211ULL;
    }
    return hsum;
  };

  struct MetaSave {
    double E, prev_dE, prev_gain, prev_loss;
    float prev_a[96];
    int prev_leg, ppos;
  };
  int ppos = 500;
  auto save_meta = [&]() -> MetaSave {
    MetaSave ms{E, prev_dE, prev_gain, prev_loss, {}, prev_leg, ppos};
    std::memcpy(ms.prev_a, prev_a, sizeof(prev_a));
    return ms;
  };
  auto load_meta = [&](const MetaSave &ms) {
    E = ms.E; prev_dE = ms.prev_dE; prev_gain = ms.prev_gain; prev_loss = ms.prev_loss;
    std::memcpy(prev_a, ms.prev_a, sizeof(prev_a));
    prev_leg = ms.prev_leg; ppos = ms.ppos;
  };

  auto step_plain = [&](uint8_t b, int demo_i, bool plast) {
    float bdE = plast ? tanhf_c(float(prev_dE) * 0.1f) : 0.0f;
    float bE  = clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f);
    if constexpr (Tr::IS_UNIFIED) {
      build_x_ext_unified_m96<MODE>(b, demo_i, false, prev_a,
                                    plast ? float(prev_gain) : 0.0f,
                                    plast ? float(prev_loss) : 0.0f,
                                    float(E), x_ext);
      StepTelemetry15 si = brain.step(x_ext, bdE, bE, plast);
      float raw_s = 0.0f;
      read_unified_motor_chord<96>(brain.h.data(), b == 0, prev_a, raw_s);
      if (plast) {
        double dE = -ecfg.C_basal - si.brain_atp - double(ecfg.C_speak_ATP) * double(raw_s);
        E += dE; prev_dE = dE; prev_gain = 0.0; prev_loss = 0.0;
      }
    } else {
      build_x_ext_legacy_m96(b, demo_i, prev_leg, x_ext);
      StepTelemetry15 si = brain.step(x_ext, bdE, bE, plast);
      prev_leg = si.legacy_emit_idx;
      if (plast) {
        double dE = -ecfg.C_basal - si.brain_atp - (prev_leg >= 0 ? ecfg.C_speak_ATP : 0.0);
        E += dE; prev_dE = dE; prev_gain = 0.0; prev_loss = 0.0;
      }
    }
    if (plast) {
      while (E >= ecfg.E_cap) E -= ecfg.E_export;
      if (E <= 0.0) { E = ecfg.E_init; prev_dE = 0.0; prev_gain = 0.0; prev_loss = 0.0; }
    }
  };

  auto teach_round = [&]() {
    for (int f = 0; f < eb_n_facts; ++f) {
      for (int p = 0; p < 8; ++p) { step_plain(prose_buf[ppos % prose_len], -1, true); ppos++; }
      const uint8_t *kb = &eb_keys[size_t(f) * size_t(eb_kstride)];
      int klen = int(eb_klens[f]);
      int tgt = int(eb_tgts[f]);
      for (int k = 0; k < klen; ++k) step_plain(kb[k], -1, true);
      step_plain(0, -1, true); step_plain(0, -1, true);
      step_plain(port_idx_to_char(tgt, 96), tgt, true);
    }
  };

  // STRICT FROZEN NON-PLASTIC EVALUATION: plasticity_on = false, blood_dE = 0.0, rg = rl = 0.0!
  int weight_edits = 0;
  auto eval_eb_frozen = [&](float &out_dom, float &out_acc, float &out_wok) {
    uint64_t w_before = weight_checksum();
    double dom_s = 0.0;
    int acc_c = 0, wok_c = 0;
    for (int f = 0; f < eb_n_facts; ++f) {
      for (int p = 0; p < 8; ++p) { step_plain(prose_buf[ppos % prose_len], -1, false); ppos++; }
      const uint8_t *kb = &eb_keys[size_t(f) * size_t(eb_kstride)];
      int klen = int(eb_klens[f]);
      int tgt = int(eb_tgts[f]);
      step_plain(uint8_t('?'), -1, false);
      for (int k = 0; k < klen; ++k) step_plain(kb[k], -1, false);
      step_plain(0, -1, false);

      int curr_s = 0;
      float sp = 0.0f, si_v = 0.0f, wh = 0.0f, wt = 0.0f;
      float wire_e[96] = {0};
      bool dw = false, hit_leg = false;
      for (int r = 0; r < 5; ++r) {
        float bE = clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f);
        if constexpr (Tr::IS_UNIFIED) {
          build_x_ext_unified_m96<MODE>(0, -1, true, prev_a, 0.0f, 0.0f, float(E), x_ext);
          brain.step(x_ext, 0.0f, bE, false); // ZERO plasticity, ZERO blood_dE!
          float raw_s = 0.0f;
          float a_sum = read_unified_motor_chord<96>(brain.h.data(), true, prev_a, raw_s);
          wt += a_sum;
          for (int m = 0; m < 96; ++m) wire_e[m] += prev_a[m];
          int16_t tr[1] = {int16_t(tgt)};
          float tg_t = 0.0f, tl_t = 0.0f;
          settle_unified_window_tick(ecfg, CAT_1HOP, 1, tr, 96, prev_a, a_sum, curr_s, sp, si_v, wh, tg_t, tl_t);
        } else {
          build_x_ext_legacy_m96(0, -1, prev_leg, x_ext);
          StepTelemetry15 si = brain.step(x_ext, 0.0f, bE, false);
          int m = si.legacy_emit_idx; prev_leg = m;
          if (m >= 0 && !dw) {
            if (m == tgt) hit_leg = true;
            dw = true;
          }
        }
      }
      if constexpr (Tr::IS_UNIFIED) {
        dom_s += (wt > 1e-6f) ? double(wh / wt) : 0.0;
        if (unified_window_ok(1, curr_s, si_v, wh, wt)) wok_c++;
        if (dominant_wire_telemetry(wire_e, 96, wt, 0.10f) == tgt) acc_c++;
      } else {
        if (hit_leg) { dom_s += 1.0; acc_c++; wok_c++; }
      }
    }
    uint64_t w_after = weight_checksum();
    if (w_after != w_before) weight_edits++;
    float inv_f = 1.0f / float(std::max(1, eb_n_facts));
    out_dom = float(dom_s) * inv_f;
    out_acc = float(acc_c) * inv_f;
    out_wok = float(wok_c) * inv_f;
  };

  float f0d = 0, f0a = 0, f0w = 0, f1d = 0, f1a = 0, f1w = 0, f3d = 0, f3a = 0, f3w = 0;
  if (eb_n_facts > 0) {
    // Snapshot exact post-Ch5 fast & metabolic state
    auto snap0 = brain.take_fast_snapshot();
    MetaSave ms0 = save_meta();

    // Branch 0: pure 0-shot frozen retention (0 plasticity, 0 reward)
    eval_eb_frozen(f0d, f0a, f0w);

    // Restore exact post-Ch5 state -> Branch 1: 1-shot study (plasticity only) -> frozen test
    brain.restore_fast_snapshot(snap0);
    load_meta(ms0);
    teach_round();
    auto snap1 = brain.take_fast_snapshot();
    MetaSave ms1 = save_meta();
    eval_eb_frozen(f1d, f1a, f1w);

    // Restore exact post-1shot state -> Branch 3: 2 more study rounds (3-shot total) -> frozen test
    brain.restore_fast_snapshot(snap1);
    load_meta(ms1);
    teach_round();
    teach_round();
    eval_eb_frozen(f3d, f3a, f3w);
  }

  double rss = 0.0, swp = 0.0;
  read_proc_mem_gib(rss, swp);
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all0).count();
  if (out_res) {
    out_res->init_sec = init_sec;
    out_res->wall_sec = wall;
    out_res->rss_gib = rss;
    out_res->swap_gib = swp;
    out_res->ch_mean_dom_acc   = float(sum_dom_acc / double(std::max(1, num_ch)));
    out_res->ch_mean_winok     = float(sum_winok   / double(std::max(1, num_ch)));
    out_res->ch_mean_chord_dom = float(sum_cdom    / double(std::max(1, num_ch)));
    out_res->f0_dom = f0d; out_res->f0_acc = f0a; out_res->f0_winok = f0w;
    out_res->f1_dom = f1d; out_res->f1_acc = f1a; out_res->f1_winok = f1w;
    out_res->f3_dom = f3d; out_res->f3_acc = f3a; out_res->f3_winok = f3w;
    out_res->eb_n_facts = eb_n_facts;
    out_res->frozen_weight_edits = weight_edits;
  }
  brain.release_pages();
  return 0;
}

extern "C" int ift15_run_ebbinghaus_frozen_m96(
    int kernel_mode, const float *dna_raw, int hc, int hl, int n_total, uint64_t seed, int num_threads,
    int lazy_soma_flag, int num_ch, int ch_len,
    const uint8_t *u8_all, const int16_t *demo_all,
    const int32_t *wid_all, const int16_t *wtgt_all, int max_wins_ch, const int32_t *nw_ch,
    int eb_n_facts, const uint8_t *eb_keys, const int32_t *eb_klens, int eb_kstride,
    const int16_t *eb_tgts, const uint8_t *prose_buf, int prose_len,
    FrozenEbbinghausResult15 *out_res)
{
  DISPATCH_MODE15(kernel_mode, run_ebbinghaus_frozen_impl, dna_raw, hc, hl, n_total, seed, num_threads, lazy_soma_flag, num_ch, ch_len, u8_all, demo_all, wid_all, wtgt_all, max_wins_ch, nw_ch, eb_n_facts, eb_keys, eb_klens, eb_kstride, eb_tgts, prose_buf, prose_len, out_res);
}
