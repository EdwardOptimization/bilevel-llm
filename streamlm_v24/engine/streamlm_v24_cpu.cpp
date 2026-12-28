// ============================================================================
// StreamLM v24 — Native C++17 OpenMP Mechanistic, Scaling (to N=16,384),
// 100k-Byte Non-Senescent Steady-State Marathon & CPU Bridge
// ============================================================================

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <new>
#include <omp.h>
#include <vector>

#include "core/symbolic_ecology_v24.hpp"

using namespace streamlm23;

static thread_local bool g_count_allocs_v24 = false;
static std::atomic<long long> g_runtime_allocs_v24{0};

void *operator new(std::size_t sz) {
  if (g_count_allocs_v24) g_runtime_allocs_v24.fetch_add(1, std::memory_order_relaxed);
  void *p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

struct StreamLMMarathonChunkV24 {
  int   end_tick;
  int   known_tot;
  int   known_ok;
  int   repro_cum;
  float mean_active_hid;
  float g_inh;
  float w127_frac;
  float s2_127_frac;
  float energy;
};

extern "C" {

long long slm24_reset_alloc_counter() {
  return g_runtime_allocs_v24.exchange(0, std::memory_order_relaxed);
}

long long slm24_get_alloc_counter() {
  return g_runtime_allocs_v24.load(std::memory_order_relaxed);
}

int slm24_eval_batch_cpu(
    const float *pop_dna,
    int pop, int B, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int stage, float ramp, uint64_t base_seed,
    int T, int max_wins,
    const uint8_t *u8_batch,
    const float   *spk_batch,
    const int16_t *win_id_batch,
    const int16_t *win_start_batch,
    const int8_t  *win_tgt_batch,
    const uint8_t *win_len_batch,
    const int8_t  *win_trap_batch,
    const uint8_t *win_cat_batch,
    const int32_t *num_wins_batch,
    int plasticity_on, int mitosis_on, int dense_ref, int num_threads,
    StreamLMRolloutResultV24 *out_res)
{
  if (n_max < SLM24_N_BND || n_max > SLM24_MAX_NODES || (n_max % SLM24_TILE) != 0) return -1;
  if (hc < 1 || hc > SLM24_MAX_H || hl < 1 || hl > SLM24_MAX_H) return -2;

  int nth = (num_threads > 0) ? num_threads : omp_get_max_threads();
  const int total_jobs = pop * B;
  if (nth > total_jobs && total_jobs > 0) nth = total_jobs;
  if (nth < 1) nth = 1;

  const size_t n_i8   = StreamLMBrainV24::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV24::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV24::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV24::required_u8_count(n_max);

  std::vector<std::vector<int8_t>>   i8_arenas(nth, std::vector<int8_t>(n_i8));
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV24>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM24_N_BND, n_max,
                           i8_arenas[tid].data(),
                           real_arenas[tid].data(),
                           u64_arenas[tid].data(),
                           u8_arenas[tid].data());
  }

  #pragma omp parallel num_threads(nth)
  {
    int tid = omp_get_thread_num();
    g_count_allocs_v24 = true;
    #pragma omp for schedule(dynamic, 1)
    for (int job = 0; job < total_jobs; ++job) {
      int p = job / B;
      int b = job % B;
      uint64_t life_seed = slm24_stream_seed(base_seed, b);
      out_res[job] = eval_stream_life_cpu_v24(
          brains[tid],
          &pop_dna[size_t(p) * dna_floats],
          hc, hl, n_init_hid, stage, ramp, life_seed, T,
          &u8_batch[size_t(b) * T],
          &spk_batch[size_t(b) * T * 4],
          &win_id_batch[size_t(b) * T],
          &win_start_batch[size_t(b) * max_wins],
          &win_tgt_batch[size_t(b) * max_wins * SLM24_MAX_SEQ_LEN],
          &win_len_batch[size_t(b) * max_wins],
          &win_trap_batch[size_t(b) * max_wins],
          &win_cat_batch[size_t(b) * max_wins],
          int(num_wins_batch[b]),
          plasticity_on != 0,
          mitosis_on != 0,
          dense_ref != 0);
    }
    g_count_allocs_v24 = false;
  }
  return 0;
}

int slm24_eval_marathon_cpu(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage, uint64_t life_seed,
    int T, int chunk_len, int max_wins,
    const uint8_t *u8_seq,
    const float   *spk_seq,
    const int16_t *win_id_seq,
    const int16_t *win_start_seq,
    const int8_t  *win_tgt_seq,
    const uint8_t *win_len_seq,
    const uint8_t *win_cat_seq,
    int num_wins,
    int keep_alive_clamp,
    StreamLMMarathonChunkV24 *out_chunks,
    int *out_num_chunks,
    double *out_bytes_per_sec)
{
  if (n_max < SLM24_N_BND || n_max > SLM24_MAX_NODES || (n_max % SLM24_TILE) != 0) return -1;
  if (chunk_len <= 0) return -2;

  std::vector<int8_t>   i8_slab(StreamLMBrainV24::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV24::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV24::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV24::required_u8_count(n_max));
  std::vector<StreamLMBrainV24> br_vec(1);
  StreamLMBrainV24 &brain = br_vec[0];
  brain.bind_arena(SLM24_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());

  StreamLMEnergyConfigV24 ecfg = stage_energy_config_v24(stage, 1.0f);
  brain.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  Real E = ecfg.E_init;
  Real prev_dE = Real(0);
  int  prev_spoke_act  = -1;
  int  last_seen_win   = -1;
  int  curr_win_step   = 0;
  bool curr_win_failed = false;
  int  repro_cum       = 0;

  int ch_idx = 0;
  int ch_tot = 0, ch_ok = 0, ch_ticks = 0;
  long long ch_hid_fire = 0;

  Real x_ext[SLM24_N_BND];
  Real h_bnd[SLM24_N_BND];

  auto t0 = std::chrono::steady_clock::now();
  g_count_allocs_v24 = true;
  int ticks_done = 0;
  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (wid >= 0 && wid < num_wins) {
        curr_win_step = 0;
        curr_win_failed = false;
        uint8_t cat = win_cat_seq[wid];
        if (cat == SLM24_WIN_KNOWN_1HOP || cat == SLM24_WIN_POST_MUT ||
            cat == SLM24_WIN_FLOW_2HOP || cat == SLM24_WIN_FLOW_3HOP ||
            cat == SLM24_WIN_FLOW_2HOP_LATE || cat == SLM24_WIN_FLOW_3HOP_LATE) {
          ch_tot++;
        }
      }
      last_seen_win = wid;
    }

    uint8_t u8 = u8_seq[t];
    uint8_t u8_coch = (u8 == 0 && prev_spoke_act >= 0) ? slm24_action_byte_of_index(prev_spoke_act) : u8;
    slm24_encode_cochlea(u8_coch, x_ext);
    int act_in = slm24_action_index_of_byte(u8);
    for (int a = 0; a < SLM24_N_PHON; ++a) x_ext[SLM24_OFF_PHON + a] = (act_in == a) ? Real(1) : Real(0);
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM24_N_SPK; ++s) x_ext[SLM24_OFF_SPK + s] = Real(sv[s]);
    if (prev_spoke_act >= 0) {
      Real ang = Real(0.7853981633974483) * Real(prev_spoke_act);
      x_ext[SLM24_OFF_PROP + 0] = Real(0.35);
      x_ext[SLM24_OFF_PROP + 1] = Real(0.35) * std::cos(ang);
      x_ext[SLM24_OFF_PROP + 2] = Real(0.35) * std::sin(ang);
    } else {
      x_ext[SLM24_OFF_PROP + 0] = Real(0);
      x_ext[SLM24_OFF_PROP + 1] = Real(0);
      x_ext[SLM24_OFF_PROP + 2] = Real(0);
    }
    x_ext[SLM24_IDX_GLOT] = Real(0);

    Real blood_dE = slm24_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm24_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV24 sinfo = brain.step(x_ext, blood_dE, blood_E, E, h_bnd, true, true, false);
    ch_hid_fire += sinfo.n_hid_firing;
    ch_ticks++;
    ticks_done++;

    Real glot_gain = Real(1) + h_bnd[SLM24_IDX_GLOT];
    int pred_act = 0;
    Real best_voc = brain.cur[SLM24_OFF_PHON] * glot_gain;
    for (int a = 1; a < SLM24_N_PHON; ++a) {
      Real va = brain.cur[SLM24_OFF_PHON + a] * glot_gain;
      if (va > best_voc) { best_voc = va; pred_act = a; }
    }
    bool spoke = (best_voc >= ecfg.speak_th);
    prev_spoke_act = spoke ? pred_act : -1;

    Real R_gain = Real(0), R_loss = Real(0);
    if (wid >= 0 && wid < num_wins && spoke) {
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      if (curr_win_failed || curr_win_step >= L) {
        if (L == 0 && !curr_win_failed) {
          R_loss = ecfg.E_toxin;
          curr_win_failed = true;
        } else {
          R_loss = extra_babble_loss_v24(ecfg, L);
          curr_win_failed = true;
        }
      } else {
        int tgt = int(win_tgt_seq[wid * SLM24_MAX_SEQ_LEN + curr_win_step]);
        if (tgt >= 0 && pred_act == tgt) {
          curr_win_step++;
          if (curr_win_step == L) {
            Real e_win = food_for_window_cat_v24(ecfg, cat);
            R_gain = seq_terminal_food_v24(e_win, L);
            if (cat == SLM24_WIN_KNOWN_1HOP || cat == SLM24_WIN_POST_MUT ||
                cat == SLM24_WIN_FLOW_2HOP || cat == SLM24_WIN_FLOW_3HOP ||
                cat == SLM24_WIN_FLOW_2HOP_LATE || cat == SLM24_WIN_FLOW_3HOP_LATE) {
              ch_ok++;
            }
          }
        } else {
          R_loss = miss_effort_loss_v24(ecfg, cat, L);
          curr_win_failed = true;
        }
      }
    }
    Real spk_cost = spoke ? ecfg.C_speak_ATP : Real(0);
    Real dE = R_gain - R_loss - ecfg.C_basal - sinfo.brain_atp - spk_cost;
    E += dE;
    prev_dE = dE;
    while (E >= ecfg.E_cap) {
      E -= ecfg.E_export;
      repro_cum++;
    }
    if (E <= Real(0)) {
      if (keep_alive_clamp) E = Real(20.0);
      else { E = Real(0); }
    }

    if (((t + 1) % chunk_len == 0) || (t == T - 1) || (!keep_alive_clamp && E <= Real(0))) {
      size_t nn = size_t(n_max) * size_t(n_max);
      long long w127 = 0, s2_127 = 0;
      for (size_t k = 0; k < nn; ++k) {
        if (brain.W_T[k] == SLM24_Q_MAX || brain.W_T[k] == -SLM24_Q_MAX) w127++;
        if (brain.S2_T[k] == SLM24_Q_MAX || brain.S2_T[k] == -SLM24_Q_MAX) s2_127++;
      }
      StreamLMMarathonChunkV24 mc{};
      mc.end_tick        = t + 1;
      mc.known_tot       = ch_tot;
      mc.known_ok        = ch_ok;
      mc.repro_cum       = repro_cum;
      mc.mean_active_hid = (ch_ticks > 0) ? float(double(ch_hid_fire) / double(ch_ticks)) : 0.0f;
      mc.g_inh           = float(brain.g_inh);
      mc.w127_frac       = float(double(w127) / double(nn));
      mc.s2_127_frac     = float(double(s2_127) / double(nn));
      mc.energy          = float(E);
      out_chunks[ch_idx++] = mc;
      ch_tot = 0; ch_ok = 0; ch_ticks = 0; ch_hid_fire = 0;
      if (!keep_alive_clamp && E <= Real(0)) break;
    }
  }
  g_count_allocs_v24 = false;
  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  *out_num_chunks = ch_idx;
  *out_bytes_per_sec = (sec > 1e-9) ? (double(ticks_done) / sec) : 0.0;
  return 0;
}

int slm24_probe_pv_homeostasis(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_hid_cur_rms, double *out_brain_atp, double *out_active_hid, double *out_g_inh)
{
  if (n_max < SLM24_N_BND || n_max > SLM24_MAX_NODES || (n_max % SLM24_TILE) != 0) return -1;
  std::vector<int8_t>   i8_slab(StreamLMBrainV24::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV24::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV24::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV24::required_u8_count(n_max));
  std::vector<StreamLMBrainV24> br_vec(1);
  StreamLMBrainV24 &br = br_vec[0];
  br.bind_arena(SLM24_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  Real x_ext[SLM24_N_BND];
  Real h_bnd[SLM24_N_BND];
  double sq_sum = 0.0, atp_sum = 0.0, fire_hid_sum = 0.0;
  long long cnt = 0;
  const int T_probe = 96;
  const int T_warm  = 48;
  for (int t = 0; t < T_probe; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm24_encode_cochlea(b, x_ext);
    for (int k = SLM24_N_COCH; k < SLM24_N_BND; ++k) x_ext[k] = Real(0);
    StreamLMStepInfoV24 inf = br.step(x_ext, Real(0), Real(0), Real(100), h_bnd, true, false, false);
    if (t >= T_warm) {
      atp_sum += double(inf.brain_atp);
      fire_hid_sum += double(inf.n_hid_firing);
      for (int i = SLM24_N_BND; i < SLM24_N_BND + n_init_hid && i < n_max; ++i) {
        double ci = double(br.cur[i]);
        sq_sum += ci * ci;
        cnt++;
      }
    }
  }
  const double denom = double(T_probe - T_warm);
  *out_hid_cur_rms = (cnt > 0) ? std::sqrt(sq_sum / double(cnt)) : 0.0;
  *out_brain_atp   = atp_sum / denom;
  *out_active_hid  = fire_hid_sum / denom;
  *out_g_inh       = double(br.g_inh);
  return 0;
}

int slm24_bench_cpu_throughput(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int T, int num_streams, int num_threads,
    const uint8_t *u8_seq,
    double *out_bytes_per_sec,
    double *out_tile_skip_fwd_ratio,
    double *out_tile_skip_plast_ratio,
    double *out_mean_active_presyn_spk)
{
  if (n_max < SLM24_N_BND || n_max > SLM24_MAX_NODES || (n_max % SLM24_TILE) != 0) return -1;
  int nth = (num_threads > 0) ? num_threads : 1;
  const size_t n_i8   = StreamLMBrainV24::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV24::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV24::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV24::required_u8_count(n_max);

  std::vector<std::vector<int8_t>>   i8_arenas(nth, std::vector<int8_t>(n_i8));
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV24>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM24_N_BND, n_max,
                           i8_arenas[tid].data(),
                           real_arenas[tid].data(),
                           u64_arenas[tid].data(),
                           u8_arenas[tid].data());
  }

  long long skip_fwd_tot = 0, tile_tot = 0, presyn_tot = 0;
  long long plast_eval_tot = 0, plast_all_tot = 0;
  auto t0 = std::chrono::steady_clock::now();

  #pragma omp parallel num_threads(nth) reduction(+:skip_fwd_tot,tile_tot,presyn_tot,plast_eval_tot,plast_all_tot)
  {
    int tid = omp_get_thread_num();
    Real x_ext[SLM24_N_BND];
    Real h_bnd[SLM24_N_BND];
    for (int k = SLM24_N_COCH; k < SLM24_N_BND; ++k) x_ext[k] = Real(0);

    #pragma omp for schedule(static)
    for (int s = 0; s < num_streams; ++s) {
      brains[tid].init_birth(dna_raw, hc, hl, n_init_hid, slm24_stream_seed(0x99887766ULL, s));
      for (int t = 0; t < T; ++t) {
        uint8_t u8 = u8_seq[t];
        slm24_encode_cochlea(u8, x_ext);
        int act_in = slm24_action_index_of_byte(u8);
        for (int a = 0; a < SLM24_N_PHON; ++a) {
          x_ext[SLM24_OFF_PHON + a] = (act_in == a) ? Real(1) : Real(0);
        }
        StreamLMStepInfoV24 inf = brains[tid].step(
            x_ext, Real(0), Real(0), Real(100), h_bnd, true, true, false);
        skip_fwd_tot   += inf.tiles_skipped_fwd;
        tile_tot       += inf.tiles_total;
        presyn_tot     += inf.active_presyn_spk;
        plast_eval_tot += inf.plast_edges_eval;
        plast_all_tot  += inf.plast_edges_total;
      }
    }
  }

  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  long long total_ticks = static_cast<long long>(num_streams) * static_cast<long long>(T);
  *out_bytes_per_sec          = (sec > 1e-9) ? (double(total_ticks) / sec) : 0.0;
  *out_tile_skip_fwd_ratio    = (tile_tot > 0) ? (double(skip_fwd_tot) / double(tile_tot)) : 0.0;
  *out_tile_skip_plast_ratio  = (plast_all_tot > 0) ? (1.0 - double(plast_eval_tot) / double(plast_all_tot)) : 1.0;
  *out_mean_active_presyn_spk = (total_ticks > 0) ? (double(presyn_tot) / double(total_ticks)) : 0.0;
  return 0;
}

int slm24_probe_deep_reachability(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_deep_frac, double *out_mean_abs_cur_deep)
{
  if (n_max < SLM24_N_BND || n_max > SLM24_MAX_NODES || (n_max % SLM24_TILE) != 0) return -1;
  std::vector<int8_t>   i8_slab(StreamLMBrainV24::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV24::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV24::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV24::required_u8_count(n_max));
  std::vector<StreamLMBrainV24> br_vec(1);
  StreamLMBrainV24 &br = br_vec[0];
  br.bind_arena(SLM24_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  int cort_alive = 0, cort_deep = 0;
  for (int i = SLM24_N_BND; i < n_max; ++i) {
    if (br.alive[i]) {
      cort_alive++;
      if (!br.sens_rec[i]) cort_deep++;
    }
  }
  *out_deep_frac = (cort_alive > 0) ? (double(cort_deep) / double(cort_alive)) : 0.0;

  Real x_ext[SLM24_N_BND];
  Real h_bnd[SLM24_N_BND];
  double max_tick_mean_cur_deep = 0.0;
  for (int t = 0; t < 10; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm24_encode_cochlea(b, x_ext);
    for (int k = SLM24_N_COCH; k < SLM24_N_BND; ++k) x_ext[k] = Real(0);
    br.step(x_ext, Real(0), Real(0), Real(100), h_bnd, true, false, false);
    double abs_sum = 0.0;
    int cnt = 0;
    for (int i = SLM24_N_BND; i < n_max; ++i) {
      if (br.alive[i] && !br.sens_rec[i]) {
        abs_sum += std::abs(double(br.cur[i]));
        cnt++;
      }
    }
    double m = (cnt > 0) ? (abs_sum / double(cnt)) : 0.0;
    if (m > max_tick_mean_cur_deep) max_tick_mean_cur_deep = m;
  }
  *out_mean_abs_cur_deep = max_tick_mean_cur_deep;
  return 0;
}

// Exam 7: Exact Forked First-Shot Zero-Feedback Paired Critical-Edge Swap (W_A vs W_B vs W_mask vs W_RL4)
// Shared prefix grounds forward bases; forks exact brain state into 4 branches:
//   W_A, W_B, W_mask: strictly 1st-shot zero-feedback (blood_dE == 0.0, blood_E == 0.0)
//   W_RL4: 4 repeated queries per chain WITH live blood_dE feedback (measuring IFT-11A RL-probe gap)
// Also records per-window peak motor synaptic current cur_peak[w][0..7] on W_A and W_B for sub-threshold SNR!
int slm24_eval_exam7_fork_cpu(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t life_seed,
    int T_pre,
    const uint8_t *u8_pre,
    int T_suf, int num_wins_suf,
    const uint8_t *u8_A, const int16_t *wid_A,
    const uint8_t *u8_B, const int16_t *wid_B,
    const uint8_t *u8_M, const int16_t *wid_M,
    int T_rl4, int num_wins_rl4,
    const uint8_t *u8_RL4, const int16_t *wid_RL4, const int8_t *wtgt_RL4,
    int8_t *out_pred_A, int8_t *out_pred_B, int8_t *out_pred_M,
    int8_t *out_pred_RL4,
    float  *out_cur_peak_A,
    float  *out_cur_peak_B,
    float  *out_exam_max_abs_blood_dE)
{
  if (n_max < SLM24_N_BND || n_max > SLM24_MAX_NODES || (n_max % SLM24_TILE) != 0) return -1;
  const size_t n_i8   = StreamLMBrainV24::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV24::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV24::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV24::required_u8_count(n_max);

  std::vector<int8_t>   i8_p(n_i8);
  std::vector<Real>     r_p(n_real);
  std::vector<uint64_t> u64_p(n_u64);
  std::vector<uint8_t>  u8_p(n_u8);
  std::vector<StreamLMBrainV24> br_vec(1);
  StreamLMBrainV24 &br_pre = br_vec[0];
  br_pre.bind_arena(SLM24_N_BND, n_max, i8_p.data(), r_p.data(), u64_p.data(), u8_p.data());

  StreamLMEnergyConfigV24 ecfg = stage_energy_config_v24(3, 1.0f);
  br_pre.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  Real E_pre = ecfg.E_init;
  Real prev_dE_pre = Real(0);
  int prev_spoke_pre = -1;
  Real x_ext[SLM24_N_BND];
  Real h_bnd[SLM24_N_BND];

  auto encode_inputs = [&](uint8_t u8, int prev_spk) {
    uint8_t u8_coch = (u8 == 0 && prev_spk >= 0) ? slm24_action_byte_of_index(prev_spk) : u8;
    slm24_encode_cochlea(u8_coch, x_ext);
    int phon = slm24_action_index_of_byte(u8);
    for (int a = 0; a < SLM24_N_PHON; ++a) x_ext[SLM24_OFF_PHON + a] = (a == phon) ? Real(1) : Real(0);
    for (int s = 0; s < SLM24_N_SPK; ++s)  x_ext[SLM24_OFF_SPK + s]  = Real(0);
    if (prev_spk >= 0) {
      Real ang = Real(0.7853981633974483) * Real(prev_spk);
      x_ext[SLM24_OFF_PROP + 0] = Real(0.35);
      x_ext[SLM24_OFF_PROP + 1] = Real(0.35) * std::cos(ang);
      x_ext[SLM24_OFF_PROP + 2] = Real(0.35) * std::sin(ang);
    } else {
      x_ext[SLM24_OFF_PROP + 0] = Real(0);
      x_ext[SLM24_OFF_PROP + 1] = Real(0);
      x_ext[SLM24_OFF_PROP + 2] = Real(0);
    }
    x_ext[SLM24_IDX_GLOT] = Real(0);
  };

  // Run shared prefix (passive exposition of forward base facts)
  for (int t = 0; t < T_pre; ++t) {
    encode_inputs(u8_pre[t], prev_spoke_pre);
    Real bde = slm24_tanh(prev_dE_pre * Real(0.1));
    Real be  = slm24_clamp((E_pre - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV24 inf = br_pre.step(x_ext, bde, be, E_pre, h_bnd, true, true, false);
    Real glot_gain = Real(1) + h_bnd[SLM24_IDX_GLOT];
    int pred = 0;
    Real best_v = br_pre.cur[SLM24_OFF_PHON] * glot_gain;
    for (int a = 1; a < SLM24_N_PHON; ++a) {
      Real va = br_pre.cur[SLM24_OFF_PHON + a] * glot_gain;
      if (va > best_v) { best_v = va; pred = a; }
    }
    bool spoke = (best_v >= ecfg.speak_th);
    prev_spoke_pre = spoke ? pred : -1;
    Real dE = -ecfg.C_basal - inf.brain_atp - (spoke ? ecfg.C_speak_ATP : Real(0));
    E_pre += dE;
    if (E_pre < Real(25.0)) E_pre = Real(25.0);
    prev_dE_pre = dE;
  }

  Real max_exam_bde = Real(0);

  auto run_zero_fb_branch = [&](const uint8_t *u8_s, const int16_t *wid_s, int8_t *out_pred, float *out_cur_pk) {
    std::vector<int8_t>   i8_b = i8_p;
    std::vector<Real>     r_b  = r_p;
    std::vector<uint64_t> u64_b = u64_p;
    std::vector<uint8_t>  u8_b = u8_p;
    std::vector<StreamLMBrainV24> bv(1);
    StreamLMBrainV24 &br = bv[0];
    br = br_pre;
    br.bind_arena(SLM24_N_BND, n_max, i8_b.data(), r_b.data(), u64_b.data(), u8_b.data());

    for (int w = 0; w < num_wins_suf; ++w) {
      out_pred[w] = int8_t(-1);
      if (out_cur_pk) {
        for (int a = 0; a < SLM24_N_PHON; ++a) out_cur_pk[w * SLM24_N_PHON + a] = -1e9f;
      }
    }
    int prev_spk = prev_spoke_pre;
    for (int t = 0; t < T_suf; ++t) {
      encode_inputs(u8_s[t], prev_spk);
      // STRICT ZERO FEEDBACK during exam suffix: blood_dE == 0.0, blood_E == 0.0!
      Real bde = Real(0);
      if (slm24_abs(bde) > max_exam_bde) max_exam_bde = slm24_abs(bde);
      br.step(x_ext, bde, Real(0), ecfg.E_init, h_bnd, true, true, false);
      Real glot_gain = Real(1) + h_bnd[SLM24_IDX_GLOT];
      int pred = 0;
      Real best_v = br.cur[SLM24_OFF_PHON] * glot_gain;
      int wid = int(wid_s[t]);
      for (int a = 0; a < SLM24_N_PHON; ++a) {
        Real va = br.cur[SLM24_OFF_PHON + a] * glot_gain;
        if (a > 0 && va > best_v) { best_v = va; pred = a; }
        if (out_cur_pk && wid >= 0 && wid < num_wins_suf) {
          float fv = float(va);
          if (fv > out_cur_pk[wid * SLM24_N_PHON + a]) out_cur_pk[wid * SLM24_N_PHON + a] = fv;
        }
      }
      bool spoke = (best_v >= ecfg.speak_th);
      prev_spk = spoke ? pred : -1;
      if (wid >= 0 && wid < num_wins_suf && spoke && out_pred[wid] < 0) {
        out_pred[wid] = int8_t(pred);
      }
    }
  };

  run_zero_fb_branch(u8_A, wid_A, out_pred_A, out_cur_peak_A);
  run_zero_fb_branch(u8_B, wid_B, out_pred_B, out_cur_peak_B);
  run_zero_fb_branch(u8_M, wid_M, out_pred_M, nullptr);

  // Branch 4: W_RL4 (4 repeated queries per chain WITH live blood_dE metabolic feedback)
  {
    std::vector<int8_t>   i8_b = i8_p;
    std::vector<Real>     r_b  = r_p;
    std::vector<uint64_t> u64_b = u64_p;
    std::vector<uint8_t>  u8_b = u8_p;
    std::vector<StreamLMBrainV24> bv(1);
    StreamLMBrainV24 &br = bv[0];
    br = br_pre;
    br.bind_arena(SLM24_N_BND, n_max, i8_b.data(), r_b.data(), u64_b.data(), u8_b.data());

    for (int w = 0; w < num_wins_rl4; ++w) out_pred_RL4[w] = int8_t(-1);
    Real E_rl = E_pre;
    Real pdE_rl = prev_dE_pre;
    int prev_spk = prev_spoke_pre;
    int last_w = -1;
    bool cur_done = false;
    for (int t = 0; t < T_rl4; ++t) {
      int wid = int(wid_RL4[t]);
      if (wid != last_w) {
        cur_done = false;
        last_w = wid;
      }
      encode_inputs(u8_RL4[t], prev_spk);
      Real bde = slm24_tanh(pdE_rl * Real(0.1));
      Real be  = slm24_clamp((E_rl - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
      StreamLMStepInfoV24 inf = br.step(x_ext, bde, be, E_rl, h_bnd, true, true, false);
      Real glot_gain = Real(1) + h_bnd[SLM24_IDX_GLOT];
      int pred = 0;
      Real best_v = br.cur[SLM24_OFF_PHON] * glot_gain;
      for (int a = 1; a < SLM24_N_PHON; ++a) {
        Real va = br.cur[SLM24_OFF_PHON + a] * glot_gain;
        if (va > best_v) { best_v = va; pred = a; }
      }
      bool spoke = (best_v >= ecfg.speak_th);
      prev_spk = spoke ? pred : -1;
      Real R_g = Real(0), R_l = Real(0);
      if (wid >= 0 && wid < num_wins_rl4 && spoke) {
        if (!cur_done) {
          out_pred_RL4[wid] = int8_t(pred);
          if (pred == int(wtgt_RL4[wid])) R_g = ecfg.E_food_2hop;
          else                            R_l = ecfg.E_toxin;
          cur_done = true;
        } else {
          R_l = Real(0.5) * ecfg.E_toxin;
        }
      }
      Real dE = R_g - R_l - ecfg.C_basal - inf.brain_atp - (spoke ? ecfg.C_speak_ATP : Real(0));
      E_rl += dE;
      if (E_rl < Real(25.0)) E_rl = Real(25.0);
      if (E_rl > ecfg.E_cap) E_rl = ecfg.E_cap;
      pdE_rl = dE;
    }
  }

  *out_exam_max_abs_blood_dE = float(max_exam_bde);
  return 0;
}

} // extern "C"
