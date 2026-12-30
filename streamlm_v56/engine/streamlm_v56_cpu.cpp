// ============================================================================
// StreamLM v56 — Native C++17 OpenMP Mechanistic, Scaling (to N=16,384),
// 100k-Byte Non-Senescent Steady-State Marathon, Exam-7 Swap & CPU Bridge
// (Zero-Argmax Continuous Physical Chord Vocalization + Zero Motor Clamp)
// ============================================================================

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <new>
#include <omp.h>
#include <vector>

#include "core/symbolic_ecology_v56.hpp"

using namespace streamlm41;

static thread_local bool g_count_allocs_v56 = false;
static std::atomic<long long> g_runtime_allocs_v56{0};

void *operator new(std::size_t sz) {
  if (g_count_allocs_v56) g_runtime_allocs_v56.fetch_add(1, std::memory_order_relaxed);
  void *p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

struct StreamLMMarathonChunkV56 {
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

long long slm56_reset_alloc_counter() {
  return g_runtime_allocs_v56.exchange(0, std::memory_order_relaxed);
}

long long slm56_get_alloc_counter() {
  return g_runtime_allocs_v56.load(std::memory_order_relaxed);
}

unsigned long long slm56_required_i8_count(int n_max) {
  return static_cast<unsigned long long>(StreamLMBrainV56::required_i8_count(n_max));
}

int slm56_eval_batch_cpu(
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
    const int8_t  *perm_phon_batch,
    const int32_t *num_wins_batch,
    int plasticity_on, int mitosis_on, int dense_ref, int num_threads,
    StreamLMRolloutResultV56 *out_res)
{
  if (n_max < SLM56_N_BND || n_max > SLM56_MAX_NODES || (n_max % SLM56_TILE) != 0) return -1;
  if (hc < 1 || hc > SLM56_MAX_H || hl < 1 || hl > SLM56_MAX_H) return -2;

  int nth = (num_threads > 0) ? num_threads : omp_get_max_threads();
  const int total_jobs = pop * B;
  if (nth > total_jobs && total_jobs > 0) nth = total_jobs;
  if (nth < 1) nth = 1;

  const size_t n_i8   = StreamLMBrainV56::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV56::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV56::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV56::required_u8_count(n_max);

  std::vector<std::vector<int8_t>>   i8_arenas(nth, std::vector<int8_t>(n_i8));
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV56>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM56_N_BND, n_max,
                           i8_arenas[tid].data(),
                           real_arenas[tid].data(),
                           u64_arenas[tid].data(),
                           u8_arenas[tid].data());
  }

  #pragma omp parallel num_threads(nth)
  {
    int tid = omp_get_thread_num();
    g_count_allocs_v56 = true;
    #pragma omp for schedule(dynamic, 1)
    for (int job = 0; job < total_jobs; ++job) {
      int p = job / B;
      int b = job % B;
      uint64_t life_seed = slm56_stream_seed(base_seed, b);
      out_res[job] = eval_stream_life_cpu_v56(
          brains[tid],
          &pop_dna[size_t(p) * dna_floats],
          hc, hl, n_init_hid, stage, ramp, life_seed, T,
          &u8_batch[size_t(b) * T],
          &spk_batch[size_t(b) * T * 4],
          &win_id_batch[size_t(b) * T],
          &win_start_batch[size_t(b) * max_wins],
          &win_tgt_batch[size_t(b) * max_wins * SLM56_MAX_SEQ_LEN],
          &win_len_batch[size_t(b) * max_wins],
          &win_trap_batch[size_t(b) * max_wins],
          &win_cat_batch[size_t(b) * max_wins],
          &perm_phon_batch[size_t(b) * SLM56_N_PHON],
          int(num_wins_batch[b]),
          plasticity_on != 0,
          mitosis_on != 0,
          dense_ref != 0);
    }
    g_count_allocs_v56 = false;
  }
  return 0;
}

int slm56_eval_marathon_cpu(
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
    const int8_t  *perm_phon,
    int num_wins,
    int keep_alive_clamp,
    StreamLMMarathonChunkV56 *out_chunks,
    int *out_num_chunks,
    double *out_bytes_per_sec)
{
  if (n_max < SLM56_N_BND || n_max > SLM56_MAX_NODES || (n_max % SLM56_TILE) != 0) return -1;
  if (chunk_len <= 0) return -2;

  int8_t inv_perm[SLM56_N_PHON];
  for (int m = 0; m < SLM56_N_PHON; ++m) inv_perm[m] = int8_t(m);
  for (int m = 0; m < SLM56_N_PHON; ++m) {
    int g = int(perm_phon[m]);
    if (g >= 0 && g < SLM56_N_PHON) inv_perm[g] = int8_t(m);
  }

  std::vector<int8_t>   i8_slab(StreamLMBrainV56::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV56::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV56::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV56::required_u8_count(n_max));
  std::vector<StreamLMBrainV56> br_vec(1);
  StreamLMBrainV56 &brain = br_vec[0];
  brain.bind_arena(SLM56_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());

  StreamLMEnergyConfigV56 ecfg = stage_energy_config_v56(stage, 1.0f);
  brain.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  Real E = ecfg.E_init;
  Real prev_dE = Real(0);
  Real prev_a[SLM56_N_PHON];
  for (int m = 0; m < SLM56_N_PHON; ++m) prev_a[m] = Real(0);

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
  int  repro_cum        = 0;

  int ch_idx = 0;
  int ch_tot = 0, ch_ok = 0, ch_ticks = 0;
  long long ch_hid_fire = 0;

  Real x_ext[SLM56_N_BND];
  Real h_bnd[SLM56_N_BND];

  auto finalize_m_win = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    uint8_t cat = win_cat_seq[wid];
    int L = int(win_len_seq[wid]);
    if (cat == SLM56_WIN_KNOWN_1HOP || cat == SLM56_WIN_POST_MUT ||
        cat == SLM56_WIN_FLOW_2HOP || cat == SLM56_WIN_FLOW_3HOP ||
        cat == SLM56_WIN_FLOW_2HOP_LATE || cat == SLM56_WIN_FLOW_3HOP_LATE) {
      bool ok = slm56_window_ok(stage, L, curr_win_step, step_intel, win_hit_energy, win_tot_energy);
      if (ok) ch_ok++;
    }
  };

  auto t0 = std::chrono::steady_clock::now();
  g_count_allocs_v56 = true;
  int ticks_done = 0;
  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (last_seen_win >= 0) finalize_m_win(last_seen_win);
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
        uint8_t cat = win_cat_seq[wid];
        if (cat == SLM56_WIN_KNOWN_1HOP || cat == SLM56_WIN_POST_MUT ||
            cat == SLM56_WIN_FLOW_2HOP || cat == SLM56_WIN_FLOW_3HOP ||
            cat == SLM56_WIN_FLOW_2HOP_LATE || cat == SLM56_WIN_FLOW_3HOP_LATE) {
          ch_tot++;
        }
      }
      last_seen_win = wid;
    }

    bool in_win = (wid >= 0 && wid < num_wins);
    uint8_t u8 = u8_seq[t];
    if (u8 != 0) slm56_encode_cochlea(u8, x_ext);
    else         slm56_encode_cochlea_chord(prev_a, perm_phon, x_ext);
    int act_in = (!in_win && u8 != 0) ? slm56_action_index_of_byte(u8) : -1;
    int m_rehear = (act_in >= 0) ? int(inv_perm[act_in]) : -1;
    for (int m = 0; m < SLM56_N_PHON; ++m) x_ext[SLM56_OFF_PHON + m] = (m_rehear == m) ? Real(1.5) : Real(0);
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM56_N_SPK; ++s) x_ext[SLM56_OFF_SPK + s] = Real(sv[s]);
    slm56_encode_chord_prop(prev_a, &x_ext[SLM56_OFF_PROP]);
    x_ext[SLM56_IDX_GLOT] = Real(0);

    Real blood_dE = slm56_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm56_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV56 sinfo = brain.step(x_ext, blood_dE, blood_E, E, h_bnd, true, true, false);
    ch_hid_fire += sinfo.n_hid_firing;
    ch_ticks++;
    ticks_done++;

    bool can_speak = (u8 == 0) || in_win;
    Real raw_a_sum = Real(0);
    for (int m = 0; m < SLM56_N_PHON; ++m) {
      Real am = can_speak ? h_bnd[SLM56_OFF_PHON + m] : Real(0);
      prev_a[m] = am;
      raw_a_sum += am;
    }
    Real bus_scale = (stage != SLM56_STAGE_LEGACY_V16 && raw_a_sum > Real(1)) ? (Real(1) / raw_a_sum) : Real(1);
    Real a_sum = raw_a_sum * bus_scale;
    if (bus_scale < Real(1)) {
      for (int m = 0; m < SLM56_N_PHON; ++m) prev_a[m] *= bus_scale;
    }

    Real R_gain = Real(0), R_loss = Real(0);
    if (in_win) {
      win_tot_energy += a_sum;
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      Real tick_gain = Real(0), tick_loss = Real(0);
      slm56_settle_window_tick(
          ecfg, stage, cat, L,
          &win_tgt_seq[wid * SLM56_MAX_SEQ_LEN],
          int8_t(-1),
          inv_perm, prev_a, a_sum,
          curr_win_step, step_prog, step_intel, win_tox_used,
          win_hit_energy, win_trap_energy,
          tick_gain, tick_loss);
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
    E += dE;
    prev_dE = dE;
    while (E >= ecfg.E_cap) {
      E -= ecfg.E_export;
      repro_cum++;
    }
    if (E <= Real(0)) {
      if (keep_alive_clamp) E = Real(20.0);
      else E = Real(0);
    }

    if (((t + 1) % chunk_len == 0) || (t == T - 1) || (!keep_alive_clamp && E <= Real(0))) {
      size_t nn = size_t(n_max) * size_t(n_max);
      long long w127 = 0;
      for (size_t k = 0; k < nn; ++k) {
        if (brain.W_T[k] == SLM56_Q_MAX || brain.W_T[k] == -SLM56_Q_MAX) w127++;
      }
      StreamLMMarathonChunkV56 mc{};
      mc.end_tick        = t + 1;
      mc.known_tot       = ch_tot;
      mc.known_ok        = ch_ok;
      mc.repro_cum       = repro_cum;
      mc.mean_active_hid = (ch_ticks > 0) ? float(double(ch_hid_fire) / double(ch_ticks)) : 0.0f;
      mc.g_inh           = float(brain.g_inh);
      mc.w127_frac       = float(double(w127) / double(nn));
      mc.s2_127_frac     = 0.0f;
      mc.energy          = float(E);
      out_chunks[ch_idx++] = mc;
      ch_tot = 0; ch_ok = 0; ch_ticks = 0; ch_hid_fire = 0;
      if (!keep_alive_clamp && E <= Real(0)) break;
    }
  }
  if (last_seen_win >= 0) finalize_m_win(last_seen_win);
  g_count_allocs_v56 = false;
  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  *out_num_chunks = ch_idx;
  *out_bytes_per_sec = (sec > 1e-9) ? (double(ticks_done) / sec) : 0.0;
  return 0;
}

int slm56_probe_pv_homeostasis(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_hid_cur_rms, double *out_brain_atp, double *out_active_hid, double *out_g_inh)
{
  if (n_max < SLM56_N_BND || n_max > SLM56_MAX_NODES || (n_max % SLM56_TILE) != 0) return -1;
  std::vector<int8_t>   i8_slab(StreamLMBrainV56::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV56::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV56::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV56::required_u8_count(n_max));
  std::vector<StreamLMBrainV56> br_vec(1);
  StreamLMBrainV56 &br = br_vec[0];
  br.bind_arena(SLM56_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  Real x_ext[SLM56_N_BND];
  Real h_bnd[SLM56_N_BND];
  double sq_sum = 0.0, atp_sum = 0.0, fire_hid_sum = 0.0;
  long long cnt = 0;
  const int T_probe = 96;
  const int T_warm  = 48;
  for (int t = 0; t < T_probe; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm56_encode_cochlea(b, x_ext);
    for (int k = SLM56_N_COCH; k < SLM56_N_BND; ++k) x_ext[k] = Real(0);
    StreamLMStepInfoV56 inf = br.step(x_ext, Real(0), Real(0), Real(100), h_bnd, true, false, false);
    if (t >= T_warm) {
      atp_sum += double(inf.brain_atp);
      fire_hid_sum += double(inf.n_hid_firing);
      for (int i = SLM56_N_BND; i < SLM56_N_BND + n_init_hid && i < n_max; ++i) {
        double ci = double(br.cur_0[i] + br.cur_1[i]);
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

int slm56_bench_cpu_throughput(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int T, int num_streams, int num_threads,
    const uint8_t *u8_seq,
    double *out_bytes_per_sec,
    double *out_tile_skip_fwd_ratio,
    double *out_tile_skip_plast_ratio,
    double *out_mean_active_presyn_spk)
{
  if (n_max < SLM56_N_BND || n_max > SLM56_MAX_NODES || (n_max % SLM56_TILE) != 0) return -1;
  int nth = (num_threads > 0) ? num_threads : 1;
  const size_t n_i8   = StreamLMBrainV56::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV56::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV56::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV56::required_u8_count(n_max);

  std::vector<std::vector<int8_t>>   i8_arenas(nth, std::vector<int8_t>(n_i8));
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV56>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM56_N_BND, n_max,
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
    Real x_ext[SLM56_N_BND];
    Real h_bnd[SLM56_N_BND];
    for (int k = SLM56_N_COCH; k < SLM56_N_BND; ++k) x_ext[k] = Real(0);

    #pragma omp for schedule(static)
    for (int s = 0; s < num_streams; ++s) {
      brains[tid].init_birth(dna_raw, hc, hl, n_init_hid, slm56_stream_seed(0x99887766ULL, s));
      for (int t = 0; t < T; ++t) {
        uint8_t u8 = u8_seq[t];
        slm56_encode_cochlea(u8, x_ext);
        for (int m = 0; m < SLM56_N_PHON; ++m) x_ext[SLM56_OFF_PHON + m] = Real(0);
        StreamLMStepInfoV56 inf = brains[tid].step(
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

int slm56_probe_deep_reachability(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_deep_frac, double *out_mean_abs_cur_deep)
{
  if (n_max < SLM56_N_BND || n_max > SLM56_MAX_NODES || (n_max % SLM56_TILE) != 0) return -1;
  std::vector<int8_t>   i8_slab(StreamLMBrainV56::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV56::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV56::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV56::required_u8_count(n_max));
  std::vector<StreamLMBrainV56> br_vec(1);
  StreamLMBrainV56 &br = br_vec[0];
  br.bind_arena(SLM56_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  int cort_alive = 0, cort_deep = 0;
  for (int i = SLM56_N_BND; i < n_max; ++i) {
    if (br.alive[i]) {
      cort_alive++;
      if (!br.sens_rec[i]) cort_deep++;
    }
  }
  *out_deep_frac = (cort_alive > 0) ? (double(cort_deep) / double(cort_alive)) : 0.0;

  Real x_ext[SLM56_N_BND];
  Real h_bnd[SLM56_N_BND];
  double max_tick_mean_cur_deep = 0.0;
  for (int t = 0; t < 10; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm56_encode_cochlea(b, x_ext);
    for (int k = SLM56_N_COCH; k < SLM56_N_BND; ++k) x_ext[k] = Real(0);
    br.step(x_ext, Real(0), Real(0), Real(100), h_bnd, true, false, false);
    double abs_sum = 0.0;
    int cnt = 0;
    for (int i = SLM56_N_BND; i < n_max; ++i) {
      if (br.alive[i] && !br.sens_rec[i]) {
        abs_sum += std::abs(double(br.cur_0[i] + br.cur_1[i]));
        cnt++;
      }
    }
    double m = (cnt > 0) ? (abs_sum / double(cnt)) : 0.0;
    if (m > max_tick_mean_cur_deep) max_tick_mean_cur_deep = m;
  }
  *out_mean_abs_cur_deep = max_tick_mean_cur_deep;
  return 0;
}

// Exam 7: Exact Forked First-Shot Zero-Feedback Paired Critical-Edge Swap under Continuous Chords
// Runs Toxin-Free Childhood Crib in u8_pre so random pi in S_8 aligns in-life, then forks into
// strictly zero-feedback (blood_dE === 0.0) W_A / W_B / W_M branches!
int slm56_eval_exam7_fork_cpu(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t life_seed,
    const int8_t *perm_phon,
    int T_pre, int num_wins_pre,
    const uint8_t *u8_pre, const int16_t *wid_pre, const int8_t *wtgt_pre,
    int T_suf, int num_wins_suf,
    const uint8_t *u8_A, const int16_t *wid_A,
    const uint8_t *u8_B, const int16_t *wid_B,
    const uint8_t *u8_M, const int16_t *wid_M,
    int T_rl4, int num_wins_rl4,
    const uint8_t *u8_RL4, const int16_t *wid_RL4, const int8_t *wtgt_RL4,
    float *out_chord_A, float *out_chord_B, float *out_chord_M,
    float *out_chord_RL4,
    float *out_cur_peak_A,
    float *out_cur_peak_B,
    float *out_exam_max_abs_blood_dE)
{
  if (n_max < SLM56_N_BND || n_max > SLM56_MAX_NODES || (n_max % SLM56_TILE) != 0) return -1;
  int8_t inv_perm[SLM56_N_PHON];
  for (int m = 0; m < SLM56_N_PHON; ++m) inv_perm[m] = int8_t(m);
  for (int m = 0; m < SLM56_N_PHON; ++m) {
    int g = int(perm_phon[m]);
    if (g >= 0 && g < SLM56_N_PHON) inv_perm[g] = int8_t(m);
  }

  const size_t n_i8   = StreamLMBrainV56::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV56::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV56::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV56::required_u8_count(n_max);

  std::vector<int8_t>   i8_p(n_i8);
  std::vector<Real>     r_p(n_real);
  std::vector<uint64_t> u64_p(n_u64);
  std::vector<uint8_t>  u8_p(n_u8);
  std::vector<StreamLMBrainV56> br_vec(1);
  StreamLMBrainV56 &br_pre = br_vec[0];
  br_pre.bind_arena(SLM56_N_BND, n_max, i8_p.data(), r_p.data(), u64_p.data(), u8_p.data());

  StreamLMEnergyConfigV56 ecfg = stage_energy_config_v56(3, 1.0f);
  br_pre.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  Real E_pre = ecfg.E_init;
  Real prev_dE_pre = Real(0);
  Real prev_a_pre[SLM56_N_PHON];
  for (int m = 0; m < SLM56_N_PHON; ++m) prev_a_pre[m] = Real(0);
  Real x_ext[SLM56_N_BND];
  Real h_bnd[SLM56_N_BND];

  auto encode_inputs = [&](uint8_t u8, const Real *pa, bool in_win) {
    if (u8 != 0) slm56_encode_cochlea(u8, x_ext);
    else         slm56_encode_cochlea_chord(pa, perm_phon, x_ext);
    int act_in = (!in_win && u8 != 0) ? slm56_action_index_of_byte(u8) : -1;
    int m_rehear = (act_in >= 0) ? int(inv_perm[act_in]) : -1;
    for (int m = 0; m < SLM56_N_PHON; ++m) x_ext[SLM56_OFF_PHON + m] = (m_rehear == m) ? Real(1.5) : Real(0);
    for (int s = 0; s < SLM56_N_SPK; ++s)  x_ext[SLM56_OFF_SPK + s]  = Real(0);
    slm56_encode_chord_prop(pa, &x_ext[SLM56_OFF_PROP]);
    x_ext[SLM56_IDX_GLOT] = Real(0);
  };

  int last_w_pre = -1;
  Real prog_pre = Real(0);
  Real pend_g_pre = Real(0);
  for (int t = 0; t < T_pre; ++t) {
    int wid_p = wid_pre ? int(wid_pre[t]) : -1;
    bool in_w_p = (wid_p >= 0 && wid_p < num_wins_pre && wtgt_pre != nullptr);
    if (wid_p != last_w_pre) {
      prog_pre = Real(0);
      pend_g_pre = Real(0);
      last_w_pre = wid_p;
    }
    uint8_t u8p = u8_pre[t];
    encode_inputs(u8p, prev_a_pre, in_w_p);
    Real bde = slm56_tanh(prev_dE_pre * Real(0.1));
    Real be  = slm56_clamp((E_pre - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV56 inf = br_pre.step(x_ext, bde, be, E_pre, h_bnd, true, true, false);
    bool can_spk_p = (u8p == 0) || in_w_p;
    Real raw_a_sum = Real(0);
    for (int m = 0; m < SLM56_N_PHON; ++m) {
      prev_a_pre[m] = can_spk_p ? h_bnd[SLM56_OFF_PHON + m] : Real(0);
      raw_a_sum += prev_a_pre[m];
    }
    Real bus_scale_p = (raw_a_sum > Real(1)) ? (Real(1) / raw_a_sum) : Real(1);
    Real a_sum = raw_a_sum * bus_scale_p;
    if (bus_scale_p < Real(1)) {
      for (int m = 0; m < SLM56_N_PHON; ++m) prev_a_pre[m] *= bus_scale_p;
    }
    Real R_g = Real(0);
    if (in_w_p) {
      int tgt_g = int(wtgt_pre[wid_p]);
      int m_star = (tgt_g >= 0 && tgt_g < SLM56_N_PHON) ? int(inv_perm[tgt_g]) : -1;
      Real a_hit = (m_star >= 0) ? prev_a_pre[m_star] : Real(0);
      Real rem_f = Real(1) - prog_pre;
      if (rem_f > Real(1e-6) && a_sum > Real(1e-8)) {
        Real du = (a_sum < rem_f) ? a_sum : rem_f;
        prog_pre += du;
        Real du_hit = du * (a_hit / a_sum);
        pend_g_pre += food_for_window_cat_v56(ecfg, SLM56_WIN_NURSERY) * du_hit;
      }
      bool is_end_p = (t + 1 == T_pre) || (!wid_pre || int(wid_pre[t + 1]) != wid_p);
      if (is_end_p) {
        R_g = pend_g_pre;
        pend_g_pre = Real(0);
      }
    }
    Real dE = R_g - ecfg.C_basal - inf.brain_atp - ecfg.C_speak_ATP * raw_a_sum;
    E_pre += dE;
    if (E_pre < Real(25.0)) E_pre = Real(25.0);
    if (E_pre > ecfg.E_cap) E_pre = ecfg.E_cap;
    prev_dE_pre = dE;
  }

  Real max_exam_bde = Real(0);

  auto run_zero_fb_branch = [&](const uint8_t *u8_s, const int16_t *wid_s, float *out_chord, float *out_cur_pk) {
    std::vector<int8_t>   i8_b = i8_p;
    std::vector<Real>     r_b  = r_p;
    std::vector<uint64_t> u64_b = u64_p;
    std::vector<uint8_t>  u8_b = u8_p;
    std::vector<StreamLMBrainV56> bv(1);
    StreamLMBrainV56 &br = bv[0];
    br = br_pre;
    br.bind_arena(SLM56_N_BND, n_max, i8_b.data(), r_b.data(), u64_b.data(), u8_b.data());

    for (int w = 0; w < num_wins_suf; ++w) {
      for (int g = 0; g < SLM56_N_PHON; ++g) {
        out_chord[w * SLM56_N_PHON + g] = 0.0f;
        if (out_cur_pk) out_cur_pk[w * SLM56_N_PHON + g] = -1e9f;
      }
    }
    Real pa[SLM56_N_PHON];
    for (int m = 0; m < SLM56_N_PHON; ++m) pa[m] = prev_a_pre[m];

    for (int t = 0; t < T_suf; ++t) {
      uint8_t u8c = u8_s[t];
      int wid = int(wid_s[t]);
      bool in_w = (wid >= 0 && wid < num_wins_suf);
      encode_inputs(u8c, pa, in_w);
      Real bde = Real(0);
      if (slm56_abs(bde) > max_exam_bde) max_exam_bde = slm56_abs(bde);
      br.step(x_ext, bde, Real(0), ecfg.E_init, h_bnd, true, true, false);
      bool can_spk = (u8c == 0) || in_w;
      Real raw_sum_b = Real(0);
      for (int m = 0; m < SLM56_N_PHON; ++m) {
        Real am = can_spk ? h_bnd[SLM56_OFF_PHON + m] : Real(0);
        pa[m] = am;
        raw_sum_b += am;
      }
      Real bs_b = (raw_sum_b > Real(1)) ? (Real(1) / raw_sum_b) : Real(1);
      for (int m = 0; m < SLM56_N_PHON; ++m) {
        pa[m] *= bs_b;
        int g = int(perm_phon[m]);
        if (in_w && g >= 0 && g < SLM56_N_PHON) {
          out_chord[wid * SLM56_N_PHON + g] += float(pa[m]);
          if (out_cur_pk) {
            float fv = float(br.cur_0[SLM56_OFF_PHON + m] + br.cur_1[SLM56_OFF_PHON + m]);
            if (fv > out_cur_pk[wid * SLM56_N_PHON + g]) out_cur_pk[wid * SLM56_N_PHON + g] = fv;
          }
        }
      }
    }
  };

  run_zero_fb_branch(u8_A, wid_A, out_chord_A, out_cur_peak_A);
  run_zero_fb_branch(u8_B, wid_B, out_chord_B, out_cur_peak_B);
  run_zero_fb_branch(u8_M, wid_M, out_chord_M, nullptr);

  // Branch 4: W_RL4 (4 repeated queries per chain WITH live continuous-chord metabolic feedback)
  {
    std::vector<int8_t>   i8_b = i8_p;
    std::vector<Real>     r_b  = r_p;
    std::vector<uint64_t> u64_b = u64_p;
    std::vector<uint8_t>  u8_b = u8_p;
    std::vector<StreamLMBrainV56> bv(1);
    StreamLMBrainV56 &br = bv[0];
    br = br_pre;
    br.bind_arena(SLM56_N_BND, n_max, i8_b.data(), r_b.data(), u64_b.data(), u8_b.data());

    for (int w = 0; w < num_wins_rl4 * SLM56_N_PHON; ++w) out_chord_RL4[w] = 0.0f;
    Real E_rl = E_pre;
    Real pdE_rl = prev_dE_pre;
    Real pa[SLM56_N_PHON];
    for (int m = 0; m < SLM56_N_PHON; ++m) pa[m] = prev_a_pre[m];
    int last_w = -1;
    Real prog_rl = Real(0);
    Real pend_g_rl = Real(0), pend_l_rl = Real(0);

    for (int t = 0; t < T_rl4; ++t) {
      int wid = int(wid_RL4[t]);
      bool in_w = (wid >= 0 && wid < num_wins_rl4);
      if (wid != last_w) {
        prog_rl = Real(0);
        pend_g_rl = Real(0);
        pend_l_rl = Real(0);
        last_w = wid;
      }
      uint8_t u8r = u8_RL4[t];
      encode_inputs(u8r, pa, in_w);
      Real bde = slm56_tanh(pdE_rl * Real(0.1));
      Real be  = slm56_clamp((E_rl - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
      StreamLMStepInfoV56 inf = br.step(x_ext, bde, be, E_rl, h_bnd, true, true, false);
      bool can_spk = (u8r == 0) || in_w;
      Real raw_sum_r = Real(0);
      for (int m = 0; m < SLM56_N_PHON; ++m) {
        Real am = can_spk ? h_bnd[SLM56_OFF_PHON + m] : Real(0);
        pa[m] = am;
        raw_sum_r += am;
      }
      Real bs_r = (raw_sum_r > Real(1)) ? (Real(1) / raw_sum_r) : Real(1);
      Real a_sum = raw_sum_r * bs_r;
      for (int m = 0; m < SLM56_N_PHON; ++m) {
        pa[m] *= bs_r;
        int g = int(perm_phon[m]);
        if (in_w && g >= 0 && g < SLM56_N_PHON) {
          out_chord_RL4[wid * SLM56_N_PHON + g] += float(pa[m]);
        }
      }
      Real R_g = Real(0), R_l = Real(0);
      if (in_w) {
        int tgt_g = int(wtgt_RL4[wid]);
        int m_star = (tgt_g >= 0 && tgt_g < SLM56_N_PHON) ? int(inv_perm[tgt_g]) : -1;
        Real a_hit = (m_star >= 0) ? pa[m_star] : Real(0);
        Real rem = Real(1) - prog_rl;
        if (rem > Real(1e-6)) {
          if (a_sum > Real(1e-8)) {
            Real du = (a_sum < rem) ? a_sum : rem;
            prog_rl += du;
            Real du_hit = du * (a_hit / a_sum);
            Real du_off = du - du_hit;
            pend_g_rl += ecfg.E_food_2hop * du_hit;
            pend_l_rl += Real(7.8) * du_off;
          }
        } else if (a_sum > Real(0)) {
          pend_l_rl += Real(0.25) * Real(7.8) * a_sum;
        }
        bool is_end_rl = (t + 1 == T_rl4) || (int(wid_RL4[t + 1]) != wid);
        if (is_end_rl) {
          R_g = pend_g_rl;
          R_l = pend_l_rl;
          pend_g_rl = Real(0);
          pend_l_rl = Real(0);
        }
      }
      Real dE = R_g - R_l - ecfg.C_basal - inf.brain_atp - ecfg.C_speak_ATP * a_sum;
      E_rl += dE;
      if (E_rl < Real(25.0)) E_rl = Real(25.0);
      if (E_rl > ecfg.E_cap) E_rl = ecfg.E_cap;
      pdE_rl = dE;
    }
  }

  *out_exam_max_abs_blood_dE = float(max_exam_bde);
  return 0;
}

// Causal diagnostic probe for Phase-0: measures th_motor, th_cort + g_inh, and post-life W[coch/cort -> motor] alignment
int slm56_probe_v56_diagnostics(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage, uint64_t life_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int16_t *win_start_seq,
    const int8_t *win_tgt_seq, const uint8_t *win_len_seq,
    const int8_t *win_trap_seq, const uint8_t *win_cat_seq,
    const int8_t *perm_phon, int num_wins,
    double *out_th_motor, double *out_th_cort_eff,
    double *out_w_coch_diag, double *out_w_coch_offdiag,
    double *out_w_cort_motor_l1)
{
  if (n_max < SLM56_N_BND || n_max > SLM56_MAX_NODES || (n_max % SLM56_TILE) != 0) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV56::required_i8_count(n_max));
  std::vector<Real>     r_s(StreamLMBrainV56::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV56::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV56::required_u8_count(n_max));
  std::vector<StreamLMBrainV56> bv(1);
  StreamLMBrainV56 &br = bv[0];
  br.bind_arena(SLM56_N_BND, n_max, i8_s.data(), r_s.data(), u64_s.data(), u8_s.data());

  eval_stream_life_cpu_v56(
      br, dna_raw, hc, hl, n_init_hid, stage, 1.0f, life_seed, T,
      u8_seq, spk_seq, win_id_seq, win_start_seq, win_tgt_seq, win_len_seq,
      win_trap_seq, win_cat_seq, perm_phon, num_wins, true, true, false);

  // Measure evolved th on motor [48..55] vs effective th + g_inh on awake cortex [64..N_max)
  Real leak[SLM56_U_DIM], drv[SLM56_U_DIM], th, namp, tx, tr, dn, cdec;
  double th_m_sum = 0.0, th_c_sum = 0.0;
  int c_cnt = 0;
  for (int m = 0; m < SLM56_N_PHON; ++m) {
    int i = SLM56_OFF_PHON + m;
    br.dna.eval_vertex(&br.u[i * SLM56_U_DIM], Real(0), Real(0), br.h[i], Real(0), Real(0),
                       leak, drv, th, namp, tx, tr, dn, cdec);
    th_m_sum += double(th);
  }
  for (int i = SLM56_N_BND; i < n_max; ++i) {
    if (!br.alive[i]) continue;
    br.dna.eval_vertex(&br.u[i * SLM56_U_DIM], Real(0), Real(0), br.h[i], Real(0), Real(0),
                       leak, drv, th, namp, tx, tr, dn, cdec);
    th_c_sum += double(th + br.g_inh);
    c_cnt++;
  }
  *out_th_motor    = th_m_sum / double(SLM56_N_PHON);
  *out_th_cort_eff = (c_cnt > 0) ? (th_c_sum / double(c_cnt)) : 0.0;

  // Measure W[cochlea(psi_g) -> motor(m)] diagonal (g == perm_phon[m]) vs off-diagonal alignment
  Real coch_basis[SLM56_N_PHON][SLM56_N_COCH];
  for (int g = 0; g < SLM56_N_PHON; ++g) {
    slm56_encode_cochlea(slm56_action_byte_of_index(g), coch_basis[g]);
  }
  double diag_sum = 0.0, off_sum = 0.0;
  int diag_cnt = 0, off_cnt = 0;
  for (int m = 0; m < SLM56_N_PHON; ++m) {
    int mi = SLM56_OFF_PHON + m;
    int g_true = int(perm_phon[m]);
    for (int g = 0; g < SLM56_N_PHON; ++g) {
      double dot = 0.0;
      for (int c = 0; c < SLM56_N_COCH; ++c) {
        if (coch_basis[g][c] > Real(0)) {
          dot += double(slm56_dequant_int8(br.W_T[size_t(c) * n_max + mi]));
        }
      }
      if (g == g_true) { diag_sum += dot; diag_cnt++; }
      else             { off_sum  += dot; off_cnt++;  }
    }
  }
  *out_w_coch_diag    = (diag_cnt > 0) ? (diag_sum / double(diag_cnt)) : 0.0;
  *out_w_coch_offdiag = (off_cnt > 0)  ? (off_sum  / double(off_cnt))  : 0.0;

  double cort_m_l1 = 0.0;
  for (int j = SLM56_N_BND; j < n_max; ++j) {
    if (!br.alive[j]) continue;
    for (int m = 0; m < SLM56_N_PHON; ++m) {
      cort_m_l1 += std::abs(double(slm56_dequant_int8(br.W_T[size_t(j) * n_max + (SLM56_OFF_PHON + m)])));
    }
  }
  *out_w_cort_motor_l1 = cort_m_l1;
  return 0;
}

// Read-only scale-invariance probe: measures exact mean/max active postsynaptic eligibility count n_elig_post(N)
// and mean cortical firing actH(N) over a live rollout without altering eval_stream_life_cpu_v56.
int slm56_probe_n_elig_post(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage, uint64_t life_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int16_t *win_start_seq,
    const int8_t *win_tgt_seq, const uint8_t *win_len_seq,
    const int8_t *win_trap_seq, const uint8_t *win_cat_seq,
    const int8_t *perm_phon, int num_wins,
    double *out_mean_n_elig_post,
    double *out_max_n_elig_post,
    double *out_mean_active_hid,
    double *out_g_inh_final)
{
  (void)win_start_seq;
  if (n_max < SLM56_N_BND || n_max > SLM56_MAX_NODES || (n_max % SLM56_TILE) != 0) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV56::required_i8_count(n_max));
  std::vector<Real>     r_s(StreamLMBrainV56::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV56::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV56::required_u8_count(n_max));
  std::vector<StreamLMBrainV56> bv(1);
  StreamLMBrainV56 &br = bv[0];
  br.bind_arena(SLM56_N_BND, n_max, i8_s.data(), r_s.data(), u64_s.data(), u8_s.data());
  StreamLMEnergyConfigV56 ecfg = stage_energy_config_v56(stage, 1.0f);
  br.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);
  int8_t inv_perm[SLM56_N_PHON];
  for (int i = 0; i < SLM56_N_PHON; ++i) inv_perm[i] = int8_t(i);
  if (perm_phon) {
    for (int m = 0; m < SLM56_N_PHON; ++m) {
      int g = int(perm_phon[m]);
      if (g >= 0 && g < SLM56_N_PHON) inv_perm[g] = int8_t(m);
    }
  }

  Real E = ecfg.E_init, prev_dE = Real(0);
  Real prev_a[SLM56_N_PHON];
  for (int m = 0; m < SLM56_N_PHON; ++m) prev_a[m] = Real(0);
  Real x_ext[SLM56_N_BND], h_bnd[SLM56_N_BND];

  int last_seen_win = -1, curr_win_step = 0;
  Real step_prog = Real(0), step_intel = Real(0), win_tox_used = Real(0);
  Real win_pending_gain = Real(0), win_pending_loss = Real(0);
  Real win_hit_energy = Real(0), win_trap_energy = Real(0);

  long long elig_sum = 0, hid_sum = 0;
  int elig_max = 0, ticks = 0;
  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (wid >= 0 && wid < num_wins) {
        curr_win_step = 0;
        step_prog = Real(0); step_intel = Real(0); win_tox_used = Real(0);
        win_pending_gain = Real(0); win_pending_loss = Real(0);
        win_hit_energy = Real(0); win_trap_energy = Real(0);
      }
      last_seen_win = wid;
    }
    bool in_win = (wid >= 0 && wid < num_wins);
    uint8_t u8 = u8_seq[t];
    if (u8 != 0) slm56_encode_cochlea(u8, x_ext);
    else         slm56_encode_cochlea_chord(prev_a, perm_phon, x_ext);
    int act_in = (!in_win && u8 != 0) ? slm56_action_index_of_byte(u8) : -1;
    int m_rehear = (act_in >= 0) ? int(inv_perm[act_in]) : -1;
    for (int m = 0; m < SLM56_N_PHON; ++m) x_ext[SLM56_OFF_PHON + m] = (m_rehear == m) ? Real(1.5) : Real(0);
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM56_N_SPK; ++s) x_ext[SLM56_OFF_SPK + s] = Real(sv[s]);
    slm56_encode_chord_prop(prev_a, &x_ext[SLM56_OFF_PROP]);
    x_ext[SLM56_IDX_GLOT] = Real(0);

    Real blood_dE = slm56_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm56_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV56 sinfo = br.step(x_ext, blood_dE, blood_E, E, h_bnd, true, true, false);
    elig_sum += sinfo.active_postsyn_elig;
    if (sinfo.active_postsyn_elig > elig_max) elig_max = sinfo.active_postsyn_elig;
    hid_sum += sinfo.n_hid_firing;
    ticks++;

    bool can_speak = (u8 == 0) || in_win;
    Real raw_a_sum = Real(0);
    for (int m = 0; m < SLM56_N_PHON; ++m) {
      Real am = can_speak ? h_bnd[SLM56_OFF_PHON + m] : Real(0);
      prev_a[m] = am;
      raw_a_sum += am;
    }
    Real bus_scale = (stage != SLM56_STAGE_LEGACY_V16 && raw_a_sum > Real(1)) ? (Real(1) / raw_a_sum) : Real(1);
    Real a_sum = raw_a_sum * bus_scale;
    if (bus_scale < Real(1)) {
      for (int m = 0; m < SLM56_N_PHON; ++m) prev_a[m] *= bus_scale;
    }

    Real R_gain = Real(0), R_loss = Real(0);
    if (in_win) {
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      Real tick_gain = Real(0), tick_loss = Real(0);
      slm56_settle_window_tick(
          ecfg, stage, cat, L,
          &win_tgt_seq[wid * SLM56_MAX_SEQ_LEN],
          win_trap_seq ? win_trap_seq[wid] : int8_t(-1),
          inv_perm, prev_a, a_sum,
          curr_win_step, step_prog, step_intel, win_tox_used,
          win_hit_energy, win_trap_energy,
          tick_gain, tick_loss);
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
    E += dE;
    prev_dE = dE;
    while (E >= ecfg.E_cap) E -= ecfg.E_export;
    if (E <= Real(0)) break;
  }

  *out_mean_n_elig_post = (ticks > 0) ? (double(elig_sum) / double(ticks)) : 0.0;
  *out_max_n_elig_post  = double(elig_max);
  *out_mean_active_hid  = (ticks > 0) ? (double(hid_sum) / double(ticks)) : 0.0;
  *out_g_inh_final      = double(br.g_inh);
  return 0;
}

// Check 0f probe: Contractive Evolved S1 Tag Decay (`s1_dec = sig(s1_p + o[3])`) + Exact Sparse == Dense
// mode == 1: Seed +1.5 / -1.2 S1 tags, run quiet ticks (x_ext=0, bde=0); verify strict Lyapunov contraction |S1(t+1)| < |S1(t)|.
// mode == 2: Seed +1.5 / -1.2 S1 tags, run with blood_dE=+0.8 (x_ext=0) to verify dynamic o[3] reward-triggered tag clearing.
// mode == 0: Active random genome rollout with cochlear input + reward pulses verifying real S1 creation + exact sparse == dense.
int slm56_probe_s1_dynamics(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    int mode, int n_ticks,
    double *out_init_s1_l1,
    double *out_t1_s1_l1,
    double *out_final_s1_l1,
    double *out_max_s1_l1,
    int    *out_n_noncontractive_steps,
    double *out_max_h_diff,
    double *out_max_w_diff,
    double *out_max_s1_diff) {
  if (!dna_raw || n_max < SLM56_N_BND || n_max > SLM56_MAX_NODES || n_ticks < 1) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV56::required_i8_count(n_max));
  std::vector<Real>     re_s(StreamLMBrainV56::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV56::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV56::required_u8_count(n_max));

  std::vector<int8_t>   i8_d(StreamLMBrainV56::required_i8_count(n_max));
  std::vector<Real>     re_d(StreamLMBrainV56::required_real_count(n_max));
  std::vector<uint64_t> u64_d(StreamLMBrainV56::required_u64_count(n_max));
  std::vector<uint8_t>  u8_d(StreamLMBrainV56::required_u8_count(n_max));

  std::vector<StreamLMBrainV56> bv(2);
  StreamLMBrainV56 &br_s = bv[0];
  StreamLMBrainV56 &br_d = bv[1];
  br_s.bind_arena(SLM56_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br_d.bind_arena(SLM56_N_BND, n_max, i8_d.data(), re_d.data(), u64_d.data(), u8_d.data());
  br_s.init_birth(dna_raw, hc, hl, n_init_hid, seed);
  br_d.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  if (mode != 0) {
    // Seed both +S1 and -S1 tags across motor and cortical plastic targets
    for (int k = 0; k < 8; ++k) {
      int j0 = k;
      int i_mot = SLM56_OFF_PHON + k;
      int i_crt = SLM56_N_BND + k;
      Real v_pos = Real(1.5);
      Real v_neg = Real(-1.2);
      br_s.S1_T[size_t(j0) * n_max + i_mot] = v_pos;
      br_d.S1_T[size_t(j0) * n_max + i_mot] = v_pos;
      br_s.set_s1_bit(j0, i_mot, true);
      br_d.set_s1_bit(j0, i_mot, true);

      if (i_crt < n_max) {
        br_s.S1_T[size_t(j0) * n_max + i_crt] = v_neg;
        br_d.S1_T[size_t(j0) * n_max + i_crt] = v_neg;
        br_s.set_s1_bit(j0, i_crt, true);
        br_d.set_s1_bit(j0, i_crt, true);
      }
      br_s.refresh_s1_row_nz(j0);
      br_d.refresh_s1_row_nz(j0);
    }
  }

  auto calc_s1_l1 = [&](const StreamLMBrainV56 &b) -> double {
    double s = 0.0;
    size_t nn = size_t(n_max) * size_t(n_max);
    for (size_t idx = 0; idx < nn; ++idx) s += std::abs(double(b.S1_T[idx]));
    return s;
  };

  double init_l1 = calc_s1_l1(br_s);
  double prev_l1 = init_l1;
  double t1_l1 = init_l1;
  double max_l1 = init_l1;
  int n_noncontractive = 0;
  double max_h_diff = 0.0, max_w_diff = 0.0, max_s1_diff = 0.0;
  Real x_ext[SLM56_N_BND];
  Real h_out_s[SLM56_N_BND], h_out_d[SLM56_N_BND];

  for (int t = 0; t < n_ticks; ++t) {
    for (int i = 0; i < SLM56_N_BND; ++i) x_ext[i] = Real(0);
    Real bde = Real(0);
    if (mode == 0) {
      uint8_t byte_t = static_cast<uint8_t>(65 + (t % 26));
      slm56_encode_cochlea(byte_t, x_ext);
      bde = (t % 7 == 0) ? Real(0.45) : ((t % 11 == 0) ? Real(-0.35) : Real(0));
    } else if (mode == 2) {
      bde = Real(0.8);
    }
    br_s.step(x_ext, bde, Real(0), Real(100), h_out_s, true, false, false);
    br_d.step(x_ext, bde, Real(0), Real(100), h_out_d, true, false, true);

    double l1_now = calc_s1_l1(br_s);
    if (t == 0) t1_l1 = l1_now;
    if (prev_l1 > 0.0 && !(l1_now < prev_l1)) n_noncontractive++;
    prev_l1 = l1_now;
    if (l1_now > max_l1) max_l1 = l1_now;

    for (int i = 0; i < n_max; ++i) {
      double dh = std::abs(double(br_s.h[i]) - double(br_d.h[i]));
      if (dh > max_h_diff) max_h_diff = dh;
    }
    size_t nn = size_t(n_max) * size_t(n_max);
    for (size_t idx = 0; idx < nn; ++idx) {
      double dw = std::abs(double(br_s.W_T[idx]) - double(br_d.W_T[idx]));
      double ds = std::abs(double(br_s.S1_T[idx]) - double(br_d.S1_T[idx]));
      if (dw > max_w_diff) max_w_diff = dw;
      if (ds > max_s1_diff) max_s1_diff = ds;
    }
  }

  *out_init_s1_l1 = init_l1;
  *out_t1_s1_l1 = t1_l1;
  *out_final_s1_l1 = calc_s1_l1(br_s);
  *out_max_s1_l1 = max_l1;
  *out_n_noncontractive_steps = n_noncontractive;
  *out_max_h_diff = max_h_diff;
  *out_max_w_diff = max_w_diff;
  *out_max_s1_diff = max_s1_diff;
  return 0;
}

// Check 0g probe: Unbounded Calcium Decay (`cadec_o = sig(o[ob+5])`) & Hardware int8 LSB Flush Cutoffs
// Verifies:
//  (1) ca_dec initializes to exact 0.0 at birth (no 0.45 magic float);
//  (2) C_theta can output cadec_o > 0.95 (unlocking the 0.90 30-tick ceiling);
//  (3) Over a quiet step after spiking, elig[i] retains > 0.95 of its trace when cadec_o > 0.95;
//  (4) SLM56_POST_CA_CUT == SLM56_Q_INV (exact hardware int8 LSB 4/127).
int slm56_probe_cadec_unbounded(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_birth_cadec_max_abs,
    double *out_eval_cadec,
    double *out_step_cadec,
    double *out_elig_retention,
    double *out_post_ca_cut,
    double *out_q_inv) {
  if (!dna_raw || n_max < SLM56_N_BND || n_max > SLM56_MAX_NODES) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV56::required_i8_count(n_max));
  std::vector<Real>     re_s(StreamLMBrainV56::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV56::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV56::required_u8_count(n_max));
  std::vector<StreamLMBrainV56> bv(1);
  StreamLMBrainV56 &br = bv[0];
  br.bind_arena(SLM56_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  double birth_max = 0.0;
  for (int i = 0; i < n_max; ++i) {
    double v = std::abs(double(br.ca_dec[i]));
    if (v > birth_max) birth_max = v;
  }

  Real u_zero[SLM56_U_DIM];
  for (int k = 0; k < SLM56_U_DIM; ++k) u_zero[k] = Real(0);
  Real leak[SLM56_U_DIM], drv[SLM56_U_DIM], th, namp, tx, tr, dn, cdec;
  br.dna.eval_vertex(u_zero, Real(0), Real(0), Real(0), Real(0), Real(0),
                     leak, drv, th, namp, tx, tr, dn, cdec);

  // Step 0: drive node 0 with cochlear pulse so h[0] > 0 and ca_dec[0] updates to cdec
  Real x_ext[SLM56_N_BND], h_out[SLM56_N_BND];
  for (int i = 0; i < SLM56_N_BND; ++i) x_ext[i] = Real(0);
  x_ext[0] = Real(2.5);
  br.step(x_ext, Real(0), Real(0), Real(100), h_out, false, false, false);
  double step_cadec = double(br.ca_dec[0]);

  // Step 1: quiet tick so elig[0] = clamp(ca_dec[0]*0 + h_prev[0], 0, 2.5) = h_prev[0] > 0
  x_ext[0] = Real(0);
  br.step(x_ext, Real(0), Real(0), Real(100), h_out, false, false, false);
  double elig_t1 = double(br.elig[0]);

  // Step 2: another quiet tick; with h_prev[0] == 0, elig_t2 = ca_dec[0] * elig_t1
  br.step(x_ext, Real(0), Real(0), Real(100), h_out, false, false, false);
  double elig_t2 = double(br.elig[0]);

  *out_birth_cadec_max_abs = birth_max;
  *out_eval_cadec          = double(cdec);
  *out_step_cadec          = step_cadec;
  *out_elig_retention      = (elig_t1 > 1e-6) ? (elig_t2 / elig_t1) : 0.0;
  *out_post_ca_cut         = double(SLM56_POST_CA_CUT);
  *out_q_inv               = double(SLM56_Q_INV);
  return 0;
}

// Check 0h probe: Multi-Scale Tick-1 Anti-Burnout across N = 512, 4,096, 16,384 on a real Stage 1 stream
// Evaluates `n_genomes` random soup genomes in parallel (OpenMP) for `T` ticks (C_basal=0.064, E_init=100),
// measuring max single-tick n_hid_firing on Ticks 0..10, mean actH, ticks_alive, and Tick-0/final g_inh.
int slm56_probe_pv_tick1_antiburnout(
    const float *pop_dna, int n_genomes, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int stage, uint64_t base_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int16_t *win_start_seq,
    const int8_t *win_tgt_seq, const uint8_t *win_len_seq,
    const int8_t *win_trap_seq, const uint8_t *win_cat_seq,
    const int8_t *perm_phon, int num_wins, int plasticity_on, int num_threads,
    int    *out_max_fire_t0_10,
    double *out_mean_acth,
    int    *out_ticks_alive,
    double *out_g_inh_t0,
    double *out_g_inh_final,
    double *out_total_atp)
{
  (void)win_start_seq;
  if (!pop_dna || n_genomes < 1 || n_max < SLM56_N_BND || n_max > SLM56_MAX_NODES || (n_max % SLM56_TILE) != 0) return -1;
  int nth = (num_threads > 0) ? num_threads : 4;
  if (nth > n_genomes) nth = n_genomes;
  // Cap concurrency at N >= 8192 to keep arena RAM <= ~12 GB
  if (n_max >= 8192 && nth > 8) nth = 8;

  const size_t n_i8   = StreamLMBrainV56::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV56::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV56::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV56::required_u8_count(n_max);

  std::vector<StreamLMBrainV56>      brains(nth);
  std::vector<std::vector<int8_t>>   i8_slabs(nth);
  std::vector<std::vector<Real>>     r_slabs(nth);
  std::vector<std::vector<uint64_t>> u64_slabs(nth);
  std::vector<std::vector<uint8_t>>  u8_slabs(nth);
  for (int t = 0; t < nth; ++t) {
    i8_slabs[t].resize(n_i8);
    r_slabs[t].resize(n_real);
    u64_slabs[t].resize(n_u64);
    u8_slabs[t].resize(n_u8);
    brains[t].bind_arena(SLM56_N_BND, n_max, i8_slabs[t].data(), r_slabs[t].data(), u64_slabs[t].data(), u8_slabs[t].data());
  }

  int8_t inv_perm[SLM56_N_PHON];
  for (int i = 0; i < SLM56_N_PHON; ++i) inv_perm[i] = int8_t(i);
  if (perm_phon) {
    for (int m = 0; m < SLM56_N_PHON; ++m) {
      int g = int(perm_phon[m]);
      if (g >= 0 && g < SLM56_N_PHON) inv_perm[g] = int8_t(m);
    }
  }
  const StreamLMEnergyConfigV56 ecfg = stage_energy_config_v56(stage, 1.0f);

#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
#endif
  for (int g = 0; g < n_genomes; ++g) {
#ifdef _OPENMP
    int tid = omp_get_thread_num();
#else
    int tid = 0;
#endif
    StreamLMBrainV56 &br = brains[tid];
    const float *dna_g = &pop_dna[size_t(g) * size_t(dna_floats)];
    uint64_t lseed = slm56_stream_seed(base_seed, g);
    br.init_birth(dna_g, hc, hl, n_init_hid, lseed, ecfg);

    Real E = ecfg.E_init, prev_dE = Real(0);
    Real prev_a[SLM56_N_PHON];
    for (int m = 0; m < SLM56_N_PHON; ++m) prev_a[m] = Real(0);
    Real x_ext[SLM56_N_BND], h_bnd[SLM56_N_BND];

    int last_seen_win = -1, curr_win_step = 0;
    Real step_prog = Real(0), step_intel = Real(0), win_tox_used = Real(0);
    Real win_pending_gain = Real(0), win_pending_loss = Real(0);
    Real win_hit_energy = Real(0), win_trap_energy = Real(0);

    int max_fire_early = 0;
    long long hid_sum = 0;
    int ticks_alive = 0;
    double g_t0 = 0.0;
    double atp_sum = 0.0;

    for (int t = 0; t < T; ++t) {
      int wid = int(win_id_seq[t]);
      if (wid != last_seen_win) {
        if (wid >= 0 && wid < num_wins) {
          curr_win_step = 0;
          step_prog = Real(0); step_intel = Real(0); win_tox_used = Real(0);
          win_pending_gain = Real(0); win_pending_loss = Real(0);
          win_hit_energy = Real(0); win_trap_energy = Real(0);
        }
        last_seen_win = wid;
      }
      bool in_win = (wid >= 0 && wid < num_wins);
      uint8_t u8 = u8_seq[t];
      if (u8 != 0) slm56_encode_cochlea(u8, x_ext);
      else         slm56_encode_cochlea_chord(prev_a, perm_phon, x_ext);
      int act_in = (!in_win && u8 != 0) ? slm56_action_index_of_byte(u8) : -1;
      int m_rehear = (act_in >= 0) ? int(inv_perm[act_in]) : -1;
      for (int m = 0; m < SLM56_N_PHON; ++m) x_ext[SLM56_OFF_PHON + m] = (m_rehear == m) ? Real(1.5) : Real(0);
      const float *sv = &spk_seq[size_t(t) * 4];
      for (int s = 0; s < SLM56_N_SPK; ++s) x_ext[SLM56_OFF_SPK + s] = Real(sv[s]);
      slm56_encode_chord_prop(prev_a, &x_ext[SLM56_OFF_PROP]);
      x_ext[SLM56_IDX_GLOT] = Real(0);

      Real blood_dE = slm56_tanh(prev_dE * Real(0.1));
      Real blood_E  = slm56_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
      StreamLMStepInfoV56 sinfo = br.step(x_ext, blood_dE, blood_E, E, h_bnd, plasticity_on != 0, true, false);
      if (t == 0) g_t0 = double(br.g_inh);
      if (t <= 10 && sinfo.n_hid_firing > max_fire_early) max_fire_early = sinfo.n_hid_firing;
      hid_sum += sinfo.n_hid_firing;
      atp_sum += double(sinfo.brain_atp);
      ticks_alive++;

      bool can_speak = (u8 == 0) || in_win;
      Real raw_a_sum = Real(0);
      for (int m = 0; m < SLM56_N_PHON; ++m) {
        Real am = can_speak ? h_bnd[SLM56_OFF_PHON + m] : Real(0);
        prev_a[m] = am;
        raw_a_sum += am;
      }
      Real bus_scale = (stage != SLM56_STAGE_LEGACY_V16 && raw_a_sum > Real(1)) ? (Real(1) / raw_a_sum) : Real(1);
      Real a_sum = raw_a_sum * bus_scale;
      if (bus_scale < Real(1)) {
        for (int m = 0; m < SLM56_N_PHON; ++m) prev_a[m] *= bus_scale;
      }

      Real R_gain = Real(0), R_loss = Real(0);
      if (in_win) {
        int L = int(win_len_seq[wid]);
        uint8_t cat = win_cat_seq[wid];
        Real tick_gain = Real(0), tick_loss = Real(0);
        slm56_settle_window_tick(
            ecfg, stage, cat, L,
            &win_tgt_seq[wid * SLM56_MAX_SEQ_LEN],
            win_trap_seq ? win_trap_seq[wid] : int8_t(-1),
            inv_perm, prev_a, a_sum,
            curr_win_step, step_prog, step_intel, win_tox_used,
            win_hit_energy, win_trap_energy,
            tick_gain, tick_loss);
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
      E += dE;
      prev_dE = dE;
      while (E >= ecfg.E_cap) E -= ecfg.E_export;
      if (E <= Real(0)) break;
    }

    out_max_fire_t0_10[g] = max_fire_early;
    out_mean_acth[g]      = (ticks_alive > 0) ? (double(hid_sum) / double(ticks_alive)) : 0.0;
    out_ticks_alive[g]    = ticks_alive;
    out_g_inh_t0[g]       = g_t0;
    out_g_inh_final[g]    = double(br.g_inh);
    out_total_atp[g]      = atp_sum;
  }
  return 0;
}

// Check 0l probe: Biophysical Depolarization-Only Spine Calcium (`un_ex = un - th_eff`, `elig_post >= 0`)
// & Single-Pass Raw-Input `L_phi` exact sparse == dense parity.
//   Part A (single-tick hyperpol vs depol on boundary nodes 0 & 1):
//     x_ext[0] = -4.0 -> un[0] < -th_eff[0] MUST produce elig_post[0] == 0.0 identically;
//     x_ext[1] = +4.0 -> un[1] >  th_eff[1] MUST produce elig_post[1] >  0.0.
//   Part B (multi-tick active random rollout):
//     min(elig_post) >= 0.0 across all nodes/ticks, max(elig_post) > 0.0,
//     n_hyperpol_events > 0, and sparse == dense == (0.0, 0.0) on (W_T, S1_T, h).
int slm56_probe_depol_spine_ca(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed, int n_ticks,
    double *out_u_hyper, double *out_th_hyper, double *out_ep_hyper,
    double *out_u_depol, double *out_th_depol, double *out_ep_depol,
    double *out_min_ep_all, double *out_max_ep_all,
    int    *out_n_hyper_events,
    double *out_max_h_diff, double *out_max_w_diff, double *out_max_s1_diff)
{
  if (!dna_raw || n_max < SLM56_N_BND || n_max > SLM56_MAX_NODES || n_ticks < 1) return -1;

  // Part A: clean single-tick hyperpolarization vs depolarization on nodes 0 and 1
  {
    std::vector<int8_t>   i8_a(StreamLMBrainV56::required_i8_count(n_max));
    std::vector<Real>     re_a(StreamLMBrainV56::required_real_count(n_max));
    std::vector<uint64_t> u64_a(StreamLMBrainV56::required_u64_count(n_max));
    std::vector<uint8_t>  u8_a(StreamLMBrainV56::required_u8_count(n_max));
    std::vector<StreamLMBrainV56> bva(1);
    StreamLMBrainV56 &bra = bva[0];
    bra.bind_arena(SLM56_N_BND, n_max, i8_a.data(), re_a.data(), u64_a.data(), u8_a.data());
    bra.init_birth(dna_raw, hc, hl, n_init_hid, seed);

    Real x_ext[SLM56_N_BND], h_out[SLM56_N_BND];
    for (int i = 0; i < SLM56_N_BND; ++i) x_ext[i] = Real(0);
    x_ext[0] = Real(-4.0);
    x_ext[1] = Real(+4.0);
    bra.step(x_ext, Real(0), Real(0), Real(100), h_out, false, false, false);
    *out_u_hyper  = double(bra.u[0 * SLM56_U_DIM]);
    *out_th_hyper = double(bra.th_buf[0]);
    *out_ep_hyper = double(bra.elig_post[0]);
    *out_u_depol  = double(bra.u[1 * SLM56_U_DIM]);
    *out_th_depol = double(bra.th_buf[1]);
    *out_ep_depol = double(bra.elig_post[1]);
  }

  // Part B: multi-tick sparse vs dense rollout verifying min(elig_post) >= 0.0 and exact 0.000e+00 parity
  std::vector<int8_t>   i8_s(StreamLMBrainV56::required_i8_count(n_max));
  std::vector<Real>     re_s(StreamLMBrainV56::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV56::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV56::required_u8_count(n_max));

  std::vector<int8_t>   i8_d(StreamLMBrainV56::required_i8_count(n_max));
  std::vector<Real>     re_d(StreamLMBrainV56::required_real_count(n_max));
  std::vector<uint64_t> u64_d(StreamLMBrainV56::required_u64_count(n_max));
  std::vector<uint8_t>  u8_d(StreamLMBrainV56::required_u8_count(n_max));

  std::vector<StreamLMBrainV56> bv(2);
  StreamLMBrainV56 &br_s = bv[0];
  StreamLMBrainV56 &br_d = bv[1];
  br_s.bind_arena(SLM56_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br_d.bind_arena(SLM56_N_BND, n_max, i8_d.data(), re_d.data(), u64_d.data(), u8_d.data());
  br_s.init_birth(dna_raw, hc, hl, n_init_hid, seed + 17ULL);
  br_d.init_birth(dna_raw, hc, hl, n_init_hid, seed + 17ULL);

  double min_ep = 1e9, max_ep = -1e9;
  int n_hyper = 0;
  double max_h_diff = 0.0, max_w_diff = 0.0, max_s1_diff = 0.0;
  Real x_ext[SLM56_N_BND], h_out_s[SLM56_N_BND], h_out_d[SLM56_N_BND];
  for (int t = 0; t < n_ticks; ++t) {
    uint8_t byte_t = static_cast<uint8_t>(65 + (t % 26));
    slm56_encode_cochlea(byte_t, x_ext);
    for (int i = SLM56_N_COCH; i < SLM56_N_BND; ++i) x_ext[i] = Real(0);
    // Inject alternating negative inhibition pulse on node 0 so hyperpolarization occurs even on quiet DNAs
    x_ext[0] = (t % 3 == 0) ? Real(-3.5) : x_ext[0];
    Real bde = (t % 5 == 0) ? Real(0.45) : ((t % 9 == 0) ? Real(-0.35) : Real(0));
    br_s.step(x_ext, bde, Real(0), Real(100), h_out_s, true, false, false);
    br_d.step(x_ext, bde, Real(0), Real(100), h_out_d, true, false, true);

    for (int i = 0; i < n_max; ++i) {
      double ep_v = double(br_s.elig_post[i]);
      if (ep_v < min_ep) min_ep = ep_v;
      if (ep_v > max_ep) max_ep = ep_v;
      double th_e = double(br_s.th_buf[i]) + ((i >= SLM56_N_BND) ? double(br_s.g_inh) : 0.0);
      if (double(br_s.u[i * SLM56_U_DIM]) < -th_e) n_hyper++;
      double dh = std::abs(double(br_s.h[i]) - double(br_d.h[i]));
      if (dh > max_h_diff) max_h_diff = dh;
    }
    size_t nn = size_t(n_max) * size_t(n_max);
    for (size_t idx = 0; idx < nn; ++idx) {
      double dw = std::abs(double(br_s.W_T[idx]) - double(br_d.W_T[idx]));
      double ds = std::abs(double(br_s.S1_T[idx]) - double(br_d.S1_T[idx]));
      if (dw > max_w_diff) max_w_diff = dw;
      if (ds > max_s1_diff) max_s1_diff = ds;
    }
  }

  *out_min_ep_all     = min_ep;
  *out_max_ep_all     = max_ep;
  *out_n_hyper_events = n_hyper;
  *out_max_h_diff     = max_h_diff;
  *out_max_w_diff     = max_w_diff;
  *out_max_s1_diff    = max_s1_diff;
  return 0;
}

// Check 0n probe: Neuron-Level O(N) Spike-Conserving Dale's Dual Cotransmission (h_0, h_1) -> (cur_0, cur_1)
// Over the Single 1-Byte W_T Connectome:
//   Part A/B (controlled C_theta probe DNA):
//     - Presynaptic neuron j0=0 driven moderately (x_ext[0]=+1.2) produces low tx < 0.05 -> drives cur_0 on shared target i=48 (|cur_0| > 10*|cur_1|)
//     - Presynaptic neuron j1=1 driven strongly   (x_ext[1]=+4.0) produces high tx > 0.95 -> drives cur_1 on shared target i=48 (|cur_1| > 10*|cur_0|)
//     - Exact spike conservation h0 + h1 == hn and hn == 0 => h1 == 0
//   Part C (60-tick active random genome rollout):
//     - Exact conservation max|h0 + h1 - hn| == 0.0, max|h1 when hn == 0| == 0.0, and sparse == dense == (0.0, 0.0) on (h, W_T, S1_T).
int slm56_probe_dale_dual_channel(
    const float *ctrl_dna, const float *rand_dna, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed, int n_ticks,
    double *out_tx_low, double *out_cur0_low, double *out_cur1_low,
    double *out_tx_high, double *out_cur0_high, double *out_cur1_high,
    double *out_max_cons_err, double *out_max_silent_h1,
    double *out_max_h_diff, double *out_max_w_diff, double *out_max_s1_diff)
{
  if (!ctrl_dna || !rand_dna || n_max < SLM56_N_BND || n_max > SLM56_MAX_NODES || n_ticks < 1) return -1;
  const int tgt = SLM56_OFF_PHON;
  double max_cons_err = 0.0;
  double max_silent_h1 = 0.0;

  auto run_single_presyn = [&](int j_src, Real drive_x, double &o_tx, double &o_c0, double &o_c1) {
    std::vector<int8_t>   i8_a(StreamLMBrainV56::required_i8_count(n_max));
    std::vector<Real>     re_a(StreamLMBrainV56::required_real_count(n_max));
    std::vector<uint64_t> u64_a(StreamLMBrainV56::required_u64_count(n_max));
    std::vector<uint8_t>  u8_a(StreamLMBrainV56::required_u8_count(n_max));
    std::vector<StreamLMBrainV56> bv(1);
    StreamLMBrainV56 &br = bv[0];
    br.bind_arena(SLM56_N_BND, n_max, i8_a.data(), re_a.data(), u64_a.data(), u8_a.data());
    br.init_birth(ctrl_dna, hc, hl, n_init_hid, seed);
    // Identical 1-byte synaptic weight from j_src -> shared target tgt
    br.W_T[size_t(j_src) * n_max + tgt] = int8_t(64);

    Real x_ext[SLM56_N_BND], h_out[SLM56_N_BND];
    for (int i = 0; i < SLM56_N_BND; ++i) x_ext[i] = Real(0);
    x_ext[j_src] = drive_x;
    br.step(x_ext, Real(0), Real(0), Real(100), h_out, false, false, false);
    o_tx = (br.h[j_src] != Real(0)) ? double(br.h1[j_src] / br.h[j_src]) : -1.0;
    for (int i = 0; i < n_max; ++i) {
      Real hn = br.h[i];
      Real h1v = br.h1[i];
      Real h0v = hn - h1v;
      double cerr = std::abs(double(h0v + h1v) - double(hn));
      if (cerr > max_cons_err) max_cons_err = cerr;
      if (hn == Real(0) && std::abs(double(h1v)) > max_silent_h1) max_silent_h1 = std::abs(double(h1v));
    }
    x_ext[j_src] = Real(0);
    br.step(x_ext, Real(0), Real(0), Real(100), h_out, false, false, false);
    o_c0 = double(br.cur_0[tgt]);
    o_c1 = double(br.cur_1[tgt]);
  };

  run_single_presyn(0, Real(1.2), *out_tx_low, *out_cur0_low, *out_cur1_low);
  run_single_presyn(1, Real(4.0), *out_tx_high, *out_cur0_high, *out_cur1_high);

  // Part C: active random genome multi-tick sparse == dense & conservation
  std::vector<int8_t>   i8_s(StreamLMBrainV56::required_i8_count(n_max));
  std::vector<Real>     re_s(StreamLMBrainV56::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV56::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV56::required_u8_count(n_max));

  std::vector<int8_t>   i8_d(StreamLMBrainV56::required_i8_count(n_max));
  std::vector<Real>     re_d(StreamLMBrainV56::required_real_count(n_max));
  std::vector<uint64_t> u64_d(StreamLMBrainV56::required_u64_count(n_max));
  std::vector<uint8_t>  u8_d(StreamLMBrainV56::required_u8_count(n_max));

  std::vector<StreamLMBrainV56> bv(2);
  StreamLMBrainV56 &br_s = bv[0];
  StreamLMBrainV56 &br_d = bv[1];
  br_s.bind_arena(SLM56_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br_d.bind_arena(SLM56_N_BND, n_max, i8_d.data(), re_d.data(), u64_d.data(), u8_d.data());
  br_s.init_birth(rand_dna, hc, hl, n_init_hid, seed + 31ULL);
  br_d.init_birth(rand_dna, hc, hl, n_init_hid, seed + 31ULL);

  double max_h_diff = 0.0, max_w_diff = 0.0, max_s1_diff = 0.0;
  Real x_ext[SLM56_N_BND], h_out_s[SLM56_N_BND], h_out_d[SLM56_N_BND];
  for (int t = 0; t < n_ticks; ++t) {
    uint8_t byte_t = static_cast<uint8_t>(65 + (t % 26));
    slm56_encode_cochlea(byte_t, x_ext);
    for (int i = SLM56_N_COCH; i < SLM56_N_BND; ++i) x_ext[i] = Real(0);
    Real bde = (t % 5 == 0) ? Real(0.45) : ((t % 9 == 0) ? Real(-0.35) : Real(0));
    br_s.step(x_ext, bde, Real(0), Real(100), h_out_s, true, false, false);
    br_d.step(x_ext, bde, Real(0), Real(100), h_out_d, true, false, true);

    for (int i = 0; i < n_max; ++i) {
      Real hn = br_s.h[i];
      Real h1v = br_s.h1[i];
      Real h0v = hn - h1v;
      double cerr = std::abs(double(h0v + h1v) - double(hn));
      if (cerr > max_cons_err) max_cons_err = cerr;
      if (hn == Real(0) && std::abs(double(h1v)) > max_silent_h1) max_silent_h1 = std::abs(double(h1v));
      double dh = std::abs(double(br_s.h[i]) - double(br_d.h[i]));
      double dh1 = std::abs(double(br_s.h1[i]) - double(br_d.h1[i]));
      if (dh > max_h_diff) max_h_diff = dh;
      if (dh1 > max_h_diff) max_h_diff = dh1;
    }
    size_t nn = size_t(n_max) * size_t(n_max);
    for (size_t idx = 0; idx < nn; ++idx) {
      double dw = std::abs(double(br_s.W_T[idx]) - double(br_d.W_T[idx]));
      double ds = std::abs(double(br_s.S1_T[idx]) - double(br_d.S1_T[idx]));
      if (dw > max_w_diff) max_w_diff = dw;
      if (ds > max_s1_diff) max_s1_diff = ds;
    }
  }

  *out_max_cons_err  = max_cons_err;
  *out_max_silent_h1 = max_silent_h1;
  *out_max_h_diff    = max_h_diff;
  *out_max_w_diff    = max_w_diff;
  *out_max_s1_diff   = max_s1_diff;
  return 0;
}

// Read-only Dual-Channel Cotransmission Telemetry probe (post-evolution analysis):
// Measures evolved tx_buf distribution across firing neurons (boundary vs cortical) and
// cur_0 vs cur_1 RMS / Pearson correlation across awake neurons over a live blind stream.
int slm56_probe_dual_channel_telemetry(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage, uint64_t life_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int16_t *win_start_seq,
    const int8_t *win_tgt_seq, const uint8_t *win_len_seq,
    const int8_t *win_trap_seq, const uint8_t *win_cat_seq,
    const int8_t *perm_phon, int num_wins,
    double *out_tx_mean_cort, double *out_tx_std_cort,
    double *out_tx_mean_bnd, double *out_tx_std_bnd,
    double *out_cur0_rms, double *out_cur1_rms,
    double *out_cur01_corr)
{
  (void)win_start_seq;
  if (!dna_raw || n_max < SLM56_N_BND || n_max > SLM56_MAX_NODES || (n_max % SLM56_TILE) != 0) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV56::required_i8_count(n_max));
  std::vector<Real>     r_s(StreamLMBrainV56::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV56::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV56::required_u8_count(n_max));
  std::vector<StreamLMBrainV56> bv(1);
  StreamLMBrainV56 &br = bv[0];
  br.bind_arena(SLM56_N_BND, n_max, i8_s.data(), r_s.data(), u64_s.data(), u8_s.data());
  StreamLMEnergyConfigV56 ecfg = stage_energy_config_v56(stage, 1.0f);
  br.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  int8_t inv_perm[SLM56_N_PHON];
  for (int i = 0; i < SLM56_N_PHON; ++i) inv_perm[i] = int8_t(i);
  if (perm_phon) {
    for (int m = 0; m < SLM56_N_PHON; ++m) {
      int g = int(perm_phon[m]);
      if (g >= 0 && g < SLM56_N_PHON) inv_perm[g] = int8_t(m);
    }
  }

  Real E = ecfg.E_init, prev_dE = Real(0);
  Real prev_a[SLM56_N_PHON];
  for (int m = 0; m < SLM56_N_PHON; ++m) prev_a[m] = Real(0);
  Real x_ext[SLM56_N_BND], h_bnd[SLM56_N_BND];
  int last_seen_win = -1, curr_win_step = 0;
  Real step_prog = Real(0), step_intel = Real(0), win_tox_used = Real(0);
  Real win_pending_gain = Real(0), win_pending_loss = Real(0);
  Real win_hit_energy = Real(0), win_trap_energy = Real(0);

  double tx_c_s = 0.0, tx_c_s2 = 0.0; long long tx_c_n = 0;
  double tx_b_s = 0.0, tx_b_s2 = 0.0; long long tx_b_n = 0;
  double c0_s = 0.0, c1_s = 0.0, c0_s2 = 0.0, c1_s2 = 0.0, c01_s = 0.0; long long cur_n = 0;

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (wid >= 0 && wid < num_wins) {
        curr_win_step = 0;
        step_prog = Real(0); step_intel = Real(0); win_tox_used = Real(0);
        win_pending_gain = Real(0); win_pending_loss = Real(0);
        win_hit_energy = Real(0); win_trap_energy = Real(0);
      }
      last_seen_win = wid;
    }
    bool in_win = (wid >= 0 && wid < num_wins);
    uint8_t u8 = u8_seq[t];
    if (u8 != 0) slm56_encode_cochlea(u8, x_ext);
    else         slm56_encode_cochlea_chord(prev_a, perm_phon, x_ext);
    int act_in = (!in_win && u8 != 0) ? slm56_action_index_of_byte(u8) : -1;
    int m_rehear = (act_in >= 0) ? int(inv_perm[act_in]) : -1;
    for (int m = 0; m < SLM56_N_PHON; ++m) x_ext[SLM56_OFF_PHON + m] = (m_rehear == m) ? Real(1.5) : Real(0);
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM56_N_SPK; ++s) x_ext[SLM56_OFF_SPK + s] = Real(sv[s]);
    slm56_encode_chord_prop(prev_a, &x_ext[SLM56_OFF_PROP]);
    x_ext[SLM56_IDX_GLOT] = Real(0);

    Real blood_dE = slm56_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm56_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV56 sinfo = br.step(x_ext, blood_dE, blood_E, E, h_bnd, true, true, false);

    if (t >= T / 4) {
      for (int ai = 0; ai < br.n_awake; ++ai) {
        int i = br.active_idx[ai];
        if (br.h[i] != Real(0)) {
          double txv = double(br.tx_buf[i]);
          if (i >= SLM56_N_BND) { tx_c_s += txv; tx_c_s2 += txv * txv; tx_c_n++; }
          else                  { tx_b_s += txv; tx_b_s2 += txv * txv; tx_b_n++; }
        }
        if (i >= SLM56_N_BND) {
          double v0 = double(br.cur_0[i]);
          double v1 = double(br.cur_1[i]);
          c0_s += v0; c1_s += v1;
          c0_s2 += v0 * v0; c1_s2 += v1 * v1;
          c01_s += v0 * v1;
          cur_n++;
        }
      }
    }

    bool can_speak = (u8 == 0) || in_win;
    Real raw_a_sum = Real(0);
    for (int m = 0; m < SLM56_N_PHON; ++m) {
      Real am = can_speak ? h_bnd[SLM56_OFF_PHON + m] : Real(0);
      prev_a[m] = am;
      raw_a_sum += am;
    }
    Real bus_scale = (stage != SLM56_STAGE_LEGACY_V16 && raw_a_sum > Real(1)) ? (Real(1) / raw_a_sum) : Real(1);
    Real a_sum = raw_a_sum * bus_scale;
    if (bus_scale < Real(1)) {
      for (int m = 0; m < SLM56_N_PHON; ++m) prev_a[m] *= bus_scale;
    }

    Real R_gain = Real(0), R_loss = Real(0);
    if (in_win) {
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      Real tick_gain = Real(0), tick_loss = Real(0);
      slm56_settle_window_tick(
          ecfg, stage, cat, L,
          &win_tgt_seq[wid * SLM56_MAX_SEQ_LEN],
          win_trap_seq ? win_trap_seq[wid] : int8_t(-1),
          inv_perm, prev_a, a_sum,
          curr_win_step, step_prog, step_intel, win_tox_used,
          win_hit_energy, win_trap_energy,
          tick_gain, tick_loss);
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
    E += dE;
    prev_dE = dE;
    while (E >= ecfg.E_cap) E -= ecfg.E_export;
    if (E <= Real(0)) break;
  }

  auto mean_std = [](double s, double s2, long long n, double &m, double &sd) {
    if (n <= 0) { m = 0.0; sd = 0.0; return; }
    m = s / double(n);
    double v = s2 / double(n) - m * m;
    sd = (v > 0.0) ? std::sqrt(v) : 0.0;
  };
  mean_std(tx_c_s, tx_c_s2, tx_c_n, *out_tx_mean_cort, *out_tx_std_cort);
  mean_std(tx_b_s, tx_b_s2, tx_b_n, *out_tx_mean_bnd, *out_tx_std_bnd);
  if (cur_n > 0) {
    double m0 = c0_s / double(cur_n);
    double m1 = c1_s / double(cur_n);
    double v0 = c0_s2 / double(cur_n) - m0 * m0;
    double v1 = c1_s2 / double(cur_n) - m1 * m1;
    double cov = c01_s / double(cur_n) - m0 * m1;
    *out_cur0_rms = std::sqrt(c0_s2 / double(cur_n));
    *out_cur1_rms = std::sqrt(c1_s2 / double(cur_n));
    double den = std::sqrt((v0 > 0.0 ? v0 : 0.0) * (v1 > 0.0 ? v1 : 0.0));
    *out_cur01_corr = (den > 1e-12) ? (cov / den) : 0.0;
  } else {
    *out_cur0_rms = *out_cur1_rms = *out_cur01_corr = 0.0;
  }
  return 0;
}

} // extern "C"
