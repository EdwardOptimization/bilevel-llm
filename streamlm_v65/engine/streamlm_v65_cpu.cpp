// ============================================================================
// StreamLM v65 — Native C++17 OpenMP Mechanistic, Scaling (to N=16,384),
// 100k-Byte Non-Senescent Steady-State Marathon, Exam-7 Swap & CPU Bridge
// (Zero-Argmax Continuous Physical Chord Vocalization + Zero Motor Clamp)
// ============================================================================

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <new>
#include <omp.h>
#include <vector>

#include "core/symbolic_ecology_v65.hpp"

using namespace streamlm41;

static thread_local bool g_count_allocs_v65 = false;
static std::atomic<long long> g_runtime_allocs_v65{0};

void *operator new(std::size_t sz) {
  if (g_count_allocs_v65) g_runtime_allocs_v65.fetch_add(1, std::memory_order_relaxed);
  void *p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

struct StreamLMMarathonChunkV65 {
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

long long slm65_reset_alloc_counter() {
  return g_runtime_allocs_v65.exchange(0, std::memory_order_relaxed);
}

long long slm65_get_alloc_counter() {
  return g_runtime_allocs_v65.load(std::memory_order_relaxed);
}

unsigned long long slm65_required_i8_count(int n_max) {
  return static_cast<unsigned long long>(StreamLMBrainV65::required_i8_count(n_max));
}

int slm65_eval_batch_cpu(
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
    StreamLMRolloutResultV65 *out_res)
{
  if (n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES || (n_max % SLM65_TILE) != 0) return -1;
  if (hc < 1 || hc > SLM65_MAX_H || hl < 1 || hl > SLM65_MAX_H) return -2;

  int nth = (num_threads > 0) ? num_threads : omp_get_max_threads();
  const int total_jobs = pop * B;
  if (nth > total_jobs && total_jobs > 0) nth = total_jobs;
  if (nth < 1) nth = 1;

  const size_t n_i8   = StreamLMBrainV65::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV65::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV65::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV65::required_u8_count(n_max);

  std::vector<std::vector<int8_t>>   i8_arenas(nth, std::vector<int8_t>(n_i8));
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV65>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM65_N_BND, n_max,
                           i8_arenas[tid].data(),
                           real_arenas[tid].data(),
                           u64_arenas[tid].data(),
                           u8_arenas[tid].data());
  }

  #pragma omp parallel num_threads(nth)
  {
    int tid = omp_get_thread_num();
    g_count_allocs_v65 = true;
    #pragma omp for schedule(dynamic, 1)
    for (int job = 0; job < total_jobs; ++job) {
      int p = job / B;
      int b = job % B;
      uint64_t life_seed = slm65_stream_seed(base_seed, b);
      out_res[job] = eval_stream_life_cpu_v65(
          brains[tid],
          &pop_dna[size_t(p) * dna_floats],
          hc, hl, n_init_hid, stage, ramp, life_seed, T,
          &u8_batch[size_t(b) * T],
          &spk_batch[size_t(b) * T * 4],
          &win_id_batch[size_t(b) * T],
          &win_start_batch[size_t(b) * max_wins],
          &win_tgt_batch[size_t(b) * max_wins * SLM65_MAX_SEQ_LEN],
          &win_len_batch[size_t(b) * max_wins],
          &win_trap_batch[size_t(b) * max_wins],
          &win_cat_batch[size_t(b) * max_wins],
          &perm_phon_batch[size_t(b) * SLM65_N_PHON],
          int(num_wins_batch[b]),
          plasticity_on != 0,
          mitosis_on != 0,
          dense_ref != 0);
    }
    g_count_allocs_v65 = false;
  }
  return 0;
}

int slm65_eval_marathon_cpu(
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
    StreamLMMarathonChunkV65 *out_chunks,
    int *out_num_chunks,
    double *out_bytes_per_sec)
{
  if (n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES || (n_max % SLM65_TILE) != 0) return -1;
  if (chunk_len <= 0) return -2;

  int8_t inv_perm[SLM65_N_PHON];
  for (int m = 0; m < SLM65_N_PHON; ++m) inv_perm[m] = int8_t(m);
  for (int m = 0; m < SLM65_N_PHON; ++m) {
    int g = int(perm_phon[m]);
    if (g >= 0 && g < SLM65_N_PHON) inv_perm[g] = int8_t(m);
  }

  std::vector<int8_t>   i8_slab(StreamLMBrainV65::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV65::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV65::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV65::required_u8_count(n_max));
  std::vector<StreamLMBrainV65> br_vec(1);
  StreamLMBrainV65 &brain = br_vec[0];
  brain.bind_arena(SLM65_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());

  StreamLMEnergyConfigV65 ecfg = stage_energy_config_v65(stage, 1.0f);
  brain.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  Real E = ecfg.E_init;
  Real prev_dE = Real(0);
  Real prev_gain = Real(0);
  Real prev_loss = Real(0);
  Real prev_a[SLM65_N_PHON];
  Real bush_rem[SLM65_N_PHON];
  for (int m = 0; m < SLM65_N_PHON; ++m) { prev_a[m] = Real(0); bush_rem[m] = Real(72.0); }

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

  Real x_ext[SLM65_N_BND];
  Real h_bnd[SLM65_N_BND];

  auto finalize_m_win = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    uint8_t cat = win_cat_seq[wid];
    int L = int(win_len_seq[wid]);
    if (cat == SLM65_WIN_KNOWN_1HOP || cat == SLM65_WIN_POST_MUT ||
        cat == SLM65_WIN_FLOW_2HOP || cat == SLM65_WIN_FLOW_3HOP ||
        cat == SLM65_WIN_FLOW_2HOP_LATE || cat == SLM65_WIN_FLOW_3HOP_LATE) {
      bool ok = slm65_window_ok(stage, L, curr_win_step, step_intel, win_hit_energy, win_tot_energy);
      if (ok) ch_ok++;
    }
  };

  auto t0 = std::chrono::steady_clock::now();
  g_count_allocs_v65 = true;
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
        if (cat == SLM65_WIN_KNOWN_1HOP || cat == SLM65_WIN_POST_MUT ||
            cat == SLM65_WIN_FLOW_2HOP || cat == SLM65_WIN_FLOW_3HOP ||
            cat == SLM65_WIN_FLOW_2HOP_LATE || cat == SLM65_WIN_FLOW_3HOP_LATE) {
          ch_tot++;
        }
      }
      last_seen_win = wid;
    }

    bool in_win = (wid >= 0 && wid < num_wins);
    uint8_t u8 = u8_seq[t];
    slm65_encode_cochlea_shared_air(u8, prev_a, perm_phon, x_ext);
    for (int m = 0; m < SLM65_N_PHON; ++m) x_ext[SLM65_OFF_PHON + m] = Real(0);
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM65_N_SPK; ++s) x_ext[SLM65_OFF_SPK + s] = Real(sv[s]);

    Real blood_dE = slm65_tanh(prev_dE * Real(0.1));
    slm65_encode_interoception(prev_gain, prev_loss, E, &x_ext[SLM65_OFF_INTERO]);
    StreamLMStepInfoV65 sinfo = brain.step(x_ext, blood_dE, E, h_bnd, true, true, false);
    ch_hid_fire += sinfo.n_hid_firing;
    ch_ticks++;
    ticks_done++;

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

    Real R_gain = Real(0), R_loss = Real(0);
    if (in_win) {
      win_tot_energy += a_sum;
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      Real tick_gain = Real(0), tick_loss = Real(0);
      slm65_settle_window_tick(
          ecfg, stage, cat, L,
          &win_tgt_seq[wid * SLM65_MAX_SEQ_LEN],
          int8_t(-1),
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
    prev_gain = R_gain;
    prev_loss = R_loss;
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
        if (brain.W_T[k] == SLM65_Q_MAX || brain.W_T[k] == -SLM65_Q_MAX) w127++;
      }
      StreamLMMarathonChunkV65 mc{};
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
  g_count_allocs_v65 = false;
  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  *out_num_chunks = ch_idx;
  *out_bytes_per_sec = (sec > 1e-9) ? (double(ticks_done) / sec) : 0.0;
  return 0;
}

int slm65_probe_pv_homeostasis(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_hid_cur_rms, double *out_brain_atp, double *out_active_hid, double *out_g_inh)
{
  if (n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES || (n_max % SLM65_TILE) != 0) return -1;
  std::vector<int8_t>   i8_slab(StreamLMBrainV65::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV65::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV65::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV65::required_u8_count(n_max));
  std::vector<StreamLMBrainV65> br_vec(1);
  StreamLMBrainV65 &br = br_vec[0];
  br.bind_arena(SLM65_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  Real x_ext[SLM65_N_BND];
  Real h_bnd[SLM65_N_BND];
  double sq_sum = 0.0, atp_sum = 0.0, fire_hid_sum = 0.0;
  long long cnt = 0;
  const int T_probe = 96;
  const int T_warm  = 48;
  for (int t = 0; t < T_probe; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm65_encode_cochlea(b, x_ext);
    for (int k = SLM65_N_COCH; k < SLM65_N_BND; ++k) x_ext[k] = Real(0);
    StreamLMStepInfoV65 inf = br.step(x_ext, Real(0), Real(100), h_bnd, true, false, false);
    if (t >= T_warm) {
      atp_sum += double(inf.brain_atp);
      fire_hid_sum += double(inf.n_hid_firing);
      for (int i = SLM65_N_BND; i < SLM65_N_BND + n_init_hid && i < n_max; ++i) {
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

int slm65_bench_cpu_throughput(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int T, int num_streams, int num_threads,
    const uint8_t *u8_seq,
    double *out_bytes_per_sec,
    double *out_tile_skip_fwd_ratio,
    double *out_tile_skip_plast_ratio,
    double *out_mean_active_presyn_spk)
{
  if (n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES || (n_max % SLM65_TILE) != 0) return -1;
  int nth = (num_threads > 0) ? num_threads : 1;
  const size_t n_i8   = StreamLMBrainV65::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV65::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV65::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV65::required_u8_count(n_max);

  std::vector<std::vector<int8_t>>   i8_arenas(nth, std::vector<int8_t>(n_i8));
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV65>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM65_N_BND, n_max,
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
    Real x_ext[SLM65_N_BND];
    Real h_bnd[SLM65_N_BND];
    for (int k = SLM65_N_COCH; k < SLM65_N_BND; ++k) x_ext[k] = Real(0);

    #pragma omp for schedule(static)
    for (int s = 0; s < num_streams; ++s) {
      brains[tid].init_birth(dna_raw, hc, hl, n_init_hid, slm65_stream_seed(0x99887766ULL, s));
      for (int t = 0; t < T; ++t) {
        uint8_t u8 = u8_seq[t];
        slm65_encode_cochlea(u8, x_ext);
        for (int m = 0; m < SLM65_N_PHON; ++m) x_ext[SLM65_OFF_PHON + m] = Real(0);
        StreamLMStepInfoV65 inf = brains[tid].step(
            x_ext, Real(0), Real(100), h_bnd, true, true, false);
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

int slm65_probe_deep_reachability(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_deep_frac, double *out_mean_abs_cur_deep)
{
  if (n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES || (n_max % SLM65_TILE) != 0) return -1;
  std::vector<int8_t>   i8_slab(StreamLMBrainV65::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV65::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV65::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV65::required_u8_count(n_max));
  std::vector<StreamLMBrainV65> br_vec(1);
  StreamLMBrainV65 &br = br_vec[0];
  br.bind_arena(SLM65_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  int cort_alive = 0, cort_deep = 0;
  for (int i = SLM65_N_BND; i < n_max; ++i) {
    if (br.alive[i]) {
      cort_alive++;
      if (!br.sens_rec[i]) cort_deep++;
    }
  }
  *out_deep_frac = (cort_alive > 0) ? (double(cort_deep) / double(cort_alive)) : 0.0;

  Real x_ext[SLM65_N_BND];
  Real h_bnd[SLM65_N_BND];
  double max_tick_mean_cur_deep = 0.0;
  for (int t = 0; t < 10; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm65_encode_cochlea(b, x_ext);
    for (int k = SLM65_N_COCH; k < SLM65_N_BND; ++k) x_ext[k] = Real(0);
    br.step(x_ext, Real(0), Real(100), h_bnd, true, false, false);
    double abs_sum = 0.0;
    int cnt = 0;
    for (int i = SLM65_N_BND; i < n_max; ++i) {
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

// Exam 7: Exact Forked First-Shot Zero-Feedback Paired Critical-Edge Swap under Continuous Chords
// Runs Toxin-Free Childhood Crib in u8_pre so random pi in S_8 aligns in-life, then forks into
// strictly zero-feedback (blood_dE === 0.0) W_A / W_B / W_M branches!
int slm65_eval_exam7_fork_cpu(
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
  if (n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES || (n_max % SLM65_TILE) != 0) return -1;
  int8_t inv_perm[SLM65_N_PHON];
  for (int m = 0; m < SLM65_N_PHON; ++m) inv_perm[m] = int8_t(m);
  for (int m = 0; m < SLM65_N_PHON; ++m) {
    int g = int(perm_phon[m]);
    if (g >= 0 && g < SLM65_N_PHON) inv_perm[g] = int8_t(m);
  }

  const size_t n_i8   = StreamLMBrainV65::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV65::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV65::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV65::required_u8_count(n_max);

  std::vector<int8_t>   i8_p(n_i8);
  std::vector<Real>     r_p(n_real);
  std::vector<uint64_t> u64_p(n_u64);
  std::vector<uint8_t>  u8_p(n_u8);
  std::vector<StreamLMBrainV65> br_vec(1);
  StreamLMBrainV65 &br_pre = br_vec[0];
  br_pre.bind_arena(SLM65_N_BND, n_max, i8_p.data(), r_p.data(), u64_p.data(), u8_p.data());

  StreamLMEnergyConfigV65 ecfg = stage_energy_config_v65(3, 1.0f);
  br_pre.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  Real E_pre = ecfg.E_init;
  Real prev_dE_pre = Real(0);
  Real prev_gain_pre = Real(0);
  Real prev_loss_pre = Real(0);
  Real prev_a_pre[SLM65_N_PHON];
  for (int m = 0; m < SLM65_N_PHON; ++m) prev_a_pre[m] = Real(0);
  Real x_ext[SLM65_N_BND];
  Real h_bnd[SLM65_N_BND];

  auto encode_inputs = [&](uint8_t u8, const Real *pa, bool in_win, Real pg, Real pl, Real e_val) {
    (void)in_win;
    slm65_encode_cochlea_shared_air(u8, pa, perm_phon, x_ext);
    for (int m = 0; m < SLM65_N_PHON; ++m) x_ext[SLM65_OFF_PHON + m] = Real(0);
    for (int s = 0; s < SLM65_N_SPK; ++s)  x_ext[SLM65_OFF_SPK + s]  = Real(0);
    slm65_encode_interoception(pg, pl, e_val, &x_ext[SLM65_OFF_INTERO]);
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
    Real bde = slm65_tanh(prev_dE_pre * Real(0.1));
    encode_inputs(u8p, prev_a_pre, in_w_p, prev_gain_pre, prev_loss_pre, E_pre);
    StreamLMStepInfoV65 inf = br_pre.step(x_ext, bde, E_pre, h_bnd, true, true, false);
    Real raw_a_sum = Real(0);
    for (int m = 0; m < SLM65_N_PHON; ++m) {
      prev_a_pre[m] = h_bnd[SLM65_OFF_PHON + m];
      raw_a_sum += prev_a_pre[m];
    }
    Real bus_scale_p = (raw_a_sum > Real(1)) ? (Real(1) / raw_a_sum) : Real(1);
    Real a_sum = raw_a_sum * bus_scale_p;
    if (bus_scale_p < Real(1)) {
      for (int m = 0; m < SLM65_N_PHON; ++m) prev_a_pre[m] *= bus_scale_p;
    }
    Real R_g = Real(0);
    if (in_w_p) {
      int tgt_g = int(wtgt_pre[wid_p]);
      int m_star = (tgt_g >= 0 && tgt_g < SLM65_N_PHON) ? int(inv_perm[tgt_g]) : -1;
      Real a_hit = (m_star >= 0) ? prev_a_pre[m_star] : Real(0);
      Real rem_f = Real(1) - prog_pre;
      if (rem_f > Real(1e-6) && a_sum > Real(1e-8)) {
        Real du = (a_sum < rem_f) ? a_sum : rem_f;
        prog_pre += du;
        Real du_hit = du * (a_hit / a_sum);
        pend_g_pre += food_for_window_cat_v65(ecfg, SLM65_WIN_NURSERY) * du_hit;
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
    prev_gain_pre = R_g;
    prev_loss_pre = Real(0);
  }

  Real max_exam_bde = Real(0);

  auto run_zero_fb_branch = [&](const uint8_t *u8_s, const int16_t *wid_s, float *out_chord, float *out_cur_pk) {
    std::vector<int8_t>   i8_b = i8_p;
    std::vector<Real>     r_b  = r_p;
    std::vector<uint64_t> u64_b = u64_p;
    std::vector<uint8_t>  u8_b = u8_p;
    std::vector<StreamLMBrainV65> bv(1);
    StreamLMBrainV65 &br = bv[0];
    br = br_pre;
    br.bind_arena(SLM65_N_BND, n_max, i8_b.data(), r_b.data(), u64_b.data(), u8_b.data());

    for (int w = 0; w < num_wins_suf; ++w) {
      for (int g = 0; g < SLM65_N_PHON; ++g) {
        out_chord[w * SLM65_N_PHON + g] = 0.0f;
        if (out_cur_pk) out_cur_pk[w * SLM65_N_PHON + g] = -1e9f;
      }
    }
    Real pa[SLM65_N_PHON];
    for (int m = 0; m < SLM65_N_PHON; ++m) pa[m] = prev_a_pre[m];

    for (int t = 0; t < T_suf; ++t) {
      uint8_t u8c = u8_s[t];
      int wid = int(wid_s[t]);
      bool in_w = (wid >= 0 && wid < num_wins_suf);
      Real bde = Real(0);
      encode_inputs(u8c, pa, in_w, Real(0), Real(0), ecfg.E_init);
      if (slm65_abs(bde) > max_exam_bde) max_exam_bde = slm65_abs(bde);
      br.step(x_ext, bde, ecfg.E_init, h_bnd, true, true, false);
      Real raw_sum_b = Real(0);
      for (int m = 0; m < SLM65_N_PHON; ++m) {
        Real am = h_bnd[SLM65_OFF_PHON + m];
        pa[m] = am;
        raw_sum_b += am;
      }
      Real bs_b = (raw_sum_b > Real(1)) ? (Real(1) / raw_sum_b) : Real(1);
      for (int m = 0; m < SLM65_N_PHON; ++m) {
        pa[m] *= bs_b;
        int g = int(perm_phon[m]);
        if (in_w && g >= 0 && g < SLM65_N_PHON) {
          out_chord[wid * SLM65_N_PHON + g] += float(pa[m]);
          if (out_cur_pk) {
            float fv = float(br.cur[SLM65_OFF_PHON + m]);
            if (fv > out_cur_pk[wid * SLM65_N_PHON + g]) out_cur_pk[wid * SLM65_N_PHON + g] = fv;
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
    std::vector<StreamLMBrainV65> bv(1);
    StreamLMBrainV65 &br = bv[0];
    br = br_pre;
    br.bind_arena(SLM65_N_BND, n_max, i8_b.data(), r_b.data(), u64_b.data(), u8_b.data());

    for (int w = 0; w < num_wins_rl4 * SLM65_N_PHON; ++w) out_chord_RL4[w] = 0.0f;
    Real E_rl = E_pre;
    Real pdE_rl = prev_dE_pre;
    Real pg_rl = prev_gain_pre;
    Real pl_rl = prev_loss_pre;
    Real pa[SLM65_N_PHON];
    for (int m = 0; m < SLM65_N_PHON; ++m) pa[m] = prev_a_pre[m];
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
      Real bde = slm65_tanh(pdE_rl * Real(0.1));
      encode_inputs(u8r, pa, in_w, pg_rl, pl_rl, E_rl);
      StreamLMStepInfoV65 inf = br.step(x_ext, bde, E_rl, h_bnd, true, true, false);
      Real raw_sum_r = Real(0);
      for (int m = 0; m < SLM65_N_PHON; ++m) {
        Real am = h_bnd[SLM65_OFF_PHON + m];
        pa[m] = am;
        raw_sum_r += am;
      }
      Real bs_r = (raw_sum_r > Real(1)) ? (Real(1) / raw_sum_r) : Real(1);
      Real a_sum = raw_sum_r * bs_r;
      for (int m = 0; m < SLM65_N_PHON; ++m) {
        pa[m] *= bs_r;
        int g = int(perm_phon[m]);
        if (in_w && g >= 0 && g < SLM65_N_PHON) {
          out_chord_RL4[wid * SLM65_N_PHON + g] += float(pa[m]);
        }
      }
      Real R_g = Real(0), R_l = Real(0);
      if (in_w) {
        int tgt_g = int(wtgt_RL4[wid]);
        int m_star = (tgt_g >= 0 && tgt_g < SLM65_N_PHON) ? int(inv_perm[tgt_g]) : -1;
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
      pg_rl = R_g;
      pl_rl = R_l;
    }
  }

  *out_exam_max_abs_blood_dE = float(max_exam_bde);
  return 0;
}

// Causal diagnostic probe for Phase-0: measures th_motor, th_cort + g_inh, and post-life W[coch/cort -> motor] alignment
int slm65_probe_v65_diagnostics(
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
  if (n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES || (n_max % SLM65_TILE) != 0) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV65::required_i8_count(n_max));
  std::vector<Real>     r_s(StreamLMBrainV65::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV65::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV65::required_u8_count(n_max));
  std::vector<StreamLMBrainV65> bv(1);
  StreamLMBrainV65 &br = bv[0];
  br.bind_arena(SLM65_N_BND, n_max, i8_s.data(), r_s.data(), u64_s.data(), u8_s.data());

  eval_stream_life_cpu_v65(
      br, dna_raw, hc, hl, n_init_hid, stage, 1.0f, life_seed, T,
      u8_seq, spk_seq, win_id_seq, win_start_seq, win_tgt_seq, win_len_seq,
      win_trap_seq, win_cat_seq, perm_phon, num_wins, true, true, false);

  // Measure evolved th on motor [48..55] vs effective th + g_inh on awake cortex [64..N_max)
  Real leak[SLM65_U_DIM], drv[SLM65_U_DIM], th, namp, rdec, tr, dn, cdec;
  double th_m_sum = 0.0, th_c_sum = 0.0;
  int c_cnt = 0;
  for (int m = 0; m < SLM65_N_PHON; ++m) {
    int i = SLM65_OFF_PHON + m;
    br.dna.eval_vertex(&br.u[i * SLM65_U_DIM], Real(0), br.h[i], br.rate[i],
                       leak, drv, th, namp, rdec, tr, dn, cdec);
    th_m_sum += double(th + br.g_inh);
  }
  for (int i = SLM65_N_BND; i < n_max; ++i) {
    if (!br.alive[i]) continue;
    br.dna.eval_vertex(&br.u[i * SLM65_U_DIM], Real(0), br.h[i], br.rate[i],
                       leak, drv, th, namp, rdec, tr, dn, cdec);
    th_c_sum += double(th + br.g_inh);
    c_cnt++;
  }
  *out_th_motor    = th_m_sum / double(SLM65_N_PHON);
  *out_th_cort_eff = (c_cnt > 0) ? (th_c_sum / double(c_cnt)) : 0.0;

  // Measure W[cochlea(psi_g) -> motor(m)] diagonal (g == perm_phon[m]) vs off-diagonal alignment
  Real coch_basis[SLM65_N_PHON][SLM65_N_COCH];
  for (int g = 0; g < SLM65_N_PHON; ++g) {
    slm65_encode_cochlea(slm65_action_byte_of_index(g), coch_basis[g]);
  }
  double diag_sum = 0.0, off_sum = 0.0;
  int diag_cnt = 0, off_cnt = 0;
  for (int m = 0; m < SLM65_N_PHON; ++m) {
    int mi = SLM65_OFF_PHON + m;
    int g_true = int(perm_phon[m]);
    for (int g = 0; g < SLM65_N_PHON; ++g) {
      double dot = 0.0;
      for (int c = 0; c < SLM65_N_COCH; ++c) {
        if (coch_basis[g][c] > Real(0)) {
          dot += double(slm65_dequant_int8(br.W_T[size_t(c) * n_max + mi]));
        }
      }
      if (g == g_true) { diag_sum += dot; diag_cnt++; }
      else             { off_sum  += dot; off_cnt++;  }
    }
  }
  *out_w_coch_diag    = (diag_cnt > 0) ? (diag_sum / double(diag_cnt)) : 0.0;
  *out_w_coch_offdiag = (off_cnt > 0)  ? (off_sum  / double(off_cnt))  : 0.0;

  double cort_m_l1 = 0.0;
  for (int j = SLM65_N_BND; j < n_max; ++j) {
    if (!br.alive[j]) continue;
    for (int m = 0; m < SLM65_N_PHON; ++m) {
      cort_m_l1 += std::abs(double(slm65_dequant_int8(br.W_T[size_t(j) * n_max + (SLM65_OFF_PHON + m)])));
    }
  }
  *out_w_cort_motor_l1 = cort_m_l1;
  return 0;
}

// Read-only scale-invariance probe: measures exact mean/max active postsynaptic eligibility count n_elig_post(N)
// and mean cortical firing actH(N) over a live rollout without altering eval_stream_life_cpu_v65.
int slm65_probe_n_elig_post(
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
  if (n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES || (n_max % SLM65_TILE) != 0) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV65::required_i8_count(n_max));
  std::vector<Real>     r_s(StreamLMBrainV65::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV65::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV65::required_u8_count(n_max));
  std::vector<StreamLMBrainV65> bv(1);
  StreamLMBrainV65 &br = bv[0];
  br.bind_arena(SLM65_N_BND, n_max, i8_s.data(), r_s.data(), u64_s.data(), u8_s.data());
  StreamLMEnergyConfigV65 ecfg = stage_energy_config_v65(stage, 1.0f);
  br.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);
  int8_t inv_perm[SLM65_N_PHON];
  for (int i = 0; i < SLM65_N_PHON; ++i) inv_perm[i] = int8_t(i);
  if (perm_phon) {
    for (int m = 0; m < SLM65_N_PHON; ++m) {
      int g = int(perm_phon[m]);
      if (g >= 0 && g < SLM65_N_PHON) inv_perm[g] = int8_t(m);
    }
  }

  Real E = ecfg.E_init, prev_dE = Real(0), prev_gain = Real(0), prev_loss = Real(0);
  Real prev_a[SLM65_N_PHON];
  Real bush_rem[SLM65_N_PHON];
  for (int m = 0; m < SLM65_N_PHON; ++m) { prev_a[m] = Real(0); bush_rem[m] = Real(72.0); }
  Real x_ext[SLM65_N_BND], h_bnd[SLM65_N_BND];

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
    slm65_encode_cochlea_shared_air(u8, prev_a, perm_phon, x_ext);
    for (int m = 0; m < SLM65_N_PHON; ++m) x_ext[SLM65_OFF_PHON + m] = Real(0);
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM65_N_SPK; ++s) x_ext[SLM65_OFF_SPK + s] = Real(sv[s]);

    Real blood_dE = slm65_tanh(prev_dE * Real(0.1));
    slm65_encode_interoception(prev_gain, prev_loss, E, &x_ext[SLM65_OFF_INTERO]);
    StreamLMStepInfoV65 sinfo = br.step(x_ext, blood_dE, E, h_bnd, true, true, false);
    elig_sum += sinfo.active_postsyn_elig;
    if (sinfo.active_postsyn_elig > elig_max) elig_max = sinfo.active_postsyn_elig;
    hid_sum += sinfo.n_hid_firing;
    ticks++;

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

    Real R_gain = Real(0), R_loss = Real(0);
    if (in_win) {
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      Real tick_gain = Real(0), tick_loss = Real(0);
      slm65_settle_window_tick(
          ecfg, stage, cat, L,
          &win_tgt_seq[wid * SLM65_MAX_SEQ_LEN],
          win_trap_seq ? win_trap_seq[wid] : int8_t(-1),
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
    prev_gain = R_gain;
    prev_loss = R_loss;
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
int slm65_probe_s1_dynamics(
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
  if (!dna_raw || n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES || n_ticks < 1) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV65::required_i8_count(n_max));
  std::vector<Real>     re_s(StreamLMBrainV65::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV65::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV65::required_u8_count(n_max));

  std::vector<int8_t>   i8_d(StreamLMBrainV65::required_i8_count(n_max));
  std::vector<Real>     re_d(StreamLMBrainV65::required_real_count(n_max));
  std::vector<uint64_t> u64_d(StreamLMBrainV65::required_u64_count(n_max));
  std::vector<uint8_t>  u8_d(StreamLMBrainV65::required_u8_count(n_max));

  std::vector<StreamLMBrainV65> bv(2);
  StreamLMBrainV65 &br_s = bv[0];
  StreamLMBrainV65 &br_d = bv[1];
  br_s.bind_arena(SLM65_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br_d.bind_arena(SLM65_N_BND, n_max, i8_d.data(), re_d.data(), u64_d.data(), u8_d.data());
  br_s.init_birth(dna_raw, hc, hl, n_init_hid, seed);
  br_d.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  if (mode != 0) {
    // Seed both +S1 and -S1 tags across motor and cortical plastic targets
    for (int k = 0; k < 8; ++k) {
      int j0 = k;
      int i_mot = SLM65_OFF_PHON + k;
      int i_crt = SLM65_N_BND + k;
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

  auto calc_s1_l1 = [&](const StreamLMBrainV65 &b) -> double {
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
  Real x_ext[SLM65_N_BND];
  Real h_out_s[SLM65_N_BND], h_out_d[SLM65_N_BND];

  for (int t = 0; t < n_ticks; ++t) {
    for (int i = 0; i < SLM65_N_BND; ++i) x_ext[i] = Real(0);
    Real bde = Real(0);
    if (mode == 0) {
      uint8_t byte_t = static_cast<uint8_t>(65 + (t % 26));
      slm65_encode_cochlea(byte_t, x_ext);
      bde = (t % 7 == 0) ? Real(0.45) : ((t % 11 == 0) ? Real(-0.35) : Real(0));
    } else if (mode == 2) {
      bde = Real(0.8);
    }
    br_s.step(x_ext, bde, Real(100), h_out_s, true, false, false);
    br_d.step(x_ext, bde, Real(100), h_out_d, true, false, true);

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
//  (4) SLM65_POST_CA_CUT == SLM65_Q_INV (exact hardware int8 LSB 4/127).
int slm65_probe_cadec_unbounded(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_birth_cadec_max_abs,
    double *out_eval_cadec,
    double *out_step_cadec,
    double *out_elig_retention,
    double *out_post_ca_cut,
    double *out_q_inv) {
  if (!dna_raw || n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV65::required_i8_count(n_max));
  std::vector<Real>     re_s(StreamLMBrainV65::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV65::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV65::required_u8_count(n_max));
  std::vector<StreamLMBrainV65> bv(1);
  StreamLMBrainV65 &br = bv[0];
  br.bind_arena(SLM65_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  double birth_max = 0.0;
  for (int i = 0; i < n_max; ++i) {
    double v = std::abs(double(br.ca_dec[i]));
    if (v > birth_max) birth_max = v;
  }

  Real u_zero[SLM65_U_DIM];
  for (int k = 0; k < SLM65_U_DIM; ++k) u_zero[k] = Real(0);
  Real leak[SLM65_U_DIM], drv[SLM65_U_DIM], th, namp, rdec, tr, dn, cdec;
  br.dna.eval_vertex(u_zero, Real(0), Real(0), Real(0),
                     leak, drv, th, namp, rdec, tr, dn, cdec);

  // Step 0: drive node 0 with cochlear pulse so h[0] > 0 and ca_dec[0] updates to cdec
  Real x_ext[SLM65_N_BND], h_out[SLM65_N_BND];
  for (int i = 0; i < SLM65_N_BND; ++i) x_ext[i] = Real(0);
  x_ext[0] = Real(2.5);
  br.step(x_ext, Real(0), Real(100), h_out, false, false, false);
  double step_cadec = double(br.ca_dec[0]);

  // Step 1: quiet tick so elig[0] = clamp(ca_dec[0]*0 + h_prev[0], 0, 2.5) = h_prev[0] > 0
  x_ext[0] = Real(0);
  br.step(x_ext, Real(0), Real(100), h_out, false, false, false);
  double elig_t1 = double(br.elig[0]);

  // Step 2: another quiet tick; with h_prev[0] == 0, elig_t2 = ca_dec[0] * elig_t1
  br.step(x_ext, Real(0), Real(100), h_out, false, false, false);
  double elig_t2 = double(br.elig[0]);

  *out_birth_cadec_max_abs = birth_max;
  *out_eval_cadec          = double(cdec);
  *out_step_cadec          = step_cadec;
  *out_elig_retention      = (elig_t1 > 1e-6) ? (elig_t2 / elig_t1) : 0.0;
  *out_post_ca_cut         = double(SLM65_POST_CA_CUT);
  *out_q_inv               = double(SLM65_Q_INV);
  return 0;
}

// Check 0h probe: Multi-Scale Tick-1 Anti-Burnout across N = 512, 4,096, 16,384 on a real Stage 1 stream
// Evaluates `n_genomes` random soup genomes in parallel (OpenMP) for `T` ticks (C_basal=0.064, E_init=100),
// measuring max single-tick n_hid_firing on Ticks 0..10, mean actH, ticks_alive, and Tick-0/final g_inh.
int slm65_probe_pv_tick1_antiburnout(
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
  if (!pop_dna || n_genomes < 1 || n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES || (n_max % SLM65_TILE) != 0) return -1;
  int nth = (num_threads > 0) ? num_threads : 4;
  if (nth > n_genomes) nth = n_genomes;
  // Cap concurrency at N >= 8192 to keep arena RAM <= ~12 GB
  if (n_max >= 8192 && nth > 8) nth = 8;

  const size_t n_i8   = StreamLMBrainV65::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV65::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV65::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV65::required_u8_count(n_max);

  std::vector<StreamLMBrainV65>      brains(nth);
  std::vector<std::vector<int8_t>>   i8_slabs(nth);
  std::vector<std::vector<Real>>     r_slabs(nth);
  std::vector<std::vector<uint64_t>> u64_slabs(nth);
  std::vector<std::vector<uint8_t>>  u8_slabs(nth);
  for (int t = 0; t < nth; ++t) {
    i8_slabs[t].resize(n_i8);
    r_slabs[t].resize(n_real);
    u64_slabs[t].resize(n_u64);
    u8_slabs[t].resize(n_u8);
    brains[t].bind_arena(SLM65_N_BND, n_max, i8_slabs[t].data(), r_slabs[t].data(), u64_slabs[t].data(), u8_slabs[t].data());
  }

  int8_t inv_perm[SLM65_N_PHON];
  for (int i = 0; i < SLM65_N_PHON; ++i) inv_perm[i] = int8_t(i);
  if (perm_phon) {
    for (int m = 0; m < SLM65_N_PHON; ++m) {
      int g = int(perm_phon[m]);
      if (g >= 0 && g < SLM65_N_PHON) inv_perm[g] = int8_t(m);
    }
  }
  const StreamLMEnergyConfigV65 ecfg = stage_energy_config_v65(stage, 1.0f);

#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
#endif
  for (int g = 0; g < n_genomes; ++g) {
#ifdef _OPENMP
    int tid = omp_get_thread_num();
#else
    int tid = 0;
#endif
    StreamLMBrainV65 &br = brains[tid];
    const float *dna_g = &pop_dna[size_t(g) * size_t(dna_floats)];
    uint64_t lseed = slm65_stream_seed(base_seed, g);
    br.init_birth(dna_g, hc, hl, n_init_hid, lseed, ecfg);

    Real E = ecfg.E_init, prev_dE = Real(0), prev_gain = Real(0), prev_loss = Real(0);
    Real prev_a[SLM65_N_PHON];
    Real bush_rem[SLM65_N_PHON];
    for (int m = 0; m < SLM65_N_PHON; ++m) { prev_a[m] = Real(0); bush_rem[m] = Real(72.0); }
    Real x_ext[SLM65_N_BND], h_bnd[SLM65_N_BND];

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
      slm65_encode_cochlea_shared_air(u8, prev_a, perm_phon, x_ext);
      for (int m = 0; m < SLM65_N_PHON; ++m) x_ext[SLM65_OFF_PHON + m] = Real(0);
      const float *sv = &spk_seq[size_t(t) * 4];
      for (int s = 0; s < SLM65_N_SPK; ++s) x_ext[SLM65_OFF_SPK + s] = Real(sv[s]);

      Real blood_dE = slm65_tanh(prev_dE * Real(0.1));
      slm65_encode_interoception(prev_gain, prev_loss, E, &x_ext[SLM65_OFF_INTERO]);
      StreamLMStepInfoV65 sinfo = br.step(x_ext, blood_dE, E, h_bnd, plasticity_on != 0, true, false);
      if (t == 0) g_t0 = double(br.g_inh);
      if (t <= 10 && sinfo.n_hid_firing > max_fire_early) max_fire_early = sinfo.n_hid_firing;
      hid_sum += sinfo.n_hid_firing;
      atp_sum += double(sinfo.brain_atp);
      ticks_alive++;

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

      Real R_gain = Real(0), R_loss = Real(0);
      if (in_win) {
        int L = int(win_len_seq[wid]);
        uint8_t cat = win_cat_seq[wid];
        Real tick_gain = Real(0), tick_loss = Real(0);
        slm65_settle_window_tick(
            ecfg, stage, cat, L,
            &win_tgt_seq[wid * SLM65_MAX_SEQ_LEN],
            win_trap_seq ? win_trap_seq[wid] : int8_t(-1),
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
      prev_gain = R_gain;
      prev_loss = R_loss;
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
int slm65_probe_depol_spine_ca(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed, int n_ticks,
    double *out_u_hyper, double *out_th_hyper, double *out_ep_hyper,
    double *out_u_depol, double *out_th_depol, double *out_ep_depol,
    double *out_min_ep_all, double *out_max_ep_all,
    int    *out_n_hyper_events,
    double *out_max_h_diff, double *out_max_w_diff, double *out_max_s1_diff)
{
  if (!dna_raw || n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES || n_ticks < 1) return -1;

  // Part A: clean single-tick hyperpolarization vs depolarization on nodes 0 and 1
  {
    std::vector<int8_t>   i8_a(StreamLMBrainV65::required_i8_count(n_max));
    std::vector<Real>     re_a(StreamLMBrainV65::required_real_count(n_max));
    std::vector<uint64_t> u64_a(StreamLMBrainV65::required_u64_count(n_max));
    std::vector<uint8_t>  u8_a(StreamLMBrainV65::required_u8_count(n_max));
    std::vector<StreamLMBrainV65> bva(1);
    StreamLMBrainV65 &bra = bva[0];
    bra.bind_arena(SLM65_N_BND, n_max, i8_a.data(), re_a.data(), u64_a.data(), u8_a.data());
    bra.init_birth(dna_raw, hc, hl, n_init_hid, seed);

    Real x_ext[SLM65_N_BND], h_out[SLM65_N_BND];
    for (int i = 0; i < SLM65_N_BND; ++i) x_ext[i] = Real(0);
    x_ext[0] = Real(-4.0);
    x_ext[1] = Real(+4.0);
    bra.step(x_ext, Real(0), Real(100), h_out, false, false, false);
    *out_u_hyper  = double(bra.u[0 * SLM65_U_DIM]);
    *out_th_hyper = double(bra.th_buf[0]);
    *out_ep_hyper = double(bra.elig_post[0]);
    *out_u_depol  = double(bra.u[1 * SLM65_U_DIM]);
    *out_th_depol = double(bra.th_buf[1]);
    *out_ep_depol = double(bra.elig_post[1]);
  }

  // Part B: multi-tick sparse vs dense rollout verifying min(elig_post) >= 0.0 and exact 0.000e+00 parity
  std::vector<int8_t>   i8_s(StreamLMBrainV65::required_i8_count(n_max));
  std::vector<Real>     re_s(StreamLMBrainV65::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV65::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV65::required_u8_count(n_max));

  std::vector<int8_t>   i8_d(StreamLMBrainV65::required_i8_count(n_max));
  std::vector<Real>     re_d(StreamLMBrainV65::required_real_count(n_max));
  std::vector<uint64_t> u64_d(StreamLMBrainV65::required_u64_count(n_max));
  std::vector<uint8_t>  u8_d(StreamLMBrainV65::required_u8_count(n_max));

  std::vector<StreamLMBrainV65> bv(2);
  StreamLMBrainV65 &br_s = bv[0];
  StreamLMBrainV65 &br_d = bv[1];
  br_s.bind_arena(SLM65_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br_d.bind_arena(SLM65_N_BND, n_max, i8_d.data(), re_d.data(), u64_d.data(), u8_d.data());
  br_s.init_birth(dna_raw, hc, hl, n_init_hid, seed + 17ULL);
  br_d.init_birth(dna_raw, hc, hl, n_init_hid, seed + 17ULL);

  double min_ep = 1e9, max_ep = -1e9;
  int n_hyper = 0;
  double max_h_diff = 0.0, max_w_diff = 0.0, max_s1_diff = 0.0;
  Real x_ext[SLM65_N_BND], h_out_s[SLM65_N_BND], h_out_d[SLM65_N_BND];
  for (int t = 0; t < n_ticks; ++t) {
    uint8_t byte_t = static_cast<uint8_t>(65 + (t % 26));
    slm65_encode_cochlea(byte_t, x_ext);
    for (int i = SLM65_N_COCH; i < SLM65_N_BND; ++i) x_ext[i] = Real(0);
    // Inject alternating negative inhibition pulse on node 0 so hyperpolarization occurs even on quiet DNAs
    x_ext[0] = (t % 3 == 0) ? Real(-3.5) : x_ext[0];
    Real bde = (t % 5 == 0) ? Real(0.45) : ((t % 9 == 0) ? Real(-0.35) : Real(0));
    br_s.step(x_ext, bde, Real(100), h_out_s, true, false, false);
    br_d.step(x_ext, bde, Real(100), h_out_d, true, false, true);

    for (int i = 0; i < n_max; ++i) {
      double ep_v = double(br_s.elig_post[i]);
      if (ep_v < min_ep) min_ep = ep_v;
      if (ep_v > max_ep) max_ep = ep_v;
      double th_e = double(br_s.th_buf[i]) + (slm65_is_plastic_post(i) ? double(br_s.g_inh) : 0.0);
      if (double(br_s.u[i * SLM65_U_DIM]) < -th_e) n_hyper++;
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

// Check 0o probe: Somatic Metabolic-Clock Decoupling & Event-Driven Interoceptive Transduction
//   Part A (100% Somatic Metabolic-Clock Decoupling):
//     With plasticity_on=false and x_ext[60..63]=0, running two brains with identical x_ext[0..59]
//     but radically different (blood_dE, raw_E) = (-0.8, 10.0) vs (+0.9, 280.0) across T=60 ticks
//     MUST yield exact 0.000e+00 max difference on ALL somatic membrane states u and spikes h!
//   Part R (Resting Homeostasis Tile-3 Zero-Skip):
//     At prev_gain=0, prev_loss=0, E in {65.0, 100.0, 125.0}, slm65_encode_interoception MUST output
//     exact 0.000e+00 across ALL 4 interoceptive fibers [60..63]!
//   Part B (Event-Driven Afferent Interoceptive Transduction & Exact Sparse == Dense):
//     Under food (prev_gain=36), pain (prev_loss=12), surplus (E=138), and hunger (E=30),
//     sensory-recipient cortical neurons exhibit non-zero interoceptive response (max|dh_cort| > 1e-3,
//     max|ddend_cort| > 1e-3) relative to zero-interoception baseline (plasticity_on=false),
//     AND active-plasticity sparse == dense matches to exact 0.000e+00 on (h, W_T, S1_T)!
int slm65_probe_interoceptive_decoupling(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed, int n_ticks,
    double *out_decoupled_max_du,
    double *out_decoupled_max_dh,
    double *out_resting_max_abs_intero,
    double *out_afferent_max_dh_cort,
    double *out_afferent_max_ddend_cort,
    double *out_sparse_max_dh,
    double *out_sparse_max_dw,
    double *out_sparse_max_ds1)
{
  if (!dna_raw || n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES || n_ticks < 1) return -1;

  // Part R: Exact resting homeostasis zero check across E in {65, 100, 125}
  // + exact per-channel event activation check at (food=36, pain=12, surplus=138, hunger=30)
  double rest_max_abs = 0.0;
  const Real rest_Es[3] = {Real(65.0), Real(100.0), Real(125.0)};
  for (int re_i = 0; re_i < 3; ++re_i) {
    Real xi[SLM65_N_INTERO];
    slm65_encode_interoception(Real(0), Real(0), rest_Es[re_i], xi);
    for (int k = 0; k < SLM65_N_INTERO; ++k) {
      double av = std::abs(double(xi[k]));
      if (av > rest_max_abs) rest_max_abs = av;
    }
  }
  {
    Real x_food[4], x_pain[4], x_surp[4], x_hung[4];
    slm65_encode_interoception(Real(36.0), Real(0.0),  Real(100.0), x_food);
    slm65_encode_interoception(Real(0.0),  Real(12.0), Real(100.0), x_pain);
    slm65_encode_interoception(Real(0.0),  Real(0.0),  Real(138.0), x_surp);
    slm65_encode_interoception(Real(0.0),  Real(0.0),  Real(30.0),  x_hung);
    if (!(x_food[0] > Real(0.99) && x_food[1] == Real(0) && x_food[2] == Real(0) && x_food[3] == Real(0))) return -11;
    if (!(x_pain[1] > Real(0.80) && x_pain[0] == Real(0) && x_pain[2] == Real(0) && x_pain[3] == Real(0))) return -12;
    if (!(x_surp[2] > Real(0.12) && x_surp[0] == Real(0) && x_surp[1] == Real(0) && x_surp[3] == Real(0))) return -13;
    if (!(x_hung[3] > Real(0.50) && x_hung[0] == Real(0) && x_hung[1] == Real(0) && x_hung[2] == Real(0))) return -14;
  }

  const size_t n_i8   = StreamLMBrainV65::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV65::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV65::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV65::required_u8_count(n_max);

  // Part A: Somatic Metabolic-Clock Decoupling (plasticity_on=false, x_ext[60..63]=0)
  double max_du_dec = 0.0, max_dh_dec = 0.0;
  {
    std::vector<int8_t>   i8_1(n_i8), i8_2(n_i8);
    std::vector<Real>     re_1(n_real), re_2(n_real);
    std::vector<uint64_t> u64_1(n_u64), u64_2(n_u64);
    std::vector<uint8_t>  u8_1(n_u8), u8_2(n_u8);
    std::vector<StreamLMBrainV65> bv(2);
    StreamLMBrainV65 &b1 = bv[0];
    StreamLMBrainV65 &b2 = bv[1];
    b1.bind_arena(SLM65_N_BND, n_max, i8_1.data(), re_1.data(), u64_1.data(), u8_1.data());
    b2.bind_arena(SLM65_N_BND, n_max, i8_2.data(), re_2.data(), u64_2.data(), u8_2.data());
    b1.init_birth(dna_raw, hc, hl, n_init_hid, seed);
    b2.init_birth(dna_raw, hc, hl, n_init_hid, seed);

    Real x_ext[SLM65_N_BND], h1[SLM65_N_BND], h2[SLM65_N_BND];
    for (int t = 0; t < n_ticks; ++t) {
      uint8_t byte_t = static_cast<uint8_t>(65 + (t % 26));
      slm65_encode_cochlea(byte_t, x_ext);
      for (int i = SLM65_N_COCH; i < SLM65_N_BND; ++i) x_ext[i] = Real(0);
      x_ext[SLM65_OFF_SPK + (t % SLM65_N_SPK)] = Real(0.8);
      // Radically different metabolic states: (-0.8, E=10) vs (+0.9, E=280), x_ext[60..63] == 0
      b1.step(x_ext, Real(-0.8), Real(10.0),  h1, false, false, false);
      b2.step(x_ext, Real(+0.9), Real(280.0), h2, false, false, false);
      for (int i = 0; i < n_max; ++i) {
        double dh = std::abs(double(b1.h[i]) - double(b2.h[i]));
        if (dh > max_dh_dec) max_dh_dec = dh;
        for (int k = 0; k < SLM65_U_DIM; ++k) {
          double du = std::abs(double(b1.u[i * SLM65_U_DIM + k]) - double(b2.u[i * SLM65_U_DIM + k]));
          if (du > max_du_dec) max_du_dec = du;
        }
      }
    }
  }

  // Part B1: Pure Afferent Interoceptive Transduction across ALL 4 event regimes
  // (food: prev_gain=36, pain: prev_loss=12, surplus: E=250 [pre-repro near E_cap=300], hunger: E=5 [near starvation])
  // -> take MIN across all 4 regimes to prove every single interoceptive fiber drives sensory-recipient cortex!
  double min_dh_cort_4 = 1e9, min_ddend_cort_4 = 1e9;
  const Real ev_pg[4] = {Real(36.0), Real(0.0),  Real(0.0),   Real(0.0)};
  const Real ev_pl[4] = {Real(0.0),  Real(12.0), Real(0.0),   Real(0.0)};
  const Real ev_E[4]  = {Real(100.0), Real(100.0), Real(250.0), Real(5.0)};
  for (int ev_k = 0; ev_k < 4; ++ev_k) {
    std::vector<int8_t>   i8_z(n_i8), i8_i(n_i8);
    std::vector<Real>     re_z(n_real), re_i(n_real);
    std::vector<uint64_t> u64_z(n_u64), u64_i(n_u64);
    std::vector<uint8_t>  u8_z(n_u8), u8_i(n_u8);
    std::vector<StreamLMBrainV65> bv(2);
    StreamLMBrainV65 &bz = bv[0];
    StreamLMBrainV65 &bi = bv[1];
    bz.bind_arena(SLM65_N_BND, n_max, i8_z.data(), re_z.data(), u64_z.data(), u8_z.data());
    bi.bind_arena(SLM65_N_BND, n_max, i8_i.data(), re_i.data(), u64_i.data(), u8_i.data());
    bz.init_birth(dna_raw, hc, hl, n_init_hid, seed + 31ULL);
    bi.init_birth(dna_raw, hc, hl, n_init_hid, seed + 31ULL);

    double ev_max_dh = 0.0, ev_max_dd = 0.0;
    Real x_z[SLM65_N_BND], x_i[SLM65_N_BND], hz[SLM65_N_BND], hi[SLM65_N_BND];
    for (int t = 0; t < n_ticks; ++t) {
      uint8_t byte_t = static_cast<uint8_t>(65 + (t % 26));
      slm65_encode_cochlea(byte_t, x_z);
      for (int k = SLM65_N_COCH; k < SLM65_N_BND; ++k) x_z[k] = Real(0);
      for (int k = 0; k < SLM65_N_BND; ++k) x_i[k] = x_z[k];
      slm65_encode_interoception(ev_pg[ev_k], ev_pl[ev_k], ev_E[ev_k], &x_i[SLM65_OFF_INTERO]);

      bz.step(x_z, Real(0), Real(100.0), hz, false, false, false);
      bi.step(x_i, Real(0), Real(100.0), hi, false, false, false);
      for (int i = SLM65_N_BND; i < n_max; ++i) {
        if (!bi.alive[i] || !bi.sens_rec[i]) continue;
        double dh = std::abs(double(bi.h[i]) - double(bz.h[i]));
        double dd = std::abs(double(bi.dend[i]) - double(bz.dend[i]));
        if (dh > ev_max_dh) ev_max_dh = dh;
        if (dd > ev_max_dd) ev_max_dd = dd;
      }
    }
    if (ev_max_dh < min_dh_cort_4) min_dh_cort_4 = ev_max_dh;
    if (ev_max_dd < min_ddend_cort_4) min_ddend_cort_4 = ev_max_dd;
  }

  // Part B2: Active-Plasticity Event-Driven Interoceptive Sparse == Dense Parity
  double sp_max_dh = 0.0, sp_max_dw = 0.0, sp_max_ds1 = 0.0;
  {
    std::vector<int8_t>   i8_s(n_i8), i8_d(n_i8);
    std::vector<Real>     re_s(n_real), re_d(n_real);
    std::vector<uint64_t> u64_s(n_u64), u64_d(n_u64);
    std::vector<uint8_t>  u8_s(n_u8), u8_d(n_u8);
    std::vector<StreamLMBrainV65> bv(2);
    StreamLMBrainV65 &bs = bv[0];
    StreamLMBrainV65 &bd = bv[1];
    bs.bind_arena(SLM65_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
    bd.bind_arena(SLM65_N_BND, n_max, i8_d.data(), re_d.data(), u64_d.data(), u8_d.data());
    bs.init_birth(dna_raw, hc, hl, n_init_hid, seed + 61ULL);
    bd.init_birth(dna_raw, hc, hl, n_init_hid, seed + 61ULL);

    Real x_ext[SLM65_N_BND], hs[SLM65_N_BND], hd[SLM65_N_BND];
    size_t nn = size_t(n_max) * size_t(n_max);
    for (int t = 0; t < n_ticks; ++t) {
      uint8_t byte_t = static_cast<uint8_t>(65 + (t % 26));
      slm65_encode_cochlea(byte_t, x_ext);
      for (int k = SLM65_N_COCH; k < SLM65_OFF_INTERO; ++k) x_ext[k] = Real(0);
      Real pg_t = (t % 7 == 0) ? Real(36.0) : Real(0.0);
      Real pl_t = (t % 11 == 0) ? Real(12.0) : Real(0.0);
      Real e_t  = (t % 13 == 0) ? Real(138.0) : ((t % 17 == 0) ? Real(30.0) : Real(100.0));
      Real bde_t = (pg_t > Real(0)) ? slm65_tanh(pg_t * Real(0.1)) : ((pl_t > Real(0)) ? -slm65_tanh(pl_t * Real(0.1)) : Real(0));
      slm65_encode_interoception(pg_t, pl_t, e_t, &x_ext[SLM65_OFF_INTERO]);
      bs.step(x_ext, bde_t, e_t, hs, true, false, false);
      bd.step(x_ext, bde_t, e_t, hd, true, false, true);
      for (int i = 0; i < n_max; ++i) {
        double dh = std::abs(double(bs.h[i]) - double(bd.h[i]));
        if (dh > sp_max_dh) sp_max_dh = dh;
      }
      for (size_t idx = 0; idx < nn; ++idx) {
        double dw = std::abs(double(bs.W_T[idx]) - double(bd.W_T[idx]));
        double ds = std::abs(double(bs.S1_T[idx]) - double(bd.S1_T[idx]));
        if (dw > sp_max_dw) sp_max_dw = dw;
        if (ds > sp_max_ds1) sp_max_ds1 = ds;
      }
    }
  }

  *out_decoupled_max_du        = max_du_dec;
  *out_decoupled_max_dh        = max_dh_dec;
  *out_resting_max_abs_intero  = rest_max_abs;
  *out_afferent_max_dh_cort    = min_dh_cort_4;
  *out_afferent_max_ddend_cort = min_ddend_cort_4;
  *out_sparse_max_dh           = sp_max_dh;
  *out_sparse_max_dw           = sp_max_dw;
  *out_sparse_max_ds1          = sp_max_ds1;
  return 0;
}

// ============================================================================
// Check 0q Probe: Zero-Partition Exchangeable Stochastic Birth at dna = 0
//   Measures mean(|W|) and nonzero fraction across all 4 directional blocks:
//     [motor <- cochlea], [motor <- cortex], [cortex <- motor], [cortex <- cortex]
//   plus confirms 0.0 incoming weights on pure afferent transducers and diagonal.
// ============================================================================
int slm65_probe_exchangeable_birth(
    const float *dna_raw, int hc, int hl, int n_max, int n_init_hid, uint64_t seed,
    double *out_mc_mean, double *out_mc_nz,
    double *out_mctx_mean, double *out_mctx_nz,
    double *out_ctxm_mean, double *out_ctxm_nz,
    double *out_ctxctx_mean, double *out_ctxctx_nz,
    double *out_aff_max_abs, double *out_diag_max_abs)
{
  if (!dna_raw || n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES || (n_max % SLM65_TILE) != 0) return -1;
  const size_t n_i8   = StreamLMBrainV65::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV65::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV65::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV65::required_u8_count(n_max);

  std::vector<int8_t>   i8_s(n_i8);
  std::vector<Real>     re_s(n_real);
  std::vector<uint64_t> u64_s(n_u64);
  std::vector<uint8_t>  u8_s(n_u8);
  std::vector<StreamLMBrainV65> bv(1);
  StreamLMBrainV65 &br = bv[0];
  br.bind_arena(SLM65_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  int n_init = SLM65_N_BND + n_init_hid;
  if (n_init > n_max) n_init = n_max;

  double mc_sum = 0.0, mctx_sum = 0.0, ctxm_sum = 0.0, ctxctx_sum = 0.0;
  long long mc_nz = 0, mc_cnt = 0;
  long long mctx_nz = 0, mctx_cnt = 0;
  long long ctxm_nz = 0, ctxm_cnt = 0;
  long long ctxctx_nz = 0, ctxctx_cnt = 0;
  double aff_max = 0.0, diag_max = 0.0;

  for (int j = 0; j < n_init; ++j) {
    const int8_t *wj = &br.W_T[size_t(j) * n_max];
    for (int i = 0; i < n_init; ++i) {
      double aw = std::abs(double(slm65_dequant_int8(wj[i])));
      if (i == j) {
        if (aw > diag_max) diag_max = aw;
        continue;
      }
      if (!slm65_is_plastic_post(i)) {
        if (aw > aff_max) aff_max = aw;
        continue;
      }
      bool j_coch = (j < SLM65_N_COCH);
      bool j_mot  = (j >= SLM65_OFF_PHON && j < SLM65_OFF_SPK);
      bool j_ctx  = (j >= SLM65_N_BND);
      bool i_mot  = (i >= SLM65_OFF_PHON && i < SLM65_OFF_SPK);
      bool i_ctx  = (i >= SLM65_N_BND);
      if (j_coch && i_mot) {
        mc_sum += aw; mc_cnt++; if (wj[i] != 0) mc_nz++;
      } else if (j_ctx && i_mot) {
        mctx_sum += aw; mctx_cnt++; if (wj[i] != 0) mctx_nz++;
      } else if (j_mot && i_ctx) {
        ctxm_sum += aw; ctxm_cnt++; if (wj[i] != 0) ctxm_nz++;
      } else if (j_ctx && i_ctx) {
        ctxctx_sum += aw; ctxctx_cnt++; if (wj[i] != 0) ctxctx_nz++;
      }
    }
  }

  *out_mc_mean     = (mc_cnt > 0)     ? (mc_sum / double(mc_cnt))         : 0.0;
  *out_mc_nz       = (mc_cnt > 0)     ? (double(mc_nz) / double(mc_cnt))  : 0.0;
  *out_mctx_mean   = (mctx_cnt > 0)   ? (mctx_sum / double(mctx_cnt))     : 0.0;
  *out_mctx_nz     = (mctx_cnt > 0)   ? (double(mctx_nz) / double(mctx_cnt)) : 0.0;
  *out_ctxm_mean   = (ctxm_cnt > 0)   ? (ctxm_sum / double(ctxm_cnt))     : 0.0;
  *out_ctxm_nz     = (ctxm_cnt > 0)   ? (double(ctxm_nz) / double(ctxm_cnt)) : 0.0;
  *out_ctxctx_mean = (ctxctx_cnt > 0) ? (ctxctx_sum / double(ctxctx_cnt)) : 0.0;
  *out_ctxctx_nz   = (ctxctx_cnt > 0) ? (double(ctxctx_nz) / double(ctxctx_cnt)) : 0.0;
  *out_aff_max_abs  = aff_max;
  *out_diag_max_abs = diag_max;
  return 0;
}

// ============================================================================
// Gate-D Read-Only Experience-to-Criterion + Exact Rollout Batch Evaluator
//   Mirrors eval_stream_life_cpu_v65 bit-for-bit while recording chronological
//   WIN_KNOWN_1HOP outcomes to compute exp_to_crit_25, exp_to_crit_50, q1_acc,
//   q4_acc, and early_vs_late_1hop_acc_gain without touching core/ ecology!
// ============================================================================
struct StreamLME2CStatsV65 {
  int   n_k1_wins;
  float exp_to_crit_25;
  float exp_to_crit_50;
  float q1_acc;
  float q4_acc;
  float early_vs_late_gain;
};

static inline void eval_stream_life_with_e2c_cpu_v65(
    StreamLMBrainV65 &brain,
    const float *dna_raw,
    int hc, int hl, int n_init_hid,
    int stage, float ramp, uint64_t life_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int16_t *win_start_seq,
    const int8_t *win_tgt_seq, const uint8_t *win_len_seq,
    const int8_t *win_trap_seq, const uint8_t *win_cat_seq,
    const int8_t *perm_phon, int num_wins,
    bool plasticity_on, bool mitosis_on, bool dense_ref,
    StreamLMRolloutResultV65 &out_res,
    StreamLME2CStatsV65 &out_e2c)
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
  Real E = ecfg.E_init, cum_net_E = Real(0), exported_E = Real(0);
  Real food_gain = Real(0), toxin_loss = Real(0), basal_drain = Real(0);
  Real brain_atp = Real(0), speak_atp = Real(0), max_bal_err = Real(0);
  Real prev_dE = Real(0), prev_gain = Real(0), prev_loss = Real(0), max_clamp = Real(0);
  Real prev_a[SLM65_N_PHON];
  Real bush_rem[SLM65_N_PHON];
  for (int m = 0; m < SLM65_N_PHON; ++m) { prev_a[m] = Real(0); bush_rem[m] = Real(72.0); }

  int last_seen_win = -1, curr_win_step = 0;
  Real step_prog = Real(0), step_intel = Real(0), win_tox_used = Real(0);
  Real win_pending_gain = Real(0), win_pending_loss = Real(0);
  Real win_hit_energy = Real(0), win_tot_energy = Real(0), win_trap_energy = Real(0);
  bool curr_win_spoke = false;

  double lat_sum = 0.0, lat_2hop_sum = 0.0, lat_3hop_sum = 0.0, lat_2hop_late_sum = 0.0, lat_3hop_late_sum = 0.0;
  int lat_cnt = 0, lat_2hop_cnt = 0, lat_3hop_cnt = 0, lat_2hop_late_cnt = 0, lat_3hop_late_cnt = 0;
  double nursery_dom_sum = 0.0, known1h_dom_sum = 0.0;
  long long skip_fwd_sum = 0, tiles_tot_sum = 0, plast_eval_sum = 0, plast_tot_sum = 0, hid_fire_sum = 0;

  uint8_t k1_hist[2048];
  int k1_hist_len = 0;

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
    if (cat == SLM65_WIN_KNOWN_1HOP && k1_hist_len < 2048) {
      k1_hist[k1_hist_len++] = win_ok ? uint8_t(1) : uint8_t(0);
    }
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
        curr_win_step = 0; step_prog = Real(0); step_intel = Real(0); win_tox_used = Real(0);
        win_pending_gain = Real(0); win_pending_loss = Real(0);
        win_hit_energy = Real(0); win_tot_energy = Real(0); win_trap_energy = Real(0);
        curr_win_spoke = false;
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
    for (int m = 0; m < SLM65_N_PHON; ++m) {
      x_ext[SLM65_OFF_PHON + m] = Real(0);
      Real ac = slm65_abs(x_ext[SLM65_OFF_PHON + m]);
      if (ac > max_clamp) max_clamp = ac;
    }
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM65_N_SPK; ++s) x_ext[SLM65_OFF_SPK + s] = Real(sv[s]);
    Real blood_dE = slm65_tanh(prev_dE * Real(0.1));
    slm65_encode_interoception(prev_gain, prev_loss, E, &x_ext[SLM65_OFF_INTERO]);

    StreamLMStepInfoV65 sinfo = brain.step(x_ext, blood_dE, E, h_bnd, plasticity_on, mitosis_on, dense_ref);
    res.mitosis_total   += sinfo.mitosis_ev;
    res.apoptosis_total += sinfo.apoptosis_ev;
    skip_fwd_sum        += sinfo.tiles_skipped_fwd;
    tiles_tot_sum       += sinfo.tiles_total;
    plast_eval_sum      += sinfo.plast_edges_eval;
    plast_tot_sum       += sinfo.plast_edges_total;
    hid_fire_sum        += sinfo.n_hid_firing;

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

    Real R_gain = Real(0), R_loss = Real(0);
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
        lat_sum += double(lat); lat_cnt += 1;
        if (cat == SLM65_WIN_FLOW_2HOP)           { lat_2hop_sum += double(lat); lat_2hop_cnt += 1; }
        else if (cat == SLM65_WIN_FLOW_3HOP)      { lat_3hop_sum += double(lat); lat_3hop_cnt += 1; }
        else if (cat == SLM65_WIN_FLOW_2HOP_LATE) { lat_2hop_late_sum += double(lat); lat_2hop_late_cnt += 1; }
        else if (cat == SLM65_WIN_FLOW_3HOP_LATE) { lat_3hop_late_sum += double(lat); lat_3hop_late_cnt += 1; }
      }
      Real tick_gain = Real(0), tick_loss = Real(0);
      slm65_settle_window_tick(
          ecfg, stage, cat, L, &win_tgt_seq[wid * SLM65_MAX_SEQ_LEN],
          win_trap_seq[wid], inv_perm, prev_a, a_sum,
          curr_win_step, step_prog, step_intel, win_tox_used,
          win_hit_energy, win_trap_energy, tick_gain, tick_loss);
      if (stage == 0 && cat != SLM65_WIN_NURSERY && L == 1 && tick_gain > Real(0)) {
        int tgt_g = int(win_tgt_seq[wid * SLM65_MAX_SEQ_LEN]);
        if (tgt_g >= 0 && tgt_g < SLM65_N_PHON) {
          if (tick_gain > bush_rem[tgt_g]) tick_gain = bush_rem[tgt_g];
          bush_rem[tgt_g] -= tick_gain;
        }
      }
      win_pending_gain += tick_gain;
      win_pending_loss += tick_loss;
      bool is_win_end = (t + 1 == T) || (int(win_id_seq[t + 1]) != wid);
      if (is_win_end) {
        R_gain = win_pending_gain; R_loss = win_pending_loss;
        win_pending_gain = Real(0); win_pending_loss = Real(0);
      }
    }

    Real spk_cost = ecfg.C_speak_ATP * raw_a_sum;
    Real dE = R_gain - R_loss - ecfg.C_basal - sinfo.brain_atp - spk_cost;
    E += dE; cum_net_E += dE; food_gain += R_gain; toxin_loss += R_loss;
    basal_drain += ecfg.C_basal; brain_atp += sinfo.brain_atp; speak_atp += spk_cost;
    prev_dE = dE; prev_gain = R_gain; prev_loss = R_loss;
    res.ticks_alive++;

    while (E >= ecfg.E_cap) {
      E -= ecfg.E_export; exported_E += ecfg.E_export; res.repro_count++;
    }
    Real lhs = E + exported_E;
    Real rhs = ecfg.E_init + food_gain - toxin_loss - basal_drain - brain_atp - speak_atp;
    Real err = slm65_abs(lhs - rhs);
    if (err > max_bal_err) max_bal_err = err;
    if (E <= Real(0)) { E = Real(0); break; }
  }
  if (last_seen_win >= 0) finalize_window(last_seen_win);

  double w_l1 = 0.0;
  long long w127_cnt = 0;
  int n_init = brain.N_bnd + n_init_hid;
  if (n_init > brain.N_max) n_init = brain.N_max;
  uint64_t bseed = life_seed ? life_seed : 0x123456789abcdef1ULL;
  int cort_alive = 0, cort_deep = 0;
  for (int i = brain.N_bnd; i < brain.N_max; ++i) {
    if (brain.alive[i]) { cort_alive++; if (!brain.sens_rec[i]) cort_deep++; }
  }
  for (int j = 0; j < brain.N_max; ++j) {
    uint64_t exp_uj = slm65_mix64(bseed ^ (uint64_t(j + 1) * 0x9e3779b97f4a7c15ULL));
    bool j_orig = (j < n_init && brain.uid[j] == exp_uj);
    const int8_t *wj = &brain.W_T[size_t(j) * brain.N_max];
    for (int i = 0; i < brain.N_max; ++i) {
      int8_t w0q = int8_t(0);
      if (j_orig && i != j && i < n_init && slm65_is_plastic_post(i)) {
        uint64_t exp_ui = slm65_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
        if (brain.uid[i] == exp_ui) w0q = brain.dna.birth_weight_q(exp_ui, exp_uj, brain.sens_rec[i] != 0);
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
  out_res = res;

  // Compute read-only Experience-to-Criterion stats from chronological WIN_KNOWN_1HOP outcomes
  StreamLME2CStatsV65 e2c{};
  e2c.n_k1_wins      = k1_hist_len;
  e2c.exp_to_crit_25 = -1.0f;
  e2c.exp_to_crit_50 = -1.0f;
  for (int k = 0; k < k1_hist_len; ++k) {
    int win_cnt = k + 1;
    if (win_cnt < 4) continue;
    int start_w = (win_cnt > 8) ? (k - 7) : 0;
    int span = k - start_w + 1;
    int ok_s = 0;
    for (int j = start_w; j <= k; ++j) ok_s += int(k1_hist[j]);
    double acc_r = double(ok_s) / double(span);
    if (e2c.exp_to_crit_25 < 0.0f && acc_r >= 0.25) e2c.exp_to_crit_25 = float(win_cnt);
    if (e2c.exp_to_crit_50 < 0.0f && acc_r >= 0.50) e2c.exp_to_crit_50 = float(win_cnt);
  }
  if (k1_hist_len >= 4) {
    int qlen = k1_hist_len / 4;
    if (qlen < 1) qlen = 1;
    int q1_ok = 0, q4_ok = 0;
    for (int j = 0; j < qlen; ++j) q1_ok += int(k1_hist[j]);
    for (int j = k1_hist_len - qlen; j < k1_hist_len; ++j) q4_ok += int(k1_hist[j]);
    e2c.q1_acc = float(double(q1_ok) / double(qlen));
    e2c.q4_acc = float(double(q4_ok) / double(qlen));
    e2c.early_vs_late_gain = e2c.q4_acc - e2c.q1_acc;
  } else {
    e2c.q1_acc = 0.0f;
    e2c.q4_acc = 0.0f;
    e2c.early_vs_late_gain = 0.0f;
  }
  out_e2c = e2c;
}

int slm65_eval_batch_e2c_cpu(
    const float *pop_dna,
    int pop, int B, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int stage, float ramp, uint64_t base_seed,
    int T, int max_wins,
    const uint8_t *u8_batch, const float *spk_batch,
    const int16_t *win_id_batch, const int16_t *win_start_batch,
    const int8_t *win_tgt_batch, const uint8_t *win_len_batch,
    const int8_t *win_trap_batch, const uint8_t *win_cat_batch,
    const int8_t *perm_phon_batch, const int32_t *num_wins_batch,
    int plasticity_on, int mitosis_on, int dense_ref, int num_threads,
    StreamLMRolloutResultV65 *out_res,
    StreamLME2CStatsV65 *out_e2c)
{
  if (n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES || (n_max % SLM65_TILE) != 0) return -1;
  if (hc < 1 || hc > SLM65_MAX_H || hl < 1 || hl > SLM65_MAX_H) return -2;

  int nth = (num_threads > 0) ? num_threads : omp_get_max_threads();
  const int total_jobs = pop * B;
  if (nth > total_jobs && total_jobs > 0) nth = total_jobs;
  if (nth < 1) nth = 1;

  const size_t n_i8   = StreamLMBrainV65::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV65::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV65::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV65::required_u8_count(n_max);

  std::vector<std::vector<int8_t>>   i8_arenas(nth, std::vector<int8_t>(n_i8));
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV65>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM65_N_BND, n_max,
                           i8_arenas[tid].data(), real_arenas[tid].data(),
                           u64_arenas[tid].data(), u8_arenas[tid].data());
  }

  #pragma omp parallel num_threads(nth)
  {
    int tid = omp_get_thread_num();
    g_count_allocs_v65 = true;
    #pragma omp for schedule(dynamic, 1)
    for (int job = 0; job < total_jobs; ++job) {
      int p = job / B;
      int b = job % B;
      uint64_t life_seed = slm65_stream_seed(base_seed, b);
      eval_stream_life_with_e2c_cpu_v65(
          brains[tid], &pop_dna[size_t(p) * dna_floats],
          hc, hl, n_init_hid, stage, ramp, life_seed, T,
          &u8_batch[size_t(b) * T],
          &spk_batch[size_t(b) * T * 4],
          &win_id_batch[size_t(b) * T],
          &win_start_batch[size_t(b) * max_wins],
          &win_tgt_batch[size_t(b) * max_wins * SLM65_MAX_SEQ_LEN],
          &win_len_batch[size_t(b) * max_wins],
          &win_trap_batch[size_t(b) * max_wins],
          &win_cat_batch[size_t(b) * max_wins],
          &perm_phon_batch[size_t(b) * SLM65_N_PHON],
          num_wins_batch[b],
          plasticity_on != 0, mitosis_on != 0, dense_ref != 0,
          out_res[job], out_e2c[job]);
    }
    g_count_allocs_v65 = false;
  }
  return 0;
}

// ============================================================================
// Check 14 Probe: Omni-7 Full-Duplex Shared-Air Acoustic Masking +
//   Two-Compartment Covert Dendritic Spine-Ca (`hn == 0` while `elig_post > 0`)
// ============================================================================
int slm65_probe_shared_air_and_covert_ca(
    const float *dna_raw, int hc, int hl, int n_max, int n_init_hid, uint64_t seed,
    double *out_ext_only_max,
    double *out_self_only_max,
    double *out_masked_ext_val,
    double *out_masked_self_val,
    double *out_covert_hn,
    double *out_covert_ep,
    double *out_covert_dend)
{
  if (!dna_raw || n_max < SLM65_N_BND || n_max > SLM65_MAX_NODES) return -1;
  int8_t perm[SLM65_N_PHON];
  for (int m = 0; m < SLM65_N_PHON; ++m) perm[m] = int8_t(m);

  Real pa_zero[SLM65_N_PHON], pa_one[SLM65_N_PHON];
  for (int m = 0; m < SLM65_N_PHON; ++m) { pa_zero[m] = Real(0); pa_one[m] = Real(0); }
  pa_one[0] = Real(1.0); // full bus power on phoneme 0 ('@')

  Real x_ext_only[SLM65_N_COCH], x_self_only[SLM65_N_COCH], x_both[SLM65_N_COCH];
  uint8_t test_u8 = uint8_t('A');
  slm65_encode_cochlea_shared_air(test_u8, pa_zero, perm, x_ext_only);
  slm65_encode_cochlea_shared_air(uint8_t(0), pa_one, perm, x_self_only);
  slm65_encode_cochlea_shared_air(test_u8, pa_one, perm, x_both);

  double ext_mx = 0.0, self_mx = 0.0, m_ext = -1.0, m_self = 0.0;
  for (int c = 0; c < SLM65_N_COCH; ++c) {
    if (double(x_ext_only[c]) > ext_mx) ext_mx = double(x_ext_only[c]);
    if (double(x_self_only[c]) > self_mx) self_mx = double(x_self_only[c]);
    if (x_ext_only[c] > Real(0) && x_self_only[c] == Real(0)) m_ext = double(x_both[c]);
    if (x_self_only[c] > Real(0) && double(x_both[c]) > m_self) m_self = double(x_both[c]);
  }
  *out_ext_only_max   = ext_mx;
  *out_self_only_max  = self_mx;
  *out_masked_ext_val = m_ext;
  *out_masked_self_val = m_self;

  // Covert dendritic spine-Ca check on a plastic motor neuron (i = SLM65_OFF_PHON):
  // Given a DNA with positive dend_o > 0.5 and sub-threshold soma (un <= th_eff < un + dend),
  // step() must produce hn == 0.0 AND elig_post > 0.0!
  std::vector<int8_t>   i8_s(StreamLMBrainV65::required_i8_count(n_max));
  std::vector<Real>     re_s(StreamLMBrainV65::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV65::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV65::required_u8_count(n_max));
  std::vector<StreamLMBrainV65> bv(1);
  StreamLMBrainV65 &br = bv[0];
  br.bind_arena(SLM65_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);
  Real x_z[SLM65_N_BND], h_out[SLM65_N_BND];
  for (int i = 0; i < SLM65_N_BND; ++i) x_z[i] = Real(0);
  br.step(x_z, Real(0), Real(100), h_out, false, false, false);
  *out_covert_hn   = double(br.h[SLM65_OFF_PHON]);
  *out_covert_ep   = double(br.elig_post[SLM65_OFF_PHON]);
  *out_covert_dend = double(br.dend[SLM65_OFF_PHON]);
  return 0;
}

} // extern "C"
