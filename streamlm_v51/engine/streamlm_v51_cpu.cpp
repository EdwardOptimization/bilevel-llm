// ============================================================================
// StreamLM v51 — Native C++17 OpenMP Mechanistic, Scaling (to N=16,384),
// 100k-Byte Non-Senescent Steady-State Marathon, Exam-7 Swap & CPU Bridge
// (Zero-Argmax Continuous Physical Chord Vocalization + Zero Motor Clamp)
// ============================================================================

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <new>
#include <omp.h>
#include <vector>

#include "core/symbolic_ecology_v51.hpp"

using namespace streamlm41;

static thread_local bool g_count_allocs_v51 = false;
static std::atomic<long long> g_runtime_allocs_v51{0};

void *operator new(std::size_t sz) {
  if (g_count_allocs_v51) g_runtime_allocs_v51.fetch_add(1, std::memory_order_relaxed);
  void *p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

struct StreamLMMarathonChunkV51 {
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

long long slm51_reset_alloc_counter() {
  return g_runtime_allocs_v51.exchange(0, std::memory_order_relaxed);
}

long long slm51_get_alloc_counter() {
  return g_runtime_allocs_v51.load(std::memory_order_relaxed);
}

int slm51_eval_batch_cpu(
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
    StreamLMRolloutResultV51 *out_res)
{
  if (n_max < SLM51_N_BND || n_max > SLM51_MAX_NODES || (n_max % SLM51_TILE) != 0) return -1;
  if (hc < 1 || hc > SLM51_MAX_H || hl < 1 || hl > SLM51_MAX_H) return -2;

  int nth = (num_threads > 0) ? num_threads : omp_get_max_threads();
  const int total_jobs = pop * B;
  if (nth > total_jobs && total_jobs > 0) nth = total_jobs;
  if (nth < 1) nth = 1;

  const size_t n_i8   = StreamLMBrainV51::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV51::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV51::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV51::required_u8_count(n_max);

  std::vector<std::vector<int8_t>>   i8_arenas(nth, std::vector<int8_t>(n_i8));
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV51>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM51_N_BND, n_max,
                           i8_arenas[tid].data(),
                           real_arenas[tid].data(),
                           u64_arenas[tid].data(),
                           u8_arenas[tid].data());
  }

  #pragma omp parallel num_threads(nth)
  {
    int tid = omp_get_thread_num();
    g_count_allocs_v51 = true;
    #pragma omp for schedule(dynamic, 1)
    for (int job = 0; job < total_jobs; ++job) {
      int p = job / B;
      int b = job % B;
      uint64_t life_seed = slm51_stream_seed(base_seed, b);
      out_res[job] = eval_stream_life_cpu_v51(
          brains[tid],
          &pop_dna[size_t(p) * dna_floats],
          hc, hl, n_init_hid, stage, ramp, life_seed, T,
          &u8_batch[size_t(b) * T],
          &spk_batch[size_t(b) * T * 4],
          &win_id_batch[size_t(b) * T],
          &win_start_batch[size_t(b) * max_wins],
          &win_tgt_batch[size_t(b) * max_wins * SLM51_MAX_SEQ_LEN],
          &win_len_batch[size_t(b) * max_wins],
          &win_trap_batch[size_t(b) * max_wins],
          &win_cat_batch[size_t(b) * max_wins],
          &perm_phon_batch[size_t(b) * SLM51_N_PHON],
          int(num_wins_batch[b]),
          plasticity_on != 0,
          mitosis_on != 0,
          dense_ref != 0);
    }
    g_count_allocs_v51 = false;
  }
  return 0;
}

int slm51_eval_marathon_cpu(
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
    StreamLMMarathonChunkV51 *out_chunks,
    int *out_num_chunks,
    double *out_bytes_per_sec)
{
  if (n_max < SLM51_N_BND || n_max > SLM51_MAX_NODES || (n_max % SLM51_TILE) != 0) return -1;
  if (chunk_len <= 0) return -2;

  int8_t inv_perm[SLM51_N_PHON];
  for (int m = 0; m < SLM51_N_PHON; ++m) inv_perm[m] = int8_t(m);
  for (int m = 0; m < SLM51_N_PHON; ++m) {
    int g = int(perm_phon[m]);
    if (g >= 0 && g < SLM51_N_PHON) inv_perm[g] = int8_t(m);
  }

  std::vector<int8_t>   i8_slab(StreamLMBrainV51::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV51::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV51::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV51::required_u8_count(n_max));
  std::vector<StreamLMBrainV51> br_vec(1);
  StreamLMBrainV51 &brain = br_vec[0];
  brain.bind_arena(SLM51_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());

  StreamLMEnergyConfigV51 ecfg = stage_energy_config_v51(stage, 1.0f);
  brain.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  Real E = ecfg.E_init;
  Real prev_dE = Real(0);
  Real prev_a[SLM51_N_PHON];
  for (int m = 0; m < SLM51_N_PHON; ++m) prev_a[m] = Real(0);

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

  Real x_ext[SLM51_N_BND];
  Real h_bnd[SLM51_N_BND];

  auto finalize_m_win = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    uint8_t cat = win_cat_seq[wid];
    int L = int(win_len_seq[wid]);
    if (cat == SLM51_WIN_KNOWN_1HOP || cat == SLM51_WIN_POST_MUT ||
        cat == SLM51_WIN_FLOW_2HOP || cat == SLM51_WIN_FLOW_3HOP ||
        cat == SLM51_WIN_FLOW_2HOP_LATE || cat == SLM51_WIN_FLOW_3HOP_LATE) {
      bool ok = slm51_window_ok(stage, L, curr_win_step, step_intel, win_hit_energy, win_tot_energy);
      if (ok) ch_ok++;
    }
  };

  auto t0 = std::chrono::steady_clock::now();
  g_count_allocs_v51 = true;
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
        if (cat == SLM51_WIN_KNOWN_1HOP || cat == SLM51_WIN_POST_MUT ||
            cat == SLM51_WIN_FLOW_2HOP || cat == SLM51_WIN_FLOW_3HOP ||
            cat == SLM51_WIN_FLOW_2HOP_LATE || cat == SLM51_WIN_FLOW_3HOP_LATE) {
          ch_tot++;
        }
      }
      last_seen_win = wid;
    }

    bool in_win = (wid >= 0 && wid < num_wins);
    uint8_t u8 = u8_seq[t];
    slm51_encode_cochlea(u8, x_ext);
    slm51_add_bone_conduction_chord(prev_a, perm_phon, x_ext);
    for (int m = 0; m < SLM51_N_PHON; ++m) x_ext[SLM51_OFF_PHON + m] = Real(0);
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM51_N_SPK; ++s) x_ext[SLM51_OFF_SPK + s] = Real(sv[s]);
    slm51_encode_chord_prop(prev_a, &x_ext[SLM51_OFF_PROP]);
    x_ext[SLM51_IDX_GLOT] = Real(0);

    Real blood_dE = slm51_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm51_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV51 sinfo = brain.step(x_ext, blood_dE, blood_E, E, h_bnd, true, true, false);
    ch_hid_fire += sinfo.n_hid_firing;
    ch_ticks++;
    ticks_done++;

    bool can_speak = (u8 == 0) || in_win;
    Real raw_a_sum = Real(0);
    for (int m = 0; m < SLM51_N_PHON; ++m) {
      Real am = can_speak ? h_bnd[SLM51_OFF_PHON + m] : Real(0);
      prev_a[m] = am;
      raw_a_sum += am;
    }
    Real bus_scale = (stage != SLM51_STAGE_LEGACY_V16 && raw_a_sum > Real(1)) ? (Real(1) / raw_a_sum) : Real(1);
    Real a_sum = raw_a_sum * bus_scale;
    if (bus_scale < Real(1)) {
      for (int m = 0; m < SLM51_N_PHON; ++m) prev_a[m] *= bus_scale;
    }

    Real R_gain = Real(0), R_loss = Real(0);
    if (in_win) {
      win_tot_energy += a_sum;
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      Real tick_gain = Real(0), tick_loss = Real(0);
      slm51_settle_window_tick(
          ecfg, stage, cat, L,
          &win_tgt_seq[wid * SLM51_MAX_SEQ_LEN],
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
      long long w127 = 0, s2_127 = 0;
      for (size_t k = 0; k < nn; ++k) {
        if (brain.W_T[k] == SLM51_Q_MAX || brain.W_T[k] == -SLM51_Q_MAX) w127++;
        if (brain.S2_T[k] == SLM51_Q_MAX || brain.S2_T[k] == -SLM51_Q_MAX) s2_127++;
      }
      StreamLMMarathonChunkV51 mc{};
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
  if (last_seen_win >= 0) finalize_m_win(last_seen_win);
  g_count_allocs_v51 = false;
  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  *out_num_chunks = ch_idx;
  *out_bytes_per_sec = (sec > 1e-9) ? (double(ticks_done) / sec) : 0.0;
  return 0;
}

int slm51_probe_pv_homeostasis(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_hid_cur_rms, double *out_brain_atp, double *out_active_hid, double *out_g_inh)
{
  if (n_max < SLM51_N_BND || n_max > SLM51_MAX_NODES || (n_max % SLM51_TILE) != 0) return -1;
  std::vector<int8_t>   i8_slab(StreamLMBrainV51::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV51::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV51::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV51::required_u8_count(n_max));
  std::vector<StreamLMBrainV51> br_vec(1);
  StreamLMBrainV51 &br = br_vec[0];
  br.bind_arena(SLM51_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  Real x_ext[SLM51_N_BND];
  Real h_bnd[SLM51_N_BND];
  double sq_sum = 0.0, atp_sum = 0.0, fire_hid_sum = 0.0;
  long long cnt = 0;
  const int T_probe = 96;
  const int T_warm  = 48;
  for (int t = 0; t < T_probe; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm51_encode_cochlea(b, x_ext);
    for (int k = SLM51_N_COCH; k < SLM51_N_BND; ++k) x_ext[k] = Real(0);
    StreamLMStepInfoV51 inf = br.step(x_ext, Real(0), Real(0), Real(100), h_bnd, true, false, false);
    if (t >= T_warm) {
      atp_sum += double(inf.brain_atp);
      fire_hid_sum += double(inf.n_hid_firing);
      for (int i = SLM51_N_BND; i < SLM51_N_BND + n_init_hid && i < n_max; ++i) {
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

int slm51_bench_cpu_throughput(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int T, int num_streams, int num_threads,
    const uint8_t *u8_seq,
    double *out_bytes_per_sec,
    double *out_tile_skip_fwd_ratio,
    double *out_tile_skip_plast_ratio,
    double *out_mean_active_presyn_spk)
{
  if (n_max < SLM51_N_BND || n_max > SLM51_MAX_NODES || (n_max % SLM51_TILE) != 0) return -1;
  int nth = (num_threads > 0) ? num_threads : 1;
  const size_t n_i8   = StreamLMBrainV51::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV51::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV51::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV51::required_u8_count(n_max);

  std::vector<std::vector<int8_t>>   i8_arenas(nth, std::vector<int8_t>(n_i8));
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV51>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM51_N_BND, n_max,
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
    Real x_ext[SLM51_N_BND];
    Real h_bnd[SLM51_N_BND];
    for (int k = SLM51_N_COCH; k < SLM51_N_BND; ++k) x_ext[k] = Real(0);

    #pragma omp for schedule(static)
    for (int s = 0; s < num_streams; ++s) {
      brains[tid].init_birth(dna_raw, hc, hl, n_init_hid, slm51_stream_seed(0x99887766ULL, s));
      for (int t = 0; t < T; ++t) {
        uint8_t u8 = u8_seq[t];
        slm51_encode_cochlea(u8, x_ext);
        for (int m = 0; m < SLM51_N_PHON; ++m) x_ext[SLM51_OFF_PHON + m] = Real(0);
        StreamLMStepInfoV51 inf = brains[tid].step(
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

int slm51_probe_deep_reachability(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_deep_frac, double *out_mean_abs_cur_deep)
{
  if (n_max < SLM51_N_BND || n_max > SLM51_MAX_NODES || (n_max % SLM51_TILE) != 0) return -1;
  std::vector<int8_t>   i8_slab(StreamLMBrainV51::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV51::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV51::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV51::required_u8_count(n_max));
  std::vector<StreamLMBrainV51> br_vec(1);
  StreamLMBrainV51 &br = br_vec[0];
  br.bind_arena(SLM51_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  int cort_alive = 0, cort_deep = 0;
  for (int i = SLM51_N_BND; i < n_max; ++i) {
    if (br.alive[i]) {
      cort_alive++;
      if (!br.sens_rec[i]) cort_deep++;
    }
  }
  *out_deep_frac = (cort_alive > 0) ? (double(cort_deep) / double(cort_alive)) : 0.0;

  Real x_ext[SLM51_N_BND];
  Real h_bnd[SLM51_N_BND];
  double max_tick_mean_cur_deep = 0.0;
  for (int t = 0; t < 10; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm51_encode_cochlea(b, x_ext);
    for (int k = SLM51_N_COCH; k < SLM51_N_BND; ++k) x_ext[k] = Real(0);
    br.step(x_ext, Real(0), Real(0), Real(100), h_bnd, true, false, false);
    double abs_sum = 0.0;
    int cnt = 0;
    for (int i = SLM51_N_BND; i < n_max; ++i) {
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
int slm51_eval_exam7_fork_cpu(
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
  if (n_max < SLM51_N_BND || n_max > SLM51_MAX_NODES || (n_max % SLM51_TILE) != 0) return -1;
  int8_t inv_perm[SLM51_N_PHON];
  for (int m = 0; m < SLM51_N_PHON; ++m) inv_perm[m] = int8_t(m);
  for (int m = 0; m < SLM51_N_PHON; ++m) {
    int g = int(perm_phon[m]);
    if (g >= 0 && g < SLM51_N_PHON) inv_perm[g] = int8_t(m);
  }

  const size_t n_i8   = StreamLMBrainV51::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV51::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV51::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV51::required_u8_count(n_max);

  std::vector<int8_t>   i8_p(n_i8);
  std::vector<Real>     r_p(n_real);
  std::vector<uint64_t> u64_p(n_u64);
  std::vector<uint8_t>  u8_p(n_u8);
  std::vector<StreamLMBrainV51> br_vec(1);
  StreamLMBrainV51 &br_pre = br_vec[0];
  br_pre.bind_arena(SLM51_N_BND, n_max, i8_p.data(), r_p.data(), u64_p.data(), u8_p.data());

  StreamLMEnergyConfigV51 ecfg = stage_energy_config_v51(3, 1.0f);
  br_pre.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  Real E_pre = ecfg.E_init;
  Real prev_dE_pre = Real(0);
  Real prev_a_pre[SLM51_N_PHON];
  for (int m = 0; m < SLM51_N_PHON; ++m) prev_a_pre[m] = Real(0);
  Real x_ext[SLM51_N_BND];
  Real h_bnd[SLM51_N_BND];

  auto encode_inputs = [&](uint8_t u8, const Real *pa, bool in_win) {
    (void)in_win;
    slm51_encode_cochlea(u8, x_ext);
    slm51_add_bone_conduction_chord(pa, perm_phon, x_ext);
    for (int m = 0; m < SLM51_N_PHON; ++m) x_ext[SLM51_OFF_PHON + m] = Real(0);
    for (int s = 0; s < SLM51_N_SPK; ++s)  x_ext[SLM51_OFF_SPK + s]  = Real(0);
    slm51_encode_chord_prop(pa, &x_ext[SLM51_OFF_PROP]);
    x_ext[SLM51_IDX_GLOT] = Real(0);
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
    Real bde = slm51_tanh(prev_dE_pre * Real(0.1));
    Real be  = slm51_clamp((E_pre - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV51 inf = br_pre.step(x_ext, bde, be, E_pre, h_bnd, true, true, false);
    bool can_spk_p = (u8p == 0) || in_w_p;
    Real raw_a_sum = Real(0);
    for (int m = 0; m < SLM51_N_PHON; ++m) {
      prev_a_pre[m] = can_spk_p ? h_bnd[SLM51_OFF_PHON + m] : Real(0);
      raw_a_sum += prev_a_pre[m];
    }
    Real bus_scale_p = (raw_a_sum > Real(1)) ? (Real(1) / raw_a_sum) : Real(1);
    Real a_sum = raw_a_sum * bus_scale_p;
    if (bus_scale_p < Real(1)) {
      for (int m = 0; m < SLM51_N_PHON; ++m) prev_a_pre[m] *= bus_scale_p;
    }
    Real R_g = Real(0);
    if (in_w_p) {
      int tgt_g = int(wtgt_pre[wid_p]);
      int m_star = (tgt_g >= 0 && tgt_g < SLM51_N_PHON) ? int(inv_perm[tgt_g]) : -1;
      Real a_hit = (m_star >= 0) ? prev_a_pre[m_star] : Real(0);
      Real rem_f = Real(1) - prog_pre;
      if (rem_f > Real(1e-6) && a_sum > Real(1e-8)) {
        Real du = (a_sum < rem_f) ? a_sum : rem_f;
        prog_pre += du;
        Real du_hit = du * (a_hit / a_sum);
        pend_g_pre += food_for_window_cat_v51(ecfg, SLM51_WIN_NURSERY) * du_hit;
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
    std::vector<StreamLMBrainV51> bv(1);
    StreamLMBrainV51 &br = bv[0];
    br = br_pre;
    br.bind_arena(SLM51_N_BND, n_max, i8_b.data(), r_b.data(), u64_b.data(), u8_b.data());

    for (int w = 0; w < num_wins_suf; ++w) {
      for (int g = 0; g < SLM51_N_PHON; ++g) {
        out_chord[w * SLM51_N_PHON + g] = 0.0f;
        if (out_cur_pk) out_cur_pk[w * SLM51_N_PHON + g] = -1e9f;
      }
    }
    Real pa[SLM51_N_PHON];
    for (int m = 0; m < SLM51_N_PHON; ++m) pa[m] = prev_a_pre[m];

    for (int t = 0; t < T_suf; ++t) {
      uint8_t u8c = u8_s[t];
      int wid = int(wid_s[t]);
      bool in_w = (wid >= 0 && wid < num_wins_suf);
      encode_inputs(u8c, pa, in_w);
      Real bde = Real(0);
      if (slm51_abs(bde) > max_exam_bde) max_exam_bde = slm51_abs(bde);
      br.step(x_ext, bde, Real(0), ecfg.E_init, h_bnd, true, true, false);
      bool can_spk = (u8c == 0) || in_w;
      Real raw_sum_b = Real(0);
      for (int m = 0; m < SLM51_N_PHON; ++m) {
        Real am = can_spk ? h_bnd[SLM51_OFF_PHON + m] : Real(0);
        pa[m] = am;
        raw_sum_b += am;
      }
      Real bs_b = (raw_sum_b > Real(1)) ? (Real(1) / raw_sum_b) : Real(1);
      for (int m = 0; m < SLM51_N_PHON; ++m) {
        pa[m] *= bs_b;
        int g = int(perm_phon[m]);
        if (in_w && g >= 0 && g < SLM51_N_PHON) {
          out_chord[wid * SLM51_N_PHON + g] += float(pa[m]);
          if (out_cur_pk) {
            float fv = float(br.cur[SLM51_OFF_PHON + m]);
            if (fv > out_cur_pk[wid * SLM51_N_PHON + g]) out_cur_pk[wid * SLM51_N_PHON + g] = fv;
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
    std::vector<StreamLMBrainV51> bv(1);
    StreamLMBrainV51 &br = bv[0];
    br = br_pre;
    br.bind_arena(SLM51_N_BND, n_max, i8_b.data(), r_b.data(), u64_b.data(), u8_b.data());

    for (int w = 0; w < num_wins_rl4 * SLM51_N_PHON; ++w) out_chord_RL4[w] = 0.0f;
    Real E_rl = E_pre;
    Real pdE_rl = prev_dE_pre;
    Real pa[SLM51_N_PHON];
    for (int m = 0; m < SLM51_N_PHON; ++m) pa[m] = prev_a_pre[m];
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
      Real bde = slm51_tanh(pdE_rl * Real(0.1));
      Real be  = slm51_clamp((E_rl - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
      StreamLMStepInfoV51 inf = br.step(x_ext, bde, be, E_rl, h_bnd, true, true, false);
      bool can_spk = (u8r == 0) || in_w;
      Real raw_sum_r = Real(0);
      for (int m = 0; m < SLM51_N_PHON; ++m) {
        Real am = can_spk ? h_bnd[SLM51_OFF_PHON + m] : Real(0);
        pa[m] = am;
        raw_sum_r += am;
      }
      Real bs_r = (raw_sum_r > Real(1)) ? (Real(1) / raw_sum_r) : Real(1);
      Real a_sum = raw_sum_r * bs_r;
      for (int m = 0; m < SLM51_N_PHON; ++m) {
        pa[m] *= bs_r;
        int g = int(perm_phon[m]);
        if (in_w && g >= 0 && g < SLM51_N_PHON) {
          out_chord_RL4[wid * SLM51_N_PHON + g] += float(pa[m]);
        }
      }
      Real R_g = Real(0), R_l = Real(0);
      if (in_w) {
        int tgt_g = int(wtgt_RL4[wid]);
        int m_star = (tgt_g >= 0 && tgt_g < SLM51_N_PHON) ? int(inv_perm[tgt_g]) : -1;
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
int slm51_probe_v51_diagnostics(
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
  if (n_max < SLM51_N_BND || n_max > SLM51_MAX_NODES || (n_max % SLM51_TILE) != 0) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV51::required_i8_count(n_max));
  std::vector<Real>     r_s(StreamLMBrainV51::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV51::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV51::required_u8_count(n_max));
  std::vector<StreamLMBrainV51> bv(1);
  StreamLMBrainV51 &br = bv[0];
  br.bind_arena(SLM51_N_BND, n_max, i8_s.data(), r_s.data(), u64_s.data(), u8_s.data());

  eval_stream_life_cpu_v51(
      br, dna_raw, hc, hl, n_init_hid, stage, 1.0f, life_seed, T,
      u8_seq, spk_seq, win_id_seq, win_start_seq, win_tgt_seq, win_len_seq,
      win_trap_seq, win_cat_seq, perm_phon, num_wins, true, true, false);

  // Measure evolved th on motor [48..55] vs effective th + g_inh on awake cortex [64..N_max)
  Real leak[SLM51_U_DIM], drv[SLM51_U_DIM], th, namp, rdec, tr, dn, cdec;
  double th_m_sum = 0.0, th_c_sum = 0.0;
  int c_cnt = 0;
  for (int m = 0; m < SLM51_N_PHON; ++m) {
    int i = SLM51_OFF_PHON + m;
    br.dna.eval_vertex(&br.u[i * SLM51_U_DIM], Real(0), br.h[i], br.rate[i], Real(0), Real(0),
                       leak, drv, th, namp, rdec, tr, dn, cdec);
    th_m_sum += double(th);
  }
  for (int i = SLM51_N_BND; i < n_max; ++i) {
    if (!br.alive[i]) continue;
    br.dna.eval_vertex(&br.u[i * SLM51_U_DIM], Real(0), br.h[i], br.rate[i], Real(0), Real(0),
                       leak, drv, th, namp, rdec, tr, dn, cdec);
    th_c_sum += double(th + br.g_inh);
    c_cnt++;
  }
  *out_th_motor    = th_m_sum / double(SLM51_N_PHON);
  *out_th_cort_eff = (c_cnt > 0) ? (th_c_sum / double(c_cnt)) : 0.0;

  // Measure W[cochlea(psi_g) -> motor(m)] diagonal (g == perm_phon[m]) vs off-diagonal alignment
  Real coch_basis[SLM51_N_PHON][SLM51_N_COCH];
  for (int g = 0; g < SLM51_N_PHON; ++g) {
    slm51_encode_cochlea(slm51_action_byte_of_index(g), coch_basis[g]);
  }
  double diag_sum = 0.0, off_sum = 0.0;
  int diag_cnt = 0, off_cnt = 0;
  for (int m = 0; m < SLM51_N_PHON; ++m) {
    int mi = SLM51_OFF_PHON + m;
    int g_true = int(perm_phon[m]);
    for (int g = 0; g < SLM51_N_PHON; ++g) {
      double dot = 0.0;
      for (int c = 0; c < SLM51_N_COCH; ++c) {
        if (coch_basis[g][c] > Real(0)) {
          dot += double(slm51_dequant_int8(br.W_T[size_t(c) * n_max + mi]));
        }
      }
      if (g == g_true) { diag_sum += dot; diag_cnt++; }
      else             { off_sum  += dot; off_cnt++;  }
    }
  }
  *out_w_coch_diag    = (diag_cnt > 0) ? (diag_sum / double(diag_cnt)) : 0.0;
  *out_w_coch_offdiag = (off_cnt > 0)  ? (off_sum  / double(off_cnt))  : 0.0;

  double cort_m_l1 = 0.0;
  for (int j = SLM51_N_BND; j < n_max; ++j) {
    if (!br.alive[j]) continue;
    for (int m = 0; m < SLM51_N_PHON; ++m) {
      cort_m_l1 += std::abs(double(slm51_dequant_int8(br.W_T[size_t(j) * n_max + (SLM51_OFF_PHON + m)])));
    }
  }
  *out_w_cort_motor_l1 = cort_m_l1;
  return 0;
}

// Read-only scale-invariance probe: measures exact mean/max active postsynaptic eligibility count n_elig_post(N)
// and mean cortical firing actH(N) over a live rollout without altering eval_stream_life_cpu_v51.
int slm51_probe_n_elig_post(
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
  if (n_max < SLM51_N_BND || n_max > SLM51_MAX_NODES || (n_max % SLM51_TILE) != 0) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV51::required_i8_count(n_max));
  std::vector<Real>     r_s(StreamLMBrainV51::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV51::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV51::required_u8_count(n_max));
  std::vector<StreamLMBrainV51> bv(1);
  StreamLMBrainV51 &br = bv[0];
  br.bind_arena(SLM51_N_BND, n_max, i8_s.data(), r_s.data(), u64_s.data(), u8_s.data());
  StreamLMEnergyConfigV51 ecfg = stage_energy_config_v51(stage, 1.0f);
  br.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);
  int8_t inv_perm[SLM51_N_PHON];
  for (int i = 0; i < SLM51_N_PHON; ++i) inv_perm[i] = int8_t(i);
  if (perm_phon) {
    for (int m = 0; m < SLM51_N_PHON; ++m) {
      int g = int(perm_phon[m]);
      if (g >= 0 && g < SLM51_N_PHON) inv_perm[g] = int8_t(m);
    }
  }

  Real E = ecfg.E_init, prev_dE = Real(0);
  Real prev_a[SLM51_N_PHON];
  for (int m = 0; m < SLM51_N_PHON; ++m) prev_a[m] = Real(0);
  Real x_ext[SLM51_N_BND], h_bnd[SLM51_N_BND];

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
    slm51_encode_cochlea(u8, x_ext);
    slm51_add_bone_conduction_chord(prev_a, perm_phon, x_ext);
    for (int m = 0; m < SLM51_N_PHON; ++m) x_ext[SLM51_OFF_PHON + m] = Real(0);
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM51_N_SPK; ++s) x_ext[SLM51_OFF_SPK + s] = Real(sv[s]);
    slm51_encode_chord_prop(prev_a, &x_ext[SLM51_OFF_PROP]);
    x_ext[SLM51_IDX_GLOT] = Real(0);

    Real blood_dE = slm51_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm51_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV51 sinfo = br.step(x_ext, blood_dE, blood_E, E, h_bnd, true, true, false);
    elig_sum += sinfo.active_postsyn_elig;
    if (sinfo.active_postsyn_elig > elig_max) elig_max = sinfo.active_postsyn_elig;
    hid_sum += sinfo.n_hid_firing;
    ticks++;

    bool can_speak = (u8 == 0) || in_win;
    Real raw_a_sum = Real(0);
    for (int m = 0; m < SLM51_N_PHON; ++m) {
      Real am = can_speak ? h_bnd[SLM51_OFF_PHON + m] : Real(0);
      prev_a[m] = am;
      raw_a_sum += am;
    }
    Real bus_scale = (stage != SLM51_STAGE_LEGACY_V16 && raw_a_sum > Real(1)) ? (Real(1) / raw_a_sum) : Real(1);
    Real a_sum = raw_a_sum * bus_scale;
    if (bus_scale < Real(1)) {
      for (int m = 0; m < SLM51_N_PHON; ++m) prev_a[m] *= bus_scale;
    }

    Real R_gain = Real(0), R_loss = Real(0);
    if (in_win) {
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      Real tick_gain = Real(0), tick_loss = Real(0);
      slm51_settle_window_tick(
          ecfg, stage, cat, L,
          &win_tgt_seq[wid * SLM51_MAX_SEQ_LEN],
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
int slm51_probe_s1_dynamics(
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
  if (!dna_raw || n_max < SLM51_N_BND || n_max > SLM51_MAX_NODES || n_ticks < 1) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV51::required_i8_count(n_max));
  std::vector<Real>     re_s(StreamLMBrainV51::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV51::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV51::required_u8_count(n_max));

  std::vector<int8_t>   i8_d(StreamLMBrainV51::required_i8_count(n_max));
  std::vector<Real>     re_d(StreamLMBrainV51::required_real_count(n_max));
  std::vector<uint64_t> u64_d(StreamLMBrainV51::required_u64_count(n_max));
  std::vector<uint8_t>  u8_d(StreamLMBrainV51::required_u8_count(n_max));

  std::vector<StreamLMBrainV51> bv(2);
  StreamLMBrainV51 &br_s = bv[0];
  StreamLMBrainV51 &br_d = bv[1];
  br_s.bind_arena(SLM51_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br_d.bind_arena(SLM51_N_BND, n_max, i8_d.data(), re_d.data(), u64_d.data(), u8_d.data());
  br_s.init_birth(dna_raw, hc, hl, n_init_hid, seed);
  br_d.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  if (mode != 0) {
    // Seed both +S1 and -S1 tags across motor and cortical plastic targets
    for (int k = 0; k < 8; ++k) {
      int j0 = k;
      int i_mot = SLM51_OFF_PHON + k;
      int i_crt = SLM51_N_BND + k;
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

  auto calc_s1_l1 = [&](const StreamLMBrainV51 &b) -> double {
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
  Real x_ext[SLM51_N_BND];
  Real h_out_s[SLM51_N_BND], h_out_d[SLM51_N_BND];

  for (int t = 0; t < n_ticks; ++t) {
    for (int i = 0; i < SLM51_N_BND; ++i) x_ext[i] = Real(0);
    Real bde = Real(0);
    if (mode == 0) {
      uint8_t byte_t = static_cast<uint8_t>(65 + (t % 26));
      slm51_encode_cochlea(byte_t, x_ext);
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
//  (4) SLM51_POST_CA_CUT == SLM51_Q_INV (exact hardware int8 LSB 4/127).
int slm51_probe_cadec_unbounded(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_birth_cadec_max_abs,
    double *out_eval_cadec,
    double *out_step_cadec,
    double *out_elig_retention,
    double *out_post_ca_cut,
    double *out_q_inv) {
  if (!dna_raw || n_max < SLM51_N_BND || n_max > SLM51_MAX_NODES) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV51::required_i8_count(n_max));
  std::vector<Real>     re_s(StreamLMBrainV51::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV51::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV51::required_u8_count(n_max));
  std::vector<StreamLMBrainV51> bv(1);
  StreamLMBrainV51 &br = bv[0];
  br.bind_arena(SLM51_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  double birth_max = 0.0;
  for (int i = 0; i < n_max; ++i) {
    double v = std::abs(double(br.ca_dec[i]));
    if (v > birth_max) birth_max = v;
  }

  Real u_zero[SLM51_U_DIM];
  for (int k = 0; k < SLM51_U_DIM; ++k) u_zero[k] = Real(0);
  Real leak[SLM51_U_DIM], drv[SLM51_U_DIM], th, namp, rdec, tr, dn, cdec;
  br.dna.eval_vertex(u_zero, Real(0), Real(0), Real(0), Real(0), Real(0),
                     leak, drv, th, namp, rdec, tr, dn, cdec);

  // Step 0: drive node 0 with cochlear pulse so h[0] > 0 and ca_dec[0] updates to cdec
  Real x_ext[SLM51_N_BND], h_out[SLM51_N_BND];
  for (int i = 0; i < SLM51_N_BND; ++i) x_ext[i] = Real(0);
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
  *out_post_ca_cut         = double(SLM51_POST_CA_CUT);
  *out_q_inv               = double(SLM51_Q_INV);
  return 0;
}

// Check 0h probe: Multi-Scale Tick-1 Anti-Burnout across N = 512, 4,096, 16,384 on a real Stage 1 stream
// Evaluates `n_genomes` random soup genomes in parallel (OpenMP) for `T` ticks (C_basal=0.064, E_init=100),
// measuring max single-tick n_hid_firing on Ticks 0..10, mean actH, ticks_alive, and Tick-0/final g_inh.
int slm51_probe_pv_tick1_antiburnout(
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
  if (!pop_dna || n_genomes < 1 || n_max < SLM51_N_BND || n_max > SLM51_MAX_NODES || (n_max % SLM51_TILE) != 0) return -1;
  int nth = (num_threads > 0) ? num_threads : 4;
  if (nth > n_genomes) nth = n_genomes;
  // Cap concurrency at N >= 8192 to keep arena RAM <= ~12 GB
  if (n_max >= 8192 && nth > 8) nth = 8;

  const size_t n_i8   = StreamLMBrainV51::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV51::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV51::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV51::required_u8_count(n_max);

  std::vector<StreamLMBrainV51>      brains(nth);
  std::vector<std::vector<int8_t>>   i8_slabs(nth);
  std::vector<std::vector<Real>>     r_slabs(nth);
  std::vector<std::vector<uint64_t>> u64_slabs(nth);
  std::vector<std::vector<uint8_t>>  u8_slabs(nth);
  for (int t = 0; t < nth; ++t) {
    i8_slabs[t].resize(n_i8);
    r_slabs[t].resize(n_real);
    u64_slabs[t].resize(n_u64);
    u8_slabs[t].resize(n_u8);
    brains[t].bind_arena(SLM51_N_BND, n_max, i8_slabs[t].data(), r_slabs[t].data(), u64_slabs[t].data(), u8_slabs[t].data());
  }

  int8_t inv_perm[SLM51_N_PHON];
  for (int i = 0; i < SLM51_N_PHON; ++i) inv_perm[i] = int8_t(i);
  if (perm_phon) {
    for (int m = 0; m < SLM51_N_PHON; ++m) {
      int g = int(perm_phon[m]);
      if (g >= 0 && g < SLM51_N_PHON) inv_perm[g] = int8_t(m);
    }
  }
  const StreamLMEnergyConfigV51 ecfg = stage_energy_config_v51(stage, 1.0f);

#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
#endif
  for (int g = 0; g < n_genomes; ++g) {
#ifdef _OPENMP
    int tid = omp_get_thread_num();
#else
    int tid = 0;
#endif
    StreamLMBrainV51 &br = brains[tid];
    const float *dna_g = &pop_dna[size_t(g) * size_t(dna_floats)];
    uint64_t lseed = slm51_stream_seed(base_seed, g);
    br.init_birth(dna_g, hc, hl, n_init_hid, lseed, ecfg);

    Real E = ecfg.E_init, prev_dE = Real(0);
    Real prev_a[SLM51_N_PHON];
    for (int m = 0; m < SLM51_N_PHON; ++m) prev_a[m] = Real(0);
    Real x_ext[SLM51_N_BND], h_bnd[SLM51_N_BND];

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
      slm51_encode_cochlea(u8, x_ext);
      slm51_add_bone_conduction_chord(prev_a, perm_phon, x_ext);
      for (int m = 0; m < SLM51_N_PHON; ++m) x_ext[SLM51_OFF_PHON + m] = Real(0);
      const float *sv = &spk_seq[size_t(t) * 4];
      for (int s = 0; s < SLM51_N_SPK; ++s) x_ext[SLM51_OFF_SPK + s] = Real(sv[s]);
      slm51_encode_chord_prop(prev_a, &x_ext[SLM51_OFF_PROP]);
      x_ext[SLM51_IDX_GLOT] = Real(0);

      Real blood_dE = slm51_tanh(prev_dE * Real(0.1));
      Real blood_E  = slm51_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
      StreamLMStepInfoV51 sinfo = br.step(x_ext, blood_dE, blood_E, E, h_bnd, plasticity_on != 0, true, false);
      if (t == 0) g_t0 = double(br.g_inh);
      if (t <= 10 && sinfo.n_hid_firing > max_fire_early) max_fire_early = sinfo.n_hid_firing;
      hid_sum += sinfo.n_hid_firing;
      atp_sum += double(sinfo.brain_atp);
      ticks_alive++;

      bool can_speak = (u8 == 0) || in_win;
      Real raw_a_sum = Real(0);
      for (int m = 0; m < SLM51_N_PHON; ++m) {
        Real am = can_speak ? h_bnd[SLM51_OFF_PHON + m] : Real(0);
        prev_a[m] = am;
        raw_a_sum += am;
      }
      Real bus_scale = (stage != SLM51_STAGE_LEGACY_V16 && raw_a_sum > Real(1)) ? (Real(1) / raw_a_sum) : Real(1);
      Real a_sum = raw_a_sum * bus_scale;
      if (bus_scale < Real(1)) {
        for (int m = 0; m < SLM51_N_PHON; ++m) prev_a[m] *= bus_scale;
      }

      Real R_gain = Real(0), R_loss = Real(0);
      if (in_win) {
        int L = int(win_len_seq[wid]);
        uint8_t cat = win_cat_seq[wid];
        Real tick_gain = Real(0), tick_loss = Real(0);
        slm51_settle_window_tick(
            ecfg, stage, cat, L,
            &win_tgt_seq[wid * SLM51_MAX_SEQ_LEN],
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

// Check 0k-2 probe: Verify embryonic corticobulbar birth axons break 8-way motor tie
// (max_m a_m / sum_m a_m > 0.20 on active babble ticks) with x_ext[OFF_PHON] === 0.
int slm51_probe_babble_symmetry(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage, uint64_t life_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int8_t *perm_phon, int num_wins,
    int plasticity_on,
    double *out_mean_peak_frac,
    double *out_max_peak_frac,
    int    *out_active_babble_ticks,
    double *out_w_cort_motor_birth_l1)
{
  if (!dna_raw || n_max < SLM51_N_BND || n_max > SLM51_MAX_NODES || (n_max % SLM51_TILE) != 0) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV51::required_i8_count(n_max));
  std::vector<Real>     r_s(StreamLMBrainV51::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV51::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV51::required_u8_count(n_max));
  std::vector<StreamLMBrainV51> bv(1);
  StreamLMBrainV51 &br = bv[0];
  br.bind_arena(SLM51_N_BND, n_max, i8_s.data(), r_s.data(), u64_s.data(), u8_s.data());
  StreamLMEnergyConfigV51 ecfg = stage_energy_config_v51(stage, 1.0f);
  br.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  double birth_cm_l1 = 0.0;
  for (int j = SLM51_N_BND; j < n_max; ++j) {
    if (!br.alive[j]) continue;
    for (int m = 0; m < SLM51_N_PHON; ++m) {
      birth_cm_l1 += std::abs(double(slm51_dequant_int8(br.W_T[size_t(j) * n_max + (SLM51_OFF_PHON + m)])));
    }
  }

  Real prev_a[SLM51_N_PHON];
  for (int m = 0; m < SLM51_N_PHON; ++m) prev_a[m] = Real(0);
  Real x_ext[SLM51_N_BND], h_bnd[SLM51_N_BND];

  double peak_sum = 0.0, peak_max = 0.0;
  int active_ticks = 0;
  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    bool in_win = (wid >= 0 && wid < num_wins);
    uint8_t u8 = u8_seq[t];
    slm51_encode_cochlea(u8, x_ext);
    slm51_add_bone_conduction_chord(prev_a, perm_phon, x_ext);
    for (int m = 0; m < SLM51_N_PHON; ++m) x_ext[SLM51_OFF_PHON + m] = Real(0);
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM51_N_SPK; ++s) x_ext[SLM51_OFF_SPK + s] = Real(sv[s]);
    slm51_encode_chord_prop(prev_a, &x_ext[SLM51_OFF_PROP]);
    x_ext[SLM51_IDX_GLOT] = Real(0);

    br.step(x_ext, Real(0), Real(0), ecfg.E_init, h_bnd, plasticity_on != 0, false, false);
    bool can_speak = (u8 == 0) || in_win;
    Real raw_a_sum = Real(0);
    Real max_a = Real(0);
    for (int m = 0; m < SLM51_N_PHON; ++m) {
      Real am = can_speak ? h_bnd[SLM51_OFF_PHON + m] : Real(0);
      prev_a[m] = am;
      raw_a_sum += am;
      if (am > max_a) max_a = am;
    }
    Real bus_scale = (stage != SLM51_STAGE_LEGACY_V16 && raw_a_sum > Real(1)) ? (Real(1) / raw_a_sum) : Real(1);
    if (bus_scale < Real(1)) {
      for (int m = 0; m < SLM51_N_PHON; ++m) prev_a[m] *= bus_scale;
    }
    if (raw_a_sum > Real(1e-4)) {
      double pf = double(max_a) / double(raw_a_sum);
      peak_sum += pf;
      if (pf > peak_max) peak_max = pf;
      active_ticks++;
    }
  }
  *out_mean_peak_frac        = (active_ticks > 0) ? (peak_sum / double(active_ticks)) : 0.0;
  *out_max_peak_frac         = peak_max;
  *out_active_babble_ticks   = active_ticks;
  *out_w_cort_motor_birth_l1 = birth_cm_l1;
  return 0;
}

// Check 0k-3 probe: Native C++ Oracle Nursery-Only Parrot (100% on WIN_NURSERY, silent on adult queries,
// 0 brain_atp strict upper bound) using exact C++ stage_energy_config_v51 & slm51_settle_window_tick!
int slm51_eval_nursery_parrot_oracle_cpu(
    int B, int T, int max_wins, int stage,
    const int16_t *win_id_batch,
    const int8_t  *win_tgt_batch,
    const uint8_t *win_len_batch,
    const int8_t  *win_trap_batch,
    const uint8_t *win_cat_batch,
    const int8_t  *perm_phon_batch,
    const int32_t *num_wins_batch,
    double *out_fitness_mean,
    double *out_fitness_max,
    int    *out_repro_total,
    double *out_nursery_food_max)
{
  const StreamLMEnergyConfigV51 ecfg = stage_energy_config_v51(stage, 1.0f);
  double fit_sum = 0.0, fit_max = -1e18, nfood_max = 0.0;
  int repro_tot = 0;

  for (int b = 0; b < B; ++b) {
    const int16_t *win_id_seq   = &win_id_batch[size_t(b) * T];
    const int8_t  *win_tgt_seq  = &win_tgt_batch[size_t(b) * max_wins * SLM51_MAX_SEQ_LEN];
    const uint8_t *win_len_seq  = &win_len_batch[size_t(b) * max_wins];
    const int8_t  *win_trap_seq = &win_trap_batch[size_t(b) * max_wins];
    const uint8_t *win_cat_seq  = &win_cat_batch[size_t(b) * max_wins];
    const int8_t  *perm_phon    = &perm_phon_batch[size_t(b) * SLM51_N_PHON];
    const int      num_wins     = int(num_wins_batch[b]);

    int8_t inv_perm[SLM51_N_PHON];
    for (int m = 0; m < SLM51_N_PHON; ++m) inv_perm[m] = int8_t(m);
    for (int m = 0; m < SLM51_N_PHON; ++m) {
      int g = int(perm_phon[m]);
      if (g >= 0 && g < SLM51_N_PHON) inv_perm[g] = int8_t(m);
    }

    Real E = ecfg.E_init, cum_net_E = Real(0), food_gain = Real(0);
    int repro = 0, ticks_alive = 0;
    int last_seen_win = -1, curr_win_step = 0;
    Real step_prog = Real(0), step_intel = Real(0), win_tox_used = Real(0);
    Real win_pending_gain = Real(0), win_pending_loss = Real(0);
    Real win_hit_energy = Real(0), win_trap_energy = Real(0);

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
      Real prev_a[SLM51_N_PHON];
      for (int m = 0; m < SLM51_N_PHON; ++m) prev_a[m] = Real(0);
      Real raw_a_sum = Real(0);
      if (in_win && win_cat_seq[wid] == SLM51_WIN_NURSERY && step_prog < Real(1) - Real(1e-6)) {
        int tgt_g = int(win_tgt_seq[wid * SLM51_MAX_SEQ_LEN]);
        if (tgt_g >= 0 && tgt_g < SLM51_N_PHON) {
          int m_star = int(inv_perm[tgt_g]);
          prev_a[m_star] = Real(1);
          raw_a_sum = Real(1);
        }
      }
      Real R_gain = Real(0), R_loss = Real(0);
      if (in_win) {
        Real tick_gain = Real(0), tick_loss = Real(0);
        slm51_settle_window_tick(
            ecfg, stage, win_cat_seq[wid], int(win_len_seq[wid]),
            &win_tgt_seq[wid * SLM51_MAX_SEQ_LEN],
            win_trap_seq[wid],
            inv_perm, prev_a, raw_a_sum,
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
      Real dE = R_gain - R_loss - ecfg.C_basal - ecfg.C_speak_ATP * raw_a_sum;
      E += dE;
      cum_net_E += dE;
      food_gain += R_gain;
      ticks_alive++;
      while (E >= ecfg.E_cap) {
        E -= ecfg.E_export;
        repro++;
      }
      if (E <= Real(0)) {
        E = Real(0);
        break;
      }
    }
    double fit = double(cum_net_E) + 25.0 * double(repro) + 0.005 * double(ticks_alive);
    fit_sum += fit;
    if (fit > fit_max) fit_max = fit;
    if (double(food_gain) > nfood_max) nfood_max = double(food_gain);
    repro_tot += repro;
  }

  *out_fitness_mean     = (B > 0) ? (fit_sum / double(B)) : 0.0;
  *out_fitness_max      = fit_max;
  *out_repro_total      = repro_tot;
  *out_nursery_food_max = nfood_max;
  return 0;
}

} // extern "C"
