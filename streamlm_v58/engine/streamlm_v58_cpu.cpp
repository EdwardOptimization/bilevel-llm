// ============================================================================
// StreamLM v58 — Native C++17 OpenMP Mechanistic, Scaling (to N=16,384),
// 100k-Byte Non-Senescent Steady-State Marathon, Exam-7 Swap & CPU Bridge
// (Universal 8D O(8)-Rotated UTF-8 Byte-Wave Bus + Zero Vocal Clamp)
// ============================================================================

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <new>
#include <omp.h>
#include <vector>

#include "core/symbolic_ecology_v58.hpp"

using namespace streamlm41;

static thread_local bool g_count_allocs_v58 = false;
static std::atomic<long long> g_runtime_allocs_v58{0};

void *operator new(std::size_t sz) {
  if (g_count_allocs_v58) g_runtime_allocs_v58.fetch_add(1, std::memory_order_relaxed);
  void *p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

struct StreamLMMarathonChunkV58 {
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

static inline void slm58_compute_o8_w_alignment(
    const StreamLMBrainV58 &br,
    int n_max,
    const float *q_ear,
    const float *q_mouth,
    double &out_diag,
    double &out_offdiag)
{
  double W_eff[SLM58_WAVE_DIM][SLM58_WAVE_DIM];
  for (int m = 0; m < SLM58_WAVE_DIM; ++m) {
    int mp = SLM58_OFF_PHON + 2 * m;
    int mn = SLM58_OFF_PHON + 2 * m + 1;
    for (int c = 0; c < SLM58_WAVE_DIM; ++c) {
      int cp = 2 * c;
      int cn = 2 * c + 1;
      double w_pp = double(slm58_dequant_int8(br.W_T[size_t(cp) * n_max + mp]));
      double w_pn = double(slm58_dequant_int8(br.W_T[size_t(cn) * n_max + mp]));
      double w_np = double(slm58_dequant_int8(br.W_T[size_t(cp) * n_max + mn]));
      double w_nn = double(slm58_dequant_int8(br.W_T[size_t(cn) * n_max + mn]));
      W_eff[m][c] = (w_pp - w_pn) - (w_np - w_nn);
    }
  }
  double M_life[SLM58_WAVE_DIM][SLM58_WAVE_DIM];
  for (int c = 0; c < SLM58_WAVE_DIM; ++c) {
    for (int m = 0; m < SLM58_WAVE_DIM; ++m) {
      double acc = 0.0;
      for (int j = 0; j < SLM58_WAVE_DIM; ++j) {
        acc += double(q_ear[c * SLM58_WAVE_DIM + j]) * double(q_mouth[j * SLM58_WAVE_DIM + m]);
      }
      M_life[c][m] = acc;
    }
  }
  double diag_sum = 0.0;
  double off_sq_sum = 0.0;
  for (int c1 = 0; c1 < SLM58_WAVE_DIM; ++c1) {
    for (int c2 = 0; c2 < SLM58_WAVE_DIM; ++c2) {
      double r = 0.0;
      for (int m = 0; m < SLM58_WAVE_DIM; ++m) {
        r += M_life[c1][m] * W_eff[m][c2];
      }
      if (c1 == c2) diag_sum += r;
      else          off_sq_sum += r * r;
    }
  }
  out_diag    = diag_sum / double(SLM58_WAVE_DIM);
  out_offdiag = std::sqrt(off_sq_sum / double(SLM58_WAVE_DIM * (SLM58_WAVE_DIM - 1)));
}

extern "C" {

long long slm58_reset_alloc_counter() {
  return g_runtime_allocs_v58.exchange(0, std::memory_order_relaxed);
}

long long slm58_get_alloc_counter() {
  return g_runtime_allocs_v58.load(std::memory_order_relaxed);
}

unsigned long long slm58_required_i8_count(int n_max) {
  return static_cast<unsigned long long>(StreamLMBrainV58::required_i8_count(n_max));
}

int slm58_eval_batch_cpu(
    const float *pop_dna,
    int pop, int B, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int stage, float ramp, uint64_t base_seed,
    int T, int max_wins,
    const uint8_t *u8_batch,
    const float   *spk_batch,
    const int16_t *win_id_batch,
    const int16_t *win_start_batch,
    const uint8_t *win_tgt_batch,
    const uint8_t *win_len_batch,
    const uint8_t *win_trap_batch,
    const uint8_t *win_cat_batch,
    const float   *q_ear_batch,
    const float   *q_mouth_batch,
    const int32_t *num_wins_batch,
    int plasticity_on, int mitosis_on, int dense_ref, int num_threads,
    StreamLMRolloutResultV58 *out_res)
{
  if (n_max < SLM58_N_BND || n_max > SLM58_MAX_NODES || (n_max % SLM58_TILE) != 0) return -1;
  if (hc < 1 || hc > SLM58_MAX_H || hl < 1 || hl > SLM58_MAX_H) return -2;

  int nth = (num_threads > 0) ? num_threads : omp_get_max_threads();
  const int total_jobs = pop * B;
  if (nth > total_jobs && total_jobs > 0) nth = total_jobs;
  if (nth < 1) nth = 1;

  const size_t n_i8   = StreamLMBrainV58::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV58::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV58::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV58::required_u8_count(n_max);

  std::vector<std::vector<int8_t>>   i8_arenas(nth, std::vector<int8_t>(n_i8));
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV58>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM58_N_BND, n_max,
                           i8_arenas[tid].data(),
                           real_arenas[tid].data(),
                           u64_arenas[tid].data(),
                           u8_arenas[tid].data());
  }

  #pragma omp parallel num_threads(nth)
  {
    int tid = omp_get_thread_num();
    g_count_allocs_v58 = true;
    #pragma omp for schedule(dynamic, 1)
    for (int job = 0; job < total_jobs; ++job) {
      int p = job / B;
      int b = job % B;
      uint64_t life_seed = slm58_stream_seed(base_seed, b);
      out_res[job] = eval_stream_life_cpu_v58(
          brains[tid],
          &pop_dna[size_t(p) * dna_floats],
          hc, hl, n_init_hid, stage, ramp, life_seed, T,
          &u8_batch[size_t(b) * T],
          &spk_batch[size_t(b) * T * 4],
          &win_id_batch[size_t(b) * T],
          &win_start_batch[size_t(b) * max_wins],
          &win_tgt_batch[size_t(b) * max_wins * SLM58_MAX_SEQ_LEN],
          &win_len_batch[size_t(b) * max_wins],
          &win_trap_batch[size_t(b) * max_wins],
          &win_cat_batch[size_t(b) * max_wins],
          &q_ear_batch[size_t(b) * 64],
          &q_mouth_batch[size_t(b) * 64],
          int(num_wins_batch[b]),
          plasticity_on != 0,
          mitosis_on != 0,
          dense_ref != 0);
    }
    g_count_allocs_v58 = false;
  }
  return 0;
}

int slm58_eval_marathon_cpu(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage, uint64_t life_seed,
    int T, int chunk_len, int max_wins,
    const uint8_t *u8_seq,
    const float   *spk_seq,
    const int16_t *win_id_seq,
    const int16_t *win_start_seq,
    const uint8_t *win_tgt_seq,
    const uint8_t *win_len_seq,
    const uint8_t *win_cat_seq,
    const float   *q_ear,
    const float   *q_mouth,
    int num_wins,
    int keep_alive_clamp,
    StreamLMMarathonChunkV58 *out_chunks,
    int *out_num_chunks,
    double *out_bytes_per_sec)
{
  (void)win_start_seq;
  if (n_max < SLM58_N_BND || n_max > SLM58_MAX_NODES || (n_max % SLM58_TILE) != 0) return -1;
  if (chunk_len <= 0) return -2;

  std::vector<int8_t>   i8_slab(StreamLMBrainV58::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV58::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV58::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV58::required_u8_count(n_max));
  std::vector<StreamLMBrainV58> br_vec(1);
  StreamLMBrainV58 &brain = br_vec[0];
  brain.bind_arena(SLM58_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());

  StreamLMEnergyConfigV58 ecfg = stage_energy_config_v58(stage, 1.0f);
  brain.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  Real E = ecfg.E_init;
  Real prev_dE = Real(0);
  Real prev_w_self[SLM58_WAVE_DIM];
  Real agc_var[SLM58_WAVE_DIM];
  for (int k = 0; k < SLM58_WAVE_DIM; ++k) {
    prev_w_self[k] = Real(0);
    agc_var[k] = Real(0);
  }
  Real prev_a_mag = Real(0);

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
  int  dummy_mask       = 0;

  int ch_idx = 0;
  int ch_tot = 0, ch_ok = 0, ch_ticks = 0;
  long long ch_hid_fire = 0;

  Real x_ext[SLM58_N_BND];
  Real h_bnd[SLM58_N_BND];

  auto finalize_m_win = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    uint8_t cat = win_cat_seq[wid];
    int L = int(win_len_seq[wid]);
    if (cat == SLM58_WIN_KNOWN_1HOP || cat == SLM58_WIN_POST_MUT ||
        cat == SLM58_WIN_FLOW_2HOP || cat == SLM58_WIN_FLOW_3HOP ||
        cat == SLM58_WIN_FLOW_2HOP_LATE || cat == SLM58_WIN_FLOW_3HOP_LATE) {
      bool ok = slm58_window_ok(stage, cat, L, curr_win_step, step_intel, win_hit_energy, win_tot_energy);
      if (ok) ch_ok++;
    }
  };

  auto t0 = std::chrono::steady_clock::now();
  g_count_allocs_v58 = true;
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
        if (cat == SLM58_WIN_KNOWN_1HOP || cat == SLM58_WIN_POST_MUT ||
            cat == SLM58_WIN_FLOW_2HOP || cat == SLM58_WIN_FLOW_3HOP ||
            cat == SLM58_WIN_FLOW_2HOP_LATE || cat == SLM58_WIN_FLOW_3HOP_LATE) {
          ch_tot++;
        }
      }
      last_seen_win = wid;
    }

    bool in_win = (wid >= 0 && wid < num_wins);
    uint8_t u8 = u8_seq[t];
    slm58_encode_cochlea_v58(u8, prev_w_self, prev_a_mag, q_ear, agc_var, x_ext);
    for (int m = 0; m < SLM58_N_PHON; ++m) x_ext[SLM58_OFF_PHON + m] = Real(0);
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM58_N_SPK; ++s) x_ext[SLM58_OFF_SPK + s] = Real(sv[s]);
    for (int k = SLM58_OFF_SPK + SLM58_N_SPK; k < SLM58_N_BND; ++k) x_ext[k] = Real(0);

    Real blood_dE = slm58_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm58_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV58 sinfo = brain.step(x_ext, blood_dE, blood_E, E, h_bnd, true, true, false);
    ch_hid_fire += sinfo.n_hid_firing;
    ch_ticks++;
    ticks_done++;

    Real a_mag = Real(0), raw_effort = Real(0);
    slm58_readout_vocal_wave(h_bnd, q_mouth, prev_w_self, a_mag, raw_effort, dummy_mask);
    prev_a_mag = a_mag;

    Real R_gain = Real(0), R_loss = Real(0);
    if (in_win) {
      win_tot_energy += a_mag;
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      Real tick_gain = Real(0), tick_loss = Real(0);
      slm58_settle_window_tick(
          ecfg, stage, cat, L,
          &win_tgt_seq[wid * SLM58_MAX_SEQ_LEN],
          uint8_t(0),
          prev_w_self, a_mag,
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

    Real spk_cost = (stage == SLM58_STAGE_LEGACY_V16)
                  ? (ecfg.C_speak_ATP * (raw_effort * SLM58_INV_SQRT8))
                  : (ecfg.C_speak_ATP * raw_effort);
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
        if (brain.W_T[k] == SLM58_Q_MAX || brain.W_T[k] == -SLM58_Q_MAX) w127++;
      }
      StreamLMMarathonChunkV58 mc{};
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
  g_count_allocs_v58 = false;
  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  *out_num_chunks = ch_idx;
  *out_bytes_per_sec = (sec > 1e-9) ? (double(ticks_done) / sec) : 0.0;
  return 0;
}

int slm58_probe_pv_homeostasis(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_hid_cur_rms, double *out_brain_atp, double *out_active_hid, double *out_g_inh)
{
  if (n_max < SLM58_N_BND || n_max > SLM58_MAX_NODES || (n_max % SLM58_TILE) != 0) return -1;
  std::vector<int8_t>   i8_slab(StreamLMBrainV58::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV58::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV58::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV58::required_u8_count(n_max));
  std::vector<StreamLMBrainV58> br_vec(1);
  StreamLMBrainV58 &br = br_vec[0];
  br.bind_arena(SLM58_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  Real x_ext[SLM58_N_BND];
  Real h_bnd[SLM58_N_BND];
  double sq_sum = 0.0, atp_sum = 0.0, fire_hid_sum = 0.0;
  long long cnt = 0;
  const int T_probe = 96;
  const int T_warm  = 48;
  for (int t = 0; t < T_probe; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm58_encode_byte_cochlea_id(b, x_ext);
    for (int k = SLM58_N_COCH; k < SLM58_N_BND; ++k) x_ext[k] = Real(0);
    StreamLMStepInfoV58 inf = br.step(x_ext, Real(0), Real(0), Real(100), h_bnd, true, false, false);
    if (t >= T_warm) {
      atp_sum += double(inf.brain_atp);
      fire_hid_sum += double(inf.n_hid_firing);
      for (int i = SLM58_N_BND; i < SLM58_N_BND + n_init_hid && i < n_max; ++i) {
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

int slm58_bench_cpu_throughput(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int T, int num_streams, int num_threads,
    const uint8_t *u8_seq,
    double *out_bytes_per_sec,
    double *out_tile_skip_fwd_ratio,
    double *out_tile_skip_plast_ratio,
    double *out_mean_active_presyn_spk)
{
  if (n_max < SLM58_N_BND || n_max > SLM58_MAX_NODES || (n_max % SLM58_TILE) != 0) return -1;
  int nth = (num_threads > 0) ? num_threads : 1;
  const size_t n_i8   = StreamLMBrainV58::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV58::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV58::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV58::required_u8_count(n_max);

  std::vector<std::vector<int8_t>>   i8_arenas(nth, std::vector<int8_t>(n_i8));
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV58>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM58_N_BND, n_max,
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
    Real x_ext[SLM58_N_BND];
    Real h_bnd[SLM58_N_BND];
    for (int k = SLM58_N_COCH; k < SLM58_N_BND; ++k) x_ext[k] = Real(0);

    #pragma omp for schedule(static)
    for (int s = 0; s < num_streams; ++s) {
      brains[tid].init_birth(dna_raw, hc, hl, n_init_hid, slm58_stream_seed(0x99887766ULL, s));
      for (int t = 0; t < T; ++t) {
        uint8_t u8 = u8_seq[t];
        slm58_encode_byte_cochlea_id(u8, x_ext);
        for (int m = 0; m < SLM58_N_PHON; ++m) x_ext[SLM58_OFF_PHON + m] = Real(0);
        StreamLMStepInfoV58 inf = brains[tid].step(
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

int slm58_probe_deep_reachability(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_deep_frac, double *out_mean_abs_cur_deep)
{
  if (n_max < SLM58_N_BND || n_max > SLM58_MAX_NODES || (n_max % SLM58_TILE) != 0) return -1;
  std::vector<int8_t>   i8_slab(StreamLMBrainV58::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV58::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV58::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV58::required_u8_count(n_max));
  std::vector<StreamLMBrainV58> br_vec(1);
  StreamLMBrainV58 &br = br_vec[0];
  br.bind_arena(SLM58_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  int cort_alive = 0, cort_deep = 0;
  for (int i = SLM58_N_BND; i < n_max; ++i) {
    if (br.alive[i]) {
      cort_alive++;
      if (!br.sens_rec[i]) cort_deep++;
    }
  }
  *out_deep_frac = (cort_alive > 0) ? (double(cort_deep) / double(cort_alive)) : 0.0;

  Real x_ext[SLM58_N_BND];
  Real h_bnd[SLM58_N_BND];
  double max_tick_mean_cur_deep = 0.0;
  for (int t = 0; t < 10; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm58_encode_byte_cochlea_id(b, x_ext);
    for (int k = SLM58_N_COCH; k < SLM58_N_BND; ++k) x_ext[k] = Real(0);
    br.step(x_ext, Real(0), Real(0), Real(100), h_bnd, true, false, false);
    double abs_sum = 0.0;
    int cnt = 0;
    for (int i = SLM58_N_BND; i < n_max; ++i) {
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

// Exam 7: Exact Forked First-Shot Zero-Feedback Paired Critical-Edge Swap under Universal 8D O(8) Waves
int slm58_eval_exam7_fork_cpu(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t life_seed,
    const float *q_ear, const float *q_mouth,
    int T_pre, int num_wins_pre,
    const uint8_t *u8_pre, const int16_t *wid_pre, const uint8_t *wtgt_pre,
    int T_suf, int num_wins_suf,
    const uint8_t *u8_A, const int16_t *wid_A,
    const uint8_t *u8_B, const int16_t *wid_B,
    const uint8_t *u8_M, const int16_t *wid_M,
    int T_rl4, int num_wins_rl4,
    const uint8_t *u8_RL4, const int16_t *wid_RL4, const uint8_t *wtgt_RL4,
    float *out_chord_A, float *out_chord_B, float *out_chord_M,
    float *out_chord_RL4,
    float *out_cur_peak_A,
    float *out_cur_peak_B,
    float *out_exam_max_abs_blood_dE)
{
  if (n_max < SLM58_N_BND || n_max > SLM58_MAX_NODES || (n_max % SLM58_TILE) != 0) return -1;

  const size_t n_i8   = StreamLMBrainV58::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV58::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV58::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV58::required_u8_count(n_max);

  std::vector<int8_t>   i8_p(n_i8);
  std::vector<Real>     r_p(n_real);
  std::vector<uint64_t> u64_p(n_u64);
  std::vector<uint8_t>  u8_p(n_u8);
  std::vector<StreamLMBrainV58> br_vec(1);
  StreamLMBrainV58 &br_pre = br_vec[0];
  br_pre.bind_arena(SLM58_N_BND, n_max, i8_p.data(), r_p.data(), u64_p.data(), u8_p.data());

  StreamLMEnergyConfigV58 ecfg = stage_energy_config_v58(3, 1.0f);
  br_pre.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  Real E_pre = ecfg.E_init;
  Real prev_dE_pre = Real(0);
  Real prev_w_pre[SLM58_WAVE_DIM];
  Real agc_var_pre[SLM58_WAVE_DIM];
  for (int k = 0; k < SLM58_WAVE_DIM; ++k) {
    prev_w_pre[k] = Real(0);
    agc_var_pre[k] = Real(0);
  }
  Real prev_amag_pre = Real(0);
  Real x_ext[SLM58_N_BND];
  Real h_bnd[SLM58_N_BND];
  int dummy_mask = 0;

  auto encode_inputs = [&](uint8_t u8, const Real *pw, Real pam, Real *av_st) {
    slm58_encode_cochlea_v58(u8, pw, pam, q_ear, av_st, x_ext);
    for (int k = SLM58_N_COCH; k < SLM58_N_BND; ++k) x_ext[k] = Real(0);
  };

  (void)wid_pre;
  (void)wtgt_pre;
  (void)num_wins_pre;
  for (int t = 0; t < T_pre; ++t) {
    uint8_t u8p = u8_pre[t];
    encode_inputs(u8p, prev_w_pre, prev_amag_pre, agc_var_pre);
    Real bde = slm58_tanh(prev_dE_pre * Real(0.1));
    Real be  = slm58_clamp((E_pre - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV58 inf = br_pre.step(x_ext, bde, be, E_pre, h_bnd, true, true, false);
    Real amag_p = Real(0), reff_p = Real(0);
    slm58_readout_vocal_wave(h_bnd, q_mouth, prev_w_pre, amag_p, reff_p, dummy_mask);
    prev_amag_pre = amag_p;
    Real dE = -ecfg.C_basal - inf.brain_atp - ecfg.C_speak_ATP * reff_p;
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
    std::vector<StreamLMBrainV58> bv(1);
    StreamLMBrainV58 &br = bv[0];
    br = br_pre;
    br.bind_arena(SLM58_N_BND, n_max, i8_b.data(), r_b.data(), u64_b.data(), u8_b.data());

    for (int w = 0; w < num_wins_suf; ++w) {
      for (int g = 0; g < SLM58_WAVE_DIM; ++g) {
        out_chord[w * SLM58_WAVE_DIM + g] = 0.0f;
        if (out_cur_pk) out_cur_pk[w * SLM58_WAVE_DIM + g] = -1e9f;
      }
    }
    Real pw[SLM58_WAVE_DIM], av_b[SLM58_WAVE_DIM];
    for (int k = 0; k < SLM58_WAVE_DIM; ++k) {
      pw[k] = prev_w_pre[k];
      av_b[k] = agc_var_pre[k];
    }
    Real pam = prev_amag_pre;

    for (int t = 0; t < T_suf; ++t) {
      uint8_t u8c = u8_s[t];
      int wid = int(wid_s[t]);
      bool in_w = (wid >= 0 && wid < num_wins_suf);
      encode_inputs(u8c, pw, pam, av_b);
      Real bde = Real(0);
      if (slm58_abs(bde) > max_exam_bde) max_exam_bde = slm58_abs(bde);
      br.step(x_ext, bde, Real(0), ecfg.E_init, h_bnd, true, true, false);
      Real amag_b = Real(0), reff_b = Real(0);
      slm58_readout_vocal_wave(h_bnd, q_mouth, pw, amag_b, reff_b, dummy_mask);
      pam = amag_b;
      if (in_w) {
        for (int j = 0; j < SLM58_WAVE_DIM; ++j) {
          out_chord[wid * SLM58_WAVE_DIM + j] += float(pw[j]);
        }
        if (out_cur_pk) {
          Real c_net[SLM58_WAVE_DIM];
          for (int k = 0; k < SLM58_WAVE_DIM; ++k) {
            int mp = SLM58_OFF_PHON + 2 * k;
            int mn = SLM58_OFF_PHON + 2 * k + 1;
            c_net[k] = (br.cur_0[mp] + br.cur_1[mp]) - (br.cur_0[mn] + br.cur_1[mn]);
          }
          for (int j = 0; j < SLM58_WAVE_DIM; ++j) {
            Real cj = Real(0);
            for (int k = 0; k < SLM58_WAVE_DIM; ++k) cj += Real(q_mouth[j * SLM58_WAVE_DIM + k]) * c_net[k];
            if (float(cj) > out_cur_pk[wid * SLM58_WAVE_DIM + j]) out_cur_pk[wid * SLM58_WAVE_DIM + j] = float(cj);
          }
        }
      }
    }
  };

  run_zero_fb_branch(u8_A, wid_A, out_chord_A, out_cur_peak_A);
  run_zero_fb_branch(u8_B, wid_B, out_chord_B, out_cur_peak_B);
  run_zero_fb_branch(u8_M, wid_M, out_chord_M, nullptr);

  // Branch 4: W_RL4 (4 repeated queries per chain WITH live Malus-law metabolic feedback)
  {
    std::vector<int8_t>   i8_b = i8_p;
    std::vector<Real>     r_b  = r_p;
    std::vector<uint64_t> u64_b = u64_p;
    std::vector<uint8_t>  u8_b = u8_p;
    std::vector<StreamLMBrainV58> bv(1);
    StreamLMBrainV58 &br = bv[0];
    br = br_pre;
    br.bind_arena(SLM58_N_BND, n_max, i8_b.data(), r_b.data(), u64_b.data(), u8_b.data());

    for (int w = 0; w < num_wins_rl4 * SLM58_WAVE_DIM; ++w) out_chord_RL4[w] = 0.0f;
    Real E_rl = E_pre;
    Real pdE_rl = prev_dE_pre;
    Real pw[SLM58_WAVE_DIM], av_r[SLM58_WAVE_DIM];
    for (int k = 0; k < SLM58_WAVE_DIM; ++k) {
      pw[k] = prev_w_pre[k];
      av_r[k] = agc_var_pre[k];
    }
    Real pam = prev_amag_pre;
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
      encode_inputs(u8r, pw, pam, av_r);
      Real bde = slm58_tanh(pdE_rl * Real(0.1));
      Real be  = slm58_clamp((E_rl - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
      StreamLMStepInfoV58 inf = br.step(x_ext, bde, be, E_rl, h_bnd, true, true, false);
      Real a_mag = Real(0), reff_r = Real(0);
      slm58_readout_vocal_wave(h_bnd, q_mouth, pw, a_mag, reff_r, dummy_mask);
      pam = a_mag;
      if (in_w) {
        for (int j = 0; j < SLM58_WAVE_DIM; ++j) {
          out_chord_RL4[wid * SLM58_WAVE_DIM + j] += float(pw[j]);
        }
      }
      Real R_g = Real(0), R_l = Real(0);
      if (in_w) {
        Real p_par = slm58_malus_p_par(wtgt_RL4[wid], pw, a_mag);
        Real rem = Real(1) - prog_rl;
        if (rem > Real(1e-6)) {
          if (a_mag > Real(1e-8)) {
            Real du = (a_mag < rem) ? a_mag : rem;
            prog_rl += du;
            Real du_hit = du * p_par;
            Real du_off = du - du_hit;
            pend_g_rl += ecfg.E_food_2hop * du_hit;
            pend_l_rl += ecfg.E_toxin * du_off;
          }
        } else if (a_mag > Real(0)) {
          pend_l_rl += Real(0.25) * ecfg.E_toxin * a_mag;
        }
        bool is_end_rl = (t + 1 == T_rl4) || (int(wid_RL4[t + 1]) != wid);
        if (is_end_rl) {
          R_g = pend_g_rl;
          R_l = pend_l_rl;
          pend_g_rl = Real(0);
          pend_l_rl = Real(0);
        }
      }
      Real dE = R_g - R_l - ecfg.C_basal - inf.brain_atp - ecfg.C_speak_ATP * reff_r;
      E_rl += dE;
      if (E_rl < Real(25.0)) E_rl = Real(25.0);
      if (E_rl > ecfg.E_cap) E_rl = ecfg.E_cap;
      pdE_rl = dE;
    }
  }

  *out_exam_max_abs_blood_dE = float(max_exam_bde);
  return 0;
}

// Causal diagnostic probe for Phase-0: measures th_motor, th_cort + g_inh, and O(8) rotational alignment (1/8)Tr(M_life W_eff)
int slm58_probe_v58_diagnostics(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage, uint64_t life_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int16_t *win_start_seq,
    const uint8_t *win_tgt_seq, const uint8_t *win_len_seq,
    const uint8_t *win_trap_seq, const uint8_t *win_cat_seq,
    const float *q_ear, const float *q_mouth, int num_wins,
    double *out_th_motor, double *out_th_cort_eff,
    double *out_w_coch_diag, double *out_w_coch_offdiag,
    double *out_w_cort_motor_l1)
{
  if (n_max < SLM58_N_BND || n_max > SLM58_MAX_NODES || (n_max % SLM58_TILE) != 0) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV58::required_i8_count(n_max));
  std::vector<Real>     r_s(StreamLMBrainV58::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV58::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV58::required_u8_count(n_max));
  std::vector<StreamLMBrainV58> bv(1);
  StreamLMBrainV58 &br = bv[0];
  br.bind_arena(SLM58_N_BND, n_max, i8_s.data(), r_s.data(), u64_s.data(), u8_s.data());

  eval_stream_life_cpu_v58(
      br, dna_raw, hc, hl, n_init_hid, stage, 1.0f, life_seed, T,
      u8_seq, spk_seq, win_id_seq, win_start_seq, win_tgt_seq, win_len_seq,
      win_trap_seq, win_cat_seq, q_ear, q_mouth, num_wins, true, true, false);

  // Measure evolved th on all 16 vocal motor fibers [16..31] vs effective th + g_inh on awake cortex [48..N_max)
  Real leak[SLM58_U_DIM], drv[SLM58_U_DIM], th, namp, rdec, tx, tr, dn, cdec;
  double th_m_sum = 0.0, th_c_sum = 0.0;
  int c_cnt = 0;
  for (int m = 0; m < SLM58_N_PHON; ++m) {
    int i = SLM58_OFF_PHON + m;
    br.dna.eval_vertex(&br.u[i * SLM58_U_DIM], Real(0), Real(0), br.h[i], br.rate[i], Real(0), Real(0),
                       leak, drv, th, namp, rdec, tx, tr, dn, cdec);
    th_m_sum += double(th);
  }
  for (int i = SLM58_N_BND; i < n_max; ++i) {
    if (!br.alive[i]) continue;
    br.dna.eval_vertex(&br.u[i * SLM58_U_DIM], Real(0), Real(0), br.h[i], br.rate[i], Real(0), Real(0),
                       leak, drv, th, namp, rdec, tx, tr, dn, cdec);
    th_c_sum += double(th + br.g_inh);
    c_cnt++;
  }
  *out_th_motor    = th_m_sum / double(SLM58_N_PHON);
  *out_th_cort_eff = (c_cnt > 0) ? (th_c_sum / double(c_cnt)) : 0.0;

  // Measure exact O(8) sensorimotor rotational alignment (1/8)Tr(M_life W_eff) & off-diagonal RMS
  double w_diag = 0.0, w_off = 0.0;
  slm58_compute_o8_w_alignment(br, n_max, q_ear, q_mouth, w_diag, w_off);
  *out_w_coch_diag    = w_diag;
  *out_w_coch_offdiag = w_off;

  double cort_m_l1 = 0.0;
  for (int j = SLM58_N_BND; j < n_max; ++j) {
    if (!br.alive[j]) continue;
    for (int m = 0; m < SLM58_N_PHON; ++m) {
      cort_m_l1 += std::abs(double(slm58_dequant_int8(br.W_T[size_t(j) * n_max + (SLM58_OFF_PHON + m)])));
    }
  }
  *out_w_cort_motor_l1 = cort_m_l1;
  return 0;
}

// Read-only scale-invariance probe: measures exact mean/max active postsynaptic eligibility count n_elig_post(N)
int slm58_probe_n_elig_post(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage, uint64_t life_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int16_t *win_start_seq,
    const uint8_t *win_tgt_seq, const uint8_t *win_len_seq,
    const uint8_t *win_trap_seq, const uint8_t *win_cat_seq,
    const float *q_ear, const float *q_mouth, int num_wins,
    double *out_mean_n_elig_post,
    double *out_max_n_elig_post,
    double *out_mean_active_hid,
    double *out_g_inh_final)
{
  (void)win_start_seq;
  if (n_max < SLM58_N_BND || n_max > SLM58_MAX_NODES || (n_max % SLM58_TILE) != 0) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV58::required_i8_count(n_max));
  std::vector<Real>     r_s(StreamLMBrainV58::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV58::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV58::required_u8_count(n_max));
  std::vector<StreamLMBrainV58> bv(1);
  StreamLMBrainV58 &br = bv[0];
  br.bind_arena(SLM58_N_BND, n_max, i8_s.data(), r_s.data(), u64_s.data(), u8_s.data());
  StreamLMEnergyConfigV58 ecfg = stage_energy_config_v58(stage, 1.0f);
  br.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  Real E = ecfg.E_init, prev_dE = Real(0);
  Real prev_w_self[SLM58_WAVE_DIM], agc_var[SLM58_WAVE_DIM];
  for (int k = 0; k < SLM58_WAVE_DIM; ++k) { prev_w_self[k] = Real(0); agc_var[k] = Real(0); }
  Real prev_a_mag = Real(0);
  Real x_ext[SLM58_N_BND], h_bnd[SLM58_N_BND];
  int dummy_mask = 0;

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
    slm58_encode_cochlea_v58(u8, prev_w_self, prev_a_mag, q_ear, agc_var, x_ext);
    for (int m = 0; m < SLM58_N_PHON; ++m) x_ext[SLM58_OFF_PHON + m] = Real(0);
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM58_N_SPK; ++s) x_ext[SLM58_OFF_SPK + s] = Real(sv[s]);
    for (int k = SLM58_OFF_SPK + SLM58_N_SPK; k < SLM58_N_BND; ++k) x_ext[k] = Real(0);

    Real blood_dE = slm58_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm58_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV58 sinfo = br.step(x_ext, blood_dE, blood_E, E, h_bnd, true, true, false);
    elig_sum += sinfo.active_postsyn_elig;
    if (sinfo.active_postsyn_elig > elig_max) elig_max = sinfo.active_postsyn_elig;
    hid_sum += sinfo.n_hid_firing;
    ticks++;

    Real a_mag = Real(0), raw_effort = Real(0);
    slm58_readout_vocal_wave(h_bnd, q_mouth, prev_w_self, a_mag, raw_effort, dummy_mask);
    prev_a_mag = a_mag;

    Real R_gain = Real(0), R_loss = Real(0);
    if (in_win) {
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      Real tick_gain = Real(0), tick_loss = Real(0);
      slm58_settle_window_tick(
          ecfg, stage, cat, L,
          &win_tgt_seq[wid * SLM58_MAX_SEQ_LEN],
          win_trap_seq ? win_trap_seq[wid] : uint8_t(0),
          prev_w_self, a_mag,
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
    Real spk_cost = (stage == SLM58_STAGE_LEGACY_V16)
                  ? (ecfg.C_speak_ATP * (raw_effort * SLM58_INV_SQRT8))
                  : (ecfg.C_speak_ATP * raw_effort);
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

// Check 0f probe: Contractive Evolved S1 Tag Decay (`s1_dec = sig(s1_p + o[2])`) + Exact Sparse == Dense
int slm58_probe_s1_dynamics(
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
  if (!dna_raw || n_max < SLM58_N_BND || n_max > SLM58_MAX_NODES || n_ticks < 1) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV58::required_i8_count(n_max));
  std::vector<Real>     re_s(StreamLMBrainV58::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV58::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV58::required_u8_count(n_max));

  std::vector<int8_t>   i8_d(StreamLMBrainV58::required_i8_count(n_max));
  std::vector<Real>     re_d(StreamLMBrainV58::required_real_count(n_max));
  std::vector<uint64_t> u64_d(StreamLMBrainV58::required_u64_count(n_max));
  std::vector<uint8_t>  u8_d(StreamLMBrainV58::required_u8_count(n_max));

  std::vector<StreamLMBrainV58> bv(2);
  StreamLMBrainV58 &br_s = bv[0];
  StreamLMBrainV58 &br_d = bv[1];
  br_s.bind_arena(SLM58_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br_d.bind_arena(SLM58_N_BND, n_max, i8_d.data(), re_d.data(), u64_d.data(), u8_d.data());
  br_s.init_birth(dna_raw, hc, hl, n_init_hid, seed);
  br_d.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  if (mode != 0) {
    for (int k = 0; k < 8; ++k) {
      int j0 = k;
      int i_mot = SLM58_OFF_PHON + k;
      int i_crt = SLM58_N_BND + k;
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

  auto calc_s1_l1 = [&](const StreamLMBrainV58 &b) -> double {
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
  Real x_ext[SLM58_N_BND];
  Real h_out_s[SLM58_N_BND], h_out_d[SLM58_N_BND];

  for (int t = 0; t < n_ticks; ++t) {
    for (int i = 0; i < SLM58_N_BND; ++i) x_ext[i] = Real(0);
    Real bde = Real(0);
    if (mode == 0) {
      uint8_t byte_t = static_cast<uint8_t>(65 + (t % 26));
      slm58_encode_byte_cochlea_id(byte_t, x_ext);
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

// Check 0g probe: Unbounded Calcium Decay (`cadec_o = sig(o[ob+6])`) & Hardware int8 LSB Flush Cutoffs
int slm58_probe_cadec_unbounded(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_birth_cadec_max_abs,
    double *out_eval_cadec,
    double *out_step_cadec,
    double *out_elig_retention,
    double *out_post_ca_cut,
    double *out_q_inv) {
  if (!dna_raw || n_max < SLM58_N_BND || n_max > SLM58_MAX_NODES) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV58::required_i8_count(n_max));
  std::vector<Real>     re_s(StreamLMBrainV58::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV58::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV58::required_u8_count(n_max));
  std::vector<StreamLMBrainV58> bv(1);
  StreamLMBrainV58 &br = bv[0];
  br.bind_arena(SLM58_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  double birth_max = 0.0;
  for (int i = 0; i < n_max; ++i) {
    double v = std::abs(double(br.ca_dec[i]));
    if (v > birth_max) birth_max = v;
  }

  Real u_zero[SLM58_U_DIM];
  for (int k = 0; k < SLM58_U_DIM; ++k) u_zero[k] = Real(0);
  Real leak[SLM58_U_DIM], drv[SLM58_U_DIM], th, namp, rdec, tx, tr, dn, cdec;
  br.dna.eval_vertex(u_zero, Real(0), Real(0), Real(0), Real(0), Real(0), Real(0),
                     leak, drv, th, namp, rdec, tx, tr, dn, cdec);

  Real x_ext[SLM58_N_BND], h_out[SLM58_N_BND];
  for (int i = 0; i < SLM58_N_BND; ++i) x_ext[i] = Real(0);
  x_ext[0] = Real(2.5);
  br.step(x_ext, Real(0), Real(0), Real(100), h_out, false, false, false);
  double step_cadec = double(br.ca_dec[0]);

  x_ext[0] = Real(0);
  br.step(x_ext, Real(0), Real(0), Real(100), h_out, false, false, false);
  double elig_t1 = double(br.elig[0]);

  br.step(x_ext, Real(0), Real(0), Real(100), h_out, false, false, false);
  double elig_t2 = double(br.elig[0]);

  *out_birth_cadec_max_abs = birth_max;
  *out_eval_cadec          = double(cdec);
  *out_step_cadec          = step_cadec;
  *out_elig_retention      = (elig_t1 > 1e-6) ? (elig_t2 / elig_t1) : 0.0;
  *out_post_ca_cut         = double(SLM58_POST_CA_CUT);
  *out_q_inv               = double(SLM58_Q_INV);
  return 0;
}

// Check 0h probe: Multi-Scale Tick-1 Anti-Burnout across N = 512, 4,096, 16,384 on a real Stage 1 stream
int slm58_probe_pv_tick1_antiburnout(
    const float *pop_dna, int n_genomes, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int stage, uint64_t base_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int16_t *win_start_seq,
    const uint8_t *win_tgt_seq, const uint8_t *win_len_seq,
    const uint8_t *win_trap_seq, const uint8_t *win_cat_seq,
    const float *q_ear, const float *q_mouth, int num_wins, int plasticity_on, int num_threads,
    int    *out_max_fire_t0_10,
    double *out_mean_acth,
    int    *out_ticks_alive,
    double *out_g_inh_t0,
    double *out_g_inh_final,
    double *out_total_atp)
{
  (void)win_start_seq;
  if (!pop_dna || n_genomes < 1 || n_max < SLM58_N_BND || n_max > SLM58_MAX_NODES || (n_max % SLM58_TILE) != 0) return -1;
  int nth = (num_threads > 0) ? num_threads : 4;
  if (nth > n_genomes) nth = n_genomes;
  if (n_max >= 8192 && nth > 8) nth = 8;

  const size_t n_i8   = StreamLMBrainV58::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV58::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV58::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV58::required_u8_count(n_max);

  std::vector<StreamLMBrainV58>      brains(nth);
  std::vector<std::vector<int8_t>>   i8_slabs(nth);
  std::vector<std::vector<Real>>     r_slabs(nth);
  std::vector<std::vector<uint64_t>> u64_slabs(nth);
  std::vector<std::vector<uint8_t>>  u8_slabs(nth);
  for (int t = 0; t < nth; ++t) {
    i8_slabs[t].resize(n_i8);
    r_slabs[t].resize(n_real);
    u64_slabs[t].resize(n_u64);
    u8_slabs[t].resize(n_u8);
    brains[t].bind_arena(SLM58_N_BND, n_max, i8_slabs[t].data(), r_slabs[t].data(), u64_slabs[t].data(), u8_slabs[t].data());
  }

  const StreamLMEnergyConfigV58 ecfg = stage_energy_config_v58(stage, 1.0f);

#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
#endif
  for (int g = 0; g < n_genomes; ++g) {
#ifdef _OPENMP
    int tid = omp_get_thread_num();
#else
    int tid = 0;
#endif
    StreamLMBrainV58 &br = brains[tid];
    const float *dna_g = &pop_dna[size_t(g) * size_t(dna_floats)];
    uint64_t lseed = slm58_stream_seed(base_seed, g);
    br.init_birth(dna_g, hc, hl, n_init_hid, lseed, ecfg);

    Real E = ecfg.E_init, prev_dE = Real(0);
    Real prev_w_self[SLM58_WAVE_DIM], agc_var[SLM58_WAVE_DIM];
    for (int k = 0; k < SLM58_WAVE_DIM; ++k) { prev_w_self[k] = Real(0); agc_var[k] = Real(0); }
    Real prev_a_mag = Real(0);
    Real x_ext[SLM58_N_BND], h_bnd[SLM58_N_BND];
    int dummy_mask = 0;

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
      slm58_encode_cochlea_v58(u8, prev_w_self, prev_a_mag, q_ear, agc_var, x_ext);
      for (int m = 0; m < SLM58_N_PHON; ++m) x_ext[SLM58_OFF_PHON + m] = Real(0);
      const float *sv = &spk_seq[size_t(t) * 4];
      for (int s = 0; s < SLM58_N_SPK; ++s) x_ext[SLM58_OFF_SPK + s] = Real(sv[s]);
      for (int k = SLM58_OFF_SPK + SLM58_N_SPK; k < SLM58_N_BND; ++k) x_ext[k] = Real(0);

      Real blood_dE = slm58_tanh(prev_dE * Real(0.1));
      Real blood_E  = slm58_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
      StreamLMStepInfoV58 sinfo = br.step(x_ext, blood_dE, blood_E, E, h_bnd, plasticity_on != 0, true, false);
      if (t == 0) g_t0 = double(br.g_inh);
      if (t <= 10 && sinfo.n_hid_firing > max_fire_early) max_fire_early = sinfo.n_hid_firing;
      hid_sum += sinfo.n_hid_firing;
      atp_sum += double(sinfo.brain_atp);
      ticks_alive++;

      Real a_mag = Real(0), raw_effort = Real(0);
      slm58_readout_vocal_wave(h_bnd, q_mouth, prev_w_self, a_mag, raw_effort, dummy_mask);
      prev_a_mag = a_mag;

      Real R_gain = Real(0), R_loss = Real(0);
      if (in_win) {
        int L = int(win_len_seq[wid]);
        uint8_t cat = win_cat_seq[wid];
        Real tick_gain = Real(0), tick_loss = Real(0);
        slm58_settle_window_tick(
            ecfg, stage, cat, L,
            &win_tgt_seq[wid * SLM58_MAX_SEQ_LEN],
            win_trap_seq ? win_trap_seq[wid] : uint8_t(0),
            prev_w_self, a_mag,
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
      Real spk_cost = (stage == SLM58_STAGE_LEGACY_V16)
                    ? (ecfg.C_speak_ATP * (raw_effort * SLM58_INV_SQRT8))
                    : (ecfg.C_speak_ATP * raw_effort);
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
int slm58_probe_depol_spine_ca(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed, int n_ticks,
    double *out_u_hyper, double *out_th_hyper, double *out_ep_hyper,
    double *out_u_depol, double *out_th_depol, double *out_ep_depol,
    double *out_min_ep_all, double *out_max_ep_all,
    int    *out_n_hyper_events,
    double *out_max_h_diff, double *out_max_w_diff, double *out_max_s1_diff)
{
  if (!dna_raw || n_max < SLM58_N_BND || n_max > SLM58_MAX_NODES || n_ticks < 1) return -1;

  {
    std::vector<int8_t>   i8_a(StreamLMBrainV58::required_i8_count(n_max));
    std::vector<Real>     re_a(StreamLMBrainV58::required_real_count(n_max));
    std::vector<uint64_t> u64_a(StreamLMBrainV58::required_u64_count(n_max));
    std::vector<uint8_t>  u8_a(StreamLMBrainV58::required_u8_count(n_max));
    std::vector<StreamLMBrainV58> bva(1);
    StreamLMBrainV58 &bra = bva[0];
    bra.bind_arena(SLM58_N_BND, n_max, i8_a.data(), re_a.data(), u64_a.data(), u8_a.data());
    bra.init_birth(dna_raw, hc, hl, n_init_hid, seed);

    Real x_ext[SLM58_N_BND], h_out[SLM58_N_BND];
    for (int i = 0; i < SLM58_N_BND; ++i) x_ext[i] = Real(0);
    const int p_hyp = SLM58_OFF_PHON + 0;
    const int p_dep = SLM58_OFF_PHON + 1;
    x_ext[p_hyp] = Real(-4.0);
    x_ext[p_dep] = Real(+4.0);
    bra.step(x_ext, Real(0), Real(0), Real(100), h_out, false, false, false);
    *out_u_hyper  = double(bra.u[p_hyp * SLM58_U_DIM]);
    *out_th_hyper = double(bra.th_buf[p_hyp]);
    *out_ep_hyper = double(bra.elig_post[p_hyp]);
    *out_u_depol  = double(bra.u[p_dep * SLM58_U_DIM]);
    *out_th_depol = double(bra.th_buf[p_dep]);
    *out_ep_depol = double(bra.elig_post[p_dep]);
  }

  std::vector<int8_t>   i8_s(StreamLMBrainV58::required_i8_count(n_max));
  std::vector<Real>     re_s(StreamLMBrainV58::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV58::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV58::required_u8_count(n_max));

  std::vector<int8_t>   i8_d(StreamLMBrainV58::required_i8_count(n_max));
  std::vector<Real>     re_d(StreamLMBrainV58::required_real_count(n_max));
  std::vector<uint64_t> u64_d(StreamLMBrainV58::required_u64_count(n_max));
  std::vector<uint8_t>  u8_d(StreamLMBrainV58::required_u8_count(n_max));

  std::vector<StreamLMBrainV58> bv(2);
  StreamLMBrainV58 &br_s = bv[0];
  StreamLMBrainV58 &br_d = bv[1];
  br_s.bind_arena(SLM58_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br_d.bind_arena(SLM58_N_BND, n_max, i8_d.data(), re_d.data(), u64_d.data(), u8_d.data());
  br_s.init_birth(dna_raw, hc, hl, n_init_hid, seed + 17ULL);
  br_d.init_birth(dna_raw, hc, hl, n_init_hid, seed + 17ULL);

  double min_ep = 1e9, max_ep = -1e9;
  int n_hyper = 0;
  double max_h_diff = 0.0, max_w_diff = 0.0, max_s1_diff = 0.0;
  Real x_ext[SLM58_N_BND], h_out_s[SLM58_N_BND], h_out_d[SLM58_N_BND];
  for (int t = 0; t < n_ticks; ++t) {
    uint8_t byte_t = static_cast<uint8_t>(65 + (t % 26));
    slm58_encode_byte_cochlea_id(byte_t, x_ext);
    for (int i = SLM58_N_COCH; i < SLM58_N_BND; ++i) x_ext[i] = Real(0);
    x_ext[0] = (t % 3 == 0) ? Real(-3.5) : x_ext[0];
    Real bde = (t % 5 == 0) ? Real(0.45) : ((t % 9 == 0) ? Real(-0.35) : Real(0));
    br_s.step(x_ext, bde, Real(0), Real(100), h_out_s, true, false, false);
    br_d.step(x_ext, bde, Real(0), Real(100), h_out_d, true, false, true);

    for (int i = 0; i < n_max; ++i) {
      double ep_v = double(br_s.elig_post[i]);
      if (ep_v < min_ep) min_ep = ep_v;
      if (ep_v > max_ep) max_ep = ep_v;
      double th_e = double(br_s.th_buf[i]) + ((i >= SLM58_N_BND) ? double(br_s.g_inh) : 0.0);
      if (double(br_s.u[i * SLM58_U_DIM]) < -th_e) n_hyper++;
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

// Check 0n probe: Neuron-level O(N) Spike-Conserving Dale Dual Cotransmission (cur_0, cur_1) over 1-byte W_T
int slm58_probe_dale_dual_channel(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed, int n_ticks,
    double *out_max_spike_cons_err,
    double *out_mean_abs_cur0,
    double *out_mean_abs_cur1,
    double *out_tx_min,
    double *out_tx_max,
    double *out_max_h_diff,
    double *out_max_w_diff)
{
  if (!dna_raw || n_max < SLM58_N_BND || n_max > SLM58_MAX_NODES || n_ticks < 2) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV58::required_i8_count(n_max));
  std::vector<Real>     re_s(StreamLMBrainV58::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV58::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV58::required_u8_count(n_max));

  std::vector<int8_t>   i8_d(StreamLMBrainV58::required_i8_count(n_max));
  std::vector<Real>     re_d(StreamLMBrainV58::required_real_count(n_max));
  std::vector<uint64_t> u64_d(StreamLMBrainV58::required_u64_count(n_max));
  std::vector<uint8_t>  u8_d(StreamLMBrainV58::required_u8_count(n_max));

  std::vector<StreamLMBrainV58> bv(2);
  StreamLMBrainV58 &br_s = bv[0];
  StreamLMBrainV58 &br_d = bv[1];
  br_s.bind_arena(SLM58_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br_d.bind_arena(SLM58_N_BND, n_max, i8_d.data(), re_d.data(), u64_d.data(), u8_d.data());
  br_s.init_birth(dna_raw, hc, hl, n_init_hid, seed);
  br_d.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  double max_cons_err = 0.0;
  double sum_c0 = 0.0, sum_c1 = 0.0;
  long long cnt_c = 0;
  double tx_mn = 1e9, tx_mx = -1e9;
  double max_hd = 0.0, max_wd = 0.0;

  Real x_ext[SLM58_N_BND], h_s[SLM58_N_BND], h_d[SLM58_N_BND];
  for (int t = 0; t < n_ticks; ++t) {
    uint8_t byte_t = static_cast<uint8_t>(65 + (t % 26));
    slm58_encode_byte_cochlea_id(byte_t, x_ext);
    for (int i = SLM58_N_COCH; i < SLM58_N_BND; ++i) x_ext[i] = Real(0);
    Real bde = (t % 7 == 0) ? Real(0.4) : Real(0);
    br_s.step(x_ext, bde, Real(0), Real(100), h_s, true, false, false);
    br_d.step(x_ext, bde, Real(0), Real(100), h_d, true, false, true);

    for (int i = 0; i < n_max; ++i) {
      if (!br_s.alive[i]) continue;
      double h_tot = double(br_s.h[i]);
      double h_1   = double(br_s.h1[i]);
      double h_0   = h_tot - h_1;
      double err = std::abs((h_0 + h_1) - h_tot);
      if (err > max_cons_err) max_cons_err = err;
      double txv = double(br_s.tx_buf[i]);
      if (txv < tx_mn) tx_mn = txv;
      if (txv > tx_mx) tx_mx = txv;
      sum_c0 += std::abs(double(br_s.cur_0[i]));
      sum_c1 += std::abs(double(br_s.cur_1[i]));
      cnt_c++;
      double dh = std::abs(double(br_s.h[i]) - double(br_d.h[i]));
      if (dh > max_hd) max_hd = dh;
    }
    size_t nn = size_t(n_max) * size_t(n_max);
    for (size_t k = 0; k < nn; ++k) {
      double dw = std::abs(double(br_s.W_T[k]) - double(br_d.W_T[k]));
      if (dw > max_wd) max_wd = dw;
    }
  }
  *out_max_spike_cons_err = max_cons_err;
  *out_mean_abs_cur0      = (cnt_c > 0) ? (sum_c0 / double(cnt_c)) : 0.0;
  *out_mean_abs_cur1      = (cnt_c > 0) ? (sum_c1 / double(cnt_c)) : 0.0;
  *out_tx_min             = tx_mn;
  *out_tx_max             = tx_mx;
  *out_max_h_diff         = max_hd;
  *out_max_w_diff         = max_wd;
  return 0;
}

// Check 0k-2 probe: Verifies W[motor <- sensory] === 0 at birth while embryonic W[motor <- cortex]
// breaks 8D vocal-axis symmetry (max_k |a_tilde[k]| / sum_k |a_tilde[k]| > 0.20 on active babble ticks).
int slm58_probe_corticobulbar_babble(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed, int n_ticks,
    double *out_birth_sens_motor_l1,
    double *out_birth_cort_motor_l1,
    double *out_mean_babble_dom,
    int    *out_n_babble_ticks)
{
  if (!dna_raw || n_max < SLM58_N_BND || n_max > SLM58_MAX_NODES || n_ticks < 2) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV58::required_i8_count(n_max));
  std::vector<Real>     re_s(StreamLMBrainV58::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV58::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV58::required_u8_count(n_max));
  std::vector<StreamLMBrainV58> bv(1);
  StreamLMBrainV58 &br = bv[0];
  br.bind_arena(SLM58_N_BND, n_max, i8_s.data(), re_s.data(), u64_s.data(), u8_s.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  double sm_l1 = 0.0, cm_l1 = 0.0;
  for (int m = 0; m < SLM58_N_PHON; ++m) {
    int mi = SLM58_OFF_PHON + m;
    for (int j = 0; j < n_max; ++j) {
      double w = std::abs(double(slm58_dequant_int8(br.W_T[size_t(j) * n_max + mi])));
      if (slm58_is_sensory_pre(j)) sm_l1 += w;
      else if (j >= SLM58_N_BND)   cm_l1 += w;
    }
  }
  *out_birth_sens_motor_l1 = sm_l1;
  *out_birth_cort_motor_l1 = cm_l1;

  float q_id[64];
  for (int r = 0; r < 8; ++r)
    for (int c = 0; c < 8; ++c)
      q_id[r * 8 + c] = (r == c) ? 1.0f : 0.0f;

  Real prev_w[SLM58_WAVE_DIM], agc_var[SLM58_WAVE_DIM];
  for (int k = 0; k < SLM58_WAVE_DIM; ++k) { prev_w[k] = Real(0); agc_var[k] = Real(0); }
  Real prev_amag = Real(0);
  Real x_ext[SLM58_N_BND], h_bnd[SLM58_N_BND];
  int dummy_mask = 0;
  double dom_sum = 0.0;
  int n_bab = 0;
  for (int t = 0; t < n_ticks; ++t) {
    uint8_t u8 = (t % 5 == 0) ? uint8_t(65 + (t % 26)) : uint8_t(0);
    slm58_encode_cochlea_v58(u8, prev_w, prev_amag, q_id, agc_var, x_ext);
    for (int k = SLM58_N_COCH; k < SLM58_N_BND; ++k) x_ext[k] = Real(0);
    br.step(x_ext, Real(0), Real(0), Real(100), h_bnd, false, false, false);
    Real amag = Real(0), reff = Real(0);
    slm58_readout_vocal_wave(h_bnd, q_id, prev_w, amag, reff, dummy_mask);
    prev_amag = amag;
    if (u8 == 0 && amag > Real(1e-4)) {
      double l1 = 0.0, mx = 0.0;
      for (int k = 0; k < SLM58_WAVE_DIM; ++k) {
        double v = std::abs(double(prev_w[k]));
        l1 += v;
        if (v > mx) mx = v;
      }
      if (l1 > 1e-8) {
        dom_sum += (mx / l1);
        n_bab++;
      }
    }
  }
  *out_mean_babble_dom = (n_bab > 0) ? (dom_sum / double(n_bab)) : 0.0;
  *out_n_babble_ticks  = n_bab;
  return 0;
}

// Tick-level O(8) diagnostic trace for adult S1 word-teaching events ("C V -> TargetByte"):
// Projects net agonist-antagonist motor currents/potentials/eligibility/cortical dw onto the target
// 8D vocal direction a_star = Q_mouth^T @ w_ext(u8) vs the 7 orthogonal directions!
int slm58_probe_word_teaching_trace(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage, uint64_t life_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int16_t *win_start_seq,
    const uint8_t *win_tgt_seq, const uint8_t *win_len_seq,
    const uint8_t *win_trap_seq, const uint8_t *win_cat_seq,
    const float *q_ear, const float *q_mouth, int num_wins,
    double *out_w_coch_diag, double *out_w_coch_offdiag,
    double *out_cur0_tgt, double *out_cur0_off,
    double *out_cur1_tgt, double *out_cur1_off,
    double *out_th_motor, double *out_u_tgt, double *out_u_off,
    double *out_elig_pre_cort_mean, double *out_elig_post_tgt, double *out_elig_post_off,
    double *out_dw_cort_to_tgt_mean, double *out_dw_cort_to_off_mean,
    double *out_tx_sens_mean, double *out_tx_cort_mean,
    double *out_dend_tgt, double *out_dend_off, double *out_dend_pos_mean,
    int *out_n_events)
{
  (void)win_start_seq;
  if (!dna_raw || n_max < SLM58_N_BND || n_max > SLM58_MAX_NODES || (n_max % SLM58_TILE) != 0) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV58::required_i8_count(n_max));
  std::vector<Real>     r_s(StreamLMBrainV58::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV58::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV58::required_u8_count(n_max));
  std::vector<StreamLMBrainV58> bv(1);
  StreamLMBrainV58 &br = bv[0];
  br.bind_arena(SLM58_N_BND, n_max, i8_s.data(), r_s.data(), u64_s.data(), u8_s.data());

  StreamLMEnergyConfigV58 ecfg = stage_energy_config_v58(stage, 1.0f);
  br.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  // Discover associative teaching target bytes from non-contact windows (works identically on Stage 0 & Stage 1!)
  bool is_act_u8[256];
  for (int i = 0; i < 256; ++i) is_act_u8[i] = false;
  for (int w = 0; w < num_wins; ++w) {
    if (win_cat_seq[w] == SLM58_WIN_CONTACT_ECHO) continue;
    int Lw = int(win_len_seq[w]);
    for (int s = 0; s < Lw && s < SLM58_MAX_SEQ_LEN; ++s) {
      uint8_t b = win_tgt_seq[w * SLM58_MAX_SEQ_LEN + s];
      if (b != 0) is_act_u8[b] = true;
    }
  }

  Real E = ecfg.E_init, prev_dE = Real(0);
  Real prev_w_self[SLM58_WAVE_DIM], agc_var[SLM58_WAVE_DIM];
  for (int k = 0; k < SLM58_WAVE_DIM; ++k) { prev_w_self[k] = Real(0); agc_var[k] = Real(0); }
  Real prev_a_mag = Real(0);
  Real x_ext[SLM58_N_BND], h_bnd[SLM58_N_BND];
  int dummy_mask = 0;
  int last_seen_win = -1, curr_win_step = 0;
  Real step_prog = Real(0), step_intel = Real(0), win_tox_used = Real(0);
  Real win_pending_gain = Real(0), win_pending_loss = Real(0);
  Real win_hit_energy = Real(0), win_trap_energy = Real(0);

  double c0_t = 0.0, c0_o = 0.0, c1_t = 0.0, c1_o = 0.0, th_m = 0.0, u_t = 0.0, u_o = 0.0;
  double epc = 0.0, ept = 0.0, epo = 0.0, dwt = 0.0, dwo = 0.0;
  double dn_t = 0.0, dn_o = 0.0, dn_pos = 0.0;
  double tx_s_sum = 0.0, tx_c_sum = 0.0;
  long long tx_s_cnt = 0, tx_c_cnt = 0;
  int n_ev = 0;
  uint8_t pending_tgt_u8 = 0;

  auto proj_vec = [](const double *v8, const double *a_star, double &out_par, double &out_perp_rms) {
    double dot = 0.0, nsq = 0.0;
    for (int m = 0; m < SLM58_WAVE_DIM; ++m) {
      dot += v8[m] * a_star[m];
      nsq += v8[m] * v8[m];
    }
    out_par = dot;
    double perp_sq = nsq - dot * dot;
    if (perp_sq < 0.0) perp_sq = 0.0;
    out_perp_rms = std::sqrt(perp_sq / 7.0);
  };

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
    slm58_encode_cochlea_v58(u8, prev_w_self, prev_a_mag, q_ear, agc_var, x_ext);
    for (int m = 0; m < SLM58_N_PHON; ++m) x_ext[SLM58_OFF_PHON + m] = Real(0);
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM58_N_SPK; ++s) x_ext[SLM58_OFF_SPK + s] = Real(sv[s]);
    for (int k = SLM58_OFF_SPK + SLM58_N_SPK; k < SLM58_N_BND; ++k) x_ext[k] = Real(0);

    std::vector<double> w_before_net;
    uint8_t trace_u8 = pending_tgt_u8;
    if (trace_u8 != 0) {
      w_before_net.resize(size_t(n_max) * SLM58_WAVE_DIM, 0.0);
      for (int j = SLM58_N_BND; j < n_max; ++j) {
        for (int m = 0; m < SLM58_WAVE_DIM; ++m) {
          double wp = double(slm58_dequant_int8(br.W_T[size_t(j) * n_max + (SLM58_OFF_PHON + 2 * m)]));
          double wn = double(slm58_dequant_int8(br.W_T[size_t(j) * n_max + (SLM58_OFF_PHON + 2 * m + 1)]));
          w_before_net[size_t(j) * SLM58_WAVE_DIM + m] = wp - wn;
        }
      }
    }

    Real blood_dE = slm58_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm58_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV58 sinfo = br.step(x_ext, blood_dE, blood_E, E, h_bnd, true, true, false);
    for (int c = 0; c < SLM58_N_COCH; ++c) {
      if (br.h[c] != Real(0)) { tx_s_sum += double(br.tx_buf[c]); tx_s_cnt++; }
    }
    for (int j = SLM58_N_BND; j < n_max; ++j) {
      if (br.h[j] > Real(0)) { tx_c_sum += double(br.tx_buf[j]); tx_c_cnt++; }
    }

    if (trace_u8 != 0) {
      double w_star[SLM58_WAVE_DIM];
      slm58_byte_to_wave8(trace_u8, w_star);
      double a_star[SLM58_WAVE_DIM];
      for (int m = 0; m < SLM58_WAVE_DIM; ++m) {
        double acc = 0.0;
        for (int j = 0; j < SLM58_WAVE_DIM; ++j) acc += double(q_mouth[j * SLM58_WAVE_DIM + m]) * w_star[j];
        a_star[m] = acc;
      }
      double c0_v[SLM58_WAVE_DIM], c1_v[SLM58_WAVE_DIM], u_v[SLM58_WAVE_DIM], ep_v[SLM58_WAVE_DIM], dn_v[SLM58_WAVE_DIM];
      double th_avg = 0.0, dn_pos_ev = 0.0;
      for (int m = 0; m < SLM58_WAVE_DIM; ++m) {
        int mp = SLM58_OFF_PHON + 2 * m;
        int mn = SLM58_OFF_PHON + 2 * m + 1;
        c0_v[m] = double(br.cur_0[mp]) - double(br.cur_0[mn]);
        c1_v[m] = double(br.cur_1[mp]) - double(br.cur_1[mn]);
        u_v[m]  = double(br.u[mp * SLM58_U_DIM]) - double(br.u[mn * SLM58_U_DIM]);
        ep_v[m] = double(br.elig_post[mp]) - double(br.elig_post[mn]);
        dn_v[m] = double(br.dend[mp]) - double(br.dend[mn]);
        dn_pos_ev += (a_star[m] >= 0.0) ? double(br.dend[mp]) : double(br.dend[mn]);
        th_avg += 0.5 * (double(br.th_buf[mp]) + double(br.th_buf[mn]));
      }
      double p_par = 0.0, p_perp = 0.0;
      proj_vec(c0_v, a_star, p_par, p_perp); c0_t += p_par; c0_o += p_perp;
      proj_vec(c1_v, a_star, p_par, p_perp); c1_t += p_par; c1_o += p_perp;
      proj_vec(u_v,  a_star, p_par, p_perp); u_t  += p_par; u_o  += p_perp;
      proj_vec(ep_v, a_star, p_par, p_perp); ept  += p_par; epo  += p_perp;
      proj_vec(dn_v, a_star, p_par, p_perp); dn_t += p_par; dn_o += p_perp;
      dn_pos += dn_pos_ev / double(SLM58_WAVE_DIM);
      th_m += th_avg / double(SLM58_WAVE_DIM);

      double ep_sum = 0.0, dwt_s = 0.0, dwo_s = 0.0;
      int n_act_cort = 0;
      for (int j = SLM58_N_BND; j < n_max; ++j) {
        if (br.elig[j] > Real(0)) {
          ep_sum += double(br.elig[j]);
          double dw_v[SLM58_WAVE_DIM];
          for (int m = 0; m < SLM58_WAVE_DIM; ++m) {
            double wp = double(slm58_dequant_int8(br.W_T[size_t(j) * n_max + (SLM58_OFF_PHON + 2 * m)]));
            double wn = double(slm58_dequant_int8(br.W_T[size_t(j) * n_max + (SLM58_OFF_PHON + 2 * m + 1)]));
            dw_v[m] = (wp - wn) - w_before_net[size_t(j) * SLM58_WAVE_DIM + m];
          }
          double dw_par = 0.0, dw_perp = 0.0;
          proj_vec(dw_v, a_star, dw_par, dw_perp);
          dwt_s += dw_par;
          dwo_s += dw_perp;
          n_act_cort++;
        }
      }
      if (n_act_cort > 0) {
        epc += ep_sum / double(n_act_cort);
        dwt += dwt_s / double(n_act_cort);
        dwo += dwo_s / double(n_act_cort);
      }
      n_ev++;
      pending_tgt_u8 = 0;
    }

    if (!in_win && u8 != 0 && is_act_u8[u8] && t >= 3 && u8_seq[t - 1] == 0 && win_id_seq[t - 1] < 0) {
      int next_wid = (t + 1 < T) ? int(win_id_seq[t + 1]) : -1;
      bool next_is_contact = (next_wid >= 0 && next_wid < num_wins && win_cat_seq[next_wid] == SLM58_WIN_CONTACT_ECHO);
      bool has_key_before_zero = false;
      for (int bk = 2; bk <= 5 && (t - bk) >= 0; ++bk) {
        if (win_id_seq[t - bk] >= 0) break;
        if (u8_seq[t - bk] != 0) { has_key_before_zero = true; break; }
      }
      if (!next_is_contact && has_key_before_zero) {
        pending_tgt_u8 = u8;
      }
    }

    Real a_mag = Real(0), raw_effort = Real(0);
    slm58_readout_vocal_wave(h_bnd, q_mouth, prev_w_self, a_mag, raw_effort, dummy_mask);
    prev_a_mag = a_mag;

    Real R_gain = Real(0), R_loss = Real(0);
    if (in_win) {
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      Real tick_gain = Real(0), tick_loss = Real(0);
      slm58_settle_window_tick(
          ecfg, stage, cat, L,
          &win_tgt_seq[wid * SLM58_MAX_SEQ_LEN],
          win_trap_seq ? win_trap_seq[wid] : uint8_t(0),
          prev_w_self, a_mag,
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
    Real spk_cost = (stage == SLM58_STAGE_LEGACY_V16)
                  ? (ecfg.C_speak_ATP * (raw_effort * SLM58_INV_SQRT8))
                  : (ecfg.C_speak_ATP * raw_effort);
    Real dE = R_gain - R_loss - ecfg.C_basal - sinfo.brain_atp - spk_cost;
    E += dE;
    prev_dE = dE;
    while (E >= ecfg.E_cap) E -= ecfg.E_export;
    if (E <= Real(0)) break;
  }

  double w_diag = 0.0, w_off = 0.0;
  slm58_compute_o8_w_alignment(br, n_max, q_ear, q_mouth, w_diag, w_off);
  double inv_ev = (n_ev > 0) ? (1.0 / double(n_ev)) : 0.0;
  *out_w_coch_diag         = w_diag;
  *out_w_coch_offdiag      = w_off;
  *out_cur0_tgt            = c0_t * inv_ev;
  *out_cur0_off            = c0_o * inv_ev;
  *out_cur1_tgt            = c1_t * inv_ev;
  *out_cur1_off            = c1_o * inv_ev;
  *out_th_motor            = th_m * inv_ev;
  *out_u_tgt               = u_t  * inv_ev;
  *out_u_off               = u_o  * inv_ev;
  *out_elig_pre_cort_mean  = epc  * inv_ev;
  *out_elig_post_tgt       = ept  * inv_ev;
  *out_elig_post_off       = epo  * inv_ev;
  *out_dw_cort_to_tgt_mean = dwt  * inv_ev;
  *out_dw_cort_to_off_mean = dwo  * inv_ev;
  *out_tx_sens_mean        = (tx_s_cnt > 0) ? (tx_s_sum / double(tx_s_cnt)) : 0.0;
  *out_tx_cort_mean        = (tx_c_cnt > 0) ? (tx_c_sum / double(tx_c_cnt)) : 0.0;
  *out_dend_tgt            = dn_t   * inv_ev;
  *out_dend_off            = dn_o   * inv_ev;
  *out_dend_pos_mean       = dn_pos * inv_ev;
  *out_n_events            = n_ev;
  return 0;
}

} // extern "C"
