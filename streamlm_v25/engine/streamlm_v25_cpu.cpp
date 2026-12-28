// ============================================================================
// StreamLM v25 — Native C++17 OpenMP Mechanistic, Scaling (to N=16,384),
// 100k-Byte Non-Senescent Steady-State Marathon, Exam-7 Swap & CPU Bridge
// (Zero-Argmax Continuous Physical Chord Vocalization + Zero Motor Clamp)
// ============================================================================

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <new>
#include <omp.h>
#include <vector>

#include "core/symbolic_ecology_v25.hpp"

using namespace streamlm25;

static thread_local bool g_count_allocs_v25 = false;
static std::atomic<long long> g_runtime_allocs_v25{0};

void *operator new(std::size_t sz) {
  if (g_count_allocs_v25) g_runtime_allocs_v25.fetch_add(1, std::memory_order_relaxed);
  void *p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

struct StreamLMMarathonChunkV25 {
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

long long slm25_reset_alloc_counter() {
  return g_runtime_allocs_v25.exchange(0, std::memory_order_relaxed);
}

long long slm25_get_alloc_counter() {
  return g_runtime_allocs_v25.load(std::memory_order_relaxed);
}

int slm25_eval_batch_cpu(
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
    StreamLMRolloutResultV25 *out_res)
{
  if (n_max < SLM25_N_BND || n_max > SLM25_MAX_NODES || (n_max % SLM25_TILE) != 0) return -1;
  if (hc < 1 || hc > SLM25_MAX_H || hl < 1 || hl > SLM25_MAX_H) return -2;

  int nth = (num_threads > 0) ? num_threads : omp_get_max_threads();
  const int total_jobs = pop * B;
  if (nth > total_jobs && total_jobs > 0) nth = total_jobs;
  if (nth < 1) nth = 1;

  const size_t n_i8   = StreamLMBrainV25::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV25::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV25::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV25::required_u8_count(n_max);

  std::vector<std::vector<int8_t>>   i8_arenas(nth, std::vector<int8_t>(n_i8));
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV25>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM25_N_BND, n_max,
                           i8_arenas[tid].data(),
                           real_arenas[tid].data(),
                           u64_arenas[tid].data(),
                           u8_arenas[tid].data());
  }

  #pragma omp parallel num_threads(nth)
  {
    int tid = omp_get_thread_num();
    g_count_allocs_v25 = true;
    #pragma omp for schedule(dynamic, 1)
    for (int job = 0; job < total_jobs; ++job) {
      int p = job / B;
      int b = job % B;
      uint64_t life_seed = slm25_stream_seed(base_seed, b);
      out_res[job] = eval_stream_life_cpu_v25(
          brains[tid],
          &pop_dna[size_t(p) * dna_floats],
          hc, hl, n_init_hid, stage, ramp, life_seed, T,
          &u8_batch[size_t(b) * T],
          &spk_batch[size_t(b) * T * 4],
          &win_id_batch[size_t(b) * T],
          &win_start_batch[size_t(b) * max_wins],
          &win_tgt_batch[size_t(b) * max_wins * SLM25_MAX_SEQ_LEN],
          &win_len_batch[size_t(b) * max_wins],
          &win_trap_batch[size_t(b) * max_wins],
          &win_cat_batch[size_t(b) * max_wins],
          &perm_phon_batch[size_t(b) * SLM25_N_PHON],
          int(num_wins_batch[b]),
          plasticity_on != 0,
          mitosis_on != 0,
          dense_ref != 0);
    }
    g_count_allocs_v25 = false;
  }
  return 0;
}

int slm25_eval_marathon_cpu(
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
    StreamLMMarathonChunkV25 *out_chunks,
    int *out_num_chunks,
    double *out_bytes_per_sec)
{
  if (n_max < SLM25_N_BND || n_max > SLM25_MAX_NODES || (n_max % SLM25_TILE) != 0) return -1;
  if (chunk_len <= 0) return -2;

  int8_t inv_perm[SLM25_N_PHON];
  for (int m = 0; m < SLM25_N_PHON; ++m) inv_perm[m] = int8_t(m);
  for (int m = 0; m < SLM25_N_PHON; ++m) {
    int g = int(perm_phon[m]);
    if (g >= 0 && g < SLM25_N_PHON) inv_perm[g] = int8_t(m);
  }

  std::vector<int8_t>   i8_slab(StreamLMBrainV25::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV25::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV25::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV25::required_u8_count(n_max));
  std::vector<StreamLMBrainV25> br_vec(1);
  StreamLMBrainV25 &brain = br_vec[0];
  brain.bind_arena(SLM25_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());

  StreamLMEnergyConfigV25 ecfg = stage_energy_config_v25(stage, 1.0f);
  brain.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  Real E = ecfg.E_init;
  Real prev_dE = Real(0);
  Real prev_a[SLM25_N_PHON];
  for (int m = 0; m < SLM25_N_PHON; ++m) prev_a[m] = Real(0);

  int  last_seen_win  = -1;
  int  curr_win_step  = 0;
  Real step_prog      = Real(0);
  Real win_tox_used   = Real(0);
  Real win_hit_energy = Real(0);
  Real win_tot_energy = Real(0);
  int  repro_cum      = 0;

  int ch_idx = 0;
  int ch_tot = 0, ch_ok = 0, ch_ticks = 0;
  long long ch_hid_fire = 0;

  Real x_ext[SLM25_N_BND];
  Real h_bnd[SLM25_N_BND];

  auto finalize_m_win = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    uint8_t cat = win_cat_seq[wid];
    int L = int(win_len_seq[wid]);
    if (cat == SLM25_WIN_KNOWN_1HOP || cat == SLM25_WIN_POST_MUT ||
        cat == SLM25_WIN_FLOW_2HOP || cat == SLM25_WIN_FLOW_3HOP ||
        cat == SLM25_WIN_FLOW_2HOP_LATE || cat == SLM25_WIN_FLOW_3HOP_LATE) {
      bool ok = (L == 1)
          ? (win_hit_energy >= Real(0.50) && win_hit_energy > Real(0.50) * win_tot_energy)
          : (L >= 2 && curr_win_step == L && win_hit_energy > Real(0.50) * win_tot_energy);
      if (ok) ch_ok++;
    }
  };

  auto t0 = std::chrono::steady_clock::now();
  g_count_allocs_v25 = true;
  int ticks_done = 0;
  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (last_seen_win >= 0) finalize_m_win(last_seen_win);
      if (wid >= 0 && wid < num_wins) {
        curr_win_step  = 0;
        step_prog      = Real(0);
        win_tox_used   = Real(0);
        win_hit_energy = Real(0);
        win_tot_energy = Real(0);
        uint8_t cat = win_cat_seq[wid];
        if (cat == SLM25_WIN_KNOWN_1HOP || cat == SLM25_WIN_POST_MUT ||
            cat == SLM25_WIN_FLOW_2HOP || cat == SLM25_WIN_FLOW_3HOP ||
            cat == SLM25_WIN_FLOW_2HOP_LATE || cat == SLM25_WIN_FLOW_3HOP_LATE) {
          ch_tot++;
        }
      }
      last_seen_win = wid;
    }

    uint8_t u8 = u8_seq[t];
    if (u8 != 0) slm25_encode_cochlea(u8, x_ext);
    else         slm25_encode_cochlea_chord(prev_a, perm_phon, x_ext);
    int act_in = (u8 != 0) ? slm25_action_index_of_byte(u8) : -1;
    int m_rehear = (act_in >= 0) ? int(inv_perm[act_in]) : -1;
    for (int m = 0; m < SLM25_N_PHON; ++m) x_ext[SLM25_OFF_PHON + m] = (m_rehear == m) ? Real(1) : Real(0);
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM25_N_SPK; ++s) x_ext[SLM25_OFF_SPK + s] = Real(sv[s]);
    slm25_encode_chord_prop(prev_a, &x_ext[SLM25_OFF_PROP]);
    x_ext[SLM25_IDX_GLOT] = Real(0);

    Real blood_dE = slm25_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm25_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV25 sinfo = brain.step(x_ext, blood_dE, blood_E, E, h_bnd, true, true, false);
    ch_hid_fire += sinfo.n_hid_firing;
    ch_ticks++;
    ticks_done++;

    Real glot_raw = Real(1) + h_bnd[SLM25_IDX_GLOT];
    Real glot_gain = (glot_raw > Real(0)) ? glot_raw : Real(0);
    Real a_sum = Real(0);
    for (int m = 0; m < SLM25_N_PHON; ++m) {
      Real u_m = brain.u[(SLM25_OFF_PHON + m) * SLM25_U_DIM + 0];
      Real am = (u8 == 0) ? slm25_vocal_chord_amp(u_m, ecfg.speak_th, glot_gain) : Real(0);
      prev_a[m] = am;
      a_sum += am;
    }

    Real R_gain = Real(0), R_loss = Real(0);
    if (wid < 0) {
      R_loss = Real(0);
    } else if (wid < num_wins) {
      win_tot_energy += a_sum;
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      if (L == 0) {
        Real rem_tox = ecfg.E_toxin - win_tox_used;
        if (rem_tox < Real(0)) rem_tox = Real(0);
        Real tox_this = ecfg.E_toxin * a_sum;
        if (tox_this > rem_tox) tox_this = rem_tox;
        win_tox_used += tox_this;
        R_loss = tox_this;
      } else if (L == 1) {
        int tgt_g = int(win_tgt_seq[wid * SLM25_MAX_SEQ_LEN + 0]);
        int m_star = (tgt_g >= 0 && tgt_g < SLM25_N_PHON) ? int(inv_perm[tgt_g]) : -1;
        Real a_hit = (m_star >= 0) ? prev_a[m_star] : Real(0);
        Real a_off = a_sum - a_hit;
        if (a_off < Real(0)) a_off = Real(0);
        win_hit_energy += a_hit;
        Real e_win = food_for_window_cat_v25(ecfg, cat);
        Real d_rate = dissonance_rate_v25(ecfg, cat, 1);
        Real rem = Real(1) - step_prog;
        if (rem > Real(1e-6)) {
          Real hit_used = (a_hit < rem) ? a_hit : rem;
          step_prog += hit_used;
          R_gain = e_win * hit_used;
          R_loss = d_rate * a_off;
        } else {
          R_loss = Real(0.5) * d_rate * a_sum;
        }
      } else {
        Real e_win = food_for_window_cat_v25(ecfg, cat);
        Real d_rate = dissonance_rate_v25(ecfg, cat, L);
        if (curr_win_step < L) {
          int tgt_g = int(win_tgt_seq[wid * SLM25_MAX_SEQ_LEN + curr_win_step]);
          int m_star = (tgt_g >= 0 && tgt_g < SLM25_N_PHON) ? int(inv_perm[tgt_g]) : -1;
          Real a_hit = (m_star >= 0) ? prev_a[m_star] : Real(0);
          Real a_off = a_sum - a_hit;
          if (a_off < Real(0)) a_off = Real(0);
          win_hit_energy += a_hit;
          step_prog += a_hit;
          R_loss = d_rate * a_off;
          if (step_prog >= Real(1)) {
            curr_win_step++;
            step_prog = Real(0);
            if (curr_win_step == L) R_gain = seq_terminal_food_v25(e_win, L);
          }
        } else {
          R_loss = extra_babble_loss_v25(ecfg, L) * a_sum;
        }
      }
    }

    Real spk_cost = ecfg.C_speak_ATP * a_sum;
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
        if (brain.W_T[k] == SLM25_Q_MAX || brain.W_T[k] == -SLM25_Q_MAX) w127++;
        if (brain.S2_T[k] == SLM25_Q_MAX || brain.S2_T[k] == -SLM25_Q_MAX) s2_127++;
      }
      StreamLMMarathonChunkV25 mc{};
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
  g_count_allocs_v25 = false;
  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  *out_num_chunks = ch_idx;
  *out_bytes_per_sec = (sec > 1e-9) ? (double(ticks_done) / sec) : 0.0;
  return 0;
}

int slm25_probe_pv_homeostasis(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_hid_cur_rms, double *out_brain_atp, double *out_active_hid, double *out_g_inh)
{
  if (n_max < SLM25_N_BND || n_max > SLM25_MAX_NODES || (n_max % SLM25_TILE) != 0) return -1;
  std::vector<int8_t>   i8_slab(StreamLMBrainV25::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV25::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV25::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV25::required_u8_count(n_max));
  std::vector<StreamLMBrainV25> br_vec(1);
  StreamLMBrainV25 &br = br_vec[0];
  br.bind_arena(SLM25_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  Real x_ext[SLM25_N_BND];
  Real h_bnd[SLM25_N_BND];
  double sq_sum = 0.0, atp_sum = 0.0, fire_hid_sum = 0.0;
  long long cnt = 0;
  const int T_probe = 96;
  const int T_warm  = 48;
  for (int t = 0; t < T_probe; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm25_encode_cochlea(b, x_ext);
    for (int k = SLM25_N_COCH; k < SLM25_N_BND; ++k) x_ext[k] = Real(0);
    StreamLMStepInfoV25 inf = br.step(x_ext, Real(0), Real(0), Real(100), h_bnd, true, false, false);
    if (t >= T_warm) {
      atp_sum += double(inf.brain_atp);
      fire_hid_sum += double(inf.n_hid_firing);
      for (int i = SLM25_N_BND; i < SLM25_N_BND + n_init_hid && i < n_max; ++i) {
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

int slm25_bench_cpu_throughput(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int T, int num_streams, int num_threads,
    const uint8_t *u8_seq,
    double *out_bytes_per_sec,
    double *out_tile_skip_fwd_ratio,
    double *out_tile_skip_plast_ratio,
    double *out_mean_active_presyn_spk)
{
  if (n_max < SLM25_N_BND || n_max > SLM25_MAX_NODES || (n_max % SLM25_TILE) != 0) return -1;
  int nth = (num_threads > 0) ? num_threads : 1;
  const size_t n_i8   = StreamLMBrainV25::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV25::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV25::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV25::required_u8_count(n_max);

  std::vector<std::vector<int8_t>>   i8_arenas(nth, std::vector<int8_t>(n_i8));
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV25>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM25_N_BND, n_max,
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
    Real x_ext[SLM25_N_BND];
    Real h_bnd[SLM25_N_BND];
    for (int k = SLM25_N_COCH; k < SLM25_N_BND; ++k) x_ext[k] = Real(0);

    #pragma omp for schedule(static)
    for (int s = 0; s < num_streams; ++s) {
      brains[tid].init_birth(dna_raw, hc, hl, n_init_hid, slm25_stream_seed(0x99887766ULL, s));
      for (int t = 0; t < T; ++t) {
        uint8_t u8 = u8_seq[t];
        slm25_encode_cochlea(u8, x_ext);
        int act_in = (u8 != 0) ? slm25_action_index_of_byte(u8) : -1;
        for (int m = 0; m < SLM25_N_PHON; ++m) x_ext[SLM25_OFF_PHON + m] = (act_in == m) ? Real(1) : Real(0);
        StreamLMStepInfoV25 inf = brains[tid].step(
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

int slm25_probe_deep_reachability(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_deep_frac, double *out_mean_abs_cur_deep)
{
  if (n_max < SLM25_N_BND || n_max > SLM25_MAX_NODES || (n_max % SLM25_TILE) != 0) return -1;
  std::vector<int8_t>   i8_slab(StreamLMBrainV25::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV25::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV25::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV25::required_u8_count(n_max));
  std::vector<StreamLMBrainV25> br_vec(1);
  StreamLMBrainV25 &br = br_vec[0];
  br.bind_arena(SLM25_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  int cort_alive = 0, cort_deep = 0;
  for (int i = SLM25_N_BND; i < n_max; ++i) {
    if (br.alive[i]) {
      cort_alive++;
      if (!br.sens_rec[i]) cort_deep++;
    }
  }
  *out_deep_frac = (cort_alive > 0) ? (double(cort_deep) / double(cort_alive)) : 0.0;

  Real x_ext[SLM25_N_BND];
  Real h_bnd[SLM25_N_BND];
  double max_tick_mean_cur_deep = 0.0;
  for (int t = 0; t < 10; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm25_encode_cochlea(b, x_ext);
    for (int k = SLM25_N_COCH; k < SLM25_N_BND; ++k) x_ext[k] = Real(0);
    br.step(x_ext, Real(0), Real(0), Real(100), h_bnd, true, false, false);
    double abs_sum = 0.0;
    int cnt = 0;
    for (int i = SLM25_N_BND; i < n_max; ++i) {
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
// Returns per-window continuous acoustic energy chord[w][g] (mapped via perm_phon) on W_A/W_B/W_M/W_RL4!
int slm25_eval_exam7_fork_cpu(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t life_seed,
    const int8_t *perm_phon,
    int T_pre,
    const uint8_t *u8_pre,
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
  if (n_max < SLM25_N_BND || n_max > SLM25_MAX_NODES || (n_max % SLM25_TILE) != 0) return -1;
  int8_t inv_perm[SLM25_N_PHON];
  for (int m = 0; m < SLM25_N_PHON; ++m) inv_perm[m] = int8_t(m);
  for (int m = 0; m < SLM25_N_PHON; ++m) {
    int g = int(perm_phon[m]);
    if (g >= 0 && g < SLM25_N_PHON) inv_perm[g] = int8_t(m);
  }

  const size_t n_i8   = StreamLMBrainV25::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV25::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV25::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV25::required_u8_count(n_max);

  std::vector<int8_t>   i8_p(n_i8);
  std::vector<Real>     r_p(n_real);
  std::vector<uint64_t> u64_p(n_u64);
  std::vector<uint8_t>  u8_p(n_u8);
  std::vector<StreamLMBrainV25> br_vec(1);
  StreamLMBrainV25 &br_pre = br_vec[0];
  br_pre.bind_arena(SLM25_N_BND, n_max, i8_p.data(), r_p.data(), u64_p.data(), u8_p.data());

  StreamLMEnergyConfigV25 ecfg = stage_energy_config_v25(3, 1.0f);
  br_pre.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  Real E_pre = ecfg.E_init;
  Real prev_dE_pre = Real(0);
  Real prev_a_pre[SLM25_N_PHON];
  for (int m = 0; m < SLM25_N_PHON; ++m) prev_a_pre[m] = Real(0);
  Real x_ext[SLM25_N_BND];
  Real h_bnd[SLM25_N_BND];

  auto encode_inputs = [&](uint8_t u8, const Real *pa) {
    if (u8 != 0) slm25_encode_cochlea(u8, x_ext);
    else         slm25_encode_cochlea_chord(pa, perm_phon, x_ext);
    int act_in = (u8 != 0) ? slm25_action_index_of_byte(u8) : -1;
    int m_rehear = (act_in >= 0) ? int(inv_perm[act_in]) : -1;
    for (int m = 0; m < SLM25_N_PHON; ++m) x_ext[SLM25_OFF_PHON + m] = (m_rehear == m) ? Real(1) : Real(0);
    for (int s = 0; s < SLM25_N_SPK; ++s)  x_ext[SLM25_OFF_SPK + s]  = Real(0);
    slm25_encode_chord_prop(pa, &x_ext[SLM25_OFF_PROP]);
    x_ext[SLM25_IDX_GLOT] = Real(0);
  };

  for (int t = 0; t < T_pre; ++t) {
    uint8_t u8p = u8_pre[t];
    encode_inputs(u8p, prev_a_pre);
    Real bde = slm25_tanh(prev_dE_pre * Real(0.1));
    Real be  = slm25_clamp((E_pre - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV25 inf = br_pre.step(x_ext, bde, be, E_pre, h_bnd, true, true, false);
    Real glot_raw = Real(1) + h_bnd[SLM25_IDX_GLOT];
    Real glot_gain = (glot_raw > Real(0)) ? glot_raw : Real(0);
    Real a_sum = Real(0);
    for (int m = 0; m < SLM25_N_PHON; ++m) {
      Real u_m = br_pre.u[(SLM25_OFF_PHON + m) * SLM25_U_DIM + 0];
      prev_a_pre[m] = (u8p == 0) ? slm25_vocal_chord_amp(u_m, ecfg.speak_th, glot_gain) : Real(0);
      a_sum += prev_a_pre[m];
    }
    Real dE = -ecfg.C_basal - inf.brain_atp - ecfg.C_speak_ATP * a_sum;
    E_pre += dE;
    if (E_pre < Real(25.0)) E_pre = Real(25.0);
    prev_dE_pre = dE;
  }

  Real max_exam_bde = Real(0);

  auto run_zero_fb_branch = [&](const uint8_t *u8_s, const int16_t *wid_s, float *out_chord, float *out_cur_pk) {
    std::vector<int8_t>   i8_b = i8_p;
    std::vector<Real>     r_b  = r_p;
    std::vector<uint64_t> u64_b = u64_p;
    std::vector<uint8_t>  u8_b = u8_p;
    std::vector<StreamLMBrainV25> bv(1);
    StreamLMBrainV25 &br = bv[0];
    br = br_pre;
    br.bind_arena(SLM25_N_BND, n_max, i8_b.data(), r_b.data(), u64_b.data(), u8_b.data());

    for (int w = 0; w < num_wins_suf; ++w) {
      for (int g = 0; g < SLM25_N_PHON; ++g) {
        out_chord[w * SLM25_N_PHON + g] = 0.0f;
        if (out_cur_pk) out_cur_pk[w * SLM25_N_PHON + g] = -1e9f;
      }
    }
    Real pa[SLM25_N_PHON];
    for (int m = 0; m < SLM25_N_PHON; ++m) pa[m] = prev_a_pre[m];

    for (int t = 0; t < T_suf; ++t) {
      uint8_t u8c = u8_s[t];
      encode_inputs(u8c, pa);
      Real bde = Real(0);
      if (slm25_abs(bde) > max_exam_bde) max_exam_bde = slm25_abs(bde);
      br.step(x_ext, bde, Real(0), ecfg.E_init, h_bnd, true, true, false);
      Real glot_raw = Real(1) + h_bnd[SLM25_IDX_GLOT];
      Real glot_gain = (glot_raw > Real(0)) ? glot_raw : Real(0);
      int wid = int(wid_s[t]);
      for (int m = 0; m < SLM25_N_PHON; ++m) {
        Real u_m = br.u[(SLM25_OFF_PHON + m) * SLM25_U_DIM + 0];
        Real am = (u8c == 0) ? slm25_vocal_chord_amp(u_m, ecfg.speak_th, glot_gain) : Real(0);
        pa[m] = am;
        int g = int(perm_phon[m]);
        if (wid >= 0 && wid < num_wins_suf && g >= 0 && g < SLM25_N_PHON) {
          out_chord[wid * SLM25_N_PHON + g] += float(am);
          if (out_cur_pk) {
            float fv = float(br.cur[SLM25_OFF_PHON + m] * glot_gain);
            if (fv > out_cur_pk[wid * SLM25_N_PHON + g]) out_cur_pk[wid * SLM25_N_PHON + g] = fv;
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
    std::vector<StreamLMBrainV25> bv(1);
    StreamLMBrainV25 &br = bv[0];
    br = br_pre;
    br.bind_arena(SLM25_N_BND, n_max, i8_b.data(), r_b.data(), u64_b.data(), u8_b.data());

    for (int w = 0; w < num_wins_rl4 * SLM25_N_PHON; ++w) out_chord_RL4[w] = 0.0f;
    Real E_rl = E_pre;
    Real pdE_rl = prev_dE_pre;
    Real pa[SLM25_N_PHON];
    for (int m = 0; m < SLM25_N_PHON; ++m) pa[m] = prev_a_pre[m];
    int last_w = -1;
    Real prog_rl = Real(0);

    for (int t = 0; t < T_rl4; ++t) {
      int wid = int(wid_RL4[t]);
      if (wid != last_w) {
        prog_rl = Real(0);
        last_w = wid;
      }
      uint8_t u8r = u8_RL4[t];
      encode_inputs(u8r, pa);
      Real bde = slm25_tanh(pdE_rl * Real(0.1));
      Real be  = slm25_clamp((E_rl - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
      StreamLMStepInfoV25 inf = br.step(x_ext, bde, be, E_rl, h_bnd, true, true, false);
      Real glot_raw = Real(1) + h_bnd[SLM25_IDX_GLOT];
      Real glot_gain = (glot_raw > Real(0)) ? glot_raw : Real(0);
      Real a_sum = Real(0);
      for (int m = 0; m < SLM25_N_PHON; ++m) {
        Real u_m = br.u[(SLM25_OFF_PHON + m) * SLM25_U_DIM + 0];
        Real am = (u8r == 0) ? slm25_vocal_chord_amp(u_m, ecfg.speak_th, glot_gain) : Real(0);
        pa[m] = am;
        a_sum += am;
        int g = int(perm_phon[m]);
        if (wid >= 0 && wid < num_wins_rl4 && g >= 0 && g < SLM25_N_PHON) {
          out_chord_RL4[wid * SLM25_N_PHON + g] += float(am);
        }
      }
      Real R_g = Real(0), R_l = Real(0);
      if (wid >= 0 && wid < num_wins_rl4) {
        int tgt_g = int(wtgt_RL4[wid]);
        int m_star = (tgt_g >= 0 && tgt_g < SLM25_N_PHON) ? int(inv_perm[tgt_g]) : -1;
        Real a_hit = (m_star >= 0) ? pa[m_star] : Real(0);
        Real a_off = a_sum - a_hit;
        if (a_off < Real(0)) a_off = Real(0);
        Real rem = Real(1) - prog_rl;
        if (rem > Real(1e-6)) {
          Real hu = (a_hit < rem) ? a_hit : rem;
          prog_rl += hu;
          R_g = ecfg.E_food_2hop * hu;
          R_l = Real(7.8) * a_off;
        } else {
          R_l = Real(3.9) * a_sum;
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

} // extern "C"
