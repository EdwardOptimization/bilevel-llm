// ============================================================================
// StreamLM v28 — Native C++17 OpenMP Mechanistic, Scaling (to N=16,384),
// 100k-Byte Non-Senescent Steady-State Marathon, Exam-7 Swap & CPU Bridge
// (Zero-Argmax Continuous Physical Chord Vocalization + Zero Motor Clamp)
// ============================================================================

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <new>
#include <omp.h>
#include <vector>

#include "core/symbolic_ecology_v28.hpp"

using namespace streamlm27;

static thread_local bool g_count_allocs_v28 = false;
static std::atomic<long long> g_runtime_allocs_v28{0};

void *operator new(std::size_t sz) {
  if (g_count_allocs_v28) g_runtime_allocs_v28.fetch_add(1, std::memory_order_relaxed);
  void *p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

struct StreamLMMarathonChunkV28 {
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

long long slm27_reset_alloc_counter() {
  return g_runtime_allocs_v28.exchange(0, std::memory_order_relaxed);
}

long long slm27_get_alloc_counter() {
  return g_runtime_allocs_v28.load(std::memory_order_relaxed);
}

int slm27_eval_batch_cpu(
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
    StreamLMRolloutResultV28 *out_res)
{
  if (n_max < SLM28_N_BND || n_max > SLM28_MAX_NODES || (n_max % SLM28_TILE) != 0) return -1;
  if (hc < 1 || hc > SLM28_MAX_H || hl < 1 || hl > SLM28_MAX_H) return -2;

  int nth = (num_threads > 0) ? num_threads : omp_get_max_threads();
  const int total_jobs = pop * B;
  if (nth > total_jobs && total_jobs > 0) nth = total_jobs;
  if (nth < 1) nth = 1;

  const size_t n_i8   = StreamLMBrainV28::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV28::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV28::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV28::required_u8_count(n_max);

  std::vector<std::vector<int8_t>>   i8_arenas(nth, std::vector<int8_t>(n_i8));
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV28>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM28_N_BND, n_max,
                           i8_arenas[tid].data(),
                           real_arenas[tid].data(),
                           u64_arenas[tid].data(),
                           u8_arenas[tid].data());
  }

  #pragma omp parallel num_threads(nth)
  {
    int tid = omp_get_thread_num();
    g_count_allocs_v28 = true;
    #pragma omp for schedule(dynamic, 1)
    for (int job = 0; job < total_jobs; ++job) {
      int p = job / B;
      int b = job % B;
      uint64_t life_seed = slm27_stream_seed(base_seed, b);
      out_res[job] = eval_stream_life_cpu_v28(
          brains[tid],
          &pop_dna[size_t(p) * dna_floats],
          hc, hl, n_init_hid, stage, ramp, life_seed, T,
          &u8_batch[size_t(b) * T],
          &spk_batch[size_t(b) * T * 4],
          &win_id_batch[size_t(b) * T],
          &win_start_batch[size_t(b) * max_wins],
          &win_tgt_batch[size_t(b) * max_wins * SLM28_MAX_SEQ_LEN],
          &win_len_batch[size_t(b) * max_wins],
          &win_trap_batch[size_t(b) * max_wins],
          &win_cat_batch[size_t(b) * max_wins],
          &perm_phon_batch[size_t(b) * SLM28_N_PHON],
          int(num_wins_batch[b]),
          plasticity_on != 0,
          mitosis_on != 0,
          dense_ref != 0);
    }
    g_count_allocs_v28 = false;
  }
  return 0;
}

int slm27_eval_marathon_cpu(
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
    StreamLMMarathonChunkV28 *out_chunks,
    int *out_num_chunks,
    double *out_bytes_per_sec)
{
  if (n_max < SLM28_N_BND || n_max > SLM28_MAX_NODES || (n_max % SLM28_TILE) != 0) return -1;
  if (chunk_len <= 0) return -2;

  int8_t inv_perm[SLM28_N_PHON];
  for (int m = 0; m < SLM28_N_PHON; ++m) inv_perm[m] = int8_t(m);
  for (int m = 0; m < SLM28_N_PHON; ++m) {
    int g = int(perm_phon[m]);
    if (g >= 0 && g < SLM28_N_PHON) inv_perm[g] = int8_t(m);
  }

  std::vector<int8_t>   i8_slab(StreamLMBrainV28::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV28::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV28::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV28::required_u8_count(n_max));
  std::vector<StreamLMBrainV28> br_vec(1);
  StreamLMBrainV28 &brain = br_vec[0];
  brain.bind_arena(SLM28_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());

  StreamLMEnergyConfigV28 ecfg = stage_energy_config_v28(stage, 1.0f);
  brain.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  Real E = ecfg.E_init;
  Real prev_dE = Real(0);
  Real prev_a[SLM28_N_PHON];
  for (int m = 0; m < SLM28_N_PHON; ++m) prev_a[m] = Real(0);

  int  last_seen_win    = -1;
  int  curr_win_step    = 0;
  Real step_prog        = Real(0);
  Real win_tox_used     = Real(0);
  Real win_pending_gain = Real(0);
  Real win_pending_loss = Real(0);
  Real win_hit_energy   = Real(0);
  Real win_tot_energy   = Real(0);
  int  repro_cum        = 0;

  int ch_idx = 0;
  int ch_tot = 0, ch_ok = 0, ch_ticks = 0;
  long long ch_hid_fire = 0;

  Real x_ext[SLM28_N_BND];
  Real h_bnd[SLM28_N_BND];

  auto finalize_m_win = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    uint8_t cat = win_cat_seq[wid];
    int L = int(win_len_seq[wid]);
    if (cat == SLM28_WIN_KNOWN_1HOP || cat == SLM28_WIN_POST_MUT ||
        cat == SLM28_WIN_FLOW_2HOP || cat == SLM28_WIN_FLOW_3HOP ||
        cat == SLM28_WIN_FLOW_2HOP_LATE || cat == SLM28_WIN_FLOW_3HOP_LATE) {
      bool ok = (L == 1)
          ? (win_hit_energy >= Real(0.50) && win_hit_energy > Real(0.50) * win_tot_energy)
          : (L >= 2 && curr_win_step == L && win_hit_energy > Real(0.50) * win_tot_energy);
      if (ok) ch_ok++;
    }
  };

  auto t0 = std::chrono::steady_clock::now();
  g_count_allocs_v28 = true;
  int ticks_done = 0;
  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (last_seen_win >= 0) finalize_m_win(last_seen_win);
      if (wid >= 0 && wid < num_wins) {
        curr_win_step    = 0;
        step_prog        = Real(0);
        win_tox_used     = Real(0);
        win_pending_gain = Real(0);
        win_pending_loss = Real(0);
        win_hit_energy   = Real(0);
        win_tot_energy   = Real(0);
        uint8_t cat = win_cat_seq[wid];
        if (cat == SLM28_WIN_KNOWN_1HOP || cat == SLM28_WIN_POST_MUT ||
            cat == SLM28_WIN_FLOW_2HOP || cat == SLM28_WIN_FLOW_3HOP ||
            cat == SLM28_WIN_FLOW_2HOP_LATE || cat == SLM28_WIN_FLOW_3HOP_LATE) {
          ch_tot++;
        }
      }
      last_seen_win = wid;
    }

    bool in_win = (wid >= 0 && wid < num_wins);
    uint8_t u8 = u8_seq[t];
    if (u8 != 0) slm27_encode_cochlea(u8, x_ext);
    else         slm27_encode_cochlea_chord(prev_a, perm_phon, x_ext);
    int act_in = (!in_win && u8 != 0) ? slm27_action_index_of_byte(u8) : -1;
    int m_rehear = (act_in >= 0) ? int(inv_perm[act_in]) : -1;
    for (int m = 0; m < SLM28_N_PHON; ++m) x_ext[SLM28_OFF_PHON + m] = (m_rehear == m) ? Real(1) : Real(0);
    const float *sv = &spk_seq[size_t(t) * 4];
    for (int s = 0; s < SLM28_N_SPK; ++s) x_ext[SLM28_OFF_SPK + s] = Real(sv[s]);
    slm27_encode_chord_prop(prev_a, &x_ext[SLM28_OFF_PROP]);
    x_ext[SLM28_IDX_GLOT] = Real(0);

    Real blood_dE = slm27_tanh(prev_dE * Real(0.1));
    Real blood_E  = slm27_clamp((E - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV28 sinfo = brain.step(x_ext, blood_dE, blood_E, E, h_bnd, true, true, false);
    ch_hid_fire += sinfo.n_hid_firing;
    ch_ticks++;
    ticks_done++;

    bool can_speak = (u8 == 0) || in_win;
    Real glot_raw = Real(1) + h_bnd[SLM28_IDX_GLOT];
    Real glot_gain = (glot_raw > Real(0)) ? glot_raw : Real(0);
    Real a_sum = Real(0);
    for (int m = 0; m < SLM28_N_PHON; ++m) {
      Real u_m = brain.u[(SLM28_OFF_PHON + m) * SLM28_U_DIM];
      Real am = can_speak ? slm27_vocal_chord_amp(u_m, ecfg.speak_th, glot_gain) : Real(0);
      prev_a[m] = am;
      a_sum += am;
    }

    Real R_gain = Real(0), R_loss = Real(0);
    if (in_win) {
      win_tot_energy += a_sum;
      int L = int(win_len_seq[wid]);
      uint8_t cat = win_cat_seq[wid];
      Real tick_gain = Real(0), tick_loss = Real(0);
      if (L == 0) {
        if (ecfg.E_toxin > Real(0)) {
          Real rem_tox = ecfg.E_toxin - win_tox_used;
          if (rem_tox < Real(0)) rem_tox = Real(0);
          Real tox_this = ecfg.E_toxin * a_sum;
          if (tox_this > rem_tox) tox_this = rem_tox;
          win_tox_used += tox_this;
          tick_loss = tox_this;
        } else {
          tick_gain = Real(0);
          tick_loss = Real(0);
        }
      } else if (L == 1) {
        int tgt_g = int(win_tgt_seq[wid * SLM28_MAX_SEQ_LEN + 0]);
        int m_star = (tgt_g >= 0 && tgt_g < SLM28_N_PHON) ? int(inv_perm[tgt_g]) : -1;
        Real a_hit = (m_star >= 0) ? prev_a[m_star] : Real(0);
        Real a_off = a_sum - a_hit;
        if (a_off < Real(0)) a_off = Real(0);
        win_hit_energy += a_hit;
        Real e_win = food_for_window_cat_v28(ecfg, cat);
        Real d_rate = dissonance_rate_v28(ecfg, cat, 1, stage, 1.0f);
        if (stage == 0) {
          Real rem = Real(1) - step_prog;
          if (rem > Real(1e-6)) {
            Real purity = a_hit / (a_sum + Real(0.10));
            Real a_cap  = (Real(2.0) * a_hit < Real(1)) ? (Real(2.0) * a_hit) : Real(1);
            Real fu     = Real(0.28) * purity * a_cap;
            if (fu > rem) fu = rem;
            step_prog += fu;
            tick_gain = e_win * fu;
          }
          tick_loss = ecfg.E_toxin * a_off;
        } else if (cat == SLM28_WIN_NURSERY) {
          Real rem_frac = Real(1) - step_prog;
          if (rem_frac > Real(1e-6)) {
            Real purity = a_hit / (a_sum + Real(0.10));
            Real a_cap  = (Real(2.0) * a_hit < Real(1)) ? (Real(2.0) * a_hit) : Real(1);
            Real frac_used = purity * a_cap;
            if (frac_used > rem_frac) frac_used = rem_frac;
            step_prog += frac_used;
            tick_gain = e_win * frac_used;
          }
          tick_loss = Real(0);
        } else {
          Real rem = Real(1) - step_prog;
          if (rem > Real(1e-6)) {
            Real hit_used = (a_hit < rem) ? a_hit : rem;
            step_prog += hit_used;
            tick_gain = e_win * hit_used;
            tick_loss = d_rate * a_off;
          } else {
            tick_loss = Real(0.5) * d_rate * a_sum;
          }
        }
      } else {
        Real e_win = food_for_window_cat_v28(ecfg, cat);
        Real d_rate = dissonance_rate_v28(ecfg, cat, L, stage, 1.0f);
        if (curr_win_step < L) {
          int tgt_g = int(win_tgt_seq[wid * SLM28_MAX_SEQ_LEN + curr_win_step]);
          int m_star = (tgt_g >= 0 && tgt_g < SLM28_N_PHON) ? int(inv_perm[tgt_g]) : -1;
          Real a_hit = (m_star >= 0) ? prev_a[m_star] : Real(0);
          Real a_off = a_sum - a_hit;
          if (a_off < Real(0)) a_off = Real(0);
          win_hit_energy += a_hit;
          if (stage == 0) {
            Real purity = a_hit / (a_sum + Real(0.10));
            step_prog += purity * a_hit;
            tick_loss = ecfg.E_toxin * a_off;
          } else {
            step_prog += a_hit;
            tick_loss = d_rate * a_off;
          }
          if (step_prog >= Real(1)) {
            curr_win_step++;
            step_prog = Real(0);
            if (curr_win_step == L) tick_gain = seq_terminal_food_v28(e_win, L);
          }
        } else {
          tick_loss = extra_babble_loss_v28(ecfg, L, stage, 1.0f) * a_sum;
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
        if (brain.W_T[k] == SLM28_Q_MAX || brain.W_T[k] == -SLM28_Q_MAX) w127++;
        if (brain.S2_T[k] == SLM28_Q_MAX || brain.S2_T[k] == -SLM28_Q_MAX) s2_127++;
      }
      StreamLMMarathonChunkV28 mc{};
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
  g_count_allocs_v28 = false;
  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  *out_num_chunks = ch_idx;
  *out_bytes_per_sec = (sec > 1e-9) ? (double(ticks_done) / sec) : 0.0;
  return 0;
}

int slm27_probe_pv_homeostasis(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_hid_cur_rms, double *out_brain_atp, double *out_active_hid, double *out_g_inh)
{
  if (n_max < SLM28_N_BND || n_max > SLM28_MAX_NODES || (n_max % SLM28_TILE) != 0) return -1;
  std::vector<int8_t>   i8_slab(StreamLMBrainV28::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV28::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV28::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV28::required_u8_count(n_max));
  std::vector<StreamLMBrainV28> br_vec(1);
  StreamLMBrainV28 &br = br_vec[0];
  br.bind_arena(SLM28_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  Real x_ext[SLM28_N_BND];
  Real h_bnd[SLM28_N_BND];
  double sq_sum = 0.0, atp_sum = 0.0, fire_hid_sum = 0.0;
  long long cnt = 0;
  const int T_probe = 96;
  const int T_warm  = 48;
  for (int t = 0; t < T_probe; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm27_encode_cochlea(b, x_ext);
    for (int k = SLM28_N_COCH; k < SLM28_N_BND; ++k) x_ext[k] = Real(0);
    StreamLMStepInfoV28 inf = br.step(x_ext, Real(0), Real(0), Real(100), h_bnd, true, false, false);
    if (t >= T_warm) {
      atp_sum += double(inf.brain_atp);
      fire_hid_sum += double(inf.n_hid_firing);
      for (int i = SLM28_N_BND; i < SLM28_N_BND + n_init_hid && i < n_max; ++i) {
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

int slm27_bench_cpu_throughput(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int T, int num_streams, int num_threads,
    const uint8_t *u8_seq,
    double *out_bytes_per_sec,
    double *out_tile_skip_fwd_ratio,
    double *out_tile_skip_plast_ratio,
    double *out_mean_active_presyn_spk)
{
  if (n_max < SLM28_N_BND || n_max > SLM28_MAX_NODES || (n_max % SLM28_TILE) != 0) return -1;
  int nth = (num_threads > 0) ? num_threads : 1;
  const size_t n_i8   = StreamLMBrainV28::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV28::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV28::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV28::required_u8_count(n_max);

  std::vector<std::vector<int8_t>>   i8_arenas(nth, std::vector<int8_t>(n_i8));
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV28>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM28_N_BND, n_max,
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
    Real x_ext[SLM28_N_BND];
    Real h_bnd[SLM28_N_BND];
    for (int k = SLM28_N_COCH; k < SLM28_N_BND; ++k) x_ext[k] = Real(0);

    #pragma omp for schedule(static)
    for (int s = 0; s < num_streams; ++s) {
      brains[tid].init_birth(dna_raw, hc, hl, n_init_hid, slm27_stream_seed(0x99887766ULL, s));
      for (int t = 0; t < T; ++t) {
        uint8_t u8 = u8_seq[t];
        slm27_encode_cochlea(u8, x_ext);
        for (int m = 0; m < SLM28_N_PHON; ++m) x_ext[SLM28_OFF_PHON + m] = Real(0);
        StreamLMStepInfoV28 inf = brains[tid].step(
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

int slm27_probe_deep_reachability(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, uint64_t seed,
    double *out_deep_frac, double *out_mean_abs_cur_deep)
{
  if (n_max < SLM28_N_BND || n_max > SLM28_MAX_NODES || (n_max % SLM28_TILE) != 0) return -1;
  std::vector<int8_t>   i8_slab(StreamLMBrainV28::required_i8_count(n_max));
  std::vector<Real>     r_slab(StreamLMBrainV28::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV28::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV28::required_u8_count(n_max));
  std::vector<StreamLMBrainV28> br_vec(1);
  StreamLMBrainV28 &br = br_vec[0];
  br.bind_arena(SLM28_N_BND, n_max, i8_slab.data(), r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna_raw, hc, hl, n_init_hid, seed);

  int cort_alive = 0, cort_deep = 0;
  for (int i = SLM28_N_BND; i < n_max; ++i) {
    if (br.alive[i]) {
      cort_alive++;
      if (!br.sens_rec[i]) cort_deep++;
    }
  }
  *out_deep_frac = (cort_alive > 0) ? (double(cort_deep) / double(cort_alive)) : 0.0;

  Real x_ext[SLM28_N_BND];
  Real h_bnd[SLM28_N_BND];
  double max_tick_mean_cur_deep = 0.0;
  for (int t = 0; t < 10; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm27_encode_cochlea(b, x_ext);
    for (int k = SLM28_N_COCH; k < SLM28_N_BND; ++k) x_ext[k] = Real(0);
    br.step(x_ext, Real(0), Real(0), Real(100), h_bnd, true, false, false);
    double abs_sum = 0.0;
    int cnt = 0;
    for (int i = SLM28_N_BND; i < n_max; ++i) {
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
int slm27_eval_exam7_fork_cpu(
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
  if (n_max < SLM28_N_BND || n_max > SLM28_MAX_NODES || (n_max % SLM28_TILE) != 0) return -1;
  int8_t inv_perm[SLM28_N_PHON];
  for (int m = 0; m < SLM28_N_PHON; ++m) inv_perm[m] = int8_t(m);
  for (int m = 0; m < SLM28_N_PHON; ++m) {
    int g = int(perm_phon[m]);
    if (g >= 0 && g < SLM28_N_PHON) inv_perm[g] = int8_t(m);
  }

  const size_t n_i8   = StreamLMBrainV28::required_i8_count(n_max);
  const size_t n_real = StreamLMBrainV28::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV28::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV28::required_u8_count(n_max);

  std::vector<int8_t>   i8_p(n_i8);
  std::vector<Real>     r_p(n_real);
  std::vector<uint64_t> u64_p(n_u64);
  std::vector<uint8_t>  u8_p(n_u8);
  std::vector<StreamLMBrainV28> br_vec(1);
  StreamLMBrainV28 &br_pre = br_vec[0];
  br_pre.bind_arena(SLM28_N_BND, n_max, i8_p.data(), r_p.data(), u64_p.data(), u8_p.data());

  StreamLMEnergyConfigV28 ecfg = stage_energy_config_v28(3, 1.0f);
  br_pre.init_birth(dna_raw, hc, hl, n_init_hid, life_seed, ecfg);

  Real E_pre = ecfg.E_init;
  Real prev_dE_pre = Real(0);
  Real prev_a_pre[SLM28_N_PHON];
  for (int m = 0; m < SLM28_N_PHON; ++m) prev_a_pre[m] = Real(0);
  Real x_ext[SLM28_N_BND];
  Real h_bnd[SLM28_N_BND];

  auto encode_inputs = [&](uint8_t u8, const Real *pa, bool in_win) {
    if (u8 != 0) slm27_encode_cochlea(u8, x_ext);
    else         slm27_encode_cochlea_chord(pa, perm_phon, x_ext);
    int act_in = (!in_win && u8 != 0) ? slm27_action_index_of_byte(u8) : -1;
    int m_rehear = (act_in >= 0) ? int(inv_perm[act_in]) : -1;
    for (int m = 0; m < SLM28_N_PHON; ++m) x_ext[SLM28_OFF_PHON + m] = (m_rehear == m) ? Real(1) : Real(0);
    for (int s = 0; s < SLM28_N_SPK; ++s)  x_ext[SLM28_OFF_SPK + s]  = Real(0);
    slm27_encode_chord_prop(pa, &x_ext[SLM28_OFF_PROP]);
    x_ext[SLM28_IDX_GLOT] = Real(0);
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
    Real bde = slm27_tanh(prev_dE_pre * Real(0.1));
    Real be  = slm27_clamp((E_pre - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
    StreamLMStepInfoV28 inf = br_pre.step(x_ext, bde, be, E_pre, h_bnd, true, true, false);
    bool can_spk_p = (u8p == 0) || in_w_p;
    Real glot_raw = Real(1) + h_bnd[SLM28_IDX_GLOT];
    Real glot_gain = (glot_raw > Real(0)) ? glot_raw : Real(0);
    Real a_sum = Real(0);
    for (int m = 0; m < SLM28_N_PHON; ++m) {
      Real u_m = br_pre.u[(SLM28_OFF_PHON + m) * SLM28_U_DIM];
      prev_a_pre[m] = can_spk_p ? slm27_vocal_chord_amp(u_m, ecfg.speak_th, glot_gain) : Real(0);
      a_sum += prev_a_pre[m];
    }
    Real R_g = Real(0);
    if (in_w_p) {
      int tgt_g = int(wtgt_pre[wid_p]);
      int m_star = (tgt_g >= 0 && tgt_g < SLM28_N_PHON) ? int(inv_perm[tgt_g]) : -1;
      Real a_hit = (m_star >= 0) ? prev_a_pre[m_star] : Real(0);
      Real rem_f = Real(1) - prog_pre;
      if (rem_f > Real(1e-6)) {
        Real purity = a_hit / (a_sum + Real(0.10));
        Real a_cap  = (Real(2.0) * a_hit < Real(1)) ? (Real(2.0) * a_hit) : Real(1);
        Real fu = purity * a_cap;
        if (fu > rem_f) fu = rem_f;
        prog_pre += fu;
        pend_g_pre += food_for_window_cat_v28(ecfg, SLM28_WIN_NURSERY) * fu;
      }
      bool is_end_p = (t + 1 == T_pre) || (!wid_pre || int(wid_pre[t + 1]) != wid_p);
      if (is_end_p) {
        R_g = pend_g_pre;
        pend_g_pre = Real(0);
      }
    }
    Real dE = R_g - ecfg.C_basal - inf.brain_atp - ecfg.C_speak_ATP * a_sum;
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
    std::vector<StreamLMBrainV28> bv(1);
    StreamLMBrainV28 &br = bv[0];
    br = br_pre;
    br.bind_arena(SLM28_N_BND, n_max, i8_b.data(), r_b.data(), u64_b.data(), u8_b.data());

    for (int w = 0; w < num_wins_suf; ++w) {
      for (int g = 0; g < SLM28_N_PHON; ++g) {
        out_chord[w * SLM28_N_PHON + g] = 0.0f;
        if (out_cur_pk) out_cur_pk[w * SLM28_N_PHON + g] = -1e9f;
      }
    }
    Real pa[SLM28_N_PHON];
    for (int m = 0; m < SLM28_N_PHON; ++m) pa[m] = prev_a_pre[m];

    for (int t = 0; t < T_suf; ++t) {
      uint8_t u8c = u8_s[t];
      int wid = int(wid_s[t]);
      bool in_w = (wid >= 0 && wid < num_wins_suf);
      encode_inputs(u8c, pa, in_w);
      Real bde = Real(0);
      if (slm27_abs(bde) > max_exam_bde) max_exam_bde = slm27_abs(bde);
      br.step(x_ext, bde, Real(0), ecfg.E_init, h_bnd, true, true, false);
      bool can_spk = (u8c == 0) || in_w;
      Real glot_raw = Real(1) + h_bnd[SLM28_IDX_GLOT];
      Real glot_gain = (glot_raw > Real(0)) ? glot_raw : Real(0);
      for (int m = 0; m < SLM28_N_PHON; ++m) {
        Real u_m = br.u[(SLM28_OFF_PHON + m) * SLM28_U_DIM];
        Real am = can_spk ? slm27_vocal_chord_amp(u_m, ecfg.speak_th, glot_gain) : Real(0);
        pa[m] = am;
        int g = int(perm_phon[m]);
        if (in_w && g >= 0 && g < SLM28_N_PHON) {
          out_chord[wid * SLM28_N_PHON + g] += float(am);
          if (out_cur_pk) {
            float fv = float(br.cur[SLM28_OFF_PHON + m] * glot_gain);
            if (fv > out_cur_pk[wid * SLM28_N_PHON + g]) out_cur_pk[wid * SLM28_N_PHON + g] = fv;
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
    std::vector<StreamLMBrainV28> bv(1);
    StreamLMBrainV28 &br = bv[0];
    br = br_pre;
    br.bind_arena(SLM28_N_BND, n_max, i8_b.data(), r_b.data(), u64_b.data(), u8_b.data());

    for (int w = 0; w < num_wins_rl4 * SLM28_N_PHON; ++w) out_chord_RL4[w] = 0.0f;
    Real E_rl = E_pre;
    Real pdE_rl = prev_dE_pre;
    Real pa[SLM28_N_PHON];
    for (int m = 0; m < SLM28_N_PHON; ++m) pa[m] = prev_a_pre[m];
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
      Real bde = slm27_tanh(pdE_rl * Real(0.1));
      Real be  = slm27_clamp((E_rl - ecfg.E_init) / ecfg.E_init, Real(-1), Real(2));
      StreamLMStepInfoV28 inf = br.step(x_ext, bde, be, E_rl, h_bnd, true, true, false);
      bool can_spk = (u8r == 0) || in_w;
      Real glot_raw = Real(1) + h_bnd[SLM28_IDX_GLOT];
      Real glot_gain = (glot_raw > Real(0)) ? glot_raw : Real(0);
      Real a_sum = Real(0);
      for (int m = 0; m < SLM28_N_PHON; ++m) {
        Real u_m = br.u[(SLM28_OFF_PHON + m) * SLM28_U_DIM];
        Real am = can_spk ? slm27_vocal_chord_amp(u_m, ecfg.speak_th, glot_gain) : Real(0);
        pa[m] = am;
        a_sum += am;
        int g = int(perm_phon[m]);
        if (in_w && g >= 0 && g < SLM28_N_PHON) {
          out_chord_RL4[wid * SLM28_N_PHON + g] += float(am);
        }
      }
      Real R_g = Real(0), R_l = Real(0);
      if (in_w) {
        int tgt_g = int(wtgt_RL4[wid]);
        int m_star = (tgt_g >= 0 && tgt_g < SLM28_N_PHON) ? int(inv_perm[tgt_g]) : -1;
        Real a_hit = (m_star >= 0) ? pa[m_star] : Real(0);
        Real a_off = a_sum - a_hit;
        if (a_off < Real(0)) a_off = Real(0);
        Real rem = Real(1) - prog_rl;
        if (rem > Real(1e-6)) {
          Real hu = (a_hit < rem) ? a_hit : rem;
          prog_rl += hu;
          pend_g_rl += ecfg.E_food_2hop * hu;
          pend_l_rl += Real(7.8) * a_off;
        } else {
          pend_l_rl += Real(3.9) * a_sum;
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
int slm27_probe_v28_diagnostics(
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
  if (n_max < SLM28_N_BND || n_max > SLM28_MAX_NODES || (n_max % SLM28_TILE) != 0) return -1;
  std::vector<int8_t>   i8_s(StreamLMBrainV28::required_i8_count(n_max));
  std::vector<Real>     r_s(StreamLMBrainV28::required_real_count(n_max));
  std::vector<uint64_t> u64_s(StreamLMBrainV28::required_u64_count(n_max));
  std::vector<uint8_t>  u8_s(StreamLMBrainV28::required_u8_count(n_max));
  std::vector<StreamLMBrainV28> bv(1);
  StreamLMBrainV28 &br = bv[0];
  br.bind_arena(SLM28_N_BND, n_max, i8_s.data(), r_s.data(), u64_s.data(), u8_s.data());

  eval_stream_life_cpu_v28(
      br, dna_raw, hc, hl, n_init_hid, stage, 1.0f, life_seed, T,
      u8_seq, spk_seq, win_id_seq, win_start_seq, win_tgt_seq, win_len_seq,
      win_trap_seq, win_cat_seq, perm_phon, num_wins, true, true, false);

  // Measure evolved th on motor [48..55] vs effective th + g_inh on awake cortex [64..N_max)
  Real leak[SLM28_U_DIM], drv[SLM28_U_DIM], th, namp, rdec, tr, dn, cdec;
  double th_m_sum = 0.0, th_c_sum = 0.0;
  int c_cnt = 0;
  for (int m = 0; m < SLM28_N_PHON; ++m) {
    int i = SLM28_OFF_PHON + m;
    br.dna.eval_vertex(&br.u[i * SLM28_U_DIM], Real(0), Real(0), br.h[i], br.rate[i], Real(0), Real(0),
                       leak, drv, th, namp, rdec, tr, dn, cdec);
    th_m_sum += double(th);
  }
  for (int i = SLM28_N_BND; i < n_max; ++i) {
    if (!br.alive[i]) continue;
    br.dna.eval_vertex(&br.u[i * SLM28_U_DIM], Real(0), Real(0), br.h[i], br.rate[i], Real(0), Real(0),
                       leak, drv, th, namp, rdec, tr, dn, cdec);
    th_c_sum += double(th + br.g_inh);
    c_cnt++;
  }
  *out_th_motor    = th_m_sum / double(SLM28_N_PHON);
  *out_th_cort_eff = (c_cnt > 0) ? (th_c_sum / double(c_cnt)) : 0.0;

  // Measure W[cochlea(psi_g) -> motor(m)] diagonal (g == perm_phon[m]) vs off-diagonal alignment
  Real coch_basis[SLM28_N_PHON][SLM28_N_COCH];
  for (int g = 0; g < SLM28_N_PHON; ++g) {
    slm27_encode_cochlea(slm27_action_byte_of_index(g), coch_basis[g]);
  }
  double diag_sum = 0.0, off_sum = 0.0;
  int diag_cnt = 0, off_cnt = 0;
  for (int m = 0; m < SLM28_N_PHON; ++m) {
    int mi = SLM28_OFF_PHON + m;
    int g_true = int(perm_phon[m]);
    for (int g = 0; g < SLM28_N_PHON; ++g) {
      double dot = 0.0;
      for (int c = 0; c < SLM28_N_COCH; ++c) {
        if (coch_basis[g][c] > Real(0)) {
          dot += double(slm27_dequant_int8(br.W_T[size_t(c) * n_max + mi]));
        }
      }
      if (g == g_true) { diag_sum += dot; diag_cnt++; }
      else             { off_sum  += dot; off_cnt++;  }
    }
  }
  *out_w_coch_diag    = (diag_cnt > 0) ? (diag_sum / double(diag_cnt)) : 0.0;
  *out_w_coch_offdiag = (off_cnt > 0)  ? (off_sum  / double(off_cnt))  : 0.0;

  double cort_m_l1 = 0.0;
  for (int j = SLM28_N_BND; j < n_max; ++j) {
    if (!br.alive[j]) continue;
    for (int m = 0; m < SLM28_N_PHON; ++m) {
      cort_m_l1 += std::abs(double(slm27_dequant_int8(br.W_T[size_t(j) * n_max + (SLM28_OFF_PHON + m)])));
    }
  }
  *out_w_cort_motor_l1 = cort_m_l1;
  return 0;
}

} // extern "C"
