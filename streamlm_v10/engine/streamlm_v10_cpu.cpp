// ============================================================================
// StreamLM v10 — Native C++17 OpenMP Mechanistic, Scaling & CPU-Throughput Bridge
// ============================================================================

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <new>
#include <omp.h>
#include <vector>

#include "core/symbolic_ecology_v10.hpp"

using namespace streamlm10;

static thread_local bool g_count_allocs_v10 = false;
static std::atomic<long long> g_runtime_allocs_v10{0};

void *operator new(std::size_t sz) {
  if (g_count_allocs_v10) g_runtime_allocs_v10.fetch_add(1, std::memory_order_relaxed);
  void *p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

extern "C" {

long long slm10_reset_alloc_counter() {
  return g_runtime_allocs_v10.exchange(0, std::memory_order_relaxed);
}

long long slm10_get_alloc_counter() {
  return g_runtime_allocs_v10.load(std::memory_order_relaxed);
}

int slm10_eval_batch_cpu(
    const float *pop_dna,
    int pop, int B, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int stage, float ramp, uint64_t base_seed,
    int T, int max_wins,
    const uint8_t *u8_batch,
    const float   *spk_batch,
    const int16_t *win_id_batch,
    const int16_t *win_start_batch,
    const int8_t  *win_tgt_batch,
    const int8_t  *win_trap_batch,
    const uint8_t *win_cat_batch,
    const int32_t *num_wins_batch,
    int plasticity_on, int mitosis_on, int dense_ref, int num_threads,
    StreamLMRolloutResultV10 *out_res)
{
  if (n_max < SLM10_N_BND || n_max > SLM10_MAX_NODES || (n_max % SLM10_TILE) != 0) return -1;
  if (hc < 1 || hc > SLM10_MAX_H || hl < 1 || hl > SLM10_MAX_H) return -2;

  int nth = (num_threads > 0) ? num_threads : omp_get_max_threads();
  const int total_jobs = pop * B;
  if (nth > total_jobs && total_jobs > 0) nth = total_jobs;
  if (nth < 1) nth = 1;

  const size_t n_real = StreamLMBrainV10::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV10::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV10::required_u8_count(n_max);

  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV10>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM10_N_BND, n_max,
                           real_arenas[tid].data(),
                           u64_arenas[tid].data(),
                           u8_arenas[tid].data());
  }

  #pragma omp parallel num_threads(nth)
  {
    int tid = omp_get_thread_num();
    g_count_allocs_v10 = true;
    #pragma omp for schedule(dynamic, 1)
    for (int job = 0; job < total_jobs; ++job) {
      int p = job / B;
      int b = job % B;
      uint64_t life_seed = slm10_stream_seed(base_seed, b);
      out_res[job] = eval_stream_life_cpu_v10(
          brains[tid],
          &pop_dna[size_t(p) * dna_floats],
          hc, hl, n_init_hid, stage, ramp, life_seed, T,
          &u8_batch[size_t(b) * T],
          &spk_batch[size_t(b) * T * 4],
          &win_id_batch[size_t(b) * T],
          &win_start_batch[size_t(b) * max_wins],
          &win_tgt_batch[size_t(b) * max_wins],
          &win_trap_batch[size_t(b) * max_wins],
          &win_cat_batch[size_t(b) * max_wins],
          int(num_wins_batch[b]),
          plasticity_on != 0,
          mitosis_on != 0,
          dense_ref != 0);
    }
    g_count_allocs_v10 = false;
  }
  return 0;
}

int slm10_probe_mup_invariance(
    int n_max, int n_init_hid, uint64_t seed,
    double *out_hid_cur_rms, double *out_brain_atp, double *out_active_hid)
{
  if (n_max < SLM10_N_BND || n_max > SLM10_MAX_NODES || (n_max % SLM10_TILE) != 0) return -1;
  const int hc = 12, hl = 12;
  std::vector<float> dna(StreamLMDNAv10::float_count(hc, hl), 0.0f);
  dna[0 * SLM10_C_IN + 2] = 1.6f; // x_in
  dna[1 * SLM10_C_IN + 1] = 1.3f; // cur_i
  dna[2 * SLM10_C_IN + 7] = 1.0f; // bias
  int off_cw2 = hc * SLM10_C_IN;
  dna[off_cw2 + 1 * hc + 0] = 1.8f;
  dna[off_cw2 + 1 * hc + 1] = 1.1f;
  dna[off_cw2 + 2 * hc + 2] = -0.35f; // moderate firing threshold

  std::vector<Real>     r_slab(StreamLMBrainV10::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV10::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV10::required_u8_count(n_max));
  StreamLMBrainV10 br;
  br.bind_arena(SLM10_N_BND, n_max, r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna.data(), hc, hl, n_init_hid, seed);

  Real x_ext[SLM10_N_BND];
  Real h_bnd[SLM10_N_BND];
  double sq_sum = 0.0, atp_sum = 0.0, fire_hid_sum = 0.0;
  long long cnt = 0;
  for (int t = 0; t < 32; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm10_encode_cochlea(b, x_ext);
    for (int k = SLM10_N_COCH; k < SLM10_N_BND; ++k) x_ext[k] = Real(0);
    StreamLMStepInfoV10 inf = br.step(x_ext, Real(0), Real(0), Real(100), h_bnd, true, false, false);
    atp_sum += double(inf.brain_atp);
    if (t >= 4) {
      int hf = 0;
      for (int i = SLM10_N_BND; i < SLM10_N_BND + n_init_hid && i < n_max; ++i) {
        double ci = double(br.cur[i]);
        sq_sum += ci * ci;
        cnt++;
        if (br.h[i] != Real(0)) hf++;
      }
      fire_hid_sum += double(hf);
    }
  }
  *out_hid_cur_rms = (cnt > 0) ? std::sqrt(sq_sum / double(cnt)) : 0.0;
  *out_brain_atp   = atp_sum / 32.0;
  *out_active_hid  = fire_hid_sum / 28.0;
  return 0;
}

int slm10_bench_cpu_throughput(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int T, int num_streams, int num_threads,
    const uint8_t *u8_seq,
    double *out_bytes_per_sec,
    double *out_tile_skip_fwd_ratio,
    double *out_tile_skip_plast_ratio,
    double *out_mean_active_presyn_spk)
{
  if (n_max < SLM10_N_BND || n_max > SLM10_MAX_NODES || (n_max % SLM10_TILE) != 0) return -1;
  int nth = (num_threads > 0) ? num_threads : 1;
  const size_t n_real = StreamLMBrainV10::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV10::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV10::required_u8_count(n_max);

  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV10>      brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM10_N_BND, n_max,
                           real_arenas[tid].data(),
                           u64_arenas[tid].data(),
                           u8_arenas[tid].data());
  }

  long long skip_fwd_tot = 0, skip_plast_tot = 0, tile_tot = 0, presyn_tot = 0;
  auto t0 = std::chrono::steady_clock::now();

  #pragma omp parallel num_threads(nth) reduction(+:skip_fwd_tot,skip_plast_tot,tile_tot,presyn_tot)
  {
    int tid = omp_get_thread_num();
    Real x_ext[SLM10_N_BND];
    Real h_bnd[SLM10_N_BND];
    for (int k = SLM10_N_COCH; k < SLM10_N_BND; ++k) x_ext[k] = Real(0);

    #pragma omp for schedule(static)
    for (int s = 0; s < num_streams; ++s) {
      brains[tid].init_birth(dna_raw, hc, hl, n_init_hid, slm10_stream_seed(0x99887766ULL, s));
      for (int t = 0; t < T; ++t) {
        uint8_t u8 = u8_seq[t];
        slm10_encode_cochlea(u8, x_ext);
        int act_in = slm10_action_index_of_byte(u8);
        for (int a = 0; a < SLM10_N_PHON; ++a) {
          x_ext[SLM10_OFF_PHON + a] = (act_in == a) ? Real(1) : Real(0);
        }
        StreamLMStepInfoV10 inf = brains[tid].step(
            x_ext, Real(0), Real(0), Real(100), h_bnd, true, true, false);
        skip_fwd_tot   += inf.tiles_skipped_fwd;
        skip_plast_tot += inf.tiles_skipped_plast;
        tile_tot       += inf.tiles_total;
        presyn_tot     += inf.active_presyn_spk;
      }
    }
  }

  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  long long total_ticks = static_cast<long long>(num_streams) * static_cast<long long>(T);
  *out_bytes_per_sec          = (sec > 1e-9) ? (double(total_ticks) / sec) : 0.0;
  *out_tile_skip_fwd_ratio    = (tile_tot > 0) ? (double(skip_fwd_tot) / double(tile_tot)) : 0.0;
  *out_tile_skip_plast_ratio  = (tile_tot > 0) ? (double(skip_plast_tot) / double(tile_tot)) : 0.0;
  *out_mean_active_presyn_spk = (total_ticks > 0) ? (double(presyn_tot) / double(total_ticks)) : 0.0;
  return 0;
}

} // extern "C"
