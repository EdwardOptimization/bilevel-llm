// ============================================================================
// StreamLM v9 — Native C++17 OpenMP Mechanistic, Scaling & CPU-Throughput Bridge
//
// Compile (FP64 Audit & CPU Benchmark):
//   g++ -O3 -march=native -std=c++17 -fopenmp -fPIC -shared -DSLM9_USE_DOUBLE \
//       -I. engine/streamlm_v9_cpu.cpp -o engine/libstreamlm_v9_cpu64.so
// Compile (FP32 Fast CPU Throughput Benchmark):
//   g++ -O3 -march=native -std=c++17 -fopenmp -fPIC -shared \
//       -I. engine/streamlm_v9_cpu.cpp -o engine/libstreamlm_v9_cpu32.so
// ============================================================================

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <new>
#include <omp.h>
#include <vector>

#include "core/symbolic_ecology_v9.hpp"

using namespace streamlm9;

static thread_local bool g_count_allocs = false;
static std::atomic<long long> g_runtime_allocs{0};

void *operator new(std::size_t sz) {
  if (g_count_allocs) g_runtime_allocs.fetch_add(1, std::memory_order_relaxed);
  void *p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

extern "C" {

long long slm9_reset_alloc_counter() {
  long long prev = g_runtime_allocs.exchange(0, std::memory_order_relaxed);
  return prev;
}

long long slm9_get_alloc_counter() {
  return g_runtime_allocs.load(std::memory_order_relaxed);
}

// Evaluate pop candidates x B streams in parallel on CPU (OpenMP), 0 runtime malloc inside hot loop!
int slm9_eval_batch_cpu(
    const float *pop_dna,    // [pop, dna_floats]
    int pop,
    int B,
    int dna_floats,
    int hc,
    int hl,
    int n_max,
    int n_init_hid,
    int stage,
    float ramp,
    uint64_t base_seed,
    int T,
    int max_wins,
    const uint8_t *u8_batch,        // [B, T]
    const float   *spk_batch,       // [B, T, 4]
    const int16_t *win_id_batch,    // [B, T]
    const int16_t *win_start_batch, // [B, max_wins]
    const int8_t  *win_tgt_batch,   // [B, max_wins]
    const int8_t  *win_trap_batch,  // [B, max_wins]
    const uint8_t *win_cat_batch,   // [B, max_wins]
    const int32_t *num_wins_batch,  // [B]
    int plasticity_on,
    int mitosis_on,
    int dense_ref,
    int num_threads,
    StreamLMRolloutResult *out_res) // [pop * B]
{
  if (n_max < SLM9_N_BND || n_max > SLM9_MAX_NODES || (n_max % SLM9_TILE) != 0) return -1;
  if (hc < 1 || hc > SLM9_MAX_H || hl < 1 || hl > SLM9_MAX_H) return -2;

  int nth = (num_threads > 0) ? num_threads : omp_get_max_threads();
  const int total_jobs = pop * B;
  if (nth > total_jobs && total_jobs > 0) nth = total_jobs;
  if (nth < 1) nth = 1;

  const size_t n_real = StreamLMBrainV9::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV9::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV9::required_u8_count(n_max);

  // Pre-allocate thread-local arenas BEFORE arming zero-malloc guard!
  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV9>       brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM9_N_BND, n_max,
                           real_arenas[tid].data(),
                           u64_arenas[tid].data(),
                           u8_arenas[tid].data());
  }

  #pragma omp parallel num_threads(nth)
  {
    int tid = omp_get_thread_num();
    g_count_allocs = true;
    #pragma omp for schedule(dynamic, 1)
    for (int job = 0; job < total_jobs; ++job) {
      int p = job / B;
      int b = job % B;
      uint64_t life_seed = slm9_stream_seed(base_seed, b);
      out_res[job] = eval_stream_life_cpu(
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
    g_count_allocs = false;
  }
  return 0;
}

// Probe Complete Activity-Normalized muP hidden-current RMS across N_max = 80 .. 4,096
int slm9_probe_mup_invariance(
    int n_max, int n_init_hid, uint64_t seed,
    double *out_hid_cur_rms, double *out_brain_atp)
{
  if (n_max < SLM9_N_BND || n_max > SLM9_MAX_NODES || (n_max % SLM9_TILE) != 0) return -1;
  const int hc = 10, hl = 10;
  std::vector<float> dna(StreamLMDNAv9::float_count(hc, hl), 0.0f);
  // Deterministic sensory-responsive Pure-2-Cell probe genome:
  // drive_o (q=1) responds to x_in (j=2) and cur_i (j=1); th_o (q=2) sets sparse threshold.
  dna[0 * SLM9_C_IN + 2] = 1.6f; // h=0 reads x_in
  dna[1 * SLM9_C_IN + 1] = 1.1f; // h=1 reads cur_i
  dna[2 * SLM9_C_IN + 7] = 1.0f; // h=2 constant bias
  int off_cw2 = hc * SLM9_C_IN;
  dna[off_cw2 + 1 * hc + 0] = 1.8f;  // drive += 1.8 * silu(1.6 * x_in)
  dna[off_cw2 + 1 * hc + 1] = 1.0f;  // drive += 1.0 * silu(1.1 * cur_i)
  dna[off_cw2 + 2 * hc + 2] = -0.5f; // moderate firing threshold

  std::vector<Real>     r_slab(StreamLMBrainV9::required_real_count(n_max));
  std::vector<uint64_t> u64_slab(StreamLMBrainV9::required_u64_count(n_max));
  std::vector<uint8_t>  u8_slab(StreamLMBrainV9::required_u8_count(n_max));
  StreamLMBrainV9 br;
  br.bind_arena(SLM9_N_BND, n_max, r_slab.data(), u64_slab.data(), u8_slab.data());
  br.init_birth(dna.data(), hc, hl, n_init_hid, seed);

  Real x_ext[SLM9_N_BND];
  Real h_bnd[SLM9_N_BND];
  double sq_sum = 0.0;
  long long cnt = 0;
  double atp_sum = 0.0;
  for (int t = 0; t < 32; ++t) {
    uint8_t b = uint8_t(65 + (t % 26));
    slm9_encode_cochlea(b, x_ext);
    for (int k = SLM9_N_COCH; k < SLM9_N_BND; ++k) x_ext[k] = Real(0);
    StreamLMStepInfo inf = br.step(x_ext, Real(0), Real(0), Real(100), h_bnd, true, false, false);
    atp_sum += double(inf.brain_atp);
    if (t >= 4) {
      for (int i = SLM9_N_BND; i < SLM9_N_BND + n_init_hid && i < n_max; ++i) {
        double ci = double(br.cur[i]);
        sq_sum += ci * ci;
        cnt++;
      }
    }
  }
  *out_hid_cur_rms = (cnt > 0) ? std::sqrt(sq_sum / double(cnt)) : 0.0;
  *out_brain_atp   = atp_sum / 32.0;
  return 0;
}

// Pure C++17 wall-clock CPU throughput benchmark (always-learning online plasticity ON!)
int slm9_bench_cpu_throughput(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int T, int num_streams, int num_threads,
    const uint8_t *u8_seq,
    double *out_bytes_per_sec,
    double *out_tile_skip_ratio,
    double *out_mean_active_presyn)
{
  if (n_max < SLM9_N_BND || n_max > SLM9_MAX_NODES || (n_max % SLM9_TILE) != 0) return -1;
  int nth = (num_threads > 0) ? num_threads : 1;
  const size_t n_real = StreamLMBrainV9::required_real_count(n_max);
  const size_t n_u64  = StreamLMBrainV9::required_u64_count(n_max);
  const size_t n_u8   = StreamLMBrainV9::required_u8_count(n_max);

  std::vector<std::vector<Real>>     real_arenas(nth, std::vector<Real>(n_real));
  std::vector<std::vector<uint64_t>> u64_arenas(nth, std::vector<uint64_t>(n_u64));
  std::vector<std::vector<uint8_t>>  u8_arenas(nth, std::vector<uint8_t>(n_u8));
  std::vector<StreamLMBrainV9>       brains(nth);
  for (int tid = 0; tid < nth; ++tid) {
    brains[tid].bind_arena(SLM9_N_BND, n_max,
                           real_arenas[tid].data(),
                           u64_arenas[tid].data(),
                           u8_arenas[tid].data());
  }

  long long skip_tot = 0, tile_tot = 0, presyn_tot = 0;
  auto t0 = std::chrono::steady_clock::now();

  #pragma omp parallel num_threads(nth) reduction(+:skip_tot,tile_tot,presyn_tot)
  {
    int tid = omp_get_thread_num();
    Real x_ext[SLM9_N_BND];
    Real h_bnd[SLM9_N_BND];
    for (int k = SLM9_N_COCH; k < SLM9_N_BND; ++k) x_ext[k] = Real(0);

    #pragma omp for schedule(static)
    for (int s = 0; s < num_streams; ++s) {
      brains[tid].init_birth(dna_raw, hc, hl, n_init_hid, slm9_stream_seed(0x99887766ULL, s));
      for (int t = 0; t < T; ++t) {
        uint8_t u8 = u8_seq[t];
        slm9_encode_cochlea(u8, x_ext);
        int act_in = slm9_action_index_of_byte(u8);
        for (int a = 0; a < SLM9_N_PHON; ++a) {
          x_ext[SLM9_OFF_PHON + a] = (act_in == a) ? Real(1) : Real(0);
        }
        StreamLMStepInfo inf = brains[tid].step(
            x_ext, Real(0), Real(0), Real(100), h_bnd, true, true, false);
        skip_tot   += inf.tiles_skipped;
        tile_tot   += inf.tiles_total;
        presyn_tot += inf.active_presyn;
      }
    }
  }

  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  long long total_ticks = static_cast<long long>(num_streams) * static_cast<long long>(T);
  *out_bytes_per_sec      = (sec > 1e-9) ? (double(total_ticks) / sec) : 0.0;
  *out_tile_skip_ratio    = (tile_tot > 0) ? (double(skip_tot) / double(tile_tot)) : 0.0;
  *out_mean_active_presyn = (total_ticks > 0) ? (double(presyn_tot) / double(total_ticks)) : 0.0;
  return 0;
}

} // extern "C"
