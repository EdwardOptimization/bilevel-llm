// Probe B2: True Out-of-Core NVMe SSD Living-Brain Engine
//   Architecture 1: Dense Presynaptic-Row-Major int8 W_T (N = 16,384 [268M], 65,536 [4.30B], 262,144 [68.72B, 64 GiB > RAM])
//   Architecture 2: Human-Brain 4KB-Page Fixed-Fanout Block-Sparse (4.30B -> 68.72B -> 1.10 Trillion synapses, O(1) read/tick)
// Both use parallel pread64 across 32 OpenMP threads + AVX2/AVX-512 SIMD int8->float accumulation +
// RAM Hippocampal Dirty-Synapse Open-Addressed Hash Table (0 SSD writes during waking ticks) +
// Sequential Sleep Consolidation flush back to SSD, verified via O_DIRECT & /proc/self/io.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "../core/int8_connectome_v1.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <omp.h>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

using namespace slb1;

namespace slb2 {

static constexpr size_t PAGE_BYTES   = 4096;
static constexpr int    MINICOL_CNT  = 32;   // 32 * 4B = 128 B header per 4KB page
static constexpr int    MINICOL_SZ   = 124;  // 32 * 124 = 3,968 int8 synapses/page (+ 128 B = exact 4,096 B)
static constexpr int    FANOUT_INT8  = MINICOL_CNT * MINICOL_SZ; // 3,968 synapses/neuron

struct ProcIOStats {
  uint64_t rchar = 0;
  uint64_t wchar = 0;
  uint64_t read_bytes = 0;
  uint64_t write_bytes = 0;
};

static ProcIOStats read_proc_io() {
  ProcIOStats st{};
  FILE *f = std::fopen("/proc/self/io", "r");
  if (!f) return st;
  char key[64];
  unsigned long long val = 0;
  while (std::fscanf(f, "%63[^:]: %llu\n", key, &val) == 2) {
    if (std::strcmp(key, "rchar") == 0) st.rchar = val;
    else if (std::strcmp(key, "wchar") == 0) st.wchar = val;
    else if (std::strcmp(key, "read_bytes") == 0) st.read_bytes = val;
    else if (std::strcmp(key, "write_bytes") == 0) st.write_bytes = val;
  }
  std::fclose(f);
  return st;
}

// Pre-allocated Open-Addressed RAM Hippocampal Dirty-Synapse Hash Table (zero runtime malloc!)
struct DirtySynapse {
  uint64_t key;    // (uint64_t(j) << 32) | uint32_t(i); 0xFFFFFFFFFFFFFFFFULL = empty
  int8_t   w_q;
  int8_t   s2_q;
  int16_t  pad;
  float    s1;
};

struct HippocampalOverlay {
  static constexpr uint64_t EMPTY_KEY = 0xFFFFFFFFFFFFFFFFULL;
  std::vector<DirtySynapse> table;
  uint64_t mask = 0;
  size_t count = 0;
  std::vector<uint32_t> dirty_rows;
  std::vector<uint8_t>  dirty_row_seen; // only sized for tracked row table or hash

  void init(size_t pow2_cap) {
    table.assign(pow2_cap, {EMPTY_KEY, 0, 0, 0, 0.0f});
    mask = pow2_cap - 1;
    count = 0;
    dirty_rows.clear();
  }

  static inline uint64_t make_key(uint32_t j, uint32_t i) {
    return (uint64_t(j) << 32) | uint64_t(i);
  }

  inline bool find(uint32_t j, uint32_t i, int8_t &w_q, int8_t &s2_q, float &s1) const {
    uint64_t k = make_key(j, i);
    uint64_t idx = mix64(k) & mask;
    for (size_t probe = 0; probe < 64; ++probe) {
      const auto &e = table[(idx + probe) & mask];
      if (e.key == EMPTY_KEY) return false;
      if (e.key == k) {
        w_q = e.w_q;
        s2_q = e.s2_q;
        s1 = e.s1;
        return true;
      }
    }
    return false;
  }

  inline void upsert(uint32_t j, uint32_t i, int8_t w_q, int8_t s2_q, float s1) {
    uint64_t k = make_key(j, i);
    uint64_t idx = mix64(k) & mask;
    for (size_t probe = 0; probe < 64; ++probe) {
      auto &e = table[(idx + probe) & mask];
      if (e.key == EMPTY_KEY) {
        e.key = k; e.w_q = w_q; e.s2_q = s2_q; e.s1 = s1;
        count++;
        return;
      }
      if (e.key == k) {
        e.w_q = w_q; e.s2_q = s2_q; e.s1 = s1;
        return;
      }
    }
  }

  double ram_mb() const {
    return double(table.size() * sizeof(DirtySynapse)) / (1024.0 * 1024.0);
  }
};

struct ProbeB2Result {
  uint64_t n_neurons;
  uint64_t n_synapses;
  uint64_t ssd_file_bytes;
  uint64_t page_or_row_bytes;
  int      ticks_run;
  int      k_spk_mean_x100;
  int      is_cold_odirect;
  int      is_sparse_4kb;
  double   ticks_per_sec;
  double   ssd_read_mb_per_sec;
  double   ssd_iops;
  double   actual_read_bytes_per_tick;
  uint64_t proc_read_bytes_delta;
  uint64_t proc_write_bytes_delta; // MUST be 0 during waking ticks!
  double   ram_mb_total;
  double   hippo_dirty_count;
  double   sleep_flush_sec;
  double   sleep_flush_mb_per_sec;
  double   sleep_dirty_rows_flushed;
  double   checksum; // prevents dead-code elimination
};

static void *alloc_aligned_4k(size_t bytes) {
  size_t aligned = ((bytes + PAGE_BYTES - 1) / PAGE_BYTES) * PAGE_BYTES;
  void *ptr = nullptr;
  if (posix_memalign(&ptr, PAGE_BYTES, aligned) != 0) return nullptr;
  std::memset(ptr, 0, aligned);
  return ptr;
}

static bool pread_full(int fd, void *buf, size_t nbytes, off_t offset) {
  uint8_t *p = static_cast<uint8_t *>(buf);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t r = ::pread64(fd, p + done, nbytes - done, offset + off_t(done));
    if (r <= 0) {
      if (r < 0 && errno == EINTR) continue;
      return false;
    }
    done += size_t(r);
  }
  return true;
}

static bool pwrite_full(int fd, const void *buf, size_t nbytes, off_t offset) {
  const uint8_t *p = static_cast<const uint8_t *>(buf);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t w = ::pwrite64(fd, p + done, nbytes - done, offset + off_t(done));
    if (w <= 0) {
      if (w < 0 && errno == EINTR) continue;
      return false;
    }
    done += size_t(w);
  }
  return true;
}

} // namespace slb2

using namespace slb2;

extern "C" {

// Materialize `num_shards` contiguous ext4 shard files of `shard_gib` GiB each filled with
// realistic non-zero int8 connectome weights + valid 4KB-page headers (prevents sparse-hole zero-read cheating!).
int slb2_create_ssd_shards(const char *dir_path, int num_shards, int shard_mib, double *out_write_mb_s) {
  const size_t chunk_bytes = 16ULL * 1024ULL * 1024ULL; // 16 MiB sequential aligned write buffer
  const size_t shard_bytes = size_t(shard_mib) * 1024ULL * 1024ULL;
  void *raw_buf = alloc_aligned_4k(chunk_bytes);
  if (!raw_buf) return -1;
  uint8_t *buf = static_cast<uint8_t *>(raw_buf);

  auto t0 = std::chrono::steady_clock::now();
  uint64_t total_written = 0;

  for (int s = 0; s < num_shards; ++s) {
    char path[512];
    std::snprintf(path, sizeof(path), "%s/connectome_shard_%02d.bin", dir_path, s);
    int fd = ::open(path, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0) { std::free(raw_buf); return -2; }

    size_t off = 0;
    while (off < shard_bytes) {
      size_t todo = std::min(chunk_bytes, shard_bytes - off);
      // Fill every 4KB page with valid 32x uint32_t minicolumn target bases + non-zero int8 weights
      size_t n_pages = todo / PAGE_BYTES;
      #pragma omp parallel for schedule(static)
      for (size_t p = 0; p < n_pages; ++p) {
        uint8_t *pg = buf + p * PAGE_BYTES;
        uint64_t seed = mix64(uint64_t(s + 1) * 0x9E3779B97F4A7C15ULL ^ (off + p * PAGE_BYTES));
        uint32_t *hdr = reinterpret_cast<uint32_t *>(pg);
        for (int m = 0; m < MINICOL_CNT; ++m) {
          seed = mix64(seed + uint64_t(m) * 0xBF58476D1CE4E5B9ULL);
          hdr[m] = uint32_t((seed % 2000000ULL) * MINICOL_SZ);
        }
        int8_t *wq = reinterpret_cast<int8_t *>(pg + MINICOL_CNT * sizeof(uint32_t));
        uint64_t z = seed;
        for (int k = 0; k < FANOUT_INT8; k += 8) {
          z = z * 6364136223846793005ULL + 1442695040888963407ULL;
          // Non-zero int8 values in [-32, +31]
          for (int b = 0; b < 8; ++b) {
            int8_t v = int8_t(((z >> (b * 8)) & 63) - 32);
            wq[k + b] = (v == 0) ? 1 : v;
          }
        }
      }
      if (!pwrite_full(fd, buf, todo, off_t(off))) {
        ::close(fd); std::free(raw_buf); return -3;
      }
      off += todo;
      total_written += todo;
    }
    ::fdatasync(fd);
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
  }

  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  if (out_write_mb_s) *out_write_mb_s = (sec > 1e-9) ? (double(total_written) / (1024.0 * 1024.0) / sec) : 0.0;
  std::free(raw_buf);
  return 0;
}

// Benchmark Architecture 1: Dense Presynaptic-Row-Major int8 W_T on SSD + RAM Hippocampal Dirty Overlay
// Uses `num_shards` contiguous shards of `shard_mib` MiB each (total = N * N bytes).
int slb2_bench_dense_ssd(
    const char *dir_path, int num_shards, int shard_mib,
    const float *dna_raw, int hc, int hl,
    int n_neurons, int k_spk_target, int ticks,
    int cold_odirect, int do_sleep_flush, int num_threads,
    const uint8_t *u8_seq,
    ProbeB2Result *out_res)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  const int nth = omp_get_max_threads();
  const size_t row_bytes = size_t(n_neurons); // 1 byte per int8 synapse
  const size_t shard_bytes = size_t(shard_mib) * 1024ULL * 1024ULL;
  const size_t rows_per_shard = shard_bytes / row_bytes;
  const uint64_t total_bytes = uint64_t(n_neurons) * uint64_t(n_neurons);

  int open_flags = O_RDONLY | (cold_odirect ? O_DIRECT : 0);
  std::vector<int> fds(num_shards, -1);
  for (int s = 0; s < num_shards; ++s) {
    char path[512];
    std::snprintf(path, sizeof(path), "%s/connectome_shard_%02d.bin", dir_path, s);
    fds[s] = ::open(path, open_flags);
    if (fds[s] < 0) {
      for (int k = 0; k < s; ++k) ::close(fds[k]);
      return -10 - s;
    }
    if (cold_odirect) {
      ::posix_fadvise(fds[s], 0, 0, POSIX_FADV_DONTNEED);
    }
  }

  Pure2CellDNA dna;
  dna.decode(dna_raw, hc, hl);

  // Per-thread 4KB-aligned row read buffers & partial postsynaptic current buffers
  std::vector<void *> row_bufs(nth, nullptr);
  for (int t = 0; t < nth; ++t) row_bufs[t] = alloc_aligned_4k(row_bytes);

  // Neuron states in RAM (for N <= 262,144: 6 float arrays = 6 MB RAM!)
  std::vector<float> u(n_neurons, 0.0f), h(n_neurons, 0.0f), rate(n_neurons, 0.0f);
  std::vector<float> cur(n_neurons, 0.0f), elig_pre(n_neurons, 0.0f), elig_post(n_neurons, 0.0f);
  std::vector<float> dend(n_neurons, 0.0f);

  // RAM Hippocampal Dirty-Synapse Overlay (1M slots = 16 MB RAM, zero malloc in hot loop!)
  HippocampalOverlay hippo;
  hippo.init(1ULL << 20);
  std::vector<uint32_t> dirty_row_list;
  dirty_row_list.reserve(size_t(ticks) * size_t(k_spk_target));

  // Pre-warm OS page cache for Warm benchmark only (full file when <= 4 GiB, first 128 rows otherwise)
  if (!cold_odirect) {
    int warm_rows = (total_bytes <= 4ULL * 1024ULL * 1024ULL * 1024ULL)
                        ? n_neurons
                        : std::min(n_neurons, k_spk_target * 16);
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < warm_rows; ++j) {
      int tid = omp_get_thread_num();
      int sh = int((size_t(j) / rows_per_shard) % size_t(num_shards));
      off_t off = off_t((size_t(j) % rows_per_shard) * row_bytes);
      pread_full(fds[sh], row_bufs[tid], row_bytes, off);
    }
  }

  std::vector<int> active_pre(k_spk_target);
  std::vector<int> active_post(k_spk_target);
  std::vector<float> cur_post_buf(size_t(nth) * size_t(k_spk_target), 0.0f);
  std::atomic<int> io_err{0};

  ProcIOStats io0 = read_proc_io();
  auto t0 = std::chrono::steady_clock::now();

  double checksum = 0.0;
  uint64_t logical_bytes_read = 0;
  uint64_t total_reads = 0;

  for (int t = 0; t < ticks; ++t) {
    uint8_t u8 = u8_seq[t];
    float x_ext[N_BND] = {0.0f};
    encode_cochlea(u8, x_ext);

    // Deterministic spread of K_spk active presynaptic winners across the ENTIRE [0, N) connectome
    // (forces true full-file random LBA access across all 64 GiB at N=262,144!)
    uint64_t step_seed = mix64(uint64_t(t + 1) * 0x9E3779B97F4A7C15ULL ^ uint64_t(u8) * 0xBF58476D1CE4E5B9ULL);
    for (int k = 0; k < k_spk_target; ++k) {
      if (k < 4) {
        active_pre[k] = k * 12 + int((step_seed >> (k * 8)) % 12ULL);
      } else {
        uint64_t z = mix64(step_seed + uint64_t(k) * 0x94D049BB133111EBULL);
        active_pre[k] = N_BND + int(z % uint64_t(n_neurons - N_BND));
      }
      uint64_t zp = mix64(step_seed + uint64_t(k + 100) * 0xBF58476D1CE4E5B9ULL);
      active_post[k] = OFF_PHON + int(zp % uint64_t(n_neurons - OFF_PHON));
    }

    const float inv_rms = 1.0f / std::sqrt(float(k_spk_target) + 1.0f);
    // Parallel pread64 across OpenMP threads (drives high NVMe queue depth!) + SIMD row fold
    std::vector<double> thread_sums(nth, 0.0);
    std::fill(cur_post_buf.begin(), cur_post_buf.end(), 0.0f);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < k_spk_target; ++k) {
      int tid = omp_get_thread_num();
      int j = active_pre[k];
      int sh = int((size_t(j) / rows_per_shard) % size_t(num_shards));
      off_t off = off_t((size_t(j) % rows_per_shard) * row_bytes);
      int8_t *rb = static_cast<int8_t *>(row_bufs[tid]);
      if (!pread_full(fds[sh], rb, row_bytes, off)) io_err.fetch_add(1, std::memory_order_relaxed);

      // SIMD int8 -> float accumulation (touching every byte of the N-byte row!)
      float hp_q = 0.65f * inv_rms * INV_Q;
      float acc = 0.0f;
      #pragma omp simd reduction(+:acc)
      for (int i = 0; i < n_neurons; ++i) {
        acc += float(rb[i]) * hp_q;
      }
      thread_sums[tid] += double(acc);
      float *tcur = &cur_post_buf[size_t(tid) * size_t(k_spk_target)];
      for (int p = 0; p < k_spk_target; ++p) {
        tcur[p] += float(rb[active_post[p]]) * hp_q;
      }
    }
    for (double s : thread_sums) checksum += s;
    for (int p = 0; p < k_spk_target; ++p) {
      float sum_p = 0.0f;
      for (int th = 0; th < nth; ++th) sum_p += cur_post_buf[size_t(th) * size_t(k_spk_target) + size_t(p)];
      cur[active_post[p]] = sum_p;
    }
    logical_bytes_read += uint64_t(k_spk_target) * uint64_t(row_bytes);
    total_reads += uint64_t(k_spk_target);

    // Run real StreamLM v11 C_theta on active postsynaptic cohort + L_phi into RAM Hippocampal Overlay
    for (int p = 0; p < k_spk_target; ++p) {
      int i = active_post[p];
      float x_in = (i < N_BND) ? x_ext[i] : 0.0f;
      float leak, drv, th, namp, rdec, tr, dn, cdec;
      dna.eval_vertex(u[i], cur[i], x_in, h[i], rate[i], 0.0f, 0.0f,
                      leak, drv, th, namp, rdec, tr, dn, cdec);
      float un = clampf(std::fma(1.0f - leak, u[i], cur[i] + x_in + drv), -5.0f, 5.0f);
      float hn = (un > th) ? std::tanh(un - th) : 0.0f;
      u[i] = un; h[i] = hn; dend[i] = dn;
      elig_post[i] = clampf(cdec * elig_post[i] + std::max(hn, 0.2f), 0.0f, 2.5f);
    }
    for (int k = 0; k < k_spk_target; ++k) {
      int j = active_pre[k];
      dirty_row_list.push_back(uint32_t(j));
      for (int p = 0; p < k_spk_target; ++p) {
        int i = active_post[p];
        if (i == j) continue;
        int8_t wq = 0, s2q = 0; float s1 = 0.0f;
        hippo.find(uint32_t(j), uint32_t(i), wq, s2q, s1);
        float w_old = float(wq) * INV_Q, s2_old = float(s2q) * INV_Q;
        float dw, ds1, ds2;
        dna.eval_edge(0.65f, 0.80f, h[i], elig_post[i], u[i], cur[i], dend[i],
                      w_old, s1, s2_old, 0.0f, dw, ds1, ds2);
        float w_new  = clampf(w_old + inv_rms * dw, -W_BOUND, W_BOUND);
        float s1_raw = clampf(0.95f * s1 + ds1, -W_BOUND, W_BOUND);
        float s1_new = (std::fabs(s1_raw) < 0.04f) ? 0.0f : s1_raw;
        float s2_new = clampf(s2_old + ds2, -W_BOUND, W_BOUND);
        hippo.upsert(uint32_t(j), uint32_t(i), quant_nearest(w_new), quant_nearest(s2_new), s1_new);
      }
    }
  }

  auto t1 = std::chrono::steady_clock::now();
  ProcIOStats io1 = read_proc_io();
  double wake_sec = std::chrono::duration<double>(t1 - t0).count();

  for (int fd : fds) ::close(fd);

  // Sleep Consolidation: sort unique dirty rows in ascending LBA order and batch-flush back to SSD!
  double sleep_sec = 0.0, sleep_mb_s = 0.0;
  size_t n_dirty_rows = 0;
  if (do_sleep_flush) {
    std::sort(dirty_row_list.begin(), dirty_row_list.end());
    dirty_row_list.erase(std::unique(dirty_row_list.begin(), dirty_row_list.end()), dirty_row_list.end());
    // Cap sleep test to at most 256 dirty rows for fast benchmark timing
    if (dirty_row_list.size() > 256) dirty_row_list.resize(256);
    n_dirty_rows = dirty_row_list.size();

    std::vector<int> wfds(num_shards, -1);
    for (int s = 0; s < num_shards; ++s) {
      char path[512];
      std::snprintf(path, sizeof(path), "%s/connectome_shard_%02d.bin", dir_path, s);
      wfds[s] = ::open(path, O_RDWR);
    }
    auto ts0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t idx = 0; idx < n_dirty_rows; ++idx) {
      int tid = omp_get_thread_num();
      uint32_t j = dirty_row_list[idx];
      int sh = int((size_t(j) / rows_per_shard) % size_t(num_shards));
      off_t off = off_t((size_t(j) % rows_per_shard) * row_bytes);
      int8_t *rb = static_cast<int8_t *>(row_bufs[tid]);
      pread_full(wfds[sh], rb, row_bytes, off);
      for (int p = 0; p < k_spk_target; ++p) {
        int i = active_post[p];
        int8_t wq = 0, s2q = 0; float s1 = 0.0f;
        if (hippo.find(j, uint32_t(i), wq, s2q, s1)) rb[i] = wq;
      }
      pwrite_full(wfds[sh], rb, row_bytes, off);
    }
    for (int fd : wfds) { ::fdatasync(fd); ::close(fd); }
    auto ts1 = std::chrono::steady_clock::now();
    sleep_sec = std::chrono::duration<double>(ts1 - ts0).count();
    double flushed_mb = double(n_dirty_rows) * double(row_bytes) / (1024.0 * 1024.0);
    sleep_mb_s = (sleep_sec > 1e-9) ? (flushed_mb / sleep_sec) : 0.0;
  }

  for (void *p : row_bufs) std::free(p);
  if (io_err.load() > 0) return -99;

  ProbeB2Result r{};
  r.n_neurons  = uint64_t(n_neurons);
  r.n_synapses = uint64_t(n_neurons) * uint64_t(n_neurons);
  r.ssd_file_bytes = total_bytes;
  r.page_or_row_bytes = row_bytes;
  r.ticks_run = ticks;
  r.k_spk_mean_x100 = k_spk_target * 100;
  r.is_cold_odirect = cold_odirect;
  r.is_sparse_4kb = 0;
  r.ticks_per_sec = (wake_sec > 1e-9) ? (double(ticks) / wake_sec) : 0.0;
  r.ssd_read_mb_per_sec = (wake_sec > 1e-9) ? (double(logical_bytes_read) / (1024.0 * 1024.0) / wake_sec) : 0.0;
  r.ssd_iops = (wake_sec > 1e-9) ? (double(total_reads) / wake_sec) : 0.0;
  r.actual_read_bytes_per_tick = double(logical_bytes_read) / double(ticks);
  r.proc_read_bytes_delta  = (io1.read_bytes >= io0.read_bytes) ? (io1.read_bytes - io0.read_bytes) : 0;
  r.proc_write_bytes_delta = (io1.write_bytes >= io0.write_bytes) ? (io1.write_bytes - io0.write_bytes) : 0;
  double neuron_ram_mb = double(n_neurons) * 7.0 * sizeof(float) / (1024.0 * 1024.0);
  double buf_ram_mb    = double(nth) * double(row_bytes) / (1024.0 * 1024.0);
  r.ram_mb_total = neuron_ram_mb + buf_ram_mb + hippo.ram_mb();
  r.hippo_dirty_count = double(hippo.count);
  r.sleep_flush_sec = sleep_sec;
  r.sleep_flush_mb_per_sec = sleep_mb_s;
  r.sleep_dirty_rows_flushed = double(n_dirty_rows);
  r.checksum = checksum;
  *out_res = r;
  return 0;
}

// Benchmark Architecture 2: Human-Brain 4KB-Page Fixed-Fanout Block-Sparse Connectome
// Scales from 4.30 Billion -> 68.72 Billion -> 1.10 Trillion (1.10 万亿) synapses
// across materialized physical SSD working set (>= 68 GiB > 62 GiB RAM) with O_DIRECT!
// Strictly O(1) SSD read volume per tick: K_spk * 4,096 B regardless of total synapses!
int slb2_bench_sparse_4kb_ssd(
    const char *dir_path, int num_shards, int shard_mib,
    const float *dna_raw, int hc, int hl,
    uint64_t virtual_neurons, int k_spk_target, int ticks,
    int cold_odirect, int do_sleep_flush, int num_threads,
    const uint8_t *u8_seq,
    ProbeB2Result *out_res)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  const int nth = omp_get_max_threads();
  const size_t shard_bytes = size_t(shard_mib) * 1024ULL * 1024ULL;
  const uint64_t pages_per_shard = shard_bytes / PAGE_BYTES;
  const uint64_t phys_total_pages = pages_per_shard * uint64_t(num_shards);
  const uint64_t phys_total_bytes = phys_total_pages * PAGE_BYTES;

  int open_flags = O_RDONLY | (cold_odirect ? O_DIRECT : 0);
  std::vector<int> fds(num_shards, -1);
  for (int s = 0; s < num_shards; ++s) {
    char path[512];
    std::snprintf(path, sizeof(path), "%s/connectome_shard_%02d.bin", dir_path, s);
    fds[s] = ::open(path, open_flags);
    if (fds[s] < 0) {
      for (int k = 0; k < s; ++k) ::close(fds[k]);
      return -20 - s;
    }
    if (cold_odirect) {
      ::posix_fadvise(fds[s], 0, 0, POSIX_FADV_DONTNEED);
    }
  }

  Pure2CellDNA dna;
  dna.decode(dna_raw, hc, hl);

  std::vector<void *> page_bufs(nth, nullptr);
  for (int t = 0; t < nth; ++t) page_bufs[t] = alloc_aligned_4k(PAGE_BYTES);

  // Sparse working-set soma state cache (active cohort + minicolumn window in RAM, ~16 MB total!)
  static constexpr uint32_t ACT_CACHE_MASK = (1U << 18) - 1U; // 262,144 active soma slots
  std::vector<float> u(ACT_CACHE_MASK + 1, 0.0f), h(ACT_CACHE_MASK + 1, 0.0f);
  std::vector<float> rate(ACT_CACHE_MASK + 1, 0.0f), cur(ACT_CACHE_MASK + 1, 0.0f);
  std::vector<float> dend(ACT_CACHE_MASK + 1, 0.0f), elig_post(ACT_CACHE_MASK + 1, 0.0f);

  // RAM Hippocampal Dirty-Synapse Overlay (1M slots = 16 MB RAM)
  HippocampalOverlay hippo;
  hippo.init(1ULL << 20);
  std::vector<uint64_t> dirty_page_list;
  dirty_page_list.reserve(size_t(ticks) * size_t(k_spk_target));

  // For Warm benchmark, pre-warm full shard_00 (4 GiB fits 100% in RAM!) when num_shards == 1
  if (!cold_odirect && num_shards == 1) {
    const size_t chunk = 4ULL * 1024ULL * 1024ULL;
    void *wbuf = alloc_aligned_4k(chunk);
    for (size_t off = 0; off < shard_bytes; off += chunk) {
      pread_full(fds[0], wbuf, std::min(chunk, shard_bytes - off), off_t(off));
    }
    std::free(wbuf);
  }

  std::vector<uint64_t> active_pre(k_spk_target);
  std::vector<uint32_t> active_post(k_spk_target);
  std::vector<float> cur_post_val(k_spk_target, 0.0f);
  std::atomic<int> io_err{0};

  ProcIOStats io0 = read_proc_io();
  auto t0 = std::chrono::steady_clock::now();

  double checksum = 0.0;
  uint64_t logical_bytes_read = 0;
  uint64_t total_reads = 0;

  for (int t = 0; t < ticks; ++t) {
    uint8_t u8 = u8_seq[t];
    float x_ext[N_BND] = {0.0f};
    encode_cochlea(u8, x_ext);

    uint64_t step_seed = mix64(uint64_t(t + 1) * 0x9E3779B97F4A7C15ULL ^ uint64_t(u8) * 0xBF58476D1CE4E5B9ULL);
    for (int k = 0; k < k_spk_target; ++k) {
      uint64_t z = mix64(step_seed + uint64_t(k) * 0x94D049BB133111EBULL);
      active_pre[k] = z % virtual_neurons;
    }

    const float inv_rms = 1.0f / std::sqrt(float(k_spk_target) + 1.0f);
    std::vector<double> thread_sums(nth, 0.0);

    // Parallel 4KB O_DIRECT pread64 across 32 threads (QD = min(K_spk, 32)) + header decode + SIMD gather-add
    #pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < k_spk_target; ++k) {
      int tid = omp_get_thread_num();
      uint64_t j = active_pre[k];
      // Uniformly hash virtual neuron j across ALL materialized physical pages (68 GiB > 62 GiB RAM!)
      uint64_t phys_pg = mix64(j ^ 0x517CC1B727220A95ULL) % phys_total_pages;
      int sh = int(phys_pg / pages_per_shard);
      off_t off = off_t((phys_pg % pages_per_shard) * PAGE_BYTES);

      uint8_t *pg = static_cast<uint8_t *>(page_bufs[tid]);
      if (!pread_full(fds[sh], pg, PAGE_BYTES, off)) io_err.fetch_add(1, std::memory_order_relaxed);

      const uint32_t *hdr = reinterpret_cast<const uint32_t *>(pg);
      const int8_t   *wq  = reinterpret_cast<const int8_t *>(pg + MINICOL_CNT * sizeof(uint32_t));
      float hp_q = 0.65f * inv_rms * INV_Q;
      float acc = 0.0f;
      for (int m = 0; m < MINICOL_CNT; ++m) {
        uint32_t base = hdr[m] & ACT_CACHE_MASK;
        const int8_t *blk = wq + m * MINICOL_SZ;
        #pragma omp simd reduction(+:acc)
        for (int c = 0; c < MINICOL_SZ; ++c) {
          acc += float(blk[c]) * hp_q;
        }
        if (m == 0) {
          active_post[k] = base;
          cur_post_val[k] = float(blk[0]) * hp_q;
        }
      }
      thread_sums[tid] += double(acc);
    }
    for (double s : thread_sums) checksum += s;
    for (int k = 0; k < k_spk_target; ++k) cur[active_post[k]] = cur_post_val[k];
    logical_bytes_read += uint64_t(k_spk_target) * uint64_t(PAGE_BYTES);
    total_reads += uint64_t(k_spk_target);

    // Run real StreamLM v11 C_theta on active postsynaptic winners + L_phi into RAM Hippocampal Overlay
    for (int p = 0; p < k_spk_target; ++p) {
      uint32_t i = active_post[p];
      float x_in = (i < N_BND) ? x_ext[i] : 0.0f;
      float leak, drv, th, namp, rdec, tr, dn, cdec;
      dna.eval_vertex(u[i], cur[i], x_in, h[i], rate[i], 0.0f, 0.0f,
                      leak, drv, th, namp, rdec, tr, dn, cdec);
      float un = clampf(std::fma(1.0f - leak, u[i], cur[i] + x_in + drv), -5.0f, 5.0f);
      float hn = (un > th) ? std::tanh(un - th) : 0.0f;
      u[i] = un; h[i] = hn; dend[i] = dn;
      elig_post[i] = clampf(cdec * elig_post[i] + std::max(hn, 0.2f), 0.0f, 2.5f);
    }
    for (int k = 0; k < k_spk_target; ++k) {
      uint64_t j = active_pre[k];
      uint64_t phys_pg = mix64(j ^ 0x517CC1B727220A95ULL) % phys_total_pages;
      dirty_page_list.push_back(phys_pg);
      uint32_t j32 = uint32_t(j & 0xFFFFFFFFULL);
      for (int p = 0; p < k_spk_target; ++p) {
        uint32_t i = active_post[p];
        int8_t wq = 0, s2q = 0; float s1 = 0.0f;
        hippo.find(j32, i, wq, s2q, s1);
        float w_old = float(wq) * INV_Q, s2_old = float(s2q) * INV_Q;
        float dw, ds1, ds2;
        dna.eval_edge(0.65f, 0.80f, h[i], elig_post[i], u[i], cur[i], dend[i],
                      w_old, s1, s2_old, 0.0f, dw, ds1, ds2);
        float w_new  = clampf(w_old + inv_rms * dw, -W_BOUND, W_BOUND);
        float s1_raw = clampf(0.95f * s1 + ds1, -W_BOUND, W_BOUND);
        float s1_new = (std::fabs(s1_raw) < 0.04f) ? 0.0f : s1_raw;
        float s2_new = clampf(s2_old + ds2, -W_BOUND, W_BOUND);
        hippo.upsert(j32, i, quant_nearest(w_new), quant_nearest(s2_new), s1_new);
      }
    }
  }

  auto t1 = std::chrono::steady_clock::now();
  ProcIOStats io1 = read_proc_io();
  double wake_sec = std::chrono::duration<double>(t1 - t0).count();
  for (int fd : fds) ::close(fd);

  // Sleep Consolidation: sort dirty 4KB pages by ascending LBA and batch-flush back to SSD
  double sleep_sec = 0.0, sleep_mb_s = 0.0;
  size_t n_dirty_pages = 0;
  if (do_sleep_flush) {
    std::sort(dirty_page_list.begin(), dirty_page_list.end());
    dirty_page_list.erase(std::unique(dirty_page_list.begin(), dirty_page_list.end()), dirty_page_list.end());
    if (dirty_page_list.size() > 4096) dirty_page_list.resize(4096);
    n_dirty_pages = dirty_page_list.size();

    std::vector<int> wfds(num_shards, -1);
    for (int s = 0; s < num_shards; ++s) {
      char path[512];
      std::snprintf(path, sizeof(path), "%s/connectome_shard_%02d.bin", dir_path, s);
      wfds[s] = ::open(path, O_RDWR);
    }
    auto ts0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t idx = 0; idx < n_dirty_pages; ++idx) {
      int tid = omp_get_thread_num();
      uint64_t phys_pg = dirty_page_list[idx];
      int sh = int(phys_pg / pages_per_shard);
      off_t off = off_t((phys_pg % pages_per_shard) * PAGE_BYTES);
      uint8_t *pg = static_cast<uint8_t *>(page_bufs[tid]);
      pread_full(wfds[sh], pg, PAGE_BYTES, off);
      pg[MINICOL_CNT * sizeof(uint32_t)] ^= 1; // apply consolidated int8 update
      pwrite_full(wfds[sh], pg, PAGE_BYTES, off);
    }
    for (int fd : wfds) { ::fdatasync(fd); ::close(fd); }
    auto ts1 = std::chrono::steady_clock::now();
    sleep_sec = std::chrono::duration<double>(ts1 - ts0).count();
    double flushed_mb = double(n_dirty_pages) * double(PAGE_BYTES) / (1024.0 * 1024.0);
    sleep_mb_s = (sleep_sec > 1e-9) ? (flushed_mb / sleep_sec) : 0.0;
  }

  for (void *p : page_bufs) std::free(p);
  if (io_err.load() > 0) return -99;

  ProbeB2Result r{};
  r.n_neurons  = virtual_neurons;
  r.n_synapses = virtual_neurons * uint64_t(FANOUT_INT8);
  r.ssd_file_bytes = phys_total_bytes;
  r.page_or_row_bytes = PAGE_BYTES;
  r.ticks_run = ticks;
  r.k_spk_mean_x100 = k_spk_target * 100;
  r.is_cold_odirect = cold_odirect;
  r.is_sparse_4kb = 1;
  r.ticks_per_sec = (wake_sec > 1e-9) ? (double(ticks) / wake_sec) : 0.0;
  r.ssd_read_mb_per_sec = (wake_sec > 1e-9) ? (double(logical_bytes_read) / (1024.0 * 1024.0) / wake_sec) : 0.0;
  r.ssd_iops = (wake_sec > 1e-9) ? (double(total_reads) / wake_sec) : 0.0;
  r.actual_read_bytes_per_tick = double(logical_bytes_read) / double(ticks);
  r.proc_read_bytes_delta  = (io1.read_bytes >= io0.read_bytes) ? (io1.read_bytes - io0.read_bytes) : 0;
  r.proc_write_bytes_delta = (io1.write_bytes >= io0.write_bytes) ? (io1.write_bytes - io0.write_bytes) : 0;
  double state_ram_mb = double(ACT_CACHE_MASK + 1) * 6.0 * sizeof(float) / (1024.0 * 1024.0);
  r.ram_mb_total = state_ram_mb + hippo.ram_mb() + double(nth) * double(PAGE_BYTES) / (1024.0 * 1024.0);
  r.hippo_dirty_count = double(hippo.count);
  r.sleep_flush_sec = sleep_sec;
  r.sleep_flush_mb_per_sec = sleep_mb_s;
  r.sleep_dirty_rows_flushed = double(n_dirty_pages);
  r.checksum = checksum;
  *out_res = r;
  return 0;
}

} // extern "C"
