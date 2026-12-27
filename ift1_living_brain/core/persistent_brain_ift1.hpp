#pragma once
// ============================================================================
// Starship IFT-1 — Persistent Growing int8 + 4KB-Page NVMe/mmap Living Brain
//
// Physics Constitution (Zero Crutches, Zero Global N_hid Threshold Scaling):
//   1. Exact StreamLM v12 Pure-2-Cell DNA (1,984 B at H=16: C_theta + L_phi ONLY).
//   2. Zero reads of N_hid in cortical threshold: replaced 100% by local PV+
//      somatic shunting homeostasis (a_pv = sum_{i>=64} hn/(hn+0.02),
//      dg_inh = clamp(0.06 * log((a_pv + 0.5) / 12.5), -0.12, 0.35),
//      g_inh in [0, 8], th_eff = th * (0.90 + g_inh)).
//   3. Unified synaptic current cur[i] with Complete Activity-muP 1/sqrt(e_pre+1)
//      and embryonic sensory projections on BOTH [0..47] & [56..59] (0.65*N(0,1), s2=1.0).
//   4. Frey & Morris (1997) synapse-local S1_ij tag (0.965 decay, 0.04 cutoff)
//      and fast calcium ca_dec in (0, 0.90), birth ca_dec = 0.45.
//   5. Two persistent connectome engines:
//      - DenseLivingBrainIFT1: FP32 / int8_nearest up to N=16,384 (268.4M syn)
//        with native v12 mitosis AND clean `surplus_mitosis_on` (+16 zero-shock
//        cortical minicolumn awakening on E >= E_cap reproduction surplus).
//      - NVMeSparseBrainIFT1: 4KB-page fixed-fanout (3,968 int8 syn/neuron,
//        block 0 anchored at [0..64) for motor/glottis access + multiscale
//        cortical blocks) persistent mmap(MAP_SHARED) brain at N=262,144
//        (1.04 Billion synapses = exact 1.0 GiB on NVMe) with real online
//        L_phi plasticity and dynamic growth.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace ift1 {

static constexpr int N_COCH   = 48;
static constexpr int OFF_PHON = 48;
static constexpr int N_PHON   = 8;
static constexpr int OFF_SPK  = 56;
static constexpr int N_SPK    = 4;
static constexpr int OFF_PROP = 60;
static constexpr int N_PROP   = 3;
static constexpr int IDX_GLOT = 63;
static constexpr int N_BND    = 64;

static constexpr int C_IN  = 8;
static constexpr int C_OUT = 8;
static constexpr int L_IN  = 12;
static constexpr int L_OUT = 3;
static constexpr int MAX_H = 64;

static constexpr float Q_MAX   = 127.0f;
static constexpr float W_BOUND = 4.0f;
static constexpr float Q_SCALE = Q_MAX / W_BOUND;  // 31.75f
static constexpr float INV_Q   = W_BOUND / Q_MAX;  // 0.031496063f

static constexpr int MODE_FP32         = 0;
static constexpr int MODE_INT8_NEAREST = 1;

// 4KB Page Fixed-Fanout constants for 1B-synapse NVMe/mmap brain
static constexpr size_t NVME_PAGE_BYTES   = 4096;
static constexpr int    NVME_BLOCK_CNT    = 32;    // 32 * 4 B = 128 B header
static constexpr int    NVME_BLOCK_SZ     = 124;   // 32 * 124 = 3,968 int8 syn/page (+128 B = 4,096 B)
static constexpr int    NVME_FANOUT       = NVME_BLOCK_CNT * NVME_BLOCK_SZ; // 3,968

static inline float clampf(float x, float lo, float hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
static inline float absf(float x) { return x < 0.0f ? -x : x; }
static inline float tanhf_c(float x) { return std::tanh(clampf(x, -16.0f, 16.0f)); }
static inline float sigf_c(float x) {
  float xc = clampf(x, -16.0f, 16.0f);
  return 1.0f / (1.0f + std::exp(-xc));
}
static inline float siluf_c(float z) { return z * sigf_c(z); }
static inline float softplusf_c(float x) {
  if (x > 16.0f) return x;
  if (x < -16.0f) return std::exp(x);
  return std::log1p(std::exp(x));
}

#if defined(__AVX512F__)
// High-precision AVX-512 expf approximation (< 2e-7 relative error on [-16, 16])
static inline __m512 fast_exp512_ps(__m512 x) {
  const __m512 lo = _mm512_set1_ps(-88.0f);
  const __m512 hi = _mm512_set1_ps(88.0f);
  x = _mm512_max_ps(lo, _mm512_min_ps(hi, x));
  const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
  const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
  const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
  __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(fx, ln2_hi, x);
  r = _mm512_fnmadd_ps(fx, ln2_lo, r);
  __m512 p = _mm512_set1_ps(1.9875691500e-4f);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
  p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
  __m512i ki = _mm512_cvtps_epi32(fx);
  ki = _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23);
  return _mm512_mul_ps(p, _mm512_castsi512_ps(ki));
}

static inline __m512 fast_silu512_ps(__m512 z) {
  const __m512 neg_z = _mm512_max_ps(_mm512_set1_ps(-16.0f), _mm512_min_ps(_mm512_set1_ps(16.0f), _mm512_sub_ps(_mm512_setzero_ps(), z)));
  __m512 e = fast_exp512_ps(neg_z);
  return _mm512_div_ps(z, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
}

// Fast scalar expf (< 2e-7 relative error) + exact-range tanh without glibc call overhead
static inline float fast_expf_scalar(float x) {
  if (x < -88.0f) x = -88.0f;
  if (x > 88.0f) x = 88.0f;
  float fx = std::floor(x * 1.44269504088896341f + 0.5f);
  float r = std::fma(-fx, 0.693359375f, x);
  r = std::fma(-fx, -2.12194440e-4f, r);
  float p = 1.9875691500e-4f;
  p = std::fma(p, r, 1.3981999507e-3f);
  p = std::fma(p, r, 8.3334519073e-3f);
  p = std::fma(p, r, 4.1665795894e-2f);
  p = std::fma(p, r, 1.6666665459e-1f);
  p = std::fma(p, r, 5.0000001201e-1f);
  p = std::fma(p, r * r, r + 1.0f);
  int32_t ki = (int32_t(fx) + 127) << 23;
  float pow2;
  std::memcpy(&pow2, &ki, sizeof(float));
  return p * pow2;
}

static inline float fast_tanhf_c(float x) {
  if (x >= 9.0f) return 1.0f;
  if (x <= -9.0f) return -1.0f;
  float e2 = fast_expf_scalar(-2.0f * absf(x));
  float t = (1.0f - e2) / (1.0f + e2);
  return x < 0.0f ? -t : t;
}
#else
static inline float fast_tanhf_c(float x) { return tanhf_c(x); }
#endif

static inline uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline uint64_t stream_seed(uint64_t base_seed, int stream_idx) {
  return mix64(base_seed ^ (uint64_t(stream_idx + 1) * 0x9e3779b97f4a7c15ULL));
}

static inline float hash_normal(uint64_t k1, uint64_t k2) {
  uint64_t a = mix64(k1 ^ (k2 * 0x9e3779b97f4a7c15ULL));
  uint64_t b = mix64(a + 0x9e3779b97f4a7c15ULL);
  float u1 = float(a >> 40) * float(1.0 / 16777216.0);
  float u2 = float(b >> 40) * float(1.0 / 16777216.0);
  if (u1 < 1e-6f) u1 = 1e-6f;
  return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
}

static inline bool is_plastic_post(int i) {
  return (i >= OFF_PHON) && !(i >= OFF_SPK && i < IDX_GLOT);
}

static inline bool is_sensory_pre(int j) {
  return (j < N_COCH) || (j >= OFF_SPK && j < OFF_SPK + N_SPK);
}

static inline void encode_cochlea(uint8_t u8, float *x_coch48) {
  for (int c = 0; c < N_COCH; ++c) x_coch48[c] = 0.0f;
  if (u8 == 0) return;
  uint64_t h = mix64(uint64_t(u8) * 0x9e3779b97f4a7c15ULL ^ 0x517cc1b727220a95ULL);
  for (int b = 0; b < 4; ++b) {
    uint64_t hb = mix64(h + uint64_t(b) * 0xbf58476d1ce4e5b9ULL);
    int idx = b * 12 + int(hb % 12ULL);
    x_coch48[idx] = 1.0f;
  }
}

static inline int action_index_of_byte(uint8_t u8) {
  switch (u8) {
    case 64: return 0; // '@'
    case 35: return 1; // '#'
    case 36: return 2; // '$'
    case 37: return 3; // '%'
    case 38: return 4; // '&'
    case 42: return 5; // '*'
    case 43: return 6; // '+'
    case 61: return 7; // '='
    default: return -1;
  }
}

static inline int8_t quant_nearest(float v) {
  float c = clampf(v, -W_BOUND, W_BOUND) * Q_SCALE;
  int q = int(std::lrintf(c));
  if (q > 127) q = 127;
  if (q < -127) q = -127;
  return int8_t(q);
}

struct Pure2CellDNAv12 {
  int H_c = 16;
  int H_l = 16;
  alignas(64) float c_w1[MAX_H * C_IN];
  alignas(64) float c_w2[C_OUT * MAX_H];
  alignas(64) float l_w1[MAX_H * L_IN];
  alignas(64) float l_w2[L_OUT * MAX_H];
  alignas(64) float c_w1_T[C_IN][16];
  alignas(64) float l_w1_T[L_IN][16];
  std::vector<float> raw_copy;

  void decode(const float *raw, int hc, int hl) {
    H_c = hc;
    H_l = hl;
    int total = hc * (C_IN + C_OUT) + hl * (L_IN + L_OUT);
    raw_copy.assign(raw, raw + total);
    int off = 0;
    for (int i = 0; i < H_c * C_IN; ++i)  c_w1[i] = raw[off++];
    for (int i = 0; i < C_OUT * H_c; ++i) c_w2[i] = raw[off++];
    for (int i = 0; i < H_l * L_IN; ++i)  l_w1[i] = raw[off++];
    for (int i = 0; i < L_OUT * H_l; ++i) l_w2[i] = raw[off++];
    if (H_c == 16) {
      for (int j = 0; j < C_IN; ++j)
        for (int h = 0; h < 16; ++h) c_w1_T[j][h] = c_w1[h * C_IN + j];
    }
    if (H_l == 16) {
      for (int j = 0; j < L_IN; ++j)
        for (int h = 0; h < 16; ++h) l_w1_T[j][h] = l_w1[h * L_IN + j];
    }
  }

  inline void eval_vertex(
      float u_i, float cur_i, float x_in_i, float h_prev_i,
      float rate_i, float blood_dE, float blood_E,
      float &leak_o, float &drive_o, float &th_o,
      float &noise_o, float &rdec_o, float &trophic_o, float &dend_o, float &cadec_o) const {
    float o[C_OUT];
#if defined(__AVX512F__)
    if (H_c == 16) {
      __m512 z = _mm512_load_ps(c_w1_T[7]);
      z = _mm512_fmadd_ps(_mm512_load_ps(c_w1_T[0]), _mm512_set1_ps(u_i), z);
      z = _mm512_fmadd_ps(_mm512_load_ps(c_w1_T[1]), _mm512_set1_ps(cur_i), z);
      z = _mm512_fmadd_ps(_mm512_load_ps(c_w1_T[2]), _mm512_set1_ps(x_in_i), z);
      z = _mm512_fmadd_ps(_mm512_load_ps(c_w1_T[3]), _mm512_set1_ps(h_prev_i), z);
      z = _mm512_fmadd_ps(_mm512_load_ps(c_w1_T[4]), _mm512_set1_ps(rate_i), z);
      z = _mm512_fmadd_ps(_mm512_load_ps(c_w1_T[5]), _mm512_set1_ps(blood_dE), z);
      z = _mm512_fmadd_ps(_mm512_load_ps(c_w1_T[6]), _mm512_set1_ps(blood_E), z);
      __m512 a = fast_silu512_ps(z);
      for (int q = 0; q < C_OUT; ++q) {
        o[q] = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_load_ps(&c_w2[q * 16]), a));
      }
    } else
#endif
    {
      float x[C_IN] = {u_i, cur_i, x_in_i, h_prev_i, rate_i, blood_dE, blood_E, 1.0f};
      for (int q = 0; q < C_OUT; ++q) o[q] = 0.0f;
      for (int h = 0; h < H_c; ++h) {
        const float *wh = &c_w1[h * C_IN];
        float z = 0.0f;
        for (int j = 0; j < C_IN; ++j) z = std::fma(wh[j], x[j], z);
        float a = siluf_c(z);
        for (int q = 0; q < C_OUT; ++q) o[q] = std::fma(c_w2[q * H_c + h], a, o[q]);
      }
    }
    leak_o    = sigf_c(o[0]);
    drive_o   = o[1];
    th_o      = softplusf_c(o[2]);
    noise_o   = 0.08f * sigf_c(o[3]);
    rdec_o    = sigf_c(o[4]);
    trophic_o = o[5];
    dend_o    = tanhf_c(o[6]);
    cadec_o   = 0.90f * sigf_c(o[7]);
  }

  inline void eval_edge(
      float h_pre, float elig_pre, float h_post, float elig_post,
      float u_post, float cur_post, float dend_post,
      float w_ij, float s1_ij, float s2_ij, float blood_dE,
      float &dw_o, float &ds1_o, float &ds2_o) const {
    float ep_scale    = fast_tanhf_c(2.5f * elig_pre);
    float coact_gate  = ep_scale * fast_tanhf_c(2.5f * elig_post);
    float tag_gate    = (s1_ij != 0.0f) ? fast_tanhf_c(2.5f * absf(s1_ij)) : 0.0f;
    float active_gate = clampf(coact_gate + tag_gate, 0.0f, 1.0f);

    float o[L_OUT];
#if defined(__AVX512F__)
    if (H_l == 16) {
      __m512 zr = _mm512_load_ps(l_w1_T[11]);
      if (w_ij != 0.0f)  zr = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[7]), _mm512_set1_ps(w_ij), zr);
      if (s1_ij != 0.0f) zr = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[8]), _mm512_set1_ps(s1_ij), zr);
      if (s2_ij != 0.0f) zr = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[9]), _mm512_set1_ps(s2_ij), zr);
      __m512 z = zr;
      if (h_pre != 0.0f) z = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[0]), _mm512_set1_ps(h_pre), z);
      if (elig_pre != 0.0f) {
        z = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[1]), _mm512_set1_ps(elig_pre), z);
        if (h_post != 0.0f) z = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[2]), _mm512_set1_ps(ep_scale * h_post), z);
        z = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[3]), _mm512_set1_ps(ep_scale * elig_post), z);
        z = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[4]), _mm512_set1_ps(ep_scale * u_post), z);
        z = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[5]), _mm512_set1_ps(ep_scale * cur_post), z);
        z = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[6]), _mm512_set1_ps(ep_scale * dend_post), z);
      }
      if (blood_dE != 0.0f) z = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[10]), _mm512_set1_ps(blood_dE), z);
      __m512 da = _mm512_sub_ps(fast_silu512_ps(z), fast_silu512_ps(zr));
      o[0] = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_load_ps(&l_w2[0]), da));
      o[1] = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_load_ps(&l_w2[16]), da));
      o[2] = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_load_ps(&l_w2[32]), da));
    } else
#endif
    {
      float x[L_IN] = {
        h_pre, elig_pre,
        ep_scale * h_post, ep_scale * elig_post,
        ep_scale * u_post, ep_scale * cur_post, ep_scale * dend_post,
        w_ij, s1_ij, s2_ij, blood_dE, 1.0f
      };
      o[0] = o[1] = o[2] = 0.0f;
      for (int h = 0; h < H_l; ++h) {
        const float *wh = &l_w1[h * L_IN];
        float zr = std::fma(wh[7], w_ij, std::fma(wh[8], s1_ij, std::fma(wh[9], s2_ij, wh[11])));
        float z = zr;
        for (int j = 0; j < 7; ++j) z = std::fma(wh[j], x[j], z);
        z = std::fma(wh[10], blood_dE, z);
        float da = siluf_c(z) - siluf_c(zr);
        for (int q = 0; q < L_OUT; ++q) o[q] = std::fma(l_w2[q * H_l + h], da, o[q]);
      }
    }
    dw_o  = active_gate * 4.0f * fast_tanhf_c(o[0]);
    ds1_o = coact_gate  * 1.2f * fast_tanhf_c(o[1]);
    ds2_o = active_gate * 0.8f * fast_tanhf_c(o[2]);
  }

#if defined(__AVX512F__)
  inline void compute_z_post_unit(
      float h_post, float elig_post, float u_post, float cur_post, float dend_post,
      float *dst16) const {
    __m512 zp = _mm512_mul_ps(_mm512_load_ps(l_w1_T[4]), _mm512_set1_ps(u_post));
    if (h_post != 0.0f)    zp = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[2]), _mm512_set1_ps(h_post), zp);
    if (elig_post != 0.0f) zp = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[3]), _mm512_set1_ps(elig_post), zp);
    if (cur_post != 0.0f)  zp = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[5]), _mm512_set1_ps(cur_post), zp);
    zp = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[6]), _mm512_set1_ps(dend_post), zp);
    _mm512_storeu_ps(dst16, zp);
  }

  inline void eval_edge_phaseA_avx512(
      float ep_scale, float post_tanh_i, __m512 z_pre_j, const float *z_post_i16,
      float w_ij, float s1_ij, float s2_ij,
      float &dw_o, float &ds1_o, float &ds2_o) const {
    float coact_gate  = ep_scale * post_tanh_i;
    float tag_gate    = (s1_ij != 0.0f) ? fast_tanhf_c(2.5f * absf(s1_ij)) : 0.0f;
    float active_gate = clampf(coact_gate + tag_gate, 0.0f, 1.0f);

    __m512 zr = _mm512_load_ps(l_w1_T[11]);
    if (w_ij != 0.0f)  zr = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[7]), _mm512_set1_ps(w_ij), zr);
    if (s1_ij != 0.0f) zr = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[8]), _mm512_set1_ps(s1_ij), zr);
    if (s2_ij != 0.0f) zr = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[9]), _mm512_set1_ps(s2_ij), zr);
    __m512 z = _mm512_add_ps(zr, z_pre_j);
    z = _mm512_fmadd_ps(_mm512_loadu_ps(z_post_i16), _mm512_set1_ps(ep_scale), z);
    __m512 da = _mm512_sub_ps(fast_silu512_ps(z), fast_silu512_ps(zr));
    float o0 = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_load_ps(&l_w2[0]), da));
    float o2 = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_load_ps(&l_w2[32]), da));
    dw_o  = active_gate * 4.0f * fast_tanhf_c(o0);
    ds2_o = active_gate * 0.8f * fast_tanhf_c(o2);
    if (coact_gate != 0.0f) {
      float o1 = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_load_ps(&l_w2[16]), da));
      ds1_o = coact_gate * 1.2f * fast_tanhf_c(o1);
    } else {
      ds1_o = 0.0f;
    }
  }

  inline void eval_edge_phaseB_avx512(
      __m512 z_blood, float w_ij, float s1_ij, float s2_ij,
      float &dw_o, float &ds2_o) const {
    float tag_gate = fast_tanhf_c(2.5f * absf(s1_ij));
    __m512 zr = _mm512_load_ps(l_w1_T[11]);
    if (w_ij != 0.0f)  zr = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[7]), _mm512_set1_ps(w_ij), zr);
    zr = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[8]), _mm512_set1_ps(s1_ij), zr);
    if (s2_ij != 0.0f) zr = _mm512_fmadd_ps(_mm512_load_ps(l_w1_T[9]), _mm512_set1_ps(s2_ij), zr);
    __m512 z = _mm512_add_ps(zr, z_blood);
    __m512 da = _mm512_sub_ps(fast_silu512_ps(z), fast_silu512_ps(zr));
    float o0 = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_load_ps(&l_w2[0]), da));
    float o2 = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_load_ps(&l_w2[32]), da));
    dw_o  = tag_gate * 4.0f * fast_tanhf_c(o0);
    ds2_o = tag_gate * 0.8f * fast_tanhf_c(o2);
  }
#endif
};

struct EnergyConfigV12 {
  float E_init;
  float E_cap;
  float E_export;
  float E_food;
  float E_toxin;
  float C_basal;
  float C_speak_ATP;
  float speak_th;
  float c_hid_maint;
  float c_spike_atp;
  float c_vesicle_atp;
  float mitosis_cost;
  float apoptosis_th;

  static inline EnergyConfigV12 stage_cfg(int stage, float ramp = 1.0f) {
    EnergyConfigV12 cfg = {
      100.0f, 300.0f, 140.0f, 26.0f, 22.0f, 0.052f, 0.22f, 0.32f,
      0.012f, 0.040f, 0.025f, 4.0f, -2.5f
    };
    float r = clampf(ramp, 0.0f, 1.0f);
    if (stage <= 1) {
      cfg.E_food        = 38.0f - 2.0f * r;
      cfg.E_toxin       = 6.5f * std::pow(12.0f / 6.5f, r);
      cfg.C_speak_ATP   = 0.08f + 0.14f * r;
      cfg.c_hid_maint   = 0.005f + 0.007f * r;
      cfg.c_spike_atp   = 0.018f + 0.022f * r;
      cfg.c_vesicle_atp = 0.012f + 0.013f * r;
    } else if (stage == 4) {
      cfg.E_cap       = 480.0f;
      cfg.E_food      = 24.0f;
      cfg.E_toxin     = 6.0f * std::pow(30.0f / 6.0f, r);
      cfg.C_speak_ATP = 0.12f + 0.10f * r;
    } else {
      cfg.E_food      = 28.0f;
      cfg.E_toxin     = 6.0f * std::pow(22.0f / 6.0f, r);
      cfg.C_speak_ATP = 0.12f + 0.10f * r;
    }
    return cfg;
  }
};

struct S1Entry {
  int32_t col;
  float   val;
};

struct FastStateSnapshot {
  int n_awake = 0;
  float g_inh = 0.0f;
  uint64_t tick = 0;
  std::vector<float> u, h, h_prev, elig, elig_post, ca_dec, cur, rate, trophic, dend;
};

struct StepTelemetry {
  double brain_atp = 0.0;
  int n_awake = 0;
  int n_hid = 0;
  int n_hid_firing = 0;
  int mitosis_ev = 0;
  int apoptosis_ev = 0;
  float max_trophic = -1e9f;
  long long edges_eval = 0;
  long long sub_half_lsb = 0;
};

struct ConnectomeStats {
  double w_sat_127_pct = 0.0;       // % of awake plastic synapses with |w_q| == 127 (or |w| >= 3.984)
  double w_nonzero_pct = 0.0;       // % of awake plastic synapses with w != 0
  double s2_consol_pct = 0.0;       // % of awake plastic cortical-target/motor synapses with |s2| >= 1.0
  double s2_sat_127_pct = 0.0;      // % of awake plastic synapses with |s2_q| == 127
  double mean_abs_w = 0.0;
  double mean_abs_s2 = 0.0;
  double s1_active_count = 0.0;
};

// ============================================================================
// Engine A: DenseLivingBrainIFT1 (FP32 or int8_nearest, up to N=16,384)
// Exact StreamLM v12 physics (Zero-N_hid PV+ homeostasis) + Surplus Mitosis
// ============================================================================
struct DenseLivingBrainIFT1 {
  int N_max = 0;
  int mode = MODE_INT8_NEAREST;
  int n_awake = 0;
  float g_inh = 0.0f;
  uint64_t tick = 0;
  uint64_t birth_seed = 0;
  Pure2CellDNAv12 dna;
  EnergyConfigV12 ecfg;

  std::vector<float>  W_f, S2_f;
  std::vector<int8_t> W_q, S2_q;

  std::vector<std::vector<S1Entry>> s1_rows;
  std::vector<int> s1_active_rows;
  std::vector<uint8_t> s1_row_flag;

  std::vector<float> u, h, h_prev, elig, elig_post, ca_dec, cur, rate, trophic, dend;
  std::vector<float> post_elig_tanh;
  std::vector<float> z_post_unit; // [N_max * 16] hoisted postsynaptic L_phi projection
  std::vector<uint64_t> uid;
  std::vector<uint8_t> alive;
  std::vector<int> active_idx;
  std::vector<int> spk_idx, elig_pre_idx, post_elig_idx;
  std::vector<int> row_touch_mark;
  std::vector<int> work_rows_buf;
  std::vector<std::vector<S1Entry>> thread_next_s1;
  int mark_epoch = 1;

  static inline float birth_weight_formula(int i, int j, uint64_t uid_i, uint64_t uid_j) {
    if (i == j || i < N_BND) return 0.0f;
    if (is_sensory_pre(j)) return 0.65f * hash_normal(uid_i, uid_j);
    return 0.0f;
  }
  static inline float birth_s2_formula(int i, int j) {
    return (i >= N_BND && is_sensory_pre(j) && i != j) ? 1.0f : 0.0f;
  }

  void rebuild_active_list() {
    active_idx.clear();
    for (int i = 0; i < N_max; ++i) {
      if (alive[i]) active_idx.push_back(i);
    }
    n_awake = int(active_idx.size());
  }

  inline float read_w(int j, int i) const {
    size_t idx = size_t(j) * size_t(N_max) + size_t(i);
    return (mode == MODE_FP32) ? W_f[idx] : (float(W_q[idx]) * INV_Q);
  }
  inline float read_s2(int j, int i) const {
    size_t idx = size_t(j) * size_t(N_max) + size_t(i);
    return (mode == MODE_FP32) ? S2_f[idx] : (float(S2_q[idx]) * INV_Q);
  }
  inline void write_ws2(int j, int i, float w_new, float s2_new) {
    size_t idx = size_t(j) * size_t(N_max) + size_t(i);
    if (mode == MODE_FP32) {
      W_f[idx]  = w_new;
      S2_f[idx] = s2_new;
    } else {
      W_q[idx]  = quant_nearest(w_new);
      S2_q[idx] = quant_nearest(s2_new);
    }
  }

  void init_birth(int n_max, int n_init_hid, int quant_mode,
                  const float *dna_raw, int hc, int hl,
                  uint64_t seed, EnergyConfigV12 cfg) {
    N_max = n_max;
    mode = quant_mode;
    dna.decode(dna_raw, hc, hl);
    ecfg = cfg;
    tick = 0;
    g_inh = 0.0f;
    birth_seed = seed ? seed : 0x123456789abcdef1ULL;

    int n_init = std::min(N_max, N_BND + n_init_hid);
    size_t nn = size_t(N_max) * size_t(N_max);
    if (mode == MODE_FP32) {
      W_q.clear(); W_q.shrink_to_fit();
      S2_q.clear(); S2_q.shrink_to_fit();
      W_f.assign(nn, 0.0f);
      S2_f.assign(nn, 0.0f);
    } else {
      W_f.clear(); W_f.shrink_to_fit();
      S2_f.clear(); S2_f.shrink_to_fit();
      W_q.assign(nn, int8_t(0));
      S2_q.assign(nn, int8_t(0));
    }

    s1_rows.assign(N_max, {});
    s1_active_rows.clear();
    s1_row_flag.assign(N_max, 0);

    u.assign(N_max, 0.0f);
    h.assign(N_max, 0.0f);
    h_prev.assign(N_max, 0.0f);
    elig.assign(N_max, 0.0f);
    elig_post.assign(N_max, 0.0f);
    ca_dec.assign(N_max, 0.45f);
    cur.assign(N_max, 0.0f);
    rate.assign(N_max, 0.0f);
    trophic.assign(N_max, 0.0f);
    dend.assign(N_max, 0.0f);
    post_elig_tanh.assign(N_max, 0.0f);
    z_post_unit.assign(size_t(N_max) * 16ULL, 0.0f);
    uid.resize(N_max);
    alive.assign(N_max, 0);
    for (int i = 0; i < N_max; ++i) {
      alive[i] = (i < n_init) ? 1 : 0;
      uid[i] = mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    }
    active_idx.reserve(N_max);
    spk_idx.reserve(N_max);
    elig_pre_idx.reserve(N_max);
    post_elig_idx.reserve(N_max);
    row_touch_mark.assign(N_max, 0);
    work_rows_buf.reserve(N_max);
    thread_next_s1.assign(size_t(std::max(1, omp_get_max_threads())), {});
    mark_epoch = 1;

    rebuild_active_list();

    // Embryonic sensory receptive fields: [0..47] AND [56..59] -> [64..n_init)
    #pragma omp parallel for schedule(static) if (n_init >= 1024)
    for (int j = 0; j < N_BND; ++j) {
      if (!is_sensory_pre(j)) continue;
      for (int i = N_BND; i < n_init; ++i) {
        float w0 = birth_weight_formula(i, j, uid[i], uid[j]);
        float s2 = birth_s2_formula(i, j);
        write_ws2(j, i, w0, s2);
      }
    }
  }

  // Surplus Mitosis: wake up +count dormant cortical minicolumn neurons with
  // ZERO outgoing weights (0.00e+00 motor shock) and fresh embryonic sensory RFs.
  int awaken_surplus_minicolumn(int count) {
    int woke = 0;
    for (int k = N_BND; k < N_max && woke < count; ++k) {
      if (alive[k]) continue;
      alive[k] = 1;
      u[k] = h[k] = h_prev[k] = elig[k] = elig_post[k] = 0.0f;
      cur[k] = rate[k] = trophic[k] = dend[k] = 0.0f;
      ca_dec[k] = 0.45f;
      // Zero outgoing row k -> all (0.00e+00 motor shock!)
      if (mode == MODE_FP32) {
        std::memset(&W_f[size_t(k) * N_max], 0, size_t(N_max) * sizeof(float));
        std::memset(&S2_f[size_t(k) * N_max], 0, size_t(N_max) * sizeof(float));
      } else {
        std::memset(&W_q[size_t(k) * N_max], 0, size_t(N_max));
        std::memset(&S2_q[size_t(k) * N_max], 0, size_t(N_max));
      }
      // Embryonic incoming sensory receptive fields [0..47] & [56..59] -> k
      for (int j = 0; j < N_BND; ++j) {
        if (!is_sensory_pre(j)) continue;
        float w0 = birth_weight_formula(k, j, uid[k], uid[j]);
        float s2 = birth_s2_formula(k, j);
        write_ws2(j, k, w0, s2);
      }
      woke++;
    }
    if (woke > 0) rebuild_active_list();
    return woke;
  }

  FastStateSnapshot take_fast_snapshot() const {
    FastStateSnapshot s;
    s.n_awake = n_awake;
    s.g_inh = g_inh;
    s.tick = tick;
    s.u.assign(u.begin(), u.begin() + N_max);
    s.h.assign(h.begin(), h.begin() + N_max);
    s.h_prev.assign(h_prev.begin(), h_prev.begin() + N_max);
    s.elig.assign(elig.begin(), elig.begin() + N_max);
    s.elig_post.assign(elig_post.begin(), elig_post.begin() + N_max);
    s.ca_dec.assign(ca_dec.begin(), ca_dec.begin() + N_max);
    s.cur.assign(cur.begin(), cur.begin() + N_max);
    s.rate.assign(rate.begin(), rate.begin() + N_max);
    s.trophic.assign(trophic.begin(), trophic.begin() + N_max);
    s.dend.assign(dend.begin(), dend.begin() + N_max);
    return s;
  }

  void restore_fast_snapshot(const FastStateSnapshot &s) {
    g_inh = s.g_inh;
    tick = s.tick;
    u = s.u; h = s.h; h_prev = s.h_prev;
    elig = s.elig; elig_post = s.elig_post; ca_dec = s.ca_dec;
    cur = s.cur; rate = s.rate; trophic = s.trophic; dend = s.dend;
  }

  void reset_fast_activity_for_probe() {
    std::fill(u.begin(), u.end(), 0.0f);
    std::fill(h.begin(), h.end(), 0.0f);
    std::fill(h_prev.begin(), h_prev.end(), 0.0f);
    std::fill(elig.begin(), elig.end(), 0.0f);
    std::fill(elig_post.begin(), elig_post.end(), 0.0f);
    std::fill(cur.begin(), cur.end(), 0.0f);
    std::fill(rate.begin(), rate.end(), 0.0f);
    std::fill(dend.begin(), dend.end(), 0.0f);
    // Keep g_inh (homeostatic set-point learned during life!) and W/S2 intact!
  }

  StepTelemetry step(
      const float *x_ext, float blood_dE, float blood_E, float raw_E,
      bool plasticity_on = true, bool native_mitosis_on = false) {
    StepTelemetry info{};
    const bool is_contiguous = (n_awake == N_max) || (n_awake > 0 && active_idx[n_awake - 1] == n_awake - 1);

    // 1. Shift h -> h_prev, fast presynaptic calcium elig[j]
    spk_idx.clear();
    elig_pre_idx.clear();
    float e_pre = 0.0f;
    float e_elig_pre = 0.0f;
    const int scan_lim = is_contiguous ? n_awake : N_max;
    for (int j = 0; j < scan_lim; ++j) {
      float hp = h[j];
      h_prev[j] = hp;
      if (hp != 0.0f) {
        spk_idx.push_back(j);
        e_pre = std::fma(hp, hp, e_pre);
      }
      float el = clampf(std::fma(ca_dec[j], elig[j], hp), 0.0f, 2.5f);
      if (el < 0.04f || !alive[j]) el = 0.0f;
      elig[j] = el;
      if (el != 0.0f) {
        elig_pre_idx.push_back(j);
        e_elig_pre = std::fma(el, el, e_elig_pre);
      }
    }
    const float inv_rms = 1.0f / std::sqrt(e_pre + 1.0f);

    // 2. Unified Fast AMPA Synaptic Current across ALL presynaptic nodes j
    const int n_spk = int(spk_idx.size());
    if (is_contiguous) {
      std::memset(cur.data(), 0, size_t(n_awake) * sizeof(float));
      if (n_spk > 0) {
        if (n_awake >= 2048 && n_spk >= 4) {
          #pragma omp parallel for schedule(static)
          for (int blk = 0; blk < n_awake; blk += 256) {
            int i_end = std::min(blk + 256, n_awake);
            float *c_ptr = cur.data();
            for (int k = 0; k < n_spk; ++k) {
              int j = spk_idx[k];
              float hp = h_prev[j];
              if (mode == MODE_FP32) {
                const float *wj = &W_f[size_t(j) * N_max];
                #pragma omp simd
                for (int i = blk; i < i_end; ++i) c_ptr[i] = std::fma(wj[i], hp, c_ptr[i]);
              } else {
                const int8_t *wj = &W_q[size_t(j) * N_max];
                float hp_q = hp * INV_Q;
                #pragma omp simd
                for (int i = blk; i < i_end; ++i) c_ptr[i] += float(wj[i]) * hp_q;
              }
            }
            #pragma omp simd
            for (int i = blk; i < i_end; ++i) c_ptr[i] *= inv_rms;
          }
        } else {
          float *c_ptr = cur.data();
          for (int k = 0; k < n_spk; ++k) {
            int j = spk_idx[k];
            float hp = h_prev[j];
            if (mode == MODE_FP32) {
              const float *wj = &W_f[size_t(j) * N_max];
              #pragma omp simd
              for (int i = 0; i < n_awake; ++i) c_ptr[i] = std::fma(wj[i], hp, c_ptr[i]);
            } else {
              const int8_t *wj = &W_q[size_t(j) * N_max];
              float hp_q = hp * INV_Q;
              #pragma omp simd
              for (int i = 0; i < n_awake; ++i) c_ptr[i] += float(wj[i]) * hp_q;
            }
          }
          #pragma omp simd
          for (int i = 0; i < n_awake; ++i) c_ptr[i] *= inv_rms;
        }
      }
    } else {
      for (int ai = 0; ai < n_awake; ++ai) cur[active_idx[ai]] = 0.0f;
      for (int k = 0; k < n_spk; ++k) {
        int j = spk_idx[k];
        float hp = h_prev[j];
        if (mode == MODE_FP32) {
          const float *wj = &W_f[size_t(j) * N_max];
          for (int ai = 0; ai < n_awake; ++ai) {
            int i = active_idx[ai];
            cur[i] = std::fma(wj[i], hp, cur[i]);
          }
        } else {
          const int8_t *wj = &W_q[size_t(j) * N_max];
          float hp_q = hp * INV_Q;
          for (int ai = 0; ai < n_awake; ++ai) {
            int i = active_idx[ai];
            cur[i] += float(wj[i]) * hp_q;
          }
        }
      }
      for (int ai = 0; ai < n_awake; ++ai) cur[active_idx[ai]] *= inv_rms;
    }

    // 3. Homogeneous Soma C_theta with EXACT v12 Local PV+ Somatic Shunting Homeostasis
    const float pv_mult = 0.90f + g_inh;
    double spike_sum = 0.0;
    double a_pv = 0.0;
    int n_hid = 0, n_hid_fire = 0;
    float max_tr = -1e9f;
    post_elig_idx.clear();

    if (is_contiguous && n_awake >= 1024) {
      n_hid = std::max(0, n_awake - N_BND);
      #pragma omp parallel for reduction(+:spike_sum,a_pv,n_hid_fire) reduction(max:max_tr) schedule(static)
      for (int i = 0; i < n_awake; ++i) {
        bool is_cort = (i >= N_BND);
        float x_in = is_cort ? 0.0f : x_ext[i];
        float u_old = u[i];
        float leak, drv, th, namp, rdec, tr, dn, cdec;
        dna.eval_vertex(u_old, cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                        leak, drv, th, namp, rdec, tr, dn, cdec);
        float eps = hash_normal(uid[i], tick + 1ULL);
        float un = clampf(std::fma(1.0f - leak, u_old, cur[i] + x_in + std::fma(namp, eps, drv)), -5.0f, 5.0f);
        float th_eff = is_cort ? (th * pv_mult) : th;
        float hn = (un > th_eff) ? tanhf_c(un - th_eff) : 0.0f;

        float th_ca = th_eff * sigf_c(-2.0f * dn);
        float post_ca = (un > th_ca) ? tanhf_c(un - th_ca) : 0.0f;
        float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, 2.5f);
        if (ep < 0.04f) ep = 0.0f;

        u[i]         = un;
        h[i]         = hn;
        elig_post[i] = ep;
        ca_dec[i]    = cdec;
        rate[i]      = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
        trophic[i]   = tr;
        dend[i]      = dn;
        if (tr > max_tr) max_tr = tr;
        if (hn != 0.0f) {
          spike_sum += double(absf(hn));
          if (is_cort) {
            n_hid_fire++;
            a_pv += double(hn / (hn + 0.02f));
          }
        }
      }
      for (int i = OFF_PHON; i < n_awake; ++i) {
        if (elig_post[i] != 0.0f && is_plastic_post(i)) post_elig_idx.push_back(i);
      }
    } else {
      for (int ai = 0; ai < n_awake; ++ai) {
        int i = active_idx[ai];
        bool is_cort = (i >= N_BND);
        if (is_cort) n_hid++;
        float x_in = is_cort ? 0.0f : x_ext[i];
        float u_old = u[i];
        float leak, drv, th, namp, rdec, tr, dn, cdec;
        dna.eval_vertex(u_old, cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                        leak, drv, th, namp, rdec, tr, dn, cdec);
        float eps = hash_normal(uid[i], tick + 1ULL);
        float un = clampf(std::fma(1.0f - leak, u_old, cur[i] + x_in + std::fma(namp, eps, drv)), -5.0f, 5.0f);
        float th_eff = is_cort ? (th * pv_mult) : th;
        float hn = (un > th_eff) ? tanhf_c(un - th_eff) : 0.0f;

        float th_ca = th_eff * sigf_c(-2.0f * dn);
        float post_ca = (un > th_ca) ? tanhf_c(un - th_ca) : 0.0f;
        float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, 2.5f);
        if (ep < 0.04f) ep = 0.0f;

        u[i]         = un;
        h[i]         = hn;
        elig_post[i] = ep;
        ca_dec[i]    = cdec;
        rate[i]      = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
        trophic[i]   = tr;
        dend[i]      = dn;
        if (tr > max_tr) max_tr = tr;
        if (hn != 0.0f) {
          spike_sum += double(absf(hn));
          if (is_cort) {
            n_hid_fire++;
            a_pv += double(hn / (hn + 0.02f));
          }
        }
        if (ep != 0.0f && is_plastic_post(i)) post_elig_idx.push_back(i);
      }
    }
    if (e_pre > 0.0f) {
      float dg_inh = clampf(0.06f * std::log((float(a_pv) + 0.5f) / 12.5f), -0.12f, 0.35f);
      g_inh = clampf(g_inh + dg_inh, 0.0f, 8.0f);
    }
    info.n_hid_firing = n_hid_fire;
    info.max_trophic  = max_tr;

    // 4. Synapse-Local Frey & Morris S1_ij Tagging & Capture Plasticity (exact coact || tagged)
    long long edges_eval = 0;
    long long sub_half = 0;
    if (plasticity_on) {
      const float mup_dw_scale = 1.0f / std::sqrt(e_elig_pre + 1.0f);
      const float half_lsb = 0.5f * INV_Q;

      work_rows_buf.clear();
      int ep_mark = ++mark_epoch;
      if (ep_mark > 1000000000) {
        std::fill(row_touch_mark.begin(), row_touch_mark.end(), 0);
        ep_mark = mark_epoch = 1;
      }
      for (int j : elig_pre_idx) {
        row_touch_mark[j] = ep_mark;
        work_rows_buf.push_back(j);
      }
      for (int j : s1_active_rows) {
        if (row_touch_mark[j] != ep_mark) {
          row_touch_mark[j] = ep_mark;
          work_rows_buf.push_back(j);
        }
      }

      const int n_work = int(work_rows_buf.size());
      const int n_post = int(post_elig_idx.size());
      if (int(thread_next_s1.size()) < omp_get_max_threads()) {
        thread_next_s1.resize(size_t(omp_get_max_threads()));
      }

#if defined(__AVX512F__)
      const bool use_avx512_fast = (dna.H_l == 16);
      if (use_avx512_fast && !elig_pre_idx.empty()) {
        #pragma omp parallel for schedule(static) if (n_awake >= 1024)
        for (int i = 0; i < n_awake; ++i) {
          if (!alive[i] || !is_plastic_post(i)) continue;
          post_elig_tanh[i] = (elig_post[i] != 0.0f) ? fast_tanhf_c(2.5f * elig_post[i]) : 0.0f;
          dna.compute_z_post_unit(h[i], elig_post[i], u[i], cur[i], dend[i], &z_post_unit[size_t(i) * 16ULL]);
        }
      }
      const __m512 z_blood_v = use_avx512_fast
          ? _mm512_mul_ps(_mm512_load_ps(dna.l_w1_T[10]), _mm512_set1_ps(blood_dE))
          : _mm512_setzero_ps();
#endif

      #pragma omp parallel for reduction(+:edges_eval,sub_half) schedule(dynamic, 4) if (n_awake >= 1024 && n_work >= 16)
      for (int wi = 0; wi < n_work; ++wi) {
        int tid = omp_get_thread_num();
        int j = work_rows_buf[wi];
        float ej = elig[j];
        float hp = h_prev[j];
        auto &s1r = s1_rows[j];
        const size_t na = s1r.size();

#if defined(__AVX512F__)
        // Fast in-place Phase B (ej == 0 && hp == 0): pure S1 tag decay + 3-factor blood_dE capture!
        if (use_avx512_fast && ej == 0.0f && hp == 0.0f) {
          size_t wp = 0;
          for (size_t a = 0; a < na; ++a) {
            int i = s1r[a].col;
            if (i == j || !alive[i]) continue;
            float s1_old = s1r[a].val;
            float w_old  = read_w(j, i);
            float s2_old = read_s2(j, i);
            float dw, ds2;
            dna.eval_edge_phaseB_avx512(z_blood_v, w_old, s1_old, s2_old, dw, ds2);
            float delta_w = mup_dw_scale * dw;
            if (absf(delta_w) > 1e-9f && absf(delta_w) < half_lsb) sub_half++;
            float w_new  = clampf(w_old + delta_w, -W_BOUND, W_BOUND);
            float s1_raw = clampf(0.965f * s1_old, -W_BOUND, W_BOUND);
            float s1_new = (absf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
            float s2_new = clampf(s2_old + ds2, -W_BOUND, W_BOUND);
            write_ws2(j, i, w_new, s2_new);
            edges_eval++;
            if (s1_new != 0.0f) s1r[wp++] = {i, s1_new};
          }
          s1r.resize(wp);
          continue;
        }
#endif

        auto &next_s1 = thread_next_s1[size_t(tid)];
        next_s1.clear();
        size_t a = 0;
        int b = 0;
        const bool has_pre = (ej != 0.0f);

#if defined(__AVX512F__)
        const float ep_scale_j = use_avx512_fast ? fast_tanhf_c(2.5f * ej) : 0.0f;
        __m512 z_pre_j = z_blood_v;
        if (use_avx512_fast) {
          if (hp != 0.0f) z_pre_j = _mm512_fmadd_ps(_mm512_load_ps(dna.l_w1_T[0]), _mm512_set1_ps(hp), z_pre_j);
          if (ej != 0.0f) z_pre_j = _mm512_fmadd_ps(_mm512_load_ps(dna.l_w1_T[1]), _mm512_set1_ps(ej), z_pre_j);
        }
#endif

        while (a < na || (has_pre && b < n_post)) {
          int i = -1;
          float s1_old = 0.0f;
          if (a < na && (!has_pre || b >= n_post || s1r[a].col < post_elig_idx[b])) {
            i = s1r[a].col;
            s1_old = s1r[a].val;
            a++;
          } else if (a < na && has_pre && b < n_post && s1r[a].col == post_elig_idx[b]) {
            i = s1r[a].col;
            s1_old = s1r[a].val;
            a++;
            b++;
          } else {
            i = post_elig_idx[b++];
            s1_old = 0.0f;
          }
          if (i == j || !alive[i]) continue;

          float w_old  = read_w(j, i);
          float s2_old = read_s2(j, i);
          float dw, ds1, ds2;
#if defined(__AVX512F__)
          if (use_avx512_fast) {
            dna.eval_edge_phaseA_avx512(
                ep_scale_j, post_elig_tanh[i], z_pre_j, &z_post_unit[size_t(i) * 16ULL],
                w_old, s1_old, s2_old, dw, ds1, ds2);
          } else
#endif
          {
            dna.eval_edge(hp, ej, h[i], elig_post[i], u[i], cur[i], dend[i],
                          w_old, s1_old, s2_old, blood_dE, dw, ds1, ds2);
          }
          float delta_w = mup_dw_scale * dw;
          if (absf(delta_w) > 1e-9f && absf(delta_w) < half_lsb) sub_half++;
          float w_new  = clampf(w_old + delta_w, -W_BOUND, W_BOUND);
          float s1_raw = clampf(std::fma(0.965f, s1_old, ds1), -W_BOUND, W_BOUND);
          float s1_new = (absf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
          float s2_new = clampf(s2_old + ds2, -W_BOUND, W_BOUND);
          write_ws2(j, i, w_new, s2_new);
          edges_eval++;
          if (s1_new != 0.0f) next_s1.push_back({i, s1_new});
        }
        s1r.assign(next_s1.begin(), next_s1.end());
      }

      for (int j : work_rows_buf) {
        bool non_empty = !s1_rows[j].empty();
        if (non_empty && !s1_row_flag[j]) {
          s1_row_flag[j] = 1;
          s1_active_rows.push_back(j);
        } else if (!non_empty && s1_row_flag[j]) {
          s1_row_flag[j] = 0;
        }
      }
      if (s1_active_rows.size() > 64) {
        size_t wp = 0;
        for (size_t k = 0; k < s1_active_rows.size(); ++k) {
          int j = s1_active_rows[k];
          if (s1_row_flag[j]) s1_active_rows[wp++] = j;
        }
        s1_active_rows.resize(wp);
      }
    }
    info.edges_eval = edges_eval;
    info.sub_half_lsb = sub_half;

    // 5. Native v12 Self-Growing Dormant Cell Pool (trophic > 0.5)
    float mit_paid = 0.0f;
    if (native_mitosis_on) {
      int best_p = -1;
      float best_tr = 0.5f;
      for (int ai = 0; ai < n_awake; ++ai) {
        int i = active_idx[ai];
        if (trophic[i] > best_tr || (trophic[i] == best_tr && best_p >= 0 && uid[i] > uid[best_p])) {
          best_tr = trophic[i];
          best_p = i;
        }
      }
      int dorm_k = -1;
      bool list_dirty = false;
      const int pool_cap = std::max(16, N_max - N_BND);
      const float eff_mitosis_cost = ecfg.mitosis_cost / float(pool_cap);
      if (best_p >= 0 && raw_E >= eff_mitosis_cost) {
        for (int k = N_BND; k < N_max; ++k) {
          if (!alive[k] && (dorm_k < 0 || uid[k] > uid[dorm_k])) dorm_k = k;
        }
        if (dorm_k >= 0) {
          alive[dorm_k] = 1;
          u[dorm_k] = h[dorm_k] = h_prev[dorm_k] = elig[dorm_k] = elig_post[dorm_k] = 0.0f;
          cur[dorm_k] = rate[dorm_k] = trophic[dorm_k] = dend[dorm_k] = 0.0f;
          ca_dec[dorm_k] = 0.45f;
          uid[dorm_k] = mix64(uid[best_p] ^ ((tick + 1ULL) * 0x9e3779b97f4a7c15ULL));
          s1_rows[dorm_k].clear();
          s1_row_flag[dorm_k] = 0;
          for (int m = 0; m < N_max; ++m) {
            write_ws2(dorm_k, m, 0.0f, 0.0f);
            float s2_in = birth_s2_formula(dorm_k, m);
            float w_in = 0.0f;
            if (alive[m] && m != dorm_k) {
              float jit = is_sensory_pre(m) ? (0.15f * hash_normal(uid[dorm_k], uid[m])) : 0.0f;
              w_in = 0.5f * read_w(m, best_p) + jit;
            }
            write_ws2(m, dorm_k, w_in, s2_in);
          }
          info.mitosis_ev = 1;
          mit_paid = eff_mitosis_cost;
          n_hid++;
          list_dirty = true;
        }
      }

      if (tick >= 64ULL) {
        for (int ai = 0; ai < n_awake; ++ai) {
          int i = active_idx[ai];
          if (i < N_BND || i == dorm_k) continue;
          if (h[i] == 0.0f && rate[i] < 1e-3f && trophic[i] < ecfg.apoptosis_th) {
            alive[i] = 0;
            u[i] = h[i] = h_prev[i] = elig[i] = elig_post[i] = cur[i] = rate[i] = trophic[i] = dend[i] = 0.0f;
            s1_rows[i].clear();
            s1_row_flag[i] = 0;
            for (int m = 0; m < N_max; ++m) {
              write_ws2(i, m, 0.0f, 0.0f);
              write_ws2(m, i, 0.0f, 0.0f);
            }
            info.apoptosis_ev++;
            n_hid--;
            list_dirty = true;
          }
        }
      }
      if (list_dirty) rebuild_active_list();
    }

    info.n_awake = n_awake;
    info.n_hid   = n_hid;
    const double hid_frac  = double(n_hid) / double(std::max(1, N_max - N_BND));
    const double mean_spk  = spike_sum / double(std::max(1, n_awake));
    const double fire_frac = double(n_spk) / double(std::max(1, n_awake));
    info.brain_atp = double(ecfg.c_hid_maint) * hid_frac
                   + double(ecfg.c_spike_atp) * mean_spk
                   + double(ecfg.c_vesicle_atp) * fire_frac
                   + double(mit_paid);
    tick++;
    return info;
  }

  ConnectomeStats measure_stats() const {
    ConnectomeStats st{};
    long long tot = 0, w_sat = 0, w_nz = 0, s2_con = 0, s2_sat = 0;
    double sum_w = 0.0, sum_s2 = 0.0;
    // Measure over all awake rows j and awake plastic postsynaptic columns i
    #pragma omp parallel for reduction(+:tot,w_sat,w_nz,s2_con,s2_sat,sum_w,sum_s2) schedule(static) if (n_awake >= 1024)
    for (int aj = 0; aj < n_awake; ++aj) {
      int j = active_idx[aj];
      size_t row = size_t(j) * size_t(N_max);
      for (int ai = 0; ai < n_awake; ++ai) {
        int i = active_idx[ai];
        if (i == j || !is_plastic_post(i)) continue;
        tot++;
        if (mode == MODE_INT8_NEAREST) {
          int wq = int(W_q[row + i]);
          int sq = int(S2_q[row + i]);
          int aw = wq < 0 ? -wq : wq;
          int as = sq < 0 ? -sq : sq;
          if (aw == 127) w_sat++;
          if (aw > 0) w_nz++;
          if (as >= 32) s2_con++;   // |s2| >= 1.0 (32 * 4/127 = 1.008)
          if (as == 127) s2_sat++;
          sum_w  += double(aw) * INV_Q;
          sum_s2 += double(as) * INV_Q;
        } else {
          float aw = absf(W_f[row + i]);
          float as = absf(S2_f[row + i]);
          if (aw >= 3.984f) w_sat++;
          if (aw > 1e-6f) w_nz++;
          if (as >= 1.0f) s2_con++;
          if (as >= 3.984f) s2_sat++;
          sum_w  += double(aw);
          sum_s2 += double(as);
        }
      }
    }
    if (tot > 0) {
      st.w_sat_127_pct  = 100.0 * double(w_sat) / double(tot);
      st.w_nonzero_pct  = 100.0 * double(w_nz) / double(tot);
      st.s2_consol_pct  = 100.0 * double(s2_con) / double(tot);
      st.s2_sat_127_pct = 100.0 * double(s2_sat) / double(tot);
      st.mean_abs_w     = sum_w / double(tot);
      st.mean_abs_s2    = sum_s2 / double(tot);
    }
    size_t s1c = 0;
    for (int j : s1_active_rows) s1c += s1_rows[j].size();
    st.s1_active_count = double(s1c);
    return st;
  }

  bool save_checkpoint(const char *path) const {
    FILE *f = std::fopen(path, "wb");
    if (!f) return false;
    uint32_t hdr[8] = {
      0x49465431U, // "IFT1"
      1U,          // version
      uint32_t(N_max),
      uint32_t(n_awake),
      uint32_t(mode),
      uint32_t(dna.H_c),
      uint32_t(dna.H_l),
      uint32_t(dna.raw_copy.size())
    };
    std::fwrite(hdr, sizeof(uint32_t), 8, f);
    std::fwrite(&tick, sizeof(uint64_t), 1, f);
    std::fwrite(&birth_seed, sizeof(uint64_t), 1, f);
    std::fwrite(&g_inh, sizeof(float), 1, f);
    std::fwrite(dna.raw_copy.data(), sizeof(float), dna.raw_copy.size(), f);
    std::fwrite(alive.data(), 1, N_max, f);
    std::fwrite(uid.data(), sizeof(uint64_t), N_max, f);
    std::fwrite(u.data(), sizeof(float), N_max, f);
    std::fwrite(h.data(), sizeof(float), N_max, f);
    std::fwrite(h_prev.data(), sizeof(float), N_max, f);
    std::fwrite(elig.data(), sizeof(float), N_max, f);
    std::fwrite(elig_post.data(), sizeof(float), N_max, f);
    std::fwrite(ca_dec.data(), sizeof(float), N_max, f);
    std::fwrite(cur.data(), sizeof(float), N_max, f);
    std::fwrite(rate.data(), sizeof(float), N_max, f);
    std::fwrite(trophic.data(), sizeof(float), N_max, f);
    std::fwrite(dend.data(), sizeof(float), N_max, f);
    // Save active submatrix [0..n_awake) x [0..n_awake) if contiguous, else full N_max x N_max
    size_t nn = size_t(N_max) * size_t(N_max);
    if (mode == MODE_FP32) {
      std::fwrite(W_f.data(), sizeof(float), nn, f);
      std::fwrite(S2_f.data(), sizeof(float), nn, f);
    } else {
      std::fwrite(W_q.data(), sizeof(int8_t), nn, f);
      std::fwrite(S2_q.data(), sizeof(int8_t), nn, f);
    }
    std::fclose(f);
    return true;
  }
};

// ============================================================================
// Engine B: NVMeSparseBrainIFT1 — 4KB-Page Fixed-Fanout Persistent NVMe/mmap Brain
//   N_total = 262,144 neurons * 4,096 B/page = 1,073,741,824 B = exact 1.0 GiB
//   3,968 int8 synapses/neuron = 1,040,187,392 synapses (1.04 Billion synapses!)
//   Block 0 anchored at [0..124) (guaranteed motor [48..55] + glottis [63] access)
//   Blocks 1..31: multiscale local + long-range cortical minicolumns across [124..N_total)
//   Real online L_phi plasticity writes directly to mmap(MAP_SHARED) 4KB pages!
// ============================================================================
struct alignas(4096) NVMeNeuronPage {
  uint32_t target_base[NVME_BLOCK_CNT]; // 128 B
  int8_t   w_q[NVME_FANOUT];            // 3,968 B -> exact 4,096 B!
};
static_assert(sizeof(NVMeNeuronPage) == 4096, "NVMeNeuronPage must be exact 4096 bytes");

struct SparseSlotState {
  uint16_t slot;
  int8_t   s2_q;
  int8_t   pad;
  float    s1;
};

struct NVMeSparseBrainIFT1 {
  int N_total = 262144;
  int n_awake = 256;
  float g_inh = 0.0f;
  uint64_t tick = 0;
  uint64_t birth_seed = 0;
  Pure2CellDNAv12 dna;
  EnergyConfigV12 ecfg;

  int fd = -1;
  size_t mmap_bytes = 0;
  NVMeNeuronPage *pages = nullptr; // mmap(MAP_SHARED) directly on NVMe!

  // Per-row sparse (S1, S2) overlay for touched/tagged slots only
  std::vector<std::vector<SparseSlotState>> row_states;
  std::vector<int> s1_active_rows;
  std::vector<uint8_t> s1_row_flag;

  // Per-neuron fast state vectors in RAM (~10 MB at N=262,144)
  std::vector<float> u, h, h_prev, elig, elig_post, ca_dec, cur, rate, trophic, dend;
  std::vector<float> post_elig_tanh;
  std::vector<float> z_post_unit; // [N_max * 16] hoisted postsynaptic L_phi projection
  std::vector<uint64_t> uid;
  std::vector<int> spk_idx, elig_pre_idx, post_elig_idx;
  std::vector<int> row_touch_mark;
  std::vector<int> work_rows_buf;
  std::vector<std::vector<SparseSlotState>> thread_next_st;
  int mark_epoch = 1;

  ~NVMeSparseBrainIFT1() { close_mmap(); }

  void close_mmap() {
    if (pages && pages != MAP_FAILED) {
      ::msync(pages, mmap_bytes, MS_SYNC);
      ::munmap(pages, mmap_bytes);
      pages = nullptr;
    }
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }

  static inline uint32_t align_minicol(uint32_t raw, uint32_t lo, uint32_t hi_excl) {
    uint32_t max_base = (hi_excl > NVME_BLOCK_SZ) ? (hi_excl - NVME_BLOCK_SZ) : lo;
    if (max_base <= lo) return lo;
    uint32_t span = max_base - lo;
    uint32_t b = lo + (raw % (span + 1));
    return b;
  }

  bool init_or_create(const char *nvme_path, int n_total, int n_init_hid,
                      const float *dna_raw, int hc, int hl,
                      uint64_t seed, EnergyConfigV12 cfg) {
    close_mmap();
    N_total = n_total;
    n_awake = std::min(N_total, N_BND + n_init_hid);
    dna.decode(dna_raw, hc, hl);
    ecfg = cfg;
    tick = 0;
    g_inh = 0.0f;
    birth_seed = seed ? seed : 0x123456789abcdef1ULL;

    mmap_bytes = size_t(N_total) * NVME_PAGE_BYTES;
    fd = ::open(nvme_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) return false;
    if (::ftruncate(fd, off_t(mmap_bytes)) != 0) {
      ::close(fd); fd = -1; return false;
    }
    void *ptr = ::mmap(nullptr, mmap_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
      ::close(fd); fd = -1; return false;
    }
    pages = static_cast<NVMeNeuronPage *>(ptr);

    u.assign(N_total, 0.0f);
    h.assign(N_total, 0.0f);
    h_prev.assign(N_total, 0.0f);
    elig.assign(N_total, 0.0f);
    elig_post.assign(N_total, 0.0f);
    ca_dec.assign(N_total, 0.45f);
    cur.assign(N_total, 0.0f);
    rate.assign(N_total, 0.0f);
    trophic.assign(N_total, 0.0f);
    dend.assign(N_total, 0.0f);
    uid.resize(N_total);
    for (int i = 0; i < N_total; ++i) {
      uid[i] = mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    }

    row_states.assign(N_total, {});
    s1_active_rows.clear();
    s1_row_flag.assign(N_total, 0);
    spk_idx.reserve(4096);
    elig_pre_idx.reserve(4096);
    post_elig_idx.reserve(4096);
    row_touch_mark.assign(N_total, 0);
    work_rows_buf.reserve(4096);
    thread_next_st.assign(size_t(std::max(1, omp_get_max_threads())), {});
    mark_epoch = 1;

    // Initialize all 262,144 4KB pages in parallel directly on NVMe mmap!
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < N_total; ++j) {
      NVMeNeuronPage &pg = pages[j];
      std::memset(pg.w_q, 0, NVME_FANOUT);

      // Block 0 ALWAYS anchored at 0 ([0..124)) -> guarantees direct access to motor [48..55] & glottis [63]!
      pg.target_base[0] = 0;

      if (is_sensory_pre(j)) {
        // Multiscale sensory hair-cell projections spanning early infant cortex through 262,144 adult cortex!
        // Blocks 0..15 cover [0..2,048) densely so infant cortex gets rich sensory tuning,
        // Blocks 16..23 span [2,048..16,384), Blocks 24..27 span [16,384..65,536), Blocks 28..31 span [65,536..N_total)
        for (int m = 1; m < NVME_BLOCK_CNT; ++m) {
          uint64_t z = mix64(uid[j] ^ (uint64_t(m) * 0xbf58476d1ce4e5b9ULL));
          if (m < 16) {
            pg.target_base[m] = uint32_t(m * NVME_BLOCK_SZ);
          } else if (m < 24) {
            pg.target_base[m] = align_minicol(uint32_t(z), 2048, std::min<uint32_t>(16384, N_total));
          } else if (m < 28) {
            pg.target_base[m] = align_minicol(uint32_t(z), 16384, std::min<uint32_t>(65536, N_total));
          } else {
            pg.target_base[m] = align_minicol(uint32_t(z), 65536, uint32_t(N_total));
          }
        }
        // Populate embryonic sensory receptive fields 0.65 * N(0,1) for all cortical targets i >= 64
        for (int m = 0; m < NVME_BLOCK_CNT; ++m) {
          uint32_t base = pg.target_base[m];
          for (int c = 0; c < NVME_BLOCK_SZ; ++c) {
            int i = int(base) + c;
            if (i >= N_BND && i < N_total && i != j) {
              float w0 = 0.65f * hash_normal(uid[i], uid[j]);
              pg.w_q[m * NVME_BLOCK_SZ + c] = quant_nearest(w0);
            }
          }
        }
      } else {
        // Cortical / boundary neuron j:
        //   Block 0: [0..124) (motor/glottis access)
        //   Blocks 1..15: local cortical neighborhood around j
        //   Blocks 16..23: early/mesoscale cortical hub [124..8192)
        //   Blocks 24..31: long-range cortical columns across [8192..N_total)
        int local_blk = (j >= 124) ? ((j - 124) / NVME_BLOCK_SZ) : 0;
        for (int m = 1; m < NVME_BLOCK_CNT; ++m) {
          uint64_t z = mix64(uid[j] ^ (uint64_t(m) * 0x94d049bb133111ebULL));
          if (m <= 15) {
            int off_blk = (m - 8);
            int blk = std::max(0, local_blk + off_blk);
            uint32_t base = 124U + uint32_t(blk) * uint32_t(NVME_BLOCK_SZ);
            if (base + NVME_BLOCK_SZ > uint32_t(N_total)) base = uint32_t(N_total - NVME_BLOCK_SZ);
            pg.target_base[m] = base;
          } else if (m < 24) {
            pg.target_base[m] = align_minicol(uint32_t(z), 124, std::min<uint32_t>(8192, N_total));
          } else {
            pg.target_base[m] = align_minicol(uint32_t(z), 8192, uint32_t(N_total));
          }
        }
      }
    }
    ::msync(pages, mmap_bytes, MS_SYNC);
    return true;
  }

  int awaken_surplus_minicolumn(int count) {
    int prev = n_awake;
    n_awake = std::min(N_total, n_awake + count);
    // Zero-shock: newly awakened cortical rows already have w_q = 0 on disk!
    for (int k = prev; k < n_awake; ++k) {
      u[k] = h[k] = h_prev[k] = elig[k] = elig_post[k] = 0.0f;
      cur[k] = rate[k] = trophic[k] = dend[k] = 0.0f;
      ca_dec[k] = 0.45f;
    }
    return n_awake - prev;
  }

  FastStateSnapshot take_fast_snapshot() const {
    FastStateSnapshot s;
    s.n_awake = n_awake;
    s.g_inh = g_inh;
    s.tick = tick;
    s.u.assign(u.begin(), u.begin() + n_awake);
    s.h.assign(h.begin(), h.begin() + n_awake);
    s.h_prev.assign(h_prev.begin(), h_prev.begin() + n_awake);
    s.elig.assign(elig.begin(), elig.begin() + n_awake);
    s.elig_post.assign(elig_post.begin(), elig_post.begin() + n_awake);
    s.ca_dec.assign(ca_dec.begin(), ca_dec.begin() + n_awake);
    s.cur.assign(cur.begin(), cur.begin() + n_awake);
    s.rate.assign(rate.begin(), rate.begin() + n_awake);
    s.trophic.assign(trophic.begin(), trophic.begin() + n_awake);
    s.dend.assign(dend.begin(), dend.begin() + n_awake);
    return s;
  }

  void restore_fast_snapshot(const FastStateSnapshot &s) {
    g_inh = s.g_inh;
    tick = s.tick;
    int m = std::min(n_awake, int(s.u.size()));
    std::copy_n(s.u.begin(), m, u.begin());
    std::copy_n(s.h.begin(), m, h.begin());
    std::copy_n(s.h_prev.begin(), m, h_prev.begin());
    std::copy_n(s.elig.begin(), m, elig.begin());
    std::copy_n(s.elig_post.begin(), m, elig_post.begin());
    std::copy_n(s.ca_dec.begin(), m, ca_dec.begin());
    std::copy_n(s.cur.begin(), m, cur.begin());
    std::copy_n(s.rate.begin(), m, rate.begin());
    std::copy_n(s.trophic.begin(), m, trophic.begin());
    std::copy_n(s.dend.begin(), m, dend.begin());
  }

  void reset_fast_activity_for_probe() {
    std::fill_n(u.begin(), n_awake, 0.0f);
    std::fill_n(h.begin(), n_awake, 0.0f);
    std::fill_n(h_prev.begin(), n_awake, 0.0f);
    std::fill_n(elig.begin(), n_awake, 0.0f);
    std::fill_n(elig_post.begin(), n_awake, 0.0f);
    std::fill_n(cur.begin(), n_awake, 0.0f);
    std::fill_n(rate.begin(), n_awake, 0.0f);
    std::fill_n(dend.begin(), n_awake, 0.0f);
  }

  StepTelemetry step(
      const float *x_ext, float blood_dE, float blood_E,
      bool plasticity_on = true) {
    StepTelemetry info{};

    // 1. Shift h -> h_prev, fast presynaptic calcium elig
    spk_idx.clear();
    elig_pre_idx.clear();
    float e_pre = 0.0f;
    float e_elig_pre = 0.0f;
    for (int j = 0; j < n_awake; ++j) {
      float hp = h[j];
      h_prev[j] = hp;
      if (hp != 0.0f) {
        spk_idx.push_back(j);
        e_pre = std::fma(hp, hp, e_pre);
      }
      float el = clampf(std::fma(ca_dec[j], elig[j], hp), 0.0f, 2.5f);
      if (el < 0.04f) el = 0.0f;
      elig[j] = el;
      if (el != 0.0f) {
        elig_pre_idx.push_back(j);
        e_elig_pre = std::fma(el, el, e_elig_pre);
      }
    }
    const float inv_rms = 1.0f / std::sqrt(e_pre + 1.0f);

    // 2. Unified Fast AMPA Current from 4KB mmap pages (strictly O(K_spk * 3,968)!)
    std::memset(cur.data(), 0, size_t(n_awake) * sizeof(float));
    const int n_spk = int(spk_idx.size());
    for (int k = 0; k < n_spk; ++k) {
      int j = spk_idx[k];
      float hp_q = h_prev[j] * inv_rms * INV_Q;
      const NVMeNeuronPage &pg = pages[j];
      for (int m = 0; m < NVME_BLOCK_CNT; ++m) {
        int base = int(pg.target_base[m]);
        if (base >= n_awake) continue;
        int lim = std::min(NVME_BLOCK_SZ, n_awake - base);
        const int8_t *wq = &pg.w_q[m * NVME_BLOCK_SZ];
        float *c_dst = &cur[base];
        #pragma omp simd
        for (int c = 0; c < lim; ++c) {
          c_dst[c] += float(wq[c]) * hp_q;
        }
      }
    }

    // 3. Homogeneous Soma C_theta with Local PV+ Somatic Shunting Homeostasis
    const float pv_mult = 0.90f + g_inh;
    double spike_sum = 0.0;
    double a_pv = 0.0;
    int n_hid_fire = 0;
    float max_tr = -1e9f;

    #pragma omp parallel for reduction(+:spike_sum,a_pv,n_hid_fire) reduction(max:max_tr) schedule(static) if (n_awake >= 1024)
    for (int i = 0; i < n_awake; ++i) {
      bool is_cort = (i >= N_BND);
      float x_in = is_cort ? 0.0f : x_ext[i];
      float u_old = u[i];
      float leak, drv, th, namp, rdec, tr, dn, cdec;
      dna.eval_vertex(u_old, cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                      leak, drv, th, namp, rdec, tr, dn, cdec);
      float eps = hash_normal(uid[i], tick + 1ULL);
      float un = clampf(std::fma(1.0f - leak, u_old, cur[i] + x_in + std::fma(namp, eps, drv)), -5.0f, 5.0f);
      float th_eff = is_cort ? (th * pv_mult) : th;
      float hn = (un > th_eff) ? tanhf_c(un - th_eff) : 0.0f;

      float th_ca = th_eff * sigf_c(-2.0f * dn);
      float post_ca = (un > th_ca) ? tanhf_c(un - th_ca) : 0.0f;
      float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, 2.5f);
      if (ep < 0.04f) ep = 0.0f;

      u[i]         = un;
      h[i]         = hn;
      elig_post[i] = ep;
      ca_dec[i]    = cdec;
      rate[i]      = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
      trophic[i]   = tr;
      dend[i]      = dn;
      if (tr > max_tr) max_tr = tr;
      if (hn != 0.0f) {
        spike_sum += double(absf(hn));
        if (is_cort) {
          n_hid_fire++;
          a_pv += double(hn / (hn + 0.02f));
        }
      }
    }
    if (e_pre > 0.0f) {
      float dg_inh = clampf(0.06f * std::log((float(a_pv) + 0.5f) / 12.5f), -0.12f, 0.35f);
      g_inh = clampf(g_inh + dg_inh, 0.0f, 8.0f);
    }
    info.n_hid_firing = n_hid_fire;
    info.max_trophic = max_tr;

    // 4. Online L_phi Plasticity Directly on 4KB mmap Pages (coact || tagged)
    long long edges_eval = 0;
    long long sub_half = 0;
    if (plasticity_on) {
      const float mup_dw_scale = 1.0f / std::sqrt(e_elig_pre + 1.0f);
      const float half_lsb = 0.5f * INV_Q;

      work_rows_buf.clear();
      int ep_mark = ++mark_epoch;
      if (ep_mark > 1000000000) {
        std::fill(row_touch_mark.begin(), row_touch_mark.end(), 0);
        ep_mark = mark_epoch = 1;
      }
      for (int j : elig_pre_idx) {
        row_touch_mark[j] = ep_mark;
        work_rows_buf.push_back(j);
      }
      for (int j : s1_active_rows) {
        if (row_touch_mark[j] != ep_mark) {
          row_touch_mark[j] = ep_mark;
          work_rows_buf.push_back(j);
        }
      }

      const int n_work = int(work_rows_buf.size());
      if (int(thread_next_st.size()) < omp_get_max_threads()) {
        thread_next_st.resize(size_t(omp_get_max_threads()));
      }
      #pragma omp parallel for reduction(+:edges_eval,sub_half) schedule(dynamic, 4) if (n_work >= 16)
      for (int wi = 0; wi < n_work; ++wi) {
        int tid = omp_get_thread_num();
        int j = work_rows_buf[wi];
        float ej = elig[j];
        float hp = h_prev[j];
        bool sens_j = is_sensory_pre(j);
        NVMeNeuronPage &pg = pages[j];
        auto &st_vec = row_states[j];

        auto &next_st = thread_next_st[size_t(tid)];
        next_st.clear();
        size_t a = 0;
        const size_t na = st_vec.size();

        if (ej != 0.0f) {
          // Scan all 32 blocks of page j (3,968 slots) for coactive awake targets, merged with existing st_vec
          for (int m = 0; m < NVME_BLOCK_CNT; ++m) {
            int base = int(pg.target_base[m]);
            int slot_base = m * NVME_BLOCK_SZ;
            if (base >= n_awake) {
              // Advance any stored states in this block (keep s2, decay s1 if needed)
              while (a < na && st_vec[a].slot < slot_base + NVME_BLOCK_SZ) {
                next_st.push_back(st_vec[a++]);
              }
              continue;
            }
            int lim = std::min(NVME_BLOCK_SZ, n_awake - base);
            for (int c = 0; c < lim; ++c) {
              int slot = slot_base + c;
              int i = base + c;
              bool has_entry = (a < na && st_vec[a].slot == slot);
              float s1_old = has_entry ? st_vec[a].s1 : 0.0f;
              int8_t s2_q_old = has_entry ? st_vec[a].s2_q
                                          : ((sens_j && i >= N_BND && i != j) ? quant_nearest(1.0f) : int8_t(0));
              if (has_entry) a++;

              bool coact = (elig_post[i] != 0.0f);
              bool tagged = (s1_old != 0.0f);
              if ((!coact && !tagged) || i == j || !is_plastic_post(i)) {
                if (has_entry) next_st.push_back({uint16_t(slot), s2_q_old, 0, s1_old});
                continue;
              }
              float w_old = float(pg.w_q[slot]) * INV_Q;
              float s2_old = float(s2_q_old) * INV_Q;
              float dw, ds1, ds2;
              dna.eval_edge(hp, ej, h[i], elig_post[i], u[i], cur[i], dend[i],
                            w_old, s1_old, s2_old, blood_dE, dw, ds1, ds2);
              float delta_w = mup_dw_scale * dw;
              if (absf(delta_w) > 1e-9f && absf(delta_w) < half_lsb) sub_half++;
              pg.w_q[slot] = quant_nearest(clampf(w_old + delta_w, -W_BOUND, W_BOUND));
              float s1_raw = clampf(std::fma(0.965f, s1_old, ds1), -W_BOUND, W_BOUND);
              float s1_new = (absf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
              int8_t s2_q_new = quant_nearest(clampf(s2_old + ds2, -W_BOUND, W_BOUND));
              int8_t s2_def = (sens_j && i >= N_BND && i != j) ? quant_nearest(1.0f) : int8_t(0);
              if (s1_new != 0.0f || s2_q_new != s2_def) {
                next_st.push_back({uint16_t(slot), s2_q_new, 0, s1_new});
              }
              edges_eval++;
            }
            // Preserve any stored states beyond lim in this block
            while (a < na && st_vec[a].slot < slot_base + NVME_BLOCK_SZ) {
              next_st.push_back(st_vec[a++]);
            }
          }
        } else {
          // ej == 0: ONLY update tagged (s1 != 0) slots in st_vec!
          for (size_t k = 0; k < na; ++k) {
            auto e = st_vec[k];
            if (e.s1 == 0.0f) {
              next_st.push_back(e);
              continue;
            }
            int m = e.slot / NVME_BLOCK_SZ;
            int c = e.slot % NVME_BLOCK_SZ;
            int i = int(pg.target_base[m]) + c;
            if (i >= n_awake || i == j || !is_plastic_post(i)) {
              next_st.push_back(e);
              continue;
            }
            float w_old = float(pg.w_q[e.slot]) * INV_Q;
            float s2_old = float(e.s2_q) * INV_Q;
            float dw, ds1, ds2;
            dna.eval_edge(hp, 0.0f, h[i], elig_post[i], u[i], cur[i], dend[i],
                          w_old, e.s1, s2_old, blood_dE, dw, ds1, ds2);
            float delta_w = mup_dw_scale * dw;
            if (absf(delta_w) > 1e-9f && absf(delta_w) < half_lsb) sub_half++;
            pg.w_q[e.slot] = quant_nearest(clampf(w_old + delta_w, -W_BOUND, W_BOUND));
            float s1_raw = clampf(std::fma(0.965f, e.s1, ds1), -W_BOUND, W_BOUND);
            float s1_new = (absf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
            int8_t s2_q_new = quant_nearest(clampf(s2_old + ds2, -W_BOUND, W_BOUND));
            int8_t s2_def = (sens_j && i >= N_BND && i != j) ? quant_nearest(1.0f) : int8_t(0);
            if (s1_new != 0.0f || s2_q_new != s2_def) {
              next_st.push_back({e.slot, s2_q_new, 0, s1_new});
            }
            edges_eval++;
          }
        }
        st_vec.assign(next_st.begin(), next_st.end());
      }

      for (int j : work_rows_buf) {
        bool has_s1 = false;
        for (const auto &e : row_states[j]) {
          if (e.s1 != 0.0f) { has_s1 = true; break; }
        }
        if (has_s1 && !s1_row_flag[j]) {
          s1_row_flag[j] = 1;
          s1_active_rows.push_back(j);
        } else if (!has_s1 && s1_row_flag[j]) {
          s1_row_flag[j] = 0;
        }
      }
      if (s1_active_rows.size() > 64) {
        size_t wp = 0;
        for (size_t k = 0; k < s1_active_rows.size(); ++k) {
          int j = s1_active_rows[k];
          if (s1_row_flag[j]) s1_active_rows[wp++] = j;
        }
        s1_active_rows.resize(wp);
      }
    }

    info.edges_eval = edges_eval;
    info.sub_half_lsb = sub_half;
    info.n_awake = n_awake;
    info.n_hid = std::max(0, n_awake - N_BND);
    const double hid_frac  = double(info.n_hid) / double(std::max(1, N_total - N_BND));
    const double mean_spk  = spike_sum / double(std::max(1, n_awake));
    const double fire_frac = double(n_spk) / double(std::max(1, n_awake));
    info.brain_atp = double(ecfg.c_hid_maint) * hid_frac
                   + double(ecfg.c_spike_atp) * mean_spk
                   + double(ecfg.c_vesicle_atp) * fire_frac;
    tick++;
    return info;
  }

  void sync_to_nvme(const char *meta_path) const {
    if (pages && pages != MAP_FAILED) {
      ::msync(pages, mmap_bytes, MS_SYNC);
    }
    if (meta_path && meta_path[0]) {
      FILE *f = std::fopen(meta_path, "wb");
      if (f) {
        uint32_t hdr[6] = {
          0x4E564D31U, uint32_t(N_total), uint32_t(n_awake),
          uint32_t(dna.H_c), uint32_t(dna.H_l), uint32_t(dna.raw_copy.size())
        };
        std::fwrite(hdr, sizeof(uint32_t), 6, f);
        std::fwrite(&tick, sizeof(uint64_t), 1, f);
        std::fwrite(&birth_seed, sizeof(uint64_t), 1, f);
        std::fwrite(&g_inh, sizeof(float), 1, f);
        std::fwrite(dna.raw_copy.data(), sizeof(float), dna.raw_copy.size(), f);
        std::fwrite(u.data(), sizeof(float), n_awake, f);
        std::fwrite(h.data(), sizeof(float), n_awake, f);
        std::fwrite(rate.data(), sizeof(float), n_awake, f);
        std::fclose(f);
      }
    }
  }

  ConnectomeStats measure_stats() const {
    ConnectomeStats st{};
    long long tot = 0, w_sat = 0, w_nz = 0, s2_con = 0, s2_sat = 0;
    double sum_w = 0.0, sum_s2 = 0.0;
    size_t s1c = 0;
    #pragma omp parallel for reduction(+:tot,w_sat,w_nz,s2_con,s2_sat,sum_w,sum_s2,s1c) schedule(static)
    for (int j = 0; j < n_awake; ++j) {
      const NVMeNeuronPage &pg = pages[j];
      const bool sens_j = is_sensory_pre(j);
      for (int slot = 0; slot < NVME_FANOUT; ++slot) {
        int m = slot / NVME_BLOCK_SZ;
        int c = slot % NVME_BLOCK_SZ;
        int i = int(pg.target_base[m]) + c;
        if (i >= n_awake || i == j || !is_plastic_post(i)) continue;
        tot++;
        int aw = int(pg.w_q[slot]);
        if (aw < 0) aw = -aw;
        if (aw == 127) w_sat++;
        if (aw > 0) w_nz++;
        sum_w += double(aw) * INV_Q;
      }
      // Count S2 stats from sensory embryonic baseline + sparse overlay
      for (const auto &e : row_states[j]) {
        int as = int(e.s2_q);
        if (as < 0) as = -as;
        if (as >= 32) s2_con++;
        if (as == 127) s2_sat++;
        sum_s2 += double(as) * INV_Q;
        if (e.s1 != 0.0f) s1c++;
      }
      if (sens_j) {
        // Add untouched sensory embryonic slots (s2 = 1.0)
        long long touched = static_cast<long long>(row_states[j].size());
        long long awake_cort = 0;
        for (int m = 0; m < NVME_BLOCK_CNT; ++m) {
          int base = int(pg.target_base[m]);
          if (base >= n_awake) continue;
          int lo = std::max(base, N_BND);
          int hi = std::min(base + NVME_BLOCK_SZ, n_awake);
          if (hi > lo) awake_cort += (hi - lo);
        }
        long long untouched = std::max(0LL, awake_cort - touched);
        s2_con += untouched;
        sum_s2 += double(untouched) * 1.0;
      }
    }
    if (tot > 0) {
      st.w_sat_127_pct  = 100.0 * double(w_sat) / double(tot);
      st.w_nonzero_pct  = 100.0 * double(w_nz) / double(tot);
      st.s2_consol_pct  = 100.0 * double(s2_con) / double(tot);
      st.s2_sat_127_pct = 100.0 * double(s2_sat) / double(tot);
      st.mean_abs_w     = sum_w / double(tot);
      st.mean_abs_s2    = sum_s2 / double(tot);
    }
    st.s1_active_count = double(s1c);
    return st;
  }
};

} // namespace ift1
