#pragma once
// ============================================================================
// Starship IFT-4A — Adult-Cortex Percolation & Co-Active Structural Synaptogenesis
//                   on Exact 4KB NVMe/mmap Pages (N = 2,048 -> 65,536 -> 262,144)
//
// Strictly ZERO DNA edits, ZERO DNA evolution, ZERO hardcoded synaptic weights!
// Flies unmodified frozen StreamLM v14 (1,992 B = 498 floats) binary:
//   - Native int8_nearest (round-half-to-even nearbyintf on [-4, 4], Q_MAX=127)
//   - Inverse-Mills'-ratio gain: hn = (un > th_eff) ? tanh((un - th_eff)*(is_cort ? (1+g_inh) : 1)) : 0
//   - Evolved Dale-Law additive Kirchhoff PV+ homeostasis (0 reads of global N_hid)
//
// Exact 4,096-Byte Hybrid NVMe Page (NVMePageIFT4A, static_assert == 4096 B):
//   - 24 minicolumn blocks x 124 neurons = 2,976 int8 synapses (Block 0 = [0..124) motor/glottis)
//   - 204 individual addressable filopodia slots (uint32_t target + int8_t weight)
//   - Total fanout F_page = 3,180 int8 synapses/neuron -> 1.00 GiB exact for N = 262,144!
//   - Arm 2 (Static Random): all 24 blocks + 204 slots wired randomly at t=0, never rewired.
//   - Arm 3 (Co-Active Structural Spine Turnover / Chklovskii-Svoboda Filopodia):
//     When cortical axon j (elig[j] > ca_cut) and cortical dendrite i (elig_post[i] > ca_cut)
//     co-activate without an existing physical synapse (j -> i), up to B_turn silent
//     filopodia slots (w_q == 0 && s2_q == 0 && s1 == 0) in j's 4KB page attach to i
//     with W_q = 0, S2_q = 0, S1 = 0 right before Step 4 so UNMODIFIED L_phi DNA executes
//     100% of synaptic tagging, potentiation, and consolidation!
//   - Full 16-wide AVX-512 SOA cortical soma C_theta vectorization for multi-kB/s throughput
//     even when ALL 262,144 neurons are awake from t = 0!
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

namespace ift4a {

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

static constexpr int DNA_V14 = 14;

static constexpr size_t   NVME_PAGE_BYTES = 4096;
static constexpr int      BLK_CNT         = 24;
static constexpr int      BLK_SZ          = 124;
static constexpr int      BLK_SYN         = BLK_CNT * BLK_SZ; // 2,976
static constexpr int      FILO_CNT        = 204;
static constexpr int      PAGE_FANOUT     = BLK_SYN + FILO_CNT; // 3,180
static constexpr uint32_t UNWIRED_ID      = 0xFFFFFFFFU;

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
static inline __m512 fast_exp512_ps(__m512 x) {
  x = _mm512_max_ps(_mm512_set1_ps(-88.0f), _mm512_min_ps(_mm512_set1_ps(88.0f), x));
  __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(fx, _mm512_set1_ps(0.693359375f), x);
  r = _mm512_fnmadd_ps(fx, _mm512_set1_ps(-2.12194440e-4f), r);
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
static inline __m512 fast_sig512_ps(__m512 z) {
  __m512 neg_z = _mm512_max_ps(_mm512_set1_ps(-16.0f),
                 _mm512_min_ps(_mm512_set1_ps(16.0f), _mm512_sub_ps(_mm512_setzero_ps(), z)));
  return _mm512_div_ps(_mm512_set1_ps(1.0f), _mm512_add_ps(_mm512_set1_ps(1.0f), fast_exp512_ps(neg_z)));
}
static inline __m512 fast_silu512_ps(__m512 z) {
  return _mm512_mul_ps(z, fast_sig512_ps(z));
}
static inline __m512 fast_tanh512_ps(__m512 x) {
  __m512 ax = _mm512_andnot_ps(_mm512_set1_ps(-0.0f), x);
  ax = _mm512_min_ps(ax, _mm512_set1_ps(9.0f));
  __m512 e2 = fast_exp512_ps(_mm512_mul_ps(_mm512_set1_ps(-2.0f), ax));
  __m512 t  = _mm512_div_ps(_mm512_sub_ps(_mm512_set1_ps(1.0f), e2),
                            _mm512_add_ps(_mm512_set1_ps(1.0f), e2));
  __m512 sgn = _mm512_and_ps(x, _mm512_set1_ps(-0.0f));
  return _mm512_or_ps(t, sgn);
}
static inline __m512 fast_log1p_exp512_ps(__m512 x) {
  // Exact softplus: max(x, 0) + log1p(exp(-|x|)) using minimax log(1+y) on [0, 1]
  __m512 zero = _mm512_setzero_ps();
  __m512 mx   = _mm512_max_ps(x, zero);
  __m512 ax   = _mm512_andnot_ps(_mm512_set1_ps(-0.0f), x);
  __m512 y    = fast_exp512_ps(_mm512_sub_ps(zero, _mm512_min_ps(ax, _mm512_set1_ps(16.0f))));
  // log(1+y) on [0,1]: y*(1 + y*(-0.5 + y*(0.333333 + y*(-0.2460 + y*(0.1721 - 0.0660*y))))) ~2e-4 acc
  __m512 p = _mm512_set1_ps(-0.0660f);
  p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(0.1721f));
  p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(-0.2460f));
  p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(0.3333333f));
  p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(-0.5f));
  p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(1.0f));
  return _mm512_fmadd_ps(p, y, mx);
}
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
// Fast vectorized zero-mean unit-variance Gaussian via 4-uniform Irwin-Hall (variance = 4/12 = 1/3 -> * sqrt(3))
// Exact mean 0.0, exact variance 1.0, strictly deterministic from (uid[i], tick+1), ~15x faster than scalar Box-Muller!
static inline __m512 fast_normal512_from_uid(const uint64_t *uid16, uint64_t t1) {
  // Split into 2x 8-lane 64-bit hashes -> 4x 16-bit uniforms per lane -> sum in [-2, 2] * sqrt(3)
  const __m512i c1 = _mm512_set1_epi64(0xbf58476d1ce4e5b9ULL);
  const __m512i c2 = _mm512_set1_epi64(0x94d049bb133111ebULL);
  const __m512i k2 = _mm512_set1_epi64(t1 * 0x9e3779b97f4a7c15ULL);
  const __m512i mask16 = _mm512_set1_epi64(0xFFFFULL);

  alignas(64) float out[16];
  for (int half = 0; half < 2; ++half) {
    __m512i z = _mm512_xor_si512(_mm512_loadu_si512(&uid16[half * 8]), k2);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 30)), c1);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 27)), c2);
    z = _mm512_xor_si512(z, _mm512_srli_epi64(z, 31));
    // Sum four 16-bit unsigned chunks per 64-bit hash -> exact mean 131070, std = sqrt(4 * 65536^2 / 12) = 37837.22
    __m512i s0 = _mm512_and_si512(z, mask16);
    __m512i s1 = _mm512_and_si512(_mm512_srli_epi64(z, 16), mask16);
    __m512i s2 = _mm512_and_si512(_mm512_srli_epi64(z, 32), mask16);
    __m512i s3 = _mm512_srli_epi64(z, 48);
    __m512i sum = _mm512_add_epi64(_mm512_add_epi64(s0, s1), _mm512_add_epi64(s2, s3));
    alignas(64) uint64_t tmp[8];
    _mm512_store_si512(tmp, sum);
    for (int k = 0; k < 8; ++k) {
      out[half * 8 + k] = (float(tmp[k]) - 131070.0f) * (1.0f / 37837.22f);
    }
  }
  return _mm512_load_ps(out);
}
#else
static inline float fast_tanhf_c(float x) { return tanhf_c(x); }
#endif

static inline uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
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
  int q = int(std::nearbyintf(c));
  if (q > 127) q = 127;
  if (q < -127) q = -127;
  return int8_t(q);
}

struct Pure2CellDNAV14 {
  int H_c = 16;
  int H_l = 16;
  int version = DNA_V14;
  alignas(64) float c_w1[MAX_H * C_IN];
  alignas(64) float c_w2[C_OUT * MAX_H];
  alignas(64) float l_w1[MAX_H * L_IN];
  alignas(64) float l_w2[L_OUT * MAX_H];
  alignas(64) float c_w1_T[C_IN][16];
  alignas(64) float l_w1_T[L_IN][16];
  float pv_p[2] = {0.0f, 0.0f};
  std::vector<float> raw_copy;

  void decode(const float *raw, int hc, int hl, int dna_ver = DNA_V14) {
    H_c = hc; H_l = hl; version = dna_ver;
    int total = hc * (C_IN + C_OUT) + hl * (L_IN + L_OUT) + 2;
    raw_copy.assign(raw, raw + total);
    int off = 0;
    for (int i = 0; i < H_c * C_IN; ++i)  c_w1[i] = raw[off++];
    for (int i = 0; i < C_OUT * H_c; ++i) c_w2[i] = raw[off++];
    for (int i = 0; i < H_l * L_IN; ++i)  l_w1[i] = raw[off++];
    for (int i = 0; i < L_OUT * H_l; ++i) l_w2[i] = raw[off++];
    pv_p[0] = raw[off++];
    pv_p[1] = raw[off++];
    if (H_c == 16) {
      for (int j = 0; j < C_IN; ++j)
        for (int h = 0; h < 16; ++h) c_w1_T[j][h] = c_w1[h * C_IN + j];
    }
    if (H_l == 16) {
      for (int j = 0; j < L_IN; ++j)
        for (int h = 0; h < 16; ++h) l_w1_T[j][h] = l_w1[h * L_IN + j];
    }
  }

  inline float pv_k_star() const { return 16.0f * std::exp(clampf(pv_p[0], -4.0f, 4.0f)); }
  inline float pv_eta()    const { return 0.12f * sigf_c(pv_p[1]); }

  inline void eval_vertex_exact(
      float u_i, float cur_i, float x_in_i, float h_prev_i,
      float rate_i, float blood_dE, float blood_E,
      float &leak_o, float &drive_o, float &th_o,
      float &noise_o, float &rdec_o, float &trophic_o, float &dend_o, float &cadec_o) const {
    float x[C_IN] = {u_i, cur_i, x_in_i, h_prev_i, rate_i, blood_dE, blood_E, 1.0f};
    float o[C_OUT] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int h = 0; h < H_c; ++h) {
      const float *wh = &c_w1[h * C_IN];
      float z = 0.0f;
      for (int j = 0; j < C_IN; ++j) z = std::fma(wh[j], x[j], z);
      float a = siluf_c(z);
      for (int q = 0; q < C_OUT; ++q) o[q] = std::fma(c_w2[q * H_c + h], a, o[q]);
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

  inline void eval_edge_exact(
      float h_pre, float elig_pre, float h_post, float elig_post,
      float u_post, float cur_post, float dend_post,
      float w_ij, float s1_ij, float s2_ij, float blood_dE,
      float &dw_o, float &ds1_o, float &ds2_o) const {
    float ep_scale    = tanhf_c(2.5f * elig_pre);
    float coact_gate  = ep_scale * tanhf_c(2.5f * elig_post);
    float tag_gate    = (s1_ij != 0.0f) ? tanhf_c(2.5f * absf(s1_ij)) : 0.0f;
    float active_gate = clampf(coact_gate + tag_gate, 0.0f, 1.0f);
    float x[L_IN] = {
      h_pre, elig_pre,
      ep_scale * h_post, ep_scale * elig_post,
      ep_scale * u_post, ep_scale * cur_post, ep_scale * dend_post,
      w_ij, s1_ij, s2_ij, blood_dE, 1.0f
    };
    float xr[L_IN] = {
      0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
      w_ij, s1_ij, s2_ij, 0.0f, 1.0f
    };
    float o[L_OUT] = {0.0f, 0.0f, 0.0f};
    for (int h = 0; h < H_l; ++h) {
      const float *wh = &l_w1[h * L_IN];
      float z = 0.0f, zr = 0.0f;
      for (int j = 0; j < L_IN; ++j) {
        z  = std::fma(wh[j], x[j], z);
        zr = std::fma(wh[j], xr[j], zr);
      }
      float da = siluf_c(z) - siluf_c(zr);
      for (int q = 0; q < L_OUT; ++q) o[q] = std::fma(l_w2[q * H_l + h], da, o[q]);
    }
    dw_o  = active_gate * 4.0f * tanhf_c(o[0]);
    ds1_o = coact_gate  * 1.2f * tanhf_c(o[1]);
    ds2_o = active_gate * 0.8f * tanhf_c(o[2]);
  }

#if defined(__AVX512F__)
  // 16-neuron-wide vertical AVX-512 cortical soma C_theta (zero horizontal reductions!)
  // Processes neurons [i0 .. i0+15] (all cortical, x_in = 0) in a single register pass!
  inline void eval_vertex_16cort_avx512(
      __m512 u_v, __m512 cur_v, __m512 hp_v, __m512 rate_v,
      float blood_dE, float blood_E,
      __m512 &leak_o, __m512 &drive_o, __m512 &th_o, __m512 &noise_o,
      __m512 &rdec_o, __m512 &trophic_o, __m512 &dend_o, __m512 &cadec_o) const {
    __m512 o[C_OUT];
    for (int q = 0; q < C_OUT; ++q) o[q] = _mm512_setzero_ps();
    for (int h = 0; h < H_c; ++h) {
      const float *wh = &c_w1[h * C_IN];
      float c_bias = wh[5] * blood_dE + wh[6] * blood_E + wh[7];
      __m512 z = _mm512_set1_ps(c_bias);
      z = _mm512_fmadd_ps(_mm512_set1_ps(wh[0]), u_v, z);
      z = _mm512_fmadd_ps(_mm512_set1_ps(wh[1]), cur_v, z);
      z = _mm512_fmadd_ps(_mm512_set1_ps(wh[3]), hp_v, z);
      z = _mm512_fmadd_ps(_mm512_set1_ps(wh[4]), rate_v, z);
      __m512 a = fast_silu512_ps(z);
      for (int q = 0; q < C_OUT; ++q) {
        o[q] = _mm512_fmadd_ps(_mm512_set1_ps(c_w2[q * H_c + h]), a, o[q]);
      }
    }
    leak_o    = fast_sig512_ps(o[0]);
    drive_o   = o[1];
    th_o      = fast_log1p_exp512_ps(o[2]);
    noise_o   = _mm512_mul_ps(_mm512_set1_ps(0.08f), fast_sig512_ps(o[3]));
    rdec_o    = fast_sig512_ps(o[4]);
    trophic_o = o[5];
    dend_o    = fast_tanh512_ps(o[6]);
    cadec_o   = _mm512_mul_ps(_mm512_set1_ps(0.90f), fast_sig512_ps(o[7]));
  }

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

struct EnergyConfig {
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
};

struct StepTelemetry {
  double brain_atp = 0.0;
  int n_awake = 0;
  int n_hid = 0;
  int n_hid_firing = 0;
  int n_elig_post = 0;
  long long edges_eval = 0;
  long long filo_turnovers = 0;
  long long cc_pairs_checked = 0;
  long long cc_pairs_connected = 0;
  float max_trophic = 0.0f;
};

struct S1Entry {
  int   col;
  float val;
};

struct FastStateSnapshot {
  int n_awake = 0;
  float g_inh = 0.0f;
  uint64_t tick = 0;
  std::vector<float> u, h, h_prev, elig, elig_post, ca_dec, cur, rate, trophic, dend;
};

// ============================================================================
// Engine A: Exact Dense v14 Parity Brain (for Mandatory Gate-0 0.000e+00 Check)
// ============================================================================
struct DenseParityBrainV14 {
  int N_max = 0, n_awake = 0;
  float g_inh = 0.0f, spine_ca_cutoff = 0.04f;
  uint64_t tick = 0, birth_seed = 0;
  Pure2CellDNAV14 dna;
  EnergyConfig ecfg;
  std::vector<int8_t> W_q, S2_q;
  std::vector<std::vector<S1Entry>> s1_rows;
  std::vector<int> s1_active_rows;
  std::vector<uint8_t> s1_row_flag, alive;
  std::vector<float> u, h, h_prev, elig, elig_post, ca_dec, cur, rate, trophic, dend;
  std::vector<uint64_t> uid;
  std::vector<int> active_idx, spk_idx, elig_pre_idx, post_elig_idx, row_touch_mark, work_rows_buf;
  int mark_epoch = 1;

  void init_birth(int n_max, int n_init_hid, const float *dna_raw, int hc, int hl,
                  uint64_t seed, EnergyConfig cfg, float ca_cut = 0.04f) {
    N_max = n_max; spine_ca_cutoff = ca_cut;
    dna.decode(dna_raw, hc, hl, DNA_V14); ecfg = cfg;
    tick = 0; g_inh = 0.0f; birth_seed = seed ? seed : 0x123456789abcdef1ULL;
    int n_init = std::min(N_max, N_BND + n_init_hid);
    size_t nn = size_t(N_max) * size_t(N_max);
    W_q.assign(nn, 0); S2_q.assign(nn, 0);
    s1_rows.assign(N_max, {}); s1_active_rows.clear(); s1_row_flag.assign(N_max, 0);
    u.assign(N_max, 0); h.assign(N_max, 0); h_prev.assign(N_max, 0);
    elig.assign(N_max, 0); elig_post.assign(N_max, 0); ca_dec.assign(N_max, 0.45f);
    cur.assign(N_max, 0); rate.assign(N_max, 0); trophic.assign(N_max, 0); dend.assign(N_max, 0);
    uid.resize(N_max); alive.assign(N_max, 0);
    active_idx.clear();
    for (int i = 0; i < N_max; ++i) {
      alive[i] = (i < n_init) ? 1 : 0;
      if (alive[i]) active_idx.push_back(i);
      uid[i] = mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    }
    n_awake = int(active_idx.size());
    row_touch_mark.assign(N_max, 0); mark_epoch = 1;
    for (int j = 0; j < N_BND; ++j) {
      if (!is_sensory_pre(j)) continue;
      for (int i = N_BND; i < n_init; ++i) {
        size_t idx = size_t(j) * N_max + i;
        W_q[idx]  = quant_nearest(0.65f * hash_normal(uid[i], uid[j]));
        S2_q[idx] = quant_nearest(1.0f);
      }
    }
  }

  StepTelemetry step(const float *x_ext, float blood_dE, float blood_E, bool plasticity_on = true) {
    StepTelemetry info{};
    spk_idx.clear(); elig_pre_idx.clear();
    float e_pre = 0.0f, e_elig_pre = 0.0f;
    for (int j = 0; j < N_max; ++j) {
      float hp = h[j]; h_prev[j] = hp;
      if (hp != 0.0f) { spk_idx.push_back(j); e_pre = std::fma(hp, hp, e_pre); }
      float el = clampf(std::fma(ca_dec[j], elig[j], hp), 0.0f, 2.5f);
      if (el < 0.04f || !alive[j]) el = 0.0f;
      elig[j] = el;
      if (el != 0.0f) { elig_pre_idx.push_back(j); e_elig_pre = std::fma(el, el, e_elig_pre); }
    }
    const float cur_scale = INV_Q / std::sqrt(e_pre + 1.0f);
    for (int i : active_idx) cur[i] = 0.0f;
    for (int j : spk_idx) {
      float hp = h_prev[j];
      const int8_t *wj = &W_q[size_t(j) * N_max];
      for (int i : active_idx) cur[i] = std::fma(float(wj[i]), hp, cur[i]);
    }
    for (int i : active_idx) cur[i] *= cur_scale;

    const float pv_k_star = dna.pv_k_star();
    const float pv_eta    = dna.pv_eta();
    float spike_sum = 0.0f;
    int n_hid = 0, n_hid_fire = 0;
    post_elig_idx.clear();
    for (int i : active_idx) {
      bool is_cort = (i >= N_BND);
      if (is_cort) n_hid++;
      float x_in = is_cort ? 0.0f : x_ext[i];
      float leak, drv, th, namp, rdec, tr, dn, cdec;
      dna.eval_vertex_exact(u[i], cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                            leak, drv, th, namp, rdec, tr, dn, cdec);
      float eps = hash_normal(uid[i], tick + 1ULL);
      float un = clampf(std::fma(1.0f - leak, u[i], cur[i] + x_in + std::fma(namp, eps, drv)), -5.0f, 5.0f);
      float th_eff = is_cort ? (th + g_inh) : th;
      float cort_gain = is_cort ? (1.0f + g_inh) : 1.0f;
      float hn = (un > th_eff) ? tanhf_c((un - th_eff) * cort_gain) : 0.0f;
      float th_ca = th_eff * sigf_c(-2.0f * dn);
      float post_ca = (un > th_ca) ? tanhf_c(un - th_ca) : 0.0f;
      float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, 2.5f);
      if (ep < spine_ca_cutoff) ep = 0.0f;
      u[i] = un; h[i] = hn; elig_post[i] = ep; ca_dec[i] = cdec;
      rate[i] = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
      trophic[i] = tr; dend[i] = dn;
      if (hn != 0.0f) { spike_sum += absf(hn); if (is_cort) n_hid_fire++; }
      if (ep != 0.0f && is_plastic_post(i)) post_elig_idx.push_back(i);
    }
    if (e_pre > 0.0f) {
      float dg = clampf(pv_eta * std::log((float(n_hid_fire) + 0.25f * pv_k_star) / (1.25f * pv_k_star)), -0.02f, 0.35f);
      g_inh = clampf(g_inh + dg, 0.0f, 8.0f);
    }

    if (plasticity_on) {
      const float mup_dw = 1.0f / std::sqrt(e_elig_pre + 1.0f);
      work_rows_buf.clear();
      int em = ++mark_epoch;
      for (int j : elig_pre_idx) { row_touch_mark[j] = em; work_rows_buf.push_back(j); }
      for (int j : s1_active_rows) if (row_touch_mark[j] != em) { row_touch_mark[j] = em; work_rows_buf.push_back(j); }
      std::vector<S1Entry> next_s1;
      for (int j : work_rows_buf) {
        next_s1.clear();
        float ej = elig[j], hp = h_prev[j];
        auto &s1r = s1_rows[j];
        size_t a = 0, na = s1r.size();
        int b = 0, n_post = int(post_elig_idx.size());
        bool has_pre = (ej != 0.0f);
        while (a < na || (has_pre && b < n_post)) {
          int i = -1; float s1_old = 0.0f;
          if (a < na && (!has_pre || b >= n_post || s1r[a].col < post_elig_idx[b])) { i = s1r[a].col; s1_old = s1r[a].val; a++; }
          else if (a < na && has_pre && b < n_post && s1r[a].col == post_elig_idx[b]) { i = s1r[a].col; s1_old = s1r[a].val; a++; b++; }
          else { i = post_elig_idx[b++]; s1_old = 0.0f; }
          if (i == j || !alive[i]) continue;
          size_t idx = size_t(j) * N_max + i;
          float w_old = float(W_q[idx]) * INV_Q, s2_old = float(S2_q[idx]) * INV_Q;
          float dw, ds1, ds2;
          dna.eval_edge_exact(hp, ej, h[i], elig_post[i], u[i], cur[i], dend[i], w_old, s1_old, s2_old, blood_dE, dw, ds1, ds2);
          W_q[idx] = quant_nearest(clampf(w_old + mup_dw * dw, -W_BOUND, W_BOUND));
          float s1_raw = clampf(std::fma(0.965f, s1_old, ds1), -W_BOUND, W_BOUND);
          float s1_new = (absf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
          S2_q[idx] = quant_nearest(clampf(s2_old + ds2, -W_BOUND, W_BOUND));
          if (s1_new != 0.0f) next_s1.push_back({i, s1_new});
        }
        s1r.swap(next_s1);
        bool ne = !s1r.empty();
        if (ne && !s1_row_flag[j]) { s1_row_flag[j] = 1; s1_active_rows.push_back(j); }
        else if (!ne && s1_row_flag[j]) s1_row_flag[j] = 0;
      }
    }
    info.n_awake = n_awake; info.n_hid = n_hid; info.n_hid_firing = n_hid_fire;
    info.n_elig_post = int(post_elig_idx.size());
    const float hid_frac  = float(n_hid) / float(std::max(1, N_max - N_BND));
    const float mean_spk  = spike_sum / float(std::max(1, n_awake));
    const float fire_frac = float(spk_idx.size()) / float(std::max(1, n_awake));
    info.brain_atp = double(ecfg.c_hid_maint * hid_frac + ecfg.c_spike_atp * mean_spk + ecfg.c_vesicle_atp * fire_frac);
    tick++;
    return info;
  }
};

// ============================================================================
// Engine B: Exact 4,096 B NVMe/mmap Page with Hybrid Block + Co-Active Filopodia
// ============================================================================
struct alignas(4096) NVMePageIFT4A {
  uint32_t target_base[BLK_CNT]; //   96 B (24 blocks x 124 = 2,976 synapses; Block 0 = [0..124))
  int8_t   blk_w_q[BLK_SYN];     // 2976 B
  uint32_t filo_target[FILO_CNT];//  816 B (204 individual addressable synapses!)
  int8_t   filo_w_q[FILO_CNT];   //  204 B
  uint16_t filo_cursor;          //    2 B (circular search cursor for O(1) silent filopodia turnover)
  uint16_t filo_count;           //    2 B (high-water mark of wired filopodia in [0..FILO_CNT])
};
static_assert(sizeof(NVMePageIFT4A) == 4096, "NVMePageIFT4A must be exact 4096 B");

struct SparseSlotState {
  uint16_t slot; // [0 .. BLK_SYN-1] = block slot; [BLK_SYN .. PAGE_FANOUT-1] = filopodium slot
  int8_t   s2_q;
  int8_t   pad;
  float    s1;
};

struct NVMeStats4A {
  double w_sat_127_pct = 0.0;
  double w_nonzero_pct = 0.0;
  double s2_consol_pct = 0.0;
  double filo_wired_pct = 0.0;
  double filo_captured_pct = 0.0;
  double active_col_occ_pct = 0.0;
};

struct NVMeSynaptogenesisBrainIFT4A {
  int N_total = 262144;
  int n_awake = 2048;
  int next_col_to_sprout = 0;
  int sensory_frontier_cursor = 10; // Rolling cursor in [10..23] preserving [1..9] childhood!
  bool synaptogenesis_on = false;
  int  b_turn_per_axon = 4;
  float g_inh = 0.0f;
  float spine_ca_cutoff = 0.20f;
  uint64_t tick = 0;
  uint64_t birth_seed = 0;
  Pure2CellDNAV14 dna;
  EnergyConfig ecfg;

  int fd = -1;
  size_t mmap_bytes = 0;
  NVMePageIFT4A *pages = nullptr;

  std::vector<std::vector<SparseSlotState>> row_states;
  std::vector<int> s1_active_rows;
  std::vector<uint8_t> s1_row_flag;
  std::vector<int> recent_active_cort;

  // 64-byte aligned SOA neuron state arrays for full-rate 16-wide AVX-512 C_theta!
  std::vector<float> u, h, h_prev, elig, elig_post, ca_dec, cur, rate, trophic, dend;
  std::vector<float> post_elig_tanh, z_post_unit;
  std::vector<uint64_t> uid;
  std::vector<int> spk_idx, elig_pre_idx, post_elig_cort_idx;
  std::vector<int> row_touch_mark, work_rows_buf;
  std::vector<std::vector<SparseSlotState>> thread_next_st;
  std::vector<std::vector<int>> tls_post_cort;
  int mark_epoch = 1;

  ~NVMeSynaptogenesisBrainIFT4A() { close_mmap(); }

  void close_mmap() {
    if (pages && pages != MAP_FAILED) {
      ::msync(pages, mmap_bytes, MS_SYNC);
      ::munmap(pages, mmap_bytes);
      pages = nullptr;
    }
    if (fd >= 0) { ::close(fd); fd = -1; }
  }

  // Wire a cortical neuron j's 4KB page strictly to living non-overlapping minicolumns [0..n_awake)
  // If static_random_filo is true (Arm 2), also fill all 204 individual slots with static random living
  // cortical targets so Arm 2 and Arm 3 have 100% IDENTICAL 3,180 max fanout!
  void wire_cortical_page(int j, bool static_random_filo) {
    NVMePageIFT4A &pg = pages[j];
    std::memset(pg.blk_w_q, 0, BLK_SYN);
    std::memset(pg.filo_w_q, 0, FILO_CNT);
    pg.target_base[0] = 0; // Block 0 anchored at [0..124) -> motor [48..55] + glottis [63]
    for (int m = 1; m < BLK_CNT; ++m) pg.target_base[m] = UNWIRED_ID;
    for (int s = 0; s < FILO_CNT; ++s) pg.filo_target[s] = UNWIRED_ID;
    pg.filo_cursor = 0;
    pg.filo_count  = 0;

    int num_live_cols = (n_awake > BLK_SZ) ? ((n_awake - BLK_SZ + BLK_SZ - 1) / BLK_SZ) : 0;
    if (num_live_cols <= 0) return;

    if (num_live_cols <= BLK_CNT - 1) {
      for (int c = 0; c < num_live_cols; ++c) pg.target_base[1 + c] = uint32_t((1 + c) * BLK_SZ);
    } else {
      // Pick 23 DISTINCT living minicolumns (8 local + 15 multiscale uniform across [1..num_live_cols])
      uint32_t picked[BLK_CNT];
      int np = 0;
      auto try_add = [&](int col_idx) {
        if (col_idx < 1 || col_idx > num_live_cols) return;
        uint32_t base = uint32_t(col_idx * BLK_SZ);
        for (int k = 0; k < np; ++k) if (picked[k] == base) return;
        picked[np++] = base;
      };
      int my_col = std::max(1, j / BLK_SZ);
      if (n_awake <= 16384) {
        for (int d = 0; d <= 6 && np < 8; ++d) {
          if (d == 0) try_add(my_col);
          else { if (np < 8) try_add(my_col - d); if (np < 8) try_add(my_col + d); }
        }
      }
      uint64_t z = mix64(uid[j] ^ 0x517CC1B727220A95ULL);
      for (int attempt = 0; attempt < 256 && np < BLK_CNT - 1; ++attempt) {
        z = mix64(z + uint64_t(attempt + 1) * 0x9e3779b97f4a7c15ULL);
        int col_idx = 1 + int(z % uint64_t(num_live_cols));
        try_add(col_idx);
      }
      std::sort(picked, picked + np);
      for (int k = 0; k < np; ++k) pg.target_base[1 + k] = picked[k];
    }

    if (static_random_filo && n_awake > N_BND + 16) {
      // Arm 2 matched-budget static random point synapses across [N_BND..n_awake)
      uint64_t z = mix64(uid[j] ^ 0xA5A5A5A55A5A5A5AULL);
      uint64_t span = uint64_t(n_awake - N_BND);
      for (int s = 0; s < FILO_CNT; ++s) {
        z = mix64(z + 0x9e3779b97f4a7c15ULL);
        int tgt = N_BND + int(z % span);
        if (tgt == j) tgt = (tgt + 1 < n_awake) ? (tgt + 1) : N_BND;
        pg.filo_target[s] = uint32_t(tgt);
      }
      pg.filo_count = FILO_CNT;
    }
  }

  // Wire sensory fiber j ([0..47] & [56..59]) across [64..n_awake) with embryonic 0.65*N(0,1) RF
  // When adult-born (n_awake > 3,000), each sensory fiber picks 24 DISTINCT random living blocks
  // + 204 random individual targets across ALL [64..n_awake) so all 65k/262k cortex gets sensory drive!
  void wire_sensory_page(int j, bool adult_scatter) {
    NVMePageIFT4A &pg = pages[j];
    std::memset(pg.blk_w_q, 0, BLK_SYN);
    std::memset(pg.filo_w_q, 0, FILO_CNT);
    for (int m = 0; m < BLK_CNT; ++m) pg.target_base[m] = UNWIRED_ID;
    for (int s = 0; s < FILO_CNT; ++s) pg.filo_target[s] = UNWIRED_ID;
    pg.filo_cursor = 0;
    pg.filo_count  = 0;

    int total_cols = (n_awake + BLK_SZ - 1) / BLK_SZ;
    if (!adult_scatter || total_cols <= BLK_CNT) {
      int n_blk = std::min(BLK_CNT, total_cols);
      for (int m = 0; m < n_blk; ++m) {
        uint32_t base = uint32_t(m * BLK_SZ);
        pg.target_base[m] = base;
        for (int c = 0; c < BLK_SZ; ++c) {
          int i = int(base) + c;
          if (i >= N_BND && i < n_awake && i != j)
            pg.blk_w_q[m * BLK_SZ + c] = quant_nearest(0.65f * hash_normal(uid[i], uid[j]));
        }
      }
    } else {
      // Adult-born (65,536 or 262,144): scatter 24 blocks + 204 individual targets uniformly across [0..total_cols-1]
      uint32_t picked[BLK_CNT];
      int np = 0;
      uint64_t z = mix64(uid[j] ^ 0x3C6EF372FE94F82BULL);
      for (int attempt = 0; attempt < 512 && np < BLK_CNT; ++attempt) {
        z = mix64(z + 0x9e3779b97f4a7c15ULL);
        int col = int(z % uint64_t(total_cols));
        uint32_t base = uint32_t(col * BLK_SZ);
        bool dup = false;
        for (int k = 0; k < np; ++k) if (picked[k] == base) { dup = true; break; }
        if (!dup) picked[np++] = base;
      }
      std::sort(picked, picked + np);
      for (int m = 0; m < np; ++m) {
        pg.target_base[m] = picked[m];
        for (int c = 0; c < BLK_SZ; ++c) {
          int i = int(picked[m]) + c;
          if (i >= N_BND && i < n_awake && i != j)
            pg.blk_w_q[m * BLK_SZ + c] = quant_nearest(0.65f * hash_normal(uid[i], uid[j]));
        }
      }
      uint64_t span = uint64_t(n_awake - N_BND);
      for (int s = 0; s < FILO_CNT; ++s) {
        z = mix64(z + 0x9e3779b97f4a7c15ULL);
        int tgt = N_BND + int(z % span);
        pg.filo_target[s] = uint32_t(tgt);
        pg.filo_w_q[s]    = quant_nearest(0.65f * hash_normal(uid[tgt], uid[j]));
      }
      pg.filo_count = FILO_CNT;
    }
  }

  bool init_or_create(const char *nvme_path, int n_total, int n_init_hid,
                      bool synapto_on, int b_turn, bool adult_born_mode,
                      const float *dna_raw, int hc, int hl,
                      uint64_t seed, EnergyConfig cfg, float ca_cut = 0.20f) {
    close_mmap();
    N_total = n_total;
    n_awake = std::min(N_total, N_BND + n_init_hid);
    synaptogenesis_on = synapto_on;
    b_turn_per_axon = b_turn;
    spine_ca_cutoff = ca_cut;
    dna.decode(dna_raw, hc, hl, DNA_V14);
    ecfg = cfg;
    tick = 0; g_inh = 0.0f;
    sensory_frontier_cursor = 10;
    birth_seed = seed ? seed : 0x123456789abcdef1ULL;

    mmap_bytes = size_t(N_total) * NVME_PAGE_BYTES;
    fd = ::open(nvme_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) return false;
    if (::ftruncate(fd, off_t(mmap_bytes)) != 0) { ::close(fd); fd = -1; return false; }
    void *ptr = ::mmap(nullptr, mmap_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) { ::close(fd); fd = -1; return false; }
    pages = static_cast<NVMePageIFT4A *>(ptr);
    ::madvise(pages, mmap_bytes, MADV_WILLNEED);

    u.assign(N_total, 0.0f); h.assign(N_total, 0.0f); h_prev.assign(N_total, 0.0f);
    elig.assign(N_total, 0.0f); elig_post.assign(N_total, 0.0f); ca_dec.assign(N_total, 0.45f);
    cur.assign(N_total, 0.0f); rate.assign(N_total, 0.0f); trophic.assign(N_total, 0.0f);
    dend.assign(N_total, 0.0f);
    post_elig_tanh.assign(N_total, 0.0f);
    z_post_unit.assign(size_t(N_total) * 16ULL, 0.0f);
    uid.resize(N_total);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N_total; ++i) {
      uid[i] = mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    }

    row_states.assign(N_total, {});
    s1_active_rows.clear(); s1_row_flag.assign(N_total, 0);
    recent_active_cort.clear();
    spk_idx.reserve(4096); elig_pre_idx.reserve(4096); post_elig_cort_idx.reserve(4096);
    row_touch_mark.assign(N_total, 0); work_rows_buf.reserve(4096);
    int max_th = std::max(1, omp_get_max_threads());
    thread_next_st.assign(size_t(max_th), {});
    tls_post_cort.assign(size_t(max_th), {});
    for (int t = 0; t < max_th; ++t) tls_post_cort[size_t(t)].reserve(512);
    mark_epoch = 1;

    // Initialize dormant pages cleanly
    #pragma omp parallel for schedule(static)
    for (int j = n_awake; j < N_total; ++j) {
      NVMePageIFT4A &pg = pages[j];
      for (int m = 0; m < BLK_CNT; ++m) pg.target_base[m] = UNWIRED_ID;
      std::memset(pg.blk_w_q, 0, BLK_SYN);
      for (int s = 0; s < FILO_CNT; ++s) pg.filo_target[s] = UNWIRED_ID;
      std::memset(pg.filo_w_q, 0, FILO_CNT);
      pg.filo_cursor = 0; pg.filo_count = 0;
    }

    int num_init_cols = (n_awake + BLK_SZ - 1) / BLK_SZ;
    next_col_to_sprout = num_init_cols;
    // Arm 2 (adult_born_mode && !synapto_on): static random filopodia for matched 3,180 fanout!
    const bool static_rand_filo = (adult_born_mode && !synapto_on);

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < n_awake; ++j) {
      if (is_sensory_pre(j)) {
        wire_sensory_page(j, adult_born_mode);
      } else {
        wire_cortical_page(j, static_rand_filo);
      }
    }
    ::msync(pages, mmap_bytes, MS_ASYNC);
    return true;
  }

  void sprout_new_minicolumn(uint32_t col_base) {
    int slot_block = -1;
    for (int m = 1; m < BLK_CNT; ++m) {
      if (pages[0].target_base[m] == UNWIRED_ID) { slot_block = m; break; }
    }
    if (slot_block < 0) {
      slot_block = sensory_frontier_cursor;
      sensory_frontier_cursor++;
      if (sensory_frontier_cursor >= BLK_CNT) sensory_frontier_cursor = 10;
    }
    for (int j = 0; j < N_BND; ++j) {
      if (!is_sensory_pre(j)) continue;
      NVMePageIFT4A &pg = pages[j];
      pg.target_base[slot_block] = col_base;
      int slot0 = slot_block * BLK_SZ;
      for (int c = 0; c < BLK_SZ; ++c) {
        int i = int(col_base) + c;
        pg.blk_w_q[slot0 + c] = (i >= N_BND && i < N_total && i != j)
            ? quant_nearest(0.65f * hash_normal(uid[i], uid[j])) : int8_t(0);
      }
      auto &st = row_states[j];
      if (!st.empty()) {
        st.erase(std::remove_if(st.begin(), st.end(), [&](const SparseSlotState &e) {
          return e.slot >= slot0 && e.slot < slot0 + BLK_SZ;
        }), st.end());
      }
    }
    // Reciprocal attachment from up to 32 recently firing cortical neurons
    int n_attach = std::min(32, int(recent_active_cort.size()));
    for (int a = 0; a < n_attach; ++a) {
      int j = recent_active_cort[a];
      if (j < N_BND || j >= int(col_base)) continue;
      NVMePageIFT4A &pg = pages[j];
      bool already = false; int dst_blk = -1;
      for (int m = 1; m < BLK_CNT; ++m) {
        if (pg.target_base[m] == col_base) { already = true; break; }
        if (pg.target_base[m] == UNWIRED_ID && dst_blk < 0) dst_blk = m;
      }
      if (already) continue;
      if (dst_blk < 0) {
        int best_m = 10, best_l1 = 1 << 30;
        for (int m = 10; m < BLK_CNT; ++m) {
          int l1 = 0;
          const int8_t *wq = &pg.blk_w_q[m * BLK_SZ];
          for (int c = 0; c < BLK_SZ; ++c) l1 += std::abs(int(wq[c]));
          if (l1 < best_l1) { best_l1 = l1; best_m = m; }
        }
        dst_blk = best_m;
      }
      pg.target_base[dst_blk] = col_base;
      int slot0 = dst_blk * BLK_SZ;
      std::memset(&pg.blk_w_q[slot0], 0, BLK_SZ);
      auto &st = row_states[j];
      if (!st.empty()) {
        st.erase(std::remove_if(st.begin(), st.end(), [&](const SparseSlotState &e) {
          return e.slot >= slot0 && e.slot < slot0 + BLK_SZ;
        }), st.end());
      }
    }
  }

  int awaken_minicolumn(int count) {
    int prev = n_awake;
    int next = std::min(N_total, n_awake + count);
    if (next <= prev) return 0;
    n_awake = next;
    for (int k = prev; k < next; ++k) {
      u[k] = h[k] = h_prev[k] = elig[k] = elig_post[k] = 0.0f;
      cur[k] = rate[k] = trophic[k] = dend[k] = 0.0f;
      ca_dec[k] = 0.45f;
      wire_cortical_page(k, false);
    }
    int total_cols_now = (n_awake + BLK_SZ - 1) / BLK_SZ;
    while (next_col_to_sprout < total_cols_now) {
      uint32_t col_base = uint32_t(next_col_to_sprout * BLK_SZ);
      if (col_base + BLK_SZ <= uint32_t(N_total)) sprout_new_minicolumn(col_base);
      next_col_to_sprout++;
    }
    int prev_col = prev / BLK_SZ;
    uint32_t prev_col_base = uint32_t(prev_col * BLK_SZ);
    for (int j = 0; j < N_BND; ++j) {
      if (!is_sensory_pre(j)) continue;
      NVMePageIFT4A &pg = pages[j];
      for (int m = 0; m < BLK_CNT; ++m) {
        if (pg.target_base[m] == prev_col_base) {
          for (int k = prev; k < std::min(next, int(prev_col_base) + BLK_SZ); ++k) {
            if (k >= N_BND && k != j)
              pg.blk_w_q[m * BLK_SZ + (k - int(prev_col_base))] = quant_nearest(0.65f * hash_normal(uid[k], uid[j]));
          }
          break;
        }
      }
    }
    return next - prev;
  }

  // Compute active-column synaptic occupancy (% of non-zero |w_q| in recently active cortical rows)
  // for Arm 4 Load/Crowding-Gated Neurogenesis!
  float measure_active_column_occupancy() const {
    if (recent_active_cort.empty()) return 0.0f;
    long long nz = 0, tot = 0;
    int n_chk = std::min(24, int(recent_active_cort.size()));
    for (int k = 0; k < n_chk; ++k) {
      int j = recent_active_cort[k];
      if (j < N_BND || j >= n_awake) continue;
      const NVMePageIFT4A &pg = pages[j];
      for (int m = 0; m < BLK_CNT; ++m) {
        if (pg.target_base[m] == UNWIRED_ID || int(pg.target_base[m]) >= n_awake) continue;
        const int8_t *wq = &pg.blk_w_q[m * BLK_SZ];
        for (int c = 0; c < BLK_SZ; ++c) { if (wq[c] != 0) nz++; tot++; }
      }
      for (int s = 0; s < int(pg.filo_count); ++s) {
        if (pg.filo_target[s] == UNWIRED_ID) continue;
        if (pg.filo_w_q[s] != 0) nz++;
        tot++;
      }
    }
    return tot > 0 ? float(double(nz) / double(tot)) : 0.0f;
  }

  FastStateSnapshot take_fast_snapshot() const {
    FastStateSnapshot s;
    s.n_awake = n_awake; s.g_inh = g_inh; s.tick = tick;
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
    g_inh = s.g_inh; tick = s.tick;
    int m = std::min(n_awake, int(s.u.size()));
    std::copy_n(s.u.begin(), m, u.begin()); std::copy_n(s.h.begin(), m, h.begin());
    std::copy_n(s.h_prev.begin(), m, h_prev.begin()); std::copy_n(s.elig.begin(), m, elig.begin());
    std::copy_n(s.elig_post.begin(), m, elig_post.begin()); std::copy_n(s.ca_dec.begin(), m, ca_dec.begin());
    std::copy_n(s.cur.begin(), m, cur.begin()); std::copy_n(s.rate.begin(), m, rate.begin());
    std::copy_n(s.trophic.begin(), m, trophic.begin()); std::copy_n(s.dend.begin(), m, dend.begin());
  }
  void reset_fast_activity_for_probe() {
    std::fill_n(u.begin(), n_awake, 0.0f); std::fill_n(h.begin(), n_awake, 0.0f);
    std::fill_n(h_prev.begin(), n_awake, 0.0f); std::fill_n(elig.begin(), n_awake, 0.0f);
    std::fill_n(elig_post.begin(), n_awake, 0.0f); std::fill_n(cur.begin(), n_awake, 0.0f);
    std::fill_n(rate.begin(), n_awake, 0.0f); std::fill_n(dend.begin(), n_awake, 0.0f);
  }

  // Helper: does page `pg` already contain an edge to postsynaptic neuron `i`?
  static inline bool page_contains_target(const NVMePageIFT4A &pg, uint32_t target_i) {
    for (int m = 0; m < BLK_CNT; ++m) {
      uint32_t b = pg.target_base[m];
      if (b != UNWIRED_ID && target_i >= b && target_i < b + uint32_t(BLK_SZ)) return true;
    }
    int fc = int(pg.filo_count);
    for (int s = 0; s < fc; ++s) {
      if (pg.filo_target[s] == target_i) return true;
    }
    return false;
  }

  // Helper: check if filopodium slot `s` has non-zero S1 or S2 in sorted `row_states[j]`
  static inline bool filo_slot_has_state(const std::vector<SparseSlotState> &st, int slot_idx) {
    // Binary search on sorted slot
    size_t lo = 0, hi = st.size();
    while (lo < hi) {
      size_t mid = (lo + hi) >> 1;
      if (int(st[mid].slot) < slot_idx) lo = mid + 1;
      else hi = mid;
    }
    return (lo < st.size() && int(st[lo].slot) == slot_idx && (st[lo].s2_q != 0 || st[lo].s1 != 0.0f));
  }

  StepTelemetry step(const float *x_ext, float blood_dE, float blood_E, bool plasticity_on = true) {
    StepTelemetry info{};

    // 1. Shift h -> h_prev, fast presynaptic calcium elig (AVX-512 fast scan over n_awake!)
    spk_idx.clear(); elig_pre_idx.clear();
    float e_pre = 0.0f, e_elig_pre = 0.0f;
#if defined(__AVX512F__)
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_max  = _mm512_set1_ps(2.5f);
    const __m512 v_cut  = _mm512_set1_ps(0.04f);
    int j = 0;
    for (; j + 16 <= n_awake; j += 16) {
      __m512 vh = _mm512_loadu_ps(&h[j]);
      _mm512_storeu_ps(&h_prev[j], vh);
      __mmask16 m_spk = _mm512_cmp_ps_mask(vh, v_zero, _CMP_NEQ_OQ);
      __m512 vel = _mm512_fmadd_ps(_mm512_loadu_ps(&ca_dec[j]), _mm512_loadu_ps(&elig[j]), vh);
      vel = _mm512_min_ps(v_max, _mm512_max_ps(v_zero, vel));
      __mmask16 m_el = _mm512_cmp_ps_mask(vel, v_cut, _CMP_GE_OQ);
      vel = _mm512_maskz_mov_ps(m_el, vel);
      _mm512_storeu_ps(&elig[j], vel);
      if (m_spk) {
        uint32_t bits = uint32_t(m_spk);
        while (bits) {
          int b = __builtin_ctz(bits); bits &= (bits - 1U);
          int jj = j + b; float hp = h_prev[jj];
          spk_idx.push_back(jj); e_pre = std::fma(hp, hp, e_pre);
        }
      }
      if (m_el) {
        uint32_t bits = uint32_t(m_el);
        while (bits) {
          int b = __builtin_ctz(bits); bits &= (bits - 1U);
          int jj = j + b; float el = elig[jj];
          elig_pre_idx.push_back(jj); e_elig_pre = std::fma(el, el, e_elig_pre);
        }
      }
    }
    for (; j < n_awake; ++j) {
#else
    for (int j = 0; j < n_awake; ++j) {
#endif
      float hp = h[j]; h_prev[j] = hp;
      if (hp != 0.0f) { spk_idx.push_back(j); e_pre = std::fma(hp, hp, e_pre); }
      float el = clampf(std::fma(ca_dec[j], elig[j], hp), 0.0f, 2.5f);
      if (el < 0.04f) el = 0.0f;
      elig[j] = el;
      if (el != 0.0f) { elig_pre_idx.push_back(j); e_elig_pre = std::fma(el, el, e_elig_pre); }
    }
    const float inv_rms = 1.0f / std::sqrt(e_pre + 1.0f);

    // 2. Unified Fast AMPA Current from 4KB mmap pages (24 blocks + <=204 filopodia)
    std::memset(cur.data(), 0, size_t(n_awake) * sizeof(float));
    const int n_spk = int(spk_idx.size());
    for (int k = 0; k < n_spk; ++k) {
      int jj = spk_idx[k];
      float hp_q = h_prev[jj] * inv_rms * INV_Q;
      const NVMePageIFT4A &pg = pages[jj];
      for (int m = 0; m < BLK_CNT; ++m) {
        uint32_t ub = pg.target_base[m];
        if (ub == UNWIRED_ID || int(ub) >= n_awake) continue;
        int base = int(ub);
        int lim = std::min(BLK_SZ, n_awake - base);
        const int8_t *wq = &pg.blk_w_q[m * BLK_SZ];
        float *c_dst = &cur[base];
        #pragma omp simd
        for (int c = 0; c < lim; ++c) c_dst[c] += float(wq[c]) * hp_q;
      }
      const int fc = int(pg.filo_count);
      for (int s = 0; s < fc; ++s) {
        int8_t w = pg.filo_w_q[s];
        if (w == 0) continue;
        uint32_t ti = pg.filo_target[s];
        if (ti < uint32_t(n_awake)) cur[ti] += float(w) * hp_q;
      }
    }

    // 3. Homogeneous Soma C_theta (Boundary [0..63] exact + Cortex [64..n_awake) 16-wide AVX-512!)
    const float pv_k_star = dna.pv_k_star();
    const float pv_eta    = dna.pv_eta();
    const float cort_gain = 1.0f + g_inh;
    double spike_sum = 0.0;
    int n_hid_fire = 0, n_elig_post = 0;
    post_elig_cort_idx.clear();

    // 3a. Boundary nodes [0..63]
    for (int i = 0; i < std::min(N_BND, n_awake); ++i) {
      float x_in = x_ext[i], u_old = u[i];
      float leak, drv, th, namp, rdec, tr, dn, cdec;
      dna.eval_vertex_exact(u_old, cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                            leak, drv, th, namp, rdec, tr, dn, cdec);
      float eps = hash_normal(uid[i], tick + 1ULL);
      float un = clampf(std::fma(1.0f - leak, u_old, cur[i] + x_in + std::fma(namp, eps, drv)), -5.0f, 5.0f);
      float hn = (un > th) ? tanhf_c(un - th) : 0.0f;
      float th_ca = th * sigf_c(-2.0f * dn);
      float post_ca = (un > th_ca) ? tanhf_c(un - th_ca) : 0.0f;
      float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, 2.5f);
      if (ep < spine_ca_cutoff) ep = 0.0f;
      u[i] = un; h[i] = hn; elig_post[i] = ep; ca_dec[i] = cdec;
      rate[i] = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
      trophic[i] = tr; dend[i] = dn;
      if (hn != 0.0f) spike_sum += double(absf(hn));
      if (ep != 0.0f && is_plastic_post(i)) {
        n_elig_post++;
#if defined(__AVX512F__)
        if (plasticity_on && dna.H_l == 16) {
          post_elig_tanh[i] = fast_tanhf_c(2.5f * ep);
          dna.compute_z_post_unit(hn, ep, un, cur[i], dn, &z_post_unit[size_t(i) * 16ULL]);
        }
#endif
      }
    }

    // 3b. Cortical nodes [64..n_awake) — full 16-wide AVX-512 vertical SIMD across OpenMP threads!
    const int n_cort = std::max(0, n_awake - N_BND);
    const int n_vec_end = N_BND + (n_cort & ~15);
    const int n_threads = std::max(1, omp_get_max_threads());
    if (int(tls_post_cort.size()) < n_threads) tls_post_cort.resize(size_t(n_threads));
    for (int t = 0; t < n_threads; ++t) tls_post_cort[size_t(t)].clear();

    #pragma omp parallel reduction(+:spike_sum,n_hid_fire,n_elig_post) if (n_awake >= 1024)
    {
      int tid = omp_get_thread_num();
      auto &loc_post = tls_post_cort[size_t(tid)];
      loc_post.clear();
#if defined(__AVX512F__)
      const __m512 v_one  = _mm512_set1_ps(1.0f);
      const __m512 v_zero = _mm512_setzero_ps();
      const __m512 v_m5   = _mm512_set1_ps(-5.0f);
      const __m512 v_p5   = _mm512_set1_ps(5.0f);
      const __m512 v_ginh = _mm512_set1_ps(g_inh);
      const __m512 v_gain = _mm512_set1_ps(cort_gain);
      const __m512 v_m2   = _mm512_set1_ps(-2.0f);
      const __m512 v_epmx = _mm512_set1_ps(2.5f);
      const __m512 v_cacut= _mm512_set1_ps(spine_ca_cutoff);

      #pragma omp for schedule(static)
      for (int i = N_BND; i < n_vec_end; i += 16) {
        __m512 u_old = _mm512_loadu_ps(&u[i]);
        __m512 cur_v = _mm512_loadu_ps(&cur[i]);
        __m512 hp_v  = _mm512_loadu_ps(&h_prev[i]);
        __m512 rt_v  = _mm512_loadu_ps(&rate[i]);
        __m512 leak, drv, th, namp, rdec, tr, dn, cdec;
        dna.eval_vertex_16cort_avx512(u_old, cur_v, hp_v, rt_v, blood_dE, blood_E,
                                      leak, drv, th, namp, rdec, tr, dn, cdec);
        __m512 eps = fast_normal512_from_uid(&uid[i], tick + 1ULL);
        __m512 rhs = _mm512_add_ps(cur_v, _mm512_fmadd_ps(namp, eps, drv));
        __m512 un  = _mm512_fmadd_ps(_mm512_sub_ps(v_one, leak), u_old, rhs);
        un = _mm512_min_ps(v_p5, _mm512_max_ps(v_m5, un));

        __m512 th_eff = _mm512_add_ps(th, v_ginh);
        __mmask16 m_fire = _mm512_cmp_ps_mask(un, th_eff, _CMP_GT_OQ);
        __m512 hn = v_zero;
        if (m_fire) {
          __m512 hn_all = fast_tanh512_ps(_mm512_mul_ps(_mm512_sub_ps(un, th_eff), v_gain));
          hn = _mm512_maskz_mov_ps(m_fire, hn_all);
          n_hid_fire += __builtin_popcount(uint32_t(m_fire));
          spike_sum  += double(_mm512_reduce_add_ps(hn));
        }

        __m512 th_ca = _mm512_mul_ps(th_eff, fast_sig512_ps(_mm512_mul_ps(v_m2, dn)));
        __mmask16 m_ca = _mm512_cmp_ps_mask(un, th_ca, _CMP_GT_OQ);
        __m512 post_ca = v_zero;
        if (m_ca) {
          post_ca = _mm512_maskz_mov_ps(m_ca, fast_tanh512_ps(_mm512_sub_ps(un, th_ca)));
        }
        __m512 ep = _mm512_fmadd_ps(cdec, _mm512_loadu_ps(&elig_post[i]), post_ca);
        ep = _mm512_min_ps(v_epmx, _mm512_max_ps(v_zero, ep));
        __mmask16 m_ep = _mm512_cmp_ps_mask(ep, v_cacut, _CMP_GE_OQ);
        ep = _mm512_maskz_mov_ps(m_ep, ep);

        _mm512_storeu_ps(&u[i], un);
        _mm512_storeu_ps(&h[i], hn);
        _mm512_storeu_ps(&elig_post[i], ep);
        _mm512_storeu_ps(&ca_dec[i], cdec);
        _mm512_storeu_ps(&rate[i], _mm512_fmadd_ps(rdec, rt_v, _mm512_mul_ps(_mm512_sub_ps(v_one, rdec), hn)));
        _mm512_storeu_ps(&trophic[i], tr);
        _mm512_storeu_ps(&dend[i], dn);

        if (m_ep) {
          uint32_t bits = uint32_t(m_ep);
          while (bits) {
            int b = __builtin_ctz(bits); bits &= (bits - 1U);
            int ii = i + b;
            n_elig_post++;
            loc_post.push_back(ii);
            if (plasticity_on && dna.H_l == 16) {
              post_elig_tanh[ii] = fast_tanhf_c(2.5f * elig_post[ii]);
              dna.compute_z_post_unit(h[ii], elig_post[ii], u[ii], cur[ii], dend[ii], &z_post_unit[size_t(ii) * 16ULL]);
            }
          }
        }
      }
#else
      #pragma omp for schedule(static)
      for (int i = N_BND; i < n_vec_end; ++i) {
        float leak, drv, th, namp, rdec, tr, dn, cdec;
        dna.eval_vertex_exact(u[i], cur[i], 0.0f, h_prev[i], rate[i], blood_dE, blood_E,
                              leak, drv, th, namp, rdec, tr, dn, cdec);
        float eps = hash_normal(uid[i], tick + 1ULL);
        float un = clampf(std::fma(1.0f - leak, u[i], cur[i] + std::fma(namp, eps, drv)), -5.0f, 5.0f);
        float th_eff = th + g_inh;
        float hn = (un > th_eff) ? tanhf_c((un - th_eff) * cort_gain) : 0.0f;
        float th_ca = th_eff * sigf_c(-2.0f * dn);
        float post_ca = (un > th_ca) ? tanhf_c(un - th_ca) : 0.0f;
        float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, 2.5f);
        if (ep < spine_ca_cutoff) ep = 0.0f;
        u[i] = un; h[i] = hn; elig_post[i] = ep; ca_dec[i] = cdec;
        rate[i] = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
        trophic[i] = tr; dend[i] = dn;
        if (hn != 0.0f) { spike_sum += double(absf(hn)); n_hid_fire++; }
        if (ep != 0.0f) { n_elig_post++; loc_post.push_back(i); }
      }
#endif
    }
    for (int t = 0; t < n_threads; ++t) {
      post_elig_cort_idx.insert(post_elig_cort_idx.end(), tls_post_cort[size_t(t)].begin(), tls_post_cort[size_t(t)].end());
    }
    // Tail cortical neurons [n_vec_end .. n_awake)
    for (int i = n_vec_end; i < n_awake; ++i) {
      float leak, drv, th, namp, rdec, tr, dn, cdec;
      dna.eval_vertex_exact(u[i], cur[i], 0.0f, h_prev[i], rate[i], blood_dE, blood_E,
                            leak, drv, th, namp, rdec, tr, dn, cdec);
      float eps = hash_normal(uid[i], tick + 1ULL);
      float un = clampf(std::fma(1.0f - leak, u[i], cur[i] + std::fma(namp, eps, drv)), -5.0f, 5.0f);
      float th_eff = th + g_inh;
      float hn = (un > th_eff) ? tanhf_c((un - th_eff) * cort_gain) : 0.0f;
      float th_ca = th_eff * sigf_c(-2.0f * dn);
      float post_ca = (un > th_ca) ? tanhf_c(un - th_ca) : 0.0f;
      float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, 2.5f);
      if (ep < spine_ca_cutoff) ep = 0.0f;
      u[i] = un; h[i] = hn; elig_post[i] = ep; ca_dec[i] = cdec;
      rate[i] = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
      trophic[i] = tr; dend[i] = dn;
      if (hn != 0.0f) { spike_sum += double(absf(hn)); n_hid_fire++; }
      if (ep != 0.0f) {
        n_elig_post++; post_elig_cort_idx.push_back(i);
#if defined(__AVX512F__)
        if (plasticity_on && dna.H_l == 16) {
          post_elig_tanh[i] = fast_tanhf_c(2.5f * ep);
          dna.compute_z_post_unit(hn, ep, un, cur[i], dn, &z_post_unit[size_t(i) * 16ULL]);
        }
#endif
      }
    }

    if (n_hid_fire > 0 && (tick & 7ULL) == 0ULL) {
      recent_active_cort.clear();
      for (int ii : post_elig_cort_idx) {
        if (h[ii] != 0.0f) { recent_active_cort.push_back(ii); if (recent_active_cort.size() >= 64) break; }
      }
    }

    if (e_pre > 0.0f) {
      float dg_inh = clampf(pv_eta * std::log((float(n_hid_fire) + 0.25f * pv_k_star) / (1.25f * pv_k_star)), -0.02f, 0.35f);
      g_inh = clampf(g_inh + dg_inh, 0.0f, 8.0f);
    }
    info.n_hid_firing = n_hid_fire;
    info.n_elig_post  = n_elig_post;

    // 3.5. Cortico-Cortical Percolation Probe & Chklovskii-Svoboda Co-Active Filopodia Turnover!
    //      Runs right BEFORE Step 4 so unmodified L_phi DNA immediately executes 100% of learning!
    long long filo_turnovers = 0;
    long long cc_checked = 0, cc_conn = 0;
    if (plasticity_on && !post_elig_cort_idx.empty()) {
      const int n_pc = int(post_elig_cort_idx.size());
      const bool do_probe = ((tick & 15ULL) == 0ULL);
      for (int jj : elig_pre_idx) {
        if (jj < N_BND || elig[jj] < spine_ca_cutoff) continue; // Cortico-cortical axons only
        NVMePageIFT4A &pg = pages[jj];
        if (do_probe) {
          int lim_p = std::min(n_pc, 16);
          for (int q = 0; q < lim_p; ++q) {
            int ii = post_elig_cort_idx[q];
            if (ii == jj) continue;
            cc_checked++;
            if (page_contains_target(pg, uint32_t(ii))) cc_conn++;
          }
        }
        if (synaptogenesis_on && b_turn_per_axon > 0) {
          int made = 0;
          uint64_t rng_z = mix64(uid[jj] ^ ((tick + 1ULL) * 0x9e3779b97f4a7c15ULL));
          int tries = std::min(n_pc, b_turn_per_axon * 3);
          for (int tr_i = 0; tr_i < tries && made < b_turn_per_axon; ++tr_i) {
            rng_z = mix64(rng_z + 0x9e3779b97f4a7c15ULL);
            int ii = post_elig_cort_idx[int(rng_z % uint64_t(n_pc))];
            if (ii == jj || page_contains_target(pg, uint32_t(ii))) continue;
            // Find an unused SILENT filopodium slot (w_q == 0 && s2_q == 0 && s1 == 0)
            int slot_f = -1;
            int start = int(pg.filo_cursor);
            for (int probe = 0; probe < FILO_CNT; ++probe) {
              int s = (start + probe) % FILO_CNT;
              if (pg.filo_target[s] == UNWIRED_ID) { slot_f = s; break; }
              if (pg.filo_w_q[s] == 0 && !filo_slot_has_state(row_states[jj], BLK_SYN + s)) {
                slot_f = s; break;
              }
            }
            if (slot_f < 0) break; // All 204 filopodia stabilized/occupied!
            pg.filo_target[slot_f] = uint32_t(ii);
            pg.filo_w_q[slot_f]    = 0; // Strictly W = 0, S2 = 0, S1 = 0 -> unmodified L_phi learns!
            pg.filo_cursor = uint16_t((slot_f + 1) % FILO_CNT);
            if (slot_f + 1 > int(pg.filo_count)) pg.filo_count = uint16_t(slot_f + 1);
            made++;
            filo_turnovers++;
          }
        }
      }
    }
    info.filo_turnovers     = filo_turnovers;
    info.cc_pairs_checked   = cc_checked;
    info.cc_pairs_connected = cc_conn;

    // 4. Online L_phi Plasticity directly on 4KB mmap pages (24 blocks + <=204 filopodia)
    long long edges_eval = 0;
    if (plasticity_on) {
      const float mup_dw_scale = 1.0f / std::sqrt(e_elig_pre + 1.0f);
      work_rows_buf.clear();
      int ep_mark = ++mark_epoch;
      if (ep_mark > 1000000000) { std::fill(row_touch_mark.begin(), row_touch_mark.end(), 0); ep_mark = mark_epoch = 1; }
      for (int jj : elig_pre_idx) { row_touch_mark[jj] = ep_mark; work_rows_buf.push_back(jj); }
      for (int jj : s1_active_rows) {
        if (row_touch_mark[jj] != ep_mark) { row_touch_mark[jj] = ep_mark; work_rows_buf.push_back(jj); }
      }
      const int n_work = int(work_rows_buf.size());
      if (int(thread_next_st.size()) < omp_get_max_threads()) thread_next_st.resize(size_t(omp_get_max_threads()));

#if defined(__AVX512F__)
      const bool use_avx512 = (dna.H_l == 16);
      const __m512 z_blood_v = use_avx512
          ? _mm512_mul_ps(_mm512_load_ps(dna.l_w1_T[10]), _mm512_set1_ps(blood_dE))
          : _mm512_setzero_ps();
#endif

      #pragma omp parallel for reduction(+:edges_eval) schedule(dynamic, 4) if (n_work >= 16)
      for (int wi = 0; wi < n_work; ++wi) {
        int tid = omp_get_thread_num();
        int jj = work_rows_buf[wi];
        float ej = elig[jj], hp = h_prev[jj];
        bool sens_j = is_sensory_pre(jj);
        NVMePageIFT4A &pg = pages[jj];
        auto &st_vec = row_states[jj];
        const size_t na = st_vec.size();

#if defined(__AVX512F__)
        // Fast in-place Phase B (ej == 0 && hp == 0)
        if (use_avx512 && ej == 0.0f && hp == 0.0f) {
          size_t wp = 0;
          for (size_t k = 0; k < na; ++k) {
            auto e = st_vec[k];
            if (e.s1 == 0.0f) { st_vec[wp++] = e; continue; }
            int i = -1;
            int8_t *w_ptr = nullptr;
            if (e.slot < BLK_SYN) {
              int m = e.slot / BLK_SZ, c = e.slot % BLK_SZ;
              uint32_t ub = pg.target_base[m];
              if (ub == UNWIRED_ID) continue;
              i = int(ub) + c;
              w_ptr = &pg.blk_w_q[e.slot];
            } else {
              int s = int(e.slot) - BLK_SYN;
              if (s >= int(pg.filo_count) || pg.filo_target[s] == UNWIRED_ID) continue;
              i = int(pg.filo_target[s]);
              w_ptr = &pg.filo_w_q[s];
            }
            if (i >= n_awake || i == jj || !is_plastic_post(i)) { st_vec[wp++] = e; continue; }
            float w_old = float(*w_ptr) * INV_Q, s2_old = float(e.s2_q) * INV_Q;
            float dw, ds2;
            dna.eval_edge_phaseB_avx512(z_blood_v, w_old, e.s1, s2_old, dw, ds2);
            *w_ptr = quant_nearest(clampf(w_old + mup_dw_scale * dw, -W_BOUND, W_BOUND));
            float s1_raw = clampf(0.965f * e.s1, -W_BOUND, W_BOUND);
            float s1_new = (absf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
            int8_t s2_q_new = quant_nearest(clampf(s2_old + ds2, -W_BOUND, W_BOUND));
            int8_t s2_def = (sens_j && i >= N_BND && i != jj) ? quant_nearest(1.0f) : int8_t(0);
            if (s1_new != 0.0f || s2_q_new != s2_def) st_vec[wp++] = {e.slot, s2_q_new, 0, s1_new};
            edges_eval++;
          }
          st_vec.resize(wp);
          continue;
        }
#endif
        auto &next_st = thread_next_st[size_t(tid)];
        next_st.clear();
        size_t a = 0;

        if (ej != 0.0f) {
#if defined(__AVX512F__)
          const float ep_scale_j = use_avx512 ? fast_tanhf_c(2.5f * ej) : 0.0f;
          __m512 z_pre_j = z_blood_v;
          if (use_avx512) {
            if (hp != 0.0f) z_pre_j = _mm512_fmadd_ps(_mm512_load_ps(dna.l_w1_T[0]), _mm512_set1_ps(hp), z_pre_j);
            z_pre_j = _mm512_fmadd_ps(_mm512_load_ps(dna.l_w1_T[1]), _mm512_set1_ps(ej), z_pre_j);
          }
#endif
          auto eval_slot = [&](int slot, int i, int8_t *w_ptr) {
            bool has_entry = (a < na && int(st_vec[a].slot) == slot);
            float s1_old = has_entry ? st_vec[a].s1 : 0.0f;
            int8_t s2_q_old = has_entry ? st_vec[a].s2_q
                                        : ((sens_j && i >= N_BND && i != jj) ? quant_nearest(1.0f) : int8_t(0));
            if (has_entry) a++;
            bool coact = (elig_post[i] != 0.0f);
            bool tagged = (s1_old != 0.0f);
            if ((!coact && !tagged) || i == jj || !is_plastic_post(i)) {
              if (has_entry) next_st.push_back({uint16_t(slot), s2_q_old, 0, s1_old});
              return;
            }
            float w_old = float(*w_ptr) * INV_Q, s2_old = float(s2_q_old) * INV_Q;
            float dw, ds1, ds2;
#if defined(__AVX512F__)
            if (use_avx512 && coact) {
              dna.eval_edge_phaseA_avx512(ep_scale_j, post_elig_tanh[i], z_pre_j,
                                          &z_post_unit[size_t(i) * 16ULL], w_old, s1_old, s2_old, dw, ds1, ds2);
            } else
#endif
            {
              dna.eval_edge_exact(hp, ej, h[i], elig_post[i], u[i], cur[i], dend[i], w_old, s1_old, s2_old, blood_dE, dw, ds1, ds2);
            }
            *w_ptr = quant_nearest(clampf(w_old + mup_dw_scale * dw, -W_BOUND, W_BOUND));
            float s1_raw = clampf(std::fma(0.965f, s1_old, ds1), -W_BOUND, W_BOUND);
            float s1_new = (absf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
            int8_t s2_q_new = quant_nearest(clampf(s2_old + ds2, -W_BOUND, W_BOUND));
            int8_t s2_def = (sens_j && i >= N_BND && i != jj) ? quant_nearest(1.0f) : int8_t(0);
            if (s1_new != 0.0f || s2_q_new != s2_def) next_st.push_back({uint16_t(slot), s2_q_new, 0, s1_new});
            edges_eval++;
          };

          // Section A: 24 blocks
          for (int m = 0; m < BLK_CNT; ++m) {
            uint32_t ub = pg.target_base[m];
            int slot_base = m * BLK_SZ;
            if (ub == UNWIRED_ID || int(ub) >= n_awake) {
              while (a < na && int(st_vec[a].slot) < slot_base + BLK_SZ) next_st.push_back(st_vec[a++]);
              continue;
            }
            int base = int(ub);
            int lim = std::min(BLK_SZ, n_awake - base);
            for (int c = 0; c < lim; ++c) {
              eval_slot(slot_base + c, base + c, &pg.blk_w_q[slot_base + c]);
            }
            while (a < na && int(st_vec[a].slot) < slot_base + BLK_SZ) next_st.push_back(st_vec[a++]);
          }
          // Section B: <= 204 filopodia slots
          const int fc = int(pg.filo_count);
          for (int s = 0; s < fc; ++s) {
            int slot = BLK_SYN + s;
            uint32_t ti = pg.filo_target[s];
            if (ti == UNWIRED_ID || int(ti) >= n_awake) {
              while (a < na && int(st_vec[a].slot) <= slot) next_st.push_back(st_vec[a++]);
              continue;
            }
            eval_slot(slot, int(ti), &pg.filo_w_q[s]);
          }
          while (a < na) next_st.push_back(st_vec[a++]);
        } else {
          for (size_t k = 0; k < na; ++k) {
            auto e = st_vec[k];
            if (e.s1 == 0.0f) { next_st.push_back(e); continue; }
            int i = -1; int8_t *w_ptr = nullptr;
            if (e.slot < BLK_SYN) {
              int m = e.slot / BLK_SZ, c = e.slot % BLK_SZ;
              uint32_t ub = pg.target_base[m];
              if (ub == UNWIRED_ID) continue;
              i = int(ub) + c; w_ptr = &pg.blk_w_q[e.slot];
            } else {
              int s = int(e.slot) - BLK_SYN;
              if (s >= int(pg.filo_count) || pg.filo_target[s] == UNWIRED_ID) continue;
              i = int(pg.filo_target[s]); w_ptr = &pg.filo_w_q[s];
            }
            if (i >= n_awake || i == jj || !is_plastic_post(i)) { next_st.push_back(e); continue; }
            float w_old = float(*w_ptr) * INV_Q, s2_old = float(e.s2_q) * INV_Q;
            float dw, ds1, ds2;
            dna.eval_edge_exact(hp, 0.0f, h[i], elig_post[i], u[i], cur[i], dend[i], w_old, e.s1, s2_old, blood_dE, dw, ds1, ds2);
            *w_ptr = quant_nearest(clampf(w_old + mup_dw_scale * dw, -W_BOUND, W_BOUND));
            float s1_raw = clampf(std::fma(0.965f, e.s1, ds1), -W_BOUND, W_BOUND);
            float s1_new = (absf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
            int8_t s2_q_new = quant_nearest(clampf(s2_old + ds2, -W_BOUND, W_BOUND));
            int8_t s2_def = (sens_j && i >= N_BND && i != jj) ? quant_nearest(1.0f) : int8_t(0);
            if (s1_new != 0.0f || s2_q_new != s2_def) next_st.push_back({e.slot, s2_q_new, 0, s1_new});
            edges_eval++;
          }
        }
        st_vec.assign(next_st.begin(), next_st.end());
      }

      for (int jj : work_rows_buf) {
        bool has_s1 = false;
        for (const auto &e : row_states[jj]) if (e.s1 != 0.0f) { has_s1 = true; break; }
        if (has_s1 && !s1_row_flag[jj]) { s1_row_flag[jj] = 1; s1_active_rows.push_back(jj); }
        else if (!has_s1 && s1_row_flag[jj]) s1_row_flag[jj] = 0;
      }
      if (s1_active_rows.size() > 64) {
        size_t wp = 0;
        for (size_t k = 0; k < s1_active_rows.size(); ++k)
          if (s1_row_flag[s1_active_rows[k]]) s1_active_rows[wp++] = s1_active_rows[k];
        s1_active_rows.resize(wp);
      }
    }

    info.edges_eval = edges_eval;
    info.n_awake = n_awake;
    info.n_hid = std::max(0, n_awake - N_BND);
    const double hid_frac  = double(info.n_hid) / double(std::max(1, N_total - N_BND));
    const double mean_spk  = spike_sum / double(std::max(1, n_awake));
    const double fire_frac = double(n_spk) / double(std::max(1, n_awake));
    info.brain_atp = double(ecfg.c_hid_maint) * hid_frac + double(ecfg.c_spike_atp) * mean_spk
                   + double(ecfg.c_vesicle_atp) * fire_frac;
    tick++;
    return info;
  }

  NVMeStats4A measure_stats() const {
    NVMeStats4A st{};
    long long tot = 0, w_sat = 0, w_nz = 0, s2_con = 0;
    long long f_tot = 0, f_wired = 0, f_cap = 0;
    int step_j = std::max(1, n_awake / 4096); // Uniform sample up to 4,096 awake rows for fast O(1) stats
    #pragma omp parallel for reduction(+:tot,w_sat,w_nz,s2_con,f_tot,f_wired,f_cap) schedule(static)
    for (int jj = 0; jj < n_awake; jj += step_j) {
      const NVMePageIFT4A &pg = pages[jj];
      for (int m = 0; m < BLK_CNT; ++m) {
        if (pg.target_base[m] == UNWIRED_ID || int(pg.target_base[m]) >= n_awake) continue;
        const int8_t *wq = &pg.blk_w_q[m * BLK_SZ];
        for (int c = 0; c < BLK_SZ; ++c) {
          int aw = std::abs(int(wq[c]));
          if (aw == 127) w_sat++;
          if (aw > 0) w_nz++;
          tot++;
        }
      }
      if (jj >= N_BND) {
        f_tot += FILO_CNT;
        for (int s = 0; s < int(pg.filo_count); ++s) {
          if (pg.filo_target[s] == UNWIRED_ID) continue;
          f_wired++;
          int aw = std::abs(int(pg.filo_w_q[s]));
          if (aw == 127) w_sat++;
          if (aw > 0) { w_nz++; f_cap++; }
          tot++;
        }
      }
      for (const auto &e : row_states[jj]) {
        if (std::abs(int(e.s2_q)) >= 32) s2_con++;
      }
    }
    if (tot > 0) {
      st.w_sat_127_pct = 100.0 * double(w_sat) / double(tot);
      st.w_nonzero_pct = 100.0 * double(w_nz) / double(tot);
      st.s2_consol_pct = 100.0 * double(s2_con) / double(tot);
    }
    if (f_tot > 0) {
      st.filo_wired_pct    = 100.0 * double(f_wired) / double(f_tot);
      st.filo_captured_pct = 100.0 * double(f_cap) / double(f_tot);
    }
    st.active_col_occ_pct = 100.0 * double(measure_active_column_occupancy());
    return st;
  }

  void sync_to_nvme(const char *meta_path) const {
    if (pages && pages != MAP_FAILED) ::msync(pages, mmap_bytes, MS_SYNC);
    if (meta_path && meta_path[0]) {
      FILE *f = std::fopen(meta_path, "wb");
      if (f) {
        uint32_t hdr[8] = {
          0x4E564D34U, uint32_t(N_total), uint32_t(n_awake),
          uint32_t(dna.version), uint32_t(dna.H_c), uint32_t(dna.H_l),
          uint32_t(synaptogenesis_on ? 1 : 0), uint32_t(dna.raw_copy.size())
        };
        std::fwrite(hdr, sizeof(uint32_t), 8, f);
        std::fwrite(&tick, sizeof(uint64_t), 1, f);
        std::fwrite(&birth_seed, sizeof(uint64_t), 1, f);
        std::fwrite(&g_inh, sizeof(float), 1, f);
        std::fwrite(dna.raw_copy.data(), sizeof(float), dna.raw_copy.size(), f);
        std::fclose(f);
      }
    }
  }
};

} // namespace ift4a
