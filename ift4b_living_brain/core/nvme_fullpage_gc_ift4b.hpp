#pragma once
// ============================================================================
// Starship IFT-4B — De-Crutched Adult-Scale (N = 65,536 & 262,144) NVMe Brain:
//   1. Zero C++ neurogenesis heuristics (100% Adult-Born from t = 0)
//   2. Homogeneous Zero-Weight Garbage-Collected 4,096 B NVMe Page:
//      - Direct motor readout header [48..63] (16 B)
//      - 32 re-assignable 64-neuron micro-tiles (2,048 synapses) +
//        380 individual addressable dynamic slots (380 synapses) = 2,444 syn/page
//      - Unified mathematical-zero GC: ANY slot or micro-tile with
//        (W_q == 0 && S2_q == 0 && S1 == 0) is a free reusable slot!
//      - S1-protected: newly touched W_q == 0 slots with live S1 != 0 are
//        NEVER wiped before 2nd coincidence can cross 0.5 LSB!
//      - Dynamic contact gated strictly by active firing (h[j] > 0) or
//        neuromodulatory salience (|blood_dE| > 0.02).
//   3. Surface Sensory Portal ([64 .. 2,112), 2,048 neurons with full 48-ch
//      overlap) + Sensory-Shielded Deep Association Interior ([2,112 .. N))
//      seeded with weak plastic cortico-cortical synapses (s2 = 0) so deep
//      interior receives real multi-hop currents from tick 1 without prose flood.
//   4. Strictly ZERO DNA edits, ZERO DNA evolution (frozen 1,992 B v14 DNA).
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

namespace ift4b {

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
static constexpr int      BND_MOT_SZ      = 16;                  // [48..63]
static constexpr int      TILE_CNT        = 32;
static constexpr int      TILE_SZ         = 64;
static constexpr int      TILE_SYN        = TILE_CNT * TILE_SZ;  // 2,048
static constexpr int      DYN_CAP         = 380;
static constexpr int      SLOT_TILE_OFF   = BND_MOT_SZ;          // 16
static constexpr int      SLOT_DYN_OFF    = BND_MOT_SZ + TILE_SYN; // 2,064
static constexpr int      PAGE_FANOUT     = SLOT_DYN_OFF + DYN_CAP; // 2,444
static constexpr int      PORTAL_NEURONS  = 2048;                // 32 tiles x 64
static constexpr uint32_t UNWIRED_ID      = 0xFFFFFFFFU;

static constexpr int GEOM_SCATTERED      = 0;
static constexpr int GEOM_SURFACE_PORTAL = 1;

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
  __m512 zero = _mm512_setzero_ps();
  __m512 mx   = _mm512_max_ps(x, zero);
  __m512 ax   = _mm512_andnot_ps(_mm512_set1_ps(-0.0f), x);
  __m512 y    = fast_exp512_ps(_mm512_sub_ps(zero, _mm512_min_ps(ax, _mm512_set1_ps(16.0f))));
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
static inline __m512 fast_normal512_from_uid(const uint64_t *uid16, uint64_t t1) {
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
    __m512i s0 = _mm512_and_si512(z, mask16);
    __m512i s1 = _mm512_and_si512(_mm512_srli_epi64(z, 16), mask16);
    __m512i s2 = _mm512_and_si512(_mm512_srli_epi64(z, 32), mask16);
    __m512i s3 = _mm512_srli_epi64(z, 48);
    __m512i sum = _mm512_add_epi64(_mm512_add_epi64(s0, s1), _mm512_add_epi64(s2, s3));
    alignas(64) uint64_t tmp[8];
    _mm512_store_si512(tmp, sum);
    for (int k = 0; k < 8; ++k) out[half * 8 + k] = (float(tmp[k]) - 131070.0f) * (1.0f / 37837.22f);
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
  int H_c = 16, H_l = 16, version = DNA_V14;
  alignas(64) float c_w1[MAX_H * C_IN];
  alignas(64) float c_w2[C_OUT * MAX_H];
  alignas(64) float l_w1[MAX_H * L_IN];
  alignas(64) float l_w2[L_OUT * MAX_H];
  alignas(64) float c_w1_T[C_IN][16];
  alignas(64) float l_w1_T[L_IN][16];
  float pv_p[2] = {0.0f, 0.0f};
  std::vector<float> raw_copy;

  void decode(const float *raw, int hc, int hl) {
    H_c = hc; H_l = hl; version = DNA_V14;
    int total = hc * (C_IN + C_OUT) + hl * (L_IN + L_OUT) + 2;
    raw_copy.assign(raw, raw + total);
    int off = 0;
    for (int i = 0; i < H_c * C_IN; ++i)  c_w1[i] = raw[off++];
    for (int i = 0; i < C_OUT * H_c; ++i) c_w2[i] = raw[off++];
    for (int i = 0; i < H_l * L_IN; ++i)  l_w1[i] = raw[off++];
    for (int i = 0; i < L_OUT * H_l; ++i) l_w2[i] = raw[off++];
    pv_p[0] = raw[off++];
    pv_p[1] = raw[off++];
    if (H_c == 16)
      for (int j = 0; j < C_IN; ++j)
        for (int h = 0; h < 16; ++h) c_w1_T[j][h] = c_w1[h * C_IN + j];
    if (H_l == 16)
      for (int j = 0; j < L_IN; ++j)
        for (int h = 0; h < 16; ++h) l_w1_T[j][h] = l_w1[h * L_IN + j];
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
      for (int q = 0; q < C_OUT; ++q)
        o[q] = _mm512_fmadd_ps(_mm512_set1_ps(c_w2[q * H_c + h]), a, o[q]);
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
  float E_init, E_cap, E_export, E_food, E_toxin;
  float C_basal, C_speak_ATP, speak_th;
  float c_hid_maint, c_spike_atp, c_vesicle_atp;
  float mitosis_cost, apoptosis_th;
};

struct StepTelemetry4B {
  double    brain_atp = 0.0;
  int       n_awake = 0;
  int       n_hid_firing = 0;
  int       n_deep_firing = 0;
  int       n_elig_post = 0;
  int       n_deep_elig_post = 0;
  double    mean_abs_cur_deep = 0.0;
  long long edges_eval = 0;
  long long gc_dyn_assigns = 0;
  long long gc_tile_assigns = 0;
  long long cc_pairs_checked = 0;
  long long cc_pairs_connected = 0;
};

struct S1Entry { int col; float val; };

struct FastStateSnapshot {
  int n_awake = 0;
  float g_inh = 0.0f;
  uint64_t tick = 0;
  std::vector<float> u, h, h_prev, elig, elig_post, ca_dec, cur, rate, trophic, dend;
};

// ============================================================================
// Engine A: Exact Dense v14 Parity Brain (Check 1: 0.000e+00 Parity Gate)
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
    dna.decode(dna_raw, hc, hl); ecfg = cfg;
    tick = 0; g_inh = 0.0f; birth_seed = seed ? seed : 0x123456789abcdef1ULL;
    int n_init = std::min(N_max, N_BND + n_init_hid);
    size_t nn = size_t(N_max) * size_t(N_max);
    W_q.assign(nn, 0); S2_q.assign(nn, 0);
    s1_rows.assign(N_max, {}); s1_active_rows.clear(); s1_row_flag.assign(N_max, 0);
    u.assign(N_max, 0); h.assign(N_max, 0); h_prev.assign(N_max, 0);
    elig.assign(N_max, 0); elig_post.assign(N_max, 0); ca_dec.assign(N_max, 0.45f);
    cur.assign(N_max, 0); rate.assign(N_max, 0); trophic.assign(N_max, 0); dend.assign(N_max, 0);
    uid.resize(N_max); alive.assign(N_max, 0); active_idx.clear();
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

  StepTelemetry4B step(const float *x_ext, float blood_dE, float blood_E, bool plasticity_on = true) {
    StepTelemetry4B info{};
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
    const float inv_rms   = 1.0f / std::sqrt(e_pre + 1.0f);
    const float cur_scale = INV_Q * inv_rms;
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
    info.n_awake = n_awake; info.n_hid_firing = n_hid_fire;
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
// Engine B: Exact 4,096 B Homogeneous Zero-Weight GC NVMe/mmap Adult Brain
// ============================================================================
struct alignas(4096) NVMePageIFT4B {
  int8_t   bnd_w_q[BND_MOT_SZ];   //   16 B: motor [48..55] + spk + prop + glottis [63]
  uint16_t dyn_count;             //    2 B: active high-water mark in [0..DYN_CAP]
  uint16_t dyn_cursor;            //    2 B: circular zero-weight GC cursor
  uint32_t tile_base[TILE_CNT];   //  128 B: 32 re-assignable 64-neuron micro-tiles
  int8_t   tile_w_q[TILE_SYN];    // 2048 B: 32 x 64 = 2,048 int8 synapses
  uint32_t dyn_target[DYN_CAP];   // 1520 B: 380 individual addressable dynamic targets
  int8_t   dyn_w_q[DYN_CAP];      //  380 B: 380 individual int8 synapses
};
static_assert(sizeof(NVMePageIFT4B) == 4096, "NVMePageIFT4B must be exact 4096 B");

struct SparseSlotState {
  uint16_t slot; // [0..15] bnd, [16..2063] tile, [2064..2443] dyn
  int8_t   s2_q;
  int8_t   pad;
  float    s1;
};

struct NVMeStats4B {
  double w_sat_127_pct = 0.0;
  double w_nonzero_pct = 0.0;
  double s2_consol_pct = 0.0;
  double dyn_captured_pct = 0.0;
  double gc_free_tile_pct = 0.0;
};

struct AdultNVMeGCBrainIFT4B {
  int  N_total = 262144;
  int  n_portal = PORTAL_NEURONS; // [64 .. 64 + n_portal) = Surface Sensory Portal
  int  deep_start = N_BND + PORTAL_NEURONS; // [2,112 .. N_total) = Deep Association Interior
  int  geom_mode = GEOM_SURFACE_PORTAL;
  bool gc_dynamic_on = false;
  int  b_turn_per_axon = 4;
  float g_inh = 0.0f;
  float spine_ca_cutoff = 0.20f;
  uint64_t tick = 0;
  uint64_t birth_seed = 0;
  Pure2CellDNAV14 dna;
  EnergyConfig ecfg;

  int fd = -1;
  size_t mmap_bytes = 0;
  NVMePageIFT4B *pages = nullptr;

  std::vector<std::vector<SparseSlotState>> row_states;
  std::vector<int> s1_active_rows;
  std::vector<uint8_t> s1_row_flag;

  std::vector<float> u, h, h_prev, elig, elig_post, ca_dec, cur, rate, trophic, dend;
  std::vector<float> post_elig_tanh, z_post_unit;
  std::vector<uint64_t> uid;
  std::vector<int> spk_idx, elig_pre_idx, post_elig_cort_idx;
  std::vector<int> row_touch_mark, work_rows_buf;
  std::vector<std::vector<SparseSlotState>> thread_next_st;
  std::vector<std::vector<int>> tls_post_cort;
  int mark_epoch = 1;

  ~AdultNVMeGCBrainIFT4B() { close_mmap(); }

  void close_mmap() {
    if (pages && pages != MAP_FAILED) {
      ::msync(pages, mmap_bytes, MS_SYNC);
      ::munmap(pages, mmap_bytes);
      pages = nullptr;
    }
    if (fd >= 0) { ::close(fd); fd = -1; }
  }

  // Pure Adult-Born Initialization (ZERO C++ neurogenesis heuristics!)
  bool init_adult(const char *nvme_path, int n_total, int geometry_mode,
                  bool dynamic_gc_on, int b_turn,
                  const float *dna_raw, int hc, int hl,
                  uint64_t seed, EnergyConfig cfg, float ca_cut = 0.20f) {
    close_mmap();
    N_total = n_total;
    n_portal = std::min(PORTAL_NEURONS, std::max(64, N_total - N_BND));
    deep_start = N_BND + n_portal;
    geom_mode = geometry_mode;
    gc_dynamic_on = dynamic_gc_on;
    b_turn_per_axon = b_turn;
    spine_ca_cutoff = ca_cut;
    dna.decode(dna_raw, hc, hl);
    ecfg = cfg;
    tick = 0; g_inh = 0.0f;
    birth_seed = seed ? seed : 0x123456789abcdef1ULL;

    mmap_bytes = size_t(N_total) * NVME_PAGE_BYTES;
    fd = ::open(nvme_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) return false;
    if (::ftruncate(fd, off_t(mmap_bytes)) != 0) { ::close(fd); fd = -1; return false; }
    void *ptr = ::mmap(nullptr, mmap_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) { ::close(fd); fd = -1; return false; }
    pages = static_cast<NVMePageIFT4B *>(ptr);
    ::madvise(pages, mmap_bytes, MADV_WILLNEED);

    u.assign(N_total, 0.0f); h.assign(N_total, 0.0f); h_prev.assign(N_total, 0.0f);
    elig.assign(N_total, 0.0f); elig_post.assign(N_total, 0.0f); ca_dec.assign(N_total, 0.45f);
    cur.assign(N_total, 0.0f); rate.assign(N_total, 0.0f); trophic.assign(N_total, 0.0f);
    dend.assign(N_total, 0.0f);
    post_elig_tanh.assign(N_total, 0.0f);
    z_post_unit.assign(size_t(N_total) * 16ULL, 0.0f);
    uid.resize(N_total);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N_total; ++i)
      uid[i] = mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));

    row_states.assign(N_total, {});
    s1_active_rows.clear(); s1_row_flag.assign(N_total, 0);
    spk_idx.reserve(4096); elig_pre_idx.reserve(4096); post_elig_cort_idx.reserve(4096);
    row_touch_mark.assign(N_total, 0); work_rows_buf.reserve(4096);
    int max_th = std::max(1, omp_get_max_threads());
    thread_next_st.assign(size_t(max_th), {});
    tls_post_cort.assign(size_t(max_th), {});
    for (int t = 0; t < max_th; ++t) tls_post_cort[size_t(t)].reserve(512);
    mark_epoch = 1;

    const int n_cort_tiles = (N_total - N_BND) / TILE_SZ;
    const int n_portal_tiles = n_portal / TILE_SZ; // 32
    const int n_deep_tiles = std::max(0, n_cort_tiles - n_portal_tiles);

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < N_total; ++j) {
      NVMePageIFT4B &pg = pages[j];
      std::memset(pg.bnd_w_q, 0, BND_MOT_SZ);
      std::memset(pg.tile_w_q, 0, TILE_SYN);
      std::memset(pg.dyn_w_q, 0, DYN_CAP);
      for (int m = 0; m < TILE_CNT; ++m) pg.tile_base[m] = UNWIRED_ID;
      for (int s = 0; s < DYN_CAP; ++s) pg.dyn_target[s] = UNWIRED_ID;
      pg.dyn_count = 0; pg.dyn_cursor = 0;

      if (is_sensory_pre(j)) {
        if (geom_mode == GEOM_SURFACE_PORTAL) {
          // Arm B & Arm C: Full 48-channel overlap onto Surface Sensory Portal [64 .. 2,112)
          for (int m = 0; m < n_portal_tiles && m < TILE_CNT; ++m) {
            uint32_t base = uint32_t(N_BND + m * TILE_SZ);
            pg.tile_base[m] = base;
            for (int c = 0; c < TILE_SZ; ++c) {
              int i = int(base) + c;
              pg.tile_w_q[m * TILE_SZ + c] = quant_nearest(0.65f * hash_normal(uid[i], uid[j]));
            }
          }
        } else {
          // Arm A: Scattered adult sensory baseline across all [64 .. N_total)
          uint32_t picked[TILE_CNT]; int np = 0;
          uint64_t z = mix64(uid[j] ^ 0x3C6EF372FE94F82BULL);
          for (int att = 0; att < 512 && np < TILE_CNT; ++att) {
            z = mix64(z + 0x9e3779b97f4a7c15ULL);
            uint32_t base = uint32_t(N_BND + int(z % uint64_t(n_cort_tiles)) * TILE_SZ);
            bool dup = false;
            for (int k = 0; k < np; ++k) if (picked[k] == base) { dup = true; break; }
            if (!dup) picked[np++] = base;
          }
          std::sort(picked, picked + np);
          for (int m = 0; m < np; ++m) {
            pg.tile_base[m] = picked[m];
            for (int c = 0; c < TILE_SZ; ++c) {
              int i = int(picked[m]) + c;
              pg.tile_w_q[m * TILE_SZ + c] = quant_nearest(0.65f * hash_normal(uid[i], uid[j]));
            }
          }
          uint64_t span = uint64_t(N_total - N_BND);
          for (int s = 0; s < DYN_CAP; ++s) {
            z = mix64(z + 0x9e3779b97f4a7c15ULL);
            int i = N_BND + int(z % span);
            pg.dyn_target[s] = uint32_t(i);
            pg.dyn_w_q[s]    = quant_nearest(0.65f * hash_normal(uid[i], uid[j]));
          }
          pg.dyn_count = DYN_CAP;
        }
      } else if (j >= N_BND) {
        // Cortical neuron j:
        // Pick 32 DISTINCT cortical 64-neuron tiles.
        // In Surface-Portal geometry (Arm B & C):
        //   - Tiles 0..7   (512 syn): Surface Portal [64..2,112) (local associative scaffold)
        //   - Tiles 8..23  (1,024 syn): Deep Association Interior [2,112..N_total) with weak
        //     embryonic plastic cortico-cortical seed weights (sigma=0.45, s2=0) so deep interior
        //     receives genuine multi-hop currents from tick 1 without raw prose flood!
        //   - Tiles 24..31 (512 syn): Pure zero-weight free GC tiles (or static random in Arm B).
        uint32_t picked[TILE_CNT]; int np = 0;
        uint64_t z = mix64(uid[j] ^ 0x517CC1B727220A95ULL);
        auto try_add = [&](uint32_t base) {
          for (int k = 0; k < np; ++k) if (picked[k] == base) return false;
          picked[np++] = base; return true;
        };

        if (geom_mode == GEOM_SURFACE_PORTAL && n_deep_tiles >= 24) {
          // 8 Surface-Portal tiles (W = 0 plastic; surface<->surface & deep->surface feedback)
          for (int att = 0; att < 128 && np < 8; ++att) {
            z = mix64(z + 0x9e3779b97f4a7c15ULL);
            try_add(uint32_t(N_BND + int(z % uint64_t(n_portal_tiles)) * TILE_SZ));
          }
          // 16 Deep-Interior embryonic-seeded tiles (Small-World EDR: 8 convergent downstream
          // neighborhood tiles + 8 global long-range deep tiles, sigma=0.65, s2=0 plastic!)
          // Ensures genuine multi-hop convergence (Surface -> Assoc -> Deep) across all 262k!
          const int local_span_tiles = std::min(n_deep_tiles, 96); // 6,144-neuron convergent downstream band
          int anchor_tile = (j < deep_start) ? 0 : (((j - deep_start) / TILE_SZ + 16) % n_deep_tiles);
          for (int att = 0; att < 256 && np < 16; ++att) {
            z = mix64(z + 0x9e3779b97f4a7c15ULL);
            int dt = (anchor_tile + int(z % uint64_t(local_span_tiles))) % n_deep_tiles;
            try_add(uint32_t(deep_start + dt * TILE_SZ));
          }
          for (int att = 0; att < 256 && np < 24; ++att) {
            z = mix64(z + 0x9e3779b97f4a7c15ULL);
            try_add(uint32_t(deep_start + int(z % uint64_t(n_deep_tiles)) * TILE_SZ));
          }
          // Remaining 8 tiles: in Arm B (static) wire random deep tiles; in Arm C leave UNWIRED (free GC!)
          if (!gc_dynamic_on) {
            for (int att = 0; att < 256 && np < TILE_CNT; ++att) {
              z = mix64(z + 0x9e3779b97f4a7c15ULL);
              try_add(uint32_t(deep_start + int(z % uint64_t(n_deep_tiles)) * TILE_SZ));
            }
          }
          for (int m = 0; m < np; ++m) {
            pg.tile_base[m] = picked[m];
            // Plastic embryonic cortico-cortical seed (exact v14 sigma=0.65, s2=0) on deep tiles [8..23]
            if (m >= 8 && m < 24) {
              for (int c = 0; c < TILE_SZ; ++c) {
                int i = int(picked[m]) + c;
                if (i != j) pg.tile_w_q[m * TILE_SZ + c] = quant_nearest(0.65f * hash_normal(uid[i], uid[j]));
              }
            }
          }
        } else {
          // Arm A (Scattered static adult baseline): 32 random tiles across [64..N_total)
          for (int att = 0; att < 512 && np < TILE_CNT; ++att) {
            z = mix64(z + 0x9e3779b97f4a7c15ULL);
            try_add(uint32_t(N_BND + int(z % uint64_t(n_cort_tiles)) * TILE_SZ));
          }
          std::sort(picked, picked + np);
          for (int m = 0; m < np; ++m) pg.tile_base[m] = picked[m];
        }

        // In static arms (Arm A & Arm B), fill DYN_CAP=380 slots with static random living targets
        // so Arm B and Arm C have exact 100% matched 2,444-synapse hardware page capacity!
        if (!gc_dynamic_on) {
          uint64_t span = uint64_t(N_total - N_BND);
          for (int s = 0; s < DYN_CAP; ++s) {
            z = mix64(z + 0x9e3779b97f4a7c15ULL);
            int tgt = N_BND + int(z % span);
            if (tgt == j) tgt = (tgt + 1 < N_total) ? (tgt + 1) : N_BND;
            pg.dyn_target[s] = uint32_t(tgt);
          }
          pg.dyn_count = DYN_CAP;
        }
      }
    }
    ::msync(pages, mmap_bytes, MS_ASYNC);
    return true;
  }

  FastStateSnapshot take_fast_snapshot() const {
    FastStateSnapshot s;
    s.n_awake = N_total; s.g_inh = g_inh; s.tick = tick;
    s.u = u; s.h = h; s.h_prev = h_prev; s.elig = elig; s.elig_post = elig_post;
    s.ca_dec = ca_dec; s.cur = cur; s.rate = rate; s.trophic = trophic; s.dend = dend;
    return s;
  }
  void restore_fast_snapshot(const FastStateSnapshot &s) {
    g_inh = s.g_inh; tick = s.tick;
    u = s.u; h = s.h; h_prev = s.h_prev; elig = s.elig; elig_post = s.elig_post;
    ca_dec = s.ca_dec; cur = s.cur; rate = s.rate; trophic = s.trophic; dend = s.dend;
  }
  void reset_fast_activity_for_probe() {
    std::fill(u.begin(), u.end(), 0.0f); std::fill(h.begin(), h.end(), 0.0f);
    std::fill(h_prev.begin(), h_prev.end(), 0.0f); std::fill(elig.begin(), elig.end(), 0.0f);
    std::fill(elig_post.begin(), elig_post.end(), 0.0f); std::fill(cur.begin(), cur.end(), 0.0f);
    std::fill(rate.begin(), rate.end(), 0.0f); std::fill(dend.begin(), dend.end(), 0.0f);
  }

  static inline bool page_contains_target(const NVMePageIFT4B &pg, uint32_t target_i) {
    for (int m = 0; m < TILE_CNT; ++m) {
      uint32_t b = pg.tile_base[m];
      if (b != UNWIRED_ID && target_i >= b && target_i < b + uint32_t(TILE_SZ)) return true;
    }
    const int dc = int(pg.dyn_count);
    for (int s = 0; s < dc; ++s)
      if (pg.dyn_target[s] == target_i) return true;
    return false;
  }

  // S1-protected zero-weight GC check: returns true iff slot has live S1 != 0 OR S2_q != 0!
  static inline bool slot_has_live_state(const std::vector<SparseSlotState> &st, int slot_idx) {
    size_t lo = 0, hi = st.size();
    while (lo < hi) {
      size_t mid = (lo + hi) >> 1;
      if (int(st[mid].slot) < slot_idx) lo = mid + 1;
      else hi = mid;
    }
    return (lo < st.size() && int(st[lo].slot) == slot_idx && (st[lo].s1 != 0.0f || st[lo].s2_q != 0));
  }

  // Check if entire 64-neuron micro-tile `m` is mathematical zero (all W_q == 0, S2_q == 0, S1 == 0)!
  static inline bool tile_is_mathematical_zero(const NVMePageIFT4B &pg, const std::vector<SparseSlotState> &st, int m) {
    if (pg.tile_base[m] == UNWIRED_ID) return true;
    const int8_t *wq = &pg.tile_w_q[m * TILE_SZ];
    for (int c = 0; c < TILE_SZ; ++c) if (wq[c] != 0) return false;
    int s_lo = SLOT_TILE_OFF + m * TILE_SZ;
    int s_hi = s_lo + TILE_SZ;
    size_t lo = 0, hi = st.size();
    while (lo < hi) {
      size_t mid = (lo + hi) >> 1;
      if (int(st[mid].slot) < s_lo) lo = mid + 1;
      else hi = mid;
    }
    if (lo < st.size() && int(st[lo].slot) < s_hi) return false;
    return true;
  }

  StepTelemetry4B step(const float *x_ext, float blood_dE, float blood_E, bool plasticity_on = true, bool measure_deep_cur = false) {
    StepTelemetry4B info{};

    // 1. Shift h -> h_prev, fast presynaptic calcium elig (AVX-512 fast scan)
    spk_idx.clear(); elig_pre_idx.clear();
    float e_pre = 0.0f, e_elig_pre = 0.0f;
#if defined(__AVX512F__)
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_max  = _mm512_set1_ps(2.5f);
    const __m512 v_cut  = _mm512_set1_ps(0.04f);
    int j = 0;
    for (; j + 16 <= N_total; j += 16) {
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
        while (bits) { int b = __builtin_ctz(bits); bits &= (bits - 1U); int jj = j + b; float hp = h_prev[jj]; spk_idx.push_back(jj); e_pre = std::fma(hp, hp, e_pre); }
      }
      if (m_el) {
        uint32_t bits = uint32_t(m_el);
        while (bits) { int b = __builtin_ctz(bits); bits &= (bits - 1U); int jj = j + b; float el = elig[jj]; elig_pre_idx.push_back(jj); e_elig_pre = std::fma(el, el, e_elig_pre); }
      }
    }
    for (; j < N_total; ++j) {
#else
    for (int j = 0; j < N_total; ++j) {
#endif
      float hp = h[j]; h_prev[j] = hp;
      if (hp != 0.0f) { spk_idx.push_back(j); e_pre = std::fma(hp, hp, e_pre); }
      float el = clampf(std::fma(ca_dec[j], elig[j], hp), 0.0f, 2.5f);
      if (el < 0.04f) el = 0.0f;
      elig[j] = el;
      if (el != 0.0f) { elig_pre_idx.push_back(j); e_elig_pre = std::fma(el, el, e_elig_pre); }
    }
    const float inv_rms = 1.0f / std::sqrt(e_pre + 1.0f);

    // 2. Unified Fast AMPA Current from 4KB mmap pages (motor [48..63] + 32 tiles + <=380 dyn slots)
    std::memset(cur.data(), 0, size_t(N_total) * sizeof(float));
    const int n_spk = int(spk_idx.size());
    for (int k = 0; k < n_spk; ++k) {
      int jj = spk_idx[k];
      float hp_q = h_prev[jj] * inv_rms * INV_Q;
      const NVMePageIFT4B &pg = pages[jj];
      for (int b = 0; b < BND_MOT_SZ; ++b) {
        int8_t w = pg.bnd_w_q[b];
        if (w != 0) cur[OFF_PHON + b] += float(w) * hp_q;
      }
      for (int m = 0; m < TILE_CNT; ++m) {
        uint32_t ub = pg.tile_base[m];
        if (ub == UNWIRED_ID || int(ub) >= N_total) continue;
        int base = int(ub);
        int lim = std::min(TILE_SZ, N_total - base);
        const int8_t *wq = &pg.tile_w_q[m * TILE_SZ];
        float *c_dst = &cur[base];
        #pragma omp simd
        for (int c = 0; c < lim; ++c) c_dst[c] += float(wq[c]) * hp_q;
      }
      const int dc = int(pg.dyn_count);
      for (int s = 0; s < dc; ++s) {
        int8_t w = pg.dyn_w_q[s];
        if (w == 0) continue;
        uint32_t ti = pg.dyn_target[s];
        if (ti < uint32_t(N_total)) cur[ti] += float(w) * hp_q;
      }
    }

    if (measure_deep_cur && deep_start < N_total) {
      double sum_abs = 0.0;
      #pragma omp parallel for reduction(+:sum_abs) schedule(static)
      for (int i = deep_start; i < N_total; ++i) sum_abs += double(absf(cur[i]));
      info.mean_abs_cur_deep = sum_abs / double(N_total - deep_start);
    }

    // 3. Homogeneous Soma C_theta (Boundary [0..63] exact + Cortex [64..N_total) 16-wide AVX-512!)
    const float pv_k_star = dna.pv_k_star();
    const float pv_eta    = dna.pv_eta();
    const float cort_gain = 1.0f + g_inh;
    double spike_sum = 0.0;
    int n_hid_fire = 0, n_deep_fire = 0, n_elig_post = 0, n_deep_ep = 0;
    post_elig_cort_idx.clear();

    for (int i = 0; i < N_BND; ++i) {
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

    const int n_cort = std::max(0, N_total - N_BND);
    const int n_vec_end = N_BND + (n_cort & ~15);
    const int n_threads = std::max(1, omp_get_max_threads());
    if (int(tls_post_cort.size()) < n_threads) tls_post_cort.resize(size_t(n_threads));
    for (int t = 0; t < n_threads; ++t) tls_post_cort[size_t(t)].clear();

    #pragma omp parallel reduction(+:spike_sum,n_hid_fire,n_deep_fire,n_elig_post,n_deep_ep)
    {
      int tid = omp_get_thread_num();
      auto &loc_post = tls_post_cort[size_t(tid)];
#if defined(__AVX512F__)
      const __m512 v_one   = _mm512_set1_ps(1.0f);
      const __m512 v_zero  = _mm512_setzero_ps();
      const __m512 v_m5    = _mm512_set1_ps(-5.0f);
      const __m512 v_p5    = _mm512_set1_ps(5.0f);
      const __m512 v_ginh  = _mm512_set1_ps(g_inh);
      const __m512 v_gain  = _mm512_set1_ps(cort_gain);
      const __m512 v_m2    = _mm512_set1_ps(-2.0f);
      const __m512 v_epmx  = _mm512_set1_ps(2.5f);
      const __m512 v_cacut = _mm512_set1_ps(spine_ca_cutoff);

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
          int nf = __builtin_popcount(uint32_t(m_fire));
          n_hid_fire += nf;
          if (i >= deep_start) n_deep_fire += nf;
          spike_sum += double(_mm512_reduce_add_ps(hn));
        }

        __m512 th_ca = _mm512_mul_ps(th_eff, fast_sig512_ps(_mm512_mul_ps(v_m2, dn)));
        __mmask16 m_ca = _mm512_cmp_ps_mask(un, th_ca, _CMP_GT_OQ);
        __m512 post_ca = v_zero;
        if (m_ca) post_ca = _mm512_maskz_mov_ps(m_ca, fast_tanh512_ps(_mm512_sub_ps(un, th_ca)));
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
            if (ii >= deep_start) n_deep_ep++;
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
        if (hn != 0.0f) { spike_sum += double(absf(hn)); n_hid_fire++; if (i >= deep_start) n_deep_fire++; }
        if (ep != 0.0f) { n_elig_post++; if (i >= deep_start) n_deep_ep++; loc_post.push_back(i); }
      }
#endif
    }
    for (int t = 0; t < n_threads; ++t)
      post_elig_cort_idx.insert(post_elig_cort_idx.end(), tls_post_cort[size_t(t)].begin(), tls_post_cort[size_t(t)].end());

    if (e_pre > 0.0f) {
      float dg_inh = clampf(pv_eta * std::log((float(n_hid_fire) + 0.25f * pv_k_star) / (1.25f * pv_k_star)), -0.02f, 0.35f);
      g_inh = clampf(g_inh + dg_inh, 0.0f, 8.0f);
    }
    info.n_hid_firing     = n_hid_fire;
    info.n_deep_firing    = n_deep_fire;
    info.n_elig_post      = n_elig_post;
    info.n_deep_elig_post = n_deep_ep;

    // 3.5. Full-Page Zero-Weight GC Dynamic Sparse Contact (S1-Protected, Firing/Salience-Gated!)
    long long gc_dyn = 0, gc_tile = 0, cc_chk = 0, cc_conn = 0;
    if (plasticity_on && !post_elig_cort_idx.empty()) {
      const int n_pc = int(post_elig_cort_idx.size());
      const bool do_probe = ((tick & 15ULL) == 0ULL);
      const bool salient_tick = (absf(blood_dE) > 0.02f);

      for (int jj : elig_pre_idx) {
        if (jj < N_BND || elig[jj] < spine_ca_cutoff) continue;
        NVMePageIFT4B &pg = pages[jj];
        if (do_probe) {
          int lim_p = std::min(n_pc, 16);
          for (int q = 0; q < lim_p; ++q) {
            int ii = post_elig_cort_idx[q];
            if (ii == jj) continue;
            cc_chk++;
            if (page_contains_target(pg, uint32_t(ii))) cc_conn++;
          }
        }
        // Firing / salience gate: do NOT wire dull subthreshold prose ticks!
        bool axon_eligible = (h[jj] > 0.0f || h_prev[jj] > 0.0f || salient_tick);
        if (gc_dynamic_on && axon_eligible && b_turn_per_axon > 0) {
          int made = 0;
          uint64_t rng_z = mix64(uid[jj] ^ ((tick + 1ULL) * 0x9e3779b97f4a7c15ULL));
          int tries = std::min(n_pc, b_turn_per_axon * 3);
          for (int tr_i = 0; tr_i < tries && made < b_turn_per_axon; ++tr_i) {
            rng_z = mix64(rng_z + 0x9e3779b97f4a7c15ULL);
            int ii = post_elig_cort_idx[int(rng_z % uint64_t(n_pc))];
            if (ii == jj || page_contains_target(pg, uint32_t(ii))) continue;

            // Phase 1: Try S1-protected zero-weight GC slot in dyn[0..DYN_CAP-1]
            int slot_d = -1;
            int start = int(pg.dyn_cursor);
            for (int probe = 0; probe < DYN_CAP; ++probe) {
              int s = (start + probe) % DYN_CAP;
              if (pg.dyn_target[s] == UNWIRED_ID) { slot_d = s; break; }
              if (pg.dyn_w_q[s] == 0 && !slot_has_live_state(row_states[jj], SLOT_DYN_OFF + s)) {
                slot_d = s; break;
              }
            }
            if (slot_d >= 0) {
              pg.dyn_target[slot_d] = uint32_t(ii);
              pg.dyn_w_q[slot_d]    = 0;
              pg.dyn_cursor = uint16_t((slot_d + 1) % DYN_CAP);
              if (slot_d + 1 > int(pg.dyn_count)) pg.dyn_count = uint16_t(slot_d + 1);
              made++; gc_dyn++;
              continue;
            }
            // Phase 2: Seamless overflow into ANY mathematical-zero 64-neuron micro-tile!
            // (Unified full-page zero-weight GC — ZERO artificial fixed slot cap!)
            int free_m = -1;
            for (int m = 0; m < TILE_CNT; ++m) {
              if (tile_is_mathematical_zero(pg, row_states[jj], m)) { free_m = m; break; }
            }
            if (free_m >= 0) {
              uint32_t aligned_base = uint32_t(N_BND + ((ii - N_BND) / TILE_SZ) * TILE_SZ);
              pg.tile_base[free_m] = aligned_base;
              std::memset(&pg.tile_w_q[free_m * TILE_SZ], 0, TILE_SZ);
              made++; gc_tile++;
            } else {
              break; // Entire 4,096 B page holds live non-zero memories!
            }
          }
        }
      }
    }
    info.gc_dyn_assigns     = gc_dyn;
    info.gc_tile_assigns    = gc_tile;
    info.cc_pairs_checked   = cc_chk;
    info.cc_pairs_connected = cc_conn;

    // 4. Online L_phi Plasticity directly on 4KB mmap pages (motor [48..63] + 32 tiles + <=380 dyn)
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
        NVMePageIFT4B &pg = pages[jj];
        auto &st_vec = row_states[jj];
        const size_t na = st_vec.size();

        auto resolve_slot = [&](int slot, int &out_i, int8_t *&out_w) -> bool {
          if (slot < SLOT_TILE_OFF) {
            out_i = OFF_PHON + slot; out_w = &pg.bnd_w_q[slot]; return true;
          } else if (slot < SLOT_DYN_OFF) {
            int rel = slot - SLOT_TILE_OFF;
            int m = rel / TILE_SZ, c = rel % TILE_SZ;
            uint32_t ub = pg.tile_base[m];
            if (ub == UNWIRED_ID) return false;
            out_i = int(ub) + c; out_w = &pg.tile_w_q[rel]; return (out_i < N_total);
          } else {
            int s = slot - SLOT_DYN_OFF;
            if (s >= int(pg.dyn_count) || pg.dyn_target[s] == UNWIRED_ID) return false;
            out_i = int(pg.dyn_target[s]); out_w = &pg.dyn_w_q[s]; return (out_i < N_total);
          }
        };

#if defined(__AVX512F__)
        if (use_avx512 && ej == 0.0f && hp == 0.0f) {
          size_t wp = 0;
          for (size_t k = 0; k < na; ++k) {
            auto e = st_vec[k];
            if (e.s1 == 0.0f) { st_vec[wp++] = e; continue; }
            int i = -1; int8_t *w_ptr = nullptr;
            if (!resolve_slot(int(e.slot), i, w_ptr)) continue;
            if (i == jj || !is_plastic_post(i)) { st_vec[wp++] = e; continue; }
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

          // Section 0: Boundary motor [48..63]
          for (int b = 0; b < BND_MOT_SZ; ++b) eval_slot(b, OFF_PHON + b, &pg.bnd_w_q[b]);
          // Section 1: 32 x 64 micro-tiles
          for (int m = 0; m < TILE_CNT; ++m) {
            uint32_t ub = pg.tile_base[m];
            int slot_base = SLOT_TILE_OFF + m * TILE_SZ;
            if (ub == UNWIRED_ID || int(ub) >= N_total) {
              while (a < na && int(st_vec[a].slot) < slot_base + TILE_SZ) next_st.push_back(st_vec[a++]);
              continue;
            }
            int base = int(ub), lim = std::min(TILE_SZ, N_total - base);
            for (int c = 0; c < lim; ++c) eval_slot(slot_base + c, base + c, &pg.tile_w_q[m * TILE_SZ + c]);
            while (a < na && int(st_vec[a].slot) < slot_base + TILE_SZ) next_st.push_back(st_vec[a++]);
          }
          // Section 2: <= 380 dynamic slots
          const int dc = int(pg.dyn_count);
          for (int s = 0; s < dc; ++s) {
            int slot = SLOT_DYN_OFF + s;
            uint32_t ti = pg.dyn_target[s];
            if (ti == UNWIRED_ID || int(ti) >= N_total) {
              while (a < na && int(st_vec[a].slot) <= slot) next_st.push_back(st_vec[a++]);
              continue;
            }
            eval_slot(slot, int(ti), &pg.dyn_w_q[s]);
          }
          while (a < na) next_st.push_back(st_vec[a++]);
        } else {
          for (size_t k = 0; k < na; ++k) {
            auto e = st_vec[k];
            if (e.s1 == 0.0f) { next_st.push_back(e); continue; }
            int i = -1; int8_t *w_ptr = nullptr;
            if (!resolve_slot(int(e.slot), i, w_ptr)) continue;
            if (i == jj || !is_plastic_post(i)) { next_st.push_back(e); continue; }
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
    info.n_awake    = N_total;
    const double mean_spk  = spike_sum / double(N_total);
    const double fire_frac = double(n_spk) / double(N_total);
    info.brain_atp = double(ecfg.c_hid_maint) + double(ecfg.c_spike_atp) * mean_spk + double(ecfg.c_vesicle_atp) * fire_frac;
    tick++;
    return info;
  }

  NVMeStats4B measure_stats() const {
    NVMeStats4B st{};
    long long tot = 0, w_sat = 0, w_nz = 0, s2_con = 0;
    long long d_tot = 0, d_cap = 0, t_tot = 0, t_free = 0;
    int step_j = std::max(1, N_total / 4096);
    #pragma omp parallel for reduction(+:tot,w_sat,w_nz,s2_con,d_tot,d_cap,t_tot,t_free) schedule(static)
    for (int jj = 0; jj < N_total; jj += step_j) {
      const NVMePageIFT4B &pg = pages[jj];
      for (int b = 0; b < BND_MOT_SZ; ++b) {
        int aw = std::abs(int(pg.bnd_w_q[b]));
        if (aw == 127) w_sat++;
        if (aw > 0) w_nz++;
        tot++;
      }
      for (int m = 0; m < TILE_CNT; ++m) {
        if (jj >= N_BND) {
          t_tot++;
          if (tile_is_mathematical_zero(pg, row_states[jj], m)) t_free++;
        }
        if (pg.tile_base[m] == UNWIRED_ID) continue;
        const int8_t *wq = &pg.tile_w_q[m * TILE_SZ];
        for (int c = 0; c < TILE_SZ; ++c) {
          int aw = std::abs(int(wq[c]));
          if (aw == 127) w_sat++;
          if (aw > 0) w_nz++;
          tot++;
        }
      }
      if (jj >= N_BND) {
        d_tot += DYN_CAP;
        for (int s = 0; s < int(pg.dyn_count); ++s) {
          if (pg.dyn_target[s] == UNWIRED_ID) continue;
          int aw = std::abs(int(pg.dyn_w_q[s]));
          if (aw == 127) w_sat++;
          if (aw > 0) { w_nz++; d_cap++; }
          tot++;
        }
      }
      for (const auto &e : row_states[jj]) if (std::abs(int(e.s2_q)) >= 32) s2_con++;
    }
    if (tot > 0) {
      st.w_sat_127_pct = 100.0 * double(w_sat) / double(tot);
      st.w_nonzero_pct = 100.0 * double(w_nz) / double(tot);
      st.s2_consol_pct = 100.0 * double(s2_con) / double(tot);
    }
    if (d_tot > 0) st.dyn_captured_pct = 100.0 * double(d_cap) / double(d_tot);
    if (t_tot > 0) st.gc_free_tile_pct = 100.0 * double(t_free) / double(t_tot);
    return st;
  }

  void sync_to_nvme(const char *meta_path) const {
    if (pages && pages != MAP_FAILED) ::msync(pages, mmap_bytes, MS_SYNC);
    if (meta_path && meta_path[0]) {
      FILE *f = std::fopen(meta_path, "wb");
      if (f) {
        uint32_t hdr[8] = {
          0x4E564D35U, uint32_t(N_total), uint32_t(n_portal),
          uint32_t(geom_mode), uint32_t(gc_dynamic_on ? 1 : 0),
          uint32_t(dna.H_c), uint32_t(dna.H_l), uint32_t(dna.raw_copy.size())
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

} // namespace ift4b
