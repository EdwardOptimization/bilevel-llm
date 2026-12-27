#pragma once
// ============================================================================
// Starship IFT-3A (StreamLM v14 Native-int8 + (1+g_inh) Inverse-Mills Gain) — StreamLM v13 (1,992 B) + v12 (1,984 B) Unbounded 1.04B-Synapse
// 4KB-Page NVMe/mmap Living-Neighbor Axon-Sprouting Brain
//
// Physics Constitution (Zero Crutches, Zero Global N_hid Threshold Scaling):
//   1. Exact StreamLM v13 (1,992 B = 498 floats):
//      - Evolved Dale-Law additive Kirchhoff PV+ homeostasis:
//        pv_k_star = 16 * exp(clamp(pv_p[0], -4, 4))
//        pv_eta    = 0.12 * sig(pv_p[1])
//        th_eff    = is_cort ? (th + g_inh) : th
//        dg_inh    = clamp(pv_eta * log((n_hid_fire + 0.25*k*) / (1.25*k*)), -0.02, 0.35)
//        g_inh in [0, 8].
//      - Also supports exact StreamLM v12 (1,984 B = 496 floats) for head-to-head A/B.
//   2. Fixes IFT-1 Finding #5 (1.04B NVMe Static Wiring RUD) & Finding #3 (16k Skull Cap):
//      - Living-Neighbor Axon Sprouting + Reciprocal Minicolumn Attachment:
//        Zero blocks ever point into unborn cortex (i >= n_awake). Block 0 is anchored
//        at [0..124) (motor [48..55] + glottis [63]); blocks 1..31 tile ONLY living
//        minicolumns [124..n_awake) non-overlappingly (unused blocks = UINT32_MAX spare
//        growth cones). When surplus neurogenesis awakens a new 124-neuron minicolumn
//        (growing 2,048 -> 32,768 -> 65,536+ with NO 16,384 skull cap!), sensory fibers
//        keep early blocks [1..12] permanently anchored for childhood engrams and sprout
//        rolling frontier blocks [13..31] into the newborn minicolumn with fresh
//        embryonic 0.65*N(0,1) receptive fields (s2=1.0), while active cortical neurons
//        reciprocally sprout into the newborn minicolumn with zero-shock weights (w=0).
//   3. Clean spine-calcium telemetry & optional O(1) postsynaptic spine-Ca cutoff
//      to quantify and mitigate IFT-1 Finding #4 (20% subthreshold elig_post blowup).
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

namespace ift3 {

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

static constexpr int DNA_V12 = 12; // 496 floats (1,984 B)
static constexpr int DNA_V13 = 13; // 498 floats (1,992 B)
static constexpr int DNA_V14 = 14; // 498 floats (1,992 B, native int8 + (1+g_inh) gain)

static constexpr size_t NVME_PAGE_BYTES  = 4096;
static constexpr int    NVME_BLOCK_CNT   = 32;
static constexpr int    NVME_BLOCK_SZ    = 124;
static constexpr int    NVME_FANOUT      = NVME_BLOCK_CNT * NVME_BLOCK_SZ; // 3,968
static constexpr uint32_t UNWIRED_BLOCK  = 0xFFFFFFFFU;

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
static inline __m512 fast_silu512_ps(__m512 z) {
  __m512 neg_z = _mm512_max_ps(_mm512_set1_ps(-16.0f),
                 _mm512_min_ps(_mm512_set1_ps(16.0f), _mm512_sub_ps(_mm512_setzero_ps(), z)));
  return _mm512_div_ps(z, _mm512_add_ps(_mm512_set1_ps(1.0f), fast_exp512_ps(neg_z)));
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
  int q = int(std::nearbyintf(c));
  if (q > 127) q = 127;
  if (q < -127) q = -127;
  return int8_t(q);
}

struct Pure2CellDNA {
  int H_c = 16;
  int H_l = 16;
  int version = DNA_V13; // 12 (496 floats) or 13 (498 floats)
  alignas(64) float c_w1[MAX_H * C_IN];
  alignas(64) float c_w2[C_OUT * MAX_H];
  alignas(64) float l_w1[MAX_H * L_IN];
  alignas(64) float l_w2[L_OUT * MAX_H];
  alignas(64) float c_w1_T[C_IN][16];
  alignas(64) float l_w1_T[L_IN][16];
  float pv_p[2] = {0.0f, 0.0f};
  std::vector<float> raw_copy;

  void decode(const float *raw, int hc, int hl, int dna_ver) {
    H_c = hc;
    H_l = hl;
    version = dna_ver;
    int base = hc * (C_IN + C_OUT) + hl * (L_IN + L_OUT);
    int total = base + (dna_ver >= DNA_V13 ? 2 : 0);
    raw_copy.assign(raw, raw + total);
    int off = 0;
    for (int i = 0; i < H_c * C_IN; ++i)  c_w1[i] = raw[off++];
    for (int i = 0; i < C_OUT * H_c; ++i) c_w2[i] = raw[off++];
    for (int i = 0; i < H_l * L_IN; ++i)  l_w1[i] = raw[off++];
    for (int i = 0; i < L_OUT * H_l; ++i) l_w2[i] = raw[off++];
    if (dna_ver >= DNA_V13) {
      pv_p[0] = raw[off++];
      pv_p[1] = raw[off++];
    } else {
      pv_p[0] = 0.0f;
      pv_p[1] = 0.0f;
    }
    if (H_c == 16) {
      for (int j = 0; j < C_IN; ++j)
        for (int h = 0; h < 16; ++h) c_w1_T[j][h] = c_w1[h * C_IN + j];
    }
    if (H_l == 16) {
      for (int j = 0; j < L_IN; ++j)
        for (int h = 0; h < 16; ++h) l_w1_T[j][h] = l_w1[h * L_IN + j];
    }
  }

  inline float pv_k_star() const {
    return 16.0f * std::exp(clampf(pv_p[0], -4.0f, 4.0f));
  }
  inline float pv_eta() const {
    return 0.12f * sigf_c(pv_p[1]);
  }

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

  static inline EnergyConfig stage_cfg(int stage, float ramp = 1.0f) {
    EnergyConfig cfg = {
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
  int n_elig_post = 0;
  int mitosis_ev = 0;
  int apoptosis_ev = 0;
  float max_trophic = -1e9f;
  long long edges_eval = 0;
};

struct ConnectomeStats {
  double w_sat_127_pct = 0.0;
  double w_nonzero_pct = 0.0;
  double s2_consol_pct = 0.0;
  double mean_abs_w = 0.0;
  double mean_abs_s2 = 0.0;
  double live_fanout_frac = 1.0; // fraction of non-UNWIRED blocks pointing to awake cortex
};

// ============================================================================
// Engine A: DenseLivingBrainIFT3 (Supports exact v12 & v13, FP32 / int8_nearest)
// ============================================================================
struct DenseLivingBrainIFT3 {
  int N_max = 0;
  int mode = MODE_INT8_NEAREST;
  int n_awake = 0;
  float g_inh = 0.0f;
  float spine_ca_cutoff = 0.04f; // 0.04 = exact v12/v13; higher values test Finding #4 mitigation
  bool  exact_parity_math = false;
  uint64_t tick = 0;
  uint64_t birth_seed = 0;
  Pure2CellDNA dna;
  EnergyConfig ecfg;

  std::vector<float>  W_f, S2_f;
  std::vector<int8_t> W_q, S2_q;
  std::vector<std::vector<S1Entry>> s1_rows;
  std::vector<int> s1_active_rows;
  std::vector<uint8_t> s1_row_flag;

  std::vector<float> u, h, h_prev, elig, elig_post, ca_dec, cur, rate, trophic, dend;
  std::vector<float> post_elig_tanh, z_post_unit;
  std::vector<uint64_t> uid;
  std::vector<uint8_t> alive;
  std::vector<int> active_idx, spk_idx, elig_pre_idx, post_elig_idx;
  std::vector<int> row_touch_mark, work_rows_buf;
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
    for (int i = 0; i < N_max; ++i)
      if (alive[i]) active_idx.push_back(i);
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
      W_f[idx] = w_new; S2_f[idx] = s2_new;
    } else {
      W_q[idx] = quant_nearest(w_new); S2_q[idx] = quant_nearest(s2_new);
    }
  }

  void init_birth(int n_max, int n_init_hid, int quant_mode, int dna_ver,
                  const float *dna_raw, int hc, int hl,
                  uint64_t seed, EnergyConfig cfg, float ca_cut = 0.04f) {
    N_max = n_max;
    mode = quant_mode;
    spine_ca_cutoff = ca_cut;
    dna.decode(dna_raw, hc, hl, dna_ver);
    ecfg = cfg;
    tick = 0;
    g_inh = 0.0f;
    birth_seed = seed ? seed : 0x123456789abcdef1ULL;

    int n_init = std::min(N_max, N_BND + n_init_hid);
    size_t nn = size_t(N_max) * size_t(N_max);
    if (mode == MODE_FP32) {
      W_q.clear(); S2_q.clear();
      W_f.assign(nn, 0.0f); S2_f.assign(nn, 0.0f);
    } else {
      W_f.clear(); S2_f.clear();
      W_q.assign(nn, int8_t(0)); S2_q.assign(nn, int8_t(0));
    }

    s1_rows.assign(N_max, {});
    s1_active_rows.clear();
    s1_row_flag.assign(N_max, 0);

    u.assign(N_max, 0.0f); h.assign(N_max, 0.0f); h_prev.assign(N_max, 0.0f);
    elig.assign(N_max, 0.0f); elig_post.assign(N_max, 0.0f); ca_dec.assign(N_max, 0.45f);
    cur.assign(N_max, 0.0f); rate.assign(N_max, 0.0f); trophic.assign(N_max, 0.0f);
    dend.assign(N_max, 0.0f);
    post_elig_tanh.assign(N_max, 0.0f);
    z_post_unit.assign(size_t(N_max) * 16ULL, 0.0f);
    uid.resize(N_max);
    alive.assign(N_max, 0);
    for (int i = 0; i < N_max; ++i) {
      alive[i] = (i < n_init) ? 1 : 0;
      uid[i] = mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    }
    active_idx.reserve(N_max); spk_idx.reserve(N_max);
    elig_pre_idx.reserve(N_max); post_elig_idx.reserve(N_max);
    row_touch_mark.assign(N_max, 0); work_rows_buf.reserve(N_max);
    thread_next_s1.assign(size_t(std::max(1, omp_get_max_threads())), {});
    mark_epoch = 1;
    rebuild_active_list();

    #pragma omp parallel for schedule(static) if (n_init >= 1024)
    for (int j = 0; j < N_BND; ++j) {
      if (!is_sensory_pre(j)) continue;
      for (int i = N_BND; i < n_init; ++i) {
        write_ws2(j, i, birth_weight_formula(i, j, uid[i], uid[j]), birth_s2_formula(i, j));
      }
    }
  }

  FastStateSnapshot take_fast_snapshot() const {
    FastStateSnapshot s;
    s.n_awake = n_awake; s.g_inh = g_inh; s.tick = tick;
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

  StepTelemetry step(
      const float *x_ext, float blood_dE, float blood_E, float raw_E,
      bool plasticity_on = true, bool native_mitosis_on = false) {
    StepTelemetry info{};
    const bool is_contiguous = (n_awake == N_max) || (n_awake > 0 && active_idx[n_awake - 1] == n_awake - 1);

    // 1. Presynaptic shift + fast calcium elig
    spk_idx.clear(); elig_pre_idx.clear();
    float e_pre = 0.0f, e_elig_pre = 0.0f;
    const int scan_lim = is_contiguous ? n_awake : N_max;
    for (int j = 0; j < scan_lim; ++j) {
      float hp = h[j];
      h_prev[j] = hp;
      if (hp != 0.0f) { spk_idx.push_back(j); e_pre = std::fma(hp, hp, e_pre); }
      float el = clampf(std::fma(ca_dec[j], elig[j], hp), 0.0f, 2.5f);
      if (el < 0.04f || !alive[j]) el = 0.0f;
      elig[j] = el;
      if (el != 0.0f) { elig_pre_idx.push_back(j); e_elig_pre = std::fma(el, el, e_elig_pre); }
    }
    const float inv_rms = 1.0f / std::sqrt(e_pre + 1.0f);

    // 2. Unified AMPA current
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
                #pragma omp simd
                for (int i = blk; i < i_end; ++i) c_ptr[i] = std::fma(float(wj[i]), hp, c_ptr[i]);
              }
            }
            float sc = (mode == MODE_FP32) ? inv_rms : (INV_Q * inv_rms);
            #pragma omp simd
            for (int i = blk; i < i_end; ++i) c_ptr[i] *= sc;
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
              #pragma omp simd
              for (int i = 0; i < n_awake; ++i) c_ptr[i] = std::fma(float(wj[i]), hp, c_ptr[i]);
            }
          }
          float sc = (mode == MODE_FP32) ? inv_rms : (INV_Q * inv_rms);
          #pragma omp simd
          for (int i = 0; i < n_awake; ++i) c_ptr[i] *= sc;
        }
      }
    } else {
      for (int ai = 0; ai < n_awake; ++ai) cur[active_idx[ai]] = 0.0f;
      for (int k = 0; k < n_spk; ++k) {
        int j = spk_idx[k]; float hp = h_prev[j];
        if (mode == MODE_FP32) {
          const float *wj = &W_f[size_t(j) * N_max];
          for (int ai = 0; ai < n_awake; ++ai) { int i = active_idx[ai]; cur[i] = std::fma(wj[i], hp, cur[i]); }
        } else {
          const int8_t *wj = &W_q[size_t(j) * N_max];
          for (int ai = 0; ai < n_awake; ++ai) { int i = active_idx[ai]; cur[i] = std::fma(float(wj[i]), hp, cur[i]); }
        }
      }
      float sc = (mode == MODE_FP32) ? inv_rms : (INV_Q * inv_rms);
      for (int ai = 0; ai < n_awake; ++ai) cur[active_idx[ai]] *= sc;
    }

    // 3. Homogeneous Soma C_theta (Exact v13 additive PV+ OR Exact v12 multiplicative PV+)
    const bool is_v13 = (dna.version >= DNA_V13);
    const bool is_v14 = (dna.version == DNA_V14);
    const float pv_mult_v12 = 0.90f + g_inh;
    const float pv_k_star   = is_v13 ? dna.pv_k_star() : 12.5f;
    const float pv_eta      = is_v13 ? dna.pv_eta()    : 0.06f;

    double spike_sum = 0.0, a_pv_v12 = 0.0;
    int n_hid = 0, n_hid_fire = 0;
    float max_tr = -1e9f;
    post_elig_idx.clear();

    if (is_contiguous && n_awake >= 1024) {
      n_hid = std::max(0, n_awake - N_BND);
      #pragma omp parallel for reduction(+:spike_sum,a_pv_v12,n_hid_fire) reduction(max:max_tr) schedule(static)
      for (int i = 0; i < n_awake; ++i) {
        bool is_cort = (i >= N_BND);
        float x_in = is_cort ? 0.0f : x_ext[i];
        float u_old = u[i];
        float leak, drv, th, namp, rdec, tr, dn, cdec;
        if (exact_parity_math)
          dna.eval_vertex_exact(u_old, cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                                leak, drv, th, namp, rdec, tr, dn, cdec);
        else
          dna.eval_vertex(u_old, cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                          leak, drv, th, namp, rdec, tr, dn, cdec);
        float eps = hash_normal(uid[i], tick + 1ULL);
        float un = clampf(std::fma(1.0f - leak, u_old, cur[i] + x_in + std::fma(namp, eps, drv)), -5.0f, 5.0f);
        float th_eff = is_cort ? (is_v13 ? (th + g_inh) : (th * pv_mult_v12)) : th;
        float cort_gain = (is_v14 && is_cort) ? (1.0f + g_inh) : 1.0f;
      float hn = (un > th_eff) ? tanhf_c((un - th_eff) * cort_gain) : 0.0f;

        float th_ca = th_eff * sigf_c(-2.0f * dn);
        float post_ca = (un > th_ca) ? tanhf_c(un - th_ca) : 0.0f;
        float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, 2.5f);
        if (ep < spine_ca_cutoff) ep = 0.0f;

        u[i] = un; h[i] = hn; elig_post[i] = ep; ca_dec[i] = cdec;
        rate[i] = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
        trophic[i] = tr; dend[i] = dn;
        if (tr > max_tr) max_tr = tr;
        if (hn != 0.0f) {
          spike_sum += double(absf(hn));
          if (is_cort) {
            n_hid_fire++;
            if (!is_v13) a_pv_v12 += double(hn / (hn + 0.02f));
          }
        }
      }
      for (int i = OFF_PHON; i < n_awake; ++i)
        if (elig_post[i] != 0.0f && is_plastic_post(i)) post_elig_idx.push_back(i);
    } else {
      for (int ai = 0; ai < n_awake; ++ai) {
        int i = active_idx[ai];
        bool is_cort = (i >= N_BND);
        if (is_cort) n_hid++;
        float x_in = is_cort ? 0.0f : x_ext[i];
        float u_old = u[i];
        float leak, drv, th, namp, rdec, tr, dn, cdec;
        if (exact_parity_math)
          dna.eval_vertex_exact(u_old, cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                                leak, drv, th, namp, rdec, tr, dn, cdec);
        else
          dna.eval_vertex(u_old, cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                          leak, drv, th, namp, rdec, tr, dn, cdec);
        float eps = hash_normal(uid[i], tick + 1ULL);
        float un = clampf(std::fma(1.0f - leak, u_old, cur[i] + x_in + std::fma(namp, eps, drv)), -5.0f, 5.0f);
        float th_eff = is_cort ? (is_v13 ? (th + g_inh) : (th * pv_mult_v12)) : th;
        float cort_gain = (is_v14 && is_cort) ? (1.0f + g_inh) : 1.0f;
      float hn = (un > th_eff) ? tanhf_c((un - th_eff) * cort_gain) : 0.0f;

        float th_ca = th_eff * sigf_c(-2.0f * dn);
        float post_ca = (un > th_ca) ? tanhf_c(un - th_ca) : 0.0f;
        float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, 2.5f);
        if (ep < spine_ca_cutoff) ep = 0.0f;

        u[i] = un; h[i] = hn; elig_post[i] = ep; ca_dec[i] = cdec;
        rate[i] = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
        trophic[i] = tr; dend[i] = dn;
        if (tr > max_tr) max_tr = tr;
        if (hn != 0.0f) {
          spike_sum += double(absf(hn));
          if (is_cort) {
            n_hid_fire++;
            if (!is_v13) a_pv_v12 += double(hn / (hn + 0.02f));
          }
        }
        if (ep != 0.0f && is_plastic_post(i)) post_elig_idx.push_back(i);
      }
    }

    if (e_pre > 0.0f) {
      float dg_inh = is_v13
          ? clampf(pv_eta * std::log((float(n_hid_fire) + 0.25f * pv_k_star) / (1.25f * pv_k_star)), -0.02f, 0.35f)
          : clampf(0.06f * std::log((float(a_pv_v12) + 0.5f) / 12.5f), -0.12f, 0.35f);
      g_inh = clampf(g_inh + dg_inh, 0.0f, 8.0f);
    }
    info.n_hid_firing = n_hid_fire;
    info.n_elig_post  = int(post_elig_idx.size());
    info.max_trophic  = max_tr;

    // 4. Online L_phi Plasticity (hoisted AVX-512 Phase A + in-place Phase B)
    long long edges_eval = 0;
    if (plasticity_on) {
      const float mup_dw_scale = 1.0f / std::sqrt(e_elig_pre + 1.0f);
      work_rows_buf.clear();
      int ep_mark = ++mark_epoch;
      if (ep_mark > 1000000000) { std::fill(row_touch_mark.begin(), row_touch_mark.end(), 0); ep_mark = mark_epoch = 1; }
      for (int j : elig_pre_idx) { row_touch_mark[j] = ep_mark; work_rows_buf.push_back(j); }
      for (int j : s1_active_rows) {
        if (row_touch_mark[j] != ep_mark) { row_touch_mark[j] = ep_mark; work_rows_buf.push_back(j); }
      }
      const int n_work = int(work_rows_buf.size());
      const int n_post = int(post_elig_idx.size());
      if (int(thread_next_s1.size()) < omp_get_max_threads()) thread_next_s1.resize(size_t(omp_get_max_threads()));

#if defined(__AVX512F__)
      const bool use_avx512 = (!exact_parity_math && dna.H_l == 16);
      if (use_avx512 && !elig_pre_idx.empty()) {
        #pragma omp parallel for schedule(static) if (n_awake >= 1024)
        for (int i = 0; i < n_awake; ++i) {
          if (!alive[i] || !is_plastic_post(i)) continue;
          post_elig_tanh[i] = (elig_post[i] != 0.0f) ? fast_tanhf_c(2.5f * elig_post[i]) : 0.0f;
          dna.compute_z_post_unit(h[i], elig_post[i], u[i], cur[i], dend[i], &z_post_unit[size_t(i) * 16ULL]);
        }
      }
      const __m512 z_blood_v = use_avx512
          ? _mm512_mul_ps(_mm512_load_ps(dna.l_w1_T[10]), _mm512_set1_ps(blood_dE))
          : _mm512_setzero_ps();
#endif

      #pragma omp parallel for reduction(+:edges_eval) schedule(dynamic, 4) if (n_awake >= 1024 && n_work >= 16)
      for (int wi = 0; wi < n_work; ++wi) {
        int tid = omp_get_thread_num();
        int j = work_rows_buf[wi];
        float ej = elig[j], hp = h_prev[j];
        auto &s1r = s1_rows[j];
        const size_t na = s1r.size();

#if defined(__AVX512F__)
        if (use_avx512 && ej == 0.0f && hp == 0.0f) {
          size_t wp = 0;
          for (size_t a = 0; a < na; ++a) {
            int i = s1r[a].col;
            if (i == j || !alive[i]) continue;
            float s1_old = s1r[a].val;
            float w_old = read_w(j, i), s2_old = read_s2(j, i);
            float dw, ds2;
            dna.eval_edge_phaseB_avx512(z_blood_v, w_old, s1_old, s2_old, dw, ds2);
            float w_new  = clampf(w_old + mup_dw_scale * dw, -W_BOUND, W_BOUND);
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
        size_t a = 0; int b = 0;
        const bool has_pre = (ej != 0.0f);
#if defined(__AVX512F__)
        const float ep_scale_j = use_avx512 ? fast_tanhf_c(2.5f * ej) : 0.0f;
        __m512 z_pre_j = z_blood_v;
        if (use_avx512) {
          if (hp != 0.0f) z_pre_j = _mm512_fmadd_ps(_mm512_load_ps(dna.l_w1_T[0]), _mm512_set1_ps(hp), z_pre_j);
          if (ej != 0.0f) z_pre_j = _mm512_fmadd_ps(_mm512_load_ps(dna.l_w1_T[1]), _mm512_set1_ps(ej), z_pre_j);
        }
#endif
        while (a < na || (has_pre && b < n_post)) {
          int i = -1; float s1_old = 0.0f;
          if (a < na && (!has_pre || b >= n_post || s1r[a].col < post_elig_idx[b])) {
            i = s1r[a].col; s1_old = s1r[a].val; a++;
          } else if (a < na && has_pre && b < n_post && s1r[a].col == post_elig_idx[b]) {
            i = s1r[a].col; s1_old = s1r[a].val; a++; b++;
          } else {
            i = post_elig_idx[b++]; s1_old = 0.0f;
          }
          if (i == j || !alive[i]) continue;
          float w_old = read_w(j, i), s2_old = read_s2(j, i);
          float dw, ds1, ds2;
#if defined(__AVX512F__)
          if (use_avx512) {
            dna.eval_edge_phaseA_avx512(ep_scale_j, post_elig_tanh[i], z_pre_j,
                                        &z_post_unit[size_t(i) * 16ULL], w_old, s1_old, s2_old, dw, ds1, ds2);
          } else
#endif
          {
            if (exact_parity_math)
              dna.eval_edge_exact(hp, ej, h[i], elig_post[i], u[i], cur[i], dend[i], w_old, s1_old, s2_old, blood_dE, dw, ds1, ds2);
            else
              dna.eval_edge(hp, ej, h[i], elig_post[i], u[i], cur[i], dend[i], w_old, s1_old, s2_old, blood_dE, dw, ds1, ds2);
          }
          float w_new  = clampf(w_old + mup_dw_scale * dw, -W_BOUND, W_BOUND);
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
        if (non_empty && !s1_row_flag[j]) { s1_row_flag[j] = 1; s1_active_rows.push_back(j); }
        else if (!non_empty && s1_row_flag[j]) s1_row_flag[j] = 0;
      }
      if (s1_active_rows.size() > 64) {
        size_t wp = 0;
        for (size_t k = 0; k < s1_active_rows.size(); ++k)
          if (s1_row_flag[s1_active_rows[k]]) s1_active_rows[wp++] = s1_active_rows[k];
        s1_active_rows.resize(wp);
      }
    }
    info.edges_eval = edges_eval;

    // 5. Native v12/v13 Mitosis (for exact T=500 parity gate)
    float mit_paid = 0.0f;
    if (native_mitosis_on) {
      int best_p = -1; float best_tr = 0.5f;
      for (int ai = 0; ai < n_awake; ++ai) {
        int i = active_idx[ai];
        if (trophic[i] > best_tr || (trophic[i] == best_tr && best_p >= 0 && uid[i] > uid[best_p])) {
          best_tr = trophic[i]; best_p = i;
        }
      }
      int dorm_k = -1; bool list_dirty = false;
      const int pool_cap = std::max(16, N_max - N_BND);
      const float eff_mitosis_cost = ecfg.mitosis_cost / float(pool_cap);
      if (best_p >= 0 && raw_E >= eff_mitosis_cost) {
        for (int k = N_BND; k < N_max; ++k)
          if (!alive[k] && (dorm_k < 0 || uid[k] > uid[dorm_k])) dorm_k = k;
        if (dorm_k >= 0) {
          alive[dorm_k] = 1;
          u[dorm_k] = h[dorm_k] = h_prev[dorm_k] = elig[dorm_k] = elig_post[dorm_k] = 0.0f;
          cur[dorm_k] = rate[dorm_k] = trophic[dorm_k] = dend[dorm_k] = 0.0f;
          ca_dec[dorm_k] = 0.45f;
          uid[dorm_k] = mix64(uid[best_p] ^ ((tick + 1ULL) * 0x9e3779b97f4a7c15ULL));
          s1_rows[dorm_k].clear(); s1_row_flag[dorm_k] = 0;
          for (int m = 0; m < N_max; ++m) {
            write_ws2(dorm_k, m, 0.0f, 0.0f);
            float w_in = 0.0f;
            if (alive[m] && m != dorm_k) {
              float jit = is_sensory_pre(m) ? (0.15f * hash_normal(uid[dorm_k], uid[m])) : 0.0f;
              w_in = 0.5f * read_w(m, best_p) + jit;
            }
            write_ws2(m, dorm_k, w_in, birth_s2_formula(dorm_k, m));
          }
          info.mitosis_ev = 1; mit_paid = eff_mitosis_cost; n_hid++; list_dirty = true;
        }
      }
      if (tick >= 64ULL) {
        for (int ai = 0; ai < n_awake; ++ai) {
          int i = active_idx[ai];
          if (i < N_BND || i == dorm_k) continue;
          if (h[i] == 0.0f && rate[i] < 1e-3f && trophic[i] < ecfg.apoptosis_th) {
            alive[i] = 0;
            u[i] = h[i] = h_prev[i] = elig[i] = elig_post[i] = cur[i] = rate[i] = trophic[i] = dend[i] = 0.0f;
            s1_rows[i].clear(); s1_row_flag[i] = 0;
            for (int m = 0; m < N_max; ++m) { write_ws2(i, m, 0.0f, 0.0f); write_ws2(m, i, 0.0f, 0.0f); }
            info.apoptosis_ev++; n_hid--; list_dirty = true;
          }
        }
      }
      if (list_dirty) rebuild_active_list();
    }

    info.n_awake = n_awake; info.n_hid = n_hid;
    const double hid_frac  = double(n_hid) / double(std::max(1, N_max - N_BND));
    const double mean_spk  = spike_sum / double(std::max(1, n_awake));
    const double fire_frac = double(n_spk) / double(std::max(1, n_awake));
    info.brain_atp = double(ecfg.c_hid_maint) * hid_frac + double(ecfg.c_spike_atp) * mean_spk
                   + double(ecfg.c_vesicle_atp) * fire_frac + double(mit_paid);
    tick++;
    return info;
  }

  ConnectomeStats measure_stats() const {
    ConnectomeStats st{};
    long long tot = 0, w_sat = 0, w_nz = 0, s2_con = 0;
    double sum_w = 0.0, sum_s2 = 0.0;
    #pragma omp parallel for reduction(+:tot,w_sat,w_nz,s2_con,sum_w,sum_s2) schedule(static) if (n_awake >= 1024)
    for (int aj = 0; aj < n_awake; ++aj) {
      int j = active_idx[aj];
      size_t row = size_t(j) * size_t(N_max);
      for (int ai = 0; ai < n_awake; ++ai) {
        int i = active_idx[ai];
        if (i == j || !is_plastic_post(i)) continue;
        tot++;
        if (mode == MODE_INT8_NEAREST) {
          int aw = std::abs(int(W_q[row + i]));
          int as = std::abs(int(S2_q[row + i]));
          if (aw == 127) w_sat++;
          if (aw > 0) w_nz++;
          if (as >= 32) s2_con++;
          sum_w += double(aw) * INV_Q; sum_s2 += double(as) * INV_Q;
        } else {
          float aw = absf(W_f[row + i]), as = absf(S2_f[row + i]);
          if (aw >= 3.984f) w_sat++;
          if (aw > 1e-6f) w_nz++;
          if (as >= 1.0f) s2_con++;
          sum_w += double(aw); sum_s2 += double(as);
        }
      }
    }
    if (tot > 0) {
      st.w_sat_127_pct = 100.0 * double(w_sat) / double(tot);
      st.w_nonzero_pct = 100.0 * double(w_nz) / double(tot);
      st.s2_consol_pct = 100.0 * double(s2_con) / double(tot);
      st.mean_abs_w = sum_w / double(tot); st.mean_abs_s2 = sum_s2 / double(tot);
    }
    return st;
  }
};

// ============================================================================
// Engine B: NVMeLivingBrainIFT3 — Unbounded 1.04B-Synapse 4KB-Page NVMe/mmap Brain
//           with Living-Neighbor Axon Sprouting + Reciprocal Minicolumn Attachment
// ============================================================================
struct alignas(4096) NVMePageIFT3 {
  uint32_t target_base[NVME_BLOCK_CNT]; // 128 B (UNWIRED_BLOCK = spare growth cone!)
  int8_t   w_q[NVME_FANOUT];            // 3,968 B -> exact 4,096 B!
};
static_assert(sizeof(NVMePageIFT3) == 4096, "NVMePageIFT3 must be exact 4096 B");

struct SparseSlotState {
  uint16_t slot;
  int8_t   s2_q;
  int8_t   pad;
  float    s1;
};

struct NVMeLivingBrainIFT3 {
  int N_total = 262144;
  int n_awake = 2048;
  int next_col_to_sprout = 0;  // Next 124-neuron minicolumn boundary to wire on growth
  int sensory_frontier_cursor = 13; // Rolling cursor in [13..31] preserving [1..12] childhood!
  float g_inh = 0.0f;
  float spine_ca_cutoff = 0.04f;
  bool  exact_parity_math = false;
  uint64_t tick = 0;
  uint64_t birth_seed = 0;
  Pure2CellDNA dna;
  EnergyConfig ecfg;

  int fd = -1;
  size_t mmap_bytes = 0;
  NVMePageIFT3 *pages = nullptr;

  std::vector<std::vector<SparseSlotState>> row_states;
  std::vector<int> s1_active_rows;
  std::vector<uint8_t> s1_row_flag;
  std::vector<int> recent_active_cort; // Ring of recently firing cortical neurons for reciprocal sprouting

  std::vector<float> u, h, h_prev, elig, elig_post, ca_dec, cur, rate, trophic, dend;
  std::vector<float> post_elig_tanh, z_post_unit;
  std::vector<uint64_t> uid;
  std::vector<int> spk_idx, elig_pre_idx;
  std::vector<int> row_touch_mark, work_rows_buf;
  std::vector<std::vector<SparseSlotState>> thread_next_st;
  int mark_epoch = 1;

  ~NVMeLivingBrainIFT3() { close_mmap(); }

  void close_mmap() {
    if (pages && pages != MAP_FAILED) {
      ::msync(pages, mmap_bytes, MS_SYNC);
      ::munmap(pages, mmap_bytes);
      pages = nullptr;
    }
    if (fd >= 0) { ::close(fd); fd = -1; }
  }

  // Wire a cortical neuron j's 4KB page strictly to LIVING non-overlapping minicolumns [0..n_awake)
  void wire_living_cortical_page(int j) {
    NVMePageIFT3 &pg = pages[j];
    std::memset(pg.w_q, 0, NVME_FANOUT);
    pg.target_base[0] = 0; // Block 0 ALWAYS anchored at [0..124) -> motor [48..55] + glottis [63]!
    for (int m = 1; m < NVME_BLOCK_CNT; ++m) pg.target_base[m] = UNWIRED_BLOCK;

    int num_live_cols = (n_awake > NVME_BLOCK_SZ) ? ((n_awake - NVME_BLOCK_SZ + NVME_BLOCK_SZ - 1) / NVME_BLOCK_SZ) : 0;
    if (num_live_cols <= 0) return;

    if (num_live_cols <= NVME_BLOCK_CNT - 1) {
      // Exact 100% dense living coverage with ZERO duplicates and spare growth cones left as UNWIRED_BLOCK!
      for (int c = 0; c < num_live_cols; ++c) {
        pg.target_base[1 + c] = uint32_t((1 + c) * NVME_BLOCK_SZ);
      }
    } else {
      // > 31 living minicolumns: pick 31 DISTINCT non-overlapping living minicolumns:
      //   - 12 local/recent minicolumns near j (including newborn frontier!)
      //   - 19 multiscale living minicolumns spanning [1..num_live_cols] (childhood + mesoscale!)
      std::vector<int> picked;
      picked.reserve(31);
      auto try_add = [&](int col_idx) {
        if (col_idx < 1 || col_idx > num_live_cols) return false;
        uint32_t base = uint32_t(col_idx * NVME_BLOCK_SZ);
        for (int p : picked) if (p == int(base)) return false;
        picked.push_back(int(base));
        return true;
      };
      int my_col = std::max(1, j / NVME_BLOCK_SZ);
      for (int d = 0; d <= 12 && int(picked.size()) < 12; ++d) {
        if (d == 0) try_add(my_col);
        else {
          if (int(picked.size()) < 12) try_add(my_col - d);
          if (int(picked.size()) < 12) try_add(my_col + d);
        }
      }
      // Guarantee early childhood cortex connectivity + multiscale living sampling
      uint64_t z = mix64(uid[j] ^ 0x517CC1B727220A95ULL);
      for (int attempt = 0; attempt < 256 && int(picked.size()) < 31; ++attempt) {
        z = mix64(z + uint64_t(attempt + 1) * 0x9e3779b97f4a7c15ULL);
        int col_idx = (attempt < 6) ? (1 + int(z % std::min(12, num_live_cols)))
                                    : (1 + int(z % num_live_cols));
        try_add(col_idx);
      }
      std::sort(picked.begin(), picked.end());
      for (size_t k = 0; k < picked.size(); ++k) pg.target_base[1 + k] = uint32_t(picked[k]);
    }
  }

  // Sprout a newly awakened 124-neuron minicolumn [col_base .. col_base + 124) into BOTH:
  //   1) Sensory fibers [0..47] & [56..59] (preserving blocks [1..12] for childhood engrams!)
  //   2) 32 active/living cortical neurons (using spare UNWIRED_BLOCK or lowest-|w| block, zero-shock!)
  void sprout_new_minicolumn(uint32_t col_base) {
    // 1. Sensory thalamocortical sprouting: keep blocks [1..12] anchored; fill UNWIRED or roll [13..31]
    int slot_block = -1;
    // Check if sensory fibers still have an UNWIRED_BLOCK spare growth cone
    for (int m = 1; m < NVME_BLOCK_CNT; ++m) {
      if (pages[0].target_base[m] == UNWIRED_BLOCK) { slot_block = m; break; }
    }
    if (slot_block < 0) {
      // All 31 blocks full (> 3,968 awake): roll frontier cursor in [13..31] (NEVER overwrite [1..12] childhood!)
      slot_block = sensory_frontier_cursor;
      sensory_frontier_cursor++;
      if (sensory_frontier_cursor >= NVME_BLOCK_CNT) sensory_frontier_cursor = 13;
    }

    for (int j = 0; j < N_BND; ++j) {
      if (!is_sensory_pre(j)) continue;
      NVMePageIFT3 &pg = pages[j];
      pg.target_base[slot_block] = col_base;
      int slot0 = slot_block * NVME_BLOCK_SZ;
      for (int c = 0; c < NVME_BLOCK_SZ; ++c) {
        int i = int(col_base) + c;
        if (i >= N_BND && i < N_total && i != j) {
          float w0 = 0.65f * hash_normal(uid[i], uid[j]);
          pg.w_q[slot0 + c] = quant_nearest(w0);
        } else {
          pg.w_q[slot0 + c] = 0;
        }
      }
      // Clear any stale sparse S1/S2 entries inside the sprouted block
      auto &st = row_states[j];
      if (!st.empty()) {
        st.erase(std::remove_if(st.begin(), st.end(), [&](const SparseSlotState &e) {
          return e.slot >= slot0 && e.slot < slot0 + NVME_BLOCK_SZ;
        }), st.end());
      }
    }

    // 2. Reciprocal cortical attachment: connect 32 living cortical neurons into col_base (zero-shock w=0)
    int n_attach = std::min(32, int(recent_active_cort.size()));
    for (int a = 0; a < n_attach; ++a) {
      int j = recent_active_cort[a];
      if (j < N_BND || j >= int(col_base)) continue;
      NVMePageIFT3 &pg = pages[j];
      // Skip if j already targets col_base
      bool already = false;
      int dst_blk = -1;
      for (int m = 1; m < NVME_BLOCK_CNT; ++m) {
        if (pg.target_base[m] == col_base) { already = true; break; }
        if (pg.target_base[m] == UNWIRED_BLOCK && dst_blk < 0) dst_blk = m;
      }
      if (already) continue;
      if (dst_blk < 0) {
        // Rewire the lowest-L1-weight non-motor block in [13..31] (zero-shock pruning & sprouting!)
        int best_m = 13;
        int best_l1 = 1 << 30;
        for (int m = 13; m < NVME_BLOCK_CNT; ++m) {
          int l1 = 0;
          const int8_t *wq = &pg.w_q[m * NVME_BLOCK_SZ];
          for (int c = 0; c < NVME_BLOCK_SZ; ++c) l1 += std::abs(int(wq[c]));
          if (l1 < best_l1) { best_l1 = l1; best_m = m; }
        }
        dst_blk = best_m;
      }
      pg.target_base[dst_blk] = col_base;
      int slot0 = dst_blk * NVME_BLOCK_SZ;
      std::memset(&pg.w_q[slot0], 0, NVME_BLOCK_SZ);
      auto &st = row_states[j];
      if (!st.empty()) {
        st.erase(std::remove_if(st.begin(), st.end(), [&](const SparseSlotState &e) {
          return e.slot >= slot0 && e.slot < slot0 + NVME_BLOCK_SZ;
        }), st.end());
      }
    }
  }

  bool init_or_create(const char *nvme_path, int n_total, int n_init_hid, int dna_ver,
                      const float *dna_raw, int hc, int hl,
                      uint64_t seed, EnergyConfig cfg, float ca_cut = 0.04f) {
    close_mmap();
    N_total = n_total;
    n_awake = std::min(N_total, N_BND + n_init_hid);
    spine_ca_cutoff = ca_cut;
    dna.decode(dna_raw, hc, hl, dna_ver);
    ecfg = cfg;
    tick = 0;
    g_inh = 0.0f;
    sensory_frontier_cursor = 13;
    birth_seed = seed ? seed : 0x123456789abcdef1ULL;

    mmap_bytes = size_t(N_total) * NVME_PAGE_BYTES;
    fd = ::open(nvme_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) return false;
    if (::ftruncate(fd, off_t(mmap_bytes)) != 0) { ::close(fd); fd = -1; return false; }
    void *ptr = ::mmap(nullptr, mmap_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) { ::close(fd); fd = -1; return false; }
    pages = static_cast<NVMePageIFT3 *>(ptr);

    u.assign(N_total, 0.0f); h.assign(N_total, 0.0f); h_prev.assign(N_total, 0.0f);
    elig.assign(N_total, 0.0f); elig_post.assign(N_total, 0.0f); ca_dec.assign(N_total, 0.45f);
    cur.assign(N_total, 0.0f); rate.assign(N_total, 0.0f); trophic.assign(N_total, 0.0f);
    dend.assign(N_total, 0.0f);
    post_elig_tanh.assign(N_total, 0.0f);
    z_post_unit.assign(size_t(N_total) * 16ULL, 0.0f);
    uid.resize(N_total);
    for (int i = 0; i < N_total; ++i) {
      uid[i] = mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    }

    row_states.assign(N_total, {});
    s1_active_rows.clear();
    s1_row_flag.assign(N_total, 0);
    recent_active_cort.clear();
    spk_idx.reserve(4096); elig_pre_idx.reserve(4096);
    row_touch_mark.assign(N_total, 0); work_rows_buf.reserve(4096);
    thread_next_st.assign(size_t(std::max(1, omp_get_max_threads())), {});
    mark_epoch = 1;

    // 1. Initialize dormant pages cleanly with UNWIRED_BLOCK headers + zero weights
    #pragma omp parallel for schedule(static)
    for (int j = n_awake; j < N_total; ++j) {
      NVMePageIFT3 &pg = pages[j];
      for (int m = 0; m < NVME_BLOCK_CNT; ++m) pg.target_base[m] = UNWIRED_BLOCK;
      std::memset(pg.w_q, 0, NVME_FANOUT);
    }

    // 2. Wire ALL awake neurons [0..n_awake) strictly to living non-overlapping minicolumns!
    int num_init_cols = (n_awake + NVME_BLOCK_SZ - 1) / NVME_BLOCK_SZ;
    next_col_to_sprout = num_init_cols;

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < n_awake; ++j) {
      if (is_sensory_pre(j)) {
        NVMePageIFT3 &pg = pages[j];
        std::memset(pg.w_q, 0, NVME_FANOUT);
        for (int m = 0; m < NVME_BLOCK_CNT; ++m) pg.target_base[m] = UNWIRED_BLOCK;
        int n_blk = std::min(NVME_BLOCK_CNT, num_init_cols);
        for (int m = 0; m < n_blk; ++m) {
          uint32_t base = uint32_t(m * NVME_BLOCK_SZ);
          pg.target_base[m] = base;
          for (int c = 0; c < NVME_BLOCK_SZ; ++c) {
            int i = int(base) + c;
            if (i >= N_BND && i < n_awake && i != j) {
              pg.w_q[m * NVME_BLOCK_SZ + c] = quant_nearest(0.65f * hash_normal(uid[i], uid[j]));
            }
          }
        }
      } else {
        wire_living_cortical_page(j);
      }
    }
    ::msync(pages, mmap_bytes, MS_SYNC);
    return true;
  }

  // Surplus neurogenesis: awaken +count neurons, wire newborn pages to living cortex,
  // and reciprocally sprout sensory + active cortical axons into every completed minicolumn!
  int awaken_surplus_minicolumn(int count) {
    int prev = n_awake;
    int next = std::min(N_total, n_awake + count);
    if (next <= prev) return 0;
    n_awake = next;

    // First populate sensory embryonic weights for partial current minicolumn if already wired
    for (int k = prev; k < next; ++k) {
      u[k] = h[k] = h_prev[k] = elig[k] = elig_post[k] = 0.0f;
      cur[k] = rate[k] = trophic[k] = dend[k] = 0.0f;
      ca_dec[k] = 0.45f;
      wire_living_cortical_page(k);
    }

    // Sprout every newly entered 124-neuron minicolumn boundary!
    int total_cols_now = (n_awake + NVME_BLOCK_SZ - 1) / NVME_BLOCK_SZ;
    while (next_col_to_sprout < total_cols_now) {
      uint32_t col_base = uint32_t(next_col_to_sprout * NVME_BLOCK_SZ);
      if (col_base + NVME_BLOCK_SZ <= uint32_t(N_total)) {
        sprout_new_minicolumn(col_base);
      }
      next_col_to_sprout++;
    }
    // Also ensure any newborn neuron k inside the already-sprouted frontier minicolumn has sensory RF
    int prev_col = prev / NVME_BLOCK_SZ;
    uint32_t prev_col_base = uint32_t(prev_col * NVME_BLOCK_SZ);
    for (int j = 0; j < N_BND; ++j) {
      if (!is_sensory_pre(j)) continue;
      NVMePageIFT3 &pg = pages[j];
      for (int m = 0; m < NVME_BLOCK_CNT; ++m) {
        if (pg.target_base[m] == prev_col_base) {
          for (int k = prev; k < std::min(next, int(prev_col_base) + NVME_BLOCK_SZ); ++k) {
            if (k >= N_BND && k != j) {
              pg.w_q[m * NVME_BLOCK_SZ + (k - int(prev_col_base))] =
                  quant_nearest(0.65f * hash_normal(uid[k], uid[j]));
            }
          }
          break;
        }
      }
    }
    return next - prev;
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

  StepTelemetry step(const float *x_ext, float blood_dE, float blood_E, bool plasticity_on = true) {
    StepTelemetry info{};

    // 1. Shift h -> h_prev, fast presynaptic calcium elig
    spk_idx.clear(); elig_pre_idx.clear();
    float e_pre = 0.0f, e_elig_pre = 0.0f;
    for (int j = 0; j < n_awake; ++j) {
      float hp = h[j];
      h_prev[j] = hp;
      if (hp != 0.0f) { spk_idx.push_back(j); e_pre = std::fma(hp, hp, e_pre); }
      float el = clampf(std::fma(ca_dec[j], elig[j], hp), 0.0f, 2.5f);
      if (el < 0.04f) el = 0.0f;
      elig[j] = el;
      if (el != 0.0f) { elig_pre_idx.push_back(j); e_elig_pre = std::fma(el, el, e_elig_pre); }
    }
    const float inv_rms = 1.0f / std::sqrt(e_pre + 1.0f);

    // 2. Unified Fast AMPA Current from 4KB mmap pages (strictly O(K_spk * 3,968)!)
    std::memset(cur.data(), 0, size_t(n_awake) * sizeof(float));
    const int n_spk = int(spk_idx.size());
    for (int k = 0; k < n_spk; ++k) {
      int j = spk_idx[k];
      float hp_q = h_prev[j] * inv_rms * INV_Q;
      const NVMePageIFT3 &pg = pages[j];
      for (int m = 0; m < NVME_BLOCK_CNT; ++m) {
        uint32_t ub = pg.target_base[m];
        if (ub == UNWIRED_BLOCK || int(ub) >= n_awake) continue;
        int base = int(ub);
        int lim = std::min(NVME_BLOCK_SZ, n_awake - base);
        const int8_t *wq = &pg.w_q[m * NVME_BLOCK_SZ];
        float *c_dst = &cur[base];
        #pragma omp simd
        for (int c = 0; c < lim; ++c) c_dst[c] += float(wq[c]) * hp_q;
      }
    }

    // 3. Homogeneous Soma C_theta (Exact v13 additive PV+ OR v12 multiplicative PV+)
    const bool is_v13 = (dna.version >= DNA_V13);
    const bool is_v14 = (dna.version == DNA_V14);
    const float pv_mult_v12 = 0.90f + g_inh;
    const float pv_k_star   = is_v13 ? dna.pv_k_star() : 12.5f;
    const float pv_eta      = is_v13 ? dna.pv_eta()    : 0.06f;

    double spike_sum = 0.0, a_pv_v12 = 0.0;
    int n_hid_fire = 0, n_elig_post = 0;
    float max_tr = -1e9f;

    #pragma omp parallel for reduction(+:spike_sum,a_pv_v12,n_hid_fire,n_elig_post) reduction(max:max_tr) schedule(static) if (n_awake >= 1024)
    for (int i = 0; i < n_awake; ++i) {
      bool is_cort = (i >= N_BND);
      float x_in = is_cort ? 0.0f : x_ext[i];
      float u_old = u[i];
      float leak, drv, th, namp, rdec, tr, dn, cdec;
      dna.eval_vertex(u_old, cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                      leak, drv, th, namp, rdec, tr, dn, cdec);
      float eps = hash_normal(uid[i], tick + 1ULL);
      float un = clampf(std::fma(1.0f - leak, u_old, cur[i] + x_in + std::fma(namp, eps, drv)), -5.0f, 5.0f);
      float th_eff = is_cort ? (is_v13 ? (th + g_inh) : (th * pv_mult_v12)) : th;
      float cort_gain = (is_v14 && is_cort) ? (1.0f + g_inh) : 1.0f;
      float hn = (un > th_eff) ? tanhf_c((un - th_eff) * cort_gain) : 0.0f;

      float th_ca = th_eff * sigf_c(-2.0f * dn);
      float post_ca = (un > th_ca) ? tanhf_c(un - th_ca) : 0.0f;
      float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, 2.5f);
      if (ep < spine_ca_cutoff) ep = 0.0f;

      u[i] = un; h[i] = hn; elig_post[i] = ep; ca_dec[i] = cdec;
      rate[i] = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
      trophic[i] = tr; dend[i] = dn;
      if (tr > max_tr) max_tr = tr;
      if (hn != 0.0f) {
        spike_sum += double(absf(hn));
        if (is_cort) {
          n_hid_fire++;
          if (!is_v13) a_pv_v12 += double(hn / (hn + 0.02f));
        }
      }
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

    // Track recently firing cortical neurons for reciprocal axon sprouting
    if (n_hid_fire > 0 && (tick & 7ULL) == 0ULL) {
      recent_active_cort.clear();
      for (int i = N_BND; i < n_awake && int(recent_active_cort.size()) < 64; ++i) {
        if (h[i] != 0.0f) recent_active_cort.push_back(i);
      }
    }

    if (e_pre > 0.0f) {
      float dg_inh = is_v13
          ? clampf(pv_eta * std::log((float(n_hid_fire) + 0.25f * pv_k_star) / (1.25f * pv_k_star)), -0.02f, 0.35f)
          : clampf(0.06f * std::log((float(a_pv_v12) + 0.5f) / 12.5f), -0.12f, 0.35f);
      g_inh = clampf(g_inh + dg_inh, 0.0f, 8.0f);
    }
    info.n_hid_firing = n_hid_fire;
    info.n_elig_post  = n_elig_post;
    info.max_trophic  = max_tr;

    // 4. Online L_phi Plasticity directly on 4KB mmap NVMe pages (bounded O(K * 3,968)!)
    long long edges_eval = 0;
    if (plasticity_on) {
      const float mup_dw_scale = 1.0f / std::sqrt(e_elig_pre + 1.0f);
      work_rows_buf.clear();
      int ep_mark = ++mark_epoch;
      if (ep_mark > 1000000000) { std::fill(row_touch_mark.begin(), row_touch_mark.end(), 0); ep_mark = mark_epoch = 1; }
      for (int j : elig_pre_idx) { row_touch_mark[j] = ep_mark; work_rows_buf.push_back(j); }
      for (int j : s1_active_rows) {
        if (row_touch_mark[j] != ep_mark) { row_touch_mark[j] = ep_mark; work_rows_buf.push_back(j); }
      }
      const int n_work = int(work_rows_buf.size());
      if (int(thread_next_st.size()) < omp_get_max_threads()) thread_next_st.resize(size_t(omp_get_max_threads()));

#if defined(__AVX512F__)
      const bool use_avx512 = (!exact_parity_math && dna.H_l == 16);
      const __m512 z_blood_v = use_avx512
          ? _mm512_mul_ps(_mm512_load_ps(dna.l_w1_T[10]), _mm512_set1_ps(blood_dE))
          : _mm512_setzero_ps();
#endif

      #pragma omp parallel for reduction(+:edges_eval) schedule(dynamic, 4) if (n_work >= 16)
      for (int wi = 0; wi < n_work; ++wi) {
        int tid = omp_get_thread_num();
        int j = work_rows_buf[wi];
        float ej = elig[j], hp = h_prev[j];
        bool sens_j = is_sensory_pre(j);
        NVMePageIFT3 &pg = pages[j];
        auto &st_vec = row_states[j];
        const size_t na = st_vec.size();

#if defined(__AVX512F__)
        // Fast in-place Phase B (ej == 0 && hp == 0)
        if (use_avx512 && ej == 0.0f && hp == 0.0f) {
          size_t wp = 0;
          for (size_t k = 0; k < na; ++k) {
            auto e = st_vec[k];
            if (e.s1 == 0.0f) { st_vec[wp++] = e; continue; }
            int m = e.slot / NVME_BLOCK_SZ;
            int c = e.slot % NVME_BLOCK_SZ;
            uint32_t ub = pg.target_base[m];
            if (ub == UNWIRED_BLOCK) continue;
            int i = int(ub) + c;
            if (i >= n_awake || i == j || !is_plastic_post(i)) { st_vec[wp++] = e; continue; }
            float w_old = float(pg.w_q[e.slot]) * INV_Q;
            float s2_old = float(e.s2_q) * INV_Q;
            float dw, ds2;
            dna.eval_edge_phaseB_avx512(z_blood_v, w_old, e.s1, s2_old, dw, ds2);
            pg.w_q[e.slot] = quant_nearest(clampf(w_old + mup_dw_scale * dw, -W_BOUND, W_BOUND));
            float s1_raw = clampf(0.965f * e.s1, -W_BOUND, W_BOUND);
            float s1_new = (absf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
            int8_t s2_q_new = quant_nearest(clampf(s2_old + ds2, -W_BOUND, W_BOUND));
            int8_t s2_def = (sens_j && i >= N_BND && i != j) ? quant_nearest(1.0f) : int8_t(0);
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
          for (int m = 0; m < NVME_BLOCK_CNT; ++m) {
            uint32_t ub = pg.target_base[m];
            int slot_base = m * NVME_BLOCK_SZ;
            if (ub == UNWIRED_BLOCK || int(ub) >= n_awake) {
              while (a < na && st_vec[a].slot < slot_base + NVME_BLOCK_SZ) next_st.push_back(st_vec[a++]);
              continue;
            }
            int base = int(ub);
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
#if defined(__AVX512F__)
              if (use_avx512 && coact) {
                dna.eval_edge_phaseA_avx512(ep_scale_j, post_elig_tanh[i], z_pre_j,
                                            &z_post_unit[size_t(i) * 16ULL], w_old, s1_old, s2_old, dw, ds1, ds2);
              } else
#endif
              {
                dna.eval_edge(hp, ej, h[i], elig_post[i], u[i], cur[i], dend[i], w_old, s1_old, s2_old, blood_dE, dw, ds1, ds2);
              }
              pg.w_q[slot] = quant_nearest(clampf(w_old + mup_dw_scale * dw, -W_BOUND, W_BOUND));
              float s1_raw = clampf(std::fma(0.965f, s1_old, ds1), -W_BOUND, W_BOUND);
              float s1_new = (absf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
              int8_t s2_q_new = quant_nearest(clampf(s2_old + ds2, -W_BOUND, W_BOUND));
              int8_t s2_def = (sens_j && i >= N_BND && i != j) ? quant_nearest(1.0f) : int8_t(0);
              if (s1_new != 0.0f || s2_q_new != s2_def) next_st.push_back({uint16_t(slot), s2_q_new, 0, s1_new});
              edges_eval++;
            }
            while (a < na && st_vec[a].slot < slot_base + NVME_BLOCK_SZ) next_st.push_back(st_vec[a++]);
          }
        } else {
          for (size_t k = 0; k < na; ++k) {
            auto e = st_vec[k];
            if (e.s1 == 0.0f) { next_st.push_back(e); continue; }
            int m = e.slot / NVME_BLOCK_SZ, c = e.slot % NVME_BLOCK_SZ;
            uint32_t ub = pg.target_base[m];
            if (ub == UNWIRED_BLOCK) continue;
            int i = int(ub) + c;
            if (i >= n_awake || i == j || !is_plastic_post(i)) { next_st.push_back(e); continue; }
            float w_old = float(pg.w_q[e.slot]) * INV_Q, s2_old = float(e.s2_q) * INV_Q;
            float dw, ds1, ds2;
            dna.eval_edge(hp, 0.0f, h[i], elig_post[i], u[i], cur[i], dend[i], w_old, e.s1, s2_old, blood_dE, dw, ds1, ds2);
            pg.w_q[e.slot] = quant_nearest(clampf(w_old + mup_dw_scale * dw, -W_BOUND, W_BOUND));
            float s1_raw = clampf(std::fma(0.965f, e.s1, ds1), -W_BOUND, W_BOUND);
            float s1_new = (absf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
            int8_t s2_q_new = quant_nearest(clampf(s2_old + ds2, -W_BOUND, W_BOUND));
            int8_t s2_def = (sens_j && i >= N_BND && i != j) ? quant_nearest(1.0f) : int8_t(0);
            if (s1_new != 0.0f || s2_q_new != s2_def) next_st.push_back({e.slot, s2_q_new, 0, s1_new});
            edges_eval++;
          }
        }
        st_vec.assign(next_st.begin(), next_st.end());
      }

      for (int j : work_rows_buf) {
        bool has_s1 = false;
        for (const auto &e : row_states[j]) if (e.s1 != 0.0f) { has_s1 = true; break; }
        if (has_s1 && !s1_row_flag[j]) { s1_row_flag[j] = 1; s1_active_rows.push_back(j); }
        else if (!has_s1 && s1_row_flag[j]) s1_row_flag[j] = 0;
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

  void sync_to_nvme(const char *meta_path) const {
    if (pages && pages != MAP_FAILED) ::msync(pages, mmap_bytes, MS_SYNC);
    if (meta_path && meta_path[0]) {
      FILE *f = std::fopen(meta_path, "wb");
      if (f) {
        uint32_t hdr[7] = {
          0x4E564D32U, uint32_t(N_total), uint32_t(n_awake),
          uint32_t(dna.version), uint32_t(dna.H_c), uint32_t(dna.H_l), uint32_t(dna.raw_copy.size())
        };
        std::fwrite(hdr, sizeof(uint32_t), 7, f);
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
    long long tot = 0, w_sat = 0, w_nz = 0, s2_con = 0, live_blks = 0, wired_blks = 0;
    double sum_w = 0.0, sum_s2 = 0.0;
    #pragma omp parallel for reduction(+:tot,w_sat,w_nz,s2_con,live_blks,wired_blks,sum_w,sum_s2) schedule(static)
    for (int j = 0; j < n_awake; ++j) {
      const NVMePageIFT3 &pg = pages[j];
      const bool sens_j = is_sensory_pre(j);
      for (int m = 0; m < NVME_BLOCK_CNT; ++m) {
        uint32_t ub = pg.target_base[m];
        if (ub == UNWIRED_BLOCK) continue;
        wired_blks++;
        if (int(ub) < n_awake) live_blks++;
        int base = int(ub);
        int lim = std::min(NVME_BLOCK_SZ, n_awake - base);
        if (lim <= 0) continue;
        int slot_base = m * NVME_BLOCK_SZ;
        for (int c = 0; c < lim; ++c) {
          int i = base + c;
          if (i == j || !is_plastic_post(i)) continue;
          tot++;
          int aw = std::abs(int(pg.w_q[slot_base + c]));
          if (aw == 127) w_sat++;
          if (aw > 0) w_nz++;
          sum_w += double(aw) * INV_Q;
        }
      }
      for (const auto &e : row_states[j]) {
        int as = std::abs(int(e.s2_q));
        if (as >= 32) s2_con++;
        sum_s2 += double(as) * INV_Q;
      }
      if (sens_j) {
        long long touched = static_cast<long long>(row_states[j].size());
        long long awake_cort = 0;
        for (int m = 0; m < NVME_BLOCK_CNT; ++m) {
          uint32_t ub = pg.target_base[m];
          if (ub == UNWIRED_BLOCK || int(ub) >= n_awake) continue;
          int lo = std::max(int(ub), N_BND);
          int hi = std::min(int(ub) + NVME_BLOCK_SZ, n_awake);
          if (hi > lo) awake_cort += (hi - lo);
        }
        long long untouched = std::max(0LL, awake_cort - touched);
        s2_con += untouched;
        sum_s2 += double(untouched);
      }
    }
    if (tot > 0) {
      st.w_sat_127_pct = 100.0 * double(w_sat) / double(tot);
      st.w_nonzero_pct = 100.0 * double(w_nz) / double(tot);
      st.s2_consol_pct = 100.0 * double(s2_con) / double(tot);
      st.mean_abs_w = sum_w / double(tot); st.mean_abs_s2 = sum_s2 / double(tot);
    }
    st.live_fanout_frac = wired_blks > 0 ? double(live_blks) / double(wired_blks) : 0.0;
    return st;
  }
};

} // namespace ift3
