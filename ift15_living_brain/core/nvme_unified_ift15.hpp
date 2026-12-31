#pragma once
// ============================================================================
// Starship IFT-15 — 1-Byte/Synapse (40.48 Billion Synapses, 64 GiB PCIe 5.0 NVMe)
//                   & O(active) Event-Driven Lazy-Soma Living-Brain Core
//                   (StreamLM v53 / v52 / v61 / v50 / v16)
//
// Strict Bitter-Lesson Compliance:
//   * Zero DNA evolution, zero DNA edits (loads unmodified SHA-256 frozen .bin).
//   * Compile-time specialized KernelMode dispatch (zero hot-loop branch overhead):
//       MODE_V16 = 0: U_DIM=1, legacy v16 clean anchor (2,008 B, 502 floats, 2-byte/syn)
//       MODE_V50 = 1: U_DIM=4, IFT-14 champion (2,588 B, 647 floats, 2-byte/syn, double-pass L_phi)
//       MODE_V52 = 2: U_DIM=4, 1-byte/synapse (2,460 B, 615 floats, zero S2, double-pass L_phi, |un|-th)
//       MODE_V53 = 3: U_DIM=4, 1-byte/synapse (2,460 B, 615 floats, zero S2, single-pass L_phi -50% FLOPs,
//                     biophysical depolarization-only spine-Ca un - th_eff, elig_post >= 0)
//       MODE_V61 = 4: U_DIM=4, 1-byte/synapse (2,332 B, 583 floats, zero S2, single-pass L_phi,
//                     depol-only Ca, C_IN=8 somatic metabolic-clock decoupling [0x blood_dE/blood_E in C_theta],
//                     event-driven [OFF_INTERO..OFF_INTERO+3] afferent interoceptive boundary fibers,
//                     supporting O(active) event-driven lazy resting-soma execution!)
//   * Supports N = 4,096 up to N = 8,388,608 (32.0 GiB RAM, 20.24B syn)
//     and N = 16,777,216 (64.0 GiB MAP_SHARED PCIe 5.0 NVMe, 40.48B syn, 0.00 GiB swap).
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <omp.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace ift15 {

enum KernelMode : int {
  MODE_V16 = 0,
  MODE_V50 = 1,
  MODE_V52 = 2,
  MODE_V53 = 3,
  MODE_V61 = 4
};

static constexpr int N_COCH      = 48;
static constexpr int OFF_PHON    = 48;
static constexpr int N_SPK       = 4;
static constexpr int N_PROP      = 3;
static constexpr int N_INTERO    = 4;
static constexpr int MAX_SEQ_LEN = 4;

static constexpr int MAX_H = 64;

static constexpr float Q_MAX   = 127.0f;
static constexpr float W_BOUND = 4.0f;
static constexpr float Q_SCALE = 31.75f;
static constexpr float INV_Q   = 4.0f / 127.0f;

static constexpr size_t   NVME_PAGE_BYTES = 4096;
static constexpr int      TILE_SZ         = 64;
static constexpr uint32_t UNWIRED_ID      = 0xFFFFFFFFU;

static constexpr char TABLE_8[9] = "@#$%&*+=";

template <int MODE>
struct ModeTraits {
  static constexpr int   U_DIM            = (MODE == MODE_V16) ? 1 : 4;
  static constexpr bool  IS_UNIFIED       = (MODE >= MODE_V50);
  static constexpr bool  IS_V50_PLUS      = (MODE >= MODE_V50);
  static constexpr bool  HAS_S2           = (MODE <= MODE_V50);
  static constexpr bool  SINGLE_PASS_LPHI = (MODE >= MODE_V53);
  static constexpr bool  DEPOL_ONLY_CA    = (MODE >= MODE_V53);
  static constexpr bool  IS_INTERO        = (MODE == MODE_V61);

  static constexpr int   C_IN             = IS_INTERO ? (4 + U_DIM) : (IS_UNIFIED ? (6 + U_DIM) : (7 + U_DIM));
  static constexpr int   C_OUT            = 6 + 2 * U_DIM;
  static constexpr int   L_IN             = HAS_S2 ? 12 : 11;
  static constexpr int   L_OUT            = (MODE == MODE_V50) ? 4 : 3;
  static constexpr int   N_TAIL           = IS_V50_PLUS ? 7 : 6;
  static constexpr int   L_OFF_BLOOD      = HAS_S2 ? 10 : 9;
  static constexpr int   L_OFF_BIAS       = HAS_S2 ? 11 : 10;
  static constexpr int   L_OUT_S1DEC      = (MODE == MODE_V50) ? 3 : 2;

  static constexpr float ELIG_CAP_VAL     = IS_V50_PLUS ? W_BOUND : 2.5f;
  static constexpr float POST_CA_CUT_V    = IS_V50_PLUS ? INV_Q : 0.16f;
  static constexpr float ELIG_PRE_CUT_V   = IS_V50_PLUS ? INV_Q : 0.04f;
  static constexpr float S1_CUT_V         = IS_V50_PLUS ? INV_Q : 0.04f;
  static constexpr float CA_DEC_INIT_V    = IS_V50_PLUS ? 0.0f : 0.45f;
  static constexpr float NOISE_SCALE_V    = IS_V50_PLUS ? INV_Q : 0.08f;
  static constexpr float DS1_SCALE_V      = IS_V50_PLUS ? 1.0f : 1.2f;
  static constexpr float DS2_SCALE_V      = IS_V50_PLUS ? 1.0f : 0.8f;
  static constexpr float LEGACY_S1_DEC    = 0.965f;
};

static inline float clampf(float x, float lo, float hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
static inline float absf(float x) { return x < 0.0f ? -x : x; }
static inline float copysignf_c(float mag, float sgn) { return std::copysign(mag, sgn); }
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

static inline uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline float hash_u01(uint64_t k1, uint64_t k2) {
  uint64_t a = mix64(k1 ^ (k2 * 0x9e3779b97f4a7c15ULL));
  return float(a >> 40) * float(1.0 / 16777216.0);
}

static inline float hash_normal(uint64_t k1, uint64_t k2) {
  uint64_t a = mix64(k1 ^ (k2 * 0x9e3779b97f4a7c15ULL));
  uint64_t b = mix64(a + 0x9e3779b97f4a7c15ULL);
  float u1 = float(a >> 40) * float(1.0 / 16777216.0);
  float u2 = float(b >> 40) * float(1.0 / 16777216.0);
  if (u1 < 1e-6f) u1 = 1e-6f;
  return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
}

static inline int8_t quant_nearest(float v) {
  float vc = clampf(v, -W_BOUND, W_BOUND);
  int q = int(std::nearbyintf(vc * Q_SCALE));
  if (q > 127) q = 127;
  if (q < -127) q = -127;
  return int8_t(q);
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
static inline __m512 fast_rcp512_ps(__m512 d) {
  __m512 r = _mm512_rcp14_ps(d);
  return _mm512_mul_ps(r, _mm512_fnmadd_ps(d, r, _mm512_set1_ps(2.0f)));
}
static inline __m512 fast_sig512_ps(__m512 z) {
  __m512 neg_z = _mm512_max_ps(_mm512_set1_ps(-16.0f),
                 _mm512_min_ps(_mm512_set1_ps(16.0f), _mm512_sub_ps(_mm512_setzero_ps(), z)));
  return fast_rcp512_ps(_mm512_add_ps(_mm512_set1_ps(1.0f), fast_exp512_ps(neg_z)));
}
static inline __m512 fast_silu512_ps(__m512 z) {
  return _mm512_mul_ps(z, fast_sig512_ps(z));
}
static inline __m512 fast_tanh512_ps(__m512 x) {
  __m512 ax = _mm512_andnot_ps(_mm512_set1_ps(-0.0f), x);
  ax = _mm512_min_ps(ax, _mm512_set1_ps(9.0f));
  __m512 e2 = fast_exp512_ps(_mm512_mul_ps(_mm512_set1_ps(-2.0f), ax));
  __m512 t  = _mm512_mul_ps(_mm512_sub_ps(_mm512_set1_ps(1.0f), e2),
                            fast_rcp512_ps(_mm512_add_ps(_mm512_set1_ps(1.0f), e2)));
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
static inline float fast_sigf_c(float x) {
  float xc = clampf(x, -16.0f, 16.0f);
  return 1.0f / (1.0f + fast_expf_scalar(-xc));
}
static inline __m512 fast_normal512_from_idx(uint64_t birth_seed, int idx_base, uint64_t t1) {
  const __m512i c1     = _mm512_set1_epi64(0xbf58476d1ce4e5b9ULL);
  const __m512i c2     = _mm512_set1_epi64(0x94d049bb133111ebULL);
  const __m512i golden = _mm512_set1_epi64(0x9e3779b97f4a7c15ULL);
  const __m512i bseed  = _mm512_set1_epi64(birth_seed);
  const __m512i k2     = _mm512_set1_epi64(t1 * 0x9e3779b97f4a7c15ULL);
  const __m512i mask16 = _mm512_set1_epi64(0xFFFFULL);
  auto mix_half = [&](int off) -> __m256i {
    __m512i id = _mm512_set_epi64(
        uint64_t(idx_base + off + 8), uint64_t(idx_base + off + 7),
        uint64_t(idx_base + off + 6), uint64_t(idx_base + off + 5),
        uint64_t(idx_base + off + 4), uint64_t(idx_base + off + 3),
        uint64_t(idx_base + off + 2), uint64_t(idx_base + off + 1));
    __m512i u = _mm512_xor_si512(bseed, _mm512_mullo_epi64(id, golden));
    u = _mm512_mullo_epi64(_mm512_xor_si512(u, _mm512_srli_epi64(u, 30)), c1);
    u = _mm512_mullo_epi64(_mm512_xor_si512(u, _mm512_srli_epi64(u, 27)), c2);
    u = _mm512_xor_si512(u, _mm512_srli_epi64(u, 31));
    __m512i z = _mm512_xor_si512(u, k2);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 30)), c1);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 27)), c2);
    z = _mm512_xor_si512(z, _mm512_srli_epi64(z, 31));
    __m512i s0 = _mm512_and_si512(z, mask16);
    __m512i s1 = _mm512_and_si512(_mm512_srli_epi64(z, 16), mask16);
    __m512i s2 = _mm512_and_si512(_mm512_srli_epi64(z, 32), mask16);
    __m512i s3 = _mm512_srli_epi64(z, 48);
    __m512i sum = _mm512_add_epi64(_mm512_add_epi64(s0, s1), _mm512_add_epi64(s2, s3));
    return _mm512_cvtepi64_epi32(sum);
  };
  __m256i lo = mix_half(0);
  __m256i hi = mix_half(8);
  __m512i all_i32 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
  __m512 all_f = _mm512_cvtepi32_ps(all_i32);
  return _mm512_mul_ps(_mm512_sub_ps(all_f, _mm512_set1_ps(131070.0f)),
                       _mm512_set1_ps(1.0f / 37837.22f));
}
static inline __m512 fast_birth_normal512(uint64_t seed_j, int idx_base) {
  const __m512i c1     = _mm512_set1_epi64(0xbf58476d1ce4e5b9ULL);
  const __m512i c2     = _mm512_set1_epi64(0x94d049bb133111ebULL);
  const __m512i golden = _mm512_set1_epi64(0x9e3779b97f4a7c15ULL);
  const __m512i sj     = _mm512_set1_epi64(seed_j);
  const __m512i mask16 = _mm512_set1_epi64(0xFFFFULL);
  auto mix_half = [&](int off) -> __m256i {
    __m512i id = _mm512_set_epi64(
        uint64_t(idx_base + off + 8), uint64_t(idx_base + off + 7),
        uint64_t(idx_base + off + 6), uint64_t(idx_base + off + 5),
        uint64_t(idx_base + off + 4), uint64_t(idx_base + off + 3),
        uint64_t(idx_base + off + 2), uint64_t(idx_base + off + 1));
    __m512i z = _mm512_xor_si512(sj, _mm512_mullo_epi64(id, golden));
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 30)), c1);
    z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 27)), c2);
    z = _mm512_xor_si512(z, _mm512_srli_epi64(z, 31));
    __m512i s0 = _mm512_and_si512(z, mask16);
    __m512i s1 = _mm512_and_si512(_mm512_srli_epi64(z, 16), mask16);
    __m512i s2 = _mm512_and_si512(_mm512_srli_epi64(z, 32), mask16);
    __m512i s3 = _mm512_srli_epi64(z, 48);
    __m512i sum = _mm512_add_epi64(_mm512_add_epi64(s0, s1), _mm512_add_epi64(s2, s3));
    return _mm512_cvtepi64_epi32(sum);
  };
  __m256i lo = mix_half(0);
  __m256i hi = mix_half(8);
  __m512i all_i32 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
  return _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(all_i32), _mm512_set1_ps(131070.0f)),
                       _mm512_set1_ps(1.0f / 37837.22f));
}
#else
static inline float fast_tanhf_c(float x) { return tanhf_c(x); }
static inline float fast_sigf_c(float x)  { return sigf_c(x); }
#endif

static inline int action_index_of_byte_8(uint8_t u8) {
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

static inline int char_to_port_idx(uint8_t u8, int M) {
  if (M == 8) return action_index_of_byte_8(u8);
  if (M == 96) {
    if (u8 >= 32 && u8 <= 126) return int(u8 - 32);
    if (u8 == '\n') return 95;
    return -1;
  }
  return -1;
}

static inline uint8_t port_idx_to_char(int idx, int M) {
  if (idx < 0 || idx >= M) return 0;
  if (M == 8)  return uint8_t(TABLE_8[idx]);
  if (M == 96) return (idx == 95) ? uint8_t('\n') : uint8_t(32 + idx);
  return 0;
}

static inline void encode_cochlea_amp(uint8_t u8, float amp, float *x_coch48) {
  for (int c = 0; c < N_COCH; ++c) x_coch48[c] = 0.0f;
  if (u8 == 0) return;
  uint64_t h = mix64(uint64_t(u8) * 0x9e3779b97f4a7c15ULL ^ 0x517cc1b727220a95ULL);
  for (int b = 0; b < 4; ++b) {
    uint64_t hb = mix64(h + uint64_t(b) * 0xbf58476d1ce4e5b9ULL);
    int idx = b * 12 + int(hb % 12ULL);
    x_coch48[idx] = amp;
  }
}

static inline void encode_cochlea_chord_m(
    const float *prev_a, int M_ports, const int8_t *perm_or_null, float *x_coch48) {
  for (int c = 0; c < N_COCH; ++c) x_coch48[c] = 0.0f;
  for (int m = 0; m < M_ports; ++m) {
    float am = prev_a[m];
    if (am <= 0.0f) continue;
    int g = perm_or_null ? int(perm_or_null[m]) : m;
    uint8_t u8 = port_idx_to_char(g, M_ports);
    if (u8 == 0) continue;
    uint64_t h = mix64(uint64_t(u8) * 0x9e3779b97f4a7c15ULL ^ 0x517cc1b727220a95ULL);
    for (int b = 0; b < 4; ++b) {
      uint64_t hb = mix64(h + uint64_t(b) * 0xbf58476d1ce4e5b9ULL);
      int idx = b * 12 + int(hb % 12ULL);
      x_coch48[idx] += 1.5f * am;
    }
  }
  for (int c = 0; c < N_COCH; ++c) {
    if (x_coch48[c] > 1.5f) x_coch48[c] = 1.5f;
  }
}

static inline void encode_chord_prop_m(const float *prev_a, int M_ports, float *x_prop3) {
  float a_sum = 0.0f, c_sum = 0.0f, s_sum = 0.0f;
  const float step_ang = 6.2831853071795864769f / float(M_ports);
  for (int m = 0; m < M_ports; ++m) {
    float am = prev_a[m];
    if (am == 0.0f) continue;
    a_sum += am;
    float ang = step_ang * float(m);
    c_sum = std::fma(am, std::cos(ang), c_sum);
    s_sum = std::fma(am, std::sin(ang), s_sum);
  }
  x_prop3[0] = 0.35f * tanhf_c(a_sum);
  x_prop3[1] = 0.35f * c_sum;
  x_prop3[2] = 0.35f * s_sum;
}

// Exact StreamLM v61 event-driven push-pull interoception (0.0 at resting homeostasis E in [65, 125])
static inline void encode_interoception_v61(float prev_gain, float prev_loss, float E, float *x_intero4) {
  x_intero4[0] = (prev_gain > 0.0f) ? tanhf_c(prev_gain * 0.1f) : 0.0f;
  x_intero4[1] = (prev_loss > 0.0f) ? tanhf_c(prev_loss * 0.1f) : 0.0f;
  x_intero4[2] = (E > 125.0f) ? clampf((E - 125.0f) * 0.01f, 0.0f, 1.5f) : 0.0f;
  x_intero4[3] = (E < 65.0f)  ? clampf((65.0f - E) * (1.0f / 65.0f), 0.0f, 1.0f) : 0.0f;
}

// ============================================================================
// Pure2CellDNA15<MODE>: Exact multi-mode genome decoder & evaluators
// ============================================================================
template <int MODE>
struct Pure2CellDNA15 {
  using Tr = ModeTraits<MODE>;
  static constexpr int   U_DIM            = Tr::U_DIM;
  static constexpr bool  IS_UNIFIED       = Tr::IS_UNIFIED;
  static constexpr bool  IS_V50_PLUS      = Tr::IS_V50_PLUS;
  static constexpr bool  HAS_S2           = Tr::HAS_S2;
  static constexpr bool  SINGLE_PASS_LPHI = Tr::SINGLE_PASS_LPHI;
  static constexpr bool  DEPOL_ONLY_CA    = Tr::DEPOL_ONLY_CA;
  static constexpr bool  IS_INTERO        = Tr::IS_INTERO;
  static constexpr int   C_IN             = Tr::C_IN;
  static constexpr int   C_OUT            = Tr::C_OUT;
  static constexpr int   L_IN             = Tr::L_IN;
  static constexpr int   L_OUT            = Tr::L_OUT;
  static constexpr int   N_TAIL           = Tr::N_TAIL;
  static constexpr int   L_OFF_BLOOD      = Tr::L_OFF_BLOOD;
  static constexpr int   L_OFF_BIAS       = Tr::L_OFF_BIAS;
  static constexpr int   L_OUT_S1DEC      = Tr::L_OUT_S1DEC;
  static constexpr float ELIG_CAP_VAL     = Tr::ELIG_CAP_VAL;
  static constexpr float NOISE_SCALE_V    = Tr::NOISE_SCALE_V;
  static constexpr float DS1_SCALE_V      = Tr::DS1_SCALE_V;
  static constexpr float DS2_SCALE_V      = Tr::DS2_SCALE_V;

  int H_c = 16, H_l = 16;
  alignas(64) float c_w1[MAX_H * C_IN];
  alignas(64) float c_w2[C_OUT * MAX_H];
  alignas(64) float l_w1[MAX_H * L_IN];
  alignas(64) float l_w2[L_OUT * MAX_H];
  alignas(64) float l_w1_T[L_IN][MAX_H];
  float s1_p     = 0.0f;
  float pv_p[2]  = {0.0f, 0.0f};
  float dev_p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  std::vector<float> raw_copy;

  static inline int float_count(int hc, int hl) {
    return hc * (C_IN + C_OUT) + hl * (L_IN + L_OUT) + N_TAIL;
  }

  void decode(const float *raw, int hc, int hl) {
    H_c = hc; H_l = hl;
    int total = float_count(hc, hl);
    raw_copy.assign(raw, raw + total);
    std::memset(c_w1, 0, sizeof(c_w1));
    std::memset(c_w2, 0, sizeof(c_w2));
    std::memset(l_w1, 0, sizeof(l_w1));
    std::memset(l_w2, 0, sizeof(l_w2));
    std::memset(l_w1_T, 0, sizeof(l_w1_T));
    int off = 0;
    for (int i = 0; i < H_c * C_IN; ++i)  c_w1[i] = raw[off++];
    for (int i = 0; i < C_OUT * H_c; ++i) c_w2[i] = raw[off++];
    for (int i = 0; i < H_l * L_IN; ++i)  l_w1[i] = raw[off++];
    for (int i = 0; i < L_OUT * H_l; ++i) l_w2[i] = raw[off++];
    if constexpr (IS_V50_PLUS) {
      s1_p = raw[off++];
    } else {
      s1_p = 0.0f;
    }
    pv_p[0]  = raw[off++];
    pv_p[1]  = raw[off++];
    dev_p[0] = raw[off++];
    dev_p[1] = raw[off++];
    dev_p[2] = raw[off++];
    dev_p[3] = raw[off++];
    for (int j = 0; j < L_IN; ++j)
      for (int h = 0; h < H_l; ++h) l_w1_T[j][h] = l_w1[h * L_IN + j];
  }

  // Legacy v16 PV+ log-PID helpers (strictly unused in MODE_V50+)
  inline float legacy_pv_k_star() const { return 16.0f * std::exp(clampf(pv_p[0], -4.0f, 4.0f)); }
  inline float legacy_pv_eta()    const { return 0.12f * sigf_c(pv_p[1]); }
  // Biophysical same-tick perisomatic PV+ shunting helpers (MODE_V50+)
  inline float pv_alpha() const { return INV_Q * std::exp(clampf(pv_p[0], -4.0f, 4.0f)); }
  inline float pv_gamma() const { return sigf_c(pv_p[1]); }

  inline float sens_th()    const { return clampf(dev_p[0], -3.0f, 3.0f); }
  inline float sens_sigma() const { return softplusf_c(dev_p[1]); }
  inline int8_t sens_s2_q() const { return quant_nearest(sigf_c(dev_p[1])); }
  inline float cc_density() const { return 0.20f * sigf_c(-dev_p[2]); }
  inline float cc_sigma()   const { return 0.50f * sigf_c(dev_p[3]); }

  inline bool is_sensory_recipient(int i, int n_bnd, uint64_t uid_i) const {
    if (i < n_bnd) return false;
    return hash_normal(uid_i, 0x5E45ULL) > sens_th();
  }

  inline int8_t birth_weight_q(int i, int j, int n_bnd, int off_spk,
                               uint64_t uid_i, uint64_t uid_j, bool i_is_sens_rec) const {
    if (i == j || i < n_bnd) return int8_t(0);
    bool j_sens = IS_INTERO
        ? ((j < N_COCH) || (j >= off_spk && j < n_bnd))
        : ((j < N_COCH) || (j >= off_spk && j < off_spk + N_SPK));
    if (j_sens) {
      if (!i_is_sens_rec) return int8_t(0);
      return quant_nearest(sens_sigma() * hash_normal(uid_i, uid_j));
    }
    if (j >= n_bnd) {
      if (hash_u01(uid_i, uid_j ^ 0xCC01ULL) < cc_density()) {
        return quant_nearest(cc_sigma() * hash_normal(uid_i ^ 0x99ULL, uid_j));
      }
    }
    return int8_t(0);
  }

  inline int8_t birth_s2_q(int i, int j, int n_bnd, int off_spk, bool i_is_sens_rec) const {
    if constexpr (!HAS_S2) return int8_t(0);
    bool j_sens = (j < N_COCH) || (j >= off_spk && j < off_spk + N_SPK);
    if (i >= n_bnd && i != j && j_sens && i_is_sens_rec) return sens_s2_q();
    return int8_t(0);
  }

  inline void eval_vertex_exact(
      const float *u_vec, float cur_i, float x_in_i, float h_prev_i,
      float rate_i, float blood_dE, float blood_E,
      float *leak_o, float *drive_o, float &th_o,
      float &noise_o, float &rdec_o, float &trophic_o, float &dend_o, float &cadec_o) const {
    float x[C_IN];
    for (int k = 0; k < U_DIM; ++k) x[k] = u_vec[k];
    if constexpr (IS_INTERO) {
      (void)blood_dE; (void)blood_E;
      x[U_DIM + 0] = cur_i + x_in_i;
      x[U_DIM + 1] = h_prev_i;
      x[U_DIM + 2] = rate_i;
      x[U_DIM + 3] = 1.0f;
    } else if constexpr (IS_UNIFIED) {
      x[U_DIM + 0] = cur_i + x_in_i;
      x[U_DIM + 1] = h_prev_i;
      x[U_DIM + 2] = rate_i;
      x[U_DIM + 3] = blood_dE;
      x[U_DIM + 4] = blood_E;
      x[U_DIM + 5] = 1.0f;
    } else {
      x[U_DIM + 0] = cur_i;
      x[U_DIM + 1] = x_in_i;
      x[U_DIM + 2] = h_prev_i;
      x[U_DIM + 3] = rate_i;
      x[U_DIM + 4] = blood_dE;
      x[U_DIM + 5] = blood_E;
      x[U_DIM + 6] = 1.0f;
    }
    float o[C_OUT];
    for (int q = 0; q < C_OUT; ++q) o[q] = 0.0f;
    for (int h = 0; h < H_c; ++h) {
      const float *wh = &c_w1[h * C_IN];
      float z = 0.0f;
      for (int j = 0; j < C_IN; ++j) z = std::fma(wh[j], x[j], z);
      float a = siluf_c(z);
      for (int q = 0; q < C_OUT; ++q) o[q] = std::fma(c_w2[q * H_c + h], a, o[q]);
    }
    for (int k = 0; k < U_DIM; ++k) {
      leak_o[k]  = sigf_c(o[k]);
      drive_o[k] = o[U_DIM + k];
    }
    constexpr int ob = 2 * U_DIM;
    th_o      = softplusf_c(o[ob + 0]);
    float ns  = sigf_c(o[ob + 1]);
    if constexpr (IS_UNIFIED) {
      noise_o = NOISE_SCALE_V * ns * ns;
    } else {
      noise_o = NOISE_SCALE_V * ns;
    }
    rdec_o    = sigf_c(o[ob + 2]);
    trophic_o = o[ob + 3];
    dend_o    = tanhf_c(o[ob + 4]);
    if constexpr (IS_V50_PLUS) {
      cadec_o = sigf_c(o[ob + 5]);
    } else {
      cadec_o = 0.90f * sigf_c(o[ob + 5]);
    }
  }

  inline void eval_edge_exact(
      float h_pre, float elig_pre, float h_post, float elig_post,
      float u_post, float cur_post, float dend_post,
      float w_ij, float s1_ij, float s2_ij, float blood_dE,
      float &dw_o, float &ds1_o, float &ds2_o, float &s1_dec_o) const {
    float ep_scale    = tanhf_c(ELIG_CAP_VAL * elig_pre);
    float ep_mag      = (IS_UNIFIED && !DEPOL_ONLY_CA) ? absf(elig_post) : elig_post;
    float coact_gate  = ep_scale * tanhf_c(ELIG_CAP_VAL * ep_mag);
    float tag_gate    = tanhf_c(ELIG_CAP_VAL * absf(s1_ij));
    float active_gate = clampf(coact_gate + tag_gate, 0.0f, 1.0f);

    if constexpr (SINGLE_PASS_LPHI) {
      (void)s2_ij;
      float x[L_IN] = {
        h_pre, elig_pre, h_post, elig_post,
        u_post, cur_post, dend_post,
        w_ij, s1_ij, blood_dE, 1.0f
      };
      float o[L_OUT] = {0.0f, 0.0f, 0.0f};
      for (int h = 0; h < H_l; ++h) {
        const float *wh = &l_w1[h * L_IN];
        float z = 0.0f;
        for (int j = 0; j < L_IN; ++j) z = std::fma(wh[j], x[j], z);
        float a = siluf_c(z);
        for (int q = 0; q < L_OUT; ++q) o[q] = std::fma(l_w2[q * H_l + h], a, o[q]);
      }
      dw_o     = active_gate * W_BOUND * tanhf_c(o[0]);
      ds1_o    = coact_gate  * tanhf_c(o[1]);
      ds2_o    = 0.0f;
      s1_dec_o = sigf_c(s1_p + o[2]);
    } else if constexpr (!HAS_S2) {
      // MODE_V52: 1-byte/synapse, double-pass silu(z) - silu(zr)
      (void)s2_ij;
      float x[L_IN] = {
        h_pre, elig_pre,
        ep_scale * h_post, ep_scale * elig_post,
        ep_scale * u_post, ep_scale * cur_post, ep_scale * dend_post,
        w_ij, s1_ij, blood_dE, 1.0f
      };
      float xr[L_IN] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        w_ij, s1_ij, 0.0f, 1.0f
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
      dw_o     = active_gate * W_BOUND * tanhf_c(o[0]);
      ds1_o    = coact_gate  * tanhf_c(o[1]);
      ds2_o    = 0.0f;
      s1_dec_o = sigf_c(s1_p + o[2]);
    } else {
      // MODE_V16 / MODE_V50: 2-byte/synapse, double-pass silu(z) - silu(zr)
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
      float o[L_OUT];
      for (int q = 0; q < L_OUT; ++q) o[q] = 0.0f;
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
      dw_o  = active_gate * W_BOUND * tanhf_c(o[0]);
      ds1_o = coact_gate  * DS1_SCALE_V * tanhf_c(o[1]);
      ds2_o = active_gate * DS2_SCALE_V * tanhf_c(o[2]);
      if constexpr (IS_V50_PLUS) {
        s1_dec_o = sigf_c(s1_p + o[3]);
      } else {
        s1_dec_o = Tr::LEGACY_S1_DEC;
      }
    }
  }

  inline float s1_dec_idle() const {
    if constexpr (IS_V50_PLUS) return sigf_c(s1_p);
    else return Tr::LEGACY_S1_DEC;
  }

#if defined(__AVX512F__)
  inline void eval_vertex_16cort_avx512(
      const __m512 *u_v, __m512 cur_v, __m512 hp_v, __m512 rate_v,
      float blood_dE, float blood_E,
      __m512 *leak_o, __m512 *drive_o, __m512 &th_o, __m512 &noise_o,
      __m512 &rdec_o, __m512 &dend_o, __m512 &cadec_o) const {
    __m512 o_lk[U_DIM], o_dr[U_DIM];
    for (int k = 0; k < U_DIM; ++k) { o_lk[k] = _mm512_setzero_ps(); o_dr[k] = _mm512_setzero_ps(); }
    __m512 o_th = _mm512_setzero_ps(), o_ns = _mm512_setzero_ps();
    __m512 o_rd = _mm512_setzero_ps(), o_dn = _mm512_setzero_ps(), o_cd = _mm512_setzero_ps();
    const int hc = H_c;
    constexpr int ob = 2 * U_DIM;
    constexpr int OFF_HP = IS_UNIFIED ? (U_DIM + 1) : (U_DIM + 2);
    constexpr int OFF_RT = IS_UNIFIED ? (U_DIM + 2) : (U_DIM + 3);
    const float *w2_th = &c_w2[(ob + 0) * hc], *w2_ns = &c_w2[(ob + 1) * hc];
    const float *w2_rd = &c_w2[(ob + 2) * hc], *w2_dn = &c_w2[(ob + 4) * hc], *w2_cd = &c_w2[(ob + 5) * hc];
    for (int h = 0; h < hc; ++h) {
      const float *wh = &c_w1[h * C_IN];
      __m512 z;
      if constexpr (IS_INTERO) {
        (void)blood_dE; (void)blood_E;
        z = _mm512_set1_ps(wh[U_DIM + 3]);
      } else {
        constexpr int OFF_BD = IS_UNIFIED ? (U_DIM + 3) : (U_DIM + 4);
        constexpr int OFF_BE = IS_UNIFIED ? (U_DIM + 4) : (U_DIM + 5);
        constexpr int OFF_B1 = IS_UNIFIED ? (U_DIM + 5) : (U_DIM + 6);
        z = _mm512_set1_ps(wh[OFF_BD] * blood_dE + wh[OFF_BE] * blood_E + wh[OFF_B1]);
      }
      for (int k = 0; k < U_DIM; ++k) z = _mm512_fmadd_ps(_mm512_set1_ps(wh[k]), u_v[k], z);
      z = _mm512_fmadd_ps(_mm512_set1_ps(wh[U_DIM + 0]), cur_v, z);
      z = _mm512_fmadd_ps(_mm512_set1_ps(wh[OFF_HP]), hp_v, z);
      z = _mm512_fmadd_ps(_mm512_set1_ps(wh[OFF_RT]), rate_v, z);
      __m512 a = fast_silu512_ps(z);
      for (int k = 0; k < U_DIM; ++k) {
        o_lk[k] = _mm512_fmadd_ps(_mm512_set1_ps(c_w2[k * hc + h]), a, o_lk[k]);
        o_dr[k] = _mm512_fmadd_ps(_mm512_set1_ps(c_w2[(U_DIM + k) * hc + h]), a, o_dr[k]);
      }
      o_th = _mm512_fmadd_ps(_mm512_set1_ps(w2_th[h]), a, o_th);
      o_ns = _mm512_fmadd_ps(_mm512_set1_ps(w2_ns[h]), a, o_ns);
      o_rd = _mm512_fmadd_ps(_mm512_set1_ps(w2_rd[h]), a, o_rd);
      o_dn = _mm512_fmadd_ps(_mm512_set1_ps(w2_dn[h]), a, o_dn);
      o_cd = _mm512_fmadd_ps(_mm512_set1_ps(w2_cd[h]), a, o_cd);
    }
    for (int k = 0; k < U_DIM; ++k) {
      leak_o[k]  = fast_sig512_ps(o_lk[k]);
      drive_o[k] = o_dr[k];
    }
    th_o = fast_log1p_exp512_ps(o_th);
    __m512 ns = fast_sig512_ps(o_ns);
    if constexpr (IS_UNIFIED) {
      noise_o = _mm512_mul_ps(_mm512_set1_ps(NOISE_SCALE_V), _mm512_mul_ps(ns, ns));
    } else {
      noise_o = _mm512_mul_ps(_mm512_set1_ps(NOISE_SCALE_V), ns);
    }
    rdec_o = fast_sig512_ps(o_rd);
    dend_o = fast_tanh512_ps(o_dn);
    if constexpr (IS_V50_PLUS) {
      cadec_o = fast_sig512_ps(o_cd);
    } else {
      cadec_o = _mm512_mul_ps(_mm512_set1_ps(0.90f), fast_sig512_ps(o_cd));
    }
  }

  // Strictly for double-pass modes (!SINGLE_PASS_LPHI: v16, v50, v52) when ej==0 && hp==0
  inline void eval_edge_phaseB_avx512(
      const __m512 *z_blood_chunks, float w_ij, float s1_ij, float s2_ij,
      float &dw_o, float &ds2_o, float &s1_dec_o) const {
    float tag_gate = fast_tanhf_c(ELIG_CAP_VAL * absf(s1_ij));
    float o0 = 0.0f, o2 = 0.0f, o_dec = 0.0f;
    const __m512 v_w  = _mm512_set1_ps(w_ij);
    const __m512 v_s1 = _mm512_set1_ps(s1_ij);
    const __m512 v_s2 = _mm512_set1_ps(s2_ij);
    for (int c = 0, hb = 0; hb < H_l; ++c, hb += 16) {
      __m512 zr = _mm512_loadu_ps(&l_w1_T[L_OFF_BIAS][hb]);
      if (w_ij != 0.0f) zr = _mm512_fmadd_ps(_mm512_loadu_ps(&l_w1_T[7][hb]), v_w, zr);
      zr = _mm512_fmadd_ps(_mm512_loadu_ps(&l_w1_T[8][hb]), v_s1, zr);
      if constexpr (HAS_S2) {
        if (s2_ij != 0.0f) zr = _mm512_fmadd_ps(_mm512_loadu_ps(&l_w1_T[9][hb]), v_s2, zr);
      }
      __m512 z = _mm512_add_ps(zr, z_blood_chunks[c]);
      __m512 da = _mm512_sub_ps(fast_silu512_ps(z), fast_silu512_ps(zr));
      o0 += _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_loadu_ps(&l_w2[0 * H_l + hb]), da));
      if constexpr (HAS_S2) {
        o2 += _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_loadu_ps(&l_w2[2 * H_l + hb]), da));
      }
      if constexpr (IS_V50_PLUS) {
        o_dec += _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_loadu_ps(&l_w2[L_OUT_S1DEC * H_l + hb]), da));
      }
    }
    dw_o  = tag_gate * W_BOUND * fast_tanhf_c(o0);
    ds2_o = HAS_S2 ? (tag_gate * DS2_SCALE_V * fast_tanhf_c(o2)) : 0.0f;
    if constexpr (IS_V50_PLUS) {
      s1_dec_o = fast_sigf_c(s1_p + o_dec);
    } else {
      s1_dec_o = Tr::LEGACY_S1_DEC;
    }
  }

  inline void eval_edge_16post_avx512(
      const float *z_pre_h, float ep_scale, bool any_coact,
      __m512 h_post_v, __m512 ep_post_v, __m512 u_post_v, __m512 cur_post_v, __m512 dend_post_v,
      __m512 w_v, __m512 s1_v, __m512 s2_v,
      __m512 &dw_o, __m512 &ds1_o, __m512 &ds2_o, __m512 &s1_dec_o) const {
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_one  = _mm512_set1_ps(1.0f);
    const __m512 v_ecap = _mm512_set1_ps(ELIG_CAP_VAL);
    const __m512 v_sign = _mm512_set1_ps(-0.0f);
    __m512 abs_s1 = _mm512_andnot_ps(v_sign, s1_v);
    __m512 tag_g  = fast_tanh512_ps(_mm512_mul_ps(v_ecap, abs_s1));

    if constexpr (SINGLE_PASS_LPHI) {
      (void)s2_v;
      const __m512 v_eps = _mm512_set1_ps(ep_scale);
      __m512 coact_g  = any_coact ? _mm512_mul_ps(v_eps, fast_tanh512_ps(_mm512_mul_ps(v_ecap, ep_post_v))) : v_zero;
      __m512 active_g = _mm512_min_ps(v_one, _mm512_max_ps(v_zero, _mm512_add_ps(coact_g, tag_g)));
      __m512 o0 = v_zero, o1 = v_zero, o2 = v_zero;
      for (int h = 0; h < H_l; ++h) {
        const float *wh = &l_w1[h * L_IN];
        __m512 z = _mm512_set1_ps(z_pre_h[h] + wh[10]);
        z = _mm512_fmadd_ps(_mm512_set1_ps(wh[2]), h_post_v, z);
        z = _mm512_fmadd_ps(_mm512_set1_ps(wh[3]), ep_post_v, z);
        z = _mm512_fmadd_ps(_mm512_set1_ps(wh[4]), u_post_v, z);
        z = _mm512_fmadd_ps(_mm512_set1_ps(wh[5]), cur_post_v, z);
        z = _mm512_fmadd_ps(_mm512_set1_ps(wh[6]), dend_post_v, z);
        z = _mm512_fmadd_ps(_mm512_set1_ps(wh[7]), w_v, z);
        z = _mm512_fmadd_ps(_mm512_set1_ps(wh[8]), s1_v, z);
        __m512 a = fast_silu512_ps(z);
        o0 = _mm512_fmadd_ps(_mm512_set1_ps(l_w2[0 * H_l + h]), a, o0);
        if (any_coact) o1 = _mm512_fmadd_ps(_mm512_set1_ps(l_w2[1 * H_l + h]), a, o1);
        o2 = _mm512_fmadd_ps(_mm512_set1_ps(l_w2[2 * H_l + h]), a, o2);
      }
      dw_o     = _mm512_mul_ps(_mm512_mul_ps(active_g, _mm512_set1_ps(W_BOUND)), fast_tanh512_ps(o0));
      ds1_o    = any_coact ? _mm512_mul_ps(coact_g, fast_tanh512_ps(o1)) : v_zero;
      ds2_o    = v_zero;
      s1_dec_o = fast_sig512_ps(_mm512_add_ps(_mm512_set1_ps(s1_p), o2));
      return;
    }

    // Double-pass L_phi (v16, v50, v52)
    if (!any_coact) {
      __m512 o0 = v_zero, o2 = v_zero, o_dec = v_zero;
      for (int h = 0; h < H_l; ++h) {
        const float *wh = &l_w1[h * L_IN];
        __m512 zr = _mm512_set1_ps(wh[L_OFF_BIAS]);
        zr = _mm512_fmadd_ps(_mm512_set1_ps(wh[7]), w_v, zr);
        zr = _mm512_fmadd_ps(_mm512_set1_ps(wh[8]), s1_v, zr);
        if constexpr (HAS_S2) zr = _mm512_fmadd_ps(_mm512_set1_ps(wh[9]), s2_v, zr);
        __m512 z  = _mm512_add_ps(zr, _mm512_set1_ps(z_pre_h[h]));
        __m512 da = _mm512_sub_ps(fast_silu512_ps(z), fast_silu512_ps(zr));
        o0 = _mm512_fmadd_ps(_mm512_set1_ps(l_w2[0 * H_l + h]), da, o0);
        if constexpr (HAS_S2) o2 = _mm512_fmadd_ps(_mm512_set1_ps(l_w2[2 * H_l + h]), da, o2);
        if constexpr (IS_V50_PLUS) o_dec = _mm512_fmadd_ps(_mm512_set1_ps(l_w2[L_OUT_S1DEC * H_l + h]), da, o_dec);
      }
      dw_o  = _mm512_mul_ps(_mm512_mul_ps(tag_g, _mm512_set1_ps(W_BOUND)), fast_tanh512_ps(o0));
      ds1_o = v_zero;
      ds2_o = HAS_S2 ? _mm512_mul_ps(_mm512_mul_ps(tag_g, _mm512_set1_ps(DS2_SCALE_V)), fast_tanh512_ps(o2)) : v_zero;
      if constexpr (IS_V50_PLUS) {
        s1_dec_o = fast_sig512_ps(_mm512_add_ps(_mm512_set1_ps(s1_p), o_dec));
      } else {
        s1_dec_o = _mm512_set1_ps(Tr::LEGACY_S1_DEC);
      }
      return;
    }

    const __m512 v_eps = _mm512_set1_ps(ep_scale);
    __m512 ep_mag_v    = IS_UNIFIED ? _mm512_andnot_ps(v_sign, ep_post_v) : ep_post_v;
    __m512 coact_g     = _mm512_mul_ps(v_eps, fast_tanh512_ps(_mm512_mul_ps(v_ecap, ep_mag_v)));
    __m512 active_g    = _mm512_min_ps(v_one, _mm512_max_ps(v_zero, _mm512_add_ps(coact_g, tag_g)));

    __m512 ep_h   = _mm512_mul_ps(v_eps, h_post_v);
    __m512 ep_ep  = _mm512_mul_ps(v_eps, ep_post_v);
    __m512 ep_u   = _mm512_mul_ps(v_eps, u_post_v);
    __m512 ep_cur = _mm512_mul_ps(v_eps, cur_post_v);
    __m512 ep_dn  = _mm512_mul_ps(v_eps, dend_post_v);

    __m512 o0 = v_zero, o1 = v_zero, o2 = v_zero, o_dec = v_zero;
    for (int h = 0; h < H_l; ++h) {
      const float *wh = &l_w1[h * L_IN];
      __m512 zr = _mm512_set1_ps(wh[L_OFF_BIAS]);
      zr = _mm512_fmadd_ps(_mm512_set1_ps(wh[7]), w_v, zr);
      zr = _mm512_fmadd_ps(_mm512_set1_ps(wh[8]), s1_v, zr);
      if constexpr (HAS_S2) zr = _mm512_fmadd_ps(_mm512_set1_ps(wh[9]), s2_v, zr);
      __m512 z = _mm512_add_ps(zr, _mm512_set1_ps(z_pre_h[h]));
      z = _mm512_fmadd_ps(_mm512_set1_ps(wh[2]), ep_h, z);
      z = _mm512_fmadd_ps(_mm512_set1_ps(wh[3]), ep_ep, z);
      z = _mm512_fmadd_ps(_mm512_set1_ps(wh[4]), ep_u, z);
      z = _mm512_fmadd_ps(_mm512_set1_ps(wh[5]), ep_cur, z);
      z = _mm512_fmadd_ps(_mm512_set1_ps(wh[6]), ep_dn, z);
      __m512 da = _mm512_sub_ps(fast_silu512_ps(z), fast_silu512_ps(zr));
      o0 = _mm512_fmadd_ps(_mm512_set1_ps(l_w2[0 * H_l + h]), da, o0);
      o1 = _mm512_fmadd_ps(_mm512_set1_ps(l_w2[1 * H_l + h]), da, o1);
      if constexpr (HAS_S2) o2 = _mm512_fmadd_ps(_mm512_set1_ps(l_w2[2 * H_l + h]), da, o2);
      if constexpr (IS_V50_PLUS) o_dec = _mm512_fmadd_ps(_mm512_set1_ps(l_w2[L_OUT_S1DEC * H_l + h]), da, o_dec);
    }
    dw_o  = _mm512_mul_ps(_mm512_mul_ps(active_g, _mm512_set1_ps(W_BOUND)), fast_tanh512_ps(o0));
    ds1_o = _mm512_mul_ps(_mm512_mul_ps(coact_g,  _mm512_set1_ps(DS1_SCALE_V)), fast_tanh512_ps(o1));
    ds2_o = HAS_S2 ? _mm512_mul_ps(_mm512_mul_ps(active_g, _mm512_set1_ps(DS2_SCALE_V)), fast_tanh512_ps(o2)) : v_zero;
    if constexpr (IS_V50_PLUS) {
      s1_dec_o = fast_sig512_ps(_mm512_add_ps(_mm512_set1_ps(s1_p), o_dec));
    } else {
      s1_dec_o = _mm512_set1_ps(Tr::LEGACY_S1_DEC);
    }
  }
#endif
};

struct EnergyConfig15 {
  float E_init        = 100.0f;
  float E_cap         = 300.0f;
  float E_export      = 140.0f;
  float E_food        = 36.0f;
  float E_food_2hop   = 52.0f;
  float E_food_3hop   = 84.0f;
  float E_toxin       = 12.0f;
  float C_basal       = 0.064f;
  float C_speak_ATP   = 0.18f;
  float legacy_th     = 0.32f; // Strictly unused in unified modes (v50+)
  float c_hid_maint   = 0.0f;
  float c_spike_atp   = 0.0010f;
  float c_vesicle_atp = 0.0006f;
  float c_plast_atp   = 0.0005f;
  float mitosis_cost  = 4.0f;
  float apoptosis_th  = -2.5f;
};

struct StepTelemetry15 {
  double    brain_atp = 0.0;
  int       n_awake = 0;
  int       n_hid_firing = 0;
  int       n_deep_firing = 0;
  int       n_elig_post = 0;
  int       n_deep_elig_post = 0;
  int       mitosis_ev = 0;
  int       apoptosis_ev = 0;
  long long edges_eval = 0;
  long long soma_evals = 0;
  int       is_case_a_tick = 0;
  long long gc_dyn_assigns = 0;
  long long gc_tile_assigns = 0;
  long long cc_pairs_checked = 0;
  long long cc_pairs_connected = 0;
  int       legacy_emit_idx = -1;
  uint8_t   legacy_emit_byte = 0;
  float     legacy_peak_val = 0.0f;
};

struct S1Entry15 { int col; float val; };

// ============================================================================
// Engine A: Exact Dense Multi-Mode Bit-Parity Brain (Check 1: 18/18 0.000e+00)
//           Supports MODE_V50, MODE_V52, MODE_V53, MODE_V61 (incl. mitosis/apoptosis!)
// ============================================================================
template <int MODE>
struct DenseParityBrain15 {
  using Tr = ModeTraits<MODE>;
  static constexpr int P_N_BND    = 64;
  static constexpr int P_OFF_SPK  = 56;
  static constexpr int P_OFF_PROP = 60;
  static constexpr int P_IDX_GLOT = 63;
  static constexpr int P_OFF_INTERO = 60;

  int N_max = 0, n_awake = 0;
  float g_inh = 0.0f;
  uint64_t tick = 0, birth_seed = 0;
  Pure2CellDNA15<MODE> dna;
  EnergyConfig15 ecfg;
  std::vector<int8_t> W_q, S2_q;
  std::vector<float> S1_dense;
  std::vector<std::vector<S1Entry15>> s1_rows;
  std::vector<int> s1_active_rows;
  std::vector<uint8_t> s1_row_flag, alive, sens_rec;
  std::vector<float> u[Tr::U_DIM];
  std::vector<float> h, h_prev, elig, elig_post, ca_dec, cur, rate, trophic, dend;
  std::vector<float> th_buf, rdec_buf, pv_cand;
  std::vector<uint64_t> uid;
  std::vector<int> active_idx, spk_idx, elig_pre_idx, post_elig_idx, row_touch_mark, work_rows_buf;
  int mark_epoch = 1;

  static inline bool is_plastic_post_64(int i) {
    if constexpr (Tr::IS_INTERO) {
      return (i >= OFF_PHON && i < P_OFF_SPK) || (i >= P_N_BND);
    } else {
      return (i >= OFF_PHON) && !(i >= P_OFF_SPK && i < P_IDX_GLOT);
    }
  }

  void rebuild_active_list() {
    active_idx.clear();
    for (int i = 0; i < N_max; ++i) if (alive[i]) active_idx.push_back(i);
    n_awake = int(active_idx.size());
  }

  void clear_s1_col(int target_i) {
    for (int j : s1_active_rows) {
      if (!s1_row_flag[j]) continue;
      auto &r = s1_rows[j];
      size_t wp = 0;
      for (size_t k = 0; k < r.size(); ++k) {
        if (r[k].col != target_i) r[wp++] = r[k];
      }
      r.resize(wp);
      if (r.empty()) s1_row_flag[j] = 0;
    }
  }

  void init_birth(int n_max, int n_init_hid, const float *dna_raw, int hc, int hl,
                  uint64_t seed, EnergyConfig15 cfg) {
    N_max = n_max;
    dna.decode(dna_raw, hc, hl);
    ecfg = cfg;
    tick = 0; g_inh = 0.0f;
    birth_seed = seed ? seed : 0x123456789abcdef1ULL;
    int n_init = std::min(N_max, P_N_BND + n_init_hid);
    size_t nn = size_t(N_max) * size_t(N_max);
    W_q.assign(nn, 0);
    if constexpr (Tr::HAS_S2) S2_q.assign(nn, 0);
    else S2_q.clear();
    S1_dense.assign(nn, 0.0f);
    s1_rows.assign(N_max, {}); s1_active_rows.clear(); s1_row_flag.assign(N_max, 0);
    for (int k = 0; k < Tr::U_DIM; ++k) u[k].assign(N_max, 0.0f);
    h.assign(N_max, 0.0f); h_prev.assign(N_max, 0.0f);
    elig.assign(N_max, 0.0f); elig_post.assign(N_max, 0.0f);
    ca_dec.assign(N_max, Tr::CA_DEC_INIT_V);
    cur.assign(N_max, 0.0f); rate.assign(N_max, 0.0f); trophic.assign(N_max, 0.0f); dend.assign(N_max, 0.0f);
    th_buf.assign(N_max, 0.0f); rdec_buf.assign(N_max, 0.0f); pv_cand.reserve(N_max);
    uid.resize(N_max); alive.assign(N_max, 0); sens_rec.assign(N_max, 0);
    for (int i = 0; i < N_max; ++i) {
      alive[i] = (i < n_init) ? 1 : 0;
      uid[i] = mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
      sens_rec[i] = dna.is_sensory_recipient(i, P_N_BND, uid[i]) ? uint8_t(1) : uint8_t(0);
    }
    rebuild_active_list();
    row_touch_mark.assign(N_max, 0); mark_epoch = 1;
    for (int j = 0; j < n_init; ++j) {
      for (int i = P_N_BND; i < n_init; ++i) {
        if (i == j) continue;
        size_t idx = size_t(j) * N_max + i;
        bool sr = (sens_rec[i] != 0);
        W_q[idx] = dna.birth_weight_q(i, j, P_N_BND, P_OFF_SPK, uid[i], uid[j], sr);
        if constexpr (Tr::HAS_S2) S2_q[idx] = dna.birth_s2_q(i, j, P_N_BND, P_OFF_SPK, sr);
      }
    }
  }

  StepTelemetry15 step(const float *x_ext, float blood_dE, float blood_E, float raw_E,
                       bool plasticity_on = true, bool mitosis_on = false, bool dense_ref = false) {
    StepTelemetry15 info{};
    spk_idx.clear(); elig_pre_idx.clear();
    float e_pre = 0.0f, e_elig_pre = 0.0f;
    for (int j = 0; j < N_max; ++j) {
      float hp = h[j]; h_prev[j] = hp;
      if (hp != 0.0f) { spk_idx.push_back(j); e_pre = std::fma(hp, hp, e_pre); }
      float el = clampf(std::fma(ca_dec[j], elig[j], hp), 0.0f, Tr::ELIG_CAP_VAL);
      if (el < Tr::ELIG_PRE_CUT_V || !alive[j]) el = 0.0f;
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

    float spike_sum = 0.0f;
    int n_hid = 0, n_hid_fire = 0;
    post_elig_idx.clear();

    const float pv_alpha = dna.pv_alpha();
    const float pv_base  = dna.pv_gamma() * g_inh;
    pv_cand.clear();
    for (int i : active_idx) {
      bool is_cort = (i >= P_N_BND);
      if (is_cort) n_hid++;
      float x_in = is_cort ? 0.0f : x_ext[i];
      float u_vec[Tr::U_DIM], leak[Tr::U_DIM], drv[Tr::U_DIM];
      for (int k = 0; k < Tr::U_DIM; ++k) u_vec[k] = u[k][i];
      float th, namp, rdec, tr, dn, cdec;
      dna.eval_vertex_exact(u_vec, cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                            leak, drv, th, namp, rdec, tr, dn, cdec);
      float eps = hash_normal(uid[i], tick + 1ULL);
      float I_tot = cur[i] + x_in;
      float un = clampf(std::fma(1.0f - leak[0], u_vec[0], I_tot + std::fma(namp, eps, drv[0])), -5.0f, 5.0f);
      u[0][i] = un;
      for (int k = 1; k < Tr::U_DIM; ++k) u[k][i] = clampf(std::fma(1.0f - leak[k], u_vec[k], drv[k]), -5.0f, 5.0f);
      th_buf[i]   = th;
      rdec_buf[i] = rdec;
      ca_dec[i]   = cdec;
      trophic[i]  = tr;
      dend[i]     = dn;
      float margin = un - th;
      if (is_cort && margin > pv_base) pv_cand.push_back(margin);
    }

    float g_lo = pv_base;
    float g_hi = (!pv_cand.empty() && pv_base < 5.0f) ? 5.0f : pv_base;
    for (int it = 0; it < 14; ++it) {
      float g_mid = (g_lo + g_hi) / 2.0f;
      int k_mid = 0;
      for (float mv : pv_cand) k_mid += int(mv > g_mid);
      if (std::fma(pv_alpha, float(k_mid), pv_base) > g_mid) g_lo = g_mid;
      else g_hi = g_mid;
    }
    g_inh = g_hi;

    for (int i : active_idx) {
      bool is_cort = (i >= P_N_BND);
      float un        = u[0][i];
      float th_eff    = is_cort ? (th_buf[i] + g_inh) : th_buf[i];
      float cort_gain = is_cort ? (1.0f + g_inh) : 1.0f;
      float hn        = (un > th_eff) ? tanhf_c((un - th_eff) * cort_gain) : 0.0f;
      float ep;
      if constexpr (Tr::DEPOL_ONLY_CA) {
        float un_ex   = un - th_eff;
        float post_ca = (un_ex > 0.0f) ? tanhf_c(un_ex) : 0.0f;
        ep = clampf(std::fma(ca_dec[i], elig_post[i], post_ca), 0.0f, Tr::ELIG_CAP_VAL);
        if (ep < Tr::POST_CA_CUT_V) ep = 0.0f;
      } else {
        float un_ex   = absf(un) - th_eff;
        float post_ca = (un_ex > 0.0f) ? copysignf_c(tanhf_c(un_ex), un) : 0.0f;
        ep = clampf(std::fma(ca_dec[i], elig_post[i], post_ca), -Tr::ELIG_CAP_VAL, Tr::ELIG_CAP_VAL);
        if (absf(ep) < Tr::POST_CA_CUT_V) ep = 0.0f;
      }
      float rdec = rdec_buf[i];
      h[i] = hn; elig_post[i] = ep;
      rate[i] = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
      if (hn != 0.0f) { spike_sum += absf(hn); if (is_cort) n_hid_fire++; }
      if (ep != 0.0f && is_plastic_post_64(i)) post_elig_idx.push_back(i);
    }

    long long edges_eval = 0;
    if (plasticity_on) {
      const float mup_dw = 1.0f / std::sqrt(e_elig_pre + 1.0f);
      if (dense_ref) {
        for (int j : active_idx) {
          float ej = elig[j], hp = h_prev[j];
          for (int i : active_idx) {
            if (i == j || !is_plastic_post_64(i)) continue;
            size_t idx = size_t(j) * N_max + i;
            bool coact = (ej != 0.0f && elig_post[i] != 0.0f);
            bool tagged = (S1_dense[idx] != 0.0f);
            if (!coact && !tagged) continue;
            float w_old = float(W_q[idx]) * INV_Q, s1_old = S1_dense[idx];
            float s2_old = Tr::HAS_S2 ? (float(S2_q[idx]) * INV_Q) : 0.0f;
            float dw, ds1, ds2, s1_dec;
            dna.eval_edge_exact(hp, ej, h[i], elig_post[i], u[0][i], cur[i], dend[i],
                                w_old, s1_old, s2_old, blood_dE, dw, ds1, ds2, s1_dec);
            W_q[idx] = quant_nearest(w_old + mup_dw * dw);
            float s1_raw = clampf(std::fma(s1_dec, s1_old, ds1), -W_BOUND, W_BOUND);
            S1_dense[idx] = (absf(s1_raw) < Tr::S1_CUT_V) ? 0.0f : s1_raw;
            if constexpr (Tr::HAS_S2) S2_q[idx] = quant_nearest(s2_old + ds2);
            edges_eval++;
          }
        }
      } else {
        work_rows_buf.clear();
        int em = ++mark_epoch;
        for (int j : elig_pre_idx) { row_touch_mark[j] = em; work_rows_buf.push_back(j); }
        for (int j : s1_active_rows) if (s1_row_flag[j] && row_touch_mark[j] != em) { row_touch_mark[j] = em; work_rows_buf.push_back(j); }
        std::vector<S1Entry15> next_s1;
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
            float w_old = float(W_q[idx]) * INV_Q;
            float s2_old = Tr::HAS_S2 ? (float(S2_q[idx]) * INV_Q) : 0.0f;
            float dw, ds1, ds2, s1_dec;
            dna.eval_edge_exact(hp, ej, h[i], elig_post[i], u[0][i], cur[i], dend[i],
                                w_old, s1_old, s2_old, blood_dE, dw, ds1, ds2, s1_dec);
            W_q[idx] = quant_nearest(w_old + mup_dw * dw);
            float s1_raw = clampf(std::fma(s1_dec, s1_old, ds1), -W_BOUND, W_BOUND);
            float s1_new = (absf(s1_raw) < Tr::S1_CUT_V) ? 0.0f : s1_raw;
            if constexpr (Tr::HAS_S2) S2_q[idx] = quant_nearest(s2_old + ds2);
            if (s1_new != 0.0f) next_s1.push_back({i, s1_new});
            edges_eval++;
          }
          s1r.swap(next_s1);
          bool ne = !s1r.empty();
          if (ne && !s1_row_flag[j]) { s1_row_flag[j] = 1; s1_active_rows.push_back(j); }
          else if (!ne && s1_row_flag[j]) s1_row_flag[j] = 0;
        }
      }
    }

    // Phase 5: Exact Mitosis & Apoptosis (matching streamlm_v50/v52/v53/v61 bit-for-bit)
    float mit_paid = 0.0f;
    if (mitosis_on) {
      int best_p = -1;
      float best_tr = 0.0f;
      for (int i : active_idx) {
        if (trophic[i] > best_tr || (trophic[i] == best_tr && best_p >= 0 && uid[i] > uid[best_p])) {
          best_tr = trophic[i];
          best_p = i;
        }
      }
      int dorm_k = -1;
      bool list_dirty = false;
      const int pool_cap = (N_max - P_N_BND > 16) ? (N_max - P_N_BND) : 16;
      const float eff_mitosis_cost = ecfg.mitosis_cost / float(pool_cap);
      if (best_p >= 0 && raw_E >= eff_mitosis_cost) {
        for (int k = P_N_BND; k < N_max; ++k) {
          if (!alive[k] && (dorm_k < 0 || uid[k] > uid[dorm_k])) dorm_k = k;
        }
        if (dorm_k >= 0) {
          alive[dorm_k] = uint8_t(1);
          for (int k = 0; k < Tr::U_DIM; ++k) u[k][dorm_k] = 0.0f;
          h[dorm_k] = h_prev[dorm_k] = elig[dorm_k] = elig_post[dorm_k] = 0.0f;
          ca_dec[dorm_k] = Tr::CA_DEC_INIT_V;
          cur[dorm_k] = rate[dorm_k] = trophic[dorm_k] = dend[dorm_k] = 0.0f;
          uid[dorm_k] = mix64(uid[best_p] ^ ((tick + 1ULL) * 0x9e3779b97f4a7c15ULL));
          bool dk_sr = dna.is_sensory_recipient(dorm_k, P_N_BND, uid[dorm_k]);
          sens_rec[dorm_k] = dk_sr ? uint8_t(1) : uint8_t(0);
          s1_rows[dorm_k].clear();
          s1_row_flag[dorm_k] = 0;
          clear_s1_col(dorm_k);
          for (int m = 0; m < N_max; ++m) {
            W_q[size_t(dorm_k) * N_max + m]      = int8_t(0);
            S1_dense[size_t(dorm_k) * N_max + m] = 0.0f;
            S1_dense[size_t(m) * N_max + dorm_k] = 0.0f;
            if constexpr (Tr::HAS_S2) {
              S2_q[size_t(dorm_k) * N_max + m] = int8_t(0);
              S2_q[size_t(m) * N_max + dorm_k] = dna.birth_s2_q(dorm_k, m, P_N_BND, P_OFF_SPK, dk_sr);
            }
            W_q[size_t(m) * N_max + dorm_k] = (alive[m] && m != dorm_k)
                ? dna.birth_weight_q(dorm_k, m, P_N_BND, P_OFF_SPK, uid[dorm_k], uid[m], dk_sr)
                : int8_t(0);
          }
          info.mitosis_ev = 1;
          mit_paid = eff_mitosis_cost;
          n_hid++;
          list_dirty = true;
        }
      }

      if (tick >= 64ULL) {
        for (int i : active_idx) {
          if (i < P_N_BND || i == dorm_k) continue;
          if (h[i] == 0.0f && rate[i] < INV_Q && trophic[i] < ecfg.apoptosis_th) {
            alive[i] = uint8_t(0);
            for (int k = 0; k < Tr::U_DIM; ++k) u[k][i] = 0.0f;
            h[i] = h_prev[i] = elig[i] = elig_post[i] = cur[i] = rate[i] = trophic[i] = dend[i] = 0.0f;
            s1_rows[i].clear();
            s1_row_flag[i] = 0;
            clear_s1_col(i);
            for (int m = 0; m < N_max; ++m) {
              W_q[size_t(i) * N_max + m] = int8_t(0); W_q[size_t(m) * N_max + i] = int8_t(0);
              S1_dense[size_t(i) * N_max + m] = 0.0f; S1_dense[size_t(m) * N_max + i] = 0.0f;
              if constexpr (Tr::HAS_S2) {
                S2_q[size_t(i) * N_max + m] = int8_t(0); S2_q[size_t(m) * N_max + i] = int8_t(0);
              }
            }
            info.apoptosis_ev++;
            n_hid--;
            list_dirty = true;
          }
        }
      }
      if (list_dirty) rebuild_active_list();
    }

    info.n_awake = n_awake; info.n_hid_firing = n_hid_fire;
    info.n_elig_post = int(post_elig_idx.size());
    info.edges_eval = edges_eval;
    const float hid_frac  = float(n_hid) / float(std::max(1, N_max - P_N_BND));
    const float atp_denom = (ecfg.c_hid_maint > 0.0f) ? float(n_awake) : float(P_N_BND);
    info.brain_atp = double(ecfg.c_hid_maint * hid_frac
                          + ecfg.c_spike_atp * (spike_sum / atp_denom)
                          + ecfg.c_vesicle_atp * (float(spk_idx.size()) / atp_denom)
                          + ecfg.c_plast_atp * (float(edges_eval) / atp_denom)
                          + mit_paid);
    tick++;
    return info;
  }
};

// ============================================================================
// Engine B: Exact 4,096 B NVMePageIFT15<M_PORTS> + Ultra-Scale Multi-Mode Brain
//           * True 1-byte/synapse for v52/v53/v61 (zero sens_s2_q, zero s2 byte)
//           * Scales to N = 8,388,608 (32.0 GiB RAM, 20.24B syn)
//                   & N = 16,777,216 (64.0 GiB PCIe 5.0 NVMe, 40.48B syn, 0 swap)
//           * O(active) Event-Driven Lazy Resting-Soma Engine for MODE_V61
// ============================================================================
template <int M_PORTS>
struct PageConfig15;

template <>
struct PageConfig15<8> {
  static constexpr int BND_MOT_SZ = 16;
  static constexpr int TILE_CNT   = 32;
  static constexpr int DYN_CAP    = 380;
  static constexpr int PAD_BYTES  = 0;
};

template <>
struct PageConfig15<96> {
  static constexpr int BND_MOT_SZ = 104;
  static constexpr int TILE_CNT   = 30;
  static constexpr int DYN_CAP    = 389;
  static constexpr int PAD_BYTES  = 3;
};

template <int M_PORTS>
struct alignas(4096) NVMePageIFT15 {
  using Cfg = PageConfig15<M_PORTS>;
  static constexpr int BND_MOT_SZ    = Cfg::BND_MOT_SZ;
  static constexpr int TILE_CNT      = Cfg::TILE_CNT;
  static constexpr int TILE_SYN      = TILE_CNT * TILE_SZ;
  static constexpr int DYN_CAP       = Cfg::DYN_CAP;
  static constexpr int SLOT_TILE_OFF = BND_MOT_SZ;
  static constexpr int SLOT_DYN_OFF  = BND_MOT_SZ + TILE_SYN;

  int8_t   bnd_w_q[BND_MOT_SZ];
  uint16_t dyn_count;
  uint16_t dyn_cursor;
  uint32_t tile_base[TILE_CNT];
  int8_t   tile_w_q[TILE_SYN];
  uint32_t dyn_target[DYN_CAP];
  int8_t   dyn_w_q[DYN_CAP];
  uint8_t  pad[Cfg::PAD_BYTES > 0 ? Cfg::PAD_BYTES : 1];
};

template <>
struct alignas(4096) NVMePageIFT15<8> {
  static constexpr int BND_MOT_SZ    = 16;
  static constexpr int TILE_CNT      = 32;
  static constexpr int TILE_SYN      = 32 * TILE_SZ;
  static constexpr int DYN_CAP       = 380;
  static constexpr int SLOT_TILE_OFF = BND_MOT_SZ;
  static constexpr int SLOT_DYN_OFF  = BND_MOT_SZ + TILE_SYN;

  int8_t   bnd_w_q[BND_MOT_SZ];
  uint16_t dyn_count;
  uint16_t dyn_cursor;
  uint32_t tile_base[TILE_CNT];
  int8_t   tile_w_q[TILE_SYN];
  uint32_t dyn_target[DYN_CAP];
  int8_t   dyn_w_q[DYN_CAP];
};

static_assert(sizeof(NVMePageIFT15<8>)  == 4096, "NVMePageIFT15<8> must be exact 4096 B");
static_assert(sizeof(NVMePageIFT15<96>) == 4096, "NVMePageIFT15<96> must be exact 4096 B");

// Legacy 2-byte/synapse slot (v16, v50)
struct SparseS1S2Slot15 {
  uint16_t slot;
  int8_t   s2_q;
  int8_t   pad;
  float    s1;
};

// True 1-byte/synapse sparse S1 tag slot (v52, v53, v61: ZERO second-matrix byte!)
struct SparseS1Slot15 {
  uint16_t slot;
  float    s1;
};

template <bool HAS_S2>
using SlotStateT15 = typename std::conditional<HAS_S2, SparseS1S2Slot15, SparseS1Slot15>::type;

struct Cort3BCand15 {
  int   idx;
  float un;
  float th;
  float rdec;
  float cdec;
};

struct NVMeStats15 {
  double w_sat_127_pct = 0.0;
  double w_nonzero_pct = 0.0;
  double s2_consol_pct = 0.0;
  double dyn_captured_pct = 0.0;
  double gc_free_tile_pct = 0.0;
  double deep_interior_frac = 0.0;
};

template <int U_DIM>
struct FastStateSnapshot15 {
  int n_awake = 0;
  float g_inh = 0.0f;
  uint64_t tick = 0;
  uint64_t last_sens_tick = 0;
  bool has_seen_sens = false;
  std::vector<float> u[U_DIM];
  std::vector<float> h, h_prev, elig, elig_post, ca_dec, cur, cur_cc, rate, dend;
  std::vector<uint8_t> elig_nz_flag, block_awake_flag;
  std::vector<int> prev_spk_idx, curr_spk_idx, prev_elig_idx, active_block_list;
};

template <int M_PORTS, int MODE>
struct AdultNVMeBrain15 {
  using Tr = ModeTraits<MODE>;
  static constexpr int  U_DIM            = Tr::U_DIM;
  static constexpr bool IS_UNIFIED       = Tr::IS_UNIFIED;
  static constexpr bool IS_V50_PLUS      = Tr::IS_V50_PLUS;
  static constexpr bool HAS_S2           = Tr::HAS_S2;
  static constexpr bool SINGLE_PASS_LPHI = Tr::SINGLE_PASS_LPHI;
  static constexpr bool DEPOL_ONLY_CA    = Tr::DEPOL_ONLY_CA;
  static constexpr bool IS_INTERO        = Tr::IS_INTERO;
  using SlotState = SlotStateT15<HAS_S2>;

  static constexpr int OFF_SPK    = OFF_PHON + M_PORTS;
  static constexpr int OFF_PROP   = OFF_SPK + N_SPK;
  static constexpr int IDX_GLOT   = OFF_PROP + N_PROP;
  static constexpr int OFF_INTERO = OFF_SPK + N_SPK;
  static constexpr int N_BND      = OFF_SPK + N_SPK + 4; // 64 @ M=8, 152 @ M=96

  using PageT = NVMePageIFT15<M_PORTS>;
  static constexpr int BND_MOT_SZ    = PageT::BND_MOT_SZ;
  static constexpr int TILE_CNT      = PageT::TILE_CNT;
  static constexpr int TILE_SYN      = PageT::TILE_SYN;
  static constexpr int DYN_CAP       = PageT::DYN_CAP;
  static constexpr int SLOT_TILE_OFF = PageT::SLOT_TILE_OFF;
  static constexpr int SLOT_DYN_OFF  = PageT::SLOT_DYN_OFF;

  int  N_total = 262144;
  bool gc_dynamic_on = true;
  bool lazy_soma_on = false;
  int  b_turn_per_axon = 4;
  float g_inh = 0.0f;
  float spine_ca_cutoff = Tr::POST_CA_CUT_V;
  uint64_t tick = 0;
  uint64_t birth_seed = 0;
  int  n_deep_cells = 0;
  int  n_surf_end = 0;
  Pure2CellDNA15<MODE> dna;
  EnergyConfig15 ecfg;

  // MODE_V61 deterministic resting equilibrium for O(active) lazy resting-soma engine
  float u_eq[U_DIM] = {};
  float lk_eq[U_DIM] = {};
  float th_eq = 0.0f, rdec_eq = 0.0f, dn_eq = 0.0f, cdec_eq = 0.0f, eq_residual = 0.0f;
  bool  eq_converged = false;
  uint64_t last_sens_tick = 0;
  bool has_seen_sens = false;

  std::vector<int8_t> sens_w_q;
  std::vector<int8_t> sens_s2_q; // Empty (0 bytes!) whenever HAS_S2 == false (v52/v53/v61)
  std::vector<std::vector<S1Entry15>> sens_s1_rows;

  int fd = -1;
  size_t mmap_bytes = 0;
  PageT *pages = nullptr;
  bool owned_ram_pages = false;
  std::string nvme_backing_path;
  bool unlink_nvme_on_release = false;

  std::vector<int32_t> row_state_id;
  std::vector<std::vector<SlotState>> active_row_states;
  std::vector<int> s1_active_rows;
  std::vector<uint8_t> s1_row_flag;
  std::vector<uint8_t> sens_rec;
  std::vector<uint8_t> elig_nz_flag;
  std::vector<uint8_t> block_awake_flag;
  std::vector<uint8_t> block_keep_buf;
  std::vector<uint8_t> block_has_sens_w;
  std::vector<int> active_block_list;
  std::vector<int> deep_sens_blocks;
  int n_cort_blocks = 0;
  int n_surf_blocks = 0;

  inline void mark_deep_sens_block(int ii) {
    if constexpr (IS_INTERO) {
      if (ii >= n_surf_end && ii < N_total) {
        int blk = (ii - N_BND) >> 6;
        if (blk >= n_surf_blocks && blk < n_cort_blocks && !block_has_sens_w[blk]) {
          #pragma omp critical(ift15_deep_sens_blk)
          {
            if (!block_has_sens_w[blk]) {
              block_has_sens_w[blk] = 1;
              deep_sens_blocks.push_back(blk);
            }
          }
        }
      }
    }
  }

  inline void set_sens_w_q(int pre_j, int post_i, int8_t val) {
    if (pre_j >= 0 && pre_j < N_BND && post_i >= 0 && post_i < N_total) {
      sens_w_q[size_t(pre_j) * size_t(N_total) + size_t(post_i)] = val;
      if (val != 0) mark_deep_sens_block(post_i);
    }
  }

  std::vector<float> u[U_DIM];
  std::vector<float> h, h_prev, elig, elig_post, ca_dec, cur, cur_cc, rate, dend;

  std::vector<int> prev_spk_idx, curr_spk_idx, prev_elig_idx;
  std::vector<int> spk_idx, elig_pre_idx, post_elig_cort_idx, post_elig_all_idx;
  std::vector<int> row_touch_mark, work_rows_buf;
  std::vector<std::vector<SlotState>> thread_next_st;
  std::vector<std::vector<S1Entry15>> thread_next_s1;
  std::vector<std::vector<int>> tls_post_cort, tls_spk_cort;
  std::vector<std::vector<float>> tls_pv_cand;
  std::vector<std::vector<Cort3BCand15>> tls_3b;
  int mark_epoch = 1;

  ~AdultNVMeBrain15() { release_pages(); }

  inline uint64_t node_uid(int i) const {
    return mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
  }

  void release_pages() {
    if (pages && pages != MAP_FAILED) {
      if (owned_ram_pages) std::free(pages);
      else {
        if (!unlink_nvme_on_release) ::msync(pages, mmap_bytes, MS_SYNC);
        ::munmap(pages, mmap_bytes);
      }
      pages = nullptr;
    }
    owned_ram_pages = false;
    if (fd >= 0) { ::close(fd); fd = -1; }
    if (unlink_nvme_on_release && !nvme_backing_path.empty()) {
      ::unlink(nvme_backing_path.c_str());
    }
    nvme_backing_path.clear();
    unlink_nvme_on_release = false;
    mmap_bytes = 0;

    std::vector<int8_t>().swap(sens_w_q);
    std::vector<int8_t>().swap(sens_s2_q);
    std::vector<std::vector<S1Entry15>>().swap(sens_s1_rows);
    std::vector<int32_t>().swap(row_state_id);
    std::vector<std::vector<SlotState>>().swap(active_row_states);
    std::vector<int>().swap(s1_active_rows);
    std::vector<uint8_t>().swap(s1_row_flag);
    std::vector<uint8_t>().swap(sens_rec);
    std::vector<uint8_t>().swap(elig_nz_flag);
    std::vector<uint8_t>().swap(block_awake_flag);
    std::vector<uint8_t>().swap(block_keep_buf);
    std::vector<uint8_t>().swap(block_has_sens_w);
    std::vector<int>().swap(active_block_list);
    std::vector<int>().swap(deep_sens_blocks);
    n_cort_blocks = 0; n_surf_blocks = 0;
    for (int k = 0; k < U_DIM; ++k) std::vector<float>().swap(u[k]);
    std::vector<float>().swap(h);
    std::vector<float>().swap(h_prev);
    std::vector<float>().swap(elig);
    std::vector<float>().swap(elig_post);
    std::vector<float>().swap(ca_dec);
    std::vector<float>().swap(cur);
    std::vector<float>().swap(cur_cc);
    std::vector<float>().swap(rate);
    std::vector<float>().swap(dend);
    std::vector<int>().swap(row_touch_mark);
    std::vector<std::vector<float>>().swap(tls_pv_cand);
    std::vector<std::vector<Cort3BCand15>>().swap(tls_3b);
  }

  static inline bool is_plastic_post(int i) {
    if constexpr (IS_INTERO) {
      return (i >= OFF_PHON && i < OFF_SPK) || (i >= N_BND);
    } else {
      return (i >= OFF_PHON) && !(i >= OFF_SPK && i < IDX_GLOT);
    }
  }
  static inline bool is_sensory_pre(int j) {
    if constexpr (IS_INTERO) {
      return (j < N_COCH) || (j >= OFF_SPK && j < N_BND);
    } else {
      return (j < N_COCH) || (j >= OFF_SPK && j < OFF_PROP);
    }
  }

  inline const std::vector<SlotState> *get_row_state_const(int jj) const {
    int32_t sid = row_state_id[jj];
    return (sid >= 0) ? &active_row_states[size_t(sid)] : nullptr;
  }
  inline int32_t ensure_row_state(int jj) {
    int32_t sid = row_state_id[jj];
    if (sid < 0) {
      sid = int32_t(active_row_states.size());
      active_row_states.emplace_back();
      row_state_id[jj] = sid;
    }
    return sid;
  }

  bool allocate_pages(const char *nvme_path, int n_total, bool unlink_on_rel = false) {
    release_pages();
    N_total = n_total;
    mmap_bytes = size_t(N_total) * NVME_PAGE_BYTES;
    if (nvme_path && nvme_path[0] != '\0') {
      nvme_backing_path = nvme_path;
      unlink_nvme_on_release = unlink_on_rel;
      fd = ::open(nvme_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
      if (fd < 0) return false;
      if (::ftruncate(fd, off_t(mmap_bytes)) != 0) {
        ::close(fd); fd = -1;
        if (unlink_on_rel) ::unlink(nvme_path);
        return false;
      }
      void *ptr = ::mmap(nullptr, mmap_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      if (ptr == MAP_FAILED) {
        ::close(fd); fd = -1;
        if (unlink_on_rel) ::unlink(nvme_path);
        return false;
      }
      pages = static_cast<PageT *>(ptr);
      // Sequential advise during parallel init; switched to MADV_RANDOM immediately after init!
      ::madvise(pages, mmap_bytes, MADV_SEQUENTIAL);
      owned_ram_pages = false;
    } else {
      void *ptr = nullptr;
      if (::posix_memalign(&ptr, 4096, mmap_bytes) != 0 || !ptr) return false;
      pages = static_cast<PageT *>(ptr);
#if defined(MADV_HUGEPAGE)
      ::madvise(pages, mmap_bytes, MADV_HUGEPAGE);
#endif
      owned_ram_pages = true;
    }
    return true;
  }

  void alloc_aux_vectors() {
    sens_w_q.assign(size_t(N_BND) * size_t(N_total), int8_t(0));
    if constexpr (HAS_S2) {
      sens_s2_q.assign(size_t(N_BND) * size_t(N_total), int8_t(0));
    } else {
      std::vector<int8_t>().swap(sens_s2_q);
    }
    sens_s1_rows.assign(N_BND, {});

    for (int k = 0; k < U_DIM; ++k) u[k].assign(N_total, 0.0f);
    h.assign(N_total, 0.0f); h_prev.assign(N_total, 0.0f);
    elig.assign(N_total, 0.0f); elig_post.assign(N_total, 0.0f);
    ca_dec.assign(N_total, Tr::CA_DEC_INIT_V);
    cur.assign(N_total, 0.0f); cur_cc.assign(N_total, 0.0f);
    rate.assign(N_total, 0.0f); dend.assign(N_total, 0.0f);

    row_state_id.assign(N_total, int32_t(-1));
    active_row_states.clear();
    active_row_states.reserve(8192);
    s1_active_rows.clear();
    s1_row_flag.assign(N_total, uint8_t(0));
    sens_rec.assign(N_total, uint8_t(0));
    elig_nz_flag.assign(N_total, uint8_t(0));
    if constexpr (IS_INTERO) {
      n_cort_blocks = (std::max(0, N_total - N_BND) + TILE_SZ - 1) / TILE_SZ;
      block_awake_flag.assign(size_t(n_cort_blocks), uint8_t(0));
      block_has_sens_w.assign(size_t(n_cort_blocks), uint8_t(0));
      active_block_list.clear();
      active_block_list.reserve(4096);
      deep_sens_blocks.clear();
      block_keep_buf.clear();
    } else {
      n_cort_blocks = 0; n_surf_blocks = 0;
      std::vector<uint8_t>().swap(block_awake_flag);
      std::vector<uint8_t>().swap(block_keep_buf);
      std::vector<uint8_t>().swap(block_has_sens_w);
      std::vector<int>().swap(active_block_list);
      std::vector<int>().swap(deep_sens_blocks);
    }

    prev_spk_idx.clear(); curr_spk_idx.clear(); prev_elig_idx.clear();
    spk_idx.reserve(4096); elig_pre_idx.reserve(4096);
    post_elig_cort_idx.reserve(8192); post_elig_all_idx.reserve(8192);
    row_touch_mark.assign(N_total, 0);
    work_rows_buf.reserve(4096);

    int max_th = std::max(1, omp_get_max_threads());
    thread_next_st.assign(size_t(max_th), {});
    thread_next_s1.assign(size_t(max_th), {});
    tls_post_cort.assign(size_t(max_th), {});
    tls_spk_cort.assign(size_t(max_th), {});
    tls_pv_cand.assign(size_t(max_th), {});
    tls_3b.assign(size_t(max_th), {});
    for (int t = 0; t < max_th; ++t) {
      tls_post_cort[size_t(t)].reserve(1024);
      tls_spk_cort[size_t(t)].reserve(256);
      tls_pv_cand[size_t(t)].reserve(512);
      tls_3b[size_t(t)].reserve(1024);
    }
    mark_epoch = 1;
  }

  void compute_resting_equilibrium_v61() {
    for (int k = 0; k < U_DIM; ++k) { u_eq[k] = 0.0f; lk_eq[k] = 0.5f; }
    float leak[U_DIM], drv[U_DIM];
    float th = 0.0f, namp = 0.0f, rdec = 0.0f, tr = 0.0f, dn = 0.0f, cdec = 0.0f;
    float res = 1.0f;
    for (int it = 0; it < 256; ++it) {
      dna.eval_vertex_exact(u_eq, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                            leak, drv, th, namp, rdec, tr, dn, cdec);
      res = 0.0f;
      for (int k = 0; k < U_DIM; ++k) {
        float un = clampf(std::fma(1.0f - leak[k], u_eq[k], drv[k]), -5.0f, 5.0f);
        float d = absf(un - u_eq[k]);
        if (d > res) res = d;
        u_eq[k] = un;
        lk_eq[k] = leak[k];
      }
    }
    th_eq = th; rdec_eq = rdec; dn_eq = dn; cdec_eq = cdec;
    eq_residual = res;
    eq_converged = (res < 1e-5f) && (u_eq[0] < th_eq);
  }

  bool init_adult(const char *nvme_path, int n_total, bool dynamic_gc_on, int b_turn,
                  const float *dna_raw, int hc, int hl, uint64_t seed,
                  EnergyConfig15 cfg, bool enable_lazy_soma = false, bool unlink_nvme = true) {
    if (!allocate_pages(nvme_path, n_total, unlink_nvme)) return false;
    gc_dynamic_on = dynamic_gc_on;
    b_turn_per_axon = b_turn;
    spine_ca_cutoff = Tr::POST_CA_CUT_V;
    dna.decode(dna_raw, hc, hl);
    ecfg = cfg;
    tick = 0; g_inh = 0.0f;
    last_sens_tick = 0; has_seen_sens = false;
    birth_seed = seed ? seed : 0x123456789abcdef1ULL;

    if constexpr (IS_INTERO) {
      compute_resting_equilibrium_v61();
      lazy_soma_on = enable_lazy_soma && eq_converged;
    } else {
      lazy_soma_on = false;
    }

    alloc_aux_vectors();

    int deep_cnt = 0;
    const float sth = dna.sens_th();
    if constexpr (IS_INTERO) {
      // Group superficial (sens_rec=1) into contiguous 64-neuron-aligned [N_BND .. n_surf_end)
      // and deep (!sens_rec) into [n_surf_end .. N_total) for BOTH lazy=false and lazy=true
      // (identical wiring & identical deep_interior_frac, enabling 64-neuron block deep-skip!).
      int surf_cnt = 0;
      #pragma omp parallel for reduction(+:surf_cnt) schedule(static)
      for (int i = N_BND; i < N_total; ++i) {
        if (hash_normal(node_uid(i), 0x5E45ULL) > sth) surf_cnt++;
      }
      int surf_aligned = ((surf_cnt + 32) & ~63);
      n_surf_end = std::min(N_total, N_BND + surf_aligned);
      n_surf_blocks = (std::max(0, n_surf_end - N_BND) + TILE_SZ - 1) / TILE_SZ;
      for (int b = 0; b < n_surf_blocks && b < n_cort_blocks; ++b) block_has_sens_w[b] = 1;
      #pragma omp parallel for schedule(static)
      for (int i = N_BND; i < N_total; ++i) {
        sens_rec[i] = (i < n_surf_end) ? uint8_t(1) : uint8_t(0);
      }
      n_deep_cells = N_total - n_surf_end;
      if (lazy_soma_on) {
        #pragma omp parallel for schedule(static)
        for (int i = N_BND; i < N_total; ++i) {
          for (int k = 0; k < U_DIM; ++k) u[k][i] = u_eq[k];
          dend[i] = dn_eq;
          ca_dec[i] = cdec_eq;
        }
      }
    } else {
      n_surf_end = N_total;
      #pragma omp parallel for reduction(+:deep_cnt) schedule(static)
      for (int i = N_BND; i < N_total; ++i) {
        bool sr = (hash_normal(node_uid(i), 0x5E45ULL) > sth);
        sens_rec[i] = sr ? uint8_t(1) : uint8_t(0);
        if (!sr) deep_cnt++;
      }
      n_deep_cells = deep_cnt;
    }

    const float sens_sig = dna.sens_sigma();
    const int8_t s2_birth = HAS_S2 ? dna.sens_s2_q() : int8_t(0);
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < N_BND; ++j) {
      if (!is_sensory_pre(j)) continue;
      int8_t *wj  = &sens_w_q[size_t(j) * size_t(N_total)];
      int8_t *s2j = HAS_S2 ? &sens_s2_q[size_t(j) * size_t(N_total)] : nullptr;
      uint64_t uj = node_uid(j);
      int i_lim = IS_INTERO ? n_surf_end : N_total;
      if (N_total >= 65536) {
#if defined(__AVX512F__)
        const __m512 v_sig = _mm512_set1_ps(sens_sig);
        const __m512 v_qsc = _mm512_set1_ps(Q_SCALE);
        const __m512 v_wb  = _mm512_set1_ps(W_BOUND);
        const __m512 v_nwb = _mm512_set1_ps(-W_BOUND);
        alignas(64) float buf[16];
        int i = N_BND;
        for (; i + 16 <= i_lim; i += 16) {
          __m512 wv = _mm512_mul_ps(v_sig, fast_birth_normal512(uj, i));
          wv = _mm512_min_ps(v_wb, _mm512_max_ps(v_nwb, wv));
          wv = _mm512_roundscale_ps(_mm512_mul_ps(wv, v_qsc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
          _mm512_store_ps(buf, wv);
          for (int k = 0; k < 16; ++k) {
            if (sens_rec[i + k]) {
              int q = int(buf[k]);
              if (q > 127) q = 127; else if (q < -127) q = -127;
              wj[i + k] = int8_t(q);
              if constexpr (HAS_S2) s2j[i + k] = s2_birth;
            }
          }
        }
        for (; i < i_lim; ++i) {
          if (sens_rec[i]) {
            wj[i] = quant_nearest(sens_sig * hash_normal(node_uid(i), uj));
            if constexpr (HAS_S2) s2j[i] = s2_birth;
          }
        }
#else
        for (int i = N_BND; i < i_lim; ++i) {
          if (sens_rec[i]) {
            wj[i] = quant_nearest(sens_sig * hash_normal(node_uid(i), uj));
            if constexpr (HAS_S2) s2j[i] = s2_birth;
          }
        }
#endif
      } else {
        for (int i = N_BND; i < i_lim; ++i) {
          if (sens_rec[i]) {
            wj[i] = quant_nearest(sens_sig * hash_normal(node_uid(i), uj));
            if constexpr (HAS_S2) s2j[i] = s2_birth;
          }
        }
      }
    }

    const int n_cort = std::max(TILE_SZ, N_total - N_BND);
    const int n_cort_tiles = (n_cort + TILE_SZ - 1) / TILE_SZ;
    const int n_seed_tiles = std::min(n_cort_tiles, (TILE_CNT * 3) / 4);
    const int n_local_tiles = n_seed_tiles / 2;
    const int local_span = std::min(n_cort_tiles, 64);
    const float cc_p_dense = dna.cc_density();
    const float cc_sig     = dna.cc_sigma();
    const float seed_syn   = float(std::max(1, n_seed_tiles * TILE_SZ));
    const float f_cover    = seed_syn / float(n_cort);
    const float p_in_tile  = std::min(1.0f, cc_p_dense / f_cover);
    const float cc_sig_eff = cc_sig;

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < N_total; ++j) {
      PageT &pg = pages[j];
      std::memset(pg.bnd_w_q, 0, BND_MOT_SZ);
      std::memset(pg.tile_w_q, 0, TILE_SYN);
      std::memset(pg.dyn_w_q, 0, DYN_CAP);
      for (int m = 0; m < TILE_CNT; ++m) pg.tile_base[m] = UNWIRED_ID;
      for (int s = 0; s < DYN_CAP; ++s) pg.dyn_target[s] = UNWIRED_ID;
      pg.dyn_count = 0; pg.dyn_cursor = 0;
      if (j < N_BND) continue;

      uint64_t uj = node_uid(j);
      uint32_t picked[TILE_CNT]; int np = 0;
      uint64_t z = mix64(uj ^ 0x517CC1B727220A95ULL);
      auto try_add = [&](uint32_t base) {
        for (int k = 0; k < np; ++k) if (picked[k] == base) return false;
        picked[np++] = base; return true;
      };
      int j_tile = (j - N_BND) / TILE_SZ;
      int anchor = (j_tile - local_span / 2 + n_cort_tiles) % n_cort_tiles;
      for (int att = 0; att < 256 && np < n_local_tiles; ++att) {
        z = mix64(z + 0x9e3779b97f4a7c15ULL);
        int dt = (anchor + int(z % uint64_t(local_span))) % n_cort_tiles;
        try_add(uint32_t(N_BND + dt * TILE_SZ));
      }
      for (int att = 0; att < 512 && np < n_seed_tiles; ++att) {
        z = mix64(z + 0x9e3779b97f4a7c15ULL);
        int dt = int(z % uint64_t(n_cort_tiles));
        try_add(uint32_t(N_BND + dt * TILE_SZ));
      }
      if (!gc_dynamic_on) {
        for (int att = 0; att < 512 && np < TILE_CNT && np < n_cort_tiles; ++att) {
          z = mix64(z + 0x9e3779b97f4a7c15ULL);
          int dt = int(z % uint64_t(n_cort_tiles));
          try_add(uint32_t(N_BND + dt * TILE_SZ));
        }
      }
      for (int m = 0; m < np; ++m) {
        pg.tile_base[m] = picked[m];
        if (m < n_seed_tiles) {
          int base = int(picked[m]);
          int lim = std::min(TILE_SZ, N_total - base);
#if defined(__AVX512F__)
          if (N_total >= 65536 && p_in_tile >= 0.9999f && lim == TILE_SZ) {
            const __m512 v_sig = _mm512_set1_ps(cc_sig_eff);
            const __m512 v_qsc = _mm512_set1_ps(Q_SCALE);
            const __m512 v_wb  = _mm512_set1_ps(W_BOUND);
            const __m512 v_nwb = _mm512_set1_ps(-W_BOUND);
            alignas(64) float buf[16];
            uint64_t seed_m = uj ^ (uint64_t(m + 1) * 0x9e3779b97f4a7c15ULL);
            for (int c = 0; c < TILE_SZ; c += 16) {
              __m512 wv = _mm512_mul_ps(v_sig, fast_birth_normal512(seed_m, base + c));
              wv = _mm512_min_ps(v_wb, _mm512_max_ps(v_nwb, wv));
              wv = _mm512_roundscale_ps(_mm512_mul_ps(wv, v_qsc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
              _mm512_store_ps(buf, wv);
              for (int k = 0; k < 16; ++k) {
                int i = base + c + k;
                if (i == j) continue;
                int q = int(buf[k]);
                if (q > 127) q = 127; else if (q < -127) q = -127;
                pg.tile_w_q[m * TILE_SZ + c + k] = int8_t(q);
              }
            }
            continue;
          }
#endif
          for (int c = 0; c < lim; ++c) {
            int i = base + c;
            if (i == j) continue;
            uint64_t ui = node_uid(i);
            if (p_in_tile >= 0.9999f || hash_u01(ui, uj ^ 0xCC01ULL) < p_in_tile) {
              pg.tile_w_q[m * TILE_SZ + c] = quant_nearest(cc_sig_eff * hash_normal(ui ^ 0x99ULL, uj));
            }
          }
        }
      }
      if (!gc_dynamic_on) {
        uint64_t span = uint64_t(n_cort);
        for (int s = 0; s < DYN_CAP; ++s) {
          z = mix64(z + 0x9e3779b97f4a7c15ULL);
          int tgt = N_BND + int(z % span);
          if (tgt == j) tgt = (tgt + 1 < N_total) ? (tgt + 1) : N_BND;
          pg.dyn_target[s] = uint32_t(tgt);
        }
        pg.dyn_count = DYN_CAP;
      }
    }
    // Switch file-backed NVMe pages to MADV_RANDOM after sequential parallel init so sparse
    // 4 KB page touches during Pass 2 / Pass 4 never trigger wasteful readahead!
    if (!owned_ram_pages && pages) {
      ::madvise(pages, mmap_bytes, MADV_RANDOM);
    }
    return true;
  }

  bool fork_from(const AdultNVMeBrain15<M_PORTS, MODE> &src, const char *nvme_path = nullptr) {
    if (!allocate_pages(nvme_path, src.N_total, true)) return false;
    gc_dynamic_on     = src.gc_dynamic_on;
    lazy_soma_on      = src.lazy_soma_on;
    b_turn_per_axon   = src.b_turn_per_axon;
    g_inh             = src.g_inh;
    spine_ca_cutoff   = src.spine_ca_cutoff;
    tick              = src.tick;
    birth_seed        = src.birth_seed;
    n_deep_cells      = src.n_deep_cells;
    n_surf_end        = src.n_surf_end;
    n_cort_blocks     = src.n_cort_blocks;
    n_surf_blocks     = src.n_surf_blocks;
    dna               = src.dna;
    ecfg              = src.ecfg;
    for (int k = 0; k < U_DIM; ++k) { u_eq[k] = src.u_eq[k]; lk_eq[k] = src.lk_eq[k]; }
    th_eq = src.th_eq; rdec_eq = src.rdec_eq; dn_eq = src.dn_eq; cdec_eq = src.cdec_eq;
    eq_residual = src.eq_residual; eq_converged = src.eq_converged;
    last_sens_tick = src.last_sens_tick; has_seen_sens = src.has_seen_sens;

    alloc_aux_vectors();
    n_surf_blocks     = src.n_surf_blocks;
    sens_w_q          = src.sens_w_q;
    if constexpr (HAS_S2) sens_s2_q = src.sens_s2_q;
    sens_s1_rows      = src.sens_s1_rows;
    row_state_id      = src.row_state_id;
    active_row_states = src.active_row_states;
    s1_active_rows    = src.s1_active_rows;
    s1_row_flag       = src.s1_row_flag;
    sens_rec          = src.sens_rec;
    elig_nz_flag      = src.elig_nz_flag;
    block_awake_flag  = src.block_awake_flag;
    block_has_sens_w  = src.block_has_sens_w;
    active_block_list = src.active_block_list;
    deep_sens_blocks  = src.deep_sens_blocks;
    prev_spk_idx      = src.prev_spk_idx;
    curr_spk_idx      = src.curr_spk_idx;
    prev_elig_idx     = src.prev_elig_idx;
    for (int k = 0; k < U_DIM; ++k) u[k] = src.u[k];
    h = src.h; h_prev = src.h_prev; elig = src.elig;
    elig_post = src.elig_post; ca_dec = src.ca_dec; cur = src.cur; cur_cc = src.cur_cc;
    rate = src.rate; dend = src.dend;

    const int n_p = N_total;
    #pragma omp parallel for schedule(static) if (n_p >= 4096)
    for (int j = 0; j < n_p; ++j) pages[j] = src.pages[j];
    if (!owned_ram_pages && pages) ::madvise(pages, mmap_bytes, MADV_RANDOM);
    return true;
  }

  FastStateSnapshot15<U_DIM> take_fast_snapshot() const {
    FastStateSnapshot15<U_DIM> s;
    s.n_awake = N_total; s.g_inh = g_inh; s.tick = tick;
    s.last_sens_tick = last_sens_tick; s.has_seen_sens = has_seen_sens;
    for (int k = 0; k < U_DIM; ++k) s.u[k] = u[k];
    s.h = h; s.h_prev = h_prev; s.elig = elig; s.elig_post = elig_post;
    s.ca_dec = ca_dec; s.cur = cur; s.cur_cc = cur_cc; s.rate = rate; s.dend = dend;
    s.elig_nz_flag = elig_nz_flag;
    s.block_awake_flag = block_awake_flag;
    s.active_block_list = active_block_list;
    s.prev_spk_idx = prev_spk_idx; s.curr_spk_idx = curr_spk_idx; s.prev_elig_idx = prev_elig_idx;
    return s;
  }
  void restore_fast_snapshot(const FastStateSnapshot15<U_DIM> &s) {
    g_inh = s.g_inh; tick = s.tick;
    last_sens_tick = s.last_sens_tick; has_seen_sens = s.has_seen_sens;
    for (int k = 0; k < U_DIM; ++k) u[k] = s.u[k];
    h = s.h; h_prev = s.h_prev; elig = s.elig; elig_post = s.elig_post;
    ca_dec = s.ca_dec; cur = s.cur; cur_cc = s.cur_cc; rate = s.rate; dend = s.dend;
    elig_nz_flag = s.elig_nz_flag;
    block_awake_flag = s.block_awake_flag;
    active_block_list = s.active_block_list;
    prev_spk_idx = s.prev_spk_idx; curr_spk_idx = s.curr_spk_idx; prev_elig_idx = s.prev_elig_idx;
  }
  void reset_fast_activity_for_probe() {
    for (int k = 0; k < U_DIM; ++k) {
      std::fill(u[k].begin(), u[k].end(), 0.0f);
      if (lazy_soma_on) std::fill(u[k].begin() + N_BND, u[k].end(), u_eq[k]);
    }
    std::fill(h.begin(), h.end(), 0.0f); std::fill(h_prev.begin(), h_prev.end(), 0.0f);
    std::fill(elig.begin(), elig.end(), 0.0f); std::fill(elig_post.begin(), elig_post.end(), 0.0f);
    std::fill(cur.begin(), cur.end(), 0.0f); std::fill(cur_cc.begin(), cur_cc.end(), 0.0f);
    std::fill(rate.begin(), rate.end(), 0.0f);
    std::fill(dend.begin(), dend.end(), 0.0f);
    if (lazy_soma_on) {
      std::fill(dend.begin() + N_BND, dend.end(), dn_eq);
      std::fill(ca_dec.begin() + N_BND, ca_dec.end(), cdec_eq);
      std::fill(block_awake_flag.begin(), block_awake_flag.end(), uint8_t(0));
      active_block_list.clear();
      has_seen_sens = false;
    }
    std::fill(elig_nz_flag.begin(), elig_nz_flag.end(), uint8_t(0));
    prev_spk_idx.clear(); curr_spk_idx.clear(); prev_elig_idx.clear();
  }

  static inline bool page_contains_target(const PageT &pg, uint32_t target_i) {
    for (int m = 0; m < TILE_CNT; ++m) {
      uint32_t b = pg.tile_base[m];
      if (b != UNWIRED_ID && target_i >= b && target_i < b + uint32_t(TILE_SZ)) return true;
    }
    const int dc = int(pg.dyn_count);
    for (int s = 0; s < dc; ++s)
      if (pg.dyn_target[s] == target_i) return true;
    return false;
  }

  static inline bool slot_has_live_state(const std::vector<SlotState> *st, int slot_idx) {
    if (!st || st->empty()) return false;
    size_t lo = 0, hi = st->size();
    while (lo < hi) {
      size_t mid = (lo + hi) >> 1;
      if (int((*st)[mid].slot) < slot_idx) lo = mid + 1;
      else hi = mid;
    }
    if (lo < st->size() && int((*st)[lo].slot) == slot_idx) {
      if constexpr (HAS_S2) return ((*st)[lo].s1 != 0.0f || (*st)[lo].s2_q != 0);
      else return ((*st)[lo].s1 != 0.0f);
    }
    return false;
  }

  static inline bool tile_is_mathematical_zero(const PageT &pg, const std::vector<SlotState> *st, int m) {
    if (pg.tile_base[m] == UNWIRED_ID) return true;
    const int8_t *wq = &pg.tile_w_q[m * TILE_SZ];
    for (int c = 0; c < TILE_SZ; ++c) if (wq[c] != 0) return false;
    if (!st || st->empty()) return true;
    int s_lo = SLOT_TILE_OFF + m * TILE_SZ;
    int s_hi = s_lo + TILE_SZ;
    size_t lo = 0, hi = st->size();
    while (lo < hi) {
      size_t mid = (lo + hi) >> 1;
      if (int((*st)[mid].slot) < s_lo) lo = mid + 1;
      else hi = mid;
    }
    if (lo < st->size() && int((*st)[lo].slot) < s_hi) return false;
    return true;
  }

  StepTelemetry15 step(const float *x_ext, float blood_dE, float blood_E, bool plasticity_on = true) {
    StepTelemetry15 info{};
    const bool use_avx512 = (dna.H_l == 16 || dna.H_l == 32);

    // 1. O(active) Sparse Shift h -> h_prev & Presynaptic Calcium elig (ZERO 16.78M DRAM scan!)
    for (int j : prev_spk_idx) h_prev[j] = 0.0f;
    spk_idx.clear();
    double ep_sum = 0.0, eel_sum = 0.0;
    for (int j : curr_spk_idx) {
      float hp = h[j];
      h[j] = 0.0f;
      if (hp != 0.0f) {
        h_prev[j] = hp;
        spk_idx.push_back(j);
        ep_sum += double(hp) * double(hp);
      }
    }
    prev_spk_idx = spk_idx;

    int em1 = ++mark_epoch;
    if (em1 > 1000000000) { std::fill(row_touch_mark.begin(), row_touch_mark.end(), 0); em1 = mark_epoch = 1; }
    elig_pre_idx.clear();
    auto upd_elig = [&](int j) {
      if (row_touch_mark[j] == em1) return;
      row_touch_mark[j] = em1;
      float el = clampf(std::fma(ca_dec[j], elig[j], h_prev[j]), 0.0f, Tr::ELIG_CAP_VAL);
      if (el < Tr::ELIG_PRE_CUT_V) {
        elig[j] = 0.0f;
        elig_nz_flag[j] = uint8_t(0);
      } else {
        elig[j] = el;
        elig_nz_flag[j] = uint8_t(1);
        elig_pre_idx.push_back(j);
        eel_sum += double(el) * double(el);
      }
    };
    for (int j : prev_elig_idx) upd_elig(j);
    for (int j : spk_idx) upd_elig(j);
    prev_elig_idx = elig_pre_idx;

    const float e_pre      = float(ep_sum);
    const float e_elig_pre = float(eel_sum);
    const float inv_rms    = 1.0f / std::sqrt(e_pre + 1.0f);
    const float cur_scale  = INV_Q * inv_rms;

    // 2. Unified Fast AMPA Synaptic Current (cortical scatter into cur_cc; boundary fused into Phase 3)
    auto wake_block_v61 = [&](int blk) {
      if constexpr (IS_INTERO) {
        if (lazy_soma_on && blk >= 0 && blk < n_cort_blocks && !block_awake_flag[blk]) {
          if (blk < n_surf_blocks && has_seen_sens && tick > last_sens_tick + 1ULL) {
            uint64_t dt_q = tick - last_sens_tick - 1ULL;
            int i0 = N_BND + blk * TILE_SZ;
            int i_end = std::min(N_total, i0 + TILE_SZ);
            if (dt_q >= 20ULL) {
              for (int uk = 0; uk < U_DIM; ++uk)
                for (int i = i0; i < i_end; ++i) u[uk][i] = u_eq[uk];
            } else {
              for (int uk = 0; uk < U_DIM; ++uk) {
                float dec = std::pow(1.0f - lk_eq[uk], float(dt_q));
                float uq = u_eq[uk];
                for (int i = i0; i < i_end; ++i) u[uk][i] = uq + dec * (u[uk][i] - uq);
              }
            }
          }
          block_awake_flag[blk] = 1;
          active_block_list.push_back(blk);
        }
      }
    };
    int bnd_spk[256]; float bnd_hp_q[256]; int n_bnd_spk = 0;
    const int n_spk = int(spk_idx.size());
    for (int k = 0; k < n_spk; ++k) {
      int jj = spk_idx[k];
      if (jj < N_BND) {
        if (n_bnd_spk < 256) { bnd_spk[n_bnd_spk] = jj; bnd_hp_q[n_bnd_spk] = h_prev[jj] * cur_scale; n_bnd_spk++; }
        continue;
      }
      float hp_q = h_prev[jj] * cur_scale;
      const PageT &pg = pages[jj];
      for (int b = 0; b < BND_MOT_SZ; ++b) {
        int8_t w = pg.bnd_w_q[b];
        if (w != 0) cur_cc[OFF_PHON + b] += float(w) * hp_q;
      }
      for (int m = 0; m < TILE_CNT; ++m) {
        uint32_t ub = pg.tile_base[m];
        if (ub == UNWIRED_ID || int(ub) >= N_total) continue;
        int base = int(ub);
        int lim = std::min(TILE_SZ, N_total - base);
        const int8_t *wq = &pg.tile_w_q[m * TILE_SZ];
        float *c_dst = &cur_cc[base];
        #pragma omp simd
        for (int c = 0; c < lim; ++c) c_dst[c] += float(wq[c]) * hp_q;
        if constexpr (IS_INTERO) {
          if (lazy_soma_on && base >= N_BND) wake_block_v61((base - N_BND) >> 6);
        }
      }
      const int dc = int(pg.dyn_count);
      for (int s = 0; s < dc; ++s) {
        int8_t w = pg.dyn_w_q[s];
        if (w == 0) continue;
        uint32_t ti = pg.dyn_target[s];
        if (ti < uint32_t(N_total)) {
          cur_cc[ti] += float(w) * hp_q;
          if constexpr (IS_INTERO) {
            if (lazy_soma_on && int(ti) >= N_BND) wake_block_v61((int(ti) - N_BND) >> 6);
          }
        }
      }
    }

    // 3. Homogeneous Soma C_theta (Boundary exact + 16-Core AVX-512 Cortex or O(active) Lazy Soma)
    double spike_sum = 0.0;
    int n_hid_fire = 0, n_deep_fire = 0, n_elig_post = 0, n_deep_ep = 0;
    long long soma_evals = 0;
    post_elig_cort_idx.clear();
    post_elig_all_idx.clear();
    curr_spk_idx.clear();

    for (int i = 0; i < N_BND; ++i) {
      float ci = cur_cc[i];
      cur_cc[i] = 0.0f;
      for (int k = 0; k < n_bnd_spk; ++k) {
        ci += float(sens_w_q[size_t(bnd_spk[k]) * size_t(N_total) + size_t(i)]) * bnd_hp_q[k];
      }
      cur[i] = ci;
      float x_in = x_ext[i];
      float u_vec[U_DIM], leak[U_DIM], drv[U_DIM];
      for (int k = 0; k < U_DIM; ++k) u_vec[k] = u[k][i];
      float th, namp, rdec, tr, dn, cdec;
      dna.eval_vertex_exact(u_vec, ci, x_in, h_prev[i], rate[i], blood_dE, blood_E,
                            leak, drv, th, namp, rdec, tr, dn, cdec);
      float eps = hash_normal(node_uid(i), tick + 1ULL);
      float un = clampf(std::fma(1.0f - leak[0], u_vec[0], ci + x_in + std::fma(namp, eps, drv[0])), -5.0f, 5.0f);
      u[0][i] = un;
      for (int k = 1; k < U_DIM; ++k) u[k][i] = clampf(std::fma(1.0f - leak[k], u_vec[k], drv[k]), -5.0f, 5.0f);
      float hn = (un > th) ? tanhf_c(un - th) : 0.0f;
      float ep;
      if constexpr (DEPOL_ONLY_CA) {
        float un_ex = un - th;
        float post_ca = (un_ex > 0.0f) ? tanhf_c(un_ex) : 0.0f;
        ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, Tr::ELIG_CAP_VAL);
        if (ep < spine_ca_cutoff) ep = 0.0f;
      } else if constexpr (IS_V50_PLUS) {
        float un_ex = absf(un) - th;
        float post_ca = (un_ex > 0.0f) ? copysignf_c(tanhf_c(un_ex), un) : 0.0f;
        ep = clampf(std::fma(cdec, elig_post[i], post_ca), -Tr::ELIG_CAP_VAL, Tr::ELIG_CAP_VAL);
        if (absf(ep) < spine_ca_cutoff) ep = 0.0f;
      } else {
        float leg_ca_th = th * sigf_c(-2.0f * dn);
        float post_ca = (un > leg_ca_th) ? tanhf_c(un - leg_ca_th) : 0.0f;
        ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, Tr::ELIG_CAP_VAL);
        if (ep < spine_ca_cutoff) ep = 0.0f;
      }
      h[i] = hn; elig_post[i] = ep; ca_dec[i] = cdec;
      rate[i] = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
      dend[i] = dn;
      if (hn != 0.0f) { spike_sum += double(absf(hn)); curr_spk_idx.push_back(i); }
      if (ep != 0.0f && is_plastic_post(i)) {
        n_elig_post++;
        post_elig_all_idx.push_back(i);
      }
    }

    const int n_cort = std::max(0, N_total - N_BND);
    const int n_vec_end = N_BND + (n_cort & ~15);
    const int n_threads = std::max(1, omp_get_max_threads());
    if (int(tls_post_cort.size()) < n_threads) {
      tls_post_cort.resize(size_t(n_threads));
      tls_spk_cort.resize(size_t(n_threads));
      tls_pv_cand.resize(size_t(n_threads));
      tls_3b.resize(size_t(n_threads));
    }
    for (int t = 0; t < n_threads; ++t) {
      tls_post_cort[size_t(t)].clear();
      tls_spk_cort[size_t(t)].clear();
      if constexpr (IS_V50_PLUS) {
        tls_pv_cand[size_t(t)].clear();
        tls_3b[size_t(t)].clear();
      }
    }

    if constexpr (IS_V50_PLUS) {
      const float pv_alpha = dna.pv_alpha();
      const float pv_base  = dna.pv_gamma() * g_inh;

      // ======================================================================
      // MODE_V61 O(active) Event-Driven Lazy Resting-Soma Engine
      //   Contiguous 64-neuron block AVX-512 (exact match to TILE_SZ=64, ZERO gathers!)
      // ======================================================================
      bool ran_lazy = false;
      std::vector<int> lazy_deep_blks;
      if constexpr (IS_INTERO) {
        if (lazy_soma_on) {
          ran_lazy = true;
          auto eval_block_list_avx512 = [&](const int *blk_arr, int n_blks, uint8_t *out_keep, bool add_sens_cur) {
            #pragma omp parallel if (n_blks >= 64)
            {
              int tid = omp_get_thread_num();
              auto &loc_pv = tls_pv_cand[size_t(tid)];
              auto &loc_3b = tls_3b[size_t(tid)];
#if defined(__AVX512F__)
              const __m512 v_one  = _mm512_set1_ps(1.0f);
              const __m512 v_zero = _mm512_setzero_ps();
              const __m512 v_sign = _mm512_set1_ps(-0.0f);
              const __m512 v_m5   = _mm512_set1_ps(-5.0f);
              const __m512 v_p5   = _mm512_set1_ps(5.0f);
              const __m512 v_pvb  = _mm512_set1_ps(pv_base);
              const __m512 v_tol  = _mm512_set1_ps(1e-3f);
              __m512 v_ueq[U_DIM];
              for (int uk = 0; uk < U_DIM; ++uk) v_ueq[uk] = _mm512_set1_ps(u_eq[uk]);
              const __m512 v_dneq = _mm512_set1_ps(dn_eq);
              const __m512 v_cdeq = _mm512_set1_ps(cdec_eq);
              alignas(64) float b_un[16], b_th[16], b_rd[16], b_cd[16], b_mg[16];
#endif

              #pragma omp for schedule(static)
              for (int bi = 0; bi < n_blks; ++bi) {
                int blk = blk_arr[bi];
                int i0 = N_BND + blk * TILE_SZ;
                int i_end = std::min(N_total, i0 + TILE_SZ);
                const bool has_sw = add_sens_cur && (block_has_sens_w[blk] != 0);
                bool blk_awake = false;
                int i = i0;
#if defined(__AVX512F__)
                for (; i + 16 <= i_end; i += 16) {
                  __m512 u_old[U_DIM];
                  for (int uk = 0; uk < U_DIM; ++uk) u_old[uk] = _mm512_loadu_ps(&u[uk][i]);
                  __m512 cur_v = _mm512_loadu_ps(&cur_cc[i]);
                  if (_mm512_cmp_ps_mask(cur_v, v_zero, _CMP_NEQ_OQ)) _mm512_storeu_ps(&cur_cc[i], v_zero);
                  if (has_sw) {
                    for (int k = 0; k < n_bnd_spk; ++k) {
                      const int8_t *wj = &sens_w_q[size_t(bnd_spk[k]) * size_t(N_total) + size_t(i)];
                      __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wj));
                      __m512  wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w8));
                      cur_v = _mm512_fmadd_ps(wf, _mm512_set1_ps(bnd_hp_q[k]), cur_v);
                    }
                  }
                  __mmask16 m_cur = _mm512_cmp_ps_mask(cur_v, v_zero, _CMP_NEQ_OQ);
                  _mm512_storeu_ps(&cur[i], cur_v);
                  __m512 hp_v = _mm512_loadu_ps(&h_prev[i]);
                  __m512 rt_v = _mm512_loadu_ps(&rate[i]);
                  __m512 leak[U_DIM], drv[U_DIM], th, namp, rdec, dn, cdec;
                  dna.eval_vertex_16cort_avx512(u_old, cur_v, hp_v, rt_v, 0.0f, 0.0f,
                                                leak, drv, th, namp, rdec, dn, cdec);
                  __mmask16 m_drv = m_cur | _mm512_cmp_ps_mask(hp_v, v_zero, _CMP_NEQ_OQ);
                  __m512 rhs;
                  if (m_drv) {
                    __m512 eps = _mm512_maskz_mov_ps(m_drv, fast_normal512_from_idx(birth_seed, i, tick + 1ULL));
                    rhs = _mm512_add_ps(cur_v, _mm512_fmadd_ps(namp, eps, drv[0]));
                  } else {
                    rhs = drv[0];
                  }
                  __m512 un = _mm512_min_ps(v_p5, _mm512_max_ps(v_m5, _mm512_fmadd_ps(_mm512_sub_ps(v_one, leak[0]), u_old[0], rhs)));
                  _mm512_storeu_ps(&u[0][i], un);
                  __m512 max_d = _mm512_andnot_ps(v_sign, _mm512_sub_ps(un, v_ueq[0]));
                  for (int uk = 1; uk < U_DIM; ++uk) {
                    __m512 unk = _mm512_min_ps(v_p5, _mm512_max_ps(v_m5, _mm512_fmadd_ps(_mm512_sub_ps(v_one, leak[uk]), u_old[uk], drv[uk])));
                    _mm512_storeu_ps(&u[uk][i], unk);
                    max_d = _mm512_max_ps(max_d, _mm512_andnot_ps(v_sign, _mm512_sub_ps(unk, v_ueq[uk])));
                  }
                  _mm512_storeu_ps(&dend[i], dn);
                  __m128i ef = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&elig_nz_flag[i]));
                  bool has_ef = !_mm_testz_si128(ef, ef);
                  if (has_ef) _mm512_storeu_ps(&ca_dec[i], cdec);

                  __m512 margin  = _mm512_sub_ps(un, th);
                  __mmask16 m_pv = _mm512_cmp_ps_mask(margin, v_pvb, _CMP_GT_OQ);
                  __m512 ep_old  = _mm512_loadu_ps(&elig_post[i]);
                  __mmask16 m_ep = _mm512_cmp_ps_mask(ep_old, v_zero, _CMP_NEQ_OQ);
                  __mmask16 m_rt = _mm512_cmp_ps_mask(rt_v, v_zero, _CMP_NEQ_OQ);
                  __mmask16 m_3b = m_pv | m_ep | m_rt;
                  __mmask16 m_neq = _mm512_cmp_ps_mask(max_d, v_tol, _CMP_GE_OQ);
                  if (m_3b || m_neq || has_ef) blk_awake = true;
                  if (m_3b) {
                    _mm512_store_ps(b_un, un);
                    _mm512_store_ps(b_th, th);
                    _mm512_store_ps(b_rd, rdec);
                    _mm512_store_ps(b_cd, cdec);
                    if (m_pv) {
                      _mm512_store_ps(b_mg, margin);
                      uint32_t pb = uint32_t(m_pv);
                      while (pb) { int b = __builtin_ctz(pb); pb &= (pb - 1U); loc_pv.push_back(b_mg[b]); }
                    }
                    uint32_t cb = uint32_t(m_3b);
                    while (cb) { int b = __builtin_ctz(cb); cb &= (cb - 1U); loc_3b.push_back({i + b, b_un[b], b_th[b], b_rd[b], b_cd[b]}); }
                  }
                }
#endif
                for (; i < i_end; ++i) {
                  float ci = cur_cc[i]; cur_cc[i] = 0.0f;
                  if (has_sw) {
                    for (int k = 0; k < n_bnd_spk; ++k)
                      ci += float(sens_w_q[size_t(bnd_spk[k]) * size_t(N_total) + size_t(i)]) * bnd_hp_q[k];
                  }
                  cur[i] = ci;
                  float u_vec[U_DIM], leak[U_DIM], drv[U_DIM];
                  for (int uk = 0; uk < U_DIM; ++uk) u_vec[uk] = u[uk][i];
                  float th, namp, rdec, tr, dn, cdec;
                  dna.eval_vertex_exact(u_vec, ci, 0.0f, h_prev[i], rate[i], 0.0f, 0.0f,
                                        leak, drv, th, namp, rdec, tr, dn, cdec);
                  float eps = (ci != 0.0f || h_prev[i] != 0.0f) ? hash_normal(node_uid(i), tick + 1ULL) : 0.0f;
                  float un = clampf(std::fma(1.0f - leak[0], u_vec[0], ci + std::fma(namp, eps, drv[0])), -5.0f, 5.0f);
                  u[0][i] = un;
                  float md = absf(un - u_eq[0]);
                  for (int uk = 1; uk < U_DIM; ++uk) {
                    float unk = clampf(std::fma(1.0f - leak[uk], u_vec[uk], drv[uk]), -5.0f, 5.0f);
                    u[uk][i] = unk;
                    float d = absf(unk - u_eq[uk]);
                    if (d > md) md = d;
                  }
                  dend[i] = dn;
                  if (elig_nz_flag[i]) ca_dec[i] = cdec;
                  float margin = un - th;
                  bool hit_3b = (margin > pv_base || elig_post[i] != 0.0f || rate[i] != 0.0f);
                  if (hit_3b || md >= 1e-3f || elig_nz_flag[i]) blk_awake = true;
                  if (margin > pv_base) loc_pv.push_back(margin);
                  if (hit_3b) loc_3b.push_back({i, un, th, rdec, cdec});
                }
                if (!blk_awake) {
                  // Snap entire relaxed 64-neuron block back to resting equilibrium in L1 cache!
                  int j = i0;
#if defined(__AVX512F__)
                  for (; j + 16 <= i_end; j += 16) {
                    for (int uk = 0; uk < U_DIM; ++uk) _mm512_storeu_ps(&u[uk][j], v_ueq[uk]);
                    _mm512_storeu_ps(&dend[j], v_dneq);
                    _mm512_storeu_ps(&ca_dec[j], v_cdeq);
                  }
#endif
                  for (; j < i_end; ++j) {
                    for (int uk = 0; uk < U_DIM; ++uk) u[uk][j] = u_eq[uk];
                    dend[j] = dn_eq; ca_dec[j] = cdec_eq;
                  }
                  out_keep[bi] = 0;
                } else {
                  out_keep[bi] = 1;
                }
              }
            }
          };

          if (n_bnd_spk == 0) {
            // Case A: ZERO sensory boundary spikes -> ZERO O(N) DRAM sweep!
            // Evaluate C_theta strictly over active_block_list (contiguous 64-neuron AVX-512 blocks)!
            info.is_case_a_tick = 1;
            const int n_blks = int(active_block_list.size());
            block_keep_buf.resize(size_t(n_blks));
            soma_evals = std::min((long long)n_cort, (long long)n_blks * TILE_SZ);
            if (n_blks > 0) eval_block_list_avx512(active_block_list.data(), n_blks, block_keep_buf.data(), false);
          } else {
            // Case B: External sensory byte or phasic interoception pulse!
            // Sweep ONLY superficial [N_BND .. n_surf_end) (skipping 100% of resting deep cortex!)
            // + evaluate awake deep 64-neuron blocks in active_block_list!
            info.is_case_a_tick = 0;
            const uint64_t dt_quiet = has_seen_sens ? (tick - last_sens_tick - 1ULL) : 0ULL;
            float decay_dt[U_DIM];
            if (dt_quiet == 0ULL) {
              for (int uk = 0; uk < U_DIM; ++uk) decay_dt[uk] = 1.0f;
            } else if (dt_quiet >= 20ULL) {
              for (int uk = 0; uk < U_DIM; ++uk) decay_dt[uk] = 0.0f;
            } else {
              for (int uk = 0; uk < U_DIM; ++uk) decay_dt[uk] = std::pow(1.0f - lk_eq[uk], float(dt_quiet));
            }
            const int surf_vec_end = N_BND + ((std::max(0, n_surf_end - N_BND)) & ~15);
            soma_evals = std::max(0, n_surf_end - N_BND);

            #pragma omp parallel if (n_surf_end - N_BND >= 2048)
            {
              int tid = omp_get_thread_num();
              auto &loc_pv = tls_pv_cand[size_t(tid)];
              auto &loc_3b = tls_3b[size_t(tid)];
#if defined(__AVX512F__)
              const __m512 v_one  = _mm512_set1_ps(1.0f);
              const __m512 v_zero = _mm512_setzero_ps();
              const __m512 v_m5   = _mm512_set1_ps(-5.0f);
              const __m512 v_p5   = _mm512_set1_ps(5.0f);
              const __m512 v_pvb  = _mm512_set1_ps(pv_base);
              __m512 v_ueq[U_DIM], v_dec[U_DIM];
              for (int uk = 0; uk < U_DIM; ++uk) {
                v_ueq[uk] = _mm512_set1_ps(u_eq[uk]);
                v_dec[uk] = _mm512_set1_ps(decay_dt[uk]);
              }
              alignas(64) float b_un[16], b_th[16], b_rd[16], b_cd[16], b_mg[16];

              #pragma omp for schedule(static)
              for (int i = N_BND; i < surf_vec_end; i += 16) {
                __m512 u_old[U_DIM];
                bool blk_sleep = (dt_quiet > 0ULL && !block_awake_flag[(i - N_BND) >> 6]);
                if (blk_sleep && dt_quiet >= 20ULL) {
                  for (int uk = 0; uk < U_DIM; ++uk) u_old[uk] = v_ueq[uk];
                } else {
                  for (int uk = 0; uk < U_DIM; ++uk) u_old[uk] = _mm512_loadu_ps(&u[uk][i]);
                  if (blk_sleep) {
                    for (int uk = 0; uk < U_DIM; ++uk)
                      u_old[uk] = _mm512_fmadd_ps(v_dec[uk], _mm512_sub_ps(u_old[uk], v_ueq[uk]), v_ueq[uk]);
                  }
                }
                __m512 cc_v = _mm512_loadu_ps(&cur_cc[i]);
                if (_mm512_cmp_ps_mask(cc_v, v_zero, _CMP_NEQ_OQ)) _mm512_storeu_ps(&cur_cc[i], v_zero);
                __m512 cur_v = cc_v;
                for (int k = 0; k < n_bnd_spk; ++k) {
                  const int8_t *wj = &sens_w_q[size_t(bnd_spk[k]) * size_t(N_total) + size_t(i)];
                  __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wj));
                  __m512  wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w8));
                  cur_v = _mm512_fmadd_ps(wf, _mm512_set1_ps(bnd_hp_q[k]), cur_v);
                }
                _mm512_storeu_ps(&cur[i], cur_v);

                __m512 hp_v = _mm512_loadu_ps(&h_prev[i]);
                __m512 rt_v = _mm512_loadu_ps(&rate[i]);
                __m512 leak[U_DIM], drv[U_DIM], th, namp, rdec, dn, cdec;
                dna.eval_vertex_16cort_avx512(u_old, cur_v, hp_v, rt_v, 0.0f, 0.0f,
                                              leak, drv, th, namp, rdec, dn, cdec);
                __m512 eps = fast_normal512_from_idx(birth_seed, i, tick + 1ULL);
                __m512 rhs = _mm512_add_ps(cur_v, _mm512_fmadd_ps(namp, eps, drv[0]));
                __m512 un  = _mm512_fmadd_ps(_mm512_sub_ps(v_one, leak[0]), u_old[0], rhs);
                un = _mm512_min_ps(v_p5, _mm512_max_ps(v_m5, un));
                _mm512_storeu_ps(&u[0][i], un);
                for (int uk = 1; uk < U_DIM; ++uk) {
                  __m512 unk = _mm512_fmadd_ps(_mm512_sub_ps(v_one, leak[uk]), u_old[uk], drv[uk]);
                  unk = _mm512_min_ps(v_p5, _mm512_max_ps(v_m5, unk));
                  _mm512_storeu_ps(&u[uk][i], unk);
                }
                _mm512_storeu_ps(&dend[i], dn);
                __m128i ef = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&elig_nz_flag[i]));
                if (!_mm_testz_si128(ef, ef)) _mm512_storeu_ps(&ca_dec[i], cdec);

                __m512 margin  = _mm512_sub_ps(un, th);
                __mmask16 m_pv = _mm512_cmp_ps_mask(margin, v_pvb, _CMP_GT_OQ);
                __m512 ep_old  = _mm512_loadu_ps(&elig_post[i]);
                __mmask16 m_ep = _mm512_cmp_ps_mask(ep_old, v_zero, _CMP_NEQ_OQ);
                __mmask16 m_rt = _mm512_cmp_ps_mask(rt_v, v_zero, _CMP_NEQ_OQ);
                __mmask16 m_3b = m_pv | m_ep | m_rt;
                if (m_3b) {
                  _mm512_store_ps(b_un, un);
                  _mm512_store_ps(b_th, th);
                  _mm512_store_ps(b_rd, rdec);
                  _mm512_store_ps(b_cd, cdec);
                  if (m_pv) {
                    _mm512_store_ps(b_mg, margin);
                    uint32_t pb = uint32_t(m_pv);
                    while (pb) { int b = __builtin_ctz(pb); pb &= (pb - 1U); loc_pv.push_back(b_mg[b]); }
                  }
                  uint32_t cb = uint32_t(m_3b);
                  while (cb) { int b = __builtin_ctz(cb); cb &= (cb - 1U); loc_3b.push_back({i + b, b_un[b], b_th[b], b_rd[b], b_cd[b]}); }
                }
              }
#else
              #pragma omp for schedule(static)
              for (int i = N_BND; i < surf_vec_end; ++i) {
                if (dt_quiet > 0ULL && !block_awake_flag[(i - N_BND) >> 6]) {
                  for (int uk = 0; uk < U_DIM; ++uk) u[uk][i] = u_eq[uk] + decay_dt[uk] * (u[uk][i] - u_eq[uk]);
                }
                float ci = cur_cc[i]; cur_cc[i] = 0.0f;
                for (int k = 0; k < n_bnd_spk; ++k)
                  ci += float(sens_w_q[size_t(bnd_spk[k]) * size_t(N_total) + size_t(i)]) * bnd_hp_q[k];
                cur[i] = ci;
                float u_vec[U_DIM], leak[U_DIM], drv[U_DIM];
                for (int uk = 0; uk < U_DIM; ++uk) u_vec[uk] = u[uk][i];
                float th, namp, rdec, tr, dn, cdec;
                dna.eval_vertex_exact(u_vec, ci, 0.0f, h_prev[i], rate[i], 0.0f, 0.0f,
                                      leak, drv, th, namp, rdec, tr, dn, cdec);
                float eps = hash_normal(node_uid(i), tick + 1ULL);
                float un = clampf(std::fma(1.0f - leak[0], u_vec[0], ci + std::fma(namp, eps, drv[0])), -5.0f, 5.0f);
                u[0][i] = un;
                for (int uk = 1; uk < U_DIM; ++uk) u[uk][i] = clampf(std::fma(1.0f - leak[uk], u_vec[uk], drv[uk]), -5.0f, 5.0f);
                dend[i] = dn;
                if (elig_nz_flag[i]) ca_dec[i] = cdec;
                float margin = un - th;
                if (margin > pv_base) loc_pv.push_back(margin);
                if (margin > pv_base || elig_post[i] != 0.0f || rate[i] != 0.0f) loc_3b.push_back({i, un, th, rdec, cdec});
              }
#endif
            }
            for (int i = surf_vec_end; i < n_surf_end; ++i) {
              if (dt_quiet > 0ULL && !block_awake_flag[(i - N_BND) >> 6]) {
                for (int uk = 0; uk < U_DIM; ++uk) u[uk][i] = u_eq[uk] + decay_dt[uk] * (u[uk][i] - u_eq[uk]);
              }
              float ci = cur_cc[i]; cur_cc[i] = 0.0f;
              for (int k = 0; k < n_bnd_spk; ++k)
                ci += float(sens_w_q[size_t(bnd_spk[k]) * size_t(N_total) + size_t(i)]) * bnd_hp_q[k];
              cur[i] = ci;
              float u_vec[U_DIM], leak[U_DIM], drv[U_DIM];
              for (int uk = 0; uk < U_DIM; ++uk) u_vec[uk] = u[uk][i];
              float th, namp, rdec, tr, dn, cdec;
              dna.eval_vertex_exact(u_vec, ci, 0.0f, h_prev[i], rate[i], 0.0f, 0.0f,
                                    leak, drv, th, namp, rdec, tr, dn, cdec);
              float eps = hash_normal(node_uid(i), tick + 1ULL);
              float un = clampf(std::fma(1.0f - leak[0], u_vec[0], ci + std::fma(namp, eps, drv[0])), -5.0f, 5.0f);
              u[0][i] = un;
              for (int uk = 1; uk < U_DIM; ++uk) u[uk][i] = clampf(std::fma(1.0f - leak[uk], u_vec[uk], drv[uk]), -5.0f, 5.0f);
              dend[i] = dn;
              if (elig_nz_flag[i]) ca_dec[i] = cdec;
              float margin = un - th;
              if (margin > pv_base) tls_pv_cand[0].push_back(margin);
              if (margin > pv_base || elig_post[i] != 0.0f || rate[i] != 0.0f) tls_3b[0].push_back({i, un, th, rdec, cdec});
            }
            // Evaluate awake deep 64-neuron blocks AND any deep blocks with learned nonzero sens_w_q!
            lazy_deep_blks.reserve(active_block_list.size() + deep_sens_blocks.size());
            for (int blk : active_block_list) {
              if (blk >= n_surf_blocks) lazy_deep_blks.push_back(blk);
            }
            for (int blk : deep_sens_blocks) {
              if (blk >= n_surf_blocks && !block_awake_flag[blk]) lazy_deep_blks.push_back(blk);
            }
            if (!lazy_deep_blks.empty()) {
              int n_db = int(lazy_deep_blks.size());
              block_keep_buf.resize(size_t(n_db));
              soma_evals += (long long)n_db * TILE_SZ;
              eval_block_list_avx512(lazy_deep_blks.data(), n_db, block_keep_buf.data(), true);
            }
            last_sens_tick = tick;
            has_seen_sens = true;
          }
        }
      }

      if (!ran_lazy) {
        // ====================================================================
        // Standard O(N) 16-Core AVX-512 Cortical Pass 3a (v50 / v52 / v53 / v61 lazy=false)
        // ====================================================================
        info.is_case_a_tick = (n_bnd_spk == 0) ? 1 : 0;
        soma_evals = n_cort;
        #pragma omp parallel if (n_cort >= 2048)
        {
          int tid = omp_get_thread_num();
          auto &loc_pv = tls_pv_cand[size_t(tid)];
          auto &loc_3b = tls_3b[size_t(tid)];
#if defined(__AVX512F__)
          const __m512 v_one   = _mm512_set1_ps(1.0f);
          const __m512 v_zero  = _mm512_setzero_ps();
          const __m512 v_sign  = _mm512_set1_ps(-0.0f);
          const __m512 v_m5    = _mm512_set1_ps(-5.0f);
          const __m512 v_p5    = _mm512_set1_ps(5.0f);
          const __m512 v_pvb   = _mm512_set1_ps(pv_base);
          alignas(64) float b_un[16], b_th[16], b_rd[16], b_cd[16], b_mg[16];

          #pragma omp for schedule(static)
          for (int i = N_BND; i < n_vec_end; i += 16) {
            __m512 u_old[U_DIM];
            for (int uk = 0; uk < U_DIM; ++uk) u_old[uk] = _mm512_loadu_ps(&u[uk][i]);
            __m512 cc_v = _mm512_loadu_ps(&cur_cc[i]);
            if (_mm512_cmp_ps_mask(cc_v, v_zero, _CMP_NEQ_OQ)) {
              _mm512_storeu_ps(&cur_cc[i], v_zero);
            }
            __m512 cur_v = cc_v;
            for (int k = 0; k < n_bnd_spk; ++k) {
              const int8_t *wj = &sens_w_q[size_t(bnd_spk[k]) * size_t(N_total) + size_t(i)];
              __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wj));
              __m512  wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w8));
              cur_v = _mm512_fmadd_ps(wf, _mm512_set1_ps(bnd_hp_q[k]), cur_v);
            }
            _mm512_storeu_ps(&cur[i], cur_v);

            __m512 hp_v = _mm512_loadu_ps(&h_prev[i]);
            __m512 rt_v = _mm512_loadu_ps(&rate[i]);
            __m512 leak[U_DIM], drv[U_DIM], th, namp, rdec, dn, cdec;
            dna.eval_vertex_16cort_avx512(u_old, cur_v, hp_v, rt_v, blood_dE, blood_E,
                                          leak, drv, th, namp, rdec, dn, cdec);
            __m512 eps = fast_normal512_from_idx(birth_seed, i, tick + 1ULL);
            __m512 rhs = _mm512_add_ps(cur_v, _mm512_fmadd_ps(namp, eps, drv[0]));
            __m512 un  = _mm512_fmadd_ps(_mm512_sub_ps(v_one, leak[0]), u_old[0], rhs);
            un = _mm512_min_ps(v_p5, _mm512_max_ps(v_m5, un));
            _mm512_storeu_ps(&u[0][i], un);
            for (int uk = 1; uk < U_DIM; ++uk) {
              __m512 unk = _mm512_fmadd_ps(_mm512_sub_ps(v_one, leak[uk]), u_old[uk], drv[uk]);
              unk = _mm512_min_ps(v_p5, _mm512_max_ps(v_m5, unk));
              _mm512_storeu_ps(&u[uk][i], unk);
            }
            _mm512_storeu_ps(&dend[i], dn);

            __m128i ef = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&elig_nz_flag[i]));
            if (!_mm_testz_si128(ef, ef)) {
              _mm512_storeu_ps(&ca_dec[i], cdec);
            }

            __m512 margin  = _mm512_sub_ps(un, th);
            __mmask16 m_pv = _mm512_cmp_ps_mask(margin, v_pvb, _CMP_GT_OQ);
            __mmask16 m_ca;
            if constexpr (DEPOL_ONLY_CA) {
              m_ca = m_pv;
            } else {
              __m512 abs_mrg = _mm512_sub_ps(_mm512_andnot_ps(v_sign, un), th);
              m_ca = _mm512_cmp_ps_mask(abs_mrg, v_pvb, _CMP_GT_OQ);
            }
            __m512 ep_old  = _mm512_loadu_ps(&elig_post[i]);
            __mmask16 m_ep = _mm512_cmp_ps_mask(ep_old, v_zero, _CMP_NEQ_OQ);
            __mmask16 m_rt = _mm512_cmp_ps_mask(rt_v, v_zero, _CMP_NEQ_OQ);
            __mmask16 m_3b = m_ca | m_ep | m_rt;

            if (m_3b) {
              _mm512_store_ps(b_un, un);
              _mm512_store_ps(b_th, th);
              _mm512_store_ps(b_rd, rdec);
              _mm512_store_ps(b_cd, cdec);
              if (m_pv) {
                _mm512_store_ps(b_mg, margin);
                uint32_t pb = uint32_t(m_pv);
                while (pb) { int b = __builtin_ctz(pb); pb &= (pb - 1U); loc_pv.push_back(b_mg[b]); }
              }
              uint32_t cb = uint32_t(m_3b);
              while (cb) { int b = __builtin_ctz(cb); cb &= (cb - 1U); loc_3b.push_back({i + b, b_un[b], b_th[b], b_rd[b], b_cd[b]}); }
            }
          }
#else
          #pragma omp for schedule(static)
          for (int i = N_BND; i < n_vec_end; ++i) {
            float ci = cur_cc[i]; cur_cc[i] = 0.0f;
            for (int k = 0; k < n_bnd_spk; ++k)
              ci += float(sens_w_q[size_t(bnd_spk[k]) * size_t(N_total) + size_t(i)]) * bnd_hp_q[k];
            cur[i] = ci;
            float u_vec[U_DIM], leak[U_DIM], drv[U_DIM];
            for (int uk = 0; uk < U_DIM; ++uk) u_vec[uk] = u[uk][i];
            float th, namp, rdec, tr, dn, cdec;
            dna.eval_vertex_exact(u_vec, ci, 0.0f, h_prev[i], rate[i], blood_dE, blood_E,
                                  leak, drv, th, namp, rdec, tr, dn, cdec);
            float eps = hash_normal(node_uid(i), tick + 1ULL);
            float un = clampf(std::fma(1.0f - leak[0], u_vec[0], ci + std::fma(namp, eps, drv[0])), -5.0f, 5.0f);
            u[0][i] = un;
            for (int uk = 1; uk < U_DIM; ++uk) u[uk][i] = clampf(std::fma(1.0f - leak[uk], u_vec[uk], drv[uk]), -5.0f, 5.0f);
            dend[i] = dn;
            if (elig_nz_flag[i]) ca_dec[i] = cdec;
            float margin = un - th;
            if (margin > pv_base) loc_pv.push_back(margin);
            bool ca_hit = DEPOL_ONLY_CA ? (margin > pv_base) : (absf(un) - th > pv_base);
            if (ca_hit || elig_post[i] != 0.0f || rate[i] != 0.0f) loc_3b.push_back({i, un, th, rdec, cdec});
          }
#endif
        }

        for (int i = n_vec_end; i < N_total; ++i) {
          float ci = cur_cc[i]; cur_cc[i] = 0.0f;
          for (int k = 0; k < n_bnd_spk; ++k)
            ci += float(sens_w_q[size_t(bnd_spk[k]) * size_t(N_total) + size_t(i)]) * bnd_hp_q[k];
          cur[i] = ci;
          float u_vec[U_DIM], leak[U_DIM], drv[U_DIM];
          for (int uk = 0; uk < U_DIM; ++uk) u_vec[uk] = u[uk][i];
          float th, namp, rdec, tr, dn, cdec;
          dna.eval_vertex_exact(u_vec, ci, 0.0f, h_prev[i], rate[i], blood_dE, blood_E,
                                leak, drv, th, namp, rdec, tr, dn, cdec);
          float eps = hash_normal(node_uid(i), tick + 1ULL);
          float un = clampf(std::fma(1.0f - leak[0], u_vec[0], ci + std::fma(namp, eps, drv[0])), -5.0f, 5.0f);
          u[0][i] = un;
          for (int uk = 1; uk < U_DIM; ++uk) u[uk][i] = clampf(std::fma(1.0f - leak[uk], u_vec[uk], drv[uk]), -5.0f, 5.0f);
          dend[i] = dn;
          if (elig_nz_flag[i]) ca_dec[i] = cdec;
          float margin = un - th;
          if (margin > pv_base) tls_pv_cand[0].push_back(margin);
          bool ca_hit = DEPOL_ONLY_CA ? (margin > pv_base) : (absf(un) - th > pv_base);
          if (ca_hit || elig_post[i] != 0.0f || rate[i] != 0.0f) tls_3b[0].push_back({i, un, th, rdec, cdec});
        }
      }

      // Exact 14-step same-tick biophysical GABA shunting equilibrium: g_t = pv_base + pv_alpha * K(g_t)
      size_t n_pv_tot = 0;
      for (int t = 0; t < n_threads; ++t) n_pv_tot += tls_pv_cand[size_t(t)].size();
      float g_lo = pv_base;
      float g_hi = (n_pv_tot > 0 && pv_base < 5.0f) ? 5.0f : pv_base;
      if (n_pv_tot > 0 && pv_base < 5.0f) {
        for (int it = 0; it < 14; ++it) {
          float g_mid = (g_lo + g_hi) * 0.5f;
          int k_mid = 0;
          #pragma omp parallel for reduction(+:k_mid) schedule(static) if (n_pv_tot >= 8192)
          for (int t = 0; t < n_threads; ++t) {
            const auto &vec = tls_pv_cand[size_t(t)];
            int loc_k = 0;
            for (float mv : vec) loc_k += int(mv > g_mid);
            k_mid += loc_k;
          }
          if (std::fma(pv_alpha, float(k_mid), pv_base) > g_mid) g_lo = g_mid;
          else g_hi = g_mid;
        }
      }
      g_inh = g_hi;

      // Pass 3b: O(active) equilibrated firing + Inverse-Mills' gain + spine-Ca + rate
      const float cort_gain = 1.0f + g_inh;
      size_t n_3b_tot = 0;
      for (int t = 0; t < n_threads; ++t) n_3b_tot += tls_3b[size_t(t)].size();

      #pragma omp parallel for reduction(+:spike_sum,n_hid_fire,n_deep_fire,n_elig_post,n_deep_ep) schedule(static) if (n_3b_tot >= 4096)
      for (int t = 0; t < n_threads; ++t) {
        const auto &cands = tls_3b[size_t(t)];
        auto &loc_spk  = tls_spk_cort[size_t(t)];
        auto &loc_post = tls_post_cort[size_t(t)];
        for (const auto &c : cands) {
          int ii = c.idx;
          float th_eff = c.th + g_inh;
          float hn = (c.un > th_eff) ? fast_tanhf_c((c.un - th_eff) * cort_gain) : 0.0f;
          float ep;
          if constexpr (DEPOL_ONLY_CA) {
            float un_ex = c.un - th_eff;
            float post_ca = (un_ex > 0.0f) ? fast_tanhf_c(un_ex) : 0.0f;
            ep = clampf(std::fma(c.cdec, elig_post[ii], post_ca), 0.0f, Tr::ELIG_CAP_VAL);
            if (ep < spine_ca_cutoff) ep = 0.0f;
          } else {
            float un_ex = absf(c.un) - th_eff;
            float post_ca = (un_ex > 0.0f) ? copysignf_c(fast_tanhf_c(un_ex), c.un) : 0.0f;
            ep = clampf(std::fma(c.cdec, elig_post[ii], post_ca), -Tr::ELIG_CAP_VAL, Tr::ELIG_CAP_VAL);
            if (absf(ep) < spine_ca_cutoff) ep = 0.0f;
          }
          elig_post[ii] = ep;
          rate[ii] = std::fma(c.rdec, rate[ii], (1.0f - c.rdec) * hn);
          if (hn != 0.0f) {
            h[ii] = hn;
            ca_dec[ii] = c.cdec;
            spike_sum += double(absf(hn));
            n_hid_fire++;
            loc_spk.push_back(ii);
            if (!sens_rec[ii]) n_deep_fire++;
          }
          if (ep != 0.0f) {
            n_elig_post++;
            if (!sens_rec[ii]) n_deep_ep++;
            loc_post.push_back(ii);
          }
        }
      }

      // Lazy-soma 64-neuron block wakeup & O(n_blks) compaction (MODE_V61 lazy_soma_on == true)
      if constexpr (IS_INTERO) {
        if (lazy_soma_on) {
          if (info.is_case_a_tick) {
            // Compact relaxed blocks from Case A (block_keep_buf computed in-register during AVX-512 pass!)
            size_t wp = 0;
            for (size_t k = 0; k < active_block_list.size(); ++k) {
              int blk = active_block_list[k];
              if (block_keep_buf[k]) {
                active_block_list[wp++] = blk;
              } else {
                block_awake_flag[blk] = 0;
              }
            }
            active_block_list.resize(wp);
          } else {
            // Case B: drop relaxed deep blocks, wake newly-driven deep_sens blocks, & clear stale superficial flags
            for (size_t k = 0; k < lazy_deep_blks.size(); ++k) {
              int blk = lazy_deep_blks[k];
              if (!block_keep_buf[k]) {
                block_awake_flag[blk] = 0;
              } else if (!block_awake_flag[blk]) {
                block_awake_flag[blk] = 1;
                active_block_list.push_back(blk);
              }
            }
            size_t wp = 0;
            for (size_t k = 0; k < active_block_list.size(); ++k) {
              int blk = active_block_list[k];
              if (blk < n_surf_blocks) {
                block_awake_flag[blk] = 0;
              } else if (block_awake_flag[blk]) {
                active_block_list[wp++] = blk;
              }
            }
            active_block_list.resize(wp);
          }
          // Ensure any block containing an active firing / elig_post / rate neuron stays awake for quiet ticks
          for (int t = 0; t < n_threads; ++t) {
            for (const auto &c : tls_3b[size_t(t)]) {
              int ii = c.idx;
              if (h[ii] != 0.0f || elig_post[ii] != 0.0f || rate[ii] >= INV_Q) {
                int blk = (ii - N_BND) >> 6;
                if (blk >= 0 && blk < n_cort_blocks && !block_awake_flag[blk]) {
                  block_awake_flag[blk] = 1;
                  active_block_list.push_back(blk);
                }
              }
            }
          }
        }
      }
    } else {
      // ======================================================================
      // Legacy MODE_V16 Clean Anchor: Single-pass cortical update + PV+ log-PID
      // ======================================================================
      info.is_case_a_tick = (n_bnd_spk == 0) ? 1 : 0;
      soma_evals = n_cort;
      const float pv_k_star = dna.legacy_pv_k_star();
      const float pv_eta    = dna.legacy_pv_eta();
      const float cort_gain = 1.0f + g_inh;

      #pragma omp parallel reduction(+:spike_sum,n_hid_fire,n_deep_fire,n_elig_post,n_deep_ep) if (n_cort >= 2048)
      {
        int tid = omp_get_thread_num();
        auto &loc_post = tls_post_cort[size_t(tid)];
        auto &loc_spk  = tls_spk_cort[size_t(tid)];
#if defined(__AVX512F__)
        const __m512 v_one   = _mm512_set1_ps(1.0f);
        const __m512 v_zero  = _mm512_setzero_ps();
        const __m512 v_m5    = _mm512_set1_ps(-5.0f);
        const __m512 v_p5    = _mm512_set1_ps(5.0f);
        const __m512 v_ginh  = _mm512_set1_ps(g_inh);
        const __m512 v_gain  = _mm512_set1_ps(cort_gain);
        const __m512 v_m2    = _mm512_set1_ps(-2.0f);
        const __m512 v_epmx  = _mm512_set1_ps(Tr::ELIG_CAP_VAL);
        const __m512 v_cacut = _mm512_set1_ps(spine_ca_cutoff);

        #pragma omp for schedule(static)
        for (int i = N_BND; i < n_vec_end; i += 16) {
          __m512 u_old[U_DIM];
          for (int uk = 0; uk < U_DIM; ++uk) u_old[uk] = _mm512_loadu_ps(&u[uk][i]);
          __m512 cc_v = _mm512_loadu_ps(&cur_cc[i]);
          if (_mm512_cmp_ps_mask(cc_v, v_zero, _CMP_NEQ_OQ)) _mm512_storeu_ps(&cur_cc[i], v_zero);
          __m512 cur_v = cc_v;
          for (int k = 0; k < n_bnd_spk; ++k) {
            const int8_t *wj = &sens_w_q[size_t(bnd_spk[k]) * size_t(N_total) + size_t(i)];
            __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wj));
            __m512  wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w8));
            cur_v = _mm512_fmadd_ps(wf, _mm512_set1_ps(bnd_hp_q[k]), cur_v);
          }
          _mm512_storeu_ps(&cur[i], cur_v);

          __m512 hp_v = _mm512_loadu_ps(&h_prev[i]);
          __m512 rt_v = _mm512_loadu_ps(&rate[i]);
          __m512 leak[U_DIM], drv[U_DIM], th, namp, rdec, dn, cdec;
          dna.eval_vertex_16cort_avx512(u_old, cur_v, hp_v, rt_v, blood_dE, blood_E,
                                        leak, drv, th, namp, rdec, dn, cdec);
          __m512 eps = fast_normal512_from_idx(birth_seed, i, tick + 1ULL);
          __m512 rhs = _mm512_add_ps(cur_v, _mm512_fmadd_ps(namp, eps, drv[0]));
          __m512 un  = _mm512_fmadd_ps(_mm512_sub_ps(v_one, leak[0]), u_old[0], rhs);
          un = _mm512_min_ps(v_p5, _mm512_max_ps(v_m5, un));
          _mm512_storeu_ps(&u[0][i], un);

          __m512 th_eff = _mm512_add_ps(th, v_ginh);
          __mmask16 m_fire = _mm512_cmp_ps_mask(un, th_eff, _CMP_GT_OQ);
          __m512 hn = v_zero;
          if (m_fire) {
            __m512 hn_all = fast_tanh512_ps(_mm512_mul_ps(_mm512_sub_ps(un, th_eff), v_gain));
            hn = _mm512_maskz_mov_ps(m_fire, hn_all);
            _mm512_storeu_ps(&h[i], hn);
            uint32_t fb = uint32_t(m_fire);
            n_hid_fire += __builtin_popcount(fb);
            while (fb) {
              int b = __builtin_ctz(fb); fb &= (fb - 1U);
              int ii = i + b;
              loc_spk.push_back(ii);
              if (!sens_rec[ii]) n_deep_fire++;
            }
            spike_sum += double(_mm512_reduce_add_ps(hn));
          }

          __m512 leg_ca_th = _mm512_mul_ps(th_eff, fast_sig512_ps(_mm512_mul_ps(v_m2, dn)));
          __m512 post_ca = v_zero;
          __mmask16 m_ca = _mm512_cmp_ps_mask(un, leg_ca_th, _CMP_GT_OQ);
          if (m_ca) post_ca = _mm512_maskz_mov_ps(m_ca, fast_tanh512_ps(_mm512_sub_ps(un, leg_ca_th)));

          __m512 ep_old = _mm512_loadu_ps(&elig_post[i]);
          __m512 ep = _mm512_fmadd_ps(cdec, ep_old, post_ca);
          ep = _mm512_min_ps(v_epmx, _mm512_max_ps(v_zero, ep));
          __mmask16 m_ep = _mm512_cmp_ps_mask(ep, v_cacut, _CMP_GE_OQ);
          ep = _mm512_maskz_mov_ps(m_ep, ep);
          if (m_ep || _mm512_cmp_ps_mask(ep_old, v_zero, _CMP_NEQ_OQ)) _mm512_storeu_ps(&elig_post[i], ep);
          __m128i ef = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&elig_nz_flag[i]));
          if (m_fire || !_mm_testz_si128(ef, ef)) _mm512_storeu_ps(&ca_dec[i], cdec);
          if (m_fire || _mm512_cmp_ps_mask(rt_v, v_zero, _CMP_NEQ_OQ))
            _mm512_storeu_ps(&rate[i], _mm512_fmadd_ps(rdec, rt_v, _mm512_mul_ps(_mm512_sub_ps(v_one, rdec), hn)));
          _mm512_storeu_ps(&dend[i], dn);
          if (m_ep) {
            uint32_t bits = uint32_t(m_ep);
            while (bits) {
              int b = __builtin_ctz(bits); bits &= (bits - 1U);
              int ii = i + b;
              n_elig_post++;
              if (!sens_rec[ii]) n_deep_ep++;
              loc_post.push_back(ii);
            }
          }
        }
#else
        #pragma omp for schedule(static)
        for (int i = N_BND; i < n_vec_end; ++i) {
          float ci = cur_cc[i]; cur_cc[i] = 0.0f;
          for (int k = 0; k < n_bnd_spk; ++k)
            ci += float(sens_w_q[size_t(bnd_spk[k]) * size_t(N_total) + size_t(i)]) * bnd_hp_q[k];
          cur[i] = ci;
          float u_vec[U_DIM], leak[U_DIM], drv[U_DIM];
          for (int uk = 0; uk < U_DIM; ++uk) u_vec[uk] = u[uk][i];
          float th, namp, rdec, tr, dn, cdec;
          dna.eval_vertex_exact(u_vec, ci, 0.0f, h_prev[i], rate[i], blood_dE, blood_E,
                                leak, drv, th, namp, rdec, tr, dn, cdec);
          float eps = hash_normal(node_uid(i), tick + 1ULL);
          float un = clampf(std::fma(1.0f - leak[0], u_vec[0], ci + std::fma(namp, eps, drv[0])), -5.0f, 5.0f);
          u[0][i] = un;
          float th_eff = th + g_inh;
          float hn = (un > th_eff) ? tanhf_c((un - th_eff) * cort_gain) : 0.0f;
          float leg_ca_th = th_eff * sigf_c(-2.0f * dn);
          float post_ca = (un > leg_ca_th) ? tanhf_c(un - leg_ca_th) : 0.0f;
          float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, Tr::ELIG_CAP_VAL);
          if (ep < spine_ca_cutoff) ep = 0.0f;
          h[i] = hn; elig_post[i] = ep; ca_dec[i] = cdec;
          rate[i] = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
          dend[i] = dn;
          if (hn != 0.0f) { spike_sum += double(absf(hn)); n_hid_fire++; loc_spk.push_back(i); if (!sens_rec[i]) n_deep_fire++; }
          if (ep != 0.0f) { n_elig_post++; if (!sens_rec[i]) n_deep_ep++; loc_post.push_back(i); }
        }
#endif
      }

      for (int i = n_vec_end; i < N_total; ++i) {
        float ci = cur_cc[i]; cur_cc[i] = 0.0f;
        for (int k = 0; k < n_bnd_spk; ++k)
          ci += float(sens_w_q[size_t(bnd_spk[k]) * size_t(N_total) + size_t(i)]) * bnd_hp_q[k];
        cur[i] = ci;
        float u_vec[U_DIM], leak[U_DIM], drv[U_DIM];
        for (int uk = 0; uk < U_DIM; ++uk) u_vec[uk] = u[uk][i];
        float th, namp, rdec, tr, dn, cdec;
        dna.eval_vertex_exact(u_vec, ci, 0.0f, h_prev[i], rate[i], blood_dE, blood_E,
                              leak, drv, th, namp, rdec, tr, dn, cdec);
        float eps = hash_normal(node_uid(i), tick + 1ULL);
        float un = clampf(std::fma(1.0f - leak[0], u_vec[0], ci + std::fma(namp, eps, drv[0])), -5.0f, 5.0f);
        u[0][i] = un;
        float th_eff = th + g_inh;
        float hn = (un > th_eff) ? tanhf_c((un - th_eff) * cort_gain) : 0.0f;
        float leg_ca_th = th_eff * sigf_c(-2.0f * dn);
        float post_ca = (un > leg_ca_th) ? tanhf_c(un - leg_ca_th) : 0.0f;
        float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, Tr::ELIG_CAP_VAL);
        if (ep < spine_ca_cutoff) ep = 0.0f;
        h[i] = hn; elig_post[i] = ep; ca_dec[i] = cdec;
        rate[i] = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
        dend[i] = dn;
        if (hn != 0.0f) { spike_sum += double(absf(hn)); n_hid_fire++; tls_spk_cort[0].push_back(i); if (!sens_rec[i]) n_deep_fire++; }
        if (ep != 0.0f) { n_elig_post++; if (!sens_rec[i]) n_deep_ep++; tls_post_cort[0].push_back(i); }
      }

      if (e_pre > 0.0f) {
        float dg = clampf(pv_eta * std::log((float(n_hid_fire) + 0.25f * pv_k_star) / (1.25f * pv_k_star)), -0.02f, 0.35f);
        g_inh = clampf(g_inh + dg, 0.0f, 8.0f);
      }
    }

    for (int t = 0; t < n_threads; ++t) {
      curr_spk_idx.insert(curr_spk_idx.end(), tls_spk_cort[size_t(t)].begin(), tls_spk_cort[size_t(t)].end());
      post_elig_cort_idx.insert(post_elig_cort_idx.end(), tls_post_cort[size_t(t)].begin(), tls_post_cort[size_t(t)].end());
    }
    std::sort(post_elig_cort_idx.begin(), post_elig_cort_idx.end());
    post_elig_all_idx.insert(post_elig_all_idx.end(), post_elig_cort_idx.begin(), post_elig_cort_idx.end());

    info.n_hid_firing     = n_hid_fire;
    info.n_deep_firing    = n_deep_fire;
    info.n_elig_post      = n_elig_post;
    info.n_deep_elig_post = n_deep_ep;
    info.soma_evals       = soma_evals;

    // 3.5. Full-Page Mathematical-Zero GC Dynamic Sparse Contact (spike-gated)
    long long gc_dyn = 0, gc_tile = 0, cc_chk = 0, cc_conn = 0;
    if (plasticity_on && !post_elig_cort_idx.empty()) {
      const int n_pc = int(post_elig_cort_idx.size());
      const bool do_probe = ((tick & 15ULL) == 0ULL);
      for (int jj : elig_pre_idx) {
        if (jj < N_BND || elig[jj] < spine_ca_cutoff) continue;
        PageT &pg = pages[jj];
        const auto *st_ptr = get_row_state_const(jj);
        if (do_probe) {
          int lim_p = std::min(n_pc, 16);
          for (int q = 0; q < lim_p; ++q) {
            int ii = post_elig_cort_idx[q];
            if (ii == jj) continue;
            cc_chk++;
            if (page_contains_target(pg, uint32_t(ii))) cc_conn++;
          }
        }
        bool axon_fired = (h[jj] > 0.0f || h_prev[jj] > 0.0f);
        if (gc_dynamic_on && axon_fired && b_turn_per_axon > 0) {
          int made = 0;
          uint64_t rng_z = mix64(node_uid(jj) ^ ((tick + 1ULL) * 0x9e3779b97f4a7c15ULL));
          int tries = std::min(n_pc, b_turn_per_axon * 3);
          for (int tr_i = 0; tr_i < tries && made < b_turn_per_axon; ++tr_i) {
            rng_z = mix64(rng_z + 0x9e3779b97f4a7c15ULL);
            int ii = post_elig_cort_idx[int(rng_z % uint64_t(n_pc))];
            if (ii == jj || page_contains_target(pg, uint32_t(ii))) continue;
            int slot_d = -1;
            int start = int(pg.dyn_cursor);
            for (int probe = 0; probe < DYN_CAP; ++probe) {
              int s = (start + probe) % DYN_CAP;
              if (pg.dyn_target[s] == UNWIRED_ID) { slot_d = s; break; }
              if (pg.dyn_w_q[s] == 0 && !slot_has_live_state(st_ptr, SLOT_DYN_OFF + s)) {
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
            int free_m = -1;
            for (int m = 0; m < TILE_CNT; ++m) {
              if (tile_is_mathematical_zero(pg, st_ptr, m)) { free_m = m; break; }
            }
            if (free_m >= 0) {
              uint32_t aligned_base = uint32_t(N_BND + ((ii - N_BND) / TILE_SZ) * TILE_SZ);
              pg.tile_base[free_m] = aligned_base;
              std::memset(&pg.tile_w_q[free_m * TILE_SZ], 0, TILE_SZ);
              made++; gc_tile++;
            } else {
              break;
            }
          }
        }
      }
    }
    info.gc_dyn_assigns     = gc_dyn;
    info.gc_tile_assigns    = gc_tile;
    info.cc_pairs_checked   = cc_chk;
    info.cc_pairs_connected = cc_conn;

    // 4. Online L_phi Plasticity (16-Core AVX-512; single-pass -50% FLOPs for v53/v61!)
    long long edges_eval = 0;
    if (plasticity_on) {
      const float mup_dw_scale = 1.0f / std::sqrt(e_elig_pre + 1.0f);
      const float s1_idle_dec  = dna.s1_dec_idle();
      work_rows_buf.clear();
      int ep_mark = ++mark_epoch;
      if (ep_mark > 1000000000) { std::fill(row_touch_mark.begin(), row_touch_mark.end(), 0); ep_mark = mark_epoch = 1; }
      for (int jj : elig_pre_idx) { if (jj < N_BND) { row_touch_mark[jj] = ep_mark; work_rows_buf.push_back(jj); } }
      for (int jj : elig_pre_idx) { if (jj >= N_BND) { row_touch_mark[jj] = ep_mark; work_rows_buf.push_back(jj); } }
      for (int jj : s1_active_rows) {
        if (s1_row_flag[jj] && row_touch_mark[jj] != ep_mark) { row_touch_mark[jj] = ep_mark; work_rows_buf.push_back(jj); }
      }
      for (int jj : work_rows_buf) {
        if (jj >= N_BND) ensure_row_state(jj);
      }

      const int n_work = int(work_rows_buf.size());
      const int n_post_all = int(post_elig_all_idx.size());
      if (int(thread_next_st.size()) < n_threads) thread_next_st.resize(size_t(n_threads));
      if (int(thread_next_s1.size()) < n_threads) thread_next_s1.resize(size_t(n_threads));

#if defined(__AVX512F__)
      __m512 z_blood_chunks[4];
      const int n_hchunks = dna.H_l / 16;
      if constexpr (!SINGLE_PASS_LPHI) {
        if (use_avx512) {
          const __m512 v_bd = _mm512_set1_ps(blood_dE);
          for (int c = 0; c < n_hchunks; ++c)
            z_blood_chunks[c] = _mm512_mul_ps(_mm512_loadu_ps(&dna.l_w1_T[Tr::L_OFF_BLOOD][c * 16]), v_bd);
        }
      }
#endif

      std::vector<int> rem_work_rows;
      rem_work_rows.reserve(size_t(n_work));
      for (int wi = 0; wi < n_work; ++wi) {
        int jj = work_rows_buf[wi];
#if defined(__AVX512F__)
        if (use_avx512 && jj < N_BND && elig[jj] != 0.0f && n_post_all >= 1024) {
          float ej = elig[jj], hp = h_prev[jj];
          int8_t *wj  = &sens_w_q[size_t(jj) * size_t(N_total)];
          int8_t *s2j = HAS_S2 ? &sens_s2_q[size_t(jj) * size_t(N_total)] : nullptr;
          auto &s1r   = sens_s1_rows[jj];
          const float ep_scale_j = fast_tanhf_c(Tr::ELIG_CAP_VAL * ej);
          float z_pre_h[MAX_H];
          for (int hh = 0; hh < dna.H_l; ++hh) {
            const float *wh = &dna.l_w1[hh * Tr::L_IN];
            z_pre_h[hh] = wh[0] * hp + wh[1] * ej + wh[Tr::L_OFF_BLOOD] * blood_dE;
          }
          const int n_chunks = n_threads;
          #pragma omp parallel reduction(+:edges_eval) num_threads(n_chunks)
          {
            int tid = omp_get_thread_num();
            auto &loc_s1 = thread_next_s1[size_t(tid)];
            loc_s1.clear();
            int b_lo = (tid * n_post_all) / n_chunks;
            int b_hi = ((tid + 1) * n_post_all) / n_chunks;
            int col_lo = (tid == 0) ? 0 : post_elig_all_idx[b_lo];
            int col_hi = (tid + 1 == n_chunks) ? N_total : post_elig_all_idx[b_hi];
            auto it_lo = std::lower_bound(s1r.begin(), s1r.end(), col_lo,
                                          [](const S1Entry15 &e, int v) { return e.col < v; });
            auto it_hi = std::lower_bound(it_lo, s1r.end(), col_hi,
                                          [](const S1Entry15 &e, int v) { return e.col < v; });
            size_t a = size_t(it_lo - s1r.begin());
            size_t a_end = size_t(it_hi - s1r.begin());
            int b = b_lo;

            alignas(64) int   bi_idx[16];
            alignas(64) float bi_h[16], bi_ep[16], bi_u[16], bi_cur[16], bi_dn[16];
            alignas(64) float bi_w[16], bi_s1[16], bi_s2[16];
            alignas(64) float bo_w[16], bo_s1[16], bo_s2[16];
            const __m512 v_mup = _mm512_set1_ps(mup_dw_scale);
            const __m512 v_wb  = _mm512_set1_ps(W_BOUND);
            const __m512 v_nwb = _mm512_set1_ps(-W_BOUND);
            const __m512 v_qsc = _mm512_set1_ps(Q_SCALE);
            int cnt = 0;
            bool batch_coact = false;
            auto flush_16 = [&]() {
              if (cnt == 0) return;
              for (int k = cnt; k < 16; ++k)
                bi_h[k] = bi_ep[k] = bi_u[k] = bi_cur[k] = bi_dn[k] = bi_w[k] = bi_s1[k] = bi_s2[k] = 0.0f;
              __m512 w_v = _mm512_load_ps(bi_w), s1_v = _mm512_load_ps(bi_s1);
              __m512 s2_v = HAS_S2 ? _mm512_load_ps(bi_s2) : _mm512_setzero_ps();
              __m512 dw, ds1, ds2, s1_dec_v;
              dna.eval_edge_16post_avx512(
                  z_pre_h, ep_scale_j, batch_coact,
                  _mm512_load_ps(bi_h), _mm512_load_ps(bi_ep), _mm512_load_ps(bi_u),
                  _mm512_load_ps(bi_cur), _mm512_load_ps(bi_dn),
                  w_v, s1_v, s2_v, dw, ds1, ds2, s1_dec_v);
              __m512 wn  = _mm512_min_ps(v_wb, _mm512_max_ps(v_nwb, _mm512_fmadd_ps(v_mup, dw, w_v)));
              __m512 s1n = _mm512_min_ps(v_wb, _mm512_max_ps(v_nwb, _mm512_fmadd_ps(s1_dec_v, s1_v, ds1)));
              __m512 wq  = _mm512_roundscale_ps(_mm512_mul_ps(wn, v_qsc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
              _mm512_store_ps(bo_w, wq); _mm512_store_ps(bo_s1, s1n);
              if constexpr (HAS_S2) {
                __m512 s2n = _mm512_min_ps(v_wb, _mm512_max_ps(v_nwb, _mm512_add_ps(s2_v, ds2)));
                __m512 s2q = _mm512_roundscale_ps(_mm512_mul_ps(s2n, v_qsc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                _mm512_store_ps(bo_s2, s2q);
              }
              for (int k = 0; k < cnt; ++k) {
                int ii = bi_idx[k];
                int iw = int(bo_w[k]); if (iw > 127) iw = 127; else if (iw < -127) iw = -127;
                wj[ii] = int8_t(iw);
                if (iw != 0) mark_deep_sens_block(ii);
                if constexpr (HAS_S2) {
                  int is2 = int(bo_s2[k]); if (is2 > 127) is2 = 127; else if (is2 < -127) is2 = -127;
                  s2j[ii] = int8_t(is2);
                }
                if (absf(bo_s1[k]) >= Tr::S1_CUT_V) loc_s1.push_back({ii, bo_s1[k]});
              }
              edges_eval += cnt; cnt = 0; batch_coact = false;
            };
            while (a < a_end || b < b_hi) {
              int i = -1; float s1_old = 0.0f;
              if (a < a_end && (b >= b_hi || s1r[a].col < post_elig_all_idx[b])) {
                i = s1r[a].col; s1_old = s1r[a].val; a++;
              } else if (a < a_end && b < b_hi && s1r[a].col == post_elig_all_idx[b]) {
                i = s1r[a].col; s1_old = s1r[a].val; a++; b++;
              } else {
                i = post_elig_all_idx[b++]; s1_old = 0.0f;
              }
              if (i == jj || !is_plastic_post(i)) continue;
              bi_idx[cnt] = i;
              float epi = elig_post[i];
              if (epi != 0.0f) batch_coact = true;
              bi_h[cnt] = h[i]; bi_ep[cnt] = epi; bi_u[cnt] = u[0][i];
              bi_cur[cnt] = cur[i]; bi_dn[cnt] = dend[i];
              bi_w[cnt] = float(wj[i]) * INV_Q; bi_s1[cnt] = s1_old;
              bi_s2[cnt] = HAS_S2 ? (float(s2j[i]) * INV_Q) : 0.0f;
              if (++cnt == 16) flush_16();
            }
            flush_16();
          }
          size_t tot_s1 = 0;
          for (int t = 0; t < n_chunks; ++t) tot_s1 += thread_next_s1[size_t(t)].size();
          s1r.clear();
          s1r.reserve(tot_s1);
          for (int t = 0; t < n_chunks; ++t)
            s1r.insert(s1r.end(), thread_next_s1[size_t(t)].begin(), thread_next_s1[size_t(t)].end());
          continue;
        }
#endif
        rem_work_rows.push_back(jj);
      }

      const int n_rem = int(rem_work_rows.size());
      #pragma omp parallel for reduction(+:edges_eval) schedule(dynamic, 1) if (n_rem >= 4)
      for (int wi = 0; wi < n_rem; ++wi) {
        int tid = omp_get_thread_num();
        int jj = rem_work_rows[wi];
        float ej = elig[jj], hp = h_prev[jj];

        if (jj < N_BND) {
          int8_t *wj  = &sens_w_q[size_t(jj) * size_t(N_total)];
          int8_t *s2j = HAS_S2 ? &sens_s2_q[size_t(jj) * size_t(N_total)] : nullptr;
          auto &s1r = sens_s1_rows[jj];
          const size_t na = s1r.size();
          auto &next_s1 = thread_next_s1[size_t(tid)];
          next_s1.clear();
          size_t a = 0; int b = 0;
          const bool has_pre = (ej != 0.0f);
          if constexpr (!SINGLE_PASS_LPHI) {
            if (!has_pre && hp == 0.0f && blood_dE == 0.0f) {
              size_t wp = 0;
              for (size_t k = 0; k < na; ++k) {
                float s1_new = clampf(s1_idle_dec * s1r[k].val, -W_BOUND, W_BOUND);
                if (absf(s1_new) >= Tr::S1_CUT_V) s1r[wp++] = {s1r[k].col, s1_new};
              }
              edges_eval += static_cast<long long>(na);
              s1r.resize(wp);
              continue;
            }
          }
#if defined(__AVX512F__)
          if constexpr (!SINGLE_PASS_LPHI) {
            if (use_avx512 && !has_pre && hp == 0.0f) {
              size_t wp = 0;
              for (size_t k = 0; k < na; ++k) {
                int i = s1r[k].col;
                if (i == jj || !is_plastic_post(i)) continue;
                float s1_old = s1r[k].val;
                float w_old = float(wj[i]) * INV_Q;
                float s2_old = HAS_S2 ? (float(s2j[i]) * INV_Q) : 0.0f;
                float dw, ds2, s1_dec;
                dna.eval_edge_phaseB_avx512(z_blood_chunks, w_old, s1_old, s2_old, dw, ds2, s1_dec);
                int8_t wq_new = quant_nearest(w_old + mup_dw_scale * dw);
                wj[i] = wq_new;
                if (wq_new != 0) mark_deep_sens_block(i);
                if constexpr (HAS_S2) s2j[i] = quant_nearest(s2_old + ds2);
                float s1_raw = clampf(s1_dec * s1_old, -W_BOUND, W_BOUND);
                if (absf(s1_raw) >= Tr::S1_CUT_V) s1r[wp++] = {i, s1_raw};
                edges_eval++;
              }
              s1r.resize(wp);
              continue;
            }
          }
          if (use_avx512) {
            const float ep_scale_j = has_pre ? fast_tanhf_c(Tr::ELIG_CAP_VAL * ej) : 0.0f;
            float z_pre_h[MAX_H];
            for (int hh = 0; hh < dna.H_l; ++hh) {
              const float *wh = &dna.l_w1[hh * Tr::L_IN];
              z_pre_h[hh] = wh[0] * hp + wh[1] * ej + wh[Tr::L_OFF_BLOOD] * blood_dE;
            }
            alignas(64) int   bi_idx[16];
            alignas(64) float bi_h[16], bi_ep[16], bi_u[16], bi_cur[16], bi_dn[16];
            alignas(64) float bi_w[16], bi_s1[16], bi_s2[16];
            alignas(64) float bo_w[16], bo_s1[16], bo_s2[16];
            const __m512 v_mup = _mm512_set1_ps(mup_dw_scale);
            const __m512 v_wb  = _mm512_set1_ps(W_BOUND);
            const __m512 v_nwb = _mm512_set1_ps(-W_BOUND);
            const __m512 v_qsc = _mm512_set1_ps(Q_SCALE);
            int cnt = 0;
            bool batch_coact = false;
            auto flush_16 = [&]() {
              if (cnt == 0) return;
              for (int k = cnt; k < 16; ++k)
                bi_h[k] = bi_ep[k] = bi_u[k] = bi_cur[k] = bi_dn[k] = bi_w[k] = bi_s1[k] = bi_s2[k] = 0.0f;
              __m512 w_v = _mm512_load_ps(bi_w), s1_v = _mm512_load_ps(bi_s1);
              __m512 s2_v = HAS_S2 ? _mm512_load_ps(bi_s2) : _mm512_setzero_ps();
              __m512 dw, ds1, ds2, s1_dec_v;
              dna.eval_edge_16post_avx512(
                  z_pre_h, ep_scale_j, has_pre && batch_coact,
                  _mm512_load_ps(bi_h), _mm512_load_ps(bi_ep), _mm512_load_ps(bi_u),
                  _mm512_load_ps(bi_cur), _mm512_load_ps(bi_dn),
                  w_v, s1_v, s2_v, dw, ds1, ds2, s1_dec_v);
              __m512 wn  = _mm512_min_ps(v_wb, _mm512_max_ps(v_nwb, _mm512_fmadd_ps(v_mup, dw, w_v)));
              __m512 s1n = _mm512_min_ps(v_wb, _mm512_max_ps(v_nwb, _mm512_fmadd_ps(s1_dec_v, s1_v, ds1)));
              __m512 wq  = _mm512_roundscale_ps(_mm512_mul_ps(wn, v_qsc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
              _mm512_store_ps(bo_w, wq); _mm512_store_ps(bo_s1, s1n);
              if constexpr (HAS_S2) {
                __m512 s2n = _mm512_min_ps(v_wb, _mm512_max_ps(v_nwb, _mm512_add_ps(s2_v, ds2)));
                __m512 s2q = _mm512_roundscale_ps(_mm512_mul_ps(s2n, v_qsc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                _mm512_store_ps(bo_s2, s2q);
              }
              for (int k = 0; k < cnt; ++k) {
                int ii = bi_idx[k];
                int iw = int(bo_w[k]); if (iw > 127) iw = 127; else if (iw < -127) iw = -127;
                wj[ii] = int8_t(iw);
                if (iw != 0) mark_deep_sens_block(ii);
                if constexpr (HAS_S2) {
                  int is2 = int(bo_s2[k]); if (is2 > 127) is2 = 127; else if (is2 < -127) is2 = -127;
                  s2j[ii] = int8_t(is2);
                }
                if (absf(bo_s1[k]) >= Tr::S1_CUT_V) next_s1.push_back({ii, bo_s1[k]});
              }
              edges_eval += cnt; cnt = 0; batch_coact = false;
            };
            while (a < na || (has_pre && b < n_post_all)) {
              int i = -1; float s1_old = 0.0f;
              if (a < na && (!has_pre || b >= n_post_all || s1r[a].col < post_elig_all_idx[b])) {
                i = s1r[a].col; s1_old = s1r[a].val; a++;
              } else if (a < na && has_pre && b < n_post_all && s1r[a].col == post_elig_all_idx[b]) {
                i = s1r[a].col; s1_old = s1r[a].val; a++; b++;
              } else {
                i = post_elig_all_idx[b++]; s1_old = 0.0f;
              }
              if (i == jj || !is_plastic_post(i)) continue;
              bi_idx[cnt] = i;
              float epi = elig_post[i];
              if (epi != 0.0f) batch_coact = true;
              bi_h[cnt] = h[i]; bi_ep[cnt] = epi; bi_u[cnt] = u[0][i];
              bi_cur[cnt] = cur[i]; bi_dn[cnt] = dend[i];
              bi_w[cnt] = float(wj[i]) * INV_Q; bi_s1[cnt] = s1_old;
              bi_s2[cnt] = HAS_S2 ? (float(s2j[i]) * INV_Q) : 0.0f;
              if (++cnt == 16) flush_16();
            }
            flush_16();
            s1r.assign(next_s1.begin(), next_s1.end());
            continue;
          }
#endif
          while (a < na || (has_pre && b < n_post_all)) {
            int i = -1; float s1_old = 0.0f;
            if (a < na && (!has_pre || b >= n_post_all || s1r[a].col < post_elig_all_idx[b])) {
              i = s1r[a].col; s1_old = s1r[a].val; a++;
            } else if (a < na && has_pre && b < n_post_all && s1r[a].col == post_elig_all_idx[b]) {
              i = s1r[a].col; s1_old = s1r[a].val; a++; b++;
            } else {
              i = post_elig_all_idx[b++]; s1_old = 0.0f;
            }
            if (i == jj || !is_plastic_post(i)) continue;
            float w_old = float(wj[i]) * INV_Q;
            float s2_old = HAS_S2 ? (float(s2j[i]) * INV_Q) : 0.0f;
            float dw, ds1, ds2, s1_dec;
            dna.eval_edge_exact(hp, ej, h[i], elig_post[i], u[0][i], cur[i], dend[i],
                                w_old, s1_old, s2_old, blood_dE, dw, ds1, ds2, s1_dec);
            int8_t wq_new = quant_nearest(w_old + mup_dw_scale * dw);
            wj[i] = wq_new;
            if (wq_new != 0) mark_deep_sens_block(i);
            if constexpr (HAS_S2) s2j[i] = quant_nearest(s2_old + ds2);
            float s1_raw = clampf(std::fma(s1_dec, s1_old, ds1), -W_BOUND, W_BOUND);
            if (absf(s1_raw) >= Tr::S1_CUT_V) next_s1.push_back({i, s1_raw});
            edges_eval++;
          }
          s1r.assign(next_s1.begin(), next_s1.end());
          continue;
        }

        // Cortical presynaptic row jj >= N_BND
        PageT &pg = pages[jj];
        auto &st_vec = active_row_states[size_t(row_state_id[jj])];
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

        if constexpr (!SINGLE_PASS_LPHI) {
          if (ej == 0.0f && hp == 0.0f && blood_dE == 0.0f) {
            size_t wp = 0;
            for (size_t k = 0; k < na; ++k) {
              auto e = st_vec[k];
              if (e.s1 == 0.0f) { st_vec[wp++] = e; continue; }
              float s1_raw = clampf(s1_idle_dec * e.s1, -W_BOUND, W_BOUND);
              float s1_new = (absf(s1_raw) < Tr::S1_CUT_V) ? 0.0f : s1_raw;
              if constexpr (HAS_S2) {
                if (s1_new != 0.0f || e.s2_q != 0) st_vec[wp++] = {e.slot, e.s2_q, 0, s1_new};
              } else {
                if (s1_new != 0.0f) st_vec[wp++] = {e.slot, s1_new};
              }
              edges_eval++;
            }
            st_vec.resize(wp);
            continue;
          }
#if defined(__AVX512F__)
          if (use_avx512 && ej == 0.0f && hp == 0.0f) {
            size_t wp = 0;
            for (size_t k = 0; k < na; ++k) {
              auto e = st_vec[k];
              if (e.s1 == 0.0f) { st_vec[wp++] = e; continue; }
              int i = -1; int8_t *w_ptr = nullptr;
              if (!resolve_slot(int(e.slot), i, w_ptr)) continue;
              if (i == jj || !is_plastic_post(i)) { st_vec[wp++] = e; continue; }
              float w_old = float(*w_ptr) * INV_Q;
              float s2_old = 0.0f;
              if constexpr (HAS_S2) s2_old = float(e.s2_q) * INV_Q;
              float dw, ds2, s1_dec;
              dna.eval_edge_phaseB_avx512(z_blood_chunks, w_old, e.s1, s2_old, dw, ds2, s1_dec);
              *w_ptr = quant_nearest(w_old + mup_dw_scale * dw);
              float s1_raw = clampf(s1_dec * e.s1, -W_BOUND, W_BOUND);
              float s1_new = (absf(s1_raw) < Tr::S1_CUT_V) ? 0.0f : s1_raw;
              if constexpr (HAS_S2) {
                int8_t s2_q_new = quant_nearest(s2_old + ds2);
                if (s1_new != 0.0f || s2_q_new != 0) st_vec[wp++] = {e.slot, s2_q_new, 0, s1_new};
              } else {
                if (s1_new != 0.0f) st_vec[wp++] = {e.slot, s1_new};
              }
              edges_eval++;
            }
            st_vec.resize(wp);
            continue;
          }
#endif
        }

        auto &next_st = thread_next_st[size_t(tid)];
        next_st.clear();
        size_t a = 0;

        if (ej != 0.0f) {
          auto eval_slot = [&](int slot, int i, int8_t *w_ptr) {
            bool has_entry = (a < na && int(st_vec[a].slot) == slot);
            float s1_old = has_entry ? st_vec[a].s1 : 0.0f;
            int8_t s2_q_old = int8_t(0);
            if constexpr (HAS_S2) { if (has_entry) s2_q_old = st_vec[a].s2_q; }
            if (has_entry) a++;
            bool coact = (elig_post[i] != 0.0f);
            bool tagged = (s1_old != 0.0f);
            if ((!coact && !tagged) || i == jj || !is_plastic_post(i)) {
              if (has_entry) {
                if constexpr (HAS_S2) next_st.push_back({uint16_t(slot), s2_q_old, 0, s1_old});
                else next_st.push_back({uint16_t(slot), s1_old});
              }
              return;
            }
            float w_old = float(*w_ptr) * INV_Q;
            float s2_old = HAS_S2 ? (float(s2_q_old) * INV_Q) : 0.0f;
            float dw, ds1, ds2, s1_dec;
            dna.eval_edge_exact(hp, ej, h[i], elig_post[i], u[0][i], cur[i], dend[i],
                                w_old, s1_old, s2_old, blood_dE, dw, ds1, ds2, s1_dec);
            *w_ptr = quant_nearest(w_old + mup_dw_scale * dw);
            float s1_raw = clampf(std::fma(s1_dec, s1_old, ds1), -W_BOUND, W_BOUND);
            float s1_new = (absf(s1_raw) < Tr::S1_CUT_V) ? 0.0f : s1_raw;
            if constexpr (HAS_S2) {
              int8_t s2_q_new = quant_nearest(s2_old + ds2);
              if (s1_new != 0.0f || s2_q_new != 0) next_st.push_back({uint16_t(slot), s2_q_new, 0, s1_new});
            } else {
              if (s1_new != 0.0f) next_st.push_back({uint16_t(slot), s1_new});
            }
            edges_eval++;
          };

          for (int b = 0; b < BND_MOT_SZ; ++b) eval_slot(b, OFF_PHON + b, &pg.bnd_w_q[b]);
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
            float w_old = float(*w_ptr) * INV_Q;
            float s2_old = 0.0f;
            if constexpr (HAS_S2) s2_old = float(e.s2_q) * INV_Q;
            float dw, ds1, ds2, s1_dec;
            dna.eval_edge_exact(hp, 0.0f, h[i], elig_post[i], u[0][i], cur[i], dend[i],
                                w_old, e.s1, s2_old, blood_dE, dw, ds1, ds2, s1_dec);
            *w_ptr = quant_nearest(w_old + mup_dw_scale * dw);
            float s1_raw = clampf(std::fma(s1_dec, e.s1, ds1), -W_BOUND, W_BOUND);
            float s1_new = (absf(s1_raw) < Tr::S1_CUT_V) ? 0.0f : s1_raw;
            if constexpr (HAS_S2) {
              int8_t s2_q_new = quant_nearest(s2_old + ds2);
              if (s1_new != 0.0f || s2_q_new != 0) next_st.push_back({e.slot, s2_q_new, 0, s1_new});
            } else {
              if (s1_new != 0.0f) next_st.push_back({e.slot, s1_new});
            }
            edges_eval++;
          }
        }
        st_vec.assign(next_st.begin(), next_st.end());
      }

      for (int jj : work_rows_buf) {
        bool has_s1 = false;
        if (jj < N_BND) has_s1 = !sens_s1_rows[jj].empty();
        else {
          const auto &sv = active_row_states[size_t(row_state_id[jj])];
          for (const auto &e : sv) if (e.s1 != 0.0f) { has_s1 = true; break; }
        }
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

    // Legacy v16 anchor readout ONLY when IS_UNIFIED == false.
    if constexpr (!IS_UNIFIED) {
      float glot_gain = 1.0f + h[IDX_GLOT];
      int win_m = 0;
      float peak_v = cur[OFF_PHON] * glot_gain;
      for (int a = 1; a < M_PORTS; ++a) {
        float va = cur[OFF_PHON + a] * glot_gain;
        if (va > peak_v) { peak_v = va; win_m = a; }
      }
      bool spoke = (peak_v >= ecfg.legacy_th);
      info.legacy_emit_idx  = spoke ? win_m : -1;
      info.legacy_emit_byte = spoke ? port_idx_to_char(win_m, M_PORTS) : uint8_t(0);
      info.legacy_peak_val  = peak_v;
    }

    info.edges_eval = edges_eval;
    info.n_awake    = N_total;
    const double atp_denom = (ecfg.c_hid_maint > 0.0f) ? double(N_total) : 64.0;
    info.brain_atp = double(ecfg.c_hid_maint)
                   + double(ecfg.c_spike_atp) * (spike_sum / atp_denom)
                   + double(ecfg.c_vesicle_atp) * (double(n_spk) / atp_denom)
                   + double(ecfg.c_plast_atp) * (double(edges_eval) / atp_denom);
    tick++;
    return info;
  }

  NVMeStats15 measure_stats() const {
    NVMeStats15 st{};
    long long tot = 0, w_sat = 0, w_nz = 0, s2_con = 0;
    long long d_tot = 0, d_cap = 0, t_tot = 0, t_free = 0;
    int step_j = std::max(1, (N_total - N_BND) / 4096);
    #pragma omp parallel for reduction(+:tot,w_sat,w_nz,s2_con,d_tot,d_cap,t_tot,t_free) schedule(static)
    for (int jj = N_BND; jj < N_total; jj += step_j) {
      const PageT &pg = pages[jj];
      const auto *rst = get_row_state_const(jj);
      for (int b = 0; b < BND_MOT_SZ; ++b) {
        int aw = std::abs(int(pg.bnd_w_q[b]));
        if (aw == 127) w_sat++;
        if (aw > 0) w_nz++;
        tot++;
      }
      for (int m = 0; m < TILE_CNT; ++m) {
        t_tot++;
        if (tile_is_mathematical_zero(pg, rst, m)) t_free++;
        if (pg.tile_base[m] == UNWIRED_ID) continue;
        const int8_t *wq = &pg.tile_w_q[m * TILE_SZ];
        for (int c = 0; c < TILE_SZ; ++c) {
          int aw = std::abs(int(wq[c]));
          if (aw == 127) w_sat++;
          if (aw > 0) w_nz++;
          tot++;
        }
      }
      d_tot += DYN_CAP;
      for (int s = 0; s < int(pg.dyn_count); ++s) {
        if (pg.dyn_target[s] == UNWIRED_ID) continue;
        int aw = std::abs(int(pg.dyn_w_q[s]));
        if (aw == 127) w_sat++;
        if (aw > 0) { w_nz++; d_cap++; }
        tot++;
      }
      if constexpr (HAS_S2) {
        if (rst) {
          for (const auto &e : *rst) if (std::abs(int(e.s2_q)) >= 32) s2_con++;
        }
      }
    }
    if (tot > 0) {
      st.w_sat_127_pct = 100.0 * double(w_sat) / double(tot);
      st.w_nonzero_pct = 100.0 * double(w_nz) / double(tot);
      st.s2_consol_pct = 100.0 * double(s2_con) / double(tot);
    }
    if (d_tot > 0) st.dyn_captured_pct = 100.0 * double(d_cap) / double(d_tot);
    if (t_tot > 0) st.gc_free_tile_pct = 100.0 * double(t_free) / double(t_tot);
    st.deep_interior_frac = double(n_deep_cells) / double(std::max(1, N_total - N_BND));
    return st;
  }

  bool save_checkpoint(const char *path) const {
    FILE *f = std::fopen(path, "wb");
    if (!f) return false;
    uint32_t hdr[12] = {
      0x42524E3FU, uint32_t(U_DIM),
      uint32_t(N_total), uint32_t(M_PORTS), uint32_t(n_deep_cells),
      uint32_t(MODE), uint32_t(gc_dynamic_on ? 1 : 0),
      uint32_t(b_turn_per_axon), uint32_t(dna.H_c), uint32_t(dna.H_l),
      uint32_t(dna.raw_copy.size()), uint32_t(n_surf_end)
    };
    std::fwrite(hdr, sizeof(uint32_t), 12, f);
    std::fwrite(&tick, sizeof(uint64_t), 1, f);
    std::fwrite(&birth_seed, sizeof(uint64_t), 1, f);
    std::fwrite(&g_inh, sizeof(float), 1, f);
    std::fwrite(&spine_ca_cutoff, sizeof(float), 1, f);
    std::fwrite(dna.raw_copy.data(), sizeof(float), dna.raw_copy.size(), f);
    std::fwrite(sens_rec.data(), sizeof(uint8_t), N_total, f);
    std::fwrite(sens_w_q.data(), sizeof(int8_t), sens_w_q.size(), f);
    if constexpr (HAS_S2) {
      std::fwrite(sens_s2_q.data(), sizeof(int8_t), sens_s2_q.size(), f);
    }
    std::fwrite(pages, sizeof(PageT), size_t(N_total), f);
    if constexpr (HAS_S2) {
      uint32_t n_nonzero_rows = 0;
      for (int j = N_BND; j < N_total; ++j) {
        const auto *rst = get_row_state_const(j);
        if (!rst) continue;
        bool any = false;
        for (const auto &e : *rst) if (e.s2_q != 0) { any = true; break; }
        if (any) n_nonzero_rows++;
      }
      std::fwrite(&n_nonzero_rows, sizeof(uint32_t), 1, f);
      for (int j = N_BND; j < N_total; ++j) {
        const auto *rst = get_row_state_const(j);
        if (!rst) continue;
        uint32_t cnt = 0;
        for (const auto &e : *rst) if (e.s2_q != 0) cnt++;
        if (cnt == 0) continue;
        uint32_t ju = uint32_t(j);
        std::fwrite(&ju, sizeof(uint32_t), 1, f);
        std::fwrite(&cnt, sizeof(uint32_t), 1, f);
        for (const auto &e : *rst) {
          if (e.s2_q != 0) {
            uint16_t sl = e.slot; int8_t sq = e.s2_q;
            std::fwrite(&sl, sizeof(uint16_t), 1, f);
            std::fwrite(&sq, sizeof(int8_t), 1, f);
          }
        }
      }
    }
    std::fclose(f);
    return true;
  }

  bool load_checkpoint(const char *path) {
    FILE *f = std::fopen(path, "rb");
    if (!f) return false;
    uint32_t hdr[12] = {0};
    if (std::fread(hdr, sizeof(uint32_t), 12, f) != 12 || hdr[0] != 0x42524E3FU ||
        int(hdr[1]) != U_DIM || int(hdr[3]) != M_PORTS || int(hdr[5]) != MODE) {
      std::fclose(f); return false;
    }
    int n_tot = int(hdr[2]);
    if (!allocate_pages(nullptr, n_tot, false)) { std::fclose(f); return false; }
    n_deep_cells    = int(hdr[4]);
    gc_dynamic_on   = (hdr[6] != 0);
    b_turn_per_axon = int(hdr[7]);
    int hc = int(hdr[8]), hl = int(hdr[9]), n_raw = int(hdr[10]);
    n_surf_end      = int(hdr[11]);
    std::vector<float> raw(size_t(n_raw), 0.0f);
    bool ok = true;
    ok &= (std::fread(&tick, sizeof(uint64_t), 1, f) == 1);
    ok &= (std::fread(&birth_seed, sizeof(uint64_t), 1, f) == 1);
    ok &= (std::fread(&g_inh, sizeof(float), 1, f) == 1);
    ok &= (std::fread(&spine_ca_cutoff, sizeof(float), 1, f) == 1);
    ok &= (std::fread(raw.data(), sizeof(float), size_t(n_raw), f) == size_t(n_raw));
    dna.decode(raw.data(), hc, hl);
    ecfg = EnergyConfig15{};
    lazy_soma_on = false;
    if constexpr (IS_INTERO) compute_resting_equilibrium_v61();
    alloc_aux_vectors();
    if constexpr (IS_INTERO) {
      n_surf_blocks = (std::max(0, n_surf_end - N_BND) + TILE_SZ - 1) / TILE_SZ;
      for (int b = 0; b < n_surf_blocks && b < n_cort_blocks; ++b) block_has_sens_w[b] = 1;
    }

    ok &= (std::fread(sens_rec.data(), sizeof(uint8_t), N_total, f) == size_t(N_total));
    ok &= (std::fread(sens_w_q.data(), sizeof(int8_t), sens_w_q.size(), f) == sens_w_q.size());
    if constexpr (IS_INTERO) {
      for (int j = 0; j < N_BND; ++j) {
        const int8_t *wj = &sens_w_q[size_t(j) * size_t(N_total)];
        for (int i = n_surf_end; i < N_total; ++i) {
          if (wj[i] != 0) mark_deep_sens_block(i);
        }
      }
    }
    if constexpr (HAS_S2) {
      ok &= (std::fread(sens_s2_q.data(), sizeof(int8_t), sens_s2_q.size(), f) == sens_s2_q.size());
    }
    ok &= (std::fread(pages, sizeof(PageT), size_t(N_total), f) == size_t(N_total));
    if constexpr (HAS_S2) {
      uint32_t n_nonzero_rows = 0;
      ok &= (std::fread(&n_nonzero_rows, sizeof(uint32_t), 1, f) == 1);
      for (uint32_t r = 0; r < n_nonzero_rows && ok; ++r) {
        uint32_t ju = 0, cnt = 0;
        ok &= (std::fread(&ju, sizeof(uint32_t), 1, f) == 1);
        ok &= (std::fread(&cnt, sizeof(uint32_t), 1, f) == 1);
        if (!ok || int(ju) >= N_total) { ok = false; break; }
        int32_t sid = ensure_row_state(int(ju));
        auto &sv = active_row_states[size_t(sid)];
        sv.reserve(cnt);
        for (uint32_t k = 0; k < cnt; ++k) {
          uint16_t sl = 0; int8_t sq = 0;
          ok &= (std::fread(&sl, sizeof(uint16_t), 1, f) == 1);
          ok &= (std::fread(&sq, sizeof(int8_t), 1, f) == 1);
          sv.push_back({sl, sq, 0, 0.0f});
        }
      }
    }
    std::fclose(f);
    return ok;
  }
};

} // namespace ift15
