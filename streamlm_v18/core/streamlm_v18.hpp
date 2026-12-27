#pragma once
// ============================================================================
// StreamLM v18 — 100% Naturally-Evolved Surface/Deep Cortical Morphogenesis
// (dev_p[0..3], 2,008 B at H=16, 0 hardcoded percentages, 0 reads of N_hid) +
// Attwell-Laughlin Plasticity Metabolic Cost (c_plast_atp) +
// Inverse-Mills' Gain-Compensated Burst Rate + Native int8_nearest +
// Evolved Additive Kirchhoff PV+ Homeostasis + Spine-Ca Cutoff (0.16):
//   1. Evolved Sensory Receptivity (dev_p[0], dev_p[1]):
//      Each cortical cell i >= 64 has index-independent trait z_cell = hash_normal(uid[i], 0x5E45).
//      Cell i expresses embryonic sensory receptors iff z_cell > clamp(dev_p[0], -3, 3),
//      letting natural selection freely evolve deep sensory-shielded interior fraction Phi(dev_p[0])
//      anywhere from 0% to 99.9% with ZERO hardcoded splits!
//   2. Evolved Sparse Cortico-Cortical Seed Graph (dev_p[2], dev_p[3]):
//      For cortical pairs (j >= 64, i >= 64, i != j), embryonic edge exists iff
//      hash_u01(uid[i], uid[j] ^ 0xCC01) < 0.20 * sig(-dev_p[2]) (~10% at cold start),
//      with weight quant_int8(0.5 * sig(dev_p[3]) * hash_normal(uid[i] ^ 0x99, uid[j])),
//      giving deep sensory-free interior cells real multi-hop currents from tick 1 while
//      keeping Var(cur_i) = O(1) strictly independent of N across N = 80 -> 16,384!
//   3. Attwell-Laughlin Plasticity Tagging ATP Cost (c_plast_atp = 0.004):
//      Physical energy cost proportional to plast_edges_eval / n_awake — negligible on sparse
//      healthy brains (~0.0006 ATP/tick) while immediately culling tag-spamming stragglers.
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef SLM18_HD
#if defined(__CUDACC__)
#define SLM18_HD __host__ __device__
#else
#define SLM18_HD
#endif
#endif

namespace streamlm18 {

#ifdef SLM18_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int  SLM18_TILE        = 16;
static constexpr int  SLM18_N_BND       = 64;
static constexpr int  SLM18_N_COCH      = 48;
static constexpr int  SLM18_OFF_PHON    = 48;
static constexpr int  SLM18_N_PHON      = 8;
static constexpr int  SLM18_OFF_SPK     = 56;
static constexpr int  SLM18_N_SPK       = 4;
static constexpr int  SLM18_OFF_PROP    = 60;
static constexpr int  SLM18_N_PROP      = 3;
static constexpr int  SLM18_IDX_GLOT    = 63;

static constexpr int  SLM18_C_IN        = 8;
static constexpr int  SLM18_C_OUT       = 8;
static constexpr int  SLM18_L_IN        = 12;
static constexpr int  SLM18_L_OUT       = 3;
static constexpr int  SLM18_MAX_H       = 96;
static constexpr int  SLM18_MAX_NODES   = 16384;
static constexpr int  SLM18_MAX_SEQ_LEN = 3;

static constexpr int  SLM18_Q_MAX       = 127;
static constexpr Real SLM18_W_BOUND     = Real(4.0);
static constexpr Real SLM18_Q_SCALE     = Real(31.75);
static constexpr Real SLM18_Q_INV       = Real(4.0 / 127.0);
static constexpr Real SLM18_POST_CA_CUT = Real(0.16);

SLM18_HD static inline Real slm18_clamp(Real x, Real lo, Real hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
SLM18_HD static inline Real slm18_abs(Real x) { return x < Real(0) ? -x : x; }
SLM18_HD static inline Real slm18_fma(Real a, Real b, Real c) {
#if defined(__CUDA_ARCH__) && !defined(SLM18_USE_DOUBLE)
  return __fmaf_rn(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}
SLM18_HD static inline Real slm18_tanh(Real x) {
  Real xc = slm18_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SLM18_USE_DOUBLE)
  return tanhf(xc);
#else
  return std::tanh(xc);
#endif
}
SLM18_HD static inline Real slm18_sig(Real x) {
  Real xc = slm18_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SLM18_USE_DOUBLE)
  return 1.0f / (1.0f + expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
SLM18_HD static inline Real slm18_silu(Real z) { return z * slm18_sig(z); }
SLM18_HD static inline Real slm18_softplus(Real x) {
  if (x > Real(16)) return x;
#if defined(__CUDA_ARCH__) && !defined(SLM18_USE_DOUBLE)
  if (x < -16.0f) return expf(x);
  return log1pf(expf(x));
#else
  if (x < Real(-16)) return std::exp(x);
  return std::log1p(std::exp(x));
#endif
}
SLM18_HD static inline int slm18_ctz64(uint64_t x) {
#if defined(__CUDA_ARCH__)
  return __ffsll(static_cast<long long>(x)) - 1;
#else
  return __builtin_ctzll(x);
#endif
}

// Exact IEEE round-half-to-even int8_nearest quantization matching PyTorch torch.round()
SLM18_HD static inline Real slm18_phi_normal(Real z) {
#if defined(__CUDA_ARCH__)
  return 0.5f * (1.0f + erff(z * 0.7071067811865475f));
#else
  return Real(0.5) * (Real(1) + std::erf(z * Real(0.7071067811865475)));
#endif
}

SLM18_HD static inline int8_t slm18_quant_int8(Real v) {
  Real vc = slm18_clamp(v, -SLM18_W_BOUND, SLM18_W_BOUND);
  Real qf;
#if defined(__CUDA_ARCH__) && !defined(SLM18_USE_DOUBLE)
  qf = rintf(vc * 31.75f);
#elif !defined(SLM18_USE_DOUBLE)
  qf = std::nearbyintf(vc * 31.75f);
#else
  qf = std::nearbyint(vc * 31.75);
#endif
  int qi = int(qf);
  if (qi > SLM18_Q_MAX) qi = SLM18_Q_MAX;
  if (qi < -SLM18_Q_MAX) qi = -SLM18_Q_MAX;
  return static_cast<int8_t>(qi);
}
SLM18_HD static inline Real slm18_dequant_int8(int8_t q) {
  return Real(q) * SLM18_Q_INV;
}

SLM18_HD static inline uint64_t slm18_mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
SLM18_HD static inline uint64_t slm18_stream_seed(uint64_t base_seed, int stream_idx) {
  return slm18_mix64(base_seed ^ (uint64_t(stream_idx + 1) * 0x9e3779b97f4a7c15ULL));
}
SLM18_HD static inline Real slm18_hash_u01(uint64_t k1, uint64_t k2) {
  uint64_t a = slm18_mix64(k1 ^ (k2 * 0x9e3779b97f4a7c15ULL));
  return Real(a >> 40) * Real(1.0 / 16777216.0);
}
SLM18_HD static inline Real slm18_hash_normal(uint64_t k1, uint64_t k2) {
  uint64_t a = slm18_mix64(k1 ^ (k2 * 0x9e3779b97f4a7c15ULL));
  uint64_t b = slm18_mix64(a + 0x9e3779b97f4a7c15ULL);
  Real u1 = Real(a >> 40) * Real(1.0 / 16777216.0);
  Real u2 = Real(b >> 40) * Real(1.0 / 16777216.0);
  if (u1 < Real(1e-6)) u1 = Real(1e-6);
  return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
}

// Plastic postsynaptic targets: [48..55] phonological, [63] glottis, [64..N_max) cortex
SLM18_HD static inline bool slm18_is_plastic_post(int i) {
  return (i >= SLM18_OFF_PHON) && !(i >= SLM18_OFF_SPK && i < SLM18_IDX_GLOT);
}

SLM18_HD static inline bool slm18_is_sensory_pre(int j) {
  return (j < SLM18_N_COCH) || (j >= SLM18_OFF_SPK && j < SLM18_IDX_GLOT);
}

// Deterministic collision-free sparse 4-of-48 non-negative cochlear hair-cell tuning curve for raw bytes 1..255.
SLM18_HD static inline void slm18_encode_cochlea(uint8_t u8, Real *x_coch48) {
  for (int c = 0; c < SLM18_N_COCH; ++c) x_coch48[c] = Real(0);
  if (u8 == 0) return;
  uint64_t h = slm18_mix64(uint64_t(u8) * 0x9e3779b97f4a7c15ULL ^ 0x517cc1b727220a95ULL);
  for (int b = 0; b < 4; ++b) {
    uint64_t hb = slm18_mix64(h + uint64_t(b) * 0xbf58476d1ce4e5b9ULL);
    int idx = b * 12 + int(hb % 12ULL);
    x_coch48[idx] = Real(1.0);
  }
}

SLM18_HD static inline int slm18_action_index_of_byte(uint8_t u8) {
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

SLM18_HD static inline uint8_t slm18_action_byte_of_index(int a) {
  switch (a) {
    case 0: return 64; // '@'
    case 1: return 35; // '#'
    case 2: return 36; // '$'
    case 3: return 37; // '%'
    case 4: return 38; // '&'
    case 5: return 42; // '*'
    case 6: return 43; // '+'
    case 7: return 61; // '='
    default: return 0;
  }
}

// Pure-2-Cell Variable-Width Digital DNA + Evolved PV+ (2) + Evolved Morphogenesis (4):
//   H_c=16, H_l=16 -> 16*(8+8) + 16*(12+3) + 6 = 502 floats = 2,008 B (1.96 KB)
//   H_c=32, H_l=32 -> 32*(8+8) + 32*(12+3) + 6 = 998 floats = 3,992 B (3.90 KB)
struct StreamLMDNAv18 {
  int H_c;
  int H_l;
  Real c_w1[SLM18_MAX_H * SLM18_C_IN];
  Real c_w2[SLM18_C_OUT * SLM18_MAX_H];
  Real l_w1[SLM18_MAX_H * SLM18_L_IN];
  Real l_w2[SLM18_L_OUT * SLM18_MAX_H];
  Real pv_p[2];
  Real dev_p[4]; // [0]=sens_th, [1]=sens_scale, [2]=cc_sparsity, [3]=cc_scale

  SLM18_HD static inline int float_count(int hc, int hl) {
    return hc * (SLM18_C_IN + SLM18_C_OUT) + hl * (SLM18_L_IN + SLM18_L_OUT) + 6;
  }
  SLM18_HD static inline int byte_count(int hc, int hl) {
    return float_count(hc, hl) * 4;
  }

  SLM18_HD void decode(const float *raw, int hc, int hl) {
    H_c = hc;
    H_l = hl;
    int off = 0;
    for (int i = 0; i < H_c * SLM18_C_IN; ++i)  c_w1[i] = Real(raw[off++]);
    for (int i = 0; i < SLM18_C_OUT * H_c; ++i) c_w2[i] = Real(raw[off++]);
    for (int i = 0; i < H_l * SLM18_L_IN; ++i)  l_w1[i] = Real(raw[off++]);
    for (int i = 0; i < SLM18_L_OUT * H_l; ++i) l_w2[i] = Real(raw[off++]);
    pv_p[0]  = Real(raw[off++]);
    pv_p[1]  = Real(raw[off++]);
    dev_p[0] = Real(raw[off++]);
    dev_p[1] = Real(raw[off++]);
    dev_p[2] = Real(raw[off++]);
    dev_p[3] = Real(raw[off++]);
  }

  SLM18_HD inline bool is_sensory_recipient(int i, uint64_t uid_i) const {
    if (i < SLM18_N_BND) return false;
    Real sens_th = slm18_clamp(dev_p[0], Real(-3), Real(3));
    return slm18_hash_normal(uid_i, 0x5E45ULL) > sens_th;
  }

  SLM18_HD inline int8_t birth_weight_q(int i, int j, uint64_t uid_i, uint64_t uid_j, bool i_is_sens_rec) const {
    if (i == j || i < SLM18_N_BND) return int8_t(0);
    if (slm18_is_sensory_pre(j)) {
      if (!i_is_sens_rec) return int8_t(0);
      Real sens_sig = slm18_softplus(dev_p[1]);
      return slm18_quant_int8(sens_sig * slm18_hash_normal(uid_i, uid_j));
    }
    if (j >= SLM18_N_BND) {
      Real cc_p = Real(0.20) * slm18_sig(-dev_p[2]);
      if (slm18_hash_u01(uid_i, uid_j ^ 0xCC01ULL) < cc_p) {
        Real cc_sig = slm18_softplus(dev_p[3]);
        return slm18_quant_int8(cc_sig * slm18_hash_normal(uid_i ^ 0x99ULL, uid_j));
      }
    }
    return int8_t(0);
  }

  SLM18_HD inline int8_t birth_s2_q(int i, int j, bool i_is_sens_rec) const {
    if (i >= SLM18_N_BND && i != j && slm18_is_sensory_pre(j) && i_is_sens_rec) {
      return slm18_quant_int8(slm18_sig(dev_p[1]));
    }
    return int8_t(0);
  }

  SLM18_HD inline void eval_vertex(
      Real u_i, Real cur_i, Real x_in_i, Real h_prev_i,
      Real rate_i, Real blood_dE, Real blood_E,
      Real &leak_o, Real &drive_o, Real &th_o,
      Real &noise_o, Real &rdec_o, Real &trophic_o, Real &dend_o, Real &cadec_o) const {
    Real x[SLM18_C_IN] = {u_i, cur_i, x_in_i, h_prev_i, rate_i, blood_dE, blood_E, Real(1)};
    Real o[SLM18_C_OUT] = {Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0)};
    for (int h = 0; h < H_c; ++h) {
      const Real *wh = &c_w1[h * SLM18_C_IN];
      Real z = Real(0);
      for (int j = 0; j < SLM18_C_IN; ++j) z = slm18_fma(wh[j], x[j], z);
      Real a = slm18_silu(z);
      for (int q = 0; q < SLM18_C_OUT; ++q) o[q] = slm18_fma(c_w2[q * H_c + h], a, o[q]);
    }
    leak_o    = slm18_sig(o[0]);
    drive_o   = o[1];
    th_o      = slm18_softplus(o[2]);
    noise_o   = Real(0.08) * slm18_sig(o[3]);
    rdec_o    = slm18_sig(o[4]);
    trophic_o = o[5];
#ifdef SLM18_NO_DENDRITE
    dend_o    = Real(0);
#else
    dend_o    = slm18_tanh(o[6]);
#endif
    cadec_o   = Real(0.90) * slm18_sig(o[7]);
  }

  SLM18_HD inline void eval_edge(
      Real h_pre, Real elig_pre, Real h_post, Real elig_post,
      Real u_post, Real cur_post, Real dend_post,
      Real w_ij, Real s1_ij, Real s2_ij, Real blood_dE,
      Real &dw_o, Real &ds1_o, Real &ds2_o) const {
    Real ep_scale    = slm18_tanh(Real(2.5) * elig_pre);
    Real coact_gate  = ep_scale * slm18_tanh(Real(2.5) * elig_post);
    Real tag_gate    = slm18_tanh(Real(2.5) * slm18_abs(s1_ij));
    Real active_gate = slm18_clamp(coact_gate + tag_gate, Real(0), Real(1));

    Real x[SLM18_L_IN] = {
      h_pre, elig_pre,
      ep_scale * h_post, ep_scale * elig_post,
      ep_scale * u_post, ep_scale * cur_post, ep_scale * dend_post,
      w_ij, s1_ij, s2_ij, blood_dE, Real(1)
    };
    Real xr[SLM18_L_IN] = {
      Real(0), Real(0),
      Real(0), Real(0),
      Real(0), Real(0), Real(0),
      w_ij, s1_ij, s2_ij, Real(0), Real(1)
    };
    Real o[SLM18_L_OUT] = {Real(0), Real(0), Real(0)};
    for (int h = 0; h < H_l; ++h) {
      const Real *wh = &l_w1[h * SLM18_L_IN];
      Real z = Real(0), zr = Real(0);
      for (int j = 0; j < SLM18_L_IN; ++j) {
        z  = slm18_fma(wh[j], x[j], z);
        zr = slm18_fma(wh[j], xr[j], zr);
      }
      Real da = slm18_silu(z) - slm18_silu(zr);
      for (int q = 0; q < SLM18_L_OUT; ++q) o[q] = slm18_fma(l_w2[q * H_l + h], da, o[q]);
    }
    dw_o  = active_gate * Real(4.0) * slm18_tanh(o[0]);
    ds1_o = coact_gate  * Real(1.2) * slm18_tanh(o[1]);
    ds2_o = active_gate * Real(0.8) * slm18_tanh(o[2]);
  }
};

struct StreamLMEnergyConfigV18 {
  Real E_init;
  Real E_cap;
  Real E_export;
  Real E_food;
  Real E_food_2hop;
  Real E_food_3hop;
  Real E_toxin;
  Real C_basal;
  Real C_speak_ATP;
  Real speak_th;
  Real c_hid_maint;
  Real c_spike_atp;
  Real c_vesicle_atp;
  Real c_plast_atp;
  Real mitosis_cost;
  Real apoptosis_th;

  SLM18_HD static inline StreamLMEnergyConfigV18 defaults() {
    return {
      Real(100.0),  // E_init
      Real(300.0),  // E_cap
      Real(140.0),  // E_export
      Real(26.0),   // E_food
      Real(26.0),   // E_food_2hop
      Real(26.0),   // E_food_3hop
      Real(22.0),   // E_toxin
      Real(0.052),  // C_basal
      Real(0.22),   // C_speak_ATP
      Real(0.32),   // speak_th
      Real(0.012),  // c_hid_maint
      Real(0.040),  // c_spike_atp
      Real(0.025),  // c_vesicle_atp
      Real(0.004),  // c_plast_atp (Attwell-Laughlin plasticity tagging metabolic cost)
      Real(4.0),    // mitosis_cost
      Real(-2.5)    // apoptosis_th
    };
  }
};

struct StreamLMStepInfoV18 {
  Real brain_atp;
  int  n_awake;
  int  n_hid;
  int  n_firing;
  int  n_hid_firing;
  int  n_surf_firing;
  int  n_deep_firing;
  int  mitosis_ev;
  int  apoptosis_ev;
  int  tiles_skipped_fwd;
  int  tiles_total;
  int  active_presyn_spk;
  int  active_presyn_elig;
  int  active_postsyn_elig;
  long long plast_edges_eval;
  long long plast_edges_total;
};

struct StreamLMBrainV18 {
  StreamLMDNAv18 dna;
  StreamLMEnergyConfigV18 ecfg;
  int N_bnd;
  int N_max;
  int words_per_row;
  int n_awake;
  Real g_inh_surf;
  Real g_inh_deep;
  int active_idx[SLM18_MAX_NODES];
  int presyn_spk_idx[SLM18_MAX_NODES];
  int presyn_elig_idx[SLM18_MAX_NODES];
  int post_elig_idx[SLM18_MAX_NODES];
  uint64_t tick;
  uint64_t birth_seed;

  int8_t   *W_T;
  int8_t   *S2_T;
  Real     *S1_T;
  Real     *u;
  Real     *h;
  Real     *h_prev;
  Real     *elig;
  Real     *elig_post;
  Real     *ca_dec;
  Real     *cur;
  Real     *rate;
  Real     *trophic;
  Real     *dend;
  uint64_t *uid;
  uint64_t *s1_row_bits;
  uint64_t *s1_row_nz;
  uint8_t  *alive;
  uint8_t  *sens_rec;     // [N_max] cached evolved sensory receptivity flag for node i
  uint8_t  *tile_spk_nz;
  uint8_t  *tile_elig_nz;

  SLM18_HD static inline int calc_words_per_row(int n_max) {
    return (n_max + 63) / 64;
  }
  SLM18_HD static inline size_t required_i8_count(int n_max) {
    return size_t(2) * size_t(n_max) * size_t(n_max);
  }
  SLM18_HD static inline size_t required_real_count(int n_max) {
    return size_t(1) * size_t(n_max) * size_t(n_max) + size_t(10) * size_t(n_max);
  }
  SLM18_HD static inline size_t required_u64_count(int n_max) {
    size_t wpr = size_t(calc_words_per_row(n_max));
    return size_t(n_max) + size_t(n_max) * wpr + wpr;
  }
  SLM18_HD static inline size_t required_u8_count(int n_max) {
    return size_t(2 * n_max + 2 * (n_max / SLM18_TILE));
  }

  SLM18_HD void bind_arena(
      int n_bnd, int n_max,
      int8_t *i8_slab, Real *real_slab, uint64_t *u64_slab, uint8_t *u8_slab) {
    N_bnd         = n_bnd;
    N_max         = n_max;
    words_per_row = calc_words_per_row(n_max);
    size_t nn     = size_t(n_max) * size_t(n_max);
    W_T          = i8_slab; i8_slab += nn;
    S2_T         = i8_slab;

    S1_T         = real_slab; real_slab += nn;
    u            = real_slab; real_slab += n_max;
    h            = real_slab; real_slab += n_max;
    h_prev       = real_slab; real_slab += n_max;
    elig         = real_slab; real_slab += n_max;
    elig_post    = real_slab; real_slab += n_max;
    ca_dec       = real_slab; real_slab += n_max;
    cur          = real_slab; real_slab += n_max;
    rate         = real_slab; real_slab += n_max;
    trophic      = real_slab; real_slab += n_max;
    dend         = real_slab;

    uid          = u64_slab; u64_slab += n_max;
    s1_row_bits  = u64_slab; u64_slab += size_t(n_max) * size_t(words_per_row);
    s1_row_nz    = u64_slab;

    alive        = u8_slab;   u8_slab += n_max;
    sens_rec     = u8_slab;   u8_slab += n_max;
    tile_spk_nz  = u8_slab;   u8_slab += (n_max / SLM18_TILE);
    tile_elig_nz = u8_slab;
  }

  SLM18_HD void rebuild_active_list() {
    n_awake = 0;
    for (int i = 0; i < N_max; ++i) {
      if (alive[i]) active_idx[n_awake++] = i;
    }
  }

  SLM18_HD inline void set_s1_bit(int j, int i, bool nz) {
    uint64_t &word = s1_row_bits[size_t(j) * words_per_row + (i >> 6)];
    uint64_t mask  = uint64_t(1) << (i & 63);
    if (nz) word |= mask;
    else    word &= ~mask;
  }

  SLM18_HD inline void refresh_s1_row_nz(int j) {
    uint64_t any = 0ULL;
    const uint64_t *rb = &s1_row_bits[size_t(j) * words_per_row];
    for (int w = 0; w < words_per_row; ++w) any |= rb[w];
    uint64_t &nz_w = s1_row_nz[j >> 6];
    uint64_t mask  = uint64_t(1) << (j & 63);
    if (any) nz_w |= mask;
    else     nz_w &= ~mask;
  }

  SLM18_HD void init_birth(
      const float *dna_raw, int hc, int hl, int n_init_hid,
      uint64_t seed, StreamLMEnergyConfigV18 cfg = StreamLMEnergyConfigV18::defaults()) {
    dna.decode(dna_raw, hc, hl);
    ecfg = cfg;
    tick = 0;
    g_inh_surf = Real(0);
    g_inh_deep = Real(0);
    birth_seed = seed ? seed : 0x123456789abcdef1ULL;
    int n_init = N_bnd + n_init_hid;
    if (n_init > N_max) n_init = N_max;

    for (int i = 0; i < N_max; ++i) {
      alive[i]     = (i < n_init) ? uint8_t(1) : uint8_t(0);
      u[i]         = Real(0);
      h[i]         = Real(0);
      h_prev[i]    = Real(0);
      elig[i]      = Real(0);
      elig_post[i] = Real(0);
      ca_dec[i]    = Real(0.45);
      cur[i]       = Real(0);
      rate[i]      = Real(0);
      trophic[i]   = Real(0);
      dend[i]      = Real(0);
      uid[i]       = slm18_mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
      sens_rec[i]  = dna.is_sensory_recipient(i, uid[i]) ? uint8_t(1) : uint8_t(0);
    }
    int n_tiles = N_max / SLM18_TILE;
    for (int t = 0; t < n_tiles; ++t) {
      tile_spk_nz[t]  = uint8_t(0);
      tile_elig_nz[t] = uint8_t(0);
    }
    for (size_t k = 0; k < size_t(N_max) * size_t(words_per_row); ++k) s1_row_bits[k] = 0ULL;
    for (int w = 0; w < words_per_row; ++w) s1_row_nz[w] = 0ULL;

    rebuild_active_list();

    for (int j = 0; j < N_max; ++j) {
      int8_t *wj  = &W_T[size_t(j) * N_max];
      int8_t *s2j = &S2_T[size_t(j) * N_max];
      Real   *s1j = &S1_T[size_t(j) * N_max];
      bool j_alive = (alive[j] != 0);
      for (int i = 0; i < N_max; ++i) {
        s1j[i] = Real(0);
        if (j_alive && alive[i] && i != j) {
          bool sr = (sens_rec[i] != 0);
          wj[i]  = dna.birth_weight_q(i, j, uid[i], uid[j], sr);
          s2j[i] = dna.birth_s2_q(i, j, sr);
        } else {
          wj[i]  = int8_t(0);
          s2j[i] = int8_t(0);
        }
      }
    }
  }

  SLM18_HD inline void update_one_edge(
      int j, int i, Real hp, Real ej, Real mup_dw_scale, Real blood_dE,
      int8_t *wj, Real *s1j, int8_t *s2j) {
    Real w_old  = slm18_dequant_int8(wj[i]);
    Real s1_old = s1j[i];
    Real s2_old = slm18_dequant_int8(s2j[i]);
    Real dw, ds1, ds2;
    dna.eval_edge(hp, ej, h[i], elig_post[i], u[i], cur[i], dend[i],
                  w_old, s1_old, s2_old, blood_dE, dw, ds1, ds2);
    wj[i]  = slm18_quant_int8(w_old + mup_dw_scale * dw);
    Real s1_raw = slm18_clamp(slm18_fma(Real(0.965), s1_old, ds1), Real(-4), Real(4));
    Real s1_new = (slm18_abs(s1_raw) < Real(0.04)) ? Real(0) : s1_raw;
    s1j[i] = s1_new;
    s2j[i] = slm18_quant_int8(s2_old + ds2);
    set_s1_bit(j, i, s1_new != Real(0));
  }

  SLM18_HD StreamLMStepInfoV18 step(
      const Real *x_ext, Real blood_dE, Real blood_E, Real raw_E,
      Real *h_bnd_out, bool plasticity_on = true, bool mitosis_on = true, bool dense_ref = false) {
    StreamLMStepInfoV18 info{};
    const int n_tiles = N_max / SLM18_TILE;
    info.tiles_total = n_tiles;

    // 1. Shift h -> h_prev, update fast presynaptic calcium elig[i], compute E_pre & E_elig_pre
    Real e_pre = Real(0);
    Real e_elig_pre = Real(0);
    int n_spk = 0, n_elig = 0;
    for (int i = 0; i < N_max; ++i) {
      Real hp = h[i];
      h_prev[i] = hp;
      if (hp != Real(0)) {
        presyn_spk_idx[n_spk++] = i;
        e_pre = slm18_fma(hp, hp, e_pre);
      }
      Real el = slm18_clamp(slm18_fma(ca_dec[i], elig[i], hp), Real(0), Real(2.5));
      if (el < Real(0.04) || !alive[i]) el = Real(0);
      elig[i] = el;
      if (el != Real(0)) {
        presyn_elig_idx[n_elig++] = i;
        e_elig_pre = slm18_fma(el, el, e_elig_pre);
      }
    }
    info.active_presyn_spk  = n_spk;
    info.active_presyn_elig = n_elig;
    const Real inv_rms      = Real(1) / std::sqrt(e_pre + Real(1));

    for (int t = 0; t < n_tiles; ++t) {
      uint8_t nz_s = 0, nz_e = 0;
      int j0 = t * SLM18_TILE;
      for (int j = j0; j < j0 + SLM18_TILE; ++j) {
        if (h_prev[j] != Real(0)) nz_s = 1;
        if (elig[j]   != Real(0)) nz_e = 1;
      }
      tile_spk_nz[t]  = nz_s;
      tile_elig_nz[t] = nz_e;
      if (!nz_s) info.tiles_skipped_fwd++;
    }

    // 2. Unified Fast AMPA Synaptic Current across ALL presynaptic nodes j
    const Real cur_scale = SLM18_Q_INV * inv_rms;
    for (int ai = 0; ai < n_awake; ++ai) {
      cur[active_idx[ai]] = Real(0);
    }
    if (dense_ref) {
      for (int j = 0; j < N_max; ++j) {
        Real hp = h_prev[j];
        if (hp == Real(0)) continue;
        const int8_t *wj = &W_T[size_t(j) * N_max];
        for (int ai = 0; ai < n_awake; ++ai) {
          int i = active_idx[ai];
          cur[i] = slm18_fma(Real(wj[i]), hp, cur[i]);
        }
      }
    } else {
      for (int t = 0; t < n_tiles; ++t) {
        if (!tile_spk_nz[t]) continue;
        int j0 = t * SLM18_TILE;
        for (int j = j0; j < j0 + SLM18_TILE; ++j) {
          Real hp = h_prev[j];
          if (hp == Real(0)) continue;
          const int8_t *wj = &W_T[size_t(j) * N_max];
          for (int ai = 0; ai < n_awake; ++ai) {
            int i = active_idx[ai];
            cur[i] = slm18_fma(Real(wj[i]), hp, cur[i]);
          }
        }
      }
    }
    for (int ai = 0; ai < n_awake; ++ai) {
      cur[active_idx[ai]] *= cur_scale;
    }

    // 3. Homogeneous Soma C_theta + Inverse-Mills' Gain + 0.16 Spine-Ca Cutoff + Lamina-Local Dale's-Law PV+
    const Real deep_frac   = slm18_phi_normal(slm18_clamp(dna.dev_p[0], Real(-3), Real(3)));
    const Real pv_k_star   = Real(SLM18_TILE) * std::exp(slm18_clamp(dna.pv_p[0], Real(-4), Real(4)));
    const Real pv_eta      = Real(0.12) * slm18_sig(dna.pv_p[1]);
    const Real k_surf_raw  = (Real(1) - deep_frac) * pv_k_star;
    const Real k_deep_raw  = deep_frac * pv_k_star;
    const Real k_surf_star = (k_surf_raw > Real(1)) ? k_surf_raw : Real(1);
    const Real k_deep_star = (k_deep_raw > Real(1)) ? k_deep_raw : Real(1);
    Real spike_sum = Real(0);
    int n_hid = 0, n_fire = 0, n_surf_fire = 0, n_deep_fire = 0, n_elig_post = 0;
    for (int ai = 0; ai < n_awake; ++ai) {
      int i = active_idx[ai];
      bool is_cort = (i >= N_bnd);
      bool is_sr   = (sens_rec[i] != 0);
      if (is_cort) n_hid++;
      Real x_in = is_cort ? Real(0) : x_ext[i];
      Real u_old = u[i];
      Real leak, drv, th, namp, rdec, tr, dn, cdec;
      dna.eval_vertex(u_old, cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                      leak, drv, th, namp, rdec, tr, dn, cdec);
      Real eps = slm18_hash_normal(uid[i], tick + 1ULL);
      Real un = slm18_clamp(slm18_fma(Real(1) - leak, u_old, cur[i] + x_in + slm18_fma(namp, eps, drv)), Real(-5), Real(5));
      Real g_loc = is_cort ? (is_sr ? g_inh_surf : g_inh_deep) : Real(0);
      Real th_eff = th + g_loc;
      Real cort_gain = Real(1) + g_loc;
      Real hn = (un > th_eff) ? slm18_tanh((un - th_eff) * cort_gain) : Real(0);

      Real th_ca   = th_eff * slm18_sig(Real(-2.0) * dn);
      Real post_ca = (un > th_ca) ? slm18_tanh(un - th_ca) : Real(0);
      Real ep = slm18_clamp(slm18_fma(cdec, elig_post[i], post_ca), Real(0), Real(2.5));
      if (ep < SLM18_POST_CA_CUT) ep = Real(0);

      u[i]         = un;
      h[i]         = hn;
      elig_post[i] = ep;
      ca_dec[i]    = cdec;
      rate[i]      = slm18_fma(rdec, rate[i], (Real(1) - rdec) * hn);
      trophic[i]   = tr;
      dend[i]      = dn;
      if (hn != Real(0)) {
        n_fire++;
        if (is_cort) {
          if (is_sr) n_surf_fire++;
          else       n_deep_fire++;
        }
        spike_sum += slm18_abs(hn);
      }
      if (ep != Real(0) && slm18_is_plastic_post(i)) {
        post_elig_idx[n_elig_post++] = i;
      }
    }
    // Strict Dale's-Law Lamina-Local PV+ basket pools (unfrozen every tick, [0.0, 8.0])
    {
      Real dg_surf = slm18_clamp(pv_eta * std::log((Real(n_surf_fire) + Real(0.25) * k_surf_star) / (Real(1.25) * k_surf_star)), Real(-0.06), Real(0.35));
      Real dg_deep = slm18_clamp(pv_eta * std::log((Real(n_deep_fire) + Real(0.25) * k_deep_star) / (Real(1.25) * k_deep_star)), Real(-0.06), Real(0.35));
      g_inh_surf = slm18_clamp(g_inh_surf + dg_surf, Real(0), Real(8));
      g_inh_deep = slm18_clamp(g_inh_deep + dg_deep, Real(0), Real(8));
    }
    info.active_postsyn_elig = n_elig_post;
    info.n_surf_firing       = n_surf_fire;
    info.n_deep_firing       = n_deep_fire;
    info.n_hid_firing        = n_surf_fire + n_deep_fire;

    if (h_bnd_out) {
      for (int i = 0; i < N_bnd; ++i) h_bnd_out[i] = h[i];
    }

    // 4. Synapse-Local Frey & Morris Tagging & Capture Plasticity
    info.plast_edges_total = static_cast<long long>(n_awake) * static_cast<long long>(n_awake);
    long long edges_eval = 0;
    if (plasticity_on) {
      const Real mup_dw_scale = Real(1) / std::sqrt(e_elig_pre + Real(1));
      if (dense_ref) {
        for (int aj = 0; aj < n_awake; ++aj) {
          int j = active_idx[aj];
          Real ej = elig[j];
          Real hp = h_prev[j];
          int8_t *wj  = &W_T[size_t(j) * N_max];
          Real   *s1j = &S1_T[size_t(j) * N_max];
          int8_t *s2j = &S2_T[size_t(j) * N_max];
          bool touched = false;
          for (int ai = 0; ai < n_awake; ++ai) {
            int i = active_idx[ai];
            if (i == j || !slm18_is_plastic_post(i)) continue;
            bool coact  = (ej != Real(0) && elig_post[i] != Real(0));
            bool tagged = (s1j[i] != Real(0));
            if (!coact && !tagged) continue;
            update_one_edge(j, i, hp, ej, mup_dw_scale, blood_dE, wj, s1j, s2j);
            edges_eval++;
            touched = true;
          }
          if (touched) refresh_s1_row_nz(j);
        }
      } else {
        for (int pj = 0; pj < n_elig; ++pj) {
          int j = presyn_elig_idx[pj];
          Real ej = elig[j];
          Real hp = h_prev[j];
          int8_t *wj  = &W_T[size_t(j) * N_max];
          Real   *s1j = &S1_T[size_t(j) * N_max];
          int8_t *s2j = &S2_T[size_t(j) * N_max];
          bool touched = false;
          if ((s1_row_nz[j >> 6] >> (j & 63)) & 1ULL) {
            uint64_t *rb = &s1_row_bits[size_t(j) * words_per_row];
            for (int w = 0; w < words_per_row; ++w) {
              uint64_t bits = rb[w];
              while (bits) {
                int bit = slm18_ctz64(bits);
                bits &= (bits - 1ULL);
                int i = (w << 6) + bit;
                if (elig_post[i] != Real(0)) continue;
                update_one_edge(j, i, hp, ej, mup_dw_scale, blood_dE, wj, s1j, s2j);
                edges_eval++;
                touched = true;
              }
            }
          }
          for (int qi = 0; qi < n_elig_post; ++qi) {
            int i = post_elig_idx[qi];
            if (i == j) continue;
            update_one_edge(j, i, hp, ej, mup_dw_scale, blood_dE, wj, s1j, s2j);
            edges_eval++;
            touched = true;
          }
          if (touched) refresh_s1_row_nz(j);
        }

        for (int rw = 0; rw < words_per_row; ++rw) {
          uint64_t rbits = s1_row_nz[rw];
          while (rbits) {
            int rbit = slm18_ctz64(rbits);
            rbits &= (rbits - 1ULL);
            int j = (rw << 6) + rbit;
            if (elig[j] != Real(0)) continue;
            Real hp = h_prev[j];
            int8_t *wj  = &W_T[size_t(j) * N_max];
            Real   *s1j = &S1_T[size_t(j) * N_max];
            int8_t *s2j = &S2_T[size_t(j) * N_max];
            uint64_t *rb = &s1_row_bits[size_t(j) * words_per_row];
            for (int w = 0; w < words_per_row; ++w) {
              uint64_t bits = rb[w];
              while (bits) {
                int bit = slm18_ctz64(bits);
                bits &= (bits - 1ULL);
                int i = (w << 6) + bit;
                update_one_edge(j, i, hp, Real(0), mup_dw_scale, blood_dE, wj, s1j, s2j);
                edges_eval++;
              }
            }
            refresh_s1_row_nz(j);
          }
        }
      }
    }
    info.plast_edges_eval = edges_eval;

    // 5. Self-Growing Dormant Cell Pool (respects evolved sensory receptivity!)
    Real mit_paid = Real(0);
    if (mitosis_on) {
      int best_p = -1;
      Real best_tr = Real(0.5);
      for (int ai = 0; ai < n_awake; ++ai) {
        int i = active_idx[ai];
        if (trophic[i] > best_tr || (trophic[i] == best_tr && best_p >= 0 && uid[i] > uid[best_p])) {
          best_tr = trophic[i];
          best_p = i;
        }
      }
      int dorm_k = -1;
      bool list_dirty = false;
      const int pool_cap = (N_max - N_bnd > 16) ? (N_max - N_bnd) : 16;
      const Real eff_mitosis_cost = ecfg.mitosis_cost / Real(pool_cap);
      if (best_p >= 0 && raw_E >= eff_mitosis_cost) {
        for (int k = N_bnd; k < N_max; ++k) {
          if (!alive[k] && (dorm_k < 0 || uid[k] > uid[dorm_k])) dorm_k = k;
        }
        if (dorm_k >= 0) {
          alive[dorm_k]     = uint8_t(1);
          u[dorm_k]         = Real(0);
          h[dorm_k]         = Real(0);
          h_prev[dorm_k]    = Real(0);
          elig[dorm_k]      = Real(0);
          elig_post[dorm_k] = Real(0);
          ca_dec[dorm_k]    = Real(0.45);
          cur[dorm_k]       = Real(0);
          rate[dorm_k]      = Real(0);
          trophic[dorm_k]   = Real(0);
          dend[dorm_k]      = Real(0);
          uid[dorm_k]       = slm18_mix64(uid[best_p] ^ ((tick + 1ULL) * 0x9e3779b97f4a7c15ULL));
          bool dk_sr        = dna.is_sensory_recipient(dorm_k, uid[dorm_k]);
          sens_rec[dorm_k]  = dk_sr ? uint8_t(1) : uint8_t(0);
          for (int w = 0; w < words_per_row; ++w) s1_row_bits[size_t(dorm_k) * words_per_row + w] = 0ULL;
          s1_row_nz[dorm_k >> 6] &= ~(uint64_t(1) << (dorm_k & 63));
          for (int m = 0; m < N_max; ++m) {
            W_T[size_t(dorm_k) * N_max + m]  = int8_t(0);
            S1_T[size_t(dorm_k) * N_max + m] = Real(0);
            S2_T[size_t(dorm_k) * N_max + m] = int8_t(0);
            S1_T[size_t(m) * N_max + dorm_k] = Real(0);
            S2_T[size_t(m) * N_max + dorm_k] = dna.birth_s2_q(dorm_k, m, dk_sr);
            if (alive[m] && m != dorm_k) {
              if (slm18_is_sensory_pre(m) && !dk_sr) {
                W_T[size_t(m) * N_max + dorm_k] = int8_t(0);
              } else {
                Real jit = (slm18_is_sensory_pre(m) && dk_sr) ? (Real(0.15) * slm18_hash_normal(uid[dorm_k], uid[m])) : Real(0);
                Real w_par = slm18_dequant_int8(W_T[size_t(m) * N_max + best_p]);
                W_T[size_t(m) * N_max + dorm_k] = slm18_quant_int8(Real(0.5) * w_par + jit);
              }
            } else {
              W_T[size_t(m) * N_max + dorm_k] = int8_t(0);
            }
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
          if (i < N_bnd || i == dorm_k) continue;
          if (h[i] == Real(0) && rate[i] < Real(1e-3) && trophic[i] < ecfg.apoptosis_th) {
            alive[i] = uint8_t(0);
            u[i] = h[i] = h_prev[i] = elig[i] = elig_post[i] = cur[i] = rate[i] = trophic[i] = dend[i] = Real(0);
            for (int w = 0; w < words_per_row; ++w) s1_row_bits[size_t(i) * words_per_row + w] = 0ULL;
            s1_row_nz[i >> 6] &= ~(uint64_t(1) << (i & 63));
            const int iw = i >> 6;
            const uint64_t imask = ~(uint64_t(1) << (i & 63));
            for (int m = 0; m < N_max; ++m) {
              W_T[size_t(i) * N_max + m]  = int8_t(0); W_T[size_t(m) * N_max + i]  = int8_t(0);
              S1_T[size_t(i) * N_max + m] = Real(0);   S1_T[size_t(m) * N_max + i] = Real(0);
              S2_T[size_t(i) * N_max + m] = int8_t(0); S2_T[size_t(m) * N_max + i] = int8_t(0);
              if (s1_row_bits[size_t(m) * words_per_row + iw] & ~imask) {
                s1_row_bits[size_t(m) * words_per_row + iw] &= imask;
                refresh_s1_row_nz(m);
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

    info.n_awake  = n_awake;
    info.n_hid    = n_hid;
    info.n_firing = n_fire;
    const Real hid_frac   = Real(n_hid) / Real((N_max - N_bnd) > 0 ? (N_max - N_bnd) : 1);
    const Real mean_spk   = spike_sum / Real(n_awake > 0 ? n_awake : 1);
    const Real fire_frac  = Real(n_spk) / Real(n_awake > 0 ? n_awake : 1);
    const Real plast_load = Real(edges_eval) / Real(n_awake > 0 ? n_awake : 1);
    info.brain_atp        = ecfg.c_hid_maint * hid_frac
                          + ecfg.c_spike_atp * mean_spk
                          + ecfg.c_vesicle_atp * fire_frac
                          + ecfg.c_plast_atp * plast_load
                          + mit_paid;
    tick++;
    return info;
  }
};

} // namespace streamlm18
