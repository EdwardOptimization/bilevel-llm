#pragma once
// ============================================================================
// StreamLM v58 — Universal 8D O(8)-Rotated UTF-8 Byte-Wave Bus:
//   * Clean 3-Tile Boundary Layout (SLM58_N_BND = 48 = 3 * 16):
//       [0..15]  8D Opponent Push-Pull Byte-Wave Cochlea (SLM58_N_COCH = 16)
//       [16..31] 8D Agonist-Antagonist Vocal Articulators (SLM58_OFF_PHON = 16, SLM58_N_PHON = 16)
//       [32..35] 4 Speaker Timbre Fibers (SLM58_OFF_SPK = 32, SLM58_N_SPK = 4; [36..47] quiet pad)
//   * Zero SplitMix64 cochlea hash, zero hardcoded action byte table, zero trig proprioception,
//     zero dead glottis, permanent zero vocal clamp (x_ext[16..31] === 0).
//   * Neuron-level O(N) spike-conserving Dale dual cotransmission (cur_0, cur_1)
//     over 1-byte/synapse W_T (required_i8_count(N) = N * N):
//       C_theta: SLM58_C_IN = 7 + U_DIM, SLM58_C_OUT = 7 + 2*U_DIM (adds I_1 & tx_o)
//       L_phi:   SLM58_L_IN = 12,        SLM58_L_OUT = 3           (adds cur1_post)
//       663 floats = 2,652 B @ H=16, u_dim=4 (519 floats = 2,076 B @ u_dim=1)
//   * Complexity invariant: branches <= 70 <= 72 <= 77 (-7 vs v16), floats <= 36 <= 37 <= 66 (-30 vs v16).
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef SLM58_HD
#if defined(__CUDACC__)
#define SLM58_HD __host__ __device__
#else
#define SLM58_HD
#endif
#endif

namespace streamlm41 {

#ifdef SLM58_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int  SLM58_TILE        = 16;
static constexpr int  SLM58_N_BND       = 48;
static constexpr int  SLM58_WAVE_DIM    = 8;
static constexpr int  SLM58_N_COCH      = 16;
static constexpr int  SLM58_OFF_PHON    = 16;
static constexpr int  SLM58_N_PHON      = 16;
static constexpr int  SLM58_OFF_SPK     = 32;
static constexpr int  SLM58_N_SPK       = 4;

#ifndef SLM58_U_DIM
#define SLM58_U_DIM 4
#endif

static constexpr int  SLM58_C_IN        = 7 + SLM58_U_DIM;
static constexpr int  SLM58_C_OUT       = 7 + 2 * SLM58_U_DIM;
static constexpr int  SLM58_L_IN        = 12;
static constexpr int  SLM58_L_OUT       = 3;
static constexpr int  SLM58_MAX_H       = 96;
static constexpr int  SLM58_MAX_NODES   = 16384;
static constexpr int  SLM58_MAX_SEQ_LEN = 3;

static constexpr int  SLM58_Q_MAX       = 127;
static constexpr Real SLM58_W_BOUND     = Real(4.0);
static constexpr Real SLM58_Q_SCALE     = Real(31.75);
static constexpr Real SLM58_Q_INV       = Real(4.0 / 127.0);
static constexpr Real SLM58_POST_CA_CUT = SLM58_Q_INV;
static constexpr Real SLM58_ELIG_CAP    = SLM58_W_BOUND;

SLM58_HD static inline Real slm58_clamp(Real x, Real lo, Real hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
SLM58_HD static inline Real slm58_abs(Real x) { return x < Real(0) ? -x : x; }
SLM58_HD static inline Real slm58_fma(Real a, Real b, Real c) {
#if defined(__CUDA_ARCH__) && !defined(SLM58_USE_DOUBLE)
  return __fmaf_rn(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}
SLM58_HD static inline Real slm58_tanh(Real x) {
  Real xc = slm58_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SLM58_USE_DOUBLE)
  return tanhf(xc);
#else
  return std::tanh(xc);
#endif
}
SLM58_HD static inline Real slm58_sig(Real x) {
  Real xc = slm58_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SLM58_USE_DOUBLE)
  return 1.0f / (1.0f + expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
SLM58_HD static inline Real slm58_silu(Real z) { return z * slm58_sig(z); }
SLM58_HD static inline Real slm58_softplus(Real x) {
  if (x > Real(16)) return x;
#if defined(__CUDA_ARCH__) && !defined(SLM58_USE_DOUBLE)
  if (x < -16.0f) return expf(x);
  return log1pf(expf(x));
#else
  if (x < Real(-16)) return std::exp(x);
  return std::log1p(std::exp(x));
#endif
}
SLM58_HD static inline int slm58_ctz64(uint64_t x) {
#if defined(__CUDA_ARCH__)
  return __ffsll(static_cast<long long>(x)) - 1;
#else
  return __builtin_ctzll(x);
#endif
}

// Exact IEEE round-half-to-even int8_nearest quantization matching PyTorch torch.round()
SLM58_HD static inline int8_t slm58_quant_int8(Real v) {
  Real vc = slm58_clamp(v, -SLM58_W_BOUND, SLM58_W_BOUND);
  Real qf;
#if defined(__CUDA_ARCH__) && !defined(SLM58_USE_DOUBLE)
  qf = rintf(vc * 31.75f);
#elif !defined(SLM58_USE_DOUBLE)
  qf = std::nearbyintf(vc * 31.75f);
#else
  qf = std::nearbyint(vc * 31.75);
#endif
  int qi = int(qf);
  return static_cast<int8_t>(qi);
}
SLM58_HD static inline Real slm58_dequant_int8(int8_t q) {
  return Real(q) * SLM58_Q_INV;
}

SLM58_HD static inline uint64_t slm58_mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
SLM58_HD static inline uint64_t slm58_stream_seed(uint64_t base_seed, int stream_idx) {
  return slm58_mix64(base_seed ^ (uint64_t(stream_idx + 1) * 0x9e3779b97f4a7c15ULL));
}
SLM58_HD static inline Real slm58_hash_u01(uint64_t k1, uint64_t k2) {
  uint64_t a = slm58_mix64(k1 ^ (k2 * 0x9e3779b97f4a7c15ULL));
  return Real(a >> 40) * Real(1.0 / 16777216.0);
}
SLM58_HD static inline Real slm58_hash_normal(uint64_t k1, uint64_t k2) {
  uint64_t a = slm58_mix64(k1 ^ (k2 * 0x9e3779b97f4a7c15ULL));
  uint64_t b = slm58_mix64(a + 0x9e3779b97f4a7c15ULL);
  Real u1 = Real(a >> 40) * Real(1.0 / 16777216.0);
  Real u2 = Real(b >> 40) * Real(1.0 / 16777216.0);
  if (u1 < Real(1e-6)) u1 = Real(1e-6);
  return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
}

// Plastic postsynaptic targets: [16..31] vocal motor articulators, [48..N_max) cortex
SLM58_HD static inline bool slm58_is_plastic_post(int i) {
  return (i >= SLM58_OFF_PHON && i < SLM58_OFF_SPK) || (i >= SLM58_N_BND);
}

// Sensory presynaptic sources: [0..15] push-pull cochlea, [32..35] speaker timbre
SLM58_HD static inline bool slm58_is_sensory_pre(int j) {
  return (j < SLM58_OFF_PHON) || (j >= SLM58_OFF_SPK && j < SLM58_OFF_SPK + SLM58_N_SPK);
}

// Pure-2-Cell Variable-Width Digital DNA + Dale Cotransmission + Evolved S1 Decay (1) + PV+ (2) + Morphogenesis (4):
//   H_c=16, H_l=16, u_dim=4 -> 663 floats = 2,652 B (u_dim=1 -> 519 floats = 2,076 B)
struct StreamLMDNAv58 {
  int H_c;
  int H_l;
  Real c_w1[SLM58_MAX_H * SLM58_C_IN];
  Real c_w2[SLM58_C_OUT * SLM58_MAX_H];
  Real l_w1[SLM58_MAX_H * SLM58_L_IN];
  Real l_w2[SLM58_L_OUT * SLM58_MAX_H];
  Real s1_p;
  Real pv_p[2];
  Real dev_p[4]; // [0]=sens_th, [1]=sens_scale, [2]=cc_sparsity, [3]=cc_scale

  SLM58_HD static inline int float_count(int hc, int hl) {
    return hc * (SLM58_C_IN + SLM58_C_OUT) + hl * (SLM58_L_IN + SLM58_L_OUT) + 7;
  }
  SLM58_HD static inline int byte_count(int hc, int hl) {
    return float_count(hc, hl) * 4;
  }

  SLM58_HD void decode(const float *raw, int hc, int hl) {
    H_c = hc;
    H_l = hl;
    int off = 0;
    for (int i = 0; i < H_c * SLM58_C_IN; ++i)  c_w1[i] = Real(raw[off++]);
    for (int i = 0; i < SLM58_C_OUT * H_c; ++i) c_w2[i] = Real(raw[off++]);
    for (int i = 0; i < H_l * SLM58_L_IN; ++i)  l_w1[i] = Real(raw[off++]);
    for (int i = 0; i < SLM58_L_OUT * H_l; ++i) l_w2[i] = Real(raw[off++]);
    s1_p     = Real(raw[off++]);
    pv_p[0]  = Real(raw[off++]);
    pv_p[1]  = Real(raw[off++]);
    dev_p[0] = Real(raw[off++]);
    dev_p[1] = Real(raw[off++]);
    dev_p[2] = Real(raw[off++]);
    dev_p[3] = Real(raw[off++]);
  }

  SLM58_HD inline bool is_sensory_recipient(int i, uint64_t uid_i) const {
    if (i < SLM58_N_BND) return false;
    Real sens_th = slm58_clamp(dev_p[0], Real(-3), Real(3));
    return slm58_hash_normal(uid_i, 0x5E45ULL) > sens_th;
  }

  // Tabula-rasa motor birth (exact v53 parity): W[motor <- *] === 0 at t = 0 across all widths N;
  // vocal motors [16..31] remain 100% plastic during lifetime via slm58_is_plastic_post(i).
  SLM58_HD inline int8_t birth_weight_q(int i, int j, uint64_t uid_i, uint64_t uid_j, bool i_is_sens_rec) const {
    if (i < SLM58_N_BND || j == i) return int8_t(0);
    if (slm58_is_sensory_pre(j)) {
      if (!i_is_sens_rec) return int8_t(0);
      Real sens_sig = slm58_softplus(dev_p[1]);
      return slm58_quant_int8(sens_sig * slm58_hash_normal(uid_i, uid_j));
    }
    if (j >= SLM58_N_BND) {
      Real cc_p = Real(0.20) * slm58_sig(-dev_p[2]);
      if (slm58_hash_u01(uid_i, uid_j ^ 0xCC01ULL) < cc_p) {
        Real cc_sig = Real(0.5) * slm58_sig(dev_p[3]);
        return slm58_quant_int8(cc_sig * slm58_hash_normal(uid_i ^ 0x99ULL, uid_j));
      }
    }
    return int8_t(0);
  }

  SLM58_HD inline void eval_vertex(
      const Real *u_vec, Real I_0, Real I_1, Real h_prev_i,
      Real rate_i, Real blood_dE, Real blood_E,
      Real *leak_o, Real *drive_o, Real &th_o,
      Real &noise_o, Real &rdec_o, Real &tx_o, Real &trophic_o, Real &dend_o, Real &cadec_o) const {
    Real x[SLM58_C_IN];
    for (int k = 0; k < SLM58_U_DIM; ++k) x[k] = u_vec[k];
    x[SLM58_U_DIM + 0] = I_0;
    x[SLM58_U_DIM + 1] = I_1;
    x[SLM58_U_DIM + 2] = h_prev_i;
    x[SLM58_U_DIM + 3] = rate_i;
    x[SLM58_U_DIM + 4] = blood_dE;
    x[SLM58_U_DIM + 5] = blood_E;
    x[SLM58_U_DIM + 6] = Real(1);
    Real o[SLM58_C_OUT];
    for (int q = 0; q < SLM58_C_OUT; ++q) o[q] = Real(0);
    for (int h = 0; h < H_c; ++h) {
      const Real *wh = &c_w1[h * SLM58_C_IN];
      Real z = Real(0);
      for (int j = 0; j < SLM58_C_IN; ++j) z = slm58_fma(wh[j], x[j], z);
      Real a = slm58_silu(z);
      for (int q = 0; q < SLM58_C_OUT; ++q) o[q] = slm58_fma(c_w2[q * H_c + h], a, o[q]);
    }
    for (int k = 0; k < SLM58_U_DIM; ++k) {
      leak_o[k]  = slm58_sig(o[k]);
      drive_o[k] = o[SLM58_U_DIM + k];
    }
    const int ob = 2 * SLM58_U_DIM;
    th_o      = slm58_softplus(o[ob + 0]);
    Real ns   = slm58_sig(o[ob + 1]);
    noise_o   = ns * ns;
    rdec_o    = slm58_sig(o[ob + 2]);
    tx_o      = slm58_sig(o[ob + 3]);
    trophic_o = o[ob + 4];
#ifdef SLM58_NO_DENDRITE
    dend_o    = Real(0);
#else
    dend_o    = slm58_tanh(o[ob + 5]);
#endif
    cadec_o   = slm58_sig(o[ob + 6]);
  }

  SLM58_HD inline void eval_edge(
      Real h_pre, Real elig_pre, Real h_post, Real elig_post,
      Real u_post, Real cur0_post, Real cur1_post, Real dend_post,
      Real w_ij, Real s1_ij, Real blood_dE,
      Real &dw_o, Real &ds1_o, Real &s1_dec_o) const {
    Real ep_scale    = slm58_tanh(SLM58_ELIG_CAP * elig_pre);
    Real coact_gate  = ep_scale * slm58_tanh(SLM58_ELIG_CAP * elig_post);
    Real tag_gate    = slm58_tanh(SLM58_ELIG_CAP * slm58_abs(s1_ij));
    Real active_gate = slm58_clamp(coact_gate + tag_gate, Real(0), Real(1));

    Real x[SLM58_L_IN] = {
      h_pre, elig_pre, h_post, elig_post,
      u_post, cur0_post, cur1_post, dend_post,
      w_ij, s1_ij, blood_dE, Real(1)
    };
    Real o[SLM58_L_OUT] = {Real(0), Real(0), Real(0)};
    for (int h = 0; h < H_l; ++h) {
      const Real *wh = &l_w1[h * SLM58_L_IN];
      Real z = Real(0);
      for (int j = 0; j < SLM58_L_IN; ++j) z = slm58_fma(wh[j], x[j], z);
      Real a = slm58_silu(z);
      for (int q = 0; q < SLM58_L_OUT; ++q) o[q] = slm58_fma(l_w2[q * H_l + h], a, o[q]);
    }
    dw_o     = active_gate * SLM58_W_BOUND * slm58_tanh(o[0]);
    ds1_o    = coact_gate  * slm58_tanh(o[1]);
    s1_dec_o = slm58_sig(s1_p + o[2]);
  }
};

struct StreamLMEnergyConfigV58 {
  Real E_init;
  Real E_cap;
  Real E_export;
  Real E_food;
  Real E_food_2hop;
  Real E_food_3hop;
  Real E_toxin;
  Real C_basal;
  Real C_speak_ATP;
  Real c_hid_maint;
  Real c_spike_atp;
  Real c_vesicle_atp;
  Real c_plast_atp;
  Real mitosis_cost;
  Real apoptosis_th;

  SLM58_HD static inline StreamLMEnergyConfigV58 defaults() {
    return {
      Real(100.0),  // E_init
      Real(300.0),  // E_cap
      Real(140.0),  // E_export
      Real(26.0),   // E_food
      Real(26.0),   // E_food_2hop
      Real(26.0),   // E_food_3hop
      Real(22.0),   // E_toxin
      Real(0.052),  // C_basal
      Real(0.18),   // C_speak_ATP
      Real(0.012),  // c_hid_maint
      Real(0.040),  // c_spike_atp
      Real(0.025),  // c_vesicle_atp
      Real(0.004),  // c_plast_atp (Attwell-Laughlin plasticity tagging metabolic cost)
      Real(4.0),    // mitosis_cost
      Real(-2.5)    // apoptosis_th
    };
  }
};

struct StreamLMStepInfoV58 {
  Real brain_atp;
  int  n_awake;
  int  n_hid;
  int  n_firing;
  int  n_hid_firing;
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

struct StreamLMBrainV58 {
  StreamLMDNAv58 dna;
  StreamLMEnergyConfigV58 ecfg;
  int N_bnd;
  int N_max;
  int words_per_row;
  int n_awake;
  Real g_inh;
  int active_idx[SLM58_MAX_NODES];
  int presyn_spk_idx[SLM58_MAX_NODES];
  int presyn_elig_idx[SLM58_MAX_NODES];
  int post_elig_idx[SLM58_MAX_NODES];
  Real th_buf[SLM58_MAX_NODES];
  Real rdec_buf[SLM58_MAX_NODES];
  Real tx_buf[SLM58_MAX_NODES];
  Real pv_cand[SLM58_MAX_NODES];
  uint64_t tick;
  uint64_t birth_seed;

  int8_t   *W_T;
  Real     *S1_T;
  Real     *u;
  Real     *h;
  Real     *h1;
  Real     *h_prev;
  Real     *h_prev_1;
  Real     *elig;
  Real     *elig_post;
  Real     *ca_dec;
  Real     *cur_0;
  Real     *cur_1;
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

  SLM58_HD static inline int calc_words_per_row(int n_max) {
    return (n_max + 63) / 64;
  }
  SLM58_HD static inline size_t required_i8_count(int n_max) {
    return size_t(n_max) * size_t(n_max);
  }
  SLM58_HD static inline size_t required_real_count(int n_max) {
    return size_t(1) * size_t(n_max) * size_t(n_max) + size_t(12 + SLM58_U_DIM) * size_t(n_max);
  }
  SLM58_HD static inline size_t required_u64_count(int n_max) {
    size_t wpr = size_t(calc_words_per_row(n_max));
    return size_t(n_max) + size_t(n_max) * wpr + wpr;
  }
  SLM58_HD static inline size_t required_u8_count(int n_max) {
    return size_t(2 * n_max + 2 * (n_max / SLM58_TILE));
  }

  SLM58_HD void bind_arena(
      int n_bnd, int n_max,
      int8_t *i8_slab, Real *real_slab, uint64_t *u64_slab, uint8_t *u8_slab) {
    N_bnd         = n_bnd;
    N_max         = n_max;
    words_per_row = calc_words_per_row(n_max);
    size_t nn     = size_t(n_max) * size_t(n_max);
    W_T          = i8_slab;

    S1_T         = real_slab; real_slab += nn;
    u            = real_slab; real_slab += size_t(SLM58_U_DIM) * size_t(n_max);
    h            = real_slab; real_slab += n_max;
    h1           = real_slab; real_slab += n_max;
    h_prev       = real_slab; real_slab += n_max;
    h_prev_1     = real_slab; real_slab += n_max;
    elig         = real_slab; real_slab += n_max;
    elig_post    = real_slab; real_slab += n_max;
    ca_dec       = real_slab; real_slab += n_max;
    cur_0        = real_slab; real_slab += n_max;
    cur_1        = real_slab; real_slab += n_max;
    rate         = real_slab; real_slab += n_max;
    trophic      = real_slab; real_slab += n_max;
    dend         = real_slab;

    uid          = u64_slab; u64_slab += n_max;
    s1_row_bits  = u64_slab; u64_slab += size_t(n_max) * size_t(words_per_row);
    s1_row_nz    = u64_slab;

    alive        = u8_slab;   u8_slab += n_max;
    sens_rec     = u8_slab;   u8_slab += n_max;
    tile_spk_nz  = u8_slab;   u8_slab += (n_max / SLM58_TILE);
    tile_elig_nz = u8_slab;
  }

  SLM58_HD void rebuild_active_list() {
    n_awake = 0;
    for (int i = 0; i < N_max; ++i) {
      if (alive[i]) active_idx[n_awake++] = i;
    }
  }

  SLM58_HD inline void set_s1_bit(int j, int i, bool nz) {
    uint64_t &word = s1_row_bits[size_t(j) * words_per_row + (i >> 6)];
    uint64_t mask  = uint64_t(1) << (i & 63);
    if (nz) word |= mask;
    else    word &= ~mask;
  }

  SLM58_HD inline void refresh_s1_row_nz(int j) {
    uint64_t any = 0ULL;
    const uint64_t *rb = &s1_row_bits[size_t(j) * words_per_row];
    for (int w = 0; w < words_per_row; ++w) any |= rb[w];
    uint64_t &nz_w = s1_row_nz[j >> 6];
    uint64_t mask  = uint64_t(1) << (j & 63);
    if (any) nz_w |= mask;
    else     nz_w &= ~mask;
  }

  SLM58_HD void init_birth(
      const float *dna_raw, int hc, int hl, int n_init_hid,
      uint64_t seed, StreamLMEnergyConfigV58 cfg = StreamLMEnergyConfigV58::defaults()) {
    dna.decode(dna_raw, hc, hl);
    ecfg = cfg;
    tick = 0;
    g_inh = Real(0);
    birth_seed = seed ? seed : 0x123456789abcdef1ULL;
    int n_init = N_bnd + n_init_hid;
    if (n_init > N_max) n_init = N_max;

    for (int i = 0; i < N_max; ++i) {
      alive[i]     = (i < n_init) ? uint8_t(1) : uint8_t(0);
      for (int k = 0; k < SLM58_U_DIM; ++k) u[i * SLM58_U_DIM + k] = Real(0);
      h[i]         = Real(0);
      h1[i]        = Real(0);
      h_prev[i]    = Real(0);
      h_prev_1[i]  = Real(0);
      elig[i]      = Real(0);
      elig_post[i] = Real(0);
      ca_dec[i]    = Real(0);
      cur_0[i]     = Real(0);
      cur_1[i]     = Real(0);
      rate[i]      = Real(0);
      trophic[i]   = Real(0);
      dend[i]      = Real(0);
      uid[i]       = slm58_mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
      sens_rec[i]  = dna.is_sensory_recipient(i, uid[i]) ? uint8_t(1) : uint8_t(0);
    }
    int n_tiles = N_max / SLM58_TILE;
    for (int t = 0; t < n_tiles; ++t) {
      tile_spk_nz[t]  = uint8_t(0);
      tile_elig_nz[t] = uint8_t(0);
    }
    for (size_t k = 0; k < size_t(N_max) * size_t(words_per_row); ++k) s1_row_bits[k] = 0ULL;
    for (int w = 0; w < words_per_row; ++w) s1_row_nz[w] = 0ULL;

    rebuild_active_list();

    for (int j = 0; j < N_max; ++j) {
      int8_t *wj  = &W_T[size_t(j) * N_max];
      Real   *s1j = &S1_T[size_t(j) * N_max];
      bool j_alive = (alive[j] != 0);
      for (int i = 0; i < N_max; ++i) {
        s1j[i] = Real(0);
        if (j_alive && alive[i] && i != j) {
          bool sr = (sens_rec[i] != 0);
          wj[i]  = dna.birth_weight_q(i, j, uid[i], uid[j], sr);
        } else {
          wj[i]  = int8_t(0);
        }
      }
    }
  }

  SLM58_HD inline void update_one_edge(
      int j, int i, Real hp, Real ej, Real mup_dw_scale, Real blood_dE,
      int8_t *wj, Real *s1j) {
    Real w_old  = slm58_dequant_int8(wj[i]);
    Real s1_old = s1j[i];
    Real dw, ds1, s1_dec;
    dna.eval_edge(hp, ej, h[i], elig_post[i], u[i * SLM58_U_DIM], cur_0[i], cur_1[i], dend[i],
                  w_old, s1_old, blood_dE, dw, ds1, s1_dec);
    wj[i]  = slm58_quant_int8(w_old + mup_dw_scale * dw);
    Real s1_raw = slm58_clamp(slm58_fma(s1_dec, s1_old, ds1), Real(-4), Real(4));
    Real s1_new = (slm58_abs(s1_raw) < SLM58_Q_INV) ? Real(0) : s1_raw;
    s1j[i] = s1_new;
    set_s1_bit(j, i, s1_new != Real(0));
  }

  SLM58_HD StreamLMStepInfoV58 step(
      const Real *x_ext, Real blood_dE, Real blood_E, Real raw_E,
      Real *h_bnd_out, bool plasticity_on = true, bool mitosis_on = true, bool dense_ref = false) {
    StreamLMStepInfoV58 info{};
    const int n_tiles = N_max / SLM58_TILE;
    info.tiles_total = n_tiles;

    // 1. Shift (h, h1) -> (h_prev, h_prev_1), update fast presynaptic calcium elig[i], compute E_pre & E_elig_pre
    Real e_pre = Real(0);
    Real e_elig_pre = Real(0);
    int n_spk = 0, n_elig = 0;
    for (int i = 0; i < N_max; ++i) {
      Real hp = h[i];
      Real hp1 = h1[i];
      h_prev[i] = hp;
      h_prev_1[i] = hp1;
      if (hp != Real(0)) {
        presyn_spk_idx[n_spk++] = i;
        e_pre = slm58_fma(hp, hp, e_pre);
      }
      Real el = slm58_clamp(slm58_fma(ca_dec[i], elig[i], slm58_abs(hp)), Real(0), SLM58_ELIG_CAP);
      if (el < SLM58_Q_INV || !alive[i]) el = Real(0);
      elig[i] = el;
      if (el != Real(0)) {
        presyn_elig_idx[n_elig++] = i;
        e_elig_pre = slm58_fma(el, el, e_elig_pre);
      }
    }
    info.active_presyn_spk  = n_spk;
    info.active_presyn_elig = n_elig;
    const Real inv_rms      = Real(1) / std::sqrt(e_pre + Real(1));

    for (int t = 0; t < n_tiles; ++t) {
      uint8_t nz_s = 0, nz_e = 0;
      int j0 = t * SLM58_TILE;
      for (int j = j0; j < j0 + SLM58_TILE; ++j) {
        if (h_prev[j] != Real(0)) nz_s = 1;
        if (elig[j]   != Real(0)) nz_e = 1;
      }
      tile_spk_nz[t]  = nz_s;
      tile_elig_nz[t] = nz_e;
      if (!nz_s) info.tiles_skipped_fwd++;
    }

    // 2. Single-Read Dual-Channel Dale Cotransmission Currents (cur_0, cur_1) over 1-Byte W_T
    const Real cur_scale = SLM58_Q_INV * inv_rms;
    for (int ai = 0; ai < n_awake; ++ai) {
      int idx = active_idx[ai];
      cur_0[idx] = Real(0);
      cur_1[idx] = Real(0);
    }
    if (dense_ref) {
      for (int j = 0; j < N_max; ++j) {
        Real hp = h_prev[j];
        if (hp == Real(0)) continue;
        Real hp1 = h_prev_1[j];
        Real hp0 = hp - hp1;
        const int8_t *wj = &W_T[size_t(j) * N_max];
        for (int ai = 0; ai < n_awake; ++ai) {
          int i = active_idx[ai];
          Real w = Real(wj[i]);
          cur_0[i] = slm58_fma(w, hp0, cur_0[i]);
          cur_1[i] = slm58_fma(w, hp1, cur_1[i]);
        }
      }
    } else {
      for (int t = 0; t < n_tiles; ++t) {
        if (!tile_spk_nz[t]) continue;
        int j0 = t * SLM58_TILE;
        for (int j = j0; j < j0 + SLM58_TILE; ++j) {
          Real hp = h_prev[j];
          if (hp == Real(0)) continue;
          Real hp1 = h_prev_1[j];
          Real hp0 = hp - hp1;
          const int8_t *wj = &W_T[size_t(j) * N_max];
          for (int ai = 0; ai < n_awake; ++ai) {
            int i = active_idx[ai];
            Real w = Real(wj[i]);
            cur_0[i] = slm58_fma(w, hp0, cur_0[i]);
            cur_1[i] = slm58_fma(w, hp1, cur_1[i]);
          }
        }
      }
    }
    for (int ai = 0; ai < n_awake; ++ai) {
      int idx = active_idx[ai];
      cur_0[idx] *= cur_scale;
      cur_1[idx] *= cur_scale;
    }

    // 3. Homogeneous Soma C_theta + Biophysical Same-Tick Perisomatic PV+ Shunting + Inverse-Mills' Gain
    const Real pv_alpha = SLM58_Q_INV * std::exp(slm58_clamp(dna.pv_p[0], Real(-4), Real(4)));
    const Real pv_base  = slm58_sig(dna.pv_p[1]) * g_inh;
    Real spike_sum = Real(0);
    int n_hid = 0, n_fire = 0, n_hid_fire = 0, n_elig_post = 0, n_pv_cand = 0;

    // Pass 3a: Soma intracellular update + collect cortical perisomatic suprathreshold candidates (un - th > pv_base)
    for (int ai = 0; ai < n_awake; ++ai) {
      int i = active_idx[ai];
      bool is_cort = (i >= N_bnd);
      n_hid += int(is_cort);
      Real ext_i = is_cort ? Real(0) : x_ext[i];
      Real I_0 = cur_0[i];
      Real I_1 = cur_1[i] + ext_i;
      Real *u_vec = &u[i * SLM58_U_DIM];
      Real leak[SLM58_U_DIM], drv[SLM58_U_DIM];
      Real th, namp, rdec, tx, tr, dn, cdec;
      dna.eval_vertex(u_vec, I_0, I_1, h_prev[i], rate[i], blood_dE, blood_E,
                      leak, drv, th, namp, rdec, tx, tr, dn, cdec);
      Real eps = slm58_hash_normal(uid[i], tick + 1ULL);
      Real un = slm58_clamp(slm58_fma(Real(1) - leak[0], u_vec[0], (I_0 + I_1) + slm58_fma(namp, eps, drv[0])), Real(-5), Real(5));
      u_vec[0] = un;
      for (int k = 1; k < SLM58_U_DIM; ++k) {
        u_vec[k] = slm58_clamp(slm58_fma(Real(1) - leak[k], u_vec[k], drv[k]), Real(-5), Real(5));
      }
      th_buf[i]   = th;
      rdec_buf[i] = rdec;
      tx_buf[i]   = tx;
      ca_dec[i]   = cdec;
      trophic[i]  = tr;
      dend[i]     = dn;
      Real margin = ((dn > Real(0)) ? (un + dn) : un) - th;
      if (is_cort && margin > pv_base) {
        pv_cand[n_pv_cand++] = margin;
      }
    }

    // Same-tick exact 14-step biophysical GABA shunting equilibrium: g_t = pv_base + pv_alpha * K(g_t)
    Real g_lo = pv_base;
    Real g_hi = (n_pv_cand > 0 && pv_base < Real(5)) ? Real(5) : pv_base;
    for (int it = 0; it < 14; ++it) {
      Real g_mid = (g_lo + g_hi) / Real(2);
      int k_mid = 0;
      for (int c = 0; c < n_pv_cand; ++c) k_mid += int(pv_cand[c] > g_mid);
      if (slm58_fma(pv_alpha, Real(k_mid), pv_base) > g_mid) g_lo = g_mid;
      else g_hi = g_mid;
    }
    g_inh = g_hi;

    // Pass 3b: Equilibrated firing + Dale spike split + Inverse-Mills' gain + depol-only spine-Ca + rate update
    for (int ai = 0; ai < n_awake; ++ai) {
      int i = active_idx[ai];
      bool is_cort    = (i >= N_bnd);
      bool is_plast_i = slm58_is_plastic_post(i);
      Real un         = u[i * SLM58_U_DIM];
      Real th_eff     = is_cort ? (th_buf[i] + g_inh) : th_buf[i];
      Real cort_gain  = is_cort ? (Real(1) + g_inh) : Real(1);
      Real hn         = is_plast_i
                      ? ((un > th_eff) ? slm58_tanh((un - th_eff) * cort_gain) : Real(0))
                      : x_ext[i];

      Real un_ex   = (un + dend[i]) - th_eff;
      Real post_ca = (is_plast_i && un_ex > Real(0)) ? slm58_tanh(un_ex) : Real(0);
      Real ep      = slm58_clamp(slm58_fma(ca_dec[i], elig_post[i], post_ca), Real(0), SLM58_ELIG_CAP);
      if (ep < SLM58_POST_CA_CUT) ep = Real(0);

      Real rdec    = rdec_buf[i];
      h[i]         = hn;
      h1[i]        = is_plast_i ? (tx_buf[i] * hn) : hn;
      elig_post[i] = ep;
      rate[i]      = slm58_fma(rdec, rate[i], (Real(1) - rdec) * slm58_abs(hn));
      if (hn != Real(0)) {
        n_fire++;
        n_hid_fire += int(is_cort);
        spike_sum += slm58_abs(hn);
      }
      if (ep != Real(0) && is_plast_i) {
        post_elig_idx[n_elig_post++] = i;
      }
    }
    info.active_postsyn_elig = n_elig_post;
    info.n_hid_firing        = n_hid_fire;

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
          bool touched = false;
          for (int ai = 0; ai < n_awake; ++ai) {
            int i = active_idx[ai];
            if (i == j || !slm58_is_plastic_post(i)) continue;
            bool coact  = (ej != Real(0) && elig_post[i] != Real(0));
            bool tagged = (s1j[i] != Real(0));
            if (!coact && !tagged) continue;
            update_one_edge(j, i, hp, ej, mup_dw_scale, blood_dE, wj, s1j);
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
          bool touched = false;
          if ((s1_row_nz[j >> 6] >> (j & 63)) & 1ULL) {
            uint64_t *rb = &s1_row_bits[size_t(j) * words_per_row];
            for (int w = 0; w < words_per_row; ++w) {
              uint64_t bits = rb[w];
              while (bits) {
                int bit = slm58_ctz64(bits);
                bits &= (bits - 1ULL);
                int i = (w << 6) + bit;
                if (elig_post[i] != Real(0)) continue;
                update_one_edge(j, i, hp, ej, mup_dw_scale, blood_dE, wj, s1j);
                edges_eval++;
                touched = true;
              }
            }
          }
          for (int qi = 0; qi < n_elig_post; ++qi) {
            int i = post_elig_idx[qi];
            if (i == j) continue;
            update_one_edge(j, i, hp, ej, mup_dw_scale, blood_dE, wj, s1j);
            edges_eval++;
            touched = true;
          }
          if (touched) refresh_s1_row_nz(j);
        }

        for (int rw = 0; rw < words_per_row; ++rw) {
          uint64_t rbits = s1_row_nz[rw];
          while (rbits) {
            int rbit = slm58_ctz64(rbits);
            rbits &= (rbits - 1ULL);
            int j = (rw << 6) + rbit;
            if (elig[j] != Real(0)) continue;
            Real hp = h_prev[j];
            int8_t *wj  = &W_T[size_t(j) * N_max];
            Real   *s1j = &S1_T[size_t(j) * N_max];
            uint64_t *rb = &s1_row_bits[size_t(j) * words_per_row];
            for (int w = 0; w < words_per_row; ++w) {
              uint64_t bits = rb[w];
              while (bits) {
                int bit = slm58_ctz64(bits);
                bits &= (bits - 1ULL);
                int i = (w << 6) + bit;
                update_one_edge(j, i, hp, Real(0), mup_dw_scale, blood_dE, wj, s1j);
                edges_eval++;
              }
            }
            refresh_s1_row_nz(j);
          }
        }
      }
    }
    info.plast_edges_eval = edges_eval;

    // 5. Self-Growing Dormant Cell Pool (0 nanny magic floats: trophic > 0, native dna.birth_weight_q, int8 LSB SLM58_Q_INV)
    Real mit_paid = Real(0);
    if (mitosis_on) {
      int best_p = -1;
      Real best_tr = Real(0);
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
          for (int k = 0; k < SLM58_U_DIM; ++k) u[dorm_k * SLM58_U_DIM + k] = Real(0);
          h[dorm_k]         = Real(0);
          h1[dorm_k]        = Real(0);
          h_prev[dorm_k]    = Real(0);
          h_prev_1[dorm_k]  = Real(0);
          elig[dorm_k]      = Real(0);
          elig_post[dorm_k] = Real(0);
          ca_dec[dorm_k]    = Real(0);
          cur_0[dorm_k]     = Real(0);
          cur_1[dorm_k]     = Real(0);
          rate[dorm_k]      = Real(0);
          trophic[dorm_k]   = Real(0);
          dend[dorm_k]      = Real(0);
          uid[dorm_k]       = slm58_mix64(uid[best_p] ^ ((tick + 1ULL) * 0x9e3779b97f4a7c15ULL));
          bool dk_sr        = dna.is_sensory_recipient(dorm_k, uid[dorm_k]);
          sens_rec[dorm_k]  = dk_sr ? uint8_t(1) : uint8_t(0);
          for (int w = 0; w < words_per_row; ++w) s1_row_bits[size_t(dorm_k) * words_per_row + w] = 0ULL;
          s1_row_nz[dorm_k >> 6] &= ~(uint64_t(1) << (dorm_k & 63));
          for (int m = 0; m < N_max; ++m) {
            W_T[size_t(dorm_k) * N_max + m]  = int8_t(0);
            S1_T[size_t(dorm_k) * N_max + m] = Real(0);
            S1_T[size_t(m) * N_max + dorm_k] = Real(0);
            W_T[size_t(m) * N_max + dorm_k]  = (alive[m] && m != dorm_k)
                                             ? dna.birth_weight_q(dorm_k, m, uid[dorm_k], uid[m], dk_sr)
                                             : int8_t(0);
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
          if (h[i] == Real(0) && rate[i] < SLM58_Q_INV && trophic[i] < ecfg.apoptosis_th) {
            alive[i] = uint8_t(0);
            for (int k = 0; k < SLM58_U_DIM; ++k) u[i * SLM58_U_DIM + k] = Real(0);
            h[i] = h1[i] = h_prev[i] = h_prev_1[i] = elig[i] = elig_post[i] = cur_0[i] = cur_1[i] = rate[i] = trophic[i] = dend[i] = Real(0);
            for (int w = 0; w < words_per_row; ++w) s1_row_bits[size_t(i) * words_per_row + w] = 0ULL;
            s1_row_nz[i >> 6] &= ~(uint64_t(1) << (i & 63));
            const int iw = i >> 6;
            const uint64_t imask = ~(uint64_t(1) << (i & 63));
            for (int m = 0; m < N_max; ++m) {
              W_T[size_t(i) * N_max + m]  = int8_t(0); W_T[size_t(m) * N_max + i]  = int8_t(0);
              S1_T[size_t(i) * N_max + m] = Real(0);   S1_T[size_t(m) * N_max + i] = Real(0);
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
    const Real atp_denom  = (ecfg.c_hid_maint > Real(0)) ? Real(n_awake) : Real(SLM58_N_BND);
    info.brain_atp        = ecfg.c_hid_maint * hid_frac
                          + ecfg.c_spike_atp * (spike_sum / atp_denom)
                          + ecfg.c_vesicle_atp * (Real(n_spk) / atp_denom)
                          + ecfg.c_plast_atp * (Real(edges_eval) / atp_denom)
                          + mit_paid;
    tick++;
    return info;
  }
};

} // namespace streamlm41
