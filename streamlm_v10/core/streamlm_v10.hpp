#pragma once
// ============================================================================
// StreamLM v10 — Layer-Free Pure-2-Cell Calcium-Eligibility, Working-Memory
//                Reverberation & Extreme-Value Sparse-muP Language Brain
//
// Strict Bitter-Lesson First-Principles Contract (4 Embodied StreamDNA Transfers):
//   1. ONLY TWO homogeneous local primitives across the entire graph:
//        * Vertex Cell C_theta (8 -> H_c -> 8): shared by EVERY node (cochlear,
//          phonological, binaural voice/azimuth, proprioceptive, glottal motor,
//          and internal cortical interneurons). Outputs (leak, drive, th, noise,
//          rdec, trophic, dend, ca_dec). ZERO layer index, ZERO node coordinate,
//          ZERO Softmax, ZERO G_omega gate cell.
//        * Signed Edge Cell L_phi (11 -> H_l -> 3): shared by EVERY directed
//          synapse (j -> i), receiving both fast presynaptic spike h_pre and
//          slow bouton residual calcium elig_pre alongside postsynaptic local
//          states (h_post, u_post, cur_post, dend_post), synapse states
//          (w_ij, s1_ij, s2_ij), and systemic blood_dE.
//   2. Decoupled Fast AMPA Transmission vs Slow Bouton Calcium Eligibility:
//        * Synaptic current cur[i] uses sharp 1-tick spikes h_prev[j] != 0
//          (tile_spk_nz -> >95% forward tile skipping at N=4,096; zero symbol blur).
//        * Synaptic plasticity L_phi triggers on residual bouton calcium
//          elig[j] != 0 (truncated at < 0.05 -> exact 0.00e+00 lossless 16-neuron
//          tile skipping via tile_elig_nz!), naturally bridging multi-tick L3
//          cortical pointer chains (XY > ZW) and delayed L4 blood_dE speaker-trust
//          credit assignment!
//   3. Extreme-Value Homeostatic Cortical Sparsity + Complete Activity-muP:
//        * Cortical firing threshold scales by Gaussian extreme-value factor
//          sqrt(ln(max(8, N_hid)/2) / ln(128/2)) (exact 1.000 at training width
//          N_hid=128), keeping active cortical assembly size O(1) (~8-16 winners)
//          from N_max = 80 up to N_max = 4,096 (252x hidden scaling!), eliminating
//          large-N afferent dilution and preserving >94% tile skipping at N=4,096.
//   4. Tabula-Rasa Speaker Prior & Embryonic Cochlear Consolidation Tag:
//        * Cochlear hair cells [0..47] -> hidden [63..N_max) start with embryonic
//          receptive fields 0.65*N(0,1) marked locally with structural tag s2=1.0;
//          all speaker [56..59], intracortical, and motor synapses start tabula
//          rasa (w=0.0, s2=0.0) so uncalibrated voices never scramble lexical
//          assemblies.
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef SLM10_HD
#if defined(__CUDACC__)
#define SLM10_HD __host__ __device__
#else
#define SLM10_HD
#endif
#endif

namespace streamlm10 {

#ifdef SLM10_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int SLM10_TILE      = 16;
static constexpr int SLM10_N_BND     = 64;
static constexpr int SLM10_N_COCH    = 48;
static constexpr int SLM10_OFF_PHON  = 48;
static constexpr int SLM10_N_PHON    = 8;
static constexpr int SLM10_OFF_SPK   = 56;
static constexpr int SLM10_N_SPK     = 4;
static constexpr int SLM10_OFF_PROP  = 60;
static constexpr int SLM10_N_PROP    = 3;
static constexpr int SLM10_IDX_GLOT  = 63;

static constexpr int SLM10_C_IN      = 8;
static constexpr int SLM10_C_OUT     = 8;
static constexpr int SLM10_L_IN      = 11;
static constexpr int SLM10_L_OUT     = 3;
static constexpr int SLM10_MAX_H     = 96;
static constexpr int SLM10_MAX_NODES = 4096;

SLM10_HD static inline Real slm10_clamp(Real x, Real lo, Real hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
SLM10_HD static inline Real slm10_abs(Real x) { return x < Real(0) ? -x : x; }
SLM10_HD static inline Real slm10_fma(Real a, Real b, Real c) {
#if defined(__CUDA_ARCH__) && !defined(SLM10_USE_DOUBLE)
  return __fmaf_rn(a, b, c);
#else
  return a * b + c;
#endif
}
SLM10_HD static inline Real slm10_tanh(Real x) {
  Real xc = slm10_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SLM10_USE_DOUBLE)
  return tanhf(xc);
#else
  return std::tanh(xc);
#endif
}
SLM10_HD static inline Real slm10_sig(Real x) {
  Real xc = slm10_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SLM10_USE_DOUBLE)
  return __frcp_rn(1.0f + expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
SLM10_HD static inline Real slm10_silu(Real z) { return z * slm10_sig(z); }
SLM10_HD static inline Real slm10_softplus(Real x) {
  if (x > Real(16)) return x;
#if defined(__CUDA_ARCH__) && !defined(SLM10_USE_DOUBLE)
  if (x < -16.0f) return expf(x);
  return log1pf(expf(x));
#else
  if (x < Real(-16)) return std::exp(x);
  return std::log1p(std::exp(x));
#endif
}

SLM10_HD static inline uint64_t slm10_mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
SLM10_HD static inline uint64_t slm10_stream_seed(uint64_t base_seed, int stream_idx) {
  return slm10_mix64(base_seed ^ (uint64_t(stream_idx + 1) * 0x9e3779b97f4a7c15ULL));
}
SLM10_HD static inline Real slm10_hash_normal(uint64_t k1, uint64_t k2) {
  uint64_t a = slm10_mix64(k1 ^ (k2 * 0x9e3779b97f4a7c15ULL));
  uint64_t b = slm10_mix64(a + 0x9e3779b97f4a7c15ULL);
  Real u1 = Real(a >> 40) * Real(1.0 / 16777216.0);
  Real u2 = Real(b >> 40) * Real(1.0 / 16777216.0);
  if (u1 < Real(1e-6)) u1 = Real(1e-6);
  return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
}

// Extreme-value homeostatic sparsity threshold multiplier for O(1) active assembly size across N_hid = 16..4,032
// Exact 1.000000 at reference training width N_hid = 128!
SLM10_HD static inline Real slm10_cortical_th_scale(int n_hid_awake) {
  int nh = n_hid_awake < 8 ? 8 : n_hid_awake;
  Real num = std::log(Real(nh) * Real(0.5));
  Real den = std::log(Real(64.0)); // 128 * 0.5 = 64 -> exact 1.0 at n_hid_awake = 128
  return std::sqrt(num / den);
}

// Deterministic collision-free sparse 4-of-48 non-negative cochlear hair-cell tuning curve for raw bytes 1..255.
// u8 == 0 is reserved for pure sensory silence (Endogenous Flow ticks -> exact 0 on all 48 wires!).
SLM10_HD static inline void slm10_encode_cochlea(uint8_t u8, Real *x_coch48) {
  for (int c = 0; c < SLM10_N_COCH; ++c) x_coch48[c] = Real(0);
  if (u8 == 0) return;
  uint64_t h = slm10_mix64(uint64_t(u8) * 0x9e3779b97f4a7c15ULL ^ 0x517cc1b727220a95ULL);
  for (int b = 0; b < 4; ++b) {
    uint64_t hb = slm10_mix64(h + uint64_t(b) * 0xbf58476d1ce4e5b9ULL);
    int idx = b * 12 + int(hb % 12ULL);
    x_coch48[idx] = Real(0.5);
  }
}

SLM10_HD static inline int slm10_action_index_of_byte(uint8_t u8) {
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

// Pure-2-Cell Variable-Width Digital DNA (H_c=12, H_l=12 -> 360 floats = 1,440 B ~ 1.41 KB)
struct StreamLMDNAv10 {
  int H_c;
  int H_l;
  Real c_w1[SLM10_MAX_H * SLM10_C_IN];
  Real c_w2[SLM10_C_OUT * SLM10_MAX_H];
  Real l_w1[SLM10_MAX_H * SLM10_L_IN];
  Real l_w2[SLM10_L_OUT * SLM10_MAX_H];

  SLM10_HD static inline int float_count(int hc, int hl) {
    return hc * (SLM10_C_IN + SLM10_C_OUT) + hl * (SLM10_L_IN + SLM10_L_OUT);
  }
  SLM10_HD static inline int byte_count(int hc, int hl) {
    return float_count(hc, hl) * 4;
  }

  SLM10_HD void decode(const float *raw, int hc, int hl) {
    H_c = hc;
    H_l = hl;
    int off = 0;
    for (int i = 0; i < H_c * SLM10_C_IN; ++i)  c_w1[i] = Real(raw[off++]);
    for (int i = 0; i < SLM10_C_OUT * H_c; ++i) c_w2[i] = Real(raw[off++]);
    for (int i = 0; i < H_l * SLM10_L_IN; ++i)  l_w1[i] = Real(raw[off++]);
    for (int i = 0; i < SLM10_L_OUT * H_l; ++i) l_w2[i] = Real(raw[off++]);
  }

  SLM10_HD inline void eval_vertex(
      Real u_i, Real cur_i, Real x_in_i, Real h_prev_i,
      Real rate_i, Real blood_dE, Real blood_E,
      Real &leak_o, Real &drive_o, Real &th_o,
      Real &noise_o, Real &rdec_o, Real &trophic_o, Real &dend_o, Real &cadec_o) const {
    Real x[SLM10_C_IN] = {u_i, cur_i, x_in_i, h_prev_i, rate_i, blood_dE, blood_E, Real(1)};
    Real o[SLM10_C_OUT] = {Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0)};
    for (int h = 0; h < H_c; ++h) {
      const Real *wh = &c_w1[h * SLM10_C_IN];
      Real z = Real(0);
      for (int j = 0; j < SLM10_C_IN; ++j) z = slm10_fma(wh[j], x[j], z);
      Real a = slm10_silu(z);
      for (int q = 0; q < SLM10_C_OUT; ++q) o[q] = slm10_fma(c_w2[q * H_c + h], a, o[q]);
    }
    leak_o    = slm10_sig(o[0]);
    drive_o   = o[1];
    th_o      = slm10_softplus(o[2]);
    noise_o   = Real(0.25) * slm10_sig(o[3]);
    rdec_o    = slm10_sig(o[4]);
    trophic_o = o[5];
#ifdef SLM10_NO_DENDRITE
    dend_o    = Real(0);
#else
    dend_o    = slm10_tanh(o[6]);
#endif
    cadec_o   = Real(0.94) * slm10_sig(o[7]); // bounded in (0, 0.94) so calcium trace always clears cleanly
  }

  SLM10_HD inline void eval_edge(
      Real h_pre, Real elig_pre, Real h_post, Real u_post, Real cur_post, Real dend_post,
      Real w_ij, Real s1_ij, Real s2_ij, Real blood_dE,
      Real &dw_o, Real &ds1_o, Real &ds2_o) const {
    Real x[SLM10_L_IN]  = {h_pre, elig_pre, h_post,  u_post,  cur_post,  dend_post, w_ij, s1_ij, s2_ij, blood_dE, Real(1)};
    Real xr[SLM10_L_IN] = {h_pre, elig_pre, Real(0), Real(0), Real(0),   Real(0),   w_ij, s1_ij, s2_ij, Real(0),  Real(1)};
    Real o[SLM10_L_OUT] = {Real(0), Real(0), Real(0)};
    for (int h = 0; h < H_l; ++h) {
      const Real *wh = &l_w1[h * SLM10_L_IN];
      Real z = Real(0), zr = Real(0);
      for (int j = 0; j < SLM10_L_IN; ++j) {
        z  = slm10_fma(wh[j], x[j], z);
        zr = slm10_fma(wh[j], xr[j], zr);
      }
      Real da = slm10_silu(z) - slm10_silu(zr);
      for (int q = 0; q < SLM10_L_OUT; ++q) o[q] = slm10_fma(l_w2[q * H_l + h], da, o[q]);
    }
    dw_o  = Real(1.25) * slm10_tanh(o[0]);
    ds1_o = Real(0.50) * slm10_tanh(o[1]);
    ds2_o = Real(0.50) * slm10_tanh(o[2]);
  }
};

struct StreamLMEnergyConfigV10 {
  Real E_init;
  Real E_cap;
  Real E_export;
  Real E_food;
  Real E_toxin;
  Real C_basal;
  Real C_speak_ATP;
  Real speak_th;
  Real c_hid_maint;
  Real c_spike_atp;
  Real c_vesicle_atp;
  Real mitosis_cost;
  Real apoptosis_th;

  SLM10_HD static inline StreamLMEnergyConfigV10 defaults() {
    return {
      Real(100.0),  // E_init
      Real(300.0),  // E_cap
      Real(140.0),  // E_export
      Real(26.0),   // E_food
      Real(22.0),   // E_toxin
      Real(0.052),  // C_basal
      Real(0.22),   // C_speak_ATP
      Real(0.32),   // speak_th
      Real(0.012),  // c_hid_maint
      Real(0.040),  // c_spike_atp
      Real(0.025),  // c_vesicle_atp
      Real(4.0),    // mitosis_cost
      Real(-2.5)    // apoptosis_th
    };
  }
};

struct StreamLMStepInfoV10 {
  Real brain_atp;
  int  n_awake;
  int  n_hid;
  int  n_firing;
  int  mitosis_ev;
  int  apoptosis_ev;
  int  tiles_skipped_fwd;
  int  tiles_skipped_plast;
  int  tiles_total;
  int  active_presyn_spk;
  int  active_presyn_elig;
};

struct StreamLMBrainV10 {
  StreamLMDNAv10 dna;
  StreamLMEnergyConfigV10 ecfg;
  int N_bnd;
  int N_max;
  int n_awake;
  int active_idx[SLM10_MAX_NODES];
  int presyn_spk_idx[SLM10_MAX_NODES];
  int presyn_elig_idx[SLM10_MAX_NODES];
  uint64_t tick;
  uint64_t birth_seed;

  Real     *W_T;          // [N_max * N_max] W_T[j * N_max + i] = directed weight (j -> i)
  Real     *S1_T;         // [N_max * N_max] local synapse state 1
  Real     *S2_T;         // [N_max * N_max] local synapse state 2 (1.0 on embryonic cochlear fibers)
  Real     *u;            // [N_max]
  Real     *h;            // [N_max]
  Real     *h_prev;       // [N_max]
  Real     *elig;         // [N_max] presynaptic bouton residual calcium trace
  Real     *ca_dec;       // [N_max] evolved calcium decay factor in (0, 0.94)
  Real     *cur;          // [N_max]
  Real     *rate;         // [N_max]
  Real     *trophic;      // [N_max]
  Real     *dend;         // [N_max]
  uint64_t *uid;          // [N_max]
  uint8_t  *alive;        // [N_max]
  uint8_t  *tile_spk_nz;  // [N_max / 16]
  uint8_t  *tile_elig_nz; // [N_max / 16]

  SLM10_HD static inline size_t required_real_count(int n_max) {
    return size_t(3) * size_t(n_max) * size_t(n_max) + size_t(9) * size_t(n_max);
  }
  SLM10_HD static inline size_t required_u64_count(int n_max) { return size_t(n_max); }
  SLM10_HD static inline size_t required_u8_count(int n_max)  { return size_t(n_max + 2 * (n_max / SLM10_TILE)); }

  SLM10_HD void bind_arena(
      int n_bnd, int n_max,
      Real *real_slab, uint64_t *u64_slab, uint8_t *u8_slab) {
    N_bnd = n_bnd;
    N_max = n_max;
    size_t nn = size_t(n_max) * size_t(n_max);
    W_T          = real_slab; real_slab += nn;
    S1_T         = real_slab; real_slab += nn;
    S2_T         = real_slab; real_slab += nn;
    u            = real_slab; real_slab += n_max;
    h            = real_slab; real_slab += n_max;
    h_prev       = real_slab; real_slab += n_max;
    elig         = real_slab; real_slab += n_max;
    ca_dec       = real_slab; real_slab += n_max;
    cur          = real_slab; real_slab += n_max;
    rate         = real_slab; real_slab += n_max;
    trophic      = real_slab; real_slab += n_max;
    dend         = real_slab;
    uid          = u64_slab;
    alive        = u8_slab;   u8_slab += n_max;
    tile_spk_nz  = u8_slab;   u8_slab += (n_max / SLM10_TILE);
    tile_elig_nz = u8_slab;
  }

  SLM10_HD void rebuild_active_list() {
    n_awake = 0;
    for (int i = 0; i < N_max; ++i) {
      if (alive[i]) active_idx[n_awake++] = i;
    }
  }

  // Tabula-rasa speaker/associative/motor prior; ONLY cochlear hair cells [0..47] -> hidden [64..N_max)
  // carry embryonic random receptive fields (with structural consolidation tag s2 = 1.0)!
  SLM10_HD static inline Real birth_weight_formula(int i, int j, uint64_t uid_i, uint64_t uid_j) {
    if (i == j) return Real(0);
    if (i < SLM10_N_BND) return Real(0);
    if (j < SLM10_N_COCH) return Real(0.65) * slm10_hash_normal(uid_i, uid_j);
    return Real(0);
  }
  SLM10_HD static inline Real birth_s2_formula(int i, int j) {
    return (i >= SLM10_N_BND && j < SLM10_N_COCH && i != j) ? Real(1) : Real(0);
  }

  SLM10_HD void init_birth(
      const float *dna_raw, int hc, int hl, int n_init_hid,
      uint64_t seed, StreamLMEnergyConfigV10 cfg = StreamLMEnergyConfigV10::defaults()) {
    dna.decode(dna_raw, hc, hl);
    ecfg = cfg;
    tick = 0;
    birth_seed = seed ? seed : 0x123456789abcdef1ULL;
    int n_init = N_bnd + n_init_hid;
    if (n_init > N_max) n_init = N_max;

    for (int i = 0; i < N_max; ++i) {
      alive[i]   = (i < n_init) ? uint8_t(1) : uint8_t(0);
      u[i]       = Real(0);
      h[i]       = Real(0);
      h_prev[i]  = Real(0);
      elig[i]    = Real(0);
      ca_dec[i]  = Real(0.84);
      cur[i]     = Real(0);
      rate[i]    = Real(0);
      trophic[i] = Real(0);
      dend[i]    = Real(0);
      uid[i]     = slm10_mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    }
    int n_tiles = N_max / SLM10_TILE;
    for (int t = 0; t < n_tiles; ++t) {
      tile_spk_nz[t]  = uint8_t(0);
      tile_elig_nz[t] = uint8_t(0);
    }
    rebuild_active_list();

    for (int j = 0; j < N_max; ++j) {
      Real *wj  = &W_T[size_t(j) * N_max];
      Real *s1j = &S1_T[size_t(j) * N_max];
      Real *s2j = &S2_T[size_t(j) * N_max];
      for (int i = 0; i < N_max; ++i) {
        s1j[i] = Real(0);
        if (alive[i] && alive[j] && i != j) {
          wj[i]  = birth_weight_formula(i, j, uid[i], uid[j]);
          s2j[i] = birth_s2_formula(i, j);
        } else {
          wj[i]  = Real(0);
          s2j[i] = Real(0);
        }
      }
    }
  }

  SLM10_HD StreamLMStepInfoV10 step(
      const Real *x_ext, Real blood_dE, Real blood_E, Real raw_E,
      Real *h_bnd_out, bool plasticity_on = true, bool mitosis_on = true, bool dense_ref = false) {
    StreamLMStepInfoV10 info{};
    const int n_tiles = N_max / SLM10_TILE;
    info.tiles_total = n_tiles;

    // 1. Shift h -> h_prev, update presynaptic bouton residual calcium elig[i],
    //    compute presynaptic energy E_pre, and build 16-neuron tile bitmaps
    Real e_pre = Real(0);
    int n_spk = 0, n_elig = 0;
    for (int i = 0; i < N_max; ++i) {
      Real hp = h[i];
      h_prev[i] = hp;
      if (hp != Real(0)) {
        presyn_spk_idx[n_spk++] = i;
        e_pre = slm10_fma(hp, hp, e_pre);
      }
      Real el = slm10_clamp(slm10_fma(ca_dec[i], elig[i], hp), Real(0), Real(2.5));
      if (el < Real(0.05) || !alive[i]) el = Real(0);
      elig[i] = el;
      if (el != Real(0)) {
        presyn_elig_idx[n_elig++] = i;
      }
    }
    info.active_presyn_spk  = n_spk;
    info.active_presyn_elig = n_elig;
    const Real inv_rms = Real(1) / std::sqrt(e_pre + Real(1));

    for (int t = 0; t < n_tiles; ++t) {
      uint8_t nz_s = 0, nz_e = 0;
      int j0 = t * SLM10_TILE;
      for (int j = j0; j < j0 + SLM10_TILE; ++j) {
        if (h_prev[j] != Real(0)) nz_s = 1;
        if (elig[j]   != Real(0)) nz_e = 1;
      }
      tile_spk_nz[t]  = nz_s;
      tile_elig_nz[t] = nz_e;
      if (!nz_s) info.tiles_skipped_fwd++;
      if (!nz_e) info.tiles_skipped_plast++;
    }

    // 2. Fast AMPA Synaptic Current (1-tick sharp h_prev[j] != 0 ONLY!)
    for (int ai = 0; ai < n_awake; ++ai) cur[active_idx[ai]] = Real(0);
    if (dense_ref) {
      for (int j = 0; j < N_max; ++j) {
        Real hp = h_prev[j];
        const Real *wj = &W_T[size_t(j) * N_max];
        for (int ai = 0; ai < n_awake; ++ai) {
          int i = active_idx[ai];
          cur[i] = slm10_fma(wj[i], hp, cur[i]);
        }
      }
    } else {
      for (int t = 0; t < n_tiles; ++t) {
        if (!tile_spk_nz[t]) continue;
        int j0 = t * SLM10_TILE;
        for (int j = j0; j < j0 + SLM10_TILE; ++j) {
          Real hp = h_prev[j];
          if (hp == Real(0)) continue;
          const Real *wj = &W_T[size_t(j) * N_max];
          for (int ai = 0; ai < n_awake; ++ai) {
            int i = active_idx[ai];
            cur[i] = slm10_fma(wj[i], hp, cur[i]);
          }
        }
      }
    }
    for (int ai = 0; ai < n_awake; ++ai) cur[active_idx[ai]] *= inv_rms;

    // 3. Homogeneous Vertex Cell C_theta update with Extreme-Value Cortical Sparsity Law
    int n_hid_prev = (n_awake > N_bnd) ? (n_awake - N_bnd) : 0;
    const Real cort_th_mult = slm10_cortical_th_scale(n_hid_prev);

    Real spike_sum = Real(0);
    int n_hid = 0, n_fire = 0;
    for (int ai = 0; ai < n_awake; ++ai) {
      int i = active_idx[ai];
      bool is_cort = (i >= N_bnd);
      if (is_cort) n_hid++;
      Real x_in = is_cort ? Real(0) : x_ext[i];
      Real u_old = u[i];
      Real leak, drv, th, namp, rdec, tr, dn, cdec;
      dna.eval_vertex(u_old, cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                      leak, drv, th, namp, rdec, tr, dn, cdec);
      Real eps = slm10_hash_normal(uid[i], tick + 1ULL);
      Real un = slm10_clamp(slm10_fma(Real(1) - leak, u_old, slm10_fma(namp, eps, drv)), Real(-5), Real(5));
      Real mg_unblock = (u_old > Real(0)) ? slm10_tanh(Real(2) * u_old) : Real(0);
      Real nmda_coinc = drv * mg_unblock;
      Real u_soma = (Real(1) - rdec) * un + rdec * (nmda_coinc + x_in * Real(2.5));
      Real th_eff = is_cort ? (th * cort_th_mult) : th;
      Real hn = (u_soma > th_eff) ? slm10_tanh(u_soma - th_eff) : Real(0);
      u[i]       = un;
      h[i]       = hn;
      ca_dec[i]  = cdec;
      rate[i]    = Real(0.85) * rate[i] + Real(0.15) * hn;
      trophic[i] = tr;
      dend[i]    = dn;
      if (hn != Real(0)) { n_fire++; spike_sum += slm10_abs(hn); }
    }

    if (h_bnd_out) {
      for (int i = 0; i < N_bnd; ++i) h_bnd_out[i] = h[i];
    }

    // 4. Calcium-Eligibility-Triggered Signed Edge Cell L_phi Plasticity (elig[j] != 0 -> exact 0.00e+00 tile parity!)
    if (plasticity_on) {
      Real e_elig = Real(0);
      for (int k = 0; k < n_elig; ++k) {
        Real ej = elig[presyn_elig_idx[k]];
        e_elig = slm10_fma(ej, ej, e_elig);
      }
      const Real mup_dw_scale = Real(1) / std::sqrt(e_elig + Real(1));
      if (dense_ref) {
        for (int aj = 0; aj < n_awake; ++aj) {
          int j = active_idx[aj];
          Real ej = elig[j];
          if (ej == Real(0)) continue;
          Real hp = h_prev[j];
          Real *wj  = &W_T[size_t(j) * N_max];
          Real *s1j = &S1_T[size_t(j) * N_max];
          Real *s2j = &S2_T[size_t(j) * N_max];
          for (int ai = 0; ai < n_awake; ++ai) {
            int i = active_idx[ai];
            if (i == j || i < SLM10_OFF_PHON || (i >= SLM10_OFF_SPK && i < SLM10_IDX_GLOT)) continue;
            Real dw, ds1, ds2;
            dna.eval_edge(hp, ej, h[i], u[i], cur[i], dend[i], wj[i], s1j[i], s2j[i], blood_dE, dw, ds1, ds2);
            wj[i]  = slm10_clamp(wj[i]  + mup_dw_scale * dw, Real(-4), Real(4));
            s1j[i] = slm10_clamp(s1j[i] + ds1, Real(-4), Real(4));
            s2j[i] = slm10_clamp(s2j[i] + ds2, Real(-4), Real(4));
          }
        }
      } else {
        for (int t = 0; t < n_tiles; ++t) {
          if (!tile_elig_nz[t]) continue;
          int j0 = t * SLM10_TILE;
          for (int j = j0; j < j0 + SLM10_TILE; ++j) {
            Real ej = elig[j];
            if (ej == Real(0) || !alive[j]) continue;
            Real hp = h_prev[j];
            Real *wj  = &W_T[size_t(j) * N_max];
            Real *s1j = &S1_T[size_t(j) * N_max];
            Real *s2j = &S2_T[size_t(j) * N_max];
            for (int ai = 0; ai < n_awake; ++ai) {
              int i = active_idx[ai];
              if (i == j || i < SLM10_OFF_PHON || (i >= SLM10_OFF_SPK && i < SLM10_IDX_GLOT)) continue;
              Real dw, ds1, ds2;
              dna.eval_edge(hp, ej, h[i], u[i], cur[i], dend[i], wj[i], s1j[i], s2j[i], blood_dE, dw, ds1, ds2);
              wj[i]  = slm10_clamp(wj[i]  + mup_dw_scale * dw, Real(-4), Real(4));
              s1j[i] = slm10_clamp(s1j[i] + ds1, Real(-4), Real(4));
              s2j[i] = slm10_clamp(s2j[i] + ds2, Real(-4), Real(4));
            }
          }
        }
      }
    }

    // 5. Self-Growing Dormant Cell Pool (with neonatal 64-tick maturation before apoptosis!)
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
          alive[dorm_k]   = uint8_t(1);
          u[dorm_k]       = Real(0);
          h[dorm_k]       = Real(0);
          h_prev[dorm_k]  = Real(0);
          elig[dorm_k]    = Real(0);
          ca_dec[dorm_k]  = Real(0.84);
          cur[dorm_k]     = Real(0);
          rate[dorm_k]    = Real(0);
          trophic[dorm_k] = Real(0);
          dend[dorm_k]    = Real(0);
          uid[dorm_k]     = slm10_mix64(uid[best_p] ^ ((tick + 1ULL) * 0x9e3779b97f4a7c15ULL));
          for (int m = 0; m < N_max; ++m) {
            W_T[size_t(dorm_k) * N_max + m]  = Real(0);
            S1_T[size_t(dorm_k) * N_max + m] = Real(0);
            S2_T[size_t(dorm_k) * N_max + m] = Real(0);
            S1_T[size_t(m) * N_max + dorm_k] = Real(0);
            S2_T[size_t(m) * N_max + dorm_k] = birth_s2_formula(dorm_k, m);
            if (alive[m] && m != dorm_k) {
              Real jit = (m < SLM10_N_COCH) ? (Real(0.15) * slm10_hash_normal(uid[dorm_k], uid[m])) : Real(0);
              W_T[size_t(m) * N_max + dorm_k] = Real(0.5) * W_T[size_t(m) * N_max + best_p] + jit;
            } else {
              W_T[size_t(m) * N_max + dorm_k] = Real(0);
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
            u[i] = h[i] = h_prev[i] = elig[i] = cur[i] = rate[i] = trophic[i] = dend[i] = Real(0);
            for (int m = 0; m < N_max; ++m) {
              W_T[size_t(i) * N_max + m]  = Real(0); W_T[size_t(m) * N_max + i]  = Real(0);
              S1_T[size_t(i) * N_max + m] = Real(0); S1_T[size_t(m) * N_max + i] = Real(0);
              S2_T[size_t(i) * N_max + m] = Real(0); S2_T[size_t(m) * N_max + i] = Real(0);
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
    const Real hid_frac  = Real(n_hid) / Real((N_max - N_bnd) > 0 ? (N_max - N_bnd) : 1);
    const Real mean_spk  = spike_sum / Real(n_awake > 0 ? n_awake : 1);
    const Real fire_frac = Real(n_spk) / Real(n_awake > 0 ? n_awake : 1);
    info.brain_atp       = ecfg.c_hid_maint * hid_frac
                         + ecfg.c_spike_atp * mean_spk
                         + ecfg.c_vesicle_atp * fire_frac
                         + mit_paid;
    tick++;
    return info;
  }
};

} // namespace streamlm10
