#pragma once
// ============================================================================
// StreamLM v9 — Layer-Free Pure-2-Cell Full-Duplex Endogenous-Flow Language Brain
//
// Strict Bitter-Lesson First-Principles Contract:
//   1. ONLY TWO homogeneous local primitives across the entire graph (identical
//      mathematical law to embodied StreamDNA v9.4):
//        * Vertex Cell C_theta (8 -> H_c -> 7): shared by EVERY node (cochlear,
//          phonological, voice/azimuth, proprioceptive, glottal motor, and
//          internal hidden interneurons). ZERO layer index, ZERO node coordinate,
//          ZERO Softmax, ZERO G_omega gate cell.
//        * Signed Edge Cell L_phi (10 -> H_l -> 3): shared by EVERY directed
//          synapse (j -> i) with two unlabeled local states (s1, s2) and
//          unlabeled postsynaptic dendritic messenger delta_i.
//          ZERO hardcoded (1 - m), ZERO hardcoded (x - I) prediction error,
//          ZERO pre*post product, ZERO BPTT / Cross-Entropy!
//   2. Vesicle-Triggered Active-Tile Sparse Plasticity + Complete Activity-muP:
//        * Incoming synaptic current I[i] = inv_rms * sum_j W[i,j] * h_prev[j]
//          with inv_rms = 1 / sqrt(E_pre + 1) -> O(1) current variance across
//          ALL cortical scales N_max in [80 .. 4,096] (252x hidden scaling!).
//        * Chemical synapses release vesicles ONLY when presynaptic axon fired
//          (h_prev[j] != 0); silent presynaptic axons (h_prev[j] == 0) emit
//          exact dw = ds1 = ds2 = 0, enabling lossless 16-neuron tile skipping
//          (exact 0.00e+00 dense equivalence!) and preventing passive prose
//          erasure of unrelated crystallized memories.
//   3. Intensive Event-Driven Metabolic Brain Economy + Self-Growing Pool:
//        * Cranial-normalized maintenance, spike, and vesicle-release ATP are
//          O(1) scale-invariant across N_max = 80 .. 4,096 while strictly
//          penalizing unnecessary firing and uninformative mitosis.
//   4. Full-Duplex Sensory/Motor Boundary (SLM9_N_BND = 64 = 4 x 16 tiles):
//        * [0..47]  : 48 sparse 4-of-48 deterministic cochlear raw-byte wires
//                     (exact 0 on u8 == 0 silent endogenous Flow ticks).
//        * [48..55] : 8 phonological symbol resonance wires (@#$%&*+=).
//        * [56..59] : 4 speaker / acoustic-azimuth wires (Arm A: fixed role ID;
//                     Arm B: 0.0 pure text; Arm C: per-life random voice/azimuth).
//        * [60..62] : 3 physical self-vocalization proprioception / efference wires.
//        * [63]     : 1 pure efferent glottal motor wire (x_ext[63] == 0 always;
//                     h[63] >= speak_th triggers overt speech argmax h[48..55]).
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef SLM9_HD
#if defined(__CUDACC__)
#define SLM9_HD __host__ __device__
#else
#define SLM9_HD
#endif
#endif

namespace streamlm9 {

#ifdef SLM9_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int SLM9_TILE       = 16;
static constexpr int SLM9_N_BND      = 64;
static constexpr int SLM9_N_COCH     = 48;
static constexpr int SLM9_OFF_PHON   = 48;
static constexpr int SLM9_N_PHON     = 8;
static constexpr int SLM9_OFF_SPK    = 56;
static constexpr int SLM9_N_SPK      = 4;
static constexpr int SLM9_OFF_PROP   = 60;
static constexpr int SLM9_N_PROP     = 3;
static constexpr int SLM9_IDX_GLOT   = 63;

static constexpr int SLM9_C_IN       = 8;
static constexpr int SLM9_C_OUT      = 7;
static constexpr int SLM9_L_IN       = 10;
static constexpr int SLM9_L_OUT      = 3;
static constexpr int SLM9_MAX_H      = 96;
static constexpr int SLM9_MAX_NODES  = 4096;

SLM9_HD static inline Real slm9_clamp(Real x, Real lo, Real hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
SLM9_HD static inline Real slm9_abs(Real x) { return x < Real(0) ? -x : x; }
SLM9_HD static inline Real slm9_fma(Real a, Real b, Real c) {
#if defined(__CUDA_ARCH__) && !defined(SLM9_USE_DOUBLE)
  return __fmaf_rn(a, b, c);
#else
  return a * b + c;
#endif
}
SLM9_HD static inline Real slm9_tanh(Real x) {
  Real xc = slm9_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SLM9_USE_DOUBLE)
  return tanhf(xc);
#else
  return std::tanh(xc);
#endif
}
SLM9_HD static inline Real slm9_sig(Real x) {
  Real xc = slm9_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SLM9_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
SLM9_HD static inline Real slm9_silu(Real z) { return z * slm9_sig(z); }
SLM9_HD static inline Real slm9_softplus(Real x) {
  if (x > Real(16)) return x;
#if defined(__CUDA_ARCH__) && !defined(SLM9_USE_DOUBLE)
  if (x < -16.0f) return __expf(x);
  return log1pf(__expf(x));
#else
  if (x < Real(-16)) return std::exp(x);
  return std::log1p(std::exp(x));
#endif
}

SLM9_HD static inline uint64_t slm9_mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
SLM9_HD static inline uint64_t slm9_stream_seed(uint64_t base_seed, int stream_idx) {
  return slm9_mix64(base_seed ^ (uint64_t(stream_idx + 1) * 0x9e3779b97f4a7c15ULL));
}
SLM9_HD static inline Real slm9_hash_normal(uint64_t k1, uint64_t k2) {
  uint64_t a = slm9_mix64(k1 ^ (k2 * 0x9e3779b97f4a7c15ULL));
  uint64_t b = slm9_mix64(a + 0x9e3779b97f4a7c15ULL);
  Real u1 = Real(a >> 40) * Real(1.0 / 16777216.0);
  Real u2 = Real(b >> 40) * Real(1.0 / 16777216.0);
  if (u1 < Real(1e-6)) u1 = Real(1e-6);
  return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
}

// Deterministic collision-free sparse 4-of-48 non-negative cochlear hair-cell tuning curve for raw bytes 1..255.
// u8 == 0 is reserved for pure sensory silence (Endogenous Flow ticks -> exact 0 on all 48 wires!).
SLM9_HD static inline void slm9_encode_cochlea(uint8_t u8, Real *x_coch48) {
  for (int c = 0; c < SLM9_N_COCH; ++c) x_coch48[c] = Real(0);
  if (u8 == 0) return;
  uint64_t h = slm9_mix64(uint64_t(u8) * 0x9e3779b97f4a7c15ULL ^ 0x517cc1b727220a95ULL);
  // 4 disjoint 12-wire tonotopic bands (0..11, 12..23, 24..35, 36..47), non-negative +0.5 -> exact L2 norm = 1.0!
  for (int b = 0; b < 4; ++b) {
    uint64_t hb = slm9_mix64(h + uint64_t(b) * 0xbf58476d1ce4e5b9ULL);
    int idx = b * 12 + int(hb % 12ULL);
    x_coch48[idx] = Real(0.5);
  }
}

// Action symbol table: '@'(64), '#'(35), '$'(36), '%'(37), '&'(38), '*'(42), '+'(43), '='(61)
SLM9_HD static inline int slm9_action_index_of_byte(uint8_t u8) {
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

// Pure-2-Cell Variable-Width Digital DNA (H_c=10, H_l=10 -> 280 floats = 1,120 B ~ 1.09 KB)
struct StreamLMDNAv9 {
  int H_c;
  int H_l;
  Real c_w1[SLM9_MAX_H * SLM9_C_IN];
  Real c_w2[SLM9_C_OUT * SLM9_MAX_H];
  Real l_w1[SLM9_MAX_H * SLM9_L_IN];
  Real l_w2[SLM9_L_OUT * SLM9_MAX_H];

  SLM9_HD static inline int float_count(int hc, int hl) {
    return hc * (SLM9_C_IN + SLM9_C_OUT) + hl * (SLM9_L_IN + SLM9_L_OUT);
  }
  SLM9_HD static inline int byte_count(int hc, int hl) {
    return float_count(hc, hl) * 4;
  }

  SLM9_HD void decode(const float *raw, int hc, int hl) {
    H_c = hc;
    H_l = hl;
    int off = 0;
    for (int i = 0; i < H_c * SLM9_C_IN; ++i)  c_w1[i] = Real(raw[off++]);
    for (int i = 0; i < SLM9_C_OUT * H_c; ++i) c_w2[i] = Real(raw[off++]);
    for (int i = 0; i < H_l * SLM9_L_IN; ++i)  l_w1[i] = Real(raw[off++]);
    for (int i = 0; i < SLM9_L_OUT * H_l; ++i) l_w2[i] = Real(raw[off++]);
  }

  SLM9_HD static inline void duplicate_2x(
      const float *src_raw, int hc, int hl, float *dst_raw,
      float jitter_eps, uint64_t seed) {
    int hc2 = hc * 2, hl2 = hl * 2;
    int s_cw1 = 0;
    int s_cw2 = s_cw1 + hc * SLM9_C_IN;
    int s_lw1 = s_cw2 + SLM9_C_OUT * hc;
    int s_lw2 = s_lw1 + hl * SLM9_L_IN;

    int d_cw1 = 0;
    int d_cw2 = d_cw1 + hc2 * SLM9_C_IN;
    int d_lw1 = d_cw2 + SLM9_C_OUT * hc2;
    int d_lw2 = d_lw1 + hl2 * SLM9_L_IN;

    for (int h = 0; h < hc; ++h) {
      for (int j = 0; j < SLM9_C_IN; ++j) {
        float v = src_raw[s_cw1 + h * SLM9_C_IN + j];
        dst_raw[d_cw1 + h * SLM9_C_IN + j] = v;
        float jit = jitter_eps * float(slm9_hash_normal(seed + 11ULL, uint64_t(h * 31 + j)));
        dst_raw[d_cw1 + (hc + h) * SLM9_C_IN + j] = v + jit;
      }
    }
    for (int q = 0; q < SLM9_C_OUT; ++q) {
      for (int h = 0; h < hc; ++h) {
        dst_raw[d_cw2 + q * hc2 + h]      = src_raw[s_cw2 + q * hc + h];
        dst_raw[d_cw2 + q * hc2 + hc + h] = 0.0f;
      }
    }
    for (int h = 0; h < hl; ++h) {
      for (int j = 0; j < SLM9_L_IN; ++j) {
        float v = src_raw[s_lw1 + h * SLM9_L_IN + j];
        dst_raw[d_lw1 + h * SLM9_L_IN + j] = v;
        float jit = jitter_eps * float(slm9_hash_normal(seed + 29ULL, uint64_t(h * 37 + j)));
        dst_raw[d_lw1 + (hl + h) * SLM9_L_IN + j] = v + jit;
      }
    }
    for (int q = 0; q < SLM9_L_OUT; ++q) {
      for (int h = 0; h < hl; ++h) {
        dst_raw[d_lw2 + q * hl2 + h]      = src_raw[s_lw2 + q * hl + h];
        dst_raw[d_lw2 + q * hl2 + hl + h] = 0.0f;
      }
    }
  }

  SLM9_HD inline void eval_vertex(
      Real u_i, Real cur_i, Real x_in_i, Real h_prev_i,
      Real rate_i, Real blood_dE, Real blood_E,
      Real &leak_o, Real &drive_o, Real &th_o,
      Real &noise_o, Real &rdec_o, Real &trophic_o, Real &dend_o) const {
    Real x[SLM9_C_IN] = {u_i, cur_i, x_in_i, h_prev_i, rate_i, blood_dE, blood_E, Real(1)};
    Real o[SLM9_C_OUT] = {Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0)};
    for (int h = 0; h < H_c; ++h) {
      const Real *wh = &c_w1[h * SLM9_C_IN];
      Real z = Real(0);
      for (int j = 0; j < SLM9_C_IN; ++j) z = slm9_fma(wh[j], x[j], z);
      Real a = slm9_silu(z);
      for (int q = 0; q < SLM9_C_OUT; ++q) o[q] = slm9_fma(c_w2[q * H_c + h], a, o[q]);
    }
    leak_o    = slm9_sig(o[0]);
    drive_o   = o[1];
    th_o      = slm9_softplus(o[2]);
    noise_o   = Real(0.25) * slm9_sig(o[3]);
    rdec_o    = slm9_sig(o[4]);
    trophic_o = o[5];
#ifdef SLM9_NO_DENDRITE
    dend_o    = Real(0);
#else
    dend_o    = slm9_tanh(o[6]);
#endif
  }

  SLM9_HD inline void eval_edge(
      Real h_pre, Real h_post, Real u_post, Real cur_post, Real dend_post,
      Real w_ij, Real s1_ij, Real s2_ij, Real blood_dE,
      Real &dw_o, Real &ds1_o, Real &ds2_o) const {
    Real x[SLM9_L_IN]  = {h_pre, h_post, u_post, cur_post, dend_post, w_ij, s1_ij, s2_ij, blood_dE, Real(1)};
    Real xr[SLM9_L_IN] = {h_pre, Real(0), Real(0), Real(0), Real(0),  w_ij, s1_ij, s2_ij, Real(0),  Real(1)};
    Real o[SLM9_L_OUT] = {Real(0), Real(0), Real(0)};
    for (int h = 0; h < H_l; ++h) {
      const Real *wh = &l_w1[h * SLM9_L_IN];
      Real z = Real(0), zr = Real(0);
      for (int j = 0; j < SLM9_L_IN; ++j) {
        z  = slm9_fma(wh[j], x[j], z);
        zr = slm9_fma(wh[j], xr[j], zr);
      }
      Real da = slm9_silu(z) - slm9_silu(zr);
      for (int q = 0; q < SLM9_L_OUT; ++q) o[q] = slm9_fma(l_w2[q * H_l + h], da, o[q]);
    }
    dw_o  = Real(1.25) * slm9_tanh(o[0]);
    ds1_o = Real(0.50) * slm9_tanh(o[1]);
    ds2_o = Real(0.50) * slm9_tanh(o[2]);
  }
};

struct StreamLMEnergyConfig {
  Real E_init;
  Real E_cap;          // Homeostatic energy ceiling -> exports net work (+1 exported work unit, E -= E_export)
  Real E_export;
  Real E_food;         // True predicted consequence reward
  Real E_toxin;        // Wrong / stale / unknown / prose-hallucination consequence penalty
  Real C_basal;        // Basal cellular homeostasis drain per tick
  Real C_speak_ATP;    // Physical vocalization ATP cost
  Real speak_th;       // Glottal motor threshold on h[63]
  Real c_hid_maint;    // Intensive hidden cortex maintenance scale
  Real c_spike_atp;    // Intensive firing ATP scale
  Real c_vesicle_atp;  // Intensive presynaptic vesicle-release ATP scale
  Real mitosis_cost;   // Intensive pool-normalized awakening energy
  Real apoptosis_th;   // Trophic threshold returning silent cell to dormancy

  SLM9_HD static inline StreamLMEnergyConfig defaults() {
    return {
      Real(100.0),  // E_init
      Real(300.0),  // E_cap (Homeostatic cap preventing early blood-bar hoarding!)
      Real(140.0),  // E_export (Exported net work unit)
      Real(26.0),   // E_food
      Real(22.0),   // E_toxin (on wrong/stale/unknown/liar encounter action!)
      Real(0.052),  // C_basal (~73 E over 1,400t screening so nascent +10E foraging isn't censored at E=0, while >2,000t test starves stone!)
      Real(0.22),   // C_speak_ATP (pure physical muscle ATP cost on EVERY vocal tick, incl. prose babbling!)
      Real(0.32),   // speak_th (above unlearned w0=0.12 background ~0.16 -> 100% prose/unk silence, crossed after 1-shot LTP!)
      Real(0.012),  // c_hid_maint (intensive over hid_frac)
      Real(0.040),  // c_spike_atp (intensive over mean_spk)
      Real(0.025),  // c_vesicle_atp (intensive over fire_frac)
      Real(4.0),    // mitosis_cost (pool-normalized total energy to wake entire dormant pool)
      Real(-2.0)    // apoptosis_th
    };
  }
};

struct StreamLMStepInfo {
  Real brain_atp;
  int  n_awake;
  int  n_hid;
  int  n_firing;
  int  mitosis_ev;
  int  apoptosis_ev;
  int  tiles_skipped;
  int  tiles_total;
  int  active_presyn;
};

// Flat Zero-Malloc Self-Growing Pure-2-Cell Language Graph Brain (Scales N_max = 80 .. 4,096!)
struct StreamLMBrainV9 {
  StreamLMDNAv9 dna;
  StreamLMEnergyConfig ecfg;
  int N_bnd;
  int N_max;
  int n_awake;
  int active_idx[SLM9_MAX_NODES];
  int presyn_idx[SLM9_MAX_NODES];
  uint64_t tick;
  uint64_t birth_seed;

  // Stored in column-major / presynaptic-major layout W_T[j * N_max + i] (edge j -> i)
  // AND row-major or direct access: wait! Look at BOTH steps:
  //   Step 2 (forward current): cur[i] = sum_{j: h_prev[j]!=0} W_T[j * N_max + i] * h_prev[j]
  //   Step 4 (vesicle plasticity): for j with h_prev[j]!=0, loop over awake targets i -> W_T[j * N_max + i]!
  // BOTH forward current AND vesicle-triggered plasticity access W_T[j * N_max + i] CONTIGUOUSLY in i!
  // That makes BOTH steps 100% L1-cache / SIMD / warp-coalesced contiguous vector sweeps!!
  Real     *W_T;      // [N_max * N_max] W_T[j * N_max + i] = directed weight (j -> i)
  Real     *S1_T;     // [N_max * N_max] local synapse state 1 on (j -> i)
  Real     *S2_T;     // [N_max * N_max] local synapse state 2 on (j -> i)
  Real     *u;        // [N_max]
  Real     *h;        // [N_max]
  Real     *h_prev;   // [N_max]
  Real     *cur;      // [N_max]
  Real     *rate;     // [N_max]
  Real     *trophic;  // [N_max]
  Real     *dend;     // [N_max]
  uint64_t *uid;      // [N_max]
  uint8_t  *alive;    // [N_max]
  uint8_t  *tile_nz;  // [N_max / 16]

  SLM9_HD static inline size_t required_real_count(int n_max) {
    return size_t(3) * size_t(n_max) * size_t(n_max) + size_t(7) * size_t(n_max);
  }
  SLM9_HD static inline size_t required_u64_count(int n_max) { return size_t(n_max); }
  SLM9_HD static inline size_t required_u8_count(int n_max)  { return size_t(n_max + (n_max / SLM9_TILE)); }

  SLM9_HD void bind_arena(
      int n_bnd, int n_max,
      Real *real_slab, uint64_t *u64_slab, uint8_t *u8_slab) {
    N_bnd = n_bnd;
    N_max = n_max;
    size_t nn = size_t(n_max) * size_t(n_max);
    W_T     = real_slab; real_slab += nn;
    S1_T    = real_slab; real_slab += nn;
    S2_T    = real_slab; real_slab += nn;
    u       = real_slab; real_slab += n_max;
    h       = real_slab; real_slab += n_max;
    h_prev  = real_slab; real_slab += n_max;
    cur     = real_slab; real_slab += n_max;
    rate    = real_slab; real_slab += n_max;
    trophic = real_slab; real_slab += n_max;
    dend    = real_slab;
    uid     = u64_slab;
    alive   = u8_slab;   u8_slab += n_max;
    tile_nz = u8_slab;
  }

  SLM9_HD void rebuild_active_list() {
    n_awake = 0;
    for (int i = 0; i < N_max; ++i) {
      if (alive[i]) active_idx[n_awake++] = i;
    }
  }

  // Anatomical birth weight reference:
  //   * Afferent sensory->hidden (j < 63, i >= 63): 0.55 * N(0,1)
  //   * Layer-free recurrent hidden<->hidden (j >= 64, i >= 63): 0.25 * N(0,1)
  //   * Newborn vocal tabula rasa (i in 48..55) & pure afferent receptors (i < 48 or 56..62): 0.0 at birth!
  //   All awake synapses (j -> i, i >= 48) remain 100% plastic under the exact same L_phi cell during life!
  SLM9_HD static inline Real birth_weight_formula(int i, int j, uint64_t uid_i, uint64_t uid_j) {
    if (i == j) return Real(0);
    if (i < SLM9_IDX_GLOT) return Real(0); // afferent receptors & newborn vocal tabula rasa 48..55 start at 0!
    // Target i >= 63 (glottal motor 63 & layer-free hidden cortex 64..N_max):
    // Thalamocortical sensory->hidden (j < 63) provides sparse random feature basis;
    // Intracortical associative hidden<->hidden (j >= 63) starts tabula rasa (0.0) & wires online via L_phi!
    if (j < SLM9_IDX_GLOT) return Real(0.65) * slm9_hash_normal(uid_i, uid_j);
    return Real(0);
  }

  SLM9_HD void init_birth(
      const float *dna_raw, int hc, int hl, int n_init_hid,
      uint64_t seed, StreamLMEnergyConfig cfg = StreamLMEnergyConfig::defaults()) {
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
      cur[i]     = Real(0);
      rate[i]    = Real(0);
      trophic[i] = Real(0);
      dend[i]    = Real(0);
      uid[i]     = slm9_mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    }
    int n_tiles = N_max / SLM9_TILE;
    for (int t = 0; t < n_tiles; ++t) tile_nz[t] = uint8_t(0);
    rebuild_active_list();

    for (int j = 0; j < N_max; ++j) {
      Real *wj  = &W_T[size_t(j) * N_max];
      Real *s1j = &S1_T[size_t(j) * N_max];
      Real *s2j = &S2_T[size_t(j) * N_max];
      for (int i = 0; i < N_max; ++i) {
        s1j[i] = Real(0);
        s2j[i] = Real(0);
        if (alive[i] && alive[j] && i != j) {
          wj[i] = birth_weight_formula(i, j, uid[i], uid[j]);
        } else {
          wj[i] = Real(0);
        }
      }
    }
  }

  // Always-learning irreversible 1-tick step.
  // dense_ref=true disables 16-neuron tile skipping to verify exact 0.00e+00 sparse==dense equivalence!
  SLM9_HD StreamLMStepInfo step(
      const Real *x_ext, Real blood_dE, Real blood_E, Real raw_E,
      Real *h_bnd_out, bool plasticity_on = true, bool mitosis_on = true, bool dense_ref = false) {
    StreamLMStepInfo info{};
    const int n_tiles = N_max / SLM9_TILE;
    info.tiles_total = n_tiles;

    // 1. Shift h -> h_prev, compute presynaptic energy E_pre, build 16-neuron tile bitmap & active presyn list
    Real e_pre = Real(0);
    int n_presyn = 0;
    for (int i = 0; i < N_max; ++i) {
      Real hp = h[i];
      h_prev[i] = hp;
      if (hp != Real(0)) {
        presyn_idx[n_presyn++] = i;
        e_pre = slm9_fma(hp, hp, e_pre);
      }
    }
    info.active_presyn = n_presyn;
    const Real inv_rms = Real(1) / std::sqrt(e_pre + Real(1));

    for (int t = 0; t < n_tiles; ++t) {
      uint8_t nz = 0;
      int j0 = t * SLM9_TILE;
      for (int j = j0; j < j0 + SLM9_TILE; ++j) {
        if (h_prev[j] != Real(0)) { nz = 1; break; }
      }
      tile_nz[t] = nz;
      if (!nz) info.tiles_skipped++;
    }

    // 2. Presynaptic-driven contiguous Activity-muP synaptic current accumulation:
    //    cur[i] = inv_rms * sum_j W_T[j * N_max + i] * h_prev[j]
    for (int ai = 0; ai < n_awake; ++ai) cur[active_idx[ai]] = Real(0);
    if (dense_ref) {
      for (int j = 0; j < N_max; ++j) {
        Real hp = h_prev[j];
        const Real *wj = &W_T[size_t(j) * N_max];
        for (int ai = 0; ai < n_awake; ++ai) {
          int i = active_idx[ai];
          cur[i] = slm9_fma(wj[i], hp, cur[i]);
        }
      }
    } else {
      for (int t = 0; t < n_tiles; ++t) {
        if (!tile_nz[t]) continue;
        int j0 = t * SLM9_TILE;
        for (int j = j0; j < j0 + SLM9_TILE; ++j) {
          Real hp = h_prev[j];
          if (hp == Real(0)) continue;
          const Real *wj = &W_T[size_t(j) * N_max];
          for (int ai = 0; ai < n_awake; ++ai) {
            int i = active_idx[ai];
            cur[i] = slm9_fma(wj[i], hp, cur[i]);
          }
        }
      }
    }
    for (int ai = 0; ai < n_awake; ++ai) cur[active_idx[ai]] *= inv_rms;

    // 3. Homogeneous Vertex Cell C_theta update across awake cells
    Real spike_sum = Real(0);
    int n_hid = 0, n_fire = 0;
    for (int ai = 0; ai < n_awake; ++ai) {
      int i = active_idx[ai];
      if (i >= N_bnd) n_hid++;
      Real x_in = (i < N_bnd) ? x_ext[i] : Real(0);
      Real u_old = u[i];
      Real leak, drv, th, namp, rdec, tr, dn;
      dna.eval_vertex(u_old, cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                      leak, drv, th, namp, rdec, tr, dn);
      Real eps = slm9_hash_normal(uid[i], tick + 1ULL);
      // Biophysical subthreshold dendritic trace u_i + voltage-gated Mg2+ unblock somatic potential:
      Real un = slm9_clamp(slm9_fma(Real(1) - leak, u_old, slm9_fma(namp, eps, drv)), Real(-5), Real(5));
      // When x_in != 0 (direct receptor stimulation), soma responds directly to un; when driven via
      // dendritic synapses, rdec blends direct integration with local NMDA coincidence drv * tanh(u_old)!
      Real nmda_coinc = drv * slm9_tanh(Real(2) * u_old);
      Real u_soma = (Real(1) - rdec) * un + rdec * (nmda_coinc + x_in * Real(2.5));
      Real hn = (u_soma > th) ? slm9_tanh(u_soma - th) : Real(0);
      u[i]       = un;
      h[i]       = hn;
      rate[i]    = Real(0.85) * rate[i] + Real(0.15) * hn;
      trophic[i] = tr;
      dend[i]    = dn;
      if (hn != Real(0)) { n_fire++; spike_sum += slm9_abs(hn); }
    }

    if (h_bnd_out) {
      for (int i = 0; i < N_bnd; ++i) h_bnd_out[i] = h[i];
    }

    // 4. Vesicle-Triggered Signed Edge Cell L_phi Plasticity (h_prev[j] != 0 ONLY -> exact 0.00e+00 tile parity!)
    if (plasticity_on) {
      const Real mup_dw_scale = inv_rms;
      if (dense_ref) {
        for (int aj = 0; aj < n_awake; ++aj) {
          int j = active_idx[aj];
          Real hp = h_prev[j];
          if (hp == Real(0)) continue;
          Real *wj  = &W_T[size_t(j) * N_max];
          Real *s1j = &S1_T[size_t(j) * N_max];
          Real *s2j = &S2_T[size_t(j) * N_max];
          for (int ai = 0; ai < n_awake; ++ai) {
            int i = active_idx[ai];
            if (i == j || i < SLM9_OFF_PHON || (i >= SLM9_OFF_SPK && i < SLM9_IDX_GLOT)) continue;
            Real dw, ds1, ds2;
            dna.eval_edge(hp, h[i], u[i], cur[i], dend[i], wj[i], s1j[i], s2j[i], blood_dE, dw, ds1, ds2);
            wj[i]  = slm9_clamp(wj[i]  + mup_dw_scale * dw, Real(-4), Real(4));
            s1j[i] = slm9_clamp(s1j[i] + ds1, Real(-4), Real(4));
            s2j[i] = slm9_clamp(s2j[i] + ds2, Real(-4), Real(4));
          }
        }
      } else {
        for (int t = 0; t < n_tiles; ++t) {
          if (!tile_nz[t]) continue;
          int j0 = t * SLM9_TILE;
          for (int j = j0; j < j0 + SLM9_TILE; ++j) {
            Real hp = h_prev[j];
            if (hp == Real(0) || !alive[j]) continue;
            Real *wj  = &W_T[size_t(j) * N_max];
            Real *s1j = &S1_T[size_t(j) * N_max];
            Real *s2j = &S2_T[size_t(j) * N_max];
            for (int ai = 0; ai < n_awake; ++ai) {
              int i = active_idx[ai];
              if (i == j || i < SLM9_OFF_PHON || (i >= SLM9_OFF_SPK && i < SLM9_IDX_GLOT)) continue;
              Real dw, ds1, ds2;
              dna.eval_edge(hp, h[i], u[i], cur[i], dend[i], wj[i], s1j[i], s2j[i], blood_dE, dw, ds1, ds2);
              wj[i]  = slm9_clamp(wj[i]  + mup_dw_scale * dw, Real(-4), Real(4));
              s1j[i] = slm9_clamp(s1j[i] + ds1, Real(-4), Real(4));
              s2j[i] = slm9_clamp(s2j[i] + ds2, Real(-4), Real(4));
            }
          }
        }
      }
    }

    // 5. Self-Growing Dormant Cell Pool (Mitosis & Apoptosis via C_theta trophic ONLY!)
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
          cur[dorm_k]     = Real(0);
          rate[dorm_k]    = Real(0);
          trophic[dorm_k] = Real(0);
          dend[dorm_k]    = Real(0);
          uid[dorm_k]     = slm9_mix64(uid[best_p] ^ ((tick + 1ULL) * 0x9e3779b97f4a7c15ULL));
          // Outgoing column W_T[dorm_k * N_max + i] = EXACT 0.0 -> 0.00e+00 immediate behavioral shock!
          // Incoming weights W_T[m * N_max + dorm_k] inherited with symmetry-breaking jitter.
          for (int m = 0; m < N_max; ++m) {
            W_T[size_t(dorm_k) * N_max + m]  = Real(0);
            S1_T[size_t(dorm_k) * N_max + m] = Real(0);
            S2_T[size_t(dorm_k) * N_max + m] = Real(0);
            S1_T[size_t(m) * N_max + dorm_k] = Real(0);
            S2_T[size_t(m) * N_max + dorm_k] = Real(0);
            if (alive[m] && m != dorm_k) {
              W_T[size_t(m) * N_max + dorm_k] = Real(0.5) * W_T[size_t(m) * N_max + best_p]
                                              + Real(0.15) * slm9_hash_normal(uid[dorm_k], uid[m]);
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

      for (int ai = 0; ai < n_awake; ++ai) {
        int i = active_idx[ai];
        if (i < N_bnd || i == dorm_k) continue;
        if (h[i] == Real(0) && rate[i] < Real(1e-3) && trophic[i] < ecfg.apoptosis_th) {
          alive[i] = uint8_t(0);
          u[i] = h[i] = h_prev[i] = cur[i] = rate[i] = trophic[i] = dend[i] = Real(0);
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
      if (list_dirty) rebuild_active_list();
    }

    info.n_awake  = n_awake;
    info.n_hid    = n_hid;
    info.n_firing = n_fire;
    const Real hid_frac  = Real(n_hid) / Real((N_max - N_bnd) > 0 ? (N_max - N_bnd) : 1);
    const Real mean_spk  = spike_sum / Real(n_awake > 0 ? n_awake : 1);
    const Real fire_frac = Real(n_presyn) / Real(n_awake > 0 ? n_awake : 1);
    info.brain_atp       = ecfg.c_hid_maint * hid_frac
                         + ecfg.c_spike_atp * mean_spk
                         + ecfg.c_vesicle_atp * fire_frac
                         + mit_paid;
    tick++;
    return info;
  }
};

} // namespace streamlm9
