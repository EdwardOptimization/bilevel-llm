#pragma once
// Probe B1: Zero-Retrain FP32 vs int8_nearest vs int8_stochastic_round Living Connectome
// Exact mirror of StreamLM v11 1,984 B Pure-2-Cell physics scaled up to N = 16,384 (268.4M synapses)
// with compact RAM sparse S1_ij transient tag table (<0.05% density) and SIMD row accumulation.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace slb1 {

static constexpr int N_COCH   = 48;
static constexpr int OFF_PHON = 48;
static constexpr int N_PHON   = 8;
static constexpr int OFF_SPK  = 56;
static constexpr int N_SPK    = 4;
static constexpr int OFF_PROP = 60;
static constexpr int N_PROP   = 3;
static constexpr int IDX_GLOT = 63;
static constexpr int N_BND    = 64;

static constexpr int C_IN     = 8;
static constexpr int C_OUT    = 8;
static constexpr int L_IN     = 12;
static constexpr int L_OUT    = 3;
static constexpr int MAX_H    = 64;

static constexpr float Q_MAX   = 127.0f;
static constexpr float W_BOUND = 4.0f;
static constexpr float Q_SCALE = Q_MAX / W_BOUND;  // 31.75
static constexpr float INV_Q   = W_BOUND / Q_MAX;  // 0.031496063

static constexpr int MODE_FP32            = 0;
static constexpr int MODE_INT8_NEAREST    = 1;
static constexpr int MODE_INT8_STOCHASTIC = 2;

static constexpr uint8_t WIN_KNOWN_1HOP  = 0;
static constexpr uint8_t WIN_UNKNOWN     = 1;
static constexpr uint8_t WIN_POST_MUT    = 2;
static constexpr uint8_t WIN_FLOW_2HOP   = 3;
static constexpr uint8_t WIN_MULTI_TRUST = 4;
static constexpr uint8_t WIN_NEW_SPEAKER = 5;
static constexpr uint8_t WIN_SPOOF_TEXT  = 6;

static inline uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static inline uint64_t stream_seed(uint64_t base_seed, int s_idx) {
  uint64_t z = base_seed ^ (uint64_t(s_idx + 1) * 0x9E3779B97F4A7C15ULL);
  z = mix64(z);
  return z ? z : 0x123456789ABCDEF1ULL;
}

static inline float hash_normal(uint64_t k1, uint64_t k2) {
  uint64_t a = mix64(k1 ^ (k2 * 0x9E3779B97F4A7C15ULL));
  uint64_t b = mix64(a + 0x9E3779B97F4A7C15ULL);
  double u1 = double(a >> 40) * (1.0 / 16777216.0);
  double u2 = double(b >> 40) * (1.0 / 16777216.0);
  if (u1 < 1e-6) u1 = 1e-6;
  return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530718 * u2));
}

static inline float hash_u01(uint64_t k1, uint64_t k2, uint64_t tick, uint64_t salt) {
  uint64_t z = mix64(k1 ^ (k2 * 0x9E3779B97F4A7C15ULL) ^ (tick * 0xBF58476D1CE4E5B9ULL) ^ salt);
  return float(double(z >> 40) * (1.0 / 16777216.0));
}

static inline float clampf(float x, float lo, float hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

static inline float sigf(float x) {
  if (x > 20.0f) return 1.0f;
  if (x < -20.0f) return 0.0f;
  return 1.0f / (1.0f + std::exp(-x));
}

static inline float siluf(float x) { return x * sigf(x); }

static inline float softplusf(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return std::exp(x);
  return std::log1p(std::exp(x));
}

static inline float cortical_th_scale(int n_hid) {
  double nh = (n_hid < 8) ? 8.0 : double(n_hid);
  return float(std::sqrt(std::log(nh * 0.5) / std::log(64.0)));
}

static inline bool is_plastic_post(int i) {
  return (i >= OFF_PHON) && !(i >= OFF_SPK && i < IDX_GLOT);
}

static inline int action_index_of_byte(uint8_t b) {
  switch (b) {
    case '@': return 0; case '#': return 1; case '$': return 2; case '%': return 3;
    case '&': return 4; case '*': return 5; case '+': return 6; case '=': return 7;
    default:  return -1;
  }
}

static inline void encode_cochlea(uint8_t u8, float *out48) {
  for (int i = 0; i < N_COCH; ++i) out48[i] = 0.0f;
  if (u8 == 0) return;
  uint64_t h = mix64(uint64_t(u8) * 0x9E3779B97F4A7C15ULL ^ 0x517CC1B727220A95ULL);
  for (int b = 0; b < 4; ++b) {
    uint64_t hb = mix64(h + uint64_t(b) * 0xBF58476D1CE4E5B9ULL);
    int idx = b * 12 + int(hb % 12ULL);
    out48[idx] = 1.0f;
  }
}

static inline int8_t quant_nearest(float v) {
  float c = clampf(v, -W_BOUND, W_BOUND) * Q_SCALE;
  int q = int(std::lrintf(c));
  if (q > 127) q = 127;
  if (q < -127) q = -127;
  return int8_t(q);
}

static inline int8_t quant_stochastic(float v, uint64_t u_j, uint64_t u_i, uint64_t tick, uint64_t salt) {
  float c = clampf(v, -W_BOUND, W_BOUND) * Q_SCALE;
  float fl = std::floor(c);
  float frac = c - fl;
  int q = int(fl);
  if (frac > 0.0f) {
    float r = hash_u01(u_j, u_i, tick, salt);
    if (r < frac) q += 1;
  }
  if (q > 127) q = 127;
  if (q < -127) q = -127;
  return int8_t(q);
}

struct Pure2CellDNA {
  int H_c, H_l;
  float c_w1[MAX_H * C_IN];
  float c_w2[C_OUT * MAX_H];
  float l_w1[MAX_H * L_IN];
  float l_w2[L_OUT * MAX_H];

  void decode(const float *raw, int hc, int hl) {
    H_c = hc;
    H_l = hl;
    int off = 0;
    for (int i = 0; i < H_c * C_IN; ++i)  c_w1[i] = raw[off++];
    for (int i = 0; i < C_OUT * H_c; ++i) c_w2[i] = raw[off++];
    for (int i = 0; i < H_l * L_IN; ++i)  l_w1[i] = raw[off++];
    for (int i = 0; i < L_OUT * H_l; ++i) l_w2[i] = raw[off++];
  }

  inline void eval_vertex(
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
      float a = siluf(z);
      for (int q = 0; q < C_OUT; ++q) o[q] = std::fma(c_w2[q * H_c + h], a, o[q]);
    }
    leak_o    = sigf(o[0]);
    drive_o   = o[1];
    th_o      = softplusf(o[2]);
    noise_o   = 0.08f * sigf(o[3]);
    rdec_o    = sigf(o[4]);
    trophic_o = o[5];
    dend_o    = std::tanh(o[6]);
    cadec_o   = 0.85f * sigf(o[7]);
  }

  inline void eval_edge(
      float h_pre, float elig_pre, float h_post, float elig_post,
      float u_post, float cur_post, float dend_post,
      float w_ij, float s1_ij, float s2_ij, float blood_dE,
      float &dw_o, float &ds1_o, float &ds2_o) const {
    float ep_scale    = std::tanh(2.5f * elig_pre);
    float coact_gate  = ep_scale * std::tanh(2.5f * elig_post);
    float tag_gate    = std::tanh(2.5f * std::fabs(s1_ij));
    float active_gate = clampf(coact_gate + tag_gate, 0.0f, 1.0f);
    if (active_gate <= 0.0f) {
      dw_o = ds1_o = ds2_o = 0.0f;
      return;
    }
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
      float da = siluf(z) - siluf(zr);
      for (int q = 0; q < L_OUT; ++q) o[q] = std::fma(l_w2[q * H_l + h], da, o[q]);
    }
    dw_o  = active_gate * 4.0f * std::tanh(o[0]);
    ds1_o = coact_gate  * 1.2f * std::tanh(o[1]);
    ds2_o = active_gate * 0.8f * std::tanh(o[2]);
  }
};

struct S1Entry {
  int32_t col;
  float   val;
};

struct EnergyCfg {
  float E_init, E_cap, E_export, E_food, E_toxin, C_basal, C_speak_ATP, speak_th;
  float c_hid_maint, c_spike_atp, c_vesicle_atp;
};

static inline EnergyCfg stage_energy_cfg(int stage) {
  EnergyCfg c = {100.0f, 300.0f, 140.0f, 26.0f, 22.0f, 0.052f, 0.22f, 0.32f, 0.012f, 0.040f, 0.025f};
  if (stage <= 1) {
    c.E_food = 36.0f; c.E_toxin = 12.0f; c.C_speak_ATP = 0.22f;
    c.c_hid_maint = 0.012f; c.c_spike_atp = 0.040f; c.c_vesicle_atp = 0.025f;
  } else if (stage == 4) {
    c.E_cap = 460.0f; c.E_food = 24.0f; c.E_toxin = 30.0f; c.C_speak_ATP = 0.22f;
  } else {
    c.E_food = 28.0f; c.E_toxin = 22.0f; c.C_speak_ATP = 0.22f;
  }
  return c;
}

struct ProbeB1Result {
  float fitness;
  float repro_count;
  float known_1hop_acc;
  float flow_2hop_acc;
  float mean_2hop_latency;
  float prose_silence;
  float unknown_silence;
  float mean_active_hid;
  float mean_cur_rms;
  float mean_elig_pre;
  float frac_sub_half_lsb;
  float mean_abs_w_drift;
  float peak_s1_density;
  float ram_mb_connectome;
  float bytes_per_sec;
  float skip_plast_ratio;
  int   ticks_alive;
  int   known_1hop_tot;
  int   flow_2hop_tot;
};

struct LivingBrainB1 {
  int N = 0;
  int mode = MODE_FP32;
  Pure2CellDNA dna;
  uint64_t tick = 0;
  uint64_t birth_seed = 0;

  // Connectome storage (allocated once per brain size N)
  std::vector<float>  W_f, S2_f;
  std::vector<int8_t> W_q, S2_q;
  std::vector<float>  W0_coch; // [N_COCH * N_hid] reference for drift measurement

  // Ultra-sparse transient S1_ij table: one compact sorted/flat list per presynaptic row j
  std::vector<std::vector<S1Entry>> s1_rows;
  std::vector<int> s1_active_rows;
  std::vector<uint8_t> s1_row_flag;

  // Per-neuron state vectors
  std::vector<float> u, h, h_prev, cur, elig, elig_post, ca_dec, rate, dend;
  std::vector<uint64_t> uid;
  std::vector<int> spk_idx, elig_pre_idx, post_elig_idx;
  std::vector<int> row_touch_mark;
  int mark_epoch = 1;

  void init(int n_max, int quant_mode, const float *dna_raw, int hc, int hl, uint64_t seed) {
    N = n_max;
    mode = quant_mode;
    dna.decode(dna_raw, hc, hl);
    tick = 0;
    birth_seed = seed ? seed : 0x123456789ABCDEF1ULL;

    size_t nn = size_t(N) * size_t(N);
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
    int n_hid = N - N_BND;
    W0_coch.assign(size_t(N_COCH) * size_t(n_hid), 0.0f);

    s1_rows.assign(N, {});
    s1_active_rows.clear();
    s1_row_flag.assign(N, 0);

    u.assign(N, 0.0f);
    h.assign(N, 0.0f);
    h_prev.assign(N, 0.0f);
    cur.assign(N, 0.0f);
    elig.assign(N, 0.0f);
    elig_post.assign(N, 0.0f);
    ca_dec.assign(N, 0.425f);
    rate.assign(N, 0.0f);
    dend.assign(N, 0.0f);
    uid.resize(N);
    for (int i = 0; i < N; ++i) {
      uid[i] = mix64(birth_seed ^ (uint64_t(i + 1) * 0x9E3779B97F4A7C15ULL));
    }

    spk_idx.reserve(N);
    elig_pre_idx.reserve(N);
    post_elig_idx.reserve(N);
    row_touch_mark.assign(N, 0);
    mark_epoch = 1;

    // Embryonic cochlear random projection [0..47] -> [64..N)
    #pragma omp parallel for schedule(static) if (n_hid >= 2048)
    for (int j = 0; j < N_COCH; ++j) {
      for (int i = N_BND; i < N; ++i) {
        float w0 = 0.65f * hash_normal(uid[i], uid[j]);
        W0_coch[size_t(j) * size_t(n_hid) + size_t(i - N_BND)] = w0;
        size_t idx = size_t(j) * size_t(N) + size_t(i);
        if (mode == MODE_FP32) {
          W_f[idx]  = w0;
          S2_f[idx] = 1.0f;
        } else if (mode == MODE_INT8_NEAREST) {
          W_q[idx]  = quant_nearest(w0);
          S2_q[idx] = quant_nearest(1.0f);
        } else {
          W_q[idx]  = quant_stochastic(w0, uid[j], uid[i], 0ULL, 0xA11CE001ULL);
          S2_q[idx] = quant_nearest(1.0f);
        }
      }
    }
  }

  inline float read_w(int j, int i) const {
    size_t idx = size_t(j) * size_t(N) + size_t(i);
    return (mode == MODE_FP32) ? W_f[idx] : (float(W_q[idx]) * INV_Q);
  }
  inline float read_s2(int j, int i) const {
    size_t idx = size_t(j) * size_t(N) + size_t(i);
    return (mode == MODE_FP32) ? S2_f[idx] : (float(S2_q[idx]) * INV_Q);
  }

  inline void write_ws2(int j, int i, float w_new, float s2_new) {
    size_t idx = size_t(j) * size_t(N) + size_t(i);
    if (mode == MODE_FP32) {
      W_f[idx]  = w_new;
      S2_f[idx] = s2_new;
    } else if (mode == MODE_INT8_NEAREST) {
      W_q[idx]  = quant_nearest(w_new);
      S2_q[idx] = quant_nearest(s2_new);
    } else {
      W_q[idx]  = quant_stochastic(w_new, uid[j], uid[i], tick + 1ULL, 0x51A70001ULL);
      S2_q[idx] = quant_stochastic(s2_new, uid[j], uid[i], tick + 1ULL, 0x51A70002ULL);
    }
  }

  double current_s1_count() const {
    size_t tot = 0;
    for (int j : s1_active_rows) tot += s1_rows[j].size();
    return double(tot);
  }

  double connectome_ram_mb() const {
    size_t nn = size_t(N) * size_t(N);
    size_t base_b = (mode == MODE_FP32) ? (2ULL * nn * sizeof(float)) : (2ULL * nn * sizeof(int8_t));
    size_t s1_b = 0;
    for (int j : s1_active_rows) s1_b += s1_rows[j].capacity() * sizeof(S1Entry);
    return double(base_b + s1_b) / (1024.0 * 1024.0);
  }

  double measure_mean_abs_w_drift() const {
    int n_hid = N - N_BND;
    double sum = 0.0;
    size_t cnt = 0;
    // Sample/sum all plastic outgoing rows (all coch->hid + all hid->plast)
    #pragma omp parallel for reduction(+:sum,cnt) schedule(static) if (N >= 2048)
    for (int j = 0; j < N; ++j) {
      size_t row = size_t(j) * size_t(N);
      for (int i = OFF_PHON; i < N; ++i) {
        if (i == j || !is_plastic_post(i)) continue;
        float w = (mode == MODE_FP32) ? W_f[row + i] : (float(W_q[row + i]) * INV_Q);
        float w0 = (j < N_COCH && i >= N_BND) ? W0_coch[size_t(j) * size_t(n_hid) + size_t(i - N_BND)] : 0.0f;
        sum += std::fabs(double(w - w0));
        cnt++;
      }
    }
    return cnt > 0 ? (sum / double(cnt)) : 0.0;
  }

  void step(const float *x_ext, float blood_dE, float blood_E,
            double &out_brain_atp, int &out_hid_fire, double &out_cur_sq_sum,
            long long &out_edges_eval, long long &out_sub_half_lsb,
            int &out_n_elig_pre, const EnergyCfg &ecfg) {
    // 1. h -> h_prev, fast presynaptic calcium elig
    spk_idx.clear();
    elig_pre_idx.clear();
    float e_pre = 0.0f;
    float e_elig_pre = 0.0f;
    for (int j = 0; j < N; ++j) {
      float hp = h[j];
      h_prev[j] = hp;
      if (hp != 0.0f) {
        spk_idx.push_back(j);
        e_pre += hp * hp;
      }
      float ej = clampf(std::fma(ca_dec[j], elig[j], hp), 0.0f, 2.5f);
      if (ej < 0.04f) ej = 0.0f;
      elig[j] = ej;
      if (ej != 0.0f) {
        elig_pre_idx.push_back(j);
        e_elig_pre += ej * ej;
      }
    }
    out_n_elig_pre = int(elig_pre_idx.size());

    // 2. Unified Fast AMPA Synaptic Current (presynaptic-row-major SIMD gather-add)
    const float inv_rms = 1.0f / std::sqrt(e_pre + 1.0f);
    std::memset(cur.data(), 0, size_t(N) * sizeof(float));
    const int n_spk = int(spk_idx.size());
    if (n_spk > 0) {
      if (N >= 4096 && n_spk >= 4) {
        // Parallelize across postsynaptic blocks (zero atomics!)
        #pragma omp parallel for schedule(static)
        for (int blk = 0; blk < N; blk += 256) {
          int i_end = (blk + 256 < N) ? (blk + 256) : N;
          float *c_ptr = cur.data();
          for (int k = 0; k < n_spk; ++k) {
            int j = spk_idx[k];
            float hp = h_prev[j] * inv_rms;
            if (mode == MODE_FP32) {
              const float *wj = &W_f[size_t(j) * size_t(N)];
              #pragma omp simd
              for (int i = blk; i < i_end; ++i) c_ptr[i] += wj[i] * hp;
            } else {
              const int8_t *wj = &W_q[size_t(j) * size_t(N)];
              float hp_q = hp * INV_Q;
              #pragma omp simd
              for (int i = blk; i < i_end; ++i) c_ptr[i] += float(wj[i]) * hp_q;
            }
          }
        }
      } else {
        float *c_ptr = cur.data();
        for (int k = 0; k < n_spk; ++k) {
          int j = spk_idx[k];
          float hp = h_prev[j] * inv_rms;
          if (mode == MODE_FP32) {
            const float *wj = &W_f[size_t(j) * size_t(N)];
            #pragma omp simd
            for (int i = 0; i < N; ++i) c_ptr[i] += wj[i] * hp;
          } else {
            const int8_t *wj = &W_q[size_t(j) * size_t(N)];
            float hp_q = hp * INV_Q;
            #pragma omp simd
            for (int i = 0; i < N; ++i) c_ptr[i] += float(wj[i]) * hp_q;
          }
        }
      }
    }

    // 3. Homogeneous Soma C_theta (100% StreamLM v11 Pure SiLU)
    const int n_hid = N - N_BND;
    const float cort_th_mult = cortical_th_scale(n_hid);
    double spike_sum = 0.0;
    int hid_fire = 0;
    double cur_sq = 0.0;
    post_elig_idx.clear();

    if (N >= 4096) {
      #pragma omp parallel for reduction(+:spike_sum,hid_fire,cur_sq) schedule(static)
      for (int i = 0; i < N; ++i) {
        bool is_cort = (i >= N_BND);
        float x_in = is_cort ? 0.0f : x_ext[i];
        float u_old = u[i];
        float ci = cur[i];
        if (is_cort) cur_sq += double(ci) * double(ci);
        float leak, drv, th, namp, rdec, tr, dn, cdec;
        dna.eval_vertex(u_old, ci, x_in, h_prev[i], rate[i], blood_dE, blood_E,
                        leak, drv, th, namp, rdec, tr, dn, cdec);
        float eps = hash_normal(uid[i], tick + 1ULL);
        float un = clampf(std::fma(1.0f - leak, u_old, ci + x_in + std::fma(namp, eps, drv)), -5.0f, 5.0f);
        float th_eff = is_cort ? (th * cort_th_mult) : th;
        float hn = (un > th_eff) ? std::tanh(un - th_eff) : 0.0f;
        float th_ca = th_eff * sigf(-2.0f * dn);
        float post_ca = (un > th_ca) ? std::tanh(un - th_ca) : 0.0f;
        float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, 2.5f);
        if (ep < 0.04f) ep = 0.0f;

        u[i] = un;
        h[i] = hn;
        elig_post[i] = ep;
        ca_dec[i] = cdec;
        rate[i] = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
        dend[i] = dn;
        if (hn != 0.0f) {
          spike_sum += std::fabs(double(hn));
          if (is_cort) hid_fire++;
        }
      }
      for (int i = OFF_PHON; i < N; ++i) {
        if (elig_post[i] != 0.0f && is_plastic_post(i)) post_elig_idx.push_back(i);
      }
    } else {
      for (int i = 0; i < N; ++i) {
        bool is_cort = (i >= N_BND);
        float x_in = is_cort ? 0.0f : x_ext[i];
        float u_old = u[i];
        float ci = cur[i];
        if (is_cort) cur_sq += double(ci) * double(ci);
        float leak, drv, th, namp, rdec, tr, dn, cdec;
        dna.eval_vertex(u_old, ci, x_in, h_prev[i], rate[i], blood_dE, blood_E,
                        leak, drv, th, namp, rdec, tr, dn, cdec);
        float eps = hash_normal(uid[i], tick + 1ULL);
        float un = clampf(std::fma(1.0f - leak, u_old, ci + x_in + std::fma(namp, eps, drv)), -5.0f, 5.0f);
        float th_eff = is_cort ? (th * cort_th_mult) : th;
        float hn = (un > th_eff) ? std::tanh(un - th_eff) : 0.0f;
        float th_ca = th_eff * sigf(-2.0f * dn);
        float post_ca = (un > th_ca) ? std::tanh(un - th_ca) : 0.0f;
        float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, 2.5f);
        if (ep < 0.04f) ep = 0.0f;

        u[i] = un;
        h[i] = hn;
        elig_post[i] = ep;
        ca_dec[i] = cdec;
        rate[i] = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
        dend[i] = dn;
        if (hn != 0.0f) {
          spike_sum += std::fabs(double(hn));
          if (is_cort) hid_fire++;
        }
        if (ep != 0.0f && is_plastic_post(i)) post_elig_idx.push_back(i);
      }
    }
    out_hid_fire = hid_fire;
    out_cur_sq_sum = cur_sq;

    // 4. Frey & Morris S1_ij Tagging & Capture Plasticity (exact coact || tagged)
    const float mup_dw_scale = 1.0f / std::sqrt(e_elig_pre + 1.0f);
    const float half_lsb = 0.5f * INV_Q;
    long long edges_eval = 0;
    long long sub_half = 0;

    // Gather unique rows j where elig[j] != 0 || !s1_rows[j].empty()
    std::vector<int> work_rows;
    work_rows.reserve(elig_pre_idx.size() + s1_active_rows.size());
    int ep_mark = ++mark_epoch;
    if (ep_mark > 1000000000) {
      std::fill(row_touch_mark.begin(), row_touch_mark.end(), 0);
      ep_mark = mark_epoch = 1;
    }
    for (int j : elig_pre_idx) {
      row_touch_mark[j] = ep_mark;
      work_rows.push_back(j);
    }
    for (int j : s1_active_rows) {
      if (row_touch_mark[j] != ep_mark) {
        row_touch_mark[j] = ep_mark;
        work_rows.push_back(j);
      }
    }

    const int n_work = int(work_rows.size());
    const int n_post = int(post_elig_idx.size());

    #pragma omp parallel for reduction(+:edges_eval,sub_half) schedule(dynamic, 4) if (N >= 2048 && n_work >= 16)
    for (int wi = 0; wi < n_work; ++wi) {
      int j = work_rows[wi];
      float ej = elig[j];
      float hp = h_prev[j];
      auto &s1r = s1_rows[j];
      std::vector<S1Entry> next_s1;
      next_s1.reserve(s1r.size() + (ej != 0.0f ? 8 : 0));

      // Exact sorted merge-join of existing tagged cols (s1r) and coactive cols (post_elig_idx)
      size_t a = 0;
      int b = 0;
      const size_t na = s1r.size();
      const bool has_pre = (ej != 0.0f);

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
        if (i == j) continue;

        float w_old  = read_w(j, i);
        float s2_old = read_s2(j, i);
        float dw, ds1, ds2;
        dna.eval_edge(hp, ej, h[i], elig_post[i], u[i], cur[i], dend[i],
                      w_old, s1_old, s2_old, blood_dE, dw, ds1, ds2);
        float delta_w = mup_dw_scale * dw;
        if (std::fabs(delta_w) > 1e-9f && std::fabs(delta_w) < half_lsb) sub_half++;
        float w_new  = clampf(w_old + delta_w, -W_BOUND, W_BOUND);
        float s1_raw = clampf(std::fma(0.95f, s1_old, ds1), -W_BOUND, W_BOUND);
        float s1_new = (std::fabs(s1_raw) < 0.04f) ? 0.0f : s1_raw;
        float s2_new = clampf(s2_old + ds2, -W_BOUND, W_BOUND);
        write_ws2(j, i, w_new, s2_new);
        edges_eval++;
        if (s1_new != 0.0f) {
          next_s1.push_back({i, s1_new});
        }
      }
      s1r.swap(next_s1);
    }

    // Rebuild s1_active_rows from work_rows + untouched active rows
    for (int j : work_rows) {
      bool non_empty = !s1_rows[j].empty();
      if (non_empty && !s1_row_flag[j]) {
        s1_row_flag[j] = 1;
        s1_active_rows.push_back(j);
      } else if (!non_empty && s1_row_flag[j]) {
        s1_row_flag[j] = 0;
      }
    }
    // Compact s1_active_rows when cleared rows accumulate
    if (s1_active_rows.size() > 64) {
      size_t wp = 0;
      for (size_t k = 0; k < s1_active_rows.size(); ++k) {
        int j = s1_active_rows[k];
        if (s1_row_flag[j]) s1_active_rows[wp++] = j;
      }
      s1_active_rows.resize(wp);
    }

    out_edges_eval = edges_eval;
    out_sub_half_lsb = sub_half;

    double mean_spk = spike_sum / double(N);
    double fire_frac = double(n_spk) / double(N);
    out_brain_atp = double(ecfg.c_hid_maint) * 1.0
                  + double(ecfg.c_spike_atp) * mean_spk
                  + double(ecfg.c_vesicle_atp) * fire_frac;
    tick++;
  }
};

} // namespace slb1
