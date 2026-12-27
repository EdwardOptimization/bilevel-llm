#pragma once
// ============================================================================
// Starship IFT-2B — Zero-Retrain Port-Count Invariance Living Brain
//                   (M = 8 -> 42 -> 96 Printable-ASCII Motor Channels)
//
// Homogeneous Current-Invariance Theorem ("所有输入输出都是电流"):
//   Because C_theta and L_phi share identical neural weights across every node
//   and edge with ZERO port IDs, wiring M = 8, M = 42, or M = 96 printable-ASCII
//   vocal motor channels requires ZERO DNA edits and ZERO evolution!
//
// Exact Boundary Symmetry with StreamLM v12 (1,984 B) & v13 (1,992 B):
//   [0 .. 47]             : 48 Cochlear sensory receptors (hears ALL bytes u8)
//   [48 .. 48+M)          : M direct vocal motor-echo channels
//                           (x_ext[48+c] = 1.0 ONLY during vocal demonstration
//                            of target char c — NEVER during reading/prose!)
//   [48+M .. 48+M+4)      : 4 speaker/turn channels
//   [48+M+4 .. 48+M+7)    : 3 proprioceptive vocal-phase channels
//   [48+M+7]              : Glottis vocal gate (1 + h[idx_glot])
//   [48+M+8 .. N_max)     : Homogeneous cortical pool (W[cort, cort] = 0 at birth,
//                           embryonic 0.65*N(0,1) s2=1.0 from sensory -> cortex)
//
// ZERO tokenizers, ZERO Softmax, ZERO Attention, ZERO KV-cache, ZERO crutches.
// ============================================================================

#include "nvme_living_brain_ift2.hpp"
#include <string>

namespace ift2_port {

using ift2::clampf;
using ift2::absf;
using ift2::tanhf_c;
using ift2::sigf_c;
using ift2::mix64;
using ift2::hash_normal;
using ift2::quant_nearest;
using ift2::fast_tanhf_c;
using ift2::Pure2CellDNA;
using ift2::S1Entry;
using ift2::INV_Q;
using ift2::W_BOUND;

static constexpr int P_N_COCH   = 48;
static constexpr int P_OFF_PHON = 48;
static constexpr int P_N_SPK    = 4;
static constexpr int P_N_PROP   = 3;

static constexpr char TABLE_8[9]   = "@#$%&*+=";
static constexpr char TABLE_42[43] = "0123456789abcdefghijklmnopqrstuvwxyz+-=? \n";

static inline int char_to_port_idx(uint8_t u8, int M) {
  if (M == 8) {
    return ift2::action_index_of_byte(u8);
  }
  if (M == 42) {
    if (u8 >= 'A' && u8 <= 'Z') u8 = uint8_t(u8 - 'A' + 'a');
    if (u8 >= '0' && u8 <= '9') return int(u8 - '0');
    if (u8 >= 'a' && u8 <= 'z') return 10 + int(u8 - 'a');
    switch (u8) {
      case '+':  return 36;
      case '-':  return 37;
      case '=':  return 38;
      case '?':  return 39;
      case ' ':  return 40;
      case '\n': return 41;
      default:   return -1;
    }
  }
  if (M == 96) {
    // Full 96-channel printable ASCII: 0x20 (' ') .. 0x7E ('~') -> 0..94, '\n' -> 95
    if (u8 >= 32 && u8 <= 126) return int(u8 - 32);
    if (u8 == '\n') return 95;
    return -1;
  }
  return -1;
}

static inline uint8_t port_idx_to_char(int idx, int M) {
  if (idx < 0 || idx >= M) return 0;
  if (M == 8)  return uint8_t(TABLE_8[idx]);
  if (M == 42) return uint8_t(TABLE_42[idx]);
  if (M == 96) return (idx == 95) ? uint8_t('\n') : uint8_t(32 + idx);
  return 0;
}

struct PortEnergyCfg {
  float E_init        = 100.0f;
  float E_cap         = 300.0f;
  float E_export      = 140.0f;
  float E_food        = 36.0f;
  float E_toxin       = 14.0f;
  float C_basal       = 0.052f;
  float C_speak_ATP   = 0.22f;
  float speak_th      = 0.32f;
  float c_hid_maint   = 0.012f;
  float c_spike_atp   = 0.040f;
  float c_vesicle_atp = 0.025f;
};

struct PortStepOut {
  uint8_t emitted_byte = 0;
  int     emitted_idx  = -1;
  float   best_voc     = 0.0f;
  double  brain_atp    = 0.0;
  int     n_hid_firing = 0;
};

struct PortInvariantBrain {
  int N_max    = 0;
  int n_awake  = 0;
  int M_ports  = 8;
  int off_spk  = 56;
  int off_prop = 60;
  int idx_glot = 63;
  int n_bnd    = 64;
  int mode     = ift2::MODE_INT8_NEAREST;
  float g_inh  = 0.0f;
  uint64_t tick = 0;
  uint64_t birth_seed = 0;
  Pure2CellDNA dna;
  PortEnergyCfg ecfg;

  std::vector<float>  W_f, S2_f;
  std::vector<int8_t> W_q, S2_q;

  std::vector<std::vector<S1Entry>> s1_rows;
  std::vector<int> s1_active_rows;
  std::vector<uint8_t> s1_row_flag;

  std::vector<float> u, h, h_prev, elig, elig_post, ca_dec, cur, rate, trophic, dend;
  std::vector<float> post_elig_tanh, z_post_unit;
  std::vector<uint64_t> uid;
  std::vector<int> spk_idx, elig_pre_idx, post_elig_idx;
  std::vector<int> row_touch_mark, work_rows_buf;
  std::vector<std::vector<S1Entry>> thread_next_s1;
  int mark_epoch = 1;

  inline bool is_plastic_post(int i) const {
    return (i >= P_OFF_PHON) && !(i >= off_spk && i < idx_glot);
  }
  inline bool is_sensory_pre(int j) const {
    return (j < P_N_COCH) || (j >= off_spk && j < off_spk + P_N_SPK);
  }

  inline float read_w(int j, int i) const {
    size_t idx = size_t(j) * size_t(N_max) + size_t(i);
    return (mode == ift2::MODE_FP32) ? W_f[idx] : (float(W_q[idx]) * INV_Q);
  }
  inline float read_s2(int j, int i) const {
    size_t idx = size_t(j) * size_t(N_max) + size_t(i);
    return (mode == ift2::MODE_FP32) ? S2_f[idx] : (float(S2_q[idx]) * INV_Q);
  }
  inline void write_ws2(int j, int i, float w_new, float s2_new) {
    size_t idx = size_t(j) * size_t(N_max) + size_t(i);
    if (mode == ift2::MODE_FP32) {
      W_f[idx] = w_new; S2_f[idx] = s2_new;
    } else {
      W_q[idx] = quant_nearest(w_new); S2_q[idx] = quant_nearest(s2_new);
    }
  }

  void configure_ports(int m_ports) {
    M_ports  = m_ports;
    off_spk  = P_OFF_PHON + M_ports;
    off_prop = off_spk + P_N_SPK;
    idx_glot = off_prop + P_N_PROP;
    n_bnd    = idx_glot + 1;
  }

  void init_birth(int n_max, int n_init_hid, int m_ports, int quant_mode, int dna_ver,
                  const float *dna_raw, int hc, int hl, uint64_t seed,
                  PortEnergyCfg cfg = PortEnergyCfg{}) {
    configure_ports(m_ports);
    N_max = n_max;
    n_awake = std::min(N_max, n_bnd + n_init_hid);
    mode = quant_mode;
    dna.decode(dna_raw, hc, hl, dna_ver);
    ecfg = cfg;
    tick = 0;
    g_inh = 0.0f;
    birth_seed = seed ? seed : 0x2026122796969696ULL;

    size_t nn = size_t(N_max) * size_t(N_max);
    if (mode == ift2::MODE_FP32) {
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
    for (int i = 0; i < N_max; ++i) {
      uid[i] = mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    }
    spk_idx.reserve(N_max); elig_pre_idx.reserve(N_max); post_elig_idx.reserve(N_max);
    row_touch_mark.assign(N_max, 0); work_rows_buf.reserve(N_max);
    thread_next_s1.assign(size_t(std::max(1, omp_get_max_threads())), {});
    mark_epoch = 1;

    // Exact StreamLM v12/v13 embryonic sensory projections: [0..47] & [off_spk..off_spk+3] -> [n_bnd..n_awake)
    #pragma omp parallel for schedule(static) if (n_awake >= 1024)
    for (int j = 0; j < n_bnd; ++j) {
      if (!is_sensory_pre(j)) continue;
      for (int i = n_bnd; i < n_awake; ++i) {
        write_ws2(j, i, 0.65f * hash_normal(uid[i], uid[j]), 1.0f);
      }
    }
  }

  void reset_fast_activity() {
    std::fill_n(u.begin(), n_awake, 0.0f); std::fill_n(h.begin(), n_awake, 0.0f);
    std::fill_n(h_prev.begin(), n_awake, 0.0f); std::fill_n(elig.begin(), n_awake, 0.0f);
    std::fill_n(elig_post.begin(), n_awake, 0.0f); std::fill_n(cur.begin(), n_awake, 0.0f);
    std::fill_n(rate.begin(), n_awake, 0.0f); std::fill_n(dend.begin(), n_awake, 0.0f);
  }

  PortStepOut step(
      uint8_t u8, int demo_motor_idx, int prev_action,
      float blood_dE, float blood_E, bool plasticity_on = true)
  {
    float x_ext[256];
    std::memset(x_ext, 0, size_t(n_bnd) * sizeof(float));

    if (u8 != 0) {
      ift2::encode_cochlea(u8, x_ext);
    }
    if (demo_motor_idx >= 0 && demo_motor_idx < M_ports) {
      x_ext[P_OFF_PHON + demo_motor_idx] = 1.0f;
    }
    if (prev_action >= 0 && prev_action < M_ports) {
      float ang = (6.28318530718f / float(M_ports)) * float(prev_action);
      x_ext[off_prop + 0] = 0.35f;
      x_ext[off_prop + 1] = 0.35f * std::cos(ang);
      x_ext[off_prop + 2] = 0.35f * std::sin(ang);
    }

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

    std::memset(cur.data(), 0, size_t(n_awake) * sizeof(float));
    const int n_spk = int(spk_idx.size());
    if (n_spk > 0) {
      if (n_awake >= 2048 && n_spk >= 4) {
        #pragma omp parallel for schedule(static)
        for (int blk = 0; blk < n_awake; blk += 256) {
          int i_end = std::min(blk + 256, n_awake);
          float *c_ptr = cur.data();
          for (int k = 0; k < n_spk; ++k) {
            int j = spk_idx[k]; float hp = h_prev[j];
            if (mode == ift2::MODE_FP32) {
              const float *wj = &W_f[size_t(j) * N_max];
              #pragma omp simd
              for (int i = blk; i < i_end; ++i) c_ptr[i] = std::fma(wj[i], hp, c_ptr[i]);
            } else {
              const int8_t *wj = &W_q[size_t(j) * N_max]; float hp_q = hp * INV_Q;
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
          int j = spk_idx[k]; float hp = h_prev[j];
          if (mode == ift2::MODE_FP32) {
            const float *wj = &W_f[size_t(j) * N_max];
            #pragma omp simd
            for (int i = 0; i < n_awake; ++i) c_ptr[i] = std::fma(wj[i], hp, c_ptr[i]);
          } else {
            const int8_t *wj = &W_q[size_t(j) * N_max]; float hp_q = hp * INV_Q;
            #pragma omp simd
            for (int i = 0; i < n_awake; ++i) c_ptr[i] += float(wj[i]) * hp_q;
          }
        }
        #pragma omp simd
        for (int i = 0; i < n_awake; ++i) c_ptr[i] *= inv_rms;
      }
    }

    const bool is_v13 = (dna.version == ift2::DNA_V13);
    const float pv_mult_v12 = 0.90f + g_inh;
    const float pv_k_star   = is_v13 ? dna.pv_k_star() : 12.5f;
    const float pv_eta      = is_v13 ? dna.pv_eta()    : 0.06f;

    double spike_sum = 0.0, a_pv_v12 = 0.0;
    int n_hid_fire = 0;
    post_elig_idx.clear();

    #pragma omp parallel for reduction(+:spike_sum,a_pv_v12,n_hid_fire) schedule(static) if (n_awake >= 1024)
    for (int i = 0; i < n_awake; ++i) {
      bool is_cort = (i >= n_bnd);
      float x_in = is_cort ? 0.0f : x_ext[i];
      float u_old = u[i];
      float leak, drv, th, namp, rdec, tr, dn, cdec;
      dna.eval_vertex(u_old, cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                      leak, drv, th, namp, rdec, tr, dn, cdec);
      float eps = hash_normal(uid[i], tick + 1ULL);
      float un = clampf(std::fma(1.0f - leak, u_old, cur[i] + x_in + std::fma(namp, eps, drv)), -5.0f, 5.0f);
      float th_eff = is_cort ? (is_v13 ? (th + g_inh) : (th * pv_mult_v12)) : th;
      float hn = (un > th_eff) ? tanhf_c(un - th_eff) : 0.0f;

      float th_ca = th_eff * sigf_c(-2.0f * dn);
      float post_ca = (un > th_ca) ? tanhf_c(un - th_ca) : 0.0f;
      float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, 2.5f);
      if (ep < 0.04f) ep = 0.0f;

      u[i] = un; h[i] = hn; elig_post[i] = ep; ca_dec[i] = cdec;
      rate[i] = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
      trophic[i] = tr; dend[i] = dn;
      if (hn != 0.0f) {
        spike_sum += double(absf(hn));
        if (is_cort) {
          n_hid_fire++;
          if (!is_v13) a_pv_v12 += double(hn / (hn + 0.02f));
        }
      }
    }
    for (int i = P_OFF_PHON; i < n_awake; ++i)
      if (elig_post[i] != 0.0f && is_plastic_post(i)) post_elig_idx.push_back(i);

    if (e_pre > 0.0f) {
      float dg_inh = is_v13
          ? clampf(pv_eta * std::log((float(n_hid_fire) + 0.25f * pv_k_star) / (1.25f * pv_k_star)), -0.02f, 0.35f)
          : clampf(0.06f * std::log((float(a_pv_v12) + 0.5f) / 12.5f), -0.12f, 0.35f);
      g_inh = clampf(g_inh + dg_inh, 0.0f, 8.0f);
    }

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
      const bool use_avx512 = (dna.H_l == 16);
      if (use_avx512 && !elig_pre_idx.empty()) {
        #pragma omp parallel for schedule(static) if (n_awake >= 1024)
        for (int i = P_OFF_PHON; i < n_awake; ++i) {
          if (!is_plastic_post(i)) continue;
          post_elig_tanh[i] = (elig_post[i] != 0.0f) ? fast_tanhf_c(2.5f * elig_post[i]) : 0.0f;
          dna.compute_z_post_unit(h[i], elig_post[i], u[i], cur[i], dend[i], &z_post_unit[size_t(i) * 16ULL]);
        }
      }
      const __m512 z_blood_v = use_avx512
          ? _mm512_mul_ps(_mm512_load_ps(dna.l_w1_T[10]), _mm512_set1_ps(blood_dE))
          : _mm512_setzero_ps();
#endif

      #pragma omp parallel for schedule(dynamic, 4) if (n_awake >= 1024 && n_work >= 16)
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
            if (i == j || i >= n_awake) continue;
            float s1_old = s1r[a].val;
            float w_old = read_w(j, i), s2_old = read_s2(j, i);
            float dw, ds2;
            dna.eval_edge_phaseB_avx512(z_blood_v, w_old, s1_old, s2_old, dw, ds2);
            write_ws2(j, i, clampf(w_old + mup_dw_scale * dw, -W_BOUND, W_BOUND),
                            clampf(s2_old + ds2, -W_BOUND, W_BOUND));
            float s1_raw = clampf(0.965f * s1_old, -W_BOUND, W_BOUND);
            if (absf(s1_raw) >= 0.04f) s1r[wp++] = {i, s1_raw};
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
          if (i == j || i >= n_awake) continue;
          float w_old = read_w(j, i), s2_old = read_s2(j, i);
          float dw, ds1, ds2;
#if defined(__AVX512F__)
          if (use_avx512) {
            dna.eval_edge_phaseA_avx512(ep_scale_j, post_elig_tanh[i], z_pre_j,
                                        &z_post_unit[size_t(i) * 16ULL], w_old, s1_old, s2_old, dw, ds1, ds2);
          } else
#endif
          {
            dna.eval_edge(hp, ej, h[i], elig_post[i], u[i], cur[i], dend[i], w_old, s1_old, s2_old, blood_dE, dw, ds1, ds2);
          }
          write_ws2(j, i, clampf(w_old + mup_dw_scale * dw, -W_BOUND, W_BOUND),
                          clampf(s2_old + ds2, -W_BOUND, W_BOUND));
          float s1_raw = clampf(std::fma(0.965f, s1_old, ds1), -W_BOUND, W_BOUND);
          if (absf(s1_raw) >= 0.04f) next_s1.push_back({i, s1_raw});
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

    float glot_gain = 1.0f + h[idx_glot];
    int pred = 0;
    float best_voc = cur[P_OFF_PHON] * glot_gain;
    for (int a = 1; a < M_ports; ++a) {
      float va = cur[P_OFF_PHON + a] * glot_gain;
      if (va > best_voc) { best_voc = va; pred = a; }
    }
    bool spoke = (best_voc >= ecfg.speak_th);

    int n_hid = std::max(0, n_awake - n_bnd);
    double hid_frac  = double(n_hid) / double(std::max(1, N_max - n_bnd));
    double mean_spk  = spike_sum / double(std::max(1, n_awake));
    double fire_frac = double(n_spk) / double(std::max(1, n_awake));

    PortStepOut out{};
    out.emitted_idx  = spoke ? pred : -1;
    out.emitted_byte = spoke ? port_idx_to_char(pred, M_ports) : uint8_t(0);
    out.best_voc     = best_voc;
    out.brain_atp    = double(ecfg.c_hid_maint) * hid_frac
                     + double(ecfg.c_spike_atp) * mean_spk
                     + double(ecfg.c_vesicle_atp) * fire_frac;
    out.n_hid_firing = n_hid_fire;
    tick++;
    return out;
  }

  bool save_brain(const char *path) const {
    FILE *f = std::fopen(path, "wb");
    if (!f) return false;
    uint32_t hdr[10] = {
      0x50525432U, // "PRT2"
      1U,
      uint32_t(N_max),
      uint32_t(n_awake),
      uint32_t(M_ports),
      uint32_t(mode),
      uint32_t(dna.version),
      uint32_t(dna.H_c),
      uint32_t(dna.H_l),
      uint32_t(dna.raw_copy.size())
    };
    std::fwrite(hdr, sizeof(uint32_t), 10, f);
    std::fwrite(&tick, sizeof(uint64_t), 1, f);
    std::fwrite(&birth_seed, sizeof(uint64_t), 1, f);
    std::fwrite(&g_inh, sizeof(float), 1, f);
    std::fwrite(dna.raw_copy.data(), sizeof(float), dna.raw_copy.size(), f);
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
    size_t nn = size_t(N_max) * size_t(N_max);
    if (mode == ift2::MODE_FP32) {
      std::fwrite(W_f.data(), sizeof(float), nn, f);
      std::fwrite(S2_f.data(), sizeof(float), nn, f);
    } else {
      std::fwrite(W_q.data(), sizeof(int8_t), nn, f);
      std::fwrite(S2_q.data(), sizeof(int8_t), nn, f);
    }
    std::fclose(f);
    return true;
  }

  bool load_brain(const char *path) {
    FILE *f = std::fopen(path, "rb");
    if (!f) return false;
    uint32_t hdr[10] = {0};
    if (std::fread(hdr, sizeof(uint32_t), 10, f) != 10 || hdr[0] != 0x50525432U) {
      std::fclose(f); return false;
    }
    N_max = int(hdr[2]); n_awake = int(hdr[3]);
    configure_ports(int(hdr[4]));
    mode = int(hdr[5]);
    int dver = int(hdr[6]), hc = int(hdr[7]), hl = int(hdr[8]), n_raw = int(hdr[9]);
    std::vector<float> raw(size_t(n_raw), 0.0f);
    bool ok = true;
    ok &= (std::fread(&tick, sizeof(uint64_t), 1, f) == 1);
    ok &= (std::fread(&birth_seed, sizeof(uint64_t), 1, f) == 1);
    ok &= (std::fread(&g_inh, sizeof(float), 1, f) == 1);
    ok &= (std::fread(raw.data(), sizeof(float), size_t(n_raw), f) == size_t(n_raw));
    dna.decode(raw.data(), hc, hl, dver);

    uid.resize(N_max);
    u.resize(N_max); h.resize(N_max); h_prev.resize(N_max);
    elig.resize(N_max); elig_post.resize(N_max); ca_dec.resize(N_max);
    cur.resize(N_max); rate.resize(N_max); trophic.resize(N_max); dend.resize(N_max);
    post_elig_tanh.assign(N_max, 0.0f);
    z_post_unit.assign(size_t(N_max) * 16ULL, 0.0f);

    ok &= (std::fread(uid.data(), sizeof(uint64_t), N_max, f) == size_t(N_max));
    ok &= (std::fread(u.data(), sizeof(float), N_max, f) == size_t(N_max));
    ok &= (std::fread(h.data(), sizeof(float), N_max, f) == size_t(N_max));
    ok &= (std::fread(h_prev.data(), sizeof(float), N_max, f) == size_t(N_max));
    ok &= (std::fread(elig.data(), sizeof(float), N_max, f) == size_t(N_max));
    ok &= (std::fread(elig_post.data(), sizeof(float), N_max, f) == size_t(N_max));
    ok &= (std::fread(ca_dec.data(), sizeof(float), N_max, f) == size_t(N_max));
    ok &= (std::fread(cur.data(), sizeof(float), N_max, f) == size_t(N_max));
    ok &= (std::fread(rate.data(), sizeof(float), N_max, f) == size_t(N_max));
    ok &= (std::fread(trophic.data(), sizeof(float), N_max, f) == size_t(N_max));
    ok &= (std::fread(dend.data(), sizeof(float), N_max, f) == size_t(N_max));

    size_t nn = size_t(N_max) * size_t(N_max);
    if (mode == ift2::MODE_FP32) {
      W_f.resize(nn); S2_f.resize(nn);
      ok &= (std::fread(W_f.data(), sizeof(float), nn, f) == nn);
      ok &= (std::fread(S2_f.data(), sizeof(float), nn, f) == nn);
    } else {
      W_q.resize(nn); S2_q.resize(nn);
      ok &= (std::fread(W_q.data(), sizeof(int8_t), nn, f) == nn);
      ok &= (std::fread(S2_q.data(), sizeof(int8_t), nn, f) == nn);
    }
    std::fclose(f);

    s1_rows.assign(N_max, {}); s1_active_rows.clear(); s1_row_flag.assign(N_max, 0);
    spk_idx.reserve(N_max); elig_pre_idx.reserve(N_max); post_elig_idx.reserve(N_max);
    row_touch_mark.assign(N_max, 0); work_rows_buf.reserve(N_max);
    thread_next_s1.assign(size_t(std::max(1, omp_get_max_threads())), {});
    mark_epoch = 1;
    return ok;
  }
};

} // namespace ift2_port
