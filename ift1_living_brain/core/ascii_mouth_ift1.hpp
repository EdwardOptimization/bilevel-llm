#pragma once
// ============================================================================
// Starship IFT-1B — True Printable-ASCII Motor-Echo Living Brain (1,984 B DNA)
//
// Replaces the 8 toy symbols (`@#$%&*+=`) with 42 direct printable-ASCII
// motor-echo channels (`0-9`, `a-z`, `+`, `-`, `=`, `?`, ` `, `\n`) + glottis gate,
// with a self-emitted character auditory feedback loop:
//   - Homogeneous 1,984 B Pure-2-Cell DNA (C_theta: 8->16->8, L_phi: 12->16->3)
//   - Zero tokenizers, zero Softmax, zero Attention, zero KV-cache
//   - Zero global N_hid threshold scaling (exact v12 local PV+ homeostasis g_inh)
//   - Persistent disk save/load (.bin) for interactive chat via talk_to_brain.py
// ============================================================================

#include "persistent_brain_ift1.hpp"
#include <cctype>
#include <string>

namespace ift1b {

using ift1::clampf;
using ift1::absf;
using ift1::tanhf_c;
using ift1::sigf_c;
using ift1::siluf_c;
using ift1::softplusf_c;
using ift1::mix64;
using ift1::hash_normal;
using ift1::quant_nearest;
using ift1::Pure2CellDNAv12;
using ift1::S1Entry;
using ift1::Q_SCALE;
using ift1::INV_Q;
using ift1::W_BOUND;

// Boundary port geometry (N_BND = 96):
//   [0..47]  : 48 cochlear hair-cell channels (4-of-48 hash of any raw byte)
//   [48..89] : 42 direct printable-ASCII motor-echo channels
//   [90..92] : 3 proprioceptive vocal-echo feedback channels
//   [93..94] : 2 reserved role/turn channels
//   [95]     : Glottis vocal gate
static constexpr int A_N_COCH   = 48;
static constexpr int A_OFF_PHON = 48;
static constexpr int A_N_PHON   = 42;
static constexpr int A_OFF_PROP = 90;
static constexpr int A_N_PROP   = 3;
static constexpr int A_IDX_GLOT = 95;
static constexpr int A_N_BND    = 96;

static constexpr char ASCII_MOUTH_TABLE[A_N_PHON + 1] =
    "0123456789abcdefghijklmnopqrstuvwxyz+-=? \n";

static inline int ascii_to_motor_idx(uint8_t u8) {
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

static inline uint8_t motor_idx_to_ascii(int idx) {
  if (idx < 0 || idx >= A_N_PHON) return 0;
  return uint8_t(ASCII_MOUTH_TABLE[idx]);
}

static inline bool a_is_plastic_post(int i) {
  // Plastic targets: motor-echo [48..89], glottis [95], and all cortex [96..N_max)
  return (i >= A_OFF_PHON && i < A_OFF_PHON + A_N_PHON) || (i == A_IDX_GLOT) || (i >= A_N_BND);
}

static inline bool a_is_sensory_pre(int j) {
  return (j < A_N_COCH);
}

static inline void a_encode_cochlea(uint8_t u8, float *x_coch48) {
  if (u8 >= 'A' && u8 <= 'Z') u8 = uint8_t(u8 - 'A' + 'a');
  ift1::encode_cochlea(u8, x_coch48);
}

struct AsciiEnergyCfg {
  float E_init        = 100.0f;
  float E_cap         = 300.0f;
  float E_export      = 140.0f;
  float E_food        = 36.0f;
  float E_toxin       = 14.0f;
  float C_basal       = 0.052f;
  float C_speak_ATP   = 0.28f;
  float speak_th      = 0.32f;
  float c_hid_maint   = 0.012f;
  float c_spike_atp   = 0.040f;
  float c_vesicle_atp = 0.025f;
};

struct AsciiStepOut {
  uint8_t emitted_byte = 0;
  int     emitted_idx  = -1;
  float   best_voc     = 0.0f;
  double  brain_atp    = 0.0;
  int     n_hid_firing = 0;
};

struct AsciiLivingBrainIFT1B {
  int N_max = 0;
  int n_awake = 0;
  int mode = ift1::MODE_INT8_NEAREST;
  float g_inh = 0.0f;
  uint64_t tick = 0;
  uint64_t birth_seed = 0;
  Pure2CellDNAv12 dna;
  AsciiEnergyCfg ecfg;

  std::vector<float>  W_f, S2_f;
  std::vector<int8_t> W_q, S2_q;

  std::vector<std::vector<S1Entry>> s1_rows;
  std::vector<int> s1_active_rows;
  std::vector<uint8_t> s1_row_flag;

  std::vector<float> u, h, h_prev, elig, elig_post, ca_dec, cur, rate, trophic, dend;
  std::vector<uint64_t> uid;
  std::vector<int> spk_idx, elig_pre_idx, post_elig_idx;
  std::vector<int> row_touch_mark, work_rows_buf;
  std::vector<std::vector<S1Entry>> thread_next_s1;
  int mark_epoch = 1;

  inline float read_w(int j, int i) const {
    size_t idx = size_t(j) * size_t(N_max) + size_t(i);
    return (mode == ift1::MODE_FP32) ? W_f[idx] : (float(W_q[idx]) * INV_Q);
  }
  inline float read_s2(int j, int i) const {
    size_t idx = size_t(j) * size_t(N_max) + size_t(i);
    return (mode == ift1::MODE_FP32) ? S2_f[idx] : (float(S2_q[idx]) * INV_Q);
  }
  inline void write_ws2(int j, int i, float w_new, float s2_new) {
    size_t idx = size_t(j) * size_t(N_max) + size_t(i);
    if (mode == ift1::MODE_FP32) {
      W_f[idx]  = w_new;
      S2_f[idx] = s2_new;
    } else {
      W_q[idx]  = quant_nearest(w_new);
      S2_q[idx] = quant_nearest(s2_new);
    }
  }

  void init_birth(int n_max, int n_init_hid, int quant_mode,
                  const float *dna_raw, int hc, int hl,
                  uint64_t seed, AsciiEnergyCfg cfg = AsciiEnergyCfg{}) {
    N_max = n_max;
    n_awake = std::min(N_max, A_N_BND + n_init_hid);
    mode = quant_mode;
    dna.decode(dna_raw, hc, hl);
    ecfg = cfg;
    tick = 0;
    g_inh = 0.0f;
    birth_seed = seed ? seed : 0x202612271B1B1B1BULL;

    size_t nn = size_t(N_max) * size_t(N_max);
    if (mode == ift1::MODE_FP32) {
      W_q.clear(); S2_q.clear();
      W_f.assign(nn, 0.0f);
      S2_f.assign(nn, 0.0f);
    } else {
      W_f.clear(); S2_f.clear();
      W_q.assign(nn, int8_t(0));
      S2_q.assign(nn, int8_t(0));
    }

    s1_rows.assign(N_max, {});
    s1_active_rows.clear();
    s1_row_flag.assign(N_max, 0);

    u.assign(N_max, 0.0f);
    h.assign(N_max, 0.0f);
    h_prev.assign(N_max, 0.0f);
    elig.assign(N_max, 0.0f);
    elig_post.assign(N_max, 0.0f);
    ca_dec.assign(N_max, 0.45f);
    cur.assign(N_max, 0.0f);
    rate.assign(N_max, 0.0f);
    trophic.assign(N_max, 0.0f);
    dend.assign(N_max, 0.0f);
    uid.resize(N_max);
    for (int i = 0; i < N_max; ++i) {
      uid[i] = mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    }

    spk_idx.reserve(N_max);
    elig_pre_idx.reserve(N_max);
    post_elig_idx.reserve(N_max);
    row_touch_mark.assign(N_max, 0);
    work_rows_buf.reserve(N_max);
    thread_next_s1.assign(size_t(std::max(1, omp_get_max_threads())), {});
    mark_epoch = 1;

    // Embryonic cochlear receptive fields [0..47] -> cortex [96..n_awake)
    #pragma omp parallel for schedule(static) if (n_awake >= 1024)
    for (int j = 0; j < A_N_COCH; ++j) {
      for (int i = A_N_BND; i < n_awake; ++i) {
        float w0 = 0.65f * hash_normal(uid[i], uid[j]);
        write_ws2(j, i, w0, 1.0f);
      }
    }
  }

  int awaken_surplus_minicolumn(int count) {
    int prev = n_awake;
    int next = std::min(N_max, n_awake + count);
    for (int k = prev; k < next; ++k) {
      u[k] = h[k] = h_prev[k] = elig[k] = elig_post[k] = 0.0f;
      cur[k] = rate[k] = trophic[k] = dend[k] = 0.0f;
      ca_dec[k] = 0.45f;
      if (mode == ift1::MODE_FP32) {
        std::memset(&W_f[size_t(k) * N_max], 0, size_t(N_max) * sizeof(float));
        std::memset(&S2_f[size_t(k) * N_max], 0, size_t(N_max) * sizeof(float));
      } else {
        std::memset(&W_q[size_t(k) * N_max], 0, size_t(N_max));
        std::memset(&S2_q[size_t(k) * N_max], 0, size_t(N_max));
      }
      for (int j = 0; j < A_N_COCH; ++j) {
        float w0 = 0.65f * hash_normal(uid[k], uid[j]);
        write_ws2(j, k, w0, 1.0f);
      }
    }
    n_awake = next;
    return next - prev;
  }

  void reset_fast_activity() {
    std::fill_n(u.begin(), n_awake, 0.0f);
    std::fill_n(h.begin(), n_awake, 0.0f);
    std::fill_n(h_prev.begin(), n_awake, 0.0f);
    std::fill_n(elig.begin(), n_awake, 0.0f);
    std::fill_n(elig_post.begin(), n_awake, 0.0f);
    std::fill_n(cur.begin(), n_awake, 0.0f);
    std::fill_n(rate.begin(), n_awake, 0.0f);
    std::fill_n(dend.begin(), n_awake, 0.0f);
  }

  // One full-duplex tick with self-emitted character auditory feedback loop:
  //   - When external u8 != 0: hears external byte on cochlea [0..47] AND phonological echo [48..89].
  //   - When external u8 == 0 and prev_emitted_idx >= 0: hears OWN voice on cochlea [0..47]
  //     plus proprioceptive efference copy on [90..92] (zero direct self-motor clamping!).
  AsciiStepOut step_byte(
      uint8_t ext_u8, int prev_emitted_idx,
      float blood_dE, float blood_E,
      bool plasticity_on = true)
  {
    float x_ext[A_N_BND];
    std::memset(x_ext, 0, sizeof(x_ext));

    if (ext_u8 != 0) {
      a_encode_cochlea(ext_u8, x_ext);
      int m_idx = ascii_to_motor_idx(ext_u8);
      if (m_idx >= 0) x_ext[A_OFF_PHON + m_idx] = 1.0f;
    } else if (prev_emitted_idx >= 0) {
      // Self-emitted character auditory feedback loop!
      uint8_t self_u8 = motor_idx_to_ascii(prev_emitted_idx);
      a_encode_cochlea(self_u8, x_ext);
    }

    if (prev_emitted_idx >= 0) {
      float ang = (6.28318530718f / float(A_N_PHON)) * float(prev_emitted_idx);
      x_ext[A_OFF_PROP + 0] = 0.35f;
      x_ext[A_OFF_PROP + 1] = 0.35f * std::cos(ang);
      x_ext[A_OFF_PROP + 2] = 0.35f * std::sin(ang);
    }

    // 1. Shift h -> h_prev, update presynaptic fast calcium elig
    spk_idx.clear();
    elig_pre_idx.clear();
    float e_pre = 0.0f;
    float e_elig_pre = 0.0f;
    for (int j = 0; j < n_awake; ++j) {
      float hp = h[j];
      h_prev[j] = hp;
      if (hp != 0.0f) {
        spk_idx.push_back(j);
        e_pre = std::fma(hp, hp, e_pre);
      }
      float el = clampf(std::fma(ca_dec[j], elig[j], hp), 0.0f, 2.5f);
      if (el < 0.04f) el = 0.0f;
      elig[j] = el;
      if (el != 0.0f) {
        elig_pre_idx.push_back(j);
        e_elig_pre = std::fma(el, el, e_elig_pre);
      }
    }
    const float inv_rms = 1.0f / std::sqrt(e_pre + 1.0f);

    // 2. Unified Fast AMPA Synaptic Current
    std::memset(cur.data(), 0, size_t(n_awake) * sizeof(float));
    const int n_spk = int(spk_idx.size());
    if (n_spk > 0) {
      if (n_awake >= 2048 && n_spk >= 4) {
        #pragma omp parallel for schedule(static)
        for (int blk = 0; blk < n_awake; blk += 256) {
          int i_end = std::min(blk + 256, n_awake);
          float *c_ptr = cur.data();
          for (int k = 0; k < n_spk; ++k) {
            int j = spk_idx[k];
            float hp = h_prev[j];
            if (mode == ift1::MODE_FP32) {
              const float *wj = &W_f[size_t(j) * N_max];
              #pragma omp simd
              for (int i = blk; i < i_end; ++i) c_ptr[i] = std::fma(wj[i], hp, c_ptr[i]);
            } else {
              const int8_t *wj = &W_q[size_t(j) * N_max];
              float hp_q = hp * INV_Q;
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
          int j = spk_idx[k];
          float hp = h_prev[j];
          if (mode == ift1::MODE_FP32) {
            const float *wj = &W_f[size_t(j) * N_max];
            #pragma omp simd
            for (int i = 0; i < n_awake; ++i) c_ptr[i] = std::fma(wj[i], hp, c_ptr[i]);
          } else {
            const int8_t *wj = &W_q[size_t(j) * N_max];
            float hp_q = hp * INV_Q;
            #pragma omp simd
            for (int i = 0; i < n_awake; ++i) c_ptr[i] += float(wj[i]) * hp_q;
          }
        }
        #pragma omp simd
        for (int i = 0; i < n_awake; ++i) c_ptr[i] *= inv_rms;
      }
    }

    // 3. Homogeneous Soma C_theta with Local PV+ Somatic Shunting Homeostasis
    const float pv_mult = 0.90f + g_inh;
    double spike_sum = 0.0;
    double a_pv = 0.0;
    int n_hid_fire = 0;
    post_elig_idx.clear();

    #pragma omp parallel for reduction(+:spike_sum,a_pv,n_hid_fire) schedule(static) if (n_awake >= 1024)
    for (int i = 0; i < n_awake; ++i) {
      bool is_cort = (i >= A_N_BND);
      float x_in = is_cort ? 0.0f : x_ext[i];
      float u_old = u[i];
      float leak, drv, th, namp, rdec, tr, dn, cdec;
      dna.eval_vertex(u_old, cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                      leak, drv, th, namp, rdec, tr, dn, cdec);
      float eps = hash_normal(uid[i], tick + 1ULL);
      float un = clampf(std::fma(1.0f - leak, u_old, cur[i] + x_in + std::fma(namp, eps, drv)), -5.0f, 5.0f);
      float th_eff = is_cort ? (th * pv_mult) : th;
      float hn = (un > th_eff) ? tanhf_c(un - th_eff) : 0.0f;

      float th_ca = th_eff * sigf_c(-2.0f * dn);
      float post_ca = (un > th_ca) ? tanhf_c(un - th_ca) : 0.0f;
      float ep = clampf(std::fma(cdec, elig_post[i], post_ca), 0.0f, 2.5f);
      if (ep < 0.04f) ep = 0.0f;

      u[i]         = un;
      h[i]         = hn;
      elig_post[i] = ep;
      ca_dec[i]    = cdec;
      rate[i]      = std::fma(rdec, rate[i], (1.0f - rdec) * hn);
      trophic[i]   = tr;
      dend[i]      = dn;
      if (hn != 0.0f) {
        spike_sum += double(absf(hn));
        if (is_cort) {
          n_hid_fire++;
          a_pv += double(hn / (hn + 0.02f));
        }
      }
    }
    for (int i = A_OFF_PHON; i < n_awake; ++i) {
      if (elig_post[i] != 0.0f && a_is_plastic_post(i)) post_elig_idx.push_back(i);
    }
    if (e_pre > 0.0f) {
      float dg_inh = clampf(0.06f * std::log((float(a_pv) + 0.5f) / 12.5f), -0.12f, 0.35f);
      g_inh = clampf(g_inh + dg_inh, 0.0f, 8.0f);
    }

    // 4. Online L_phi Plasticity (exact Frey & Morris coact || tagged)
    if (plasticity_on) {
      const float mup_dw_scale = 1.0f / std::sqrt(e_elig_pre + 1.0f);
      work_rows_buf.clear();
      int ep_mark = ++mark_epoch;
      if (ep_mark > 1000000000) {
        std::fill(row_touch_mark.begin(), row_touch_mark.end(), 0);
        ep_mark = mark_epoch = 1;
      }
      for (int j : elig_pre_idx) {
        row_touch_mark[j] = ep_mark;
        work_rows_buf.push_back(j);
      }
      for (int j : s1_active_rows) {
        if (row_touch_mark[j] != ep_mark) {
          row_touch_mark[j] = ep_mark;
          work_rows_buf.push_back(j);
        }
      }
      const int n_work = int(work_rows_buf.size());
      const int n_post = int(post_elig_idx.size());
      if (int(thread_next_s1.size()) < omp_get_max_threads()) {
        thread_next_s1.resize(size_t(omp_get_max_threads()));
      }

      #pragma omp parallel for schedule(dynamic, 4) if (n_awake >= 1024 && n_work >= 16)
      for (int wi = 0; wi < n_work; ++wi) {
        int tid = omp_get_thread_num();
        int j = work_rows_buf[wi];
        float ej = elig[j];
        float hp = h_prev[j];
        auto &s1r = s1_rows[j];
        auto &next_s1 = thread_next_s1[size_t(tid)];
        next_s1.clear();

        size_t a = 0;
        int b = 0;
        const size_t na = s1r.size();
        const bool has_pre = (ej != 0.0f);

        while (a < na || (has_pre && b < n_post)) {
          int i = -1;
          float s1_old = 0.0f;
          if (a < na && (!has_pre || b >= n_post || s1r[a].col < post_elig_idx[b])) {
            i = s1r[a].col; s1_old = s1r[a].val; a++;
          } else if (a < na && has_pre && b < n_post && s1r[a].col == post_elig_idx[b]) {
            i = s1r[a].col; s1_old = s1r[a].val; a++; b++;
          } else {
            i = post_elig_idx[b++]; s1_old = 0.0f;
          }
          if (i == j || i >= n_awake) continue;

          float w_old  = read_w(j, i);
          float s2_old = read_s2(j, i);
          float dw, ds1, ds2;
          dna.eval_edge(hp, ej, h[i], elig_post[i], u[i], cur[i], dend[i],
                        w_old, s1_old, s2_old, blood_dE, dw, ds1, ds2);
          float w_new  = clampf(w_old + mup_dw_scale * dw, -W_BOUND, W_BOUND);
          float s1_raw = clampf(std::fma(0.965f, s1_old, ds1), -W_BOUND, W_BOUND);
          float s1_new = (absf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
          float s2_new = clampf(s2_old + ds2, -W_BOUND, W_BOUND);
          write_ws2(j, i, w_new, s2_new);
          if (s1_new != 0.0f) next_s1.push_back({i, s1_new});
        }
        s1r.assign(next_s1.begin(), next_s1.end());
      }

      for (int j : work_rows_buf) {
        bool non_empty = !s1_rows[j].empty();
        if (non_empty && !s1_row_flag[j]) {
          s1_row_flag[j] = 1;
          s1_active_rows.push_back(j);
        } else if (!non_empty && s1_row_flag[j]) {
          s1_row_flag[j] = 0;
        }
      }
      if (s1_active_rows.size() > 64) {
        size_t wp = 0;
        for (size_t k = 0; k < s1_active_rows.size(); ++k) {
          int j = s1_active_rows[k];
          if (s1_row_flag[j]) s1_active_rows[wp++] = j;
        }
        s1_active_rows.resize(wp);
      }
    }

    // 5. Direct Printable-ASCII Vocal Motor Readout (42 channels * glottis gate, ZERO Softmax!)
    float glot_gain = 1.0f + h[A_IDX_GLOT];
    int pred = 0;
    float best_voc = cur[A_OFF_PHON] * glot_gain;
    for (int a = 1; a < A_N_PHON; ++a) {
      float va = cur[A_OFF_PHON + a] * glot_gain;
      if (va > best_voc) {
        best_voc = va;
        pred = a;
      }
    }
    bool spoke = (best_voc >= ecfg.speak_th);

    int n_hid = std::max(0, n_awake - A_N_BND);
    double hid_frac  = double(n_hid) / double(std::max(1, N_max - A_N_BND));
    double mean_spk  = spike_sum / double(std::max(1, n_awake));
    double fire_frac = double(n_spk) / double(std::max(1, n_awake));

    AsciiStepOut out{};
    out.emitted_idx  = spoke ? pred : -1;
    out.emitted_byte = spoke ? motor_idx_to_ascii(pred) : uint8_t(0);
    out.best_voc     = best_voc;
    out.brain_atp    = double(ecfg.c_hid_maint) * hid_frac
                     + double(ecfg.c_spike_atp) * mean_spk
                     + double(ecfg.c_vesicle_atp) * fire_frac;
    out.n_hid_firing = n_hid_fire;
    tick++;
    return out;
  }

  bool save_adult_brain(const char *path) const {
    FILE *f = std::fopen(path, "wb");
    if (!f) return false;
    uint32_t hdr[8] = {
      0x41534331U, // "ASC1"
      1U,
      uint32_t(N_max),
      uint32_t(n_awake),
      uint32_t(mode),
      uint32_t(dna.H_c),
      uint32_t(dna.H_l),
      uint32_t(dna.raw_copy.size())
    };
    std::fwrite(hdr, sizeof(uint32_t), 8, f);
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
    if (mode == ift1::MODE_FP32) {
      std::fwrite(W_f.data(), sizeof(float), nn, f);
      std::fwrite(S2_f.data(), sizeof(float), nn, f);
    } else {
      std::fwrite(W_q.data(), sizeof(int8_t), nn, f);
      std::fwrite(S2_q.data(), sizeof(int8_t), nn, f);
    }
    std::fclose(f);
    return true;
  }

  bool load_adult_brain(const char *path) {
    FILE *f = std::fopen(path, "rb");
    if (!f) return false;
    uint32_t hdr[8] = {0};
    if (std::fread(hdr, sizeof(uint32_t), 8, f) != 8 || hdr[0] != 0x41534331U) {
      std::fclose(f);
      return false;
    }
    N_max = int(hdr[2]);
    n_awake = int(hdr[3]);
    mode = int(hdr[4]);
    int hc = int(hdr[5]);
    int hl = int(hdr[6]);
    int n_raw = int(hdr[7]);
    std::vector<float> raw(size_t(n_raw), 0.0f);
    bool ok = true;
    ok &= (std::fread(&tick, sizeof(uint64_t), 1, f) == 1);
    ok &= (std::fread(&birth_seed, sizeof(uint64_t), 1, f) == 1);
    ok &= (std::fread(&g_inh, sizeof(float), 1, f) == 1);
    ok &= (std::fread(raw.data(), sizeof(float), size_t(n_raw), f) == size_t(n_raw));
    dna.decode(raw.data(), hc, hl);

    uid.resize(N_max);
    u.resize(N_max); h.resize(N_max); h_prev.resize(N_max);
    elig.resize(N_max); elig_post.resize(N_max); ca_dec.resize(N_max);
    cur.resize(N_max); rate.resize(N_max); trophic.resize(N_max); dend.resize(N_max);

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
    if (mode == ift1::MODE_FP32) {
      W_f.resize(nn); S2_f.resize(nn);
      ok &= (std::fread(W_f.data(), sizeof(float), nn, f) == nn);
      ok &= (std::fread(S2_f.data(), sizeof(float), nn, f) == nn);
    } else {
      W_q.resize(nn); S2_q.resize(nn);
      ok &= (std::fread(W_q.data(), sizeof(int8_t), nn, f) == nn);
      ok &= (std::fread(S2_q.data(), sizeof(int8_t), nn, f) == nn);
    }
    std::fclose(f);

    s1_rows.assign(N_max, {});
    s1_active_rows.clear();
    s1_row_flag.assign(N_max, 0);
    spk_idx.reserve(N_max);
    elig_pre_idx.reserve(N_max);
    post_elig_idx.reserve(N_max);
    row_touch_mark.assign(N_max, 0);
    work_rows_buf.reserve(N_max);
    thread_next_s1.assign(size_t(std::max(1, omp_get_max_threads())), {});
    mark_epoch = 1;
    return ok;
  }
};

} // namespace ift1b
