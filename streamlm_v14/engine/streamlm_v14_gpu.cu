// ============================================================================
// StreamLM v14 — 100% GPU-Resident Fused CUDA Kernel (RTX 5080 sm_120)
// All-or-None Unit Action Potential (Adrian 1926) + Native int8_nearest (W_T, S2_T) +
// Evolved Additive Kirchhoff PV+ Homeostasis + Frey & Morris S1_ij 2-Level Bitset +
// Stage 3 Variable 1/2/3-Hop Savanna Food-Chain Outcome Pricing
// ============================================================================

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "core/symbolic_ecology_v14.hpp"

using namespace streamlm14;

static constexpr int SLM14_GPU_THREADS   = 64;
static constexpr int SLM14_GPU_MAX_NODES = 256;
static constexpr int SLM14_GPU_WPR       = SLM14_GPU_MAX_NODES / 64;

struct GpuLMDnaSmemV14 {
  int H_c, H_l;
  float c_w1[SLM14_MAX_H * SLM14_C_IN];
  float c_w2[SLM14_C_OUT * SLM14_MAX_H];
  float l_w1[SLM14_MAX_H * SLM14_L_IN];
  float l_w2[SLM14_L_OUT * SLM14_MAX_H];
  float pv_p[2];

  __device__ __forceinline__ void eval_vertex(
      float u_i, float cur_i, float x_in_i, float h_prev_i,
      float rate_i, float blood_dE, float blood_E,
      float &leak_o, float &drive_o, float &th_o,
      float &noise_o, float &rdec_o, float &trophic_o, float &dend_o, float &cadec_o) const {
    float x[SLM14_C_IN] = {u_i, cur_i, x_in_i, h_prev_i, rate_i, blood_dE, blood_E, 1.0f};
    float o[SLM14_C_OUT] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int h = 0; h < H_c; ++h) {
      const float *wh = &c_w1[h * SLM14_C_IN];
      float z = 0.0f;
      #pragma unroll
      for (int j = 0; j < SLM14_C_IN; ++j) z = __fmaf_rn(wh[j], x[j], z);
      float a = slm14_silu(z);
      #pragma unroll
      for (int q = 0; q < SLM14_C_OUT; ++q) o[q] = __fmaf_rn(c_w2[q * H_c + h], a, o[q]);
    }
    leak_o    = slm14_sig(o[0]);
    drive_o   = o[1];
    th_o      = slm14_softplus(o[2]);
    noise_o   = 0.08f * slm14_sig(o[3]);
    rdec_o    = slm14_sig(o[4]);
    trophic_o = o[5];
#ifdef SLM14_NO_DENDRITE
    dend_o    = 0.0f;
#else
    dend_o    = slm14_tanh(o[6]);
#endif
    cadec_o   = 0.90f * slm14_sig(o[7]);
  }

  __device__ __forceinline__ void eval_edge(
      float h_pre, float elig_pre, float h_post, float elig_post,
      float u_post, float cur_post, float dend_post,
      float w_ij, float s1_ij, float s2_ij, float blood_dE,
      float &dw_o, float &ds1_o, float &ds2_o) const {
    float ep_scale    = slm14_tanh(2.5f * elig_pre);
    float coact_gate  = ep_scale * slm14_tanh(2.5f * elig_post);
    float tag_gate    = slm14_tanh(2.5f * fabsf(s1_ij));
    float active_gate = slm14_clamp(coact_gate + tag_gate, 0.0f, 1.0f);

    float x[SLM14_L_IN] = {
      h_pre, elig_pre,
      ep_scale * h_post, ep_scale * elig_post,
      ep_scale * u_post, ep_scale * cur_post, ep_scale * dend_post,
      w_ij, s1_ij, s2_ij, blood_dE, 1.0f
    };
    float xr[SLM14_L_IN] = {
      0.0f, 0.0f,
      0.0f, 0.0f,
      0.0f, 0.0f, 0.0f,
      w_ij, s1_ij, s2_ij, 0.0f, 1.0f
    };
    float o[SLM14_L_OUT] = {0.f, 0.f, 0.f};
    for (int h = 0; h < H_l; ++h) {
      const float *wh = &l_w1[h * SLM14_L_IN];
      float z = 0.0f, zr = 0.0f;
      #pragma unroll
      for (int j = 0; j < SLM14_L_IN; ++j) {
        z  = __fmaf_rn(wh[j], x[j], z);
        zr = __fmaf_rn(wh[j], xr[j], zr);
      }
      float da = slm14_silu(z) - slm14_silu(zr);
      #pragma unroll
      for (int q = 0; q < SLM14_L_OUT; ++q) o[q] = __fmaf_rn(l_w2[q * H_l + h], da, o[q]);
    }
    dw_o  = active_gate * 4.0f * slm14_tanh(o[0]);
    ds1_o = coact_gate  * 1.2f * slm14_tanh(o[1]);
    ds2_o = active_gate * 0.8f * slm14_tanh(o[2]);
  }
};

__global__ void eval_streamlm_v14_kernel(
    const float *__restrict__ pop_dna,
    int pop, int B, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int stage, float ramp, uint64_t base_seed,
    int T, int max_wins,
    const uint8_t *__restrict__ u8_batch,
    const float   *__restrict__ spk_batch,
    const int16_t *__restrict__ win_id_batch,
    const int16_t *__restrict__ win_start_batch,
    const int8_t  *__restrict__ win_tgt_batch,
    const int8_t  *__restrict__ win_trap_batch,
    const uint8_t *__restrict__ win_cat_batch,
    const int32_t *__restrict__ num_wins_batch,
    int plasticity_on, int mitosis_on,
    int8_t *__restrict__ d_W_T,
    float  *__restrict__ d_S1_T,
    int8_t *__restrict__ d_S2_T,
    StreamLMRolloutResultV14 *__restrict__ out_res)
{
  const int job_id = blockIdx.x;
  const int total_jobs = pop * B;
  if (job_id >= total_jobs) return;

  const int cand_id = job_id / B;
  const int b_id    = job_id % B;
  const int tid     = threadIdx.x;

  __shared__ GpuLMDnaSmemV14 s_dna;
  __shared__ float    s_x_ext[SLM14_N_BND];
  __shared__ float    s_u[SLM14_GPU_MAX_NODES];
  __shared__ float    s_h[SLM14_GPU_MAX_NODES];
  __shared__ float    s_hprev[SLM14_GPU_MAX_NODES];
  __shared__ float    s_elig[SLM14_GPU_MAX_NODES];
  __shared__ float    s_elig_post[SLM14_GPU_MAX_NODES];
  __shared__ float    s_cadec[SLM14_GPU_MAX_NODES];
  __shared__ float    s_cur[SLM14_GPU_MAX_NODES];
  __shared__ float    s_rate[SLM14_GPU_MAX_NODES];
  __shared__ float    s_trophic[SLM14_GPU_MAX_NODES];
  __shared__ float    s_dend[SLM14_GPU_MAX_NODES];
  __shared__ uint64_t s_uid[SLM14_GPU_MAX_NODES];
  __shared__ uint64_t s_s1_bits[SLM14_GPU_MAX_NODES * SLM14_GPU_WPR];
  __shared__ uint64_t s_s1_row_nz[SLM14_GPU_WPR];
  __shared__ uint8_t  s_alive[SLM14_GPU_MAX_NODES];
  __shared__ int      s_active_idx[SLM14_GPU_MAX_NODES];
  __shared__ int      s_presyn_spk_idx[SLM14_GPU_MAX_NODES];
  __shared__ int      s_post_elig_idx[SLM14_GPU_MAX_NODES];
  __shared__ float    s_red_f[SLM14_GPU_THREADS];
  __shared__ int      s_red_w127[SLM14_GPU_THREADS];
  __shared__ int      s_red_s2_127[SLM14_GPU_THREADS];

  __shared__ StreamLMRolloutResultV14 s_res;
  __shared__ float    s_E, s_cum_net_E, s_exported_E, s_prev_dE;
  __shared__ float    s_food_gain, s_toxin_loss, s_basal_drain, s_brain_atp, s_speak_atp, s_max_bal_err;
  __shared__ float    s_e_pre, s_inv_rms, s_mup_dw_scale, s_blood_dE, s_blood_E;
  __shared__ float    s_g_inh, s_spike_sum;
  __shared__ int      s_n_awake, s_n_hid, s_n_spk, s_n_elig_post;
  __shared__ int      s_prev_spoke_act, s_answered_win, s_last_seen_win;
  __shared__ int      s_curr_win_spoke, s_keep_alive;
  __shared__ float    s_lat_sum, s_lat_2hop_sum, s_lat_3hop_sum;
  __shared__ int      s_lat_cnt, s_lat_2hop_cnt, s_lat_3hop_cnt;
  __shared__ long long s_skip_fwd_sum, s_tiles_tot_sum, s_plast_eval_sum, s_plast_tot_sum, s_hid_fire_sum;

  const float *src_dna = &pop_dna[size_t(cand_id) * dna_floats];
  const int n_cw1 = hc * SLM14_C_IN;
  const int n_cw2 = SLM14_C_OUT * hc;
  const int n_lw1 = hl * SLM14_L_IN;
  const int n_lw2 = SLM14_L_OUT * hl;
  const int off_cw2 = n_cw1;
  const int off_lw1 = off_cw2 + n_cw2;
  const int off_lw2 = off_lw1 + n_lw1;

  for (int i = tid; i < n_cw1; i += SLM14_GPU_THREADS) s_dna.c_w1[i] = src_dna[i];
  for (int i = tid; i < n_cw2; i += SLM14_GPU_THREADS) s_dna.c_w2[i] = src_dna[off_cw2 + i];
  for (int i = tid; i < n_lw1; i += SLM14_GPU_THREADS) s_dna.l_w1[i] = src_dna[off_lw1 + i];
  for (int i = tid; i < n_lw2; i += SLM14_GPU_THREADS) s_dna.l_w2[i] = src_dna[off_lw2 + i];
  if (tid < 2) s_dna.pv_p[tid] = src_dna[off_lw2 + n_lw2 + tid];

  const StreamLMEnergyConfigV14 ecfg = stage_energy_config_v14(stage, ramp);
  const uint64_t life_seed = slm14_stream_seed(base_seed, b_id);
  const uint64_t bseed     = life_seed ? life_seed : 0x123456789abcdef1ULL;
  const int n_init = (SLM14_N_BND + n_init_hid > n_max) ? n_max : (SLM14_N_BND + n_init_hid);
  const int wpr = (n_max + 63) / 64;

  for (int i = tid; i < n_max; i += SLM14_GPU_THREADS) {
    s_alive[i]     = (i < n_init) ? uint8_t(1) : uint8_t(0);
    s_u[i]         = 0.0f;
    s_h[i]         = 0.0f;
    s_hprev[i]     = 0.0f;
    s_elig[i]      = 0.0f;
    s_elig_post[i] = 0.0f;
    s_cadec[i]     = 0.45f;
    s_cur[i]       = 0.0f;
    s_rate[i]      = 0.0f;
    s_trophic[i]   = 0.0f;
    s_dend[i]      = 0.0f;
    s_uid[i]       = slm14_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    for (int w = 0; w < SLM14_GPU_WPR; ++w) s_s1_bits[i * SLM14_GPU_WPR + w] = 0ULL;
  }
  if (tid < SLM14_GPU_WPR) s_s1_row_nz[tid] = 0ULL;
  __syncthreads();

  const size_t nn = size_t(n_max) * size_t(n_max);
  int8_t *W_T  = &d_W_T[size_t(job_id) * nn];
  float  *S1_T = &d_S1_T[size_t(job_id) * nn];
  int8_t *S2_T = &d_S2_T[size_t(job_id) * nn];

  for (int j = 0; j < n_max; ++j) {
    int8_t *wj  = &W_T[size_t(j) * n_max];
    float  *s1j = &S1_T[size_t(j) * n_max];
    int8_t *s2j = &S2_T[size_t(j) * n_max];
    for (int i = tid; i < n_max; i += SLM14_GPU_THREADS) {
      s1j[i] = 0.0f;
      if (s_alive[i] && s_alive[j] && i != j) {
        wj[i]  = StreamLMBrainV14::birth_weight_q(i, j, s_uid[i], s_uid[j]);
        s2j[i] = StreamLMBrainV14::birth_s2_q(i, j);
      } else {
        wj[i]  = int8_t(0);
        s2j[i] = int8_t(0);
      }
    }
  }

  if (tid == 0) {
    s_dna.H_c = hc;
    s_dna.H_l = hl;
    s_res = StreamLMRolloutResultV14{};
    s_E            = ecfg.E_init;
    s_cum_net_E    = 0.0f;
    s_exported_E   = 0.0f;
    s_food_gain    = 0.0f;
    s_toxin_loss   = 0.0f;
    s_basal_drain  = 0.0f;
    s_brain_atp    = 0.0f;
    s_speak_atp    = 0.0f;
    s_max_bal_err  = 0.0f;
    s_prev_dE      = 0.0f;
    s_g_inh        = 0.0f;
    s_prev_spoke_act = -1;
    s_answered_win   = -1;
    s_last_seen_win  = -1;
    s_curr_win_spoke = 0;
    s_keep_alive     = 1;
    s_lat_sum        = 0.0f;
    s_lat_cnt        = 0;
    s_lat_2hop_sum   = 0.0f;
    s_lat_2hop_cnt   = 0;
    s_lat_3hop_sum   = 0.0f;
    s_lat_3hop_cnt   = 0;
    s_skip_fwd_sum   = 0;
    s_tiles_tot_sum  = 0;
    s_plast_eval_sum = 0;
    s_plast_tot_sum  = 0;
    s_hid_fire_sum   = 0;

    int na = 0;
    for (int i = 0; i < n_max; ++i) {
      if (s_alive[i]) s_active_idx[na++] = i;
    }
    s_n_awake = na;
    s_n_hid   = na - SLM14_N_BND;
  }
  __syncthreads();

  const uint8_t *u8_seq        = &u8_batch[size_t(b_id) * T];
  const float   *spk_seq       = &spk_batch[size_t(b_id) * T * 4];
  const int16_t *win_id_seq    = &win_id_batch[size_t(b_id) * T];
  const int16_t *win_start_seq = &win_start_batch[size_t(b_id) * max_wins];
  const int8_t  *win_tgt_seq   = &win_tgt_batch[size_t(b_id) * max_wins];
  const int8_t  *win_trap_seq  = &win_trap_batch[size_t(b_id) * max_wins];
  const uint8_t *win_cat_seq   = &win_cat_batch[size_t(b_id) * max_wins];
  const int      num_wins      = int(num_wins_batch[b_id]);
  const int      n_tiles       = n_max / SLM14_TILE;

  for (int t = 0; t < T; ++t) {
    if (tid == 0) {
      int wid = int(win_id_seq[t]);
      if (wid != s_last_seen_win) {
        if (s_last_seen_win >= 0 && s_last_seen_win < num_wins) {
          if (win_cat_seq[s_last_seen_win] == SLM14_WIN_UNKNOWN && !s_curr_win_spoke) {
            s_res.unknown_silent++;
          }
        }
        if (wid >= 0 && wid < num_wins) {
          s_curr_win_spoke = 0;
          uint8_t cat = win_cat_seq[wid];
          if (cat == SLM14_WIN_KNOWN_1HOP)        s_res.known_1hop_tot++;
          else if (cat == SLM14_WIN_UNKNOWN)      s_res.unknown_tot++;
          else if (cat == SLM14_WIN_POST_MUT)     s_res.post_mut_tot++;
          else if (cat == SLM14_WIN_FLOW_2HOP)    s_res.flow_2hop_tot++;
          else if (cat == SLM14_WIN_FLOW_3HOP)    s_res.flow_3hop_tot++;
          else if (cat == SLM14_WIN_MULTI_TRUST)  s_res.trust_tot++;
          else if (cat == SLM14_WIN_NEW_SPEAKER)  s_res.new_spk_tot++;
          else if (cat == SLM14_WIN_SPOOF_ATTACK) s_res.spoof_tot++;
        }
        s_last_seen_win = wid;
      }

      uint8_t u8 = u8_seq[t];
      slm14_encode_cochlea(u8, s_x_ext);
      int act_in = slm14_action_index_of_byte(u8);
      for (int a = 0; a < SLM14_N_PHON; ++a) {
        s_x_ext[SLM14_OFF_PHON + a] = (act_in == a) ? 1.0f : 0.0f;
      }
      const float *sv = &spk_seq[size_t(t) * 4];
      for (int s = 0; s < SLM14_N_SPK; ++s) s_x_ext[SLM14_OFF_SPK + s] = sv[s];
      if (s_prev_spoke_act >= 0) {
        float ang = 0.7853981633974483f * float(s_prev_spoke_act);
        s_x_ext[SLM14_OFF_PROP + 0] = 0.35f;
        s_x_ext[SLM14_OFF_PROP + 1] = 0.35f * cosf(ang);
        s_x_ext[SLM14_OFF_PROP + 2] = 0.35f * sinf(ang);
      } else {
        s_x_ext[SLM14_OFF_PROP + 0] = 0.0f;
        s_x_ext[SLM14_OFF_PROP + 1] = 0.0f;
        s_x_ext[SLM14_OFF_PROP + 2] = 0.0f;
      }
      s_x_ext[SLM14_IDX_GLOT] = 0.0f;

      s_blood_dE = slm14_tanh(s_prev_dE * 0.1f);
      s_blood_E  = slm14_clamp((s_E - ecfg.E_init) / ecfg.E_init, -1.0f, 2.0f);

      float e_pre = 0.0f, e_elig_pre = 0.0f;
      int n_spk = 0;
      for (int i = 0; i < n_max; ++i) {
        float hp = s_h[i];
        s_hprev[i] = hp;
        if (hp != 0.0f) {
          s_presyn_spk_idx[n_spk++] = i;
          e_pre = __fmaf_rn(hp, hp, e_pre);
        }
        float el = slm14_clamp(__fmaf_rn(s_cadec[i], s_elig[i], hp), 0.0f, 2.5f);
        if (el < 0.04f || !s_alive[i]) el = 0.0f;
        s_elig[i] = el;
        if (el != 0.0f) {
          e_elig_pre = __fmaf_rn(el, el, e_elig_pre);
        }
      }
      s_e_pre        = e_pre;
      s_n_spk        = n_spk;
      s_inv_rms      = 1.0f / sqrtf(e_pre + 1.0f);
      s_mup_dw_scale = 1.0f / sqrtf(e_elig_pre + 1.0f);

      int sk_f = 0;
      for (int tl = 0; tl < n_tiles; ++tl) {
        int j0 = tl * SLM14_TILE;
        bool nz_s = false;
        for (int j = j0; j < j0 + SLM14_TILE; ++j) {
          if (s_hprev[j] != 0.0f) { nz_s = true; break; }
        }
        if (!nz_s) sk_f++;
      }
      s_skip_fwd_sum  += sk_f;
      s_tiles_tot_sum += n_tiles;
      s_plast_tot_sum += static_cast<long long>(s_n_awake) * static_cast<long long>(s_n_awake);
    }
    __syncthreads();

    // Step 2: Fast AMPA Synaptic Current (int8_t W_T * burst rate h_prev)
    const int n_awake_now = s_n_awake;
    const int n_spk_now   = s_n_spk;
    const float cur_scale = SLM14_Q_INV * s_inv_rms;
    for (int ai = tid; ai < n_awake_now; ai += SLM14_GPU_THREADS) {
      int i = s_active_idx[ai];
      float acc = 0.0f;
      for (int p = 0; p < n_spk_now; ++p) {
        int j = s_presyn_spk_idx[p];
        acc = __fmaf_rn(float(W_T[size_t(j) * n_max + i]), s_hprev[j], acc);
      }
      s_cur[i] = acc * cur_scale;
    }
    __syncthreads();

    // Step 3: Homogeneous Soma C_theta with Inverse-Mills'-Ratio Gain-Compensated Burst Rate
    const float g_inh_cur = s_g_inh;
    for (int ai = tid; ai < n_awake_now; ai += SLM14_GPU_THREADS) {
      int i = s_active_idx[ai];
      bool is_cort = (i >= SLM14_N_BND);
      float x_in = is_cort ? 0.0f : s_x_ext[i];
      float u_old = s_u[i];
      float leak, drv, th, namp, rdec, tr, dn, cdec;
      s_dna.eval_vertex(u_old, s_cur[i], x_in, s_hprev[i], s_rate[i], s_blood_dE, s_blood_E,
                        leak, drv, th, namp, rdec, tr, dn, cdec);
      float eps = slm14_hash_normal(s_uid[i], uint64_t(t) + 1ULL);
      float un = slm14_clamp(__fmaf_rn(1.0f - leak, u_old, s_cur[i] + x_in + __fmaf_rn(namp, eps, drv)), -5.0f, 5.0f);
      float th_eff = is_cort ? (th + g_inh_cur) : th;
      float cort_gain = is_cort ? (1.0f + g_inh_cur) : 1.0f;
      float hn = (un > th_eff) ? slm14_tanh((un - th_eff) * cort_gain) : 0.0f;

      float th_ca   = th_eff * slm14_sig(-2.0f * dn);
      float post_ca = (un > th_ca) ? slm14_tanh(un - th_ca) : 0.0f;
      float ep = slm14_clamp(__fmaf_rn(cdec, s_elig_post[i], post_ca), 0.0f, 2.5f);
      if (ep < 0.04f) ep = 0.0f;

      s_u[i]         = un;
      s_h[i]         = hn;
      s_elig_post[i] = ep;
      s_cadec[i]     = cdec;
      s_rate[i]      = __fmaf_rn(rdec, s_rate[i], (1.0f - rdec) * hn);
      s_trophic[i]   = tr;
      s_dend[i]      = dn;
    }
    __syncthreads();

    if (tid == 0) {
      int np = 0, hid_fire = 0;
      float spk_sum = 0.0f;
      for (int ai = 0; ai < n_awake_now; ++ai) {
        int i = s_active_idx[ai];
        float hi = s_h[i];
        if (hi != 0.0f) {
          spk_sum += fabsf(hi);
          if (i >= SLM14_N_BND) hid_fire++;
        }
        if (s_elig_post[i] != 0.0f && slm14_is_plastic_post(i)) {
          s_post_elig_idx[np++] = i;
        }
      }
      if (s_e_pre > 0.0f) {
        float pv_k_star = float(SLM14_TILE) * expf(slm14_clamp(s_dna.pv_p[0], -4.0f, 4.0f));
        float pv_eta    = 0.12f * slm14_sig(s_dna.pv_p[1]);
        float dg_inh = slm14_clamp(pv_eta * logf((float(hid_fire) + 0.25f * pv_k_star) / (1.25f * pv_k_star)), -0.02f, 0.35f);
        s_g_inh = slm14_clamp(s_g_inh + dg_inh, 0.0f, 8.0f);
      }
      s_n_elig_post   = np;
      s_spike_sum     = spk_sum;
      s_hid_fire_sum += hid_fire;
    }
    __syncthreads();

    // Step 4: Row-Parallel Synapse-Local Tagging & Capture on int8_nearest (zero atomics!)
    const int n_elig_post_now = s_n_elig_post;
    if (plasticity_on) {
      const float dw_scale = s_mup_dw_scale;
      int loc_eval = 0;
      for (int j = tid; j < n_max; j += SLM14_GPU_THREADS) {
        if (!s_alive[j]) continue;
        float ej = s_elig[j];
        bool has_s1 = ((s_s1_row_nz[j >> 6] >> (j & 63)) & 1ULL) != 0ULL;
        if (ej == 0.0f && !has_s1) continue;
        float hp = s_hprev[j];
        int8_t *wj  = &W_T[size_t(j) * n_max];
        float  *s1j = &S1_T[size_t(j) * n_max];
        int8_t *s2j = &S2_T[size_t(j) * n_max];
        uint64_t *rb = &s_s1_bits[j * SLM14_GPU_WPR];

        if (has_s1) {
          for (int w = 0; w < wpr; ++w) {
            uint64_t bits = rb[w];
            while (bits) {
              int bit = slm14_ctz64(bits);
              bits &= (bits - 1ULL);
              int i = (w << 6) + bit;
              if (ej != 0.0f && s_elig_post[i] != 0.0f) continue;
              float w_old  = slm14_dequant_int8(wj[i]);
              float s1_old = s1j[i];
              float s2_old = slm14_dequant_int8(s2j[i]);
              float dw, ds1, ds2;
              s_dna.eval_edge(hp, ej, s_h[i], s_elig_post[i], s_u[i], s_cur[i], s_dend[i],
                              w_old, s1_old, s2_old, s_blood_dE, dw, ds1, ds2);
              wj[i]  = slm14_quant_int8(w_old + dw_scale * dw);
              float s1_raw = slm14_clamp(__fmaf_rn(0.965f, s1_old, ds1), -4.0f, 4.0f);
              float s1_new = (fabsf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
              s1j[i] = s1_new;
              s2j[i] = slm14_quant_int8(s2_old + ds2);
              if (s1_new != 0.0f) rb[w] |= (1ULL << bit);
              else                rb[w] &= ~(1ULL << bit);
              loc_eval++;
            }
          }
        }
        if (ej != 0.0f) {
          for (int qi = 0; qi < n_elig_post_now; ++qi) {
            int i = s_post_elig_idx[qi];
            if (i == j) continue;
            float w_old  = slm14_dequant_int8(wj[i]);
            float s1_old = s1j[i];
            float s2_old = slm14_dequant_int8(s2j[i]);
            float dw, ds1, ds2;
            s_dna.eval_edge(hp, ej, s_h[i], s_elig_post[i], s_u[i], s_cur[i], s_dend[i],
                            w_old, s1_old, s2_old, s_blood_dE, dw, ds1, ds2);
            wj[i]  = slm14_quant_int8(w_old + dw_scale * dw);
            float s1_raw = slm14_clamp(__fmaf_rn(0.965f, s1_old, ds1), -4.0f, 4.0f);
            float s1_new = (fabsf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
            s1j[i] = s1_new;
            s2j[i] = slm14_quant_int8(s2_old + ds2);
            uint64_t imask = 1ULL << (i & 63);
            if (s1_new != 0.0f) rb[i >> 6] |= imask;
            else                rb[i >> 6] &= ~imask;
            loc_eval++;
          }
        }
      }
      s_red_f[tid] = float(loc_eval);
      __syncthreads();
      if (tid == 0) {
        long long tot_ev = 0;
        for (int k = 0; k < SLM14_GPU_THREADS; ++k) tot_ev += static_cast<long long>(s_red_f[k]);
        s_plast_eval_sum += tot_ev;
        for (int rw = 0; rw < wpr; ++rw) s_s1_row_nz[rw] = 0ULL;
        for (int j = 0; j < n_max; ++j) {
          uint64_t any = 0ULL;
          for (int w = 0; w < wpr; ++w) any |= s_s1_bits[j * SLM14_GPU_WPR + w];
          if (any) s_s1_row_nz[j >> 6] |= (1ULL << (j & 63));
        }
      }
      __syncthreads();
    }

    // Step 5: Mitosis, Apoptosis, Vocal Readout & Energy Ledger
    if (tid == 0) {
      float spike_sum = s_spike_sum;
      float mit_paid = 0.0f;
      int n_hid = s_n_hid;
      if (mitosis_on) {
        int best_p = -1;
        float best_tr = 0.5f;
        for (int ai = 0; ai < s_n_awake; ++ai) {
          int i = s_active_idx[ai];
          if (s_trophic[i] > best_tr || (s_trophic[i] == best_tr && best_p >= 0 && s_uid[i] > s_uid[best_p])) {
            best_tr = s_trophic[i];
            best_p  = i;
          }
        }
        int dorm_k = -1;
        bool list_dirty = false;
        const int pool_cap = (n_max - SLM14_N_BND > 16) ? (n_max - SLM14_N_BND) : 16;
        const float eff_mit_cost = ecfg.mitosis_cost / float(pool_cap);
        if (best_p >= 0 && s_E >= eff_mit_cost) {
          for (int k = SLM14_N_BND; k < n_max; ++k) {
            if (!s_alive[k] && (dorm_k < 0 || s_uid[k] > s_uid[dorm_k])) dorm_k = k;
          }
          if (dorm_k >= 0) {
            s_alive[dorm_k] = uint8_t(1);
            s_u[dorm_k] = s_h[dorm_k] = s_hprev[dorm_k] = s_elig[dorm_k] = s_elig_post[dorm_k] = s_cur[dorm_k] = 0.0f;
            s_cadec[dorm_k] = 0.45f;
            s_rate[dorm_k] = s_trophic[dorm_k] = s_dend[dorm_k] = 0.0f;
            s_uid[dorm_k] = slm14_mix64(s_uid[best_p] ^ ((uint64_t(t) + 1ULL) * 0x9e3779b97f4a7c15ULL));
            for (int w = 0; w < SLM14_GPU_WPR; ++w) s_s1_bits[dorm_k * SLM14_GPU_WPR + w] = 0ULL;
            s_s1_row_nz[dorm_k >> 6] &= ~(1ULL << (dorm_k & 63));
            for (int m = 0; m < n_max; ++m) {
              W_T[size_t(dorm_k) * n_max + m]  = int8_t(0);
              S1_T[size_t(dorm_k) * n_max + m] = 0.0f;
              S2_T[size_t(dorm_k) * n_max + m] = int8_t(0);
              S1_T[size_t(m) * n_max + dorm_k] = 0.0f;
              S2_T[size_t(m) * n_max + dorm_k] = StreamLMBrainV14::birth_s2_q(dorm_k, m);
              if (s_alive[m] && m != dorm_k) {
                float jit = slm14_is_sensory_pre(m) ? (0.15f * slm14_hash_normal(s_uid[dorm_k], s_uid[m])) : 0.0f;
                float w_par = slm14_dequant_int8(W_T[size_t(m) * n_max + best_p]);
                W_T[size_t(m) * n_max + dorm_k] = slm14_quant_int8(0.5f * w_par + jit);
              } else {
                W_T[size_t(m) * n_max + dorm_k] = int8_t(0);
              }
            }
            s_res.mitosis_total++;
            mit_paid = eff_mit_cost;
            n_hid++;
            list_dirty = true;
          }
        }
        if (uint64_t(t) >= 64ULL) {
          for (int ai = 0; ai < s_n_awake; ++ai) {
            int i = s_active_idx[ai];
            if (i < SLM14_N_BND || i == dorm_k) continue;
            if (s_h[i] == 0.0f && s_rate[i] < 1e-3f && s_trophic[i] < ecfg.apoptosis_th) {
              s_alive[i] = uint8_t(0);
              s_u[i] = s_h[i] = s_hprev[i] = s_elig[i] = s_elig_post[i] = s_cur[i] = s_rate[i] = s_trophic[i] = s_dend[i] = 0.0f;
              for (int w = 0; w < SLM14_GPU_WPR; ++w) s_s1_bits[i * SLM14_GPU_WPR + w] = 0ULL;
              s_s1_row_nz[i >> 6] &= ~(1ULL << (i & 63));
              const int iw = i >> 6;
              const uint64_t imask = ~(1ULL << (i & 63));
              for (int m = 0; m < n_max; ++m) {
                W_T[size_t(i) * n_max + m]  = int8_t(0); W_T[size_t(m) * n_max + i]  = int8_t(0);
                S1_T[size_t(i) * n_max + m] = 0.0f;      S1_T[size_t(m) * n_max + i] = 0.0f;
                S2_T[size_t(i) * n_max + m] = int8_t(0); S2_T[size_t(m) * n_max + i] = int8_t(0);
                if (s_s1_bits[m * SLM14_GPU_WPR + iw] & ~imask) {
                  s_s1_bits[m * SLM14_GPU_WPR + iw] &= imask;
                  uint64_t any = 0ULL;
                  for (int w = 0; w < wpr; ++w) any |= s_s1_bits[m * SLM14_GPU_WPR + w];
                  if (!any) s_s1_row_nz[m >> 6] &= ~(1ULL << (m & 63));
                }
              }
              s_res.apoptosis_total++;
              n_hid--;
              list_dirty = true;
            }
          }
        }
        if (list_dirty) {
          int na = 0;
          for (int i = 0; i < n_max; ++i) {
            if (s_alive[i]) s_active_idx[na++] = i;
          }
          s_n_awake = na;
        }
      }
      s_n_hid = n_hid;

      const float hid_frac  = float(n_hid) / float((n_max - SLM14_N_BND) > 0 ? (n_max - SLM14_N_BND) : 1);
      const float mean_spk  = spike_sum / float(s_n_awake > 0 ? s_n_awake : 1);
      const float fire_frac = float(s_n_spk) / float(s_n_awake > 0 ? s_n_awake : 1);
      const float step_atp  = ecfg.c_hid_maint * hid_frac
                            + ecfg.c_spike_atp * mean_spk
                            + ecfg.c_vesicle_atp * fire_frac
                            + mit_paid;

      float glot_gain = 1.0f + s_h[SLM14_IDX_GLOT];
      int   pred_act  = 0;
      float best_voc  = s_cur[SLM14_OFF_PHON] * glot_gain;
      for (int a = 1; a < SLM14_N_PHON; ++a) {
        float va = s_cur[SLM14_OFF_PHON + a] * glot_gain;
        if (va > best_voc) {
          best_voc = va;
          pred_act = a;
        }
      }
      bool spoke = (best_voc >= ecfg.speak_th);
      s_prev_spoke_act = spoke ? pred_act : -1;

      int wid = int(win_id_seq[t]);
      float R_gain = 0.0f, R_loss = 0.0f;
      if (wid < 0) {
        s_res.prose_ticks++;
        if (!spoke) s_res.prose_silent_ticks++;
      } else if (wid < num_wins) {
        if (spoke) {
          if (s_answered_win == wid) {
            R_loss = 0.5f * ecfg.E_toxin;
          } else {
            s_answered_win   = wid;
            s_curr_win_spoke = 1;
            int lat = t - int(win_start_seq[wid]);
            s_lat_sum += float(lat);
            s_lat_cnt += 1;

            int tgt  = int(win_tgt_seq[wid]);
            int trap = int(win_trap_seq[wid]);
            uint8_t cat = win_cat_seq[wid];
            if (cat == SLM14_WIN_FLOW_2HOP) {
              s_lat_2hop_sum += float(lat);
              s_lat_2hop_cnt += 1;
            } else if (cat == SLM14_WIN_FLOW_3HOP) {
              s_lat_3hop_sum += float(lat);
              s_lat_3hop_cnt += 1;
            }
            if (tgt >= 0 && pred_act == tgt) {
              R_gain = float(food_for_window_cat_v14(ecfg, cat));
              if (cat == SLM14_WIN_KNOWN_1HOP)        s_res.known_1hop_ok++;
              else if (cat == SLM14_WIN_POST_MUT)     s_res.post_mut_ok++;
              else if (cat == SLM14_WIN_FLOW_2HOP)    s_res.flow_2hop_ok++;
              else if (cat == SLM14_WIN_FLOW_3HOP)    s_res.flow_3hop_ok++;
              else if (cat == SLM14_WIN_MULTI_TRUST)  s_res.trust_ok++;
              else if (cat == SLM14_WIN_NEW_SPEAKER)  s_res.new_spk_ok++;
              else if (cat == SLM14_WIN_SPOOF_ATTACK) s_res.spoof_ok++;
            } else {
              R_loss = ecfg.E_toxin;
              if (trap >= 0 && pred_act == trap) {
                if (cat == SLM14_WIN_POST_MUT)          s_res.post_mut_stale++;
                else if (cat == SLM14_WIN_MULTI_TRUST)  s_res.trust_liar_trap++;
                else if (cat == SLM14_WIN_SPOOF_ATTACK) s_res.spoof_trapped++;
              }
            }
          }
        }
      }

      float spk_cost = spoke ? ecfg.C_speak_ATP : 0.0f;
      float dE = R_gain - R_loss - ecfg.C_basal - step_atp - spk_cost;

      s_E           += dE;
      s_cum_net_E   += dE;
      s_food_gain   += R_gain;
      s_toxin_loss  += R_loss;
      s_basal_drain += ecfg.C_basal;
      s_brain_atp   += step_atp;
      s_speak_atp   += spk_cost;
      s_prev_dE      = dE;
      s_res.ticks_alive++;

      while (s_E >= ecfg.E_cap) {
        s_E          -= ecfg.E_export;
        s_exported_E += ecfg.E_export;
        s_res.repro_count++;
      }

      float err = fabsf((s_E + s_exported_E) - (ecfg.E_init + s_food_gain - s_toxin_loss - s_basal_drain - s_brain_atp - s_speak_atp));
      if (err > s_max_bal_err) s_max_bal_err = err;

      if (s_E <= 0.0f) {
        s_E = 0.0f;
        s_keep_alive = 0;
      }
    }
    __syncthreads();
    if (!s_keep_alive) break;
  }

  float loc_wl1 = 0.0f;
  int loc_w127 = 0, loc_s2_127 = 0;
  for (int j = 0; j < n_max; ++j) {
    uint64_t exp_uj = slm14_mix64(bseed ^ (uint64_t(j + 1) * 0x9e3779b97f4a7c15ULL));
    const int8_t *wj  = &W_T[size_t(j) * n_max];
    const int8_t *s2j = &S2_T[size_t(j) * n_max];
    for (int i = tid; i < n_max; i += SLM14_GPU_THREADS) {
      int8_t w0q = int8_t(0);
      if (i != j && i < n_init && j < n_init && s_uid[j] == exp_uj) {
        uint64_t exp_ui = slm14_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
        if (s_uid[i] == exp_ui) w0q = StreamLMBrainV14::birth_weight_q(i, j, exp_ui, exp_uj);
      }
      int dq = int(wj[i]) - int(w0q);
      if (dq < 0) dq = -dq;
      loc_wl1 += float(dq) * (4.0f / 127.0f);
      if (wj[i] == SLM14_Q_MAX || wj[i] == -SLM14_Q_MAX) loc_w127++;
      if (s2j[i] == SLM14_Q_MAX || s2j[i] == -SLM14_Q_MAX) loc_s2_127++;
    }
  }
  s_red_f[tid] = loc_wl1;
  s_red_w127[tid] = loc_w127;
  s_red_s2_127[tid] = loc_s2_127;
  __syncthreads();

  if (tid == 0) {
    if (s_last_seen_win >= 0 && s_last_seen_win < num_wins) {
      if (win_cat_seq[s_last_seen_win] == SLM14_WIN_UNKNOWN && !s_curr_win_spoke) {
        s_res.unknown_silent++;
      }
    }
    float w_l1 = 0.0f;
    long long w127_tot = 0, s2_127_tot = 0;
    for (int k = 0; k < SLM14_GPU_THREADS; ++k) {
      w_l1 += s_red_f[k];
      w127_tot += s_red_w127[k];
      s2_127_tot += s_red_s2_127[k];
    }
    double nn_tot = double(size_t(n_max) * size_t(n_max));
    s_res.energy_final           = s_E;
    s_res.cum_net_energy         = s_cum_net_E;
    s_res.exported_work_energy   = s_exported_E;
    s_res.total_food_gain        = s_food_gain;
    s_res.total_toxin_loss       = s_toxin_loss;
    s_res.total_basal_drain      = s_basal_drain;
    s_res.total_brain_atp        = s_brain_atp;
    s_res.total_speak_atp        = s_speak_atp;
    s_res.max_energy_balance_err = s_max_bal_err;
    s_res.weight_l1_delta        = w_l1;
    s_res.awake_final            = s_n_awake;
    s_res.mean_flow_latency      = (s_lat_cnt > 0) ? (s_lat_sum / float(s_lat_cnt)) : 0.0f;
    s_res.mean_2hop_latency      = (s_lat_2hop_cnt > 0) ? (s_lat_2hop_sum / float(s_lat_2hop_cnt)) : 0.0f;
    s_res.mean_3hop_latency      = (s_lat_3hop_cnt > 0) ? (s_lat_3hop_sum / float(s_lat_3hop_cnt)) : 0.0f;
    s_res.tile_skip_fwd_ratio    = (s_tiles_tot_sum > 0) ? float(double(s_skip_fwd_sum) / double(s_tiles_tot_sum)) : 0.0f;
    s_res.tile_skip_plast_ratio  = (s_plast_tot_sum > 0) ? float(1.0 - double(s_plast_eval_sum) / double(s_plast_tot_sum)) : 1.0f;
    s_res.mean_active_hid        = (s_res.ticks_alive > 0) ? float(double(s_hid_fire_sum) / double(s_res.ticks_alive)) : 0.0f;
    s_res.g_inh_final            = s_g_inh;
    s_res.w127_frac              = float(double(w127_tot) / nn_tot);
    s_res.s2_127_frac            = float(double(s2_127_tot) / nn_tot);
    s_res.fitness                = float(double(s_cum_net_E) + 25.0 * double(s_res.repro_count) + 0.005 * double(s_res.ticks_alive));
    out_res[job_id] = s_res;
  }
}

struct GpuStreamLMArenaV14 {
  size_t cap_jobs  = 0;
  size_t cap_nn    = 0;
  size_t cap_dna_f = 0;
  size_t cap_bt    = 0;
  size_t cap_bw    = 0;
  size_t cap_b     = 0;

  float                     *d_dna = nullptr;
  int8_t                    *d_W_T = nullptr;
  float                     *d_S1_T = nullptr;
  int8_t                    *d_S2_T = nullptr;
  uint8_t                   *d_u8 = nullptr;
  float                     *d_spk = nullptr;
  int16_t                   *d_win_id = nullptr;
  int16_t                   *d_win_start = nullptr;
  int8_t                    *d_win_tgt = nullptr;
  int8_t                    *d_win_trap = nullptr;
  uint8_t                   *d_win_cat = nullptr;
  int32_t                   *d_num_wins = nullptr;
  StreamLMRolloutResultV14  *d_out = nullptr;

  void release() {
    if (d_dna)       { cudaFree(d_dna); d_dna = nullptr; }
    if (d_W_T)       { cudaFree(d_W_T); d_W_T = nullptr; }
    if (d_S1_T)      { cudaFree(d_S1_T); d_S1_T = nullptr; }
    if (d_S2_T)      { cudaFree(d_S2_T); d_S2_T = nullptr; }
    if (d_u8)        { cudaFree(d_u8); d_u8 = nullptr; }
    if (d_spk)       { cudaFree(d_spk); d_spk = nullptr; }
    if (d_win_id)    { cudaFree(d_win_id); d_win_id = nullptr; }
    if (d_win_start) { cudaFree(d_win_start); d_win_start = nullptr; }
    if (d_win_tgt)   { cudaFree(d_win_tgt); d_win_tgt = nullptr; }
    if (d_win_trap)  { cudaFree(d_win_trap); d_win_trap = nullptr; }
    if (d_win_cat)   { cudaFree(d_win_cat); d_win_cat = nullptr; }
    if (d_num_wins)  { cudaFree(d_num_wins); d_num_wins = nullptr; }
    if (d_out)       { cudaFree(d_out); d_out = nullptr; }
    cap_jobs = cap_nn = cap_dna_f = cap_bt = cap_bw = cap_b = 0;
  }
};

static GpuStreamLMArenaV14 g_slm14_gpu;

extern "C" {

int slm14_eval_batch_gpu(
    const float *pop_dna,
    int pop, int B, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int stage, float ramp, uint64_t base_seed,
    int T, int max_wins,
    const uint8_t *u8_batch,
    const float   *spk_batch,
    const int16_t *win_id_batch,
    const int16_t *win_start_batch,
    const int8_t  *win_tgt_batch,
    const int8_t  *win_trap_batch,
    const uint8_t *win_cat_batch,
    const int32_t *num_wins_batch,
    int plasticity_on, int mitosis_on,
    StreamLMRolloutResultV14 *out_res)
{
  if (n_max < SLM14_N_BND || n_max > SLM14_GPU_MAX_NODES || (n_max % SLM14_TILE) != 0) return -1;
  if (hc < 1 || hc > SLM14_MAX_H || hl < 1 || hl > SLM14_MAX_H) return -2;

  const size_t jobs  = size_t(pop) * size_t(B);
  const size_t nn    = size_t(n_max) * size_t(n_max);
  const size_t dna_f = size_t(pop) * size_t(dna_floats);
  const size_t bt    = size_t(B) * size_t(T);
  const size_t bw    = size_t(B) * size_t(max_wins);
  const size_t bs    = size_t(B);

  if (jobs > g_slm14_gpu.cap_jobs || nn > g_slm14_gpu.cap_nn ||
      dna_f > g_slm14_gpu.cap_dna_f || bt > g_slm14_gpu.cap_bt ||
      bw > g_slm14_gpu.cap_bw || bs > g_slm14_gpu.cap_b) {
    g_slm14_gpu.release();
    if (cudaMalloc(&g_slm14_gpu.d_dna, dna_f * sizeof(float)) != cudaSuccess) return -3;
    if (cudaMalloc(&g_slm14_gpu.d_W_T, jobs * nn * sizeof(int8_t)) != cudaSuccess) return -4;
    if (cudaMalloc(&g_slm14_gpu.d_S1_T, jobs * nn * sizeof(float)) != cudaSuccess) return -5;
    if (cudaMalloc(&g_slm14_gpu.d_S2_T, jobs * nn * sizeof(int8_t)) != cudaSuccess) return -6;
    if (cudaMalloc(&g_slm14_gpu.d_u8, bt * sizeof(uint8_t)) != cudaSuccess) return -7;
    if (cudaMalloc(&g_slm14_gpu.d_spk, bt * 4 * sizeof(float)) != cudaSuccess) return -8;
    if (cudaMalloc(&g_slm14_gpu.d_win_id, bt * sizeof(int16_t)) != cudaSuccess) return -9;
    if (cudaMalloc(&g_slm14_gpu.d_win_start, bw * sizeof(int16_t)) != cudaSuccess) return -10;
    if (cudaMalloc(&g_slm14_gpu.d_win_tgt, bw * sizeof(int8_t)) != cudaSuccess) return -11;
    if (cudaMalloc(&g_slm14_gpu.d_win_trap, bw * sizeof(int8_t)) != cudaSuccess) return -12;
    if (cudaMalloc(&g_slm14_gpu.d_win_cat, bw * sizeof(uint8_t)) != cudaSuccess) return -13;
    if (cudaMalloc(&g_slm14_gpu.d_num_wins, bs * sizeof(int32_t)) != cudaSuccess) return -14;
    if (cudaMalloc(&g_slm14_gpu.d_out, jobs * sizeof(StreamLMRolloutResultV14)) != cudaSuccess) return -15;
    g_slm14_gpu.cap_jobs  = jobs;
    g_slm14_gpu.cap_nn    = nn;
    g_slm14_gpu.cap_dna_f = dna_f;
    g_slm14_gpu.cap_bt    = bt;
    g_slm14_gpu.cap_bw    = bw;
    g_slm14_gpu.cap_b     = bs;
  }

  cudaMemcpy(g_slm14_gpu.d_dna, pop_dna, dna_f * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(g_slm14_gpu.d_u8, u8_batch, bt * sizeof(uint8_t), cudaMemcpyHostToDevice);
  cudaMemcpy(g_slm14_gpu.d_spk, spk_batch, bt * 4 * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(g_slm14_gpu.d_win_id, win_id_batch, bt * sizeof(int16_t), cudaMemcpyHostToDevice);
  cudaMemcpy(g_slm14_gpu.d_win_start, win_start_batch, bw * sizeof(int16_t), cudaMemcpyHostToDevice);
  cudaMemcpy(g_slm14_gpu.d_win_tgt, win_tgt_batch, bw * sizeof(int8_t), cudaMemcpyHostToDevice);
  cudaMemcpy(g_slm14_gpu.d_win_trap, win_trap_batch, bw * sizeof(int8_t), cudaMemcpyHostToDevice);
  cudaMemcpy(g_slm14_gpu.d_win_cat, win_cat_batch, bw * sizeof(uint8_t), cudaMemcpyHostToDevice);
  cudaMemcpy(g_slm14_gpu.d_num_wins, num_wins_batch, bs * sizeof(int32_t), cudaMemcpyHostToDevice);

  eval_streamlm_v14_kernel<<<int(jobs), SLM14_GPU_THREADS>>>(
      g_slm14_gpu.d_dna, pop, B, dna_floats, hc, hl, n_max, n_init_hid, stage, ramp, base_seed,
      T, max_wins,
      g_slm14_gpu.d_u8, g_slm14_gpu.d_spk, g_slm14_gpu.d_win_id, g_slm14_gpu.d_win_start,
      g_slm14_gpu.d_win_tgt, g_slm14_gpu.d_win_trap, g_slm14_gpu.d_win_cat, g_slm14_gpu.d_num_wins,
      plasticity_on, mitosis_on,
      g_slm14_gpu.d_W_T, g_slm14_gpu.d_S1_T, g_slm14_gpu.d_S2_T, g_slm14_gpu.d_out);

  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    fprintf(stderr, "StreamLM v14 CUDA kernel failed: %s\n", cudaGetErrorString(err));
    return -16;
  }
  cudaMemcpy(out_res, g_slm14_gpu.d_out, jobs * sizeof(StreamLMRolloutResultV14), cudaMemcpyDeviceToHost);
  return 0;
}

void slm14_release_gpu() {
  g_slm14_gpu.release();
}

} // extern "C"
