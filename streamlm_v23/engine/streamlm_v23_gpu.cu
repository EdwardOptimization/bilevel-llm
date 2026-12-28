// ============================================================================
// StreamLM v23 — 10x Coalesced 128-Thread Fused CUDA Kernel (RTX 5080 sm_120)
//   * 128 threads (4 warps/block) + dynamic extern __shared__ DNA sizing (~2 KB at H=16)
//   * 2D Coalesced i = tid Plasticity: stride-1 coalesced W_T / S1_T / S2_T accesses,
//     warp __ballot_sync bitset updates (0 races, 0 inner __syncthreads)
//   * Parallel Step 1 / Step 3 / Post-Rollout warp-shuffle reductions (eliminates serial tid==0 scans)
//   * 100% Naturally-Evolved Morphogenesis (dev_p[0..3]) + Attwell-Laughlin c_plast_atp
//   * 100% All-or-Nothing Terminal Savanna Sequence Payoff + Acoustic Re-Afference
// ============================================================================

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "core/symbolic_ecology_v23.hpp"

using namespace streamlm23;

static constexpr int SLM23_GPU_THREADS      = 128;
static constexpr int SLM23_GPU_WARPS        = SLM23_GPU_THREADS / 32;
static constexpr int SLM23_GPU_MAX_NODES    = 256;
static constexpr int SLM23_GPU_WPR          = SLM23_GPU_MAX_NODES / 64;   // 4 uint64_t words
static constexpr int SLM23_GPU_W32          = SLM23_GPU_MAX_NODES / 32;   // 8 uint32_t words
static constexpr int SLM23_GPU_MAX_NODES_1K = 1024;
static constexpr int SLM23_GPU_WPR_1K       = SLM23_GPU_MAX_NODES_1K / 64; // 16 uint64_t words
static constexpr int SLM23_GPU_W32_1K       = SLM23_GPU_MAX_NODES_1K / 32; // 32 uint32_t words

struct GpuDnaViewV23 {
  int H_c, H_l;
  const float *c_w1;
  const float *c_w2;
  const float *l_w1;
  const float *l_w2;
  const float *pv_p;
  const float *dev_p;

  __device__ __forceinline__ bool is_sensory_recipient(int i, uint64_t uid_i) const {
    if (i < SLM23_N_BND) return false;
    float sens_th = slm23_clamp(dev_p[0], -3.0f, 3.0f);
    return slm23_hash_normal(uid_i, 0x5E45ULL) > sens_th;
  }

  __device__ __forceinline__ int8_t birth_weight_q(int i, int j, uint64_t uid_i, uint64_t uid_j, bool i_is_sens_rec) const {
    if (i == j || i < SLM23_N_BND) return int8_t(0);
    if (slm23_is_sensory_pre(j)) {
      if (!i_is_sens_rec) return int8_t(0);
      float sens_sig = slm23_softplus(dev_p[1]);
      return slm23_quant_int8(sens_sig * slm23_hash_normal(uid_i, uid_j));
    }
    if (j >= SLM23_N_BND) {
      float cc_p = 0.20f * slm23_sig(-dev_p[2]);
      if (slm23_hash_u01(uid_i, uid_j ^ 0xCC01ULL) < cc_p) {
        float cc_sig = 0.5f * slm23_sig(dev_p[3]);
        return slm23_quant_int8(cc_sig * slm23_hash_normal(uid_i ^ 0x99ULL, uid_j));
      }
    }
    return int8_t(0);
  }

  __device__ __forceinline__ int8_t birth_s2_q(int i, int j, bool i_is_sens_rec) const {
    if (i >= SLM23_N_BND && i != j && slm23_is_sensory_pre(j) && i_is_sens_rec) {
      return slm23_quant_int8(slm23_sig(dev_p[1]));
    }
    return int8_t(0);
  }

  __device__ __forceinline__ void eval_vertex(
      const float *u_vec, float cur_i, float x_in_i, float h_prev_i,
      float rate_i, float blood_dE, float blood_E,
      float *leak_o, float *drive_o, float &th_o,
      float &noise_o, float &rdec_o, float &trophic_o, float &dend_o, float &cadec_o) const {
    float x[SLM23_C_IN];
    #pragma unroll
    for (int k = 0; k < SLM23_U_DIM; ++k) x[k] = u_vec[k];
    x[SLM23_U_DIM + 0] = cur_i;
    x[SLM23_U_DIM + 1] = x_in_i;
    x[SLM23_U_DIM + 2] = h_prev_i;
    x[SLM23_U_DIM + 3] = rate_i;
    x[SLM23_U_DIM + 4] = blood_dE;
    x[SLM23_U_DIM + 5] = blood_E;
    x[SLM23_U_DIM + 6] = 1.0f;
    float o[SLM23_C_OUT];
    #pragma unroll
    for (int q = 0; q < SLM23_C_OUT; ++q) o[q] = 0.0f;
    for (int h = 0; h < H_c; ++h) {
      const float *wh = &c_w1[h * SLM23_C_IN];
      float z = 0.0f;
      #pragma unroll
      for (int j = 0; j < SLM23_C_IN; ++j) z = __fmaf_rn(wh[j], x[j], z);
      float a = slm23_silu(z);
      #pragma unroll
      for (int q = 0; q < SLM23_C_OUT; ++q) o[q] = __fmaf_rn(c_w2[q * H_c + h], a, o[q]);
    }
    #pragma unroll
    for (int k = 0; k < SLM23_U_DIM; ++k) {
      leak_o[k]  = slm23_sig(o[k]);
      drive_o[k] = o[SLM23_U_DIM + k];
    }
    const int ob = 2 * SLM23_U_DIM;
    th_o      = slm23_softplus(o[ob + 0]);
    noise_o   = 0.08f * slm23_sig(o[ob + 1]);
    rdec_o    = slm23_sig(o[ob + 2]);
    trophic_o = o[ob + 3];
#ifdef SLM23_NO_DENDRITE
    dend_o    = 0.0f;
#else
    dend_o    = slm23_tanh(o[ob + 4]);
#endif
    cadec_o   = 0.90f * slm23_sig(o[ob + 5]);
  }

  __device__ __forceinline__ void eval_edge(
      float h_pre, float elig_pre, float h_post, float elig_post,
      float u_post, float cur_post, float dend_post,
      float w_ij, float s1_ij, float s2_ij, float blood_dE,
      float &dw_o, float &ds1_o, float &ds2_o) const {
    float ep_scale    = slm23_tanh(2.5f * elig_pre);
    float coact_gate  = ep_scale * slm23_tanh(2.5f * elig_post);
    float tag_gate    = slm23_tanh(2.5f * fabsf(s1_ij));
    float active_gate = slm23_clamp(coact_gate + tag_gate, 0.0f, 1.0f);

    float x[SLM23_L_IN] = {
      h_pre, elig_pre,
      ep_scale * h_post, ep_scale * elig_post,
      ep_scale * u_post, ep_scale * cur_post, ep_scale * dend_post,
      w_ij, s1_ij, s2_ij, blood_dE, 1.0f
    };
    float xr[SLM23_L_IN] = {
      0.0f, 0.0f,
      0.0f, 0.0f,
      0.0f, 0.0f, 0.0f,
      w_ij, s1_ij, s2_ij, 0.0f, 1.0f
    };
    float o[SLM23_L_OUT] = {0.f, 0.f, 0.f};
    for (int h = 0; h < H_l; ++h) {
      const float *wh = &l_w1[h * SLM23_L_IN];
      float z = 0.0f, zr = 0.0f;
      #pragma unroll
      for (int j = 0; j < SLM23_L_IN; ++j) {
        z  = __fmaf_rn(wh[j], x[j], z);
        zr = __fmaf_rn(wh[j], xr[j], zr);
      }
      float da = slm23_silu(z) - slm23_silu(zr);
      #pragma unroll
      for (int q = 0; q < SLM23_L_OUT; ++q) o[q] = __fmaf_rn(l_w2[q * H_l + h], da, o[q]);
    }
    dw_o  = active_gate * 4.0f * slm23_tanh(o[0]);
    ds1_o = coact_gate  * 1.2f * slm23_tanh(o[1]);
    ds2_o = active_gate * 0.8f * slm23_tanh(o[2]);
  }
};

__device__ __forceinline__ float warp_reduce_sum_f(float v) {
  v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
  return v;
}

__device__ __forceinline__ int warp_reduce_sum_i(int v) {
  v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
  return v;
}

__global__ __launch_bounds__(SLM23_GPU_THREADS, 3)
void eval_streamlm_v23_kernel(
    const float *__restrict__ pop_dna,
    int pop, int B, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int stage, float ramp, uint64_t base_seed,
    int T, int max_wins,
    const uint8_t *__restrict__ u8_batch,
    const float   *__restrict__ spk_batch,
    const int16_t *__restrict__ win_id_batch,
    const int16_t *__restrict__ win_start_batch,
    const int8_t  *__restrict__ win_tgt_batch,
    const uint8_t *__restrict__ win_len_batch,
    const int8_t  *__restrict__ win_trap_batch,
    const uint8_t *__restrict__ win_cat_batch,
    const int32_t *__restrict__ num_wins_batch,
    int plasticity_on, int mitosis_on,
    int8_t *__restrict__ d_W_T,
    float  *__restrict__ d_S1_T,
    int8_t *__restrict__ d_S2_T,
    StreamLMRolloutResultV23 *__restrict__ out_res)
{
  const int job_id = blockIdx.x;
  const int total_jobs = pop * B;
  if (job_id >= total_jobs) return;

  const int cand_id = job_id / B;
  const int b_id    = job_id % B;
  const int tid     = threadIdx.x;
  const int lane    = tid & 31;
  const int wid_w   = tid >> 5;

  extern __shared__ float s_dna_buf[];

  __shared__ float    s_x_ext[SLM23_N_BND];
  __shared__ float    s_u[SLM23_GPU_MAX_NODES * SLM23_U_DIM];
  __shared__ float    s_h[SLM23_GPU_MAX_NODES];
  __shared__ float    s_hprev[SLM23_GPU_MAX_NODES];
  __shared__ float    s_elig[SLM23_GPU_MAX_NODES];
  __shared__ float    s_elig_post[SLM23_GPU_MAX_NODES];
  __shared__ float    s_cadec[SLM23_GPU_MAX_NODES];
  __shared__ float    s_cur[SLM23_GPU_MAX_NODES];
  __shared__ float    s_rate[SLM23_GPU_MAX_NODES];
  __shared__ float    s_trophic[SLM23_GPU_MAX_NODES];
  __shared__ float    s_dend[SLM23_GPU_MAX_NODES];
  __shared__ uint64_t s_uid[SLM23_GPU_MAX_NODES];
  __shared__ uint64_t s_s1_bits[SLM23_GPU_MAX_NODES * SLM23_GPU_WPR];
  __shared__ uint64_t s_s1_row_nz[SLM23_GPU_WPR];
  __shared__ uint8_t  s_alive[SLM23_GPU_MAX_NODES];
  __shared__ uint8_t  s_sens_rec[SLM23_GPU_MAX_NODES];
  __shared__ int      s_active_idx[SLM23_GPU_MAX_NODES];
  __shared__ int      s_presyn_spk_idx[SLM23_GPU_MAX_NODES];
  __shared__ int      s_post_elig_idx[SLM23_GPU_MAX_NODES];
  __shared__ int      s_work_rows[SLM23_GPU_MAX_NODES];

  __shared__ uint32_t s_spk_w32[SLM23_GPU_W32];
  __shared__ uint32_t s_work_w32[SLM23_GPU_W32];
  __shared__ uint32_t s_post_w32[SLM23_GPU_W32];
  __shared__ uint32_t s_apop_w32[SLM23_GPU_W32];
  __shared__ uint32_t s_alive_w32[SLM23_GPU_W32];
  __shared__ float    s_wred_f0[SLM23_GPU_WARPS];
  __shared__ float    s_wred_f1[SLM23_GPU_WARPS];
  __shared__ int      s_wred_i0[SLM23_GPU_WARPS];
  __shared__ int      s_wred_i1[SLM23_GPU_WARPS];
  __shared__ float    s_wred_tr[SLM23_GPU_WARPS];
  __shared__ uint64_t s_wred_buid[SLM23_GPU_WARPS];
  __shared__ int      s_wred_bp[SLM23_GPU_WARPS];
  __shared__ uint64_t s_wred_duid[SLM23_GPU_WARPS];
  __shared__ int      s_wred_dk[SLM23_GPU_WARPS];

  __shared__ StreamLMRolloutResultV23 s_res;
  __shared__ float    s_E, s_cum_net_E, s_exported_E, s_prev_dE;
  __shared__ float    s_food_gain, s_toxin_loss, s_basal_drain, s_brain_atp, s_speak_atp, s_max_bal_err;
  __shared__ float    s_e_pre, s_inv_rms, s_mup_dw_scale, s_blood_dE, s_blood_E;
  __shared__ float    s_g_inh, s_spike_sum, s_mit_paid;
  __shared__ int      s_n_awake, s_n_hid, s_n_spk, s_n_elig_post, s_n_work, s_edges_eval_tick;
  __shared__ int      s_best_p, s_dorm_k, s_do_mitosis, s_any_apop, s_list_dirty;
  __shared__ int      s_prev_spoke_act, s_last_seen_win, s_curr_win_step, s_curr_win_failed;
  __shared__ int      s_curr_win_spoke, s_keep_alive;
  __shared__ float    s_lat_sum, s_lat_2hop_sum, s_lat_3hop_sum, s_lat_2hop_late_sum, s_lat_3hop_late_sum;
  __shared__ int      s_lat_cnt, s_lat_2hop_cnt, s_lat_3hop_cnt, s_lat_2hop_late_cnt, s_lat_3hop_late_cnt;
  __shared__ long long s_skip_fwd_sum, s_tiles_tot_sum, s_plast_eval_sum, s_plast_tot_sum, s_hid_fire_sum;

  // Load exact DNA size into dynamic shared memory (~2 KB at H=16)
  const float *src_dna = &pop_dna[size_t(cand_id) * dna_floats];
  for (int i = tid; i < dna_floats; i += SLM23_GPU_THREADS) {
    s_dna_buf[i] = src_dna[i];
  }
  __syncthreads();

  const int n_cw1 = hc * SLM23_C_IN;
  const int n_cw2 = SLM23_C_OUT * hc;
  const int n_lw1 = hl * SLM23_L_IN;
  const int n_lw2 = SLM23_L_OUT * hl;
  GpuDnaViewV23 dna;
  dna.H_c   = hc;
  dna.H_l   = hl;
  dna.c_w1  = s_dna_buf;
  dna.c_w2  = dna.c_w1 + n_cw1;
  dna.l_w1  = dna.c_w2 + n_cw2;
  dna.l_w2  = dna.l_w1 + n_lw1;
  dna.pv_p  = dna.l_w2 + n_lw2;
  dna.dev_p = dna.pv_p + 2;

  const StreamLMEnergyConfigV23 ecfg = stage_energy_config_v23(stage, ramp);
  const uint64_t life_seed = slm23_stream_seed(base_seed, b_id);
  const uint64_t bseed     = life_seed ? life_seed : 0x123456789abcdef1ULL;
  const int n_init = (SLM23_N_BND + n_init_hid > n_max) ? n_max : (SLM23_N_BND + n_init_hid);
  const int wpr = (n_max + 63) / 64;
  const int w32 = (n_max + 31) / 32;

  for (int i = tid; i < n_max; i += SLM23_GPU_THREADS) {
    s_alive[i]     = (i < n_init) ? uint8_t(1) : uint8_t(0);
    for (int k = 0; k < SLM23_U_DIM; ++k) s_u[i * SLM23_U_DIM + k] = 0.0f;
    s_h[i]         = 0.0f;
    s_hprev[i]     = 0.0f;
    s_elig[i]      = 0.0f;
    s_elig_post[i] = 0.0f;
    s_cadec[i]     = 0.45f;
    s_cur[i]       = 0.0f;
    s_rate[i]      = 0.0f;
    s_trophic[i]   = 0.0f;
    s_dend[i]      = 0.0f;
    uint64_t u_i   = slm23_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    s_uid[i]       = u_i;
    s_sens_rec[i]  = dna.is_sensory_recipient(i, u_i) ? uint8_t(1) : uint8_t(0);
    for (int w = 0; w < SLM23_GPU_WPR; ++w) s_s1_bits[i * SLM23_GPU_WPR + w] = 0ULL;
  }
  if (tid < SLM23_GPU_WPR) s_s1_row_nz[tid] = 0ULL;
  if (tid < SLM23_GPU_W32) {
    s_spk_w32[tid] = 0u;
    s_work_w32[tid] = 0u;
    s_post_w32[tid] = 0u;
  }
  __syncthreads();

  const size_t nn = size_t(n_max) * size_t(n_max);
  int8_t *W_T  = &d_W_T[size_t(job_id) * nn];
  float  *S1_T = &d_S1_T[size_t(job_id) * nn];
  int8_t *S2_T = &d_S2_T[size_t(job_id) * nn];

  // Coalesced parallel birth initialization (100% stride-1 across i = tid)
  for (int j = 0; j < n_max; ++j) {
    int8_t *wj  = &W_T[size_t(j) * n_max];
    float  *s1j = &S1_T[size_t(j) * n_max];
    int8_t *s2j = &S2_T[size_t(j) * n_max];
    bool j_alive = (s_alive[j] != 0);
    uint64_t uj = s_uid[j];
    for (int i = tid; i < n_max; i += SLM23_GPU_THREADS) {
      s1j[i] = 0.0f;
      if (j_alive && s_alive[i] && i != j) {
        bool sr = (s_sens_rec[i] != 0);
        wj[i]  = dna.birth_weight_q(i, j, s_uid[i], uj, sr);
        s2j[i] = dna.birth_s2_q(i, j, sr);
      } else {
        wj[i]  = int8_t(0);
        s2j[i] = int8_t(0);
      }
    }
  }

  if (tid == 0) {
    s_res = StreamLMRolloutResultV23{};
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
    s_prev_spoke_act  = -1;
    s_last_seen_win   = -1;
    s_curr_win_step   = 0;
    s_curr_win_failed = 0;
    s_curr_win_spoke  = 0;
    s_keep_alive      = 1;
    s_lat_sum           = 0.0f;
    s_lat_cnt           = 0;
    s_lat_2hop_sum      = 0.0f;
    s_lat_2hop_cnt      = 0;
    s_lat_3hop_sum      = 0.0f;
    s_lat_3hop_cnt      = 0;
    s_lat_2hop_late_sum = 0.0f;
    s_lat_2hop_late_cnt = 0;
    s_lat_3hop_late_sum = 0.0f;
    s_lat_3hop_late_cnt = 0;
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
    s_n_hid   = na - SLM23_N_BND;
  }
  __syncthreads();

  const uint8_t *u8_seq        = &u8_batch[size_t(b_id) * T];
  const float   *spk_seq       = &spk_batch[size_t(b_id) * T * 4];
  const int16_t *win_id_seq    = &win_id_batch[size_t(b_id) * T];
  const int16_t *win_start_seq = &win_start_batch[size_t(b_id) * max_wins];
  const int8_t  *win_tgt_seq   = &win_tgt_batch[size_t(b_id) * max_wins * SLM23_MAX_SEQ_LEN];
  const uint8_t *win_len_seq   = &win_len_batch[size_t(b_id) * max_wins];
  const int8_t  *win_trap_seq  = &win_trap_batch[size_t(b_id) * max_wins];
  const uint8_t *win_cat_seq   = &win_cat_batch[size_t(b_id) * max_wins];
  const int      num_wins      = int(num_wins_batch[b_id]);
  const int      n_tiles       = n_max / SLM23_TILE;

  for (int t = 0; t < T; ++t) {
    // ------------------------------------------------------------------------
    // Step 1A: Parallel h->h_prev, elig update, e_pre/e_elig_pre reduction,
    //          and warp-ballot bitmasks for active spikes & work rows!
    // ------------------------------------------------------------------------
    float loc_epre = 0.0f;
    float loc_eelig = 0.0f;
    for (int base = 0; base < n_max; base += SLM23_GPU_THREADS) {
      int i = base + tid;
      bool is_spk = false;
      bool is_work = false;
      if (i < n_max) {
        float hp = s_h[i];
        s_hprev[i] = hp;
        if (hp != 0.0f) {
          is_spk = true;
          loc_epre = __fmaf_rn(hp, hp, loc_epre);
        }
        float el = slm23_clamp(__fmaf_rn(s_cadec[i], s_elig[i], hp), 0.0f, 2.5f);
        if (el < 0.04f || !s_alive[i]) el = 0.0f;
        s_elig[i] = el;
        if (el != 0.0f) {
          loc_eelig = __fmaf_rn(el, el, loc_eelig);
        }
        bool has_s1 = ((s_s1_row_nz[i >> 6] >> (i & 63)) & 1ULL) != 0ULL;
        is_work = (s_alive[i] != 0) && (el != 0.0f || has_s1);
      }
      uint32_t spk_m  = __ballot_sync(0xFFFFFFFFu, is_spk);
      uint32_t work_m = __ballot_sync(0xFFFFFFFFu, is_work);
      if (lane == 0) {
        int w_idx = (base + tid) >> 5;
        if (w_idx < SLM23_GPU_W32) {
          s_spk_w32[w_idx]  = spk_m;
          s_work_w32[w_idx] = work_m;
        }
      }
    }
    loc_epre  = warp_reduce_sum_f(loc_epre);
    loc_eelig = warp_reduce_sum_f(loc_eelig);
    if (lane == 0) {
      s_wred_f0[wid_w] = loc_epre;
      s_wred_f1[wid_w] = loc_eelig;
    }

    // Parallel sensory boundary encode while reductions finish
    if (tid == 0) {
      int wid = int(win_id_seq[t]);
      if (wid != s_last_seen_win) {
        if (s_last_seen_win >= 0 && s_last_seen_win < num_wins) {
          uint8_t pcat = win_cat_seq[s_last_seen_win];
          int pL = int(win_len_seq[s_last_seen_win]);
          if (pcat == SLM23_WIN_UNKNOWN && !s_curr_win_spoke) {
            s_res.unknown_silent++;
          }
          if ((pcat == SLM23_WIN_KNOWN_1HOP || pcat == SLM23_WIN_POST_MUT) &&
              !s_curr_win_failed && s_curr_win_step == pL && pL > 0) {
            if (pL == 1) s_res.seq_l1_ok++;
            else if (pL == 2) s_res.seq_l2_ok++;
            else if (pL == 3) s_res.seq_l3_ok++;
          }
        }
        if (wid >= 0 && wid < num_wins) {
          s_curr_win_step   = 0;
          s_curr_win_failed = 0;
          s_curr_win_spoke  = 0;
          uint8_t cat = win_cat_seq[wid];
          int L = int(win_len_seq[wid]);
          if (cat == SLM23_WIN_KNOWN_1HOP)           s_res.known_1hop_tot++;
          else if (cat == SLM23_WIN_UNKNOWN)         s_res.unknown_tot++;
          else if (cat == SLM23_WIN_POST_MUT)        s_res.post_mut_tot++;
          else if (cat == SLM23_WIN_FLOW_2HOP)       s_res.flow_2hop_tot++;
          else if (cat == SLM23_WIN_FLOW_3HOP)       s_res.flow_3hop_tot++;
          else if (cat == SLM23_WIN_FLOW_2HOP_LATE)  s_res.flow_2hop_late_tot++;
          else if (cat == SLM23_WIN_FLOW_3HOP_LATE)  s_res.flow_3hop_late_tot++;
          else if (cat == SLM23_WIN_MULTI_TRUST)     s_res.trust_tot++;
          else if (cat == SLM23_WIN_NEW_SPEAKER)     s_res.new_spk_tot++;
          else if (cat == SLM23_WIN_SPOOF_ATTACK)    s_res.spoof_tot++;
          else if (cat == SLM23_WIN_COMP_2FAC)       s_res.comp_tot++;
          if (cat == SLM23_WIN_KNOWN_1HOP || cat == SLM23_WIN_POST_MUT) {
            if (L == 1) s_res.seq_l1_tot++;
            else if (L == 2) s_res.seq_l2_tot++;
            else if (L == 3) s_res.seq_l3_tot++;
          }
        }
        s_last_seen_win = wid;
      }

      uint8_t u8 = u8_seq[t];
      uint8_t u8_coch = (u8 == 0 && s_prev_spoke_act >= 0) ? slm23_action_byte_of_index(s_prev_spoke_act) : u8;
      slm23_encode_cochlea(u8_coch, s_x_ext);
      int act_in = slm23_action_index_of_byte(u8);
      for (int a = 0; a < SLM23_N_PHON; ++a) {
        s_x_ext[SLM23_OFF_PHON + a] = (act_in == a) ? 1.0f : 0.0f;
      }
      const float *sv = &spk_seq[size_t(t) * 4];
      for (int s = 0; s < SLM23_N_SPK; ++s) s_x_ext[SLM23_OFF_SPK + s] = sv[s];
      if (s_prev_spoke_act >= 0) {
        float ang = 0.7853981633974483f * float(s_prev_spoke_act);
        s_x_ext[SLM23_OFF_PROP + 0] = 0.35f;
        s_x_ext[SLM23_OFF_PROP + 1] = 0.35f * cosf(ang);
        s_x_ext[SLM23_OFF_PROP + 2] = 0.35f * sinf(ang);
      } else {
        s_x_ext[SLM23_OFF_PROP + 0] = 0.0f;
        s_x_ext[SLM23_OFF_PROP + 1] = 0.0f;
        s_x_ext[SLM23_OFF_PROP + 2] = 0.0f;
      }
      s_x_ext[SLM23_IDX_GLOT] = 0.0f;
      s_blood_dE = slm23_tanh(s_prev_dE * 0.1f);
      s_blood_E  = slm23_clamp((s_E - ecfg.E_init) / ecfg.E_init, -1.0f, 2.0f);
    }
    __syncthreads();

    if (tid == 0) {
      float e_pre = s_wred_f0[0] + s_wred_f0[1] + s_wred_f0[2] + s_wred_f0[3];
      float e_elig_pre = s_wred_f1[0] + s_wred_f1[1] + s_wred_f1[2] + s_wred_f1[3];
      s_e_pre        = e_pre;
      s_inv_rms      = 1.0f / sqrtf(e_pre + 1.0f);
      s_mup_dw_scale = 1.0f / sqrtf(e_elig_pre + 1.0f);

      int n_spk = 0, n_work = 0, sk_f = 0;
      for (int w = 0; w < w32; ++w) {
        uint32_t sm = s_spk_w32[w];
        if ((sm & 0xFFFFu) == 0u) sk_f++;
        if ((sm >> 16) == 0u)     sk_f++;
        while (sm) {
          int bit = __ffs(static_cast<int>(sm)) - 1;
          sm &= (sm - 1u);
          s_presyn_spk_idx[n_spk++] = (w << 5) + bit;
        }
        uint32_t wm = s_work_w32[w];
        while (wm) {
          int bit = __ffs(static_cast<int>(wm)) - 1;
          wm &= (wm - 1u);
          s_work_rows[n_work++] = (w << 5) + bit;
        }
      }
      s_n_spk          = n_spk;
      s_n_work         = n_work;
      s_skip_fwd_sum  += sk_f;
      s_tiles_tot_sum += n_tiles;
      s_plast_tot_sum += static_cast<long long>(s_n_awake) * static_cast<long long>(s_n_awake);
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // Step 2: Coalesced Fast AMPA Synaptic Current (128 threads, stride-1 i)
    // ------------------------------------------------------------------------
    const int n_awake_now = s_n_awake;
    const int n_spk_now   = s_n_spk;
    const float cur_scale = SLM23_Q_INV * s_inv_rms;
    for (int ai = tid; ai < n_awake_now; ai += SLM23_GPU_THREADS) {
      int i = s_active_idx[ai];
      float acc = 0.0f;
      for (int p = 0; p < n_spk_now; ++p) {
        int j = s_presyn_spk_idx[p];
        acc = __fmaf_rn(float(W_T[size_t(j) * n_max + i]), s_hprev[j], acc);
      }
      s_cur[i] = acc * cur_scale;
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // Step 3: Parallel Homogeneous Soma C_theta + Warp Reductions + PV+
    //         + Parallel Mitosis/Apoptosis Candidate Detection (0 serial scans!)
    // ------------------------------------------------------------------------
    const float g_inh_cur = s_g_inh;
    float loc_spk_sum = 0.0f;
    int   loc_hid_fire = 0;
    float loc_best_tr = 0.5f;
    uint64_t loc_best_uid = 0ULL;
    int   loc_best_p = -1;
    uint64_t loc_dorm_uid = 0ULL;
    int   loc_dorm_k = -1;
    for (int base = 0; base < n_max; base += SLM23_GPU_THREADS) {
      int i = base + tid;
      bool is_pe = false;
      bool is_apop = false;
      if (i < n_max) {
        bool is_cort = (i >= SLM23_N_BND);
        if (s_alive[i]) {
          float x_in = is_cort ? 0.0f : s_x_ext[i];
          float *u_vec = &s_u[i * SLM23_U_DIM];
          float leak[SLM23_U_DIM], drv[SLM23_U_DIM];
          float th, namp, rdec, tr, dn, cdec;
          dna.eval_vertex(u_vec, s_cur[i], x_in, s_hprev[i], s_rate[i], s_blood_dE, s_blood_E,
                          leak, drv, th, namp, rdec, tr, dn, cdec);
          float eps = slm23_hash_normal(s_uid[i], uint64_t(t) + 1ULL);
          float un = slm23_clamp(__fmaf_rn(1.0f - leak[0], u_vec[0], s_cur[i] + x_in + __fmaf_rn(namp, eps, drv[0])), -5.0f, 5.0f);
          u_vec[0] = un;
          #pragma unroll
          for (int k = 1; k < SLM23_U_DIM; ++k) {
            u_vec[k] = slm23_clamp(__fmaf_rn(1.0f - leak[k], u_vec[k], drv[k]), -5.0f, 5.0f);
          }
          float th_eff = is_cort ? (th + g_inh_cur) : th;
          float cort_gain = is_cort ? (1.0f + g_inh_cur) : 1.0f;
          float hn = (un > th_eff) ? slm23_tanh((un - th_eff) * cort_gain) : 0.0f;

          float th_ca   = th_eff * slm23_sig(-2.0f * dn);
          float post_ca = (un > th_ca) ? slm23_tanh(un - th_ca) : 0.0f;
          float ep = slm23_clamp(__fmaf_rn(cdec, s_elig_post[i], post_ca), 0.0f, 2.5f);
          if (ep < 0.16f) ep = 0.0f;

          float rate_new = __fmaf_rn(rdec, s_rate[i], (1.0f - rdec) * hn);
          s_h[i]         = hn;
          s_elig_post[i] = ep;
          s_cadec[i]     = cdec;
          s_rate[i]      = rate_new;
          s_trophic[i]   = tr;
          s_dend[i]      = dn;

          if (hn != 0.0f) {
            loc_spk_sum += fabsf(hn);
            if (is_cort) loc_hid_fire++;
          }
          is_pe = (ep != 0.0f && slm23_is_plastic_post(i));
          if (mitosis_on) {
            uint64_t ui = s_uid[i];
            if (tr > loc_best_tr || (tr == loc_best_tr && loc_best_p >= 0 && ui > loc_best_uid)) {
              loc_best_tr  = tr;
              loc_best_uid = ui;
              loc_best_p   = i;
            }
            if (uint64_t(t) >= 64ULL && is_cort && hn == 0.0f && rate_new < 1e-3f && tr < ecfg.apoptosis_th) {
              is_apop = true;
            }
          }
        } else if (mitosis_on && is_cort) {
          uint64_t ui = s_uid[i];
          if (loc_dorm_k < 0 || ui > loc_dorm_uid) {
            loc_dorm_uid = ui;
            loc_dorm_k   = i;
          }
        }
      }
      uint32_t pe_m   = __ballot_sync(0xFFFFFFFFu, is_pe);
      uint32_t apop_m = __ballot_sync(0xFFFFFFFFu, is_apop);
      if (lane == 0) {
        int w_idx = (base + tid) >> 5;
        if (w_idx < SLM23_GPU_W32) {
          s_post_w32[w_idx] = pe_m;
          s_apop_w32[w_idx] = apop_m;
        }
      }
    }
    loc_spk_sum  = warp_reduce_sum_f(loc_spk_sum);
    loc_hid_fire = warp_reduce_sum_i(loc_hid_fire);
    if (mitosis_on) {
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        float    otr = __shfl_down_sync(0xFFFFFFFFu, loc_best_tr, off);
        uint64_t ouk = __shfl_down_sync(0xFFFFFFFFu, loc_best_uid, off);
        int      obp = __shfl_down_sync(0xFFFFFFFFu, loc_best_p, off);
        if (obp >= 0 && (loc_best_p < 0 || otr > loc_best_tr || (otr == loc_best_tr && ouk > loc_best_uid))) {
          loc_best_tr  = otr;
          loc_best_uid = ouk;
          loc_best_p   = obp;
        }
        uint64_t odu = __shfl_down_sync(0xFFFFFFFFu, loc_dorm_uid, off);
        int      odk = __shfl_down_sync(0xFFFFFFFFu, loc_dorm_k, off);
        if (odk >= 0 && (loc_dorm_k < 0 || odu > loc_dorm_uid)) {
          loc_dorm_uid = odu;
          loc_dorm_k   = odk;
        }
      }
    }
    if (lane == 0) {
      s_wred_f0[wid_w]   = loc_spk_sum;
      s_wred_i0[wid_w]   = loc_hid_fire;
      s_wred_tr[wid_w]   = loc_best_tr;
      s_wred_buid[wid_w] = loc_best_uid;
      s_wred_bp[wid_w]   = loc_best_p;
      s_wred_duid[wid_w] = loc_dorm_uid;
      s_wred_dk[wid_w]   = loc_dorm_k;
    }
    __syncthreads();

    if (tid == 0) {
      float spk_sum = s_wred_f0[0] + s_wred_f0[1] + s_wred_f0[2] + s_wred_f0[3];
      int hid_fire  = s_wred_i0[0] + s_wred_i0[1] + s_wred_i0[2] + s_wred_i0[3];
      int np = 0;
      for (int w = 0; w < w32; ++w) {
        uint32_t pm = s_post_w32[w];
        while (pm) {
          int bit = __ffs(static_cast<int>(pm)) - 1;
          pm &= (pm - 1u);
          s_post_elig_idx[np++] = (w << 5) + bit;
        }
      }
      if (s_e_pre > 0.0f) {
        float pv_k_star = float(SLM23_TILE) * expf(slm23_clamp(dna.pv_p[0], -4.0f, 4.0f));
        float pv_eta    = 0.12f * slm23_sig(dna.pv_p[1]);
        float dg_inh = slm23_clamp(pv_eta * logf((float(hid_fire) + 0.25f * pv_k_star) / (1.25f * pv_k_star)), -0.02f, 0.35f);
        s_g_inh = slm23_clamp(s_g_inh + dg_inh, 0.0f, 8.0f);
      }
      s_n_elig_post   = np;
      s_spike_sum     = spk_sum;
      s_hid_fire_sum += hid_fire;
      s_edges_eval_tick = 0;
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // Step 4: 2D COALESCED i = tid PLASTICITY (0 inner __syncthreads, stride-1!)
    // ------------------------------------------------------------------------
    const int n_elig_post_now = s_n_elig_post;
    const int n_work_now      = s_n_work;
    if (plasticity_on && n_work_now > 0) {
      const float dw_scale = s_mup_dw_scale;
      int loc_eval = 0;
      for (int r = 0; r < n_work_now; ++r) {
        int j = s_work_rows[r];
        float ej = s_elig[j];
        float hp = s_hprev[j];
        bool has_s1 = ((s_s1_row_nz[j >> 6] >> (j & 63)) & 1ULL) != 0ULL;
        int8_t *wj  = &W_T[size_t(j) * n_max];
        float  *s1j = &S1_T[size_t(j) * n_max];
        int8_t *s2j = &S2_T[size_t(j) * n_max];
        uint64_t *rb = &s_s1_bits[j * SLM23_GPU_WPR];

        if (!has_s1) {
          // Fast sparse coact-only pass across n_elig_post_now (typically 1..20 edges!)
          for (int qi = tid; qi < n_elig_post_now; qi += SLM23_GPU_THREADS) {
            int i = s_post_elig_idx[qi];
            if (i == j) continue;
            float w_old  = slm23_dequant_int8(wj[i]);
            float s1_old = s1j[i];
            float s2_old = slm23_dequant_int8(s2j[i]);
            float dw, ds1, ds2;
            dna.eval_edge(hp, ej, s_h[i], s_elig_post[i], s_u[i * SLM23_U_DIM], s_cur[i], s_dend[i],
                          w_old, s1_old, s2_old, s_blood_dE, dw, ds1, ds2);
            wj[i]  = slm23_quant_int8(w_old + dw_scale * dw);
            float s1_raw = slm23_clamp(__fmaf_rn(0.965f, s1_old, ds1), -4.0f, 4.0f);
            float s1_new = (fabsf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
            s1j[i] = s1_new;
            s2j[i] = slm23_quant_int8(s2_old + ds2);
            if (s1_new != 0.0f) {
              atomicOr(reinterpret_cast<unsigned long long*>(&rb[i >> 6]), 1ULL << (i & 63));
            }
            loc_eval++;
          }
        } else {
          // Coalesced stride-1 pass over all postsynaptic i with warp __ballot_sync bitset update
          uint32_t *rb32 = reinterpret_cast<uint32_t*>(rb);
          for (int base = 0; base < n_max; base += SLM23_GPU_THREADS) {
            int i = base + tid;
            bool do_edge = false;
            if (i < n_max && i != j && s_alive[i] && slm23_is_plastic_post(i)) {
              bool coact  = (ej != 0.0f && s_elig_post[i] != 0.0f);
              bool tagged = (((rb[i >> 6] >> (i & 63)) & 1ULL) != 0ULL);
              do_edge = (coact || tagged);
            }
            bool s1_nz = false;
            if (__any_sync(0xFFFFFFFFu, do_edge)) {
              if (do_edge) {
                float w_old  = slm23_dequant_int8(wj[i]);
                float s1_old = s1j[i];
                float s2_old = slm23_dequant_int8(s2j[i]);
                float dw, ds1, ds2;
                dna.eval_edge(hp, ej, s_h[i], s_elig_post[i], s_u[i * SLM23_U_DIM], s_cur[i], s_dend[i],
                              w_old, s1_old, s2_old, s_blood_dE, dw, ds1, ds2);
                wj[i]  = slm23_quant_int8(w_old + dw_scale * dw);
                float s1_raw = slm23_clamp(__fmaf_rn(0.965f, s1_old, ds1), -4.0f, 4.0f);
                float s1_new = (fabsf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
                s1j[i] = s1_new;
                s2j[i] = slm23_quant_int8(s2_old + ds2);
                s1_nz = (s1_new != 0.0f);
                loc_eval++;
              }
              uint32_t nz_half = __ballot_sync(0xFFFFFFFFu, s1_nz);
              if (lane == 0) {
                int w32_idx = (base + tid) >> 5;
                if (w32_idx < SLM23_GPU_W32) rb32[w32_idx] = nz_half;
              }
            }
          }
        }
      }
      loc_eval = warp_reduce_sum_i(loc_eval);
      if (lane == 0) s_wred_i0[wid_w] = loc_eval;
      __syncthreads();

      // Parallel 1-cycle rebuild of s_s1_row_nz across all 128 threads via warp ballot!
      uint32_t *row_nz32 = reinterpret_cast<uint32_t*>(s_s1_row_nz);
      for (int base = 0; base < n_max; base += SLM23_GPU_THREADS) {
        int j = base + tid;
        bool any_s1 = false;
        if (j < n_max) {
          uint64_t acc = 0ULL;
          const uint64_t *rb = &s_s1_bits[j * SLM23_GPU_WPR];
          for (int w = 0; w < wpr; ++w) acc |= rb[w];
          any_s1 = (acc != 0ULL);
        }
        uint32_t rm = __ballot_sync(0xFFFFFFFFu, any_s1);
        if (lane == 0) {
          int w32_idx = (base + tid) >> 5;
          if (w32_idx < SLM23_GPU_W32) row_nz32[w32_idx] = rm;
        }
      }
      if (tid == 0) {
        int tot_ev = s_wred_i0[0] + s_wred_i0[1] + s_wred_i0[2] + s_wred_i0[3];
        s_edges_eval_tick = tot_ev;
        s_plast_eval_sum += tot_ev;
      }
      __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Step 5: Parallel 128-Thread Mitosis/Apoptosis + Vocal Readout & Energy Ledger
    //         (ZERO serial n_max / s_n_awake scans inside tid == 0!)
    // ------------------------------------------------------------------------
    if (tid == 0) {
      s_do_mitosis = 0;
      s_any_apop   = 0;
      s_list_dirty = 0;
      s_mit_paid   = 0.0f;
      s_best_p     = -1;
      s_dorm_k     = -1;
      if (mitosis_on) {
        float best_tr = 0.5f;
        uint64_t best_uid = 0ULL;
        int best_p = -1;
        uint64_t dorm_uid = 0ULL;
        int dorm_k = -1;
        for (int w = 0; w < SLM23_GPU_WARPS; ++w) {
          int bp = s_wred_bp[w];
          if (bp >= 0 && (best_p < 0 || s_wred_tr[w] > best_tr || (s_wred_tr[w] == best_tr && s_wred_buid[w] > best_uid))) {
            best_tr  = s_wred_tr[w];
            best_uid = s_wred_buid[w];
            best_p   = bp;
          }
          int dk = s_wred_dk[w];
          if (dk >= 0 && (dorm_k < 0 || s_wred_duid[w] > dorm_uid)) {
            dorm_uid = s_wred_duid[w];
            dorm_k   = dk;
          }
        }
        const int pool_cap = (n_max - SLM23_N_BND > 16) ? (n_max - SLM23_N_BND) : 16;
        const float eff_mit_cost = ecfg.mitosis_cost / float(pool_cap);
        if (best_p >= 0 && dorm_k >= 0 && s_E >= eff_mit_cost) {
          s_best_p     = best_p;
          s_dorm_k     = dorm_k;
          s_do_mitosis = 1;
          s_mit_paid   = eff_mit_cost;
          s_list_dirty = 1;
          s_alive[dorm_k] = uint8_t(1);
          for (int k = 0; k < SLM23_U_DIM; ++k) s_u[dorm_k * SLM23_U_DIM + k] = 0.0f;
          s_h[dorm_k] = s_hprev[dorm_k] = s_elig[dorm_k] = s_elig_post[dorm_k] = s_cur[dorm_k] = 0.0f;
          s_cadec[dorm_k] = 0.45f;
          s_rate[dorm_k] = s_trophic[dorm_k] = s_dend[dorm_k] = 0.0f;
          s_uid[dorm_k] = slm23_mix64(s_uid[best_p] ^ ((uint64_t(t) + 1ULL) * 0x9e3779b97f4a7c15ULL));
          bool dk_sr = dna.is_sensory_recipient(dorm_k, s_uid[dorm_k]);
          s_sens_rec[dorm_k] = dk_sr ? uint8_t(1) : uint8_t(0);
          for (int w = 0; w < SLM23_GPU_WPR; ++w) s_s1_bits[dorm_k * SLM23_GPU_WPR + w] = 0ULL;
          s_s1_row_nz[dorm_k >> 6] &= ~(1ULL << (dorm_k & 63));
          s_res.mitosis_total++;
          s_n_hid++;
        }
        if (uint64_t(t) >= 64ULL) {
          uint32_t any_am = 0u;
          for (int w = 0; w < w32; ++w) any_am |= s_apop_w32[w];
          if (any_am != 0u) {
            s_any_apop   = 1;
            s_list_dirty = 1;
          }
        }
      }
    }
    __syncthreads();

    if (s_do_mitosis) {
      const int dorm_k = s_dorm_k;
      const int best_p = s_best_p;
      const bool dk_sr = (s_sens_rec[dorm_k] != 0);
      const uint64_t u_dk = s_uid[dorm_k];
      for (int m = tid; m < n_max; m += SLM23_GPU_THREADS) {
        W_T[size_t(dorm_k) * n_max + m]  = int8_t(0);
        S1_T[size_t(dorm_k) * n_max + m] = 0.0f;
        S2_T[size_t(dorm_k) * n_max + m] = int8_t(0);
        S1_T[size_t(m) * n_max + dorm_k] = 0.0f;
        S2_T[size_t(m) * n_max + dorm_k] = dna.birth_s2_q(dorm_k, m, dk_sr);
        if (s_alive[m] && m != dorm_k) {
          if (slm23_is_sensory_pre(m) && !dk_sr) {
            W_T[size_t(m) * n_max + dorm_k] = int8_t(0);
          } else {
            float jit = (slm23_is_sensory_pre(m) && dk_sr) ? (0.15f * slm23_hash_normal(u_dk, s_uid[m])) : 0.0f;
            float w_par = slm23_dequant_int8(W_T[size_t(m) * n_max + best_p]);
            W_T[size_t(m) * n_max + dorm_k] = slm23_quant_int8(0.5f * w_par + jit);
          }
        } else {
          W_T[size_t(m) * n_max + dorm_k] = int8_t(0);
        }
      }
      __syncthreads();
    }

    if (s_any_apop) {
      const int dorm_k = s_dorm_k;
      for (int w = 0; w < w32; ++w) {
        uint32_t am = s_apop_w32[w];
        while (am) {
          int bit = __ffs(static_cast<int>(am)) - 1;
          am &= (am - 1u);
          int i = (w << 5) + bit;
          if (i < SLM23_N_BND || i == dorm_k) continue;
          if (tid == 0) {
            s_alive[i] = uint8_t(0);
            for (int k = 0; k < SLM23_U_DIM; ++k) s_u[i * SLM23_U_DIM + k] = 0.0f;
            s_h[i] = s_hprev[i] = s_elig[i] = s_elig_post[i] = s_cur[i] = s_rate[i] = s_trophic[i] = s_dend[i] = 0.0f;
            for (int ww = 0; ww < SLM23_GPU_WPR; ++ww) s_s1_bits[i * SLM23_GPU_WPR + ww] = 0ULL;
            s_s1_row_nz[i >> 6] &= ~(1ULL << (i & 63));
            s_res.apoptosis_total++;
            s_n_hid--;
          }
          const int iw = i >> 6;
          const uint64_t imask = ~(1ULL << (i & 63));
          for (int m = tid; m < n_max; m += SLM23_GPU_THREADS) {
            W_T[size_t(i) * n_max + m]  = int8_t(0); W_T[size_t(m) * n_max + i]  = int8_t(0);
            S1_T[size_t(i) * n_max + m] = 0.0f;      S1_T[size_t(m) * n_max + i] = 0.0f;
            S2_T[size_t(i) * n_max + m] = int8_t(0); S2_T[size_t(m) * n_max + i] = int8_t(0);
            if (s_s1_bits[m * SLM23_GPU_WPR + iw] & ~imask) {
              s_s1_bits[m * SLM23_GPU_WPR + iw] &= imask;
            }
          }
          __syncthreads();
        }
      }
      // Parallel rebuild of s_s1_row_nz after apoptosis
      uint32_t *row_nz32 = reinterpret_cast<uint32_t*>(s_s1_row_nz);
      for (int base = 0; base < n_max; base += SLM23_GPU_THREADS) {
        int j = base + tid;
        bool any_s1 = false;
        if (j < n_max) {
          uint64_t acc = 0ULL;
          const uint64_t *rb = &s_s1_bits[j * SLM23_GPU_WPR];
          for (int ww = 0; ww < wpr; ++ww) acc |= rb[ww];
          any_s1 = (acc != 0ULL);
        }
        uint32_t rm = __ballot_sync(0xFFFFFFFFu, any_s1);
        if (lane == 0) {
          int w32_idx = (base + tid) >> 5;
          if (w32_idx < SLM23_GPU_W32) row_nz32[w32_idx] = rm;
        }
      }
      __syncthreads();
    }

    if (s_list_dirty) {
      for (int base = 0; base < n_max; base += SLM23_GPU_THREADS) {
        int i = base + tid;
        bool al = (i < n_max && s_alive[i] != 0);
        uint32_t am = __ballot_sync(0xFFFFFFFFu, al);
        if (lane == 0) {
          int w_idx = (base + tid) >> 5;
          if (w_idx < SLM23_GPU_W32) s_alive_w32[w_idx] = am;
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      if (s_list_dirty) {
        int na = 0;
        for (int w = 0; w < w32; ++w) {
          uint32_t am = s_alive_w32[w];
          while (am) {
            int bit = __ffs(static_cast<int>(am)) - 1;
            am &= (am - 1u);
            s_active_idx[na++] = (w << 5) + bit;
          }
        }
        s_n_awake = na;
      }
      const int n_hid = s_n_hid;
      const float spike_sum = s_spike_sum;
      const float mit_paid  = s_mit_paid;

      const float hid_frac   = float(n_hid) / float((n_max - SLM23_N_BND) > 0 ? (n_max - SLM23_N_BND) : 1);
      const float mean_spk   = spike_sum / float(s_n_awake > 0 ? s_n_awake : 1);
      const float fire_frac  = float(s_n_spk) / float(s_n_awake > 0 ? s_n_awake : 1);
      const float plast_load = float(s_edges_eval_tick) / float(s_n_awake > 0 ? s_n_awake : 1);
      const float step_atp   = ecfg.c_hid_maint * hid_frac
                             + ecfg.c_spike_atp * mean_spk
                             + ecfg.c_vesicle_atp * fire_frac
                             + ecfg.c_plast_atp * plast_load
                             + mit_paid;

      float glot_gain = 1.0f + s_h[SLM23_IDX_GLOT];
      int   pred_act  = 0;
      float best_voc  = s_cur[SLM23_OFF_PHON] * glot_gain;
      for (int a = 1; a < SLM23_N_PHON; ++a) {
        float va = s_cur[SLM23_OFF_PHON + a] * glot_gain;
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
          int L = int(win_len_seq[wid]);
          uint8_t cat = win_cat_seq[wid];
          if (!s_curr_win_spoke) {
            s_curr_win_spoke = 1;
            int lat = t - int(win_start_seq[wid]);
            s_lat_sum += float(lat);
            s_lat_cnt += 1;
            if (cat == SLM23_WIN_FLOW_2HOP) {
              s_lat_2hop_sum += float(lat);
              s_lat_2hop_cnt += 1;
            } else if (cat == SLM23_WIN_FLOW_3HOP) {
              s_lat_3hop_sum += float(lat);
              s_lat_3hop_cnt += 1;
            } else if (cat == SLM23_WIN_FLOW_2HOP_LATE) {
              s_lat_2hop_late_sum += float(lat);
              s_lat_2hop_late_cnt += 1;
            } else if (cat == SLM23_WIN_FLOW_3HOP_LATE) {
              s_lat_3hop_late_sum += float(lat);
              s_lat_3hop_late_cnt += 1;
            }
          }
          if (s_curr_win_failed || s_curr_win_step >= L) {
            if (L == 0 && !s_curr_win_failed) {
              R_loss = ecfg.E_toxin;
              s_curr_win_failed = 1;
            } else {
              R_loss = float(extra_babble_loss_v23(ecfg, L));
              s_curr_win_failed = 1;
            }
          } else {
            int tgt = int(win_tgt_seq[wid * SLM23_MAX_SEQ_LEN + s_curr_win_step]);
            if (tgt >= 0 && pred_act == tgt) {
              s_curr_win_step++;
              if (s_curr_win_step == L) {
                float e_win = float(food_for_window_cat_v23(ecfg, cat));
                R_gain = float(seq_terminal_food_v23(Real(e_win), L));
                if (cat == SLM23_WIN_KNOWN_1HOP)           s_res.known_1hop_ok++;
                else if (cat == SLM23_WIN_POST_MUT)        s_res.post_mut_ok++;
                else if (cat == SLM23_WIN_FLOW_2HOP)       s_res.flow_2hop_ok++;
                else if (cat == SLM23_WIN_FLOW_3HOP)       s_res.flow_3hop_ok++;
                else if (cat == SLM23_WIN_FLOW_2HOP_LATE)  s_res.flow_2hop_late_ok++;
                else if (cat == SLM23_WIN_FLOW_3HOP_LATE)  s_res.flow_3hop_late_ok++;
                else if (cat == SLM23_WIN_MULTI_TRUST)     s_res.trust_ok++;
                else if (cat == SLM23_WIN_NEW_SPEAKER)     s_res.new_spk_ok++;
                else if (cat == SLM23_WIN_SPOOF_ATTACK)    s_res.spoof_ok++;
                else if (cat == SLM23_WIN_COMP_2FAC)       s_res.comp_ok++;
              }
            } else {
              R_loss = float(miss_effort_loss_v23(ecfg, cat, L));
              int trap = int(win_trap_seq[wid]);
              if (s_curr_win_step == 0 && trap >= 0 && pred_act == trap) {
                if (cat == SLM23_WIN_POST_MUT)          s_res.post_mut_stale++;
                else if (cat == SLM23_WIN_MULTI_TRUST)  s_res.trust_liar_trap++;
                else if (cat == SLM23_WIN_SPOOF_ATTACK) s_res.spoof_trapped++;
              }
              s_curr_win_failed = 1;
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

  // Parallel coalesced post-rollout weight_l1_delta & w127 reduction (128 threads)
  float loc_wl1 = 0.0f;
  int loc_w127 = 0, loc_s2_127 = 0;
  for (int j = 0; j < n_max; ++j) {
    uint64_t exp_uj = slm23_mix64(bseed ^ (uint64_t(j + 1) * 0x9e3779b97f4a7c15ULL));
    bool j_orig = (j < n_init && s_uid[j] == exp_uj);
    const int8_t *wj  = &W_T[size_t(j) * n_max];
    const int8_t *s2j = &S2_T[size_t(j) * n_max];
    for (int i = tid; i < n_max; i += SLM23_GPU_THREADS) {
      int8_t w0q = int8_t(0);
      if (j_orig && i != j && i < n_init && i >= SLM23_N_BND) {
        uint64_t exp_ui = slm23_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
        if (s_uid[i] == exp_ui) w0q = dna.birth_weight_q(i, j, exp_ui, exp_uj, s_sens_rec[i] != 0);
      }
      int dq = int(wj[i]) - int(w0q);
      if (dq < 0) dq = -dq;
      loc_wl1 += float(dq) * (4.0f / 127.0f);
      if (wj[i] == SLM23_Q_MAX || wj[i] == -SLM23_Q_MAX) loc_w127++;
      if (s2j[i] == SLM23_Q_MAX || s2j[i] == -SLM23_Q_MAX) loc_s2_127++;
    }
  }
  loc_wl1    = warp_reduce_sum_f(loc_wl1);
  loc_w127   = warp_reduce_sum_i(loc_w127);
  loc_s2_127 = warp_reduce_sum_i(loc_s2_127);
  if (lane == 0) {
    s_wred_f0[wid_w] = loc_wl1;
    s_wred_i0[wid_w] = loc_w127;
    s_wred_i1[wid_w] = loc_s2_127;
  }
  __syncthreads();

  if (tid == 0) {
    if (s_last_seen_win >= 0 && s_last_seen_win < num_wins) {
      uint8_t pcat = win_cat_seq[s_last_seen_win];
      int pL = int(win_len_seq[s_last_seen_win]);
      if (pcat == SLM23_WIN_UNKNOWN && !s_curr_win_spoke) {
        s_res.unknown_silent++;
      }
      if ((pcat == SLM23_WIN_KNOWN_1HOP || pcat == SLM23_WIN_POST_MUT) &&
          !s_curr_win_failed && s_curr_win_step == pL && pL > 0) {
        if (pL == 1) s_res.seq_l1_ok++;
        else if (pL == 2) s_res.seq_l2_ok++;
        else if (pL == 3) s_res.seq_l3_ok++;
      }
    }
    int cort_alive = 0, cort_deep = 0;
    for (int i = SLM23_N_BND; i < n_max; ++i) {
      if (s_alive[i]) {
        cort_alive++;
        if (!s_sens_rec[i]) cort_deep++;
      }
    }
    float w_l1 = s_wred_f0[0] + s_wred_f0[1] + s_wred_f0[2] + s_wred_f0[3];
    long long w127_tot   = static_cast<long long>(s_wred_i0[0] + s_wred_i0[1] + s_wred_i0[2] + s_wred_i0[3]);
    long long s2_127_tot = static_cast<long long>(s_wred_i1[0] + s_wred_i1[1] + s_wred_i1[2] + s_wred_i1[3]);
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
    s_res.mean_2hop_late_latency = (s_lat_2hop_late_cnt > 0) ? (s_lat_2hop_late_sum / float(s_lat_2hop_late_cnt)) : 0.0f;
    s_res.mean_3hop_late_latency = (s_lat_3hop_late_cnt > 0) ? (s_lat_3hop_late_sum / float(s_lat_3hop_late_cnt)) : 0.0f;
    s_res.tile_skip_fwd_ratio    = (s_tiles_tot_sum > 0) ? float(double(s_skip_fwd_sum) / double(s_tiles_tot_sum)) : 0.0f;
    s_res.tile_skip_plast_ratio  = (s_plast_tot_sum > 0) ? float(1.0 - double(s_plast_eval_sum) / double(s_plast_tot_sum)) : 1.0f;
    s_res.mean_active_hid        = (s_res.ticks_alive > 0) ? float(double(s_hid_fire_sum) / double(s_res.ticks_alive)) : 0.0f;
    s_res.g_inh_final            = s_g_inh;
    s_res.w127_frac              = float(double(w127_tot) / nn_tot);
    s_res.s2_127_frac            = float(double(s2_127_tot) / nn_tot);
    s_res.deep_interior_frac     = (cort_alive > 0) ? float(double(cort_deep) / double(cort_alive)) : 0.0f;
    s_res.fitness                = float(double(s_cum_net_E) + 25.0 * double(s_res.repro_count) + 0.005 * double(s_res.ticks_alive));
    out_res[job_id] = s_res;
  }
}

// ============================================================================
// Multi-Scale N <= 1,024 Coalesced 128-Thread Kernel (~31.5 KB static smem,
// L2-resident per-job global u / uid / cadec / rate / dend / s1_bits arena)
// ============================================================================
__global__ __launch_bounds__(SLM23_GPU_THREADS, 2)
void eval_streamlm_v23_kernel_1k(
    const float *__restrict__ pop_dna,
    int pop, int B, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int stage, float ramp, uint64_t base_seed,
    int T, int max_wins,
    const uint8_t *__restrict__ u8_batch,
    const float   *__restrict__ spk_batch,
    const int16_t *__restrict__ win_id_batch,
    const int16_t *__restrict__ win_start_batch,
    const int8_t  *__restrict__ win_tgt_batch,
    const uint8_t *__restrict__ win_len_batch,
    const int8_t  *__restrict__ win_trap_batch,
    const uint8_t *__restrict__ win_cat_batch,
    const int32_t *__restrict__ num_wins_batch,
    int plasticity_on, int mitosis_on,
    int8_t   *__restrict__ d_W_T,
    float    *__restrict__ d_S1_T,
    int8_t   *__restrict__ d_S2_T,
    float    *__restrict__ d_u_all,
    uint64_t *__restrict__ d_uid_all,
    float    *__restrict__ d_cadec_all,
    float    *__restrict__ d_rate_all,
    float    *__restrict__ d_dend_all,
    uint64_t *__restrict__ d_s1_bits_all,
    StreamLMRolloutResultV23 *__restrict__ out_res)
{
  const int job_id = blockIdx.x;
  const int total_jobs = pop * B;
  if (job_id >= total_jobs) return;

  const int cand_id = job_id / B;
  const int b_id    = job_id % B;
  const int tid     = threadIdx.x;
  const int lane    = tid & 31;
  const int wid_w   = tid >> 5;

  extern __shared__ float s_dna_buf[];

  __shared__ float    s_x_ext[SLM23_N_BND];
  __shared__ float    s_h[SLM23_GPU_MAX_NODES_1K];
  __shared__ float    s_hprev[SLM23_GPU_MAX_NODES_1K];
  __shared__ float    s_elig[SLM23_GPU_MAX_NODES_1K];
  __shared__ float    s_elig_post[SLM23_GPU_MAX_NODES_1K];
  __shared__ float    s_cur[SLM23_GPU_MAX_NODES_1K];
  __shared__ int16_t  s_active_idx[SLM23_GPU_MAX_NODES_1K];
  __shared__ int16_t  s_presyn_spk_idx[SLM23_GPU_MAX_NODES_1K];
  __shared__ int16_t  s_post_elig_idx[SLM23_GPU_MAX_NODES_1K];
  __shared__ int16_t  s_work_rows[SLM23_GPU_MAX_NODES_1K];
  __shared__ uint8_t  s_alive[SLM23_GPU_MAX_NODES_1K];
  __shared__ uint8_t  s_sens_rec[SLM23_GPU_MAX_NODES_1K];
  __shared__ uint64_t s_s1_row_nz[SLM23_GPU_WPR_1K];

  __shared__ uint32_t s_spk_w32[SLM23_GPU_W32_1K];
  __shared__ uint32_t s_work_w32[SLM23_GPU_W32_1K];
  __shared__ uint32_t s_post_w32[SLM23_GPU_W32_1K];
  __shared__ uint32_t s_apop_w32[SLM23_GPU_W32_1K];
  __shared__ uint32_t s_alive_w32[SLM23_GPU_W32_1K];
  __shared__ float    s_wred_f0[SLM23_GPU_WARPS];
  __shared__ float    s_wred_f1[SLM23_GPU_WARPS];
  __shared__ int      s_wred_i0[SLM23_GPU_WARPS];
  __shared__ int      s_wred_i1[SLM23_GPU_WARPS];
  __shared__ float    s_wred_tr[SLM23_GPU_WARPS];
  __shared__ uint64_t s_wred_buid[SLM23_GPU_WARPS];
  __shared__ int      s_wred_bp[SLM23_GPU_WARPS];
  __shared__ uint64_t s_wred_duid[SLM23_GPU_WARPS];
  __shared__ int      s_wred_dk[SLM23_GPU_WARPS];

  __shared__ StreamLMRolloutResultV23 s_res;
  __shared__ float    s_E, s_cum_net_E, s_exported_E, s_prev_dE;
  __shared__ float    s_food_gain, s_toxin_loss, s_basal_drain, s_brain_atp, s_speak_atp, s_max_bal_err;
  __shared__ float    s_e_pre, s_inv_rms, s_mup_dw_scale, s_blood_dE, s_blood_E;
  __shared__ float    s_g_inh, s_spike_sum, s_mit_paid;
  __shared__ int      s_n_awake, s_n_hid, s_n_spk, s_n_elig_post, s_n_work, s_edges_eval_tick;
  __shared__ int      s_best_p, s_dorm_k, s_do_mitosis, s_any_apop, s_list_dirty;
  __shared__ int      s_prev_spoke_act, s_last_seen_win, s_curr_win_step, s_curr_win_failed;
  __shared__ int      s_curr_win_spoke, s_keep_alive;
  __shared__ float    s_lat_sum, s_lat_2hop_sum, s_lat_3hop_sum, s_lat_2hop_late_sum, s_lat_3hop_late_sum;
  __shared__ int      s_lat_cnt, s_lat_2hop_cnt, s_lat_3hop_cnt, s_lat_2hop_late_cnt, s_lat_3hop_late_cnt;
  __shared__ long long s_skip_fwd_sum, s_tiles_tot_sum, s_plast_eval_sum, s_plast_tot_sum, s_hid_fire_sum;

  float    *g_u       = &d_u_all[size_t(job_id) * size_t(n_max) * SLM23_U_DIM];
  uint64_t *g_uid     = &d_uid_all[size_t(job_id) * size_t(n_max)];
  float    *g_cadec   = &d_cadec_all[size_t(job_id) * size_t(n_max)];
  float    *g_rate    = &d_rate_all[size_t(job_id) * size_t(n_max)];
  float    *g_dend    = &d_dend_all[size_t(job_id) * size_t(n_max)];
  uint64_t *g_s1_bits = &d_s1_bits_all[size_t(job_id) * size_t(n_max) * SLM23_GPU_WPR_1K];

  const float *src_dna = &pop_dna[size_t(cand_id) * dna_floats];
  for (int i = tid; i < dna_floats; i += SLM23_GPU_THREADS) {
    s_dna_buf[i] = src_dna[i];
  }
  __syncthreads();

  const int n_cw1 = hc * SLM23_C_IN;
  const int n_cw2 = SLM23_C_OUT * hc;
  const int n_lw1 = hl * SLM23_L_IN;
  const int n_lw2 = SLM23_L_OUT * hl;
  GpuDnaViewV23 dna;
  dna.H_c   = hc;
  dna.H_l   = hl;
  dna.c_w1  = s_dna_buf;
  dna.c_w2  = dna.c_w1 + n_cw1;
  dna.l_w1  = dna.c_w2 + n_cw2;
  dna.l_w2  = dna.l_w1 + n_lw1;
  dna.pv_p  = dna.l_w2 + n_lw2;
  dna.dev_p = dna.pv_p + 2;

  const StreamLMEnergyConfigV23 ecfg = stage_energy_config_v23(stage, ramp);
  const uint64_t life_seed = slm23_stream_seed(base_seed, b_id);
  const uint64_t bseed     = life_seed ? life_seed : 0x123456789abcdef1ULL;
  const int n_init = (SLM23_N_BND + n_init_hid > n_max) ? n_max : (SLM23_N_BND + n_init_hid);
  const int wpr = (n_max + 63) / 64;
  const int w32 = (n_max + 31) / 32;

  for (int i = tid; i < n_max; i += SLM23_GPU_THREADS) {
    s_alive[i]     = (i < n_init) ? uint8_t(1) : uint8_t(0);
    for (int k = 0; k < SLM23_U_DIM; ++k) g_u[i * SLM23_U_DIM + k] = 0.0f;
    s_h[i]         = 0.0f;
    s_hprev[i]     = 0.0f;
    s_elig[i]      = 0.0f;
    s_elig_post[i] = 0.0f;
    g_cadec[i]     = 0.45f;
    s_cur[i]       = 0.0f;
    g_rate[i]      = 0.0f;
    g_dend[i]      = 0.0f;
    uint64_t u_i   = slm23_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    g_uid[i]       = u_i;
    s_sens_rec[i]  = dna.is_sensory_recipient(i, u_i) ? uint8_t(1) : uint8_t(0);
    for (int w = 0; w < SLM23_GPU_WPR_1K; ++w) g_s1_bits[size_t(i) * SLM23_GPU_WPR_1K + w] = 0ULL;
  }
  if (tid < SLM23_GPU_WPR_1K) s_s1_row_nz[tid] = 0ULL;
  if (tid < SLM23_GPU_W32_1K) {
    s_spk_w32[tid] = 0u;
    s_work_w32[tid] = 0u;
    s_post_w32[tid] = 0u;
  }
  __syncthreads();

  const size_t nn = size_t(n_max) * size_t(n_max);
  int8_t *W_T  = &d_W_T[size_t(job_id) * nn];
  float  *S1_T = &d_S1_T[size_t(job_id) * nn];
  int8_t *S2_T = &d_S2_T[size_t(job_id) * nn];

  for (int j = 0; j < n_max; ++j) {
    int8_t *wj  = &W_T[size_t(j) * n_max];
    float  *s1j = &S1_T[size_t(j) * n_max];
    int8_t *s2j = &S2_T[size_t(j) * n_max];
    bool j_alive = (s_alive[j] != 0);
    uint64_t uj = g_uid[j];
    for (int i = tid; i < n_max; i += SLM23_GPU_THREADS) {
      s1j[i] = 0.0f;
      if (j_alive && s_alive[i] && i != j) {
        bool sr = (s_sens_rec[i] != 0);
        wj[i]  = dna.birth_weight_q(i, j, g_uid[i], uj, sr);
        s2j[i] = dna.birth_s2_q(i, j, sr);
      } else {
        wj[i]  = int8_t(0);
        s2j[i] = int8_t(0);
      }
    }
  }

  if (tid == 0) {
    s_res = StreamLMRolloutResultV23{};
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
    s_prev_spoke_act  = -1;
    s_last_seen_win   = -1;
    s_curr_win_step   = 0;
    s_curr_win_failed = 0;
    s_curr_win_spoke  = 0;
    s_keep_alive      = 1;
    s_lat_sum           = 0.0f;
    s_lat_cnt           = 0;
    s_lat_2hop_sum      = 0.0f;
    s_lat_2hop_cnt      = 0;
    s_lat_3hop_sum      = 0.0f;
    s_lat_3hop_cnt      = 0;
    s_lat_2hop_late_sum = 0.0f;
    s_lat_2hop_late_cnt = 0;
    s_lat_3hop_late_sum = 0.0f;
    s_lat_3hop_late_cnt = 0;
    s_skip_fwd_sum   = 0;
    s_tiles_tot_sum  = 0;
    s_plast_eval_sum = 0;
    s_plast_tot_sum  = 0;
    s_hid_fire_sum   = 0;

    int na = 0;
    for (int i = 0; i < n_max; ++i) {
      if (s_alive[i]) s_active_idx[na++] = int16_t(i);
    }
    s_n_awake = na;
    s_n_hid   = na - SLM23_N_BND;
  }
  __syncthreads();

  const uint8_t *u8_seq        = &u8_batch[size_t(b_id) * T];
  const float   *spk_seq       = &spk_batch[size_t(b_id) * T * 4];
  const int16_t *win_id_seq    = &win_id_batch[size_t(b_id) * T];
  const int16_t *win_start_seq = &win_start_batch[size_t(b_id) * max_wins];
  const int8_t  *win_tgt_seq   = &win_tgt_batch[size_t(b_id) * max_wins * SLM23_MAX_SEQ_LEN];
  const uint8_t *win_len_seq   = &win_len_batch[size_t(b_id) * max_wins];
  const int8_t  *win_trap_seq  = &win_trap_batch[size_t(b_id) * max_wins];
  const uint8_t *win_cat_seq   = &win_cat_batch[size_t(b_id) * max_wins];
  const int      num_wins      = int(num_wins_batch[b_id]);
  const int      n_tiles       = n_max / SLM23_TILE;

  for (int t = 0; t < T; ++t) {
    float loc_epre = 0.0f;
    float loc_eelig = 0.0f;
    for (int base = 0; base < n_max; base += SLM23_GPU_THREADS) {
      int i = base + tid;
      bool is_spk = false;
      bool is_work = false;
      if (i < n_max) {
        float hp = s_h[i];
        s_hprev[i] = hp;
        if (hp != 0.0f) {
          is_spk = true;
          loc_epre = __fmaf_rn(hp, hp, loc_epre);
        }
        float el = slm23_clamp(__fmaf_rn(g_cadec[i], s_elig[i], hp), 0.0f, 2.5f);
        if (el < 0.04f || !s_alive[i]) el = 0.0f;
        s_elig[i] = el;
        if (el != 0.0f) {
          loc_eelig = __fmaf_rn(el, el, loc_eelig);
        }
        bool has_s1 = ((s_s1_row_nz[i >> 6] >> (i & 63)) & 1ULL) != 0ULL;
        is_work = (s_alive[i] != 0) && (el != 0.0f || has_s1);
      }
      uint32_t spk_m  = __ballot_sync(0xFFFFFFFFu, is_spk);
      uint32_t work_m = __ballot_sync(0xFFFFFFFFu, is_work);
      if (lane == 0) {
        int w_idx = (base + tid) >> 5;
        if (w_idx < SLM23_GPU_W32_1K) {
          s_spk_w32[w_idx]  = spk_m;
          s_work_w32[w_idx] = work_m;
        }
      }
    }
    loc_epre  = warp_reduce_sum_f(loc_epre);
    loc_eelig = warp_reduce_sum_f(loc_eelig);
    if (lane == 0) {
      s_wred_f0[wid_w] = loc_epre;
      s_wred_f1[wid_w] = loc_eelig;
    }

    if (tid == 0) {
      int wid = int(win_id_seq[t]);
      if (wid != s_last_seen_win) {
        if (s_last_seen_win >= 0 && s_last_seen_win < num_wins) {
          uint8_t pcat = win_cat_seq[s_last_seen_win];
          int pL = int(win_len_seq[s_last_seen_win]);
          if (pcat == SLM23_WIN_UNKNOWN && !s_curr_win_spoke) s_res.unknown_silent++;
          if ((pcat == SLM23_WIN_KNOWN_1HOP || pcat == SLM23_WIN_POST_MUT) &&
              !s_curr_win_failed && s_curr_win_step == pL && pL > 0) {
            if (pL == 1) s_res.seq_l1_ok++;
            else if (pL == 2) s_res.seq_l2_ok++;
            else if (pL == 3) s_res.seq_l3_ok++;
          }
        }
        if (wid >= 0 && wid < num_wins) {
          s_curr_win_step   = 0;
          s_curr_win_failed = 0;
          s_curr_win_spoke  = 0;
          uint8_t cat = win_cat_seq[wid];
          int L = int(win_len_seq[wid]);
          if (cat == SLM23_WIN_KNOWN_1HOP)           s_res.known_1hop_tot++;
          else if (cat == SLM23_WIN_UNKNOWN)         s_res.unknown_tot++;
          else if (cat == SLM23_WIN_POST_MUT)        s_res.post_mut_tot++;
          else if (cat == SLM23_WIN_FLOW_2HOP)       s_res.flow_2hop_tot++;
          else if (cat == SLM23_WIN_FLOW_3HOP)       s_res.flow_3hop_tot++;
          else if (cat == SLM23_WIN_FLOW_2HOP_LATE)  s_res.flow_2hop_late_tot++;
          else if (cat == SLM23_WIN_FLOW_3HOP_LATE)  s_res.flow_3hop_late_tot++;
          else if (cat == SLM23_WIN_MULTI_TRUST)     s_res.trust_tot++;
          else if (cat == SLM23_WIN_NEW_SPEAKER)     s_res.new_spk_tot++;
          else if (cat == SLM23_WIN_SPOOF_ATTACK)    s_res.spoof_tot++;
          else if (cat == SLM23_WIN_COMP_2FAC)       s_res.comp_tot++;
          if (cat == SLM23_WIN_KNOWN_1HOP || cat == SLM23_WIN_POST_MUT) {
            if (L == 1) s_res.seq_l1_tot++;
            else if (L == 2) s_res.seq_l2_tot++;
            else if (L == 3) s_res.seq_l3_tot++;
          }
        }
        s_last_seen_win = wid;
      }

      uint8_t u8 = u8_seq[t];
      uint8_t u8_coch = (u8 == 0 && s_prev_spoke_act >= 0) ? slm23_action_byte_of_index(s_prev_spoke_act) : u8;
      slm23_encode_cochlea(u8_coch, s_x_ext);
      int act_in = slm23_action_index_of_byte(u8);
      for (int a = 0; a < SLM23_N_PHON; ++a) {
        s_x_ext[SLM23_OFF_PHON + a] = (act_in == a) ? 1.0f : 0.0f;
      }
      const float *sv = &spk_seq[size_t(t) * 4];
      for (int s = 0; s < SLM23_N_SPK; ++s) s_x_ext[SLM23_OFF_SPK + s] = sv[s];
      if (s_prev_spoke_act >= 0) {
        float ang = 0.7853981633974483f * float(s_prev_spoke_act);
        s_x_ext[SLM23_OFF_PROP + 0] = 0.35f;
        s_x_ext[SLM23_OFF_PROP + 1] = 0.35f * cosf(ang);
        s_x_ext[SLM23_OFF_PROP + 2] = 0.35f * sinf(ang);
      } else {
        s_x_ext[SLM23_OFF_PROP + 0] = 0.0f;
        s_x_ext[SLM23_OFF_PROP + 1] = 0.0f;
        s_x_ext[SLM23_OFF_PROP + 2] = 0.0f;
      }
      s_x_ext[SLM23_IDX_GLOT] = 0.0f;
      s_blood_dE = slm23_tanh(s_prev_dE * 0.1f);
      s_blood_E  = slm23_clamp((s_E - ecfg.E_init) / ecfg.E_init, -1.0f, 2.0f);
    }
    __syncthreads();

    if (tid == 0) {
      float e_pre = s_wred_f0[0] + s_wred_f0[1] + s_wred_f0[2] + s_wred_f0[3];
      float e_elig_pre = s_wred_f1[0] + s_wred_f1[1] + s_wred_f1[2] + s_wred_f1[3];
      s_e_pre        = e_pre;
      s_inv_rms      = 1.0f / sqrtf(e_pre + 1.0f);
      s_mup_dw_scale = 1.0f / sqrtf(e_elig_pre + 1.0f);

      int n_spk = 0, n_work = 0, sk_f = 0;
      for (int w = 0; w < w32; ++w) {
        uint32_t sm = s_spk_w32[w];
        if ((sm & 0xFFFFu) == 0u) sk_f++;
        if ((sm >> 16) == 0u)     sk_f++;
        while (sm) {
          int bit = __ffs(static_cast<int>(sm)) - 1;
          sm &= (sm - 1u);
          s_presyn_spk_idx[n_spk++] = int16_t((w << 5) + bit);
        }
        uint32_t wm = s_work_w32[w];
        while (wm) {
          int bit = __ffs(static_cast<int>(wm)) - 1;
          wm &= (wm - 1u);
          s_work_rows[n_work++] = int16_t((w << 5) + bit);
        }
      }
      s_n_spk          = n_spk;
      s_n_work         = n_work;
      s_skip_fwd_sum  += sk_f;
      s_tiles_tot_sum += n_tiles;
      s_plast_tot_sum += static_cast<long long>(s_n_awake) * static_cast<long long>(s_n_awake);
    }
    __syncthreads();

    const int n_awake_now = s_n_awake;
    const int n_spk_now   = s_n_spk;
    const float cur_scale = SLM23_Q_INV * s_inv_rms;
    for (int ai = tid; ai < n_awake_now; ai += SLM23_GPU_THREADS) {
      int i = int(s_active_idx[ai]);
      float acc = 0.0f;
      for (int p = 0; p < n_spk_now; ++p) {
        int j = int(s_presyn_spk_idx[p]);
        acc = __fmaf_rn(float(W_T[size_t(j) * n_max + i]), s_hprev[j], acc);
      }
      s_cur[i] = acc * cur_scale;
    }
    __syncthreads();

    const float g_inh_cur = s_g_inh;
    float loc_spk_sum = 0.0f;
    int   loc_hid_fire = 0;
    float loc_best_tr = 0.5f;
    uint64_t loc_best_uid = 0ULL;
    int   loc_best_p = -1;
    uint64_t loc_dorm_uid = 0ULL;
    int   loc_dorm_k = -1;
    for (int base = 0; base < n_max; base += SLM23_GPU_THREADS) {
      int i = base + tid;
      bool is_pe = false;
      bool is_apop = false;
      if (i < n_max) {
        bool is_cort = (i >= SLM23_N_BND);
        if (s_alive[i]) {
          float x_in = is_cort ? 0.0f : s_x_ext[i];
          float *u_vec = &g_u[i * SLM23_U_DIM];
          float u_reg[SLM23_U_DIM];
          #pragma unroll
          for (int k = 0; k < SLM23_U_DIM; ++k) u_reg[k] = u_vec[k];
          float leak[SLM23_U_DIM], drv[SLM23_U_DIM];
          float th, namp, rdec, tr, dn, cdec;
          float rt_old = g_rate[i];
          dna.eval_vertex(u_reg, s_cur[i], x_in, s_hprev[i], rt_old, s_blood_dE, s_blood_E,
                          leak, drv, th, namp, rdec, tr, dn, cdec);
          uint64_t ui = g_uid[i];
          float eps = slm23_hash_normal(ui, uint64_t(t) + 1ULL);
          float un = slm23_clamp(__fmaf_rn(1.0f - leak[0], u_reg[0], s_cur[i] + x_in + __fmaf_rn(namp, eps, drv[0])), -5.0f, 5.0f);
          u_vec[0] = un;
          #pragma unroll
          for (int k = 1; k < SLM23_U_DIM; ++k) {
            u_vec[k] = slm23_clamp(__fmaf_rn(1.0f - leak[k], u_reg[k], drv[k]), -5.0f, 5.0f);
          }
          float th_eff = is_cort ? (th + g_inh_cur) : th;
          float cort_gain = is_cort ? (1.0f + g_inh_cur) : 1.0f;
          float hn = (un > th_eff) ? slm23_tanh((un - th_eff) * cort_gain) : 0.0f;

          float th_ca   = th_eff * slm23_sig(-2.0f * dn);
          float post_ca = (un > th_ca) ? slm23_tanh(un - th_ca) : 0.0f;
          float ep = slm23_clamp(__fmaf_rn(cdec, s_elig_post[i], post_ca), 0.0f, 2.5f);
          if (ep < 0.16f) ep = 0.0f;

          float rate_new = __fmaf_rn(rdec, rt_old, (1.0f - rdec) * hn);
          s_h[i]         = hn;
          s_elig_post[i] = ep;
          g_cadec[i]     = cdec;
          g_rate[i]      = rate_new;
          g_dend[i]      = dn;

          if (hn != 0.0f) {
            loc_spk_sum += fabsf(hn);
            if (is_cort) loc_hid_fire++;
          }
          is_pe = (ep != 0.0f && slm23_is_plastic_post(i));
          if (mitosis_on) {
            if (tr > loc_best_tr || (tr == loc_best_tr && loc_best_p >= 0 && ui > loc_best_uid)) {
              loc_best_tr  = tr;
              loc_best_uid = ui;
              loc_best_p   = i;
            }
            if (uint64_t(t) >= 64ULL && is_cort && hn == 0.0f && rate_new < 1e-3f && tr < ecfg.apoptosis_th) {
              is_apop = true;
            }
          }
        } else if (mitosis_on && is_cort) {
          uint64_t ui = g_uid[i];
          if (loc_dorm_k < 0 || ui > loc_dorm_uid) {
            loc_dorm_uid = ui;
            loc_dorm_k   = i;
          }
        }
      }
      uint32_t pe_m   = __ballot_sync(0xFFFFFFFFu, is_pe);
      uint32_t apop_m = __ballot_sync(0xFFFFFFFFu, is_apop);
      if (lane == 0) {
        int w_idx = (base + tid) >> 5;
        if (w_idx < SLM23_GPU_W32_1K) {
          s_post_w32[w_idx] = pe_m;
          s_apop_w32[w_idx] = apop_m;
        }
      }
    }
    loc_spk_sum  = warp_reduce_sum_f(loc_spk_sum);
    loc_hid_fire = warp_reduce_sum_i(loc_hid_fire);
    if (mitosis_on) {
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        float    otr = __shfl_down_sync(0xFFFFFFFFu, loc_best_tr, off);
        uint64_t ouk = __shfl_down_sync(0xFFFFFFFFu, loc_best_uid, off);
        int      obp = __shfl_down_sync(0xFFFFFFFFu, loc_best_p, off);
        if (obp >= 0 && (loc_best_p < 0 || otr > loc_best_tr || (otr == loc_best_tr && ouk > loc_best_uid))) {
          loc_best_tr  = otr;
          loc_best_uid = ouk;
          loc_best_p   = obp;
        }
        uint64_t odu = __shfl_down_sync(0xFFFFFFFFu, loc_dorm_uid, off);
        int      odk = __shfl_down_sync(0xFFFFFFFFu, loc_dorm_k, off);
        if (odk >= 0 && (loc_dorm_k < 0 || odu > loc_dorm_uid)) {
          loc_dorm_uid = odu;
          loc_dorm_k   = odk;
        }
      }
    }
    if (lane == 0) {
      s_wred_f0[wid_w]   = loc_spk_sum;
      s_wred_i0[wid_w]   = loc_hid_fire;
      s_wred_tr[wid_w]   = loc_best_tr;
      s_wred_buid[wid_w] = loc_best_uid;
      s_wred_bp[wid_w]   = loc_best_p;
      s_wred_duid[wid_w] = loc_dorm_uid;
      s_wred_dk[wid_w]   = loc_dorm_k;
    }
    __syncthreads();

    if (tid == 0) {
      float spk_sum = s_wred_f0[0] + s_wred_f0[1] + s_wred_f0[2] + s_wred_f0[3];
      int hid_fire  = s_wred_i0[0] + s_wred_i0[1] + s_wred_i0[2] + s_wred_i0[3];
      int np = 0;
      for (int w = 0; w < w32; ++w) {
        uint32_t pm = s_post_w32[w];
        while (pm) {
          int bit = __ffs(static_cast<int>(pm)) - 1;
          pm &= (pm - 1u);
          s_post_elig_idx[np++] = int16_t((w << 5) + bit);
        }
      }
      if (s_e_pre > 0.0f) {
        float pv_k_star = float(SLM23_TILE) * expf(slm23_clamp(dna.pv_p[0], -4.0f, 4.0f));
        float pv_eta    = 0.12f * slm23_sig(dna.pv_p[1]);
        float dg_inh = slm23_clamp(pv_eta * logf((float(hid_fire) + 0.25f * pv_k_star) / (1.25f * pv_k_star)), -0.02f, 0.35f);
        s_g_inh = slm23_clamp(s_g_inh + dg_inh, 0.0f, 8.0f);
      }
      s_n_elig_post   = np;
      s_spike_sum     = spk_sum;
      s_hid_fire_sum += hid_fire;
      s_edges_eval_tick = 0;
    }
    __syncthreads();

    const int n_elig_post_now = s_n_elig_post;
    const int n_work_now      = s_n_work;
    if (plasticity_on && n_work_now > 0) {
      const float dw_scale = s_mup_dw_scale;
      int loc_eval = 0;
      for (int r = 0; r < n_work_now; ++r) {
        int j = int(s_work_rows[r]);
        float ej = s_elig[j];
        float hp = s_hprev[j];
        bool has_s1 = ((s_s1_row_nz[j >> 6] >> (j & 63)) & 1ULL) != 0ULL;
        int8_t *wj  = &W_T[size_t(j) * n_max];
        float  *s1j = &S1_T[size_t(j) * n_max];
        int8_t *s2j = &S2_T[size_t(j) * n_max];
        uint64_t *rb = &g_s1_bits[size_t(j) * SLM23_GPU_WPR_1K];

        if (!has_s1) {
          for (int qi = tid; qi < n_elig_post_now; qi += SLM23_GPU_THREADS) {
            int i = int(s_post_elig_idx[qi]);
            if (i == j) continue;
            float w_old  = slm23_dequant_int8(wj[i]);
            float s1_old = s1j[i];
            float s2_old = slm23_dequant_int8(s2j[i]);
            float dw, ds1, ds2;
            dna.eval_edge(hp, ej, s_h[i], s_elig_post[i], g_u[i * SLM23_U_DIM], s_cur[i], g_dend[i],
                          w_old, s1_old, s2_old, s_blood_dE, dw, ds1, ds2);
            wj[i]  = slm23_quant_int8(w_old + dw_scale * dw);
            float s1_raw = slm23_clamp(__fmaf_rn(0.965f, s1_old, ds1), -4.0f, 4.0f);
            float s1_new = (fabsf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
            s1j[i] = s1_new;
            s2j[i] = slm23_quant_int8(s2_old + ds2);
            if (s1_new != 0.0f) {
              atomicOr(reinterpret_cast<unsigned long long*>(&rb[i >> 6]), 1ULL << (i & 63));
            }
            loc_eval++;
          }
        } else {
          uint32_t *rb32 = reinterpret_cast<uint32_t*>(rb);
          for (int base = 0; base < n_max; base += SLM23_GPU_THREADS) {
            int i = base + tid;
            bool do_edge = false;
            if (i < n_max && i != j && s_alive[i] && slm23_is_plastic_post(i)) {
              bool coact  = (ej != 0.0f && s_elig_post[i] != 0.0f);
              bool tagged = (((rb[i >> 6] >> (i & 63)) & 1ULL) != 0ULL);
              do_edge = (coact || tagged);
            }
            bool s1_nz = false;
            if (__any_sync(0xFFFFFFFFu, do_edge)) {
              if (do_edge) {
                float w_old  = slm23_dequant_int8(wj[i]);
                float s1_old = s1j[i];
                float s2_old = slm23_dequant_int8(s2j[i]);
                float dw, ds1, ds2;
                dna.eval_edge(hp, ej, s_h[i], s_elig_post[i], g_u[i * SLM23_U_DIM], s_cur[i], g_dend[i],
                              w_old, s1_old, s2_old, s_blood_dE, dw, ds1, ds2);
                wj[i]  = slm23_quant_int8(w_old + dw_scale * dw);
                float s1_raw = slm23_clamp(__fmaf_rn(0.965f, s1_old, ds1), -4.0f, 4.0f);
                float s1_new = (fabsf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
                s1j[i] = s1_new;
                s2j[i] = slm23_quant_int8(s2_old + ds2);
                s1_nz = (s1_new != 0.0f);
                loc_eval++;
              }
              uint32_t nz_half = __ballot_sync(0xFFFFFFFFu, s1_nz);
              if (lane == 0) {
                int w32_idx = (base + tid) >> 5;
                if (w32_idx < SLM23_GPU_W32_1K) rb32[w32_idx] = nz_half;
              }
            }
          }
        }
      }
      loc_eval = warp_reduce_sum_i(loc_eval);
      if (lane == 0) s_wred_i0[wid_w] = loc_eval;
      __syncthreads();

      uint32_t *row_nz32 = reinterpret_cast<uint32_t*>(s_s1_row_nz);
      for (int base = 0; base < n_max; base += SLM23_GPU_THREADS) {
        int j = base + tid;
        bool any_s1 = false;
        if (j < n_max) {
          uint64_t acc = 0ULL;
          const uint64_t *rb = &g_s1_bits[size_t(j) * SLM23_GPU_WPR_1K];
          for (int w = 0; w < wpr; ++w) acc |= rb[w];
          any_s1 = (acc != 0ULL);
        }
        uint32_t rm = __ballot_sync(0xFFFFFFFFu, any_s1);
        if (lane == 0) {
          int w32_idx = (base + tid) >> 5;
          if (w32_idx < SLM23_GPU_W32_1K) row_nz32[w32_idx] = rm;
        }
      }
      if (tid == 0) {
        int tot_ev = s_wred_i0[0] + s_wred_i0[1] + s_wred_i0[2] + s_wred_i0[3];
        s_edges_eval_tick = tot_ev;
        s_plast_eval_sum += tot_ev;
      }
      __syncthreads();
    }

    if (tid == 0) {
      s_do_mitosis = 0;
      s_any_apop   = 0;
      s_list_dirty = 0;
      s_mit_paid   = 0.0f;
      s_best_p     = -1;
      s_dorm_k     = -1;
      if (mitosis_on) {
        float best_tr = 0.5f;
        uint64_t best_uid = 0ULL;
        int best_p = -1;
        uint64_t dorm_uid = 0ULL;
        int dorm_k = -1;
        for (int w = 0; w < SLM23_GPU_WARPS; ++w) {
          int bp = s_wred_bp[w];
          if (bp >= 0 && (best_p < 0 || s_wred_tr[w] > best_tr || (s_wred_tr[w] == best_tr && s_wred_buid[w] > best_uid))) {
            best_tr  = s_wred_tr[w];
            best_uid = s_wred_buid[w];
            best_p   = bp;
          }
          int dk = s_wred_dk[w];
          if (dk >= 0 && (dorm_k < 0 || s_wred_duid[w] > dorm_uid)) {
            dorm_uid = s_wred_duid[w];
            dorm_k   = dk;
          }
        }
        const int pool_cap = (n_max - SLM23_N_BND > 16) ? (n_max - SLM23_N_BND) : 16;
        const float eff_mit_cost = ecfg.mitosis_cost / float(pool_cap);
        if (best_p >= 0 && dorm_k >= 0 && s_E >= eff_mit_cost) {
          s_best_p     = best_p;
          s_dorm_k     = dorm_k;
          s_do_mitosis = 1;
          s_mit_paid   = eff_mit_cost;
          s_list_dirty = 1;
          s_alive[dorm_k] = uint8_t(1);
          for (int k = 0; k < SLM23_U_DIM; ++k) g_u[dorm_k * SLM23_U_DIM + k] = 0.0f;
          s_h[dorm_k] = s_hprev[dorm_k] = s_elig[dorm_k] = s_elig_post[dorm_k] = s_cur[dorm_k] = 0.0f;
          g_cadec[dorm_k] = 0.45f;
          g_rate[dorm_k] = g_dend[dorm_k] = 0.0f;
          g_uid[dorm_k] = slm23_mix64(g_uid[best_p] ^ ((uint64_t(t) + 1ULL) * 0x9e3779b97f4a7c15ULL));
          bool dk_sr = dna.is_sensory_recipient(dorm_k, g_uid[dorm_k]);
          s_sens_rec[dorm_k] = dk_sr ? uint8_t(1) : uint8_t(0);
          for (int w = 0; w < SLM23_GPU_WPR_1K; ++w) g_s1_bits[size_t(dorm_k) * SLM23_GPU_WPR_1K + w] = 0ULL;
          s_s1_row_nz[dorm_k >> 6] &= ~(1ULL << (dorm_k & 63));
          s_res.mitosis_total++;
          s_n_hid++;
        }
        if (uint64_t(t) >= 64ULL) {
          uint32_t any_am = 0u;
          for (int w = 0; w < w32; ++w) any_am |= s_apop_w32[w];
          if (any_am != 0u) {
            s_any_apop   = 1;
            s_list_dirty = 1;
          }
        }
      }
    }
    __syncthreads();

    if (s_do_mitosis) {
      const int dorm_k = s_dorm_k;
      const int best_p = s_best_p;
      const bool dk_sr = (s_sens_rec[dorm_k] != 0);
      const uint64_t u_dk = g_uid[dorm_k];
      for (int m = tid; m < n_max; m += SLM23_GPU_THREADS) {
        W_T[size_t(dorm_k) * n_max + m]  = int8_t(0);
        S1_T[size_t(dorm_k) * n_max + m] = 0.0f;
        S2_T[size_t(dorm_k) * n_max + m] = int8_t(0);
        S1_T[size_t(m) * n_max + dorm_k] = 0.0f;
        S2_T[size_t(m) * n_max + dorm_k] = dna.birth_s2_q(dorm_k, m, dk_sr);
        if (s_alive[m] && m != dorm_k) {
          if (slm23_is_sensory_pre(m) && !dk_sr) {
            W_T[size_t(m) * n_max + dorm_k] = int8_t(0);
          } else {
            float jit = (slm23_is_sensory_pre(m) && dk_sr) ? (0.15f * slm23_hash_normal(u_dk, g_uid[m])) : 0.0f;
            float w_par = slm23_dequant_int8(W_T[size_t(m) * n_max + best_p]);
            W_T[size_t(m) * n_max + dorm_k] = slm23_quant_int8(0.5f * w_par + jit);
          }
        } else {
          W_T[size_t(m) * n_max + dorm_k] = int8_t(0);
        }
      }
      __syncthreads();
    }

    if (s_any_apop) {
      const int dorm_k = s_dorm_k;
      for (int w = 0; w < w32; ++w) {
        uint32_t am = s_apop_w32[w];
        while (am) {
          int bit = __ffs(static_cast<int>(am)) - 1;
          am &= (am - 1u);
          int i = (w << 5) + bit;
          if (i < SLM23_N_BND || i == dorm_k) continue;
          if (tid == 0) {
            s_alive[i] = uint8_t(0);
            for (int k = 0; k < SLM23_U_DIM; ++k) g_u[i * SLM23_U_DIM + k] = 0.0f;
            s_h[i] = s_hprev[i] = s_elig[i] = s_elig_post[i] = s_cur[i] = g_rate[i] = g_dend[i] = 0.0f;
            for (int ww = 0; ww < SLM23_GPU_WPR_1K; ++ww) g_s1_bits[size_t(i) * SLM23_GPU_WPR_1K + ww] = 0ULL;
            s_s1_row_nz[i >> 6] &= ~(1ULL << (i & 63));
            s_res.apoptosis_total++;
            s_n_hid--;
          }
          const int iw = i >> 6;
          const uint64_t imask = ~(1ULL << (i & 63));
          for (int m = tid; m < n_max; m += SLM23_GPU_THREADS) {
            W_T[size_t(i) * n_max + m]  = int8_t(0); W_T[size_t(m) * n_max + i]  = int8_t(0);
            S1_T[size_t(i) * n_max + m] = 0.0f;      S1_T[size_t(m) * n_max + i] = 0.0f;
            S2_T[size_t(i) * n_max + m] = int8_t(0); S2_T[size_t(m) * n_max + i] = int8_t(0);
            if (g_s1_bits[size_t(m) * SLM23_GPU_WPR_1K + iw] & ~imask) {
              g_s1_bits[size_t(m) * SLM23_GPU_WPR_1K + iw] &= imask;
            }
          }
          __syncthreads();
        }
      }
      uint32_t *row_nz32 = reinterpret_cast<uint32_t*>(s_s1_row_nz);
      for (int base = 0; base < n_max; base += SLM23_GPU_THREADS) {
        int j = base + tid;
        bool any_s1 = false;
        if (j < n_max) {
          uint64_t acc = 0ULL;
          const uint64_t *rb = &g_s1_bits[size_t(j) * SLM23_GPU_WPR_1K];
          for (int ww = 0; ww < wpr; ++ww) acc |= rb[ww];
          any_s1 = (acc != 0ULL);
        }
        uint32_t rm = __ballot_sync(0xFFFFFFFFu, any_s1);
        if (lane == 0) {
          int w32_idx = (base + tid) >> 5;
          if (w32_idx < SLM23_GPU_W32_1K) row_nz32[w32_idx] = rm;
        }
      }
      __syncthreads();
    }

    if (s_list_dirty) {
      for (int base = 0; base < n_max; base += SLM23_GPU_THREADS) {
        int i = base + tid;
        bool al = (i < n_max && s_alive[i] != 0);
        uint32_t am = __ballot_sync(0xFFFFFFFFu, al);
        if (lane == 0) {
          int w_idx = (base + tid) >> 5;
          if (w_idx < SLM23_GPU_W32_1K) s_alive_w32[w_idx] = am;
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      if (s_list_dirty) {
        int na = 0;
        for (int w = 0; w < w32; ++w) {
          uint32_t am = s_alive_w32[w];
          while (am) {
            int bit = __ffs(static_cast<int>(am)) - 1;
            am &= (am - 1u);
            s_active_idx[na++] = int16_t((w << 5) + bit);
          }
        }
        s_n_awake = na;
      }
      const int n_hid = s_n_hid;
      const float spike_sum = s_spike_sum;
      const float mit_paid  = s_mit_paid;

      const float hid_frac   = float(n_hid) / float((n_max - SLM23_N_BND) > 0 ? (n_max - SLM23_N_BND) : 1);
      const float mean_spk   = spike_sum / float(s_n_awake > 0 ? s_n_awake : 1);
      const float fire_frac  = float(s_n_spk) / float(s_n_awake > 0 ? s_n_awake : 1);
      const float plast_load = float(s_edges_eval_tick) / float(s_n_awake > 0 ? s_n_awake : 1);
      const float step_atp   = ecfg.c_hid_maint * hid_frac
                             + ecfg.c_spike_atp * mean_spk
                             + ecfg.c_vesicle_atp * fire_frac
                             + ecfg.c_plast_atp * plast_load
                             + mit_paid;

      float glot_gain = 1.0f + s_h[SLM23_IDX_GLOT];
      int   pred_act  = 0;
      float best_voc  = s_cur[SLM23_OFF_PHON] * glot_gain;
      for (int a = 1; a < SLM23_N_PHON; ++a) {
        float va = s_cur[SLM23_OFF_PHON + a] * glot_gain;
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
          int L = int(win_len_seq[wid]);
          uint8_t cat = win_cat_seq[wid];
          if (!s_curr_win_spoke) {
            s_curr_win_spoke = 1;
            int lat = t - int(win_start_seq[wid]);
            s_lat_sum += float(lat);
            s_lat_cnt += 1;
            if (cat == SLM23_WIN_FLOW_2HOP) { s_lat_2hop_sum += float(lat); s_lat_2hop_cnt += 1; }
            else if (cat == SLM23_WIN_FLOW_3HOP) { s_lat_3hop_sum += float(lat); s_lat_3hop_cnt += 1; }
            else if (cat == SLM23_WIN_FLOW_2HOP_LATE) { s_lat_2hop_late_sum += float(lat); s_lat_2hop_late_cnt += 1; }
            else if (cat == SLM23_WIN_FLOW_3HOP_LATE) { s_lat_3hop_late_sum += float(lat); s_lat_3hop_late_cnt += 1; }
          }
          if (s_curr_win_failed || s_curr_win_step >= L) {
            if (L == 0 && !s_curr_win_failed) {
              R_loss = ecfg.E_toxin;
              s_curr_win_failed = 1;
            } else {
              R_loss = float(extra_babble_loss_v23(ecfg, L));
              s_curr_win_failed = 1;
            }
          } else {
            int tgt = int(win_tgt_seq[wid * SLM23_MAX_SEQ_LEN + s_curr_win_step]);
            if (tgt >= 0 && pred_act == tgt) {
              s_curr_win_step++;
              if (s_curr_win_step == L) {
                float e_win = float(food_for_window_cat_v23(ecfg, cat));
                R_gain = float(seq_terminal_food_v23(Real(e_win), L));
                if (cat == SLM23_WIN_KNOWN_1HOP)           s_res.known_1hop_ok++;
                else if (cat == SLM23_WIN_POST_MUT)        s_res.post_mut_ok++;
                else if (cat == SLM23_WIN_FLOW_2HOP)       s_res.flow_2hop_ok++;
                else if (cat == SLM23_WIN_FLOW_3HOP)       s_res.flow_3hop_ok++;
                else if (cat == SLM23_WIN_FLOW_2HOP_LATE)  s_res.flow_2hop_late_ok++;
                else if (cat == SLM23_WIN_FLOW_3HOP_LATE)  s_res.flow_3hop_late_ok++;
                else if (cat == SLM23_WIN_MULTI_TRUST)     s_res.trust_ok++;
                else if (cat == SLM23_WIN_NEW_SPEAKER)     s_res.new_spk_ok++;
                else if (cat == SLM23_WIN_SPOOF_ATTACK)    s_res.spoof_ok++;
                else if (cat == SLM23_WIN_COMP_2FAC)       s_res.comp_ok++;
              }
            } else {
              R_loss = float(miss_effort_loss_v23(ecfg, cat, L));
              int trap = int(win_trap_seq[wid]);
              if (s_curr_win_step == 0 && trap >= 0 && pred_act == trap) {
                if (cat == SLM23_WIN_POST_MUT)          s_res.post_mut_stale++;
                else if (cat == SLM23_WIN_MULTI_TRUST)  s_res.trust_liar_trap++;
                else if (cat == SLM23_WIN_SPOOF_ATTACK) s_res.spoof_trapped++;
              }
              s_curr_win_failed = 1;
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
    uint64_t exp_uj = slm23_mix64(bseed ^ (uint64_t(j + 1) * 0x9e3779b97f4a7c15ULL));
    bool j_orig = (j < n_init && g_uid[j] == exp_uj);
    const int8_t *wj  = &W_T[size_t(j) * n_max];
    const int8_t *s2j = &S2_T[size_t(j) * n_max];
    for (int i = tid; i < n_max; i += SLM23_GPU_THREADS) {
      int8_t w0q = int8_t(0);
      if (j_orig && i != j && i < n_init && i >= SLM23_N_BND) {
        uint64_t exp_ui = slm23_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
        if (g_uid[i] == exp_ui) w0q = dna.birth_weight_q(i, j, exp_ui, exp_uj, s_sens_rec[i] != 0);
      }
      int dq = int(wj[i]) - int(w0q);
      if (dq < 0) dq = -dq;
      loc_wl1 += float(dq) * (4.0f / 127.0f);
      if (wj[i] == SLM23_Q_MAX || wj[i] == -SLM23_Q_MAX) loc_w127++;
      if (s2j[i] == SLM23_Q_MAX || s2j[i] == -SLM23_Q_MAX) loc_s2_127++;
    }
  }
  loc_wl1    = warp_reduce_sum_f(loc_wl1);
  loc_w127   = warp_reduce_sum_i(loc_w127);
  loc_s2_127 = warp_reduce_sum_i(loc_s2_127);
  if (lane == 0) {
    s_wred_f0[wid_w] = loc_wl1;
    s_wred_i0[wid_w] = loc_w127;
    s_wred_i1[wid_w] = loc_s2_127;
  }
  __syncthreads();

  if (tid == 0) {
    if (s_last_seen_win >= 0 && s_last_seen_win < num_wins) {
      uint8_t pcat = win_cat_seq[s_last_seen_win];
      int pL = int(win_len_seq[s_last_seen_win]);
      if (pcat == SLM23_WIN_UNKNOWN && !s_curr_win_spoke) s_res.unknown_silent++;
      if ((pcat == SLM23_WIN_KNOWN_1HOP || pcat == SLM23_WIN_POST_MUT) &&
          !s_curr_win_failed && s_curr_win_step == pL && pL > 0) {
        if (pL == 1) s_res.seq_l1_ok++;
        else if (pL == 2) s_res.seq_l2_ok++;
        else if (pL == 3) s_res.seq_l3_ok++;
      }
    }
    int cort_alive = 0, cort_deep = 0;
    for (int i = SLM23_N_BND; i < n_max; ++i) {
      if (s_alive[i]) {
        cort_alive++;
        if (!s_sens_rec[i]) cort_deep++;
      }
    }
    float w_l1 = s_wred_f0[0] + s_wred_f0[1] + s_wred_f0[2] + s_wred_f0[3];
    long long w127_tot   = static_cast<long long>(s_wred_i0[0] + s_wred_i0[1] + s_wred_i0[2] + s_wred_i0[3]);
    long long s2_127_tot = static_cast<long long>(s_wred_i1[0] + s_wred_i1[1] + s_wred_i1[2] + s_wred_i1[3]);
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
    s_res.mean_2hop_late_latency = (s_lat_2hop_late_cnt > 0) ? (s_lat_2hop_late_sum / float(s_lat_2hop_late_cnt)) : 0.0f;
    s_res.mean_3hop_late_latency = (s_lat_3hop_late_cnt > 0) ? (s_lat_3hop_late_sum / float(s_lat_3hop_late_cnt)) : 0.0f;
    s_res.tile_skip_fwd_ratio    = (s_tiles_tot_sum > 0) ? float(double(s_skip_fwd_sum) / double(s_tiles_tot_sum)) : 0.0f;
    s_res.tile_skip_plast_ratio  = (s_plast_tot_sum > 0) ? float(1.0 - double(s_plast_eval_sum) / double(s_plast_tot_sum)) : 1.0f;
    s_res.mean_active_hid        = (s_res.ticks_alive > 0) ? float(double(s_hid_fire_sum) / double(s_res.ticks_alive)) : 0.0f;
    s_res.g_inh_final            = s_g_inh;
    s_res.w127_frac              = float(double(w127_tot) / nn_tot);
    s_res.s2_127_frac            = float(double(s2_127_tot) / nn_tot);
    s_res.deep_interior_frac     = (cort_alive > 0) ? float(double(cort_deep) / double(cort_alive)) : 0.0f;
    s_res.fitness                = float(double(s_cum_net_E) + 25.0 * double(s_res.repro_count) + 0.005 * double(s_res.ticks_alive));
    out_res[job_id] = s_res;
  }
}

struct GpuStreamLMArenaV23 {
  size_t cap_jobs  = 0;
  size_t cap_nn    = 0;
  size_t cap_n     = 0;
  size_t cap_dna_f = 0;
  size_t cap_bt    = 0;
  size_t cap_bw    = 0;
  size_t cap_b     = 0;

  float                     *d_dna = nullptr;
  int8_t                    *d_W_T = nullptr;
  float                     *d_S1_T = nullptr;
  int8_t                    *d_S2_T = nullptr;
  float                     *d_u_all = nullptr;
  uint64_t                  *d_uid_all = nullptr;
  float                     *d_cadec_all = nullptr;
  float                     *d_rate_all = nullptr;
  float                     *d_dend_all = nullptr;
  uint64_t                  *d_s1_bits_all = nullptr;
  uint8_t                   *d_u8 = nullptr;
  float                     *d_spk = nullptr;
  int16_t                   *d_win_id = nullptr;
  int16_t                   *d_win_start = nullptr;
  int8_t                    *d_win_tgt = nullptr;
  uint8_t                   *d_win_len = nullptr;
  int8_t                    *d_win_trap = nullptr;
  uint8_t                   *d_win_cat = nullptr;
  int32_t                   *d_num_wins = nullptr;
  StreamLMRolloutResultV23  *d_out = nullptr;

  void release() {
    if (d_dna)         { cudaFree(d_dna); d_dna = nullptr; }
    if (d_W_T)         { cudaFree(d_W_T); d_W_T = nullptr; }
    if (d_S1_T)        { cudaFree(d_S1_T); d_S1_T = nullptr; }
    if (d_S2_T)        { cudaFree(d_S2_T); d_S2_T = nullptr; }
    if (d_u_all)       { cudaFree(d_u_all); d_u_all = nullptr; }
    if (d_uid_all)     { cudaFree(d_uid_all); d_uid_all = nullptr; }
    if (d_cadec_all)   { cudaFree(d_cadec_all); d_cadec_all = nullptr; }
    if (d_rate_all)    { cudaFree(d_rate_all); d_rate_all = nullptr; }
    if (d_dend_all)    { cudaFree(d_dend_all); d_dend_all = nullptr; }
    if (d_s1_bits_all) { cudaFree(d_s1_bits_all); d_s1_bits_all = nullptr; }
    if (d_u8)          { cudaFree(d_u8); d_u8 = nullptr; }
    if (d_spk)         { cudaFree(d_spk); d_spk = nullptr; }
    if (d_win_id)      { cudaFree(d_win_id); d_win_id = nullptr; }
    if (d_win_start)   { cudaFree(d_win_start); d_win_start = nullptr; }
    if (d_win_tgt)     { cudaFree(d_win_tgt); d_win_tgt = nullptr; }
    if (d_win_len)     { cudaFree(d_win_len); d_win_len = nullptr; }
    if (d_win_trap)    { cudaFree(d_win_trap); d_win_trap = nullptr; }
    if (d_win_cat)     { cudaFree(d_win_cat); d_win_cat = nullptr; }
    if (d_num_wins)    { cudaFree(d_num_wins); d_num_wins = nullptr; }
    if (d_out)         { cudaFree(d_out); d_out = nullptr; }
    cap_jobs = cap_nn = cap_n = cap_dna_f = cap_bt = cap_bw = cap_b = 0;
  }
};

static GpuStreamLMArenaV23 g_slm23_gpu;
static GpuStreamLMArenaV23 g_slm23_gpu_1k;

extern "C" {

int slm23_eval_batch_gpu(
    const float *pop_dna,
    int pop, int B, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int stage, float ramp, uint64_t base_seed,
    int T, int max_wins,
    const uint8_t *u8_batch,
    const float   *spk_batch,
    const int16_t *win_id_batch,
    const int16_t *win_start_batch,
    const int8_t  *win_tgt_batch,
    const uint8_t *win_len_batch,
    const int8_t  *win_trap_batch,
    const uint8_t *win_cat_batch,
    const int32_t *num_wins_batch,
    int plasticity_on, int mitosis_on,
    StreamLMRolloutResultV23 *out_res)
{
  if (n_max < SLM23_N_BND || n_max > SLM23_GPU_MAX_NODES_1K || (n_max % SLM23_TILE) != 0) return -1;
  if (hc < 1 || hc > SLM23_MAX_H || hl < 1 || hl > SLM23_MAX_H) return -2;

  const bool use_1k  = (n_max > SLM23_GPU_MAX_NODES);
  GpuStreamLMArenaV23 &arena = use_1k ? g_slm23_gpu_1k : g_slm23_gpu;

  const size_t jobs  = size_t(pop) * size_t(B);
  const size_t nn    = size_t(n_max) * size_t(n_max);
  const size_t dna_f = size_t(pop) * size_t(dna_floats);
  const size_t bt    = size_t(B) * size_t(T);
  const size_t bw    = size_t(B) * size_t(max_wins);
  const size_t bs    = size_t(B);

  if (jobs > arena.cap_jobs || nn > arena.cap_nn || size_t(n_max) > arena.cap_n ||
      dna_f > arena.cap_dna_f || bt > arena.cap_bt ||
      bw > arena.cap_bw || bs > arena.cap_b) {
    arena.release();
    if (cudaMalloc(&arena.d_dna, dna_f * sizeof(float)) != cudaSuccess) return -3;
    if (cudaMalloc(&arena.d_W_T, jobs * nn * sizeof(int8_t)) != cudaSuccess) return -4;
    if (cudaMalloc(&arena.d_S1_T, jobs * nn * sizeof(float)) != cudaSuccess) return -5;
    if (cudaMalloc(&arena.d_S2_T, jobs * nn * sizeof(int8_t)) != cudaSuccess) return -6;
    if (use_1k) {
      if (cudaMalloc(&arena.d_u_all, jobs * size_t(n_max) * SLM23_U_DIM * sizeof(float)) != cudaSuccess) return -20;
      if (cudaMalloc(&arena.d_uid_all, jobs * size_t(n_max) * sizeof(uint64_t)) != cudaSuccess) return -21;
      if (cudaMalloc(&arena.d_cadec_all, jobs * size_t(n_max) * sizeof(float)) != cudaSuccess) return -22;
      if (cudaMalloc(&arena.d_rate_all, jobs * size_t(n_max) * sizeof(float)) != cudaSuccess) return -23;
      if (cudaMalloc(&arena.d_dend_all, jobs * size_t(n_max) * sizeof(float)) != cudaSuccess) return -24;
      if (cudaMalloc(&arena.d_s1_bits_all, jobs * size_t(n_max) * SLM23_GPU_WPR_1K * sizeof(uint64_t)) != cudaSuccess) return -25;
    }
    if (cudaMalloc(&arena.d_u8, bt * sizeof(uint8_t)) != cudaSuccess) return -7;
    if (cudaMalloc(&arena.d_spk, bt * 4 * sizeof(float)) != cudaSuccess) return -8;
    if (cudaMalloc(&arena.d_win_id, bt * sizeof(int16_t)) != cudaSuccess) return -9;
    if (cudaMalloc(&arena.d_win_start, bw * sizeof(int16_t)) != cudaSuccess) return -10;
    if (cudaMalloc(&arena.d_win_tgt, bw * SLM23_MAX_SEQ_LEN * sizeof(int8_t)) != cudaSuccess) return -11;
    if (cudaMalloc(&arena.d_win_len, bw * sizeof(uint8_t)) != cudaSuccess) return -12;
    if (cudaMalloc(&arena.d_win_trap, bw * sizeof(int8_t)) != cudaSuccess) return -13;
    if (cudaMalloc(&arena.d_win_cat, bw * sizeof(uint8_t)) != cudaSuccess) return -14;
    if (cudaMalloc(&arena.d_num_wins, bs * sizeof(int32_t)) != cudaSuccess) return -15;
    if (cudaMalloc(&arena.d_out, jobs * sizeof(StreamLMRolloutResultV23)) != cudaSuccess) return -16;
    arena.cap_jobs  = jobs;
    arena.cap_nn    = nn;
    arena.cap_n     = size_t(n_max);
    arena.cap_dna_f = dna_f;
    arena.cap_bt    = bt;
    arena.cap_bw    = bw;
    arena.cap_b     = bs;
  }

  cudaMemcpy(arena.d_dna, pop_dna, dna_f * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(arena.d_u8, u8_batch, bt * sizeof(uint8_t), cudaMemcpyHostToDevice);
  cudaMemcpy(arena.d_spk, spk_batch, bt * 4 * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(arena.d_win_id, win_id_batch, bt * sizeof(int16_t), cudaMemcpyHostToDevice);
  cudaMemcpy(arena.d_win_start, win_start_batch, bw * sizeof(int16_t), cudaMemcpyHostToDevice);
  cudaMemcpy(arena.d_win_tgt, win_tgt_batch, bw * SLM23_MAX_SEQ_LEN * sizeof(int8_t), cudaMemcpyHostToDevice);
  cudaMemcpy(arena.d_win_len, win_len_batch, bw * sizeof(uint8_t), cudaMemcpyHostToDevice);
  cudaMemcpy(arena.d_win_trap, win_trap_batch, bw * sizeof(int8_t), cudaMemcpyHostToDevice);
  cudaMemcpy(arena.d_win_cat, win_cat_batch, bw * sizeof(uint8_t), cudaMemcpyHostToDevice);
  cudaMemcpy(arena.d_num_wins, num_wins_batch, bs * sizeof(int32_t), cudaMemcpyHostToDevice);

  const size_t smem_bytes = size_t(dna_floats) * sizeof(float);
  if (use_1k) {
    eval_streamlm_v23_kernel_1k<<<int(jobs), SLM23_GPU_THREADS, smem_bytes>>>(
        arena.d_dna, pop, B, dna_floats, hc, hl, n_max, n_init_hid, stage, ramp, base_seed,
        T, max_wins,
        arena.d_u8, arena.d_spk, arena.d_win_id, arena.d_win_start,
        arena.d_win_tgt, arena.d_win_len, arena.d_win_trap, arena.d_win_cat,
        arena.d_num_wins,
        plasticity_on, mitosis_on,
        arena.d_W_T, arena.d_S1_T, arena.d_S2_T,
        arena.d_u_all, arena.d_uid_all, arena.d_cadec_all, arena.d_rate_all, arena.d_dend_all, arena.d_s1_bits_all,
        arena.d_out);
  } else {
    eval_streamlm_v23_kernel<<<int(jobs), SLM23_GPU_THREADS, smem_bytes>>>(
        arena.d_dna, pop, B, dna_floats, hc, hl, n_max, n_init_hid, stage, ramp, base_seed,
        T, max_wins,
        arena.d_u8, arena.d_spk, arena.d_win_id, arena.d_win_start,
        arena.d_win_tgt, arena.d_win_len, arena.d_win_trap, arena.d_win_cat,
        arena.d_num_wins,
        plasticity_on, mitosis_on,
        arena.d_W_T, arena.d_S1_T, arena.d_S2_T, arena.d_out);
  }

  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    fprintf(stderr, "StreamLM v23 CUDA kernel failed: %s\n", cudaGetErrorString(err));
    return -17;
  }
  cudaMemcpy(out_res, arena.d_out, jobs * sizeof(StreamLMRolloutResultV23), cudaMemcpyDeviceToHost);
  return 0;
}

void slm23_release_gpu() {
  g_slm23_gpu.release();
  g_slm23_gpu_1k.release();
}

} // extern "C"
