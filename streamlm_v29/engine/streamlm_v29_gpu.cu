// ============================================================================
// StreamLM v29 — 10x Coalesced 128-Thread Fused CUDA Kernel (RTX 5080 sm_120)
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

#include "core/symbolic_ecology_v29.hpp"

using namespace streamlm27;

static constexpr int SLM29_GPU_THREADS      = 128;
static constexpr int SLM29_GPU_WARPS        = SLM29_GPU_THREADS / 32;
static constexpr int SLM29_GPU_MAX_NODES    = 256;
static constexpr int SLM29_GPU_WPR          = SLM29_GPU_MAX_NODES / 64;   // 4 uint64_t words
static constexpr int SLM29_GPU_W32          = SLM29_GPU_MAX_NODES / 32;   // 8 uint32_t words
static constexpr int SLM29_GPU_MAX_NODES_1K = 1024;
static constexpr int SLM29_GPU_WPR_1K       = SLM29_GPU_MAX_NODES_1K / 64; // 16 uint64_t words
static constexpr int SLM29_GPU_W32_1K       = SLM29_GPU_MAX_NODES_1K / 32; // 32 uint32_t words

struct GpuDnaViewV29 {
  int H_c, H_l;
  const float *c_w1;
  const float *c_w2;
  const float *l_w1;
  const float *l_w2;
  const float *pv_p;
  const float *dev_p;

  __device__ __forceinline__ bool is_sensory_recipient(int i, uint64_t uid_i) const {
    if (i < SLM29_N_BND) return false;
    float sens_th = slm27_clamp(dev_p[0], -3.0f, 3.0f);
    return slm27_hash_normal(uid_i, 0x5E45ULL) > sens_th;
  }

  __device__ __forceinline__ int8_t birth_weight_q(int i, int j, uint64_t uid_i, uint64_t uid_j, bool i_is_sens_rec) const {
    if (i < SLM29_N_BND || j == i) return int8_t(0);
    if (slm27_is_sensory_pre(j)) {
      if (!i_is_sens_rec) return int8_t(0);
      float sens_sig = slm27_softplus(dev_p[1]);
      return slm27_quant_int8(sens_sig * slm27_hash_normal(uid_i, uid_j));
    }
    if (j >= SLM29_N_BND) {
      float cc_p = 0.20f * slm27_sig(-dev_p[2]);
      if (slm27_hash_u01(uid_i, uid_j ^ 0xCC01ULL) < cc_p) {
        float cc_sig = 0.5f * slm27_sig(dev_p[3]);
        return slm27_quant_int8(cc_sig * slm27_hash_normal(uid_i ^ 0x99ULL, uid_j));
      }
    }
    return int8_t(0);
  }

  __device__ __forceinline__ int8_t birth_s2_q(int i, int j, bool i_is_sens_rec) const {
    if (i >= SLM29_N_BND && i != j && slm27_is_sensory_pre(j) && i_is_sens_rec) {
      return slm27_quant_int8(slm27_sig(dev_p[1]));
    }
    return int8_t(0);
  }

  __device__ __forceinline__ void eval_vertex(
      const float *u_vec, float cur_i, float x_in_i, float h_prev_i,
      float rate_i, float blood_dE, float blood_E,
      float *leak_o, float *drive_o, float &th_o,
      float &noise_o, float &rdec_o, float &trophic_o, float &dend_o, float &cadec_o) const {
    float x[SLM29_C_IN];
    #pragma unroll
    for (int k = 0; k < SLM29_U_DIM; ++k) x[k] = u_vec[k];
    x[SLM29_U_DIM + 0] = cur_i;
    x[SLM29_U_DIM + 1] = x_in_i;
    x[SLM29_U_DIM + 2] = h_prev_i;
    x[SLM29_U_DIM + 3] = rate_i;
    x[SLM29_U_DIM + 4] = blood_dE;
    x[SLM29_U_DIM + 5] = blood_E;
    x[SLM29_U_DIM + 6] = 1.0f;
    float o[SLM29_C_OUT];
    #pragma unroll
    for (int q = 0; q < SLM29_C_OUT; ++q) o[q] = 0.0f;
    for (int h = 0; h < H_c; ++h) {
      const float *wh = &c_w1[h * SLM29_C_IN];
      float z = 0.0f;
      #pragma unroll
      for (int j = 0; j < SLM29_C_IN; ++j) z = __fmaf_rn(wh[j], x[j], z);
      float a = slm27_silu(z);
      #pragma unroll
      for (int q = 0; q < SLM29_C_OUT; ++q) o[q] = __fmaf_rn(c_w2[q * H_c + h], a, o[q]);
    }
    #pragma unroll
    for (int k = 0; k < SLM29_U_DIM; ++k) {
      leak_o[k]  = slm27_sig(o[k]);
      drive_o[k] = o[SLM29_U_DIM + k];
    }
    const int ob = 2 * SLM29_U_DIM;
    th_o      = slm27_softplus(o[ob + 0]);
    float ns  = slm27_sig(o[ob + 1]);
    noise_o   = 0.08f * ns * ns;
    rdec_o    = slm27_sig(o[ob + 2]);
    trophic_o = o[ob + 3];
#ifdef SLM29_NO_DENDRITE
    dend_o    = 0.0f;
#else
    dend_o    = slm27_tanh(o[ob + 4]);
#endif
    cadec_o   = 0.90f * slm27_sig(o[ob + 5]);
  }

  __device__ __forceinline__ void eval_edge(
      float h_pre, float elig_pre, float h_post, float elig_post,
      float u_post, float cur_post, float dend_post,
      float w_ij, float s1_ij, float s2_ij, float blood_dE,
      float &dw_o, float &ds1_o, float &ds2_o) const {
    float ep_scale    = slm27_tanh(2.5f * elig_pre);
    float coact_gate  = ep_scale * slm27_tanh(2.5f * fabsf(elig_post));
    float tag_gate    = slm27_tanh(2.5f * fabsf(s1_ij));
    float active_gate = slm27_clamp(coact_gate + tag_gate, 0.0f, 1.0f);

    float x[SLM29_L_IN] = {
      h_pre, elig_pre,
      ep_scale * h_post, ep_scale * elig_post,
      ep_scale * u_post, ep_scale * cur_post, ep_scale * dend_post,
      w_ij, s1_ij, s2_ij, blood_dE, 1.0f
    };
    float xr[SLM29_L_IN] = {
      0.0f, 0.0f,
      0.0f, 0.0f,
      0.0f, 0.0f, 0.0f,
      w_ij, s1_ij, s2_ij, 0.0f, 1.0f
    };
    float o[SLM29_L_OUT] = {0.f, 0.f, 0.f};
    for (int h = 0; h < H_l; ++h) {
      const float *wh = &l_w1[h * SLM29_L_IN];
      float z = 0.0f, zr = 0.0f;
      #pragma unroll
      for (int j = 0; j < SLM29_L_IN; ++j) {
        z  = __fmaf_rn(wh[j], x[j], z);
        zr = __fmaf_rn(wh[j], xr[j], zr);
      }
      float da = slm27_silu(z) - slm27_silu(zr);
      #pragma unroll
      for (int q = 0; q < SLM29_L_OUT; ++q) o[q] = __fmaf_rn(l_w2[q * H_l + h], da, o[q]);
    }
    dw_o  = active_gate * 4.0f * slm27_tanh(o[0]);
    ds1_o = coact_gate  * 1.2f * slm27_tanh(o[1]);
    ds2_o = active_gate * 0.8f * slm27_tanh(o[2]);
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

__global__ __launch_bounds__(SLM29_GPU_THREADS, 3)
void eval_streamlm_v29_kernel(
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
    const int8_t  *__restrict__ perm_phon_batch,
    const int32_t *__restrict__ num_wins_batch,
    int plasticity_on, int mitosis_on,
    int8_t *__restrict__ d_W_T,
    float  *__restrict__ d_S1_T,
    int8_t *__restrict__ d_S2_T,
    StreamLMRolloutResultV29 *__restrict__ out_res)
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

  __shared__ float    s_x_ext[SLM29_N_BND];
  __shared__ float    s_u[SLM29_GPU_MAX_NODES * SLM29_U_DIM];
  __shared__ float    s_h[SLM29_GPU_MAX_NODES];
  __shared__ float    s_hprev[SLM29_GPU_MAX_NODES];
  __shared__ float    s_elig[SLM29_GPU_MAX_NODES];
  __shared__ float    s_elig_post[SLM29_GPU_MAX_NODES];
  __shared__ float    s_cadec[SLM29_GPU_MAX_NODES];
  __shared__ float    s_cur[SLM29_GPU_MAX_NODES];
  __shared__ float    s_rate[SLM29_GPU_MAX_NODES];
  __shared__ float    s_trophic[SLM29_GPU_MAX_NODES];
  __shared__ float    s_dend[SLM29_GPU_MAX_NODES];
  __shared__ uint64_t s_uid[SLM29_GPU_MAX_NODES];
  __shared__ uint64_t s_s1_bits[SLM29_GPU_MAX_NODES * SLM29_GPU_WPR];
  __shared__ uint64_t s_s1_row_nz[SLM29_GPU_WPR];
  __shared__ uint8_t  s_alive[SLM29_GPU_MAX_NODES];
  __shared__ uint8_t  s_sens_rec[SLM29_GPU_MAX_NODES];
  __shared__ int16_t  s_active_idx[SLM29_GPU_MAX_NODES];
  __shared__ int16_t  s_presyn_spk_idx[SLM29_GPU_MAX_NODES];
  __shared__ int16_t  s_post_elig_idx[SLM29_GPU_MAX_NODES];
  __shared__ int16_t  s_work_rows[SLM29_GPU_MAX_NODES];
  __shared__ int16_t  s_tag_rows[SLM29_GPU_MAX_NODES];
  __shared__ uint32_t s_edge_q[768];

  __shared__ uint32_t s_spk_w32[SLM29_GPU_W32];
  __shared__ uint32_t s_work_w32[SLM29_GPU_W32];
  __shared__ uint32_t s_post_w32[SLM29_GPU_W32];
  __shared__ uint32_t s_valid_post_w32[SLM29_GPU_W32];
  __shared__ uint32_t s_apop_w32[SLM29_GPU_W32];
  __shared__ uint32_t s_alive_w32[SLM29_GPU_W32];
  __shared__ float    s_wred_f0[SLM29_GPU_WARPS];
  __shared__ float    s_wred_f1[SLM29_GPU_WARPS];
  __shared__ int      s_wred_i0[SLM29_GPU_WARPS];
  __shared__ int      s_wred_i1[SLM29_GPU_WARPS];
  __shared__ float    s_wred_tr[SLM29_GPU_WARPS];
  __shared__ uint64_t s_wred_buid[SLM29_GPU_WARPS];
  __shared__ int      s_wred_bp[SLM29_GPU_WARPS];
  __shared__ uint64_t s_wred_duid[SLM29_GPU_WARPS];
  __shared__ int      s_wred_dk[SLM29_GPU_WARPS];

  __shared__ StreamLMRolloutResultV29 s_res;
  __shared__ float    s_E, s_cum_net_E, s_exported_E, s_prev_dE;
  __shared__ float    s_food_gain, s_toxin_loss, s_basal_drain, s_brain_atp, s_speak_atp, s_max_bal_err;
  __shared__ float    s_e_pre, s_inv_rms, s_mup_dw_scale, s_blood_dE, s_blood_E;
  __shared__ float    s_g_inh, s_spike_sum, s_mit_paid;
  __shared__ int      s_n_awake, s_n_hid, s_n_spk, s_n_elig_post, s_n_work, s_n_tag, s_q_cnt, s_edges_eval_tick;
  __shared__ int      s_best_p, s_dorm_k, s_do_mitosis, s_any_apop, s_list_dirty;
  __shared__ int8_t   s_perm_phon[SLM29_N_PHON];
  __shared__ int8_t   s_inv_perm[SLM29_N_PHON];
  __shared__ float    s_prev_a[SLM29_N_PHON];
  __shared__ float    s_step_prog, s_win_tox_used, s_win_pending_gain, s_win_pending_loss, s_win_hit_energy, s_win_tot_energy, s_win_trap_energy;
  __shared__ float    s_max_clamp, s_nursery_dom_sum, s_known1h_dom_sum;
  __shared__ int      s_last_seen_win, s_curr_win_step;
  __shared__ int      s_curr_win_spoke, s_keep_alive;
  __shared__ float    s_lat_sum, s_lat_2hop_sum, s_lat_3hop_sum, s_lat_2hop_late_sum, s_lat_3hop_late_sum;
  __shared__ int      s_lat_cnt, s_lat_2hop_cnt, s_lat_3hop_cnt, s_lat_2hop_late_cnt, s_lat_3hop_late_cnt;
  __shared__ long long s_skip_fwd_sum, s_tiles_tot_sum, s_plast_eval_sum, s_plast_tot_sum, s_hid_fire_sum;

  // Load exact DNA size into dynamic shared memory (~2 KB at H=16)
  const float *src_dna = &pop_dna[size_t(cand_id) * dna_floats];
  for (int i = tid; i < dna_floats; i += SLM29_GPU_THREADS) {
    s_dna_buf[i] = src_dna[i];
  }
  __syncthreads();

  const int n_cw1 = hc * SLM29_C_IN;
  const int n_cw2 = SLM29_C_OUT * hc;
  const int n_lw1 = hl * SLM29_L_IN;
  const int n_lw2 = SLM29_L_OUT * hl;
  GpuDnaViewV29 dna;
  dna.H_c   = hc;
  dna.H_l   = hl;
  dna.c_w1  = s_dna_buf;
  dna.c_w2  = dna.c_w1 + n_cw1;
  dna.l_w1  = dna.c_w2 + n_cw2;
  dna.l_w2  = dna.l_w1 + n_lw1;
  dna.pv_p  = dna.l_w2 + n_lw2;
  dna.dev_p = dna.pv_p + 2;

  const StreamLMEnergyConfigV29 ecfg = stage_energy_config_v29(stage, ramp);
  const uint64_t life_seed = slm27_stream_seed(base_seed, b_id);
  const uint64_t bseed     = life_seed ? life_seed : 0x123456789abcdef1ULL;
  const int n_init = (SLM29_N_BND + n_init_hid > n_max) ? n_max : (SLM29_N_BND + n_init_hid);
  const int wpr = (n_max + 63) / 64;
  const int w32 = (n_max + 31) / 32;

  for (int i = tid; i < n_max; i += SLM29_GPU_THREADS) {
    s_alive[i]     = (i < n_init) ? uint8_t(1) : uint8_t(0);
    for (int k = 0; k < SLM29_U_DIM; ++k) s_u[i * SLM29_U_DIM + k] = 0.0f;
    s_h[i]         = 0.0f;
    s_hprev[i]     = 0.0f;
    s_elig[i]      = 0.0f;
    s_elig_post[i] = 0.0f;
    s_cadec[i]     = 0.45f;
    s_cur[i]       = 0.0f;
    s_rate[i]      = 0.0f;
    s_trophic[i]   = 0.0f;
    s_dend[i]      = 0.0f;
    uint64_t u_i   = slm27_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    s_uid[i]       = u_i;
    s_sens_rec[i]  = dna.is_sensory_recipient(i, u_i) ? uint8_t(1) : uint8_t(0);
    for (int w = 0; w < SLM29_GPU_WPR; ++w) s_s1_bits[i * SLM29_GPU_WPR + w] = 0ULL;
  }
  if (tid < SLM29_GPU_WPR) s_s1_row_nz[tid] = 0ULL;
  if (tid < SLM29_GPU_W32) {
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
    for (int i = tid; i < n_max; i += SLM29_GPU_THREADS) {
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
    s_res = StreamLMRolloutResultV29{};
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
    for (int m = 0; m < SLM29_N_PHON; ++m) {
      s_prev_a[m] = 0.0f;
      s_inv_perm[m] = int8_t(m);
    }
    const int8_t *p_src = &perm_phon_batch[size_t(b_id) * SLM29_N_PHON];
    for (int m = 0; m < SLM29_N_PHON; ++m) {
      int8_t g = p_src[m];
      s_perm_phon[m] = g;
      if (g >= 0 && g < SLM29_N_PHON) s_inv_perm[g] = int8_t(m);
    }
    s_step_prog        = 0.0f;
    s_win_tox_used     = 0.0f;
    s_win_pending_gain = 0.0f;
    s_win_pending_loss = 0.0f;
    s_win_hit_energy   = 0.0f;
    s_win_tot_energy  = 0.0f;
    s_win_trap_energy = 0.0f;
    s_max_clamp       = 0.0f;
    s_nursery_dom_sum = 0.0f;
    s_known1h_dom_sum = 0.0f;
    s_last_seen_win   = -1;
    s_curr_win_step   = 0;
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
    s_n_hid   = na - SLM29_N_BND;
  }
  __syncthreads();

  const uint8_t *u8_seq        = &u8_batch[size_t(b_id) * T];
  const float   *spk_seq       = &spk_batch[size_t(b_id) * T * 4];
  const int16_t *win_id_seq    = &win_id_batch[size_t(b_id) * T];
  const int16_t *win_start_seq = &win_start_batch[size_t(b_id) * max_wins];
  const int8_t  *win_tgt_seq   = &win_tgt_batch[size_t(b_id) * max_wins * SLM29_MAX_SEQ_LEN];
  const uint8_t *win_len_seq   = &win_len_batch[size_t(b_id) * max_wins];
  const int8_t  *win_trap_seq  = &win_trap_batch[size_t(b_id) * max_wins];
  const uint8_t *win_cat_seq   = &win_cat_batch[size_t(b_id) * max_wins];
  const int      num_wins      = int(num_wins_batch[b_id]);
  const int      n_tiles       = n_max / SLM29_TILE;

  for (int t = 0; t < T; ++t) {
    // ------------------------------------------------------------------------
    // Step 1A: Parallel h->h_prev, elig update, e_pre/e_elig_pre reduction,
    //          and warp-ballot bitmasks for active spikes & work rows!
    // ------------------------------------------------------------------------
    float loc_epre = 0.0f;
    float loc_eelig = 0.0f;
    for (int base = 0; base < n_max; base += SLM29_GPU_THREADS) {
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
        float el = slm27_clamp(__fmaf_rn(s_cadec[i], s_elig[i], hp), 0.0f, 2.5f);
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
        if (w_idx < SLM29_GPU_W32) {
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
          if (pcat == SLM29_WIN_UNKNOWN) {
            if (s_win_tot_energy < 0.15f) s_res.unknown_silent++;
          } else {
            float dom = (s_win_tot_energy > 1e-6f) ? (s_win_hit_energy / s_win_tot_energy) : 0.0f;
            if (pcat == SLM29_WIN_NURSERY) s_nursery_dom_sum += dom;
            else if (pcat == SLM29_WIN_KNOWN_1HOP) s_known1h_dom_sum += dom;
            bool win_ok = (pL == 1)
                ? (s_win_hit_energy >= 0.50f && s_win_hit_energy > 0.50f * s_win_tot_energy)
                : (pL >= 2 && s_curr_win_step == pL && s_win_hit_energy > 0.50f * s_win_tot_energy);
            if (win_ok) {
              if (pcat == SLM29_WIN_NURSERY)              s_res.nursery_ok++;
              else if (pcat == SLM29_WIN_KNOWN_1HOP)      s_res.known_1hop_ok++;
              else if (pcat == SLM29_WIN_POST_MUT)        s_res.post_mut_ok++;
              else if (pcat == SLM29_WIN_FLOW_2HOP)       s_res.flow_2hop_ok++;
              else if (pcat == SLM29_WIN_FLOW_3HOP)       s_res.flow_3hop_ok++;
              else if (pcat == SLM29_WIN_FLOW_2HOP_LATE)  s_res.flow_2hop_late_ok++;
              else if (pcat == SLM29_WIN_FLOW_3HOP_LATE)  s_res.flow_3hop_late_ok++;
              else if (pcat == SLM29_WIN_MULTI_TRUST)     s_res.trust_ok++;
              else if (pcat == SLM29_WIN_NEW_SPEAKER)     s_res.new_spk_ok++;
              else if (pcat == SLM29_WIN_SPOOF_ATTACK)    s_res.spoof_ok++;
              else if (pcat == SLM29_WIN_COMP_2FAC)       s_res.comp_ok++;
              if (pcat == SLM29_WIN_KNOWN_1HOP || pcat == SLM29_WIN_POST_MUT) {
                if (pL == 1) s_res.seq_l1_ok++;
                else if (pL == 2) s_res.seq_l2_ok++;
                else if (pL == 3) s_res.seq_l3_ok++;
              }
            } else if (s_win_trap_energy >= 0.50f && s_win_trap_energy > 0.50f * s_win_tot_energy) {
              if (pcat == SLM29_WIN_POST_MUT)          s_res.post_mut_stale++;
              else if (pcat == SLM29_WIN_MULTI_TRUST)  s_res.trust_liar_trap++;
              else if (pcat == SLM29_WIN_SPOOF_ATTACK) s_res.spoof_trapped++;
            }
          }
        }
        if (wid >= 0 && wid < num_wins) {
          s_curr_win_step    = 0;
          s_step_prog        = 0.0f;
          s_win_tox_used     = 0.0f;
          s_win_pending_gain = 0.0f;
          s_win_pending_loss = 0.0f;
          s_win_hit_energy   = 0.0f;
          s_win_tot_energy  = 0.0f;
          s_win_trap_energy = 0.0f;
          s_curr_win_spoke  = 0;
          uint8_t cat = win_cat_seq[wid];
          int L = int(win_len_seq[wid]);
          if (cat == SLM29_WIN_NURSERY)              s_res.nursery_tot++;
          else if (cat == SLM29_WIN_KNOWN_1HOP)      s_res.known_1hop_tot++;
          else if (cat == SLM29_WIN_UNKNOWN)         s_res.unknown_tot++;
          else if (cat == SLM29_WIN_POST_MUT)        s_res.post_mut_tot++;
          else if (cat == SLM29_WIN_FLOW_2HOP)       s_res.flow_2hop_tot++;
          else if (cat == SLM29_WIN_FLOW_3HOP)       s_res.flow_3hop_tot++;
          else if (cat == SLM29_WIN_FLOW_2HOP_LATE)  s_res.flow_2hop_late_tot++;
          else if (cat == SLM29_WIN_FLOW_3HOP_LATE)  s_res.flow_3hop_late_tot++;
          else if (cat == SLM29_WIN_MULTI_TRUST)     s_res.trust_tot++;
          else if (cat == SLM29_WIN_NEW_SPEAKER)     s_res.new_spk_tot++;
          else if (cat == SLM29_WIN_SPOOF_ATTACK)    s_res.spoof_tot++;
          else if (cat == SLM29_WIN_COMP_2FAC)       s_res.comp_tot++;
          if (cat == SLM29_WIN_KNOWN_1HOP || cat == SLM29_WIN_POST_MUT) {
            if (L == 1) s_res.seq_l1_tot++;
            else if (L == 2) s_res.seq_l2_tot++;
            else if (L == 3) s_res.seq_l3_tot++;
          }
        }
        s_last_seen_win = wid;
      }

      bool in_win_in = (wid >= 0 && wid < num_wins);
      uint8_t u8 = u8_seq[t];
      if (u8 != 0) slm27_encode_cochlea(u8, s_x_ext);
      else         slm27_encode_cochlea_chord(s_prev_a, s_perm_phon, s_x_ext);
      int act_in = (!in_win_in && u8 != 0) ? slm27_action_index_of_byte(u8) : -1;
      int m_rehear = (act_in >= 0) ? int(s_inv_perm[act_in]) : -1;
      for (int m = 0; m < SLM29_N_PHON; ++m) {
        s_x_ext[SLM29_OFF_PHON + m] = (m_rehear == m) ? 1.0f : 0.0f;
        if (in_win_in || u8 == 0) {
          float ac = fabsf(s_x_ext[SLM29_OFF_PHON + m]);
          if (ac > s_max_clamp) s_max_clamp = ac;
        }
      }
      const float *sv = &spk_seq[size_t(t) * 4];
      for (int s = 0; s < SLM29_N_SPK; ++s) s_x_ext[SLM29_OFF_SPK + s] = sv[s];
      slm27_encode_chord_prop(s_prev_a, &s_x_ext[SLM29_OFF_PROP]);
      s_x_ext[SLM29_IDX_GLOT] = 0.0f;
      s_blood_dE = slm27_tanh(s_prev_dE * 0.1f);
      s_blood_E  = slm27_clamp((s_E - ecfg.E_init) / ecfg.E_init, -1.0f, 2.0f);
    }
    __syncthreads();

    if (tid == 0) {
      float e_pre = s_wred_f0[0] + s_wred_f0[1] + s_wred_f0[2] + s_wred_f0[3];
      float e_elig_pre = s_wred_f1[0] + s_wred_f1[1] + s_wred_f1[2] + s_wred_f1[3];
      s_e_pre        = e_pre;
      s_inv_rms      = 1.0f / sqrtf(e_pre + 1.0f);
      s_mup_dw_scale = 1.0f / sqrtf(e_elig_pre + 1.0f);

      int n_spk = 0, n_work = 0, n_tag = 0, sk_f = 0;
      const uint32_t *rnz32 = reinterpret_cast<const uint32_t*>(s_s1_row_nz);
      for (int w = 0; w < w32; ++w) {
        uint32_t sm = s_spk_w32[w];
        if ((sm & 0xFFFFu) == 0u) sk_f++;
        if ((sm >> 16) == 0u)     sk_f++;
        while (sm) {
          int bit = __ffs(static_cast<int>(sm)) - 1;
          sm &= (sm - 1u);
          s_presyn_spk_idx[n_spk++] = int16_t((w << 5) + bit);
        }
        uint32_t wm  = s_work_w32[w];
        uint32_t rnz = rnz32[w];
        uint32_t cm  = wm & ~rnz;
        uint32_t tm  = wm & rnz;
        while (cm) {
          int bit = __ffs(static_cast<int>(cm)) - 1;
          cm &= (cm - 1u);
          s_work_rows[n_work++] = int16_t((w << 5) + bit);
        }
        while (tm) {
          int bit = __ffs(static_cast<int>(tm)) - 1;
          tm &= (tm - 1u);
          s_tag_rows[n_tag++] = int16_t((w << 5) + bit);
        }
      }
      s_n_spk          = n_spk;
      s_n_work         = n_work;
      s_n_tag          = n_tag;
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
    const float cur_scale = SLM29_Q_INV * s_inv_rms;
    for (int ai = tid; ai < n_awake_now; ai += SLM29_GPU_THREADS) {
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
    for (int base = 0; base < n_max; base += SLM29_GPU_THREADS) {
      int i = base + tid;
      bool is_pe = false;
      bool is_apop = false;
      if (i < n_max) {
        bool is_cort = (i >= SLM29_N_BND);
        if (s_alive[i]) {
          float x_in = is_cort ? 0.0f : s_x_ext[i];
          float *u_vec = &s_u[i * SLM29_U_DIM];
          float leak[SLM29_U_DIM], drv[SLM29_U_DIM];
          float th, namp, rdec, tr, dn, cdec;
          dna.eval_vertex(u_vec, s_cur[i], x_in, s_hprev[i], s_rate[i], s_blood_dE, s_blood_E,
                          leak, drv, th, namp, rdec, tr, dn, cdec);
          float eps = slm27_hash_normal(s_uid[i], uint64_t(t) + 1ULL);
          float un = slm27_clamp(__fmaf_rn(1.0f - leak[0], u_vec[0], s_cur[i] + x_in + __fmaf_rn(namp, eps, drv[0])), -5.0f, 5.0f);
          u_vec[0] = un;
          #pragma unroll
          for (int k = 1; k < SLM29_U_DIM; ++k) {
            u_vec[k] = slm27_clamp(__fmaf_rn(1.0f - leak[k], u_vec[k], drv[k]), -5.0f, 5.0f);
          }
          float th_eff = is_cort ? (th + g_inh_cur) : th;
          float cort_gain = is_cort ? (1.0f + g_inh_cur) : 1.0f;
          float hn = (un > th_eff) ? slm27_tanh((un - th_eff) * cort_gain) : 0.0f;

          float th_ca   = th_eff * slm27_sig(-2.0f * dn);
          float un_ex   = fabsf(un) - th_ca;
          float post_ca = (un_ex > 0.0f) ? copysignf(slm27_tanh(un_ex), un) : 0.0f;
          float ep = slm27_clamp(__fmaf_rn(cdec, s_elig_post[i], post_ca), -2.5f, 2.5f);
          if (fabsf(ep) < 0.16f) ep = 0.0f;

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
          is_pe = (ep != 0.0f && slm27_is_plastic_post(i));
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
      bool is_vp   = (i < n_max && s_alive[i] != 0 && slm27_is_plastic_post(i));
      uint32_t pe_m   = __ballot_sync(0xFFFFFFFFu, is_pe);
      uint32_t vp_m   = __ballot_sync(0xFFFFFFFFu, is_vp);
      uint32_t apop_m = __ballot_sync(0xFFFFFFFFu, is_apop);
      if (lane == 0) {
        int w_idx = (base + tid) >> 5;
        if (w_idx < SLM29_GPU_W32) {
          s_post_w32[w_idx]       = pe_m;
          s_valid_post_w32[w_idx] = vp_m;
          s_apop_w32[w_idx]       = apop_m;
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
        float pv_k_star = float(SLM29_TILE) * expf(slm27_clamp(dna.pv_p[0], -4.0f, 4.0f));
        float pv_eta    = 0.12f * slm27_sig(dna.pv_p[1]);
        float dg_inh = slm27_clamp(pv_eta * logf((float(hid_fire) + 0.25f * pv_k_star) / (1.25f * pv_k_star)), -0.02f, 0.35f);
        s_g_inh = slm27_clamp(s_g_inh + dg_inh, 0.0f, 8.0f);
      }
      s_n_elig_post   = np;
      s_spike_sum     = spk_sum;
      s_hid_fire_sum += hid_fire;
      s_edges_eval_tick = 0;
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // Step 4: 2D Flattened Coact + Bitset-Compacted Dense 128-Thread Queue!
    //         (100% 32/32 warp lane utilization, 0 empty column scans)
    // ------------------------------------------------------------------------
    const int n_elig_post_now = s_n_elig_post;
    const int n_work_now      = s_n_work;
    const int n_tag_now       = s_n_tag;
    if (plasticity_on && (n_work_now > 0 || n_tag_now > 0)) {
      const float dw_scale = s_mup_dw_scale;
      int loc_eval = 0;

      // Pass 4A: All !has_s1 coact-only pairs flattened across all 128 threads
      if (n_work_now > 0 && n_elig_post_now > 0) {
        const int total_coact = n_work_now * n_elig_post_now;
        for (int pair = tid; pair < total_coact; pair += SLM29_GPU_THREADS) {
          int r  = pair / n_elig_post_now;
          int qi = pair - r * n_elig_post_now;
          int j  = int(s_work_rows[r]);
          int i  = int(s_post_elig_idx[qi]);
          if (i == j) continue;
          float ej = s_elig[j];
          float hp = s_hprev[j];
          int8_t *wj  = &W_T[size_t(j) * n_max];
          float  *s1j = &S1_T[size_t(j) * n_max];
          int8_t *s2j = &S2_T[size_t(j) * n_max];
          float w_old  = slm27_dequant_int8(wj[i]);
          float s1_old = s1j[i];
          float s2_old = slm27_dequant_int8(s2j[i]);
          float dw, ds1, ds2;
          dna.eval_edge(hp, ej, s_h[i], s_elig_post[i], s_u[i * SLM29_U_DIM], s_cur[i], s_dend[i],
                        w_old, s1_old, s2_old, s_blood_dE, dw, ds1, ds2);
          wj[i]  = slm27_quant_int8(w_old + dw_scale * dw);
          float s1_raw = slm27_clamp(__fmaf_rn(0.965f, s1_old, ds1), -4.0f, 4.0f);
          float s1_new = (fabsf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
          s1j[i] = s1_new;
          s2j[i] = slm27_quant_int8(s2_old + ds2);
          if (s1_new != 0.0f) {
            unsigned int *rb32 = reinterpret_cast<unsigned int*>(&s_s1_bits[j * SLM29_GPU_WPR]);
            atomicOr(&rb32[i >> 5], 1u << (i & 31));
          }
          loc_eval++;
        }
      }

      // Pass 4B: Bitset-compacted dense 128-thread queue for S1-tagged rows
      if (n_tag_now > 0) {
        if (tid == 0) s_q_cnt = 0;
        __syncthreads();
        const int total_tw = n_tag_now * w32;
        for (int tw_base = 0; tw_base < total_tw; tw_base += 16) {
          if (tid < 16) {
            int tw = tw_base + tid;
            uint32_t m = 0u;
            int j = 0, w = 0;
            if (tw < total_tw) {
              int r = tw / w32;
              w = tw - r * w32;
              j = int(s_tag_rows[r]);
              unsigned int *rb32 = reinterpret_cast<unsigned int*>(&s_s1_bits[j * SLM29_GPU_WPR]);
              uint32_t old_rb = rb32[w];
              rb32[w] = 0u;
              uint32_t co_m = (s_elig[j] != 0.0f) ? s_post_w32[w] : 0u;
              m = (old_rb | co_m) & s_valid_post_w32[w];
              if ((j >> 5) == w) m &= ~(1u << (j & 31));
            }
            int cnt = __popc(m);
            int base_off = (cnt > 0) ? atomicAdd(&s_q_cnt, cnt) : 0;
            while (m) {
              int bit = __ffs(static_cast<int>(m)) - 1;
              m &= (m - 1u);
              int i = (w << 5) + bit;
              s_edge_q[base_off++] = (uint32_t(j) << 16) | uint32_t(i);
            }
          }
          __syncthreads();

          int q_now = s_q_cnt;
          bool is_last = (tw_base + 16 >= total_tw);
          if (q_now >= 256 || (is_last && q_now > 0)) {
            for (int qi = tid; qi < q_now; qi += SLM29_GPU_THREADS) {
              uint32_t packed = s_edge_q[qi];
              int j = int(packed >> 16);
              int i = int(packed & 0xFFFFu);
              float ej = s_elig[j];
              float hp = s_hprev[j];
              int8_t *wj  = &W_T[size_t(j) * n_max];
              float  *s1j = &S1_T[size_t(j) * n_max];
              int8_t *s2j = &S2_T[size_t(j) * n_max];
              float w_old  = slm27_dequant_int8(wj[i]);
              float s1_old = s1j[i];
              float s2_old = slm27_dequant_int8(s2j[i]);
              float dw, ds1, ds2;
              dna.eval_edge(hp, ej, s_h[i], s_elig_post[i], s_u[i * SLM29_U_DIM], s_cur[i], s_dend[i],
                            w_old, s1_old, s2_old, s_blood_dE, dw, ds1, ds2);
              wj[i]  = slm27_quant_int8(w_old + dw_scale * dw);
              float s1_raw = slm27_clamp(__fmaf_rn(0.965f, s1_old, ds1), -4.0f, 4.0f);
              float s1_new = (fabsf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
              s1j[i] = s1_new;
              s2j[i] = slm27_quant_int8(s2_old + ds2);
              if (s1_new != 0.0f) {
                unsigned int *rb32 = reinterpret_cast<unsigned int*>(&s_s1_bits[j * SLM29_GPU_WPR]);
                atomicOr(&rb32[i >> 5], 1u << (i & 31));
              }
              loc_eval++;
            }
            __syncthreads();
            if (tid == 0) s_q_cnt = 0;
            __syncthreads();
          }
        }
      }
      loc_eval = warp_reduce_sum_i(loc_eval);
      if (lane == 0) s_wred_i0[wid_w] = loc_eval;
      __syncthreads();

      // Parallel 1-cycle rebuild of s_s1_row_nz across all 128 threads via warp ballot!
      uint32_t *row_nz32 = reinterpret_cast<uint32_t*>(s_s1_row_nz);
      for (int base = 0; base < n_max; base += SLM29_GPU_THREADS) {
        int j = base + tid;
        bool any_s1 = false;
        if (j < n_max) {
          uint64_t acc = 0ULL;
          const uint64_t *rb = &s_s1_bits[j * SLM29_GPU_WPR];
          for (int w = 0; w < wpr; ++w) acc |= rb[w];
          any_s1 = (acc != 0ULL);
        }
        uint32_t rm = __ballot_sync(0xFFFFFFFFu, any_s1);
        if (lane == 0) {
          int w32_idx = (base + tid) >> 5;
          if (w32_idx < SLM29_GPU_W32) row_nz32[w32_idx] = rm;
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
        for (int w = 0; w < SLM29_GPU_WARPS; ++w) {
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
        const int pool_cap = (n_max - SLM29_N_BND > 16) ? (n_max - SLM29_N_BND) : 16;
        const float eff_mit_cost = ecfg.mitosis_cost / float(pool_cap);
        if (best_p >= 0 && dorm_k >= 0 && s_E >= eff_mit_cost) {
          s_best_p     = best_p;
          s_dorm_k     = dorm_k;
          s_do_mitosis = 1;
          s_mit_paid   = eff_mit_cost;
          s_list_dirty = 1;
          s_alive[dorm_k] = uint8_t(1);
          for (int k = 0; k < SLM29_U_DIM; ++k) s_u[dorm_k * SLM29_U_DIM + k] = 0.0f;
          s_h[dorm_k] = s_hprev[dorm_k] = s_elig[dorm_k] = s_elig_post[dorm_k] = s_cur[dorm_k] = 0.0f;
          s_cadec[dorm_k] = 0.45f;
          s_rate[dorm_k] = s_trophic[dorm_k] = s_dend[dorm_k] = 0.0f;
          s_uid[dorm_k] = slm27_mix64(s_uid[best_p] ^ ((uint64_t(t) + 1ULL) * 0x9e3779b97f4a7c15ULL));
          bool dk_sr = dna.is_sensory_recipient(dorm_k, s_uid[dorm_k]);
          s_sens_rec[dorm_k] = dk_sr ? uint8_t(1) : uint8_t(0);
          for (int w = 0; w < SLM29_GPU_WPR; ++w) s_s1_bits[dorm_k * SLM29_GPU_WPR + w] = 0ULL;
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
      for (int m = tid; m < n_max; m += SLM29_GPU_THREADS) {
        W_T[size_t(dorm_k) * n_max + m]  = int8_t(0);
        S1_T[size_t(dorm_k) * n_max + m] = 0.0f;
        S2_T[size_t(dorm_k) * n_max + m] = int8_t(0);
        S1_T[size_t(m) * n_max + dorm_k] = 0.0f;
        S2_T[size_t(m) * n_max + dorm_k] = dna.birth_s2_q(dorm_k, m, dk_sr);
        if (s_alive[m] && m != dorm_k) {
          if (slm27_is_sensory_pre(m) && !dk_sr) {
            W_T[size_t(m) * n_max + dorm_k] = int8_t(0);
          } else {
            float jit = (slm27_is_sensory_pre(m) && dk_sr) ? (0.15f * slm27_hash_normal(u_dk, s_uid[m])) : 0.0f;
            float w_par = slm27_dequant_int8(W_T[size_t(m) * n_max + best_p]);
            W_T[size_t(m) * n_max + dorm_k] = slm27_quant_int8(0.5f * w_par + jit);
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
          if (i < SLM29_N_BND || i == dorm_k) continue;
          if (tid == 0) {
            s_alive[i] = uint8_t(0);
            for (int k = 0; k < SLM29_U_DIM; ++k) s_u[i * SLM29_U_DIM + k] = 0.0f;
            s_h[i] = s_hprev[i] = s_elig[i] = s_elig_post[i] = s_cur[i] = s_rate[i] = s_trophic[i] = s_dend[i] = 0.0f;
            for (int ww = 0; ww < SLM29_GPU_WPR; ++ww) s_s1_bits[i * SLM29_GPU_WPR + ww] = 0ULL;
            s_s1_row_nz[i >> 6] &= ~(1ULL << (i & 63));
            s_res.apoptosis_total++;
            s_n_hid--;
          }
          const int iw = i >> 6;
          const uint64_t imask = ~(1ULL << (i & 63));
          for (int m = tid; m < n_max; m += SLM29_GPU_THREADS) {
            W_T[size_t(i) * n_max + m]  = int8_t(0); W_T[size_t(m) * n_max + i]  = int8_t(0);
            S1_T[size_t(i) * n_max + m] = 0.0f;      S1_T[size_t(m) * n_max + i] = 0.0f;
            S2_T[size_t(i) * n_max + m] = int8_t(0); S2_T[size_t(m) * n_max + i] = int8_t(0);
            if (s_s1_bits[m * SLM29_GPU_WPR + iw] & ~imask) {
              s_s1_bits[m * SLM29_GPU_WPR + iw] &= imask;
            }
          }
          __syncthreads();
        }
      }
      // Parallel rebuild of s_s1_row_nz after apoptosis
      uint32_t *row_nz32 = reinterpret_cast<uint32_t*>(s_s1_row_nz);
      for (int base = 0; base < n_max; base += SLM29_GPU_THREADS) {
        int j = base + tid;
        bool any_s1 = false;
        if (j < n_max) {
          uint64_t acc = 0ULL;
          const uint64_t *rb = &s_s1_bits[j * SLM29_GPU_WPR];
          for (int ww = 0; ww < wpr; ++ww) acc |= rb[ww];
          any_s1 = (acc != 0ULL);
        }
        uint32_t rm = __ballot_sync(0xFFFFFFFFu, any_s1);
        if (lane == 0) {
          int w32_idx = (base + tid) >> 5;
          if (w32_idx < SLM29_GPU_W32) row_nz32[w32_idx] = rm;
        }
      }
      __syncthreads();
    }

    if (s_list_dirty) {
      for (int base = 0; base < n_max; base += SLM29_GPU_THREADS) {
        int i = base + tid;
        bool al = (i < n_max && s_alive[i] != 0);
        uint32_t am = __ballot_sync(0xFFFFFFFFu, al);
        if (lane == 0) {
          int w_idx = (base + tid) >> 5;
          if (w_idx < SLM29_GPU_W32) s_alive_w32[w_idx] = am;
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

      const float hid_frac   = float(n_hid) / float((n_max - SLM29_N_BND) > 0 ? (n_max - SLM29_N_BND) : 1);
      const float mean_spk   = spike_sum / float(s_n_awake > 0 ? s_n_awake : 1);
      const float fire_frac  = float(s_n_spk) / float(s_n_awake > 0 ? s_n_awake : 1);
      const float plast_load = float(s_edges_eval_tick) / float(s_n_awake > 0 ? s_n_awake : 1);
      const float step_atp   = ecfg.c_hid_maint * hid_frac
                             + ecfg.c_spike_atp * mean_spk
                             + ecfg.c_vesicle_atp * fire_frac
                             + ecfg.c_plast_atp * plast_load
                             + mit_paid;

      int wid = int(win_id_seq[t]);
      bool in_win = (wid >= 0 && wid < num_wins);
      uint8_t u8_out  = u8_seq[t];
      bool can_speak  = (u8_out == 0) || in_win;
      if (in_win && can_speak) s_res.win_vocalizable_ticks++;
      float glot_raw  = 1.0f + s_h[SLM29_IDX_GLOT];
      float glot_gain = (glot_raw > 0.0f) ? glot_raw : 0.0f;
      float a_sum     = 0.0f;
      for (int m = 0; m < SLM29_N_PHON; ++m) {
        float u_m = s_u[(SLM29_OFF_PHON + m) * SLM29_U_DIM];
        float am  = can_speak ? float(slm27_vocal_chord_amp(Real(u_m), ecfg.speak_th, Real(glot_gain))) : 0.0f;
        s_prev_a[m] = am;
        a_sum += am;
      }

      float R_gain = 0.0f, R_loss = 0.0f;
      if (!in_win) {
        s_res.prose_ticks++;
        if (a_sum < 0.05f) s_res.prose_silent_ticks++;
      } else {
        s_win_tot_energy += a_sum;
        int L = int(win_len_seq[wid]);
        uint8_t cat = win_cat_seq[wid];
        if (!s_curr_win_spoke && a_sum >= 0.10f) {
          s_curr_win_spoke = 1;
          int lat = t - int(win_start_seq[wid]);
          s_lat_sum += float(lat);
          s_lat_cnt += 1;
          if (cat == SLM29_WIN_FLOW_2HOP) { s_lat_2hop_sum += float(lat); s_lat_2hop_cnt += 1; }
          else if (cat == SLM29_WIN_FLOW_3HOP) { s_lat_3hop_sum += float(lat); s_lat_3hop_cnt += 1; }
          else if (cat == SLM29_WIN_FLOW_2HOP_LATE) { s_lat_2hop_late_sum += float(lat); s_lat_2hop_late_cnt += 1; }
          else if (cat == SLM29_WIN_FLOW_3HOP_LATE) { s_lat_3hop_late_sum += float(lat); s_lat_3hop_late_cnt += 1; }
        }
        float tick_gain = 0.0f, tick_loss = 0.0f;
        if (L == 0) {
          if (ecfg.E_toxin > 0.0f) {
            float rem_tox = ecfg.E_toxin - s_win_tox_used;
            if (rem_tox < 0.0f) rem_tox = 0.0f;
            float tox_this = ecfg.E_toxin * a_sum;
            if (tox_this > rem_tox) tox_this = rem_tox;
            s_win_tox_used += tox_this;
            tick_loss = tox_this;
          } else {
            tick_gain = 0.0f;
            tick_loss = 0.0f;
          }
        } else if (L == 1) {
          int tgt_g = int(win_tgt_seq[wid * SLM29_MAX_SEQ_LEN + 0]);
          int m_star = (tgt_g >= 0 && tgt_g < SLM29_N_PHON) ? int(s_inv_perm[tgt_g]) : -1;
          float a_hit = (m_star >= 0) ? s_prev_a[m_star] : 0.0f;
          float a_off = a_sum - a_hit;
          if (a_off < 0.0f) a_off = 0.0f;
          s_win_hit_energy += a_hit;
          int trap_g = int(win_trap_seq[wid]);
          if (trap_g >= 0 && trap_g < SLM29_N_PHON) {
            s_win_trap_energy += s_prev_a[int(s_inv_perm[trap_g])];
          }
          float e_win = float(food_for_window_cat_v29(ecfg, cat));
          float d_rate = float(dissonance_rate_v29(ecfg, cat, 1, stage, ramp));
          if (stage == 0 && ramp < 0.5f) {
            float rem = 1.0f - s_step_prog;
            if (rem > 1e-6f) {
              float purity = a_hit / (a_sum + 0.10f);
              float a_cap  = (2.0f * a_hit < 1.0f) ? (2.0f * a_hit) : 1.0f;
              float fu     = 0.28f * purity * a_cap;
              if (fu > rem) fu = rem;
              s_step_prog += fu;
              tick_gain = e_win * fu;
            }
            tick_loss = ecfg.E_toxin * a_off;
          } else if (cat == SLM29_WIN_NURSERY) {
            float rem_frac = 1.0f - s_step_prog;
            if (rem_frac > 1e-6f) {
              float purity = a_hit / (a_sum + 0.10f);
              float a_cap  = (2.0f * a_hit < 1.0f) ? (2.0f * a_hit) : 1.0f;
              float frac_used = purity * a_cap;
              if (frac_used > rem_frac) frac_used = rem_frac;
              s_step_prog += frac_used;
              tick_gain = e_win * frac_used;
            }
            tick_loss = 0.0f;
          } else {
            float rem = 1.0f - s_step_prog;
            if (rem > 1e-6f) {
              float hit_used = (a_hit < rem) ? a_hit : rem;
              s_step_prog += hit_used;
              tick_gain = e_win * hit_used;
              tick_loss = d_rate * a_off;
            } else {
              tick_loss = 0.5f * d_rate * a_sum;
            }
          }
        } else {
          float e_win = float(food_for_window_cat_v29(ecfg, cat));
          float d_rate = float(dissonance_rate_v29(ecfg, cat, L, stage, ramp));
          if (s_curr_win_step < L) {
            int tgt_g = int(win_tgt_seq[wid * SLM29_MAX_SEQ_LEN + s_curr_win_step]);
            int m_star = (tgt_g >= 0 && tgt_g < SLM29_N_PHON) ? int(s_inv_perm[tgt_g]) : -1;
            float a_hit = (m_star >= 0) ? s_prev_a[m_star] : 0.0f;
            float a_off = a_sum - a_hit;
            if (a_off < 0.0f) a_off = 0.0f;
            s_win_hit_energy += a_hit;
            if (stage == 0 && ramp < 0.5f) {
              float purity = a_hit / (a_sum + 0.10f);
              s_step_prog += purity * a_hit;
              tick_loss = ecfg.E_toxin * a_off;
            } else {
              s_step_prog += a_hit;
              tick_loss = d_rate * a_off;
            }
            if (s_step_prog >= 1.0f) {
              s_curr_win_step++;
              s_step_prog = 0.0f;
              if (s_curr_win_step == L) {
                tick_gain = float(seq_terminal_food_v29(Real(e_win), L));
              }
            }
          } else {
            tick_loss = float(extra_babble_loss_v29(ecfg, L, stage, ramp)) * a_sum;
          }
        }
        s_win_pending_gain += tick_gain;
        s_win_pending_loss += tick_loss;
        bool is_win_end = (t + 1 == T) || (int(win_id_seq[t + 1]) != wid);
        if (is_win_end) {
          R_gain = s_win_pending_gain;
          R_loss = s_win_pending_loss;
          s_win_pending_gain = 0.0f;
          s_win_pending_loss = 0.0f;
        }
      }

      float spk_cost = ecfg.C_speak_ATP * a_sum;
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
    uint64_t exp_uj = slm27_mix64(bseed ^ (uint64_t(j + 1) * 0x9e3779b97f4a7c15ULL));
    bool j_orig = (j < n_init && s_uid[j] == exp_uj);
    const int8_t *wj  = &W_T[size_t(j) * n_max];
    const int8_t *s2j = &S2_T[size_t(j) * n_max];
    for (int i = tid; i < n_max; i += SLM29_GPU_THREADS) {
      int8_t w0q = int8_t(0);
      if (j_orig && i != j && i < n_init && slm27_is_plastic_post(i)) {
        uint64_t exp_ui = slm27_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
        if (s_uid[i] == exp_ui) w0q = dna.birth_weight_q(i, j, exp_ui, exp_uj, s_sens_rec[i] != 0);
      }
      int dq = int(wj[i]) - int(w0q);
      if (dq < 0) dq = -dq;
      loc_wl1 += float(dq) * (4.0f / 127.0f);
      if (wj[i] == SLM29_Q_MAX || wj[i] == -SLM29_Q_MAX) loc_w127++;
      if (s2j[i] == SLM29_Q_MAX || s2j[i] == -SLM29_Q_MAX) loc_s2_127++;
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
      if (pcat == SLM29_WIN_UNKNOWN) {
        if (s_win_tot_energy < 0.15f) s_res.unknown_silent++;
      } else {
        float dom = (s_win_tot_energy > 1e-6f) ? (s_win_hit_energy / s_win_tot_energy) : 0.0f;
        if (pcat == SLM29_WIN_NURSERY) s_nursery_dom_sum += dom;
        else if (pcat == SLM29_WIN_KNOWN_1HOP) s_known1h_dom_sum += dom;
        bool win_ok = (pL == 1)
            ? (s_win_hit_energy >= 0.50f && s_win_hit_energy > 0.50f * s_win_tot_energy)
            : (pL >= 2 && s_curr_win_step == pL && s_win_hit_energy > 0.50f * s_win_tot_energy);
        if (win_ok) {
          if (pcat == SLM29_WIN_NURSERY)              s_res.nursery_ok++;
          else if (pcat == SLM29_WIN_KNOWN_1HOP)      s_res.known_1hop_ok++;
          else if (pcat == SLM29_WIN_POST_MUT)        s_res.post_mut_ok++;
          else if (pcat == SLM29_WIN_FLOW_2HOP)       s_res.flow_2hop_ok++;
          else if (pcat == SLM29_WIN_FLOW_3HOP)       s_res.flow_3hop_ok++;
          else if (pcat == SLM29_WIN_FLOW_2HOP_LATE)  s_res.flow_2hop_late_ok++;
          else if (pcat == SLM29_WIN_FLOW_3HOP_LATE)  s_res.flow_3hop_late_ok++;
          else if (pcat == SLM29_WIN_MULTI_TRUST)     s_res.trust_ok++;
          else if (pcat == SLM29_WIN_NEW_SPEAKER)     s_res.new_spk_ok++;
          else if (pcat == SLM29_WIN_SPOOF_ATTACK)    s_res.spoof_ok++;
          else if (pcat == SLM29_WIN_COMP_2FAC)       s_res.comp_ok++;
          if (pcat == SLM29_WIN_KNOWN_1HOP || pcat == SLM29_WIN_POST_MUT) {
            if (pL == 1) s_res.seq_l1_ok++;
            else if (pL == 2) s_res.seq_l2_ok++;
            else if (pL == 3) s_res.seq_l3_ok++;
          }
        } else if (s_win_trap_energy >= 0.50f && s_win_trap_energy > 0.50f * s_win_tot_energy) {
          if (pcat == SLM29_WIN_POST_MUT)          s_res.post_mut_stale++;
          else if (pcat == SLM29_WIN_MULTI_TRUST)  s_res.trust_liar_trap++;
          else if (pcat == SLM29_WIN_SPOOF_ATTACK) s_res.spoof_trapped++;
        }
      }
    }
    int cort_alive = 0, cort_deep = 0;
    for (int i = SLM29_N_BND; i < n_max; ++i) {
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
    s_res.deep_interior_frac         = (cort_alive > 0) ? float(double(cort_deep) / double(cort_alive)) : 0.0f;
    s_res.max_abs_listen_motor_clamp = s_max_clamp;
    s_res.nursery_dom_sum            = s_nursery_dom_sum;
    s_res.known_1hop_dom_sum         = s_known1h_dom_sum;
    s_res.fitness                    = float(double(s_cum_net_E) + 25.0 * double(s_res.repro_count) + 0.005 * double(s_res.ticks_alive));
    out_res[job_id] = s_res;
  }
}

// ============================================================================
// Multi-Scale N <= 1,024 Coalesced 128-Thread Kernel (~31.5 KB static smem,
// L2-resident per-job global u / uid / cadec / rate / dend / s1_bits arena)
// ============================================================================
__global__ __launch_bounds__(SLM29_GPU_THREADS, 2)
void eval_streamlm_v29_kernel_1k(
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
    const int8_t  *__restrict__ perm_phon_batch,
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
    StreamLMRolloutResultV29 *__restrict__ out_res)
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

  __shared__ float    s_x_ext[SLM29_N_BND];
  __shared__ float    s_h[SLM29_GPU_MAX_NODES_1K];
  __shared__ float    s_hprev[SLM29_GPU_MAX_NODES_1K];
  __shared__ float    s_elig[SLM29_GPU_MAX_NODES_1K];
  __shared__ float    s_elig_post[SLM29_GPU_MAX_NODES_1K];
  __shared__ float    s_cur[SLM29_GPU_MAX_NODES_1K];
  __shared__ int16_t  s_active_idx[SLM29_GPU_MAX_NODES_1K];
  __shared__ int16_t  s_presyn_spk_idx[SLM29_GPU_MAX_NODES_1K];
  __shared__ int16_t  s_post_elig_idx[SLM29_GPU_MAX_NODES_1K];
  __shared__ int16_t  s_work_rows[SLM29_GPU_MAX_NODES_1K];
  __shared__ int16_t  s_tag_rows[SLM29_GPU_MAX_NODES_1K];
  __shared__ uint32_t s_edge_q[768];
  __shared__ uint8_t  s_alive[SLM29_GPU_MAX_NODES_1K];
  __shared__ uint8_t  s_sens_rec[SLM29_GPU_MAX_NODES_1K];
  __shared__ uint64_t s_s1_row_nz[SLM29_GPU_WPR_1K];

  __shared__ uint32_t s_spk_w32[SLM29_GPU_W32_1K];
  __shared__ uint32_t s_work_w32[SLM29_GPU_W32_1K];
  __shared__ uint32_t s_post_w32[SLM29_GPU_W32_1K];
  __shared__ uint32_t s_valid_post_w32[SLM29_GPU_W32_1K];
  __shared__ uint32_t s_apop_w32[SLM29_GPU_W32_1K];
  __shared__ uint32_t s_alive_w32[SLM29_GPU_W32_1K];
  __shared__ float    s_wred_f0[SLM29_GPU_WARPS];
  __shared__ float    s_wred_f1[SLM29_GPU_WARPS];
  __shared__ int      s_wred_i0[SLM29_GPU_WARPS];
  __shared__ int      s_wred_i1[SLM29_GPU_WARPS];
  __shared__ float    s_wred_tr[SLM29_GPU_WARPS];
  __shared__ uint64_t s_wred_buid[SLM29_GPU_WARPS];
  __shared__ int      s_wred_bp[SLM29_GPU_WARPS];
  __shared__ uint64_t s_wred_duid[SLM29_GPU_WARPS];
  __shared__ int      s_wred_dk[SLM29_GPU_WARPS];

  __shared__ StreamLMRolloutResultV29 s_res;
  __shared__ float    s_E, s_cum_net_E, s_exported_E, s_prev_dE;
  __shared__ float    s_food_gain, s_toxin_loss, s_basal_drain, s_brain_atp, s_speak_atp, s_max_bal_err;
  __shared__ float    s_e_pre, s_inv_rms, s_mup_dw_scale, s_blood_dE, s_blood_E;
  __shared__ float    s_g_inh, s_spike_sum, s_mit_paid;
  __shared__ int      s_n_awake, s_n_hid, s_n_spk, s_n_elig_post, s_n_work, s_n_tag, s_q_cnt, s_edges_eval_tick;
  __shared__ int      s_best_p, s_dorm_k, s_do_mitosis, s_any_apop, s_list_dirty;
  __shared__ int8_t   s_perm_phon[SLM29_N_PHON];
  __shared__ int8_t   s_inv_perm[SLM29_N_PHON];
  __shared__ float    s_prev_a[SLM29_N_PHON];
  __shared__ float    s_step_prog, s_win_tox_used, s_win_pending_gain, s_win_pending_loss, s_win_hit_energy, s_win_tot_energy, s_win_trap_energy;
  __shared__ float    s_max_clamp, s_nursery_dom_sum, s_known1h_dom_sum;
  __shared__ int      s_last_seen_win, s_curr_win_step;
  __shared__ int      s_curr_win_spoke, s_keep_alive;
  __shared__ float    s_lat_sum, s_lat_2hop_sum, s_lat_3hop_sum, s_lat_2hop_late_sum, s_lat_3hop_late_sum;
  __shared__ int      s_lat_cnt, s_lat_2hop_cnt, s_lat_3hop_cnt, s_lat_2hop_late_cnt, s_lat_3hop_late_cnt;
  __shared__ long long s_skip_fwd_sum, s_tiles_tot_sum, s_plast_eval_sum, s_plast_tot_sum, s_hid_fire_sum;

  float    *g_u       = &d_u_all[size_t(job_id) * size_t(n_max) * SLM29_U_DIM];
  uint64_t *g_uid     = &d_uid_all[size_t(job_id) * size_t(n_max)];
  float    *g_cadec   = &d_cadec_all[size_t(job_id) * size_t(n_max)];
  float    *g_rate    = &d_rate_all[size_t(job_id) * size_t(n_max)];
  float    *g_dend    = &d_dend_all[size_t(job_id) * size_t(n_max)];
  uint64_t *g_s1_bits = &d_s1_bits_all[size_t(job_id) * size_t(n_max) * SLM29_GPU_WPR_1K];

  const float *src_dna = &pop_dna[size_t(cand_id) * dna_floats];
  for (int i = tid; i < dna_floats; i += SLM29_GPU_THREADS) {
    s_dna_buf[i] = src_dna[i];
  }
  __syncthreads();

  const int n_cw1 = hc * SLM29_C_IN;
  const int n_cw2 = SLM29_C_OUT * hc;
  const int n_lw1 = hl * SLM29_L_IN;
  const int n_lw2 = SLM29_L_OUT * hl;
  GpuDnaViewV29 dna;
  dna.H_c   = hc;
  dna.H_l   = hl;
  dna.c_w1  = s_dna_buf;
  dna.c_w2  = dna.c_w1 + n_cw1;
  dna.l_w1  = dna.c_w2 + n_cw2;
  dna.l_w2  = dna.l_w1 + n_lw1;
  dna.pv_p  = dna.l_w2 + n_lw2;
  dna.dev_p = dna.pv_p + 2;

  const StreamLMEnergyConfigV29 ecfg = stage_energy_config_v29(stage, ramp);
  const uint64_t life_seed = slm27_stream_seed(base_seed, b_id);
  const uint64_t bseed     = life_seed ? life_seed : 0x123456789abcdef1ULL;
  const int n_init = (SLM29_N_BND + n_init_hid > n_max) ? n_max : (SLM29_N_BND + n_init_hid);
  const int wpr = (n_max + 63) / 64;
  const int w32 = (n_max + 31) / 32;

  for (int i = tid; i < n_max; i += SLM29_GPU_THREADS) {
    s_alive[i]     = (i < n_init) ? uint8_t(1) : uint8_t(0);
    for (int k = 0; k < SLM29_U_DIM; ++k) g_u[i * SLM29_U_DIM + k] = 0.0f;
    s_h[i]         = 0.0f;
    s_hprev[i]     = 0.0f;
    s_elig[i]      = 0.0f;
    s_elig_post[i] = 0.0f;
    g_cadec[i]     = 0.45f;
    s_cur[i]       = 0.0f;
    g_rate[i]      = 0.0f;
    g_dend[i]      = 0.0f;
    uint64_t u_i   = slm27_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    g_uid[i]       = u_i;
    s_sens_rec[i]  = dna.is_sensory_recipient(i, u_i) ? uint8_t(1) : uint8_t(0);
    for (int w = 0; w < SLM29_GPU_WPR_1K; ++w) g_s1_bits[size_t(i) * SLM29_GPU_WPR_1K + w] = 0ULL;
  }
  if (tid < SLM29_GPU_WPR_1K) s_s1_row_nz[tid] = 0ULL;
  if (tid < SLM29_GPU_W32_1K) {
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
    for (int i = tid; i < n_max; i += SLM29_GPU_THREADS) {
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
    s_res = StreamLMRolloutResultV29{};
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
    for (int m = 0; m < SLM29_N_PHON; ++m) {
      s_prev_a[m] = 0.0f;
      s_inv_perm[m] = int8_t(m);
    }
    const int8_t *p_src = &perm_phon_batch[size_t(b_id) * SLM29_N_PHON];
    for (int m = 0; m < SLM29_N_PHON; ++m) {
      int8_t g = p_src[m];
      s_perm_phon[m] = g;
      if (g >= 0 && g < SLM29_N_PHON) s_inv_perm[g] = int8_t(m);
    }
    s_step_prog        = 0.0f;
    s_win_tox_used     = 0.0f;
    s_win_pending_gain = 0.0f;
    s_win_pending_loss = 0.0f;
    s_win_hit_energy   = 0.0f;
    s_win_tot_energy  = 0.0f;
    s_win_trap_energy = 0.0f;
    s_max_clamp       = 0.0f;
    s_nursery_dom_sum = 0.0f;
    s_known1h_dom_sum = 0.0f;
    s_last_seen_win   = -1;
    s_curr_win_step   = 0;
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
    s_n_hid   = na - SLM29_N_BND;
  }
  __syncthreads();

  const uint8_t *u8_seq        = &u8_batch[size_t(b_id) * T];
  const float   *spk_seq       = &spk_batch[size_t(b_id) * T * 4];
  const int16_t *win_id_seq    = &win_id_batch[size_t(b_id) * T];
  const int16_t *win_start_seq = &win_start_batch[size_t(b_id) * max_wins];
  const int8_t  *win_tgt_seq   = &win_tgt_batch[size_t(b_id) * max_wins * SLM29_MAX_SEQ_LEN];
  const uint8_t *win_len_seq   = &win_len_batch[size_t(b_id) * max_wins];
  const int8_t  *win_trap_seq  = &win_trap_batch[size_t(b_id) * max_wins];
  const uint8_t *win_cat_seq   = &win_cat_batch[size_t(b_id) * max_wins];
  const int      num_wins      = int(num_wins_batch[b_id]);
  const int      n_tiles       = n_max / SLM29_TILE;

  for (int t = 0; t < T; ++t) {
    float loc_epre = 0.0f;
    float loc_eelig = 0.0f;
    for (int base = 0; base < n_max; base += SLM29_GPU_THREADS) {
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
        float el = slm27_clamp(__fmaf_rn(g_cadec[i], s_elig[i], hp), 0.0f, 2.5f);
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
        if (w_idx < SLM29_GPU_W32_1K) {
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
          if (pcat == SLM29_WIN_UNKNOWN) {
            if (s_win_tot_energy < 0.15f) s_res.unknown_silent++;
          } else {
            float dom = (s_win_tot_energy > 1e-6f) ? (s_win_hit_energy / s_win_tot_energy) : 0.0f;
            if (pcat == SLM29_WIN_NURSERY) s_nursery_dom_sum += dom;
            else if (pcat == SLM29_WIN_KNOWN_1HOP) s_known1h_dom_sum += dom;
            bool win_ok = (pL == 1)
                ? (s_win_hit_energy >= 0.50f && s_win_hit_energy > 0.50f * s_win_tot_energy)
                : (pL >= 2 && s_curr_win_step == pL && s_win_hit_energy > 0.50f * s_win_tot_energy);
            if (win_ok) {
              if (pcat == SLM29_WIN_NURSERY)              s_res.nursery_ok++;
              else if (pcat == SLM29_WIN_KNOWN_1HOP)      s_res.known_1hop_ok++;
              else if (pcat == SLM29_WIN_POST_MUT)        s_res.post_mut_ok++;
              else if (pcat == SLM29_WIN_FLOW_2HOP)       s_res.flow_2hop_ok++;
              else if (pcat == SLM29_WIN_FLOW_3HOP)       s_res.flow_3hop_ok++;
              else if (pcat == SLM29_WIN_FLOW_2HOP_LATE)  s_res.flow_2hop_late_ok++;
              else if (pcat == SLM29_WIN_FLOW_3HOP_LATE)  s_res.flow_3hop_late_ok++;
              else if (pcat == SLM29_WIN_MULTI_TRUST)     s_res.trust_ok++;
              else if (pcat == SLM29_WIN_NEW_SPEAKER)     s_res.new_spk_ok++;
              else if (pcat == SLM29_WIN_SPOOF_ATTACK)    s_res.spoof_ok++;
              else if (pcat == SLM29_WIN_COMP_2FAC)       s_res.comp_ok++;
              if (pcat == SLM29_WIN_KNOWN_1HOP || pcat == SLM29_WIN_POST_MUT) {
                if (pL == 1) s_res.seq_l1_ok++;
                else if (pL == 2) s_res.seq_l2_ok++;
                else if (pL == 3) s_res.seq_l3_ok++;
              }
            } else if (s_win_trap_energy >= 0.50f && s_win_trap_energy > 0.50f * s_win_tot_energy) {
              if (pcat == SLM29_WIN_POST_MUT)          s_res.post_mut_stale++;
              else if (pcat == SLM29_WIN_MULTI_TRUST)  s_res.trust_liar_trap++;
              else if (pcat == SLM29_WIN_SPOOF_ATTACK) s_res.spoof_trapped++;
            }
          }
        }
        if (wid >= 0 && wid < num_wins) {
          s_curr_win_step    = 0;
          s_step_prog        = 0.0f;
          s_win_tox_used     = 0.0f;
          s_win_pending_gain = 0.0f;
          s_win_pending_loss = 0.0f;
          s_win_hit_energy   = 0.0f;
          s_win_tot_energy  = 0.0f;
          s_win_trap_energy = 0.0f;
          s_curr_win_spoke  = 0;
          uint8_t cat = win_cat_seq[wid];
          int L = int(win_len_seq[wid]);
          if (cat == SLM29_WIN_NURSERY)              s_res.nursery_tot++;
          else if (cat == SLM29_WIN_KNOWN_1HOP)      s_res.known_1hop_tot++;
          else if (cat == SLM29_WIN_UNKNOWN)         s_res.unknown_tot++;
          else if (cat == SLM29_WIN_POST_MUT)        s_res.post_mut_tot++;
          else if (cat == SLM29_WIN_FLOW_2HOP)       s_res.flow_2hop_tot++;
          else if (cat == SLM29_WIN_FLOW_3HOP)       s_res.flow_3hop_tot++;
          else if (cat == SLM29_WIN_FLOW_2HOP_LATE)  s_res.flow_2hop_late_tot++;
          else if (cat == SLM29_WIN_FLOW_3HOP_LATE)  s_res.flow_3hop_late_tot++;
          else if (cat == SLM29_WIN_MULTI_TRUST)     s_res.trust_tot++;
          else if (cat == SLM29_WIN_NEW_SPEAKER)     s_res.new_spk_tot++;
          else if (cat == SLM29_WIN_SPOOF_ATTACK)    s_res.spoof_tot++;
          else if (cat == SLM29_WIN_COMP_2FAC)       s_res.comp_tot++;
          if (cat == SLM29_WIN_KNOWN_1HOP || cat == SLM29_WIN_POST_MUT) {
            if (L == 1) s_res.seq_l1_tot++;
            else if (L == 2) s_res.seq_l2_tot++;
            else if (L == 3) s_res.seq_l3_tot++;
          }
        }
        s_last_seen_win = wid;
      }

      bool in_win_in = (wid >= 0 && wid < num_wins);
      uint8_t u8 = u8_seq[t];
      if (u8 != 0) slm27_encode_cochlea(u8, s_x_ext);
      else         slm27_encode_cochlea_chord(s_prev_a, s_perm_phon, s_x_ext);
      int act_in = (!in_win_in && u8 != 0) ? slm27_action_index_of_byte(u8) : -1;
      int m_rehear = (act_in >= 0) ? int(s_inv_perm[act_in]) : -1;
      for (int m = 0; m < SLM29_N_PHON; ++m) {
        s_x_ext[SLM29_OFF_PHON + m] = (m_rehear == m) ? 1.0f : 0.0f;
        if (in_win_in || u8 == 0) {
          float ac = fabsf(s_x_ext[SLM29_OFF_PHON + m]);
          if (ac > s_max_clamp) s_max_clamp = ac;
        }
      }
      const float *sv = &spk_seq[size_t(t) * 4];
      for (int s = 0; s < SLM29_N_SPK; ++s) s_x_ext[SLM29_OFF_SPK + s] = sv[s];
      slm27_encode_chord_prop(s_prev_a, &s_x_ext[SLM29_OFF_PROP]);
      s_x_ext[SLM29_IDX_GLOT] = 0.0f;
      s_blood_dE = slm27_tanh(s_prev_dE * 0.1f);
      s_blood_E  = slm27_clamp((s_E - ecfg.E_init) / ecfg.E_init, -1.0f, 2.0f);
    }
    __syncthreads();

    if (tid == 0) {
      float e_pre = s_wred_f0[0] + s_wred_f0[1] + s_wred_f0[2] + s_wred_f0[3];
      float e_elig_pre = s_wred_f1[0] + s_wred_f1[1] + s_wred_f1[2] + s_wred_f1[3];
      s_e_pre        = e_pre;
      s_inv_rms      = 1.0f / sqrtf(e_pre + 1.0f);
      s_mup_dw_scale = 1.0f / sqrtf(e_elig_pre + 1.0f);

      int n_spk = 0, n_work = 0, n_tag = 0, sk_f = 0;
      const uint32_t *rnz32 = reinterpret_cast<const uint32_t*>(s_s1_row_nz);
      for (int w = 0; w < w32; ++w) {
        uint32_t sm = s_spk_w32[w];
        if ((sm & 0xFFFFu) == 0u) sk_f++;
        if ((sm >> 16) == 0u)     sk_f++;
        while (sm) {
          int bit = __ffs(static_cast<int>(sm)) - 1;
          sm &= (sm - 1u);
          s_presyn_spk_idx[n_spk++] = int16_t((w << 5) + bit);
        }
        uint32_t wm  = s_work_w32[w];
        uint32_t rnz = rnz32[w];
        uint32_t cm  = wm & ~rnz;
        uint32_t tm  = wm & rnz;
        while (cm) {
          int bit = __ffs(static_cast<int>(cm)) - 1;
          cm &= (cm - 1u);
          s_work_rows[n_work++] = int16_t((w << 5) + bit);
        }
        while (tm) {
          int bit = __ffs(static_cast<int>(tm)) - 1;
          tm &= (tm - 1u);
          s_tag_rows[n_tag++] = int16_t((w << 5) + bit);
        }
      }
      s_n_spk          = n_spk;
      s_n_work         = n_work;
      s_n_tag          = n_tag;
      s_skip_fwd_sum  += sk_f;
      s_tiles_tot_sum += n_tiles;
      s_plast_tot_sum += static_cast<long long>(s_n_awake) * static_cast<long long>(s_n_awake);
    }
    __syncthreads();

    const int n_awake_now = s_n_awake;
    const int n_spk_now   = s_n_spk;
    const float cur_scale = SLM29_Q_INV * s_inv_rms;
    for (int ai = tid; ai < n_awake_now; ai += SLM29_GPU_THREADS) {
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
    for (int base = 0; base < n_max; base += SLM29_GPU_THREADS) {
      int i = base + tid;
      bool is_pe = false;
      bool is_apop = false;
      if (i < n_max) {
        bool is_cort = (i >= SLM29_N_BND);
        if (s_alive[i]) {
          float x_in = is_cort ? 0.0f : s_x_ext[i];
          float *u_vec = &g_u[i * SLM29_U_DIM];
          float u_reg[SLM29_U_DIM];
          #pragma unroll
          for (int k = 0; k < SLM29_U_DIM; ++k) u_reg[k] = u_vec[k];
          float leak[SLM29_U_DIM], drv[SLM29_U_DIM];
          float th, namp, rdec, tr, dn, cdec;
          float rt_old = g_rate[i];
          dna.eval_vertex(u_reg, s_cur[i], x_in, s_hprev[i], rt_old, s_blood_dE, s_blood_E,
                          leak, drv, th, namp, rdec, tr, dn, cdec);
          uint64_t ui = g_uid[i];
          float eps = slm27_hash_normal(ui, uint64_t(t) + 1ULL);
          float un = slm27_clamp(__fmaf_rn(1.0f - leak[0], u_reg[0], s_cur[i] + x_in + __fmaf_rn(namp, eps, drv[0])), -5.0f, 5.0f);
          u_vec[0] = un;
          #pragma unroll
          for (int k = 1; k < SLM29_U_DIM; ++k) {
            u_vec[k] = slm27_clamp(__fmaf_rn(1.0f - leak[k], u_reg[k], drv[k]), -5.0f, 5.0f);
          }
          float th_eff = is_cort ? (th + g_inh_cur) : th;
          float cort_gain = is_cort ? (1.0f + g_inh_cur) : 1.0f;
          float hn = (un > th_eff) ? slm27_tanh((un - th_eff) * cort_gain) : 0.0f;

          float th_ca   = th_eff * slm27_sig(-2.0f * dn);
          float un_ex   = fabsf(un) - th_ca;
          float post_ca = (un_ex > 0.0f) ? copysignf(slm27_tanh(un_ex), un) : 0.0f;
          float ep = slm27_clamp(__fmaf_rn(cdec, s_elig_post[i], post_ca), -2.5f, 2.5f);
          if (fabsf(ep) < 0.16f) ep = 0.0f;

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
          is_pe = (ep != 0.0f && slm27_is_plastic_post(i));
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
      bool is_vp   = (i < n_max && s_alive[i] != 0 && slm27_is_plastic_post(i));
      uint32_t pe_m   = __ballot_sync(0xFFFFFFFFu, is_pe);
      uint32_t vp_m   = __ballot_sync(0xFFFFFFFFu, is_vp);
      uint32_t apop_m = __ballot_sync(0xFFFFFFFFu, is_apop);
      if (lane == 0) {
        int w_idx = (base + tid) >> 5;
        if (w_idx < SLM29_GPU_W32_1K) {
          s_post_w32[w_idx]       = pe_m;
          s_valid_post_w32[w_idx] = vp_m;
          s_apop_w32[w_idx]       = apop_m;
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
        float pv_k_star = float(SLM29_TILE) * expf(slm27_clamp(dna.pv_p[0], -4.0f, 4.0f));
        float pv_eta    = 0.12f * slm27_sig(dna.pv_p[1]);
        float dg_inh = slm27_clamp(pv_eta * logf((float(hid_fire) + 0.25f * pv_k_star) / (1.25f * pv_k_star)), -0.02f, 0.35f);
        s_g_inh = slm27_clamp(s_g_inh + dg_inh, 0.0f, 8.0f);
      }
      s_n_elig_post   = np;
      s_spike_sum     = spk_sum;
      s_hid_fire_sum += hid_fire;
      s_edges_eval_tick = 0;
    }
    __syncthreads();

    const int n_elig_post_now = s_n_elig_post;
    const int n_work_now      = s_n_work;
    const int n_tag_now       = s_n_tag;
    if (plasticity_on && (n_work_now > 0 || n_tag_now > 0)) {
      const float dw_scale = s_mup_dw_scale;
      int loc_eval = 0;

      // Pass 4A: All !has_s1 coact-only pairs flattened across all 128 threads
      if (n_work_now > 0 && n_elig_post_now > 0) {
        const int total_coact = n_work_now * n_elig_post_now;
        for (int pair = tid; pair < total_coact; pair += SLM29_GPU_THREADS) {
          int r  = pair / n_elig_post_now;
          int qi = pair - r * n_elig_post_now;
          int j  = int(s_work_rows[r]);
          int i  = int(s_post_elig_idx[qi]);
          if (i == j) continue;
          float ej = s_elig[j];
          float hp = s_hprev[j];
          int8_t *wj  = &W_T[size_t(j) * n_max];
          float  *s1j = &S1_T[size_t(j) * n_max];
          int8_t *s2j = &S2_T[size_t(j) * n_max];
          float w_old  = slm27_dequant_int8(wj[i]);
          float s1_old = s1j[i];
          float s2_old = slm27_dequant_int8(s2j[i]);
          float dw, ds1, ds2;
          dna.eval_edge(hp, ej, s_h[i], s_elig_post[i], g_u[i * SLM29_U_DIM], s_cur[i], g_dend[i],
                        w_old, s1_old, s2_old, s_blood_dE, dw, ds1, ds2);
          wj[i]  = slm27_quant_int8(w_old + dw_scale * dw);
          float s1_raw = slm27_clamp(__fmaf_rn(0.965f, s1_old, ds1), -4.0f, 4.0f);
          float s1_new = (fabsf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
          s1j[i] = s1_new;
          s2j[i] = slm27_quant_int8(s2_old + ds2);
          if (s1_new != 0.0f) {
            unsigned int *rb32 = reinterpret_cast<unsigned int*>(&g_s1_bits[size_t(j) * SLM29_GPU_WPR_1K]);
            atomicOr(&rb32[i >> 5], 1u << (i & 31));
          }
          loc_eval++;
        }
      }

      // Pass 4B: Bitset-compacted dense 128-thread queue for S1-tagged rows (0 empty 1024-col scans!)
      if (n_tag_now > 0) {
        if (tid == 0) s_q_cnt = 0;
        __syncthreads();
        const int total_tw = n_tag_now * w32;
        for (int tw_base = 0; tw_base < total_tw; tw_base += 16) {
          if (tid < 16) {
            int tw = tw_base + tid;
            uint32_t m = 0u;
            int j = 0, w = 0;
            if (tw < total_tw) {
              int r = tw / w32;
              w = tw - r * w32;
              j = int(s_tag_rows[r]);
              unsigned int *rb32 = reinterpret_cast<unsigned int*>(&g_s1_bits[size_t(j) * SLM29_GPU_WPR_1K]);
              uint32_t old_rb = rb32[w];
              rb32[w] = 0u;
              uint32_t co_m = (s_elig[j] != 0.0f) ? s_post_w32[w] : 0u;
              m = (old_rb | co_m) & s_valid_post_w32[w];
              if ((j >> 5) == w) m &= ~(1u << (j & 31));
            }
            int cnt = __popc(m);
            int base_off = (cnt > 0) ? atomicAdd(&s_q_cnt, cnt) : 0;
            while (m) {
              int bit = __ffs(static_cast<int>(m)) - 1;
              m &= (m - 1u);
              int i = (w << 5) + bit;
              s_edge_q[base_off++] = (uint32_t(j) << 16) | uint32_t(i);
            }
          }
          __syncthreads();

          int q_now = s_q_cnt;
          bool is_last = (tw_base + 16 >= total_tw);
          if (q_now >= 256 || (is_last && q_now > 0)) {
            for (int qi = tid; qi < q_now; qi += SLM29_GPU_THREADS) {
              uint32_t packed = s_edge_q[qi];
              int j = int(packed >> 16);
              int i = int(packed & 0xFFFFu);
              float ej = s_elig[j];
              float hp = s_hprev[j];
              int8_t *wj  = &W_T[size_t(j) * n_max];
              float  *s1j = &S1_T[size_t(j) * n_max];
              int8_t *s2j = &S2_T[size_t(j) * n_max];
              float w_old  = slm27_dequant_int8(wj[i]);
              float s1_old = s1j[i];
              float s2_old = slm27_dequant_int8(s2j[i]);
              float dw, ds1, ds2;
              dna.eval_edge(hp, ej, s_h[i], s_elig_post[i], g_u[i * SLM29_U_DIM], s_cur[i], g_dend[i],
                            w_old, s1_old, s2_old, s_blood_dE, dw, ds1, ds2);
              wj[i]  = slm27_quant_int8(w_old + dw_scale * dw);
              float s1_raw = slm27_clamp(__fmaf_rn(0.965f, s1_old, ds1), -4.0f, 4.0f);
              float s1_new = (fabsf(s1_raw) < 0.04f) ? 0.0f : s1_raw;
              s1j[i] = s1_new;
              s2j[i] = slm27_quant_int8(s2_old + ds2);
              if (s1_new != 0.0f) {
                unsigned int *rb32 = reinterpret_cast<unsigned int*>(&g_s1_bits[size_t(j) * SLM29_GPU_WPR_1K]);
                atomicOr(&rb32[i >> 5], 1u << (i & 31));
              }
              loc_eval++;
            }
            __syncthreads();
            if (tid == 0) s_q_cnt = 0;
            __syncthreads();
          }
        }
      }
      loc_eval = warp_reduce_sum_i(loc_eval);
      if (lane == 0) s_wred_i0[wid_w] = loc_eval;
      __syncthreads();

      uint32_t *row_nz32 = reinterpret_cast<uint32_t*>(s_s1_row_nz);
      for (int base = 0; base < n_max; base += SLM29_GPU_THREADS) {
        int j = base + tid;
        bool any_s1 = false;
        if (j < n_max) {
          uint64_t acc = 0ULL;
          const uint64_t *rb = &g_s1_bits[size_t(j) * SLM29_GPU_WPR_1K];
          for (int w = 0; w < wpr; ++w) acc |= rb[w];
          any_s1 = (acc != 0ULL);
        }
        uint32_t rm = __ballot_sync(0xFFFFFFFFu, any_s1);
        if (lane == 0) {
          int w32_idx = (base + tid) >> 5;
          if (w32_idx < SLM29_GPU_W32_1K) row_nz32[w32_idx] = rm;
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
        for (int w = 0; w < SLM29_GPU_WARPS; ++w) {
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
        const int pool_cap = (n_max - SLM29_N_BND > 16) ? (n_max - SLM29_N_BND) : 16;
        const float eff_mit_cost = ecfg.mitosis_cost / float(pool_cap);
        if (best_p >= 0 && dorm_k >= 0 && s_E >= eff_mit_cost) {
          s_best_p     = best_p;
          s_dorm_k     = dorm_k;
          s_do_mitosis = 1;
          s_mit_paid   = eff_mit_cost;
          s_list_dirty = 1;
          s_alive[dorm_k] = uint8_t(1);
          for (int k = 0; k < SLM29_U_DIM; ++k) g_u[dorm_k * SLM29_U_DIM + k] = 0.0f;
          s_h[dorm_k] = s_hprev[dorm_k] = s_elig[dorm_k] = s_elig_post[dorm_k] = s_cur[dorm_k] = 0.0f;
          g_cadec[dorm_k] = 0.45f;
          g_rate[dorm_k] = g_dend[dorm_k] = 0.0f;
          g_uid[dorm_k] = slm27_mix64(g_uid[best_p] ^ ((uint64_t(t) + 1ULL) * 0x9e3779b97f4a7c15ULL));
          bool dk_sr = dna.is_sensory_recipient(dorm_k, g_uid[dorm_k]);
          s_sens_rec[dorm_k] = dk_sr ? uint8_t(1) : uint8_t(0);
          for (int w = 0; w < SLM29_GPU_WPR_1K; ++w) g_s1_bits[size_t(dorm_k) * SLM29_GPU_WPR_1K + w] = 0ULL;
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
      for (int m = tid; m < n_max; m += SLM29_GPU_THREADS) {
        W_T[size_t(dorm_k) * n_max + m]  = int8_t(0);
        S1_T[size_t(dorm_k) * n_max + m] = 0.0f;
        S2_T[size_t(dorm_k) * n_max + m] = int8_t(0);
        S1_T[size_t(m) * n_max + dorm_k] = 0.0f;
        S2_T[size_t(m) * n_max + dorm_k] = dna.birth_s2_q(dorm_k, m, dk_sr);
        if (s_alive[m] && m != dorm_k) {
          if (slm27_is_sensory_pre(m) && !dk_sr) {
            W_T[size_t(m) * n_max + dorm_k] = int8_t(0);
          } else {
            float jit = (slm27_is_sensory_pre(m) && dk_sr) ? (0.15f * slm27_hash_normal(u_dk, g_uid[m])) : 0.0f;
            float w_par = slm27_dequant_int8(W_T[size_t(m) * n_max + best_p]);
            W_T[size_t(m) * n_max + dorm_k] = slm27_quant_int8(0.5f * w_par + jit);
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
          if (i < SLM29_N_BND || i == dorm_k) continue;
          if (tid == 0) {
            s_alive[i] = uint8_t(0);
            for (int k = 0; k < SLM29_U_DIM; ++k) g_u[i * SLM29_U_DIM + k] = 0.0f;
            s_h[i] = s_hprev[i] = s_elig[i] = s_elig_post[i] = s_cur[i] = g_rate[i] = g_dend[i] = 0.0f;
            for (int ww = 0; ww < SLM29_GPU_WPR_1K; ++ww) g_s1_bits[size_t(i) * SLM29_GPU_WPR_1K + ww] = 0ULL;
            s_s1_row_nz[i >> 6] &= ~(1ULL << (i & 63));
            s_res.apoptosis_total++;
            s_n_hid--;
          }
          const int iw = i >> 6;
          const uint64_t imask = ~(1ULL << (i & 63));
          for (int m = tid; m < n_max; m += SLM29_GPU_THREADS) {
            W_T[size_t(i) * n_max + m]  = int8_t(0); W_T[size_t(m) * n_max + i]  = int8_t(0);
            S1_T[size_t(i) * n_max + m] = 0.0f;      S1_T[size_t(m) * n_max + i] = 0.0f;
            S2_T[size_t(i) * n_max + m] = int8_t(0); S2_T[size_t(m) * n_max + i] = int8_t(0);
            if (g_s1_bits[size_t(m) * SLM29_GPU_WPR_1K + iw] & ~imask) {
              g_s1_bits[size_t(m) * SLM29_GPU_WPR_1K + iw] &= imask;
            }
          }
          __syncthreads();
        }
      }
      uint32_t *row_nz32 = reinterpret_cast<uint32_t*>(s_s1_row_nz);
      for (int base = 0; base < n_max; base += SLM29_GPU_THREADS) {
        int j = base + tid;
        bool any_s1 = false;
        if (j < n_max) {
          uint64_t acc = 0ULL;
          const uint64_t *rb = &g_s1_bits[size_t(j) * SLM29_GPU_WPR_1K];
          for (int ww = 0; ww < wpr; ++ww) acc |= rb[ww];
          any_s1 = (acc != 0ULL);
        }
        uint32_t rm = __ballot_sync(0xFFFFFFFFu, any_s1);
        if (lane == 0) {
          int w32_idx = (base + tid) >> 5;
          if (w32_idx < SLM29_GPU_W32_1K) row_nz32[w32_idx] = rm;
        }
      }
      __syncthreads();
    }

    if (s_list_dirty) {
      for (int base = 0; base < n_max; base += SLM29_GPU_THREADS) {
        int i = base + tid;
        bool al = (i < n_max && s_alive[i] != 0);
        uint32_t am = __ballot_sync(0xFFFFFFFFu, al);
        if (lane == 0) {
          int w_idx = (base + tid) >> 5;
          if (w_idx < SLM29_GPU_W32_1K) s_alive_w32[w_idx] = am;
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

      const float hid_frac   = float(n_hid) / float((n_max - SLM29_N_BND) > 0 ? (n_max - SLM29_N_BND) : 1);
      const float mean_spk   = spike_sum / float(s_n_awake > 0 ? s_n_awake : 1);
      const float fire_frac  = float(s_n_spk) / float(s_n_awake > 0 ? s_n_awake : 1);
      const float plast_load = float(s_edges_eval_tick) / float(s_n_awake > 0 ? s_n_awake : 1);
      const float step_atp   = ecfg.c_hid_maint * hid_frac
                             + ecfg.c_spike_atp * mean_spk
                             + ecfg.c_vesicle_atp * fire_frac
                             + ecfg.c_plast_atp * plast_load
                             + mit_paid;

      int wid = int(win_id_seq[t]);
      bool in_win = (wid >= 0 && wid < num_wins);
      uint8_t u8_out  = u8_seq[t];
      bool can_speak  = (u8_out == 0) || in_win;
      if (in_win && can_speak) s_res.win_vocalizable_ticks++;
      float glot_raw  = 1.0f + s_h[SLM29_IDX_GLOT];
      float glot_gain = (glot_raw > 0.0f) ? glot_raw : 0.0f;
      float a_sum     = 0.0f;
      for (int m = 0; m < SLM29_N_PHON; ++m) {
        float u_m = g_u[(SLM29_OFF_PHON + m) * SLM29_U_DIM];
        float am  = can_speak ? float(slm27_vocal_chord_amp(Real(u_m), ecfg.speak_th, Real(glot_gain))) : 0.0f;
        s_prev_a[m] = am;
        a_sum += am;
      }

      float R_gain = 0.0f, R_loss = 0.0f;
      if (!in_win) {
        s_res.prose_ticks++;
        if (a_sum < 0.05f) s_res.prose_silent_ticks++;
      } else {
        s_win_tot_energy += a_sum;
        int L = int(win_len_seq[wid]);
        uint8_t cat = win_cat_seq[wid];
        if (!s_curr_win_spoke && a_sum >= 0.10f) {
          s_curr_win_spoke = 1;
          int lat = t - int(win_start_seq[wid]);
          s_lat_sum += float(lat);
          s_lat_cnt += 1;
          if (cat == SLM29_WIN_FLOW_2HOP) { s_lat_2hop_sum += float(lat); s_lat_2hop_cnt += 1; }
          else if (cat == SLM29_WIN_FLOW_3HOP) { s_lat_3hop_sum += float(lat); s_lat_3hop_cnt += 1; }
          else if (cat == SLM29_WIN_FLOW_2HOP_LATE) { s_lat_2hop_late_sum += float(lat); s_lat_2hop_late_cnt += 1; }
          else if (cat == SLM29_WIN_FLOW_3HOP_LATE) { s_lat_3hop_late_sum += float(lat); s_lat_3hop_late_cnt += 1; }
        }
        float tick_gain = 0.0f, tick_loss = 0.0f;
        if (L == 0) {
          if (ecfg.E_toxin > 0.0f) {
            float rem_tox = ecfg.E_toxin - s_win_tox_used;
            if (rem_tox < 0.0f) rem_tox = 0.0f;
            float tox_this = ecfg.E_toxin * a_sum;
            if (tox_this > rem_tox) tox_this = rem_tox;
            s_win_tox_used += tox_this;
            tick_loss = tox_this;
          } else {
            tick_gain = 0.0f;
            tick_loss = 0.0f;
          }
        } else if (L == 1) {
          int tgt_g = int(win_tgt_seq[wid * SLM29_MAX_SEQ_LEN + 0]);
          int m_star = (tgt_g >= 0 && tgt_g < SLM29_N_PHON) ? int(s_inv_perm[tgt_g]) : -1;
          float a_hit = (m_star >= 0) ? s_prev_a[m_star] : 0.0f;
          float a_off = a_sum - a_hit;
          if (a_off < 0.0f) a_off = 0.0f;
          s_win_hit_energy += a_hit;
          int trap_g = int(win_trap_seq[wid]);
          if (trap_g >= 0 && trap_g < SLM29_N_PHON) {
            s_win_trap_energy += s_prev_a[int(s_inv_perm[trap_g])];
          }
          float e_win = float(food_for_window_cat_v29(ecfg, cat));
          float d_rate = float(dissonance_rate_v29(ecfg, cat, 1, stage, ramp));
          if (stage == 0 && ramp < 0.5f) {
            float rem = 1.0f - s_step_prog;
            if (rem > 1e-6f) {
              float purity = a_hit / (a_sum + 0.10f);
              float a_cap  = (2.0f * a_hit < 1.0f) ? (2.0f * a_hit) : 1.0f;
              float fu     = 0.28f * purity * a_cap;
              if (fu > rem) fu = rem;
              s_step_prog += fu;
              tick_gain = e_win * fu;
            }
            tick_loss = ecfg.E_toxin * a_off;
          } else if (cat == SLM29_WIN_NURSERY) {
            float rem_frac = 1.0f - s_step_prog;
            if (rem_frac > 1e-6f) {
              float purity = a_hit / (a_sum + 0.10f);
              float a_cap  = (2.0f * a_hit < 1.0f) ? (2.0f * a_hit) : 1.0f;
              float frac_used = purity * a_cap;
              if (frac_used > rem_frac) frac_used = rem_frac;
              s_step_prog += frac_used;
              tick_gain = e_win * frac_used;
            }
            tick_loss = 0.0f;
          } else {
            float rem = 1.0f - s_step_prog;
            if (rem > 1e-6f) {
              float hit_used = (a_hit < rem) ? a_hit : rem;
              s_step_prog += hit_used;
              tick_gain = e_win * hit_used;
              tick_loss = d_rate * a_off;
            } else {
              tick_loss = 0.5f * d_rate * a_sum;
            }
          }
        } else {
          float e_win = float(food_for_window_cat_v29(ecfg, cat));
          float d_rate = float(dissonance_rate_v29(ecfg, cat, L, stage, ramp));
          if (s_curr_win_step < L) {
            int tgt_g = int(win_tgt_seq[wid * SLM29_MAX_SEQ_LEN + s_curr_win_step]);
            int m_star = (tgt_g >= 0 && tgt_g < SLM29_N_PHON) ? int(s_inv_perm[tgt_g]) : -1;
            float a_hit = (m_star >= 0) ? s_prev_a[m_star] : 0.0f;
            float a_off = a_sum - a_hit;
            if (a_off < 0.0f) a_off = 0.0f;
            s_win_hit_energy += a_hit;
            if (stage == 0 && ramp < 0.5f) {
              float purity = a_hit / (a_sum + 0.10f);
              s_step_prog += purity * a_hit;
              tick_loss = ecfg.E_toxin * a_off;
            } else {
              s_step_prog += a_hit;
              tick_loss = d_rate * a_off;
            }
            if (s_step_prog >= 1.0f) {
              s_curr_win_step++;
              s_step_prog = 0.0f;
              if (s_curr_win_step == L) {
                tick_gain = float(seq_terminal_food_v29(Real(e_win), L));
              }
            }
          } else {
            tick_loss = float(extra_babble_loss_v29(ecfg, L, stage, ramp)) * a_sum;
          }
        }
        s_win_pending_gain += tick_gain;
        s_win_pending_loss += tick_loss;
        bool is_win_end = (t + 1 == T) || (int(win_id_seq[t + 1]) != wid);
        if (is_win_end) {
          R_gain = s_win_pending_gain;
          R_loss = s_win_pending_loss;
          s_win_pending_gain = 0.0f;
          s_win_pending_loss = 0.0f;
        }
      }

      float spk_cost = ecfg.C_speak_ATP * a_sum;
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
    uint64_t exp_uj = slm27_mix64(bseed ^ (uint64_t(j + 1) * 0x9e3779b97f4a7c15ULL));
    bool j_orig = (j < n_init && g_uid[j] == exp_uj);
    const int8_t *wj  = &W_T[size_t(j) * n_max];
    const int8_t *s2j = &S2_T[size_t(j) * n_max];
    for (int i = tid; i < n_max; i += SLM29_GPU_THREADS) {
      int8_t w0q = int8_t(0);
      if (j_orig && i != j && i < n_init && slm27_is_plastic_post(i)) {
        uint64_t exp_ui = slm27_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
        if (g_uid[i] == exp_ui) w0q = dna.birth_weight_q(i, j, exp_ui, exp_uj, s_sens_rec[i] != 0);
      }
      int dq = int(wj[i]) - int(w0q);
      if (dq < 0) dq = -dq;
      loc_wl1 += float(dq) * (4.0f / 127.0f);
      if (wj[i] == SLM29_Q_MAX || wj[i] == -SLM29_Q_MAX) loc_w127++;
      if (s2j[i] == SLM29_Q_MAX || s2j[i] == -SLM29_Q_MAX) loc_s2_127++;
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
      if (pcat == SLM29_WIN_UNKNOWN) {
        if (s_win_tot_energy < 0.15f) s_res.unknown_silent++;
      } else {
        float dom = (s_win_tot_energy > 1e-6f) ? (s_win_hit_energy / s_win_tot_energy) : 0.0f;
        if (pcat == SLM29_WIN_NURSERY) s_nursery_dom_sum += dom;
        else if (pcat == SLM29_WIN_KNOWN_1HOP) s_known1h_dom_sum += dom;
        bool win_ok = (pL == 1)
            ? (s_win_hit_energy >= 0.50f && s_win_hit_energy > 0.50f * s_win_tot_energy)
            : (pL >= 2 && s_curr_win_step == pL && s_win_hit_energy > 0.50f * s_win_tot_energy);
        if (win_ok) {
          if (pcat == SLM29_WIN_NURSERY)              s_res.nursery_ok++;
          else if (pcat == SLM29_WIN_KNOWN_1HOP)      s_res.known_1hop_ok++;
          else if (pcat == SLM29_WIN_POST_MUT)        s_res.post_mut_ok++;
          else if (pcat == SLM29_WIN_FLOW_2HOP)       s_res.flow_2hop_ok++;
          else if (pcat == SLM29_WIN_FLOW_3HOP)       s_res.flow_3hop_ok++;
          else if (pcat == SLM29_WIN_FLOW_2HOP_LATE)  s_res.flow_2hop_late_ok++;
          else if (pcat == SLM29_WIN_FLOW_3HOP_LATE)  s_res.flow_3hop_late_ok++;
          else if (pcat == SLM29_WIN_MULTI_TRUST)     s_res.trust_ok++;
          else if (pcat == SLM29_WIN_NEW_SPEAKER)     s_res.new_spk_ok++;
          else if (pcat == SLM29_WIN_SPOOF_ATTACK)    s_res.spoof_ok++;
          else if (pcat == SLM29_WIN_COMP_2FAC)       s_res.comp_ok++;
          if (pcat == SLM29_WIN_KNOWN_1HOP || pcat == SLM29_WIN_POST_MUT) {
            if (pL == 1) s_res.seq_l1_ok++;
            else if (pL == 2) s_res.seq_l2_ok++;
            else if (pL == 3) s_res.seq_l3_ok++;
          }
        } else if (s_win_trap_energy >= 0.50f && s_win_trap_energy > 0.50f * s_win_tot_energy) {
          if (pcat == SLM29_WIN_POST_MUT)          s_res.post_mut_stale++;
          else if (pcat == SLM29_WIN_MULTI_TRUST)  s_res.trust_liar_trap++;
          else if (pcat == SLM29_WIN_SPOOF_ATTACK) s_res.spoof_trapped++;
        }
      }
    }
    int cort_alive = 0, cort_deep = 0;
    for (int i = SLM29_N_BND; i < n_max; ++i) {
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
    s_res.deep_interior_frac         = (cort_alive > 0) ? float(double(cort_deep) / double(cort_alive)) : 0.0f;
    s_res.max_abs_listen_motor_clamp = s_max_clamp;
    s_res.nursery_dom_sum            = s_nursery_dom_sum;
    s_res.known_1hop_dom_sum         = s_known1h_dom_sum;
    s_res.fitness                    = float(double(s_cum_net_E) + 25.0 * double(s_res.repro_count) + 0.005 * double(s_res.ticks_alive));
    out_res[job_id] = s_res;
  }
}

struct GpuStreamLMArenaV29 {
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
  int8_t                    *d_perm_phon = nullptr;
  int32_t                   *d_num_wins = nullptr;
  StreamLMRolloutResultV29  *d_out = nullptr;
  cudaStream_t               stream = nullptr;

  void ensure_stream() {
    if (!stream) {
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    }
  }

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
    if (d_perm_phon)   { cudaFree(d_perm_phon); d_perm_phon = nullptr; }
    if (d_num_wins)    { cudaFree(d_num_wins); d_num_wins = nullptr; }
    if (d_out)         { cudaFree(d_out); d_out = nullptr; }
    if (stream)        { cudaStreamDestroy(stream); stream = nullptr; }
    cap_jobs = cap_nn = cap_n = cap_dna_f = cap_bt = cap_bw = cap_b = 0;
  }
};

static GpuStreamLMArenaV29 g_slm27_gpu;
static GpuStreamLMArenaV29 g_slm27_gpu_1k;

static int slm27_launch_arena_async(
    GpuStreamLMArenaV29 &arena, bool use_1k,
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
    const int8_t  *perm_phon_batch,
    const int32_t *num_wins_batch,
    int plasticity_on, int mitosis_on)
{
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
      if (cudaMalloc(&arena.d_u_all, jobs * size_t(n_max) * SLM29_U_DIM * sizeof(float)) != cudaSuccess) return -20;
      if (cudaMalloc(&arena.d_uid_all, jobs * size_t(n_max) * sizeof(uint64_t)) != cudaSuccess) return -21;
      if (cudaMalloc(&arena.d_cadec_all, jobs * size_t(n_max) * sizeof(float)) != cudaSuccess) return -22;
      if (cudaMalloc(&arena.d_rate_all, jobs * size_t(n_max) * sizeof(float)) != cudaSuccess) return -23;
      if (cudaMalloc(&arena.d_dend_all, jobs * size_t(n_max) * sizeof(float)) != cudaSuccess) return -24;
      if (cudaMalloc(&arena.d_s1_bits_all, jobs * size_t(n_max) * SLM29_GPU_WPR_1K * sizeof(uint64_t)) != cudaSuccess) return -25;
    }
    if (cudaMalloc(&arena.d_u8, bt * sizeof(uint8_t)) != cudaSuccess) return -7;
    if (cudaMalloc(&arena.d_spk, bt * 4 * sizeof(float)) != cudaSuccess) return -8;
    if (cudaMalloc(&arena.d_win_id, bt * sizeof(int16_t)) != cudaSuccess) return -9;
    if (cudaMalloc(&arena.d_win_start, bw * sizeof(int16_t)) != cudaSuccess) return -10;
    if (cudaMalloc(&arena.d_win_tgt, bw * SLM29_MAX_SEQ_LEN * sizeof(int8_t)) != cudaSuccess) return -11;
    if (cudaMalloc(&arena.d_win_len, bw * sizeof(uint8_t)) != cudaSuccess) return -12;
    if (cudaMalloc(&arena.d_win_trap, bw * sizeof(int8_t)) != cudaSuccess) return -13;
    if (cudaMalloc(&arena.d_win_cat, bw * sizeof(uint8_t)) != cudaSuccess) return -14;
    if (cudaMalloc(&arena.d_perm_phon, bs * SLM29_N_PHON * sizeof(int8_t)) != cudaSuccess) return -26;
    if (cudaMalloc(&arena.d_num_wins, bs * sizeof(int32_t)) != cudaSuccess) return -15;
    if (cudaMalloc(&arena.d_out, jobs * sizeof(StreamLMRolloutResultV29)) != cudaSuccess) return -16;
    arena.cap_jobs  = jobs;
    arena.cap_nn    = nn;
    arena.cap_n     = size_t(n_max);
    arena.cap_dna_f = dna_f;
    arena.cap_bt    = bt;
    arena.cap_bw    = bw;
    arena.cap_b     = bs;
  }
  arena.ensure_stream();

  cudaMemcpyAsync(arena.d_dna, pop_dna, dna_f * sizeof(float), cudaMemcpyHostToDevice, arena.stream);
  cudaMemcpyAsync(arena.d_u8, u8_batch, bt * sizeof(uint8_t), cudaMemcpyHostToDevice, arena.stream);
  cudaMemcpyAsync(arena.d_spk, spk_batch, bt * 4 * sizeof(float), cudaMemcpyHostToDevice, arena.stream);
  cudaMemcpyAsync(arena.d_win_id, win_id_batch, bt * sizeof(int16_t), cudaMemcpyHostToDevice, arena.stream);
  cudaMemcpyAsync(arena.d_win_start, win_start_batch, bw * sizeof(int16_t), cudaMemcpyHostToDevice, arena.stream);
  cudaMemcpyAsync(arena.d_win_tgt, win_tgt_batch, bw * SLM29_MAX_SEQ_LEN * sizeof(int8_t), cudaMemcpyHostToDevice, arena.stream);
  cudaMemcpyAsync(arena.d_win_len, win_len_batch, bw * sizeof(uint8_t), cudaMemcpyHostToDevice, arena.stream);
  cudaMemcpyAsync(arena.d_win_trap, win_trap_batch, bw * sizeof(int8_t), cudaMemcpyHostToDevice, arena.stream);
  cudaMemcpyAsync(arena.d_win_cat, win_cat_batch, bw * sizeof(uint8_t), cudaMemcpyHostToDevice, arena.stream);
  cudaMemcpyAsync(arena.d_perm_phon, perm_phon_batch, bs * SLM29_N_PHON * sizeof(int8_t), cudaMemcpyHostToDevice, arena.stream);
  cudaMemcpyAsync(arena.d_num_wins, num_wins_batch, bs * sizeof(int32_t), cudaMemcpyHostToDevice, arena.stream);

  const size_t smem_bytes = size_t(dna_floats) * sizeof(float);
  if (use_1k) {
    eval_streamlm_v29_kernel_1k<<<int(jobs), SLM29_GPU_THREADS, smem_bytes, arena.stream>>>(
        arena.d_dna, pop, B, dna_floats, hc, hl, n_max, n_init_hid, stage, ramp, base_seed,
        T, max_wins,
        arena.d_u8, arena.d_spk, arena.d_win_id, arena.d_win_start,
        arena.d_win_tgt, arena.d_win_len, arena.d_win_trap, arena.d_win_cat,
        arena.d_perm_phon, arena.d_num_wins,
        plasticity_on, mitosis_on,
        arena.d_W_T, arena.d_S1_T, arena.d_S2_T,
        arena.d_u_all, arena.d_uid_all, arena.d_cadec_all, arena.d_rate_all, arena.d_dend_all, arena.d_s1_bits_all,
        arena.d_out);
  } else {
    eval_streamlm_v29_kernel<<<int(jobs), SLM29_GPU_THREADS, smem_bytes, arena.stream>>>(
        arena.d_dna, pop, B, dna_floats, hc, hl, n_max, n_init_hid, stage, ramp, base_seed,
        T, max_wins,
        arena.d_u8, arena.d_spk, arena.d_win_id, arena.d_win_start,
        arena.d_win_tgt, arena.d_win_len, arena.d_win_trap, arena.d_win_cat,
        arena.d_perm_phon, arena.d_num_wins,
        plasticity_on, mitosis_on,
        arena.d_W_T, arena.d_S1_T, arena.d_S2_T, arena.d_out);
  }
  return 0;
}

extern "C" {

int slm27_eval_batch_gpu(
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
    const int8_t  *perm_phon_batch,
    const int32_t *num_wins_batch,
    int plasticity_on, int mitosis_on,
    StreamLMRolloutResultV29 *out_res)
{
  if (n_max < SLM29_N_BND || n_max > SLM29_GPU_MAX_NODES_1K || (n_max % SLM29_TILE) != 0) return -1;
  if (hc < 1 || hc > SLM29_MAX_H || hl < 1 || hl > SLM29_MAX_H) return -2;

  const bool use_1k  = (n_max > SLM29_GPU_MAX_NODES);
  GpuStreamLMArenaV29 &arena = use_1k ? g_slm27_gpu_1k : g_slm27_gpu;
  int rc = slm27_launch_arena_async(
      arena, use_1k, pop_dna, pop, B, dna_floats, hc, hl,
      n_max, n_init_hid, stage, ramp, base_seed, T, max_wins,
      u8_batch, spk_batch, win_id_batch, win_start_batch,
      win_tgt_batch, win_len_batch, win_trap_batch, win_cat_batch,
      perm_phon_batch, num_wins_batch, plasticity_on, mitosis_on);
  if (rc != 0) return rc;
  cudaMemcpyAsync(out_res, arena.d_out, size_t(pop) * size_t(B) * sizeof(StreamLMRolloutResultV29),
                  cudaMemcpyDeviceToHost, arena.stream);
  cudaError_t err = cudaStreamSynchronize(arena.stream);
  if (err != cudaSuccess) {
    fprintf(stderr, "StreamLM v29 CUDA kernel failed: %s\n", cudaGetErrorString(err));
    return -17;
  }
  return 0;
}

int slm27_eval_dual_batch_gpu(
    const float *pop_dna,
    int pop, int dna_floats, int hc, int hl,
    int stage, float ramp, int plasticity_on, int mitosis_on,
    int n_max_a, int n_init_hid_a, int B_a, uint64_t seed_a, int T_a, int max_wins_a,
    const uint8_t *u8_a, const float *spk_a, const int16_t *wid_a, const int16_t *wstart_a,
    const int8_t *wtgt_a, const uint8_t *wlen_a, const int8_t *wtrap_a, const uint8_t *wcat_a, const int8_t *perm_a, const int32_t *nwins_a,
    StreamLMRolloutResultV29 *out_a,
    int n_max_b, int n_init_hid_b, int B_b, uint64_t seed_b, int T_b, int max_wins_b,
    const uint8_t *u8_b, const float *spk_b, const int16_t *wid_b, const int16_t *wstart_b,
    const int8_t *wtgt_b, const uint8_t *wlen_b, const int8_t *wtrap_b, const uint8_t *wcat_b, const int8_t *perm_b, const int32_t *nwins_b,
    StreamLMRolloutResultV29 *out_b)
{
  if (n_max_a > SLM29_GPU_MAX_NODES || n_max_b <= SLM29_GPU_MAX_NODES || n_max_b > SLM29_GPU_MAX_NODES_1K) return -1;
  // Launch heavy N=1,024 kernel FIRST on stream_1k, then IMMEDIATELY launch N=256 kernel on stream_256
  // so freed SMs from N=1,024 wave completion are immediately filled by N=256 blocks!
  int rc_b = slm27_launch_arena_async(
      g_slm27_gpu_1k, true, pop_dna, pop, B_b, dna_floats, hc, hl,
      n_max_b, n_init_hid_b, stage, ramp, seed_b, T_b, max_wins_b,
      u8_b, spk_b, wid_b, wstart_b, wtgt_b, wlen_b, wtrap_b, wcat_b, perm_b, nwins_b,
      plasticity_on, mitosis_on);
  if (rc_b != 0) return rc_b;
  int rc_a = slm27_launch_arena_async(
      g_slm27_gpu, false, pop_dna, pop, B_a, dna_floats, hc, hl,
      n_max_a, n_init_hid_a, stage, ramp, seed_a, T_a, max_wins_a,
      u8_a, spk_a, wid_a, wstart_a, wtgt_a, wlen_a, wtrap_a, wcat_a, perm_a, nwins_a,
      plasticity_on, mitosis_on);
  if (rc_a != 0) return rc_a;

  cudaMemcpyAsync(out_b, g_slm27_gpu_1k.d_out, size_t(pop) * size_t(B_b) * sizeof(StreamLMRolloutResultV29),
                  cudaMemcpyDeviceToHost, g_slm27_gpu_1k.stream);
  cudaMemcpyAsync(out_a, g_slm27_gpu.d_out, size_t(pop) * size_t(B_a) * sizeof(StreamLMRolloutResultV29),
                  cudaMemcpyDeviceToHost, g_slm27_gpu.stream);

  if (cudaStreamSynchronize(g_slm27_gpu.stream) != cudaSuccess) return -17;
  if (cudaStreamSynchronize(g_slm27_gpu_1k.stream) != cudaSuccess) return -18;
  return 0;
}

void slm27_release_gpu() {
  g_slm27_gpu.release();
  g_slm27_gpu_1k.release();
}

} // extern "C"
