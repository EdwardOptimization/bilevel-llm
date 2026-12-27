// ============================================================================
// Starship IFT-1 C++17 Native Marathon & 1B-Synapse NVMe/mmap Engine
// Strictly CPU + NVMe ONLY (Zero CUDA/GPU). Compiled with -O3 -march=native -fopenmp.
// ============================================================================

#include "../core/persistent_brain_ift1.hpp"
#include <chrono>
#include <string>

using namespace ift1;

struct ParityResult {
  float fitness;
  float cum_net_energy;
  float energy_final;
  float g_inh_final;
  float mean_active_hid;
  float max_trophic;
  int   ticks_alive;
  int   repro_count;
  int   awake_final;
  int   mitosis_total;
  int   known_1hop_tot;
  int   known_1hop_ok;
};

struct ChapterMetrics {
  int    chapter_idx;         // 1..num_chapters
  int    cum_bytes;           // e.g., 100000 .. 1000000
  int    n_awake_end;
  int    repro_in_chapter;
  int    repro_cum;
  int    resuscitations_in_chapter;
  int    resuscitations_cum;
  int    mitosis_native_in_chapter;
  int    mitosis_surplus_in_chapter;
  int    cur_queries_tot;
  int    cur_queries_ok;
  int    cur_queries_spoke;
  int    ch1_probe_tot;
  int    ch1_probe_ok;
  int    ch1_probe_spoke;
  int    prose_ticks;
  int    prose_silent_ticks;
  float  cur_chapter_acc;
  float  ch1_retention_acc;
  float  ch1_spoke_rate;
  float  prose_silence;
  float  g_inh_end;
  float  mean_active_hid;
  float  max_trophic_seen;
  float  w_sat_127_pct;
  float  w_nonzero_pct;
  float  s2_consol_pct;
  float  s2_sat_127_pct;
  float  mean_abs_w;
  float  mean_abs_s2;
  float  frac_sub_half_lsb;
  float  bytes_per_sec;
  float  wall_sec;
  float  cum_net_energy;
};

static inline void build_x_ext(uint8_t u8, const float *spk4, int prev_spoke_act, float *x_ext) {
  encode_cochlea(u8, x_ext);
  int act_in = action_index_of_byte(u8);
  for (int a = 0; a < N_PHON; ++a) x_ext[OFF_PHON + a] = (act_in == a) ? 1.0f : 0.0f;
  if (spk4) {
    for (int s = 0; s < N_SPK; ++s) x_ext[OFF_SPK + s] = spk4[s];
  } else {
    for (int s = 0; s < N_SPK; ++s) x_ext[OFF_SPK + s] = 0.0f;
  }
  if (prev_spoke_act >= 0) {
    float ang = 0.7853981633974483f * float(prev_spoke_act);
    x_ext[OFF_PROP + 0] = 0.35f;
    x_ext[OFF_PROP + 1] = 0.35f * std::cos(ang);
    x_ext[OFF_PROP + 2] = 0.35f * std::sin(ang);
  } else {
    x_ext[OFF_PROP + 0] = x_ext[OFF_PROP + 1] = x_ext[OFF_PROP + 2] = 0.0f;
  }
  x_ext[IDX_GLOT] = 0.0f;
}

template <typename BrainT>
static inline void run_probe_stream(
    BrainT &brain,
    const EnergyConfigV12 &ecfg,
    int T_probe,
    const uint8_t *u8_probe,
    const int32_t *win_id_probe,
    const int8_t  *win_tgt_probe,
    int num_probe_wins,
    int &out_tot, int &out_ok, int &out_spoke)
{
  auto snap = brain.take_fast_snapshot();
  brain.reset_fast_activity_for_probe();

  int prev_spoke_act = -1;
  int answered_win = -1;
  int last_seen_win = -1;
  int tot = 0, ok = 0, spk_cnt = 0;
  float x_ext[N_BND];

  for (int t = 0; t < T_probe; ++t) {
    int wid = int(win_id_probe[t]);
    if (wid != last_seen_win) {
      if (wid >= 0 && wid < num_probe_wins) tot++;
      last_seen_win = wid;
    }
    build_x_ext(u8_probe[t], nullptr, prev_spoke_act, x_ext);
    if constexpr (std::is_same_v<BrainT, DenseLivingBrainIFT1>) {
      brain.step(x_ext, 0.0f, 0.0f, ecfg.E_init, false, false);
    } else {
      brain.step(x_ext, 0.0f, 0.0f, false);
    }

    float glot = 1.0f + brain.h[IDX_GLOT];
    int pred = 0;
    float best_v = brain.cur[OFF_PHON] * glot;
    for (int a = 1; a < N_PHON; ++a) {
      float va = brain.cur[OFF_PHON + a] * glot;
      if (va > best_v) { best_v = va; pred = a; }
    }
    bool spoke = (best_v >= ecfg.speak_th);
    prev_spoke_act = spoke ? pred : -1;

    if (wid >= 0 && wid < num_probe_wins && spoke && answered_win != wid) {
      answered_win = wid;
      spk_cnt++;
      if (pred == int(win_tgt_probe[wid])) ok++;
    }
  }

  brain.restore_fast_snapshot(snap);
  out_tot = tot;
  out_ok = ok;
  out_spoke = spk_cnt;
}

extern "C" {

// Exact v12 parity check entry point (T=500 or any T, single stream)
int ift1_parity_eval(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage, float ramp,
    uint64_t life_seed, int T,
    const uint8_t *u8_seq,
    const float   *spk_seq,
    const int16_t *win_id_seq,
    const int8_t  *win_tgt_seq,
    const uint8_t *win_cat_seq,
    int num_wins,
    int plasticity_on, int mitosis_on, int num_threads,
    ParityResult *out_res)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV12 ecfg = EnergyConfigV12::stage_cfg(stage, ramp);
  DenseLivingBrainIFT1 brain;
  brain.init_birth(n_max, n_init_hid, MODE_FP32, dna_raw, hc, hl, life_seed, ecfg);

  float E = ecfg.E_init;
  float cum_net_E = 0.0f;
  float prev_dE = 0.0f;
  int repro = 0, ticks_alive = 0, mit_tot = 0;
  int prev_spoke_act = -1, answered_win = -1, last_seen_win = -1;
  int k1_tot = 0, k1_ok = 0;
  long long hid_fire_sum = 0;
  float max_tr = -1e9f;
  float x_ext[N_BND];

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (wid >= 0 && wid < num_wins && win_cat_seq[wid] == 0) k1_tot++;
      last_seen_win = wid;
    }
    build_x_ext(u8_seq[t], &spk_seq[size_t(t) * 4], prev_spoke_act, x_ext);
    float blood_dE = tanhf_c(prev_dE * 0.1f);
    float blood_E  = clampf((E - ecfg.E_init) / ecfg.E_init, -1.0f, 2.0f);

    StepTelemetry sinfo = brain.step(x_ext, blood_dE, blood_E, E, plasticity_on != 0, mitosis_on != 0);
    mit_tot += sinfo.mitosis_ev;
    hid_fire_sum += sinfo.n_hid_firing;
    if (sinfo.max_trophic > max_tr) max_tr = sinfo.max_trophic;

    float glot = 1.0f + brain.h[IDX_GLOT];
    int pred = 0;
    float best_v = brain.cur[OFF_PHON] * glot;
    for (int a = 1; a < N_PHON; ++a) {
      float va = brain.cur[OFF_PHON + a] * glot;
      if (va > best_v) { best_v = va; pred = a; }
    }
    bool spoke = (best_v >= ecfg.speak_th);
    prev_spoke_act = spoke ? pred : -1;

    float R_gain = 0.0f, R_loss = 0.0f;
    if (wid >= 0 && wid < num_wins && spoke) {
      if (answered_win == wid) {
        R_loss = 0.5f * ecfg.E_toxin;
      } else {
        answered_win = wid;
        int tgt = int(win_tgt_seq[wid]);
        if (tgt >= 0 && pred == tgt) {
          R_gain = ecfg.E_food;
          if (win_cat_seq[wid] == 0) k1_ok++;
        } else {
          R_loss = ecfg.E_toxin;
        }
      }
    }
    float spk_cost = spoke ? ecfg.C_speak_ATP : 0.0f;
    float dE = R_gain - R_loss - ecfg.C_basal - float(sinfo.brain_atp) - spk_cost;
    E += dE;
    cum_net_E += dE;
    prev_dE = dE;
    ticks_alive++;
    while (E >= ecfg.E_cap) { E -= ecfg.E_export; repro++; }
    if (E <= 0.0f) { E = 0.0f; break; }
  }

  ParityResult r{};
  r.fitness         = float(double(cum_net_E) + 25.0 * double(repro) + 0.005 * double(ticks_alive));
  r.cum_net_energy  = cum_net_E;
  r.energy_final    = E;
  r.g_inh_final     = brain.g_inh;
  r.mean_active_hid = ticks_alive > 0 ? float(double(hid_fire_sum) / double(ticks_alive)) : 0.0f;
  r.max_trophic     = max_tr;
  r.ticks_alive     = ticks_alive;
  r.repro_count     = repro;
  r.awake_final     = brain.n_awake;
  r.mitosis_total   = mit_tot;
  r.known_1hop_tot  = k1_tot;
  r.known_1hop_ok   = k1_ok;
  *out_res = r;
  return 0;
}

// Run full multi-chapter continuous marathon on DenseLivingBrainIFT1 (FP32 or int8_nearest)
int ift1_run_dense_marathon(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int quant_mode,
    int native_mitosis_on, int surplus_mitosis_on, int surplus_grow_step,
    uint64_t life_seed, int num_threads,
    int num_chapters, int chapter_len,
    const uint8_t *u8_all,         // [num_chapters * chapter_len]
    const int32_t *win_id_all,     // [num_chapters * chapter_len] (-1 for prose, 0..max_wins-1 per chapter)
    const int8_t  *win_tgt_all,    // [num_chapters * max_wins_per_ch]
    int max_wins_per_ch,
    const int32_t *num_wins_ch,    // [num_chapters]
    int T_probe_ch1,
    const uint8_t *u8_probe_ch1,
    const int32_t *win_id_probe_ch1,
    const int8_t  *win_tgt_probe_ch1,
    int num_probe_wins_ch1,
    const char *save_ckpt_path,    // final persistent .brain checkpoint path (or empty)
    int save_every_ch,             // 0 = only final, 1 = also save final
    ChapterMetrics *out_metrics)   // [num_chapters]
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV12 ecfg = EnergyConfigV12::stage_cfg(1, 1.0f);
  DenseLivingBrainIFT1 brain;
  brain.init_birth(n_max, n_init_hid, quant_mode, dna_raw, hc, hl, life_seed, ecfg);

  double E = ecfg.E_init;
  double cum_net_E = 0.0;
  double prev_dE = 0.0;
  int repro_cum = 0;
  int resusc_cum = 0;
  int prev_spoke_act = -1;
  float x_ext[N_BND];

  for (int ch = 0; ch < num_chapters; ++ch) {
    const uint8_t *u8_seq   = &u8_all[size_t(ch) * size_t(chapter_len)];
    const int32_t *wid_seq  = &win_id_all[size_t(ch) * size_t(chapter_len)];
    const int8_t  *wtgt_seq = &win_tgt_all[size_t(ch) * size_t(max_wins_per_ch)];
    const int n_wins = num_wins_ch[ch];

    int repro_ch = 0, resusc_ch = 0, mit_nat_ch = 0, mit_surp_ch = 0;
    int q_tot = 0, q_ok = 0, q_spoke = 0;
    int prose_t = 0, prose_sil = 0;
    int answered_win = -1, last_seen_win = -1;
    long long hid_fire_sum = 0, edges_sum = 0, sub_half_sum = 0;
    float max_tr = -1e9f;

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < chapter_len; ++t) {
      int wid = int(wid_seq[t]);
      if (wid != last_seen_win) {
        if (wid >= 0 && wid < n_wins) q_tot++;
        last_seen_win = wid;
      }
      build_x_ext(u8_seq[t], nullptr, prev_spoke_act, x_ext);
      float blood_dE = tanhf_c(float(prev_dE) * 0.1f);
      float blood_E  = clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f);

      StepTelemetry sinfo = brain.step(x_ext, blood_dE, blood_E, float(E), true, native_mitosis_on != 0);
      mit_nat_ch   += sinfo.mitosis_ev;
      hid_fire_sum += sinfo.n_hid_firing;
      edges_sum    += sinfo.edges_eval;
      sub_half_sum += sinfo.sub_half_lsb;
      if (sinfo.max_trophic > max_tr) max_tr = sinfo.max_trophic;

      float glot = 1.0f + brain.h[IDX_GLOT];
      int pred = 0;
      float best_v = brain.cur[OFF_PHON] * glot;
      for (int a = 1; a < N_PHON; ++a) {
        float va = brain.cur[OFF_PHON + a] * glot;
        if (va > best_v) { best_v = va; pred = a; }
      }
      bool spoke = (best_v >= ecfg.speak_th);
      prev_spoke_act = spoke ? pred : -1;

      double R_gain = 0.0, R_loss = 0.0;
      if (wid < 0) {
        prose_t++;
        if (!spoke) prose_sil++;
      } else if (wid < n_wins && spoke) {
        if (answered_win == wid) {
          R_loss = 0.5 * double(ecfg.E_toxin);
        } else {
          answered_win = wid;
          q_spoke++;
          if (pred == int(wtgt_seq[wid])) {
            R_gain = double(ecfg.E_food);
            q_ok++;
          } else {
            R_loss = double(ecfg.E_toxin);
          }
        }
      }

      double spk_cost = spoke ? double(ecfg.C_speak_ATP) : 0.0;
      double dE = R_gain - R_loss - double(ecfg.C_basal) - sinfo.brain_atp - spk_cost;
      E += dE;
      cum_net_E += dE;
      prev_dE = dE;

      while (E >= double(ecfg.E_cap)) {
        E -= double(ecfg.E_export);
        repro_ch++;
        repro_cum++;
        if (surplus_mitosis_on && brain.n_awake < brain.N_max) {
          mit_surp_ch += brain.awaken_surplus_minicolumn(surplus_grow_step);
        }
      }
      if (E <= 0.0) {
        // Resuscitate WITHOUT wiping W or S2 so the single living connectome survives all 1M bytes!
        resusc_ch++;
        resusc_cum++;
        E = double(ecfg.E_init);
        prev_dE = 0.0;
      }
    }
    auto t1 = std::chrono::steady_clock::now();
    double wall = std::chrono::duration<double>(t1 - t0).count();

    // Non-destructive Chapter-1 Childhood Retention Probe (plasticity_on=false)
    int p_tot = 0, p_ok = 0, p_spk = 0;
    run_probe_stream(brain, ecfg, T_probe_ch1, u8_probe_ch1, win_id_probe_ch1,
                     win_tgt_probe_ch1, num_probe_wins_ch1, p_tot, p_ok, p_spk);

    ConnectomeStats cst = brain.measure_stats();

    ChapterMetrics m{};
    m.chapter_idx                = ch + 1;
    m.cum_bytes                  = (ch + 1) * chapter_len;
    m.n_awake_end                = brain.n_awake;
    m.repro_in_chapter           = repro_ch;
    m.repro_cum                  = repro_cum;
    m.resuscitations_in_chapter  = resusc_ch;
    m.resuscitations_cum         = resusc_cum;
    m.mitosis_native_in_chapter  = mit_nat_ch;
    m.mitosis_surplus_in_chapter = mit_surp_ch;
    m.cur_queries_tot            = q_tot;
    m.cur_queries_ok             = q_ok;
    m.cur_queries_spoke          = q_spoke;
    m.ch1_probe_tot              = p_tot;
    m.ch1_probe_ok               = p_ok;
    m.ch1_probe_spoke            = p_spk;
    m.prose_ticks                = prose_t;
    m.prose_silent_ticks         = prose_sil;
    m.cur_chapter_acc            = q_tot > 0 ? float(q_ok) / float(q_tot) : 0.0f;
    m.ch1_retention_acc          = p_tot > 0 ? float(p_ok) / float(p_tot) : 0.0f;
    m.ch1_spoke_rate             = p_tot > 0 ? float(p_spk) / float(p_tot) : 0.0f;
    m.prose_silence              = prose_t > 0 ? float(prose_sil) / float(prose_t) : 1.0f;
    m.g_inh_end                  = brain.g_inh;
    m.mean_active_hid            = float(double(hid_fire_sum) / double(chapter_len));
    m.max_trophic_seen           = max_tr;
    m.w_sat_127_pct              = float(cst.w_sat_127_pct);
    m.w_nonzero_pct              = float(cst.w_nonzero_pct);
    m.s2_consol_pct              = float(cst.s2_consol_pct);
    m.s2_sat_127_pct             = float(cst.s2_sat_127_pct);
    m.mean_abs_w                 = float(cst.mean_abs_w);
    m.mean_abs_s2                = float(cst.mean_abs_s2);
    m.frac_sub_half_lsb          = edges_sum > 0 ? float(double(sub_half_sum) / double(edges_sum)) : 0.0f;
    m.bytes_per_sec              = wall > 1e-9 ? float(double(chapter_len) / wall) : 0.0f;
    m.wall_sec                   = float(wall);
    m.cum_net_energy             = float(cum_net_E);
    out_metrics[ch] = m;
    std::fprintf(stderr,
        "    [live dense N=%d %s] Ch%2d (%4dk B) awake=%5d CurAcc=%5.1f%% Ch1Ret=%5.1f%% w127=%5.2f%% S2=%5.2f%% g=%.2f actH=%4.1f repro=%4d resus=%3d %.1f B/s (%.1fs)\n",
        n_max, quant_mode ? "int8" : "FP32", ch + 1, m.cum_bytes / 1000, m.n_awake_end,
        100.0f * m.cur_chapter_acc, 100.0f * m.ch1_retention_acc,
        m.w_sat_127_pct, m.s2_consol_pct, m.g_inh_end, m.mean_active_hid,
        m.repro_cum, m.resuscitations_cum, m.bytes_per_sec, m.wall_sec);
    std::fflush(stderr);

    if (save_every_ch && save_ckpt_path && save_ckpt_path[0]) {
      brain.save_checkpoint(save_ckpt_path);
    }
  }

  if (!save_every_ch && save_ckpt_path && save_ckpt_path[0]) {
    brain.save_checkpoint(save_ckpt_path);
  }
  return 0;
}

// Run continuous marathon on 4KB-Page Fixed-Fanout Persistent NVMe/mmap 1B-Synapse Brain
// N_total = 262,144 (1.04 Billion int8 synapses = exact 1.0 GiB on NVMe)
int ift1_run_nvme_1b_marathon(
    const char *nvme_bin_path,
    const char *nvme_meta_path,
    const float *dna_raw, int hc, int hl,
    int n_total, int n_init_hid,
    int surplus_mitosis_on, int surplus_grow_step,
    uint64_t life_seed, int num_threads,
    int num_chapters, int chapter_len,
    const uint8_t *u8_all,
    const int32_t *win_id_all,
    const int8_t  *win_tgt_all,
    int max_wins_per_ch,
    const int32_t *num_wins_ch,
    int T_probe_ch1,
    const uint8_t *u8_probe_ch1,
    const int32_t *win_id_probe_ch1,
    const int8_t  *win_tgt_probe_ch1,
    int num_probe_wins_ch1,
    ChapterMetrics *out_metrics)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfigV12 ecfg = EnergyConfigV12::stage_cfg(1, 1.0f);
  NVMeSparseBrainIFT1 brain;
  if (!brain.init_or_create(nvme_bin_path, n_total, n_init_hid, dna_raw, hc, hl, life_seed, ecfg)) {
    return -1;
  }

  double E = ecfg.E_init;
  double cum_net_E = 0.0;
  double prev_dE = 0.0;
  int repro_cum = 0;
  int resusc_cum = 0;
  int prev_spoke_act = -1;
  float x_ext[N_BND];

  for (int ch = 0; ch < num_chapters; ++ch) {
    const uint8_t *u8_seq   = &u8_all[size_t(ch) * size_t(chapter_len)];
    const int32_t *wid_seq  = &win_id_all[size_t(ch) * size_t(chapter_len)];
    const int8_t  *wtgt_seq = &win_tgt_all[size_t(ch) * size_t(max_wins_per_ch)];
    const int n_wins = num_wins_ch[ch];

    int repro_ch = 0, resusc_ch = 0, mit_surp_ch = 0;
    int q_tot = 0, q_ok = 0, q_spoke = 0;
    int prose_t = 0, prose_sil = 0;
    int answered_win = -1, last_seen_win = -1;
    long long hid_fire_sum = 0, edges_sum = 0, sub_half_sum = 0;
    float max_tr = -1e9f;

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < chapter_len; ++t) {
      int wid = int(wid_seq[t]);
      if (wid != last_seen_win) {
        if (wid >= 0 && wid < n_wins) q_tot++;
        last_seen_win = wid;
      }
      build_x_ext(u8_seq[t], nullptr, prev_spoke_act, x_ext);
      float blood_dE = tanhf_c(float(prev_dE) * 0.1f);
      float blood_E  = clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f);

      StepTelemetry sinfo = brain.step(x_ext, blood_dE, blood_E, true);
      hid_fire_sum += sinfo.n_hid_firing;
      edges_sum    += sinfo.edges_eval;
      sub_half_sum += sinfo.sub_half_lsb;
      if (sinfo.max_trophic > max_tr) max_tr = sinfo.max_trophic;

      float glot = 1.0f + brain.h[IDX_GLOT];
      int pred = 0;
      float best_v = brain.cur[OFF_PHON] * glot;
      for (int a = 1; a < N_PHON; ++a) {
        float va = brain.cur[OFF_PHON + a] * glot;
        if (va > best_v) { best_v = va; pred = a; }
      }
      bool spoke = (best_v >= ecfg.speak_th);
      prev_spoke_act = spoke ? pred : -1;

      double R_gain = 0.0, R_loss = 0.0;
      if (wid < 0) {
        prose_t++;
        if (!spoke) prose_sil++;
      } else if (wid < n_wins && spoke) {
        if (answered_win == wid) {
          R_loss = 0.5 * double(ecfg.E_toxin);
        } else {
          answered_win = wid;
          q_spoke++;
          if (pred == int(wtgt_seq[wid])) {
            R_gain = double(ecfg.E_food);
            q_ok++;
          } else {
            R_loss = double(ecfg.E_toxin);
          }
        }
      }

      double spk_cost = spoke ? double(ecfg.C_speak_ATP) : 0.0;
      double dE = R_gain - R_loss - double(ecfg.C_basal) - sinfo.brain_atp - spk_cost;
      E += dE;
      cum_net_E += dE;
      prev_dE = dE;

      while (E >= double(ecfg.E_cap)) {
        E -= double(ecfg.E_export);
        repro_ch++;
        repro_cum++;
        if (surplus_mitosis_on && brain.n_awake < brain.N_total) {
          mit_surp_ch += brain.awaken_surplus_minicolumn(surplus_grow_step);
        }
      }
      if (E <= 0.0) {
        resusc_ch++;
        resusc_cum++;
        E = double(ecfg.E_init);
        prev_dE = 0.0;
      }
    }
    auto t1 = std::chrono::steady_clock::now();
    double wall = std::chrono::duration<double>(t1 - t0).count();

    // Non-destructive Chapter-1 Childhood Retention Probe
    int p_tot = 0, p_ok = 0, p_spk = 0;
    run_probe_stream(brain, ecfg, T_probe_ch1, u8_probe_ch1, win_id_probe_ch1,
                     win_tgt_probe_ch1, num_probe_wins_ch1, p_tot, p_ok, p_spk);

    // Sync persistent mmap pages to NVMe at checkpoint!
    brain.sync_to_nvme(nvme_meta_path);
    ConnectomeStats cst = brain.measure_stats();

    ChapterMetrics m{};
    m.chapter_idx                = ch + 1;
    m.cum_bytes                  = (ch + 1) * chapter_len;
    m.n_awake_end                = brain.n_awake;
    m.repro_in_chapter           = repro_ch;
    m.repro_cum                  = repro_cum;
    m.resuscitations_in_chapter  = resusc_ch;
    m.resuscitations_cum         = resusc_cum;
    m.mitosis_native_in_chapter  = 0;
    m.mitosis_surplus_in_chapter = mit_surp_ch;
    m.cur_queries_tot            = q_tot;
    m.cur_queries_ok             = q_ok;
    m.cur_queries_spoke          = q_spoke;
    m.ch1_probe_tot              = p_tot;
    m.ch1_probe_ok               = p_ok;
    m.ch1_probe_spoke            = p_spk;
    m.prose_ticks                = prose_t;
    m.prose_silent_ticks         = prose_sil;
    m.cur_chapter_acc            = q_tot > 0 ? float(q_ok) / float(q_tot) : 0.0f;
    m.ch1_retention_acc          = p_tot > 0 ? float(p_ok) / float(p_tot) : 0.0f;
    m.ch1_spoke_rate             = p_tot > 0 ? float(p_spk) / float(p_tot) : 0.0f;
    m.prose_silence              = prose_t > 0 ? float(prose_sil) / float(prose_t) : 1.0f;
    m.g_inh_end                  = brain.g_inh;
    m.mean_active_hid            = float(double(hid_fire_sum) / double(chapter_len));
    m.max_trophic_seen           = max_tr;
    m.w_sat_127_pct              = float(cst.w_sat_127_pct);
    m.w_nonzero_pct              = float(cst.w_nonzero_pct);
    m.s2_consol_pct              = float(cst.s2_consol_pct);
    m.s2_sat_127_pct             = float(cst.s2_sat_127_pct);
    m.mean_abs_w                 = float(cst.mean_abs_w);
    m.mean_abs_s2                = float(cst.mean_abs_s2);
    m.frac_sub_half_lsb          = edges_sum > 0 ? float(double(sub_half_sum) / double(edges_sum)) : 0.0f;
    m.bytes_per_sec              = wall > 1e-9 ? float(double(chapter_len) / wall) : 0.0f;
    m.wall_sec                   = float(wall);
    m.cum_net_energy             = float(cum_net_E);
    out_metrics[ch] = m;
    std::fprintf(stderr,
        "    [live nvme 1B N=%d] Ch%2d (%4dk B) awake=%6d CurAcc=%5.1f%% Ch1Ret=%5.1f%% w127=%5.2f%% S2=%5.2f%% g=%.2f actH=%4.1f repro=%4d resus=%3d %.1f B/s (%.1fs)\n",
        n_total, ch + 1, m.cum_bytes / 1000, m.n_awake_end,
        100.0f * m.cur_chapter_acc, 100.0f * m.ch1_retention_acc,
        m.w_sat_127_pct, m.s2_consol_pct, m.g_inh_end, m.mean_active_hid,
        m.repro_cum, m.resuscitations_cum, m.bytes_per_sec, m.wall_sec);
    std::fflush(stderr);
  }

  brain.close_mmap();
  return 0;
}

} // extern "C"
