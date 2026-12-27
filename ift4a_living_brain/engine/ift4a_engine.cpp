// ============================================================================
// Starship IFT-4A C++17 Native Engine — Adult-Cortex Percolation,
// Co-Active Structural Spine Turnover (Chklovskii-Svoboda Filopodia) &
// Load/Crowding-Gated Neurogenesis on Exact 4KB NVMe/mmap Pages
// Strictly CPU + NVMe ONLY (OMP_NUM_THREADS=12, Zero CUDA/GPU). Zero DNA Edits.
// ============================================================================

#include "../core/nvme_synaptogenesis_ift4a.hpp"
#include <chrono>

using namespace ift4a;

static constexpr uint8_t CAT_1HOP = 0;
static constexpr uint8_t CAT_2HOP = 3;
static constexpr uint8_t CAT_3HOP = 8;

struct ParityResult4A {
  float fitness;
  float cum_net_energy;
  float energy_final;
  float g_inh_final;
  float mean_active_hid;
  int   ticks_alive;
  int   repro_count;
  int   awake_final;
};

struct ChapterMetrics4A {
  int       chapter_idx;
  int       cum_bytes;
  int       n_awake_end;
  int       repro_in_chapter;
  int       repro_cum;
  int       resusc_in_chapter;
  int       resusc_cum;
  int       load_growth_events_ch;
  int       load_growth_events_cum;
  int       q1_tot, q1_ok;
  int       q2_tot, q2_ok;
  int       q3_tot, q3_ok;
  int       ch1_probe_tot, ch1_probe_ok, ch1_probe_spoke;
  float     acc_1hop;
  float     acc_2hop;
  float     acc_3hop;
  float     acc_all;
  float     ch1_retention_acc;
  float     prose_silence;
  float     g_inh_end;
  float     mean_active_hid;
  float     mean_elig_post;
  float     mean_edges_eval;
  float     w_sat_127_pct;
  float     s2_consol_pct;
  float     filo_wired_pct;
  float     filo_captured_pct;
  float     active_col_occ_pct;
  float     cc_coact_hit_rate;
  long long filo_turnovers_ch;
  long long filo_turnovers_cum;
  float     bytes_per_sec;
  float     wall_sec;
  float     cum_net_energy;
};

struct EbbinghausResult4A {
  float ch1_0shot_acc;
  float ch1_1shot_acc;
  float ch1_3shot_acc;
  float novel_0shot_acc;
  float novel_1shot_acc;
  float novel_3shot_acc;
  float savings_1shot;
  float savings_3shot;
  int   ch1_probe_tot;
  int   novel_probe_tot;
};

struct V14StagePricing {
  float C_basal, E_food_1hop, E_food_2hop, E_food_3hop, E_toxin, C_speak_ATP, E_cap;
  float c_hid_maint, c_spike_atp, c_vesicle_atp;
};

static inline V14StagePricing get_v14_pricing(int stage, float ramp) {
  float r = clampf(ramp, 0.0f, 1.0f);
  V14StagePricing p{};
  p.C_basal = 0.052f; p.E_cap = 300.0f;
  p.c_hid_maint = 0.012f; p.c_spike_atp = 0.040f; p.c_vesicle_atp = 0.025f;
  if (stage <= 1) {
    p.E_food_1hop = 38.0f - 2.0f * r;
    p.E_food_2hop = p.E_food_3hop = p.E_food_1hop;
    p.E_toxin     = 6.5f * std::pow(12.0f / 6.5f, r);
    p.C_speak_ATP = 0.08f + 0.14f * r;
    p.c_hid_maint = 0.005f + 0.007f * r;
    p.c_spike_atp = 0.018f + 0.022f * r;
    p.c_vesicle_atp = 0.012f + 0.013f * r;
  } else if (stage == 3) {
    p.C_basal     = 0.082f;
    p.E_food_1hop = 14.0f;
    p.E_food_2hop = 42.0f;
    p.E_food_3hop = 64.0f;
    p.E_toxin     = 6.0f * std::pow(14.0f / 6.0f, r);
    p.C_speak_ATP = 0.12f + 0.10f * r;
  } else {
    p.E_food_1hop = p.E_food_2hop = p.E_food_3hop = 28.0f;
    p.E_toxin     = 6.0f * std::pow(22.0f / 6.0f, r);
    p.C_speak_ATP = 0.12f + 0.10f * r;
  }
  return p;
}

static inline EnergyConfig make_ecfg(const V14StagePricing &p) {
  EnergyConfig e{};
  e.E_init = 100.0f; e.E_cap = p.E_cap; e.E_export = 140.0f;
  e.E_food = p.E_food_1hop; e.E_toxin = p.E_toxin;
  e.C_basal = p.C_basal; e.C_speak_ATP = p.C_speak_ATP; e.speak_th = 0.32f;
  e.c_hid_maint = p.c_hid_maint; e.c_spike_atp = p.c_spike_atp; e.c_vesicle_atp = p.c_vesicle_atp;
  e.mitosis_cost = 4.0f; e.apoptosis_th = -2.5f;
  return e;
}

static inline void build_x_ext(uint8_t u8, const float *spk4, int prev_spoke_act, float *x_ext) {
  encode_cochlea(u8, x_ext);
  int act_in = action_index_of_byte(u8);
  for (int a = 0; a < N_PHON; ++a) x_ext[OFF_PHON + a] = (act_in == a) ? 1.0f : 0.0f;
  if (spk4) { for (int s = 0; s < N_SPK; ++s) x_ext[OFF_SPK + s] = spk4[s]; }
  else      { for (int s = 0; s < N_SPK; ++s) x_ext[OFF_SPK + s] = 0.0f; }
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

static inline void run_probe_stream_nvme(
    NVMeSynaptogenesisBrainIFT4A &brain, const EnergyConfig &ecfg,
    int T_probe, const uint8_t *u8_probe,
    const int32_t *win_id_probe, const int8_t *win_tgt_probe,
    int num_probe_wins, int &out_tot, int &out_ok, int &out_spoke)
{
  auto snap = brain.take_fast_snapshot();
  brain.reset_fast_activity_for_probe();
  int prev_spoke_act = -1, answered_win = -1, last_seen_win = -1;
  int tot = 0, ok = 0, spk_cnt = 0;
  float x_ext[N_BND];
  for (int t = 0; t < T_probe; ++t) {
    int wid = win_id_probe[t];
    if (wid != last_seen_win) {
      if (wid >= 0 && wid < num_probe_wins) tot++;
      last_seen_win = wid;
    }
    build_x_ext(u8_probe[t], nullptr, prev_spoke_act, x_ext);
    brain.step(x_ext, 0.0f, 0.0f, false);
    float glot = 1.0f + brain.h[IDX_GLOT];
    int pred = 0; float best_v = brain.cur[OFF_PHON] * glot;
    for (int a = 1; a < N_PHON; ++a) {
      float va = brain.cur[OFF_PHON + a] * glot;
      if (va > best_v) { best_v = va; pred = a; }
    }
    bool spoke = (best_v >= ecfg.speak_th);
    prev_spoke_act = spoke ? pred : -1;
    if (wid >= 0 && wid < num_probe_wins && spoke && answered_win != wid) {
      answered_win = wid; spk_cnt++;
      if (pred == int(win_tgt_probe[wid])) ok++;
    }
  }
  brain.restore_fast_snapshot(snap);
  out_tot = tot; out_ok = ok; out_spoke = spk_cnt;
}

static inline void run_reminder_pass_nvme(
    NVMeSynaptogenesisBrainIFT4A &brain, const EnergyConfig &ecfg,
    int T_rem, const uint8_t *u8_rem)
{
  brain.reset_fast_activity_for_probe();
  int prev_spoke_act = -1;
  float x_ext[N_BND];
  for (int t = 0; t < T_rem; ++t) {
    build_x_ext(u8_rem[t], nullptr, prev_spoke_act, x_ext);
    brain.step(x_ext, 0.0f, 0.0f, true);
    float glot = 1.0f + brain.h[IDX_GLOT];
    int pred = 0; float best_v = brain.cur[OFF_PHON] * glot;
    for (int a = 1; a < N_PHON; ++a) {
      float va = brain.cur[OFF_PHON + a] * glot;
      if (va > best_v) { best_v = va; pred = a; }
    }
    prev_spoke_act = (best_v >= ecfg.speak_th) ? pred : -1;
  }
}

extern "C" {

// Mandatory Gate-0 exact T=500 v14 parity check (ca_cutoff=0.04, synaptogenesis=OFF)
int ift4a_parity_eval(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int stage, float ramp,
    uint64_t base_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int8_t *win_tgt_seq,
    const uint8_t *win_cat_seq, int num_wins,
    ParityResult4A *out_res)
{
  V14StagePricing pr = get_v14_pricing(stage, ramp);
  EnergyConfig ecfg = make_ecfg(pr);
  uint64_t s0_seed = mix64(base_seed ^ 0x9e3779b97f4a7c15ULL);
  DenseParityBrainV14 brain;
  brain.init_birth(n_max, n_init_hid, dna_raw, hc, hl, s0_seed, ecfg, 0.04f);

  float E = ecfg.E_init, cum_net_E = 0.0f, prev_dE = 0.0f;
  int repro = 0, ticks_alive = 0, prev_spoke_act = -1, answered_win = -1;
  long long hid_fire_sum = 0;
  float x_ext[N_BND];

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    build_x_ext(u8_seq[t], &spk_seq[size_t(t) * 4], prev_spoke_act, x_ext);
    float b_dE = tanhf_c(prev_dE * 0.1f);
    float b_E  = clampf((E - ecfg.E_init) / ecfg.E_init, -1.0f, 2.0f);
    StepTelemetry sinfo = brain.step(x_ext, b_dE, b_E, true);
    hid_fire_sum += sinfo.n_hid_firing;

    float glot = 1.0f + brain.h[IDX_GLOT];
    int pred = 0; float best_v = brain.cur[OFF_PHON] * glot;
    for (int a = 1; a < N_PHON; ++a) {
      float va = brain.cur[OFF_PHON + a] * glot;
      if (va > best_v) { best_v = va; pred = a; }
    }
    bool spoke = (best_v >= ecfg.speak_th);
    prev_spoke_act = spoke ? pred : -1;

    float R_gain = 0.0f, R_loss = 0.0f;
    if (wid >= 0 && wid < num_wins && spoke) {
      uint8_t cat = win_cat_seq[wid];
      if (answered_win == wid) R_loss = 0.5f * pr.E_toxin;
      else {
        answered_win = wid;
        int tgt = int(win_tgt_seq[wid]);
        if (tgt >= 0 && pred == tgt) {
          if (cat == CAT_2HOP)      R_gain = pr.E_food_2hop;
          else if (cat == CAT_3HOP) R_gain = pr.E_food_3hop;
          else                      R_gain = pr.E_food_1hop;
        } else {
          R_loss = pr.E_toxin;
        }
      }
    }
    float spk_cost = spoke ? pr.C_speak_ATP : 0.0f;
    float dE = R_gain - R_loss - pr.C_basal - float(sinfo.brain_atp) - spk_cost;
    E += dE; cum_net_E += dE; prev_dE = dE; ticks_alive++;
    while (E >= pr.E_cap) { E -= ecfg.E_export; repro++; }
    if (E <= 0.0f) { E = 0.0f; break; }
  }
  ParityResult4A r{};
  r.fitness         = float(double(cum_net_E) + 25.0 * double(repro) + 0.005 * double(ticks_alive));
  r.cum_net_energy  = cum_net_E;
  r.energy_final    = E;
  r.g_inh_final     = brain.g_inh;
  r.mean_active_hid = ticks_alive > 0 ? float(double(hid_fire_sum) / double(ticks_alive)) : 0.0f;
  r.ticks_alive     = ticks_alive;
  r.repro_count     = repro;
  r.awake_final     = brain.n_awake;
  *out_res = r;
  return 0;
}

// Unified 4-Arm NVMe Multi-Hop Flight Runner (Arms 1, 2, 3, 4)
//   growth_mode: 0 = fixed adult (Arm 2 & 3), 1 = surplus-only (Arm 1), 2 = load/crowding-gated + surplus (Arm 4)
int ift4a_run_nvme_flight(
    const float *dna_raw, int hc, int hl,
    int n_total, int n_init_hid,
    int adult_born_mode, int synaptogenesis_on, int b_turn_per_axon,
    int growth_mode, int grow_step, float spine_ca_cutoff,
    uint64_t life_seed, int num_threads,
    const char *nvme_path, const char *meta_path,
    int num_chapters, int chapter_len,
    const uint8_t *u8_all, const int32_t *win_id_all,
    const int8_t *win_tgt_all, const uint8_t *win_cat_all,
    int max_wins_per_ch, const int32_t *num_wins_ch,
    int T_p1, const uint8_t *u8_p1, const int32_t *wid_p1, const int8_t *wtgt_p1, int nw_p1,
    int T_r1, const uint8_t *u8_r1,
    int T_pn, const uint8_t *u8_pn, const int32_t *wid_pn, const int8_t *wtgt_pn, int nw_pn,
    int T_rn, const uint8_t *u8_rn,
    ChapterMetrics4A *out_metrics, EbbinghausResult4A *out_eb)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  // Exact same balanced Savanna multi-hop pricing as IFT-3A for 100% apples-to-apples comparison!
  V14StagePricing pr = get_v14_pricing(3, 1.0f);
  pr.C_basal     = 0.052f;
  pr.E_food_1hop = 28.0f;
  pr.E_food_2hop = 44.0f;
  pr.E_food_3hop = 64.0f;
  pr.E_toxin     = 14.0f;
  EnergyConfig ecfg = make_ecfg(pr);

  NVMeSynaptogenesisBrainIFT4A brain;
  if (!brain.init_or_create(nvme_path, n_total, n_init_hid,
                            synaptogenesis_on != 0, b_turn_per_axon, adult_born_mode != 0,
                            dna_raw, hc, hl, life_seed, ecfg, spine_ca_cutoff)) {
    return -1;
  }

  double E = ecfg.E_init, cum_net_E = 0.0, prev_dE = 0.0;
  int repro_cum = 0, resusc_cum = 0, load_grow_cum = 0, prev_spoke_act = -1;
  long long filo_turn_cum = 0;
  float x_ext[N_BND];

  for (int ch = 0; ch < num_chapters; ++ch) {
    const uint8_t *u8_seq   = &u8_all[size_t(ch) * size_t(chapter_len)];
    const int32_t *wid_seq  = &win_id_all[size_t(ch) * size_t(chapter_len)];
    const int8_t  *wtgt_seq = &win_tgt_all[size_t(ch) * size_t(max_wins_per_ch)];
    const uint8_t *wcat_seq = &win_cat_all[size_t(ch) * size_t(max_wins_per_ch)];
    const int n_wins = num_wins_ch[ch];

    int repro_ch = 0, resusc_ch = 0, load_grow_ch = 0;
    int resusc_window = 0;
    int q1_t = 0, q1_ok = 0, q2_t = 0, q2_ok = 0, q3_t = 0, q3_ok = 0;
    int prose_t = 0, prose_sil = 0, answered_win = -1, last_seen_win = -1;
    long long hid_fire_sum = 0, ep_sum = 0, edges_sum = 0;
    long long filo_turn_ch = 0, cc_chk = 0, cc_conn = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < chapter_len; ++t) {
      int wid = wid_seq[t];
      if (wid != last_seen_win) {
        if (wid >= 0 && wid < n_wins) {
          uint8_t cat = wcat_seq[wid];
          if (cat == CAT_1HOP) q1_t++;
          else if (cat == CAT_2HOP) q2_t++;
          else if (cat == CAT_3HOP) q3_t++;
        }
        last_seen_win = wid;
      }
      build_x_ext(u8_seq[t], nullptr, prev_spoke_act, x_ext);
      float b_dE = tanhf_c(float(prev_dE) * 0.1f);
      float b_E  = clampf(float((E - double(ecfg.E_init)) / double(ecfg.E_init)), -1.0f, 2.0f);
      StepTelemetry sinfo = brain.step(x_ext, b_dE, b_E, true);
      hid_fire_sum  += sinfo.n_hid_firing;
      ep_sum        += sinfo.n_elig_post;
      edges_sum     += sinfo.edges_eval;
      filo_turn_ch  += sinfo.filo_turnovers;
      cc_chk        += sinfo.cc_pairs_checked;
      cc_conn       += sinfo.cc_pairs_connected;

      float glot = 1.0f + brain.h[IDX_GLOT];
      int pred = 0; float best_v = brain.cur[OFF_PHON] * glot;
      for (int a = 1; a < N_PHON; ++a) {
        float va = brain.cur[OFF_PHON + a] * glot;
        if (va > best_v) { best_v = va; pred = a; }
      }
      bool spoke = (best_v >= ecfg.speak_th);
      prev_spoke_act = spoke ? pred : -1;

      double R_gain = 0.0, R_loss = 0.0;
      if (wid < 0) {
        prose_t++; if (!spoke) prose_sil++;
      } else if (wid < n_wins && spoke) {
        if (answered_win == wid) {
          R_loss = 0.5 * double(pr.E_toxin);
        } else {
          answered_win = wid;
          uint8_t cat = wcat_seq[wid];
          if (pred == int(wtgt_seq[wid])) {
            if (cat == CAT_2HOP)      { R_gain = double(pr.E_food_2hop); q2_ok++; }
            else if (cat == CAT_3HOP) { R_gain = double(pr.E_food_3hop); q3_ok++; }
            else                      { R_gain = double(pr.E_food_1hop); q1_ok++; }
          } else {
            R_loss = double(pr.E_toxin);
          }
        }
      }
      double spk_cost = spoke ? double(pr.C_speak_ATP) : 0.0;
      double dE = R_gain - R_loss - double(pr.C_basal) - sinfo.brain_atp - spk_cost;
      E += dE; cum_net_E += dE; prev_dE = dE;
      while (E >= double(pr.E_cap)) {
        E -= double(ecfg.E_export);
        repro_ch++; repro_cum++;
        if (growth_mode >= 1 && grow_step > 0 && brain.n_awake < brain.N_total) {
          brain.awaken_minicolumn(grow_step);
        }
      }
      if (E <= 0.0) {
        resusc_ch++; resusc_cum++; resusc_window++;
        E = double(ecfg.E_init); prev_dE = 0.0;
      }

      // Arm 4: Load/Crowding-Gated Neurogenesis (decoupled from caloric surplus!)
      if (growth_mode == 2 && grow_step > 0 && ((t + 1) & 511) == 0 && brain.n_awake < brain.N_total) {
        float occ = brain.measure_active_column_occupancy();
        if (occ >= 0.055f || resusc_window >= 2) {
          brain.awaken_minicolumn(grow_step);
          load_grow_ch++; load_grow_cum++;
        }
        resusc_window = 0;
      }
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    filo_turn_cum += filo_turn_ch;

    int pt = 0, po = 0, ps = 0;
    run_probe_stream_nvme(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, pt, po, ps);
    NVMeStats4A st = brain.measure_stats();
    brain.sync_to_nvme(meta_path);

    int qall_t = q1_t + q2_t + q3_t;
    int qall_o = q1_ok + q2_ok + q3_ok;
    ChapterMetrics4A cm{};
    cm.chapter_idx            = ch + 1;
    cm.cum_bytes              = (ch + 1) * chapter_len;
    cm.n_awake_end            = brain.n_awake;
    cm.repro_in_chapter       = repro_ch;
    cm.repro_cum              = repro_cum;
    cm.resusc_in_chapter      = resusc_ch;
    cm.resusc_cum             = resusc_cum;
    cm.load_growth_events_ch  = load_grow_ch;
    cm.load_growth_events_cum = load_grow_cum;
    cm.q1_tot = q1_t; cm.q1_ok = q1_ok;
    cm.q2_tot = q2_t; cm.q2_ok = q2_ok;
    cm.q3_tot = q3_t; cm.q3_ok = q3_ok;
    cm.ch1_probe_tot = pt; cm.ch1_probe_ok = po; cm.ch1_probe_spoke = ps;
    cm.acc_1hop           = q1_t > 0 ? float(q1_ok) / float(q1_t) : 0.0f;
    cm.acc_2hop           = q2_t > 0 ? float(q2_ok) / float(q2_t) : 0.0f;
    cm.acc_3hop           = q3_t > 0 ? float(q3_ok) / float(q3_t) : 0.0f;
    cm.acc_all            = qall_t > 0 ? float(qall_o) / float(qall_t) : 0.0f;
    cm.ch1_retention_acc  = pt > 0 ? float(po) / float(pt) : 0.0f;
    cm.prose_silence      = prose_t > 0 ? float(prose_sil) / float(prose_t) : 1.0f;
    cm.g_inh_end          = brain.g_inh;
    cm.mean_active_hid    = float(double(hid_fire_sum) / double(chapter_len));
    cm.mean_elig_post     = float(double(ep_sum) / double(chapter_len));
    cm.mean_edges_eval    = float(double(edges_sum) / double(chapter_len));
    cm.w_sat_127_pct      = float(st.w_sat_127_pct);
    cm.s2_consol_pct      = float(st.s2_consol_pct);
    cm.filo_wired_pct     = float(st.filo_wired_pct);
    cm.filo_captured_pct  = float(st.filo_captured_pct);
    cm.active_col_occ_pct = float(st.active_col_occ_pct);
    cm.cc_coact_hit_rate  = cc_chk > 0 ? float(double(cc_conn) / double(cc_chk)) : 0.0f;
    cm.filo_turnovers_ch  = filo_turn_ch;
    cm.filo_turnovers_cum = filo_turn_cum;
    cm.bytes_per_sec      = float(double(chapter_len) / std::max(1e-6, wall));
    cm.wall_sec           = float(wall);
    cm.cum_net_energy     = float(cum_net_E);
    out_metrics[ch] = cm;

    std::printf(
        "    [ift4a syn=%d gm=%d] Ch%2d (%4dkB) awake=%6d 1H=%5.1f%% 2H=%5.1f%% 3H=%5.1f%% Ch1=%5.1f%% "
        "ccHit=%5.1f%% filoCap=%4.1f%% w127=%4.2f%% actH=%4.1f ep=%4.0f rep=%3d res=%4d %.0f B/s (%.1fs)\n",
        synaptogenesis_on, growth_mode, ch + 1, (ch + 1) * chapter_len / 1000, brain.n_awake,
        100.0f * cm.acc_1hop, 100.0f * cm.acc_2hop, 100.0f * cm.acc_3hop, 100.0f * cm.ch1_retention_acc,
        100.0f * cm.cc_coact_hit_rate, cm.filo_captured_pct, cm.w_sat_127_pct,
        cm.mean_active_hid, cm.mean_elig_post, repro_cum, resusc_cum, cm.bytes_per_sec, cm.wall_sec);
    std::fflush(stdout);
  }

  // Final Ebbinghaus 0 -> 1 -> 3-shot re-learning protocol (non-destructive snapshot on 0-shot, then reminder)
  if (out_eb) {
    EbbinghausResult4A eb{};
    int t1, o1, s1, tn, on, sn;
    run_probe_stream_nvme(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, t1, o1, s1);
    run_probe_stream_nvme(brain, ecfg, T_pn, u8_pn, wid_pn, wtgt_pn, nw_pn, tn, on, sn);
    eb.ch1_probe_tot   = t1; eb.novel_probe_tot = tn;
    eb.ch1_0shot_acc   = t1 > 0 ? float(o1) / float(t1) : 0.0f;
    eb.novel_0shot_acc = tn > 0 ? float(on) / float(tn) : 0.0f;

    run_reminder_pass_nvme(brain, ecfg, T_r1, u8_r1);
    run_probe_stream_nvme(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, t1, o1, s1);
    eb.ch1_1shot_acc = t1 > 0 ? float(o1) / float(t1) : 0.0f;

    run_reminder_pass_nvme(brain, ecfg, T_rn, u8_rn);
    run_probe_stream_nvme(brain, ecfg, T_pn, u8_pn, wid_pn, wtgt_pn, nw_pn, tn, on, sn);
    eb.novel_1shot_acc = tn > 0 ? float(on) / float(tn) : 0.0f;

    for (int r = 0; r < 2; ++r) run_reminder_pass_nvme(brain, ecfg, T_r1, u8_r1);
    run_probe_stream_nvme(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, t1, o1, s1);
    eb.ch1_3shot_acc = t1 > 0 ? float(o1) / float(t1) : 0.0f;

    for (int r = 0; r < 2; ++r) run_reminder_pass_nvme(brain, ecfg, T_rn, u8_rn);
    run_probe_stream_nvme(brain, ecfg, T_pn, u8_pn, wid_pn, wtgt_pn, nw_pn, tn, on, sn);
    eb.novel_3shot_acc = tn > 0 ? float(on) / float(tn) : 0.0f;

    eb.savings_1shot = eb.ch1_1shot_acc - eb.novel_1shot_acc;
    eb.savings_3shot = eb.ch1_3shot_acc - eb.novel_3shot_acc;
    *out_eb = eb;
  }
  brain.close_mmap();
  return 0;
}

} // extern "C"
