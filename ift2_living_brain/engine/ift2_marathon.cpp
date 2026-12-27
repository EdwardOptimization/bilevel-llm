// ============================================================================
// Starship IFT-2A C++17 Native Marathon, Unbounded 1B NVMe Sprouting & Ebbinghaus Engine
// Strictly CPU + NVMe ONLY (Zero CUDA/GPU).
// ============================================================================

#include "../core/nvme_living_brain_ift2.hpp"
#include <chrono>
#include <type_traits>

using namespace ift2;

struct ParityResultV2 {
  float fitness;
  float cum_net_energy;
  float energy_final;
  float g_inh_final;
  float mean_active_hid;
  float mean_elig_post;
  float max_trophic;
  int   ticks_alive;
  int   repro_count;
  int   awake_final;
  int   mitosis_total;
  int   known_1hop_tot;
  int   known_1hop_ok;
};

struct ChapterMetricsV2 {
  int   chapter_idx;
  int   cum_bytes;
  int   n_awake_end;
  int   repro_in_chapter;
  int   repro_cum;
  int   resuscitations_in_chapter;
  int   resuscitations_cum;
  int   cur_queries_tot;
  int   cur_queries_ok;
  int   ch1_probe_tot;
  int   ch1_probe_ok;
  int   ch1_probe_spoke;
  float cur_chapter_acc;
  float ch1_retention_acc;
  float ch1_spoke_rate;
  float prose_silence;
  float g_inh_end;
  float mean_active_hid;
  float mean_elig_post;
  float mean_edges_eval;
  float w_sat_127_pct;
  float s2_consol_pct;
  float live_fanout_frac;
  float bytes_per_sec;
  float wall_sec;
  float cum_net_energy;
};

struct EbbinghausResult {
  float ch1_0shot_acc;
  float ch1_1shot_acc;
  float ch1_3shot_acc;
  float novel_0shot_acc;
  float novel_1shot_acc;
  float novel_3shot_acc;
  float savings_1shot; // ch1_1shot_acc - novel_1shot_acc
  float savings_3shot; // ch1_3shot_acc - novel_3shot_acc
  int   ch1_probe_tot;
  int   novel_probe_tot;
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
    BrainT &brain, const EnergyConfig &ecfg,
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
    if constexpr (std::is_same_v<BrainT, DenseLivingBrainIFT2>) {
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
  out_tot = tot; out_ok = ok; out_spoke = spk_cnt;
}

template <typename BrainT>
static inline void run_reminder_pass(
    BrainT &brain, const EnergyConfig &ecfg,
    int T_rem, const uint8_t *u8_rem)
{
  brain.reset_fast_activity_for_probe();
  int prev_spoke_act = -1;
  float x_ext[N_BND];
  for (int t = 0; t < T_rem; ++t) {
    build_x_ext(u8_rem[t], nullptr, prev_spoke_act, x_ext);
    if constexpr (std::is_same_v<BrainT, DenseLivingBrainIFT2>) {
      brain.step(x_ext, 0.0f, 0.0f, ecfg.E_init, true, false);
    } else {
      brain.step(x_ext, 0.0f, 0.0f, true);
    }
    float glot = 1.0f + brain.h[IDX_GLOT];
    int pred = 0; float best_v = brain.cur[OFF_PHON] * glot;
    for (int a = 1; a < N_PHON; ++a) {
      float va = brain.cur[OFF_PHON + a] * glot;
      if (va > best_v) { best_v = va; pred = a; }
    }
    prev_spoke_act = (best_v >= ecfg.speak_th) ? pred : -1;
  }
}

// Run Ebbinghaus Re-Learning Savings Protocol ("温故而知新") after saving clean 1M B brain:
// Compares 0-shot, 1-shot, and 3-shot re-learning of Chapter-1 childhood entities vs 8 brand-new unseen entities.
template <typename BrainT>
static inline EbbinghausResult run_ebbinghaus_protocol(
    BrainT &brain, const EnergyConfig &ecfg,
    int T_p1, const uint8_t *u8_p1, const int32_t *wid_p1, const int8_t *wtgt_p1, int nw_p1,
    int T_r1, const uint8_t *u8_r1,
    int T_pn, const uint8_t *u8_pn, const int32_t *wid_pn, const int8_t *wtgt_pn, int nw_pn,
    int T_rn, const uint8_t *u8_rn)
{
  EbbinghausResult eb{};
  int t1, o1, s1, tn, on, sn;
  // 0-shot probes
  run_probe_stream(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, t1, o1, s1);
  run_probe_stream(brain, ecfg, T_pn, u8_pn, wid_pn, wtgt_pn, nw_pn, tn, on, sn);
  eb.ch1_probe_tot = t1;
  eb.novel_probe_tot = tn;
  eb.ch1_0shot_acc = t1 > 0 ? float(o1) / float(t1) : 0.0f;
  eb.novel_0shot_acc = tn > 0 ? float(on) / float(tn) : 0.0f;

  // 1-shot reminder (Ch-1 childhood vs Novel strangers, interleaved symmetrically!)
  run_reminder_pass(brain, ecfg, T_r1, u8_r1);
  run_probe_stream(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, t1, o1, s1);
  eb.ch1_1shot_acc = t1 > 0 ? float(o1) / float(t1) : 0.0f;

  run_reminder_pass(brain, ecfg, T_rn, u8_rn);
  run_probe_stream(brain, ecfg, T_pn, u8_pn, wid_pn, wtgt_pn, nw_pn, tn, on, sn);
  eb.novel_1shot_acc = tn > 0 ? float(on) / float(tn) : 0.0f;

  // +2 more shots (= 3-shot total)
  for (int r = 0; r < 2; ++r) run_reminder_pass(brain, ecfg, T_r1, u8_r1);
  run_probe_stream(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, t1, o1, s1);
  eb.ch1_3shot_acc = t1 > 0 ? float(o1) / float(t1) : 0.0f;

  for (int r = 0; r < 2; ++r) run_reminder_pass(brain, ecfg, T_rn, u8_rn);
  run_probe_stream(brain, ecfg, T_pn, u8_pn, wid_pn, wtgt_pn, nw_pn, tn, on, sn);
  eb.novel_3shot_acc = tn > 0 ? float(on) / float(tn) : 0.0f;

  eb.savings_1shot = eb.ch1_1shot_acc - eb.novel_1shot_acc;
  eb.savings_3shot = eb.ch1_3shot_acc - eb.novel_3shot_acc;
  return eb;
}

extern "C" {

int ift2_parity_eval(
    const float *dna_raw, int hc, int hl, int dna_ver,
    int n_max, int n_init_hid, int stage, float ramp,
    uint64_t life_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int8_t *win_tgt_seq,
    const uint8_t *win_cat_seq, int num_wins,
    int plasticity_on, int mitosis_on, int num_threads,
    ParityResultV2 *out_res)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfig ecfg = EnergyConfig::stage_cfg(stage, ramp);
  DenseLivingBrainIFT2 brain;
  brain.init_birth(n_max, n_init_hid, MODE_FP32, dna_ver, dna_raw, hc, hl, life_seed, ecfg, 0.04f);

  float E = ecfg.E_init, cum_net_E = 0.0f, prev_dE = 0.0f;
  int repro = 0, ticks_alive = 0, mit_tot = 0;
  int prev_spoke_act = -1, answered_win = -1, last_seen_win = -1;
  int k1_tot = 0, k1_ok = 0;
  long long hid_fire_sum = 0, ep_sum = 0;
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
    ep_sum += sinfo.n_elig_post;
    if (sinfo.max_trophic > max_tr) max_tr = sinfo.max_trophic;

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
      if (answered_win == wid) R_loss = 0.5f * ecfg.E_toxin;
      else {
        answered_win = wid;
        int tgt = int(win_tgt_seq[wid]);
        if (tgt >= 0 && pred == tgt) { R_gain = ecfg.E_food; if (win_cat_seq[wid] == 0) k1_ok++; }
        else R_loss = ecfg.E_toxin;
      }
    }
    float spk_cost = spoke ? ecfg.C_speak_ATP : 0.0f;
    float dE = R_gain - R_loss - ecfg.C_basal - float(sinfo.brain_atp) - spk_cost;
    E += dE; cum_net_E += dE; prev_dE = dE; ticks_alive++;
    while (E >= ecfg.E_cap) { E -= ecfg.E_export; repro++; }
    if (E <= 0.0f) { E = 0.0f; break; }
  }
  ParityResultV2 r{};
  r.fitness         = float(double(cum_net_E) + 25.0 * double(repro) + 0.005 * double(ticks_alive));
  r.cum_net_energy  = cum_net_E;
  r.energy_final    = E;
  r.g_inh_final     = brain.g_inh;
  r.mean_active_hid = ticks_alive > 0 ? float(double(hid_fire_sum) / double(ticks_alive)) : 0.0f;
  r.mean_elig_post  = ticks_alive > 0 ? float(double(ep_sum) / double(ticks_alive)) : 0.0f;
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

int ift2_run_dense_marathon(
    const float *dna_raw, int hc, int hl, int dna_ver,
    int n_max, int n_init_hid, int quant_mode, float spine_ca_cutoff,
    uint64_t life_seed, int num_threads,
    int num_chapters, int chapter_len,
    const uint8_t *u8_all, const int32_t *win_id_all,
    const int8_t *win_tgt_all, int max_wins_per_ch, const int32_t *num_wins_ch,
    int T_p1, const uint8_t *u8_p1, const int32_t *wid_p1, const int8_t *wtgt_p1, int nw_p1,
    int T_r1, const uint8_t *u8_r1,
    int T_pn, const uint8_t *u8_pn, const int32_t *wid_pn, const int8_t *wtgt_pn, int nw_pn,
    int T_rn, const uint8_t *u8_rn,
    ChapterMetricsV2 *out_metrics, EbbinghausResult *out_eb)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfig ecfg = EnergyConfig::stage_cfg(1, 1.0f);
  DenseLivingBrainIFT2 brain;
  brain.init_birth(n_max, n_init_hid, quant_mode, dna_ver, dna_raw, hc, hl, life_seed, ecfg, spine_ca_cutoff);

  double E = ecfg.E_init, cum_net_E = 0.0, prev_dE = 0.0;
  int repro_cum = 0, resusc_cum = 0, prev_spoke_act = -1;
  float x_ext[N_BND];

  for (int ch = 0; ch < num_chapters; ++ch) {
    const uint8_t *u8_seq   = &u8_all[size_t(ch) * size_t(chapter_len)];
    const int32_t *wid_seq  = &win_id_all[size_t(ch) * size_t(chapter_len)];
    const int8_t  *wtgt_seq = &win_tgt_all[size_t(ch) * size_t(max_wins_per_ch)];
    const int n_wins = num_wins_ch[ch];

    int repro_ch = 0, resusc_ch = 0, q_tot = 0, q_ok = 0;
    int prose_t = 0, prose_sil = 0, answered_win = -1, last_seen_win = -1;
    long long hid_fire_sum = 0, ep_sum = 0, edges_sum = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < chapter_len; ++t) {
      int wid = wid_seq[t];
      if (wid != last_seen_win) { if (wid >= 0 && wid < n_wins) q_tot++; last_seen_win = wid; }
      build_x_ext(u8_seq[t], nullptr, prev_spoke_act, x_ext);
      float blood_dE = tanhf_c(float(prev_dE) * 0.1f);
      float blood_E  = clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f);
      StepTelemetry sinfo = brain.step(x_ext, blood_dE, blood_E, float(E), true, false);
      hid_fire_sum += sinfo.n_hid_firing;
      ep_sum += sinfo.n_elig_post;
      edges_sum += sinfo.edges_eval;

      float glot = 1.0f + brain.h[IDX_GLOT];
      int pred = 0; float best_v = brain.cur[OFF_PHON] * glot;
      for (int a = 1; a < N_PHON; ++a) {
        float va = brain.cur[OFF_PHON + a] * glot;
        if (va > best_v) { best_v = va; pred = a; }
      }
      bool spoke = (best_v >= ecfg.speak_th);
      prev_spoke_act = spoke ? pred : -1;

      double R_gain = 0.0, R_loss = 0.0;
      if (wid < 0) { prose_t++; if (!spoke) prose_sil++; }
      else if (wid < n_wins && spoke) {
        if (answered_win == wid) R_loss = 0.5 * double(ecfg.E_toxin);
        else {
          answered_win = wid;
          if (pred == int(wtgt_seq[wid])) { R_gain = double(ecfg.E_food); q_ok++; }
          else R_loss = double(ecfg.E_toxin);
        }
      }
      double dE = R_gain - R_loss - double(ecfg.C_basal) - sinfo.brain_atp - (spoke ? double(ecfg.C_speak_ATP) : 0.0);
      E += dE; cum_net_E += dE; prev_dE = dE;
      while (E >= double(ecfg.E_cap)) { E -= double(ecfg.E_export); repro_ch++; repro_cum++; }
      if (E <= 0.0) { resusc_ch++; resusc_cum++; E = double(ecfg.E_init); prev_dE = 0.0; }
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    int p_tot = 0, p_ok = 0, p_spk = 0;
    run_probe_stream(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, p_tot, p_ok, p_spk);
    ConnectomeStats cst = brain.measure_stats();

    ChapterMetricsV2 m{};
    m.chapter_idx = ch + 1; m.cum_bytes = (ch + 1) * chapter_len;
    m.n_awake_end = brain.n_awake; m.repro_in_chapter = repro_ch; m.repro_cum = repro_cum;
    m.resuscitations_in_chapter = resusc_ch; m.resuscitations_cum = resusc_cum;
    m.cur_queries_tot = q_tot; m.cur_queries_ok = q_ok;
    m.ch1_probe_tot = p_tot; m.ch1_probe_ok = p_ok; m.ch1_probe_spoke = p_spk;
    m.cur_chapter_acc = q_tot > 0 ? float(q_ok) / float(q_tot) : 0.0f;
    m.ch1_retention_acc = p_tot > 0 ? float(p_ok) / float(p_tot) : 0.0f;
    m.ch1_spoke_rate = p_tot > 0 ? float(p_spk) / float(p_tot) : 0.0f;
    m.prose_silence = prose_t > 0 ? float(prose_sil) / float(prose_t) : 1.0f;
    m.g_inh_end = brain.g_inh;
    m.mean_active_hid = float(double(hid_fire_sum) / double(chapter_len));
    m.mean_elig_post = float(double(ep_sum) / double(chapter_len));
    m.mean_edges_eval = float(double(edges_sum) / double(chapter_len));
    m.w_sat_127_pct = float(cst.w_sat_127_pct);
    m.s2_consol_pct = float(cst.s2_consol_pct);
    m.live_fanout_frac = 1.0f;
    m.bytes_per_sec = wall > 1e-9 ? float(double(chapter_len) / wall) : 0.0f;
    m.wall_sec = float(wall);
    m.cum_net_energy = float(cum_net_E);
    out_metrics[ch] = m;

    std::fprintf(stderr,
        "    [dense v%d N=%d] Ch%2d (%4dk B) awake=%5d CurAcc=%5.1f%% Ch1Ret=%5.1f%% w127=%5.2f%% S2=%5.2f%% g=%.2f actH=%4.1f ep=%5.0f repro=%4d resus=%3d %.0f B/s (%.1fs)\n",
        dna_ver, n_max, ch + 1, m.cum_bytes / 1000, m.n_awake_end,
        100.0f * m.cur_chapter_acc, 100.0f * m.ch1_retention_acc,
        m.w_sat_127_pct, m.s2_consol_pct, m.g_inh_end, m.mean_active_hid, m.mean_elig_post,
        m.repro_cum, m.resuscitations_cum, m.bytes_per_sec, m.wall_sec);
    std::fflush(stderr);
  }

  if (out_eb && T_r1 > 0 && T_rn > 0) {
    *out_eb = run_ebbinghaus_protocol(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, T_r1, u8_r1,
                                      T_pn, u8_pn, wid_pn, wtgt_pn, nw_pn, T_rn, u8_rn);
  }
  return 0;
}

int ift2_run_nvme_marathon(
    const char *nvme_bin_path, const char *nvme_meta_path,
    const float *dna_raw, int hc, int hl, int dna_ver,
    int n_total, int n_init_hid, int surplus_grow_step, float spine_ca_cutoff,
    uint64_t life_seed, int num_threads,
    int num_chapters, int chapter_len,
    const uint8_t *u8_all, const int32_t *win_id_all,
    const int8_t *win_tgt_all, int max_wins_per_ch, const int32_t *num_wins_ch,
    int T_p1, const uint8_t *u8_p1, const int32_t *wid_p1, const int8_t *wtgt_p1, int nw_p1,
    int T_r1, const uint8_t *u8_r1,
    int T_pn, const uint8_t *u8_pn, const int32_t *wid_pn, const int8_t *wtgt_pn, int nw_pn,
    int T_rn, const uint8_t *u8_rn,
    ChapterMetricsV2 *out_metrics, EbbinghausResult *out_eb)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  EnergyConfig ecfg = EnergyConfig::stage_cfg(1, 1.0f);
  NVMeLivingBrainIFT2 brain;
  if (!brain.init_or_create(nvme_bin_path, n_total, n_init_hid, dna_ver, dna_raw, hc, hl, life_seed, ecfg, spine_ca_cutoff)) {
    return -1;
  }

  double E = ecfg.E_init, cum_net_E = 0.0, prev_dE = 0.0;
  int repro_cum = 0, resusc_cum = 0, prev_spoke_act = -1;
  float x_ext[N_BND];

  for (int ch = 0; ch < num_chapters; ++ch) {
    const uint8_t *u8_seq   = &u8_all[size_t(ch) * size_t(chapter_len)];
    const int32_t *wid_seq  = &win_id_all[size_t(ch) * size_t(chapter_len)];
    const int8_t  *wtgt_seq = &win_tgt_all[size_t(ch) * size_t(max_wins_per_ch)];
    const int n_wins = num_wins_ch[ch];

    int repro_ch = 0, resusc_ch = 0, q_tot = 0, q_ok = 0;
    int prose_t = 0, prose_sil = 0, answered_win = -1, last_seen_win = -1;
    long long hid_fire_sum = 0, ep_sum = 0, edges_sum = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < chapter_len; ++t) {
      int wid = wid_seq[t];
      if (wid != last_seen_win) { if (wid >= 0 && wid < n_wins) q_tot++; last_seen_win = wid; }
      build_x_ext(u8_seq[t], nullptr, prev_spoke_act, x_ext);
      float blood_dE = tanhf_c(float(prev_dE) * 0.1f);
      float blood_E  = clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f);
      StepTelemetry sinfo = brain.step(x_ext, blood_dE, blood_E, true);
      hid_fire_sum += sinfo.n_hid_firing;
      ep_sum += sinfo.n_elig_post;
      edges_sum += sinfo.edges_eval;

      float glot = 1.0f + brain.h[IDX_GLOT];
      int pred = 0; float best_v = brain.cur[OFF_PHON] * glot;
      for (int a = 1; a < N_PHON; ++a) {
        float va = brain.cur[OFF_PHON + a] * glot;
        if (va > best_v) { best_v = va; pred = a; }
      }
      bool spoke = (best_v >= ecfg.speak_th);
      prev_spoke_act = spoke ? pred : -1;

      double R_gain = 0.0, R_loss = 0.0;
      if (wid < 0) { prose_t++; if (!spoke) prose_sil++; }
      else if (wid < n_wins && spoke) {
        if (answered_win == wid) R_loss = 0.5 * double(ecfg.E_toxin);
        else {
          answered_win = wid;
          if (pred == int(wtgt_seq[wid])) { R_gain = double(ecfg.E_food); q_ok++; }
          else R_loss = double(ecfg.E_toxin);
        }
      }
      double dE = R_gain - R_loss - double(ecfg.C_basal) - sinfo.brain_atp - (spoke ? double(ecfg.C_speak_ATP) : 0.0);
      E += dE; cum_net_E += dE; prev_dE = dE;
      while (E >= double(ecfg.E_cap)) {
        E -= double(ecfg.E_export);
        repro_ch++; repro_cum++;
        if (surplus_grow_step > 0 && brain.n_awake < brain.N_total) {
          brain.awaken_surplus_minicolumn(surplus_grow_step);
        }
      }
      if (E <= 0.0) { resusc_ch++; resusc_cum++; E = double(ecfg.E_init); prev_dE = 0.0; }
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    int p_tot = 0, p_ok = 0, p_spk = 0;
    run_probe_stream(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, p_tot, p_ok, p_spk);
    brain.sync_to_nvme(nvme_meta_path);
    ConnectomeStats cst = brain.measure_stats();

    ChapterMetricsV2 m{};
    m.chapter_idx = ch + 1; m.cum_bytes = (ch + 1) * chapter_len;
    m.n_awake_end = brain.n_awake; m.repro_in_chapter = repro_ch; m.repro_cum = repro_cum;
    m.resuscitations_in_chapter = resusc_ch; m.resuscitations_cum = resusc_cum;
    m.cur_queries_tot = q_tot; m.cur_queries_ok = q_ok;
    m.ch1_probe_tot = p_tot; m.ch1_probe_ok = p_ok; m.ch1_probe_spoke = p_spk;
    m.cur_chapter_acc = q_tot > 0 ? float(q_ok) / float(q_tot) : 0.0f;
    m.ch1_retention_acc = p_tot > 0 ? float(p_ok) / float(p_tot) : 0.0f;
    m.ch1_spoke_rate = p_tot > 0 ? float(p_spk) / float(p_tot) : 0.0f;
    m.prose_silence = prose_t > 0 ? float(prose_sil) / float(prose_t) : 1.0f;
    m.g_inh_end = brain.g_inh;
    m.mean_active_hid = float(double(hid_fire_sum) / double(chapter_len));
    m.mean_elig_post = float(double(ep_sum) / double(chapter_len));
    m.mean_edges_eval = float(double(edges_sum) / double(chapter_len));
    m.w_sat_127_pct = float(cst.w_sat_127_pct);
    m.s2_consol_pct = float(cst.s2_consol_pct);
    m.live_fanout_frac = float(cst.live_fanout_frac);
    m.bytes_per_sec = wall > 1e-9 ? float(double(chapter_len) / wall) : 0.0f;
    m.wall_sec = float(wall);
    m.cum_net_energy = float(cum_net_E);
    out_metrics[ch] = m;

    std::fprintf(stderr,
        "    [nvme1B v%d] Ch%2d (%4dk B) awake=%6d CurAcc=%5.1f%% Ch1Ret=%5.1f%% liveFan=%5.1f%% w127=%5.2f%% S2=%5.2f%% g=%.2f actH=%4.1f ep=%5.0f repro=%4d resus=%3d %.0f B/s (%.1fs)\n",
        dna_ver, ch + 1, m.cum_bytes / 1000, m.n_awake_end,
        100.0f * m.cur_chapter_acc, 100.0f * m.ch1_retention_acc,
        100.0f * m.live_fanout_frac, m.w_sat_127_pct, m.s2_consol_pct,
        m.g_inh_end, m.mean_active_hid, m.mean_elig_post,
        m.repro_cum, m.resuscitations_cum, m.bytes_per_sec, m.wall_sec);
    std::fflush(stderr);
  }

  // Run Ebbinghaus Re-Learning Savings AFTER syncing clean 1M B brain to NVMe!
  if (out_eb && T_r1 > 0 && T_rn > 0) {
    *out_eb = run_ebbinghaus_protocol(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, T_r1, u8_r1,
                                      T_pn, u8_pn, wid_pn, wtgt_pn, nw_pn, T_rn, u8_rn);
  }
  brain.close_mmap();
  return 0;
}

} // extern "C"
