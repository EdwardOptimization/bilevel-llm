// ============================================================================
// Starship IFT-3A C++17 Native Multi-Hop (1/2/3-Hop) Marathon,
// Unbounded 1.04B NVMe Living-Neighbor Sprouting & Ebbinghaus Engine
// Strictly CPU + NVMe ONLY (Zero CUDA/GPU). Zero DNA Evolution.
// ============================================================================

#include "../core/nvme_living_brain_ift3.hpp"
#include <chrono>
#include <type_traits>

using namespace ift3;

static constexpr uint8_t CAT_1HOP = 0;
static constexpr uint8_t CAT_2HOP = 3;
static constexpr uint8_t CAT_3HOP = 8;

struct ParityResultV3 {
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
  int   known_1hop_tot;
  int   known_1hop_ok;
  int   flow_2hop_tot;
  int   flow_2hop_ok;
  int   flow_3hop_tot;
  int   flow_3hop_ok;
};

struct ChapterMetricsV3 {
  int   chapter_idx;
  int   cum_bytes;
  int   n_awake_end;
  int   repro_in_chapter;
  int   repro_cum;
  int   resuscitations_in_chapter;
  int   resuscitations_cum;
  int   q1_tot, q1_ok;
  int   q2_tot, q2_ok;
  int   q3_tot, q3_ok;
  int   ch1_probe_tot, ch1_probe_ok, ch1_probe_spoke;
  float acc_1hop;
  float acc_2hop;
  float acc_3hop;
  float acc_all;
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

struct EbbinghausResultV3 {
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
  float C_basal;
  float E_food_1hop;
  float E_food_2hop;
  float E_food_3hop;
  float E_toxin;
  float C_speak_ATP;
  float E_cap;
  float c_hid_maint;
  float c_spike_atp;
  float c_vesicle_atp;
};

static inline V14StagePricing get_v14_pricing(int stage, float ramp) {
  float r = clampf(ramp, 0.0f, 1.0f);
  V14StagePricing p{};
  p.C_basal       = 0.052f;
  p.E_cap         = 300.0f;
  p.c_hid_maint   = 0.012f;
  p.c_spike_atp   = 0.040f;
  p.c_vesicle_atp = 0.025f;
  if (stage <= 1) {
    p.E_food_1hop   = 38.0f - 2.0f * r;
    p.E_food_2hop   = p.E_food_1hop;
    p.E_food_3hop   = p.E_food_1hop;
    p.E_toxin       = 6.5f * std::pow(12.0f / 6.5f, r);
    p.C_speak_ATP   = 0.08f + 0.14f * r;
    p.c_hid_maint   = 0.005f + 0.007f * r;
    p.c_spike_atp   = 0.018f + 0.022f * r;
    p.c_vesicle_atp = 0.012f + 0.013f * r;
  } else if (stage == 3) {
    p.C_basal       = 0.082f;
    p.E_food_1hop   = 14.0f;
    p.E_food_2hop   = 42.0f;
    p.E_food_3hop   = 64.0f;
    p.E_toxin       = 6.0f * std::pow(14.0f / 6.0f, r);
    p.C_speak_ATP   = 0.12f + 0.10f * r;
  } else if (stage == 4) {
    p.E_cap         = 480.0f;
    p.E_food_1hop   = 24.0f;
    p.E_food_2hop   = 24.0f;
    p.E_food_3hop   = 24.0f;
    p.E_toxin       = 6.0f * std::pow(30.0f / 6.0f, r);
    p.C_speak_ATP   = 0.12f + 0.10f * r;
  } else {
    p.E_food_1hop   = 28.0f;
    p.E_food_2hop   = 28.0f;
    p.E_food_3hop   = 28.0f;
    p.E_toxin       = 6.0f * std::pow(22.0f / 6.0f, r);
    p.C_speak_ATP   = 0.12f + 0.10f * r;
  }
  return p;
}

static inline EnergyConfig make_ecfg(const V14StagePricing &p) {
  EnergyConfig e{};
  e.E_init        = 100.0f;
  e.E_cap         = p.E_cap;
  e.E_export      = 140.0f;
  e.E_food        = p.E_food_1hop;
  e.E_toxin       = p.E_toxin;
  e.C_basal       = p.C_basal;
  e.C_speak_ATP   = p.C_speak_ATP;
  e.speak_th      = 0.32f;
  e.c_hid_maint   = p.c_hid_maint;
  e.c_spike_atp   = p.c_spike_atp;
  e.c_vesicle_atp = p.c_vesicle_atp;
  e.mitosis_cost  = 4.0f;
  e.apoptosis_th  = -2.5f;
  return e;
}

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
    if constexpr (std::is_same_v<BrainT, DenseLivingBrainIFT3>) {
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
    if constexpr (std::is_same_v<BrainT, DenseLivingBrainIFT3>) {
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

template <typename BrainT>
static inline EbbinghausResultV3 run_ebbinghaus_protocol(
    BrainT &brain, const EnergyConfig &ecfg,
    int T_p1, const uint8_t *u8_p1, const int32_t *wid_p1, const int8_t *wtgt_p1, int nw_p1,
    int T_r1, const uint8_t *u8_r1,
    int T_pn, const uint8_t *u8_pn, const int32_t *wid_pn, const int8_t *wtgt_pn, int nw_pn,
    int T_rn, const uint8_t *u8_rn)
{
  EbbinghausResultV3 eb{};
  int t1, o1, s1, tn, on, sn;
  run_probe_stream(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, t1, o1, s1);
  run_probe_stream(brain, ecfg, T_pn, u8_pn, wid_pn, wtgt_pn, nw_pn, tn, on, sn);
  eb.ch1_probe_tot = t1;
  eb.novel_probe_tot = tn;
  eb.ch1_0shot_acc = t1 > 0 ? float(o1) / float(t1) : 0.0f;
  eb.novel_0shot_acc = tn > 0 ? float(on) / float(tn) : 0.0f;

  run_reminder_pass(brain, ecfg, T_r1, u8_r1);
  run_probe_stream(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, t1, o1, s1);
  eb.ch1_1shot_acc = t1 > 0 ? float(o1) / float(t1) : 0.0f;

  run_reminder_pass(brain, ecfg, T_rn, u8_rn);
  run_probe_stream(brain, ecfg, T_pn, u8_pn, wid_pn, wtgt_pn, nw_pn, tn, on, sn);
  eb.novel_1shot_acc = tn > 0 ? float(on) / float(tn) : 0.0f;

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

// Exact Gate-0 Parity Evaluator (native int8_nearest for DNA_V14 matching streamlm_v14.hpp!)
int ift3_parity_eval(
    const float *dna_raw, int hc, int hl, int dna_ver,
    int n_max, int n_init_hid, int stage, float ramp,
    uint64_t life_seed, int T,
    const uint8_t *u8_seq, const float *spk_seq,
    const int16_t *win_id_seq, const int8_t *win_tgt_seq,
    const uint8_t *win_cat_seq, int num_wins,
    int plasticity_on, int mitosis_on, int num_threads,
    ParityResultV3 *out_res)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  V14StagePricing pr = get_v14_pricing(stage, ramp);
  EnergyConfig ecfg = make_ecfg(pr);
  int qmode = (dna_ver == DNA_V14) ? MODE_INT8_NEAREST : MODE_FP32;
  DenseLivingBrainIFT3 brain;
  uint64_t stream0_seed = mix64(life_seed ^ 0x9e3779b97f4a7c15ULL);
  brain.init_birth(n_max, n_init_hid, qmode, dna_ver, dna_raw, hc, hl, stream0_seed, ecfg, 0.04f);
  brain.exact_parity_math = true;

  float E = ecfg.E_init, cum_net_E = 0.0f, prev_dE = 0.0f;
  int repro = 0, ticks_alive = 0;
  int prev_spoke_act = -1, answered_win = -1, last_seen_win = -1;
  int k1_tot = 0, k1_ok = 0, k2_tot = 0, k2_ok = 0, k3_tot = 0, k3_ok = 0;
  long long hid_fire_sum = 0, ep_sum = 0;
  float max_tr = -1e9f;
  float x_ext[N_BND];

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    if (wid != last_seen_win) {
      if (wid >= 0 && wid < num_wins) {
        uint8_t cat = win_cat_seq[wid];
        if (cat == CAT_1HOP) k1_tot++;
        else if (cat == CAT_2HOP) k2_tot++;
        else if (cat == CAT_3HOP) k3_tot++;
      }
      last_seen_win = wid;
    }
    build_x_ext(u8_seq[t], &spk_seq[size_t(t) * 4], prev_spoke_act, x_ext);
    float blood_dE = tanhf_c(prev_dE * 0.1f);
    float blood_E  = clampf((E - ecfg.E_init) / ecfg.E_init, -1.0f, 2.0f);
    StepTelemetry sinfo = brain.step(x_ext, blood_dE, blood_E, E, plasticity_on != 0, mitosis_on != 0);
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
      uint8_t cat = win_cat_seq[wid];
      if (answered_win == wid) R_loss = 0.5f * pr.E_toxin;
      else {
        answered_win = wid;
        int tgt = int(win_tgt_seq[wid]);
        if (tgt >= 0 && pred == tgt) {
          if (cat == CAT_2HOP)      { R_gain = pr.E_food_2hop; k2_ok++; }
          else if (cat == CAT_3HOP) { R_gain = pr.E_food_3hop; k3_ok++; }
          else                      { R_gain = pr.E_food_1hop; if (cat == CAT_1HOP) k1_ok++; }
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
  ParityResultV3 r{};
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
  r.known_1hop_tot  = k1_tot; r.known_1hop_ok = k1_ok;
  r.flow_2hop_tot   = k2_tot; r.flow_2hop_ok  = k2_ok;
  r.flow_3hop_tot   = k3_tot; r.flow_3hop_ok  = k3_ok;
  *out_res = r;
  return 0;
}

// Dense N=4,096 Multi-Hop (1/2/3-Hop) Marathon Runner (used for Spine-Ca ablation & Dense comparison)
int ift3_run_dense_multihop_marathon(
    const float *dna_raw, int hc, int hl, int dna_ver,
    int n_max, int n_init_hid, float spine_ca_cutoff,
    uint64_t life_seed, int num_threads,
    int num_chapters, int chapter_len,
    const uint8_t *u8_all, const int32_t *win_id_all,
    const int8_t *win_tgt_all, const uint8_t *win_cat_all,
    int max_wins_per_ch, const int32_t *num_wins_ch,
    int T_p1, const uint8_t *u8_p1, const int32_t *wid_p1, const int8_t *wtgt_p1, int nw_p1,
    int T_r1, const uint8_t *u8_r1,
    int T_pn, const uint8_t *u8_pn, const int32_t *wid_pn, const int8_t *wtgt_pn, int nw_pn,
    int T_rn, const uint8_t *u8_rn,
    ChapterMetricsV3 *out_metrics, EbbinghausResultV3 *out_eb)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  // Balanced Savanna multi-hop pricing (1-hop=24, 2-hop=42, 3-hop=64, toxin=14) so both 1-hop and 2/3-hop sustain growth!
  V14StagePricing pr = get_v14_pricing(3, 1.0f);
  pr.C_basal     = 0.052f;
  pr.E_food_1hop = 28.0f;
  pr.E_food_2hop = 44.0f;
  pr.E_food_3hop = 64.0f;
  pr.E_toxin     = 14.0f;
  EnergyConfig ecfg = make_ecfg(pr);

  DenseLivingBrainIFT3 brain;
  brain.init_birth(n_max, n_init_hid, MODE_INT8_NEAREST, dna_ver, dna_raw, hc, hl, life_seed, ecfg, spine_ca_cutoff);

  double E = ecfg.E_init, cum_net_E = 0.0, prev_dE = 0.0;
  int repro_cum = 0, resusc_cum = 0, prev_spoke_act = -1;
  float x_ext[N_BND];

  for (int ch = 0; ch < num_chapters; ++ch) {
    const uint8_t *u8_seq   = &u8_all[size_t(ch) * size_t(chapter_len)];
    const int32_t *wid_seq  = &win_id_all[size_t(ch) * size_t(chapter_len)];
    const int8_t  *wtgt_seq = &win_tgt_all[size_t(ch) * size_t(max_wins_per_ch)];
    const uint8_t *wcat_seq = &win_cat_all[size_t(ch) * size_t(max_wins_per_ch)];
    const int n_wins = num_wins_ch[ch];

    int repro_ch = 0, resusc_ch = 0;
    int q1_t = 0, q1_ok = 0, q2_t = 0, q2_ok = 0, q3_t = 0, q3_ok = 0;
    int prose_t = 0, prose_sil = 0, answered_win = -1, last_seen_win = -1;
    long long hid_fire_sum = 0, ep_sum = 0, edges_sum = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < chapter_len; ++t) {
      int wid = wid_seq[t];
      if (wid != last_seen_win) {
        if (wid >= 0 && wid < n_wins) {
          uint8_t c = wcat_seq[wid];
          if (c == CAT_1HOP) q1_t++;
          else if (c == CAT_2HOP) q2_t++;
          else if (c == CAT_3HOP) q3_t++;
        }
        last_seen_win = wid;
      }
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
        if (answered_win == wid) R_loss = 0.5 * double(pr.E_toxin);
        else {
          answered_win = wid;
          uint8_t c = wcat_seq[wid];
          if (pred == int(wtgt_seq[wid])) {
            if (c == CAT_2HOP)      { R_gain = double(pr.E_food_2hop); q2_ok++; }
            else if (c == CAT_3HOP) { R_gain = double(pr.E_food_3hop); q3_ok++; }
            else                    { R_gain = double(pr.E_food_1hop); q1_ok++; }
          } else {
            R_loss = double(pr.E_toxin);
          }
        }
      }
      double dE = R_gain - R_loss - double(pr.C_basal) - sinfo.brain_atp - (spoke ? double(pr.C_speak_ATP) : 0.0);
      E += dE; cum_net_E += dE; prev_dE = dE;
      while (E >= double(ecfg.E_cap)) { E -= double(ecfg.E_export); repro_ch++; repro_cum++; }
      if (E <= 0.0) { resusc_ch++; resusc_cum++; E = double(ecfg.E_init); prev_dE = 0.0; }
    }
    auto t1 = std::chrono::steady_clock::now();
    double wall = std::chrono::duration<double>(t1 - t0).count();

    int p_tot = 0, p_ok = 0, p_spk = 0;
    run_probe_stream(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, p_tot, p_ok, p_spk);
    ConnectomeStats wst = brain.measure_stats();

    ChapterMetricsV3 cm{};
    cm.chapter_idx = ch + 1; cm.cum_bytes = (ch + 1) * chapter_len; cm.n_awake_end = brain.n_awake;
    cm.repro_in_chapter = repro_ch; cm.repro_cum = repro_cum;
    cm.resuscitations_in_chapter = resusc_ch; cm.resuscitations_cum = resusc_cum;
    cm.q1_tot = q1_t; cm.q1_ok = q1_ok; cm.q2_tot = q2_t; cm.q2_ok = q2_ok; cm.q3_tot = q3_t; cm.q3_ok = q3_ok;
    cm.ch1_probe_tot = p_tot; cm.ch1_probe_ok = p_ok; cm.ch1_probe_spoke = p_spk;
    cm.acc_1hop = q1_t ? float(q1_ok) / float(q1_t) : 0.0f;
    cm.acc_2hop = q2_t ? float(q2_ok) / float(q2_t) : 0.0f;
    cm.acc_3hop = q3_t ? float(q3_ok) / float(q3_t) : 0.0f;
    int qall = q1_t + q2_t + q3_t;
    cm.acc_all  = qall ? float(q1_ok + q2_ok + q3_ok) / float(qall) : 0.0f;
    cm.ch1_retention_acc = p_tot ? float(p_ok) / float(p_tot) : 0.0f;
    cm.ch1_spoke_rate    = p_tot ? float(p_spk) / float(p_tot) : 0.0f;
    cm.prose_silence     = prose_t ? float(prose_sil) / float(prose_t) : 1.0f;
    cm.g_inh_end         = brain.g_inh;
    cm.mean_active_hid   = float(double(hid_fire_sum) / double(chapter_len));
    cm.mean_elig_post    = float(double(ep_sum) / double(chapter_len));
    cm.mean_edges_eval   = float(double(edges_sum) / double(chapter_len));
    cm.w_sat_127_pct     = float(wst.w_sat_127_pct);
    cm.s2_consol_pct     = float(wst.s2_consol_pct);
    cm.live_fanout_frac  = 1.0f;
    cm.bytes_per_sec     = float(double(chapter_len) / std::max(1e-6, wall));
    cm.wall_sec          = float(wall);
    cm.cum_net_energy    = float(cum_net_E);
    out_metrics[ch] = cm;
    std::printf("    [dense v%d N=%d ca=%.2f] Ch%2d (%4dk B) awake=%5d 1H=%5.1f%% 2H=%5.1f%% 3H=%5.1f%% Ch1Ret=%5.1f%% w127=%5.2f%% g=%.2f actH=%4.1f ep=%4.0f repro=%4d resus=%4d %.0f B/s (%.1fs)\n",
                dna_ver, n_max, spine_ca_cutoff, cm.chapter_idx, cm.cum_bytes / 1000, cm.n_awake_end,
                100.0f * cm.acc_1hop, 100.0f * cm.acc_2hop, 100.0f * cm.acc_3hop,
                100.0f * cm.ch1_retention_acc, cm.w_sat_127_pct, cm.g_inh_end,
                cm.mean_active_hid, cm.mean_elig_post, cm.repro_cum, cm.resuscitations_cum,
                cm.bytes_per_sec, cm.wall_sec);
    std::fflush(stdout);
  }

  if (out_eb && T_r1 > 0 && T_rn > 0) {
    *out_eb = run_ebbinghaus_protocol(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, T_r1, u8_r1,
                                      T_pn, u8_pn, wid_pn, wtgt_pn, nw_pn, T_rn, u8_rn);
  }
  return 0;
}

// Unbounded 1.04B-Synapse 4KB-Page NVMe Living-Neighbor Growing Multi-Hop (1/2/3-Hop) Marathon!
int ift3_run_nvme_multihop_marathon(
    const float *dna_raw, int hc, int hl, int dna_ver,
    int n_total, int n_init_hid, int surplus_grow_step, float spine_ca_cutoff,
    uint64_t life_seed, int num_threads,
    const char *nvme_bin_path, const char *meta_path,
    int num_chapters, int chapter_len,
    const uint8_t *u8_all, const int32_t *win_id_all,
    const int8_t *win_tgt_all, const uint8_t *win_cat_all,
    int max_wins_per_ch, const int32_t *num_wins_ch,
    int T_p1, const uint8_t *u8_p1, const int32_t *wid_p1, const int8_t *wtgt_p1, int nw_p1,
    int T_r1, const uint8_t *u8_r1,
    int T_pn, const uint8_t *u8_pn, const int32_t *wid_pn, const int8_t *wtgt_pn, int nw_pn,
    int T_rn, const uint8_t *u8_rn,
    ChapterMetricsV3 *out_metrics, EbbinghausResultV3 *out_eb)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  V14StagePricing pr = get_v14_pricing(3, 1.0f);
  pr.C_basal     = 0.052f;
  pr.E_food_1hop = 28.0f;
  pr.E_food_2hop = 44.0f;
  pr.E_food_3hop = 64.0f;
  pr.E_toxin     = 14.0f;
  EnergyConfig ecfg = make_ecfg(pr);

  NVMeLivingBrainIFT3 brain;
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
    const uint8_t *wcat_seq = &win_cat_all[size_t(ch) * size_t(max_wins_per_ch)];
    const int n_wins = num_wins_ch[ch];

    int repro_ch = 0, resusc_ch = 0;
    int q1_t = 0, q1_ok = 0, q2_t = 0, q2_ok = 0, q3_t = 0, q3_ok = 0;
    int prose_t = 0, prose_sil = 0, answered_win = -1, last_seen_win = -1;
    long long hid_fire_sum = 0, ep_sum = 0, edges_sum = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < chapter_len; ++t) {
      int wid = wid_seq[t];
      if (wid != last_seen_win) {
        if (wid >= 0 && wid < n_wins) {
          uint8_t c = wcat_seq[wid];
          if (c == CAT_1HOP) q1_t++;
          else if (c == CAT_2HOP) q2_t++;
          else if (c == CAT_3HOP) q3_t++;
        }
        last_seen_win = wid;
      }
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
        if (answered_win == wid) R_loss = 0.5 * double(pr.E_toxin);
        else {
          answered_win = wid;
          uint8_t c = wcat_seq[wid];
          if (pred == int(wtgt_seq[wid])) {
            if (c == CAT_2HOP)      { R_gain = double(pr.E_food_2hop); q2_ok++; }
            else if (c == CAT_3HOP) { R_gain = double(pr.E_food_3hop); q3_ok++; }
            else                    { R_gain = double(pr.E_food_1hop); q1_ok++; }
          } else {
            R_loss = double(pr.E_toxin);
          }
        }
      }
      double dE = R_gain - R_loss - double(pr.C_basal) - sinfo.brain_atp - (spoke ? double(pr.C_speak_ATP) : 0.0);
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
    auto t1 = std::chrono::steady_clock::now();
    double wall = std::chrono::duration<double>(t1 - t0).count();

    int p_tot = 0, p_ok = 0, p_spk = 0;
    run_probe_stream(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, p_tot, p_ok, p_spk);
    if (meta_path && meta_path[0] != '\0') brain.sync_to_nvme(meta_path);
    ConnectomeStats wst = brain.measure_stats();
    float live_frac = float(wst.live_fanout_frac);

    ChapterMetricsV3 cm{};
    cm.chapter_idx = ch + 1; cm.cum_bytes = (ch + 1) * chapter_len; cm.n_awake_end = brain.n_awake;
    cm.repro_in_chapter = repro_ch; cm.repro_cum = repro_cum;
    cm.resuscitations_in_chapter = resusc_ch; cm.resuscitations_cum = resusc_cum;
    cm.q1_tot = q1_t; cm.q1_ok = q1_ok; cm.q2_tot = q2_t; cm.q2_ok = q2_ok; cm.q3_tot = q3_t; cm.q3_ok = q3_ok;
    cm.ch1_probe_tot = p_tot; cm.ch1_probe_ok = p_ok; cm.ch1_probe_spoke = p_spk;
    cm.acc_1hop = q1_t ? float(q1_ok) / float(q1_t) : 0.0f;
    cm.acc_2hop = q2_t ? float(q2_ok) / float(q2_t) : 0.0f;
    cm.acc_3hop = q3_t ? float(q3_ok) / float(q3_t) : 0.0f;
    int qall = q1_t + q2_t + q3_t;
    cm.acc_all  = qall ? float(q1_ok + q2_ok + q3_ok) / float(qall) : 0.0f;
    cm.ch1_retention_acc = p_tot ? float(p_ok) / float(p_tot) : 0.0f;
    cm.ch1_spoke_rate    = p_tot ? float(p_spk) / float(p_tot) : 0.0f;
    cm.prose_silence     = prose_t ? float(prose_sil) / float(prose_t) : 1.0f;
    cm.g_inh_end         = brain.g_inh;
    cm.mean_active_hid   = float(double(hid_fire_sum) / double(chapter_len));
    cm.mean_elig_post    = float(double(ep_sum) / double(chapter_len));
    cm.mean_edges_eval   = float(double(edges_sum) / double(chapter_len));
    cm.w_sat_127_pct     = wst.w_sat_127_pct;
    cm.s2_consol_pct     = wst.s2_consol_pct;
    cm.live_fanout_frac  = live_frac;
    cm.bytes_per_sec     = float(double(chapter_len) / std::max(1e-6, wall));
    cm.wall_sec          = float(wall);
    cm.cum_net_energy    = float(cum_net_E);
    out_metrics[ch] = cm;
    std::printf("    [nvme1B v%d] Ch%2d (%4dk B) awake=%6d 1H=%5.1f%% 2H=%5.1f%% 3H=%5.1f%% Ch1Ret=%5.1f%% live=%.0f%% w127=%4.2f%% g=%.2f actH=%4.1f ep=%4.0f repro=%4d resus=%4d %.0f B/s (%.1fs)\n",
                dna_ver, cm.chapter_idx, cm.cum_bytes / 1000, cm.n_awake_end,
                100.0f * cm.acc_1hop, 100.0f * cm.acc_2hop, 100.0f * cm.acc_3hop,
                100.0f * cm.ch1_retention_acc, 100.0f * cm.live_fanout_frac,
                cm.w_sat_127_pct, cm.g_inh_end, cm.mean_active_hid, cm.mean_elig_post,
                cm.repro_cum, cm.resuscitations_cum, cm.bytes_per_sec, cm.wall_sec);
    std::fflush(stdout);
  }

  if (out_eb && T_r1 > 0 && T_rn > 0) {
    *out_eb = run_ebbinghaus_protocol(brain, ecfg, T_p1, u8_p1, wid_p1, wtgt_p1, nw_p1, T_r1, u8_r1,
                                      T_pn, u8_pn, wid_pn, wtgt_pn, nw_pn, T_rn, u8_rn);
  }
  brain.close_mmap();
  return 0;
}

} // extern "C"
