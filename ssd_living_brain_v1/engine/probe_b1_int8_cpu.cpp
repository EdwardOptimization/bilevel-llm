// Probe B1 C++17 Native Engine: FP32 vs int8_nearest vs int8_stochastic_round
// Supports N up to 16,384 (268.4M synapses) with OpenMP parallelism and exact StreamLM v11 parity.

#include "../core/int8_connectome_v1.hpp"
#include <chrono>
#include <omp.h>

using namespace slb1;

extern "C" {

int slb1_eval_batch(
    const float   *dna_raw, int hc, int hl,
    int n_max, int quant_mode, int stage,
    uint64_t base_seed, int B, int T, int max_wins, int num_threads,
    const uint8_t *u8_batch,
    const float   *spk_batch,
    const int16_t *win_id_batch,
    const int16_t *win_start_batch,
    const int8_t  *win_tgt_batch,
    const uint8_t *win_cat_batch,
    const int32_t *num_wins_batch,
    ProbeB1Result *out_res)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  const EnergyCfg ecfg = stage_energy_cfg(stage);
  const int n_hid = n_max - N_BND;

  // For N <= 1024, parallelize across streams B; for N >= 4096, reuse 1 brain sequentially
  // and parallelize inner N-wide SIMD/plasticity loops across all 32 threads (minimizes RAM!).
  if (n_max <= 1024 && B > 1) {
    #pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < B; ++b) {
      LivingBrainB1 brain;
      brain.init(n_max, quant_mode, dna_raw, hc, hl, stream_seed(base_seed, b));

      const uint8_t *u8_seq        = &u8_batch[size_t(b) * T];
      const float   *spk_seq       = &spk_batch[size_t(b) * T * 4];
      const int16_t *win_id_seq    = &win_id_batch[size_t(b) * T];
      const int16_t *win_start_seq = &win_start_batch[size_t(b) * max_wins];
      const int8_t  *win_tgt_seq   = &win_tgt_batch[size_t(b) * max_wins];
      const uint8_t *win_cat_seq   = &win_cat_batch[size_t(b) * max_wins];
      const int num_wins           = num_wins_batch[b];

      double E = ecfg.E_init, cum_net_E = 0.0, prev_dE = 0.0;
      int repro = 0, ticks_alive = 0, prev_spoke_act = -1;
      int answered_win = -1, last_seen_win = -1, curr_win_spoke = 0;
      int k1_tot = 0, k1_ok = 0, f2_tot = 0, f2_ok = 0, unk_tot = 0, unk_sil = 0;
      int prose_t = 0, prose_sil = 0;
      double lat2_sum = 0.0; int lat2_cnt = 0;
      double hid_fire_sum = 0.0, cur_sq_tot = 0.0, elig_pre_sum = 0.0;
      long long edges_eval_tot = 0, sub_half_tot = 0;
      double peak_s1 = 0.0;

      float x_ext[N_BND];
      auto t0 = std::chrono::steady_clock::now();

      for (int t = 0; t < T; ++t) {
        int wid = int(win_id_seq[t]);
        if (wid != last_seen_win) {
          if (last_seen_win >= 0 && last_seen_win < num_wins) {
            if (win_cat_seq[last_seen_win] == WIN_UNKNOWN && !curr_win_spoke) unk_sil++;
          }
          if (wid >= 0 && wid < num_wins) {
            curr_win_spoke = 0;
            uint8_t cat = win_cat_seq[wid];
            if (cat == WIN_KNOWN_1HOP) k1_tot++;
            else if (cat == WIN_UNKNOWN) unk_tot++;
            else if (cat == WIN_FLOW_2HOP) f2_tot++;
          }
          last_seen_win = wid;
        }
        uint8_t u8 = u8_seq[t];
        encode_cochlea(u8, x_ext);
        int act_in = action_index_of_byte(u8);
        for (int a = 0; a < N_PHON; ++a) x_ext[OFF_PHON + a] = (act_in == a) ? 1.0f : 0.0f;
        for (int s = 0; s < N_SPK; ++s) x_ext[OFF_SPK + s] = spk_seq[t * 4 + s];
        if (prev_spoke_act >= 0) {
          float ang = float(prev_spoke_act) * 0.7853981633974483f;
          x_ext[OFF_PROP + 0] = 0.35f;
          x_ext[OFF_PROP + 1] = 0.35f * std::cos(ang);
          x_ext[OFF_PROP + 2] = 0.35f * std::sin(ang);
        } else {
          x_ext[OFF_PROP + 0] = x_ext[OFF_PROP + 1] = x_ext[OFF_PROP + 2] = 0.0f;
        }
        x_ext[IDX_GLOT] = 0.0f;

        float blood_dE = std::tanh(float(prev_dE) * 0.1f);
        float blood_E  = clampf(float((E - 100.0) / 100.0), -1.0f, 2.0f);

        double batp = 0.0, csq = 0.0;
        int hfire = 0, nelp = 0;
        long long eev = 0, shl = 0;
        brain.step(x_ext, blood_dE, blood_E, batp, hfire, csq, eev, shl, nelp, ecfg);
        hid_fire_sum += hfire;
        cur_sq_tot   += csq;
        elig_pre_sum += nelp;
        edges_eval_tot += eev;
        sub_half_tot   += shl;
        if ((t & 63) == 0) {
          double s1c = brain.current_s1_count();
          if (s1c > peak_s1) peak_s1 = s1c;
        }

        float glot = 1.0f + brain.h[IDX_GLOT];
        int pred = 0;
        float best_v = brain.cur[OFF_PHON] * glot;
        for (int a = 1; a < N_PHON; ++a) {
          float v = brain.cur[OFF_PHON + a] * glot;
          if (v > best_v) { best_v = v; pred = a; }
        }
        bool spoke = (best_v >= ecfg.speak_th);
        prev_spoke_act = spoke ? pred : -1;

        double R_gain = 0.0, R_loss = 0.0;
        if (wid >= 0 && wid < num_wins) {
          if (spoke) {
            curr_win_spoke = 1;
            if (answered_win == wid) {
              R_loss = 0.5 * ecfg.E_toxin;
            } else {
              answered_win = wid;
              int tgt = int(win_tgt_seq[wid]);
              uint8_t cat = win_cat_seq[wid];
              int lat = t - int(win_start_seq[wid]);
              if (lat < 0) lat = 0;
              if (tgt >= 0 && pred == tgt) {
                R_gain = ecfg.E_food;
                if (cat == WIN_KNOWN_1HOP) k1_ok++;
                else if (cat == WIN_FLOW_2HOP) { f2_ok++; lat2_sum += lat; lat2_cnt++; }
              } else {
                R_loss = ecfg.E_toxin;
              }
            }
          }
        } else {
          prose_t++;
          if (!spoke) prose_sil++;
        }

        double spk_cost = spoke ? double(ecfg.C_speak_ATP) : 0.0;
        double dE = R_gain - R_loss - double(ecfg.C_basal) - batp - spk_cost;
        E += dE;
        cum_net_E += dE;
        prev_dE = dE;
        ticks_alive++;
        while (E >= ecfg.E_cap) { E -= ecfg.E_export; repro++; }
        if (E <= 0.0) { E = 0.0; break; }
      }
      if (last_seen_win >= 0 && last_seen_win < num_wins) {
        if (win_cat_seq[last_seen_win] == WIN_UNKNOWN && !curr_win_spoke) unk_sil++;
      }
      auto t1 = std::chrono::steady_clock::now();
      double sec = std::chrono::duration<double>(t1 - t0).count();

      ProbeB1Result r{};
      r.fitness           = float(cum_net_E + 25.0 * repro + 0.005 * ticks_alive);
      r.repro_count       = float(repro);
      r.known_1hop_acc    = k1_tot > 0 ? float(k1_ok) / float(k1_tot) : 0.0f;
      r.flow_2hop_acc     = f2_tot > 0 ? float(f2_ok) / float(f2_tot) : 0.0f;
      r.mean_2hop_latency = lat2_cnt > 0 ? float(lat2_sum / lat2_cnt) : 0.0f;
      r.prose_silence     = prose_t > 0 ? float(prose_sil) / float(prose_t) : 1.0f;
      r.unknown_silence   = unk_tot > 0 ? float(unk_sil) / float(unk_tot) : 1.0f;
      r.mean_active_hid   = ticks_alive > 0 ? float(hid_fire_sum / ticks_alive) : 0.0f;
      r.mean_cur_rms      = (ticks_alive > 0 && n_hid > 0) ? float(std::sqrt(cur_sq_tot / (double(ticks_alive) * n_hid))) : 0.0f;
      r.mean_elig_pre     = ticks_alive > 0 ? float(elig_pre_sum / ticks_alive) : 0.0f;
      r.frac_sub_half_lsb = edges_eval_tot > 0 ? float(double(sub_half_tot) / double(edges_eval_tot)) : 0.0f;
      r.mean_abs_w_drift  = float(brain.measure_mean_abs_w_drift());
      r.peak_s1_density   = float(peak_s1 / (double(n_max) * double(n_max)));
      r.ram_mb_connectome = float(brain.connectome_ram_mb());
      r.bytes_per_sec     = sec > 1e-9 ? float(double(ticks_alive) / sec) : 0.0f;
      double tot_edges    = double(ticks_alive) * double(n_max) * double(n_max);
      r.skip_plast_ratio  = tot_edges > 0 ? float(1.0 - double(edges_eval_tot) / tot_edges) : 1.0f;
      r.ticks_alive       = ticks_alive;
      r.known_1hop_tot    = k1_tot;
      r.flow_2hop_tot     = f2_tot;
      out_res[b] = r;
    }
  } else {
    LivingBrainB1 brain;
    for (int b = 0; b < B; ++b) {
      brain.init(n_max, quant_mode, dna_raw, hc, hl, stream_seed(base_seed, b));

      const uint8_t *u8_seq        = &u8_batch[size_t(b) * T];
      const float   *spk_seq       = &spk_batch[size_t(b) * T * 4];
      const int16_t *win_id_seq    = &win_id_batch[size_t(b) * T];
      const int16_t *win_start_seq = &win_start_batch[size_t(b) * max_wins];
      const int8_t  *win_tgt_seq   = &win_tgt_batch[size_t(b) * max_wins];
      const uint8_t *win_cat_seq   = &win_cat_batch[size_t(b) * max_wins];
      const int num_wins           = num_wins_batch[b];

      double E = ecfg.E_init, cum_net_E = 0.0, prev_dE = 0.0;
      int repro = 0, ticks_alive = 0, prev_spoke_act = -1;
      int answered_win = -1, last_seen_win = -1, curr_win_spoke = 0;
      int k1_tot = 0, k1_ok = 0, f2_tot = 0, f2_ok = 0, unk_tot = 0, unk_sil = 0;
      int prose_t = 0, prose_sil = 0;
      double lat2_sum = 0.0; int lat2_cnt = 0;
      double hid_fire_sum = 0.0, cur_sq_tot = 0.0, elig_pre_sum = 0.0;
      long long edges_eval_tot = 0, sub_half_tot = 0;
      double peak_s1 = 0.0;

      float x_ext[N_BND];
      auto t0 = std::chrono::steady_clock::now();

      for (int t = 0; t < T; ++t) {
        int wid = int(win_id_seq[t]);
        if (wid != last_seen_win) {
          if (last_seen_win >= 0 && last_seen_win < num_wins) {
            if (win_cat_seq[last_seen_win] == WIN_UNKNOWN && !curr_win_spoke) unk_sil++;
          }
          if (wid >= 0 && wid < num_wins) {
            curr_win_spoke = 0;
            uint8_t cat = win_cat_seq[wid];
            if (cat == WIN_KNOWN_1HOP) k1_tot++;
            else if (cat == WIN_UNKNOWN) unk_tot++;
            else if (cat == WIN_FLOW_2HOP) f2_tot++;
          }
          last_seen_win = wid;
        }
        uint8_t u8 = u8_seq[t];
        encode_cochlea(u8, x_ext);
        int act_in = action_index_of_byte(u8);
        for (int a = 0; a < N_PHON; ++a) x_ext[OFF_PHON + a] = (act_in == a) ? 1.0f : 0.0f;
        for (int s = 0; s < N_SPK; ++s) x_ext[OFF_SPK + s] = spk_seq[t * 4 + s];
        if (prev_spoke_act >= 0) {
          float ang = float(prev_spoke_act) * 0.7853981633974483f;
          x_ext[OFF_PROP + 0] = 0.35f;
          x_ext[OFF_PROP + 1] = 0.35f * std::cos(ang);
          x_ext[OFF_PROP + 2] = 0.35f * std::sin(ang);
        } else {
          x_ext[OFF_PROP + 0] = x_ext[OFF_PROP + 1] = x_ext[OFF_PROP + 2] = 0.0f;
        }
        x_ext[IDX_GLOT] = 0.0f;

        float blood_dE = std::tanh(float(prev_dE) * 0.1f);
        float blood_E  = clampf(float((E - 100.0) / 100.0), -1.0f, 2.0f);

        double batp = 0.0, csq = 0.0;
        int hfire = 0, nelp = 0;
        long long eev = 0, shl = 0;
        brain.step(x_ext, blood_dE, blood_E, batp, hfire, csq, eev, shl, nelp, ecfg);
        hid_fire_sum += hfire;
        cur_sq_tot   += csq;
        elig_pre_sum += nelp;
        edges_eval_tot += eev;
        sub_half_tot   += shl;
        if ((t & 63) == 0) {
          double s1c = brain.current_s1_count();
          if (s1c > peak_s1) peak_s1 = s1c;
        }

        float glot = 1.0f + brain.h[IDX_GLOT];
        int pred = 0;
        float best_v = brain.cur[OFF_PHON] * glot;
        for (int a = 1; a < N_PHON; ++a) {
          float v = brain.cur[OFF_PHON + a] * glot;
          if (v > best_v) { best_v = v; pred = a; }
        }
        bool spoke = (best_v >= ecfg.speak_th);
        prev_spoke_act = spoke ? pred : -1;

        double R_gain = 0.0, R_loss = 0.0;
        if (wid >= 0 && wid < num_wins) {
          if (spoke) {
            curr_win_spoke = 1;
            if (answered_win == wid) {
              R_loss = 0.5 * ecfg.E_toxin;
            } else {
              answered_win = wid;
              int tgt = int(win_tgt_seq[wid]);
              uint8_t cat = win_cat_seq[wid];
              int lat = t - int(win_start_seq[wid]);
              if (lat < 0) lat = 0;
              if (tgt >= 0 && pred == tgt) {
                R_gain = ecfg.E_food;
                if (cat == WIN_KNOWN_1HOP) k1_ok++;
                else if (cat == WIN_FLOW_2HOP) { f2_ok++; lat2_sum += lat; lat2_cnt++; }
              } else {
                R_loss = ecfg.E_toxin;
              }
            }
          }
        } else {
          prose_t++;
          if (!spoke) prose_sil++;
        }

        double spk_cost = spoke ? double(ecfg.C_speak_ATP) : 0.0;
        double dE = R_gain - R_loss - double(ecfg.C_basal) - batp - spk_cost;
        E += dE;
        cum_net_E += dE;
        prev_dE = dE;
        ticks_alive++;
        while (E >= ecfg.E_cap) { E -= ecfg.E_export; repro++; }
        if (E <= 0.0) { E = 0.0; break; }
      }
      if (last_seen_win >= 0 && last_seen_win < num_wins) {
        if (win_cat_seq[last_seen_win] == WIN_UNKNOWN && !curr_win_spoke) unk_sil++;
      }
      auto t1 = std::chrono::steady_clock::now();
      double sec = std::chrono::duration<double>(t1 - t0).count();

      ProbeB1Result r{};
      r.fitness           = float(cum_net_E + 25.0 * repro + 0.005 * ticks_alive);
      r.repro_count       = float(repro);
      r.known_1hop_acc    = k1_tot > 0 ? float(k1_ok) / float(k1_tot) : 0.0f;
      r.flow_2hop_acc     = f2_tot > 0 ? float(f2_ok) / float(f2_tot) : 0.0f;
      r.mean_2hop_latency = lat2_cnt > 0 ? float(lat2_sum / lat2_cnt) : 0.0f;
      r.prose_silence     = prose_t > 0 ? float(prose_sil) / float(prose_t) : 1.0f;
      r.unknown_silence   = unk_tot > 0 ? float(unk_sil) / float(unk_tot) : 1.0f;
      r.mean_active_hid   = ticks_alive > 0 ? float(hid_fire_sum / ticks_alive) : 0.0f;
      r.mean_cur_rms      = (ticks_alive > 0 && n_hid > 0) ? float(std::sqrt(cur_sq_tot / (double(ticks_alive) * n_hid))) : 0.0f;
      r.mean_elig_pre     = ticks_alive > 0 ? float(elig_pre_sum / ticks_alive) : 0.0f;
      r.frac_sub_half_lsb = edges_eval_tot > 0 ? float(double(sub_half_tot) / double(edges_eval_tot)) : 0.0f;
      r.mean_abs_w_drift  = float(brain.measure_mean_abs_w_drift());
      r.peak_s1_density   = float(peak_s1 / (double(n_max) * double(n_max)));
      r.ram_mb_connectome = float(brain.connectome_ram_mb());
      r.bytes_per_sec     = sec > 1e-9 ? float(double(ticks_alive) / sec) : 0.0f;
      double tot_edges    = double(ticks_alive) * double(n_max) * double(n_max);
      r.skip_plast_ratio  = tot_edges > 0 ? float(1.0 - double(edges_eval_tot) / tot_edges) : 1.0f;
      r.ticks_alive       = ticks_alive;
      r.known_1hop_tot    = k1_tot;
      r.flow_2hop_tot     = f2_tot;
      out_res[b] = r;
    }
  }
  return 0;
}

} // extern "C"
