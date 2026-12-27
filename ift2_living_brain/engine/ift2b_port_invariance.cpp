// ============================================================================
// Starship IFT-2B — Zero-Retrain Port-Count Invariance Engine & Interactive API
// Strictly ZERO DNA evolution: tests UNMODIFIED frozen v12 (1,984 B) & v13 (1,992 B)
// DNA across M = 8 -> 42 -> 96 Printable-ASCII Motor Channels!
// ============================================================================

#include "../core/port_invariant_ascii_ift2.hpp"
#include <chrono>
#include <cstring>
#include <string>
#include <vector>

using namespace ift2_port;

struct StreamFlightMetrics {
  float query_acc;
  float spoken_prec;
  float spoke_rate;
  float prose_silence;
  float late_query_acc;
  float w_sat_127_pct;
  float s2_consol_pct;
  float g_inh_final;
  float mean_active_hid;
  float bytes_per_sec;
  float wall_sec;
  int   queries_tot;
  int   queries_ok;
  int   queries_spoke;
  int   repro_total;
  int   resusc_total;
};

extern "C" {

int ift2b_run_port_stream(
    const float *dna_raw, int dna_ver, int hc, int hl,
    int n_max, int m_ports, int quant_mode, uint64_t seed,
    int leak_prose_to_motor,
    int T,
    const uint8_t *u8_seq,
    const int16_t *demo_idx,
    const int16_t *q_target,
    const char *save_path_or_null,
    StreamFlightMetrics *out_m)
{
  auto t0 = std::chrono::steady_clock::now();
  PortEnergyCfg cfg{};
  PortInvariantBrain b;
  b.init_birth(n_max, n_max - (P_OFF_PHON + m_ports + P_N_SPK + P_N_PROP + 1),
               m_ports, quant_mode, dna_ver, dna_raw, hc, hl, seed, cfg);

  double E = cfg.E_init;
  double prev_dE = 0.0;
  int prev_action = -1;
  int repro = 0, resusc = 0;

  int q_tot = 0, q_ok = 0, q_spoke = 0;
  int late_tot = 0, late_ok = 0;
  int prose_ticks = 0, prose_sil = 0;
  long long hid_sum = 0;

  int in_win = 0;
  bool win_hit = false, win_sp = false;
  int win_tgt = -1;
  bool is_late_win = false;

  auto flush_win = [&]() {
    if (!in_win) return;
    q_tot++;
    if (win_sp) q_spoke++;
    if (win_hit) q_ok++;
    if (is_late_win) { late_tot++; if (win_hit) late_ok++; }
    in_win = 0; win_hit = false; win_sp = false; win_tgt = -1;
  };

  for (int t = 0; t < T; ++t) {
    int qt = int(q_target[t]);
    if (qt < 0) {
      flush_win();
    } else if (!in_win || qt != win_tgt) {
      flush_win();
      in_win = 1; win_tgt = qt; win_hit = false; win_sp = false;
      is_late_win = (t >= T / 2);
    }

    int d_idx = int(demo_idx[t]);
    if (leak_prose_to_motor && d_idx < 0 && u8_seq[t] != 0) {
      d_idx = char_to_port_idx(u8_seq[t], m_ports);
    }

    float blood_dE = tanhf_c(float(prev_dE) * 0.1f);
    float blood_E  = clampf(float((E - cfg.E_init) / cfg.E_init), -1.0f, 2.0f);

    PortStepOut st = b.step(u8_seq[t], d_idx, prev_action, blood_dE, blood_E, true);
    hid_sum += st.n_hid_firing;

    bool spoke = (st.emitted_idx >= 0);
    prev_action = st.emitted_idx;

    double gain = 0.0, loss = 0.0;
    if (qt < 0) {
      prose_ticks++;
      if (!spoke) prose_sil++;
    } else {
      if (spoke) {
        win_sp = true;
        if (!win_hit && st.emitted_idx == qt) {
          gain = double(cfg.E_food);
          win_hit = true;
        } else {
          loss = double(cfg.E_toxin);
        }
      }
    }

    double cost = double(cfg.C_basal) + st.brain_atp + (spoke ? double(cfg.C_speak_ATP) : 0.0);
    double dE = gain - loss - cost;
    E += dE;
    prev_dE = dE;

    if (E >= cfg.E_cap) {
      E -= cfg.E_export;
      repro++;
    } else if (E <= 0.0) {
      resusc++;
      E = cfg.E_init;
      prev_dE = 0.0;
    }
  }
  flush_win();

  auto t1 = std::chrono::steady_clock::now();
  double wall = std::chrono::duration<double>(t1 - t0).count();

  int64_t sat = 0, s2c = 0, tot = int64_t(b.n_awake) * int64_t(b.n_awake);
  for (int j = 0; j < b.n_awake; ++j) {
    for (int i = 0; i < b.n_awake; ++i) {
      if (b.mode == ift2::MODE_FP32) {
        if (absf(b.W_f[size_t(j) * b.N_max + i]) >= 3.98f) sat++;
        if (absf(b.S2_f[size_t(j) * b.N_max + i]) >= 0.15f) s2c++;
      } else {
        int8_t w = b.W_q[size_t(j) * b.N_max + i];
        int8_t s = b.S2_q[size_t(j) * b.N_max + i];
        if (w == 127 || w == -127) sat++;
        if (s >= 5 || s <= -5) s2c++;
      }
    }
  }

  if (save_path_or_null && save_path_or_null[0] != '\0') {
    b.reset_fast_activity();
    if (!b.save_brain(save_path_or_null)) return 0;
  }

  if (out_m) {
    out_m->query_acc       = q_tot ? float(q_ok) / float(q_tot) : 0.0f;
    out_m->spoken_prec     = q_spoke ? float(q_ok) / float(q_spoke) : 0.0f;
    out_m->spoke_rate      = q_tot ? float(q_spoke) / float(q_tot) : 0.0f;
    out_m->prose_silence   = prose_ticks ? float(prose_sil) / float(prose_ticks) : 1.0f;
    out_m->late_query_acc  = late_tot ? float(late_ok) / float(late_tot) : 0.0f;
    out_m->w_sat_127_pct   = tot ? float(100.0 * double(sat) / double(tot)) : 0.0f;
    out_m->s2_consol_pct   = tot ? float(100.0 * double(s2c) / double(tot)) : 0.0f;
    out_m->g_inh_final     = b.g_inh;
    out_m->mean_active_hid = float(double(hid_sum) / double(std::max(1, T)));
    out_m->bytes_per_sec   = float(double(T) / std::max(1e-6, wall));
    out_m->wall_sec        = float(wall);
    out_m->queries_tot     = q_tot;
    out_m->queries_ok      = q_ok;
    out_m->queries_spoke   = q_spoke;
    out_m->repro_total     = repro;
    out_m->resusc_total    = resusc;
  }
  return 1;
}

void *ift2p_brain_load(const char *path) {
  auto *b = new PortInvariantBrain();
  if (!b->load_brain(path)) { delete b; return nullptr; }
  return static_cast<void *>(b);
}

void ift2p_brain_free(void *handle) {
  if (handle) delete static_cast<PortInvariantBrain *>(handle);
}

void ift2p_brain_info(void *handle, int *out_nmax, int *out_nawake, int *out_mports,
                      int *out_mode, int *out_dver, uint64_t *out_tick,
                      float *out_ginh, float *out_w127_pct, float *out_s2_pct) {
  auto *b = static_cast<PortInvariantBrain *>(handle);
  if (!b) return;
  if (out_nmax)   *out_nmax   = b->N_max;
  if (out_nawake) *out_nawake = b->n_awake;
  if (out_mports) *out_mports = b->M_ports;
  if (out_mode)   *out_mode   = b->mode;
  if (out_dver)   *out_dver   = b->dna.version;
  if (out_tick)   *out_tick   = b->tick;
  if (out_ginh)   *out_ginh   = b->g_inh;
  if (out_w127_pct || out_s2_pct) {
    int64_t sat = 0, s2c = 0, tot = int64_t(b->n_awake) * int64_t(b->n_awake);
    for (int j = 0; j < b->n_awake; ++j) {
      for (int i = 0; i < b->n_awake; ++i) {
        if (b->mode == ift2::MODE_FP32) {
          if (absf(b->W_f[size_t(j) * b->N_max + i]) >= 3.98f) sat++;
          if (absf(b->S2_f[size_t(j) * b->N_max + i]) >= 0.15f) s2c++;
        } else {
          int8_t w = b->W_q[size_t(j) * b->N_max + i];
          int8_t s = b->S2_q[size_t(j) * b->N_max + i];
          if (w == 127 || w == -127) sat++;
          if (s >= 5 || s <= -5) s2c++;
        }
      }
    }
    if (out_w127_pct) *out_w127_pct = tot ? float(100.0 * double(sat) / double(tot)) : 0.0f;
    if (out_s2_pct)   *out_s2_pct   = tot ? float(100.0 * double(s2c) / double(tot)) : 0.0f;
  }
}

int ift2p_brain_save(void *handle, const char *path) {
  auto *b = static_cast<PortInvariantBrain *>(handle);
  return (b && b->save_brain(path)) ? 1 : 0;
}

int ift2p_brain_prompt(void *handle, const char *prompt, int prompt_len,
                       int win_ticks, int plasticity_on, int reset_fast,
                       char *out_buf, float *out_peak_voc) {
  auto *b = static_cast<PortInvariantBrain *>(handle);
  if (!b) return 0;
  if (reset_fast) {
    b->reset_fast_activity();
    for (int t = 0; t < 8; ++t) b->step(uint8_t(' '), -1, -1, 0.0f, 0.0f, false);
  }
  int prev_a = -1;
  for (int k = 0; k < prompt_len; ++k) {
    auto st = b->step(uint8_t(prompt[k]), -1, prev_a, 0.0f, 0.0f, plasticity_on != 0);
    prev_a = st.emitted_idx;
  }
  std::string out;
  float peak_v = 0.0f;
  int wt = std::max(1, std::min(win_ticks, 8));
  for (int w = 0; w < wt; ++w) {
    auto st = b->step(0, -1, prev_a, 0.0f, 0.0f, plasticity_on != 0);
    if (st.best_voc > peak_v) peak_v = st.best_voc;
    prev_a = st.emitted_idx;
    if (st.emitted_idx >= 0) {
      out.push_back(char(st.emitted_byte));
      break;
    }
  }
  int n = int(out.size());
  if (out_buf && n > 0) std::memcpy(out_buf, out.data(), size_t(n));
  if (out_buf) out_buf[n] = '\0';
  if (out_peak_voc) *out_peak_voc = peak_v;
  return n;
}

int ift2p_brain_teach(void *handle, const char *prompt, int prompt_len,
                      uint8_t target_byte, int max_rounds,
                      int *out_rounds_used, char *out_recall_char, float *out_peak_voc) {
  auto *b = static_cast<PortInvariantBrain *>(handle);
  if (!b) return 0;
  int tgt_idx = char_to_port_idx(target_byte, b->M_ports);
  if (tgt_idx < 0) return 0;

  double E = b->ecfg.E_init;
  int used = 0;
  int consec_ok = 0;

  for (int r = 0; r < max_rounds; ++r) {
    used = r + 1;
    // 1. Natural vocal demonstration (exact v12/v13 timing: reading bytes -> cochlea only;
    //    demonstrated answer char -> cochlea + motor-echo!)
    b->reset_fast_activity();
    int prev_a = -1;
    for (int s = 0; s < 6; ++s) {
      auto st = b->step(uint8_t(' '), -1, prev_a, 0.0f, 0.0f, true);
      prev_a = st.emitted_idx;
    }
    for (int k = 0; k < prompt_len; ++k) {
      auto st = b->step(uint8_t(prompt[k]), -1, prev_a, 0.0f, 0.0f, true);
      prev_a = st.emitted_idx;
    }
    auto dst = b->step(target_byte, tgt_idx, prev_a, 0.0f, 0.0f, true);
    prev_a = dst.emitted_idx;
    for (int s = 0; s < 4; ++s) {
      auto st = b->step(uint8_t('.'), -1, prev_a, 0.0f, 0.0f, true);
      prev_a = st.emitted_idx;
    }

    // 2. Active query confirmation with real metabolic food/toxin feedback
    for (int s = 0; s < 6; ++s) {
      auto st = b->step(uint8_t(' '), -1, prev_a, 0.0f, 0.0f, true);
      prev_a = st.emitted_idx;
    }
    for (int k = 0; k < prompt_len; ++k) {
      auto st = b->step(uint8_t(prompt[k]), -1, prev_a, 0.0f, 0.0f, true);
      prev_a = st.emitted_idx;
    }
    double prev_dE = 0.0;
    bool hit = false;
    for (int w = 0; w < 3; ++w) {
      float b_dE = tanhf_c(float(prev_dE) * 0.1f);
      float b_E  = clampf(float((E - b->ecfg.E_init) / b->ecfg.E_init), -1.0f, 2.0f);
      auto st = b->step(0, -1, prev_a, b_dE, b_E, true);
      prev_a = st.emitted_idx;
      double dE = -b->ecfg.C_basal - st.brain_atp;
      if (st.emitted_idx >= 0) {
        dE -= b->ecfg.C_speak_ATP;
        if (!hit && st.emitted_idx == tgt_idx) { dE += b->ecfg.E_food; hit = true; }
        else { dE -= b->ecfg.E_toxin; }
      }
      E = std::min(double(b->ecfg.E_cap), std::max(10.0, E + dE));
      prev_dE = dE;
    }
    for (int s = 0; s < 2; ++s) {
      float b_dE = tanhf_c(float(prev_dE) * 0.1f);
      float b_E  = clampf(float((E - b->ecfg.E_init) / b->ecfg.E_init), -1.0f, 2.0f);
      auto st = b->step(uint8_t(' '), -1, prev_a, b_dE, b_E, true);
      prev_a = st.emitted_idx;
      prev_dE = 0.0;
    }

    if (hit) {
      consec_ok++;
      if (consec_ok >= 2) break;
    } else {
      consec_ok = 0;
    }
  }

  char buf[16] = {0};
  float pv = 0.0f;
  int n = ift2p_brain_prompt(handle, prompt, prompt_len, 3, 0, 1, buf, &pv);
  if (out_rounds_used) *out_rounds_used = used;
  if (out_recall_char) *out_recall_char = (n > 0) ? buf[0] : '\0';
  if (out_peak_voc)    *out_peak_voc    = pv;
  return (n > 0 && uint8_t(buf[0]) == target_byte) ? 1 : 0;
}

} // extern "C"
