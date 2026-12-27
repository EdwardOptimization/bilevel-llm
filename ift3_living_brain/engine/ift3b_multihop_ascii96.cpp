// ============================================================================
// Starship IFT-3B — Zero-Retrain M=96 Printable-ASCII Multi-Hop (1/2/3-Hop)
//                   Transitive Deduction Engine & Interactive `/teach` C-ABI
// Strictly ZERO DNA evolution, ZERO DNA edits, CPU ONLY.
// ============================================================================

#include "../core/port_invariant_v14_ascii.hpp"
#include <chrono>
#include <cstring>
#include <string>
#include <vector>

using namespace ift3_port;

static constexpr uint8_t MH_CAT_1HOP = 0;
static constexpr uint8_t MH_CAT_2HOP = 3;
static constexpr uint8_t MH_CAT_3HOP = 8;

struct MultiHopPortMetrics {
  float acc_1hop;
  float acc_2hop;
  float acc_3hop;
  float late_acc_1hop;
  float late_acc_2hop;
  float late_acc_3hop;
  float spoken_prec_1hop;
  float spoken_prec_2hop;
  float spoken_prec_3hop;
  float prose_silence;
  float w_sat_127_pct;
  float s2_consol_pct;
  float g_inh_final;
  float mean_active_hid;
  float bytes_per_sec;
  float wall_sec;
  int   q1_tot, q1_ok, q1_spk;
  int   q2_tot, q2_ok, q2_spk;
  int   q3_tot, q3_ok, q3_spk;
  int   repro_total;
  int   resusc_total;
};

extern "C" {

int ift3b_run_multihop_port_stream(
    const float *dna_raw, int dna_ver, int hc, int hl,
    int n_max, int m_ports, float spine_ca_cutoff, uint64_t seed,
    int T,
    const uint8_t *u8_seq,
    const int16_t *demo_idx,
    const int32_t *win_id_seq,
    const int16_t *win_tgt_seq,
    const uint8_t *win_cat_seq,
    int num_wins,
    const char *save_path_or_null,
    MultiHopPortMetrics *out_m)
{
  auto t0 = std::chrono::steady_clock::now();
  PortEnergyCfgV3 cfg{};
  PortInvariantBrainV14 b;
  int n_bnd = P_OFF_PHON + m_ports + P_N_SPK + P_N_PROP + 1;
  b.init_birth(n_max, n_max - n_bnd, m_ports, dna_ver, dna_raw, hc, hl, seed, cfg, spine_ca_cutoff);

  double E = cfg.E_init, prev_dE = 0.0;
  int prev_action = -1, repro = 0, resusc = 0;
  int answered_win = -1, last_seen_win = -1;

  int q1_t = 0, q1_ok = 0, q1_spk = 0;
  int q2_t = 0, q2_ok = 0, q2_spk = 0;
  int q3_t = 0, q3_ok = 0, q3_spk = 0;
  int l1_t = 0, l1_ok = 0, l2_t = 0, l2_ok = 0, l3_t = 0, l3_ok = 0;
  int prose_t = 0, prose_sil = 0;
  long long hid_sum = 0;

  for (int t = 0; t < T; ++t) {
    int wid = int(win_id_seq[t]);
    bool is_late = (t >= T / 2);
    if (wid != last_seen_win) {
      if (wid >= 0 && wid < num_wins) {
        uint8_t c = win_cat_seq[wid];
        if (c == MH_CAT_1HOP)      { q1_t++; if (is_late) l1_t++; }
        else if (c == MH_CAT_2HOP) { q2_t++; if (is_late) l2_t++; }
        else if (c == MH_CAT_3HOP) { q3_t++; if (is_late) l3_t++; }
      }
      last_seen_win = wid;
    }

    float blood_dE = tanhf_c(float(prev_dE) * 0.1f);
    float blood_E  = clampf(float((E - cfg.E_init) / cfg.E_init), -1.0f, 2.0f);
    PortStepOutV3 st = b.step(u8_seq[t], int(demo_idx[t]), prev_action, blood_dE, blood_E, true);
    hid_sum += st.n_hid_firing;

    bool spoke = (st.emitted_idx >= 0);
    prev_action = st.emitted_idx;

    double gain = 0.0, loss = 0.0;
    if (wid < 0) {
      prose_t++;
      if (!spoke) prose_sil++;
    } else if (wid < num_wins && spoke) {
      if (answered_win == wid) {
        loss = 0.5 * double(cfg.E_toxin);
      } else {
        answered_win = wid;
        uint8_t c = win_cat_seq[wid];
        if (c == MH_CAT_1HOP) q1_spk++;
        else if (c == MH_CAT_2HOP) q2_spk++;
        else if (c == MH_CAT_3HOP) q3_spk++;

        if (st.emitted_idx == int(win_tgt_seq[wid])) {
          if (c == MH_CAT_2HOP)      { gain = double(cfg.E_food_2hop); q2_ok++; if (is_late) l2_ok++; }
          else if (c == MH_CAT_3HOP) { gain = double(cfg.E_food_3hop); q3_ok++; if (is_late) l3_ok++; }
          else                       { gain = double(cfg.E_food_1hop); q1_ok++; if (is_late) l1_ok++; }
        } else {
          loss = double(cfg.E_toxin);
        }
      }
    }

    double dE = gain - loss - double(cfg.C_basal) - st.brain_atp - (spoke ? double(cfg.C_speak_ATP) : 0.0);
    E += dE; prev_dE = dE;
    while (E >= double(cfg.E_cap)) { E -= double(cfg.E_export); repro++; }
    if (E <= 0.0) { resusc++; E = double(cfg.E_init); prev_dE = 0.0; }
  }

  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  int64_t sat = 0, s2c = 0, tot = int64_t(b.n_awake) * int64_t(b.n_awake);
  for (int j = 0; j < b.n_awake; ++j) {
    for (int i = 0; i < b.n_awake; ++i) {
      int8_t w = b.W_q[size_t(j) * b.N_max + i];
      int8_t s = b.S2_q[size_t(j) * b.N_max + i];
      if (w == 127 || w == -127) sat++;
      if (s >= 5 || s <= -5) s2c++;
    }
  }

  if (save_path_or_null && save_path_or_null[0] != '\0') {
    b.reset_fast_activity();
    if (!b.save_brain(save_path_or_null)) return 0;
  }

  if (out_m) {
    out_m->acc_1hop         = q1_t ? float(q1_ok) / float(q1_t) : 0.0f;
    out_m->acc_2hop         = q2_t ? float(q2_ok) / float(q2_t) : 0.0f;
    out_m->acc_3hop         = q3_t ? float(q3_ok) / float(q3_t) : 0.0f;
    out_m->late_acc_1hop    = l1_t ? float(l1_ok) / float(l1_t) : 0.0f;
    out_m->late_acc_2hop    = l2_t ? float(l2_ok) / float(l2_t) : 0.0f;
    out_m->late_acc_3hop    = l3_t ? float(l3_ok) / float(l3_t) : 0.0f;
    out_m->spoken_prec_1hop = q1_spk ? float(q1_ok) / float(q1_spk) : 0.0f;
    out_m->spoken_prec_2hop = q2_spk ? float(q2_ok) / float(q2_spk) : 0.0f;
    out_m->spoken_prec_3hop = q3_spk ? float(q3_ok) / float(q3_spk) : 0.0f;
    out_m->prose_silence    = prose_t ? float(prose_sil) / float(prose_t) : 1.0f;
    out_m->w_sat_127_pct    = tot ? float(100.0 * double(sat) / double(tot)) : 0.0f;
    out_m->s2_consol_pct    = tot ? float(100.0 * double(s2c) / double(tot)) : 0.0f;
    out_m->g_inh_final      = b.g_inh;
    out_m->mean_active_hid  = float(double(hid_sum) / double(std::max(1, T)));
    out_m->bytes_per_sec    = float(double(T) / std::max(1e-6, wall));
    out_m->wall_sec         = float(wall);
    out_m->q1_tot = q1_t; out_m->q1_ok = q1_ok; out_m->q1_spk = q1_spk;
    out_m->q2_tot = q2_t; out_m->q2_ok = q2_ok; out_m->q2_spk = q2_spk;
    out_m->q3_tot = q3_t; out_m->q3_ok = q3_ok; out_m->q3_spk = q3_spk;
    out_m->repro_total  = repro;
    out_m->resusc_total = resusc;
  }
  return 1;
}

void *ift3p_brain_load(const char *path) {
  auto *b = new PortInvariantBrainV14();
  if (!b->load_brain(path)) { delete b; return nullptr; }
  return static_cast<void *>(b);
}

void ift3p_brain_free(void *handle) {
  if (handle) delete static_cast<PortInvariantBrainV14 *>(handle);
}

void ift3p_brain_info(void *handle, int *out_nmax, int *out_nawake, int *out_mports,
                      int *out_dver, uint64_t *out_tick,
                      float *out_ginh, float *out_w127_pct, float *out_s2_pct) {
  auto *b = static_cast<PortInvariantBrainV14 *>(handle);
  if (!b) return;
  if (out_nmax)   *out_nmax   = b->N_max;
  if (out_nawake) *out_nawake = b->n_awake;
  if (out_mports) *out_mports = b->M_ports;
  if (out_dver)   *out_dver   = b->dna.version;
  if (out_tick)   *out_tick   = b->tick;
  if (out_ginh)   *out_ginh   = b->g_inh;
  if (out_w127_pct || out_s2_pct) {
    int64_t sat = 0, s2c = 0, tot = int64_t(b->n_awake) * int64_t(b->n_awake);
    for (int j = 0; j < b->n_awake; ++j) {
      for (int i = 0; i < b->n_awake; ++i) {
        int8_t w = b->W_q[size_t(j) * b->N_max + i];
        int8_t s = b->S2_q[size_t(j) * b->N_max + i];
        if (w == 127 || w == -127) sat++;
        if (s >= 5 || s <= -5) s2c++;
      }
    }
    if (out_w127_pct) *out_w127_pct = tot ? float(100.0 * double(sat) / double(tot)) : 0.0f;
    if (out_s2_pct)   *out_s2_pct   = tot ? float(100.0 * double(s2c) / double(tot)) : 0.0f;
  }
}

int ift3p_brain_save(void *handle, const char *path) {
  auto *b = static_cast<PortInvariantBrainV14 *>(handle);
  return (b && b->save_brain(path)) ? 1 : 0;
}

// Query `? <key> <0>` followed by `resp_ticks` (10 for multi-hop silent flow!)
// Matches exact StreamLM v14 `? X0 X1 0 [0..0]` syntax!
int ift3p_brain_query(void *handle, const char *key, int key_len,
                      int resp_ticks, int plasticity_on, int reset_fast,
                      char *out_buf, float *out_peak_voc, int *out_latency) {
  auto *b = static_cast<PortInvariantBrainV14 *>(handle);
  if (!b) return 0;
  if (reset_fast) {
    b->reset_fast_activity();
    const char *warmup = " quiet valley water. ";
    for (const char *p = warmup; *p; ++p) b->step(uint8_t(*p), -1, -1, 0.0f, 0.0f, false);
  }
  int prev_a = -1;
  auto st_q = b->step(uint8_t('?'), -1, prev_a, 0.0f, 0.0f, plasticity_on != 0);
  prev_a = st_q.emitted_idx;
  for (int k = 0; k < key_len; ++k) {
    auto st = b->step(uint8_t(key[k]), -1, prev_a, 0.0f, 0.0f, plasticity_on != 0);
    prev_a = st.emitted_idx;
  }
  auto st_z = b->step(0, -1, prev_a, 0.0f, 0.0f, plasticity_on != 0);
  prev_a = st_z.emitted_idx;

  std::string out;
  float peak_v = 0.0f;
  int lat = -1;
  int rt = std::max(1, std::min(resp_ticks, 16));
  for (int w = 0; w < rt; ++w) {
    auto st = b->step(0, -1, prev_a, 0.0f, 0.0f, plasticity_on != 0);
    if (st.best_voc > peak_v) peak_v = st.best_voc;
    prev_a = st.emitted_idx;
    if (st.emitted_idx >= 0) {
      out.push_back(char(st.emitted_byte));
      lat = w;
      break;
    }
  }
  int n = int(out.size());
  if (out_buf && n > 0) std::memcpy(out_buf, out.data(), size_t(n));
  if (out_buf) out_buf[n] = '\0';
  if (out_peak_voc) *out_peak_voc = peak_v;
  if (out_latency)  *out_latency  = lat;
  return n;
}

// Live online `/teach key=C` (1-hop base rule using exact v14 syntax: key + 0,0 + C + active confirm!)
int ift3p_brain_teach_base(void *handle, const char *key, int key_len,
                           uint8_t target_byte, int max_rounds,
                           int *out_rounds_used, char *out_recall_char, float *out_peak_voc) {
  auto *b = static_cast<PortInvariantBrainV14 *>(handle);
  if (!b) return 0;
  int tgt_idx = char_to_port_idx(target_byte, b->M_ports);
  if (tgt_idx < 0) return 0;

  double E = b->ecfg.E_init;
  int used = 0, consec_ok = 0;
  const char *sep = " steady ridge light. ";

  for (int r = 0; r < max_rounds; ++r) {
    used = r + 1;
    b->reset_fast_activity();
    int prev_a = -1;
    for (const char *p = sep; *p; ++p) {
      auto st = b->step(uint8_t(*p), -1, prev_a, 0.0f, 0.0f, true);
      prev_a = st.emitted_idx;
    }
    // Base rule presentation (exact v14 timing: key + 0, 0 + vocal demo target!)
    for (int k = 0; k < key_len; ++k) {
      auto st = b->step(uint8_t(key[k]), -1, prev_a, 0.0f, 0.0f, true);
      prev_a = st.emitted_idx;
    }
    for (int g = 0; g < 2; ++g) {
      auto st = b->step(0, -1, prev_a, 0.0f, 0.0f, true);
      prev_a = st.emitted_idx;
    }
    auto dst = b->step(target_byte, tgt_idx, prev_a, 0.0f, 0.0f, true);
    prev_a = dst.emitted_idx;
    for (const char *p = " calm wind. "; *p; ++p) {
      auto st = b->step(uint8_t(*p), -1, prev_a, 0.0f, 0.0f, true);
      prev_a = st.emitted_idx;
    }

    // Active query confirmation (? key 0 + 4-tick window with real metabolic food/toxin!)
    auto sq = b->step(uint8_t('?'), -1, prev_a, 0.0f, 0.0f, true); prev_a = sq.emitted_idx;
    for (int k = 0; k < key_len; ++k) {
      auto st = b->step(uint8_t(key[k]), -1, prev_a, 0.0f, 0.0f, true);
      prev_a = st.emitted_idx;
    }
    auto sz = b->step(0, -1, prev_a, 0.0f, 0.0f, true); prev_a = sz.emitted_idx;

    double prev_dE = 0.0;
    bool hit = false;
    for (int w = 0; w < 4; ++w) {
      float b_dE = tanhf_c(float(prev_dE) * 0.1f);
      float b_E  = clampf(float((E - b->ecfg.E_init) / b->ecfg.E_init), -1.0f, 2.0f);
      auto st = b->step(0, -1, prev_a, b_dE, b_E, true);
      prev_a = st.emitted_idx;
      double dE = -b->ecfg.C_basal - st.brain_atp;
      if (st.emitted_idx >= 0) {
        dE -= b->ecfg.C_speak_ATP;
        if (!hit && st.emitted_idx == tgt_idx) { dE += b->ecfg.E_food_1hop; hit = true; }
        else { dE -= b->ecfg.E_toxin; }
      }
      E = std::min(double(b->ecfg.E_cap), std::max(10.0, E + dE));
      prev_dE = dE;
    }
    for (int s = 0; s < 3; ++s) {
      float b_dE = tanhf_c(float(prev_dE) * 0.1f);
      float b_E  = clampf(float((E - b->ecfg.E_init) / b->ecfg.E_init), -1.0f, 2.0f);
      auto st = b->step(uint8_t(' '), -1, prev_a, b_dE, b_E, true);
      prev_a = st.emitted_idx;
      prev_dE = 0.0;
    }
    if (hit) { consec_ok++; if (consec_ok >= 2) break; }
    else consec_ok = 0;
  }

  char buf[16] = {0}; float pv = 0.0f; int lat = -1;
  int n = ift3p_brain_query(handle, key, key_len, 4, 0, 1, buf, &pv, &lat);
  if (out_rounds_used) *out_rounds_used = used;
  if (out_recall_char) *out_recall_char = (n > 0) ? buf[0] : '\0';
  if (out_peak_voc)    *out_peak_voc    = pv;
  return (n > 0 && uint8_t(buf[0]) == target_byte) ? 1 : 0;
}

// Live online `/teach >ptr dst` (PURE POINTER — ZERO vocal motor demonstration, ZERO target answer!)
// Feeds exact StreamLM v14 pointer syntax: `>` + `0` + ptr + `0` + dst + `0` strictly on Cochlea [0..47]!
void ift3p_brain_teach_pointer(void *handle, const char *ptr_key, int ptr_len,
                               const char *dst_key, int dst_len, int repeats) {
  auto *b = static_cast<PortInvariantBrainV14 *>(handle);
  if (!b) return;
  const char *sep = " quiet river stone. ";
  int rep = std::max(1, std::min(repeats, 20));
  for (int r = 0; r < rep; ++r) {
    b->reset_fast_activity();
    int prev_a = -1;
    for (const char *p = sep; *p; ++p) {
      auto st = b->step(uint8_t(*p), -1, prev_a, 0.0f, 0.0f, true);
      prev_a = st.emitted_idx;
    }
    auto s0 = b->step(uint8_t('>'), -1, prev_a, 0.0f, 0.0f, true); prev_a = s0.emitted_idx;
    auto s1 = b->step(0, -1, prev_a, 0.0f, 0.0f, true);            prev_a = s1.emitted_idx;
    for (int k = 0; k < ptr_len; ++k) {
      auto st = b->step(uint8_t(ptr_key[k]), -1, prev_a, 0.0f, 0.0f, true);
      prev_a = st.emitted_idx;
    }
    auto s2 = b->step(0, -1, prev_a, 0.0f, 0.0f, true);            prev_a = s2.emitted_idx;
    for (int k = 0; k < dst_len; ++k) {
      auto st = b->step(uint8_t(dst_key[k]), -1, prev_a, 0.0f, 0.0f, true);
      prev_a = st.emitted_idx;
    }
    auto s3 = b->step(0, -1, prev_a, 0.0f, 0.0f, true);            prev_a = s3.emitted_idx;
    for (const char *p = " clear sky. "; *p; ++p) {
      auto st = b->step(uint8_t(*p), -1, prev_a, 0.0f, 0.0f, true);
      prev_a = st.emitted_idx;
    }
  }
}

} // extern "C"
