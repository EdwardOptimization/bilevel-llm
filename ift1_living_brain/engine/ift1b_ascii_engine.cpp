// ============================================================================
// Starship IFT-1B C++17 Native Printable-ASCII Speaking Brain Engine
// Strictly CPU + NVMe ONLY (Zero CUDA/GPU).
//   1. Population evaluator for CPU Sep-CMA-ES evolution (pure metabolic fitness)
//   2. Persistent Adult Brain grower + disk serializer (adult_ascii_brain.bin)
//   3. Live interactive REPL session API for talk_to_brain.py
// ============================================================================

#include "../core/ascii_mouth_ift1.hpp"
#include <chrono>
#include <cstring>

using namespace ift1b;

struct AsciiEvalResult {
  float fitness;
  float cum_net_energy;
  float repro_count;
  float single_char_exact;
  float multi_char_exact;
  float multi_char_char_acc;
  float multi_char_first_acc;
  float listen_silence;
  float g_inh_final;
  float mean_active_hid;
  int   ticks_alive;
  int   n_awake_final;
  int   resuscitations;
  int   single_tot;
  int   single_ok;
  int   multi_tot;
  int   multi_ok;
  int   multi_first_ok;
  int   multi_chars_tot;
  int   multi_chars_ok;
};

struct AsciiBrainInfo {
  int      n_max;
  int      n_awake;
  int      mode;
  int      dna_bytes;
  uint64_t tick;
  float    g_inh;
};

static inline AsciiEnergyCfg ascii_energy_cfg(float ramp) {
  float r = clampf(ramp, 0.0f, 1.0f);
  AsciiEnergyCfg c{};
  c.E_food      = 40.0f - 4.0f * r;
  c.E_toxin     = 1.5f * std::pow(14.0f / 1.5f, r);
  c.C_speak_ATP = 0.03f + 0.19f * r;
  return c;
}

// Stream window encoding:
//   win_id[t] == -1 : listening / prose / teaching tick
//   win_id[t] >=  0 : response window `wid` expecting characters
//                     ans_buf[ans_off[wid] .. ans_off[wid] + ans_len[wid] - 1]
static inline AsciiEvalResult eval_single_ascii_stream(
    AsciiLivingBrainIFT1B &brain,
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int quant_mode,
    int surplus_mitosis_on, int surplus_grow_step, int allow_resuscitate,
    float ramp, uint64_t seed, int T,
    const uint8_t *u8_seq,
    const int32_t *win_id_seq,
    const int32_t *ans_off,
    const int32_t *ans_len,
    const uint8_t *ans_buf,
    int num_wins)
{
  AsciiEnergyCfg ecfg = ascii_energy_cfg(ramp);
  brain.init_birth(n_max, n_init_hid, quant_mode, dna_raw, hc, hl, seed, ecfg);

  double E = ecfg.E_init;
  double cum_net_E = 0.0;
  double prev_dE = 0.0;
  int repro = 0;
  int resusc = 0;
  int ticks_alive = 0;
  int prev_emitted_idx = -1;

  int listen_ticks = 0, listen_sil = 0;
  int single_tot = 0, single_ok = 0;
  int multi_tot = 0, multi_ok = 0, multi_first_ok = 0;
  int multi_chars_tot = 0, multi_chars_ok = 0;
  long long hid_fire_sum = 0;

  int curr_wid = -1;
  int pos_in_ans = 0;
  int cur_ans_len = 0;
  int cur_matched_chars = 0;
  bool cur_first_matched = false;
  bool cur_had_extra_err = false;

  auto finalize_window = [&](int wid) {
    if (wid < 0 || wid >= num_wins) return;
    int alen = ans_len[wid];
    if (alen == 1) {
      single_tot++;
      if (cur_matched_chars == 1 && !cur_had_extra_err) single_ok++;
    } else if (alen > 1) {
      multi_tot++;
      multi_chars_tot += alen;
      multi_chars_ok += cur_matched_chars;
      if (cur_first_matched) multi_first_ok++;
      if (cur_matched_chars == alen && !cur_had_extra_err) multi_ok++;
    }
  };

  for (int t = 0; t < T; ++t) {
    int wid = win_id_seq[t];
    if (wid != curr_wid) {
      if (curr_wid >= 0) finalize_window(curr_wid);
      curr_wid = wid;
      pos_in_ans = 0;
      cur_ans_len = (wid >= 0 && wid < num_wins) ? ans_len[wid] : 0;
      cur_matched_chars = 0;
      cur_first_matched = false;
      cur_had_extra_err = false;
      // Clear prev_emitted_idx when entering a fresh external stream or window start
      if (u8_seq[t] != 0) prev_emitted_idx = -1;
    }

    float blood_dE = tanhf_c(float(prev_dE) * 0.1f);
    float blood_E  = clampf(float((E - ecfg.E_init) / ecfg.E_init), -1.0f, 2.0f);

    AsciiStepOut st = brain.step_byte(u8_seq[t], prev_emitted_idx, blood_dE, blood_E, true);
    hid_fire_sum += st.n_hid_firing;

    bool spoke = (st.emitted_idx >= 0);
    prev_emitted_idx = st.emitted_idx;

    double R_gain = 0.0, R_loss = 0.0;
    if (wid < 0) {
      listen_ticks++;
      if (!spoke) listen_sil++;
    } else if (wid < num_wins) {
      if (spoke) {
        if (pos_in_ans < cur_ans_len) {
          uint8_t tgt_ch = ans_buf[ans_off[wid] + pos_in_ans];
          if (st.emitted_byte == tgt_ch) {
            R_gain = double(ecfg.E_food);
            cur_matched_chars++;
            if (pos_in_ans == 0) cur_first_matched = true;
          } else {
            R_loss = double(ecfg.E_toxin);
          }
          pos_in_ans++;
        } else {
          // Answer already finished: '\n' is a clean stop, other chars are extra chatter
          if (st.emitted_byte != '\n') {
            R_loss = 0.5 * double(ecfg.E_toxin);
            cur_had_extra_err = true;
          }
        }
      }
    }

    double spk_cost = spoke ? double(ecfg.C_speak_ATP) : 0.0;
    double dE = R_gain - R_loss - double(ecfg.C_basal) - st.brain_atp - spk_cost;
    E += dE;
    cum_net_E += dE;
    prev_dE = dE;
    ticks_alive++;

    while (E >= double(ecfg.E_cap)) {
      E -= double(ecfg.E_export);
      repro++;
      if (surplus_mitosis_on && brain.n_awake < brain.N_max) {
        brain.awaken_surplus_minicolumn(surplus_grow_step);
      }
    }
    if (E <= 0.0) {
      if (allow_resuscitate) {
        resusc++;
        E = double(ecfg.E_init);
        prev_dE = 0.0;
      } else {
        E = 0.0;
        break;
      }
    }
  }
  if (curr_wid >= 0) finalize_window(curr_wid);

  AsciiEvalResult r{};
  r.fitness             = float(cum_net_E + 25.0 * double(repro) + 0.005 * double(ticks_alive));
  r.cum_net_energy      = float(cum_net_E);
  r.repro_count         = float(repro);
  r.single_char_exact   = single_tot > 0 ? float(single_ok) / float(single_tot) : 0.0f;
  r.multi_char_exact    = multi_tot > 0 ? float(multi_ok) / float(multi_tot) : 0.0f;
  r.multi_char_char_acc = multi_chars_tot > 0 ? float(multi_chars_ok) / float(multi_chars_tot) : 0.0f;
  r.multi_char_first_acc = multi_tot > 0 ? float(multi_first_ok) / float(multi_tot) : 0.0f;
  r.listen_silence      = listen_ticks > 0 ? float(listen_sil) / float(listen_ticks) : 1.0f;
  r.g_inh_final         = brain.g_inh;
  r.mean_active_hid     = ticks_alive > 0 ? float(double(hid_fire_sum) / double(ticks_alive)) : 0.0f;
  r.ticks_alive         = ticks_alive;
  r.n_awake_final       = brain.n_awake;
  r.resuscitations      = resusc;
  r.single_tot          = single_tot;
  r.single_ok           = single_ok;
  r.multi_tot           = multi_tot;
  r.multi_ok            = multi_ok;
  r.multi_first_ok      = multi_first_ok;
  r.multi_chars_tot     = multi_chars_tot;
  r.multi_chars_ok      = multi_chars_ok;
  return r;
}

extern "C" {

// Evaluate a population of DNAs in parallel across CPU cores for Sep-CMA-ES
int ift1b_eval_pop(
    const float *pop_dna, int pop, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int quant_mode, float ramp,
    uint64_t base_seed, int B, int T,
    const uint8_t *u8_batch,
    const int32_t *win_id_batch,
    const int32_t *ans_off_batch,
    const int32_t *ans_len_batch,
    const uint8_t *ans_buf_batch,
    int max_wins, int max_ans_bytes,
    const int32_t *num_wins_batch,
    int num_threads,
    AsciiEvalResult *out_res) // [pop * B]
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  const int total = pop * B;

  #pragma omp parallel for schedule(dynamic, 1)
  for (int idx = 0; idx < total; ++idx) {
    int p = idx / B;
    int b = idx % B;
    AsciiLivingBrainIFT1B brain;
    uint64_t seed = ift1::stream_seed(base_seed, b);
    out_res[idx] = eval_single_ascii_stream(
        brain,
        &pop_dna[size_t(p) * size_t(dna_floats)], hc, hl,
        n_max, n_init_hid, quant_mode,
        0, 0, 0,
        ramp, seed, T,
        &u8_batch[size_t(b) * size_t(T)],
        &win_id_batch[size_t(b) * size_t(T)],
        &ans_off_batch[size_t(b) * size_t(max_wins)],
        &ans_len_batch[size_t(b) * size_t(max_wins)],
        &ans_buf_batch[size_t(b) * size_t(max_ans_bytes)],
        num_wins_batch[b]);
  }
  return 0;
}

// Grow a persistent adult ASCII brain on a continuous curriculum and save to NVMe
int ift1b_grow_and_save_adult(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid, int quant_mode,
    int surplus_mitosis_on, int surplus_grow_step,
    uint64_t seed, int T,
    const uint8_t *u8_seq,
    const int32_t *win_id_seq,
    const int32_t *ans_off,
    const int32_t *ans_len,
    const uint8_t *ans_buf,
    int num_wins, int num_threads,
    const char *save_path,
    AsciiEvalResult *out_res)
{
  if (num_threads > 0) omp_set_num_threads(num_threads);
  AsciiLivingBrainIFT1B brain;
  *out_res = eval_single_ascii_stream(
      brain, dna_raw, hc, hl,
      n_max, n_init_hid, quant_mode,
      surplus_mitosis_on, surplus_grow_step, 1,
      1.0f, seed, T, u8_seq, win_id_seq, ans_off, ans_len, ans_buf, num_wins);
  if (save_path && save_path[0]) {
    if (!brain.save_adult_brain(save_path)) return -2;
  }
  return 0;
}

// Interactive REPL API for talk_to_brain.py
void *ift1b_brain_load(const char *path, int num_threads) {
  if (num_threads > 0) omp_set_num_threads(num_threads);
  auto *brain = new AsciiLivingBrainIFT1B();
  if (!brain->load_adult_brain(path)) {
    delete brain;
    return nullptr;
  }
  return static_cast<void *>(brain);
}

void ift1b_brain_free(void *handle) {
  delete static_cast<AsciiLivingBrainIFT1B *>(handle);
}

int ift1b_brain_info(void *handle, AsciiBrainInfo *out_info) {
  if (!handle || !out_info) return -1;
  auto *b = static_cast<AsciiLivingBrainIFT1B *>(handle);
  out_info->n_max     = b->N_max;
  out_info->n_awake   = b->n_awake;
  out_info->mode      = b->mode;
  out_info->dna_bytes = int(b->dna.raw_copy.size() * sizeof(float));
  out_info->tick      = b->tick;
  out_info->g_inh     = b->g_inh;
  return 0;
}

int ift1b_brain_save(void *handle, const char *path) {
  if (!handle || !path) return -1;
  auto *b = static_cast<AsciiLivingBrainIFT1B *>(handle);
  return b->save_adult_brain(path) ? 0 : -2;
}

// Feed raw ASCII text to the living brain with online plasticity (live teaching!)
int ift1b_brain_teach(void *handle, const uint8_t *text, int len, int repeats, int reset_fast) {
  if (!handle || !text || len <= 0) return -1;
  auto *b = static_cast<AsciiLivingBrainIFT1B *>(handle);
  for (int r = 0; r < repeats; ++r) {
    if (reset_fast) b->reset_fast_activity();
    int prev = -1;
    // Brief silent settle between statements
    for (int k = 0; k < 4; ++k) {
      b->step_byte(0, -1, 0.0f, 0.0f, true);
    }
    for (int i = 0; i < len; ++i) {
      auto st = b->step_byte(text[i], prev, 0.0f, 0.0f, true);
      prev = st.emitted_idx;
    }
    for (int k = 0; k < 4; ++k) {
      b->step_byte(0, -1, 0.0f, 0.0f, true);
    }
  }
  return 0;
}

// Query the living brain with a prompt (e.g., "1+2=" or "au=") and capture up to max_gen_ticks
// self-emitted printable ASCII characters via the auditory feedback loop!
int ift1b_brain_prompt(
    void *handle,
    const uint8_t *prompt, int prompt_len,
    int max_gen_ticks, int plasticity_on, int reset_fast,
    uint8_t *out_chars, float *out_vocs, int *out_n_emitted)
{
  if (!handle || !prompt || prompt_len <= 0 || !out_chars || !out_n_emitted) return -1;
  auto *b = static_cast<AsciiLivingBrainIFT1B *>(handle);
  if (reset_fast) {
    b->reset_fast_activity();
    // Settle resting membrane potential to C_theta homeostatic equilibrium before prompt
    for (int k = 0; k < 8; ++k) {
      b->step_byte(0, -1, 0.0f, 0.0f, false);
    }
  }

  // 1. Feed prompt bytes (external listening)
  for (int i = 0; i < prompt_len; ++i) {
    b->step_byte(prompt[i], -1, 0.0f, 0.0f, plasticity_on != 0);
  }

  // 2. Listen for self-emitted printable ASCII characters via auditory feedback loop
  int prev_idx = -1;
  int n_emit = 0;
  int silent_streak = 0;
  for (int t = 0; t < max_gen_ticks; ++t) {
    AsciiStepOut st = b->step_byte(0, prev_idx, 0.0f, 0.0f, plasticity_on != 0);
    if (st.emitted_idx >= 0) {
      silent_streak = 0;
      if (st.emitted_byte == '\n') {
        if (n_emit > 0) break; // clean end-of-utterance stop!
      } else {
        out_chars[n_emit] = st.emitted_byte;
        if (out_vocs) out_vocs[n_emit] = st.best_voc;
        n_emit++;
      }
      prev_idx = st.emitted_idx;
    } else {
      prev_idx = -1;
      silent_streak++;
      if (n_emit > 0 && silent_streak >= 3) break;
    }
  }
  *out_n_emitted = n_emit;
  return 0;
}

} // extern "C"
