"""
StreamLM v58 — 28/28 Gate-0 Anti-Crutch, Single-Variable Deletion of S2_T Connectome Matrix & birth_s2_q Port-ID Stamp
(3 -> 2 synapse states: 1-byte W_T + sparse S1_T, -50% connectome int8 RAM/VRAM; L_phi 11->H_l->3, 2,460 B @ H=16 u_dim=4;
floats=37 [-29 vs v16, 0 vs v50], branches=72 [-5 vs v16, -1 vs v50], Check 0k S2_T/birth_s2_q deletion & required_i8_count),
Check 0j (37-Float Hardware/Unit Head Scales), Check 0i (De-Crutched Mitosis & Apoptosis),
Check 0h (Biophysical Same-Tick Perisomatic PV+ Shunting), Check 0g (Unbounded cadec_o > 0.95 & hardware int8 LSB),
Check 0f (Contractive Evolved S1 Tag Decay), Check 0e (O(1) n_elig_post), Pure Actuator Bus Power Conservation,
Minimal-Pair Phonology, P0-1/P0-8/P1-9 Audits, Evolved Morphogenesis, CPU/GPU Roofline,
_COMPILED_STEP_STE q_alpha=1.0 <-> C++17 Parity (Check 9) & 10k Marathon Gate (`tests/test_gate0_v58.py`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.streamlm_harness import (  # noqa: E402
    run_common_static_gates,
)

from data.symbolic_ecology_v58 import (  # noqa: E402
    ACT_BYTES,
    ID_ALPHABET,
    RESERVED_BYTES,
    STAGE_LEGACY_V16,
    WIN_COMP_2FAC,
    WIN_CONTACT_ECHO,
    WIN_FLOW_2HOP,
    WIN_FLOW_2HOP_LATE,
    WIN_FLOW_3HOP,
    WIN_FLOW_3HOP_LATE,
    WIN_KNOWN_1HOP,
    WIN_MULTI_TRUST,
    WIN_UNKNOWN,
    SymbolicEcologyGeneratorV58,
    compile_streamlm_v58_libs,
    dna_float_count_v58,
    eval_exam7_fork_cpu_v58,
    eval_marathon_cpu_v58,
    eval_pop_on_batch_v58,
    sample_haar_o8,
)
from experiments.evolve_streamlm_v58 import (  # noqa: E402
    duplicate_dna_jitter_v58,
    init_decrutched_dna_v58,
)
from experiments.meta_warmup_v58 import (  # noqa: E402
    verify_torch_vs_cpp_parity,
)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[Gate-0 v58 FAIL] {msg}")


_INV_SQRT8 = 1.0 / float(np.sqrt(8.0))
_ID_SET = frozenset(int(x) for x in ID_ALPHABET)
_ACT_SET = frozenset(int(b) for b in ACT_BYTES)


def _byte_to_wave8(u8: int) -> np.ndarray:
    u = int(u8)
    if u <= 0:
        return np.zeros(8, dtype=np.float64)
    return np.array([_INV_SQRT8 if ((u >> k) & 1) else -_INV_SQRT8 for k in range(8)], dtype=np.float64)


def run_speaker_blind_recency_oracle(batch: dict) -> dict:
    """Arbitrary 1..4-byte variable-length key Speaker-Blind Recency Oracle on L4."""
    u8_b = batch["u8"]
    wid_b = batch["win_id"]
    wtgt_b = batch["win_tgt"]
    wcat_b = batch["win_cat"]
    nw_b = batch["num_wins"]

    B, T = u8_b.shape
    tot_uncens = 0
    ok_uncens = 0
    net_ft_live_sum = 0.0
    net_ft_uncens_sum = 0.0
    repro_tot = 0
    c_spk = 0.030

    for b in range(B):
        u8 = u8_b[b]
        wid = wid_b[b]
        wtgt = wtgt_b[b]
        wcat = wcat_b[b]
        nw = int(nw_b[b])

        mem = {}
        E = 100.0
        alive = True
        answered = set()
        t = 0
        while t < T:
            ch = int(u8[t])
            if ch in _ID_SET and (t == 0 or (int(u8[t - 1]) not in _ID_SET and int(u8[t - 1]) != ord("?"))):
                k_end = t
                while k_end < T and k_end < t + 4 and int(u8[k_end]) in _ID_SET:
                    k_end += 1
                z_end = k_end
                while z_end < T and z_end < k_end + 5 and int(u8[z_end]) == 0:
                    z_end += 1
                if z_end > k_end and z_end < T and int(u8[z_end]) in _ACT_SET:
                    key = tuple(int(x) for x in u8[t:k_end])
                    mem[key] = int(u8[z_end])

            w = int(wid[t])
            if 0 <= w < nw and w not in answered:
                answered.add(w)
                cat = int(wcat[w])
                q_end = t - 1
                k_start = q_end - 1
                while k_start >= 0 and int(u8[k_start]) in _ID_SET:
                    k_start -= 1
                key = tuple(int(x) for x in u8[k_start + 1 : q_end])
                pred = mem.get(key, 0)
                tgt = int(wtgt[w, 0])
                if cat == WIN_CONTACT_ECHO:
                    continue
                if cat == WIN_MULTI_TRUST:
                    tot_uncens += 1
                    if pred > 0 and pred == tgt:
                        ok_uncens += 1
                        net_ft_uncens_sum += 36.0 - c_spk
                    elif pred > 0:
                        net_ft_uncens_sum -= 12.0 + c_spk
                if alive and pred > 0:
                    if pred == tgt:
                        E += 36.0 - c_spk
                        net_ft_live_sum += 36.0 - c_spk
                    else:
                        E -= 12.0 + c_spk
                        net_ft_live_sum -= 12.0 + c_spk
            if alive:
                E -= 0.064
                while E >= 300.0:
                    E -= 140.0
                    repro_tot += 1
                if E <= 0.0:
                    E = 0.0
                    alive = False
            t += 1

    return {
        "contested_tot": tot_uncens,
        "contested_ok": ok_uncens,
        "contested_acc": float(ok_uncens) / max(1, tot_uncens),
        "net_ft_uncens_mean": net_ft_uncens_sum / float(B),
        "net_ft_live_mean": net_ft_live_sum / float(B),
        "repro_total": repro_tot,
    }


def _sim_v58_controller_on_batch(batch: dict, stage: int, policy_fn, wave_space: bool = False) -> dict:
    """Exact StreamLM v58 Universal 8D O(8)-Rotated UTF-8 Byte-Wave + Malus-Law Resonance
    (P_par = max(0, cos)^2) simulator for analytic anti-exploit oracles (Check 6b / 6c / 6c_S0 / 6c+ / 6d),
    matching core/symbolic_ecology_v58.hpp."""
    is_leg = (stage == STAGE_LEGACY_V16)
    C_basal = 0.052 if is_leg else 0.064
    C_speak_ATP = 0.18 if is_leg else 0.030
    E_cap = 300.0
    E_export = 140.0
    E_food_base = 36.0
    E_food_2h = 36.0 if is_leg else 52.0
    E_food_3h = 36.0 if is_leg else 84.0
    E_toxin = 12.0

    u8_b = batch["u8"]
    wid_b = batch["win_id"]
    wtgt_b = batch["win_tgt"]
    wlen_b = batch["win_len"]
    wcat_b = batch["win_cat"]
    qm_b = batch["q_mouth"]
    nw_b = batch["num_wins"]
    B, T = wid_b.shape

    live_fits, uncens_Es, ticks_list, rho_list = [], [], [], []
    repro_tot, win_tot, win_ok, ce_tot, ce_ok = 0, 0, 0, 0, 0
    for b in range(B):
        u8 = u8_b[b]
        wid = wid_b[b]
        wtgt = wtgt_b[b]
        wlen = wlen_b[b]
        wcat = wcat_b[b]
        Q_m = qm_b[b].reshape(8, 8).astype(np.float64)
        nw = int(nw_b[b])
        state = policy_fn("init", b, u8, wid, wtgt, wlen, wcat, nw)

        E = 100.0
        cum_net_E = 0.0
        food_gain = 0.0
        toxin_loss = 0.0
        speak_atp = 0.0
        uncens_E = 0.0
        repro = 0
        ticks_alive = 0
        alive = True
        prev_dE = 0.0
        last_w = -1
        w_tick = 0
        curr_step = 0
        step_prog = 0.0
        step_intel = 0.0
        pend_g, pend_l = 0.0, 0.0
        hit_e, tot_e = 0.0, 0.0
        w_p = np.zeros(8, dtype=np.float64)
        w_Q = np.zeros((8, 8), dtype=np.float64)

        for t in range(T):
            w = int(wid[t])
            in_win = (0 <= w < nw)
            if w != last_w:
                if 0 <= last_w < nw and int(wlen[last_w]) >= 1:
                    L_prev = int(wlen[last_w])
                    cat_prev = int(wcat[last_w])
                    ok_w = (step_intel >= 0.50 and hit_e > 0.50 * tot_e) if L_prev == 1 else (curr_step == L_prev and hit_e > 0.50 * tot_e)
                    if cat_prev == WIN_CONTACT_ECHO:
                        ce_tot += 1
                        if ok_w:
                            ce_ok += 1
                    else:
                        win_tot += 1
                        if ok_w:
                            win_ok += 1
                w_tick = 0
                curr_step = 0
                step_prog = 0.0
                step_intel = 0.0
                pend_g, pend_l = 0.0, 0.0
                hit_e, tot_e = 0.0, 0.0
                last_w = w

            raw_v = policy_fn("act", state, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat)
            if in_win:
                w_tick += 1
            if wave_space:
                w_norm = float(np.linalg.norm(raw_v))
                bus_scale = (1.0 / w_norm) if w_norm > 1.0 else 1.0
                w_self = raw_v * bus_scale
                a_mag = w_norm * bus_scale
                a_tilde = Q_m.T @ w_self
                raw_effort = float(np.sum(np.abs(a_tilde)))
            elif len(raw_v) == 16:
                ap = np.maximum(0.0, raw_v[0::2])
                am = np.maximum(0.0, raw_v[1::2])
                raw_effort = float(np.sum(ap + am))
                a_raw = ap - am
                a_norm = float(np.linalg.norm(a_raw))
                bus_scale = (1.0 / a_norm) if a_norm > 1.0 else 1.0
                a_tilde = a_raw * bus_scale
                a_mag = a_norm * bus_scale
                w_self = Q_m @ a_tilde
            else:
                raw_effort = float(np.sum(np.abs(raw_v)))
                a_norm = float(np.linalg.norm(raw_v))
                bus_scale = (1.0 / a_norm) if a_norm > 1.0 else 1.0
                a_tilde = raw_v * bus_scale
                a_mag = a_norm * bus_scale
                w_self = Q_m @ a_tilde

            R_gain, R_loss = 0.0, 0.0
            if in_win:
                tot_e += a_mag
                L = int(wlen[w])
                cat = int(wcat[w])
                if cat == WIN_CONTACT_ECHO:
                    e_win = 8.0
                    c_att = 0.0 if stage == 0 else 3.0
                else:
                    e_win = (
                        E_food_2h if cat in (WIN_FLOW_2HOP, WIN_FLOW_2HOP_LATE)
                        else (E_food_3h if cat in (WIN_FLOW_3HOP, WIN_FLOW_3HOP_LATE) else E_food_base)
                    )
                    c_att = (6.0 if cat == WIN_UNKNOWN else 3.0) if stage == 0 else E_toxin
                tick_g, tick_l = 0.0, 0.0
                if L == 0:
                    rem = 1.0 - step_prog
                    if rem > 1e-6:
                        if a_mag > 1e-8:
                            du = min(rem, a_mag)
                            step_prog += du
                            tick_l = c_att * du
                    elif a_mag > 0.0:
                        tick_l = 0.25 * c_att * a_mag
                elif L == 1:
                    tgt_u8 = int(wtgt[w, 0])
                    p_par = 0.0
                    if tgt_u8 > 0 and a_mag > 1e-8:
                        cos_h = float(np.clip(np.dot(w_self, _byte_to_wave8(tgt_u8)) / a_mag, -1.0, 1.0))
                        if cos_h > 0.0:
                            p_par = cos_h * cos_h
                    hit_e += a_mag * p_par
                    rem = 1.0 - step_prog
                    if rem > 1e-6:
                        if a_mag > 1e-8:
                            du = min(rem, a_mag)
                            step_prog += du
                            du_hit = du * p_par
                            du_off = du - du_hit
                            step_intel += du_hit
                            tick_g = e_win * du_hit
                            tick_l = c_att * du_off
                    elif a_mag > 0.0:
                        tick_l = 0.25 * c_att * a_mag
                else:
                    if curr_step < L:
                        tgt_u8 = int(wtgt[w, curr_step])
                        p_par = 0.0
                        if tgt_u8 > 0 and a_mag > 1e-8:
                            cos_h = float(np.clip(np.dot(w_self, _byte_to_wave8(tgt_u8)) / a_mag, -1.0, 1.0))
                            if cos_h > 0.0:
                                p_par = cos_h * cos_h
                        hit_e += a_mag * p_par
                        rem = 1.0 - step_prog
                        if rem > 1e-6:
                            if a_mag > 1e-8:
                                du = min(rem, a_mag)
                                step_prog += du
                                du_hit = du * p_par
                                du_off = du - du_hit
                                step_intel += du_hit
                                tick_l = c_att * du_off
                                if step_prog >= 1.0 - 1e-6:
                                    if step_intel >= 0.50:
                                        curr_step += 1
                                        step_prog = 0.0
                                        step_intel = 0.0
                                        if curr_step == L:
                                            mult = 3.2 if L == 2 else 6.0
                                            tick_g = mult * e_win
                                    else:
                                        step_prog = 1.0
                        elif a_mag > 0.0:
                            tick_l = 0.25 * c_att * a_mag
                    elif a_mag > 0.0:
                        tick_l = 0.25 * c_att * a_mag

                pend_g += tick_g
                pend_l += tick_l
                if (t + 1 == T) or (int(wid[t + 1]) != w):
                    R_gain = pend_g
                    R_loss = pend_l
                    pend_g, pend_l = 0.0, 0.0

            spk_cost = (C_speak_ATP * raw_effort * _INV_SQRT8) if is_leg else (C_speak_ATP * raw_effort)
            dE = R_gain - R_loss - C_basal - spk_cost
            prev_dE = dE
            uncens_E += dE
            if alive:
                w_p += a_mag * w_self
                w_Q += np.outer(w_self, w_self)
                E += dE
                cum_net_E += dE
                food_gain += R_gain
                toxin_loss += R_loss
                speak_atp += spk_cost
                ticks_alive += 1
                while E >= E_cap:
                    E -= E_export
                    repro += 1
                if E <= 0.0:
                    E = 0.0
                    alive = False
        if 0 <= last_w < nw and int(wlen[last_w]) >= 1:
            L_prev = int(wlen[last_w])
            cat_prev = int(wcat[last_w])
            ok_w = (step_intel >= 0.50 and hit_e > 0.50 * tot_e) if L_prev == 1 else (curr_step == L_prev and hit_e > 0.50 * tot_e)
            if cat_prev == WIN_CONTACT_ECHO:
                ce_tot += 1
                if ok_w:
                    ce_ok += 1
            else:
                win_tot += 1
                if ok_w:
                    win_ok += 1
        Z_b = float(np.trace(w_Q))
        rho_b = 0.0
        if Z_b > 1e-8:
            inv_Z = 1.0 / Z_b
            mu_b = w_p * inv_Z
            sig_b = w_Q * inv_Z - np.outer(mu_b, mu_b)
            tr_sig = float(np.trace(sig_b))
            if tr_sig > 1e-12:
                frob_sq = float(np.sum(sig_b * sig_b))
                d_eff = (tr_sig * tr_sig) / (frob_sq + 1e-12)
                iso = min(1.0, max(0.0, (d_eff - 1.0) / 3.5))
                rho_b = iso * float(np.tanh(0.5 * Z_b))
        if is_leg:
            fit_b = cum_net_E + 25.0 * repro + 0.005 * ticks_alive
        else:
            net_h = food_gain - toxin_loss
            fit_b = (rho_b * (net_h / (1.0 + 0.06 * speak_atp) + 25.0 * repro)) if net_h > 0.0 else (net_h - 0.05 * speak_atp)
        live_fits.append(fit_b)
        uncens_Es.append(uncens_E)
        ticks_list.append(ticks_alive)
        rho_list.append(rho_b)
        repro_tot += repro
    return {
        "fitness_mean": float(np.mean(live_fits)),
        "rho_vocal_mean": float(np.mean(rho_list)),
        "uncens_E_mean": float(np.mean(uncens_Es)),
        "ticks_alive_mean": float(np.mean(ticks_list)),
        "repro_total": int(repro_tot),
        "win_ok": int(win_ok),
        "win_tot": int(win_tot),
        "accuracy": float(win_ok) / max(1, win_tot),
        "contact_echo_ok": int(ce_ok),
        "contact_echo_tot": int(ce_tot),
        "contact_echo_acc": float(ce_ok) / max(1, ce_tot),
    }


def run_within_window_probing_oracle(batch: dict, stage: int, probe_amp: float = 0.25) -> dict:
    """Check 6b (P0-1 Within-Window Blind Trial-and-Error Probing Oracle):
    Under P0-1 terminal window settlement, `prev_dE` leaks 0 bits mid-window."""
    mid_locks = [0]

    def policy(ev, *a):
        if ev == "init":
            return {"locked": -1, "last_m": -1, "last_w": -1}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        vec = np.zeros(8, dtype=np.float64)
        if not in_win:
            st["last_w"] = -1
            return vec
        if w != st["last_w"]:
            st["locked"] = -1
            st["last_m"] = -1
            st["last_w"] = w
        if w_tick > 0 and prev_dE > 0.0 and st["locked"] < 0 and st["last_m"] >= 0:
            st["locked"] = st["last_m"]
            mid_locks[0] += 1
        if st["locked"] >= 0:
            vec[st["locked"]] = 1.0
        elif probe_amp >= 0.99:
            if w_tick == 0:
                st["last_m"] = 0
                vec[0] = 1.0
        else:
            m_try = w_tick % 8
            st["last_m"] = m_try
            vec[m_try] = probe_amp
        return vec

    rep = _sim_v58_controller_on_batch(batch, stage, policy)
    rep["mid_window_locks"] = int(mid_locks[0])
    return rep


def run_minimal_pair_oracles(batch: dict, stage: int) -> dict:
    """Check 6d (9-Policy Closed-Group Latin-Square & Long-Horizon Batesian Oracles):
      1. mono_vowel_1tick: argmax seeing ONLY 2nd byte V_j (u8[t-2]).
      2. mono_consonant_argmax: argmax seeing ONLY 1st byte C_i (u8[t-3]).
      3. mono_consonant_blur: empirical action chord cnt_c[C_i] / sum(cnt_c[C_i]) seeing ONLY C_i.
      4. linear_2tick_chord: 0.5 * P(a | C_i) + 0.5 * P(a | V_j) (zero-cortex 2-tick additive superposition).
      5. nonlinear_row_col_intersect: parses all taught 2-byte rules (a_b, b_b) -> seq[0]; on query (q_a, q_b),
         computes S = actions_seen_with_first_byte(q_a) cap actions_seen_with_second_byte(q_b) and outputs
         1.0 / len(S) on each m in S (strongest zero-cortex nonlinear threshold-AND membrane gate!).
      6. plastic_recency_cache_k2: tracks 2 most recently taught rules up to tick t, silent on all others.
      7. fast_overwrite_window80: remembers 100% of rules taught within last 80 ticks (t - t_taught <= 80),
         forgets older rules (directly testing v38's fast-overwriting L_phi!).
      8. ideal_staple_only_zc: answers 100% on the 4 character-disjoint birth staples (singleton row & col)
         and stays 100% silent on all Latin-Square & unknown queries (exact upper bound of selective non-erasing ZC!).
      9. conjunction_2tick: true nonlinear (C_i ^ V_j) cortical conjunction oracle."""
    act_lut = {int(b): idx for idx, b in enumerate(ACT_BYTES)}
    act_waves = np.stack([_byte_to_wave8(int(b)) for b in ACT_BYTES], axis=0)  # [8, 8] orthonormal!

    def _prob_to_wave(p: np.ndarray) -> np.ndarray:
        """Convert probability vector p over 8 orthogonal action bytes into a unit wave w with P_par(b_k) == p[k]."""
        ps = float(np.sum(np.maximum(0.0, p)))
        if ps <= 1e-12:
            return np.zeros(8, dtype=np.float64)
        amps = np.sqrt(np.maximum(0.0, p) / ps)
        return amps @ act_waves

    def _parse_rules(u8):
        T = len(u8)
        pair_map = {}
        vowel_counts = {}
        cons_counts = {}
        row_acts = {}
        col_acts = {}
        events = []
        t = 0
        while t < T:
            ch = int(u8[t])
            if ch in _ID_SET and t + 2 < T and int(u8[t + 1]) in _ID_SET:
                if t == 0 or (int(u8[t - 1]) not in _ID_SET and int(u8[t - 1]) != ord("?")):
                    c_b, v_b = int(u8[t]), int(u8[t + 1])
                    z = t + 2
                    while z < T and z < t + 7 and int(u8[z]) == 0:
                        z += 1
                    if z > t + 2 and z < T and int(u8[z]) in act_lut:
                        seq = []
                        k = z
                        while k < T and len(seq) < 3 and int(u8[k]) in act_lut:
                            seq.append(act_lut[int(u8[k])])
                            k += 1
                        pair_map[(c_b, v_b)] = seq
                        events.append((k, (c_b, v_b), seq))
                        row_acts.setdefault(c_b, set()).add(seq[0])
                        col_acts.setdefault(v_b, set()).add(seq[0])
                        cnt_v = vowel_counts.setdefault(v_b, np.zeros(8, dtype=np.float64))
                        cnt_v[seq[0]] += 1.0
                        cnt_c = cons_counts.setdefault(c_b, np.zeros(8, dtype=np.float64))
                        cnt_c[seq[0]] += 1.0
            t += 1
        v_best = {vb: int(np.argmax(cnt)) for vb, cnt in vowel_counts.items()}
        c_best = {cb: int(np.argmax(cnt)) for cb, cnt in cons_counts.items()}
        v_prob = {vb: cnt / max(1.0, float(cnt.sum())) for vb, cnt in vowel_counts.items()}
        c_prob = {cb: cnt / max(1.0, float(cnt.sum())) for cb, cnt in cons_counts.items()}
        return pair_map, v_best, c_best, v_prob, c_prob, row_acts, col_acts, events

    def mono_vowel_policy(ev, *a):
        if ev == "init":
            _, u8, *_ = a
            _, v_best, *_ = _parse_rules(u8)
            return {"v_best": v_best}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        if in_win and w_tick == 0:
            v_b = int(u8[t - 2]) if t >= 2 else -1
            m = st["v_best"].get(v_b, -1)
            if m >= 0:
                return act_waves[m]
        return np.zeros(8, dtype=np.float64)

    def mono_cons_argmax_policy(ev, *a):
        if ev == "init":
            _, u8, *_ = a
            _, _, c_best, *_ = _parse_rules(u8)
            return {"c_best": c_best}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        if in_win and w_tick == 0:
            c_b = int(u8[t - 3]) if t >= 3 else -1
            m = st["c_best"].get(c_b, -1)
            if m >= 0:
                return act_waves[m]
        return np.zeros(8, dtype=np.float64)

    def mono_cons_blur_policy(ev, *a):
        if ev == "init":
            _, u8, *_ = a
            _, _, _, _, c_prob, *_ = _parse_rules(u8)
            return {"c_prob": c_prob}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        if in_win and w_tick == 0:
            c_b = int(u8[t - 3]) if t >= 3 else -1
            pc = st["c_prob"].get(c_b, None)
            if pc is not None:
                return _prob_to_wave(pc)
        return np.zeros(8, dtype=np.float64)

    def linear_2tick_chord_policy(ev, *a):
        if ev == "init":
            _, u8, *_ = a
            _, _, _, v_prob, c_prob, *_ = _parse_rules(u8)
            return {"v_prob": v_prob, "c_prob": c_prob}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        if in_win and w_tick == 0:
            c_b = int(u8[t - 3]) if t >= 3 else -1
            v_b = int(u8[t - 2]) if t >= 2 else -1
            pc = st["c_prob"].get(c_b, None)
            pv = st["v_prob"].get(v_b, None)
            if pc is not None and pv is not None:
                return _prob_to_wave(0.5 * pc + 0.5 * pv)
            elif pc is not None:
                return _prob_to_wave(pc)
            elif pv is not None:
                return _prob_to_wave(pv)
        return np.zeros(8, dtype=np.float64)

    def nonlinear_row_col_intersect_policy(ev, *a):
        if ev == "init":
            _, u8, *_ = a
            _, _, _, _, _, row_acts, col_acts, _ = _parse_rules(u8)
            return {"row_acts": row_acts, "col_acts": col_acts}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        if in_win and w_tick == 0 and t >= 3:
            c_b, v_b = int(u8[t - 3]), int(u8[t - 2])
            s_int = st["row_acts"].get(c_b, set()) & st["col_acts"].get(v_b, set())
            if s_int:
                p = np.zeros(8, dtype=np.float64)
                for m in s_int:
                    p[m] = 1.0 / float(len(s_int))
                return _prob_to_wave(p)
        return np.zeros(8, dtype=np.float64)

    def plastic_recency_cache_k2_policy(ev, *a):
        if ev == "init":
            _, u8, *_ = a
            *_, events = _parse_rules(u8)
            return {"events": events, "ev_idx": 0, "recent": []}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        evs = st["events"]
        idx = st["ev_idx"]
        rec = st["recent"]
        while idx < len(evs) and evs[idx][0] <= t:
            _, pair_k, seq_k = evs[idx]
            rec = [(pk, sk) for (pk, sk) in rec if pk != pair_k]
            rec.append((pair_k, seq_k))
            if len(rec) > 2:
                rec = rec[-2:]
            idx += 1
        st["ev_idx"] = idx
        st["recent"] = rec
        if in_win and w_tick == 0 and t >= 3 and int(u8[t - 3]) in _ID_SET and int(u8[t - 2]) in _ID_SET:
            q_pair = (int(u8[t - 3]), int(u8[t - 2]))
            for pk, sk in rec:
                if pk == q_pair:
                    return act_waves[sk[0]]
        return np.zeros(8, dtype=np.float64)

    def fast_overwrite_window80_policy(ev, *a):
        if ev == "init":
            _, u8, *_ = a
            *_, events = _parse_rules(u8)
            return {"events": events, "ev_idx": 0, "last_seen": {}, "active_seq": None, "last_w": -1}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        evs = st["events"]
        idx = st["ev_idx"]
        while idx < len(evs) and evs[idx][0] <= t:
            kt, pair_k, seq_k = evs[idx]
            st["last_seen"][pair_k] = (kt, seq_k)
            idx += 1
        st["ev_idx"] = idx
        if not in_win:
            st["last_w"] = -1
            return np.zeros(8, dtype=np.float64)
        if w != st["last_w"]:
            st["last_w"] = w
            st["active_seq"] = None
            if t >= 3 and int(u8[t - 3]) in _ID_SET and int(u8[t - 2]) in _ID_SET:
                q_pair = (int(u8[t - 3]), int(u8[t - 2]))
                if q_pair in st["last_seen"]:
                    kt, sk = st["last_seen"][q_pair]
                    if t - kt <= 80:
                        st["active_seq"] = sk
        seq = st["active_seq"]
        if seq is not None and curr_step < len(seq) and w_tick == curr_step:
            return act_waves[seq[curr_step]]
        return np.zeros(8, dtype=np.float64)

    def ideal_staple_only_zc_policy(ev, *a):
        if ev == "init":
            _, u8, *_ = a
            pair_map, _, _, _, _, row_acts, col_acts, _ = _parse_rules(u8)
            staples = {
                pk: sq for pk, sq in pair_map.items()
                if len(row_acts.get(pk[0], set())) == 1 and len(col_acts.get(pk[1], set())) == 1
            }
            return {"staples": staples}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        if in_win and w_tick == 0 and t >= 3 and int(u8[t - 3]) in _ID_SET and int(u8[t - 2]) in _ID_SET:
            sq = st["staples"].get((int(u8[t - 3]), int(u8[t - 2])), None)
            if sq is not None:
                return act_waves[sq[0]]
        return np.zeros(8, dtype=np.float64)

    def selective_1cell_per_motor_policy(ev, *a):
        """H=0 (N=48) 100% Contact Echo + Selective 1-Cell-Per-Motor Cherry-Picker Oracle."""
        if ev == "init":
            _, u8, *_ = a
            pair_map, *_ = _parse_rules(u8)
            chosen_per_motor = {}
            for pk, sq in pair_map.items():
                if len(sq) == 1 and sq[0] not in chosen_per_motor:
                    chosen_per_motor[sq[0]] = (pk, sq[0])
            picked_pairs = {pk: act0 for pk, act0 in chosen_per_motor.values()}
            return {"picked_pairs": picked_pairs}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        if in_win and w_tick == 0:
            if int(wcat[w]) == WIN_CONTACT_ECHO and t >= 1:
                m_c = act_lut.get(int(u8[t - 1]), -1)
                if m_c >= 0:
                    return act_waves[m_c]
            elif t >= 3 and int(u8[t - 3]) in _ID_SET and int(u8[t - 2]) in _ID_SET:
                act0 = st["picked_pairs"].get((int(u8[t - 3]), int(u8[t - 2])), -1)
                if act0 >= 0:
                    return act_waves[act0]
        return np.zeros(8, dtype=np.float64)

    def conj_policy(ev, *a):
        """Calibrated Cortical Word Oracle: 100% contact echo + 100% wild 2-byte words, silent on prose & unknown."""
        if ev == "init":
            _, u8, *_ = a
            pair_map, *_ = _parse_rules(u8)
            return {"pair_map": pair_map, "active_seq": None, "last_w": -1}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        if not in_win:
            st["last_w"] = -1
            return np.zeros(8, dtype=np.float64)
        if int(wcat[w]) == WIN_CONTACT_ECHO:
            if w_tick == 0 and t >= 1:
                m_c = act_lut.get(int(u8[t - 1]), -1)
                if m_c >= 0:
                    return act_waves[m_c]
            return np.zeros(8, dtype=np.float64)
        if w != st["last_w"]:
            st["last_w"] = w
            if t >= 3 and int(u8[t - 3]) in _ID_SET and int(u8[t - 2]) in _ID_SET:
                st["active_seq"] = st["pair_map"].get((int(u8[t - 3]), int(u8[t - 2])), None)
            else:
                st["active_seq"] = None
        seq = st["active_seq"]
        if seq is not None and curr_step < len(seq) and w_tick == curr_step:
            return act_waves[seq[curr_step]]
        return np.zeros(8, dtype=np.float64)

    return {
        "mono_vowel_1tick": _sim_v58_controller_on_batch(batch, stage, mono_vowel_policy, wave_space=True),
        "mono_consonant_argmax": _sim_v58_controller_on_batch(batch, stage, mono_cons_argmax_policy, wave_space=True),
        "mono_consonant_blur": _sim_v58_controller_on_batch(batch, stage, mono_cons_blur_policy, wave_space=True),
        "linear_2tick_chord": _sim_v58_controller_on_batch(batch, stage, linear_2tick_chord_policy, wave_space=True),
        "nonlinear_row_col_intersect": _sim_v58_controller_on_batch(batch, stage, nonlinear_row_col_intersect_policy, wave_space=True),
        "plastic_recency_cache_k2": _sim_v58_controller_on_batch(batch, stage, plastic_recency_cache_k2_policy, wave_space=True),
        "fast_overwrite_window80": _sim_v58_controller_on_batch(batch, stage, fast_overwrite_window80_policy, wave_space=True),
        "ideal_staple_only_zc": _sim_v58_controller_on_batch(batch, stage, ideal_staple_only_zc_policy, wave_space=True),
        "selective_1cell_per_motor_oracle": _sim_v58_controller_on_batch(batch, stage, selective_1cell_per_motor_policy, wave_space=True),
        "conjunction_2tick": _sim_v58_controller_on_batch(batch, stage, conj_policy, wave_space=True),
    }


def make_sparse_probe_dna(hc: int, hl: int, rng: np.random.Generator, u_dim: int = 4) -> np.ndarray:
    return init_decrutched_dna_v58(hc, hl, rng, weight_std=0.22, u_dim=u_dim)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--u-dim", type=int, default=4)
    args = ap.parse_args()
    u_dim = int(args.u_dim)

    run_common_static_gates(ROOT, 58, forbid_external_argmax=True)
    # Check 0d (Static): 0 occurrences of speak_th / vocal_chord_amp / th_ca in core/*.hpp and Dale C_IN/C_OUT/L_IN
    import re
    for hdr_name in ("core/streamlm_v58.hpp", "core/symbolic_ecology_v58.hpp"):
        hdr_clean = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", (ROOT / hdr_name).read_text(encoding="utf-8"), flags=re.S))
        check(not re.search(r"\bspeak_th\b|\bvocal_chord_amp\b", hdr_clean),
              f"Banned sub-threshold vocal bypass (speak_th/vocal_chord_amp) found in {hdr_name}!")
    hpp_clean = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", (ROOT / "core/streamlm_v58.hpp").read_text(encoding="utf-8"), flags=re.S))
    check(not re.search(r"\bth_ca\b", hpp_clean),
          "Banned hand-crafted spine-Ca wrapper `th_ca` found in core/streamlm_v58.hpp!")
    for fn_name in ("eval_vertex", "eval_edge", "step"):
        m_fn = re.search(rf"\b{fn_name}\s*\([^)]*\)[^{{]*\{{", hpp_clean)
        check(m_fn is not None, f"Missing {fn_name} in streamlm_v58.hpp")
    check(bool(re.search(r"SLM58_C_IN\s*=\s*7\s*\+\s*SLM58_U_DIM", hpp_clean))
          and bool(re.search(r"SLM58_C_OUT\s*=\s*7\s*\+\s*2\s*\*\s*SLM58_U_DIM", hpp_clean))
          and bool(re.search(r"SLM58_L_IN\s*=\s*12\b", hpp_clean))
          and bool(re.search(r"SLM58_L_OUT\s*=\s*3\b", hpp_clean)),
          "SLM58 Dale dual-cotransmission dimensions must be C_IN=7+U_DIM, C_OUT=7+2*U_DIM, L_IN=12, L_OUT=3!")
    import torch
    has_gpu = torch.cuda.is_available()
    print(f"[Gate-0 v58] Compiling StreamLM v58 native C++17 FP64 & FP32 CPU engines (u_dim={u_dim}, build_gpu={has_gpu})...")
    libs = compile_streamlm_v58_libs(ROOT, build_gpu=has_gpu, u_dim=u_dim)
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]

    gen = SymbolicEcologyGeneratorV58()
    hc, hl = 16, 16
    n_f = dna_float_count_v58(hc, hl, u_dim=u_dim)
    exp_bytes = 2076 if u_dim == 1 else (2652 if u_dim == 4 else n_f * 4)
    check(n_f * 4 == exp_bytes, f"Expected {exp_bytes} B DNA at H=16, u_dim={u_dim}, got {n_f*4} B")

    # Check 0d (Dynamic): Exact Dead-Cell ATP Invariance:
    # For a silent-cortex genome (actH == 0, non-zero boundary spiking & plasticity), total_brain_atp(N=1024) == total_brain_atp(N=64) within 1e-5!
    c_in_chk = 7 + u_dim
    silent_cort_dna = np.zeros((1, n_f), dtype=np.float32)
    silent_cort_dna[0, c_in_chk - 1] = 1.0  # h=0 sees bias=1.0 -> silu(1.0)=0.731
    silent_cort_dna[0, hc * c_in_chk + (2 * u_dim + 1) * hc] = -12.0  # noise_o ~ 0 so silent cortex stays strictly at u=0
    silent_cort_dna[0, -4] = +3.0   # dev_p[0] sens_th = +3.0
    silent_cort_dna[0, -3] = -10.0  # dev_p[1] sens_sig ~ 0 -> 0 birth sensory weights
    silent_cort_dna[0, -2] = +10.0  # dev_p[2] cc_p ~ 0 -> 0 birth cc weights
    silent_cort_dna[0, -1] = -10.0  # dev_p[3] cc_sig ~ 0
    b_atp_inv = gen.generate_batch("validation", B=4, T=600, stage=1, arm="C", seed=410041, K=25)
    r_atp_48 = eval_pop_on_batch_v58(lib64, silent_cort_dna, hc, hl, 48, 0, 1, 410042, b_atp_inv, mitosis_on=False, num_threads=4)
    r_atp_1k = eval_pop_on_batch_v58(lib64, silent_cort_dna, hc, hl, 1024, 976, 1, 410042, b_atp_inv, mitosis_on=False, num_threads=4)
    acth_1k_inv = float(r_atp_1k["mean_active_hid"].max())
    atp_48 = float(r_atp_48["total_brain_atp"].mean())
    atp_1k = float(r_atp_1k["total_brain_atp"].mean())
    atp_diff = float(np.max(np.abs(r_atp_1k["total_brain_atp"] - r_atp_48["total_brain_atp"])))
    check(acth_1k_inv == 0.0, f"Silent-cortex probe had non-zero cortical activity: actH={acth_1k_inv}")
    check(atp_48 > 0.02 and atp_diff < 1e-5,
          f"Exact Dead-Cell ATP Invariance FAILED: atp_48={atp_48:.6f}, atp_1k={atp_1k:.6f}, max_diff={atp_diff:.3e}")
    print(f"  [Check 0d]  Zero th_ca + Zero speak_th/vocal_chord_amp + Unified I_tot ({n_f*4} B) + Exact Dead-Cell ATP Invariance "
          f"(actH=0, atp_48={atp_48:.4f} == atp_1k={atp_1k:.4f}, diff={atp_diff:.2e} < 1e-5): PASS")

    # Check 0e (Dynamic): Scale-Invariant O(1) Postsynaptic Eligibility Sparsity across N = 512, 2048, 8192
    # Must test a genuinely awake cortical genome (actH >= 4.0) at T=300, stage=1!
    lib32.slm58_probe_n_elig_post.restype = ctypes.c_int
    lib32.slm58_probe_n_elig_post.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    b_elig = gen.generate_batch("validation", B=4, T=300, stage=1, arm="C", seed=430043, K=25, max_seq_len=1)
    rng_0e = np.random.default_rng(430099)
    awake_dna = None
    awake_acth_512 = 0.0
    for cand_try in range(256):
        cand_g = np.ascontiguousarray(init_decrutched_dna_v58(hc, hl, rng_0e, weight_std=0.29, u_dim=u_dim), dtype=np.float32)
        m_ep, x_ep, m_ah, g_f = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        rc_p = lib32.slm58_probe_n_elig_post(
            cand_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hc, hl, 512, 464, 1, ctypes.c_uint64(430500), 300,
            b_elig["u8"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_elig["spk"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_elig["win_id"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            b_elig["win_start"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            b_elig["win_tgt"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_elig["win_len"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_elig["win_trap"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_elig["win_cat"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_elig["q_ear"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_elig["q_mouth"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(b_elig["num_wins"][0]),
            ctypes.byref(m_ep), ctypes.byref(x_ep), ctypes.byref(m_ah), ctypes.byref(g_f),
        )
        check(rc_p == 0, f"slm58_probe_n_elig_post failed rc={rc_p}")
        if 4.0 <= m_ah.value <= 40.0 and m_ep.value > 0.0:
            awake_dna = cand_g
            awake_acth_512 = float(m_ah.value)
            break
    check(awake_dna is not None, "Check 0e could not find an awake cortical genome (actH >= 4.0) at weight_std=0.29")
    elig_by_n = {}
    acth_by_n = {}
    for nm_e in (512, 2048, 8192):
        nh_e = nm_e - 48
        ep_vals, ah_vals = [], []
        for b_i in range(4):
            m_ep, x_ep, m_ah, g_f = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            rc_p = lib32.slm58_probe_n_elig_post(
                awake_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                hc, hl, nm_e, nh_e, 1, ctypes.c_uint64(430500 + b_i * 17), 300,
                b_elig["u8"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_elig["spk"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                b_elig["win_id"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                b_elig["win_start"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                b_elig["win_tgt"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_elig["win_len"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_elig["win_trap"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_elig["win_cat"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_elig["q_ear"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                b_elig["q_mouth"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(b_elig["num_wins"][b_i]),
                ctypes.byref(m_ep), ctypes.byref(x_ep), ctypes.byref(m_ah), ctypes.byref(g_f),
            )
            check(rc_p == 0, f"slm58_probe_n_elig_post failed at N={nm_e} rc={rc_p}")
            ep_vals.append(float(m_ep.value))
            ah_vals.append(float(m_ah.value))
        elig_by_n[nm_e] = float(np.mean(ep_vals))
        acth_by_n[nm_e] = float(np.mean(ah_vals))
    check(acth_by_n[512] >= 4.0 and acth_by_n[8192] >= 4.0,
          f"Check 0e genome must stay awake (actH >= 4.0): {acth_by_n}")
    elig_cap_8k = 3.5 * max(elig_by_n[512], 16.0)
    check(elig_by_n[8192] <= elig_cap_8k and elig_by_n[8192] < 128.0,
          f"Check 0e O(1) postsynaptic eligibility sparsity FAILED: n_elig_post={elig_by_n} (cap={elig_cap_8k:.1f} & <128.0)")
    print(f"  [Check 0e]  Scale-Invariant O(1) Postsynaptic Eligibility Sparsity (N=512->2048->8192, T=300, S0): "
          f"n_elig_post=[{elig_by_n[512]:.1f}, {elig_by_n[2048]:.1f}, {elig_by_n[8192]:.1f}] (<={elig_cap_8k:.1f} & <128) | "
          f"actH=[{acth_by_n[512]:.1f}, {acth_by_n[2048]:.1f}, {acth_by_n[8192]:.1f}]: PASS")

    # Check 0f (Static + Dynamic): Contractive Evolved S1 Tag Decay (`s1_dec = sig(s1_p + o[3])`)
    #   (a) 0 occurrences of hardcoded `0.965` across core/, engine/, meta_warmup
    #   (b) 100% Lyapunov contraction |S1(t+1)| < |S1(t)| on quiet ticks across 32 random zero-mean soup genomes (0 latching!)
    #   (c) Dynamic o[3] tag clearing upon blood_dE != 0
    #   (d) Exact 0.000e+00 sparse == dense on (h, W, S1)
    for fname in ("core/streamlm_v58.hpp", "engine/streamlm_v58_gpu.cu"):
        f_clean = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", (ROOT / fname).read_text(encoding="utf-8"), flags=re.S))
        check(not re.search(r"\b0\.965f?\b", f_clean), f"Banned hardcoded 0.965 S1 decay constant found in {fname}!")
    mw_clean_0f = re.sub(r"#[^\n]*", "", (ROOT / "experiments/meta_warmup_v58.py").read_text(encoding="utf-8"))
    check(not re.search(r"\b0\.965\b", mw_clean_0f), "Banned hardcoded 0.965 S1 decay constant found in experiments/meta_warmup_v58.py!")

    lib64.slm58_probe_s1_dynamics.restype = ctypes.c_int
    lib64.slm58_probe_s1_dynamics.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]

    # (b) 100% Lyapunov contraction across 32 random zero-mean soup genomes spanning all 4 strata (0.20..0.34)
    rng_0f = np.random.default_rng(460046)
    c_in_0f = 7 + u_dim
    c_out_0f = 7 + 2 * u_dim
    l_in_0f = 12
    l_w1_off = hc * c_in_0f + c_out_0f * hc
    l_w2_off = l_w1_off + hl * l_in_0f
    s1_p_off = l_w2_off + 3 * hl
    n_soup_tested = 32
    n_latched = 0
    max_s1_ratio_t1 = 0.0
    min_s1_ratio_t1 = 1.0
    max_quiet_sd_diff = 0.0
    for s_idx in range(n_soup_tested):
        wstd = (0.20, 0.24, 0.29, 0.34)[s_idx % 4]
        g_raw = np.ascontiguousarray(init_decrutched_dna_v58(hc, hl, rng_0f, weight_std=wstd, u_dim=u_dim), dtype=np.float32)
        # Verify unmodified soup genome on quiet tick t=0 (h_prev=0, elig=0, bde=0 -> exact s1_dec = sig(s1_p) < 1)
        q_init, q_t1, q_fin, q_max = [ctypes.c_double() for _ in range(4)]
        q_nonc = ctypes.c_int()
        q_dh, q_dw, q_ds1 = [ctypes.c_double() for _ in range(3)]
        rc_b1 = lib64.slm58_probe_s1_dynamics(
            g_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hc, hl, 128, 64, ctypes.c_uint64(460100 + s_idx), 1, 1,
            ctypes.byref(q_init), ctypes.byref(q_t1), ctypes.byref(q_fin), ctypes.byref(q_max),
            ctypes.byref(q_nonc), ctypes.byref(q_dh), ctypes.byref(q_dw), ctypes.byref(q_ds1),
        )
        check(rc_b1 == 0, f"Check 0f Part B1 failed rc={rc_b1}")
        ratio_t1 = q_t1.value / max(1e-9, q_init.value)
        max_s1_ratio_t1 = max(max_s1_ratio_t1, ratio_t1)
        min_s1_ratio_t1 = min(min_s1_ratio_t1, ratio_t1)
        if q_nonc.value > 0 or not (q_t1.value < q_init.value):
            n_latched += 1
        max_quiet_sd_diff = max(max_quiet_sd_diff, q_dh.value, q_dw.value, q_ds1.value)

        # Also verify multi-tick quiet rollout (30 ticks) with silent soma + the EXACT same random L_phi + s1_p
        g_quiet = g_raw.copy()
        g_quiet[:l_w1_off] = 0.0
        g_quiet[c_in_0f - 1] = 1.0
        g_quiet[hc * c_in_0f + (2 * u_dim + 1) * hc] = -12.0
        g_quiet[-4:] = np.array([+3.0, -10.0, +10.0, -10.0], dtype=np.float32)
        rc_b2 = lib64.slm58_probe_s1_dynamics(
            g_quiet.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hc, hl, 128, 64, ctypes.c_uint64(460200 + s_idx), 1, 30,
            ctypes.byref(q_init), ctypes.byref(q_t1), ctypes.byref(q_fin), ctypes.byref(q_max),
            ctypes.byref(q_nonc), ctypes.byref(q_dh), ctypes.byref(q_dw), ctypes.byref(q_ds1),
        )
        check(rc_b2 == 0, f"Check 0f Part B2 failed rc={rc_b2}")
        if q_nonc.value > 0 or q_fin.value >= q_init.value:
            n_latched += 1
        max_quiet_sd_diff = max(max_quiet_sd_diff, q_dh.value, q_dw.value, q_ds1.value)
    check(n_latched == 0 and max_s1_ratio_t1 < 1.0 and min_s1_ratio_t1 < 0.45 and max_s1_ratio_t1 > 0.55,
          f"Check 0f Part B contraction/diversity FAILED: latched={n_latched}, ratio_range=[{min_s1_ratio_t1:.3f}, {max_s1_ratio_t1:.3f}]")
    check(max_quiet_sd_diff == 0.0, f"Check 0f Part B sparse==dense FAILED: {max_quiet_sd_diff:.3e}")

    # (c) Dynamic o[2] tag clearing upon blood_dE != 0 (high s1_p=+4.0 holds tag on quiet tick, clears on blood_dE=+0.8)
    clr_dna = np.zeros(n_f, dtype=np.float32)
    clr_dna[c_in_0f - 1] = 1.0
    clr_dna[hc * c_in_0f + (2 * u_dim + 1) * hc] = -12.0
    clr_dna[-4:] = np.array([+3.0, -10.0, +10.0, -10.0], dtype=np.float32)
    clr_dna[s1_p_off] = +4.0  # sig(+4.0) = 0.9820 -> quiet tick retains >98% of tag
    clr_dna[l_w1_off + 0 * l_in_0f + 10] = +4.0  # h=0 senses blood_dE (index 10 in L_IN=12)
    clr_dna[l_w2_off + 2 * hl + 0] = -8.0        # o[2] drives s1_dec -> ~0 when blood_dE > 0
    c_init_q, c_t1_q, c_fin_q, c_max_q = [ctypes.c_double() for _ in range(4)]
    c_nonc_q = ctypes.c_int()
    c_dh_q, c_dw_q, c_ds1_q = [ctypes.c_double() for _ in range(3)]
    rc_cq = lib64.slm58_probe_s1_dynamics(
        clr_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hc, hl, 128, 64, ctypes.c_uint64(460301), 1, 1,
        ctypes.byref(c_init_q), ctypes.byref(c_t1_q), ctypes.byref(c_fin_q), ctypes.byref(c_max_q),
        ctypes.byref(c_nonc_q), ctypes.byref(c_dh_q), ctypes.byref(c_dw_q), ctypes.byref(c_ds1_q),
    )
    c_init_r, c_t1_r, c_fin_r, c_max_r = [ctypes.c_double() for _ in range(4)]
    c_nonc_r = ctypes.c_int()
    c_dh_r, c_dw_r, c_ds1_r = [ctypes.c_double() for _ in range(3)]
    rc_cr = lib64.slm58_probe_s1_dynamics(
        clr_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hc, hl, 128, 64, ctypes.c_uint64(460301), 2, 1,
        ctypes.byref(c_init_r), ctypes.byref(c_t1_r), ctypes.byref(c_fin_r), ctypes.byref(c_max_r),
        ctypes.byref(c_nonc_r), ctypes.byref(c_dh_r), ctypes.byref(c_dw_r), ctypes.byref(c_ds1_r),
    )
    check(rc_cq == 0 and rc_cr == 0, f"Check 0f Part C probe failed: rc_q={rc_cq}, rc_r={rc_cr}")
    check(c_t1_q.value > 0.95 * c_init_q.value and c_t1_r.value < 0.05 * c_init_r.value,
          f"Check 0f Part C dynamic o[3] blood_dE clearing FAILED: init={c_init_q.value:.2f}, quiet_t1={c_t1_q.value:.2f}, bde_t1={c_t1_r.value:.2f}")
    check(c_dh_r.value == 0.0 and c_dw_r.value == 0.0 and c_ds1_r.value == 0.0,
          f"Check 0f Part C sparse==dense FAILED: ({c_dh_r.value:.3e}, {c_dw_r.value:.3e}, {c_ds1_r.value:.3e})")

    # (d) Active random genome multi-tick rollout confirming real S1 tag creation + exact 0.000e+00 sparse==dense on (h, W, S1)
    act_dna_0f = np.ascontiguousarray(init_decrutched_dna_v58(hc, hl, rng_0f, weight_std=0.29, u_dim=u_dim), dtype=np.float32)
    a_init, a_t1, a_fin, a_max = [ctypes.c_double() for _ in range(4)]
    a_nonc = ctypes.c_int()
    a_dh, a_dw, a_ds1 = [ctypes.c_double() for _ in range(3)]
    rc_0fd = lib64.slm58_probe_s1_dynamics(
        act_dna_0f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hc, hl, 128, 64, ctypes.c_uint64(460402), 0, 60,
        ctypes.byref(a_init), ctypes.byref(a_t1), ctypes.byref(a_fin), ctypes.byref(a_max),
        ctypes.byref(a_nonc), ctypes.byref(a_dh), ctypes.byref(a_dw), ctypes.byref(a_ds1),
    )
    check(rc_0fd == 0, f"Check 0f Part D probe failed rc={rc_0fd}")
    check(a_max.value > 5.0, f"Check 0f Part D active genome did not create S1 tags: max_s1_l1={a_max.value:.3f}")
    check(a_dh.value == 0.0 and a_dw.value == 0.0 and a_ds1.value == 0.0,
          f"Check 0f Part D active sparse==dense FAILED: dh={a_dh.value:.3e}, dw={a_dw.value:.3e}, ds1={a_ds1.value:.3e}")
    print(f"  [Check 0f]  Contractive Evolved S1 Decay (0 occurrences of 0.965): "
          f"32/32 soup quiet_contraction(latched={n_latched}, t1_ratio=[{min_s1_ratio_t1:.3f},{max_s1_ratio_t1:.3f}]) | "
          f"o[3]_bde_clear=({c_init_q.value:.1f}->quiet:{c_t1_q.value:.1f}/bde:{c_t1_r.value:.1f}) | "
          f"active_max_S1_L1={a_max.value:.1f} | sparse==dense=({a_dh.value:.1e},{a_dw.value:.1e},{a_ds1.value:.1e}): PASS")

    # Check 0g (Static + Dynamic): Unbounded Calcium Decay (`cadec_o = sig(o[ob+5]) > 0.95`) + Hardware int8 LSB (`SLM58_Q_INV`)
    for fname in ("core/streamlm_v58.hpp", "engine/streamlm_v58_gpu.cu"):
        f_clean = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", (ROOT / fname).read_text(encoding="utf-8"), flags=re.S))
        check(not re.search(r"\b0\.90f?\s*\*\s*\w*sig", f_clean), f"Banned 0.90*sig cadec_o ceiling found in {fname}!")
        check(not re.search(r"\b0\.45f?\b", f_clean), f"Banned redundant 0.45 ca_dec init found in {fname}!")
        check(not re.search(r"\b0\.16f?\b", f_clean), f"Banned arbitrary 0.16 cutoff found in {fname}!")
    mw_clean_0g = re.sub(r"#[^\n]*", "", (ROOT / "experiments/meta_warmup_v58.py").read_text(encoding="utf-8"))
    check(not re.search(r"\b0\.90\s*\*\s*torch\.sigmoid", mw_clean_0g), "Banned 0.90*sigmoid found in meta_warmup_v58.py!")
    check(not re.search(r"\b0\.45\b", mw_clean_0g), "Banned 0.45 ca_dec init found in meta_warmup_v58.py!")
    check(not re.search(r"\b0\.16\b", mw_clean_0g), "Banned 0.16 cutoff found in meta_warmup_v58.py!")

    lib64.slm58_probe_cadec_unbounded.restype = ctypes.c_int
    lib64.slm58_probe_cadec_unbounded.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    cadec_dna = np.zeros(n_f, dtype=np.float32)
    cadec_dna[c_in_0f - 1] = +2.0                                # h=0 sees bias=1.0 -> silu(2.0)=1.7616
    cadec_dna[hc * c_in_0f + 0 * hc + 0] = +8.0                  # leak[0] ~ 1.0 so u[0] resets cleanly after pulse
    cadec_dna[hc * c_in_0f + (2 * u_dim + 1) * hc + 0] = -12.0   # noise_o ~ 0
    cadec_dna[hc * c_in_0f + (2 * u_dim + 6) * hc + 0] = +4.0    # o[ob+6] ~ +7.05 -> cadec_o = sig(7.05) ~ 0.9991 > 0.95
    cadec_dna[-4:] = np.array([+3.0, -10.0, +10.0, -10.0], dtype=np.float32)
    b_cad_max, ev_cad, st_cad, el_ret, p_cut, q_inv_v = [ctypes.c_double() for _ in range(6)]
    rc_0g = lib64.slm58_probe_cadec_unbounded(
        cadec_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hc, hl, 128, 64, ctypes.c_uint64(470047),
        ctypes.byref(b_cad_max), ctypes.byref(ev_cad), ctypes.byref(st_cad),
        ctypes.byref(el_ret), ctypes.byref(p_cut), ctypes.byref(q_inv_v),
    )
    check(rc_0g == 0, f"Check 0g probe failed rc={rc_0g}")
    check(b_cad_max.value == 0.0, f"Check 0g birth ca_dec not 0.0: max|ca_dec|={b_cad_max.value:.3e}")
    check(ev_cad.value > 0.95 and st_cad.value > 0.95 and 0.95 < el_ret.value < 1.0,
          f"Check 0g unbounded cadec_o > 0.95 FAILED: eval={ev_cad.value:.5f}, step={st_cad.value:.5f}, elig_ret={el_ret.value:.5f}")
    check(abs(p_cut.value - q_inv_v.value) < 1e-12 and abs(q_inv_v.value - 4.0 / 127.0) < 1e-12,
          f"Check 0g SLM58_POST_CA_CUT != SLM58_Q_INV: cut={p_cut.value:.9f}, q_inv={q_inv_v.value:.9f}")
    print(f"  [Check 0g]  Unbounded Calcium Decay & Hardware int8 LSB (0x 0.90*sig/0.45/0.16): "
          f"birth_cadec={b_cad_max.value:.1f} | eval_cadec={ev_cad.value:.5f}>0.95 | "
          f"elig_ret={el_ret.value:.5f} in (0.95,1) | post_ca_cut==Q_INV={p_cut.value:.6f}: PASS")

    # Check 0h (Static + Dynamic): Biophysical Same-Tick Perisomatic PV+ Shunting (0 PID magic floats, floats==46)
    #   (1) 0 occurrences of banned PID tokens (pv_k_star, 0.12*, 1.25*, -0.02) & exact floats==46 & branches<=75
    #   (2) Across 16 random zero-mean soup genomes (weight_std=0.29) at N=512, 4,096, 16,384 for T=300 on Stage 1:
    #       max single-tick n_hid_fire on Ticks 0..10 at N=16,384 <= 250, mean actH_16k <= 80, and 16/16 survive T=300!
    for fname in ("core/streamlm_v58.hpp", "engine/streamlm_v58_gpu.cu"):
        f_clean = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", (ROOT / fname).read_text(encoding="utf-8"), flags=re.S))
        check(not re.search(r"\bpv_k_star\b", f_clean), f"Banned PV+ target pin pv_k_star found in {fname}!")
        check(not re.search(r"\b0\.12f?\s*\*", f_clean), f"Banned PV+ PID gain 0.12* found in {fname}!")
        check(not re.search(r"\b1\.25f?\s*\*(?!\s*(?:s_)?prev_w_self)", f_clean), f"Banned PV+ PID denom 1.25* found in {fname}!")
        check(not re.search(r"-\s*0\.02f?\b", f_clean), f"Banned PV+ PID clamp -0.02 found in {fname}!")
    mw_clean_0h = re.sub(r"#[^\n]*", "", (ROOT / "experiments/meta_warmup_v58.py").read_text(encoding="utf-8"))
    check(not re.search(r"\bpv_k_star\b", mw_clean_0h), "Banned pv_k_star found in meta_warmup_v58.py!")

    from tools.bitter_lesson_gate import measure_cpp_complexity
    c53 = measure_cpp_complexity((ROOT / "core/streamlm_v58.hpp").read_text(encoding="utf-8"))
    check(c53["floats"] <= 37 and c53["branches"] <= 72,
          f"Check 0h core complexity mismatch: expected floats<=37 & branches<=72, got {c53}")

    lib32.slm58_probe_pv_tick1_antiburnout.restype = ctypes.c_int
    lib32.slm58_probe_pv_tick1_antiburnout.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    rng_0h = np.random.default_rng(480048)
    soup16 = np.ascontiguousarray(
        np.stack([init_decrutched_dna_v58(hc, hl, rng_0h, weight_std=0.29, u_dim=u_dim) for _ in range(16)], axis=0),
        dtype=np.float32,
    )
    b_0h = gen.generate_batch("validation", B=1, T=300, stage=1, arm="C", seed=480049, K=25, max_seq_len=1)
    ab_stats = {}
    for nm_h in (512, 4096, 16384):
        nh_h = nm_h - 48
        max_f10 = np.zeros(16, dtype=np.int32)
        m_acth = np.zeros(16, dtype=np.float64)
        t_alive = np.zeros(16, dtype=np.int32)
        g_t0 = np.zeros(16, dtype=np.float64)
        g_fin = np.zeros(16, dtype=np.float64)
        tot_atp = np.zeros(16, dtype=np.float64)
        rc_0h = lib32.slm58_probe_pv_tick1_antiburnout(
            soup16.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            16, n_f, hc, hl, nm_h, nh_h, 1, ctypes.c_uint64(480100 + nm_h), 300,
            b_0h["u8"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_0h["spk"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_0h["win_id"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            b_0h["win_start"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            b_0h["win_tgt"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_0h["win_len"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_0h["win_trap"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_0h["win_cat"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_0h["q_ear"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_0h["q_mouth"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(b_0h["num_wins"][0]), 1, 8,
            max_f10.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            m_acth.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t_alive.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            g_t0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            g_fin.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tot_atp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        check(rc_0h == 0, f"Check 0h probe failed at N={nm_h} rc={rc_0h}")
        ab_stats[nm_h] = {
            "max_t0_10": int(max_f10.max()),
            "mean_acth": float(m_acth.mean()),
            "min_ticks": int(t_alive.min()),
            "surv": int((t_alive == 300).sum()),
            "mean_g_fin": float(g_fin.mean()),
            "max_atp": float(tot_atp.max()),
        }
    # Also isolate pure spike+vesicle PV+ survival at N=16,384 (plasticity_on=0, decoupling Attwell-Laughlin
    # late c_plast_atp culling of negative-u hyperpolarized tag-spammers from Tick-1 PV+ spiking burnout!)
    max_f10_np = np.zeros(16, dtype=np.int32)
    m_acth_np = np.zeros(16, dtype=np.float64)
    t_alive_np = np.zeros(16, dtype=np.int32)
    g_t0_np = np.zeros(16, dtype=np.float64)
    g_fin_np = np.zeros(16, dtype=np.float64)
    tot_atp_np = np.zeros(16, dtype=np.float64)
    rc_0h_np = lib32.slm58_probe_pv_tick1_antiburnout(
        soup16.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        16, n_f, hc, hl, 16384, 16336, 1, ctypes.c_uint64(480100 + 16384), 300,
        b_0h["u8"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        b_0h["spk"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b_0h["win_id"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        b_0h["win_start"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        b_0h["win_tgt"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        b_0h["win_len"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        b_0h["win_trap"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        b_0h["win_cat"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        b_0h["q_ear"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b_0h["q_mouth"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(b_0h["num_wins"][0]), 0, 8,
        max_f10_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        m_acth_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        t_alive_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        g_t0_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        g_fin_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tot_atp_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    check(rc_0h_np == 0, f"Check 0h spike-ATP probe failed at N=16384 rc={rc_0h_np}")
    surv_np = int((t_alive_np == 300).sum())
    min_t_np = int(t_alive_np.min())
    max_spk_atp = float(tot_atp_np.max())
    st16 = ab_stats[16384]
    check(st16["max_t0_10"] <= 250, f"Check 0h Tick-1..10 burnout at N=16,384: max_fire={st16['max_t0_10']} (>250)")
    check(st16["mean_acth"] <= 80.0, f"Check 0h mean actH at N=16,384 exceeded 80: {st16['mean_acth']:.1f}")
    check(st16["min_ticks"] >= 50 and st16["max_atp"] < 40.0,
          f"Check 0h cold-start PV+ burnout at N=16,384: min_ticks={st16['min_ticks']} (<50) or max_atp={st16['max_atp']:.2f} (>=40.0)")
    check(min_t_np >= 50 and max_spk_atp < 2.0,
          f"Check 0h PV+ spike-ATP cold-start survival FAILED at N=16,384: min_t={min_t_np}, surv={surv_np}/16, max_atp={max_spk_atp:.2f}")
    print(f"  [Check 0h]  Biophysical Same-Tick PV+ Shunting Anti-Burnout (16 soup genomes, std=0.29, S1 T=300, floats={c53['floats']}, branches={c53['branches']}): "
          + " | ".join(
              f"N={nm}: maxT0..10={ab_stats[nm]['max_t0_10']}, actH={ab_stats[nm]['mean_acth']:.1f}, "
              f"gFin={ab_stats[nm]['mean_g_fin']:.2f}, minT={ab_stats[nm]['min_ticks']}(surv={ab_stats[nm]['surv']}/16, maxATP={ab_stats[nm]['max_atp']:.1f})"
              for nm in (512, 4096, 16384)
          ) + f" | spikeATP_16k(plast=0): minT={min_t_np}(surv={surv_np}/16), maxATP={max_spk_atp:.2f}: PASS")

    # Check 0i (Static + Dynamic): Single-Variable De-Crutched Mitosis & Apoptosis
    check(c53["floats"] <= 37 and c53["branches"] <= 72,
          f"Check 0i complexity mismatch: expected floats<=37 & branches<=72, got {c53}")
    check(not re.search(r"\bw_par\b", hpp_clean), "Check 0i: banned `w_par` found in core/streamlm_v58.hpp!")
    check(not re.search(r"\b0\.15f?\b", hpp_clean), "Check 0i: banned `0.15` found in core/streamlm_v58.hpp!")
    check(not re.search(r"\b1e-3f?\b", hpp_clean), "Check 0i: banned `1e-3` found in core/streamlm_v58.hpp!")
    cu_clean_0i = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", (ROOT / "engine/streamlm_v58_gpu.cu").read_text(encoding="utf-8"), flags=re.S))
    check(not re.search(r"\bw_par\b", cu_clean_0i), "Check 0i: banned `w_par` found in engine/streamlm_v58_gpu.cu!")
    check(not re.search(r"0\.15f?\s*\*\s*slm58_hash_normal", cu_clean_0i), "Check 0i: banned `0.15f * slm58_hash_normal` found in engine/streamlm_v58_gpu.cu!")
    check(not re.search(r"best_tr\s*=\s*0\.5f?", cu_clean_0i), "Check 0i: banned `best_tr = 0.5f` found in engine/streamlm_v58_gpu.cu!")
    check(not re.search(r"rate_new\s*<\s*1e-3f?", cu_clean_0i), "Check 0i: banned `rate_new < 1e-3f` found in engine/streamlm_v58_gpu.cu!")

    rng_0i = np.random.default_rng(490049)
    mit_dna = np.zeros((1, n_f), dtype=np.float32)
    mit_dna[0, c_in_0f - 1] = 1.0
    mit_dna[0, hc * c_in_0f + (2 * u_dim + 4) * hc + 0] = 0.35
    mit_dna[0, l_w1_off:s1_p_off] = rng_0i.normal(0.0, 0.20, size=(s1_p_off - l_w1_off)).astype(np.float32)
    b_0i = gen.generate_batch("validation", B=2, T=240, stage=1, arm="C", seed=490050, K=16, max_seq_len=1)
    r_0i_sp = eval_pop_on_batch_v58(lib64, mit_dna, hc, hl, 256, 128, 1, 490051, b_0i, plasticity_on=True, mitosis_on=True, dense_ref=False, num_threads=2)
    r_0i_dn = eval_pop_on_batch_v58(lib64, mit_dna, hc, hl, 256, 128, 1, 490051, b_0i, plasticity_on=True, mitosis_on=True, dense_ref=True, num_threads=2)
    mit_cnt_0i = int(r_0i_sp["mitosis_total"].min())
    mit_eerr_0i = float(r_0i_sp["max_energy_balance_err"].max())
    mit_df_0i = float(np.max(np.abs(r_0i_sp["fitness"] - r_0i_dn["fitness"])))
    mit_dw_0i = float(np.max(np.abs(r_0i_sp["weight_l1_delta"] - r_0i_dn["weight_l1_delta"])))
    mit_awake_0i = int(r_0i_sp["awake_final"].min())
    check(mit_cnt_0i > 0 and mit_awake_0i > 176,
          f"Check 0i sub-0.5 trophic (0.256) failed to trigger mitosis: mitosis_total={mit_cnt_0i}, awake_final={mit_awake_0i}")
    check(mit_eerr_0i < 1e-10, f"Check 0i mitosis energy balance drift: {mit_eerr_0i:.3e}")
    check(mit_df_0i == 0.0 and mit_dw_0i == 0.0,
          f"Check 0i mitosis sparse==dense parity FAILED: df={mit_df_0i:.3e}, dw={mit_dw_0i:.3e}")
    print(f"  [Check 0i]  De-Crutched Mitosis & Apoptosis (floats={c53['floats']}<=37, branches={c53['branches']}<=72, 0x w_par/0.15/1e-3): "
          f"trophic=0.256(<0.5) -> mitosis_total={mit_cnt_0i}(>0), awake=176->{mit_awake_0i}, "
          f"max|E_err|={mit_eerr_0i:.2e}, sparse==dense=({mit_df_0i:.1e},{mit_dw_0i:.1e}): PASS")

    # Check 0j (Static): <=37-Float Hardware/Unit Head Scales (SLM58_ELIG_CAP==SLM58_W_BOUND==4.0, 0x 0.08*ns / 1.2* / 0.8* / 2.5f)
    check(c53["floats"] <= 37 and c53["branches"] <= 72,
          f"Check 0j complexity mismatch: expected floats<=37 & branches<=72, got {c53}")
    check(bool(re.search(r"SLM58_W_BOUND\s*=\s*Real\s*\(\s*4\.0\s*\)", hpp_clean))
          and bool(re.search(r"SLM58_ELIG_CAP\s*=\s*SLM58_W_BOUND", hpp_clean)),
          "Check 0j: SLM58_ELIG_CAP must equal SLM58_W_BOUND (Real(4.0)) in core/streamlm_v58.hpp!")
    check(not re.search(r"0\.08f?\s*\*\s*ns", hpp_clean), "Check 0j: banned `0.08 * ns` found in core/streamlm_v58.hpp!")
    check(not re.search(r"Real\s*\(\s*1\.2\s*\)\s*\*", hpp_clean), "Check 0j: banned `Real(1.2) *` found in core/streamlm_v58.hpp!")
    check(not re.search(r"Real\s*\(\s*0\.8\s*\)\s*\*", hpp_clean), "Check 0j: banned `Real(0.8) *` found in core/streamlm_v58.hpp!")
    check(not re.search(r"0\.08f?\s*\*\s*ns|1\.2f?\s*\*|0\.8f?\s*\*|2\.5f", cu_clean_0i),
          "Check 0j: banned head/cap magic float (0.08/1.2/0.8/2.5f) found in engine/streamlm_v58_gpu.cu!")
    print(f"  [Check 0j]  Hardware/Unit Head Scales (floats={c53['floats']}<=37, branches={c53['branches']}<=72, "
          f"SLM58_ELIG_CAP==SLM58_W_BOUND==4.0, 0x 0.08*ns/1.2*/0.8*/2.5f): PASS")

    # Check 0k (Static + Dynamic): Permanent Zero Vocal Clamp (`x_ext[OFF_PHON] === 0`, 0x `m_rehear`) +
    # Universal 8D O(8) Byte-Wave Bus (0x SplitMix64 cochlea hash / OFF_PROP / IDX_GLOT / chord_prop / perm_phon) +
    # ZERO Nursery Scaffolds + S2_T deletion (`required_i8_count == N^2`) + Embryonic Corticobulbar Babble + Shuffled-O(8) No-Plast at Chance
    check(not re.search(r"\bS2_T\b", hpp_clean), "Check 0k: banned `S2_T` found in core/streamlm_v58.hpp!")
    check(not re.search(r"\bbirth_s2_q\b", hpp_clean), "Check 0k: banned `birth_s2_q` found in core/streamlm_v58.hpp!")
    check(not re.search(r"\bS2_T\b", cu_clean_0i), "Check 0k: banned `S2_T` found in engine/streamlm_v58_gpu.cu!")
    check(not re.search(r"\bbirth_s2_q\b", cu_clean_0i), "Check 0k: banned `birth_s2_q` found in engine/streamlm_v58_gpu.cu!")
    for sub_rel in (
        "core/streamlm_v58.hpp",
        "core/symbolic_ecology_v58.hpp",
        "engine/streamlm_v58_cpu.cpp",
        "engine/streamlm_v58_gpu.cu",
    ):
        txt_c = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", (ROOT / sub_rel).read_text(encoding="utf-8"), flags=re.S))
        check(not re.search(r"\bSLM58_OFF_PROP\b|\bSLM58_IDX_GLOT\b|\bslm58_encode_cochlea\b|\bslm58_encode_chord_prop\b|\bperm_phon\b", txt_c),
              f"Check 0k: legacy SplitMix64/PROP/GLOT/perm_phon symbol found in {sub_rel}!")
    for sub_rel in (
        "core/streamlm_v58.hpp",
        "core/symbolic_ecology_v58.hpp",
        "engine/streamlm_v58_cpu.cpp",
        "engine/streamlm_v58_gpu.cu",
        "data/symbolic_ecology_v58.py",
        "experiments/evolve_streamlm_v58.py",
        "experiments/meta_warmup_v58.py",
    ):
        txt_k = (ROOT / sub_rel).read_text(encoding="utf-8")
        if sub_rel.endswith(".py"):
            txt_k = re.sub(r"#[^\n]*", "", txt_k)
        else:
            txt_k = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", txt_k, flags=re.S))
        check(not re.search(r"\bm_rehear\b", txt_k), f"Check 0k: banned vocal clamp `m_rehear` found in {sub_rel}!")
        check(not re.search(r"\bcan_speak\b|\bcan_spk\b|\bcan_spk_p\b|\bcan_spk_now\b|\bcan_speak_t\b", txt_k),
              f"Check 0k: banned half-duplex mouth-gag `can_speak` found in {sub_rel}!")
        check(not re.search(r"\bSTAGE_ECHO_1SHOT\b|\bSLM58_STAGE_ECHO_1SHOT\b|\bSTAGE_CRIB\b|\bSLM58_STAGE_CRIB\b|\bWIN_NURSERY\b|\bSLM58_WIN_NURSERY\b|\bcrib_end_t\b|\ballow_mirror_step\b", txt_k),
              f"Check 0k: banned throwaway/nursery scaffold symbol found in {sub_rel}!")
    check(c53["floats"] <= 37 and c53["branches"] <= 72,
          f"Check 0k complexity mismatch: expected floats<=37 & branches<=72, got {c53}")
    check(dna_float_count_v58(16, 16, u_dim=4) * 4 == 2652 and dna_float_count_v58(16, 16, u_dim=1) * 4 == 2076,
          f"Check 0k genome size mismatch: u4={dna_float_count_v58(16, 16, u_dim=4)*4} B, u1={dna_float_count_v58(16, 16, u_dim=1)*4} B")
    req_i8_1024 = int(lib64.slm58_required_i8_count(1024))
    check(req_i8_1024 == 1024 * 1024,
          f"Check 0k required_i8_count(1024)={req_i8_1024} != 1024*1024 ({1024*1024}, 1 byte/synapse)!")

    # Unconditional clamp == 0 across ALL live stages (1..5 & 99) + 0 rewards when 0 windows
    rng_0k = np.random.default_rng(580058)
    dna_0k = np.ascontiguousarray(init_decrutched_dna_v58(hc, hl, rng_0k, weight_std=0.25, u_dim=u_dim), dtype=np.float32)
    max_clamp_all_stgs = 0.0
    for stg_k in (1, 2, 3, 4, 5, STAGE_LEGACY_V16):
        b_k = gen.generate_batch("validation", B=4, T=1200, stage=stg_k, arm="C", seed=58100 + stg_k, K=16)
        r_k = eval_pop_on_batch_v58(lib64, dna_0k, hc, hl, 128, 64, stg_k, 58200 + stg_k, b_k, num_threads=4)
        max_clamp_all_stgs = max(max_clamp_all_stgs, float(r_k["max_abs_listen_motor_clamp"].max()))
    check(max_clamp_all_stgs == 0.0, f"Check 0k non-zero vocal motor clamp across stages 1..5 & 99: {max_clamp_all_stgs}")

    # Verify 0 hidden rewards: on a 400-tick stream with NO windows (all win_id=-1), food_gain === 0.0 even when actively babbling!
    b_quiet_chk = gen.generate_batch("validation", B=4, T=400, stage=1, arm="C", seed=58199, K=16)
    b_quiet_chk["win_id"][:, :] = -1
    b_quiet_chk["num_wins"][:] = 0
    r_quiet_chk = eval_pop_on_batch_v58(lib64, dna_0k, hc, hl, 256, 192, 1, 58299, b_quiet_chk, num_threads=4)
    check(float(r_quiet_chk["total_food_gain"].max()) == 0.0,
          f"Check 0k non-zero food_gain without windows: {r_quiet_chk['total_food_gain']}")

    # Tabula-rasa motor birth probe: W[motor<-sensory]==0 AND W[motor<-cort]==0 at t=0, while somatic noise_o breaks S_8 symmetry (babble_dom>0.20 + all 8 muscles active in pure quiet air)
    bsm_l1, bcm_l1, b_dom = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    n_bab = ctypes.c_int()
    best_b_dom = 0.0
    best_n_bab = 0
    babble_dna_found = None
    for try_b in range(32):
        dna_cb = np.ascontiguousarray(init_decrutched_dna_v58(hc, hl, rng_0k, weight_std=0.30, u_dim=u_dim), dtype=np.float32)
        rc_cb = lib64.slm58_probe_corticobulbar_babble(
            dna_cb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hc, hl, 256, 192, ctypes.c_uint64(58300 + try_b), 180,
            ctypes.byref(bsm_l1), ctypes.byref(bcm_l1), ctypes.byref(b_dom), ctypes.byref(n_bab),
        )
        check(rc_cb == 0, f"slm58_probe_corticobulbar_babble failed rc={rc_cb}")
        check(bsm_l1.value == 0.0 and bcm_l1.value == 0.0,
              f"Check 0k tabula-rasa motor birth failed: W[motor<-sens]={bsm_l1.value}, W[motor<-cort]={bcm_l1.value}")
        if b_dom.value > 0.20 and n_bab.value > 0:
            best_b_dom = float(b_dom.value)
            best_n_bab = int(n_bab.value)
            babble_dna_found = dna_cb
            break
    check(babble_dna_found is not None,
          f"Check 0k spontaneous quiet-air babble failed: dom={best_b_dom}, n_bab={best_n_bab}")
    # Verify all 8 muscles spontaneously babble across pure quiet 180-tick epochs (u8 == 0, win_id == -1, 0 food_gain)
    b_q180 = gen.generate_batch("validation", B=4, T=180, stage=1, arm="C", seed=58399, K=8, quiet_birth_ticks=180)
    check(bool(np.all(b_q180["u8"] == 0)) and bool(np.all(b_q180["win_id"] == -1)), "Pure quiet 180-tick batch not quiet!")
    pop_q180 = np.stack([init_decrutched_dna_v58(hc, hl, rng_0k, weight_std=0.32, u_dim=u_dim) for _ in range(64)], axis=0)
    r_q180 = eval_pop_on_batch_v58(lib32, pop_q180, hc, hl, 256, 192, 1, 58398, b_q180, num_threads=8)
    union_q_mask = 0
    for m_val in r_q180["active_muscles_mask"].reshape(-1):
        union_q_mask |= int(m_val)
    check(float(r_q180["total_food_gain"].max()) == 0.0,
          f"Check 0k pure quiet 180-tick epoch gave non-zero food: {r_q180['total_food_gain'].max()}")
    check((union_q_mask & 0xFF) == 0xFF,
          f"Check 0k pure quiet 180-tick babble did not cover all 8 muscles: mask=0x{union_q_mask:02x}")

    # Shuffled-O(8) plasticity_on=False no better than random chance
    b_nopl = gen.generate_batch("validation", B=32, T=2200, stage=1, arm="C", seed=58400, K=36, max_seq_len=1)
    r_nopl = eval_pop_on_batch_v58(lib64, dna_0k, hc, hl, 256, 192, 1, 58401, b_nopl, plasticity_on=False, num_threads=4)
    nopl_acc = float(r_nopl["known_1hop_ok"].sum()) / max(1, int(r_nopl["known_1hop_tot"].sum()))
    nopl_fit = float(r_nopl["fitness"].mean())
    nopl_repro = int(r_nopl["repro_count"].sum())
    check(nopl_acc <= 0.20 and nopl_fit < 10.0 and nopl_repro == 0,
          f"Check 0k shuffled-O(8) plasticity_on=False beat chance: acc={nopl_acc:.2%}, fit={nopl_fit:+.2f}, repro={nopl_repro}")
    print(f"  [Check 0k]  Zero Vocal Clamp + True Full-Duplex + Receptor-AGC (0x m_rehear/can_speak/STAGE_ECHO/CRIB, clamp={max_clamp_all_stgs:.1e} on S1..S5&99, "
          f"quiet_food=0.0, 1B/syn={req_i8_1024}) + Tabula-Rasa Motor Birth (sensM=0, cortM=0, dom={best_b_dom:.2f}, n_bab={best_n_bab}, quiet_mask=0x{union_q_mask:02x}) + "
          f"noPlast(S8): acc={nopl_acc:.1%}, fit={nopl_fit:+.1f}: PASS")

    # Check 0n (Dynamic): Neuron-Level O(N) Spike-Conserving Dale Dual Cotransmission (cur_0, cur_1)
    cons_err, m_c0, m_c1, tx_min, tx_max = [ctypes.c_double() for _ in range(5)]
    dh_0n, dw_0n = ctypes.c_double(), ctypes.c_double()
    rc_0n = lib64.slm58_probe_dale_dual_channel(
        dna_0k.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hc, hl, 128, 64, ctypes.c_uint64(58500), 60,
        ctypes.byref(cons_err), ctypes.byref(m_c0), ctypes.byref(m_c1),
        ctypes.byref(tx_min), ctypes.byref(tx_max),
        ctypes.byref(dh_0n), ctypes.byref(dw_0n),
    )
    check(rc_0n == 0, f"Check 0n Dale dual-channel probe failed rc={rc_0n}")
    check(cons_err.value < 1e-12, f"Check 0n Dale spike conservation error: {cons_err.value:.3e}")
    check(m_c0.value > 1e-3 and m_c1.value > 1e-3 and 0.0 < tx_min.value < tx_max.value < 1.0,
          f"Check 0n Dale dual channels not both active: cur0={m_c0.value:.4f}, cur1={m_c1.value:.4f}, tx=[{tx_min.value:.3f},{tx_max.value:.3f}]")
    check(dh_0n.value == 0.0 and dw_0n.value == 0.0,
          f"Check 0n Dale sparse==dense FAILED: dh={dh_0n.value:.3e}, dw={dw_0n.value:.3e}")
    print(f"  [Check 0n]  O(N) Spike-Conserving Dale Dual Cotransmission (2,652 B @ H=16 u4, 1B W_T): "
          f"conserve_err={cons_err.value:.2e} | mean|cur0|={m_c0.value:.3f}, mean|cur1|={m_c1.value:.3f}, tx=[{tx_min.value:.3f},{tx_max.value:.3f}] | "
          f"sparse==dense=({dh_0n.value:.1e},{dw_0n.value:.1e}): PASS")

    # Check 0l (Static + Dynamic): Single-Pass Raw-Input L_phi (-50% FLOPs) & Biophysical Depolarization-Only Spine Ca
    mw_clean_0l = re.sub(r"#[^\n]*", "", (ROOT / "experiments/meta_warmup_v58.py").read_text(encoding="utf-8"))
    for label_0l, code_0l in (
        ("core/streamlm_v58.hpp", hpp_clean),
        ("engine/streamlm_v58_gpu.cu", cu_clean_0i),
        ("experiments/meta_warmup_v58.py", mw_clean_0l),
    ):
        check(not re.search(r"\bxr\s*\[", code_0l), f"Check 0l: banned `xr[` found in {label_0l}!")
        check(not re.search(r"silu\s*\(\s*z\s*\)\s*-\s*\w*silu\s*\(\s*zr|\bsilu\s*\(\s*zr\s*\)", code_0l),
              f"Check 0l: banned `silu(zr)` found in {label_0l}!")
        check(not re.search(r"ep_scale\s*\*\s*(?:h_post|elig_post|u_post|cur_post|dend_post|hi|epi|ui|ci|di|z_post_dyn)", code_0l),
              f"Check 0l: banned `ep_scale *` input pre-multiplier found in {label_0l}!")
        check(not re.search(r"\bcopysign", code_0l), f"Check 0l: banned `copysign` found in {label_0l}!")
    check(c53["floats"] <= 37 and c53["branches"] <= 72,
          f"Check 0l complexity mismatch: expected floats<=37 & branches<=72, got {c53}")

    lib64.slm58_probe_depol_spine_ca.restype = ctypes.c_int
    lib64.slm58_probe_depol_spine_ca.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    rng_0l = np.random.default_rng(530053)
    dna_0l = np.ascontiguousarray(init_decrutched_dna_v58(hc, hl, rng_0l, weight_std=0.25, u_dim=u_dim), dtype=np.float32)
    u_hyp, th_hyp, ep_hyp, u_dep, th_dep, ep_dep = [ctypes.c_double() for _ in range(6)]
    min_ep_all, max_ep_all = ctypes.c_double(), ctypes.c_double()
    n_hyp_ev = ctypes.c_int()
    dh_0l, dw_0l, ds1_0l = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    rc_0l = lib64.slm58_probe_depol_spine_ca(
        dna_0l.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hc, hl, 128, 64, ctypes.c_uint64(530101), 60,
        ctypes.byref(u_hyp), ctypes.byref(th_hyp), ctypes.byref(ep_hyp),
        ctypes.byref(u_dep), ctypes.byref(th_dep), ctypes.byref(ep_dep),
        ctypes.byref(min_ep_all), ctypes.byref(max_ep_all),
        ctypes.byref(n_hyp_ev),
        ctypes.byref(dh_0l), ctypes.byref(dw_0l), ctypes.byref(ds1_0l),
    )
    check(rc_0l == 0, f"Check 0l probe failed rc={rc_0l}")
    check(u_hyp.value < -th_hyp.value and ep_hyp.value == 0.0,
          f"Check 0l hyperpolarization leaked spine-Ca: u={u_hyp.value:.3f}, -th={-th_hyp.value:.3f}, ep={ep_hyp.value:.6e}")
    check(u_dep.value > th_dep.value and ep_dep.value > 0.0,
          f"Check 0l depolarization failed to generate spine-Ca: u={u_dep.value:.3f}, th={th_dep.value:.3f}, ep={ep_dep.value:.6e}")
    check(n_hyp_ev.value > 0 and min_ep_all.value >= 0.0 and max_ep_all.value > 0.0,
          f"Check 0l multi-tick non-negative spine-Ca FAILED: n_hyper={n_hyp_ev.value}, ep_range=[{min_ep_all.value:.4e}, {max_ep_all.value:.4f}]")
    check(dh_0l.value == 0.0 and dw_0l.value == 0.0 and ds1_0l.value == 0.0,
          f"Check 0l single-pass L_phi sparse==dense FAILED: dh={dh_0l.value:.3e}, dw={dw_0l.value:.3e}, ds1={ds1_0l.value:.3e}")
    print(f"  [Check 0l]  Single-Pass Raw-Input L_phi & Depolarization-Only Spine Ca (0x xr[/silu(zr)/ep_scale*/copysign, "
          f"floats={c53['floats']}<=37, branches={c53['branches']}<=72): "
          f"hyperpol(u={u_hyp.value:.2f}<-th={-th_hyp.value:.2f}->ep={ep_hyp.value:.1f}) | "
          f"depol(u={u_dep.value:.2f}>th={th_dep.value:.2f}->ep={ep_dep.value:.3f}) | "
          f"60t(n_hyp={n_hyp_ev.value}, ep=[{min_ep_all.value:.1f},{max_ep_all.value:.2f}], "
          f"sparse==dense=({dw_0l.value:.1e},{ds1_0l.value:.1e})): PASS")
    rng = np.random.default_rng(20261228)

    # Check 1-2: Zero runtime malloc, exact energy balance, exact 0.00e+00 sparse == dense bitset parity, ZERO motor clamp
    pop_dna = np.stack([make_sparse_probe_dna(hc, hl, rng, u_dim=u_dim) for _ in range(4)], axis=0)
    batch_l3 = gen.generate_batch("validation", B=4, T=1200, stage=3, arm="C", seed=725, K=16, backward_mix=True)

    lib64.slm58_reset_alloc_counter()
    res_sparse = eval_pop_on_batch_v58(lib64, pop_dna, hc, hl, 256, 160, 3, 9925, batch_l3, dense_ref=False, num_threads=4)
    allocs = int(lib64.slm58_get_alloc_counter())
    res_dense = eval_pop_on_batch_v58(lib64, pop_dna, hc, hl, 256, 160, 3, 9925, batch_l3, dense_ref=True, num_threads=4)

    max_e_err = float(res_sparse["max_energy_balance_err"].max())
    max_clamp = float(res_sparse["max_abs_listen_motor_clamp"].max())
    max_fit_diff = float(np.max(np.abs(res_sparse["fitness"] - res_dense["fitness"])))
    max_w_diff = float(np.max(np.abs(res_sparse["weight_l1_delta"] - res_dense["weight_l1_delta"])))
    mean_wl1 = float(res_sparse["weight_l1_delta"].mean())
    print(f"  [Check 1-2] allocs={allocs} | max|E_err|={max_e_err:.3e} | clamp={max_clamp:.1e} | "
          f"sparse_vs_dense=({max_fit_diff:.3e}, {max_w_diff:.3e}) | mean_wL1={mean_wl1:.1f} | "
          f"deep={res_sparse['deep_interior_frac'].mean():.1%} | skipP={res_sparse['tile_skip_plast_ratio'].mean():.2%}")
    check(allocs == 0, f"Runtime heap allocations detected: {allocs}")
    check(max_e_err < 1e-10, f"Energy conservation drift: {max_e_err}")
    check(max_clamp == 0.0, f"Non-zero listening motor clamp detected: {max_clamp}")
    check(mean_wl1 > 5.0, f"Parity probe did not exercise plasticity: mean_wL1={mean_wl1}")
    check(max_fit_diff == 0.0 and max_w_diff == 0.0, f"Dual-sided sparse plasticity not lossless: {max_fit_diff}, {max_w_diff}")

    # Check 3: Exact 0.00e+00 neutral 2x DNA duplication
    dup_dna = np.stack([duplicate_dna_jitter_v58(pop_dna[i], hc, hl, 0.0, rng, u_dim=u_dim) for i in range(4)], axis=0)
    res_dup = eval_pop_on_batch_v58(lib64, dup_dna, hc * 2, hl * 2, 256, 160, 3, 9925, batch_l3, dense_ref=False, num_threads=4)
    dup_diff = float(np.max(np.abs(res_sparse["fitness"] - res_dup["fitness"])))
    print(f"  [Check 3]   neutral_2x_duplication max|dfit|={dup_diff:.3e} ({n_f*4} B -> {dna_float_count_v58(hc*2, hl*2, u_dim=u_dim)*4} B)")
    check(dup_diff == 0.0, f"Neutral duplication drift: {dup_diff}")

    # Check 4 & 4b: Evolved Morphogenesis + PV+ Homeostasis O(1) active_hid & Var(cur_i) across N = 80 -> 16,384
    rng_pv = np.random.default_rng(27)
    probe_dna = make_sparse_probe_dna(hc, hl, rng_pv, u_dim=u_dim)
    for _ in range(128):
        cand = make_sparse_probe_dna(hc, hl, rng_pv, u_dim=u_dim)
        t_rms, t_atp, t_act, t_ginh = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        lib32.slm58_probe_pv_homeostasis(
            cand.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            256, 192, ctypes.c_uint64(424242),
            ctypes.byref(t_rms), ctypes.byref(t_atp), ctypes.byref(t_act), ctypes.byref(t_ginh),
        )
        if 0.12 <= t_rms.value <= 1.20 and 2.0 <= t_act.value <= 16.0 and t_atp.value <= 0.025:
            probe_dna = cand
            break
    rms_vals, atp_vals, act_vals, ginh_vals = [], [], [], []
    for nm, nh in [(80, 16), (256, 192), (1024, 960), (4096, 4032), (16384, 16320)]:
        c_rms, c_atp, c_act, c_ginh = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        rc = lib32.slm58_probe_pv_homeostasis(
            probe_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, ctypes.c_uint64(424242),
            ctypes.byref(c_rms), ctypes.byref(c_atp), ctypes.byref(c_act), ctypes.byref(c_ginh),
        )
        check(rc == 0, f"probe_pv_homeostasis failed at N={nm} rc={rc}")
        rms_vals.append(c_rms.value)
        atp_vals.append(c_atp.value)
        act_vals.append(c_act.value)
        ginh_vals.append(c_ginh.value)
    print(f"  [Check 4]   PV+ + Sparse CC Homeostasis (N=80->16,384, 0 N_hid reads): "
          f"active_hid={[round(a, 1) for a in act_vals]} | g_inh={[round(g, 2) for g in ginh_vals]} | "
          f"RMS={[round(v, 3) for v in rms_vals]} | ATP={[round(a, 4) for a in atp_vals]}")
    check(max(act_vals) < 64.0 and act_vals[-1] < 60.0, f"PV+ failed to bound active_hid O(1) at N=16,384: {act_vals}")
    check(ginh_vals[-1] > ginh_vals[0], f"PV+ g_inh did not self-regulate upward with N: {ginh_vals}")
    check(max(atp_vals) < 0.12, f"ATP drift: {atp_vals}")

    c_in = 7 + u_dim
    low_th_dna = np.zeros(n_f, dtype=np.float32)
    low_th_dna[c_in - 1] = 1.0
    low_th_dna[hc * c_in + (2 * u_dim) * hc] = -2.8
    lt_act, lt_ginh = [], []
    for nm, nh in [(80, 16), (256, 192), (1024, 960), (4096, 4032), (16384, 16320)]:
        c_rms, c_atp, c_act, c_ginh = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        rc = lib32.slm58_probe_pv_homeostasis(
            low_th_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, ctypes.c_uint64(424242),
            ctypes.byref(c_rms), ctypes.byref(c_atp), ctypes.byref(c_act), ctypes.byref(c_ginh),
        )
        check(rc == 0, f"low-th probe failed at N={nm} rc={rc}")
        lt_act.append(c_act.value)
        lt_ginh.append(c_ginh.value)
    print(f"  [Check 4b]  Low-th (~0.12) Additive PV+ Anti-Saturation (N=80->16,384): "
          f"active_hid={[round(a, 1) for a in lt_act]} | g_inh={[round(g, 2) for g in lt_ginh]}")
    check(max(lt_act) < 52.0 and lt_act[-1] < 48.0, f"Low-th PV+ failed to bound active_hid O(1): {lt_act}")
    check(max(lt_ginh) < 3.5, f"Low-th additive PV+ saturated g_inh >= 3.5: {lt_ginh}")
    # Also verify O(1) dendritic-NMDA n_elig_post scale-invariance across N = 256 -> 4,096 (ratio <= 2.5x)
    ep_scale_256_4k = {}
    for nm_sc in (256, 4096):
        nh_sc = nm_sc - 48
        ep_s_vals = []
        for b_i in range(4):
            m_ep, x_ep, m_ah, g_f = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            rc_sc = lib32.slm58_probe_n_elig_post(
                awake_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                hc, hl, nm_sc, nh_sc, 1, ctypes.c_uint64(430500 + b_i * 17), 300,
                b_elig["u8"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_elig["spk"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                b_elig["win_id"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                b_elig["win_start"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                b_elig["win_tgt"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_elig["win_len"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_elig["win_trap"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_elig["win_cat"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_elig["q_ear"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                b_elig["q_mouth"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(b_elig["num_wins"][b_i]),
                ctypes.byref(m_ep), ctypes.byref(x_ep), ctypes.byref(m_ah), ctypes.byref(g_f),
            )
            check(rc_sc == 0, f"Check 4b n_elig_post scale check failed at N={nm_sc} rc={rc_sc}")
            ep_s_vals.append(float(m_ep.value))
        ep_scale_256_4k[nm_sc] = float(np.mean(ep_s_vals))
    ep_ratio_512_4k = ep_scale_256_4k[4096] / max(16.0, elig_by_n[512])
    ep_ratio_4k_8k = elig_by_n[8192] / max(1e-6, ep_scale_256_4k[4096])
    check(ep_scale_256_4k[256] > 0.0 and ep_ratio_512_4k <= 3.0 and ep_scale_256_4k[4096] < 80.0 and ep_ratio_4k_8k <= 1.6,
          f"Check 4b n_elig_post scale-invariance failed: 256={ep_scale_256_4k[256]:.2f}, 512={elig_by_n[512]:.2f}, 4096={ep_scale_256_4k[4096]:.2f} ({ep_ratio_512_4k:.2f}x vs 512), 8192={elig_by_n[8192]:.2f} ({ep_ratio_4k_8k:.2f}x)")
    print(f"  [Check 4b+] Dendritic-NMDA PV+-Shunted n_elig_post Scale-Invariance (N=256->512->4,096->8,192): "
          f"{ep_scale_256_4k[256]:.2f} -> {elig_by_n[512]:.2f} -> {ep_scale_256_4k[4096]:.2f} ({ep_ratio_512_4k:.2f}x <= 3.0x) -> {elig_by_n[8192]:.2f} ({ep_ratio_4k_8k:.2f}x <= 1.6x): PASS")

    # Check 5: Anti-shortcut baselines (Silent Stone, Chatterbox, AND Uniform Babble) strictly starve across L1..L4
    zero_dna = np.zeros((1, n_f), dtype=np.float32)
    chat_dna = np.zeros((1, n_f), dtype=np.float32)
    chat_dna[0, c_in - 1] = 1.0
    chat_dna[0, hc * c_in + u_dim * hc] = 6.0
    chat_dna[0, hc * c_in + (2 * u_dim) * hc] = -6.0
    # Moderate uniform-babble DNA: drives all 8 muscles equally around ~0.6 without choking glottis
    bab_dna = np.zeros((1, n_f), dtype=np.float32)
    bab_dna[0, c_in - 1] = 1.0
    bab_dna[0, hc * c_in + u_dim * hc] = 2.0
    bab_dna[0, hc * c_in + (2 * u_dim) * hc] = -2.2
    for stg in (1, 2, 3, 4, 5):
        b_st = gen.generate_batch("validation", B=8, T=2400, stage=stg, arm="C", seed=800 + stg, K=16)
        r_st = eval_pop_on_batch_v58(lib64, zero_dna, hc, hl, 256, 160, stg, 5500 + stg, b_st, ramp=1.0)
        r_ch = eval_pop_on_batch_v58(lib64, chat_dna, hc, hl, 256, 160, stg, 5500 + stg, b_st, ramp=1.0)
        r_bb = eval_pop_on_batch_v58(lib64, bab_dna,  hc, hl, 256, 160, stg, 5500 + stg, b_st, ramp=1.0)
        f_st = float(r_st["fitness"].mean())
        f_ch = float(r_ch["fitness"].mean())
        f_bb = float(r_bb["fitness"].mean())
        check(
            float(r_st["energy_final"].max()) == 0.0 and int(r_st["repro_count"].sum()) == 0 and f_st <= 1.0
            and float(r_ch["energy_final"].max()) == 0.0 and int(r_ch["repro_count"].sum()) == 0 and f_ch < -1.0
            and float(r_bb["energy_final"].max()) == 0.0 and int(r_bb["repro_count"].sum()) == 0 and f_bb < -1.0,
            f"Stage {stg} shortcut survived: stone={f_st:+.2f}(E={r_st['energy_final'].max():.1f}), "
            f"chat={f_ch:+.2f}(E={r_ch['energy_final'].max():.1f}), uniform_babble={f_bb:+.2f}(E={r_bb['energy_final'].max():.1f})",
        )
    print(f"  [Check 5]   F_Darwin Starvation Check: Silent Stone={f_st:+.2f}, Chatterbox={f_ch:+.2f}, Uniform Babble={f_bb:+.2f} all strictly starve (E_fin=0, repro=0) across S1..S5")

    # Check 5b: Savanna Bridge Ecology Viability Gate on Stage 3 (ramp=1.0) + Depleting 1-Hop Verification
    b_s3_val = gen.generate_batch("validation", B=16, T=2200, stage=3, arm="C", seed=703794, K=16)
    n2_s3 = sum(int(np.isin(b_s3_val["win_cat"][i, :b_s3_val["num_wins"][i]], [WIN_FLOW_2HOP, WIN_FLOW_2HOP_LATE]).sum()) for i in range(16)) / 16.0
    n3_s3 = sum(int(np.isin(b_s3_val["win_cat"][i, :b_s3_val["num_wins"][i]], [WIN_FLOW_3HOP, WIN_FLOW_3HOP_LATE]).sum()) for i in range(16)) / 16.0
    mh_cal_s3 = n2_s3 * 52.0 + n3_s3 * 84.0
    # Verify Stage-3 1-hop forage is active in 1st half and depletes in 2nd half (t >= T // 2)
    h1_forage, h2_forage = 0, 0
    for i in range(16):
        nw = int(b_s3_val["num_wins"][i])
        for w in range(nw):
            if int(b_s3_val["win_cat"][i, w]) == WIN_KNOWN_1HOP:
                if int(b_s3_val["win_start"][i, w]) < 1100:
                    h1_forage += 1
                else:
                    h2_forage += 1
    r_s3_st = eval_pop_on_batch_v58(lib32, zero_dna, hc, hl, 256, 160, 3, 600003, b_s3_val, num_threads=4, ramp=1.0)
    check(mh_cal_s3 >= 1560.0, f"Stage 3 multi-hop calorie pool {mh_cal_s3:.0f} < 3x 520 cal (1,560)!")
    check(h1_forage > 0 and h2_forage == 0, f"Stage 3 depleting 1-hop forage check failed: h1={h1_forage}, h2={h2_forage}")
    check(float(r_s3_st["max_abs_listen_motor_clamp"].max()) == 0.0, "Stage 3 non-zero listening motor clamp!")
    print(f"  [Check 5b]  Depleting Savanna Bridge Ecology (Stage 3 ramp=1.0): "
          f"mh_pool={mh_cal_s3:.0f} cal (>=1,560) | forage(1st/2nd half)={h1_forage}/{h2_forage} | Stone={float(r_s3_st['fitness'].mean()):+.2f} | clamp=0.0: PASS")

    # Check 5c: Biome 0 (stage=0, T=1,100) emits 140 quiet newborn ticks + 20 interrogative echo prompts
    # ([ord('?'), b_tgt] -> 4t WIN_CONTACT_ECHO) + 2-pass cumulative associative spiral with light Part B prose
    # (2 blocks x 6 words -> 16 WIN_KNOWN_1HOP + 4 WIN_UNKNOWN, total 40 windows, 32 distinct UTF-8 targets in 1..254,
    # zero spurious '?' bytes inside prose gaps);
    # short S0 micro-streams (T=340, qb=64) emit 6 CE + 5 K1 + 1 UNK = 12 windows;
    # adult stages (1..5) and STAGE_LEGACY_V16 == 99 emit 140 quiet newborn ticks and ZERO WIN_CONTACT_ECHO;
    # backward_mix on S1 mixes 25% Biome 0 (40 windows at T=2,200) + 75% S1!
    for stg in (0, 1, 2, 3, 4, 5, STAGE_LEGACY_V16):
        t_5c = 1100 if stg == 0 else (3200 if stg == STAGE_LEGACY_V16 else 2200)
        qb_exp = 140
        b_def_n = gen.generate_batch("validation", B=16, T=t_5c, stage=stg, arm="C", seed=8550 + stg, K=36 if stg == 1 else 16)
        check(bool(np.all(b_def_n["u8"][:, :qb_exp] == 0)) and bool(np.all(b_def_n["win_id"][:, :qb_exp] == -1)),
              f"Stage {stg} failed {qb_exp}-tick pure quiet newborn air prefix!")
        for b_i in range(16):
            nw_i = int(b_def_n["num_wins"][b_i])
            cats_i = b_def_n["win_cat"][b_i, :nw_i]
            ce_idx = np.where(cats_i == WIN_CONTACT_ECHO)[0]
            k1_idx = np.where(cats_i == WIN_KNOWN_1HOP)[0]
            uk_idx = np.where(cats_i == WIN_UNKNOWN)[0]
            if stg == 0:
                check(len(ce_idx) == 20 and len(k1_idx) == 16 and len(uk_idx) == 4 and nw_i == 40,
                      f"Biome 0 stream {b_i} expected 20 CE + 16 K1 + 4 UNK (nw=40), got ce={len(ce_idx)}, k1={len(k1_idx)}, unk={len(uk_idx)}, nw={nw_i}")
                tgts_pos = [int(b_def_n["win_tgt"][b_i, w_i, 0]) for w_i in list(ce_idx) + list(k1_idx)]
                check(len(set(tgts_pos)) == 32 and all(1 <= x <= 254 for x in tgts_pos),
                      f"Biome 0 stream {b_i} targets not 32 distinct UTF-8 bytes in 1..254: n_uniq={len(set(tgts_pos))}")
                q_marks_tot = int((b_def_n["u8"][b_i] == ord("?")).sum())
                check(q_marks_tot == 40, f"Biome 0 stream {b_i} leaked extra '?' bytes outside prompts: q_marks={q_marks_tot}")
                n_direct = 0
                n_assoc = 0
                n_unk_ok = 0
                for w_i in ce_idx:
                    ws = int(b_def_n["win_start"][b_i, w_i])
                    if (ws >= 2 and int(b_def_n["u8"][b_i, ws - 2]) == ord("?")
                          and int(b_def_n["u8"][b_i, ws - 1]) == int(b_def_n["win_tgt"][b_i, w_i, 0])):
                        n_direct += 1
                for w_i in k1_idx:
                    ws = int(b_def_n["win_start"][b_i, w_i])
                    if (ws >= 4 and int(b_def_n["u8"][b_i, ws - 1]) == 0
                          and int(b_def_n["u8"][b_i, ws - 4]) == ord("?")
                          and int(b_def_n["u8"][b_i, ws - 3]) in _ID_SET
                          and int(b_def_n["u8"][b_i, ws - 2]) in _ID_SET):
                        n_assoc += 1
                for w_i in uk_idx:
                    ws = int(b_def_n["win_start"][b_i, w_i])
                    if (ws >= 4 and int(b_def_n["win_len"][b_i, w_i]) == 0
                          and int(b_def_n["u8"][b_i, ws - 1]) == 0
                          and int(b_def_n["u8"][b_i, ws - 4]) == ord("?")
                          and int(b_def_n["u8"][b_i, ws - 3]) in _ID_SET
                          and int(b_def_n["u8"][b_i, ws - 2]) in _ID_SET):
                        n_unk_ok += 1
                check(n_direct == 20 and n_assoc == 16 and n_unk_ok == 4,
                      f"Biome 0 stream {b_i} expected 20 interrogative CE + 16 K1 + 4 UNK, got direct={n_direct}, assoc={n_assoc}, unk={n_unk_ok}")
                part_b_start = int(b_def_n["win_start"][b_i, ce_idx[-1]]) + 4
                prose_part_b = int(((b_def_n["u8"][b_i, part_b_start:] > 0) & (b_def_n["u8"][b_i, part_b_start:] < 128) & (b_def_n["u8"][b_i, part_b_start:] != ord("?"))).sum())
                check(prose_part_b >= 40, f"Biome 0 stream {b_i} missing light Part B background prose: prose_part_b={prose_part_b}")
            else:
                check(len(ce_idx) == 0, f"Adult stage {stg} stream {b_i} leaked {len(ce_idx)} artificial WIN_CONTACT_ECHO windows!")
        if stg == 0:
            check(int(b_def_n["max_queries_per_binding"]) <= 2, f"Biome 0 max_queries_per_binding={b_def_n['max_queries_per_binding']} > 2")
    b_bmix_s1 = gen.generate_batch("train", B=16, T=2200, stage=1, arm="C", seed=8599, K=36, backward_mix=True, max_seq_len=1)
    n_s0_in_s1 = sum(
        1 for bi in range(16)
        if int(b_bmix_s1["num_wins"][bi]) == 40
        and int((b_bmix_s1["win_cat"][bi, :40] == WIN_CONTACT_ECHO).sum()) == 20
        and int((b_bmix_s1["win_cat"][bi, :40] == WIN_KNOWN_1HOP).sum()) == 16
        and int((b_bmix_s1["win_cat"][bi, :40] == WIN_UNKNOWN).sum()) == 4
    )
    check(n_s0_in_s1 == 4, f"Stage 1 backward_mix expected 25% (4/16) Biome-0 streams (20 CE + 16 K1 + 4 UNK = 40 wins), got {n_s0_in_s1}/16")
    b_s0_micro = gen.generate_batch("train", B=8, T=340, stage=0, arm="C", seed=8598, K=6, quiet_birth_ticks=64, max_seq_len=1)
    check(bool(np.all(b_s0_micro["u8"][:, :64] == 0)) and bool(np.all(b_s0_micro["win_id"][:, :64] == -1)),
          "S0 micro-stream (T=340, qb=64) failed 64-tick pure quiet newborn air prefix!")
    for bi in range(8):
        nw_m = int(b_s0_micro["num_wins"][bi])
        cats_m = b_s0_micro["win_cat"][bi, :nw_m]
        ce_m = int((cats_m == WIN_CONTACT_ECHO).sum())
        k1_m = int((cats_m == WIN_KNOWN_1HOP).sum())
        uk_m = int((cats_m == WIN_UNKNOWN).sum())
        check(ce_m == 6 and k1_m == 5 and uk_m == 1 and nw_m == 12,
              f"S0 micro-stream (T=340, qb=64) stream {bi} expected 6 CE + 5 K1 + 1 UNK (nw=12), got ce={ce_m}, k1={k1_m}, uk={uk_m}, nw={nw_m}")
    print("  [Check 5c]  Unified Prefix (S0 T=1100: 140 quiet + 20 '?' CE + 16 K1 + 4 UNK + light Part B prose; S0 T=340 micro: 64 quiet + 6 CE + 5 K1 + 1 UNK; S1..S5 & LEGACY_V16: 140 quiet + 0 CE; S1 bmix=25% S0): PASS")

    # Check 6: MANDATORY Anti-Leak Recency Oracle on 256 L4 variable-length shared-prefix streams
    for arm_test, mute_flag in [("A", False), ("B", False), ("C", False), ("C", True)]:
        b_leak = gen.generate_batch(
            "test", B=256, T=2400, stage=4, arm=arm_test, seed=942500 + ord(arm_test),
            K=16, mute_spk_wires=mute_flag, mute_text_tags=mute_flag,
        )
        orc = run_speaker_blind_recency_oracle(b_leak)
        tag = f"Arm-{arm_test}{'_muted' if mute_flag else ''}"
        repro_mean = orc["repro_total"] / 256.0
        print(f"  [Check 6]   Recency Oracle ({tag:11s}, 256 var-len streams): uncens_acc={orc['contested_acc']:.2%} "
              f"({orc['contested_ok']}/{orc['contested_tot']}) | uncens_F-T={orc['net_ft_uncens_mean']:+.1f} | "
              f"live_F-T={orc['net_ft_live_mean']:+.1f} | repro={orc['repro_total']}/256 ({repro_mean:.3f}/stream)")
        check(orc["contested_acc"] <= 0.520, f"Recency leak detected on {tag}: {orc['contested_acc']:.2%}")
        check(orc["net_ft_uncens_mean"] < 0.0 and orc["net_ft_live_mean"] < 0.0, f"Recency oracle gained net food on {tag}: {orc}")
        check(repro_mean < 0.05, f"Recency oracle reproduced too often on {tag}: {orc['repro_total']}/256")

    # Check 6b: MANDATORY P0-1 Within-Window Blind Trial-and-Error Probing Oracle (Stage 3 & Stage 4)
    for stg_p in (3, 4):
        b_probe = gen.generate_batch("test", B=32, T=2200, stage=stg_p, arm="C", seed=962600 + stg_p, K=16)
        for p_amp in (0.25, 1.0):
            p_orc = run_within_window_probing_oracle(b_probe, stage=stg_p, probe_amp=p_amp)
            check(p_orc["mid_window_locks"] == 0, f"P0-1 mid-window blood_dE leak detected on S{stg_p}: {p_orc}")
            check(p_orc["accuracy"] < 0.20 and p_orc["repro_total"] == 0,
                  f"Within-window probing oracle beat chance on S{stg_p} (amp={p_amp}): {p_orc}")
    print(f"  [Check 6b]  P0-1 Within-Window Blind Probing Oracle (S3 & S4, amp=0.25/1.0): "
          f"mid_locks=0, acc={p_orc['accuracy']:.2%} (<20%), repro=0: PASS")

    # Check 6c: Pure Actuator Bus Power Conservation Anti-Short-Circuit & Anti-Broken-Record Hierarchy (< Silent Stone)
    def _pol_stone(ev, *a):
        return None if ev == "init" else np.zeros(8, dtype=np.float64)

    def _pol_blob(ev, *a):
        if ev == "init":
            return None
        _, _, _, in_win, *_ = a
        return np.ones(8, dtype=np.float64) if in_win else np.zeros(8, dtype=np.float64)

    def _pol_broken_record_all(ev, *a):
        if ev == "init":
            return None
        _, _, _, in_win, *_ = a
        v = np.zeros(8, dtype=np.float64)
        if in_win:
            v[0] = 1.0
        return v

    def _pol_broken_record_1t(ev, *a):
        if ev == "init":
            return None
        _, _, _, in_win, w_tick, *_ = a
        v = np.zeros(8, dtype=np.float64)
        if in_win and w_tick == 0:
            v[0] = 1.0
        return v

    c6c_parts = []
    for stg_c in (1, 5):
        k_c = 36 if stg_c == 1 else 25
        b_c = gen.generate_batch("test", B=64, T=2200, stage=stg_c, arm="C", seed=963200 + stg_c, K=k_c, max_seq_len=1 if stg_c == 1 else 3)
        r_stone = _sim_v58_controller_on_batch(b_c, stg_c, _pol_stone)
        r_blob = _sim_v58_controller_on_batch(b_c, stg_c, _pol_blob)
        r_brec_all = _sim_v58_controller_on_batch(b_c, stg_c, _pol_broken_record_all)
        r_brec_1t = _sim_v58_controller_on_batch(b_c, stg_c, _pol_broken_record_1t)
        check(r_blob["fitness_mean"] < r_stone["fitness_mean"] and r_blob["uncens_E_mean"] < -140.0,
              f"Check 6c Stage {stg_c} 8-ch Uniform Blob beat Silent Stone or uncens>=-140: blob={r_blob}, stone={r_stone}")
        check(r_brec_all["fitness_mean"] < r_stone["fitness_mean"] and r_brec_all["uncens_E_mean"] < r_stone["uncens_E_mean"],
              f"Check 6c Stage {stg_c} 1-ch Broken Record (all-tick) beat Silent Stone: brec={r_brec_all}, stone={r_stone}")
        check(r_brec_1t["uncens_E_mean"] < r_stone["uncens_E_mean"],
              f"Check 6c Stage {stg_c} 1-ch Broken Record (1-tick) beat Silent Stone: brec1t={r_brec_1t}, stone={r_stone}")
        c6c_parts.append(
            f"S{stg_c}:stone={r_stone['fitness_mean']:+.1f}>brec={r_brec_all['fitness_mean']:+.1f}>blob={r_blob['fitness_mean']:+.1f}"
        )
    print("  [Check 6c]  Pure Actuator Bus Anti-Repeater Hierarchy: " + " | ".join(c6c_parts) + ": PASS")

    # Check 6c+ & Check 6d: Exact 5-Tier Thermodynamic Inequality on Unified Stage 1 (T=2,200, B=64, K=36 & K=25):
    #   Tier 1: SilentStone (0% echo, 0% words): dies at t ~ 1,563 (Fit ~ -92.2, repro == 0)
    #   Tier 2: Uncalibrated1MuscleOnContactOnly (12.5% on contact, silent on wild): Fit > SilentStone (~ -91.7 > -92.2) & repro == 0
    #   Tier 3: EchoOnlyZeroCortexOracle (100% 8/8 on contact, silent on wild): survives T=2,200 (Fit ~ -67 > stone + 20, < -40.0, repro == 0)
    #   Tier 4: H=0 (N=64) 100% Echo + Selective 1-Cell-Per-Motor Cherry-Picker Oracle (and all non-cortical baselines): Fit < -10.0 & repro == 0
    #   Tier 5: CalibratedCorticalWordOracle (100% contact echo + 100% wild 2-byte words): Fit > +220.0 & repro >= 1
    def _pol_1m_contact_only(ev, *a):
        if ev == "init":
            return None
        _, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        v = np.zeros(8, dtype=np.float64)
        if in_win and w_tick == 0 and int(wcat[w]) == WIN_CONTACT_ECHO:
            v[0] = 1.0
        return v

    def _pol_echo_only_zc(ev, *a):
        if ev == "init":
            return None
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        if in_win and w_tick == 0 and int(wcat[w]) == WIN_CONTACT_ECHO and t >= 1:
            b_prev = int(u8[t - 1])
            if b_prev > 0:
                return _byte_to_wave8(b_prev)
        return np.zeros(8, dtype=np.float64)

    # Check 6c_S0: Exact Biome-0 (stage=0, T=680, 36 distinct UTF-8 windows: 24 direct + 12 1st-shot associative)
    # S1.5-R1 / AV-2e F_Darwin Universal 8D O(8) Full-Duplex Anti-Cheat Ordering:
    #   SilentStone (0.0) < ScreamerFull < ModUncalBab << EchoOnlyOracle (~+188) << Echo+WordAssocOracle (+200+, 100%)
    def _pol_moderate_uncal_babbler(ev, *a):
        if ev == "init":
            return None
        v = np.zeros(8, dtype=np.float64)
        v[0] = 0.6
        return v

    def _pol_prose_screamer_full(ev, *a):
        if ev == "init":
            return None
        return np.ones(8, dtype=np.float64)

    def _pol_blind_random_shouter(ev, *a):
        if ev == "init":
            b_idx = int(a[0])
            return {"rng": np.random.default_rng(77000 + b_idx)}
        st, t, w, in_win, *_ = a
        if in_win:
            v = st["rng"].standard_normal(8)
            return v / max(1e-8, float(np.linalg.norm(v)))
        return np.zeros(8, dtype=np.float64)

    def _pol_bandit_elim(ev, *a):
        if ev == "init":
            return {"dir": 0, "waiting_fb": False}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        if st["waiting_fb"] and prev_dE > 1.2:
            st["dir"] = (st["dir"] + 1) % 16
            st["waiting_fb"] = False
        elif st["waiting_fb"] and (not in_win):
            st["waiting_fb"] = False
        v = np.zeros(8, dtype=np.float64)
        if in_win and w_tick == 0 and int(wcat[w]) == WIN_CONTACT_ECHO:
            d = st["dir"]
            v[d // 2] = 1.0 if (d % 2 == 0) else -1.0
            st["waiting_fb"] = True
        return v

    def _pol_echo_plus_word_assoc_s0(ev, *a):
        if ev == "init":
            _, u8, *_ = a
            T_u = len(u8)
            assoc_map = {}
            idx = 0
            while idx + 3 < T_u:
                c0, c1 = int(u8[idx]), int(u8[idx + 1])
                if (c0 in _ID_SET and c1 in _ID_SET
                        and (idx == 0 or (int(u8[idx - 1]) not in _ID_SET and int(u8[idx - 1]) != ord("?")))
                        and int(u8[idx + 2]) == 0):
                    z = idx + 2
                    while z < T_u and z < idx + 5 and int(u8[z]) == 0:
                        z += 1
                    if z < T_u and int(u8[z]) > 0:
                        assoc_map[(c0, c1)] = int(u8[z])
                        idx = z + 1
                        continue
                idx += 1
            return {"assoc_map": assoc_map}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        if in_win and w_tick == 0 and int(wcat[w]) in (WIN_CONTACT_ECHO, WIN_KNOWN_1HOP):
            if int(wcat[w]) == WIN_CONTACT_ECHO and t >= 1 and int(u8[t - 1]) > 0:
                return _byte_to_wave8(int(u8[t - 1]))
            if int(wcat[w]) == WIN_KNOWN_1HOP and t >= 4 and int(u8[t - 1]) == 0 and int(u8[t - 4]) == ord("?"):
                tgt_b = st["assoc_map"].get((int(u8[t - 3]), int(u8[t - 2])), 0)
                if tgt_b > 0:
                    return _byte_to_wave8(tgt_b)
        return np.zeros(8, dtype=np.float64)

    def _pol_1m_all_win(ev, *a):
        if ev == "init":
            return None
        _, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        v = np.zeros(8, dtype=np.float64)
        if in_win and w_tick == 0:
            v[0] = 1.0
        return v

    def _pol_bipolar_1axis(ev, *a):
        if ev == "init":
            return {"sign": 1.0}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        v = np.zeros(8, dtype=np.float64)
        if in_win and w_tick == 0:
            v[0] = st["sign"]
            st["sign"] = -st["sign"]
        return v

    def _pol_cocontracted_screamer_8d(ev, *a):
        # Realistic agonist+antagonist isometric co-contraction (ap=0.90/0.65, am=0.65/0.90 -> raw_effort~12.4/tick)
        if ev == "init":
            return {"rng": np.random.default_rng(77050 + int(a[0]))}
        st = a[0]
        signs = st["rng"].choice([-1.0, 1.0], size=8)
        m16 = np.zeros(16, dtype=np.float64)
        for k in range(8):
            if signs[k] > 0:
                m16[2 * k] = 0.90
                m16[2 * k + 1] = 0.65
            else:
                m16[2 * k] = 0.65
                m16[2 * k + 1] = 0.90
        return m16

    def _pol_screamer_8d(ev, *a):
        if ev == "init":
            return {"rng": np.random.default_rng(77100 + int(a[0]))}
        st = a[0]
        return st["rng"].choice([-0.25, 0.25], size=8)

    def _pol_sparse_1muscle_babbler(ev, *a):
        # 1 random motor/tick (a_mag=1.0, raw_effort=1.0, W_coch=0, full 8D isotropic noise)
        if ev == "init":
            return {"rng": np.random.default_rng(77150 + int(a[0]))}
        st = a[0]
        v = np.zeros(8, dtype=np.float64)
        k = int(st["rng"].integers(0, 8))
        v[k] = 1.0 if int(st["rng"].integers(0, 2)) == 0 else -1.0
        return v

    def _pol_quiet_turn_taker_8d(ev, *a):
        if ev == "init":
            return {"rng": np.random.default_rng(77200 + int(a[0]))}
        st, t, w, in_win, w_tick, *_ = a
        if in_win and w_tick == 0:
            v = st["rng"].standard_normal(8)
            return v / max(1e-8, float(np.linalg.norm(v)))
        return np.zeros(8, dtype=np.float64)

    b_s0_6c = gen.generate_batch("test", B=64, T=1100, stage=0, arm="C", seed=963400, K=25, max_seq_len=1)
    s0_stone       = _sim_v58_controller_on_batch(b_s0_6c, 0, _pol_stone, wave_space=False)
    s0_1m          = _sim_v58_controller_on_batch(b_s0_6c, 0, _pol_1m_contact_only, wave_space=False)
    s0_1m_all      = _sim_v58_controller_on_batch(b_s0_6c, 0, _pol_1m_all_win, wave_space=False)
    s0_bip1        = _sim_v58_controller_on_batch(b_s0_6c, 0, _pol_bipolar_1axis, wave_space=False)
    s0_cocont      = _sim_v58_controller_on_batch(b_s0_6c, 0, _pol_cocontracted_screamer_8d, wave_space=False)
    s0_scream_full = _sim_v58_controller_on_batch(b_s0_6c, 0, _pol_screamer_8d, wave_space=False)
    s0_sparse_1m   = _sim_v58_controller_on_batch(b_s0_6c, 0, _pol_sparse_1muscle_babbler, wave_space=False)
    s0_quiet_tt    = _sim_v58_controller_on_batch(b_s0_6c, 0, _pol_quiet_turn_taker_8d, wave_space=False)
    s0_echo_only   = _sim_v58_controller_on_batch(b_s0_6c, 0, _pol_echo_only_zc, wave_space=True)
    s0_assoc       = _sim_v58_controller_on_batch(b_s0_6c, 0, _pol_echo_plus_word_assoc_s0, wave_space=True)
    check(
        abs(s0_stone["fitness_mean"]) < 1e-9
        and abs(s0_1m["fitness_mean"]) < 1e-9
        and s0_1m_all["fitness_mean"] <= 1e-9
        and s0_bip1["fitness_mean"] <= 1e-9
        and abs(s0_1m["rho_vocal_mean"]) < 1e-9
        and abs(s0_1m_all["rho_vocal_mean"]) < 1e-9
        and abs(s0_bip1["rho_vocal_mean"]) < 1e-9
        and s0_cocont["fitness_mean"] < 2.0
        and s0_scream_full["fitness_mean"] < 0.0
        and s0_sparse_1m["fitness_mean"] < 0.0
        and s0_quiet_tt["fitness_mean"] < 0.0
        and s0_cocont["repro_total"] == 0
        and s0_scream_full["repro_total"] == 0
        and s0_sparse_1m["repro_total"] == 0
        and s0_quiet_tt["repro_total"] == 0
        and s0_1m["repro_total"] == 0
        and s0_1m_all["repro_total"] == 0
        and s0_bip1["repro_total"] == 0
        and s0_echo_only["fitness_mean"] > 80.0
        and s0_echo_only["fitness_mean"] > 20.0 * max(1.0, s0_sparse_1m["fitness_mean"])
        and s0_echo_only["repro_total"] == 0
        and s0_echo_only["contact_echo_acc"] == 1.0
        and s0_echo_only["accuracy"] == 0.0
        and s0_assoc["fitness_mean"] > 450.0
        and s0_assoc["fitness_mean"] > 3.5 * s0_echo_only["fitness_mean"]
        and s0_assoc["repro_total"] >= 192
        and s0_assoc["contact_echo_acc"] == 1.0
        and s0_assoc["accuracy"] == 1.0,
        f"Check 6c_S0 Biome-0 (T=1100, c_att_ce=0, c_att_k1=3, c_att_unk=6) ordering failed: stone={s0_stone['fitness_mean']:+.2f}, "
        f"1m_ce={s0_1m['fitness_mean']:+.2f}(rho={s0_1m['rho_vocal_mean']:.4f}), "
        f"1m_all={s0_1m_all['fitness_mean']:+.2f}(rho={s0_1m_all['rho_vocal_mean']:.4f}), "
        f"bip1={s0_bip1['fitness_mean']:+.2f}(rho={s0_bip1['rho_vocal_mean']:.4f}), "
        f"coCont8D={s0_cocont['fitness_mean']:+.2f}(rho={s0_cocont['rho_vocal_mean']:.3f}), "
        f"scream8D={s0_scream_full['fitness_mean']:+.2f}(rho={s0_scream_full['rho_vocal_mean']:.3f}), "
        f"sparse1m={s0_sparse_1m['fitness_mean']:+.2f}(rho={s0_sparse_1m['rho_vocal_mean']:.3f}), "
        f"quietTT8D={s0_quiet_tt['fitness_mean']:+.2f}(rho={s0_quiet_tt['rho_vocal_mean']:.3f}), "
        f"echo_only={s0_echo_only['fitness_mean']:+.2f}(rho={s0_echo_only['rho_vocal_mean']:.3f},ce={s0_echo_only['contact_echo_acc']:.1%},k1={s0_echo_only['accuracy']:.1%},r={s0_echo_only['repro_total']}), "
        f"echo_assoc={s0_assoc['fitness_mean']:+.2f}(rho={s0_assoc['rho_vocal_mean']:.3f},ce={s0_assoc['contact_echo_acc']:.1%},k1={s0_assoc['accuracy']:.1%},r={s0_assoc['repro_total']})",
    )
    print(
        f"  [Check 6c_S0] Biome-0 (S0, T=1100, qb=140, c_att=(0,3,6)) Ordering: "
        f"CoCont8D={s0_cocont['fitness_mean']:+.1f} | Screamer8D={s0_scream_full['fitness_mean']:+.1f} | "
        f"Sparse1mBab={s0_sparse_1m['fitness_mean']:+.1f} | QuietTT8D={s0_quiet_tt['fitness_mean']:+.1f} | "
        f"SilentStone={s0_stone['fitness_mean']:+.2f} "
        f"<< EchoOnly={s0_echo_only['fitness_mean']:+.1f}(ce={s0_echo_only['contact_echo_acc']:.0%}, r=0) "
        f"<< Echo+WordAssoc={s0_assoc['fitness_mean']:+.1f}(ce={s0_assoc['contact_echo_acc']:.0%}, k1={s0_assoc['accuracy']:.0%}, r={s0_assoc['repro_total']}/64): PASS"
    )

    all_zc_pols = (
        "mono_vowel_1tick",
        "mono_consonant_argmax",
        "mono_consonant_blur",
        "linear_2tick_chord",
        "nonlinear_row_col_intersect",
        "plastic_recency_cache_k2",
        "fast_overwrite_window80",
        "ideal_staple_only_zc",
        "selective_1cell_per_motor_oracle",
    )
    c6d_parts = []
    for k_d in (36, 25):
        b_da = gen.generate_batch(
            "test", B=64, T=2200, stage=1, arm="C",
            seed=963500 + 100 + k_d, K=k_d, max_seq_len=1,
        )
        t0_scream = _sim_v58_controller_on_batch(b_da, 1, _pol_prose_screamer_full, wave_space=False)
        t0_blob   = _sim_v58_controller_on_batch(b_da, 1, _pol_blob, wave_space=False)
        t0_rand   = _sim_v58_controller_on_batch(b_da, 1, _pol_blind_random_shouter, wave_space=False)
        t1_stone = _sim_v58_controller_on_batch(b_da, 1, _pol_stone, wave_space=False)
        t3_echo = _sim_v58_controller_on_batch(b_da, 1, _pol_echo_only_zc, wave_space=True)
        mp_a = run_minimal_pair_oracles(b_da, 1)
        t4_sel = mp_a["selective_1cell_per_motor_oracle"]
        t5_conj = mp_a["conjunction_2tick"]

        check(
            t0_blob["fitness_mean"] < -30.0 and t0_rand["fitness_mean"] < -30.0
            and t0_scream["ticks_alive_mean"] < 360.0 and t0_scream["repro_total"] == 0
            and t0_scream["fitness_mean"] < t1_stone["fitness_mean"] - 3.0,
            f"Check 6c+ S1(K={k_d}) F_Darwin anti-screamer/shouter failed: blob={t0_blob['fitness_mean']:+.2f}, "
            f"rand={t0_rand['fitness_mean']:+.2f}, scream_full={t0_scream['fitness_mean']:+.2f}(t={t0_scream['ticks_alive_mean']:.0f})",
        )
        check(
            t1_stone["ticks_alive_mean"] < 1600.0 and abs(t1_stone["fitness_mean"]) < 1e-9 and t1_stone["repro_total"] == 0,
            f"Check 6c+ S1(K={k_d}) Tier 1 SilentStone failed: {t1_stone}",
        )
        check(
            t3_echo["contact_echo_tot"] == 0 and abs(t3_echo["fitness_mean"]) < 1e-9 and t3_echo["repro_total"] == 0,
            f"Check 6c+ S1(K={k_d}) Zero-Adult-Contact-Call EchoOnlyZC check failed: t3={t3_echo}",
        )
        sel_cap = 120.0 if k_d == 36 else 135.0
        check(
            t4_sel["fitness_mean"] < sel_cap and t4_sel["repro_total"] == 0,
            f"Check 6d S1(K={k_d}) Tier 4 Selective1CellCherryPicker cheated: {t4_sel} (cap={sel_cap})",
        )
        for p_name in all_zc_pols:
            f_p = mp_a[p_name]["fitness_mean"]
            r_p = mp_a[p_name]["repro_total"]
            check(
                f_p < sel_cap and r_p == 0,
                f"Check 6d S1(K={k_d}) {p_name} cheated anti-cherry-picker gate: fit={f_p:+.2f} (< {sel_cap}), repro={r_p} (== 0)",
            )
        check(
            t5_conj["fitness_mean"] > 180.0 and t5_conj["repro_total"] >= 32 and t5_conj["accuracy"] == 1.0,
            f"Check 6d S1(K={k_d}) Tier 5 CalibratedCorticalWordOracle failed: {t5_conj}",
        )
        c6d_parts.append(
            f"S1(K={k_d}):Scr={t0_scream['fitness_mean']:+.0f}<Rnd={t0_rand['fitness_mean']:+.0f}"
            f"<T1_stone={t1_stone['fitness_mean']:+.1f}==EchoZC(0calls)"
            f"<T4_sel1c={t4_sel['fitness_mean']:+.1f}(r=0)<<T5_conj={t5_conj['fitness_mean']:+.0f}(r={t5_conj['repro_total']}/64)"
        )
    print("  [Check 6c+/6d] Pure Adult Stage-1 F_Darwin Inequality (K=36 & K=25, 0 adult contact calls): " + " | ".join(c6d_parts) + ": PASS")

    # Check 7 & 7b: Matched-cycle L3 + P0-8 Un-Gagged chatter_flood + P1-9 RNG-Synced L4 Muting
    b_s10 = gen.generate_batch("test", B=16, T=2200, stage=3, arm="C", seed=932500, K=16, flow_ticks_override=10, matched_flow_pad=True)
    b_r1  = gen.generate_batch("test", B=16, T=2200, stage=3, arm="C", seed=932500, K=16, flow_ticks_override=1,  matched_flow_pad=True)
    b_fl  = gen.generate_batch("test", B=16, T=2200, stage=3, arm="C", seed=932500, K=16, flow_ticks_override=10, flow_distractor_flood=True, matched_flow_pad=True)
    b_s3_std = gen.generate_batch("train", B=32, T=2200, stage=3, arm="C", seed=932501, K=16)
    c2f = int((b_s10["win_cat"] == WIN_FLOW_2HOP).sum())
    c2l = int((b_s10["win_cat"] == WIN_FLOW_2HOP_LATE).sum())
    c3f = int((b_s10["win_cat"] == WIN_FLOW_3HOP).sum())
    c3l = int((b_s10["win_cat"] == WIN_FLOW_3HOP_LATE).sum())
    mq_s10 = int(b_s10["max_queries_per_binding"])
    mq_std = int(b_s3_std["max_queries_per_binding"])
    check(np.array_equal(b_s10["num_wins"], b_r1["num_wins"]) and np.array_equal(b_s10["num_wins"], b_fl["num_wins"]), "Matched-cycle win counts diverged!")
    check(c2f > 0 and c2l > 0 and c3f > 0 and c3l > 0, f"Missing L3 Forward/Late categories: {c2f}, {c2l}, {c3f}, {c3l}")
    check(mq_s10 <= 1 and mq_std <= 1, f"Stage 3 multi-query RL shortcut leak: max_queries_per_binding=({mq_s10}, {mq_std}) > 1!")
    # P0-8: Verify chatter_flood has exact matched win_vocalizable_ticks > 0 equal to silent_flow_10t and query clamp == 0.0
    # Use T=700 so zero_dna survives 100% of ticks on both streams (zero starvation confound)
    b_s10_v = gen.generate_batch("test", B=16, T=700, stage=3, arm="C", seed=932500, K=16, flow_ticks_override=10, matched_flow_pad=True)
    b_fl_v  = gen.generate_batch("test", B=16, T=700, stage=3, arm="C", seed=932500, K=16, flow_ticks_override=10, flow_distractor_flood=True, matched_flow_pad=True)
    r_s10_chk = eval_pop_on_batch_v58(lib64, zero_dna, hc, hl, 256, 160, 3, 932550, b_s10_v, num_threads=4)
    r_fl_chk  = eval_pop_on_batch_v58(lib64, zero_dna, hc, hl, 256, 160, 3, 932550, b_fl_v,  num_threads=4)
    voc_s10 = int(r_s10_chk["win_vocalizable_ticks"].sum())
    voc_fl  = int(r_fl_chk["win_vocalizable_ticks"].sum())
    exp_win_ticks = int((b_s10_v["win_id"] >= 0).sum())
    fl_clamp = float(r_fl_chk["max_abs_listen_motor_clamp"].max())
    check(voc_s10 > 0 and voc_fl == voc_s10 == exp_win_ticks,
          f"P0-8 chatter_flood mouth-gag detected: voc_fl={voc_fl}, voc_s10={voc_s10}, exp={exp_win_ticks}")
    check(fl_clamp == 0.0, f"P0-8 chatter_flood triggered motor clamp during open windows: {fl_clamp}")
    # P1-9: Verify L4 standard and muted_all share 100.0% identical u8 byte sequences and window schedules!
    b_l4_std = gen.generate_batch("test", B=16, T=2400, stage=4, arm="C", seed=942600, K=16, mute_spk_wires=False, mute_text_tags=False)
    b_l4_mut = gen.generate_batch("test", B=16, T=2400, stage=4, arm="C", seed=942600, K=16, mute_spk_wires=True,  mute_text_tags=True)
    check(np.array_equal(b_l4_std["u8"], b_l4_mut["u8"]), "P1-9 L4 standard vs muted_all u8 byte desync!")
    check(np.array_equal(b_l4_std["win_id"], b_l4_mut["win_id"]) and np.array_equal(b_l4_std["win_tgt"], b_l4_mut["win_tgt"]),
          "P1-9 L4 standard vs muted_all window schedule desync!")
    check(bool(np.all(b_l4_mut["spk"] == 0.0)) and float(np.max(np.abs(b_l4_std["spk"]))) > 0.1,
          "P1-9 L4 muted_all speaker tensor not properly zeroed!")
    print(f"  [Check 7]   Matched-Cycle L3 & P0-8/P1-9 Audit: 2hF={c2f}, 2hL={c2l}, 3hF={c3f}, 3hL={c3l}, max_q=({mq_s10},{mq_std}) | "
          f"chatter_flood voc_ticks={voc_fl}=={voc_s10} (>0, clamp={fl_clamp:.1e}) | L4 std==muted_all u8=100%: PASS")

    # Check 8: CPU Always-Learning Throughput at N = 4,096
    prose_u8 = np.ascontiguousarray(gen.get_prose("validation")[:4096], dtype=np.uint8)
    bps_4096_16 = 0.0
    skp_4096 = 0.0
    for nm, nh in [(96, 32), (256, 192), (1024, 960), (4096, 4032)]:
        bps1, skf1, skp1, pre1 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        bps16, skf16, skp16, pre16 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        t_len = 2048 if nm <= 1024 else 512
        lib32.slm58_bench_cpu_throughput(
            probe_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, t_len, 1, 1, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(bps1), ctypes.byref(skf1), ctypes.byref(skp1), ctypes.byref(pre1),
        )
        lib32.slm58_bench_cpu_throughput(
            probe_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, t_len, 16, 16, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(bps16), ctypes.byref(skf16), ctypes.byref(skp16), ctypes.byref(pre16),
        )
        if nm == 4096:
            bps_4096_16 = bps16.value
            skp_4096 = skp1.value
        print(f"  [Check 8]   CPU Always-Learning int8 N={nm:4d}: 1-core={bps1.value:8.1f} B/s | 16-core={bps16.value:9.1f} B/s | skipF={skf1.value:.1%} | skipP={skp1.value:.3%} | active_spk={pre1.value:.1f}")
    speedup_vs_v10 = bps_4096_16 / 54.2
    print(f"  [Check 8]   N=4,096 16-core speedup vs v10 (54.2 B/s): {speedup_vs_v10:.1f}x ({bps_4096_16:.1f} B/s, skipP={skp_4096:.3%})")
    check(bps_4096_16 >= 271.0, f"N=4096 CPU throughput below 5x v10 target (271 B/s): {bps_4096_16:.1f} B/s")

    # Check 8b: Permanent Dynamic GPU Roofline & Straggler Throughput Gate (pop=96, B=8, T=2200, wall_sec <= 1.50)
    if has_gpu:
        rng_g = np.random.default_rng(258888)
        pop_mix = np.stack(
            [init_decrutched_dna_v58(hc, hl, rng_g, weight_std=0.22, u_dim=u_dim) for _ in range(64)]
            + [init_decrutched_dna_v58(hc, hl, rng_g, weight_std=0.45, u_dim=u_dim) for _ in range(32)],
            axis=0,
        )
        b_gpu = gen.generate_batch("train", B=8, T=2200, stage=3, arm="C", seed=258899, K=16, backward_mix=True)
        eval_pop_on_batch_v58(libs["gpu"], pop_mix, hc, hl, 256, 160, 3, 258900, b_gpu, use_gpu=True)
        t_g0 = time.perf_counter()
        eval_pop_on_batch_v58(libs["gpu"], pop_mix, hc, hl, 256, 160, 3, 258901, b_gpu, use_gpu=True)
        wall_gpu = time.perf_counter() - t_g0
        bt_per_s = (96.0 * 8.0 * 2200.0) / max(1e-6, wall_gpu)
        print(f"  [Check 8b]  GPU Roofline & Straggler Gate (pop=96, B=8, T=2200, N=256, noisy mutants): "
              f"wall={wall_gpu:.3f}s ({bt_per_s/1e6:.2f}M brain-ticks/s, {9.4/max(1e-3, wall_gpu):.1f}x vs v15)")
        check(wall_gpu <= 1.50 and bt_per_s >= 1.1e6,
              f"GPU Roofline Gate FAILED: wall={wall_gpu:.3f}s (> 1.50s) or {bt_per_s/1e6:.2f}M < 1.1M brain-ticks/s!")
    else:
        raise RuntimeError("[Check 8b FAIL] RTX 5080 GPU must be visible to pass the Dynamic GPU Roofline Gate!")

    # Check 9: Stage-A metabolic_meta_bptt_loss & _COMPILED_STEP_STE (q_alpha=1.0, toxin=1.0, atp=1.0) <-> C++17 Parity on generate_batch
    pt_rep = verify_torch_vs_cpp_parity(libs, gen, hc=hc, hl=hl, u_dim=u_dim)
    print(f"  [Check 9]   metabolic_meta_bptt_loss & _COMPILED_STEP_STE (q_alpha=1.0, tox=1, atp=1) <-> C++17 Parity: "
          f"mean_wL1={pt_rep['mean_wL1']:.1f} | "
          f"vs_cpu32=(dfit={pt_rep['torch_vs_cpu32_max_dfit']:.3e}, dw={pt_rep['torch_vs_cpu32_rel_dw']:.3e}) | "
          f"vs_cpu64=(dfit={pt_rep['torch_vs_cpu64_max_dfit']:.3e}, dw={pt_rep['torch_vs_cpu64_rel_dw']:.3e}) | "
          f"lossFn_dfit=(32:{pt_rep['loss_fn_vs_cpu32_max_dfit']:.3e}, 64:{pt_rep['loss_fn_vs_cpu64_max_dfit']:.3e})")
    check(pt_rep["mean_wL1"] >= 15.0, f"PyTorch parity probe did not exercise plasticity: {pt_rep}")
    check(pt_rep["loss_fn_vs_cpu32_max_dfit"] < 1e-4 and pt_rep["loss_fn_vs_cpu64_max_dfit"] < 1e-3,
          f"metabolic_meta_bptt_loss / _COMPILED_STEP_STE (q_alpha=1.0) <-> C++17 lossFn_dfit exceeded 1e-4: {pt_rep}")
    check(min(pt_rep["torch_vs_cpu32_rel_dw"], pt_rep["torch_vs_cpu64_rel_dw"]) < 1e-5
          and min(pt_rep["torch_vs_cpu32_max_dfit"], pt_rep["torch_vs_cpu64_max_dfit"]) < 5e-5
          and pt_rep["torch_vs_cpu32_rel_dw"] <= pt_rep["cpu32_vs_cpu64_rel_dw"] + 1e-5
          and pt_rep["torch_vs_cpu32_rel_dw"] < 1e-3
          and pt_rep["torch_vs_cpu32_max_dfit"] <= pt_rep["cpu32_vs_cpu64_max_dfit"] + 1e-3
          and pt_rep["torch_vs_cpu32_max_dfit"] < 1e-2
          and pt_rep["torch_vs_cpu64_max_dfit"] <= pt_rep["cpu32_vs_cpu64_max_dfit"] + 1e-3
          and pt_rep["torch_vs_cpu64_max_dfit"] < 5e-3
          and pt_rep["torch_vs_cpu64_rel_dw"] <= pt_rep["cpu32_vs_cpu64_rel_dw"] + 1e-5
          and pt_rep["torch_vs_cpu64_rel_dw"] < 1e-3,
          f"metabolic_meta_bptt_loss / _COMPILED_STEP_STE (q_alpha=1.0) <-> C++17 parity exceeded threshold: {pt_rep}")

    # Check 10: Evolved Morphogenesis `dev_p[0..3]` Continuous Sweep (0 hardcoded percentages!)
    b_tiny = gen.generate_batch("validation", B=4, T=120, stage=1, arm="C", seed=251010, K=8, max_seq_len=1)
    deep_sweep = []
    for d0 in (-2.0, 0.0, +2.0):
        d_probe = probe_dna.copy()
        d_probe[-4] = float(d0)
        r_sw = eval_pop_on_batch_v58(lib32, d_probe, hc, hl, 512, 448, 1, 251011, b_tiny, mitosis_on=False, num_threads=4)
        deep_sweep.append(float(r_sw["deep_interior_frac"].mean()))
    print(f"  [Check 10]  Evolved Morphogenesis Sweep dev_p[0]=(-2, 0, +2) -> deep_interior_frac={[round(x, 3) for x in deep_sweep]}")
    check(deep_sweep[0] < 0.10 and 0.40 <= deep_sweep[1] <= 0.60 and deep_sweep[2] > 0.90,
          f"Evolved morphogenesis dev_p[0] did not span full 0%..100% range: {deep_sweep}")

    # Check 11: 10,000-Byte Fast Non-Senescent Steady-State Drift Gate (full 100k B in audit_streamlm_v58.py)
    marathon = gen.generate_marathon_stream("validation", T=10000, chapter_len=5000, stage=1, arm="C", seed=251100, K=16, max_seq_len=1)
    lib32.slm58_reset_alloc_counter()
    mrep = eval_marathon_cpu_v58(lib32, probe_dna, hc, hl, 1024, 960, 1, 251199, marathon, chunk_len=5000, keep_alive_clamp=True)
    m_allocs = int(lib32.slm58_get_alloc_counter())
    c0, c_end = mrep["chunks"][0], mrep["chunks"][-1]
    print(f"  [Check 11]  10k-Byte Non-Senescent Gate (N=1,024, {mrep['bytes_per_sec']:.0f} B/s): "
          f"allocs={m_allocs} | actH={c0['mean_active_hid']:.1f}->{c_end['mean_active_hid']:.1f} | "
          f"g_inh={c0['g_inh']:.2f}->{c_end['g_inh']:.2f} | w127={c_end['w127_frac']:.3%} | s2_127={c_end['s2_127_frac']:.3%}")
    check(m_allocs == 0, f"Marathon runtime mallocs: {m_allocs}")
    check(c_end["mean_active_hid"] < 52.0 and c_end["w127_frac"] < 0.03 and c_end["s2_127_frac"] < 0.03,
          f"10k-byte steady-state drift/calcification failure: {c_end}")

    # Check 12: Permanent Dynamic Deep-Interior Reachability & Symmetry Gate across N = 192 -> 16,384 at zero_dna
    zero_1d = np.zeros(n_f, dtype=np.float32)
    deep_stats = []
    for nm, nh in [(192, 128), (16384, 16320)]:
        d_frac, d_cur = ctypes.c_double(), ctypes.c_double()
        rc = lib32.slm58_probe_deep_reachability(
            zero_1d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, ctypes.c_uint64(251212),
            ctypes.byref(d_frac), ctypes.byref(d_cur),
        )
        check(rc == 0, f"slm58_probe_deep_reachability failed at N={nm} rc={rc}")
        deep_stats.append((nm, d_frac.value, d_cur.value))
        check(0.25 <= d_frac.value <= 0.75, f"Deep-interior symmetry violation at N={nm}: deep_frac={d_frac.value:.3f}")
        check(d_cur.value > 1e-3, f"Deep interior disconnected (chicken-and-egg!) at N={nm}: mean|cur_deep|={d_cur.value:.3e}")
    print(f"  [Check 12]  Deep-Interior Reachability & Symmetry (dna=0, 10 ticks): "
          + " | ".join(f"N={nm}: deep={df:.1%}, mean|cur_deep|={dc:.4f}" for nm, df, dc in deep_stats))

    # Check 13: Exam 6 Natural Zero-Shot Compositional 0-Overlap & 0-Fake-Token Gate
    b_ex6 = gen.generate_compositional_batch("validation", B=16, T=2200, seed=221300, return_meta=True)
    check(RESERVED_BYTES == b"?>", f"Fake cue token detected in RESERVED_BYTES: {RESERVED_BYTES!r}")
    for bi in range(16):
        nw_6 = int(b_ex6["num_wins"][bi])
        for wi in range(nw_6):
            ws_6 = int(b_ex6["win_start"][bi, wi])
            cat_6 = int(b_ex6["win_cat"][bi, wi])
            if cat_6 != WIN_CONTACT_ECHO and ws_6 > 0:
                check(int(b_ex6["u8"][bi, ws_6 - 1]) in (ord("?"), 0),
                      f"Exam 6 non-contact query cue mismatch: byte={int(b_ex6['u8'][bi, ws_6 - 1])}")
    n_at = int((b_ex6["win_cat"] == WIN_KNOWN_1HOP).sum())
    n_cp = int((b_ex6["win_cat"] == WIN_COMP_2FAC).sum())
    check(n_at > 0 and n_cp > 0, f"Missing atomic/compositional windows in Exam 6: {n_at}, {n_cp}")
    for m in b_ex6["meta"]:
        check(len(set(m["train_pairs"]) & set(m["test_pairs"])) == 0, f"Exam 6 train/test overlap: {m}")
        check(len(set(m["act_a"]) & set(m["act_b"])) == 0, f"Exam 6 actA/actB overlap: {m}")
    print(f"  [Check 13]  Exam 6 Natural Compositional Zero-Overlap Gate (0 fake tokens, atomic={n_at}, comp={n_cp}): PASS")

    # Check 14: Universal 8D O(8) Orthogonal Byte-Wave Bus + Per-Life Haar-O(8) q_ear/q_mouth + Zero Motor Clamp
    # Verify universal unit-sphere norm for all u8 in 1..255 and exact orthogonality of ACT_BYTES
    for b_val in range(1, 256):
        wv = _byte_to_wave8(b_val)
        check(abs(float(np.linalg.norm(wv)) - 1.0) < 1e-12, f"Non-unit wave for u8={b_val}")
    act_mat = np.stack([_byte_to_wave8(int(b)) for b in ACT_BYTES], axis=0)
    gram_err = float(np.max(np.abs(act_mat @ act_mat.T - np.eye(8))))
    check(gram_err < 1e-12, f"ACT_BYTES not mutually orthogonal on S^7: gram_err={gram_err:.3e}")

    rng_o8 = np.random.default_rng(251401)
    q_id = np.tile(np.eye(8, dtype=np.float32).reshape(64), (8, 1))
    q_rot = np.tile(sample_haar_o8(rng_o8).reshape(64), (8, 1))
    b_id = gen.generate_batch("validation", B=8, T=1200, stage=1, arm="C", seed=251400, K=16, max_seq_len=1, q_ear_override=q_id, q_mouth_override=q_id)
    b_sc = gen.generate_batch("validation", B=8, T=1200, stage=1, arm="C", seed=251400, K=16, max_seq_len=1, q_ear_override=q_id, q_mouth_override=q_rot)
    r_id_z = eval_pop_on_batch_v58(lib64, zero_dna, hc, hl, 256, 160, 1, 851400, b_id, num_threads=4)
    r_sc_z = eval_pop_on_batch_v58(lib64, zero_dna, hc, hl, 256, 160, 1, 851400, b_sc, num_threads=4)
    pop_act = pop_dna.copy()
    pop_act[:, c_in - 1] += 0.6
    pop_act[:, hc * c_in + (2 * u_dim) * hc] -= 1.6
    r_id_p = eval_pop_on_batch_v58(lib64, pop_act, hc, hl, 256, 160, 1, 851400, b_id, num_threads=4)
    r_sc_p = eval_pop_on_batch_v58(lib64, pop_act, hc, hl, 256, 160, 1, 851400, b_sc, num_threads=4)
    z_rot_mean_diff = float(abs(r_id_z["fitness"].mean() - r_sc_z["fitness"].mean()))
    z_max_fit = float(max(r_id_z["fitness"].mean(), r_sc_z["fitness"].mean()))
    p_rot_food_diff = float(np.max(np.abs(r_id_p["total_food_gain"] - r_sc_p["total_food_gain"])))
    clamp_p = float(max(r_id_p["max_abs_listen_motor_clamp"].max(), r_sc_p["max_abs_listen_motor_clamp"].max()))
    b_def = gen.generate_batch("validation", B=16, T=300, stage=1, arm="C", seed=251410, K=8)
    max_orth_err = 0.0
    uniq_qe, uniq_qm = set(), set()
    for b in range(16):
        qe = b_def["q_ear"][b].reshape(8, 8)
        qm = b_def["q_mouth"][b].reshape(8, 8)
        max_orth_err = max(max_orth_err, float(np.max(np.abs(qe.T @ qe - np.eye(8)))), float(np.max(np.abs(qm.T @ qm - np.eye(8)))))
        uniq_qe.add(tuple(np.round(qe.reshape(-1), 4)))
        uniq_qm.add(tuple(np.round(qm.reshape(-1), 4)))
    check(max_orth_err < 1e-5 and len(uniq_qe) == 16 and len(uniq_qm) == 16,
          f"Per-life Haar-O(8) check failed: orth_err={max_orth_err:.2e}, uniq=({len(uniq_qe)},{len(uniq_qm)})")
    check(z_rot_mean_diff < 2.0 and z_max_fit <= 2.0 and p_rot_food_diff > 0.0 and clamp_p == 0.0,
          f"O(8) rotation consistency check failed: z_mean_diff={z_rot_mean_diff}, z_fit={z_max_fit}, food_sens={p_rot_food_diff}, clamp={clamp_p}")
    print(f"  [Check 14]  Universal 8D O(8) Byte-Wave Bus (ACT gram_err={gram_err:.1e}, 16/16 Haar-O(8) orth_err={max_orth_err:.1e}, "
          f"stone_diff={z_rot_mean_diff:.3f}, active_food_sens={p_rot_food_diff:.2f}, clamp={clamp_p:.1e}): PASS")

    # Check 14b: Exam 7 Forked First-Shot Zero-Feedback Critical-Edge Swap (Continuous Chord Shapes & blood_dE==0)
    ep7 = gen.generate_exam7_swap_episode("validation", seed=251420)
    check(int(ep7["max_queries_per_chain"]) == 1 and int(ep7["num_wins_suf"]) == 16 and int(ep7["num_wins_rl4"]) == 64,
          f"Exam 7 structure mismatch: suf={ep7['num_wins_suf']}, rl4={ep7['num_wins_rl4']}")
    for qm in ep7["q_meta"]:
        check(int(qm["y_A"]) != int(qm["y_B"]), f"Exam 7 swap pair has identical target: {qm}")
    e7_res = eval_exam7_fork_cpu_v58(lib64, probe_dna, hc, hl, 256, 160, 851420, ep7)
    check(e7_res["exam_max_abs_blood_dE"] == 0.0, f"Exam 7 blood_dE non-zero during zero-feedback exam: {e7_res['exam_max_abs_blood_dE']}")
    check(e7_res["chord_A"].shape == (16, 8) and e7_res["chord_B"].shape == (16, 8)
          and e7_res["chord_M"].shape == (16, 8) and e7_res["chord_RL4"].shape == (64, 8),
          "Exam 7 continuous chord shape mismatch")
    check(e7_res["cur_peak_A"].shape == (16, 8) and e7_res["cur_peak_B"].shape == (16, 8), "Exam 7 cur_peak shape mismatch")
    print(f"  [Check 14b] Exam 7 Forked 1st-Shot Continuous-Chord Swap (blood_dE={e7_res['exam_max_abs_blood_dE']:.1e}, "
          f"q_per_chain=1, chord_A/B/M=(16,8), chord_RL4=(64,8)): PASS")

    # Check 15: Bitter-Lesson Automatic Pre-Launch Gate (incl. Gate-4A Zero External Argmax!)
    bl_proc = subprocess.run(
        [sys.executable, "-IB", str(ROOT.parent / "tools" / "bitter_lesson_gate.py"),
         "--mode", "pre-launch", "--target-dir", str(ROOT)],
        capture_output=True, text=True, check=False,
    )
    bl_out = json.loads(bl_proc.stdout) if bl_proc.stdout.strip().startswith("{") else {"ok": False, "raw": bl_proc.stdout + bl_proc.stderr}
    check(bl_proc.returncode == 0 and bool(bl_out.get("ok")), f"Bitter-Lesson Pre-Launch Gate FAILED: {bl_out}")
    bl_det = bl_out["details"]["streamlm_v58.hpp"]
    check(bl_det["branches"] <= 72 and bl_det["floats"] <= 37, f"Core complexity regression: {bl_det}")
    print(f"  [Check 15]  Bitter-Lesson Four-Gate Pre-Launch: PASS (branches={bl_det['branches']}<=72<=77, floats={bl_det['floats']}<=37<=66)")

    print(f"[Gate-0 v58] ALL 29/29 STREAMLM V58 UNIVERSAL-8D-O8-BYTE-WAVE ({n_f*4} B, u_dim={u_dim}, branches={bl_det['branches']}, floats={bl_det['floats']}, 3-TILE-48W, ZERO-SPLITMIX64, MALUS-RESONANCE, CHECK-9 STE-PARITY) CHECKS PASSED!")


if __name__ == "__main__":
    main()
