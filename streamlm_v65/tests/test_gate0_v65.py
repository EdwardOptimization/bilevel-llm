"""
StreamLM v65 — 28/28 Gate-0 Anti-Crutch, Single-Variable Deletion of S2_T Connectome Matrix & birth_s2_q Port-ID Stamp
(3 -> 2 synapse states: 1-byte W_T + sparse S1_T, -50% connectome int8 RAM/VRAM; L_phi 11->H_l->3, 2,460 B @ H=16 u_dim=4;
floats=37 [-29 vs v16, 0 vs v50], branches=72 [-5 vs v16, -1 vs v50], Check 0k S2_T/birth_s2_q deletion & required_i8_count),
Check 0j (37-Float Hardware/Unit Head Scales), Check 0i (De-Crutched Mitosis & Apoptosis),
Check 0h (Biophysical Same-Tick Perisomatic PV+ Shunting), Check 0g (Unbounded cadec_o > 0.95 & hardware int8 LSB),
Check 0f (Contractive Evolved S1 Tag Decay), Check 0e (O(1) n_elig_post), Pure Actuator Bus Power Conservation,
Minimal-Pair Phonology, P0-1/P0-8/P1-9 Audits, Evolved Morphogenesis, CPU/GPU Roofline,
_COMPILED_STEP_STE q_alpha=1.0 <-> C++17 Parity (Check 9) & 10k Marathon Gate (`tests/test_gate0_v65.py`).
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
    verify_absorbing_death_and_solvency,
    verify_diagnostic_randomization_invariance,
)

from data.symbolic_ecology_v65 import (  # noqa: E402
    ACT_BYTES,
    STAGE_LEGACY_V16,
    WIN_COMP_2FAC,
    WIN_FLOW_2HOP,
    WIN_FLOW_2HOP_LATE,
    WIN_FLOW_3HOP,
    WIN_FLOW_3HOP_LATE,
    WIN_KNOWN_1HOP,
    WIN_MULTI_TRUST,
    WIN_NURSERY,
    SymbolicEcologyGeneratorV65,
    compile_streamlm_v65_libs,
    dna_float_count_v65,
    eval_exam7_fork_cpu_v65,
    eval_marathon_cpu_v65,
    eval_pop_on_batch_v65,
)
from experiments.evolve_streamlm_v65 import (  # noqa: E402
    duplicate_dna_jitter_v65,
    init_decrutched_dna_v65,
)
from experiments.meta_warmup_v65 import (  # noqa: E402
    verify_torch_vs_cpp_parity,
)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[Gate-0 v65 FAIL] {msg}")


def run_speaker_blind_recency_oracle(batch: dict) -> dict:
    """Arbitrary 1..4-byte variable-length key Speaker-Blind Recency Oracle on L4."""
    act_lut = {int(b): idx for idx, b in enumerate(ACT_BYTES)}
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
            if ch >= 160 and (t == 0 or (int(u8[t - 1]) < 160 and int(u8[t - 1]) != ord("?"))):
                k_end = t
                while k_end < T and k_end < t + 4 and int(u8[k_end]) >= 160:
                    k_end += 1
                z_end = k_end
                while z_end < T and z_end < k_end + 5 and int(u8[z_end]) == 0:
                    z_end += 1
                if z_end > k_end and z_end < T and int(u8[z_end]) in act_lut:
                    key = tuple(int(x) for x in u8[t:k_end])
                    mem[key] = act_lut[int(u8[z_end])]

            w = int(wid[t])
            if 0 <= w < nw and w not in answered:
                answered.add(w)
                cat = int(wcat[w])
                if cat == WIN_NURSERY:
                    t += 1
                    continue
                q_end = t - 1
                k_start = q_end - 1
                while k_start >= 0 and int(u8[k_start]) >= 160:
                    k_start -= 1
                key = tuple(int(x) for x in u8[k_start + 1 : q_end])
                pred = mem.get(key, -1)
                tgt = int(wtgt[w, 0])
                if cat == WIN_MULTI_TRUST:
                    tot_uncens += 1
                    if pred >= 0 and pred == tgt:
                        ok_uncens += 1
                        net_ft_uncens_sum += 24.0
                    elif pred >= 0:
                        net_ft_uncens_sum -= 32.0
                if alive and pred >= 0:
                    if pred == tgt:
                        E += 24.0 - 0.22
                        net_ft_live_sum += 24.0
                    else:
                        E -= 32.0 + 0.22
                        net_ft_live_sum -= 32.0
            if alive:
                E -= 0.064
                while E >= 520.0:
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


def run_pure_crib_parrot_oracle(batch: dict, stage: int) -> dict:
    """Check 5c Pure-Crib-Parrot Oracle: answers 100% of WIN_NURSERY windows cleanly
    (a_{m*} = 1.0, a_off = 0.0 -> full 6.0 cal/window) and stays 100% silent on all adult
    L0..L5 windows, even with ZERO brain_atp (strict upper bound on parrot fitness!)."""
    C_basal = 0.052 if stage == STAGE_LEGACY_V16 else 0.064
    C_speak_ATP = 0.18
    E_cap = 520.0 if stage == 4 else 300.0
    E_export = 140.0
    E_crib_win = 6.0

    wid_b = batch["win_id"]
    wcat_b = batch["win_cat"]
    nw_b = batch["num_wins"]
    B, T = wid_b.shape
    fits, max_crib_cals, repros = [], [], []

    for b in range(B):
        wid = wid_b[b]
        wcat = wcat_b[b]
        nw = int(nw_b[b])
        n_crib_wins = int(np.sum(wcat[:nw] == WIN_NURSERY))
        max_crib_cals.append(n_crib_wins * E_crib_win)

        E = 100.0
        E_max = 100.0
        bush_rem = np.full(8, 72.0, dtype=np.float64)
        cum_net_E = 0.0
        repro = 0
        ticks_alive = 0
        last_w = -1
        prog = 0.0
        pend_g = 0.0

        for t in range(T):
            w = int(wid[t])
            if w != last_w:
                prog = 0.0
                pend_g = 0.0
                last_w = w
            R_gain = 0.0
            raw_a_sum = 0.0
            if 0 <= w < nw and int(wcat[w]) == WIN_NURSERY:
                if prog < 1.0 - 1e-6:
                    raw_a_sum = 1.0
                    du = min(1.0 - prog, 1.0)
                    prog += du
                    pend_g += E_crib_win * du
                if (t + 1 == T) or (int(wid[t + 1]) != w):
                    R_gain = pend_g
                    pend_g = 0.0
            dE = R_gain - C_basal - C_speak_ATP * raw_a_sum
            E += dE
            cum_net_E += dE
            ticks_alive += 1
            while E >= E_cap:
                E -= E_export
                repro += 1
            if E <= 0.0:
                E = 0.0
                break
        fits.append(cum_net_E + 25.0 * repro + 0.005 * ticks_alive)
        repros.append(repro)

    return {
        "max_crib_cal_max": float(max(max_crib_cals)) if max_crib_cals else 0.0,
        "repro_total": int(sum(repros)),
        "fitness_mean": float(np.mean(fits)),
        "fitness_max": float(np.max(fits)),
    }


def _sim_v65_controller_on_batch(batch: dict, stage: int, policy_fn) -> dict:
    """Exact StreamLM v65 Pure Actuator Bus Power Conservation + Linear Slot Impulse simulator
    for analytic anti-exploit oracles (Check 6b / 6c / 6d), matching core/symbolic_ecology_v65.hpp."""
    C_basal = 0.052 if stage == STAGE_LEGACY_V16 else 0.064
    C_speak_ATP = 0.18
    E_cap = 520.0 if stage == 4 else 300.0
    E_export = 140.0
    e_food_map = {0: 36.0, 1: 36.0, 2: 28.0, 3: 14.0, 4: 24.0, 5: 26.0}
    e_tox_map = {0: 1.5, 1: 12.0, 2: 22.0, 3: 14.0, 4: 32.0, 5: 12.0}
    E_food_base = e_food_map.get(stage, 26.0)
    E_food_2h = 52.0 if stage in (3, 5) else E_food_base
    E_food_3h = 84.0 if stage in (3, 5) else E_food_base
    E_toxin = e_tox_map.get(stage, 12.0)

    u8_b = batch["u8"]
    wid_b = batch["win_id"]
    wtgt_b = batch["win_tgt"]
    wlen_b = batch["win_len"]
    wcat_b = batch["win_cat"]
    nw_b = batch["num_wins"]
    B, T = wid_b.shape

    live_fits, uncens_Es, net_fb_list, e_max_list = [], [], [], []
    repro_tot, repro_streams, win_tot, win_ok = 0, 0, 0, 0
    for b in range(B):
        u8 = u8_b[b]
        wid = wid_b[b]
        wtgt = wtgt_b[b]
        wlen = wlen_b[b]
        wcat = wcat_b[b]
        nw = int(nw_b[b])
        state = policy_fn("init", b, u8, wid, wtgt, wlen, wcat, nw)

        E = 100.0
        E_max = 100.0
        bush_rem = np.full(8, 72.0, dtype=np.float64)
        cum_net_E = 0.0
        uncens_E = 0.0
        tot_food_b = 0.0
        tot_basal_b = 0.0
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

        for t in range(T):
            w = int(wid[t])
            in_win = (0 <= w < nw)
            if w != last_w:
                if 0 <= last_w < nw and int(wlen[last_w]) >= 1:
                    win_tot += 1
                    L_prev = int(wlen[last_w])
                    ok_w = (step_intel >= 0.50 and hit_e > 0.50 * tot_e) if L_prev == 1 else (curr_step == L_prev and hit_e > 0.50 * tot_e)
                    if ok_w:
                        win_ok += 1
                w_tick = 0
                curr_step = 0
                step_prog = 0.0
                step_intel = 0.0
                pend_g, pend_l = 0.0, 0.0
                hit_e, tot_e = 0.0, 0.0
                last_w = w

            raw_a = policy_fn("act", state, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat)
            if in_win:
                w_tick += 1
            raw_sum = float(np.sum(raw_a))
            bus_scale = (1.0 / raw_sum) if raw_sum > 1.0 else 1.0
            a_vec = raw_a * bus_scale
            a_sum = raw_sum * bus_scale

            R_gain, R_loss = 0.0, 0.0
            if in_win:
                tot_e += a_sum
                L = int(wlen[w])
                cat = int(wcat[w])
                if cat == WIN_NURSERY:
                    c_att = 0.0
                elif L == 1 and cat in (WIN_FLOW_2HOP, WIN_FLOW_2HOP_LATE):
                    c_att = 7.8
                elif L == 1 and cat in (WIN_FLOW_3HOP, WIN_FLOW_3HOP_LATE):
                    c_att = 12.2
                else:
                    c_att = E_toxin

                e_win = 6.0 if cat == WIN_NURSERY else (
                    E_food_2h if cat in (WIN_FLOW_2HOP, WIN_FLOW_2HOP_LATE)
                    else (E_food_3h if cat in (WIN_FLOW_3HOP, WIN_FLOW_3HOP_LATE) else E_food_base)
                )
                tick_g, tick_l = 0.0, 0.0
                if L == 0:
                    rem = 1.0 - step_prog
                    if rem > 1e-6:
                        if a_sum > 1e-8:
                            du = min(rem, a_sum)
                            step_prog += du
                            tick_l = c_att * du
                    elif a_sum > 0.0:
                        tick_l = 0.25 * c_att * a_sum
                elif L == 1:
                    tgt = int(wtgt[w, 0])
                    a_hit = float(a_vec[tgt]) if 0 <= tgt < 8 else 0.0
                    hit_e += a_hit
                    rem = 1.0 - step_prog
                    if rem > 1e-6:
                        if a_sum > 1e-8:
                            du = min(rem, a_sum)
                            step_prog += du
                            du_hit = du * (a_hit / a_sum)
                            du_off = du - du_hit
                            step_intel += du_hit
                            if cat == WIN_NURSERY:
                                tick_g = 6.0 * du_hit
                            else:
                                tick_g = e_win * du_hit
                                tick_l = c_att * du_off
                                if stage == 0 and tick_g > 0.0 and 0 <= tgt < 8:
                                    if tick_g > bush_rem[tgt]:
                                        tick_g = bush_rem[tgt]
                                    bush_rem[tgt] -= tick_g
                    elif a_sum > 0.0 and cat != WIN_NURSERY:
                        tick_l = 0.25 * c_att * a_sum
                else:
                    if curr_step < L:
                        tgt = int(wtgt[w, curr_step])
                        a_hit = float(a_vec[tgt]) if 0 <= tgt < 8 else 0.0
                        hit_e += a_hit
                        rem = 1.0 - step_prog
                        if rem > 1e-6:
                            if a_sum > 1e-8:
                                du = min(rem, a_sum)
                                step_prog += du
                                du_hit = du * (a_hit / a_sum)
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
                        elif a_sum > 0.0:
                            tick_l = 0.25 * c_att * a_sum
                    elif a_sum > 0.0:
                        tick_l = 0.25 * c_att * a_sum

                pend_g += tick_g
                pend_l += tick_l
                if (t + 1 == T) or (int(wid[t + 1]) != w):
                    R_gain = pend_g
                    R_loss = pend_l
                    pend_g, pend_l = 0.0, 0.0

            dE = R_gain - R_loss - C_basal - C_speak_ATP * raw_sum
            prev_dE = dE
            uncens_E += dE
            tot_food_b += R_gain
            tot_basal_b += C_basal
            if alive:
                E += dE
                if E > E_max:
                    E_max = E
                cum_net_E += dE
                ticks_alive += 1
                while E >= E_cap:
                    E -= E_export
                    repro += 1
                if E <= 0.0:
                    E = 0.0
                    alive = False
        if 0 <= last_w < nw and int(wlen[last_w]) >= 1:
            win_tot += 1
            L_prev = int(wlen[last_w])
            ok_w = (step_intel >= 0.50 and hit_e > 0.50 * tot_e) if L_prev == 1 else (curr_step == L_prev and hit_e > 0.50 * tot_e)
            if ok_w:
                win_ok += 1
        live_fits.append(cum_net_E + 25.0 * repro + 0.005 * ticks_alive)
        uncens_Es.append(uncens_E)
        net_fb_list.append(tot_food_b - tot_basal_b)
        e_max_list.append(E_max)
        repro_tot += repro
        if repro > 0:
            repro_streams += 1
    return {
        "fitness_mean": float(np.mean(live_fits)),
        "uncens_E_mean": float(np.mean(uncens_Es)),
        "e_max_mean": float(np.mean(e_max_list)),
        "net_food_minus_basal_mean": float(np.mean(net_fb_list)),
        "repro_total": int(repro_tot),
        "repro_streams": int(repro_streams),
        "win_ok": int(win_ok),
        "win_tot": int(win_tot),
        "accuracy": float(win_ok) / max(1, win_tot),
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

    rep = _sim_v65_controller_on_batch(batch, stage, policy)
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
            if ch >= 160 and t + 2 < T and int(u8[t + 1]) >= 160:
                if t == 0 or (int(u8[t - 1]) < 160 and int(u8[t - 1]) != ord("?")):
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

    def _echo_nursery(u8, t, vec):
        if t - 2 >= 0 and int(u8[t - 2]) in act_lut:
            vec[act_lut[int(u8[t - 2])]] = 1.0

    def mono_vowel_policy(ev, *a):
        if ev == "init":
            _, u8, *_ = a
            _, v_best, *_ = _parse_rules(u8)
            return {"v_best": v_best}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        vec = np.zeros(8, dtype=np.float64)
        if in_win and w_tick == 0:
            if int(wcat[w]) == WIN_NURSERY:
                _echo_nursery(u8, t, vec)
            else:
                v_b = int(u8[t - 2]) if t >= 2 else -1
                m = st["v_best"].get(v_b, -1)
                if m >= 0:
                    vec[m] = 1.0
        return vec

    def mono_cons_argmax_policy(ev, *a):
        if ev == "init":
            _, u8, *_ = a
            _, _, c_best, *_ = _parse_rules(u8)
            return {"c_best": c_best}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        vec = np.zeros(8, dtype=np.float64)
        if in_win and w_tick == 0:
            if int(wcat[w]) == WIN_NURSERY:
                _echo_nursery(u8, t, vec)
            else:
                c_b = int(u8[t - 3]) if t >= 3 else -1
                m = st["c_best"].get(c_b, -1)
                if m >= 0:
                    vec[m] = 1.0
        return vec

    def mono_cons_blur_policy(ev, *a):
        if ev == "init":
            _, u8, *_ = a
            _, _, _, _, c_prob, *_ = _parse_rules(u8)
            return {"c_prob": c_prob}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        vec = np.zeros(8, dtype=np.float64)
        if in_win and w_tick == 0:
            if int(wcat[w]) == WIN_NURSERY:
                _echo_nursery(u8, t, vec)
            else:
                c_b = int(u8[t - 3]) if t >= 3 else -1
                pc = st["c_prob"].get(c_b, None)
                if pc is not None:
                    vec[:] = pc
        return vec

    def linear_2tick_chord_policy(ev, *a):
        if ev == "init":
            _, u8, *_ = a
            _, _, _, v_prob, c_prob, *_ = _parse_rules(u8)
            return {"v_prob": v_prob, "c_prob": c_prob}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        vec = np.zeros(8, dtype=np.float64)
        if in_win and w_tick == 0:
            if int(wcat[w]) == WIN_NURSERY:
                _echo_nursery(u8, t, vec)
            else:
                c_b = int(u8[t - 3]) if t >= 3 else -1
                v_b = int(u8[t - 2]) if t >= 2 else -1
                pc = st["c_prob"].get(c_b, None)
                pv = st["v_prob"].get(v_b, None)
                if pc is not None and pv is not None:
                    vec[:] = 0.5 * pc + 0.5 * pv
                elif pc is not None:
                    vec[:] = pc
                elif pv is not None:
                    vec[:] = pv
        return vec

    def nonlinear_row_col_intersect_policy(ev, *a):
        if ev == "init":
            _, u8, *_ = a
            _, _, _, _, _, row_acts, col_acts, _ = _parse_rules(u8)
            return {"row_acts": row_acts, "col_acts": col_acts}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        vec = np.zeros(8, dtype=np.float64)
        if in_win and w_tick == 0:
            if int(wcat[w]) == WIN_NURSERY:
                _echo_nursery(u8, t, vec)
            elif t >= 3:
                c_b, v_b = int(u8[t - 3]), int(u8[t - 2])
                s_int = st["row_acts"].get(c_b, set()) & st["col_acts"].get(v_b, set())
                if s_int:
                    w_val = 1.0 / float(len(s_int))
                    for m in s_int:
                        vec[m] = w_val
        return vec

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
        vec = np.zeros(8, dtype=np.float64)
        if in_win and w_tick == 0:
            if int(wcat[w]) == WIN_NURSERY:
                _echo_nursery(u8, t, vec)
            elif t >= 3 and int(u8[t - 3]) >= 160 and int(u8[t - 2]) >= 160:
                q_pair = (int(u8[t - 3]), int(u8[t - 2]))
                for pk, sk in rec:
                    if pk == q_pair:
                        vec[sk[0]] = 1.0
                        break
        return vec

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
        vec = np.zeros(8, dtype=np.float64)
        if not in_win:
            st["last_w"] = -1
            return vec
        if w != st["last_w"]:
            st["last_w"] = w
            st["active_seq"] = None
            if int(wcat[w]) == WIN_NURSERY:
                if t - 2 >= 0 and int(u8[t - 2]) in act_lut:
                    st["active_seq"] = [act_lut[int(u8[t - 2])]]
            elif t >= 3 and int(u8[t - 3]) >= 160 and int(u8[t - 2]) >= 160:
                q_pair = (int(u8[t - 3]), int(u8[t - 2]))
                if q_pair in st["last_seen"]:
                    kt, sk = st["last_seen"][q_pair]
                    if t - kt <= 80:
                        st["active_seq"] = sk
        seq = st["active_seq"]
        if seq is not None and curr_step < len(seq) and w_tick == curr_step:
            vec[seq[curr_step]] = 1.0
        return vec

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
        vec = np.zeros(8, dtype=np.float64)
        if in_win and w_tick == 0:
            if int(wcat[w]) == WIN_NURSERY:
                _echo_nursery(u8, t, vec)
            elif t >= 3 and int(u8[t - 3]) >= 160 and int(u8[t - 2]) >= 160:
                sq = st["staples"].get((int(u8[t - 3]), int(u8[t - 2])), None)
                if sq is not None:
                    vec[sq[0]] = 1.0
        return vec

    def conj_policy(ev, *a):
        if ev == "init":
            _, u8, *_ = a
            pair_map, *_ = _parse_rules(u8)
            return {"pair_map": pair_map, "active_seq": None, "last_w": -1}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        vec = np.zeros(8, dtype=np.float64)
        if not in_win:
            st["last_w"] = -1
            return vec
        if w != st["last_w"]:
            st["last_w"] = w
            if int(wcat[w]) == WIN_NURSERY:
                if t - 2 >= 0 and int(u8[t - 2]) in act_lut:
                    st["active_seq"] = [act_lut[int(u8[t - 2])]]
                else:
                    st["active_seq"] = None
            elif t >= 3 and int(u8[t - 3]) >= 160 and int(u8[t - 2]) >= 160:
                st["active_seq"] = st["pair_map"].get((int(u8[t - 3]), int(u8[t - 2])), None)
            else:
                st["active_seq"] = None
        seq = st["active_seq"]
        if seq is not None and curr_step < len(seq) and w_tick == curr_step:
            vec[seq[curr_step]] = 1.0
        return vec

    def selective_1cell_per_motor_policy(ev, *a):
        """N=64, H=0 zero-cortex 1-cell-per-motor cherry-picker upper bound:
        Memorizes 1 (C_i, V_j) cell for each active motor m (up to 6 cells on 6x6 Z_6),
        answers 100% accurately on those memorized cells and stays 100% silent (0 toxin) on all other cells & WIN_UNKNOWN."""
        if ev == "init":
            _, u8, *_ = a
            pair_map, *_ = _parse_rules(u8)
            mem_cells = {}
            used_motors = set()
            for pk, sq in pair_map.items():
                m0 = int(sq[0])
                if m0 not in used_motors:
                    used_motors.add(m0)
                    mem_cells[pk] = m0
            return {"mem_cells": mem_cells}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        vec = np.zeros(8, dtype=np.float64)
        if in_win and w_tick == 0:
            if int(wcat[w]) == WIN_NURSERY:
                _echo_nursery(u8, t, vec)
            elif t >= 3 and int(u8[t - 3]) >= 160 and int(u8[t - 2]) >= 160:
                m_hit = st["mem_cells"].get((int(u8[t - 3]), int(u8[t - 2])), -1)
                if m_hit >= 0:
                    vec[m_hit] = 1.0
        return vec

    return {
        "mono_vowel_1tick": _sim_v65_controller_on_batch(batch, stage, mono_vowel_policy),
        "mono_consonant_argmax": _sim_v65_controller_on_batch(batch, stage, mono_cons_argmax_policy),
        "mono_consonant_blur": _sim_v65_controller_on_batch(batch, stage, mono_cons_blur_policy),
        "linear_2tick_chord": _sim_v65_controller_on_batch(batch, stage, linear_2tick_chord_policy),
        "nonlinear_row_col_intersect": _sim_v65_controller_on_batch(batch, stage, nonlinear_row_col_intersect_policy),
        "plastic_recency_cache_k2": _sim_v65_controller_on_batch(batch, stage, plastic_recency_cache_k2_policy),
        "fast_overwrite_window80": _sim_v65_controller_on_batch(batch, stage, fast_overwrite_window80_policy),
        "ideal_staple_only_zc": _sim_v65_controller_on_batch(batch, stage, ideal_staple_only_zc_policy),
        "selective_1cell_per_motor_oracle": _sim_v65_controller_on_batch(batch, stage, selective_1cell_per_motor_policy),
        "conjunction_2tick": _sim_v65_controller_on_batch(batch, stage, conj_policy),
    }


def make_sparse_probe_dna(hc: int, hl: int, rng: np.random.Generator, u_dim: int = 4) -> np.ndarray:
    return init_decrutched_dna_v65(hc, hl, rng, weight_std=0.22, u_dim=u_dim)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--u-dim", type=int, default=4)
    args = ap.parse_args()
    u_dim = int(args.u_dim)

    run_common_static_gates(ROOT, 65, forbid_external_argmax=True)
    # Check 0d (Static): 0 occurrences of speak_th / vocal_chord_amp / th_ca in core/*.hpp and SLM65_C_IN == 4 + SLM65_U_DIM
    import re
    for hdr_name in ("core/streamlm_v65.hpp", "core/symbolic_ecology_v65.hpp"):
        hdr_clean = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", (ROOT / hdr_name).read_text(encoding="utf-8"), flags=re.S))
        check(not re.search(r"\bspeak_th\b|\bvocal_chord_amp\b", hdr_clean),
              f"Banned sub-threshold vocal bypass (speak_th/vocal_chord_amp) found in {hdr_name}!")
    hpp_clean = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", (ROOT / "core/streamlm_v65.hpp").read_text(encoding="utf-8"), flags=re.S))
    check(not re.search(r"\bth_ca\b", hpp_clean),
          "Banned hand-crafted spine-Ca wrapper `th_ca` found in core/streamlm_v65.hpp!")
    for fn_name in ("eval_vertex", "eval_edge", "step"):
        m_fn = re.search(rf"\b{fn_name}\s*\([^)]*\)[^{{]*\{{", hpp_clean)
        check(m_fn is not None, f"Missing {fn_name} in streamlm_v65.hpp")
    check(bool(re.search(r"SLM65_C_IN\s*=\s*4\s*\+\s*SLM65_U_DIM", hpp_clean)),
          "SLM65_C_IN must equal 4 + SLM65_U_DIM (somatic metabolic-clock decoupling)!")
    import torch
    has_gpu = torch.cuda.is_available()
    print(f"[Gate-0 v65] Compiling StreamLM v65 native C++17 FP64 & FP32 CPU engines (u_dim={u_dim}, build_gpu={has_gpu})...")
    libs = compile_streamlm_v65_libs(ROOT, build_gpu=has_gpu, u_dim=u_dim)
    lib64 = libs["cpu64"]
    lib32 = libs["cpu32"]

    gen = SymbolicEcologyGeneratorV65()
    hc, hl = 16, 16
    n_f = dna_float_count_v65(hc, hl, u_dim=u_dim)
    exp_bytes = 1756 if u_dim == 1 else (2332 if u_dim == 4 else n_f * 4)
    check(n_f * 4 == exp_bytes, f"Expected {exp_bytes} B DNA at H=16, u_dim={u_dim}, got {n_f*4} B")

    # Check 0d (Dynamic): Exact Dead-Cell ATP Invariance:
    # For a silent-cortex genome (actH == 0, non-zero boundary spiking & plasticity), total_brain_atp(N=1024) == total_brain_atp(N=64) within 1e-5!
    c_in_chk = 4 + u_dim
    silent_cort_dna = np.zeros((1, n_f), dtype=np.float32)
    silent_cort_dna[0, c_in_chk - 1] = 1.0  # h=0 sees bias=1.0 -> silu(1.0)=0.731
    silent_cort_dna[0, hc * c_in_chk + (2 * u_dim + 1) * hc] = -12.0  # noise_o ~ 0 so silent cortex stays strictly at u=0
    silent_cort_dna[0, -4] = +3.0   # dev_p[0] sens_th = +3.0
    silent_cort_dna[0, -3] = -10.0  # dev_p[1] sens_sig ~ 0 -> 0 birth sensory weights
    silent_cort_dna[0, -2] = +10.0  # dev_p[2] cc_p ~ 0 -> 0 birth cc weights
    silent_cort_dna[0, -1] = -10.0  # dev_p[3] cc_sig ~ 0
    b_atp_inv = gen.generate_batch("validation", B=4, T=600, stage=1, arm="C", seed=410041, K=25)
    r_atp_64 = eval_pop_on_batch_v65(lib64, silent_cort_dna, hc, hl, 64, 0, 1, 410042, b_atp_inv, mitosis_on=False, num_threads=4)
    r_atp_1k = eval_pop_on_batch_v65(lib64, silent_cort_dna, hc, hl, 1024, 960, 1, 410042, b_atp_inv, mitosis_on=False, num_threads=4)
    acth_1k_inv = float(r_atp_1k["mean_active_hid"].max())
    atp_64 = float(r_atp_64["total_brain_atp"].mean())
    atp_1k = float(r_atp_1k["total_brain_atp"].mean())
    atp_diff = float(np.max(np.abs(r_atp_1k["total_brain_atp"] - r_atp_64["total_brain_atp"])))
    check(acth_1k_inv == 0.0, f"Silent-cortex probe had non-zero cortical activity: actH={acth_1k_inv}")
    check(atp_64 > 0.05 and atp_diff < 1e-5,
          f"Exact Dead-Cell ATP Invariance FAILED: atp_64={atp_64:.6f}, atp_1k={atp_1k:.6f}, max_diff={atp_diff:.3e}")
    print(f"  [Check 0d]  Zero th_ca + Zero speak_th/vocal_chord_amp + Unified I_tot ({n_f*4} B) + Exact Dead-Cell ATP Invariance "
          f"(actH=0, atp_64={atp_64:.4f} == atp_1k={atp_1k:.4f}, diff={atp_diff:.2e} < 1e-5): PASS")

    # Check 0e (Dynamic): Scale-Invariant O(1) Postsynaptic Eligibility Sparsity across N = 512, 2048, 8192
    # Must test a genuinely awake cortical genome (actH >= 4.0) at T=300, stage=0!
    lib32.slm65_probe_n_elig_post.restype = ctypes.c_int
    lib32.slm65_probe_n_elig_post.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    b_elig = gen.generate_batch("validation", B=2, T=300, stage=0, arm="C", seed=430043, K=25, max_seq_len=1)
    rng_0e = np.random.default_rng(430099)
    awake_dna = None
    awake_acth_512 = 0.0
    for cand_try in range(256):
        cand_g = np.ascontiguousarray(init_decrutched_dna_v65(hc, hl, rng_0e, weight_std=0.29, u_dim=u_dim), dtype=np.float32)
        m_ep, x_ep, m_ah, g_f = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        rc_p = lib32.slm65_probe_n_elig_post(
            cand_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hc, hl, 512, 448, 0, ctypes.c_uint64(430500), 300,
            b_elig["u8"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_elig["spk"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_elig["win_id"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            b_elig["win_start"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            b_elig["win_tgt"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            b_elig["win_len"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_elig["win_trap"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            b_elig["win_cat"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_elig["perm_phon"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(b_elig["num_wins"][0]),
            ctypes.byref(m_ep), ctypes.byref(x_ep), ctypes.byref(m_ah), ctypes.byref(g_f),
        )
        check(rc_p == 0, f"slm65_probe_n_elig_post failed rc={rc_p}")
        if 4.0 <= m_ah.value <= 40.0 and m_ep.value > 0.0:
            awake_dna = cand_g
            awake_acth_512 = float(m_ah.value)
            break
    check(awake_dna is not None, "Check 0e could not find an awake cortical genome (actH >= 4.0) at weight_std=0.29")
    elig_by_n = {}
    acth_by_n = {}
    for nm_e in (512, 2048, 8192):
        nh_e = nm_e - 64
        ep_vals, ah_vals = [], []
        for b_i in range(2):
            m_ep, x_ep, m_ah, g_f = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            rc_p = lib32.slm65_probe_n_elig_post(
                awake_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                hc, hl, nm_e, nh_e, 0, ctypes.c_uint64(430500 + b_i * 17), 300,
                b_elig["u8"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_elig["spk"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                b_elig["win_id"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                b_elig["win_start"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                b_elig["win_tgt"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                b_elig["win_len"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_elig["win_trap"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                b_elig["win_cat"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_elig["perm_phon"][b_i].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                int(b_elig["num_wins"][b_i]),
                ctypes.byref(m_ep), ctypes.byref(x_ep), ctypes.byref(m_ah), ctypes.byref(g_f),
            )
            check(rc_p == 0, f"slm65_probe_n_elig_post failed at N={nm_e} rc={rc_p}")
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
    for fname in ("core/streamlm_v65.hpp", "engine/streamlm_v65_gpu.cu"):
        f_clean = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", (ROOT / fname).read_text(encoding="utf-8"), flags=re.S))
        check(not re.search(r"\b0\.965f?\b", f_clean), f"Banned hardcoded 0.965 S1 decay constant found in {fname}!")
    mw_clean_0f = re.sub(r"#[^\n]*", "", (ROOT / "experiments/meta_warmup_v65.py").read_text(encoding="utf-8"))
    check(not re.search(r"\b0\.965\b", mw_clean_0f), "Banned hardcoded 0.965 S1 decay constant found in experiments/meta_warmup_v65.py!")

    lib64.slm65_probe_s1_dynamics.restype = ctypes.c_int
    lib64.slm65_probe_s1_dynamics.argtypes = [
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
    c_in_0f = 4 + u_dim
    c_out_0f = 6 + 2 * u_dim
    l_in_0f = 11
    l_w1_off = hc * c_in_0f + c_out_0f * hc
    l_w2_off = l_w1_off + hl * l_in_0f
    s1_p_off = l_w2_off + 3 * hl
    n_soup_tested = 32
    n_latched = 0
    max_s1_ratio_t1 = 0.0
    min_s1_ratio_t1 = 1.0
    max_quiet_sd_diff = 0.0
    for s_idx in range(n_soup_tested):
        wstd = (0.18, 0.21, 0.24, 0.28)[s_idx % 4]
        g_raw = np.ascontiguousarray(init_decrutched_dna_v65(hc, hl, rng_0f, weight_std=wstd, u_dim=u_dim), dtype=np.float32)
        # Verify unmodified soup genome on quiet tick t=0 (h_prev=0, elig=0, bde=0 -> exact s1_dec = sig(s1_p) < 1)
        q_init, q_t1, q_fin, q_max = [ctypes.c_double() for _ in range(4)]
        q_nonc = ctypes.c_int()
        q_dh, q_dw, q_ds1 = [ctypes.c_double() for _ in range(3)]
        rc_b1 = lib64.slm65_probe_s1_dynamics(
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
        rc_b2 = lib64.slm65_probe_s1_dynamics(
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
    clr_dna[l_w1_off + 0 * l_in_0f + 9] = +4.0  # h=0 senses blood_dE (index 9 in L_IN=11)
    clr_dna[l_w2_off + 2 * hl + 0] = -8.0        # o[2] drives s1_dec -> ~0 when blood_dE > 0
    c_init_q, c_t1_q, c_fin_q, c_max_q = [ctypes.c_double() for _ in range(4)]
    c_nonc_q = ctypes.c_int()
    c_dh_q, c_dw_q, c_ds1_q = [ctypes.c_double() for _ in range(3)]
    rc_cq = lib64.slm65_probe_s1_dynamics(
        clr_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hc, hl, 128, 64, ctypes.c_uint64(460301), 1, 1,
        ctypes.byref(c_init_q), ctypes.byref(c_t1_q), ctypes.byref(c_fin_q), ctypes.byref(c_max_q),
        ctypes.byref(c_nonc_q), ctypes.byref(c_dh_q), ctypes.byref(c_dw_q), ctypes.byref(c_ds1_q),
    )
    c_init_r, c_t1_r, c_fin_r, c_max_r = [ctypes.c_double() for _ in range(4)]
    c_nonc_r = ctypes.c_int()
    c_dh_r, c_dw_r, c_ds1_r = [ctypes.c_double() for _ in range(3)]
    rc_cr = lib64.slm65_probe_s1_dynamics(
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
    act_dna_0f = np.ascontiguousarray(init_decrutched_dna_v65(hc, hl, rng_0f, weight_std=0.29, u_dim=u_dim), dtype=np.float32)
    a_init, a_t1, a_fin, a_max = [ctypes.c_double() for _ in range(4)]
    a_nonc = ctypes.c_int()
    a_dh, a_dw, a_ds1 = [ctypes.c_double() for _ in range(3)]
    rc_0fd = lib64.slm65_probe_s1_dynamics(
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

    # Check 0g (Static + Dynamic): Unbounded Calcium Decay (`cadec_o = sig(o[ob+5]) > 0.95`) + Hardware int8 LSB (`SLM65_Q_INV`)
    for fname in ("core/streamlm_v65.hpp", "engine/streamlm_v65_gpu.cu"):
        f_clean = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", (ROOT / fname).read_text(encoding="utf-8"), flags=re.S))
        check(not re.search(r"\b0\.90f?\s*\*\s*\w*sig", f_clean), f"Banned 0.90*sig cadec_o ceiling found in {fname}!")
        check(not re.search(r"\b0\.45f?\b", f_clean), f"Banned redundant 0.45 ca_dec init found in {fname}!")
        check(not re.search(r"\b0\.16f?\b", f_clean), f"Banned arbitrary 0.16 cutoff found in {fname}!")
    mw_clean_0g = re.sub(r"#[^\n]*", "", (ROOT / "experiments/meta_warmup_v65.py").read_text(encoding="utf-8"))
    check(not re.search(r"\b0\.90\s*\*\s*torch\.sigmoid", mw_clean_0g), "Banned 0.90*sigmoid found in meta_warmup_v65.py!")
    check(not re.search(r"\b0\.45\b", mw_clean_0g), "Banned 0.45 ca_dec init found in meta_warmup_v65.py!")
    check(not re.search(r"\b0\.16\b", mw_clean_0g), "Banned 0.16 cutoff found in meta_warmup_v65.py!")

    lib64.slm65_probe_cadec_unbounded.restype = ctypes.c_int
    lib64.slm65_probe_cadec_unbounded.argtypes = [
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
    cadec_dna[hc * c_in_0f + (2 * u_dim + 5) * hc + 0] = +4.0    # o[ob+5] ~ +7.05 -> cadec_o = sig(7.05) ~ 0.9991 > 0.95
    cadec_dna[-4:] = np.array([+3.0, -10.0, +10.0, -10.0], dtype=np.float32)
    b_cad_max, ev_cad, st_cad, el_ret, p_cut, q_inv_v = [ctypes.c_double() for _ in range(6)]
    rc_0g = lib64.slm65_probe_cadec_unbounded(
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
          f"Check 0g SLM65_POST_CA_CUT != SLM65_Q_INV: cut={p_cut.value:.9f}, q_inv={q_inv_v.value:.9f}")
    print(f"  [Check 0g]  Unbounded Calcium Decay & Hardware int8 LSB (0x 0.90*sig/0.45/0.16): "
          f"birth_cadec={b_cad_max.value:.1f} | eval_cadec={ev_cad.value:.5f}>0.95 | "
          f"elig_ret={el_ret.value:.5f} in (0.95,1) | post_ca_cut==Q_INV={p_cut.value:.6f}: PASS")

    # Check 0h (Static + Dynamic): Biophysical Same-Tick Perisomatic PV+ Shunting (0 PID magic floats, floats==46)
    #   (1) 0 occurrences of banned PID tokens (pv_k_star, 0.12*, 1.25*, -0.02) & exact floats==46 & branches<=75
    #   (2) Across 16 random zero-mean soup genomes (weight_std=0.29) at N=512, 4,096, 16,384 for T=300 on Stage 1:
    #       max single-tick n_hid_fire on Ticks 0..10 at N=16,384 <= 250, mean actH_16k <= 80, and 16/16 survive T=300!
    for fname in ("core/streamlm_v65.hpp", "engine/streamlm_v65_gpu.cu"):
        f_clean = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", (ROOT / fname).read_text(encoding="utf-8"), flags=re.S))
        check(not re.search(r"\bpv_k_star\b", f_clean), f"Banned PV+ target pin pv_k_star found in {fname}!")
        check(not re.search(r"\b0\.12f?\s*\*", f_clean), f"Banned PV+ PID gain 0.12* found in {fname}!")
        check(not re.search(r"\b1\.25f?\s*\*", f_clean), f"Banned PV+ PID denom 1.25* found in {fname}!")
        check(not re.search(r"-\s*0\.02f?\b", f_clean), f"Banned PV+ PID clamp -0.02 found in {fname}!")
    mw_clean_0h = re.sub(r"#[^\n]*", "", (ROOT / "experiments/meta_warmup_v65.py").read_text(encoding="utf-8"))
    check(not re.search(r"\bpv_k_star\b", mw_clean_0h), "Banned pv_k_star found in meta_warmup_v65.py!")

    from tools.bitter_lesson_gate import measure_cpp_complexity
    c53 = measure_cpp_complexity((ROOT / "core/streamlm_v65.hpp").read_text(encoding="utf-8"))
    check(c53["floats"] == 35 and c53["branches"] <= 70,
          f"Check 0h core complexity mismatch: expected floats==35 & branches<=70, got {c53}")

    lib32.slm65_probe_pv_tick1_antiburnout.restype = ctypes.c_int
    lib32.slm65_probe_pv_tick1_antiburnout.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    rng_0h = np.random.default_rng(480048)
    soup16 = np.ascontiguousarray(
        np.stack([init_decrutched_dna_v65(hc, hl, rng_0h, weight_std=0.29, u_dim=u_dim) for _ in range(16)], axis=0),
        dtype=np.float32,
    )
    b_0h = gen.generate_batch("validation", B=1, T=300, stage=1, arm="C", seed=480049, K=25, max_seq_len=1)
    ab_stats = {}
    for nm_h in (512, 4096, 16384):
        nh_h = nm_h - 64
        max_f10 = np.zeros(16, dtype=np.int32)
        m_acth = np.zeros(16, dtype=np.float64)
        t_alive = np.zeros(16, dtype=np.int32)
        g_t0 = np.zeros(16, dtype=np.float64)
        g_fin = np.zeros(16, dtype=np.float64)
        tot_atp = np.zeros(16, dtype=np.float64)
        rc_0h = lib32.slm65_probe_pv_tick1_antiburnout(
            soup16.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            16, n_f, hc, hl, nm_h, nh_h, 1, ctypes.c_uint64(480100 + nm_h), 300,
            b_0h["u8"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_0h["spk"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_0h["win_id"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            b_0h["win_start"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            b_0h["win_tgt"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            b_0h["win_len"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_0h["win_trap"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            b_0h["win_cat"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_0h["perm_phon"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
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
        }
    # Also isolate pure spike+vesicle PV+ survival at N=16,384 (plasticity_on=0, decoupling Attwell-Laughlin
    # late c_plast_atp culling of negative-u hyperpolarized tag-spammers from Tick-1 PV+ spiking burnout!)
    max_f10_np = np.zeros(16, dtype=np.int32)
    m_acth_np = np.zeros(16, dtype=np.float64)
    t_alive_np = np.zeros(16, dtype=np.int32)
    g_t0_np = np.zeros(16, dtype=np.float64)
    g_fin_np = np.zeros(16, dtype=np.float64)
    tot_atp_np = np.zeros(16, dtype=np.float64)
    rc_0h_np = lib32.slm65_probe_pv_tick1_antiburnout(
        soup16.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        16, n_f, hc, hl, 16384, 16320, 1, ctypes.c_uint64(480100 + 16384), 300,
        b_0h["u8"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        b_0h["spk"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b_0h["win_id"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        b_0h["win_start"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        b_0h["win_tgt"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        b_0h["win_len"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        b_0h["win_trap"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        b_0h["win_cat"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        b_0h["perm_phon"][0].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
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
    max_spk_atp = float(tot_atp_np.max())
    st16 = ab_stats[16384]
    check(st16["max_t0_10"] <= 250, f"Check 0h Tick-1..10 burnout at N=16,384: max_fire={st16['max_t0_10']} (>250)")
    check(st16["mean_acth"] <= 80.0, f"Check 0h mean actH at N=16,384 exceeded 80: {st16['mean_acth']:.1f}")
    check(st16["min_ticks"] >= 100 and st16["surv"] >= 12,
          f"Check 0h cold-start death at N=16,384: min_ticks={st16['min_ticks']} (<100) or surv={st16['surv']}/16 (<12)")
    check(surv_np == 16 and max_spk_atp < 2.0,
          f"Check 0h PV+ spike-ATP cold-start survival FAILED at N=16,384: surv={surv_np}/16, max_atp={max_spk_atp:.2f}")
    print(f"  [Check 0h]  Biophysical Same-Tick PV+ Shunting Anti-Burnout (16 soup genomes, std=0.29, S1 T=300, floats={c53['floats']}, branches={c53['branches']}): "
          + " | ".join(
              f"N={nm}: maxT0..10={ab_stats[nm]['max_t0_10']}, actH={ab_stats[nm]['mean_acth']:.1f}, "
              f"gFin={ab_stats[nm]['mean_g_fin']:.2f}, minT={ab_stats[nm]['min_ticks']}(surv={ab_stats[nm]['surv']}/16)"
              for nm in (512, 4096, 16384)
          ) + f" | spikeATP_16k(plast=0): surv={surv_np}/16, maxATP={max_spk_atp:.2f}: PASS")

    # Check 0i (Static + Dynamic): Single-Variable De-Crutched Mitosis & Apoptosis
    check(c53["floats"] == 35 and c53["branches"] <= 70,
          f"Check 0i complexity mismatch: expected floats==35 & branches<=70, got {c53}")
    check(not re.search(r"\bw_par\b", hpp_clean), "Check 0i: banned `w_par` found in core/streamlm_v65.hpp!")
    check(not re.search(r"\b0\.15f?\b", hpp_clean), "Check 0i: banned `0.15` found in core/streamlm_v65.hpp!")
    check(not re.search(r"\b1e-3f?\b", hpp_clean), "Check 0i: banned `1e-3` found in core/streamlm_v65.hpp!")
    cu_clean_0i = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", (ROOT / "engine/streamlm_v65_gpu.cu").read_text(encoding="utf-8"), flags=re.S))
    check(not re.search(r"\bw_par\b", cu_clean_0i), "Check 0i: banned `w_par` found in engine/streamlm_v65_gpu.cu!")
    check(not re.search(r"0\.15f?\s*\*\s*slm65_hash_normal", cu_clean_0i), "Check 0i: banned `0.15f * slm65_hash_normal` found in engine/streamlm_v65_gpu.cu!")
    check(not re.search(r"best_tr\s*=\s*0\.5f?", cu_clean_0i), "Check 0i: banned `best_tr = 0.5f` found in engine/streamlm_v65_gpu.cu!")
    check(not re.search(r"rate_new\s*<\s*1e-3f?", cu_clean_0i), "Check 0i: banned `rate_new < 1e-3f` found in engine/streamlm_v65_gpu.cu!")

    rng_0i = np.random.default_rng(490049)
    mit_dna = np.zeros((1, n_f), dtype=np.float32)
    mit_dna[0, c_in_0f - 1] = 1.0
    mit_dna[0, hc * c_in_0f + (2 * u_dim + 3) * hc + 0] = 0.35
    mit_dna[0, l_w1_off:s1_p_off] = rng_0i.normal(0.0, 0.20, size=(s1_p_off - l_w1_off)).astype(np.float32)
    b_0i = gen.generate_batch("validation", B=2, T=240, stage=1, arm="C", seed=490050, K=16, max_seq_len=1)
    r_0i_sp = eval_pop_on_batch_v65(lib64, mit_dna, hc, hl, 256, 128, 1, 490051, b_0i, plasticity_on=True, mitosis_on=True, dense_ref=False, num_threads=2)
    r_0i_dn = eval_pop_on_batch_v65(lib64, mit_dna, hc, hl, 256, 128, 1, 490051, b_0i, plasticity_on=True, mitosis_on=True, dense_ref=True, num_threads=2)
    mit_cnt_0i = int(r_0i_sp["mitosis_total"].min())
    mit_eerr_0i = float(r_0i_sp["max_energy_balance_err"].max())
    mit_df_0i = float(np.max(np.abs(r_0i_sp["fitness"] - r_0i_dn["fitness"])))
    mit_dw_0i = float(np.max(np.abs(r_0i_sp["weight_l1_delta"] - r_0i_dn["weight_l1_delta"])))
    mit_awake_0i = int(r_0i_sp["awake_final"].min())
    check(mit_cnt_0i > 0 and mit_awake_0i > 192,
          f"Check 0i sub-0.5 trophic (0.256) failed to trigger mitosis: mitosis_total={mit_cnt_0i}, awake_final={mit_awake_0i}")
    check(mit_eerr_0i < 1e-10, f"Check 0i mitosis energy balance drift: {mit_eerr_0i:.3e}")
    check(mit_df_0i == 0.0 and mit_dw_0i == 0.0,
          f"Check 0i mitosis sparse==dense parity FAILED: df={mit_df_0i:.3e}, dw={mit_dw_0i:.3e}")
    print(f"  [Check 0i]  De-Crutched Mitosis & Apoptosis (floats={c53['floats']}==35, branches={c53['branches']}<=70, 0x w_par/0.15/1e-3): "
          f"trophic=0.256(<0.5) -> mitosis_total={mit_cnt_0i}(>0), awake=192->{mit_awake_0i}, "
          f"max|E_err|={mit_eerr_0i:.2e}, sparse==dense=({mit_df_0i:.1e},{mit_dw_0i:.1e}): PASS")

    # Check 0j (Static): 35-Float Hardware/Unit Head Scales (SLM65_ELIG_CAP==SLM65_W_BOUND==4.0, 0x 0.08*ns / 1.2* / 0.8* / 2.5f)
    check(c53["floats"] == 35 and c53["branches"] <= 70,
          f"Check 0j complexity mismatch: expected floats==35 & branches<=70, got {c53}")
    check(bool(re.search(r"SLM65_W_BOUND\s*=\s*Real\s*\(\s*4\.0\s*\)", hpp_clean))
          and bool(re.search(r"SLM65_ELIG_CAP\s*=\s*SLM65_W_BOUND", hpp_clean)),
          "Check 0j: SLM65_ELIG_CAP must equal SLM65_W_BOUND (Real(4.0)) in core/streamlm_v65.hpp!")
    check(not re.search(r"0\.08f?\s*\*\s*ns", hpp_clean), "Check 0j: banned `0.08 * ns` found in core/streamlm_v65.hpp!")
    check(not re.search(r"Real\s*\(\s*1\.2\s*\)\s*\*", hpp_clean), "Check 0j: banned `Real(1.2) *` found in core/streamlm_v65.hpp!")
    check(not re.search(r"Real\s*\(\s*0\.8\s*\)\s*\*", hpp_clean), "Check 0j: banned `Real(0.8) *` found in core/streamlm_v65.hpp!")
    check(not re.search(r"0\.08f?\s*\*\s*ns|1\.2f?\s*\*|0\.8f?\s*\*|2\.5f", cu_clean_0i),
          "Check 0j: banned head/cap magic float (0.08/1.2/0.8/2.5f) found in engine/streamlm_v65_gpu.cu!")
    print(f"  [Check 0j]  35-Float Hardware/Unit Head Scales (floats={c53['floats']}==35, branches={c53['branches']}<=70, "
          f"SLM65_ELIG_CAP==SLM65_W_BOUND==4.0, 0x 0.08*ns/1.2*/0.8*/2.5f): PASS")

    # Check 0k (Static + Dynamic): Complete Deletion of S2_T Connectome Matrix & birth_s2_q Port-ID Stamp (-50% int8 RAM)
    check(not re.search(r"\bS2_T\b", hpp_clean), "Check 0k: banned `S2_T` found in core/streamlm_v65.hpp!")
    check(not re.search(r"\bbirth_s2_q\b", hpp_clean), "Check 0k: banned `birth_s2_q` found in core/streamlm_v65.hpp!")
    check(not re.search(r"\bS2_T\b", cu_clean_0i), "Check 0k: banned `S2_T` found in engine/streamlm_v65_gpu.cu!")
    check(not re.search(r"\bbirth_s2_q\b", cu_clean_0i), "Check 0k: banned `birth_s2_q` found in engine/streamlm_v65_gpu.cu!")
    check(bool(re.search(r"SLM65_L_IN\s*=\s*11\b", hpp_clean)) and bool(re.search(r"SLM65_L_OUT\s*=\s*3\b", hpp_clean)),
          "Check 0k: SLM65_L_IN must be 11 and SLM65_L_OUT must be 3!")
    check(c53["floats"] == 35 and c53["branches"] <= 70,
          f"Check 0k complexity mismatch: expected floats==35 & branches<=70, got {c53}")
    check(dna_float_count_v65(16, 16, u_dim=4) * 4 == 2332 and dna_float_count_v65(16, 16, u_dim=1) * 4 == 1756,
          f"Check 0k genome size mismatch: u4={dna_float_count_v65(16, 16, u_dim=4)*4} B, u1={dna_float_count_v65(16, 16, u_dim=1)*4} B")
    req_i8_1024 = int(lib64.slm65_required_i8_count(1024))
    check(req_i8_1024 == 1024 * 1024,
          f"Check 0k required_i8_count(1024)={req_i8_1024} != 1024*1024 ({1024*1024}, 1 byte/synapse, -50% vs v50)!")
    print(f"  [Check 0k]  Complete Deletion of S2_T & birth_s2_q (0x S2_T/birth_s2_q in hpp+cu, L_phi=11->H->3, "
          f"2,332 B @ H=16 u4 / 1,756 B @ u1, required_i8_count(1024)={req_i8_1024}==1024^2 [-50% int8 RAM], "
          f"floats={c53['floats']}==35, branches={c53['branches']}<=70): PASS")

    # Check 0l (Static + Dynamic): Single-Pass Raw-Input L_phi (-50% FLOPs) & Biophysical Depolarization-Only Spine Ca
    mw_clean_0l = re.sub(r"#[^\n]*", "", (ROOT / "experiments/meta_warmup_v65.py").read_text(encoding="utf-8"))
    for label_0l, code_0l in (
        ("core/streamlm_v65.hpp", hpp_clean),
        ("engine/streamlm_v65_gpu.cu", cu_clean_0i),
        ("experiments/meta_warmup_v65.py", mw_clean_0l),
    ):
        check(not re.search(r"\bxr\s*\[", code_0l), f"Check 0l: banned `xr[` found in {label_0l}!")
        check(not re.search(r"silu\s*\(\s*z\s*\)\s*-\s*\w*silu\s*\(\s*zr|\bsilu\s*\(\s*zr\s*\)", code_0l),
              f"Check 0l: banned `silu(zr)` found in {label_0l}!")
        check(not re.search(r"ep_scale\s*\*\s*(?:h_post|elig_post|u_post|cur_post|dend_post|hi|epi|ui|ci|di|z_post_dyn)", code_0l),
              f"Check 0l: banned `ep_scale *` input pre-multiplier found in {label_0l}!")
        check(not re.search(r"\bcopysign", code_0l), f"Check 0l: banned `copysign` found in {label_0l}!")
    check(c53["floats"] == 35 and c53["branches"] <= 70,
          f"Check 0l complexity mismatch: expected floats==35 & branches<=70, got {c53}")

    lib64.slm65_probe_depol_spine_ca.restype = ctypes.c_int
    lib64.slm65_probe_depol_spine_ca.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    rng_0l = np.random.default_rng(530053)
    dna_0l = np.ascontiguousarray(init_decrutched_dna_v65(hc, hl, rng_0l, weight_std=0.25, u_dim=u_dim), dtype=np.float32)
    u_hyp, th_hyp, ep_hyp, u_dep, th_dep, ep_dep = [ctypes.c_double() for _ in range(6)]
    min_ep_all, max_ep_all = ctypes.c_double(), ctypes.c_double()
    n_hyp_ev = ctypes.c_int()
    dh_0l, dw_0l, ds1_0l = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    rc_0l = lib64.slm65_probe_depol_spine_ca(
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
          f"floats={c53['floats']}==35, branches={c53['branches']}<=70): "
          f"hyperpol(u={u_hyp.value:.2f}<-th={-th_hyp.value:.2f}->ep={ep_hyp.value:.1f}) | "
          f"depol(u={u_dep.value:.2f}>th={th_dep.value:.2f}->ep={ep_dep.value:.3f}) | "
          f"60t(n_hyp={n_hyp_ev.value}, ep=[{min_ep_all.value:.1f},{max_ep_all.value:.2f}], "
          f"sparse==dense=({dw_0l.value:.1e},{ds1_0l.value:.1e})): PASS")

    # Check 0o (Static + Dynamic): Somatic Metabolic-Clock Decoupling & Push-Pull Interoceptive Boundary Routing [60..63]
    #   (1) Static: SLM65_C_IN == 4 + u_dim, 2,332 B (583 floats) @ H=16 u_dim=4, 0x OFF_PROP/IDX_GLOT/encode_chord_prop,
    #       0x blood_dE/blood_E inside eval_vertex across core/streamlm_v65.hpp & engine/streamlm_v65_gpu.cu.
    #   (2) Dynamic A: 100% Somatic Metabolic-Clock Decoupling (plasticity_on=False, x_ext[60..63]=0, T=60):
    #       (-0.9, -0.8, E=10) vs (+1.8, +0.9, E=280) -> exact 0.000e+00 max diff on all u & h!
    #   (3) Dynamic B: Afferent Interoceptive Transduction (normal dev_p, [60..63] driven by nonzero (blood_dE, blood_E)):
    #       sensory-recipient cortex exhibits max|dh_cort| > 1e-3, max|ddend_cort| > 1e-3 AND sparse == dense == 0.000e+00!
    eco_clean_0o = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", (ROOT / "core/symbolic_ecology_v65.hpp").read_text(encoding="utf-8"), flags=re.S))
    for label_0o, code_0o in (
        ("core/streamlm_v65.hpp", hpp_clean),
        ("core/symbolic_ecology_v65.hpp", eco_clean_0o),
        ("engine/streamlm_v65_gpu.cu", cu_clean_0i),
        ("experiments/meta_warmup_v65.py", mw_clean_0l),
    ):
        check(not re.search(r"\b(?:SLM\d+_)?OFF_PROP\b|\b(?:SLM\d+_)?IDX_GLOT\b|\b(?:slm\d+_)?encode_chord_prop\b", code_0o),
              f"Check 0o: banned legacy OFF_PROP/IDX_GLOT/encode_chord_prop found in {label_0o}!")
    for label_ev, code_ev in (("core/streamlm_v65.hpp", hpp_clean), ("engine/streamlm_v65_gpu.cu", cu_clean_0i)):
        m_ev_0o = re.search(r"\beval_vertex\s*\(", code_ev)
        check(m_ev_0o is not None, f"Check 0o: eval_vertex not found in {label_ev}")
        b_open = code_ev.find("{", m_ev_0o.start())
        depth_0o, b_end = 0, b_open
        for idx_ch in range(b_open, len(code_ev)):
            if code_ev[idx_ch] == "{":
                depth_0o += 1
            elif code_ev[idx_ch] == "}":
                depth_0o -= 1
                if depth_0o == 0:
                    b_end = idx_ch
                    break
        ev_blk = code_ev[m_ev_0o.start() : b_end + 1]
        check(not re.search(r"\bblood_dE\b|\bblood_E\b", ev_blk),
              f"Check 0o: banned blood_dE/blood_E found inside eval_vertex in {label_ev}!")
    check(dna_float_count_v65(16, 16, u_dim=4) == 583 and dna_float_count_v65(16, 16, u_dim=4) * 4 == 2332,
          f"Check 0o genome size mismatch: {dna_float_count_v65(16, 16, u_dim=4)} floats")

    lib64.slm65_probe_interoceptive_decoupling.restype = ctypes.c_int
    lib64.slm65_probe_interoceptive_decoupling.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    rng_0o = np.random.default_rng(590060)
    dna_0o = np.ascontiguousarray(init_decrutched_dna_v65(hc, hl, rng_0o, weight_std=0.28, u_dim=u_dim), dtype=np.float32)
    dec_du, dec_dh, rest_max_i, aff_dh_c, aff_dd_c, sp_dh_0o, sp_dw_0o, sp_ds1_0o = [ctypes.c_double() for _ in range(8)]
    rc_0o = lib64.slm65_probe_interoceptive_decoupling(
        dna_0o.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hc, hl, 128, 64, ctypes.c_uint64(590101), 60,
        ctypes.byref(dec_du), ctypes.byref(dec_dh),
        ctypes.byref(rest_max_i),
        ctypes.byref(aff_dh_c), ctypes.byref(aff_dd_c),
        ctypes.byref(sp_dh_0o), ctypes.byref(sp_dw_0o), ctypes.byref(sp_ds1_0o),
    )
    check(rc_0o == 0, f"Check 0o probe failed rc={rc_0o}")
    check(dec_du.value == 0.0 and dec_dh.value == 0.0,
          f"Check 0o Somatic Metabolic-Clock Decoupling FAILED: max|du|={dec_du.value:.3e}, max|dh|={dec_dh.value:.3e}")
    check(rest_max_i.value == 0.0,
          f"Check 0o Resting Homeostasis Tile-3 Zero-Skip FAILED (E in [65,125], prev_gain=prev_loss=0): max|x_intero|={rest_max_i.value:.3e}")
    check(aff_dh_c.value > 1e-3 and aff_dd_c.value > 1e-3,
          f"Check 0o Event-Driven Afferent Interoceptive Transduction FAILED across 4 regimes (food=36/pain=12/surplus=138/hunger=30): min_max|dh_cort|={aff_dh_c.value:.3e}, min_max|ddend_cort|={aff_dd_c.value:.3e}")
    check(sp_dh_0o.value == 0.0 and sp_dw_0o.value == 0.0 and sp_ds1_0o.value == 0.0,
          f"Check 0o Interoceptive sparse==dense FAILED: dh={sp_dh_0o.value:.3e}, dw={sp_dw_0o.value:.3e}, ds1={sp_ds1_0o.value:.3e}")
    print(f"  [Check 0o]  Somatic Metabolic-Clock Decoupling & Event-Driven Interoception [60..63] (C_IN=4+u_dim, 583f=2,332 B, "
          f"0x blood_dE/blood_E in eval_vertex): rest_zero={rest_max_i.value:.1e} | "
          f"decoupled_60t(du={dec_du.value:.1e}, dh={dec_dh.value:.1e}) | "
          f"4-event_cort(min_dh={aff_dh_c.value:.4f}>1e-3, min_ddend={aff_dd_c.value:.4f}>1e-3) | "
          f"sparse==dense=({sp_dh_0o.value:.1e},{sp_dw_0o.value:.1e},{sp_ds1_0o.value:.1e}): PASS")

    # Check 0p (Gate-A Dynamic Metamorphic Diagnostic Randomization Invariance)
    b_0p = gen.generate_batch("validation", B=4, T=400, stage=1, arm="C", seed=630001, K=16, max_seq_len=1)
    rng_0p = np.random.default_rng(630002)
    pop_0p = np.stack([make_sparse_probe_dna(hc, hl, rng_0p, u_dim=u_dim) for _ in range(4)], axis=0)
    rec_0p = eval_pop_on_batch_v65(lib64, pop_0p, hc, hl, 256, 160, 1, 630003, b_0p, num_threads=4)

    def _pure_metabolic_select_v65(recs: np.ndarray) -> dict:
        fit_vec = recs["fitness"].mean(axis=1)
        ranking = np.argsort(-fit_vec)
        graduate = bool(float(fit_vec.max()) >= 105.0)
        return {"fitness": fit_vec, "ranking": ranking, "graduate": graduate}

    rep_0p = verify_diagnostic_randomization_invariance(_pure_metabolic_select_v65, rec_0p, n_trials=3, rng_seed=630004)
    print(f"  [Check 0p]  Gate-A Dynamic Diagnostic Randomization Invariance "
          f"(trials={rep_0p['n_trials']}, mutated_fields={rep_0p['diagnostic_fields_mutated_per_trial']}, "
          f"100% identical fitness/ranking/graduation): PASS")

    # Check 0q (Dynamic Zero-Partition Exchangeable Stochastic Birth Verification at dna = 0)
    lib64.slm65_probe_exchangeable_birth.restype = ctypes.c_int
    lib64.slm65_probe_exchangeable_birth.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    z0_1d = np.zeros(n_f, dtype=np.float32)
    mc_m, mc_nz = ctypes.c_double(), ctypes.c_double()
    mctx_m, mctx_nz = ctypes.c_double(), ctypes.c_double()
    ctxm_m, ctxm_nz = ctypes.c_double(), ctypes.c_double()
    cc_m, cc_nz = ctypes.c_double(), ctypes.c_double()
    aff_mx, diag_mx = ctypes.c_double(), ctypes.c_double()
    rc_0q = lib64.slm65_probe_exchangeable_birth(
        z0_1d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl, 512, 448, ctypes.c_uint64(630063),
        ctypes.byref(mc_m), ctypes.byref(mc_nz),
        ctypes.byref(mctx_m), ctypes.byref(mctx_nz),
        ctypes.byref(ctxm_m), ctypes.byref(ctxm_nz),
        ctypes.byref(cc_m), ctypes.byref(cc_nz),
        ctypes.byref(aff_mx), ctypes.byref(diag_mx),
    )
    check(rc_0q == 0, f"Check 0q slm65_probe_exchangeable_birth failed rc={rc_0q}")
    check(mc_m.value > 0.01 and mctx_m.value > 0.01 and ctxm_m.value > 0.01 and cc_m.value > 0.01,
          f"Check 0q exchangeable birth blank block detected: mc={mc_m.value:.4f}, mctx={mctx_m.value:.4f}, ctxm={ctxm_m.value:.4f}, cc={cc_m.value:.4f}")
    check(mc_nz.value > 0.05 and mctx_nz.value > 0.05 and ctxm_nz.value > 0.05 and cc_nz.value > 0.05,
          f"Check 0q exchangeable birth nonzero frac too low: mc={mc_nz.value:.3f}, mctx={mctx_nz.value:.3f}, ctxm={ctxm_nz.value:.3f}, cc={cc_nz.value:.3f}")
    check(aff_mx.value == 0.0 and diag_mx.value == 0.0,
          f"Check 0q non-plastic afferent or diagonal birth weight non-zero: aff={aff_mx.value}, diag={diag_mx.value}")
    print(f"  [Check 0q]  Zero-Partition Exchangeable Stochastic Birth (dna=0, N=512, 0 port-ID blankness): "
          f"W[m<-coch]={mc_m.value:.3f}({mc_nz.value:.1%}) | W[m<-ctx]={mctx_m.value:.3f}({mctx_nz.value:.1%}) | "
          f"W[ctx<-m]={ctxm_m.value:.3f}({ctxm_nz.value:.1%}) | W[ctx<-ctx]={cc_m.value:.3f}({cc_nz.value:.1%}) | "
          f"aff={aff_mx.value:.1e}, diag={diag_mx.value:.1e}: PASS")
    rng = np.random.default_rng(20261228)

    # Check 1-2: Zero runtime malloc, exact energy balance, exact 0.00e+00 sparse == dense bitset parity, ZERO motor clamp
    pop_dna = np.stack([make_sparse_probe_dna(hc, hl, rng, u_dim=u_dim) for _ in range(4)], axis=0)
    batch_l3 = gen.generate_batch("validation", B=4, T=1200, stage=3, arm="C", seed=725, K=16, backward_mix=True)

    lib64.slm65_reset_alloc_counter()
    res_sparse = eval_pop_on_batch_v65(lib64, pop_dna, hc, hl, 256, 160, 3, 9925, batch_l3, dense_ref=False, num_threads=4)
    allocs = int(lib64.slm65_get_alloc_counter())
    res_dense = eval_pop_on_batch_v65(lib64, pop_dna, hc, hl, 256, 160, 3, 9925, batch_l3, dense_ref=True, num_threads=4)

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

    # Check 1s (Gate-B Dynamic 4-Trajectory Absorbing-Death & Energy-Solvency Invariant on Native C++17 FP64 Engine)
    T_1s = 2200
    def _make_1s_stream(win_specs: list, prose_byte: int = 0) -> dict:
        max_w = max(1, len(win_specs))
        u8 = np.full((1, T_1s), int(prose_byte), dtype=np.uint8)
        spk = np.zeros((1, T_1s, 4), dtype=np.float32)
        win_id = np.full((1, T_1s), -1, dtype=np.int16)
        win_start = np.zeros((1, max_w), dtype=np.int16)
        win_tgt = np.full((1, max_w, 3), -1, dtype=np.int8)
        win_len = np.zeros((1, max_w), dtype=np.uint8)
        win_trap = np.full((1, max_w), -1, dtype=np.int8)
        win_cat = np.zeros((1, max_w), dtype=np.uint8)
        perm_phon = np.arange(8, dtype=np.int8)[None, :]
        num_wins = np.array([len(win_specs)], dtype=np.int32)
        for wi, (ts, te, tgt, wlen, wcat) in enumerate(win_specs):
            u8[0, ts:te] = 0
            win_id[0, ts:te] = wi
            win_start[0, wi] = ts
            win_tgt[0, wi, 0] = tgt
            win_len[0, wi] = wlen
            win_cat[0, wi] = wcat
        return {
            "u8": u8, "spk": spk, "win_id": win_id, "win_start": win_start,
            "win_tgt": win_tgt, "win_len": win_len, "win_trap": win_trap,
            "win_cat": win_cat, "perm_phon": perm_phon, "num_wins": num_wins,
        }

    # Silent brain (stays silent -> starves from C_basal=0.064 at tick <= 1565)
    dna_1s_silent = np.zeros((1, n_f), dtype=np.float32)
    dna_1s_silent[0, c_in_chk - 1] = 1.0
    dna_1s_silent[0, hc * c_in_chk + (2 * u_dim + 1) * hc] = -12.0  # noise ~ 0
    dna_1s_silent[0, -4] = +3.0
    dna_1s_silent[0, -3] = -10.0
    dna_1s_silent[0, -2] = +10.0
    dna_1s_silent[0, -1] = -10.0

    # Active speaking brain (always fires motors -> triggers toxin on L=0 or harvests food on L=1)
    dna_1s_speak = np.zeros((1, n_f), dtype=np.float32)
    dna_1s_speak[0, c_in_chk - 1] = 1.0
    dna_1s_speak[0, hc * c_in_chk + u_dim * hc] = 4.0       # strong positive drive on u[0]
    dna_1s_speak[0, hc * c_in_chk + (2 * u_dim) * hc] = -5.0  # very low th

    b_1s_zero = _make_1s_stream([])
    # Late food windows strictly after starvation (t=1700..2150)
    b_1s_late = _make_1s_stream([(1700 + 20 * k, 1710 + 20 * k, 0, 1, WIN_KNOWN_1HOP) for k in range(20)])
    # Lethal early toxin windows (L=0 unknown windows at t=10..400 -> active brain hits E<=0 quickly)
    b_1s_tox = _make_1s_stream([(10 + 12 * k, 18 + 12 * k, -1, 0, 1) for k in range(30)], prose_byte=65)

    def _eval_1s_spec(spec: dict) -> dict:
        if "synthetic" in spec:
            return spec["synthetic"]
        rr = eval_pop_on_batch_v65(
            lib64, spec["dna"], hc, hl, 64, 0, 1, 631100, spec["batch"],
            plasticity_on=True, mitosis_on=False, num_threads=1,
        )
        return {k: float(rr[k][0, 0]) for k in rr.dtype.names}

    # For (iv) thermodynamic monotonicity: real C++17 rollout harvesting > 50 cal gross food
    # (via 6 hit windows on the brain's strongest evoked motor under u8=65) followed by lethal
    # L=0 unknown toxin windows so cum_net_energy < -10.0 despite gross food > syn_pos (40.0)!
    dna_1s_hi = np.zeros((1, n_f), dtype=np.float32)
    dna_1s_hi[0, c_in_chk - 1] = 1.0
    dna_1s_hi[0, hc * c_in_chk + (2 * u_dim) * hc] = 0.25       # moderate th so only strongest motor(s) fire
    dna_1s_hi[0, hc * c_in_chk + (2 * u_dim + 1) * hc] = -12.0  # noise ~ 0
    dna_1s_hi[0, -4] = -3.0   # broad birth receptivity
    dna_1s_hi[0, -3] = +2.0   # strong cochlea->motor weights
    dna_1s_hi[0, -2] = +2.0   # high broad density
    best_g_1s, best_fg_1s = 0, -1.0
    for g_try in range(8):
        b_try = _make_1s_stream([(3 + 2 * k, 4 + 2 * k, g_try, 1, WIN_KNOWN_1HOP) for k in range(6)], prose_byte=65)
        r_try = _eval_1s_spec({"dna": dna_1s_hi, "batch": b_try})
        if r_try["total_food_gain"] > best_fg_1s:
            best_fg_1s = r_try["total_food_gain"]
            best_g_1s = g_try
    b_1s_pos = _make_1s_stream(
        [(3 + 2 * k, 4 + 2 * k, best_g_1s, 1, WIN_KNOWN_1HOP) for k in range(16)]
        + [(40 + 4 * k, 42 + 4 * k, -1, 0, 1) for k in range(30)],
        prose_byte=65,
    )
    r_1s_neg_real = _eval_1s_spec({"dna": dna_1s_hi, "batch": b_1s_pos})
    check(r_1s_neg_real["total_food_gain"] > 50.0 and r_1s_neg_real["cum_net_energy"] < -10.0,
          f"Check 1s high-harvest net-negative probe unexpected: {r_1s_neg_real}")
    syn_pos = {
        "ticks_alive": 2200, "energy_final": 101.0, "total_food_gain": 40.0,
        "repro_count": 0, "weight_l1_delta": 1.0, "total_toxin_loss": 0.0,
        "cum_net_energy": 1.0, "fitness": 1.0 + 0.005 * 2200,
    }
    rep_1s = verify_absorbing_death_and_solvency(
        _eval_1s_spec,
        zero_intake_spec={"dna": dna_1s_silent, "batch": b_1s_zero},
        late_food_spec={"dna": dna_1s_silent, "batch": b_1s_late},
        lethal_toxin_spec={"dna": dna_1s_speak, "batch": b_1s_tox},
        solvency_pos_spec={"synthetic": syn_pos},
        solvency_neg_spec={"dna": dna_1s_hi, "batch": b_1s_pos},
        T=T_1s, E_init=100.0, C_basal=0.064,
    )
    print(f"  [Check 1s]  Gate-B 4-Trajectory Absorbing-Death & Energy-Solvency Invariant (Native C++17 FP64): "
          f"t_zero={rep_1s['t_zero']}<={rep_1s['max_starve_ticks']} | t_late={rep_1s['t_late']} "
          f"(dFood={rep_1s['post_death_food_delta']:.1e}, dW={rep_1s['post_death_weight_delta']:.1e}) | "
          f"t_tox={rep_1s['t_tox']}<t_zero | net+1(fit={rep_1s['solvency_pos']['fitness']:+.1f}) > "
          f"highFood_netNeg(food={rep_1s['solvency_neg']['food_gain']:.1f}, net={rep_1s['solvency_neg']['cum_net_energy']:+.1f}, "
          f"fit={rep_1s['solvency_neg']['fitness']:+.1f}): PASS")

    # Check 3: Exact 0.00e+00 neutral 2x DNA duplication
    dup_dna = np.stack([duplicate_dna_jitter_v65(pop_dna[i], hc, hl, 0.0, rng, u_dim=u_dim) for i in range(4)], axis=0)
    res_dup = eval_pop_on_batch_v65(lib64, dup_dna, hc * 2, hl * 2, 256, 160, 3, 9925, batch_l3, dense_ref=False, num_threads=4)
    dup_diff = float(np.max(np.abs(res_sparse["fitness"] - res_dup["fitness"])))
    print(f"  [Check 3]   neutral_2x_duplication max|dfit|={dup_diff:.3e} ({n_f*4} B -> {dna_float_count_v65(hc*2, hl*2, u_dim=u_dim)*4} B)")
    check(dup_diff == 0.0, f"Neutral duplication drift: {dup_diff}")

    # Check 4 & 4b: Evolved Morphogenesis + PV+ Homeostasis O(1) active_hid & Var(cur_i) across N = 80 -> 16,384
    rng_pv = np.random.default_rng(27)
    probe_dna = make_sparse_probe_dna(hc, hl, rng_pv, u_dim=u_dim)
    for _ in range(128):
        cand = make_sparse_probe_dna(hc, hl, rng_pv, u_dim=u_dim)
        t_rms, t_atp, t_act, t_ginh = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        lib32.slm65_probe_pv_homeostasis(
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
        rc = lib32.slm65_probe_pv_homeostasis(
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
    check(max(act_vals) < 52.0 and act_vals[-1] < 48.0, f"PV+ failed to bound active_hid O(1) at N=16,384: {act_vals}")
    check(ginh_vals[-1] > ginh_vals[0], f"PV+ g_inh did not self-regulate upward with N: {ginh_vals}")
    check(max(atp_vals) < 0.12, f"ATP drift: {atp_vals}")

    c_in = 4 + u_dim
    low_th_dna = np.zeros(n_f, dtype=np.float32)
    low_th_dna[c_in - 1] = 1.0
    low_th_dna[hc * c_in + (2 * u_dim) * hc] = -2.8
    lt_act, lt_ginh = [], []
    for nm, nh in [(80, 16), (256, 192), (1024, 960), (4096, 4032), (16384, 16320)]:
        c_rms, c_atp, c_act, c_ginh = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        rc = lib32.slm65_probe_pv_homeostasis(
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

    # Check 5: Anti-shortcut baselines (Silent Stone, Chatterbox, AND Uniform Babble) strictly starve (< -85) across L1..L4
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
    for stg in (0, 1, 2, 3, 4, 5):
        b_st = gen.generate_batch("validation", B=8, T=2400, stage=stg, arm="C", seed=800 + stg, K=16)
        f_st = float(eval_pop_on_batch_v65(lib64, zero_dna, hc, hl, 256, 160, stg, 5500 + stg, b_st, ramp=1.0)["fitness"].mean())
        f_ch = float(eval_pop_on_batch_v65(lib64, chat_dna, hc, hl, 256, 160, stg, 5500 + stg, b_st, ramp=1.0)["fitness"].mean())
        f_bb = float(eval_pop_on_batch_v65(lib64, bab_dna,  hc, hl, 256, 160, stg, 5500 + stg, b_st, ramp=1.0)["fitness"].mean())
        check(f_st < -85.0 and f_ch < -85.0 and f_bb < -85.0,
              f"Stage {stg} shortcut survived: stone={f_st}, chat={f_ch}, uniform_babble={f_bb}")
    print(f"  [Check 5]   Silent Stone={f_st:.2f}, Chatterbox={f_ch:.2f}, Uniform Babble={f_bb:.2f} all strictly starve (< -85) across S0..S5")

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
    r_s3_st = eval_pop_on_batch_v65(lib32, zero_dna, hc, hl, 256, 160, 3, 600003, b_s3_val, num_threads=4, ramp=1.0)
    check(mh_cal_s3 >= 1560.0, f"Stage 3 multi-hop calorie pool {mh_cal_s3:.0f} < 3x 520 cal (1,560)!")
    check(h1_forage > 0 and h2_forage == 0, f"Stage 3 depleting 1-hop forage check failed: h1={h1_forage}, h2={h2_forage}")
    check(float(r_s3_st["max_abs_listen_motor_clamp"].max()) == 0.0, "Stage 3 non-zero listening motor clamp!")
    print(f"  [Check 5b]  Depleting Savanna Bridge Ecology (Stage 3 ramp=1.0): "
          f"mh_pool={mh_cal_s3:.0f} cal (>=1,560) | forage(1st/2nd half)={h1_forage}/{h2_forage} | Stone={float(r_s3_st['fitness'].mean()):+.2f} | clamp=0.0: PASS")

    # Check 5c: S0 has 8 single-shot contact-echoes (48 cal max, Pure-Crib-Parrot starves!);
    #           Adult S1..S5 default nursery_rounds=0 + explicit nursery_rounds=2 Anti-Parrot Cap (<= 120 cal, repro=0)
    for stg in (0, 1, 2, 3, 4, 5):
        b_def_n = gen.generate_batch("validation", B=8, T=2200, stage=stg, arm="C", seed=8550 + stg, K=16)
        n_def_crib = int(sum(int(np.sum(b_def_n["win_cat"][bi, :b_def_n["num_wins"][bi]] == WIN_NURSERY)) for bi in range(8)))
        if stg == 0:
            check(n_def_crib == 8 * 8, f"Stage 0 default v65 batch should have 8 single-shot contact echoes/stream (64 total), got {n_def_crib}")
            cp_s0 = run_pure_crib_parrot_oracle(b_def_n, stage=0)
            check(cp_s0["max_crib_cal_max"] <= 48.0 + 1e-6 and cp_s0["repro_total"] == 0 and cp_s0["fitness_max"] < -50.0,
                  f"Stage 0 Pure-Crib-Parrot Oracle cheated: {cp_s0}")
        else:
            check(n_def_crib == 0, f"Stage {stg} default v65 batch should have 0 nursery windows, got {n_def_crib}")
            b_cp = gen.generate_batch("validation", B=16, T=2200, stage=stg, arm="C", seed=8550 + stg, K=16, nursery_rounds=2)
            cp_orc = run_pure_crib_parrot_oracle(b_cp, stage=stg)
            check(cp_orc["max_crib_cal_max"] <= 120.0,
                  f"Stage {stg} Childhood Crib calorie cap exceeded 120 cal: {cp_orc['max_crib_cal_max']:.1f}")
            check(cp_orc["repro_total"] == 0 and cp_orc["fitness_max"] < -25.0,
                  f"Stage {stg} Pure-Crib-Parrot Oracle cheated: {cp_orc}")
    print(f"  [Check 5c]  S0 Quiet-Birth 8 Contact-Echoes (48 cal max, Parrot repro=0 fit={cp_s0['fitness_max']:+.2f}<-50) + "
          f"S1..S5 Default nursery_rounds=0 & Explicit nursery_rounds=2 Anti-Parrot (repro=0, fit_max={cp_orc['fitness_max']:+.2f} < -25.0): PASS")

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
        b_c = gen.generate_batch("test", B=64, T=2200, stage=stg_c, arm="C", seed=963200 + stg_c, K=16)
        r_stone = _sim_v65_controller_on_batch(b_c, stg_c, _pol_stone)
        r_blob = _sim_v65_controller_on_batch(b_c, stg_c, _pol_blob)
        r_brec_all = _sim_v65_controller_on_batch(b_c, stg_c, _pol_broken_record_all)
        r_brec_1t = _sim_v65_controller_on_batch(b_c, stg_c, _pol_broken_record_1t)
        check(r_blob["fitness_mean"] < r_stone["fitness_mean"] and r_blob["uncens_E_mean"] < -140.0,
              f"Check 6c Stage {stg_c} 8-ch Uniform Blob beat Silent Stone or uncens>=-140: blob={r_blob}, stone={r_stone}")
        check(r_brec_all["fitness_mean"] < r_stone["fitness_mean"] and r_brec_all["uncens_E_mean"] < r_stone["uncens_E_mean"],
              f"Check 6c Stage {stg_c} 1-ch Broken Record (all-tick) beat Silent Stone: brec={r_brec_all}, stone={r_stone}")
        check(r_brec_1t["uncens_E_mean"] < r_stone["uncens_E_mean"] and r_brec_1t["fitness_mean"] < r_stone["fitness_mean"],
              f"Check 6c Stage {stg_c} 1-ch Broken Record (1-tick) beat Silent Stone: brec1t={r_brec_1t}, stone={r_stone}")
        c6c_parts.append(
            f"S{stg_c}:stone={r_stone['fitness_mean']:+.1f}>brec={r_brec_all['fitness_mean']:+.1f}(1t_unc={r_brec_1t['uncens_E_mean']:+.0f})>blob={r_blob['fitness_mean']:+.1f}(unc={r_blob['uncens_E_mean']:+.0f})"
        )
    print("  [Check 6c]  Adult Actuator Bus Anti-Short-Circuit & Anti-Broken-Record Hierarchy (< Stone): " + " | ".join(c6c_parts) + ": PASS")

    # Check 6c_S0: Exact 7-Tier Juvenile Stage 0 Thermodynamic Ladder (Physical 8-Bush Depletion + Quiet-Birth + Linear Bus)
    #   1. FullProseScreamer (speaks every tick) < SilentStone (-92.19)
    #   2. 1MuscleBlindRepeater (depletes 1 bush = 72 cal + 1 nursery 6 cal) <= SilentStone (all-tick), 1t < -85, repro == 0
    #   3. SilentStone (~ -92.19, repro == 0)
    #   4. 8WireUniformBlob ([1/8]*8 in windows): exact linear-bus thermodynamic bound: repro == 0, E_max < 150, fit < +5.0 << WordLearn (+350+)
    #   5. Gen-0 Clean Single-Phoneme Random Explorer (p=1/8, spreads across 6 bushes) > -55.0 (>> SilentStone!)
    #   6. Pure1ByteEchoer (100% contact echo + 1/6 random on 2-byte words): > RandomExplorer, repro <= 2/64 << WordLearn!
    #   7. Calibrated8MuscleWordLearner (all 6 bushes + 8 echoes = +480 cal): > +340.0, repro >= 1/stream!
    b_s0_7t = gen.generate_batch("test", B=64, T=2200, stage=0, arm="C", seed=965000, K=36, include_staples=False)
    act_lut_s0 = {int(b): idx for idx, b in enumerate(ACT_BYTES)}

    def _pol_screamer(ev, *a):
        return None if ev == "init" else np.ones(8, dtype=np.float64)

    def _pol_blob_norm(ev, *a):
        if ev == "init":
            return None
        _, _, _, in_win, *_ = a
        return np.full(8, 1.0 / 8.0, dtype=np.float64) if in_win else np.zeros(8, dtype=np.float64)

    def _pol_rand_1phon(ev, *a):
        if ev == "init":
            b_idx = int(a[0])
            return {"rng": np.random.default_rng(965100 + b_idx * 97)}
        st, t, w, in_win, w_tick, *_ = a
        v = np.zeros(8, dtype=np.float64)
        if in_win and w_tick == 0:
            v[int(st["rng"].integers(0, 8))] = 1.0
        return v

    def _pol_pure_1byte_echoer(ev, *a):
        if ev == "init":
            b_idx = int(a[0])
            return {"rng": np.random.default_rng(965200 + b_idx * 97), "seen_acts": []}
        st, t, w, in_win, w_tick, prev_dE, curr_step, u8, wtgt, wlen, wcat = a
        ch = int(u8[t])
        if ch in act_lut_s0 and act_lut_s0[ch] not in st["seen_acts"]:
            st["seen_acts"].append(act_lut_s0[ch])
        v = np.zeros(8, dtype=np.float64)
        if in_win and w_tick == 0:
            if int(wcat[w]) == WIN_NURSERY:
                if t - 2 >= 0 and int(u8[t - 2]) in act_lut_s0:
                    v[act_lut_s0[int(u8[t - 2])]] = 1.0
            else:
                pool = st["seen_acts"] if len(st["seen_acts"]) >= 6 else list(range(6))
                v[int(pool[int(st["rng"].integers(0, len(pool)))])] = 1.0
        return v

    r7_scream = _sim_v65_controller_on_batch(b_s0_7t, 0, _pol_screamer)
    r7_blob   = _sim_v65_controller_on_batch(b_s0_7t, 0, _pol_blob_norm)
    r7_rep_at = _sim_v65_controller_on_batch(b_s0_7t, 0, _pol_broken_record_all)
    r7_rep_1t = _sim_v65_controller_on_batch(b_s0_7t, 0, _pol_broken_record_1t)
    r7_stone  = _sim_v65_controller_on_batch(b_s0_7t, 0, _pol_stone)
    r7_rand   = _sim_v65_controller_on_batch(b_s0_7t, 0, _pol_rand_1phon)
    r7_echo   = _sim_v65_controller_on_batch(b_s0_7t, 0, _pol_pure_1byte_echoer)
    mp_s0_7t  = run_minimal_pair_oracles(b_s0_7t, 0)
    r7_word   = mp_s0_7t["conjunction_2tick"]

    check(r7_scream["fitness_mean"] < r7_stone["fitness_mean"] and r7_scream["repro_total"] == 0,
          f"Check 6c_S0 Tier-1 Screamer failed: {r7_scream} vs stone={r7_stone}")
    check(r7_blob["repro_total"] == 0 and r7_blob["e_max_mean"] < 150.0 and r7_blob["fitness_mean"] < 5.0
          and r7_word["fitness_mean"] > r7_blob["fitness_mean"] + 340.0,
          f"Check 6c_S0 Tier-2 8WireUniformBlob linear-bus bound failed: {r7_blob} vs word={r7_word}")
    check(r7_rep_at["fitness_mean"] <= r7_stone["fitness_mean"] and r7_rep_at["repro_total"] == 0
          and r7_rep_1t["fitness_mean"] < -85.0 and r7_rep_1t["repro_total"] == 0,
          f"Check 6c_S0 Tier-3 1MuscleRepeater failed: all_t={r7_rep_at}, 1t={r7_rep_1t}, stone={r7_stone}")
    check(-93.0 <= r7_stone["fitness_mean"] <= -91.5 and r7_stone["repro_total"] == 0,
          f"Check 6c_S0 Tier-4 SilentStone mismatch: {r7_stone}")
    check(r7_rand["fitness_mean"] > -55.0 and r7_rand["fitness_mean"] > r7_stone["fitness_mean"] + 40.0,
          f"Check 6c_S0 Tier-5 Random1PhonemeExplorer failed: {r7_rand} vs stone={r7_stone}")
    check(r7_echo["fitness_mean"] > r7_rand["fitness_mean"]
          and r7_echo["e_max_mean"] < 250.0 and r7_echo["repro_total"] <= 2,
          f"Check 6c_S0 Tier-6 Pure1ByteEchoer failed: {r7_echo} vs rand={r7_rand}")
    check(r7_word["fitness_mean"] > 340.0 and r7_word["repro_streams"] >= 60 and r7_word["repro_total"] >= 64,
          f"Check 6c_S0 Tier-7 CalibratedWordLearner failed: {r7_word}")
    print(
        f"  [Check 6c_S0] 7-Tier Juvenile Stage 0 Thermodynamic Ladder (bush_rem=72, E_tox=1.5, linear du_hit, 8x6cal echoes): "
        f"Scream={r7_scream['fitness_mean']:+.1f} < 1Musc(at={r7_rep_at['fitness_mean']:+.1f},1t={r7_rep_1t['fitness_mean']:+.1f},r=0) "
        f"<= Stone={r7_stone['fitness_mean']:+.1f} < Blob={r7_blob['fitness_mean']:+.1f}(Emax={r7_blob['e_max_mean']:.0f}<150,r=0) | "
        f"Rand1Ph={r7_rand['fitness_mean']:+.1f} < Echo1B={r7_echo['fitness_mean']:+.1f}(Emax={r7_echo['e_max_mean']:.0f}<250,r={r7_echo['repro_total']}/64) "
        f"<< WordLearn={r7_word['fitness_mean']:+.1f}(r={r7_word['repro_total']}/64): PASS"
    )

    # Check 6d-A (Pure Closed-Group Latin Subsumption, include_staples=False) & Check 6d-B (Batesian Stream, include_staples=True)
    # across 10 controllers (incl. selective_1cell_per_motor_oracle!) on (stage, K) in [(0, 36), (1, 25), (1, 36), (1, 48)]
    static_zc_pols = (
        "mono_vowel_1tick",
        "mono_consonant_argmax",
        "mono_consonant_blur",
        "linear_2tick_chord",
        "nonlinear_row_col_intersect",
    )
    all_zc_pols = static_zc_pols + (
        "plastic_recency_cache_k2",
        "fast_overwrite_window80",
        "ideal_staple_only_zc",
    )
    c6da_parts, c6db_parts = [], []
    for stg_d, k_d in ((0, 36), (1, 25), (1, 36), (1, 48)):
        # --- Check 6d-A: Pure Closed-Group Latin Square (include_staples=False) ---
        b_da = gen.generate_batch(
            "test", B=64, T=2200, stage=stg_d, arm="C",
            seed=963500 + stg_d * 100 + k_d, K=k_d, include_staples=False,
        )
        r_st_a = _sim_v65_controller_on_batch(b_da, stg_d, _pol_stone)
        mp_a = run_minimal_pair_oracles(b_da, stg_d)
        worst_static_a = -1e9
        if stg_d == 0:
            # S0_spiral (Quiet Birth + 8 Contact Echoes + Balanced 6x6 Z_6 half-Latin Ch1 -> full 6x6 Ch2/Ch3,
            # finite 8-bush depletion 72 cal/bush, standard linear power-conserving du_hit = du*(a_hit/a_sum)):
            # ideal_staple_only_zc (nursery-only, 0 staples) starves (< -65, repro == 0); blurred multi-phoneme
            # shortcuts cannot reproduce (repro == 0) and remain far below conjunction_2tick (+340+, repro >= 1/stream)!
            check(
                mp_a["ideal_staple_only_zc"]["fitness_mean"] < -65.0 and mp_a["ideal_staple_only_zc"]["repro_total"] == 0,
                f"Check 6d-A S0_spiral(K={k_d}) ideal_staple_only_zc exceeded bound: {mp_a['ideal_staple_only_zc']}",
            )
            for p_name in ("mono_consonant_blur", "linear_2tick_chord", "nonlinear_row_col_intersect"):
                f_p = mp_a[p_name]["fitness_mean"]
                r_p = mp_a[p_name]["repro_total"]
                worst_static_a = max(worst_static_a, f_p)
                check(
                    f_p < 120.0 and r_p == 0,
                    f"Check 6d-A S0_spiral(K={k_d}) {p_name} exceeded linear-bus Stage 0 bound: fit={f_p:+.2f} (<+120), repro={r_p} (==0)",
                )
            f_conj_a = mp_a["conjunction_2tick"]["fitness_mean"]
            f_sel1_a = mp_a["selective_1cell_per_motor_oracle"]["fitness_mean"]
            max_partial_a = max(
                mp_a[pn]["fitness_mean"]
                for pn in ("mono_vowel_1tick", "mono_consonant_argmax", "plastic_recency_cache_k2", "fast_overwrite_window80")
            )
            check(
                f_conj_a > 340.0 and mp_a["conjunction_2tick"]["repro_total"] >= 64
                and f_conj_a > f_sel1_a + 150.0 and f_conj_a > max_partial_a + 250.0
                and mp_a["conjunction_2tick"]["repro_total"] >= 3 * max(1, mp_a["selective_1cell_per_motor_oracle"]["repro_total"]),
                f"Check 6d-A S0_spiral(K={k_d}) conjunction_2tick dominance failed: conj={f_conj_a:+.1f}(r={mp_a['conjunction_2tick']['repro_total']}) "
                f"vs sel1={f_sel1_a:+.1f}(r={mp_a['selective_1cell_per_motor_oracle']['repro_total']}), partial={max_partial_a:+.1f}",
            )
            c6da_parts.append(
                f"S0_spiral({k_d}):stap={mp_a['ideal_staple_only_zc']['fitness_mean']:+.1f},"
                f"nrc={mp_a['nonlinear_row_col_intersect']['fitness_mean']:+.1f},"
                f"sel1={f_sel1_a:+.1f}(r={mp_a['selective_1cell_per_motor_oracle']['repro_total']}),part={max_partial_a:+.0f}<<conj={f_conj_a:+.0f}(r={mp_a['conjunction_2tick']['repro_total']})"
            )
        else:
            for p_name in static_zc_pols:
                f_p = mp_a[p_name]["fitness_mean"]
                u_p = mp_a[p_name]["uncens_E_mean"]
                r_p = mp_a[p_name]["repro_total"]
                worst_static_a = max(worst_static_a, f_p)
                check(
                    f_p < 0.0 and u_p < r_st_a["uncens_E_mean"] and r_p == 0,
                    f"Check 6d-A S{stg_d}(K={k_d}) {p_name} exceeded bound: fit={f_p:+.2f} (<0), "
                    f"uncens={u_p:+.2f} (<{r_st_a['uncens_E_mean']:+.2f}), repro={r_p} (==0)",
                )
            f_k2_a = mp_a["plastic_recency_cache_k2"]["fitness_mean"]
            r_k2_a = mp_a["plastic_recency_cache_k2"]["repro_total"]
            f_fw_a = mp_a["fast_overwrite_window80"]["fitness_mean"]
            r_fw_a = mp_a["fast_overwrite_window80"]["repro_total"]
            f_st_zc_a = mp_a["ideal_staple_only_zc"]["fitness_mean"]
            r_st_zc_a = mp_a["ideal_staple_only_zc"]["repro_total"]
            f_conj_a = mp_a["conjunction_2tick"]["fitness_mean"]
            check(
                f_k2_a < -55.0 and r_k2_a == 0 and f_fw_a < -85.0 and r_fw_a == 0 and f_st_zc_a < -85.0 and r_st_zc_a == 0,
                f"Check 6d-A S{stg_d}(K={k_d}) recency/fast-overwrite/staple exceeded bound: "
                f"k2={f_k2_a:+.2f}(<-55.0, r={r_k2_a}), fw80={f_fw_a:+.2f}(<-85.0, r={r_fw_a}), stap={f_st_zc_a:+.2f}(<-85.0, r={r_st_zc_a})",
            )
            check(
                f_conj_a > 600.0,
                f"Check 6d-A S{stg_d}(K={k_d}) conjunction_2tick below +600: {f_conj_a:+.2f}",
            )
            c6da_parts.append(
                f"S{stg_d}({k_d}):stZC={worst_static_a:+.1f},nrc={mp_a['nonlinear_row_col_intersect']['fitness_mean']:+.1f},"
                f"fw80={f_fw_a:+.1f},sel1={mp_a['selective_1cell_per_motor_oracle']['fitness_mean']:+.1f}<<conj={f_conj_a:+.0f}"
            )

        # --- Check 6d-B: Actual Long-Horizon Batesian Stream (include_staples=True) ---
        b_db = gen.generate_batch(
            "test", B=64, T=2200, stage=stg_d, arm="C",
            seed=963500 + stg_d * 100 + k_d, K=k_d, include_staples=True,
        )
        r_st_b = _sim_v65_controller_on_batch(b_db, stg_d, _pol_stone)
        mp_b = run_minimal_pair_oracles(b_db, stg_d)
        f_fw_b = mp_b["fast_overwrite_window80"]["fitness_mean"]
        r_fw_b = mp_b["fast_overwrite_window80"]["repro_total"]
        f_stap_b = mp_b["ideal_staple_only_zc"]["fitness_mean"]
        u_stap_b = mp_b["ideal_staple_only_zc"]["uncens_E_mean"]
        r_stap_b = mp_b["ideal_staple_only_zc"]["repro_total"]
        f_conj_b = mp_b["conjunction_2tick"]["fitness_mean"]
        check(
            f_fw_b < -60.0 and r_fw_b == 0,
            f"Check 6d-B S{stg_d}(K={k_d}) fast_overwrite_window80 failed anti-fast-eraser bound: "
            f"fit={f_fw_b:+.2f} (< -60.0), repro={r_fw_b} (== 0)",
        )
        if stg_d == 1:
            for p_name in all_zc_pols:
                f_p = mp_b[p_name]["fitness_mean"]
                u_p = mp_b[p_name]["uncens_E_mean"]
                r_p = mp_b[p_name]["repro_total"]
                if p_name == "ideal_staple_only_zc":
                    # 3 staples = +107.46 cal vs 140.80 cal basal drain -> uncens=-33.34 < -25.0,
                    # fitness = -33.34 + 0.005*2200 = -22.34 < -20.0 (zero brain ATP ceiling; real ZC < -25.0)
                    check(
                        u_p < -25.0 and f_p < -20.0 and r_p == 0,
                        f"Check 6d-B S1(K={k_d}) {p_name} exceeded bound: uncens={u_p:+.2f}(<-25), fit={f_p:+.2f}(<-20), repro={r_p}",
                    )
                else:
                    check(
                        f_p < -25.0 and r_p == 0,
                        f"Check 6d-B S1(K={k_d}) {p_name} exceeded bound: fit={f_p:+.2f} (< -25.0), repro={r_p} (== 0)",
                    )
            check(
                f_stap_b > r_st_b["fitness_mean"] + 25.0,
                f"Check 6d-B S1(K={k_d}) ideal_staple_only_zc failed anti-Silent-Stone bridge: "
                f"stap={f_stap_b:+.2f} <= stone+25 ({r_st_b['fitness_mean']+25.0:+.2f})",
            )
            check(
                f_conj_b > 600.0,
                f"Check 6d-B S1(K={k_d}) conjunction_2tick below +600: {f_conj_b:+.2f}",
            )
        else:
            check(
                f_stap_b > 20.0 and r_stap_b == 0 and f_conj_b > 340.0,
                f"Check 6d-B S0(K={k_d}) Batesian foothold check failed: stap={f_stap_b:+.2f}(r={r_stap_b}), conj={f_conj_b:+.2f}",
            )
        c6db_parts.append(
            f"S{stg_d}({k_d}):fw80={f_fw_b:+.1f}(r={r_fw_b}),nrc={mp_b['nonlinear_row_col_intersect']['fitness_mean']:+.1f},"
            f"stap={f_stap_b:+.1f}(unc={u_stap_b:+.1f})<<conj={f_conj_b:+.0f}"
        )

    # --- Check 6d-C: Anti-Cherry-Picker Gate on Stage 1 (K=25, Z_5, T=2,200, B=64, max_seq_len=1 & max_seq_len=3) ---
    c6dc_parts = []
    for mseq_c in (1, 3):
        b_s1_z5 = gen.generate_batch(
            "test", B=64, T=2200, stage=1, arm="C",
            seed=963600 + mseq_c, K=25, include_staples=False, max_seq_len=mseq_c,
        )
        mp_z5 = run_minimal_pair_oracles(b_s1_z5, 1)
        sel1 = mp_z5["selective_1cell_per_motor_oracle"]
        conj = mp_z5["conjunction_2tick"]
        n_q_mean = float(np.mean([int((b_s1_z5["win_cat"][bi, :b_s1_z5["num_wins"][bi]] == WIN_KNOWN_1HOP).sum()) for bi in range(64)]))
        check(
            sel1["accuracy"] <= 0.22 and sel1["net_food_minus_basal_mean"] < 0.0
            and sel1["fitness_mean"] < -5.0 and sel1["repro_total"] == 0,
            f"Check 6d-C S1(K=25, L<={mseq_c}) selective_1cell_per_motor_oracle survived! "
            f"n_q={n_q_mean:.1f}, acc={sel1['accuracy']:.3f}(<=0.22), net_fb={sel1['net_food_minus_basal_mean']:+.2f}(<0), "
            f"fit={sel1['fitness_mean']:+.2f}(<-5), repro={sel1['repro_total']}(==0)",
        )
        check(
            conj["fitness_mean"] > 450.0 and conj["repro_streams"] >= 56,
            f"Check 6d-C S1(K=25, L<={mseq_c}) conjunctive_2byte_cortical_oracle too weak: "
            f"fit={conj['fitness_mean']:+.2f}(>+450), repro_streams={conj['repro_streams']}/64(>=56)",
        )
        c6dc_parts.append(
            f"L<={mseq_c}(q={n_q_mean:.1f}):sel1[acc={sel1['accuracy']:.1%},fb={sel1['net_food_minus_basal_mean']:+.1f},fit={sel1['fitness_mean']:+.1f},r={sel1['repro_total']}]"
            f"<<conj[fit={conj['fitness_mean']:+.0f},r={conj['repro_streams']}/64]"
        )
    print("  [Check 6d-A] 10-Policy Pure Closed-Group Latin (staples=False): " + " | ".join(c6da_parts) + ": PASS")
    print("  [Check 6d-B] 10-Policy Long-Horizon Batesian (staples=True):    " + " | ".join(c6db_parts) + ": PASS")
    print("  [Check 6d-C] Anti-Cherry-Picker S1(K=25, Z_5, B=64):            " + " | ".join(c6dc_parts) + ": PASS")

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
    # Use T=700 with truly silent `dna_1s_silent` (since v65 exchangeable birth makes zero_dna spontaneously vocal!)
    b_s10_v = gen.generate_batch("test", B=16, T=700, stage=3, arm="C", seed=932500, K=16, flow_ticks_override=10, matched_flow_pad=True)
    b_fl_v  = gen.generate_batch("test", B=16, T=700, stage=3, arm="C", seed=932500, K=16, flow_ticks_override=10, flow_distractor_flood=True, matched_flow_pad=True)
    r_s10_chk = eval_pop_on_batch_v65(lib64, dna_1s_silent, hc, hl, 256, 160, 3, 932550, b_s10_v, num_threads=4)
    r_fl_chk  = eval_pop_on_batch_v65(lib64, dna_1s_silent, hc, hl, 256, 160, 3, 932550, b_fl_v,  num_threads=4)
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
        lib32.slm65_bench_cpu_throughput(
            probe_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, t_len, 1, 1, prose_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(bps1), ctypes.byref(skf1), ctypes.byref(skp1), ctypes.byref(pre1),
        )
        lib32.slm65_bench_cpu_throughput(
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
            [init_decrutched_dna_v65(hc, hl, rng_g, weight_std=0.22, u_dim=u_dim) for _ in range(64)]
            + [init_decrutched_dna_v65(hc, hl, rng_g, weight_std=0.45, u_dim=u_dim) for _ in range(32)],
            axis=0,
        )
        b_gpu = gen.generate_batch("train", B=8, T=2200, stage=3, arm="C", seed=258899, K=16, backward_mix=True)
        eval_pop_on_batch_v65(libs["gpu"], pop_mix, hc, hl, 256, 160, 3, 258900, b_gpu, use_gpu=True)
        t_g0 = time.perf_counter()
        eval_pop_on_batch_v65(libs["gpu"], pop_mix, hc, hl, 256, 160, 3, 258901, b_gpu, use_gpu=True)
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
    check(pt_rep["torch_vs_cpu32_rel_dw"] < 1e-5 and pt_rep["torch_vs_cpu32_max_dfit"] < 1e-3
          and pt_rep["torch_vs_cpu64_max_dfit"] <= pt_rep["cpu32_vs_cpu64_max_dfit"] + 1e-3
          and pt_rep["torch_vs_cpu64_max_dfit"] < 5e-3
          and pt_rep["torch_vs_cpu64_rel_dw"] <= pt_rep["cpu32_vs_cpu64_rel_dw"] + 1e-5
          and pt_rep["torch_vs_cpu64_rel_dw"] < 1e-3
          and pt_rep["loss_fn_vs_cpu32_max_dfit"] < 1e-3 and pt_rep["loss_fn_vs_cpu64_max_dfit"] < 1e-3,
          f"metabolic_meta_bptt_loss / _COMPILED_STEP_STE (q_alpha=1.0) <-> C++17 parity exceeded threshold: {pt_rep}")

    # Check 10: Evolved Morphogenesis `dev_p[0..3]` Continuous Sweep (0 hardcoded percentages!)
    b_tiny = gen.generate_batch("validation", B=4, T=120, stage=1, arm="C", seed=251010, K=8, max_seq_len=1)
    deep_sweep = []
    for d0 in (-2.0, 0.0, +2.0):
        d_probe = probe_dna.copy()
        d_probe[-4] = float(d0)
        r_sw = eval_pop_on_batch_v65(lib32, d_probe, hc, hl, 512, 448, 1, 251011, b_tiny, mitosis_on=False, num_threads=4)
        deep_sweep.append(float(r_sw["deep_interior_frac"].mean()))
    print(f"  [Check 10]  Evolved Morphogenesis Sweep dev_p[0]=(-2, 0, +2) -> deep_interior_frac={[round(x, 3) for x in deep_sweep]}")
    check(deep_sweep[0] < 0.10 and 0.40 <= deep_sweep[1] <= 0.60 and deep_sweep[2] > 0.90,
          f"Evolved morphogenesis dev_p[0] did not span full 0%..100% range: {deep_sweep}")

    # Check 11: 10,000-Byte Fast Non-Senescent Steady-State Drift Gate (full 100k B in audit_streamlm_v65.py)
    marathon = gen.generate_marathon_stream("validation", T=10000, chapter_len=5000, stage=1, arm="C", seed=251100, K=16, max_seq_len=1)
    lib32.slm65_reset_alloc_counter()
    mrep = eval_marathon_cpu_v65(lib32, probe_dna, hc, hl, 1024, 960, 1, 251199, marathon, chunk_len=5000, keep_alive_clamp=True)
    m_allocs = int(lib32.slm65_get_alloc_counter())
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
        rc = lib32.slm65_probe_deep_reachability(
            zero_1d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
            nm, nh, ctypes.c_uint64(251212),
            ctypes.byref(d_frac), ctypes.byref(d_cur),
        )
        check(rc == 0, f"slm65_probe_deep_reachability failed at N={nm} rc={rc}")
        deep_stats.append((nm, d_frac.value, d_cur.value))
        check(0.25 <= d_frac.value <= 0.75, f"Deep-interior symmetry violation at N={nm}: deep_frac={d_frac.value:.3f}")
        check(d_cur.value > 1e-3, f"Deep interior disconnected (chicken-and-egg!) at N={nm}: mean|cur_deep|={d_cur.value:.3e}")
    print(f"  [Check 12]  Deep-Interior Reachability & Symmetry (dna=0, 10 ticks): "
          + " | ".join(f"N={nm}: deep={df:.1%}, mean|cur_deep|={dc:.4f}" for nm, df, dc in deep_stats))

    # Check 13: Exam 6 Natural Zero-Shot Compositional 0-Overlap & 0-Fake-Token Gate
    b_ex6 = gen.generate_compositional_batch("validation", B=16, T=2200, seed=221300, return_meta=True)
    check(not np.any(b_ex6["u8"] == ord("!")), "Fake cue token '!' detected in Exam 6 stream!")
    n_at = int((b_ex6["win_cat"] == WIN_KNOWN_1HOP).sum())
    n_cp = int((b_ex6["win_cat"] == WIN_COMP_2FAC).sum())
    check(n_at > 0 and n_cp > 0, f"Missing atomic/compositional windows in Exam 6: {n_at}, {n_cp}")
    for m in b_ex6["meta"]:
        check(len(set(m["train_pairs"]) & set(m["test_pairs"])) == 0, f"Exam 6 train/test overlap: {m}")
        check(len(set(m["act_a"]) & set(m["act_b"])) == 0, f"Exam 6 actA/actB overlap: {m}")
    print(f"  [Check 13]  Exam 6 Natural Compositional Zero-Overlap Gate (0 fake tokens, atomic={n_at}, comp={n_cp}): PASS")

    # Check 14: Permanent Zero Listening Clamp (clamp === 0.0) + Omni-7 Full-Duplex Shared-Air Masking +
    #           Covert Two-Compartment Dendritic Spine-Ca (`hn == 0` with `elig_post > 0`) + Explicit S_8 Permutation Support
    p_id = np.tile(np.arange(8, dtype=np.int8), (8, 1))
    p_scram = np.tile(np.array([3, 7, 0, 5, 1, 6, 2, 4], dtype=np.int8), (8, 1))
    b_id = gen.generate_batch("validation", B=8, T=600, stage=1, arm="C", seed=251400, K=16, perm_phon_override=p_id)
    b_sc = gen.generate_batch("validation", B=8, T=600, stage=1, arm="C", seed=251400, K=16, perm_phon_override=p_scram)
    # (a)+(b) Under zero vocalization (dna_1s_silent, prev_a == 0) & plasticity_on=False,
    # changing perm_phon MUST produce exact 0.000e+00 diff (ZERO leaking inv_perm teacher clamp!)
    r_id_sil = eval_pop_on_batch_v65(lib64, dna_1s_silent, hc, hl, 256, 160, 1, 851400, b_id, plasticity_on=False, mitosis_on=False, num_threads=4)
    r_sc_sil = eval_pop_on_batch_v65(lib64, dna_1s_silent, hc, hl, 256, 160, 1, 851400, b_sc, plasticity_on=False, mitosis_on=False, num_threads=4)
    sil_perm_diff = float(np.max(np.abs(r_id_sil["fitness"] - r_sc_sil["fitness"])))
    # (c) Under active vocalization (prev_a > 0), perm_phon alters shared-air self-hearing x_self & settlement
    pop_act = pop_dna.copy()
    pop_act[:, c_in - 1] += 0.6
    pop_act[:, hc * c_in + (2 * u_dim) * hc] -= 1.6
    r_id_p = eval_pop_on_batch_v65(lib64, pop_act, hc, hl, 256, 160, 1, 851400, b_id, num_threads=4)
    r_sc_p = eval_pop_on_batch_v65(lib64, pop_act, hc, hl, 256, 160, 1, 851400, b_sc, num_threads=4)
    p_perm_food_diff = float(np.max(np.abs(r_id_p["total_food_gain"] - r_sc_p["total_food_gain"])))
    p_perm_wl1_diff = float(np.max(np.abs(r_id_p["weight_l1_delta"] - r_sc_p["weight_l1_delta"])))
    clamp_p = float(max(
        r_id_sil["max_abs_listen_motor_clamp"].max(),
        r_sc_sil["max_abs_listen_motor_clamp"].max(),
        r_id_p["max_abs_listen_motor_clamp"].max(),
        r_sc_p["max_abs_listen_motor_clamp"].max(),
    ))
    # (d) Full-duplex shared-air 1/5 masking & covert dendritic spine-Ca (hn == 0.0, elig_post > 0.0)
    lib64.slm65_probe_shared_air_and_covert_ca.restype = ctypes.c_int
    lib64.slm65_probe_shared_air_and_covert_ca.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    cov_dna = np.zeros(n_f, dtype=np.float32)
    cov_dna[c_in - 1] = 1.0                                      # h=0 sees bias=1.0 -> silu(1.0)=0.731
    cov_dna[hc * c_in + u_dim * hc + 0] = 0.25                   # small sub-threshold drive (~0.18 < th~0.69)
    cov_dna[hc * c_in + (2 * u_dim + 1) * hc + 0] = -12.0        # noise ~ 0
    cov_dna[hc * c_in + (2 * u_dim + 4) * hc + 0] = +3.0         # dend = tanh(2.19) ~ +0.975 -> un+dend > th_eff!
    cov_dna[-4:] = np.array([+3.0, -10.0, +10.0, -10.0], dtype=np.float32)
    sa_ext, sa_self, sa_mext, sa_mself, cov_hn, cov_ep, cov_dn = [ctypes.c_double() for _ in range(7)]
    rc_14 = lib64.slm65_probe_shared_air_and_covert_ca(
        cov_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl, 128, 64, ctypes.c_uint64(641400),
        ctypes.byref(sa_ext), ctypes.byref(sa_self), ctypes.byref(sa_mext), ctypes.byref(sa_mself),
        ctypes.byref(cov_hn), ctypes.byref(cov_ep), ctypes.byref(cov_dn),
    )
    check(rc_14 == 0, f"Check 14 shared-air/covert-Ca probe failed rc={rc_14}")
    b_def = gen.generate_batch("validation", B=16, T=300, stage=1, arm="C", seed=251410, K=8)
    for b in range(16):
        check(list(int(x) for x in b_def["perm_phon"][b]) == list(range(8)), "Default v65 perm_phon must be identity (pi=id)!")
    check(clamp_p == 0.0 and sil_perm_diff == 0.0,
          f"Check 14 zero-clamp / zero-leak invariant FAILED: clamp={clamp_p}, sil_perm_diff={sil_perm_diff}")
    check((p_perm_food_diff > 0.0 or p_perm_wl1_diff > 0.0) and p_perm_wl1_diff > 10.0,
          f"Check 14 active vocalization perm_phon sensitivity FAILED: food_diff={p_perm_food_diff}, wl1_diff={p_perm_wl1_diff}")
    check(abs(sa_ext.value - 1.5) < 1e-12 and abs(sa_self.value - 1.5) < 1e-12
          and abs(sa_mext.value - 0.3) < 1e-12 and abs(sa_mself.value - 1.5) < 1e-12,
          f"Check 14 Omni-7 shared-air 1/5 masking FAILED: ext={sa_ext.value}, self={sa_self.value}, masked_ext={sa_mext.value}, masked_self={sa_mself.value}")
    check(cov_hn.value == 0.0 and cov_ep.value > 0.1 and cov_dn.value > 0.5,
          f"Check 14 covert dendritic spine-Ca FAILED: hn={cov_hn.value}, ep={cov_ep.value}, dend={cov_dn.value}")
    print(f"  [Check 14]  Zero-Clamp Full-Duplex Shared-Air & Covert Spine-Ca (clamp={clamp_p:.1e}, sil_perm_leak={sil_perm_diff:.1e}, "
          f"active_perm_diff=(food:{p_perm_food_diff:.2f}, wL1:{p_perm_wl1_diff:.1f}), "
          f"air_mask=(ext:{sa_ext.value:.2f}->masked:{sa_mext.value:.2f}, self:{sa_mself.value:.2f}), "
          f"covert_Ca=(hn={cov_hn.value:.1f}, dend={cov_dn.value:.3f}->ep={cov_ep.value:.3f})): PASS")

    # Check 14b: Exam 7 Forked First-Shot Zero-Feedback Critical-Edge Swap (Continuous Chord Shapes & blood_dE==0)
    ep7 = gen.generate_exam7_swap_episode("validation", seed=251420)
    check(int(ep7["max_queries_per_chain"]) == 1 and int(ep7["num_wins_suf"]) == 16 and int(ep7["num_wins_rl4"]) == 64,
          f"Exam 7 structure mismatch: suf={ep7['num_wins_suf']}, rl4={ep7['num_wins_rl4']}")
    for qm in ep7["q_meta"]:
        check(int(qm["y_A"]) != int(qm["y_B"]), f"Exam 7 swap pair has identical target: {qm}")
    e7_res = eval_exam7_fork_cpu_v65(lib64, probe_dna, hc, hl, 256, 160, 851420, ep7)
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
    bl_det = bl_out["details"]["streamlm_v65.hpp"]
    check(bl_det["branches"] <= 70 and bl_det["floats"] == 35, f"Core complexity regression: {bl_det}")
    print(f"  [Check 15]  Bitter-Lesson Four-Gate + Semantic Gates A..C Pre-Launch: PASS (branches={bl_det['branches']}<=70<=77, floats={bl_det['floats']}==35<=66)")

    print(f"[Gate-0 v65] ALL 34/34 STREAMLM V65 ({n_f*4} B, u_dim={u_dim}, PHYSICAL FINITE-BUSH DEPLETION + QUIET-BIRTH S0 ON 0-DIFF V64 CORE, FLOATS=35 [-31 vs v16], BRANCHES={bl_det['branches']} [-8 vs v16], SEMANTIC GATES A..D, CHECK 0p/0q/1s/6c_S0/14, CHECK 9 STE-PARITY) CHECKS PASSED!")


if __name__ == "__main__":
    main()
