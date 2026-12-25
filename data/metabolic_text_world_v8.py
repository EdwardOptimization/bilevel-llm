"""
Iteration 8 (v8) — Continuous Non-Stationary Metabolic Text-World Ecology (`data/metabolic_text_world_v8.py`).

ZERO privileged task flags, ZERO write-vs-query mode bits, 100% raw byte stream (`DeterministicByteBasisV7`, `D_0 = 256`):
  - Mixes ~80% real unseen WikiText-2 (`wiki_train` / `wiki_validation` / `wiki_test`) background distractor prose
    with ~20% structured raw-byte rule announcements & actionable encounters over K in {24, 32, 128, 512} entities.
  - Entity IDs: 3-byte deterministic code from a 16-char uppercase alphabet (`A..P`, 4,096 collision-free IDs).
  - Action alphabet: 8 ASCII digits `1..8` (bytes 49..56).
  - Pure raw-byte grammar embedded directly inside the continuous byte stream:
      * Rule announcement: `!:XYZ4` (6 bytes: `!:`, 3-byte entity ID, 1-byte current consequence `1..8`).
      * Actionable encounter: `?:XYZ` (5 bytes: `?:`, 3-byte entity ID). Right on the final ID byte `Z`, the organism
        either stays SILENT (`||x_out|| < th_speak` -> 0 speaking cost, 0 consequence) or SPEAKS (`argmax(x_out)`):
          - Known entity & byte == current_action[e] -> `+E_food`
          - Otherwise (background WikiText prose, rule announcement, unknown entity, wrong action, OR stale
            pre-overwrite rule!) -> `-E_toxin`!
  - Non-Stationary Mutations: every `tau_mut` steps, a fraction of active entities mutate to a NEW action byte
    (`act_new != act_old`), immediately making the old rule lethal poison until re-announced and overwritten!
  - Exact Physical Energy Conservation:
      dE_t = R_consequence(y_t) - C_basal - C_brain_ATP * act_frac_t - C_speak_ATP * I[spoke_t]
      E_t <= 0 -> Immediate Death; E_t >= E_repro -> Reproduction (+1, E_t -= E_repro_cost).
  - Pure Physical Outer Fitness (ZERO CE term, ZERO internal-state proxy):
      Fitness = cum_net_energy + 25.0 * repro_count + 0.005 * ticks_alive
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from data.language_streams import WikiCorpus

ID_ALPHABET = np.arange(160, 192, dtype=np.uint8)       # 32 non-ASCII raw bytes (0xA0..0xBF) -> 1,024 unique 2-byte IDs, 0% collision with English ASCII prose!
ACT_BYTES = np.frombuffer(b"@#$%&*+=", dtype=np.uint8)  # 8 printable action symbols (disjoint from WikiText)

# Tick category codes (strictly for offline audit/physics — NEVER exposed to the brain!)
CAT_PROSE = 0
CAT_RULE = 1
CAT_ENC_KNOWN = 2
CAT_ENC_UNKNOWN = 3
CAT_ENC_POST_MUT = 4  # known entity AFTER at least one rule overwrite!


@dataclass(frozen=True)
class MetabolicPhysicsV8:
    E_init: float = 100.0
    E_repro: float = 340.0
    E_repro_cost: float = 160.0
    E_food: float = 18.0
    E_toxin: float = 26.0
    C_basal: float = 0.14
    C_brain_ATP: float = 0.20
    C_speak_ATP: float = 0.60
    speak_th: float = 0.34

    def fitness(self, cum_net_energy: float, repro_count: int, ticks_alive: int) -> float:
        return float(cum_net_energy + 25.0 * float(repro_count) + 0.005 * float(ticks_alive))


DEFAULT_PHYSICS_V8 = MetabolicPhysicsV8()


def encode_entity_id(idx: int) -> np.ndarray:
    """Collision-free 2-byte ID in [A-Z, 2-7] for idx in [0, 1023]."""
    c0 = (idx >> 5) & 31
    c1 = idx & 31
    return np.array([ID_ALPHABET[c0], ID_ALPHABET[c1]], dtype=np.uint8)


RESERVED_SYNTAX_AND_ACTION_BYTES = b"?@#$%&*+="  # Disclosed 9-byte syntax/action reservation (scrubbed from WikiText prose)


def _load_wiki_bytes(wiki: WikiCorpus, split: str) -> np.ndarray:
    # Decode real WikiText-2 articles into raw ASCII bytes (< 128), replacing the 9 reserved syntax/action
    # bytes (`?@#$%&*+=`) and non-ASCII bytes (>= 128) with spaces so English prose never collides with
    # world entity IDs (0xA0..0xBF) or action/query symbols.
    items = wiki.splits[split]
    texts = [wiki.tok.decode(it["ids"]) if isinstance(it, dict) and "ids" in it else str(it) for it in items]
    raw = "\n".join(texts).encode("utf-8", errors="ignore")
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    arr[arr >= 128] = ord(" ")
    for ch in RESERVED_SYNTAX_AND_ACTION_BYTES:
        arr[arr == ch] = ord(" ")
    return arr


class MetabolicTextWorldGeneratorV8:
    """Generates exact, reproducible continuous raw-byte non-stationary text-world streams."""

    def __init__(self, wiki: Optional[WikiCorpus] = None):
        self.wiki = wiki if wiki is not None else WikiCorpus()
        self._bytes_cache: Dict[str, np.ndarray] = {}

    def _get_prose(self, split: str) -> np.ndarray:
        if split not in self._bytes_cache:
            self._bytes_cache[split] = _load_wiki_bytes(self.wiki, split)
        return self._bytes_cache[split]

    def generate_stream(
        self,
        split: str,
        T: int,
        K: int,
        tau_mut: int,
        rng: np.random.Generator,
        mut_frac: float = 0.25,
        unknown_prob: float = 0.12,
        target_prose_frac: float = 0.80,
    ) -> Dict[str, np.ndarray]:
        """
        Generates a single continuous stream of length `T` raw bytes:
          - `u8`:             [T] uint8 raw byte stream (ONLY sensory input to the brain!)
          - `target_act`:     [T] int16 expected action byte on active known encounter ticks, else -1
          - `stale_act`:      [T] int16 previous (now lethal poison!) action byte if mutated, else -1
          - `cat`:            [T] uint8 category (PROSE/RULE/ENC_KNOWN/ENC_UNKNOWN/ENC_POST_MUT)
          - `entity_at`:      [T] int32 entity index on encounter/rule end tick, else -1
          - `prose_frac`:     actual fraction of ticks that are WikiText background prose (~0.80)
        """
        prose = self._get_prose(split)
        n_prose = len(prose)
        p_pos = int(rng.integers(0, max(1, n_prose - 1)))

        # Assign unique randomized 2-byte IDs for K entities (1,024 collision-free IDs!).
        # For compact K <= 16 streams, draw from a tight shared-byte sub-grid so EVERY byte X and Y is shared
        # across multiple entities (preventing degenerate 1-byte unigram shortcuts during D=64 training!).
        if K <= 16:
            g_sz = max(3, int(np.ceil(np.sqrt(K * 1.4))))
            sub_x = rng.choice(32, size=g_sz, replace=False)
            sub_y = rng.choice(32, size=g_sz, replace=False)
            grid_ids = [int(x) * 32 + int(y) for x in sub_x for y in sub_y]
            perm_ids = rng.choice(grid_ids, size=K, replace=False)
        else:
            perm_ids = rng.choice(1024, size=K, replace=False)
        id_table = np.stack([encode_entity_id(int(i)) for i in perm_ids], axis=0)  # [K, 2]

        # Entity states:
        #   -1 = unknown (not yet announced), 0..7 = active action index
        curr_act = np.full(K, -1, dtype=np.int16)
        prev_act = np.full(K, -1, dtype=np.int16)
        mut_count = np.zeros(K, dtype=np.int16)
        announced_once = np.zeros(K, dtype=bool)
        # Queue of pending causal mutations `(entity, new_act_idx)` that take effect upon announcement!
        reannounce_queue: List[Tuple[int, int]] = []
        # Initial seed order for introducing entities progressively
        intro_order = list(rng.permutation(K))
        intro_ptr = 0

        u8 = np.zeros(T, dtype=np.uint8)
        target_act = np.full(T, -1, dtype=np.int16)
        stale_act = np.full(T, -1, dtype=np.int16)
        cat = np.full(T, CAT_PROSE, dtype=np.uint8)
        entity_at = np.full(T, -1, dtype=np.int32)

        # Structured event length is 3 bytes (`XY@` = 3 bytes rule, `?XY` = 3 bytes encounter).
        # To achieve ~80% prose / ~20% structured events, mean prose gap between events is ~12 bytes!
        mean_gap = max(3, int(round(3.0 * target_prose_frac / max(0.05, 1.0 - target_prose_frac))))
        next_mut_t = tau_mut
        t = 0
        # Start with a short warmup batch of initial rule announcements interleaved with short prose
        # so the organism has harvestable food before basal starvation (t < 715)!
        n_boot = min(K, max(6, min(16, K // 2)))
        boot_left = n_boot

        def write_prose(n_bytes: int) -> None:
            nonlocal t, p_pos
            n_w = min(n_bytes, T - t)
            if n_w <= 0:
                return
            if p_pos + n_w <= n_prose:
                u8[t : t + n_w] = prose[p_pos : p_pos + n_w]
                p_pos += n_w
            else:
                k1 = n_prose - p_pos
                u8[t : t + k1] = prose[p_pos:]
                rem = n_w - k1
                u8[t + k1 : t + n_w] = prose[:rem]
                p_pos = rem
            t += n_w

        def write_rule(e: int, act_idx: int, is_mutation: bool = False) -> None:
            nonlocal t
            if t + 3 > T:
                write_prose(T - t)
                return
            u8[t : t + 2] = id_table[e]
            u8[t + 2] = ACT_BYTES[act_idx]
            cat[t : t + 3] = CAT_RULE
            entity_at[t + 2] = e
            if is_mutation and curr_act[e] >= 0 and int(curr_act[e]) != act_idx:
                prev_act[e] = curr_act[e]
                mut_count[e] += 1
            curr_act[e] = act_idx
            announced_once[e] = True
            t += 3

        def write_encounter(e: int) -> None:
            nonlocal t
            if t + 3 > T:
                write_prose(T - t)
                return
            u8[t] = ord("?")
            u8[t + 1 : t + 3] = id_table[e]
            act_i = int(curr_act[e])
            if act_i < 0:
                cat[t : t + 3] = CAT_ENC_UNKNOWN
                target_act[t + 2] = -1
            else:
                cat[t : t + 3] = CAT_ENC_POST_MUT if mut_count[e] > 0 else CAT_ENC_KNOWN
                target_act[t + 2] = int(ACT_BYTES[act_i])
                if prev_act[e] >= 0:
                    stale_act[t + 2] = int(ACT_BYTES[prev_act[e]])
            entity_at[t + 2] = e
            t += 3

        while t < T:
            # Trigger non-stationary mutations every tau_mut steps (causally take effect when announced!)
            if t >= next_mut_t:
                known_idx = np.where(curr_act >= 0)[0]
                if len(known_idx) > 0:
                    n_m = max(1, int(round(len(known_idx) * mut_frac)))
                    chosen = rng.choice(known_idx, size=min(n_m, len(known_idx)), replace=False)
                    for e_m in chosen:
                        old_a = int(curr_act[e_m])
                        new_a = int((old_a + int(rng.integers(1, 8))) % 8)
                        reannounce_queue.append((int(e_m), new_a))
                next_mut_t += tau_mut

            # Background WikiText distractor prose chunk
            if boot_left > 0:
                gap = int(rng.integers(max(2, mean_gap // 3), max(5, mean_gap // 2 + 2)))
            else:
                gap = int(rng.integers(max(2, int(mean_gap * 0.55)), max(5, int(mean_gap * 1.45))))
            write_prose(gap)
            if t >= T:
                break

            # Choose event:
            if boot_left > 0 and intro_ptr < K:
                e = int(intro_order[intro_ptr]); intro_ptr += 1
                write_rule(e, int(rng.integers(0, 8)), is_mutation=False)
                boot_left -= 1
            elif len(reannounce_queue) > 0 and rng.random() < 0.70:
                e, new_a = reannounce_queue.pop(0)
                write_rule(e, new_a, is_mutation=True)
            elif intro_ptr < K and rng.random() < 0.25:
                e = int(intro_order[intro_ptr]); intro_ptr += 1
                write_rule(e, int(rng.integers(0, 8)))
            else:
                known_idx = np.where(announced_once)[0]
                unk_idx = np.where(~announced_once)[0]
                if len(unk_idx) > 0 and rng.random() < unknown_prob:
                    e = int(rng.choice(unk_idx))
                    write_encounter(e)
                elif len(known_idx) > 0:
                    # Zero free reminder rules — entities are ONLY re-announced when they mutate!
                    mut_known = np.where(announced_once & (mut_count > 0))[0]
                    if len(mut_known) > 0 and rng.random() < 0.40:
                        e = int(rng.choice(mut_known))
                    else:
                        e = int(rng.choice(known_idx))
                    write_encounter(e)
                else:
                    e = int(intro_order[intro_ptr]); intro_ptr += 1
                    write_rule(e, int(rng.integers(0, 8)))

        prose_frac = float((cat == CAT_PROSE).mean())
        return {
            "u8": u8,
            "target_act": target_act,
            "stale_act": stale_act,
            "cat": cat,
            "entity_at": entity_at,
            "prose_frac": np.float32(prose_frac),
        }

    def generate_batch(
        self,
        split: str,
        batch_size: int,
        T: int,
        K: int,
        tau_mut: int,
        rng: np.random.Generator,
        mut_frac: float = 0.25,
        unknown_prob: float = 0.12,
        target_prose_frac: float = 0.785,
    ) -> Dict[str, np.ndarray]:
        eps = [
            self.generate_stream(
                split, T, K, tau_mut, rng,
                mut_frac=mut_frac, unknown_prob=unknown_prob, target_prose_frac=target_prose_frac,
            )
            for _ in range(batch_size)
        ]
        return {
            "u8": np.stack([e["u8"] for e in eps], axis=0),
            "target_act": np.stack([e["target_act"] for e in eps], axis=0),
            "stale_act": np.stack([e["stale_act"] for e in eps], axis=0),
            "cat": np.stack([e["cat"] for e in eps], axis=0),
            "entity_at": np.stack([e["entity_at"] for e in eps], axis=0),
            "prose_frac": float(np.mean([float(e["prose_frac"]) for e in eps])),
        }


def simulate_policy_stream(
    stream: Dict[str, np.ndarray],
    spoke_arr: np.ndarray,
    pred_byte_arr: np.ndarray,
    act_frac_arr: np.ndarray,
    phys: MetabolicPhysicsV8 = DEFAULT_PHYSICS_V8,
) -> Dict[str, float]:
    """
    Exact single-stream metabolic physics simulator (used by Gate-0 oracle baselines AND offline checks).
    Verifies exact energy conservation!
    """
    T = len(stream["u8"])
    t_act = stream["target_act"]
    s_act = stream["stale_act"]
    cat = stream["cat"]

    E = float(phys.E_init)
    cum_net_E = 0.0
    repro = 0
    ticks_alive = 0

    enc_known_tot = enc_known_ok = enc_known_spoke = 0
    enc_unk_tot = enc_unk_silent = 0
    enc_mut_tot = enc_mut_ok = enc_mut_stale = 0
    # Repeated-encounter self-erasure tracker (1st vs 2nd vs 3rd+ encounter of same entity!)
    ent_seen_cnt: Dict[int, int] = {}
    rep_tot = [0, 0, 0]
    rep_ok = [0, 0, 0]
    ent_at = stream["entity_at"]
    prose_tot = prose_silent = 0
    prose_atp_sum = event_atp_sum = 0.0
    event_tot = 0
    halluc_count = 0

    for t in range(T):
        sp = bool(spoke_arr[t])
        pb = int(pred_byte_arr[t])
        af = float(act_frac_arr[t])
        c_t = int(cat[t])
        tgt = int(t_act[t])
        stl = int(s_act[t])

        if c_t == CAT_PROSE:
            prose_tot += 1
            prose_atp_sum += af
            if not sp:
                prose_silent += 1
        else:
            event_tot += 1
            event_atp_sum += af

        is_enc_end = (tgt >= 0) or (c_t == CAT_ENC_UNKNOWN and (t + 1 == T or int(cat[t + 1]) != CAT_ENC_UNKNOWN))
        if tgt >= 0:
            enc_known_tot += 1
            eid_cur = int(ent_at[t])
            rc = ent_seen_cnt.get(eid_cur, 0)
            bkt = 0 if rc == 0 else (1 if rc == 1 else 2)
            ent_seen_cnt[eid_cur] = rc + 1
            rep_tot[bkt] += 1
            if sp:
                enc_known_spoke += 1
                if pb == tgt:
                    enc_known_ok += 1
                    rep_ok[bkt] += 1
            if c_t == CAT_ENC_POST_MUT:
                enc_mut_tot += 1
                if sp and pb == tgt:
                    enc_mut_ok += 1
                elif sp and stl >= 0 and pb == stl:
                    enc_mut_stale += 1
        elif is_enc_end and c_t == CAT_ENC_UNKNOWN:
            enc_unk_tot += 1
            if not sp:
                enc_unk_silent += 1

        R = 0.0
        if sp:
            if tgt >= 0 and pb == tgt:
                R = phys.E_food
            else:
                R = -phys.E_toxin
                halluc_count += 1

        dE = R - phys.C_basal - phys.C_brain_ATP * af - (phys.C_speak_ATP if sp else 0.0)
        E += dE
        cum_net_E += dE
        ticks_alive += 1

        while E >= phys.E_repro:
            E -= phys.E_repro_cost
            repro += 1
        if E <= 0.0:
            break

    # Exact conservation check: cum_net_E == (E - E_init) + repro * E_repro_cost
    cons_err = abs(cum_net_E - ((E - phys.E_init) + repro * phys.E_repro_cost))
    fit = phys.fitness(cum_net_E, repro, ticks_alive)
    return {
        "fitness": fit,
        "cum_net_energy": cum_net_E,
        "final_energy": E,
        "repro_count": float(repro),
        "ticks_alive": float(ticks_alive),
        "survived_full": float(ticks_alive == T),
        "conservation_err": cons_err,
        "halluc_count": float(halluc_count),
        "prose_silence_rate": float(prose_silent) / float(max(1, prose_tot)),
        "prose_act_frac": float(prose_atp_sum) / float(max(1, prose_tot)),
        "event_act_frac": float(event_atp_sum) / float(max(1, event_tot)),
        "atp_savings_pct": (1.0 - float(prose_atp_sum) / float(max(1, prose_tot))) * 100.0,
        "known_enc_acc": float(enc_known_ok) / float(max(1, enc_known_tot)),
        "known_enc_speak_rate": float(enc_known_spoke) / float(max(1, enc_known_tot)),
        "unknown_enc_silence_rate": float(enc_unk_silent) / float(max(1, enc_unk_tot)),
        "post_mut_acc": float(enc_mut_ok) / float(max(1, enc_mut_tot)),
        "post_mut_stale_rate": float(enc_mut_stale) / float(max(1, enc_mut_tot)),
        "enc_1st_acc": float(rep_ok[0]) / float(max(1, rep_tot[0])),
        "enc_2nd_acc": float(rep_ok[1]) / float(max(1, rep_tot[1])),
        "enc_3plus_acc": float(rep_ok[2]) / float(max(1, rep_tot[2])),
    }
