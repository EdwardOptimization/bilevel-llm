"""
Iteration 2 (v2) Zero-Leakage Benchmarks for:
  - Gate 2a-Hard: High-Load 4-Domain Sequential Continual Conflict (A -> B -> C -> D -> Wipe)
  - Gate 3: Non-Markov Hierarchical Context Across Distractors (tests L = 2 -> 3 -> 4 -> 6 & causal top-down `td`)
  - Gate 4: Real English Ambiguous Sentence-Concept Branching (encoded via frozen D_0 = 64 peripheral)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from data.language_streams import sample_orthogonal_bank


def make_high_load_continual_episode(
    batch_size: int,
    dim: int = 64,
    n_domains: int = 4,
    pairs_per_domain: int = 16,
    reps: int = 3,
    conflict_frac: float = 0.65,
    rng: Optional[np.random.Generator] = None,
) -> Dict:
    """
    Gate 2a-Hard: High-Load Multi-Domain Continual Conflict.
    Sequentially streams n_domains (default 4 domains x 16 pairs = 64 associations!)
    with strong subspace overlap (`conflict_frac`) against earlier domains -> hard activation wipe
    -> query ALL domains (especially Domain 0 = earliest, hardest anti-forgetting!).
    """
    if rng is None:
        rng = np.random.default_rng(0)

    n_tot = n_domains * pairs_per_domain * 2
    bank = sample_orthogonal_bank(batch_size, n_tot, dim, rng)

    cues_list: List[np.ndarray] = []
    vals_list: List[np.ndarray] = []
    off = 0
    for d in range(n_domains):
        c = bank[:, off : off + pairs_per_domain].copy()
        off += pairs_per_domain
        v = bank[:, off : off + pairs_per_domain].copy()
        off += pairs_per_domain
        if d > 0 and conflict_frac > 0.0:
            # Make later domain cues strongly interfere with Domain 0's subspace!
            n_conf = max(1, int(round(pairs_per_domain * conflict_frac)))
            base_c = cues_list[0]
            for j in range(min(n_conf, pairs_per_domain)):
                mix = 0.60 * base_c[:, j] + 0.80 * c[:, j]
                mix /= np.linalg.norm(mix, axis=-1, keepdims=True) + 1e-8
                c[:, j] = mix
        cues_list.append(c)
        vals_list.append(v)

    zero_sep = np.zeros((batch_size, 1, dim), dtype=np.float32)
    streams = []
    learn_masks = []
    for d in range(n_domains):
        chunks = []
        lmask = []
        c, v = cues_list[d], vals_list[d]
        for _ in range(reps):
            order = rng.permutation(pairs_per_domain)
            for idx in order:
                chunks.append(c[:, idx : idx + 1]); lmask.append(False)
                chunks.append(v[:, idx : idx + 1]); lmask.append(True)
                chunks.append(zero_sep); lmask.append(False)
        streams.append(np.concatenate(chunks, axis=1))
        learn_masks.append(lmask)

    all_vals = np.concatenate(vals_list, axis=1)  # [B, n_domains * pairs_per_domain, dim]
    return {
        "streams": streams,
        "learn_masks": learn_masks,
        "cues": cues_list,
        "vals": vals_list,
        "all_vals": all_vals,
    }


def make_non_markov_hierarchy_episode(
    batch_size: int,
    dim: int = 32,
    n_rules: int = 2,
    n_probes: int = 3,
    n_distractors: int = 6,
    gap_len: int = 5,
    reps: int = 4,
    rng: Optional[np.random.Generator] = None,
) -> Dict:
    """
    Gate 3 Non-Markov Hierarchical Context Benchmark:
      Sequence per trial: [Rule_r, Distractor_1, ..., Distractor_{gap_len}, Probe_p, Target_{r,p}, zero_sep]
      The EXACT SAME probe `Probe_p` maps to `Target_{0,p}` under Rule 0 and `Target_{1,p}` under Rule 1!
      The `gap_len` random distractors flush fast Layer-1 activations, requiring slow upper layers
      (L = 3, 4, 6) + active top-down feedback `td` to retain `Rule_r` and disambiguate `Probe_p`!
    """
    if rng is None:
        rng = np.random.default_rng(0)

    n_targets = n_rules * n_probes
    n_tot = n_rules + n_probes + n_distractors + n_targets
    bank = sample_orthogonal_bank(batch_size, n_tot, dim, rng)

    rules = bank[:, :n_rules]
    probes = bank[:, n_rules : n_rules + n_probes]
    distrs = bank[:, n_rules + n_probes : n_rules + n_probes + n_distractors]
    targets = bank[:, n_rules + n_probes + n_distractors :].reshape(batch_size, n_rules, n_probes, dim)

    zero_sep = np.zeros((batch_size, 1, dim), dtype=np.float32)

    def build_trials(n_reps: int):
        chunks = []
        lmask = []
        eval_specs = []  # (r, p, distractor_indices)
        pairs = [(r, p) for _ in range(n_reps) for r in range(n_rules) for p in range(n_probes)]
        rng.shuffle(pairs)
        for r, p in pairs:
            d_ids = rng.integers(0, n_distractors, size=gap_len)
            chunks.append(rules[:, r : r + 1]); lmask.append(False)
            for did in d_ids:
                chunks.append(distrs[:, int(did) : int(did) + 1]); lmask.append(False)
            chunks.append(probes[:, p : p + 1]); lmask.append(False)
            chunks.append(targets[:, r, p : p + 1]); lmask.append(True)
            chunks.append(zero_sep); lmask.append(False)
            eval_specs.append((r, p, [int(x) for x in d_ids]))
        return np.concatenate(chunks, axis=1), lmask, eval_specs

    train_stream, train_lmask, _ = build_trials(reps)

    # Clean test queries (fresh random distractor sequences for every (r, p) pair!)
    queries = []
    for r in range(n_rules):
        for p in range(n_probes):
            d_ids = rng.integers(0, n_distractors, size=gap_len)
            seq = [rules[:, r : r + 1]] + [distrs[:, int(did) : int(did) + 1] for did in d_ids] + [probes[:, p : p + 1]]
            queries.append({
                "rule": r,
                "probe": p,
                "seq": np.concatenate(seq, axis=1),  # [B, gap_len + 2, dim]
                "target": targets[:, r, p],          # [B, dim]
                "alt_target": targets[:, (r + 1) % n_rules, p],  # [B, dim]
                "target_flat_idx": r * n_probes + p,
            })

    return {
        "stream": train_stream,
        "learn_mask": train_lmask,
        "queries": queries,
        "all_targets": targets.reshape(batch_size, n_targets, dim),
    }


AMBIGUOUS_ENGLISH_BRANCHES = [
    (
        "The expedition reached the northern ridge ,",
        "and established a fortified camp above the valley .",
        "before a fierce winter storm forced them to retreat .",
    ),
    (
        "During the autumn concert in London ,",
        "the orchestra performed a symphony by Beethoven .",
        "the conductor announced his retirement from the stage .",
    ),
    (
        "After the naval battle near the coast ,",
        "the damaged flagship sailed back to the harbor .",
        "the admiral signed a treaty with the rival fleet .",
    ),
    (
        "In the final chapter of the novel ,",
        "the detective reveals the identity of the thief .",
        "the hero returns home to his quiet village .",
    ),
]
