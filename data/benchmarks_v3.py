"""
Iteration 3 (v3) Benchmarks (strictly preserving v1 and v2 files untouched!).

Adds:
  - `make_non_markov_hierarchy_v3`: Multi-step non-Markov hierarchical rule context
    with clean 2-tick topic/rule onset + 6-12 random transient distractors + 3-tick
    inter-episode silence breaks (realistic paragraph-level hierarchical structure
    where slow deep layers L=3,4,6 latch topic context across distractors via `beta_in`
    and project it top-down via `td`, while shallow L=2 / No-TopDown stays at chance!).
  - `HELD_OUT_AMBIGUOUS_STORIES_V3`: Unseen multi-branch English contexts + held-out
    wiki_test paragraphs for open-ended generative decoding audit (NO retrieval bank!).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from data.language_streams import sample_orthogonal_bank


def make_non_markov_hierarchy_v3(
    batch_size: int,
    dim: int = 32,
    n_rules: int = 2,
    n_probes: int = 3,
    n_distractors: int = 8,
    gap_len: int = 6,
    reps: int = 4,
    rng: Optional[np.random.Generator] = None,
) -> Dict:
    """
    Non-Markov Hierarchical Context Benchmark (v3):
      Each trial: [Rule_r, Rule_r, D_1, ..., D_{gap_len}, Probe_p, Target_{r,p}, 0, 0, 0]
      - Exact same Probe_p maps to orthogonal Target_{0,p} under Rule 0 vs Target_{1,p} under Rule 1!
      - 6-12 random distractors flush fast Layer 1 (L=2), while deep slow layers (L=3, 4, 6)
        with learned `leak` + `beta_in` retain Rule_r across the distractors and modulate Layer 1
        via top-down `td`!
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

    chunks = []
    lmask = []
    pairs = [(r, p) for _ in range(reps) for r in range(n_rules) for p in range(n_probes)]
    rng.shuffle(pairs)
    for r, p in pairs:
        d_ids = rng.integers(0, n_distractors, size=gap_len)
        # 2-tick topic/rule presentation (persistent topic cue vs single-tick transient distractors)
        chunks.append(rules[:, r : r + 1]); lmask.append(False)
        chunks.append(rules[:, r : r + 1]); lmask.append(False)
        for did in d_ids:
            chunks.append(distrs[:, int(did) : int(did) + 1]); lmask.append(False)
        chunks.append(probes[:, p : p + 1]); lmask.append(False)
        chunks.append(targets[:, r, p : p + 1]); lmask.append(True)
        # 3-tick paragraph boundary silence so slow upper layers naturally clear between independent trials
        for _ in range(3):
            chunks.append(zero_sep); lmask.append(False)

    train_stream = np.concatenate(chunks, axis=1)

    queries = []
    for r in range(n_rules):
        for p in range(n_probes):
            d_ids = rng.integers(0, n_distractors, size=gap_len)
            seq = (
                [rules[:, r : r + 1], rules[:, r : r + 1]]
                + [distrs[:, int(did) : int(did) + 1] for did in d_ids]
                + [probes[:, p : p + 1]]
            )
            queries.append({
                "rule": r,
                "probe": p,
                "seq": np.concatenate(seq, axis=1),
                "target": targets[:, r, p],
                "alt_target": targets[:, (r + 1) % n_rules, p],
                "target_flat_idx": r * n_probes + p,
            })

    return {
        "stream": train_stream,
        "learn_mask": lmask,
        "queries": queries,
        "all_targets": targets.reshape(batch_size, n_targets, dim),
    }


AMBIGUOUS_ENGLISH_BRANCHES_V3 = [
    (
        "The expedition reached the northern ridge ,",
        "and built a small camp above the valley .",
        "before a winter storm forced them back south .",
    ),
    (
        "During the autumn concert in London ,",
        "the orchestra played a famous symphony by Beethoven .",
        "the director announced his retirement from the stage .",
    ),
    (
        "After the naval battle near the coast ,",
        "the damaged ship returned safely to the harbor .",
        "the admiral signed a peace treaty with France .",
    ),
    (
        "In the final chapter of the book ,",
        "the detective discovered the name of the thief .",
        "the young hero returned home to his village .",
    ),
]
