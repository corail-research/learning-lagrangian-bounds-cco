"""
seeding.py — Hierarchical derivation of the seeds (see README.md, « Reproducibility »).

seed_master
  └── SeedSequence(seed_master).spawn(n_episodes)[ep_id]
        ├── spawn(2)[0] → rng_nominal   (mother instance, see instance.py)
        └── spawn(2)[1] → rng_scenarios (scenario perturbation, see scenarios.py)

No call to the global numpy.random.seed: each rng is a local np.random.Generator,
derived independently. Changing N (number of scenarios generated later) never changes
the stream that produced the mother instance of a given episode, and vice versa.
"""

from __future__ import annotations

import numpy as np


def episode_rngs(
    seed_master: int, ep_id: int, n_episodes: int
) -> tuple[np.random.Generator, np.random.Generator]:
    """Derives (rng_nominal, rng_scenarios) for episode `ep_id` among `n_episodes`."""
    if not (0 <= ep_id < n_episodes):
        raise ValueError(f"ep_id={ep_id} hors de [0, {n_episodes})")
    ep_seq = np.random.SeedSequence(seed_master).spawn(n_episodes)[ep_id]
    seq_nominal, seq_scenarios = ep_seq.spawn(2)
    return np.random.default_rng(seq_nominal), np.random.default_rng(seq_scenarios)
