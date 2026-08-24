"""Seeded NumPy generators.

Reproducible draws for every DGP and Monte Carlo arm in this laboratory.

Tests assert that the same seed regenerates the same first draw, and that ``bool`` and
negative seeds raise ``ValueError``."""

from __future__ import annotations

import numpy as np
from numpy.random import Generator

DEFAULT_SEED = 2026


def get_rng(seed: int | None = None) -> Generator:
    """Return a ``Generator`` bound to ``seed`` (default ``2026``)."""
    if seed is None:
        seed = DEFAULT_SEED
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be a non-boolean integer, got {type(seed)!r}")
    seed_int = int(seed)
    if seed_int < 0:
        raise ValueError("seed must be non-negative")
    return np.random.default_rng(seed_int)
