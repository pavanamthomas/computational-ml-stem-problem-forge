"""Stable log-sum-exp by max subtraction.

Evaluate log(sum(exp(x))) for vectors that overflow the naive formula."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from problemforge.rng import get_rng


def make_vector(seed: int = 2026) -> NDArray[np.float64]:
    rng = get_rng(seed)
    return 705.0 + rng.uniform(0.0, 18.0, size=12)


def naive_logsumexp(x: NDArray[np.float64]) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        return float(np.log(np.sum(np.exp(x))))


def stable_logsumexp(x: NDArray[np.float64]) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def solve(seed: int = 2026) -> dict[str, object]:
    x = make_vector(seed)
    value = stable_logsumexp(x)
    shifts = [0.0, 10.0, -25.0, float(np.max(x))]
    ident_err = [
        abs(stable_logsumexp(x) - (c + stable_logsumexp(x - c))) for c in shifts
    ]
    naive = naive_logsumexp(x)
    return {
        "gt1": float(value),
        "gt2": {
            "max_identity_error": float(max(ident_err)),
            "identity_errors": ident_err,
        },
        "seed": int(seed),
        "diagnostics": {
            "naive_value": naive,
            "naive_is_finite": bool(np.isfinite(naive)),
            "x_max": float(np.max(x)),
            "x_min": float(np.min(x)),
        },
    }


def deliberately_broken_solve(seed: int = 2026) -> dict[str, object]:
    x = make_vector(seed)
    naive = naive_logsumexp(x)
    return {
        "gt1": float(naive) if np.isfinite(naive) else 0.0,
        "gt2": {"max_identity_error": 1.0, "identity_errors": [1.0]},
        "seed": int(seed),
        "diagnostics": {"naive_is_finite": True},
        "broken": True,
    }
