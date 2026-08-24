"""Coverage via an explicit replicate loop and t.ppf. Not a vectorised reduction."""

from __future__ import annotations

import numpy as np
from scipy.stats import t as student_t

from problemforge.rng import get_rng

N = 30
R = 2000
NOMINAL = 0.95
SE_MULT = 5.0


def verify(seed: int = 2026) -> dict[str, object]:
    rng = get_rng(seed)
    crit = float(student_t.ppf((1.0 + NOMINAL) / 2.0, N - 1))
    hits = 0
    interval_hits = 0
    for _ in range(R):
        sample = rng.normal(0.0, 1.0, size=N)
        m = float(sample.mean())
        s = float(sample.std(ddof=1))
        scale = s / np.sqrt(N)
        half = crit * scale
        if m - half <= 0.0 <= m + half:
            hits += 1
        # Independent formula: SciPy's t.interval, not the manual critical value.
        lo, hi = student_t.interval(NOMINAL, N - 1, loc=m, scale=scale)
        if lo <= 0.0 <= hi:
            interval_hits += 1
    phat = hits / R
    se = float(np.sqrt(NOMINAL * (1.0 - NOMINAL) / R))
    within = abs(phat - NOMINAL) <= SE_MULT * se
    formulas_agree = interval_hits == hits
    return {
        "gt1": phat,
        "gt2": {
            "passed": bool(within),
            "detail": f"|phat-0.95|={abs(phat-NOMINAL):.4f} vs {SE_MULT}*SE={SE_MULT*se:.4f}",
            "within_bound": within,
            "monte_carlo_se": se,
        },
        "gt3": {
            "passed": bool(formulas_agree),
            "detail": (
                "per-replicate loop versus scipy.stats.t.interval on the same samples; "
                f"manual hits={hits}, interval hits={interval_hits}"
            ),
            "value": phat,
            "interval_hits": interval_hits,
            "manual_hits": hits,
        },
        "gt2_passed": bool(within),
        "gt3_passed": bool(formulas_agree),
        "monte_carlo_se": se,
        "seed": int(seed),
    }
