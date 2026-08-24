# Data policy

No observational extracts. Each problem generates its own sample from a stated DGP so a copied solver can be caught by a different object.

## What is used

Every numerical claim is generated in code from a stated data-generating
process or a stated numerical identity. Randomness is controlled through
`problemforge.rng.get_rng` (`numpy.random.Generator`, default seed `2026`).

No file in `data/` is required. No download script is required.

## What is not claimed

Simulated coverage, leakage gaps, AUC values, and residuals describe
procedures under a known DGP or identity. They are not estimates for a real
population, a clinic, a trading book, or a deployed model.

## Regeneration

Problem-run artifacts under `outputs/` are disposable; `problemforge validate all` and pytest are the checks that matter.

## Third-party code

The package depends on NumPy, pandas, SciPy, scikit-learn, matplotlib,
PyYAML, pydantic, and pytest under their respective licences. This repository
does not copy textbook exam questions or copyrighted worked examples into
`problems/` or `docs/`.
