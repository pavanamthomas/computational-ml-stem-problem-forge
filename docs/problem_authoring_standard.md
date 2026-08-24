# Problem authoring

A problem is a named estimand, a named DGP, a reference solver, an independent
verifier, and tests that fail when the wrong procedure is used.

## Directory

```text
problems/<domain>/<problem_id>/
  problem.yaml
  README.md
  reference_solution.py
  independent_verifier.py
  invariants.py
  tests/test_*.py
  failure_modes.md
  expected_schema.json
  candidate_solutions/   # optional except for audit problems
```

`problem.yaml` is validated by `problemforge.schema.ProblemSpec`. Extra keys
are forbidden. Ground-truth units must be exactly GT1, GT2, GT3 in that
order, with kinds `numerical`, `invariant`, and `independent_check` or
`protocol`.

The problem README states the estimand, the DGP, and what is not identified.
Source comments explain invariants and failure risks, not a questionnaire.

## Independence

`independent_verifier.py` must not be a copy of `reference_solution.py`.
GT3 is a different code path: a different splitter, a closed-form identity,
a different solver, or a different reduction. Sharing the DGP formula is
allowed; sharing the solver is not.

## Difficulty

`L1`–`L4` are computational intensity and subtlety, not a grade. Flagship
cases in this corpus are labelled `EXPERT` or `ADVERSARIAL`.

## Forbidden

- Placeholder TODOs in shipped solvers.
- Hard-coded numerical answers that should be computed.
- Treating simulated draws as empirical.
- Causal language for a predictive metric.

The registry discovers `problem.yaml` recursively. Adding a problem does not
require a hand-maintained index.
