# How this lab records work

Verification claims here are claims about independent objects, not about rerunning the reference module. Write the estimand, the second invariant, and the third code path before adding a problem.

If the claim is numerical, add a test that would fail if GT3 were a no-op, or if nested-CV GT2 treated C-grid membership as an accuracy identity. CI on `main` means pytest and `problemforge validate all` still pass. It is not an empirical discovery.

Monte Carlo coverage is judged by standard error against `scipy.stats.t.interval` on the same samples, not by `phat == 0.95`. Nested-CV GT1 magnitudes may differ because the fold constructions differ; both remaining optimistic is the retained fact.

Issues are the public queue. `ROADMAP.md` is the bound. A green badge is not a copied-solver pass.
