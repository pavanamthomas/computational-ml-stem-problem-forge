# Inner-CV best score is not a generalisation estimate

Estimand: `inner_best_score - nested_outer_mean` on a weak-signal,
high-dimensional logistic DGP. What is not identified: optimism of an
arbitrary search on observational data.

A handwritten stratified nested loop. The scaler is fit on the training fold
only. `best_score_` is never read.
