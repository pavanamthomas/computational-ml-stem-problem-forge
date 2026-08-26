# Failures and corrections

Inferential and numerical mistakes the corpus is required to keep
detectable. A passing test often means the wrong procedure still
misbehaves on a known DGP.

Planted with the twelve laboratories (20 Aug). Monte Carlo GT3 was
corrected on 24 Aug so `t.interval` hits are compared with the replicate
loop, not a mismatched object. Nested-CV selected C is not inner accuracy;
both optimism magnitudes have to stay positive.

**`entity_group_leakage`.** Naive KFold on entity-intercept rows with
entity dummies. CV accuracy far above GroupKFold. Entities in
train ∩ test. GroupKFold; name the deployment unit. Closed-set vs
new-entity deployment is a different estimand.

**`nested_cv_optimism`.** Inner `GridSearchCV.best_score_` as test
accuracy. Optimistic relative to nested outer CV. The two optimism
magnitudes need not match because fold construction differs. Nested CV;
C is not a score. Other grids and scores are not in the corpus.

**`imbalance_metrics_threshold`.** Accuracy at 2% prevalence: high
accuracy, poor recall / PR-AUC. Majority identity. Report recall,
PR-AUC, costs. Application cost ratios are not chosen here.

**`calibration_vs_discrimination`.** Higher AUC as ‘better model’. ECE
moves the other way. Reliability bins. Report both functionals. Which
loss would select A or B depends on the application.

**`logsumexp_stability`.** `log(sum(exp(x)))` on large x → `+inf`.
Max-subtraction log-sum-exp. float32 GPU kernels are not tested.

**`bootstrap_dependence_trap`.** iid bootstrap of clustered rows.
Variance too small. Cluster bootstrap or CRVE. Serial dependence is a
different dependence structure.

**`ill_conditioned_normal_equations`.** `(X'X)^{-1}X'y` on Hilbert-like
X: finite garbage β, or LAPACK `LinAlgError`, depending on the BLAS
build. Both are the same pathology. QR / SVD / lstsq. Ridge would be a
different estimand.

**`qp_kkt_verification`.** Solver `success=True` as optimality. Status
is not KKT. Assemble residuals from x (stationarity + slackness).
Nonconvex QPs are out of scope. Inequality-only.

**`plausible_wrong_auc`.** Leaked label in a score. AUC lands in
0.85–0.95. Permute X; residual corr with y. Use only permitted columns.
Other contamination channels exist.

**`ai_nested_cv_audit`.** Candidate YAML with mixed protocol faults.
‘Wrong number’ is not the diagnosis. Stage order; earliest substantive
failure. Free-form Python is not parsed.

Per-problem tests lock these. Process: `docs/lab_process.md`.
