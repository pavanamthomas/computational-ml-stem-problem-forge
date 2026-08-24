# Entity intercept leakage under naive KFold

Estimand: `naive_cv_acc - grouped_cv_acc` on a logistic random-intercept DGP
with entity identity encoded as a feature. DGP: 50 entities, 12 rows each,
intercept ~ N(0, 2²), weak covariate coefficient 0.25. What is not identified:
performance on a new population of entities from a single naive CV number.

The verifier assigns grouped folds by sorting unique entity IDs and taking
every k-th entity as the test group. It one-hot encodes **training entities
only**, predicts, and averages `pred == y`. It also counts entity overlap on
a permutation split that is not `sklearn.model_selection.KFold`.
