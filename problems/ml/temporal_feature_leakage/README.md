# Rolling-window features that include the future

Estimand: out-of-time R² gap between a leaked rolling mean and a lagged
rolling mean for predicting y[t]. DGP: Gaussian AR(1), φ = 0.72. What is not
identified: forecast skill of a production feature store.

A NumPy loop rebuilds the lagged mean. Source timestamps are counted from
loop bounds, not from pandas.
