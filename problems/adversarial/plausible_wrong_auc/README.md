# A leaked score yields a convincing AUC

Estimand: ROC-AUC of a logistic model that uses only X, versus a contaminated
score that uses y. DGP: weak one-coordinate signal. What is not identified:
whether a high AUC in an observational report is leaked.

Permute X. Residualise the leaked score on X and correlate with y.
Mann-Whitney AUC.
