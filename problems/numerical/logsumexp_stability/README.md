# Naive log-sum-exp overflows; max-subtraction does not

Estimand: log Σ exp(x_i) for a float64 vector with entries near 710.
What is not identified: GPU float32 behaviour.

Translation identity. SciPy. A loop reduction. Naive non-finiteness.
