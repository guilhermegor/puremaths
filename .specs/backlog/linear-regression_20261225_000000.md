# Work ledger — linear and polynomial regression (#30)

Branch `feat/30-linear-regression`.

## Done

- [x] `LinearRegression` and `PolynomialRegression` with `fit`, `predict` and a `result`.
- [x] Shared solver: Householder QR with column pivoting, column scaling and centring.
- [x] Tests against scikit-learn, exact fractions and normal-equation covariances.
- [x] Study pages and runnable examples.

## Decisions

- The QR is private to `regression`; sharing solvers with `linear_algebra` is #90.
- No gradient descent: the direct solve needs no learning rate or random order.
- A rank-deficient design raises `ValueError`; nothing is fitted by minimum norm.
- Polynomial coefficients are of the powers of `x`, and refused when they cannot carry the fit.
