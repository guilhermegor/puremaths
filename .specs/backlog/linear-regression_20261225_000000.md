# Work ledger — linear and polynomial regression (#30)

Branch `feat/30-linear-regression`.

## Done

- [x] `LinearRegression` and `PolynomialRegression` with `fit`, `predict` and a `result`.
- [x] Shared solver: Householder QR with column pivoting, column scaling and centring.
- [x] Tests against scikit-learn, exact fractions and normal-equation covariances.
- [x] Study pages and runnable examples.
- [x] Review 6507300359: rank tolerance per column; a column constant to rounding is refused; `predict` keeps the offset in two parts; noise coefficients may round.
- [x] Study pages with the derivation, a worked example and sources (owner request, 2026-12-26).

Completed — kept as a record. Follow-ups: #111, #112 (values near the float64 limits), #113 (stochastic gradient descent).

## Decisions

- The QR is private to `regression`; sharing solvers with `linear_algebra` is #90.
- No gradient descent: the direct solve needs no learning rate or random order.
- A rank-deficient design raises `ValueError`; nothing is fitted by minimum norm.
- Polynomial coefficients are of the powers of `x`, and refused when they cannot carry the fit.
