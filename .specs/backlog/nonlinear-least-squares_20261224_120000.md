# Work ledger - nonlinear least squares (#14)

Branch `feat/14-nonlinear-least-squares`.

## Done

- [x] `numerical/least_squares.py`: `gauss_newton`, `levenberg_marquardt`, `LeastSquaresResult`.
- [x] Tests: exponential decay recovery, `scipy.optimize.curve_fit` oracle, failure paths.
- [x] Page `docs/numerical/least_squares.md` and runnable example.

## Open

- [ ] Open the PR after #60 merges: it brings scipy into the dev group, without which the oracle
      tests cannot be imported.
- [ ] Share once #53 (`linear_algebra`), #57 and #72 merge: `_triangularise` / `_back_substitute`
      (a QR belongs in `linear_algebra`), the finite-difference Jacobian (#57
      `_central_jacobian`, #72 step rule), and `_norm`, `_require_finite`, `_require_shape`.
- [ ] Result type convention is pending #64.

## Decisions

- `model(xdata, parameters)`, unlike `curve_fit`'s `f(x, *parameters)`.
- QR of the column-scaled Jacobian, never the normal equations.
- Covariance is `inf` when observations equal parameters, as `curve_fit` does.
- A rank-deficient Jacobian raises instead of returning an `inf` covariance.
