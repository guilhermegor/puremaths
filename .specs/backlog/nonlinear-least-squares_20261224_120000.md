# Work ledger - nonlinear least squares (#14)

Branch `feat/14-nonlinear-least-squares`.

## Done

- [x] `numerical/least_squares.py`: `gauss_newton`, `levenberg_marquardt`, `LeastSquaresResult`.
- [x] Tests: exponential decay recovery, `scipy.optimize.curve_fit` oracle, failure paths.
- [x] Page `docs/numerical/least_squares.md` and runnable example.

## Open

- [ ] Open the PR (#60 is merged, `origin/main` is merged into the branch).
- [ ] `type_checker` rejects a tuple passed as `ArrayLike` on Python 3.11, in every public
      function annotated so (for example `arithmetic_mean((1.0, 2.0))`). This module widens its
      own annotations (`VectorInput`); the checker itself needs the fix.
- [ ] Share once #53 (`linear_algebra`), #57 and #72 merge: `_triangularise` / `_back_substitute`
      (a QR belongs in `linear_algebra`), the finite-difference Jacobian (#57
      `_central_jacobian`, #72 step rule), and `_norm`, `_require_finite`, `_require_shape`.
- [ ] Result type convention is pending #64.

## Decisions

- `model(xdata, parameters)`, unlike `curve_fit`'s `f(x, *parameters)`.
- QR of the column-scaled Jacobian, never the normal equations.
- Covariance is `inf` when observations equal parameters, as `curve_fit` does.
- A rank-deficient Jacobian raises instead of returning an `inf` covariance.
- Callbacks get copies of `xdata` and the parameters, and their outputs are copied.
- With finite differences, convergence also needs the Jacobian to agree with one at half the
  step: without it a parameter near `1e-7` was reported converged at its starting value.
- The oracle test restarts `scipy.optimize.least_squares` at our result: from one shared start
  the two solvers reach different local minima of a sine.
