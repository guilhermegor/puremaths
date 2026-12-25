# Work ledger - nonlinear least squares (#14)

Branch `feat/14-nonlinear-least-squares`.

## Done

- [x] `numerical/least_squares.py`: `gauss_newton`, `levenberg_marquardt`, `LeastSquaresResult`.
- [x] Tests: exponential decay recovery, `scipy.optimize.curve_fit` oracle, failure paths.
- [x] Page `docs/numerical/least_squares.md` and runnable example.
- [x] `origin/main` merged: the local `VectorInput` annotation is gone (#84), and the shared
      array-input tests cover both solvers.

## Open

- [ ] Open the PR (#60 is merged, `origin/main` is merged into the branch).
- [ ] Share now that #53, #57 and #72 are merged: `_triangularise` / `_back_substitute`
      (a QR belongs in `linear_algebra`), the finite-difference Jacobian (#57
      `_central_jacobian`, #72 step rule), and `_norm`, `_require_finite`, `_require_shape`.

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
