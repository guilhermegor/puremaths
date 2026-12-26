# Work ledger - root finding limits (#91)

Branch `fix/91-root-finding-limits`.

## Done

- [x] `newton_system` scales columns after rows; separate pivot floors for analytic and
      finite-difference Jacobians.
- [x] NaN or infinite derivative, chord or Jacobian raises at once.
- [x] The error of the widened difference sample is chained as `__cause__`.
- [x] `secant`: a flat chord after the first step returns `converged=False`; divides before
      multiplying.
- [x] Pole note on the page; alias test uses `np.shares_memory`.

## Open

- [ ] Parameter names (#89), `puremaths.errors` (#88) and the move to `linear_algebra` (#90).

## Decisions

- The system `v0 + 1e-16*v1 = 2`, `v0 - 1e-16*v1 = 0` now solves to (1, 1e16) with `jac`. The
  #57 refusal test keeps its name and now runs it without `jac` from (1, 0), where it is still
  refused because the difference in `v1` is lost to rounding.
- Three #57 tests of `converged=False` outside the domain now stop after one step
  (`max_iter=1`): a further step raises on the NaN derivative.
- Open solvers judge a step relative to the unknown below 1 (never looser than before), or
  absolute with the residual down to `tol` times its starting value. A wider difference sample
  replaces a non-zero narrow one only when they agree within its rounding noise.
