# Work ledger — regression metrics and information criteria (#21)

Branch `feat/21-regression-metrics`.

## Done

- [x] `metrics/regression_metrics.py`: MSE, MAE, R², Gaussian log-likelihood, AIC and BIC, with
      tests, study page and example; scikit-learn added to the dev group as the oracle.

Completed — kept as a record.

## Decisions

- R² of constant observations raises (`0/0` or `x/0`); a perfect fit raises in the
  log-likelihood; unrepresentable results raise `ArithmeticError`.
- A subnormal mean error is returned when it is exact and refused when it would be rounded:
  a rounded subnormal has lost relative accuracy.
- AIC and BIC take a log-likelihood; `int_parameters` counts every estimated parameter,
  the error variance included.

- `as_sample` moved from `statistics.descriptive._vector` to `_internal/utils/arrays.py`,
  because two sections use it.
