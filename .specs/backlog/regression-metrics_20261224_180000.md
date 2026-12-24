# Work ledger — regression metrics and information criteria (#21)

Branch `feat/21-regression-metrics`.

## Done

- [x] `metrics/regression_metrics.py`: MSE, MAE, R², Gaussian log-likelihood, AIC and BIC, with
      tests, study page and example; scikit-learn added to the dev group as the oracle.

## Decisions

- R² of constant observations raises (`0/0` or `x/0`); a perfect fit raises in the
  log-likelihood; unrepresentable results raise `ArithmeticError`.
- AIC and BIC take a log-likelihood; `int_parameters` counts every estimated parameter,
  the error variance included.

## Open

- `as_sample` is imported from `statistics.descriptive._vector`; moving it to `_internal` is a
  follow-up, not done here.
