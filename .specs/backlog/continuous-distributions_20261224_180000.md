# Work ledger — continuous distributions (#26)

Branch `feat/26-continuous-distributions`.

## Done

- [x] Uniform, Student t, chi-squared and F under `probability/continuous/`, with tests, study
      pages and examples.

## Open

- [ ] `_quantile.py` bisection is a stand-in until the root finders of #57 are on main.
- [ ] Raise the `puremaths.errors` classes once they exist.

## Decisions

- Undefined moments raise `ValueError`; divergent ones return `inf`.
- Degrees of freedom are limited to `[1e-3, 1e8]`.
- A quantile outside the normal float range raises `ArithmeticError`.
- NaN input raises `ValueError`, as the architecture page asks.
