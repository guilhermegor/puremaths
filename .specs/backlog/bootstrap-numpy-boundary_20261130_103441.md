# Bootstrap: numpy and the dependency boundary (#3)

Branch `chore/3-bootstrap-numpy-boundary`, PR #40.

## Done

- [x] Remove the lib-minimal starter `main` (module, test, re-export, docs).
- [x] Add `numpy` as the only runtime dependency.
- [x] Ban scipy, sklearn, statsmodels, sympy, cvxopt, mystic, numdifftools and the
      algorithmic half of numpy in `src/` with ruff `TID251`; exempt `tests/` (oracles).
- [x] Add `as_float_array` (ArrayLike in, float64 ndarray out; dict and set refused).
- [x] Should-fail test: ruff rejects `np.linalg.solve` in a `src/` probe file.
- [x] README Features/Usage and docs updated.

## Open

- [ ] Remaining unused scaffold modules: removed before 1.0.0 in #23.

## Decisions

- `as_float_array` carries `# type-checker-ok`: the runtime checker samples numpy's
  `ArrayLike` protocols and rejected the valid tuple `(1.5, 2)`.
