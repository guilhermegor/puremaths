# Work ledger — curve interpolation (#24)

Branch `feat/24-curve-interpolation`.

## Done

- [x] `numerical/curve_interpolation.py`: log-linear and monotone cubic, tests, page, example.

## Open

- [ ] Open the PR.

## Decisions

- Flat forward and log-linear on discount factors are the same curve, so there is one function.
- PCHIP slopes (SciPy's rule), not the Hyman filter.
- Public parameters take the target names (`array_x`), ahead of `interpolation.py`.
- Imports the private knot checks of `interpolation.py`; moving them to a private module of the
  folder waits for the open change to that file.
