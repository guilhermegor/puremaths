# Work ledger — curve interpolation (#24)

Branch `feat/24-curve-interpolation`.

## Done

- [x] `numerical/curve_interpolation.py`: log-linear and monotone cubic, tests, page, example.

## Open

- [x] Open the PR (#105).
- [x] Answer reviews 6506397559 and 6506443849.
- [ ] Merge; whichever of #105 and #104 lands second reruns the tests.

## Decisions

- Flat forward and log-linear on discount factors are the same curve, so there is one function.
- PCHIP slopes (SciPy's rule), not the Hyman filter.
- Public parameters take the target names (`array_x`), ahead of `interpolation.py`.
- Own evaluation on scaled data instead of calling `linear_interpolation`; far cubic
  extrapolation raises when a rounding bound exceeds 1e-8 of the value.
- Imports the private knot checks of `interpolation.py`; moving them to a private module of the
  folder waits for the open change to that file.
