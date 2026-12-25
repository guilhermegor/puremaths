# Interpolation limits (#92)

Branch `fix/92-interpolation-limits`.

## Done

- [x] Review 6506905715: ordinates are scaled only without loss, the spline is checked inside the knots, and a failed unit-scaled attempt is retried in the data's units.
- [x] Review 6504727960: arithmetic runs in unit-scaled coordinates, so tiny data no longer underflows.
- [x] Review 6506719746: lost ordinate bits enter the error bound and all-zero ordinates return at once.
- [x] Lagrange, Newton and the spline outside its knots fall back to exact rational arithmetic when the rounding-error bound does not prove `1e-8`.
- [x] Nearest decides midpoints vectorised.
- [x] The extreme-spacing oracle test requires every grid to be accepted.
- [x] The oracle no longer passes `BarycentricInterpolator(rng=)`.
- [x] Docs: ignored slope arguments, tiny derivatives, a source for the Thomas algorithm.

## Open

- [ ] Decide whether the spline error bound is worth its lines: evaluating exactly outside the knots would remove it, at a much slower near extrapolation.
