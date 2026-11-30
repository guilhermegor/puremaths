# Work ledger — distribution interface (#41)

Branch `feat/41-distribution-interface`.

## Done

- [x] `Distribution`, `DiscreteDistribution`, `ContinuousDistribution` under `probability/interface/`.
- [x] Tests with toy laws pinned to literal values; module pages, examples.

## Open

- [ ] hypothesis property test (closed form equals summation default): hypothesis is not a dev
      dependency; each concrete distribution's PR adds it with its own check.

## Decisions

- `std` is a concrete default `sqrt(var)`, not abstract, so a subclass writes only `var`.
- `support()` returns a tuple (points, or the two bounds), `kurtosis` is the excess kurtosis.
- Log methods return `-inf` at zero instead of raising.
- Private `_helpers.py` holds the shared log and probability-range checks.
