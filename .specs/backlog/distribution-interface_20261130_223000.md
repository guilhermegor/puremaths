# Work ledger — distribution interface (#41)

Branch `feat/41-distribution-interface`.

## Done

- [x] `Distribution`, `DiscreteDistribution`, `FiniteDiscreteDistribution`, `ContinuousDistribution` under `probability/interface/`.
- [x] Tests with toy laws pinned to literal values; module pages, examples.

## Open

- [ ] hypothesis property test (closed form equals summation default): hypothesis is not a dev
      dependency; each concrete distribution's PR adds it with its own check.

## Decisions

- `std` is a concrete default `sqrt(var)`, not abstract, so a subclass writes only `var`.
- `support()` returns the bounds `(lower, upper)` for every law, as SciPy does (owner,
  2026-12-24); `kurtosis` is the excess kurtosis.
- `FiniteDiscreteDistribution` (abstract `points()`) holds the summation defaults;
  `DiscreteDistribution` keeps only `pmf` and `logpmf`. Inheritance depth is 3, by owner
  decision.
- `moment`, `skewness`, `kurtosis` and `entropy` live only on the finite class, not abstract on
  `DiscreteDistribution`: the smaller surface. A consumer typed against the base cannot call
  what an infinite law lacks, and no infinite law is forced to derive four closed forms.
- Log methods return `-inf` at zero instead of raising.
- `_internal/utils/probability_checks.py` holds the shared log, probability-range and support checks.
- Public `ppf` validates `q` and calls the abstract `_ppf` (Template Method); `hazard` is `inf` where `sf == 0`.
- Summation defaults refuse no points, or a non-finite one (a bad `points()` can still list
  it); `ppf(0)` is the first point, unlike SciPy's `lower - 1`.
