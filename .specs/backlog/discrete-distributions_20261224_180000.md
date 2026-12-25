# Work ledger — discrete distributions (#15)

Branch `feat/15-discrete-distributions`.

## Done

- [x] `Bernoulli`, `Binomial`, `Geometric`, `Poisson` under `probability/discrete/`.
- [x] Tests against SciPy, study pages, examples.

## Open

- [ ] `rvs`: random generation is #16.
- [ ] The normal approximation is tested against `scipy.stats.norm`; #11 brings the normal law.
- [ ] `cdf` and `sf` lose digits as `n` or the mean grows (about `1e-5` relative at `n = 1e9`),
      from the `ln Γ` differences inside `special.gamma_beta`.

## Decisions

- `pmf` is Loader's saddle-point expansion; `cdf` and `sf` are the incomplete beta and gamma.
- Domains: `n <= 1e9`, `mean <= 9.9e7` (the incomplete gamma takes shapes up to `1e8`).
- NaN raises `ValueError`, as the architecture rules ask; the base classes still pass it through.
- `ppf(0)` is the first point; `ppf(1)` and `isf(0)` are the last point with mass.
- `_quantile.py` and `_saddle_point.py` are private modules shared within the folder.
