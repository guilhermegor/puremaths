# Work ledger — descriptive statistics (#20)

Branch `feat/20-descriptive-statistics`.

## Done

- [x] `central_tendency`: arithmetic, geometric, harmonic mean, median (quickselect), mode.
- [x] `dispersion`: variance and standard deviation (Welford, `int_ddof`), EWMA variance series.
- [x] `quantiles`: Hyndman-Fan types 1-9, type 7 default, by quickselect.
- [x] `moments`: skewness and kurtosis, biased and unbiased, Fisher and Pearson.
- [x] `covariance`: pair and matrix covariance and correlation.
- [x] Study pages, runnable examples and unit tests pinned to literal reference values.

## Open

- [ ] Reference values were generated with NumPy (scipy is not installed); a scipy oracle can be added when the dev group declares it.

## Decisions

- Private `_vector.py` holds the shared input check and quickselect.
- Second argument of `covariance`, `correlation` and `quantile` is keyword-only (ruff `max-positional-args = 1`).
- Mode ties resolve to the smallest value; constant samples raise in skewness, kurtosis and correlation.
- EWMA returns the whole series, seeded with `r[0]**2`, zero-mean returns.
- Data matrices are observations in rows, variables in columns.
- Skewness and kurtosis mirror the biased/unbiased and Fisher/Pearson switches of scipy.stats; nothing beyond the issue.
