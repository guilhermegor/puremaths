# Work ledger — descriptive statistics (#20)

Branch `feat/20-descriptive-statistics`.

## Done

- [x] `central_tendency`: arithmetic, geometric, harmonic mean, median (quickselect), mode.
- [x] `dispersion`: variance and standard deviation (Welford, `int_ddof`), EWMA variance series.
- [x] `quantiles`: Hyndman-Fan types 1-9, type 7 default, by quickselect.
- [x] `moments`: skewness and kurtosis, biased and unbiased, Fisher and Pearson.
- [x] `covariance`: pair and matrix covariance and correlation.
- [x] Study pages, runnable examples and unit tests pinned to literal reference values.

## Review rounds

- [x] scipy is a dev dependency; `test_moments.py` uses it as an oracle for the skewness and kurtosis estimators.
- [x] Review round: constant samples detected on the values, 1-D check on paired series, iterative quickselect, overflow-safe arithmetic mean.
- [x] Second review round: quantile returns the order statistic itself when the weight is 0 or both are equal; skewness, kurtosis and correlation rescale by a power of two before taking moments; harmonic mean takes reciprocals relative to the minimum.
- [x] Third review round: variance, covariance and moments work on rescaled, shifted data, Bowley on rescaled quartiles; EWMA weights before squaring; negative quantile fraction clamped; mode tallies without `np.unique`; covariance uses elementwise products and sums instead of `@`; scipy is installed below Python 3.15 only.
- [x] Fourth review round: the quantile fuzz scales with the position; Bowley takes differences before subtracting them.

## Decisions

- Private `_vector.py` holds the shared input check and quickselect.
- Second argument of `covariance`, `correlation` and `quantile` is keyword-only (ruff `max-positional-args = 1`).
- Mode ties resolve to the smallest value; constant samples raise in skewness, kurtosis and correlation.
- EWMA returns the whole series, seeded with `r[0]**2`, zero-mean returns.
- Data matrices are observations in rows, variables in columns.
- Skewness and kurtosis mirror the biased/unbiased and Fisher/Pearson switches of scipy.stats; nothing beyond the issue.
