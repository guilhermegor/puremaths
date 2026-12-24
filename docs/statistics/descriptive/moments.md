# Moments

Sample skewness and kurtosis (the standardised third and fourth central moments) under three estimators each, plus Bowley's quartile skewness.

## Theory

With central moments $m_k=\frac1n\sum_i(x_i-\bar{x})^k$, Joanes and Gill (1998) compare three estimators. Skewness:

$$g_1=\frac{m_3}{m_2^{3/2}},\qquad G_1=\frac{\sqrt{n(n-1)}}{n-2}\,g_1,\qquad b_1=\Big(\frac{n-1}{n}\Big)^{3/2} g_1.$$

Excess kurtosis:

$$g_2=\frac{m_4}{m_2^{2}}-3,\qquad G_2=\frac{n-1}{(n-2)(n-3)}\big((n+1)\,g_2+6\big),\qquad b_2=\frac{m_4}{m_2^2}\Big(\frac{n-1}{n}\Big)^{2}-3.$$

Skewness is positive when the right tail is longer. Pearson's kurtosis is the excess plus 3. Bowley's coefficient uses quartiles only, so outliers barely move it:

$$B=\frac{Q_3+Q_1-2Q_2}{Q_3-Q_1}\in[-1,1].$$

## From formula to code

- Central moments are computed in two passes with exactly summed terms (`math.fsum`), O(n) time. The sample is first divided by a power of two and shifted by its first value, which changes neither statistic and keeps nearly equal observations symmetric.
- `str_estimator` selects `"g"` (default), `"G"` (needs $n\ge3$ for skewness, $n\ge4$ for kurtosis) or `"b"`; the factors live in dictionaries, so the valid names are their keys. `bool_fisher=False` adds 3 to the kurtosis.
- A constant sample has $m_2=0$ and an undefined shape; it raises `ValueError` rather than returning NaN, as does too small a sample or an unknown estimator.
- `bowley_skewness` takes the three quartiles from `quantile` (Hyndman-Fan type 7 by default, `int_type` to change it) and raises when $Q_3=Q_1$.

## Usage

```python
--8<-- "docs/examples/statistics/descriptive/moments.py"
```

## Use cases

Checking returns for fat tails before trusting a normal model, spotting asymmetric error distributions, a robust asymmetry measure when outliers are present.

### When to use which

| Situation | Use | Why |
|---|---|---|
| Describing the sample itself | `"g"` (default) | Plain moment ratios, matches `scipy.stats` with `bias=True` |
| Estimating a population value from a small sample | `"G"` | Bias-corrected for normal data, matches `bias=False` |
| Minimum mean squared error under normality, skewness | `"b"` | Smallest error of the three |
| Minimum mean squared error under normality, kurtosis | `"g"` | Smallest error of the three |
| Comparing to a normal | Fisher (default) | A normal gives 0 |
| Heavy outliers | `bowley_skewness` | Depends only on quartiles |

## API reference

::: puremaths.statistics.descriptive.moments
