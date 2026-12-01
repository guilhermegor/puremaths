# Moments

Sample skewness and kurtosis, the standardised third and fourth central moments.

## Theory

With central moments $m_k=\frac1n\sum_i(x_i-\bar{x})^k$:

$$g_1=\frac{m_3}{m_2^{3/2}},\qquad g_2=\frac{m_4}{m_2^{2}}-3.$$

Skewness is positive when the right tail is longer. $g_2$ is the excess kurtosis (0 for a normal); Pearson's kurtosis is $g_2+3$. The bias-corrected forms are

$$G_1=\frac{\sqrt{n(n-1)}}{n-2}\,g_1,\qquad G_2=\frac{n-1}{(n-2)(n-3)}\big((n+1)\,g_2+6\big).$$

## From formula to code

- Central moments are computed in two passes with exactly summed terms (`math.fsum`), O(n) time.
- `bool_bias=True` returns $g_1$ and $g_2$; `bool_bias=False` returns $G_1$ (needs $n\ge3$) and $G_2$ (needs $n\ge4$). `bool_fisher=False` adds 3 to the kurtosis.
- A constant sample has $m_2=0$ and an undefined shape; it raises `ValueError` rather than returning NaN.

## Usage

```python
--8<-- "docs/examples/statistics/descriptive/moments.py"
```

## Use cases

Checking returns for fat tails before trusting a normal model, spotting asymmetric error distributions, normality diagnostics.

### When to use which

| Situation | Use | Why |
|---|---|---|
| Describing the sample itself | biased forms (default) | Plain moment ratios |
| Estimating a population value from a small sample | `bool_bias=False` | Corrects the bias for normal data |
| Comparing to a normal | Fisher (default) | A normal gives 0 |
| Textbook convention of 3 for a normal | `bool_fisher=False` | Pearson's definition |

## API reference

::: puremaths.statistics.descriptive.moments
