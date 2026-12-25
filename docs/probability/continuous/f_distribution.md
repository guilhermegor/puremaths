# F (Fisher-Snedecor)

The law of a ratio of two independent chi-squared variables, each divided by its degrees of
freedom.

## Theory

With $y = \nu_1 x / (\nu_1 x + \nu_2)$:

$$F(x) = I_y(\nu_1/2, \nu_2/2), \qquad S(x) = I_{1-y}(\nu_2/2, \nu_1/2)$$

$$f(x) = \frac{y^{\nu_1/2} (1 - y)^{\nu_2/2}}{x\, B(\nu_1/2, \nu_2/2)}$$

The mean $\nu_2 / (\nu_2 - 2)$ is infinite for $\nu_2 \le 2$. The variance is infinite for
$2 < \nu_2 \le 4$ and undefined for $\nu_2 \le 2$, where `var` raises `ValueError`. At 0 the
density is infinite for $\nu_1 < 2$, 1 for $\nu_1 = 2$ and 0 for $\nu_1 > 2$.

## From formula to code

`float_degrees_of_freedom_numerator` is $\nu_1$ (SciPy's `dfn`) and
`float_degrees_of_freedom_denominator` is $\nu_2$ (`dfd`), both in $[10^{-3}, 10^8]$; outside
it the class raises `ValueError`. $y$ and $1 - y$ come from the odds $\nu_1 x / \nu_2$, so
neither is rounded through the other. Quantiles bisect the floats of $[0, \infty]$.

Observed relative error, by random sampling and not a proof:

| $\nu_1$, $\nu_2$ | `pdf` | `cdf`, `sf` |
|---|---|---|
| up to $10^4$ | $10^{-11}$ | $10^{-7}$ |
| up to $10^6$ | $10^{-11}$ | $10^{-7}$ |
| up to $10^8$ | $10^{-11}$ | $10^{-5}$ |

The density was compared with mpmath; `cdf` and `sf` with SciPy, and with mpmath where SciPy is
wrong (it returns `sf = 1` where the mass sits next to 0). A quantile inverts `cdf` or `sf`, so its relative error is theirs multiplied by
$F(x) / (x f(x))$, or $S(x) / (x f(x))$ on the upper side, which is large where the
law has little density for its mass (about $2/\nu_1$ next to 0 and
$2/\nu_2$ in the far upper tail). It can
therefore exceed their error. A quantile outside the `float64` range raises `ArithmeticError`. With
both degrees of freedom near $10^8$ a quantile takes about ten seconds.

## Usage

```python
--8<-- "docs/examples/probability/continuous/f_distribution.py"
```

## Use cases

Comparing two variances, analysis of variance and the joint significance of regressors.

## API reference

::: puremaths.probability.continuous.f_distribution
