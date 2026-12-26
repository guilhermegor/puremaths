# Chi-squared

The law of a sum of $\nu$ squared standard normal variables, extended to any $\nu > 0$.

## Theory

$$f(x) = \frac{x^{\nu/2 - 1} e^{-x/2}}{2^{\nu/2}\, \Gamma(\nu/2)}, \qquad
F(x) = P(\nu/2, x/2), \qquad S(x) = Q(\nu/2, x/2)$$

$P$ and $Q$ are the regularized incomplete gamma functions. $E(X) = \nu$ and
$\sigma^2(X) = 2\nu$. At 0 the density is infinite for $\nu < 2$, $1/2$ for $\nu = 2$ and 0 for
$\nu > 2$.

## From formula to code

`float_degrees_of_freedom` is $\nu$, SciPy's `df`, in $[10^{-3}, 10^8]$; outside it the class
raises `ValueError`. `cdf` and `sf` each call their own incomplete gamma. The density is
written around its mode with Stirling's series, so large $\nu$ does not cancel. Quantiles
bisect the floats of $[0, \infty]$, on `sf` when the upper side is the smaller one.

Observed relative error, by random sampling and not a proof:

| $\nu$ | `pdf` | `cdf`, `sf` |
|---|---|---|
| up to $10^4$ | $10^{-11}$ | $10^{-10}$ |
| up to $10^6$ | $10^{-11}$ | $10^{-8}$ |
| up to $10^8$ | $10^{-11}$ | $10^{-6}$ |

The density was compared with mpmath and the rest with SciPy. At $\nu$ near $10^8$ SciPy's own
lower tail is off by up to 20%, checked against mpmath. A quantile inverts `cdf` or `sf`, so its relative error is theirs multiplied by
$F(x) / (x f(x))$, or $S(x) / (x f(x))$ on the upper side, which is large where the
density is flat next to 0 (about $2/\nu$ in the lower tail of chi-squared). It can
therefore exceed their error, and one below the smallest normal float raises `ArithmeticError` (the
median for $\nu = 10^{-3}$). A quantile takes about a second at $\nu = 10^8$.

## Usage

```python
--8<-- "docs/examples/probability/continuous/chi_squared.py"
```

## Use cases

Goodness-of-fit and independence tests, and confidence intervals for a variance.

## API reference

::: puremaths.probability.continuous.chi_squared
