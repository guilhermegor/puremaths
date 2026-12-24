# Discrete distribution

The base class for distributions defined by a probability mass function. Given `pmf` and a finite `support`, every summary is computed by summation, which also makes it the oracle a closed form is tested against.

## Theory

For a support $x_1 < \dots < x_n$ with masses $p_i = P(X = x_i)$:

$$\mu = \sum_i x_i p_i, \qquad \sigma^2 = \sum_i x_i^2 p_i - \mu^2, \qquad E[X^k] = \sum_i x_i^k p_i$$

$$F(x) = \sum_{x_i \le x} p_i, \qquad F^{-1}(q) = \min\{x_i : F(x_i) \ge q\}$$

$$\gamma_1 = \frac{E[(X-\mu)^3]}{\sigma^3}, \qquad \gamma_2 = \frac{E[(X-\mu)^4]}{\sigma^4} - 3, \qquad H = -\sum_i p_i \ln p_i$$

Source: Costa Neto & Cymbalista, *Probabilidades*, chapter 2 (mean, variance and cdf; the book does not develop skewness, kurtosis or entropy). The kurtosis is the excess kurtosis (zero for a normal law), as in SciPy, and the entropy is in nats.

## From formula to code

Each summary sorts the support and then passes over it, so $O(n \log n)$ time and $O(n)$ extra space; `cdf` and `ppf` share one running sum, so `ppf(cdf(x))` returns a support point $x$ exactly when its mass is large enough to change the cdf. Sums use `math.fsum`; the running sum is exact at each point (`fractions.Fraction`) and capped at 1, so `sf` is never negative. A point of zero mass is skipped before its power is taken, and `skewness` and `kurtosis` standardise each deviation first, so the square of a tiny variance is never formed (a variance that itself underflows to zero is still refused); the mass is multiplied into $z^2$ first, because $z^4$ alone overflows for a very rare point. The variance is computed in its central form $\sum (x_i - \mu)^2 p_i$, never negative, instead of $E[X^2] - \mu^2$, which cancels when the mean is large against the spread and could make `std` raise. `skewness` and `kurtosis` raise `ValueError` for a zero variance. `ppf(0)` is the first support point (SciPy returns `lower - 1`, a sentinel with no meaning on a general support), and the running sum can end a hair under 1, so $q = 1$ returns the last one.

The summation defaults refuse an empty support, or one with a non-finite point, with a `ValueError` naming the method to override; a Poisson or geometric law supplies its closed forms instead. Terms with $p = 0$ are skipped in the entropy ($0 \ln 0 = 0$).

A law with infinite support (Poisson, geometric) cannot be summed over a finite tuple and overrides these with its closed form; a closed form that exists for a finite law, such as the equally spaced discrete uniform with $(x_1 + x_n)/2$ and $h^2(n^2-1)/12$, is checked against these defaults.

## Usage

```python
--8<-- "docs/examples/probability/interface/discrete_distribution.py"
```

## Use cases

Small empirical or tabulated laws (a scenario table of payoffs, the outcomes of a die, a hand-built mass function) get a mean, variance, quantiles and entropy with two methods written.

## API reference

::: puremaths.probability.interface.discrete_distribution
