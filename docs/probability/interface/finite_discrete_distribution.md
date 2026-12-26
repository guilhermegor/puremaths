# Finite discrete distribution

The base class for discrete laws with finitely many points. Given `pmf` and `points`, every summary is computed by summation, which also makes it the oracle a closed form is tested against. `support` returns the smallest and largest point.

## Theory

For points $x_1 < \dots < x_n$ with masses $p_i = P(X = x_i)$:

$$\mu = \sum_i x_i p_i, \qquad \sigma^2 = \sum_i x_i^2 p_i - \mu^2, \qquad E[X^k] = \sum_i x_i^k p_i$$

$$F(x) = \sum_{x_i \le x} p_i, \qquad F^{-1}(q) = \min\{x_i : F(x_i) \ge q\}$$

$$\gamma_1 = \frac{E[(X-\mu)^3]}{\sigma^3}, \qquad \gamma_2 = \frac{E[(X-\mu)^4]}{\sigma^4} - 3, \qquad H = -\sum_i p_i \ln p_i$$

Source: Costa Neto & Cymbalista, *Probabilidades*, chapter 2 (mean, variance and cdf; the book does not develop skewness, kurtosis or entropy). The kurtosis is the excess kurtosis (zero for a normal law), as in SciPy, and the entropy is in nats.

## From formula to code

Each summary sorts the points and then passes over it, so $O(n \log n)$ time and $O(n)$ extra space; `cdf` and `ppf` share one running sum, so `ppf(cdf(x))` returns a point $x$ exactly when its mass is large enough to change the cdf. Sums use `math.fsum`; the running sum is exact at each point (`fractions.Fraction`) and capped at 1, so `sf` is never negative. A point of zero mass is skipped before its power is taken, and `skewness` and `kurtosis` standardise each deviation first, so the square of a tiny variance is never formed (a variance that itself underflows to zero is still refused); the mass is multiplied into $z^2$ first, because $z^4$ alone overflows for a very rare point. The variance is computed in its central form $\sum (x_i - \mu)^2 p_i$, never negative, instead of $E[X^2] - \mu^2$, which cancels when the mean is large against the spread and could make `std` raise. `skewness` and `kurtosis` raise `ValueError` for a zero variance. `ppf(0)` is the first point (SciPy returns `lower - 1`, a sentinel with no meaning on a general set of points). A total within $10^{-12}$ of 1 is rounding, so the cdf is exactly 1 from the last point that carries mass; a total further below 1 is left as it is. Every summary checks the law first and raises `ValueError` for a repeated point, a mass that is negative or not finite, or a total above $1 + 10^{-6}$. A total above 1 by less than that is accepted, since masses computed through `lgamma` for a large $n$ miss 1 by more than rounding, and the cdf is capped at 1; `ppf` and `isf` read the same capped sum. `sf` sums the masses above $x$ on their own, so a tail of $10^{-20}$ is not lost, as $1 - F(x)$ would lose it; below the first point it is 1. `isf` returns the smallest point with `sf` at most $q$ instead of $F^{-1}(1 - q)$, which would skip a point when $1 - q$ rounds up past a step. A mass too small to move the cdf is therefore seen by `sf` and `isf` and not by `ppf`: with masses $1$ and $10^{-20}$, `ppf(1)` is the first point and `isf(0)` the second. `moment(k)` raises `ValueError` for $k < 0$.

The summation defaults refuse an empty tuple of points, or one holding `inf` or NaN, with a `ValueError`. Terms with $p = 0$ are skipped in the entropy ($0 \ln 0 = 0$). A closed form that exists for a finite law, such as the equally spaced discrete uniform with $(x_1 + x_n)/2$ and $h^2(n^2-1)/12$, is checked against these defaults.

## Usage

```python
--8<-- "docs/examples/probability/interface/finite_discrete_distribution.py"
```

## Use cases

Small empirical or tabulated laws (a scenario table of payoffs, the outcomes of a die, a hand-built mass function) get a mean, variance, quantiles and entropy with two methods written.

## API reference

::: puremaths.probability.interface.finite_discrete_distribution
