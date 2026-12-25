# Pascal distribution

The trial on which the $r$-th success happens: the negative binomial counted in trials.

## Theory

$$P(X = k) = \binom{k-1}{r-1} p^r q^{k-r}, \quad k = r, r+1, \dots, \qquad E(X) = \frac rp, \qquad \sigma^2(X) = \frac{rq}{p^2}$$

It is the sum of $r$ independent [geometric](geometric.md) variables, and $r = 1$ is the geometric law. Source: Costa Neto & Cymbalista, *Probabilidades*, chapter 4.

## From formula to code

`Pascal(int_successes, float_p=...)` is $(r, p)$. **SciPy's `nbinom(r, p)` counts failures** $Y = X - r$, so `pmf(k) == nbinom.pmf(k - r, r, p)` and the mean is `nbinom.mean() + r`.

The law has infinitely many points, so it is a `DiscreteDistribution` with closed forms; there is no `skewness` or `entropy`.

**Domain.** $r \ge 1$, $0 < p \le 1$ and a mean $r/p$ of at most $10^7$; otherwise, and for a NaN argument, `ValueError`. The limit is where the incomplete beta function stops resolving its shapes in the tails.

**Mass.** $P(X = k) = \tfrac rk P(B = r)$ with $B$ binomial on $k$ trials, computed by Loader's expansion.

**Tails.** `cdf` is $I_p(r, k-r+1)$ and `sf` is $I_q(k-r+1, r)$, each computed directly. Past $r + 10^{10}$ the true `sf` is below the smallest `float64` and 0 is returned.

**Error.** Largest relative error seen, on the tail below one half, from $-8$ to $+37$ standard deviations (samples, not a proof):

| $r$, $p$ | `cdf` | `sf` |
|---|---|---|
| $r \le 10$, $p \ge 10^{-3}$ | $10^{-11}$ | $3 \cdot 10^{-10}$ |
| $r \le 3$, $p$ near $10^{-7}$ | $10^{-15}$ | $10^{-6}$ |
| $r = 10^5$ or $10^6$ | $10^{-9}$ | $2 \cdot 10^{-9}$ |
| $r = 5 \cdot 10^6$ | $2 \cdot 10^{-8}$ | $10^{-8}$ |

The second row loses digits because $q = 1 - p$ keeps few digits of a small $p$; there a value above one half can also be off by $3 \cdot 10^{-8}$. The last two rows are against SciPy, the first two against 40-digit sums.

**Quantiles.** `ppf` and `isf` search the law's own `cdf` and `sf`. At a level that is exactly a step, such as `cdf(9) = 1/2` for $r = 5$, $p = 1/2$, rounding in the last digits can give the next point.

**Cost.** `pmf` is $O(1)$. A quantile is a search over `cdf` or `sf`, a few dozen evaluations: under a second for moderate $r$, up to a few seconds at $r = 10^6$.

## Usage

```python
--8<-- "docs/examples/probability/discrete/pascal.py"
```

## Use cases

Attempts until a set number of sales, over-dispersed counts such as claims.

## API reference

::: puremaths.probability.discrete.pascal
