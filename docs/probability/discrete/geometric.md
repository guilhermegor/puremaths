# Geometric distribution

The number of the trial on which the first success happens, in independent trials with success probability $p$.

## Theory

$$P(X = k) = q^{k-1} p, \quad k = 1, 2, \dots, \qquad q = 1 - p$$

$$P(X > k) = q^k, \qquad E(X) = \frac1p, \qquad \sigma^2(X) = \frac{q}{p^2}$$

This law counts **trials**, so $k \ge 1$, as `scipy.stats.geom` does. Many texts count the failures before the success instead, from 0: subtract 1 to get theirs. Source: Costa Neto & Cymbalista, *Probabilidades*, chapter 4.

## From formula to code

`Geometric(float_p)` takes $p$ in $(0, 1]$. At $p = 0$ no trial ever succeeds, so the constructor raises `ValueError`.

With $\ell = \ln(1 - p)$ computed by `log1p`, `sf` is $e^{k\ell}$, `cdf` is $-\mathrm{expm1}(k\ell)$ and `logpmf` is $\ln p + (k-1)\ell$. Both tails keep their relative precision: `cdf(3)` is $3 \cdot 10^{-18}$ at $p = 10^{-18}$, where $1 - q^3$ gives 0. The relative error grows with $|k\ell|$, about $10^{-13}$ where the result is near the smallest `float64`.

- `ppf` and `isf` search the law's own `cdf` and `sf`, so they agree with them at every step. `ppf(0)` and `isf(1)` are 1 (SciPy's `ppf(0)` is 0). `ppf(1)` and `isf(0)` are $\infty$, or 1 when $p = 1$.
- A quantile beyond the `float64` range is `inf`; above $2^{53}$ it is the nearest `float`.
- `mean` and `var` are `inf` where they overflow.
- `pmf` is 0 at a non-integer and `cdf` is a step function. NaN raises `ValueError`; $\pm\infty$ are accepted.

## Usage

```python
--8<-- "docs/examples/probability/discrete/geometric.py"
```

## Use cases

Waiting times counted in trials: attempts until a call connects, periods until the first default at a constant hazard.

## API reference

::: puremaths.probability.discrete.geometric
