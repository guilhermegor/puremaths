# Binomial distribution

The number of successes in $n$ independent trials that each succeed with probability $p$.

## Theory

$$P(X = k) = \binom{n}{k} p^k q^{n-k}, \quad k = 0, 1, \dots, n, \qquad q = 1 - p$$

$$E(X) = np, \qquad \sigma^2(X) = npq, \qquad \gamma_1 = \frac{q - p}{\sqrt{npq}}, \qquad \gamma_2 = \frac{1 - 6pq}{npq}$$

A binomial is the sum of $n$ Bernoulli trials, so its mean and variance are $n$ times theirs. Source: Costa Neto & Cymbalista, *Probabilidades*, chapter 4.

### Normal approximation

When $np \ge 5$ and $nq \ge 5$ (stricter authors ask for 10 or 15), $X \approx Y \sim N(np, npq)$. A discrete point becomes an interval of width 1, the **continuity correction**:

$$P(X = k) \approx P(k - \tfrac12 \le Y \le k + \tfrac12), \qquad P(k_1 < X \le k_2) \approx P(k_1 + \tfrac12 \le Y \le k_2 + \tfrac12)$$

The lower bound is strict, so its edge moves **up** by half a unit, not down. Source: Costa Neto & Cymbalista, *Probabilidades*, chapter 5, section 5, p. 122.

The error is of order $1/\sqrt{npq}$. The correction improves the cdf, and the total error over the point masses. On a skewed law it need not improve every single point: on $B(1000, 0.95)$ the largest error of a point mass is slightly smaller without it.

## From formula to code

`Binomial(int_trials, float_p=...)` maps to the book's and SciPy's $n$ and $p$. The domain is $0 \le n \le 10^9$ and $0 \le p \le 1$; outside it the constructor raises `ValueError`.

**Mass.** $\binom{n}{k}$ overflows and $\ln n! - \ln k! - \ln(n-k)!$ cancels, losing seven digits at $n = 2 \cdot 10^6$. `pmf` and `logpmf` use Loader's saddle-point expansion instead. With $\delta(n) = \ln n! - \ln(\sqrt{2\pi n}\,(n/e)^n)$ and $D(x, m) = x \ln(x/m) + m - x$:

$$\ln P(X = k) = \delta(n) - \delta(k) - \delta(n-k) - D(k, np) - D(n-k, nq) + \tfrac12 \ln \frac{n}{2\pi k (n-k)}$$

**Tails.** `cdf` and `sf` are regularised incomplete beta functions, each tail computed on its own side and never as 1 minus the other:

$$P(X \le k) = I_q(n-k,\, k+1), \qquad P(X > k) = I_p(k+1,\, n-k)$$

Below $p = 10^{-8}$ the one exception applies: `cdf` is $1 - $ `sf`. There $q = 1 - p$ keeps few digits of $p$, or none below $10^{-16}$, where `cdf(0)` would be exactly 1 although $P(X > 0) \approx np$. The mean is then at most 10, so `cdf` is at least $4 \cdot 10^{-5}$ and the subtraction costs about $10^{-11}$ relative at worst.

**Quantiles.** `ppf` and `isf` search the law's own `cdf` and `sf` for the first integer that reaches the level, so they agree with them at every step. `ppf(0)` and `isf(1)` are 0 (SciPy's `ppf(0)` is $-1$). `ppf(1)` and `isf(0)` are $n$, or 0 when $p = 0$.

**Summaries.** `mean`, `var`, `skewness` and `kurtosis` are closed forms. `moment` and `entropy` sum over all $n + 1$ points, so they and `points` raise `ValueError` above $n = 10^6$.

**Edges.** $n = 0$, $p = 0$ and $p = 1$ are point masses, and `skewness` and `kurtosis` then raise `ValueError`. `pmf` is 0 at a non-integer and `cdf` is a step function. NaN raises `ValueError`; $\pm\infty$ are accepted.

**Error.** Largest relative error seen against 40-digit values, at 0, 1, 3, 8, 20 and 37 standard deviations from the mean, for $p$ in $\{10^{-7}, 0.001, 0.3, 0.5, 0.999\}$ (samples, not a proof; values below $10^{-300}$ left out). `cdf` and `sf` are measured on the smaller tail.

| $n$ up to | `pmf` | `cdf`, `sf` |
|---|---|---|
| $10^3$ | $10^{-12}$ | $2 \cdot 10^{-12}$ |
| $10^5$ | $10^{-12}$ | $5 \cdot 10^{-10}$ |
| $10^7$ | $5 \cdot 10^{-12}$ | $5 \cdot 10^{-8}$ |
| $10^9$ | $2 \cdot 10^{-11}$ | $10^{-5}$ |

The loss in `cdf` and `sf` comes from the [incomplete beta](../../special/gamma_beta.md), which subtracts large $\ln\Gamma$ values. A tail takes up to about a second near the mean at $n = 10^9$, and a quantile several seconds.

## Usage

```python
--8<-- "docs/examples/probability/discrete/binomial.py"
```

## Use cases

Defaults in a portfolio of equal and independent loans, defective parts in a sample, up moves in a binomial tree.

## API reference

::: puremaths.probability.discrete.binomial
