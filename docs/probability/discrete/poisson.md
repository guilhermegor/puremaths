# Poisson distribution

The number of events in an interval of length $t$, when they happen at a rate $\lambda$ per unit.

## Theory

The law rests on four assumptions:

1. events in intervals that do not overlap are independent;
2. the process is stationary: the rate does not change;
3. at most one event happens in a very small interval;
4. the probability of an event in a small interval is proportional to its length.

Then, with $\mu = \lambda t$:

$$P(X = k) = \frac{e^{-\mu} \mu^k}{k!}, \quad k = 0, 1, \dots, \qquad E(X) = \sigma^2(X) = \mu$$

Source: Costa Neto & Cymbalista, *Probabilidades*, chapter 4.

### Normal approximation

When $\mu \ge 5$ (or 10, or 15), $X \approx Y \sim N(\mu, \mu)$, with the continuity correction described on the [binomial page](binomial.md#normal-approximation). Source: Costa Neto & Cymbalista, *Probabilidades*, chapter 5, section 5, p. 122.

## From formula to code

`Poisson(float_mean)` takes the one parameter $\mu$, the book's $\lambda t$ and SciPy's `mu`. `Poisson.from_rate(float_rate, float_interval=...)` is the readable form of the book's problem: 1 flaw per 400 m observed over 1000 m gives $\mu = 2.5$. The domain is $0 \le \mu \le 9.9 \cdot 10^7$; outside it the constructor raises `ValueError`.

**Mass.** `pmf` and `logpmf` use Loader's saddle-point expansion, with $\delta$ and $D$ as on the [binomial page](binomial.md#from-formula-to-code):

$$\ln P(X = k) = -\delta(k) - D(k, \mu) - \tfrac12 \ln (2\pi k)$$

**Tails.** `cdf` and `sf` are the regularised incomplete gamma functions, each tail computed on its own side:

$$P(X \le k) = Q(k+1,\, \mu), \qquad P(X > k) = P(k+1,\, \mu)$$

A point so far above the mean that its mass underflows returns `cdf` 1 and `sf` 0 without calling them.

**Quantiles.** `ppf` and `isf` search the law's own `cdf` and `sf`, so they agree with them at every step. `ppf(0)` and `isf(1)` are 0 (SciPy's `ppf(0)` is $-1$). `ppf(1)` and `isf(0)` are $\infty$, or 0 when $\mu = 0$.

**Edges.** $\mu = 0$ is a point mass at 0. `pmf` is 0 at a non-integer and `cdf` is a step function. NaN raises `ValueError`; $\pm\infty$ are accepted.

**Error.** Largest relative error seen against 40-digit values, at 0, 1, 3, 8, 20 and 37 standard deviations from the mean (samples, not a proof; values below $10^{-300}$ left out). `cdf` and `sf` are measured on the smaller tail.

| $\mu$ up to | `pmf` | `cdf`, `sf` |
|---|---|---|
| $10^4$ | $10^{-12}$ | $5 \cdot 10^{-11}$ |
| $10^6$ | $10^{-12}$ | $5 \cdot 10^{-9}$ |
| $10^7$ | $10^{-12}$ | $5 \cdot 10^{-8}$ |
| $9.9 \cdot 10^7$ | $10^{-12}$ | $10^{-6}$ |

## Usage

```python
--8<-- "docs/examples/probability/discrete/poisson.py"
```

## Use cases

Claims in a period, calls to a desk in an hour, flaws along a cable. It also approximates a binomial with many trials and a small $p$.

## API reference

::: puremaths.probability.discrete.poisson
