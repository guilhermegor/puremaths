# Hypergeometric distribution

The successes among $n$ draws without replacement from $N$ elements, $K$ of them successes.

## Theory

$$P(X = k) = \frac{\binom Kk \binom{N-K}{n-k}}{\binom Nn}, \qquad \max(0, n - (N - K)) \le k \le \min(K, n)$$

$$E(X) = n \frac KN, \qquad \sigma^2(X) = n \frac KN \left(1 - \frac KN\right) \frac{N - n}{N - 1}$$

With replacement the law would be [binomial](binomial.md) with $p = K/N$; the factor $\tfrac{N-n}{N-1}$ is the only difference in the variance. The book accepts the binomial as an approximation when $n/N \le 0.1$. Source: Costa Neto & Cymbalista, *Probabilidades*, chapter 4.

## From formula to code

`Hypergeometric(int_population, int_successes=..., int_draws=...)` is $(N, K, n)$. SciPy permutes the letters: `hypergeom(M=N, n=K, N=n)`.

**Domain.** $1 \le N \le 10^9$ and $0 \le K, n \le N$; otherwise, and for a NaN argument, `ValueError`.

**Mass.** Factorials overflow and $\ln\Gamma$ differences cancel: at $N = 10^9$ SciPy's `pmf` was off by up to $3 \cdot 10^{-7}$. For any $p$,

$$P(X = k) = \frac{b(k; K, p)\, b(n-k; N-K, p)}{b(n; N, p)}$$

with $b$ the binomial mass, each in Loader's saddle-point form; $p = n/N$, after swapping to the elements left if $n > N/2$.

**Tails.** A tail is summed term by term from the ratio of neighbouring masses, over at most $12\sigma + 60$ terms: `cdf` at $k < E(X)$ and `sf` at $k > E(X) - 1$. Elsewhere each is one minus the other sum, where it is not small.

**Error.** Largest relative error seen: $3 \cdot 10^{-13}$ for `pmf`, `cdf` and `sf` against exact fractions up to $N = 10^5$, and $2 \cdot 10^{-13}$ for `pmf` and `sf` against 40-digit values up to $N = 10^9$, from the mean to $+20\sigma$ (samples, not a proof).

**Cost.** `pmf` is $O(1)$, `cdf` and `sf` are $O(\sigma)$, a few milliseconds at the largest, and a quantile is a few dozen of them, under half a second. `skewness` and `kurtosis` are closed forms in exact integers, $O(1)$. `moment`, `entropy` and `points` cost $O(m)$ for $m$ support points and are refused above $10^6$: each mass follows from its neighbour's by their ratio, outwards from the mode.

## Usage

```python
--8<-- "docs/examples/probability/discrete/hypergeometric.py"
```

## Use cases

Audit and quality sampling from a finite lot, cards, Fisher's exact test.

## API reference

::: puremaths.probability.discrete.hypergeometric
