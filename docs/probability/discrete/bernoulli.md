# Bernoulli distribution

One trial that succeeds (1) with probability $p$ or fails (0). It is the building block of the other laws here: a binomial counts the successes of $n$ such trials, and a geometric counts the trials up to the first success.

## Theory

$$P(X = k) = p^k q^{1-k}, \quad k \in \{0, 1\}, \qquad q = 1 - p$$

$$E(X) = p, \qquad \sigma^2(X) = pq$$

Source: Costa Neto & Cymbalista, *Probabilidades*, chapter 4.

## From formula to code

`Bernoulli(float_p)` takes the book's and SciPy's $p$, in $[0, 1]$. It is a finite discrete law, so the moments and the entropy are the sums over its two points.

- `sf` returns $p$ itself on $[0, 1)$: $1 - F(0)$ would give 0 for $p$ below about $10^{-16}$.
- `pmf` is 0 away from 0 and 1, and `cdf` is a step function. NaN raises `ValueError`; $\pm\infty$ are accepted.
- `ppf(0)` is 0, the first point (SciPy returns $-1$). `ppf(1)` is 1, or 0 when $p = 0$.
- `support` is $(0, 1)$ even when $p$ is 0 or 1 and one point has no mass, as in SciPy.

## Usage

```python
--8<-- "docs/examples/probability/discrete/bernoulli.py"
```

## Use cases

Any yes-or-no outcome: a loan defaults or not, a part is defective or not, a test passes or not.

## API reference

::: puremaths.probability.discrete.bernoulli
