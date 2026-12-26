# Discrete distribution

The base class for distributions defined by a probability mass function. It adds `pmf` to the abstract surface and `logpmf` as a default. Nothing in it sums over points: a law with finitely many points uses the [finite discrete distribution](finite_discrete_distribution.md).

## Theory

A discrete law puts its probability on countably many points $x_i$:

$$p(x_i) = P(X = x_i), \qquad \sum_i p(x_i) = 1, \qquad F(x) = \sum_{x_i \le x} p(x_i)$$

Source: Costa Neto & Cymbalista, *Probabilidades*, chapter 2.

## From formula to code

Poisson and geometric laws have infinitely many points, so no sum can be taken for them. Such a law writes `pmf`, `cdf`, `_ppf`, `_isf`, `mean`, `var` and `support`, and a missing one fails at instantiation instead of at the first call. `_isf` is not inherited: $F^{-1}(1 - q)$ returns the next point when $1 - q$ rounds up past a step. `support` returns the `(lower, upper)` bounds, with `inf` where unbounded, as SciPy does. `moment`, `skewness`, `kurtosis` and `entropy` exist only on the finite class, so code annotated against `DiscreteDistribution` cannot call a method an infinite law lacks.

## Usage

```python
--8<-- "docs/examples/probability/interface/discrete_distribution.py"
```

## Use cases

Counting laws: claims in a period, defaults in a portfolio, trials until a first success.

## API reference

::: puremaths.probability.interface.discrete_distribution
