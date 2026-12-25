# Chebyshev bound

A bound on how much of a law can lie far from its mean, needing only a finite variance.

## Theory

For $X$ with mean $\mu$ and finite variance $\sigma^2 > 0$, and any $k > 0$:

$$P(|X - \mu| \ge k\sigma) \le \frac{1}{k^2}$$

Source: Costa Neto & Cymbalista, *Probabilidades*, chap. 2, sec. 8.

## From formula to code

`chebyshev_bound(cls_distribution, float_k=k)` returns $\min(1, 1/k^2)$. The number does not
depend on the law; the law is passed so that the premise is checked: a zero, infinite or
undefined variance raises `ValueError`, as does a `float_k` that is not positive and finite.
The domain is every finite $k > 0$, with ordinary rounding error; beyond about $10^{162}$ the
bound rounds to 0.

## Usage

```python
--8<-- "docs/examples/probability/tail_bounds/chebyshev.py"
```

## Use cases

Worst-case statements about a quantity whose law is unknown but whose variance is not: a
control limit, a sample size from the weak law of large numbers, a sanity check on a model
tail.

## API reference

::: puremaths.probability.tail_bounds.chebyshev
