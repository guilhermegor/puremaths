# Uniform

The continuous uniform law $U(a, b)$: every point of $[a, b]$ is equally likely.

## Theory

$$f(x) = \frac{1}{b - a}, \quad F(x) = \frac{x - a}{b - a}, \quad F^{-1}(q) = a + q\,(b - a)$$

$$E(X) = \frac{a + b}{2}, \qquad \sigma^2(X) = \frac{(b - a)^2}{12}$$

Source: Costa Neto & Cymbalista, *Probabilidades*, chap. 5, sec. 1.

## From formula to code

`float_low` is $a$ and `float_high` is $b$; SciPy takes a width instead,
`scipy.stats.uniform(loc=a, scale=b - a)`. `ppf` and `isf` measure from the nearer end, so
both ends are exact. The domain is any finite $a < b$ with a finite width; results carry
ordinary rounding error. A variance, or a density
for a width below about $5.6 \times 10^{-309}$, beyond the `float64` range raises
`OverflowError`; `logpdf` still holds that density. A variance below the `float64` range
returns 0, from a width of about $5.4 \times 10^{-162}$ down.

## Usage

```python
--8<-- "docs/examples/probability/continuous/uniform.py"
```

## Use cases

Waiting times with no preferred instant, rounding errors, and the uniform draw that the
inverse transform $x = F^{-1}(r)$ turns into any other law.

## API reference

::: puremaths.probability.continuous.uniform
