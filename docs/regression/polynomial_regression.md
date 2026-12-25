# Polynomial regression

Least squares on $1, x, \dots, x^d$, with the coefficients of the powers of $x$ and their standard errors.

## Theory

The model $y = b_0 + b_1x + \dots + b_dx^d + e$ is linear in its coefficients, so it is ordinary least squares with one column per power.

## From formula to code

- Raw powers are very unequal and nearly dependent. The fit is made in $t = (x - c)/2^k$, with $c$ the midrange, so $t \in [-1, 1]$. The coefficients and the square root of their covariance are then converted to powers of $x$ with the binomial expansion.
- `predict` evaluates in $t$ by Horner's rule, not from the converted coefficients.
- **Cost:** `fit` is $O(nd^2 + d^3)$ time and $O(nd)$ memory; `predict` is $O(md)$ for $m$ points.
- **Domain:** finite inputs and at least $d + 1$ distinct values of $x$. When the data lie far from zero relative to their spread, the powers of $x$ cannot carry the fit: if the converted polynomial misses a fitted value by more than $10^{-8}$ of the spread of $y$ (plus rounding), `fit` raises `ValueError`. Subtract a constant near the mean from $x$ and fit again.
- **Error:** on $[0, 10^6]$ with exact data, every coefficient up to degree 10 has a relative error below $10^{-8}$.

## Usage

```python
--8<-- "docs/examples/regression/polynomial_regression.py"
```

## Use cases

A trend with curvature, a calibration curve, or a smooth local approximation of measured data.

### When to use which

| Situation | Use | Why |
|---|---|---|
| Noisy data, a low degree | `PolynomialRegression` | Smooths the noise |
| A curve through every point | `puremaths.numerical.interpolation` | Least squares does not interpolate |
| Several variables | [`LinearRegression`](linear_regression.md) | Build the columns yourself |

## API reference

::: puremaths.regression.polynomial_regression
