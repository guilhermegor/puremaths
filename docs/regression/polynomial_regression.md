# Polynomial regression

Least squares on $1, x, \dots, x^d$, with the coefficients of the powers of $x$ and their standard errors.

## Theory

### A curve that is still a linear model

$$y_i = b_0 + b_1x_i + b_2x_i^2 + \dots + b_dx_i^d + e_i$$

The curve bends in $x$, but each coefficient enters only multiplied by a known number. "Linear" in linear regression refers to the coefficients, so this is ordinary least squares with one column per power:

$$X = \begin{pmatrix}1 & x_1 & x_1^2 & \cdots & x_1^d\\ \vdots & \vdots & \vdots & & \vdots\\ 1 & x_n & x_n^2 & \cdots & x_n^d\end{pmatrix}$$

The estimate, the standard errors and $R^2$ are those of [linear regression](linear_regression.md), with $p = d + 1$ parameters. A degree-$d$ polynomial needs $d + 1$ distinct values of $x$: through fewer points, more than one such curve passes.

### Choosing the degree

Raising the degree never increases the sum of squared residuals, since the lower degree is the special case $b_d = 0$. With $d = n - 1$ the curve goes through all $n$ points, noise included, and says little about a new one. So $R^2$ alone cannot choose the degree. Prefer the lowest degree that leaves no visible pattern in the residuals, and do not trust the curve outside the range of the data, where the highest power takes over.

### Why raw powers are a problem

Over the years 2000 to 2020, $x$ and $x^2$ have a correlation of 0.999999, so the two columns are nearly the same one. The condition number of a quadratic fit, the factor by which rounding can be amplified, is about $5 \cdot 10^{11}$. After moving the origin to 2010 and dividing by 16 it is 8. The curve is the same; only its description changed.

### Worked example

Take $x = (0, 1, 2, 3)$ and $y = (1, 2, 5, 10)$, the data of the script under *Usage*, with $d = 2$.

1. **Change of variable:** the midrange is $c = 1.5$ and the half-width is also 1.5. The next power of two is 2, so $t = (x - 1.5)/2$.
2. **Fit in $t$:** the result is $3.25 + 6t + 4t^2$.
3. **Back to $x$:** substituting $t$ gives $3.25 + 3(x - 1.5) + (x - 1.5)^2 = 1 + x^2$, so the coefficients are $(1, 0, 1)$.
4. **Predict at $x = 10$:** here $t = 4.25$. Horner's rule nests the products, $(4 \cdot 4.25 + 6) \cdot 4.25 + 3.25 = 101$, which is $1 + 10^2$. It takes $d$ multiplications and never forms a power.

Source: Wikipedia, [*Ordinary least squares*](https://en.wikipedia.org/wiki/Ordinary_least_squares), sections "Matrix/vector formulation" and "Estimation".

## From formula to code

- The fit is made in $t = (x - c)/2^k$, with $c$ the midrange and $2^k$ the first power of two above the half-width, so $t \in [-1, 1]$. Dividing by a power of two is exact. The coefficients and the square root of their covariance are then converted to powers of $x$ with the binomial expansion.
- `predict` evaluates in $t$ by Horner's rule, not from the converted coefficients. Far outside the data a power of $t$ can exceed `float64` although the value does not: for $y = 2^{-1000}x^2$ at $x = 2^{600}$, $x^2 = 2^{1200}$ is past the largest `float64` (about $2^{1024}$) and the value is $2^{200}$. Whenever the ordinary Horner result is not finite, the point is redone in exact rational arithmetic and rounded once; a value that itself overflows raises `ArithmeticError`.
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
