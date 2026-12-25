# Linear regression

Ordinary least squares on one or more features, with coefficients, standard errors, residuals and $R^2$.

## Theory

With $n$ observations and a design matrix $X$ of $p$ parameters (a column of ones for the intercept), the model is $y = Xb + e$. The least-squares estimate minimises $\lVert y - Xb\rVert^2$. With residual variance $s^2 = \lVert y - X\hat b\rVert^2/(n-p)$, the standard error of $\hat b_j$ is $s\sqrt{[(X^\top X)^{-1}]_{jj}}$.

## From formula to code

- The normal equations $X^\top X b = X^\top y$ are never formed: they square the condition number. The design is factored as $XP = QR$ by Householder reflections with column pivoting, and $(X^\top X)^{-1} = PR^{-1}R^{-\top}P^\top$ gives the standard errors.
- Each column is divided by a power of two, which is exact. With an intercept, columns and observations are also centred, so a large offset does not make a column look like the intercept. One step of iterative refinement follows the solve.
- **Cost:** `fit` is $O(np^2)$ time and $O(np)$ memory; `predict` is $O(np)$.
- **Domain:** finite inputs, at least as many observations as parameters, full column rank. A dependent column raises `ValueError`. The test is relative to the rounding already in the data, column by column: a column that carries a large offset has fewer significant digits, so it, and a column that is partly made of it, is refused sooner; other columns are not affected. A column whose whole spread is that rounding counts as constant. With $n = p$ the standard errors are `None`, and with constant observations $R^2$ is `None`.
- **Error:** on 200 random designs of up to five columns, with magnitudes and offsets from $10^{-6}$ to $10^{6}$, predictions agree with scikit-learn within $10^{-8}$ of the largest observation. Columns of magnitude $10^{-200}$ and $10^{200}$ keep a relative error below $10^{-12}$ in each coefficient on exact data.
- Without an intercept, $R^2$ is still measured about the mean of the observations, as `puremaths.metrics.regression_metrics.r_squared` defines it.
- A coefficient that `float64` cannot hold exactly raises `ArithmeticError`, unless it is rounding noise (in scaled units, at most $\max(n, p)\,\varepsilon$), and so does a standard error, residual or prediction that overflows, or a standard error that would become zero. Residuals and errors below the normal range are rounded. Reading the model before `fit` raises `RuntimeError`.

## Usage

```python
--8<-- "docs/examples/regression/linear_regression.py"
```

## Use cases

Estimating a sensitivity (a beta), calibrating an instrument, or removing the effect of known variables before studying what is left.

### When to use which

| Situation | Use | Why |
|---|---|---|
| Linear in several features | `LinearRegression` | One coefficient per column |
| A curve in one variable | [`PolynomialRegression`](polynomial_regression.md) | Scales the powers for you |
| A model nonlinear in its parameters | `numerical` least squares | This module solves linear problems only |

## API reference

::: puremaths.regression.linear_regression

::: puremaths.regression._least_squares.RegressionResult
