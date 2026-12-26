# Linear regression

Ordinary least squares on one or more features, with coefficients, standard errors, residuals and $R^2$.

## Theory

### The model

Each observation is a straight-line combination of the features plus an error:

$$y_i = b_0 + b_1x_{i1} + \dots + b_qx_{iq} + e_i$$

Stacking the $n$ observations gives $y = Xb + e$. The design matrix $X$ has one row per observation and $p$ columns, one per parameter: a column of ones for the intercept $b_0$, then one column per feature.

### Where the estimate comes from

Least squares picks the $b$ with the smallest sum of squared residuals, $S(b) = \lVert y - Xb\rVert^2$. At the minimum every partial derivative is zero:

$$\nabla S(b) = -2X^\top(y - Xb) = 0 \quad\Longrightarrow\quad X^\top X\,\hat b = X^\top y$$

These are the **normal equations**. They say that the residual $\hat e = y - X\hat b$ is orthogonal to every column of $X$: whatever is left over has nothing more that the columns could explain. In geometric terms, $X\hat b$ is the projection of $y$ onto the space the columns span. The solution is unique only when no column is a combination of the others.

With one feature the system solves by hand:

$$\hat b_1 = \frac{\sum_i(x_i - \bar x)(y_i - \bar y)}{\sum_i(x_i - \bar x)^2}, \qquad \hat b_0 = \bar y - \hat b_1\bar x$$

### How far to trust it

The errors are assumed to have mean zero, the same variance and no correlation with each other. That variance is estimated from the residuals. The divisor is $n - p$, the **degrees of freedom**, because fitting $p$ parameters uses up $p$ of the $n$ observations:

$$s^2 = \frac{\lVert y - X\hat b\rVert^2}{n - p}, \qquad \operatorname{se}(\hat b_j) = s\sqrt{\left[(X^\top X)^{-1}\right]_{jj}}$$

The standard error is the typical distance between $\hat b_j$ and the true $b_j$ over repeated samples. $R^2 = 1 - \sum_i\hat e_i^2 / \sum_i(y_i - \bar y)^2$ is the share of the variation of $y$ that the model explains. A high $R^2$ does not show that the model is right, nor that $x$ causes $y$.

### Worked example

Take $x = (1, 2, 3, 4, 5)$ and $y = (2, 4, 5, 4, 5)$, the data of the script under *Usage*. The means are $\bar x = 3$ and $\bar y = 4$.

| $x_i - \bar x$ | $y_i - \bar y$ | Product | $(x_i - \bar x)^2$ | Fitted | Residual |
|---|---|---|---|---|---|
| −2 | −2 | 4 | 4 | 2.8 | −0.8 |
| −1 | 0 | 0 | 1 | 3.4 | 0.6 |
| 0 | 1 | 0 | 0 | 4.0 | 1.0 |
| 1 | 0 | 0 | 1 | 4.6 | −0.6 |
| 2 | 1 | 2 | 4 | 5.2 | −0.2 |
| | **Sum** | **6** | **10** | | **0** |

1. **Coefficients:** $\hat b_1 = 6/10 = 0.6$ and $\hat b_0 = 4 - 0.6 \cdot 3 = 2.2$. The last two columns follow from them.
2. **Residual variance:** the squared residuals add up to $2.4$, so $s^2 = 2.4/(5-2) = 0.8$.
3. **Standard errors:** $\operatorname{se}(\hat b_1) = \sqrt{0.8/10} \approx 0.283$ and $\operatorname{se}(\hat b_0) = \sqrt{0.8\,(1/5 + 3^2/10)} \approx 0.938$.
4. **Fit:** the squared deviations of $y$ add up to $6$, so $R^2 = 1 - 2.4/6 = 0.6$.

Source: Wikipedia, [*Ordinary least squares*](https://en.wikipedia.org/wiki/Ordinary_least_squares), sections "Matrix/vector formulation", "Estimation" and "Finite sample properties".

## From formula to code

### Why not solve the normal equations

Forming $X^\top X$ squares the condition number, the factor by which a problem can amplify rounding. Three observations are enough to see it, with $\varepsilon = 10^{-8}$:

$$X = \begin{pmatrix}1 & 1\\ \varepsilon & 0\\ 0 & \varepsilon\end{pmatrix}, \qquad X^\top X = \begin{pmatrix}1 + \varepsilon^2 & 1\\ 1 & 1 + \varepsilon^2\end{pmatrix}$$

The columns are independent. But `float64` keeps about 16 digits, so $1 + 10^{-16}$ is stored as 1 and the computed $X^\top X$ is a matrix of ones, which has no inverse. The information is lost before any solving starts. `LinearRegression` recovers the coefficients of this design, as the script under *Usage* checks.

### Householder QR

The code factors the design itself, $X = QR$, with $Q^\top Q = I$ and $R$ upper triangular. An orthogonal $Q$ does not change lengths, so $\lVert y - Xb\rVert^2$ is smallest where $Rb = Q^\top y$, a triangular system solved from the last row up.

Each step builds one reflection $H = I - 2vv^\top/(v^\top v)$, a mirror that sends a column $a$ onto the first axis:

$$v = a + \operatorname{sign}(a_1)\lVert a\rVert e_1, \qquad Ha = -\operatorname{sign}(a_1)\lVert a\rVert e_1$$

For $a = (3, 4)$ the length is 5, $v = (8, 4)$ and $Ha = (-5, 0)$: the entry below the diagonal is gone. The sign is chosen so that $v$ adds two numbers of the same sign, because subtracting close ones would lose digits. Repeating this column by column leaves $R$.

**Column pivoting** takes the largest remaining column first, $XP = QR$ with $P$ a permutation. A column that depends on the others then shows up as a remainder close to zero, which is how the code detects it. The standard errors come from the same factor: $(X^\top X)^{-1} = PR^{-1}R^{-\top}P^\top$.

Source: Wikipedia, [*QR decomposition*](https://en.wikipedia.org/wiki/QR_decomposition), sections "Using Householder reflections" and "Column pivoting".

### What the code adds

- Each column is divided by a power of two, which is exact. With an intercept, columns and observations are also centred, so a large offset does not make a column look like the intercept. One step of iterative refinement follows the solve.
- **Cost:** `fit` is $O(np^2)$ time and $O(np)$ memory; `predict` is $O(np)$.
- **Near the ends of `float64`:** a representable result can sit behind an intermediate that is not. A residual of $2^{-600}$ squares to zero, so the residuals are divided by a power of two before being squared and the exponent is put back into the standard errors. The distance from the first observation to the mean can exceed the largest `float64`, so it is kept divided by a power of two; `predict` redoes such a row in exact rational arithmetic and rounds once.
- **Intercept far from the data:** $b_0 = \bar y - \hat b_1\bar x$ is stored in one `float64`, which has only the digits of its own size. For $y = 3(x - 10^{12})$ the intercept is $-3\times10^{12}$, where neighbouring `float64` values are $4.9\times10^{-4}$ apart. `predict` works about the means and does not lose those digits.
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
| A model nonlinear in its parameters | Not available yet | This module solves linear problems only |

## API reference

::: puremaths.regression.linear_regression

::: puremaths.regression._least_squares.RegressionResult
