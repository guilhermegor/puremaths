# Joint discrete distribution

The law of two discrete variables $X$ and $Y$ taken together, built from the double-entry table of their probabilities. It gives the marginal and conditional laws, the independence check, the covariance and the correlation.

## Theory

With $p_{ij} = P(X = x_i, Y = y_j)$ and $\sum_{ij} p_{ij} = 1$:

$$p_X(x_i) = \sum_j p_{ij}, \qquad p_Y(y_j) = \sum_i p_{ij}, \qquad P(Y = y_j \mid X = x_i) = \frac{p_{ij}}{p_X(x_i)}$$

$X$ and $Y$ are independent when $p_{ij} = p_X(x_i)\,p_Y(y_j)$ in every cell. The covariance and the correlation are

$$\sigma_{XY} = \sum_{ij} (x_i - \mu_X)(y_j - \mu_Y)\, p_{ij}, \qquad \rho = \frac{\sigma_{XY}}{\sigma_X\, \sigma_Y} \in [-1, 1]$$

Independence implies $\sigma_{XY} = 0$; the converse is false. Source: Costa Neto & Cymbalista, *Probabilidades*, chapter 3.

## From formula to code

**Domain.** Each variable has a non-empty vector of distinct finite points, and the table has one row per point of $X$ and one column per point of $Y$. Cells are finite, non-negative and total 1 within $10^{-6}$; anything else raises `ValueError` and nothing is renormalised. The inputs are copied.

**Marginals and conditionals** are [finite discrete distributions](../interface/finite_discrete_distribution.md), so `mean`, `var`, `cdf` and `ppf` come from that class. Their masses are the table's sums, kept as they are, and are not validated a second time: `pmf`, `cdf` and the quantiles read them, while `mean`, `var` and the other moments divide by their total, so a table that totals $1 + \varepsilon$ does not shift them. The central moments are centred as the covariance is, and `var` raises `OverflowError` for points too far apart for `float64`. `std`, `skewness` and `kurtosis` are computed without forming the variance as one number, so a tiny mass keeps its share and `std` is right where `var` itself is out of range. The one limit: when the difference between two points with mass does not fit in `float64`, as for $\pm 1.7 \cdot 10^{308}$, `var`, `std`, `skewness` and `kurtosis` raise `OverflowError`. A conditioning value is matched exactly; one that is not a point, or has probability zero, raises `ValueError`.

**Independence** compares $p_{ij} / p_X(x_i)$, the conditional, with $p_Y(y_j) / T$, the marginal, where $T$ is the table's total, so a total off by rounding does not by itself look like dependence and no product of two tiny marginals can underflow. A row of probability zero is skipped. Below a tolerance of 1, a zero cell whose row and column both carry mass is never independent, even where $p_Y(y_j)$ is too small for a relative comparison in `float64`. The default tolerance $10^{-9}$ is relative to each cell: a cell of probability $10^{-30}$ is judged as strictly as one of $0.3$, and on a small table typed with rounded probabilities (thirds as `0.333`) the answer is `False` unless a larger `float_tolerance` is passed. It says nothing statistical: for a table of observed frequencies, use a hypothesis test.

**Covariance** uses the centred sum. $E[XY] - E[X]E[Y]$ subtracts two numbers near $10^{18}$ when the points sit near $10^9$, and no digit survives. Each point is first shifted by the heaviest one and the mean is divided by the total, so a large common offset costs no precision. The covariance is divided by the total too, so it agrees with the marginal variances, and a variable with all its mass on one point has deviations of exactly zero. Each term $p\,(x - \mu_X)(y - \mu_Y)$ is multiplied by mantissa and exponent, so none underflows before its three factors meet. `correlation` raises `ValueError` for a variable with zero variance. It weights each deviation by $\sqrt{p}$ and normalises both vectors before their dot product, so a spread of $10^{-200}$ or a mass of $10^{-323}$ keeps its digits, and it clips rounding outside $[-1, 1]$. Points too far apart for `float64` raise `OverflowError`.

**Error.** Sums use `math.fsum`; the results agree with NumPy on the expanded sample within $10^{-9}$ on random tables of integer counts. For an $m \times n$ table every method costs $O(mn)$ time and space, after $O(m \log m + n \log n)$ to check that the points of each variable are distinct.

## Usage

```python
--8<-- "docs/examples/probability/multivariate/joint_discrete.py"
```

## Use cases

Two-way tables of probabilities: the joint outcomes of two dice or two assets' scenario returns, the law of a price given the state of the market, and the covariance that a portfolio variance needs.

## API reference

::: puremaths.probability.multivariate.joint_discrete
