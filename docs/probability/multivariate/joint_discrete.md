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

**Marginals and conditionals** are [finite discrete distributions](../interface/finite_discrete_distribution.md), so `mean`, `var`, `cdf` and `ppf` come from that class. A conditioning value is matched exactly; one that is not a point, or has probability zero, raises `ValueError`.

**Independence** compares $p_{ij} T$ with $p_X(x_i)\,p_Y(y_j)$, where $T$ is the table's total, so a total off by rounding does not by itself look like dependence. The default tolerance $10^{-9}$ is relative to each cell: a cell of probability $10^{-30}$ is judged as strictly as one of $0.3$, and on a small table typed with rounded probabilities (thirds as `0.333`) the answer is `False` unless a larger `float_tolerance` is passed. It says nothing statistical: for a table of observed frequencies, use a hypothesis test.

**Covariance** uses the centred sum. $E[XY] - E[X]E[Y]$ subtracts two numbers near $10^{18}$ when the points sit near $10^9$, and no digit survives. Each point is first shifted by the heaviest one and the mean is divided by the total, so a large common offset costs no precision, and a variable with all its mass on one point has deviations of exactly zero. `correlation` raises `ValueError` for such a variable, divides the deviations by the largest one before squaring, so a spread of $10^{-200}$ does not underflow, and clips rounding outside $[-1, 1]$. `covariance` of a very small spread can underflow to 0. Points too far apart for `float64` raise `OverflowError`.

**Error.** Sums use `math.fsum`; the results agree with NumPy on the expanded sample within $10^{-9}$ on random tables of integer counts. For an $m \times n$ table every method costs $O(mn)$ time and space, after $O(m \log m)$ for the points.

A marginal's own `mean` and `var` are the plain sums of the interface: for a table that totals $1 + \varepsilon$ they are off by about $\varepsilon$ times the value, which for points near $10^9$ is large, while `covariance` and `correlation` are not affected.

## Usage

```python
--8<-- "docs/examples/probability/multivariate/joint_discrete.py"
```

## Use cases

Two-way tables of probabilities: the joint outcomes of two dice or two assets' scenario returns, the law of a price given the state of the market, and the covariance that a portfolio variance needs.

## API reference

::: puremaths.probability.multivariate.joint_discrete
