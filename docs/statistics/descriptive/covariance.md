# Covariance and correlation

Covariance and Pearson correlation for a pair of series and as matrices over many variables.

## Theory

$$\operatorname{cov}(x,y)=\frac{1}{n-d}\sum_i(x_i-\bar{x})(y_i-\bar{y}),\qquad \rho_{xy}=\frac{\operatorname{cov}(x,y)}{s_x\,s_y}\in[-1,1].$$

For a data matrix $X$ with observations in rows, the covariance matrix is $\Sigma=\tfrac{1}{n-d}\,X_c^{\top}X_c$ with $X_c$ the mean-centred columns, and the correlation matrix is $D^{-1/2}\,\Sigma\,D^{-1/2}$ with $D=\operatorname{diag}(\Sigma)$.

## From formula to code

- Orientation is observations in rows, variables in columns (the pandas convention), the transpose of `numpy.cov`'s default.
- One centred matrix product gives the whole matrix: O(n p^2) time, O(n p) space.
- The correlation clips to $[-1,1]$ against rounding and sets the diagonal to exactly 1. A constant column raises `ValueError`.
- `covariance` and `correlation` of two series are the off-diagonal entry of the 2-column matrix; their second argument is keyword-only (`array_y=`), and unequal lengths raise `ValueError`.

## Usage

```python
--8<-- "docs/examples/statistics/descriptive/covariance.py"
```

## Use cases

Portfolio variance from asset returns, feature screening, the input of principal components and multivariate normal fitting.

### When to use which

| Situation | Use | Why |
|---|---|---|
| Two series, one number | `covariance` / `correlation` | Scalar result |
| Many variables | `covariance_matrix` / `correlation_matrix` | One pass for all pairs |
| Scale-free comparison | correlation | Unit-free, bounded |
| Portfolio risk | covariance | Keeps the units of the returns |

## API reference

::: puremaths.statistics.descriptive.covariance
