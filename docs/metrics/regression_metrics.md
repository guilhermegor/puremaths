# Regression metrics

How far predictions are from observations, and which of several fitted models to prefer.

## Theory

With residuals $e_i = y_i - \hat y_i$, $i = 1 \dots n$:

$$\text{MSE}=\frac1n\sum_i e_i^2,\qquad \text{MAE}=\frac1n\sum_i |e_i|,\qquad R^2 = 1-\frac{SS_{res}}{SS_{tot}}=1-\frac{\sum_i e_i^2}{\sum_i (y_i-\bar y)^2}.$$

$R^2$ is 1 for a perfect fit, 0 for always predicting the mean $\bar y$, and negative for anything worse.

For independent normal errors of unknown variance, the maximum-likelihood variance is $RSS/n$ and the maximized log-likelihood is

$$\ln\hat L=-\frac n2\left(\ln 2\pi+\ln\frac{RSS}{n}+1\right).$$

The information criteria penalise the number $k$ of estimated parameters; the smaller value wins:

$$\text{AIC}=2k-2\ln\hat L,\qquad \text{BIC}=k\ln n-2\ln\hat L.$$

## From formula to code

- **Counting $k$.** Every estimated parameter counts: the coefficients, the intercept and, for a least-squares fit, the error variance. A line with an intercept has $k = 3$. Other software may leave the variance out, which shifts AIC by 2 and BIC by $\ln n$. Compare only values counted the same way, on the same observations.
- The criteria take a log-likelihood, not data, so they also serve any other likelihood.
- **Domain.** Finite, non-empty, one-dimensional samples of equal length. NaN and infinity raise `ValueError`. $R^2$ also needs observations that are not all equal; scikit-learn returns 1.0 or 0.0 there, this raises.
- **Errors.** A perfect fit raises `ValueError` in the log-likelihood, which has no upper bound there. A result that `float64` cannot hold raises `ArithmeticError`: a residual beyond about $1.8\times10^{308}$, a mean squared error that overflows, an overflowing ratio in $R^2$, or a mean error below about $2.2\times10^{-308}$ that would lose bits or become zero. A value that small but exact, such as $2^{-1040}$, is returned.
- **Scaling.** Residuals are divided by a power of two before they are squared or summed, so intermediate values do not overflow. The division is exact unless a scaled value underflows, which happens to a residual about $10^{308}$ times smaller than the largest; its share of the result is far below the rounding error. The observations of $R^2$ are shifted by their first value before the mean, so a large offset does not round the spread away.
- **Accuracy.** For generated samples of up to 60 values with magnitudes from $10^{-100}$ to $10^{100}$, results agree with scikit-learn and SciPy to a relative $10^{-11}$.
- **Cost.** O(n) time and O(n) space.

## Usage

```python
--8<-- "docs/examples/metrics/regression_metrics.py"
```

## Use cases

Judging a forecast on held-out data, choosing the order of a polynomial or autoregressive model, reporting the fit of a regression.

### When to use which

| Situation | Use | Why |
|---|---|---|
| Large errors matter much more | mean squared error | Squares them |
| Outliers should not dominate | mean absolute error | Grows linearly |
| A unit-free share of explained spread | $R^2$ | Compares with predicting the mean |
| Choosing a model for prediction | AIC | Lighter penalty on parameters |
| Choosing a model with many observations | BIC | Penalty grows with $\ln n$ |

## API reference

::: puremaths.metrics.regression_metrics
