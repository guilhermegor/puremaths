# Dispersion

Sample and population variance and standard deviation, plus the exponentially weighted (EWMA) variance series used in market risk.

## Theory

$$s^2=\frac{1}{n-d}\sum_i (x_i-\bar{x})^2,$$

with $d=1$ for the sample variance and $d=0$ for the population one. The EWMA (RiskMetrics) recursion for zero-mean returns is

$$\sigma_t^2=\lambda\,\sigma_{t-1}^2+(1-\lambda)\,r_t^2,\qquad \sigma_0^2=r_0^2,$$

with $\lambda=0.94$ for daily data.

## From formula to code

- `variance` uses Welford's one-pass update: with running mean $m_k$, $m_k=m_{k-1}+\delta/k$ and $M_k=M_{k-1}+\delta\,(x_k-m_k)$ where $\delta=x_k-m_{k-1}$. It never forms $\sum x^2-n\bar{x}^2$, so it does not cancel catastrophically: data near $10^9$ with spread 10 keeps full precision. O(n) time, O(n) extra space for the rescaled copy.
- Before the update the sample is divided by a power of two, which is exact, and shifted by its first value. The standard deviation therefore stays finite when only the variance is too large for a float; a result that is itself too large comes back as `inf`.
- `ddof` outside `0 <= ddof < n` raises `ValueError`.
- `ewma_variance` returns the whole conditional-variance series (same length as the input); `v[t]` includes `r[t]`, so it is the forecast for step `t + 1`: take `[-1]` for the latest one. The seed $r_0^2$ is a convention; other seeds differ only in the first few steps because the weight decays as $\lambda^t$.

## Usage

```python
--8<-- "docs/examples/statistics/descriptive/dispersion.py"
```

## Use cases

Volatility of returns, measurement noise of a sensor, risk models that weight recent observations more.

### When to use which

| Situation | Use | Why |
|---|---|---|
| Sample drawn from a larger population | `variance(..., int_ddof=1)` | Unbiased estimator |
| The data is the whole population | `variance(..., int_ddof=0)` | No correction needed |
| Same units as the data | `standard_deviation` | Square root of the variance |
| Volatility that reacts to recent shocks | `ewma_variance` | Exponentially decaying weights |

## API reference

::: puremaths.statistics.descriptive.dispersion
