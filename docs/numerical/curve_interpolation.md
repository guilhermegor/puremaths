# Curve interpolation

Two ways to join the points of a curve without the overshoot of a plain spline. They take plain
`x` and `y` arrays, with no rates and no day counts, and sit in the `numerical` layer. They
behave like [`linear_interpolation`](interpolation.md), but their keywords are `array_y` and
`array_x_new` where it still has `arr_y` and `arr_x_new`, until it is renamed (#89). Replacing
one function by another means renaming those two keywords.

## Theory

**Log-linear** interpolation is linear on $\ln y$:

$$y(x) = \exp\left((1-t)\ln y_i + t \ln y_{i+1}\right), \qquad t = \frac{x - x_i}{x_{i+1} - x_i}$$

If $y$ is a discount factor, $-(\ln y)'$ is its continuously compounded forward rate, constant on
each interval. **Flat forward** and log-linear interpolation of discount factors are therefore one
curve, and one function, `log_linear_interpolation`, gives both.

**Monotone cubic** interpolation is a cubic Hermite spline whose knot slopes $m_k$ are chosen to
keep the shape of the data. With widths $h_k$ and secants $d_k$, $m_k = 0$ where the secants
change sign or vanish, and otherwise

$$\frac{w_1 + w_2}{m_k} = \frac{w_1}{d_{k-1}} + \frac{w_2}{d_k}, \qquad
w_1 = 2h_k + h_{k-1}, \quad w_2 = h_k + 2h_{k-1}$$

with a limited three-point formula at the two ends.

## From formula to code

- **Slope rule.** This is PCHIP, the rule of `scipy.interpolate.PchipInterpolator` (which
  attributes it to Fritsch and Butland). It reaches Fritsch and Carlson's goal, monotone pieces,
  by choosing the slopes directly, not by shrinking those of another spline. The Hyman filter,
  which does the latter, is not implemented.
- **Domain.** Finite, strictly increasing `array_x` with at least two knots, finite `array_y`
  (strictly positive for log-linear). Anything else raises `ValueError`, and so does a query
  outside the knots unless a policy is chosen. A secant slope or result that `float64` cannot
  hold raises `ArithmeticError`, and so do data that cannot be scaled without loss.
- **Extreme magnitudes.** Very large or small data is scaled by a power of two first, which is
  exact, so a width beyond `float64` (from -1e308 to 1e308) still gives the right value.
- **Far from the knots.** Each query is measured from the nearer knot. Log-linear stays accurate
  at any distance, up to overflow. The cubic bounds the rounding of its terms and raises when
  that could exceed $10^{-8}$ of the value: a constant curve returns its value anywhere, while
  linear data at $10^{12}$ widths raises.
- **Error.** Inside the knots, the monotone cubic is within $10^{-12} \max|y|$ of SciPy on 300
  random curves (widths over six decades, ordinates over ten), and log-linear within a relative
  $10^{-12}$ of `numpy.interp` on the logarithms. A monotone input gives a monotone output to
  within $10^{-13} \max|y|$ of rounding.
- **Outside the knots.** `"clamp"` holds the end value. `"extrapolate"` continues the last
  growth rate (log-linear) or the end cubic, which **can turn around**.
- **Cost.** O(n) to check the knots and build the slopes, O(m log n) for m queries, O(n + m)
  memory.

## Usage

```python
--8<-- "docs/examples/numerical/curve_interpolation.py"
```

## Use cases

Discount curves between vertices, and any curve that must not dip or bulge between points close
together.

### When to use which

| Situation | Use | Why |
|---|---|---|
| Positive values that grow or decay, discount factors | `log_linear_interpolation` | Constant rate on each interval |
| A smooth curve that keeps the shape of the data | `monotone_cubic_interpolation` | No overshoot, continuous slope |
| Continuous second derivative matters more than shape | `cubic_spline` | C2, but may overshoot |
| Simplest, or values of either sign with corners allowed | `linear_interpolation` | No assumptions |

## API reference

::: puremaths.numerical.curve_interpolation
