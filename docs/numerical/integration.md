# Numerical integration

Quadrature written by hand, to replace `scipy.integrate.trapezoid`, `cumulative_trapezoid` and
`simpson` for sampled data, and `fixed_quad` / `quad` for a function on a finite interval. It
sits in the `numerical` layer.

## Theory

**Sampled data.** With $h_i = x_{i+1} - x_i$, the composite trapezoidal rule joins the points by
straight lines,

$$\int y \approx \sum_i h_i \frac{y_i + y_{i+1}}{2},$$

exact for lines, with error $O(h^2)$ (DLMF 3.5.2). Simpson's rule fits a parabola to each pair
of intervals; for even spacing it reads (DLMF 3.5.7)

$$\int y \approx \frac{h}{3}\left(y_0 + 4y_1 + 2y_2 + 4y_3 + \dots + y_n\right),$$

exact for cubics, with error $O(h^4)$.

**Gauss–Legendre.** The $n$ nodes $t_i$ are the roots of the Legendre polynomial $P_n$ and the
weights are $w_i = 2 / \left((1 - t_i^2)\,P_n'(t_i)^2\right)$:

$$\int_a^b f \approx \frac{b-a}{2} \sum_{i=1}^{n} w_i\,
f\!\left(\frac{a+b}{2} + \frac{b-a}{2} t_i\right).$$

It is exact for polynomials of degree up to $2n - 1$.

**Adaptive Simpson.** Compare the area $S$ of an interval with the areas $S_l + S_r$ of its
halves. When $|S_l + S_r - S| \le 15\,\varepsilon$, keep $S_l + S_r + (S_l + S_r - S)/15$;
otherwise bisect, with $\varepsilon/2$ for each half.

## From formula to code

### Supported input

| Input | Rule |
|---|---|
| `y` | one-dimensional, real, finite; at least 2 points (3 for `simpson`) |
| `x` | same length, strictly increasing or strictly decreasing, evenly spaced or not |
| `dx` | non-zero constant spacing, 1.0 by default; not together with `x` |
| `low`, `high` | finite; reversed limits change the sign, equal limits give 0.0 |
| function values | finite at every point evaluated |

Anything else raises `ValueError`. A result that overflows raises `ArithmeticError`.
`cumulative_trapezoid` returns one value fewer than `y`.

### Simpson with an even number of points

An even number of points leaves one interval without a partner. It is integrated under the
parabola through the last three samples, the same correction `scipy.integrate.simpson` uses.
The result stays exact for quadratics, but not for cubics. With uneven spacing, odd counts are
also exact only up to quadratics.

The parabola is written as the straight-line area minus a bend term built from width *ratios*,
so constant data integrates exactly even when neighbouring intervals differ by 17 orders of
magnitude. Noise in `y` is still amplified by about the ratio of the widths.

### Cost

- Sampled rules: O(n) time and memory.
- `gauss_legendre`: Newton's method on all roots at once, O(n²) for the nodes, then $n$
  evaluations of the function; `points` is limited to 1000.
- `adaptive_simpson`: two new evaluations per bisection, depth first, at most
  `max_evaluations` (100 000 by default). It samples at least 65 points.

### What the function rules cannot see

- `gauss_legendre` gives no error estimate. A jump, a kink, a singularity or a sharp peak can
  make it far off without any warning.
- `adaptive_simpson` estimates the error from samples. A peak much narrower than
  $(b-a)/64$, or an oscillation in step with the samples, goes unseen.
- `tol` is absolute. It cannot be met below about $2.2 \times 10^{-16} \int |f|$, and then
  the call raises. It also raises at a jump: split the interval there and add the two parts.

## Usage

```python
--8<-- "docs/examples/numerical/integration.py"
```

## Use cases

Expected values and option prices by integration of a density, areas under a yield or
discount curve sampled at market tenors, and cumulative distribution functions built from a
density.

### When to use which

| Situation | Use | Why |
|---|---|---|
| Measured samples, few or noisy | `trapezoid` | No curve assumed between points |
| Running total along the samples | `cumulative_trapezoid` | One value per interval |
| Smooth samples | `simpson` | Higher order than the trapezoid |
| Smooth function, known to be well behaved | `gauss_legendre` | Fewest evaluations |
| Function with uneven difficulty, target accuracy | `adaptive_simpson` | Refines where needed |

## API reference

::: puremaths.numerical.integration
