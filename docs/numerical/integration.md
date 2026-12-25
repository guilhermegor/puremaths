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
| function values | real and finite at every point evaluated |

Anything else raises `ValueError`, except a complex sample or function value, which raises
`TypeError` even when its imaginary part is zero, because converting a NumPy complex to
`float` only warns and drops that part. A result that overflows, or a non-zero one too small for a float, raises
`ArithmeticError`. Widths and values are scaled by powers of two and restored once at the end,
so subnormal samples or a subnormal interval do not turn into 0.
`cumulative_trapezoid` returns one value fewer than `y`.

### Simpson with an even number of points

An even number of points leaves one interval without a partner. It is integrated under the
parabola through the last three samples, the same correction `scipy.integrate.simpson` uses.
The result stays exact for quadratics, but not for cubics. With uneven spacing, odd counts are
also exact only up to quadratics.

The correction is the same as SciPy's (1.16), so both agree on valid data. The differences
are by design:

| Input | `puremaths` | `scipy.integrate.simpson` |
|---|---|---|
| 2 points | raises | trapezoidal rule |
| repeated or unordered `x` | raises | accepts it |
| NaN or infinity | raises | returns NaN |
| `y = [1, 1, 1]`, `x = [0, 1e-17, 1]` | 1.0 | 0.333... |

The parabola is written as the straight-line area minus a bend term built from width *ratios*,
so constant data integrates exactly even when neighbouring intervals differ by 17 orders of
magnitude. Noise in `y` is still amplified by about the ratio of the widths.

### Cost

- Sampled rules: O(n) time and memory.
- `gauss_legendre`: Newton's method on all roots at once, O(n²) for the nodes, then $n$
  evaluations of the function; `points` is limited to 1000.
- `adaptive_simpson`: two new evaluations per bisection, depth first, at most
  `max_evaluations` (100 000 by default). It samples at least 65 points, so a smaller limit
  raises `ValueError`. The exception is an interval holding too few floats to bisect: its
  area is returned when width times the spread of the samples is within `tol`.

### What the function rules cannot see

- `gauss_legendre` needs a float strictly between the limits, and never evaluates them.
- `gauss_legendre` gives no error estimate. A jump, a kink, a singularity or a sharp peak can
  make it far off without any warning.
- `adaptive_simpson` estimates the error from samples, so `tol` is a target, not a bound.
  It can be wrong **without raising**:

| Integrand | What happens |
|---|---|
| Peak much narrower than $(b-a)/64$ | missed entirely, a value near 0 is returned |
| Peak narrower than about $(b-a)/32$ | the error can exceed `tol` |
| Oscillation in step with the samples, such as $\sin^2 64\pi x$ on $[0, 1]$ | 0, not 0.5 |
| Cusp, kink or jump inside the interval | the error can exceed `tol` by more than 10 times |

- Split the interval at a known cusp or jump, and at a narrow peak, and add the parts.
- A singularity at an end needs a function that returns a finite value there. The call then
  often raises; in the seeded tests an accepted result was within `2 * tol`.
- `tol` is absolute. It cannot be met below about $2.2 \times 10^{-16} \int |f|$, and then
  the call raises.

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
