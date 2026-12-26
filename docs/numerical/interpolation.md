# Interpolation

Given abscissae $x_0 < \dots < x_{n-1}$ and ordinates $y_i$, build a function that passes through every point and evaluate it between them. It sits in `numerical`. The one tridiagonal solve it needs is written inside the module ([Thomas algorithm](https://en.wikipedia.org/wiki/Tridiagonal_matrix_algorithm)) rather than waiting for `linear_algebra`; the two can be reconciled once that layer has a solver.

## Theory

**Linear.** On $[x_i, x_{i+1}]$ the value is the chord:

$$p(x) = y_i + \frac{x - x_i}{x_{i+1} - x_i}\,(y_{i+1} - y_i).$$

**Nearest.** The ordinate of the closest knot (a tie goes to the lower one).

**Lagrange.** The unique polynomial of degree at most $n-1$ through $n$ points:

$$p(x) = \sum_{j} y_j \prod_{m \ne j} \frac{x - x_m}{x_j - x_m}.$$

**Newton.** The same polynomial in the basis $\prod_{m<k}(x - x_m)$:

$$p(x) = \sum_{k} f[x_0, \dots, x_k] \prod_{m<k} (x - x_m), \qquad
f[x_i, \dots, x_{i+k}] = \frac{f[x_{i+1}, \dots, x_{i+k}] - f[x_i, \dots, x_{i+k-1}]}{x_{i+k} - x_i}.$$

**Cubic spline.** A cubic on each interval, joined so that value, slope and curvature are continuous at the knots ($C^2$). With $M_i = S''(x_i)$ and $h_i = x_{i+1} - x_i$, the interior conditions are

$$h_{i-1} M_{i-1} + 2(h_{i-1} + h_i) M_i + h_i M_{i+1}
= 6\left(\frac{y_{i+1} - y_i}{h_i} - \frac{y_i - y_{i-1}}{h_{i-1}}\right),$$

closed by $M_0 = M_{n-1} = 0$ (natural) or by prescribed end slopes (clamped). On an interval, with $a = (x_{i+1}-x)/h_i$ and $b = (x - x_i)/h_i$:

$$S(x) = a y_i + b y_{i+1} + \frac{h_i^2}{6}\left[(a^3 - a) M_i + (b^3 - b) M_{i+1}\right].$$

Source: Burden & Faires, *Numerical Analysis*, sections 3.1 to 3.5.

## From formula to code

- **Runge phenomenon.** A high-degree polynomial through equispaced knots can oscillate wildly near the ends ($1/(1+25x^2)$ on $[-1, 1]$ is the classic case); the error grows with $n$. Keep the degree low, use Chebyshev knots, or use the spline.
- **Complexity.** Linear and nearest: $O(n)$ to validate the knots, then $O(m \log n)$ for $m$ queries (binary search for the interval), so $O(n + m \log n)$ in total. Lagrange: $O(mn^2)$. Newton: $O(n^2)$ once for the coefficients, then $O(n)$ per query by nested multiplication, all within one call: nothing is cached between calls, so batch the queries. Spline: $O(n)$ to build (the Thomas algorithm, no pivoting, stable because the system is strictly diagonally dominant) and $O(m \log n)$ to evaluate.
- **Extrapolation is explicit.** `linear_interpolation`, `nearest_interpolation` and `cubic_spline` take `str_extrapolation`: `"raise"` (default), `"clamp"` or `"extrapolate"` (continue the end segment or end cubic); `"clamp"` is values only and the spline rejects it with a derivative. Nothing is extended silently. The polynomial forms accept any query, but extrapolating a polynomial is unreliable.
- **Signatures.** Only the abscissae are positional; everything else is keyword-only (`arr_y=`, `arr_x_new=`), per the repo's `max-positional-args = 1`.
- **Validation.** Knots and queries must be finite. Spline, linear and nearest need strictly increasing abscissae; Lagrange and Newton need distinct ones in any order. Newton, and the spline for queries inside its knots, also reject a spacing below the smallest normal float (after rescaling an extreme knot span), where $1/h$ would overflow. Divided differences, and spline moments for queries inside the knots, that still overflow raise `ValueError` instead of returning `inf` or NaN; outside the knots the spline is evaluated exactly. So does a query whose value is beyond the binary64 range.
- **Domain and error.** `lagrange_interpolation` and `newton_interpolation` at any query, and `cubic_spline` outside the knots, are within $10^{-8}$ of the exact interpolant of the given floats, relative to the larger of $|p(x)|$ and $\max|y_i|$ (divided by the knot span once per derivative order). Outside the knots, and for the polynomial forms, the arithmetic runs in units where the knot span and the largest ordinate are about 1 (scaled by powers of two); data the scaling cannot hold exactly goes to the exact path or carries the loss in its error bound. Inside the knots the spline is floating point, with no proven bound. It is computed in the same unit-sized units, so curvatures such as $y/h^2 = 10^{-370}$ do not underflow. Where that scaling would lose bits or the result is not finite, the data are used as given; and if there the largest ordinate over the squared knot span is below about $10^{-301}$, so that a slope or curvature could underflow, the query goes to the exact path. Elsewhere a rounding-error bound is computed beside each value; where it does not prove that accuracy, typically far from the knots or at high degree, the query is evaluated again in exact rational arithmetic and rounded once. A result below the subnormal range is returned as 0.
- **Cost of the exact path.** It grows much faster than linearly with the number of knots, and it is not capped. One far spline query took about 0.02 s on 300 knots, 0.1 s on 1,000 and 20 to 40 s on 10,000; one Newton or Lagrange query took 0.1 s on 50 knots, 1.3 s on 100 and 20 s on 200 (one machine, indicative only). The polynomial forms are uncapped too, and at high degree even queries inside the knots can take the exact path. To bound the cost, filter far queries before the call (`cubic_spline` can also reject them with `str_extrapolation="raise"`), or keep the number of knots small.
- **Small derivatives.** A spline derivative below the smallest subnormal float is returned as zero.
- **Slopes.** `float_slope_start` and `float_slope_end` are ignored with the `"natural"` boundary.
- **Floats.** Binary64 on purpose: the results are approximations.

## Usage

```python
--8<-- "docs/examples/numerical/interpolation.py"
```

## Use cases

- Filling a gap in a tabulated series (rates, prices, sensor readings) between observed points.
- Resampling a curve on a finer grid with a smooth $C^2$ spline.
- Evaluating a function known only at a few nodes, with a low-degree polynomial.

### When to use which

| Situation | Use | Why |
|---|---|---|
| Need no overshoot between knots | `linear_interpolation` | Each value stays within the range of its two neighbouring ordinates; the whole curve is monotone only when the ordinates already are |
| Numeric step data | `nearest_interpolation` | Returns an observed ordinate; ordinates must be numeric, so encode labels first and decode the result |
| Few nodes, low degree, exact polynomial wanted | `lagrange_interpolation` | Closed form, no setup |
| Many queries in one call | `newton_interpolation` | One $O(n^2)$ coefficient pass per call, then $O(n)$ per query, against $O(n^2)$ per query for Lagrange |
| Many nodes, smooth curve | `cubic_spline` | $C^2$, no Runge oscillation, $O(n)$ build |
| Known end slopes | `cubic_spline` with `"clamped"` | Prescribes the derivative at the ends |

## API reference

::: puremaths.numerical.interpolation
