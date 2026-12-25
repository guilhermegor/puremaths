# Differentiation

Finite-difference derivatives of a scalar function, written by hand to replace `numdifftools`
and `numpy.gradient`. They sit in the `numerical` layer and give sensitivities (duration,
convexity, greeks) of pricing functions with no closed-form derivative.

## Theory

Taylor's theorem turns nearby values of $f$ into derivatives:

- **Forward** and **backward**: $f'(x) \approx \dfrac{f(x+h) - f(x)}{h}$ and
  $\dfrac{f(x) - f(x-h)}{h}$, with error $O(h)$.
- **Central**: $f'(x) \approx \dfrac{f(x+h) - f(x-h)}{2h}$, with error $O(h^2)$.
- **Second derivative**: $f''(x) \approx \dfrac{f(x+h) - 2f(x) + f(x-h)}{h^2}$, with error
  $O(h^2)$.
- **Richardson extrapolation** combines central differences at $h, h/2, \dots$. Their error holds
  only even powers of $h$, so
  $D_j(h) = D_{j-1}(h/2) + \dfrac{D_{j-1}(h/2) - D_{j-1}(h)}{4^j - 1}$ removes one power per
  column.

## From formula to code

- **Step size.** Truncation error grows with $h$ (as $h^p$) while rounding error grows as
  $h$ shrinks (as $\varepsilon/h^d$). The two balance at $h \sim \varepsilon^{1/(d+p)}$:
  $\varepsilon^{1/2}$ for one-sided, $\varepsilon^{1/3}$ for central, $\varepsilon^{1/4}$ for the
  second derivative, $\varepsilon^{1/(2n+1)}$ for $n$ Richardson levels. `optimal_step` multiplies
  it by $\max(1, |x|)$. This is a heuristic: a function that varies on a much shorter scale, or a
  large `x` with a fast-changing function, needs an explicit `h`.
- **Representable step.** $h$ is replaced by $(|x| + h) - |x|$, so the step divided by is the step
  taken. A step too small to change $x$ raises `ValueError`.
- **Real values only.** A function that returns a complex value, Python or NumPy, raises
  `TypeError`, even when the imaginary part is zero.
- **Failures are loud.** A NaN or infinite point, step or function value raises `ValueError`; a
  difference quotient that overflows or underflows raises `ArithmeticError`. Cancellation cannot
  be detected: a step far below the optimum returns a noisy result, or zero.
- **Second derivative** is the difference of the two one-sided slopes over $h$, so $h^2$ is never
  formed.
- Cost: 2 evaluations (3 for the second derivative, $2n$ for $n$ Richardson levels). Memory is
  $O(1)$, $O(n)$ for Richardson.

## Usage

```python
--8<-- "docs/examples/numerical/differentiation.py"
```

## Use cases

Duration and convexity reprice a bond at a shifted yield: the modified duration
$(P_- - P_+) / (2 P_0 \Delta y)$ is a central difference. Option greeks, and Newton's method on a
function without an analytic derivative, follow the same pattern.

### When to use which

| Situation | Use | Why |
|---|---|---|
| First derivative, default choice | `central_difference` | $O(h^2)$ for two evaluations |
| Function undefined on one side of `x` | `forward_difference`, `backward_difference` | One-sided |
| Smooth function, high accuracy wanted | `richardson_extrapolation` | $O(h^{2n})$ |
| Curvature, convexity, gamma | `second_derivative` | Three evaluations |

## API reference

::: puremaths.numerical.differentiation
