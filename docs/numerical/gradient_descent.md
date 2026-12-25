# Gradient descent

Minimise a smooth function of several variables without constraints. It sits in the `numerical`
layer and, without a gradient, uses the [finite differences](differentiation.md) of that layer.

## Theory

Each step follows the negative gradient, $x \leftarrow x - t \nabla f(x)$, with $t$ found by
backtracking: it is halved until the sufficient-decrease (Armijo) condition

$$f(x - t \nabla f) \le f(x) - \alpha\, t\, \lVert \nabla f \rVert_2^2$$

holds (Boyd and Vandenberghe, *Convex Optimization*, Sec. 9.2 and 9.3,
[free text](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)). Here $\alpha = 0.1$.

## From formula to code

- **Domain:** $f$ finite at the start. A NaN or infinite value at a trial point rejects the step,
  so a domain such as $x > 0$ only needs $f$ to return NaN outside it.
- **Guarantee:** `converged=True` means every component of the (estimated) gradient is at most
  `float_tolerance` in magnitude. That is a stationary point: a minimum for a convex $f$, possibly
  a saddle or a flat region otherwise. The distance to the minimum is not bounded by the tolerance;
  it grows as the problem gets worse conditioned.
- The first trial step is twice the previous accepted one, so the step length can grow again.
- Without `fn_gradient` the gradient is a central difference, confirmed at half its step before
  convergence is reported. A feature narrower than the step can still be missed: pass
  `fn_gradient`.
- Running out of `int_max_iterations`, or finding no step that decreases $f$ enough, returns
  `converged=False`. A function unbounded below ends this way.
- **Cost per iteration:** $O(n)$ memory and arithmetic, one evaluation per trial step, plus $2n$
  evaluations for the difference gradient ($2n$ more to confirm convergence). Convergence is
  linear, and slow on ill-conditioned problems.

## Usage

```python
--8<-- "docs/examples/numerical/gradient_descent.py"
```

## Use cases

Fitting a model by minimising a smooth loss, or any unconstrained problem where only the function
(and perhaps its gradient) is available. For a sum of squared residuals use least squares instead;
for a quadratic with constraints use [quadratic programming](quadratic_programming.md).

## API reference

::: puremaths.numerical.gradient_descent
