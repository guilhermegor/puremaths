# Nonlinear least squares

Fit the parameters $p$ of a model $f(x, p)$ to observations $y$. Both solvers are written by hand
and replace `scipy.optimize.curve_fit`. They sit in the `numerical` layer and are what curve
models such as Nelson–Siegel and Svensson are fitted with.

## Theory

With residuals $r(p) = y - f(x, p)$ and Jacobian $J = \partial f / \partial p$, the fit minimises
$\lVert r(p) \rVert^2$ (Nocedal and Wright, 2006, Chap. 10).

- **Gauss–Newton** linearises the model and solves $\min_d \lVert J d - r \rVert$, then sets
  $p \leftarrow p + d$.
- **Levenberg–Marquardt** (Levenberg, 1944; Marquardt, 1963) damps the step:
  $(J^\top J + \lambda D^2)\, d = J^\top r$, with $D$ the column norms of $J$. A large $\lambda$
  gives a short gradient step, a small one the Gauss–Newton step.
- **Covariance** of the estimate: $s^2 (J^\top J)^{-1}$ with $s^2 = \lVert r \rVert^2 / (m - n)$,
  for $m$ observations and $n$ parameters.

## From formula to code

- The normal equations are never formed, since they square the condition number. Each subproblem
  is a Householder QR of the Jacobian with its columns scaled to unit length; damping appends
  $\sqrt{\lambda}\, I$ below it. Cost per iteration is $O((m + n) n^2)$, memory $O(mn)$, plus
  $2n$ model evaluations when the Jacobian is finite-differenced.
- The Jacobian is a central difference with step $6 \cdot 10^{-6} \max(1, |p_j|)$. Parameters many
  orders of magnitude below 1 need an analytic `jac` or a rescaled model.
- Convergence is tested on the **undamped** step, so a heavily damped, tiny step never passes. Each
  component must be at most `tol * abs(p_j)`, or move the model by less than 64 ulps of
  $\lVert y \rVert$ (which is what lets a parameter whose true value is zero converge). A zero
  residual also stops.
- Levenberg–Marquardt keeps a step that does not increase $\lVert r \rVert$ (up to rounding) and
  divides $\lambda$ by 10; otherwise, a non-finite residual included, it multiplies $\lambda$ by 10.
  `iterations` counts both kinds.
- A rank-deficient Jacobian raises `ValueError` rather than returning a meaningless covariance.
  A column counts as dependent when its distance to the span of the earlier ones is at most
  $10^{-8}$ of its length (finite differences) or $m \varepsilon$ (analytic `jac`). The columns
  are not pivoted. Gauss–Newton raises at any iterate; Levenberg–Marquardt only for the
  parameters it returns.
- With $m = n$ there are no degrees of freedom and the covariance is all `inf`. With $m < n$ the
  call raises.
- NaN or infinite data, start, Jacobian or residual at the start raise. Gauss–Newton also raises
  when a step leads to a non-finite residual.
- Running out of `max_iter` does not raise: `converged` is `False`.

## Usage

```python
--8<-- "docs/examples/numerical/least_squares.py"
```

## Use cases

Calibrating a yield curve, a growth or decay law, or any model that is not linear in its
parameters.

### When to use which

| Situation | Use | Why |
|---|---|---|
| Default, or a rough starting point | `levenberg_marquardt` | Rejects steps that make the fit worse |
| Good start and small residuals | `gauss_newton` | No damping to tune |
| Badly scaled parameters or an expensive model | pass `jac` | Exact derivatives, fewer evaluations |

## API reference

::: puremaths.numerical.least_squares
