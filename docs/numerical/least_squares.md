# Nonlinear least squares

Fit the parameters $p$ of a model $f(x, p)$ to observations $y$. Both solvers are written by hand
and replace `scipy.optimize.curve_fit`. They sit in the `numerical` layer and are what curve
models such as Nelson–Siegel and Svensson are fitted with.

## Theory

With residuals $r(p) = y - f(x, p)$ and Jacobian $J = \partial f / \partial p$, the fit minimises
$\lVert r(p) \rVert^2$. Sections and equations below are those of
[Madsen, Nielsen and Tingleff (2004)](http://www2.imm.dtu.dk/pubdb/edoc/imm3215.pdf) and
[Gavin (2026)](https://people.duke.edu/~hpgavin/lm.pdf).

- **Gauss–Newton** linearises the model and solves $\min_d \lVert J d - r \rVert$, then sets
  $p \leftarrow p + d$ (Madsen et al., Sec. 3.1).
- **Levenberg–Marquardt** damps the step (Gavin, eq. 13):
  $(J^\top J + \lambda D^2)\, d = J^\top r$, with $D$ the column norms of $J$. A large $\lambda$
  gives a short gradient step, a small one the Gauss–Newton step.
- **Covariance** of the estimate: $s^2 (J^\top J)^{-1}$ with $s^2 = \lVert r \rVert^2 / (m - n)$,
  for $m$ observations and $n$ parameters (Gavin, eq. 21 and 25).

## From formula to code

- The normal equations are never formed, since they square the condition number. Each subproblem
  is a Householder QR of the Jacobian with its columns scaled to unit length; damping appends
  $\sqrt{\lambda}\, I$ below it. Cost per iteration is $O((m + n) n^2)$, memory $O(mn)$, plus
  $2n$ model evaluations when the Jacobian is finite-differenced.
- The Jacobian is a central difference with step $6 \cdot 10^{-6} \max(1, |p_j|)$. The step does
  not shrink with the parameter: parameters far below 1 need `jac` (or a rescaled model). Before
  `converged` is `True`, the Jacobian is compared with one at half the step; if a column changes
  by more than 1e-4 of its norm (beyond rounding), the fit is not reported as converged. This
  costs $2n$ extra model evaluations at each candidate solution. It is a check, not a proof.
- The same step is coarse for a parameter that is large in size but has a small natural
  scale, such as the midpoint of a transition stored as a date ordinal (about 738000,
  step about 4.4 days). Subtract the origin from the data, or pass `jac`.
- A large offset in `ydata` drowns the differences in rounding. Measured with unit noise on
  a line and no `jac`: offsets up to $10^3$ converged in every trial; from $10^6$ many fits
  end `converged=False` although the parameters are close (about $10^{-5}$ off at $10^6$,
  $10^{-2}$ at $10^9$). At $10^{12}$ a slope is not resolved at all. Subtract the offset.
- The differences also sample `model` one step on each side, so a parameter at the edge of the
  model's domain (`sqrt(p)` at `p = 0`) gives a non-finite Jacobian: it raises at the start and
  is rejected later. Pass `jac` there.
- A fit gives up early, with `converged=False`, when the Jacobian fails the half-step check and
  no step could lower the residual by more than rounding.
- Parameters the data do not determine (`p[0] * p[1] * x`) raise only on an exact fit. With
  noisy data the fit normally spends its whole budget and returns `converged=False` with an
  all-`inf` covariance, which is how to tell it apart from slow convergence.
- `model` and `jac` receive copies of `xdata` and of the parameters, and their outputs are
  copied, so a callback may work in place or reuse a buffer.
- The damping update (accept when the residual norm does not grow, factor 10), the stopping rule,
  the rank test and the difference step are this module's own. Both sources update the damping from
  a gain ratio and stop on other criteria.
- Convergence is tested on the **undamped** step, so a heavily damped, tiny step never passes. Each
  component must be at most `tol * abs(p_j)`, or move the model by less than 64 ulps of
  $\lVert y \rVert + \lVert\, |J|\, |p| \,\rVert$ (which is what lets a parameter whose true
  value is zero converge, also when the data sit inside the model and `ydata` is zero). Terms
  that cancel inside the model are not seen. A zero residual also stops.
- Levenberg–Marquardt keeps a step that does not increase $\lVert r \rVert$ (up to rounding, 4
  ulps of the same scale) and divides $\lambda$ by 10; otherwise, a non-finite residual or
  Jacobian included, it multiplies $\lambda$ by 10.
  `iterations` counts both kinds.
- A rank-deficient Jacobian raises `ValueError` rather than returning a meaningless covariance.
  A column counts as dependent when its distance to the span of the earlier ones is at most
  $10^{-8}$ of its length (finite differences) or $\max(m, 64)\, \varepsilon$ (analytic `jac`). The columns
  are not pivoted. Gauss–Newton raises at any iterate it has to step from;
  Levenberg–Marquardt only at a converged point.
- With $m = n$ there are no degrees of freedom and the covariance is all `inf`. With $m < n$ the
  call raises.
- Complex data, start, model or Jacobian values raise `TypeError`, even with a zero imaginary part.
- NaN or infinite data, start, Jacobian or residual at the start raise. Gauss–Newton also raises
  when a step leads to a non-finite residual.
- Running out of `max_iter` does not raise: `converged` is `False`, and the covariance is all
  `inf` if the Jacobian there is rank deficient.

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
