# Root finding

Solvers for $f(x) = 0$ and for square systems $\mathbf{F}(\mathbf{x}) = \mathbf{0}$, written by
hand to replace `scipy.optimize.newton`, `brentq` and `fsolve`. They sit in the `numerical`
layer and feed implied volatility and yield-to-maturity routines.

## Theory

A root of a continuous $f$ is bracketed by $[a, b]$ when $f(a)\,f(b) < 0$ (intermediate value
theorem).

- **Bisection** halves the bracket: $m = (a+b)/2$, keeping the half with the sign change. The
  error halves each step (linear convergence).
- **Newton-Raphson** follows the tangent: $x_{n+1} = x_n - f(x_n)/f'(x_n)$. Near a simple root
  the error is squared each step (quadratic convergence).
- **Secant** replaces $f'$ by the chord slope through the last two iterates, with order
  $(1+\sqrt5)/2 \approx 1.618$.
- **Brent** (Brent, 1973) mixes inverse quadratic interpolation, the secant step and a bisection
  fallback: it keeps the bracket guarantee and is usually superlinear.
- **Multivariate Newton** solves $J(\mathbf{x}_n)\,\Delta\mathbf{x} = -\mathbf{F}(\mathbf{x}_n)$ and
  sets $\mathbf{x}_{n+1} = \mathbf{x}_n + \Delta\mathbf{x}$.

The reference case is the GFP bond equation
$950 = \frac{70}{1+r} + \frac{70}{(1+r)^2} + \frac{70}{(1+r)^3} + \frac{1070}{(1+r)^4}$,
whose root is $r \approx 8.5274\%$.

## From formula to code

- Each solver is a step function driven by one loop (`_drive`), so stopping and the iteration
  count are identical across methods. Cost per iteration is one evaluation of $f$ (Newton adds
  one of $f'$, or two more of $f$ for the finite difference, four when the step is widened),
  O(1) memory.
- Each solver compares against `tol + 4*sys.float_info.epsilon*abs(x)`, not `tol` alone, so a
  large root can still converge: near `x = 1.4e6` the default threshold is about `1.24e-9`.
  Bisection compares the half-width and Brent the bracket width. Newton, secant and
  `newton_system` (each component against its own `x_i`) are stricter near zero: the step must
  be at most `tol*min(1, abs(x)) + 4*eps*abs(x)`, so that an unknown of size `1e-9` is not
  accepted on a step of `1e-12`. A root at zero passes when a step of at most `tol` leaves
  `abs(x)` below a hundredth of it and the residual is `tol` times its starting value. A
  multiple root at zero (`x**2`) is approached too slowly for that and can end with
  `converged=False`. An exact zero stops any of them at once.
  An infinite iterate gets no relative term, so it cannot pass as converged.
- Brent divides the three residuals by `|f(a)|` before interpolating, so their products
  neither underflow nor overflow. `newton_system` divides each equation by its largest
  coefficient, and then each unknown the same way, so neither set of units decides the pivot.
  A pivot counts as zero when it lies inside a first-order bound on its rounding error, built
  from a relative error of `n` times the machine epsilon in each entry with `jac`, and of
  `n * 1.5e-8` without it. So a regular system worse conditioned than about `1e12` (`1e7`
  without `jac`) can be refused: pass the Jacobian. A singular Jacobian raises at the first
  step; later, as near a tangential (double) root, the last iterate is returned with
  `converged=False`. Without `jac`, a difference that is mostly rounding is taken again over a
  wider step. Scaling also has a limit: a column that holds only rounding noise is scaled up
  like a real one, so a singular system of that kind can get past the pivot test.
- An exception raised by your function propagates unchanged, for example `OverflowError`
  when an iterate runs far away. The one exception is a `ValueError` or `ArithmeticError` raised
  by the widened finite-difference sample (no `deriv`/`jac`), which is suppressed:
  `newton_raphson` keeps that derivative at zero, `newton_system` keeps the narrow slope. A
  `ValueError` raised for a zero derivative or a singular Jacobian in that step carries the
  suppressed error as `__cause__`, which may not be the reason.
- Bracketing solvers raise `ValueError` when $f(a)$ and $f(b)$ share a strict sign. An end that is
  exactly a root is accepted; a NaN value or an infinite end raises. Newton raises on a zero, NaN or infinite
  derivative (`newton_system` on a non-finite Jacobian). `secant` raises when its two starting
  values give a flat chord, or on a NaN or infinitely steep one; a chord that goes flat after
  the first step returns the last estimate with `converged=False`, where an earlier release reported `True`. In a system, a step of at most
  `tol` also counts once every residual is down to its rounding level, `64 eps |J| |x|`, so that
  an unknown equal to zero does not block the others.
- Bisection and Brent converge on any sign change, including a pole: `1/x` on `[-1, 2]`
  returns a point near 0 with `converged=True`. Continuity is the caller's promise.
- Running out of `max_iter` does not raise: `converged` is `False` and the last iterate is returned.
- `tol` must be positive and finite. The open solvers never report `converged` where `f` is not
  finite.
- `converged` is a test on the step (or bracket), not on the residual. Newton and secant can
  report it far from a root when a step is tiny, as for `1/x` from `1e-13`; check `f(root)`
  when that matters.
- The finite-difference derivative is central with step $6\cdot10^{-6}|x|$, relative to $x$ so a
  root near zero is not differenced across a step larger than itself. When both samples are
  equal (at $x=0$, or by cancellation) the step is widened to $6\cdot10^{-6}\max(1,|x|)$. Pass
  `deriv`/`jac` when the function cancels badly near zero.
- `newton_system` solves the linear system by Gaussian elimination with partial pivoting
  (O(n^3)), written inside this module until `linear_algebra` offers a solver.

## Usage

```python
--8<-- "docs/examples/numerical/root_finding.py"
```

## Use cases

Implied volatility, yield to maturity and internal rate of return are all roots of a pricing
function that has no closed-form inverse.

### When to use which

| Situation | Use | Why |
|---|---|---|
| A sign-changing bracket is known, default choice | `brent` | Guaranteed and fast |
| Need a hard guarantee and simple behaviour | `bisection` | Never leaves the bracket |
| Cheap analytic derivative, good start | `newton_raphson` | Quadratic convergence |
| No derivative, no bracket | `secant` | Superlinear, one evaluation per step |
| Several unknowns | `newton_system` | Replaces `fsolve` |

## API reference

::: puremaths.numerical.root_finding
