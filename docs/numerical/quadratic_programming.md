# Quadratic programming

Minimise a convex quadratic subject to linear equalities and bounds, by an active-set method
written by hand. It sits in the `numerical` layer and solves its triangular systems with
`linear_algebra`.

## Theory

$$\min_x \tfrac12 x^\top Q x + c^\top x \quad \text{subject to} \quad A x = b,\; l \le x \le u$$

with $Q$ symmetric positive semi-definite. The Karush–Kuhn–Tucker conditions

$$Q x + c + A^\top y + z = 0, \quad A x = b, \quad l \le x \le u,$$

with $z_i \le 0$ at a lower bound, $z_i \ge 0$ at an upper bound and $z_i = 0$ in between, are
sufficient for a convex program (Boyd and Vandenberghe, *Convex Optimization*, Sec. 5.5.3,
[free text](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)). Equalities are eliminated
with a basis of the null space of $A$ (Sec. 10.1.2). The active-set iteration around them is
derived in the module.

## From formula to code

- Some variables are held at a bound (the working set). On the free ones the method takes the
  Newton step of the reduced problem, stopping at the first bound it meets, which joins the set.
  At a minimiser on the set it releases one bound whose multiplier has the wrong sign; when none
  has, the point is optimal.
- A singular $Q$ is allowed. Along a direction of zero curvature that lowers the objective the
  method moves to a bound; with no bound ahead the program is unbounded and raises.
- A first feasible point comes from the same iteration, minimising the sum of the equality
  violations over the bounds.
- **Refused with `ValueError`:** an infeasible program, an unbounded one, a non-symmetric $Q$ and an
  indefinite $Q$. Negative curvature below $10^{-10}$ of the largest $|Q_{ij}|$ counts as zero.
- **Redundant equalities** are accepted; their multipliers are then not unique.
- **Cycling** on a degenerate vertex: the smallest index is taken when releasing or adding a
  bound, an idea from Bland's rule that is not proved sufficient here. `int_max_iterations` is the
  guard.
- **Guarantee:** `converged=True` only after the conditions above hold within `float_tolerance`,
  relative to the size of the terms in each one. Otherwise `converged=False` and the point, value
  and multipliers are all NaN. The tolerance bounds the conditions, not the distance to the
  minimiser, and an equality or bound violation below it goes unnoticed.
- **Scaling:** variables are rescaled by powers of two, which is exact, so that $Q$ has a
  diagonal near 1; a variable without curvature takes its scale from its column of $A$, and each
  equality is divided by its largest coefficient. Stationarity, multiplier signs and equality
  residuals are each judged against the size of their own terms, so a variable of small scale is
  not hidden by a large one. A variable with neither curvature nor an equality keeps its scale.
- **Undecided cases:** "unbounded" is raised only for a ray that is flat in $Q$ and $A$ to rounding
  and downhill, "infeasible" only when the phase-one multipliers prove it. Anything less ends as
  `converged=False`. Feasibility is judged with the tolerance, so a program that is infeasible by
  no more than rounding is answered.
- **Cost per iteration:** with $n$ variables and $m$ equalities, $O(m^2 n)$ to eliminate,
  $O(n^3)$ for the reduced Hessian and its factorisation, and $O(n^2 + m^2)$ memory. Each iteration
  adds or releases at most one bound, so expect about as many iterations as bounds that change.

## Usage

```python
--8<-- "docs/examples/numerical/quadratic_programming.py"
```

## Use cases

Least squares with limits on the coefficients, allocation of a fixed total across bounded shares,
and linear programs ($Q = 0$) of small size. It is a dense method: it suits tens to a few hundred
variables. Without constraints, or with a non-quadratic objective, use
[gradient descent](gradient_descent.md).

## API reference

::: puremaths.numerical.quadratic_programming
