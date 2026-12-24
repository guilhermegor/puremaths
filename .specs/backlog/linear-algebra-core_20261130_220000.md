# Linear algebra core (#17)

Branch `feat/17-linear-algebra-core`.

## Done

- [x] `puremaths.linear_algebra.core`: add, scalar_multiply, transpose, identity, matrix_multiply,
      matrix_power, determinant, solve, inverse, matrix_rank, distance, euclidean_distance,
      angle_between, shape.
- [x] Unit tests, docs page and executed example.

## Open

- [ ] `solve` can raise a false `OverflowError` when `b` is tiny and `A` is ill-conditioned: `b`
      is scaled up to 1 before substitution, and the retry uses the same scale.
- [ ] Owner decision: equilibrate in `solve`, or give it a tolerance argument, so badly scaled
      solvable systems are not rejected as singular.
- [ ] Ban `numpy.dot`/`numpy.matmul` repo-wide once no other subpackage needs them.

## Decisions

- `@` is the algorithm, not a container operation: `matrix_multiply` is hand-built from rank-one
  outer products. Recorded in the module docstring; ruff cannot ban an operator and a global
  `numpy.dot` ban would hit other subpackages, so `ruff.toml` is unchanged.
- Keyword-only second operands (ruff `max-positional-args = 1`).
- Singular means smallest LU pivot at most `max(n) * eps * max|a|`; `determinant` has no guard.
- NaN and inf are rejected with `ValueError` everywhere a value is computed (`shape` reads no
  values). Empty vectors and 0x0 systems are rejected too.
- `solve` (and, near the float64 limit, `determinant` and `matrix_rank`) eliminates on a copy
  scaled by a power of two. A `solve`, `inverse` or
  `matrix_power` result beyond float64 raises `OverflowError`; `determinant` returns `+-inf`.
- Function names are nouns (`determinant`, `inverse`, `shape`, ...): an accepted exception to
  PRINCIPLES.md rule 3, because they are the standard mathematical names.
- `angle_between` and `distance` scale by the largest magnitude, so neither overflows nor
  underflows; `distance` accepts `float_order=inf` (Chebyshev).
