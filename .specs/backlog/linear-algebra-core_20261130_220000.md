# Linear algebra core (#17)

Branch `feat/17-linear-algebra-core`.

## Done

- [x] `puremaths.linear_algebra.core`: add, scalar_multiply, transpose, identity, matrix_multiply,
      matrix_power, determinant, solve, inverse, matrix_rank, distance, euclidean_distance,
      angle_between, shape.
- [x] Unit tests, docs page and executed example.

## Open

- [ ] `solve` can return 0 for a representable unknown when a product underflows in substitution.
      The zero-target check there would refuse the tridiagonal inverse, so it needs a
      negligibility test.
- [ ] `matrix_rank` raises on harmless input: a product lost in an already discarded column, or a
      huge tolerance on a tiny matrix.
- [ ] `solve` refuses subnormal entries and subnormal fill-in (a Gaussian kernel tail, or two
      entries of 1e-155), because their multipliers are
      subnormal. Accepting them safely needs a negligibility test against each target.
- [ ] `solve`, `determinant` and `matrix_rank` raise `OverflowError` on some representable
      answers near the float64 limits; handling them needs per-row and per-column scaling.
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
- A loud error is acceptable, a silent wrong value is not: overflow, NaN and an
  elimination multiplier that underflows raise `OverflowError` (after one retry on an exactly
  scaled copy). Other underflow flushes to zero,
  except that `determinant` and `matrix_rank` also refuse a product lost onto a zero target. `determinant` returns `+-inf` or `0.0` when the result itself is out of range.
- Function names are nouns (`determinant`, `inverse`, `shape`, ...): an accepted exception to
  PRINCIPLES.md rule 3, because they are the standard mathematical names.
- `angle_between` and `distance` scale by the largest magnitude, so neither overflows nor
  underflows; `distance` accepts `float_order=inf` (Chebyshev).
