# Linear algebra core (#17)

Branch `feat/17-linear-algebra-core`.

## Done

- [x] `puremaths.linear_algebra.core`: add, scalar_multiply, transpose, identity, matrix_multiply,
      matrix_power, determinant, solve, inverse, matrix_rank, distance, euclidean_distance,
      angle_between, shape.
- [x] Unit tests, docs page and executed example.

## Open

- [ ] Ban `numpy.dot`/`numpy.matmul` repo-wide once no other subpackage needs them.

## Decisions

- `@` is the algorithm, not a container operation: `matrix_multiply` is hand-built from rank-one
  outer products. Recorded in the module docstring; ruff cannot ban an operator and a global
  `numpy.dot` ban would hit other subpackages, so `ruff.toml` is unchanged.
- Keyword-only second operands (ruff `max-positional-args = 1`).
- Singular means smallest LU pivot at most `max(n) * eps * max|a|`; `determinant` has no guard.
- Several functions carry `# complexity-ok:` because elimination and squaring need a loop plus
  branches.
