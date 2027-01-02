# Work ledger — matrix decompositions (#27)

Branch `feat/27-matrix-decompositions`.

## Done

- [x] `linear_algebra/decompositions.py` with tests, study page and example.

## Open

- [x] Open the PR (#108).
- [x] Answer reviews 6506506138 and 6507031572.

## Decisions

- Condition number by one-sided Jacobi on A, not the eigenvalues of A^T A the issue names: the
  latter has no correct digit from about 1e8.
- Asymmetry beyond 1e-10 raises; below it the lower triangle is read.
- Cholesky refuses semi-definite input; the square root accepts it.
- Imports `_matrix` and `_square` from `core.py`.
