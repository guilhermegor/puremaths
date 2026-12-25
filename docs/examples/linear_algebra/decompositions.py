"""Factor a covariance matrix and check how well conditioned it is."""

import numpy as np

from puremaths.linear_algebra.decompositions import (
    cholesky_decomposition,
    condition_number,
    matrix_square_root,
    symmetric_eigendecomposition,
)


covariance = np.array([[4.0, 2.0], [2.0, 3.0]])

lower = cholesky_decomposition(covariance)
axes = symmetric_eigendecomposition(covariance)
root = matrix_square_root(covariance)

assert np.allclose(lower @ lower.T, covariance)
assert np.allclose(root @ root, covariance)
assert np.all(np.diff(axes.array_eigenvalues) > 0)

print(f"condition number: {condition_number(covariance):.3f}")
