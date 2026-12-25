"""Split a total of 1 between two shares so that the quadratic form is smallest."""

import numpy as np

from puremaths.numerical.quadratic_programming import active_set


result = active_set(
    [[0.04, 0.006], [0.006, 0.09]],
    array_linear=[0.0, 0.0],
    array_coefficients=[[1.0, 1.0]],
    array_constants=[1.0],
    array_lower=[0.0, 0.0],
)
assert result.converged
assert np.allclose(result.minimum, [0.084 / 0.118, 0.034 / 0.118])

print(f"shares: {result.minimum}, value: {result.value:.6f}")
