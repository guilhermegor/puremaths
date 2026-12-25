"""Minimise a bowl centred at (1, -2)."""

import numpy as np

from puremaths.numerical.gradient_descent import gradient_descent


bowl = lambda x: (x[0] - 1) ** 2 + 4 * (x[1] + 2) ** 2  # noqa: E731

result = gradient_descent(bowl, array_x0=[0.0, 0.0])
assert result.converged
assert np.allclose(result.minimum, [1.0, -2.0], atol=1e-5)

print(f"minimum: {result.minimum} in {result.iterations} iterations")
