"""The Gaussian integral over [0, 1] by every rule, against the closed form from erf."""

import math

from puremaths.numerical.integration import (
    adaptive_simpson,
    cumulative_trapezoid,
    gauss_legendre,
    simpson,
    trapezoid,
)


density = lambda x: math.exp(-x * x)  # noqa: E731
exact = math.sqrt(math.pi) / 2 * math.erf(1.0)

points = [i / 100 for i in range(101)]
samples = [density(x) for x in points]

assert abs(trapezoid(samples, x=points) - exact) < 2e-5
assert abs(cumulative_trapezoid(samples, x=points)[-1] - exact) < 2e-5
assert abs(simpson(samples, x=points) - exact) < 1e-9
assert abs(gauss_legendre(density, low=0, high=1, points=10) - exact) < 1e-14
assert abs(adaptive_simpson(density, low=0, high=1, tol=1e-10) - exact) < 1e-10

print(f"integral: {gauss_legendre(density, low=0, high=1):.15f}")
