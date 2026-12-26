"""Fit an exponential decay with an offset to noise-free data."""

import numpy as np

from puremaths.numerical.least_squares import gauss_newton, levenberg_marquardt


times = np.linspace(0.0, 4.0, 25)
values = 2.5 * np.exp(-1.3 * times) + 0.5

decay = lambda t, p: p[0] * np.exp(-p[1] * t) + p[2]  # noqa: E731

result = levenberg_marquardt(decay, xdata=times, ydata=values, p0=[1.0, 1.0, 0.0])
assert result.converged
assert np.allclose(result.parameters, [2.5, 1.3, 0.5])

result_newton = gauss_newton(decay, xdata=times, ydata=values, p0=[2.0, 1.0, 0.0])
assert np.allclose(result_newton.parameters, result.parameters)

print(f"parameters: {result.parameters} in {result.iterations} iterations")
