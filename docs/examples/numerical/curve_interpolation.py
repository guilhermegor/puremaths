"""Discount factors between vertices, and a monotone curve through uneven points."""

import numpy as np

from puremaths.numerical.curve_interpolation import (
    log_linear_interpolation,
    monotone_cubic_interpolation,
)


years, factors = [1.0, 2.0, 5.0], [0.92, 0.85, 0.66]
grid = np.linspace(2.0, 5.0, 7)
discount = log_linear_interpolation(years, array_y=factors, array_x_new=grid)
forward = -np.diff(np.log(discount)) / np.diff(grid)

assert np.allclose(forward, np.log(0.85 / 0.66) / 3)

x, y = [0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 0.1, 0.2, 5.0, 5.1]
fine = np.linspace(0.0, 4.0, 81)
curve = monotone_cubic_interpolation(x, array_y=y, array_x_new=fine)

assert np.all(np.diff(curve) >= 0)
assert curve.max() <= 5.1

print(f"forward rate from 2 to 5 years: {forward[0]:.4%}")
