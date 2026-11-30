"""Solve a 2x2 system, check the inverse and the determinant."""

from puremaths.linear_algebra.core import (
    determinant,
    euclidean_distance,
    inverse,
    matrix_multiply,
    solve,
)


list_coefficients = [[2.0, 1.0], [1.0, 3.0]]
arr_x = solve(list_coefficients, arr_constants=[5.0, 10.0])
assert abs(arr_x[0] - 1.0) < 1e-12
assert abs(arr_x[1] - 3.0) < 1e-12

assert abs(determinant(list_coefficients) - 5.0) < 1e-12

arr_product = matrix_multiply(list_coefficients, arr_right=inverse(list_coefficients))
assert abs(arr_product[0, 0] - 1.0) < 1e-12
assert abs(arr_product[0, 1]) < 1e-12

assert abs(euclidean_distance([0.0, 0.0], arr_right=[3.0, 4.0]) - 5.0) < 1e-12
