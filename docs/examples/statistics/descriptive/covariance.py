"""Covariance and correlation of two series and of a three-variable data set."""

from puremaths.statistics.descriptive.covariance import (
    correlation,
    correlation_matrix,
    covariance,
    covariance_matrix,
)


list_x = [1, 2, 3, 4, 5]
list_y = [2, 1, 4, 3, 7]

assert abs(covariance(list_x, array_y=list_y) - 3.0) < 1e-12
assert abs(correlation(list_x, array_y=list_y) - 0.8241633836921342) < 1e-12

list_data = [[1, 2, 0], [2, 1, 1], [3, 4, 5], [4, 3, 2], [5, 7, 9]]

assert abs(covariance_matrix(list_data)[2, 2] - 13.3) < 1e-12
assert correlation_matrix(list_data).shape == (3, 3)
