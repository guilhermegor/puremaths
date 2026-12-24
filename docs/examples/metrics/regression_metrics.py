"""Scores of a straight-line fit and the choice between it and a constant model."""

from puremaths.metrics.regression_metrics import (
    akaike_information_criterion,
    bayesian_information_criterion,
    gaussian_log_likelihood,
    mean_absolute_error,
    mean_squared_error,
    r_squared,
)


list_y = [2.1, 3.9, 6.2, 7.8, 10.0]
list_line = [2.0, 4.0, 6.0, 8.0, 10.0]
list_constant = [6.0, 6.0, 6.0, 6.0, 6.0]

assert abs(mean_squared_error(list_y, array_y_predicted=list_line) - 0.02) < 1e-12
assert abs(mean_absolute_error(list_y, array_y_predicted=list_line) - 0.12) < 1e-12
assert r_squared(list_y, array_y_predicted=list_line) > 0.99

float_line = gaussian_log_likelihood(list_y, array_y_predicted=list_line)
float_constant = gaussian_log_likelihood(list_y, array_y_predicted=list_constant)

assert akaike_information_criterion(float_line, int_parameters=3) < akaike_information_criterion(
    float_constant, int_parameters=2
)
assert bayesian_information_criterion(
    float_line, int_parameters=3, int_observations=5
) < bayesian_information_criterion(float_constant, int_parameters=2, int_observations=5)
