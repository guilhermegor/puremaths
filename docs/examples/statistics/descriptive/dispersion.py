"""Sample and population variance, and a data set shifted by a huge offset."""

from puremaths.statistics.descriptive.dispersion import ewma_variance, standard_deviation, variance


list_sample = [2, 8, 0, 4, 1, 9, 9, 0]

assert abs(variance(list_sample) - 15.839285714285714) < 1e-12
assert abs(variance(list_sample, int_ddof=0) - 13.859375) < 1e-12
assert abs(standard_deviation(list_sample) - 3.9798600118956085) < 1e-12

list_shifted = [1e9 + 4, 1e9 + 7, 1e9 + 13, 1e9 + 16]
assert abs(variance(list_shifted) - 30.0) < 1e-6

array_ewma = ewma_variance([0.01, -0.02, 0.015, 0.03])
assert abs(array_ewma[-1] - 0.0001709548) < 1e-12
