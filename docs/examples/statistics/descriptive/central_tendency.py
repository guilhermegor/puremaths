"""Means, median and mode of a small sample."""

from puremaths.statistics.descriptive.central_tendency import (
    arithmetic_mean,
    geometric_mean,
    harmonic_mean,
    median,
    mode,
)


list_growth = [1, 2, 4, 8]

assert arithmetic_mean(list_growth) == 3.75
assert abs(geometric_mean(list_growth) - 2.8284271247461903) < 1e-12
assert abs(harmonic_mean(list_growth) - 2.1333333333333333) < 1e-12
assert median([4, 1, 3, 2]) == 2.5
assert mode([4, 1, 4, 1, 9]) == 1.0
