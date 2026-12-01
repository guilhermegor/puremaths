"""Skewness and kurtosis estimators, and Bowley quartile skewness."""

from puremaths.statistics.descriptive.moments import bowley_skewness, kurtosis, skewness


list_sample = [2, 8, 0, 4, 1, 9, 9, 0]

assert abs(skewness(list_sample) - 0.2650554122698573) < 1e-12
assert abs(skewness(list_sample, str_estimator="G") - 0.33058218040797466) < 1e-12
assert abs(kurtosis(list_sample) - (-1.6660010752838508)) < 1e-12
assert abs(kurtosis(list_sample, bool_fisher=False) - 1.3339989247161492) < 1e-12
assert abs(bowley_skewness([1, 2, 2, 3, 4, 10, 20]) - 0.6) < 1e-12
