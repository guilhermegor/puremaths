"""The same quartile under three Hyndman-Fan definitions."""

from puremaths.statistics.descriptive.quantiles import ecdf, quantile


list_sample = [3, 1, 4, 1, 5, 9, 2, 6]

assert quantile(list_sample, float_q=0.25) == 1.75
assert quantile(list_sample, float_q=0.25, int_type=6) == 1.25
assert quantile(list_sample, float_q=0.25, int_type=1) == 1.0
assert quantile(list_sample, float_q=0.5) == 3.5

assert ecdf(list_sample, float_x=4.5) == 0.625
assert ecdf(list_sample, float_x=1) == 0.25
