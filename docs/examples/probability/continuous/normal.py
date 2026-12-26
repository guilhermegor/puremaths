"""A daily result of mean 12.5 and standard deviation 7.5: probabilities and quantiles."""

import math

from puremaths.probability.continuous import NormalDistribution, linear_combination


cls_result = NormalDistribution(float_mean=12.5, float_std=7.5)
cls_standard = NormalDistribution(float_mean=0.0, float_std=1.0)

float_z = (0.0 - 12.5) / 7.5
float_size = abs(float_z)
float_term = float_size
list_terms = []
for int_n in range(10):
    list_terms.append(float_term)
    float_term *= float_size**2 / (2 * int_n + 3)

assert round(float_z, 4) == -1.6667
assert [round(value, 4) for value in list_terms[:6]] == [
    1.6667,
    1.5432,
    0.8573,
    0.3402,
    0.105,
    0.0265,
]
assert round(sum(list_terms), 4) == 4.5459
assert round(cls_standard.pdf(float_z), 6) == 0.099477
assert round(0.5 - cls_standard.pdf(float_z) * sum(list_terms), 4) == 0.0478
assert round(cls_result.cdf(0.0), 6) == 0.04779
assert round(cls_standard.cdf(-1.67), 4) == 0.0475

float_denominator = 4.0
list_levels = []
for int_level in (4, 3, 2, 1):
    float_denominator = 4.0 + int_level / float_denominator
    list_levels.append(round(float_denominator, 4))

assert list_levels == [5.0, 4.6, 4.4348, 4.2255]
assert f"{cls_standard.pdf(4.0):.6e}" == "1.338302e-04"
assert f"{cls_standard.pdf(4.0) / float_denominator:.4e}" == "3.1672e-05"
assert f"{cls_standard.sf(4.0):.4e}" == "3.1671e-05"
assert f"{cls_standard.sf(8.0):.4e}" == "6.2210e-16"
assert f"{1.0 - cls_standard.cdf(8.0):.4e}" == "6.6613e-16"
assert round(100 * ((1.0 - cls_standard.cdf(8.0)) / cls_standard.sf(8.0) - 1.0)) == 7
assert 1.0 - cls_standard.cdf(9.0) == 0.0
assert f"{cls_standard.sf(9.0):.4e}" == "1.1286e-19"

assert round(cls_standard.isf(0.05), 4) == 1.6449
assert round(cls_standard.isf(0.025), 4) == 1.96
assert round(cls_standard.isf(0.01), 4) == 2.3263
assert round(cls_result.ppf(0.05), 4) == 0.1636
assert round(cls_result.isf(0.05), 4) == 24.8364
assert [round(value, 2) for value in cls_result.interval(0.95)] == [-2.2, 27.2]

assert round(cls_result.pdf(12.5), 6) == 0.053192
assert round(cls_result.sf(20.0), 4) == 0.1587

assert round(cls_standard.cdf(1.31) - 0.5, 4) == 0.4049
assert [round(cls_standard.cdf(k) - cls_standard.cdf(-k), 4) for k in (1, 2, 3)] == [
    0.6827,
    0.9545,
    0.9973,
]

cls_w = linear_combination(
    NormalDistribution(float_mean=10.0, float_std=3.0),
    float_a=2.0,
    cls_y=NormalDistribution(float_mean=4.0, float_std=4.0),
    float_b=-3.0,
    float_c=1.0,
)
assert cls_w.mean() == 9.0
assert round(cls_w.var(), 9) == 180.0
assert round(math.sqrt(180.0), 4) == 13.4164
