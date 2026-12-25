"""Successes in 100 trials, and the normal approximation with its continuity correction."""

import math

from puremaths.probability.discrete import Binomial


cls_law = Binomial(100, float_p=0.3)

assert math.isclose(cls_law.mean(), 30.0)
assert math.isclose(cls_law.var(), 21.0)
assert math.isclose(cls_law.pmf(30), 0.08678386475, rel_tol=1e-9)
assert cls_law.median() == 30.0
assert cls_law.ppf(cls_law.cdf(35)) == 35.0
assert 0.0 < cls_law.sf(80) < 1e-20

float_exact = cls_law.cdf(35) - cls_law.cdf(25)
float_scale = math.sqrt(2.0 * cls_law.var())
float_corrected = 0.5 * (
    math.erf((35.5 - cls_law.mean()) / float_scale)
    - math.erf((25.5 - cls_law.mean()) / float_scale)
)
float_uncorrected = 0.5 * (
    math.erf((35.0 - cls_law.mean()) / float_scale)
    - math.erf((25.0 - cls_law.mean()) / float_scale)
)

assert abs(float_corrected - float_exact) < abs(float_uncorrected - float_exact)
assert abs(float_corrected - float_exact) < 0.01
