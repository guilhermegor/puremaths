"""Trials until the third success."""

import math

from puremaths.probability.discrete import Pascal


cls_law = Pascal(3, float_p=0.5)
assert cls_law.mean() == 6.0
assert cls_law.var() == 6.0
assert math.isclose(cls_law.pmf(3), 0.125)
assert math.isclose(cls_law.cdf(5), 0.5)
assert cls_law.ppf(0.6) == 6.0
