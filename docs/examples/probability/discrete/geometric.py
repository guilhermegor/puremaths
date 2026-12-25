"""Trials up to the first success, with a 30% chance per trial."""

import math

from puremaths.probability.discrete import Geometric


cls_law = Geometric(0.3)

assert cls_law.support() == (1.0, math.inf)
assert math.isclose(cls_law.pmf(2), 0.21)
assert math.isclose(cls_law.cdf(2), 0.51)
assert math.isclose(cls_law.mean(), 1.0 / 0.3)
assert cls_law.median() == 2.0
assert math.isclose(Geometric(1e-18).cdf(3), 3e-18)
