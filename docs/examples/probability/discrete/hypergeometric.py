"""Hearts in a hand of five cards."""

import math

from puremaths.probability.discrete import Hypergeometric


cls_law = Hypergeometric(52, int_successes=13, int_draws=5)
assert cls_law.support() == (0.0, 5.0)
assert cls_law.mean() == 1.25
assert math.isclose(cls_law.pmf(0), 2109 / 9520)
assert cls_law.ppf(0.5) == 1.0
