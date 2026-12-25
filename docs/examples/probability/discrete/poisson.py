"""The book's cable: one flaw per 400 m, over 1000 m."""

import math

from puremaths.probability.discrete import Poisson


cls_flaws = Poisson.from_rate(1.0 / 400.0, float_interval=1000.0)

assert math.isclose(cls_flaws.mean(), 2.5)
assert math.isclose(cls_flaws.var(), 2.5)
assert math.isclose(cls_flaws.pmf(0), math.exp(-2.5))
assert math.isclose(cls_flaws.cdf(2), math.exp(-2.5) * (1.0 + 2.5 + 2.5**2 / 2.0))
assert cls_flaws.median() == 2.0
assert cls_flaws.ppf(0.99) == 7.0

cls_calls = Poisson(20.0)
float_normal = 0.5 * (1.0 + math.erf((24.5 - 20.0) / math.sqrt(2.0 * 20.0)))

assert abs(cls_calls.cdf(24) - float_normal) < 0.02
