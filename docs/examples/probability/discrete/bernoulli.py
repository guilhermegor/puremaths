"""One trial with a 30% chance of success."""

import math

from puremaths.probability.discrete import Bernoulli


cls_trial = Bernoulli(0.3)

assert cls_trial.pmf(1) == 0.3
assert math.isclose(cls_trial.cdf(0), 0.7)
assert cls_trial.mean() == 0.3
assert math.isclose(cls_trial.var(), 0.21)
assert cls_trial.ppf(0.9) == 1.0
assert Bernoulli(1e-20).sf(0) == 1e-20
