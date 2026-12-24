"""A waiting time uniform between 2 and 8 minutes."""

from puremaths.probability.continuous import Uniform


cls_wait = Uniform(float_low=2.0, float_high=8.0)

assert cls_wait.mean() == 5.0
assert cls_wait.var() == 3.0
assert cls_wait.cdf(3.5) == 0.25
assert cls_wait.sf(6.5) == 0.25
assert cls_wait.ppf(0.5) == 5.0
