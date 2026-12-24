"""The critical value of a two-sided t test with 10 degrees of freedom."""

import math

from puremaths.probability.continuous import StudentT


cls_t = StudentT(float_degrees_of_freedom=10.0)
float_critical = cls_t.isf(0.025)

assert math.isclose(float_critical, 2.228138851986274, rel_tol=1e-12)
assert math.isclose(2.0 * cls_t.sf(float_critical), 0.05, rel_tol=1e-12)
assert cls_t.ppf(0.025) == -float_critical
assert cls_t.mean() == 0.0
