"""The critical value of a chi-squared test with 4 degrees of freedom, and a far tail."""

import math

from puremaths.probability.continuous import ChiSquared


cls_chi = ChiSquared(float_degrees_of_freedom=4.0)
float_critical = cls_chi.isf(0.05)

assert math.isclose(float_critical, 9.487729036781158, rel_tol=1e-12)
assert math.isclose(cls_chi.sf(200.0), 101.0 * math.exp(-100.0), rel_tol=1e-12)
assert cls_chi.mean() == 4.0
