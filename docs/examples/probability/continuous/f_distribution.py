"""An F variable with 2 and 10 degrees of freedom, whose tail has a closed form."""

import math

from puremaths.probability.continuous import FDistribution


cls_f = FDistribution(
    float_degrees_of_freedom_numerator=2.0, float_degrees_of_freedom_denominator=10.0
)

assert math.isclose(cls_f.sf(4.0), 1.8**-5, rel_tol=1e-12)
assert math.isclose(cls_f.isf(0.05), 5.0 * (0.05**-0.2 - 1.0), rel_tol=1e-12)
assert cls_f.mean() == 1.25
