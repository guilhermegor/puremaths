"""A fair die, and points spaced by a half."""

import math

from puremaths.probability.discrete import DiscreteUniform


cls_die = DiscreteUniform(6, float_start=1.0)
assert cls_die.mean() == 3.5
assert math.isclose(cls_die.var(), 35 / 12)
assert cls_die.ppf(0.5) == 3.0

cls_grid = DiscreteUniform(5, float_start=10.0, float_step=0.5)
assert cls_grid.support() == (10.0, 12.0)
assert cls_grid.sf(11.0) == 0.4
