"""A joint table of two variables: marginals, a conditional, and their association."""

import math

from puremaths.probability.multivariate import JointDiscreteDistribution


cls_joint = JointDiscreteDistribution(
    [[0.1, 0.2, 0.1], [0.3, 0.2, 0.1]], array_x_points=[0, 1], array_y_points=[0, 1, 2]
)

assert math.isclose(cls_joint.marginal_x().mean(), 0.6)
assert math.isclose(cls_joint.marginal_y().var(), 0.56)
assert math.isclose(cls_joint.conditional_y(0).mean(), 1.0)
assert cls_joint.conditional_y(0).median() == 1.0
assert not cls_joint.is_independent()
assert math.isclose(cls_joint.covariance(), -0.08)
assert math.isclose(cls_joint.correlation(), -0.08 / math.sqrt(0.24 * 0.56))
