"""Standard normals by Box-Muller, and correlated normals from a Cholesky factor."""

from puremaths.probability.random_generation import (
    Generator,
    box_muller,
    correlated_normals,
)


arr_normal = box_muller(10000, cls_generator=Generator(1))
assert abs(arr_normal.mean()) < 0.03

arr_return = [0.01, 0.02] + correlated_normals(
    [[0.2, 0.0], [0.12, 0.16]], int_size=1000, cls_generator=Generator(2)
)
assert arr_return.shape == (1000, 2)
