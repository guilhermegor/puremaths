"""erf by its positive series, checked by hand, and why the tail needs erfc."""

import math

from puremaths.special.erf import erf, erfc


float_x = 0.5
float_term = float_x
list_terms = []
for int_n in range(6):
    list_terms.append(float_term)
    float_term *= 2.0 * float_x**2 / (2 * int_n + 3)

assert [round(value, 7) for value in list_terms] == [
    0.5,
    0.0833333,
    0.0083333,
    0.0005952,
    0.0000331,
    0.0000015,
]
assert round(sum(list_terms), 6) == 0.592296
assert round(2.0 / math.sqrt(math.pi) * math.exp(-(float_x**2)) * sum(list_terms), 6) == 0.5205
assert round(erf(0.5), 6) == 0.5205

assert round(erf(1.0), 6) == 0.842701
assert erf(-1.0) == -erf(1.0)

assert 1.0 - erf(6.0) == 0.0
assert f"{erfc(6.0):.4e}" == "2.1520e-17"
