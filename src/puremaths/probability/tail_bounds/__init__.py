"""Distribution-free bounds on the tails of a law."""

from puremaths.probability.tail_bounds.camp_meidell import camp_meidell_bound
from puremaths.probability.tail_bounds.chebyshev import chebyshev_bound


__all__ = [
    "camp_meidell_bound",
    "chebyshev_bound",
]
