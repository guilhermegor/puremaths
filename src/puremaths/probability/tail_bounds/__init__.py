"""Bounds on the two-sided tail of a law from a few of its properties."""

from puremaths.probability.tail_bounds.camp_meidell import camp_meidell_bound
from puremaths.probability.tail_bounds.chebyshev import chebyshev_bound


__all__ = [
    "camp_meidell_bound",
    "chebyshev_bound",
]
