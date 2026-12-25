"""The premises both tail bounds share."""

import math

from puremaths._internal.utils.typing import type_checker
from puremaths.probability.interface import Distribution


@type_checker
def _check_distance(float_k: float) -> None:
    """Raise ``ValueError`` unless ``k`` is positive and finite."""
    if not 0.0 < float_k < math.inf:
        raise ValueError(f"float_k must be positive and finite, got {float_k}")


@type_checker
def _check_variance(cls_distribution: Distribution) -> None:
    """Raise ``ValueError`` unless the variance of the law is positive and finite."""
    float_variance = cls_distribution.var()
    if not 0.0 < float_variance < math.inf:
        raise ValueError(
            f"the bound needs a positive and finite variance, the law has {float_variance}"
        )


@type_checker
def _check_premises(cls_distribution: Distribution, *, float_k: float) -> None:
    """Check ``k`` and the variance, the premises both bounds share."""
    _check_distance(float_k)
    _check_variance(cls_distribution)
