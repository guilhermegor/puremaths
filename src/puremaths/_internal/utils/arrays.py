"""Coerce public-API inputs into float arrays.

Every public function that takes a vector routes it through ``as_float_array``, so the
accepted input types are decided in one place.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray


_UNORDERED_TYPES: tuple[type, ...] = (dict, set, frozenset)


# type-checker-ok: sampled checks on numpy's ArrayLike protocols reject valid tuples like (1.5, 2)
def as_float_array(array_input: ArrayLike) -> NDArray[np.float64]:
    """Return ``array_input`` as a ``float64`` ndarray.

    Parameters
    ----------
    array_input : ArrayLike
        A list, tuple, range or ndarray. Nested lists produce a multi-dimensional array.

    Returns
    -------
    NDArray[np.float64]
        A float copy, or the same array when it is already ``float64``.

    Raises
    ------
    TypeError
        If ``array_input`` is a ``dict``, ``set`` or ``frozenset``. A set has no order, and a
        dict is ambiguous between its keys and its values; pass ``list(d.values())`` explicitly.
    """
    if isinstance(array_input, _UNORDERED_TYPES):
        str_type = type(array_input).__name__
        raise TypeError(
            f"{str_type} is not accepted as an array input: it has no defined element order; "
            "pass a list, tuple, range or ndarray (for a dict, pass list(d.values()) explicitly)"
        )
    return np.asarray(array_input, dtype=np.float64)
