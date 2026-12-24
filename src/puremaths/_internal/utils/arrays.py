"""Coerce public-API inputs into float arrays.

Every public function that takes a vector routes it through ``as_float_array``, so the
accepted input types are decided in one place.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.typing import type_checker


_UNORDERED_TYPES: tuple[type, ...] = (dict, set, frozenset)


@type_checker
def _cast_real(array_converted: object) -> NDArray[np.float64]:
    """Cast to ``float64``, refusing complex values: NumPy would only warn and drop a part."""
    array_raw = np.asarray(array_converted)
    bool_object = array_raw.dtype.kind == "O"
    if array_raw.dtype.kind == "c" or (bool_object and any(map(np.iscomplexobj, array_raw.flat))):
        raise TypeError(
            "complex values are not accepted as an array input: the imaginary part would be "
            "lost; pass real numbers (for example array.real) explicitly"
        )
    return array_raw.astype(np.float64)


# type-checker-ok: sampled checks on numpy's ArrayLike protocols reject valid tuples like (1.5, 2)
def as_float_array(array_input: ArrayLike) -> NDArray[np.float64]:
    """Return ``array_input`` as a ``float64`` ndarray.

    Parameters
    ----------
    array_input : ArrayLike
        A list, tuple, range or ndarray of real numbers. Nested lists produce a multi-dimensional
        array. Numeric strings such as ``"1.5"`` are converted to their value.

    Returns
    -------
    NDArray[np.float64]
        A float copy, or the same array when it is already ``float64``.

    Raises
    ------
    TypeError
        If ``array_input`` is a ``dict``, ``set`` or ``frozenset``. A set has no order, and a
        dict is ambiguous between its keys and its values; pass ``list(d.values())`` explicitly.
        Also if it holds complex values, even with a zero imaginary part.
    ValueError
        If a string is not a number, or nested sequences have different lengths.
    """
    if isinstance(array_input, _UNORDERED_TYPES):
        str_type = type(array_input).__name__
        raise TypeError(
            f"{str_type} is not accepted as an array input: it has no defined element order; "
            "pass a list, tuple, range or ndarray (for a dict, pass list(d.values()) explicitly)"
        )
    array_read = np.asarray(array_input)
    bool_text = array_read.dtype.kind in "US"
    array_raw = np.asarray(array_input, dtype=object) if bool_text else array_read
    return array_raw if array_raw.dtype == np.float64 else _cast_real(array_raw)


@type_checker
def as_sample(array_input: ArrayLike) -> NDArray[np.float64]:
    """Return ``array_input`` as a non-empty, one-dimensional, finite ``float64`` sample.

    Parameters
    ----------
    array_input : ArrayLike
        The observations.

    Returns
    -------
    NDArray[np.float64]
        The sample as a float array.

    Raises
    ------
    ValueError
        If the input is empty, not one-dimensional, or holds a NaN or an infinity.
    """
    array_sample = as_float_array(array_input)
    if array_sample.ndim != 1 or array_sample.size == 0 or not np.isfinite(array_sample).all():
        raise ValueError("expected a non-empty one-dimensional array of finite values")
    return array_sample
