"""Public functions accept the same containers and the same NumPy scalars."""

from collections.abc import Callable
import importlib
import inspect
import math
import pkgutil
from typing import get_args, get_origin, get_type_hints

import numpy as np
from numpy.typing import ArrayLike
import pytest

import puremaths


SET_MATRIX_PARAMETERS = {"array_data", "arr_matrix"}
LIST_OUTER_ROWS = [range(i, 5 * i + 1, i) for i in range(1, 6)]
LIST_FULL_RANK_ROWS = [range(1, 6), range(5, 0, -1)]
DICT_SCALAR_ARGUMENTS = {"float_q": 0.5, "float_scalar": 2.5, "int_exponent": 3}
LIST_VECTOR = [1, 2, 3, 4, 5]
LIST_ROWS = [range(1, 4), range(2, 8, 2), range(9, 6, -1), range(1, 10, 4)]
LIST_SQUARE_ROWS = [range(1, 3), range(4, 2, -1)]
DICT_SHAPE_OVERRIDES = {
    ("determinant", "arr_matrix"): "square",
    ("inverse", "arr_matrix"): "square",
    ("matrix_power", "arr_matrix"): "square",
    ("matrix_multiply", "arr_left"): "square",
    ("matrix_multiply", "arr_right"): "square",
    ("solve", "arr_coefficients"): "square",
    ("solve", "arr_constants"): "pair",
    ("active_set", "array_matrix"): "outer",
    ("active_set", "array_coefficients"): "full_rank",
    ("active_set", "array_constants"): "totals",
}
DICT_VECTORS = {
    "tuple": tuple(LIST_VECTOR),
    "list": LIST_VECTOR,
    "range": range(1, 6),
}
DICT_MATRICES = {
    "tuple": tuple(tuple(row) for row in LIST_ROWS),
    "list": [list(row) for row in LIST_ROWS],
    "range": LIST_ROWS,
}
DICT_SAMPLES = {
    "vector": DICT_VECTORS | {"array": np.array(LIST_VECTOR)},
    "matrix": DICT_MATRICES | {"array": np.array([list(row) for row in LIST_ROWS])},
    "square": {
        "tuple": tuple(tuple(row) for row in LIST_SQUARE_ROWS),
        "list": [list(row) for row in LIST_SQUARE_ROWS],
        "range": LIST_SQUARE_ROWS,
        "array": np.array([list(row) for row in LIST_SQUARE_ROWS]),
    },
    "pair": {"tuple": (1, 2), "list": [1, 2], "range": range(1, 3), "array": np.array([1, 2])},
}
DICT_SAMPLES |= {
    str_shape: {
        "tuple": tuple(tuple(row) for row in list_rows),
        "list": [list(row) for row in list_rows],
        "range": list_rows,
        "array": np.array([list(row) for row in list_rows]),
    }
    for str_shape, list_rows in (
        ("outer", LIST_OUTER_ROWS),
        ("full_rank", LIST_FULL_RANK_ROWS),
    )
}
DICT_SAMPLES["totals"] = {
    "tuple": (55, 35),
    "list": [55, 35],
    "range": range(55, 34, -20),
    "array": np.array([55, 35]),
}


def _is_array_like(hint: object) -> bool:
    """Return whether ``hint`` is ``ArrayLike``, alone or in a union.

    Parameters
    ----------
    hint : object
        A resolved annotation.

    Returns
    -------
    bool
        ``True`` for ``ArrayLike``, whether it is a type alias or a flattened union.
        A callable that returns one is not an array.
    """
    tuple_args = get_args(hint)
    list_missing = [member for member in get_args(ArrayLike) if member not in tuple_args]
    bool_flattened = bool(get_args(ArrayLike)) and not list_missing
    bool_names_it = hint == ArrayLike or ArrayLike in tuple_args or bool_flattened
    return get_origin(hint) is not Callable and bool_names_it


def _array_parameters(func: Callable[..., object]) -> tuple[str, ...]:
    """Return the names of the ``ArrayLike`` parameters of ``func``.

    Parameters
    ----------
    func : Callable[..., object]
        A function.

    Returns
    -------
    tuple[str, ...]
        Parameter names, without the return annotation.
    """
    dict_hints = get_type_hints(func)
    dict_hints.pop("return", None)
    return tuple(name for name, hint in dict_hints.items() if _is_array_like(hint))


def _separate_predictions(dict_values: dict[str, object]) -> dict[str, object]:
    """Reverse predictions that equal the observations: a perfect fit has no log-likelihood.

    Parameters
    ----------
    dict_values : dict[str, object]
        Value of each array parameter.

    Returns
    -------
    dict[str, object]
        The same values, with ``array_y_predicted`` reversed if it is the ``array_y`` object.
    """
    return dict_values | {
        name: value[::-1]
        for name, value in dict_values.items()
        if name == "array_y_predicted" and value is dict_values.get("array_y")
    }


def _public_functions() -> list[Callable[..., object]]:
    """Return every public function of the package.

    Returns
    -------
    list[Callable[..., object]]
        Functions defined in a public module, under a public name.
    """
    list_names = [
        info.name
        for info in pkgutil.walk_packages(puremaths.__path__, "puremaths.")
        if "._" not in info.name
    ]
    return [
        func
        for str_module in list_names
        for str_name, func in inspect.getmembers(
            importlib.import_module(str_module), inspect.isfunction
        )
        if func.__module__ == str_module and not str_name.startswith("_")
    ]


LIST_PUBLIC = _public_functions()
LIST_FUNCTIONS = [func for func in LIST_PUBLIC if _array_parameters(func)]
LIST_PARAMETERS = [(func, name) for func in LIST_FUNCTIONS for name in _array_parameters(func)]


DICT_CALLBACKS = {
    "func": lambda v: (v - 1.0) * (v - 4.0),
    "fn_function": lambda v: np.sum((v - 1.0) ** 2),
}


def _call(func: Callable[..., object], *, dict_values: dict[str, object]) -> object:
    """Call ``func`` with ``dict_values`` and the scalar arguments it requires.

    Parameters
    ----------
    func : Callable[..., object]
        Function under test.
    dict_values : dict[str, object]
        Value of each array parameter.

    Returns
    -------
    object
        What ``func`` returns.
    """
    cls_signature = inspect.signature(func)
    dict_all = {
        name: value
        for name, value in (DICT_SCALAR_ARGUMENTS | DICT_CALLBACKS).items()
        if name in cls_signature.parameters
    } | _separate_predictions(dict_values)
    str_first = next(iter(cls_signature.parameters))
    cls_result = func(dict_all.pop(str_first), **dict_all)
    return getattr(cls_result, "root", getattr(cls_result, "minimum", cls_result))


def _samples(func: Callable[..., object], *, str_container: str) -> dict[str, object]:
    """Return a valid value of one container kind for each array parameter of ``func``.

    Parameters
    ----------
    func : Callable[..., object]
        Function under test.
    str_container : str
        ``tuple``, ``list``, ``range`` or ``array``.

    Returns
    -------
    dict[str, object]
        Value of each array parameter.
    """
    dict_default = dict.fromkeys(SET_MATRIX_PARAMETERS, "matrix")
    return {
        name: DICT_SAMPLES[
            DICT_SHAPE_OVERRIDES.get((func.__name__, name), dict_default.get(name, "vector"))
        ][str_container]
        for name in _array_parameters(func)
    }


def _result(func: Callable[..., object], *, str_container: str) -> list[object]:
    """Return the result of ``func`` for one kind of container, as nested lists.

    Parameters
    ----------
    func : Callable[..., object]
        Function under test.
    str_container : str
        ``tuple``, ``list``, ``range`` or ``array``.

    Returns
    -------
    list[object]
        The result, comparable with ``==``.
    """
    dict_values = _samples(func, str_container=str_container)
    return np.asarray(_call(func, dict_values=dict_values)).tolist()


def test_discovery_finds_the_public_array_functions() -> None:
    """The parametrized tests below cannot pass by finding nothing."""
    assert len(LIST_FUNCTIONS) >= 16


@pytest.mark.parametrize("str_container", ["tuple", "list", "range"])
@pytest.mark.parametrize("func", LIST_FUNCTIONS)
def test_public_function_container_matches_array(
    *, func: Callable[..., object], str_container: str
) -> None:
    """A tuple, list or range gives the result of the equivalent array.

    Parameters
    ----------
    func : Callable[..., object]
        Function under test.
    str_container : str
        Kind of container passed.
    """
    assert _result(func, str_container=str_container) == _result(func, str_container="array")


@pytest.mark.parametrize("cls_container", [dict.fromkeys, set])
@pytest.mark.parametrize(("func", "str_parameter"), LIST_PARAMETERS)
def test_public_function_unordered_input_raises_type_error(
    *, func: Callable[..., object], str_parameter: str, cls_container: Callable[..., object]
) -> None:
    """``dict`` and ``set`` have no element order, so every array parameter refuses them.

    Parameters
    ----------
    func : Callable[..., object]
        Function under test.
    str_parameter : str
        Parameter given the unordered value.
    cls_container : Callable[..., object]
        Builder of the ``dict`` or ``set``.
    """
    dict_values = _samples(func, str_container="array")
    dict_values[str_parameter] = cls_container(LIST_VECTOR)
    with pytest.raises(TypeError, match="not accepted as an array input"):
        _call(func, dict_values=dict_values)


@pytest.mark.parametrize(
    "value", [np.array(LIST_VECTOR, dtype=np.complex128), list(map(np.complex128, LIST_VECTOR))]
)
@pytest.mark.parametrize(("func", "str_parameter"), LIST_PARAMETERS)
def test_public_function_complex_input_raises_type_error(
    *, func: Callable[..., object], str_parameter: str, value: object
) -> None:
    """A complex input is refused by every array parameter.

    Parameters
    ----------
    func : Callable[..., object]
        Function under test.
    str_parameter : str
        Parameter given the complex value.
    value : object
        Complex array or list.
    """
    dict_values = _samples(func, str_container="array")
    dict_values[str_parameter] = value
    with pytest.raises(TypeError, match="complex values are not accepted"):
        _call(func, dict_values=dict_values)


ARRAY_DATA = np.arange(1.0, 201.0)
DICT_ARGUMENTS = {
    "arr_x": ARRAY_DATA,
    "arr_y": ARRAY_DATA**2,
    "arr_x_new": ARRAY_DATA,
    "int_derivative": 1,
    "float_slope_start": 1.0,
    "float_slope_end": 1.0,
    "func": math.exp,
    "array_input": ARRAY_DATA,
    "array_x": ARRAY_DATA,
    "array_y": ARRAY_DATA**2,
    "array_data": np.column_stack([ARRAY_DATA, ARRAY_DATA**2]),
    "array_returns": ARRAY_DATA / 1000,
    "float_log_likelihood": -12.5,
    "int_parameters": 3,
    "int_observations": 50,
    "x": 0.5,
    "h": 1e-3,
    "float_q": 0.5,
    "float_decay": 0.94,
    "int_ddof": 1,
    "int_type": 7,
    "levels": 3,
    "derivative": 1,
    "error_order": 2,
    "bool_fisher": True,
    "arr_input": ARRAY_DATA,
    "arr_left": ARRAY_DATA,
    "arr_right": ARRAY_DATA**2,
    "arr_matrix": np.array([[1.0, 2.0], [4.0, 3.0]]),
    "float_scalar": 2.5,
    "float_order": 2.0,
    "float_tolerance": 0.5,
    "int_exponent": 3,
    "int_size": 3,
    "array_x0": np.array([3.0, -2.0]),
    "array_matrix": np.array([[2.0, 0.0], [0.0, 4.0]]),
    "array_linear": np.array([-2.0, -4.0]),
}
DICT_CASTS = {float: (np.float64, np.float32), int: (np.int64, np.int8), bool: (np.bool_,)}
DICT_INTEGRAL = {
    "x": 2,
    "h": 1,
    "float_q": 1,
    "float_scalar": 2,
    "float_order": 2,
    "float_tolerance": 1,
}
LIST_SCALARS = [
    (name, cls_cast(value))
    for name, value in DICT_ARGUMENTS.items()
    for cls_cast in DICT_CASTS.get(type(value), ())
] + [
    (name, cls_cast(value))
    for name, value in DICT_INTEGRAL.items()
    for cls_cast in DICT_CASTS[int]
]
LIST_SCALAR_CASES = [
    (func, name, value)
    for func in LIST_PUBLIC
    for name, value in LIST_SCALARS
    if name in inspect.signature(func).parameters
]


def _scalar_result(func: Callable[..., object], *, str_name: str, value: object) -> list[object]:
    """Return the result of ``func`` with one scalar argument replaced.

    Parameters
    ----------
    func : Callable[..., object]
        Function under test.
    str_name : str
        Parameter replaced.
    value : object
        Its value.

    Returns
    -------
    list[object]
        The result, comparable with ``==``.
    """
    dict_values = {
        name: argument
        for name, argument in DICT_ARGUMENTS.items()
        if name in inspect.signature(func).parameters
    } | {str_name: value}
    return np.asarray(_call(func, dict_values=dict_values)).tolist()


def test_scalar_cases_cover_the_public_functions() -> None:
    """The parametrized test below cannot pass by finding nothing."""
    assert len(LIST_SCALAR_CASES) >= 69


@pytest.mark.parametrize(("func", "str_name", "value"), LIST_SCALAR_CASES)
def test_public_function_numpy_scalar_matches_python_scalar(
    *, func: Callable[..., object], str_name: str, value: np.generic
) -> None:
    """A NumPy scalar gives the result of the same value as a Python scalar.

    Parameters
    ----------
    func : Callable[..., object]
        Function under test.
    str_name : str
        Scalar parameter.
    value : np.generic
        NumPy scalar passed to it.
    """
    assert _scalar_result(func, str_name=str_name, value=value) == _scalar_result(
        func, str_name=str_name, value=value.item()
    )
