"""Every public function that takes ``ArrayLike`` accepts the same containers."""

from collections.abc import Callable
import importlib
import inspect
import pkgutil
from typing import get_args, get_type_hints

import numpy as np
from numpy.typing import ArrayLike
import pytest

import puremaths


SET_MATRIX_PARAMETERS = {"array_data"}
DICT_SCALAR_ARGUMENTS = {"float_q": 0.5}
LIST_VECTOR = [1, 2, 3, 4, 5]
LIST_ROWS = [range(1, 4), range(2, 8, 2), range(9, 6, -1), range(1, 10, 4)]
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
    """
    tuple_args = get_args(hint)
    list_missing = [member for member in get_args(ArrayLike) if member not in tuple_args]
    bool_flattened = bool(get_args(ArrayLike)) and not list_missing
    return hint == ArrayLike or ArrayLike in tuple_args or bool_flattened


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


def _public_functions() -> list[Callable[..., object]]:
    """Return every public function of the package that takes an array.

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
        if func.__module__ == str_module
        and not str_name.startswith("_")
        and _array_parameters(func)
    ]


LIST_FUNCTIONS = _public_functions()
LIST_PARAMETERS = [(func, name) for func in LIST_FUNCTIONS for name in _array_parameters(func)]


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
        for name, value in DICT_SCALAR_ARGUMENTS.items()
        if name in cls_signature.parameters
    } | dict_values
    str_first = next(iter(cls_signature.parameters))
    return func(dict_all.pop(str_first), **dict_all)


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
    dict_kinds = {
        False: DICT_VECTORS | {"array": np.array(LIST_VECTOR)},
        True: DICT_MATRICES | {"array": np.array([list(row) for row in LIST_ROWS])},
    }
    dict_values = {
        name: dict_kinds[name in SET_MATRIX_PARAMETERS][str_container]
        for name in _array_parameters(func)
    }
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
    dict_values = dict.fromkeys(_array_parameters(func), LIST_VECTOR)
    dict_values[str_parameter] = cls_container(LIST_VECTOR)
    with pytest.raises(TypeError, match="not accepted as an array input"):
        _call(func, dict_values=dict_values)
