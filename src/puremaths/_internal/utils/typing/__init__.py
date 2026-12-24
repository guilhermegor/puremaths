"""Dependency-free runtime type checking."""

from puremaths._internal.utils.typing.abc_type_checker_meta import ABCTypeCheckerMeta
from puremaths._internal.utils.typing.type_checker import type_checker
from puremaths._internal.utils.typing.type_checker_meta import TypeChecker


__all__ = [
    "ABCTypeCheckerMeta",
    "type_checker",
    "TypeChecker",
]
