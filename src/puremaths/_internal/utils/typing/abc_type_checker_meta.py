"""Metaclass that checks a class's public methods and keeps ``ABC`` abstract-method support."""

from abc import ABCMeta

from puremaths._internal.utils.typing.type_checker_meta import TypeChecker


class ABCTypeCheckerMeta(TypeChecker, ABCMeta):
    """``TypeChecker`` composed with ``ABCMeta``, for abstract base classes."""
