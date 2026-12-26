"""Least-squares regression: linear and polynomial models."""

from puremaths.regression._least_squares import RegressionResult
from puremaths.regression.linear_regression import LinearRegression
from puremaths.regression.polynomial_regression import PolynomialRegression


__all__ = [
    "LinearRegression",
    "PolynomialRegression",
    "RegressionResult",
]
