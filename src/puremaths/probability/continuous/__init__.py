"""Continuous laws: uniform, Student t, chi-squared and F."""

from puremaths.probability.continuous.chi_squared import ChiSquared
from puremaths.probability.continuous.f_distribution import FDistribution
from puremaths.probability.continuous.student_t import StudentT
from puremaths.probability.continuous.uniform import Uniform


__all__ = [
    "ChiSquared",
    "FDistribution",
    "StudentT",
    "Uniform",
]
