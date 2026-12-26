"""Rank decisions, offsets and the ends of the float range, plus an exact rational oracle."""

import numpy as np
import pytest

from puremaths.regression import LinearRegression, PolynomialRegression


def test_linear_regression_offset_column_does_not_condemn_its_neighbours() -> None:
    """A large offset in one column leaves the tolerance of two correlated clean ones alone."""
    cls_generator = np.random.default_rng(seed=35)
    array_offset = 1e12 + cls_generator.normal(size=1000)
    array_t = cls_generator.normal(size=1000)
    array_near = array_t + 1e-3 * cls_generator.normal(size=1000)
    array_x = np.column_stack([array_offset, array_t, array_near])
    cls_result = LinearRegression().fit(array_x, array_y=array_t + array_near).result
    assert cls_result.arr_coefficients[2:] == pytest.approx([1.0, 1.0], rel=1e-9)


@pytest.mark.parametrize(
    "list_x",
    [[0.1 + 0.2, 0.3, 0.3, 0.3], [1e16, 1e16, 1e16, 1e16 + 2]],
    ids=["one-ulp", "one-ulp-large"],
)
def test_linear_regression_column_constant_to_rounding_is_refused(*, list_x: list[float]) -> None:
    """A column whose whole spread is its rounding is constant.

    Parameters
    ----------
    list_x : list[float]
        Values differing in the last bit only.
    """
    with pytest.raises(ValueError, match="rank-deficient"):
        LinearRegression().fit(list_x, array_y=[1, 2, 3, 4])


@pytest.mark.parametrize("list_y", [[0.0, 1.0, 3.0], [1e15, 1e15 + 1, 1e15 + 3]])
def test_linear_regression_predict_agrees_with_residuals_on_offset_data(
    *, list_y: list[float]
) -> None:
    """``predict`` at the training points is ``y - residuals``, however large the offset.

    Parameters
    ----------
    list_y : list[float]
        Observations.
    """
    array_x = 1e15 + np.array([0.0, 1.0, 3.0])
    cls_model = LinearRegression().fit(array_x, array_y=list_y)
    array_fitted = np.array(list_y) - cls_model.result.arr_residuals
    assert cls_model.predict(array_x) == pytest.approx(array_fitted, rel=1e-15, abs=1e-12)


def test_linear_regression_rounding_noise_coefficient_does_not_abort_the_fit() -> None:
    """A null coefficient that lands below the normal range leaves the other one right."""
    array_u = np.arange(6.0)
    array_x = np.column_stack([array_u, [1.0, -1.0, -1.0, 1.0, 0.0, 0.0]])
    cls_result = LinearRegression().fit(array_x, array_y=1e-300 * array_u).result
    assert cls_result.arr_coefficients[1:] == pytest.approx([1e-300, 0.0], rel=1e-12, abs=1e-310)


@pytest.mark.filterwarnings("error")
def test_linear_regression_residual_overflow_raises_without_a_warning() -> None:
    """A residual beyond ``float64`` is an ``ArithmeticError`` and nothing else.

    The large features keep the coefficient and its standard error representable, so only the
    residual check can refuse this fit.
    """
    cls_model = LinearRegression(bool_intercept=False)
    with pytest.raises(ArithmeticError, match="not representable"):
        cls_model.fit([1e10, 1e10, 1e10], array_y=[1.7e308, -1.7e308, 1.7e308])


def test_linear_regression_predict_ignores_edits_to_the_result() -> None:
    """``predict`` keeps its own slopes, whatever the caller does to the result."""
    cls_model = LinearRegression().fit([0, 1, 2], array_y=[1, 3, 5])
    cls_model.result.arr_coefficients[1] = 99.0
    assert cls_model.predict([3]) == pytest.approx([7.0])


@pytest.mark.parametrize(
    ("str_field", "list_expected"),
    [
        ("arr_coefficients", [82 / 13, -1471 / 286, 467 / 286]),
        (
            "arr_standard_errors",
            np.sqrt([117124 / 20449, 109114 / 61347, 1246 / 61347]).tolist(),
        ),
    ],
)
def test_polynomial_regression_matches_exact_rational_least_squares(
    *, str_field: str, list_expected: list[float]
) -> None:
    """Coefficients and standard errors equal those of exact rational arithmetic.

    Parameters
    ----------
    str_field : str
        Field of the result.
    list_expected : list[float]
        Value computed with ``fractions.Fraction`` from the normal equations.
    """
    cls_model = PolynomialRegression(int_degree=2).fit([1, 2, 3, 5, 8], array_y=[2, 3, 7, 20, 70])
    assert getattr(cls_model.result, str_field) == pytest.approx(list_expected, rel=1e-12)


def test_linear_regression_standard_error_survives_tiny_residuals() -> None:
    """Residuals of ``2**-600`` square to zero, and the standard error is still 1."""
    float_u = 2.0**-600
    cls_model = LinearRegression(bool_intercept=False)
    cls_model.fit([float_u, 0, 0], array_y=[1, float_u, -float_u])
    assert cls_model.result.arr_standard_errors == pytest.approx([1.0], rel=1e-15)


@pytest.mark.parametrize("list_x", [[-1, 1, 1, 1, 1], None], ids=["small-x", "large-x"])
def test_linear_regression_mean_offset_beyond_float64_still_fits(
    *, list_x: list[float] | None
) -> None:
    """The mean lies ``1.6 a`` from the first value, past ``float64``, and ``y`` is exact.

    Parameters
    ----------
    list_x : list[float] | None
        Features; ``None`` uses the observations themselves.
    """
    float_a = 3.0 * 2.0**1022
    array_y = np.array([-float_a, float_a, float_a, float_a, float_a])
    array_x = array_y if list_x is None else np.array(list_x)
    cls_model = LinearRegression().fit(array_x, array_y=array_y)
    assert cls_model.predict(array_x) == pytest.approx(array_y, rel=1e-15)


def test_linear_regression_intercept_far_from_the_data_has_float_spacing() -> None:
    """An intercept of ``-3e12`` is known to the spacing of ``float64`` there, 4.9e-4."""
    array_x = 1e12 + np.arange(4.0)
    cls_model = LinearRegression().fit(array_x, array_y=[0, 3, 6, 9])
    assert cls_model.result.arr_coefficients[0] == pytest.approx(-3e12, abs=4.9e-4, rel=0)


def test_linear_regression_predict_survives_an_overflowing_difference() -> None:
    """``a - (-a)`` exceeds ``float64`` and the prediction is 1."""
    float_a = 2.0**1023
    array_x = [-float_a, 0.0, float_a]
    cls_model = LinearRegression().fit(array_x, array_y=[-1, 0, 1])
    assert cls_model.predict(array_x) == pytest.approx([-1.0, 0.0, 1.0], abs=1e-15)


def test_polynomial_regression_predict_survives_an_overflowing_power() -> None:
    """``(2**600)**2`` exceeds ``float64`` and ``2**-1000`` times it does not."""
    float_u = 2.0**-1000
    cls_model = PolynomialRegression(int_degree=2).fit([-1, 0, 1], array_y=[float_u, 0, float_u])
    assert cls_model.predict([2.0**600]) == pytest.approx([2.0**200], rel=1e-12)


@pytest.mark.filterwarnings("error")
def test_polynomial_regression_predict_beyond_float64_raises() -> None:
    """A value that really overflows stays an ``ArithmeticError``."""
    cls_model = PolynomialRegression(int_degree=2).fit([-1, 0, 1], array_y=[1, 0, 1])
    with pytest.raises(ArithmeticError, match="not representable"):
        cls_model.predict([2.0**600])


@pytest.mark.filterwarnings("error")
def test_linear_regression_predict_beyond_float64_raises() -> None:
    """A value that really overflows stays an ``ArithmeticError``."""
    cls_model = LinearRegression().fit([0, 1, 2], array_y=[0, 4, 8])
    with pytest.raises(ArithmeticError, match="not representable"):
        cls_model.predict([1e308])
