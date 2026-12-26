"""Least squares against scikit-learn, exact fractions and normal-equation covariances."""

from fractions import Fraction

import numpy as np
import pytest
from sklearn import linear_model

from puremaths.regression import LinearRegression


INT_CASES = 200
LIST_X = [1, 2, 3, 4, 5]
LIST_Y = [2, 4, 5, 4, 5]


def _generated_case(cls_generator: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return a design with columns of unrelated magnitude and offset, and observations."""
    int_n = int(cls_generator.integers(8, 40))
    int_p = int(cls_generator.integers(1, 6))
    array_x = cls_generator.normal(size=(int_n, int_p)) * 10.0 ** cls_generator.uniform(
        -6, 6, int_p
    )
    array_x += cls_generator.uniform(-3, 3, int_p) * 10.0 ** cls_generator.uniform(-6, 6, int_p)
    return array_x, array_x @ cls_generator.normal(size=int_p) + cls_generator.normal(size=int_n)


def _covariance_errors(array_x: np.ndarray, *, array_y: np.ndarray) -> np.ndarray:
    """Return the standard errors from ``s**2 (X'X)**-1``, safe on well-conditioned data."""
    array_design = np.column_stack([np.ones(len(array_y)), array_x])
    array_inverse = np.linalg.inv(array_design.T @ array_design)
    array_residuals = array_y - array_design @ (array_inverse @ array_design.T @ array_y)
    float_variance = (array_residuals**2).sum() / (len(array_y) - array_design.shape[1])
    return np.sqrt(float_variance * np.diag(array_inverse))


def test_linear_regression_exact_line_is_recovered_exactly() -> None:
    """Observations on ``2 + 3 x`` give those coefficients to the last bit."""
    cls_model = LinearRegression().fit([1, 2, 3, 4], array_y=[5, 8, 11, 14])
    assert cls_model.result.arr_coefficients.tolist() == [2.0, 3.0]


@pytest.mark.parametrize(
    ("str_field", "list_expected"),
    [
        ("arr_coefficients", [Fraction(11, 5), Fraction(3, 5)]),
        ("arr_residuals", [Fraction(k, 5) for k in (-4, 3, 5, -3, -1)]),
    ],
)
def test_linear_regression_small_case_matches_exact_fractions(
    *, str_field: str, list_expected: list[Fraction]
) -> None:
    """Coefficients and residuals of a five-point fit equal their rational values.

    Parameters
    ----------
    str_field : str
        Field of the result.
    list_expected : list[Fraction]
        Its exact value.
    """
    cls_result = LinearRegression().fit(LIST_X, array_y=LIST_Y).result
    assert getattr(cls_result, str_field) == pytest.approx(
        [float(value) for value in list_expected], rel=1e-14, abs=0.0
    )


def test_linear_regression_small_case_matches_exact_standard_errors() -> None:
    """The squared standard errors are 22/25 and 2/25."""
    cls_result = LinearRegression().fit(LIST_X, array_y=LIST_Y).result
    assert cls_result.arr_standard_errors**2 == pytest.approx(
        [22 / 25, 2 / 25], rel=1e-14, abs=0.0
    )


def test_linear_regression_small_case_reports_r_squared_and_degrees_of_freedom() -> None:
    """``R**2`` is 3/5 with three degrees of freedom."""
    cls_result = LinearRegression().fit(LIST_X, array_y=LIST_Y).result
    assert (cls_result.float_r_squared, cls_result.int_degrees_of_freedom) == (
        pytest.approx(0.6, rel=1e-14),
        3,
    )


@pytest.mark.parametrize("bool_intercept", [True, False])
def test_linear_regression_generated_input_matches_oracle(*, bool_intercept: bool) -> None:
    """Every generated design is fitted, and predicts as scikit-learn does.

    Parameters
    ----------
    bool_intercept : bool
        Whether a constant term is fitted.
    """
    cls_generator = np.random.default_rng(seed=30)
    list_cases = [_generated_case(cls_generator) for _ in range(INT_CASES)]
    list_gap = [
        np.abs(
            LinearRegression(bool_intercept=bool_intercept)
            .fit(array_x, array_y=array_y)
            .predict(array_x)
            - linear_model.LinearRegression(fit_intercept=bool_intercept, tol=1e-15)
            .fit(array_x, array_y)
            .predict(array_x)
        ).max()
        / np.abs(array_y).max()
        for array_x, array_y in list_cases
    ]
    assert max(list_gap) < 1e-8


def test_linear_regression_standard_errors_match_the_covariance_formula() -> None:
    """Three features: the errors equal the diagonal of ``s**2 (X'X)**-1``."""
    cls_generator = np.random.default_rng(seed=31)
    array_x = cls_generator.normal(size=(25, 3))
    array_y = array_x.sum(axis=1) + cls_generator.normal(size=25)
    cls_result = LinearRegression().fit(array_x, array_y=array_y).result
    assert cls_result.arr_standard_errors == pytest.approx(
        _covariance_errors(array_x, array_y=array_y), rel=1e-12, abs=0.0
    )


@pytest.mark.parametrize(
    "tuple_scales",
    [(1e-200, 1e200), (1e-150, 1.0), (1e100, 1e-100)],
    ids=["both-ends", "tiny", "mixed"],
)
def test_linear_regression_badly_scaled_columns_keep_relative_accuracy(
    *, tuple_scales: tuple[float, float]
) -> None:
    """Coefficients of columns far apart in magnitude are each right to 1e-12.

    Parameters
    ----------
    tuple_scales : tuple[float, float]
        Magnitude of each column.
    """
    array_x = np.random.default_rng(seed=32).normal(size=(12, 2)) * tuple_scales
    array_true = np.array([1.0 / tuple_scales[0], 2.0 / tuple_scales[1]])
    array_y = 5.0 + (array_x * array_true).sum(axis=1)
    cls_result = LinearRegression().fit(array_x, array_y=array_y).result
    assert cls_result.arr_coefficients == pytest.approx([5.0, *array_true], rel=1e-12, abs=0.0)


def test_linear_regression_large_offset_keeps_the_slope() -> None:
    """A feature near 1e12 with unit spread loses nothing to the offset."""
    array_x = 1e12 + np.arange(6.0)
    cls_model = LinearRegression().fit(array_x, array_y=3.0 * np.arange(6.0) + 1.0)
    assert cls_model.result.arr_coefficients[1] == pytest.approx(3.0, rel=1e-14, abs=0.0)


@pytest.mark.parametrize(
    "array_x",
    [
        np.full(10, 1e9),
        np.column_stack([np.arange(10.0), 2.0 * np.arange(10.0)]),
        np.column_stack([np.arange(10.0), np.arange(10.0) + 1e9]),
        np.column_stack([np.arange(10.0), np.arange(10.0) / 3.0]),
        np.column_stack([np.arange(10.0), np.arange(10.0) ** 2, np.arange(10.0) * 11]),
        np.column_stack([np.arange(10.0), np.zeros(10)]),
    ],
    ids=["constant", "multiple", "offset-copy", "rounded-multiple", "three", "zero"],
)
def test_linear_regression_rank_deficient_design_is_refused(*, array_x: np.ndarray) -> None:
    """A dependent column is never fitted silently.

    Parameters
    ----------
    array_x : np.ndarray
        A design without full column rank.
    """
    with pytest.raises(ValueError, match="rank-deficient"):
        LinearRegression().fit(array_x, array_y=np.arange(10.0))


def test_linear_regression_without_degrees_of_freedom_has_no_standard_errors() -> None:
    """Two points and two parameters leave nothing to estimate the variance from."""
    cls_result = LinearRegression().fit([1, 2], array_y=[3, 7]).result
    assert (cls_result.arr_standard_errors, cls_result.int_degrees_of_freedom) == (None, 0)


def test_linear_regression_constant_observations_have_no_r_squared() -> None:
    """``R**2`` is undefined when the observations do not vary."""
    assert LinearRegression().fit(LIST_X, array_y=[4] * 5).result.float_r_squared is None


@pytest.mark.parametrize(
    ("array_x", "array_y", "str_message"),
    [
        ([[1.0, 2.0]], [1.0], "no more parameters than rows"),
        ([1.0, 2.0], [1.0, 2.0, 3.0], "one observation per row"),
        ([1.0, float("nan")], [1.0, 2.0], "finite"),
        ([], [1.0], "non-empty"),
        ([[[1.0]]], [1.0], "1-D or 2-D"),
    ],
    ids=["underdetermined", "lengths", "nan", "empty", "three-dimensional"],
)
def test_linear_regression_invalid_input_is_refused(
    *, array_x: list, array_y: list, str_message: str
) -> None:
    """A malformed problem raises ``ValueError``.

    Parameters
    ----------
    array_x : list
        Features.
    array_y : list
        Observations.
    str_message : str
        Part of the message.
    """
    with pytest.raises(ValueError, match=str_message):
        LinearRegression().fit(array_x, array_y=array_y)


def test_linear_regression_unrepresentable_coefficient_is_refused() -> None:
    """A slope of 1e600 cannot be reported."""
    with pytest.raises(ArithmeticError, match="not representable"):
        LinearRegression().fit([1e-300, 2e-300, 3e-300], array_y=[1e300, 2e300, 3e300])


@pytest.mark.parametrize("str_member", ["result", "predict"])
def test_linear_regression_unfitted_model_is_refused(*, str_member: str) -> None:
    """Reading or predicting before ``fit`` raises.

    Parameters
    ----------
    str_member : str
        The member used.
    """
    with pytest.raises(RuntimeError, match="call fit"):
        getattr(LinearRegression(), str_member)([1.0])


def test_linear_regression_predict_refuses_another_width() -> None:
    """Features must have the fitted number of columns."""
    cls_model = LinearRegression().fit(LIST_X, array_y=LIST_Y)
    with pytest.raises(ValueError, match="features per row"):
        cls_model.predict([[1.0, 2.0]])


def test_linear_regression_predict_overflow_is_refused() -> None:
    """A prediction beyond ``float64`` raises instead of returning infinity."""
    cls_model = LinearRegression().fit(LIST_X, array_y=[10, 20, 30, 40, 50])
    with pytest.raises(ArithmeticError, match="not representable"):
        cls_model.predict([1e308])


def test_linear_regression_exact_fit_of_tiny_observations_is_returned() -> None:
    """Rounding noise below the normal range in the residuals is not a reason to refuse."""
    array_x = np.arange(1.0, 7.0)
    cls_model = LinearRegression().fit(array_x, array_y=1e-300 * (2.0 * array_x + 1.0))
    assert cls_model.result.arr_coefficients == pytest.approx([1e-300, 2e-300], rel=1e-12, abs=0.0)


def test_linear_regression_subnormal_standard_error_is_returned() -> None:
    """A slope near ``1e-307`` has a subnormal, non-zero standard error."""
    array_x = np.arange(1.0, 7.0)
    cls_result = LinearRegression().fit(1e307 * array_x, array_y=[2, 4, 6, 8, 10, 12.1]).result
    assert cls_result.arr_standard_errors[1] > 0.0


@pytest.mark.parametrize(
    ("array_x", "str_message"),
    [({1.0, 2.0, 3.0}, "not accepted"), ([1j, 2.0, 3.0], "complex values")],
    ids=["set", "complex"],
)
def test_linear_regression_fit_refuses_unordered_and_complex_input(
    *, array_x: object, str_message: str
) -> None:
    """``fit`` refuses what every array parameter of the package refuses.

    Parameters
    ----------
    array_x : object
        The rejected features.
    str_message : str
        Part of the message.
    """
    with pytest.raises(TypeError, match=str_message):
        LinearRegression().fit(array_x, array_y=[1.0, 2.0, 3.0])


def test_linear_regression_fit_accepts_a_tuple_of_mixed_numbers() -> None:
    """A tuple of integers and floats is a valid feature column."""
    cls_model = LinearRegression().fit((1, 2.0, 3), array_y=(2, 4.0, 6))
    assert cls_model.result.arr_coefficients == pytest.approx([0.0, 2.0], abs=1e-14)
