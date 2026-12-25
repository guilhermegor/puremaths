"""Polynomial least squares against scikit-learn and exactly known coefficients."""

import numpy as np
import pytest
from sklearn import linear_model

from puremaths.regression import LinearRegression, PolynomialRegression


INT_CASES = 100


def _generated_case(cls_generator: np.random.Generator) -> tuple[int, np.ndarray, np.ndarray]:
    """Return a degree, points near zero and noisy observations."""
    int_degree = int(cls_generator.integers(1, 6))
    array_x = cls_generator.uniform(-2, 2, int(cls_generator.integers(12, 40)))
    array_y = np.sin(array_x) + 0.1 * cls_generator.normal(size=array_x.size)
    return int_degree, array_x, array_y


@pytest.mark.parametrize("int_degree", [1, 3, 10])
def test_polynomial_regression_wide_range_recovers_the_coefficients(*, int_degree: int) -> None:
    """On ``[0, 1e6]`` every coefficient is right to 1e-8, degree 10 included.

    Parameters
    ----------
    int_degree : int
        Degree of the polynomial.
    """
    array_x = np.linspace(0, 1e6, 50)
    array_true = (1.0 + np.random.default_rng(seed=33).random(int_degree + 1)) / 1e6 ** np.arange(
        int_degree + 1
    )
    array_y = (array_x[:, None] ** np.arange(int_degree + 1) * array_true).sum(axis=1)
    cls_model = PolynomialRegression(int_degree=int_degree).fit(array_x, array_y=array_y)
    assert cls_model.result.arr_coefficients == pytest.approx(array_true, rel=1e-8, abs=0.0)


def test_polynomial_regression_generated_input_matches_oracle() -> None:
    """Every generated case is fitted and predicts as scikit-learn does on the powers."""
    cls_generator = np.random.default_rng(seed=34)
    list_cases = [_generated_case(cls_generator) for _ in range(INT_CASES)]
    list_gap = [
        np.abs(
            PolynomialRegression(int_degree=int_degree)
            .fit(array_x, array_y=array_y)
            .predict(array_x)
            - linear_model.LinearRegression(tol=1e-15)
            .fit(array_x[:, None] ** np.arange(1, int_degree + 1), array_y)
            .predict(array_x[:, None] ** np.arange(1, int_degree + 1))
        ).max()
        for int_degree, array_x, array_y in list_cases
    ]
    assert max(list_gap) < 1e-9


@pytest.mark.parametrize("str_field", ["arr_coefficients", "arr_standard_errors"])
def test_polynomial_regression_matches_linear_regression_on_the_powers(*, str_field: str) -> None:
    """The change of basis gives the parameters of the direct fit on ``x`` and ``x**2``.

    Parameters
    ----------
    str_field : str
        Field of the result.
    """
    array_x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 7.0])
    array_y = np.array([2.0, 3.0, 7.0, 13.0, 20.0, 45.0])
    cls_direct = LinearRegression().fit(np.column_stack([array_x, array_x**2]), array_y=array_y)
    cls_model = PolynomialRegression(int_degree=2).fit(array_x, array_y=array_y)
    assert getattr(cls_model.result, str_field) == pytest.approx(
        getattr(cls_direct.result, str_field), rel=1e-11, abs=0.0
    )


def test_polynomial_regression_offset_beyond_the_raw_basis_is_refused() -> None:
    """Coefficients of ``x`` near 1e9 cannot carry a quadratic, so none are returned."""
    with pytest.raises(ValueError, match="lose too many digits"):
        PolynomialRegression(int_degree=2).fit(
            [1e9, 1e9 + 1, 1e9 + 2, 1e9 + 3], array_y=[0, 1, 4, 9]
        )


def test_polynomial_regression_offset_of_the_observations_is_accepted() -> None:
    """A large constant in ``y`` alone is not a reason to refuse."""
    cls_model = PolynomialRegression(int_degree=1).fit(
        [0, 1, 2], array_y=[1e16, 1e16 + 4, 1e16 + 8]
    )
    assert cls_model.result.arr_coefficients.tolist() == [1e16, 4.0]


def test_polynomial_regression_too_few_distinct_points_is_refused() -> None:
    """Three parameters need three distinct values."""
    with pytest.raises(ValueError, match="distinct values"):
        PolynomialRegression(int_degree=2).fit([1, 1, 2, 2], array_y=[1, 2, 3, 4])


def test_polynomial_regression_degree_below_one_is_refused() -> None:
    """A constant is not offered as a polynomial model."""
    with pytest.raises(ValueError, match="at least 1"):
        PolynomialRegression(int_degree=0)


def test_polynomial_regression_predict_extrapolates_the_polynomial() -> None:
    """An exact quadratic predicts its own values outside the training range."""
    cls_model = PolynomialRegression(int_degree=2).fit([0, 1, 2, 3], array_y=[1, 2, 5, 10])
    assert cls_model.predict([-1, 10]) == pytest.approx([2.0, 101.0], rel=1e-14)


def test_polynomial_regression_predict_overflow_is_refused() -> None:
    """A value beyond ``float64`` raises."""
    cls_model = PolynomialRegression(int_degree=2).fit([0, 1, 2, 3], array_y=[1, 2, 5, 10])
    with pytest.raises(ArithmeticError, match="not representable"):
        cls_model.predict([1e200])


def test_polynomial_regression_unfitted_model_is_refused() -> None:
    """Predicting before ``fit`` raises."""
    with pytest.raises(RuntimeError, match="call fit"):
        PolynomialRegression(int_degree=2).predict([1.0])
