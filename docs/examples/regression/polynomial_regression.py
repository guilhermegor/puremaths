"""Fit a quadratic and predict outside the data."""

from puremaths.regression import PolynomialRegression


cls_model = PolynomialRegression(int_degree=2).fit([0, 1, 2, 3], array_y=[1, 2, 5, 10])

assert [round(float(value), 6) for value in cls_model.result.arr_coefficients] == [1.0, 0.0, 1.0]
assert round(float(cls_model.predict([10])[0]), 6) == 101.0
