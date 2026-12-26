"""Fit a quadratic and predict outside the data."""

from puremaths.regression import PolynomialRegression


cls_model = PolynomialRegression(int_degree=2).fit([0, 1, 2, 3], array_y=[1, 2, 5, 10])

assert [round(float(value), 6) for value in cls_model.result.arr_coefficients] == [1.0, 0.0, 1.0]
assert round(float(cls_model.predict([10])[0]), 6) == 101.0

float_tiny = 2.0**-1000
cls_model = PolynomialRegression(int_degree=2).fit([-1, 0, 1], array_y=[float_tiny, 0, float_tiny])

assert round(float(cls_model.predict([2.0**600])[0]) / 2.0**200, 9) == 1.0
