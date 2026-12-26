"""Fit a line and read the coefficients, their errors and R squared."""

import math

from puremaths.regression import LinearRegression


cls_model = LinearRegression().fit([1, 2, 3, 4, 5], array_y=[2, 4, 5, 4, 5])
cls_result = cls_model.result

assert [round(float(value), 6) for value in cls_result.arr_coefficients] == [2.2, 0.6]
assert [round(float(value), 6) for value in cls_result.arr_standard_errors] == [0.938083, 0.282843]
assert round(cls_result.float_r_squared, 6) == 0.6
assert cls_result.int_degrees_of_freedom == 3
assert round(float(cls_model.predict([6])[0]), 6) == 5.8

list_design = [[1, 1], [1e-8, 0], [0, 1e-8]]
cls_model = LinearRegression(bool_intercept=False).fit(list_design, array_y=[3, 1e-8, 2e-8])

assert [round(float(value), 6) for value in cls_model.result.arr_coefficients] == [1.0, 2.0]

float_tiny = 2.0**-600
cls_model = LinearRegression(bool_intercept=False)
cls_model.fit([float_tiny, 0, 0], array_y=[1, float_tiny, -float_tiny])

assert float_tiny**2 == 0.0
assert round(float(cls_model.result.arr_standard_errors[0]), 6) == 1.0

cls_model = LinearRegression().fit([1e12, 1e12 + 1, 1e12 + 2, 1e12 + 3], array_y=[0, 3, 6, 9])

assert abs(float(cls_model.result.arr_coefficients[0]) + 3e12) <= math.ulp(3e12)
assert f"{math.ulp(3e12):.1e}" == "4.9e-04"
