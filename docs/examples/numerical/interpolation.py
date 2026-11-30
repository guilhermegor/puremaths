"""Interpolate the same tabulated data four ways."""

from puremaths.numerical.interpolation import (
    cubic_spline,
    lagrange_interpolation,
    linear_interpolation,
    newton_divided_differences,
    newton_interpolation,
)


list_x = [0.0, 1.0, 2.0]
list_y = [0.0, 1.0, 4.0]

assert abs(linear_interpolation(list_x, arr_y=list_y, arr_x_new=1.5) - 2.5) < 1e-12

assert abs(lagrange_interpolation(list_x, arr_y=list_y, arr_x_new=3.0) - 9.0) < 1e-12

assert abs(newton_interpolation(list_x, arr_y=list_y, arr_x_new=3.0) - 9.0) < 1e-12
assert newton_divided_differences(list_x, arr_y=list_y).tolist() == [0.0, 1.0, 1.0]

assert abs(cubic_spline(list_x, arr_y=[0.0, 1.0, 0.0], arr_x_new=0.5) - 0.6875) < 1e-12

float_clamped = linear_interpolation(
    list_x, arr_y=list_y, arr_x_new=5.0, str_extrapolation="clamp"
)
assert float_clamped == 4.0
