# Regression

Least-squares models with `fit` and `predict`. This part sits above `metrics`, which supplies $R^2$, and below estimation and hypothesis testing, which consume the standard errors. Import the classes from the folder: `from puremaths.regression import LinearRegression`.

| Page | Contents |
|---|---|
| [Linear regression](linear_regression.md) | Ordinary least squares on one or more features |
| [Polynomial regression](polynomial_regression.md) | Least squares on the powers of one variable |

Gradient descent, batch or stochastic, is not offered yet (the stochastic version is planned in [#113](https://github.com/guilhermegor/puremaths/issues/113)). The QR solution is direct, costs $O(np^2)$ and needs no learning rate, stopping rule or random order, while an iterative solver converges at a rate set by the conditioning of the design.
