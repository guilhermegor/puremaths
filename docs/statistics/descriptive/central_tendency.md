# Central tendency

Arithmetic, geometric and harmonic means, the median and the mode of a one-dimensional sample. It sits at the top of the layer graph and imports only NumPy as a container.

## Theory

For observations $x_1,\dots,x_n$:

$$\bar{x}=\frac1n\sum_i x_i,\qquad G=\Big(\prod_i x_i\Big)^{1/n},\qquad H=\frac{n}{\sum_i 1/x_i}.$$

For positive data $H\le G\le\bar{x}$, with equality only when all values are equal. The geometric mean is the right average for growth factors, the harmonic mean for rates over equal distances. The median is the middle order statistic (the mean of the two middle ones when $n$ is even); the mode is the most frequent value.

## From formula to code

- The arithmetic mean sums with `math.fsum`, which is exactly rounded, so ten copies of `0.1` average to exactly `0.1`.
- The geometric mean is $\exp\big(\tfrac1n\sum\ln x_i\big)$: the product itself overflows for long samples. Zero or negative values raise `ValueError`, and likewise for the harmonic mean.
- The median uses three-way quickselect on a copy: pick the middle element as pivot, keep only the side holding the wanted rank. O(n) on average, O(n) extra space; a middle pivot keeps sorted and reversed inputs linear. Adversarial inputs can degrade it to O(n^2) time; the loop is iterative, so they never raise `RecursionError`.
- The mode tallies the values in a dictionary, O(n) on average; ties resolve to the smallest value.
- Every input goes through one check: non-empty, one-dimensional, finite.

## Usage

```python
--8<-- "docs/examples/statistics/descriptive/central_tendency.py"
```

## Use cases

Averaging compound returns (geometric), average speed over equal legs (harmonic), a robust "typical value" that ignores outliers (median), the most common category code (mode).

### When to use which

| Situation | Use | Why |
|---|---|---|
| Additive quantities | `arithmetic_mean` | Preserves the total |
| Multiplicative growth factors | `geometric_mean` | Preserves the product |
| Rates over equal distances | `harmonic_mean` | Preserves total time |
| Skewed data, outliers | `median` | Ignores extreme values |
| Repeated discrete values | `mode` | Most frequent value |

## API reference

::: puremaths.statistics.descriptive.central_tendency
