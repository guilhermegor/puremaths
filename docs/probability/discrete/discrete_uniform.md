# Discrete uniform distribution

Equal mass on the equally spaced points $x_1, x_1 + h, \dots, x_n = x_1 + (n-1)h$.

## Theory

$$P(X = x_i) = \frac1n, \qquad E(X) = \frac{x_1 + x_n}{2}, \qquad \sigma^2(X) = \frac{h^2 (n^2 - 1)}{12}$$

The skewness is 0, the excess kurtosis $-\tfrac{6 (n^2+1)}{5 (n^2-1)}$ and the entropy $\ln n$. Source: Costa Neto & Cymbalista, *Probabilidades*, chapter 4.

## From formula to code

`DiscreteUniform(int_count, float_start=..., float_step=...)` is $(n, x_1, h)$; SciPy's `randint(low, high)` is `DiscreteUniform(high - low, float_start=low)`.

**Domain.** $1 \le n \le 2^{53}$, $h > 0$, every point within $10^{150}$ in magnitude and $h$ at least 8 units in the last place of the largest, so the points stay distinct (with the default start and step that allows about $2^{49}$ points). Anything else, and a NaN argument, raises `ValueError`.

**Points.** They are the floats `float_start + i * float_step`. With $h = 0.1$, pass `pmf` a value from `points()`: `0.3` typed by hand need not be one of them.

**Quantiles.** `ppf(0)` is $x_1$ (SciPy's `randint` gives $x_1 - 1$). `isf` compares with `sf`, counted from the upper end.

**Error and cost.** `pmf`, `cdf`, `sf` are one division each and every method but `points` and `moment` is $O(1)$; those two are $O(n)$ and refused above $n = 10^6$.

## Usage

```python
--8<-- "docs/examples/probability/discrete/discrete_uniform.py"
```

## Use cases

Dice and lotteries, a price on a tick grid with no information about where, random indexes.

## API reference

::: puremaths.probability.discrete.discrete_uniform
