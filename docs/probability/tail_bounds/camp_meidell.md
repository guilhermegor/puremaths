# Camp-Meidell bound

A sharper tail bound than Chebyshev's for laws that are unimodal and symmetric.

## Theory

For a unimodal, symmetric $X$ with mean $\mu$ and finite variance $\sigma^2 > 0$:

$$P(|X - \mu| \ge k\sigma) \le \begin{cases}
\dfrac{4}{9k^2} = \dfrac{1}{2.25\,k^2} & k \ge 2/\sqrt{3} \\
1 - k/\sqrt{3} & 0 < k < 2/\sqrt{3}
\end{cases}$$

This is [Gauss's inequality](https://en.wikipedia.org/wiki/Gauss%27s_inequality) about the
mode, which symmetry makes equal to the mean. The two branches meet at $1/3$.
The case $k \ge 2/\sqrt{3}$ is in Costa Neto and Cymbalista, *Probabilidades*, 2nd ed.,
Chap. 2, Sec. 8.

## From formula to code

`camp_meidell_bound(cls_distribution, float_k=k)` **cannot verify unimodality or symmetry**;
for a law without them the result may be below the true probability. Unimodal means a density
rising to the mode and falling after it, so a `DiscreteDistribution` is refused: the uniform
law on $\{-1, 0, 1\}$ puts $2/3$ at distance 1 or more, above $4/(9k^2) = 0.3$ there. A zero,
infinite or undefined variance, or a `float_k` that is not positive and finite, raises
`ValueError`. Results carry ordinary rounding error; beyond about $4.3 \times 10^{161}$ the
bound rounds to 0.

## Usage

```python
--8<-- "docs/examples/probability/tail_bounds/camp_meidell.py"
```

## Use cases

Control charts and error budgets where the error is known to be bell-shaped but not normal.

### When to use which

| The law is | Use |
|---|---|
| any, with a finite variance | `chebyshev_bound` |
| unimodal, symmetric and continuous | `camp_meidell_bound` |

## API reference

::: puremaths.probability.tail_bounds.camp_meidell
