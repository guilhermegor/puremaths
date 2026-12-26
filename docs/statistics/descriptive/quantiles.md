# Quantiles

Sample quantiles under the nine Hyndman-Fan definitions, with the definition chosen by a parameter.

## Theory

Sort the sample as $x_{(1)}\le\dots\le x_{(n)}$. For a probability $p$, Hyndman and Fan (1996) define the quantile through a position $np+m$, with $j=\lfloor np+m\rfloor$ and fraction $g=np+m-j$:

$$Q(p)=(1-\gamma)\,x_{(j)}+\gamma\,x_{(j+1)}.$$

Types 1-3 are discontinuous (inverse empirical CDF): $m=0,0,-\tfrac12$ and $\gamma$ is 0 or 1 (type 1), 0, 1/2 or 1 (type 2), or 0 or 1 by parity of $j$ (type 3). Types 4-9 interpolate with $\gamma=g$ and $m=0,\tfrac12,p,1-p,\tfrac{p+1}{3},\tfrac p4+\tfrac38$.

### The empirical cdf

The quantile asks for the value at a probability. The empirical cdf asks the reverse: which share of the sample is at or below $x$?

$$F_n(x) = \frac{\#\{i : x_i \le x\}}{n}$$

It is a step function that rises by $1/n$ at each observation, and the type 1 quantile is its inverse.

Source: Hyndman & Fan (1996), *Sample quantiles in statistical packages*.

### Worked example

For the sample $3, 1, 4, 1, 5, 9, 2, 6$ ($n = 8$), five values are at or below $4.5$ (they are $1, 1, 2, 3, 4$), so $F_n(4.5) = 5/8 = 0.625$. At $x = 1$ the two ties count: $2/8 = 0.25$.

## From formula to code

- Only two order statistics are needed, so each is found by quickselect (O(n) on average) instead of sorting. Indices are clamped to $[1,n]$.
- A fuzz of $4\varepsilon\max(1,|np+m|)$ guards the floor and the fraction, so $np+m$ that is an integer up to rounding does not land on the wrong side. It grows with the position, unlike R's absolute $4\varepsilon$: at $n=100$, $p=0.07$, type 1 returns $x_{(7)}$.
- The two tables (offset $m$ and weight $\gamma$ by type) are dictionaries, so the valid types are exactly their keys.
- `ecdf` counts in one pass, $O(n)$ time and memory; a NaN point raises `ValueError`.
- Type 7 (default) is the one used by R and NumPy; type 6 is used by Minitab and SPSS.

## Usage

```python
--8<-- "docs/examples/statistics/descriptive/quantiles.py"
```

## Use cases

Quartiles and interquartile range, value-at-risk as an empirical quantile of returns, percentile ranks, matching another package's output by choosing its definition.

### When to use which

| Situation | Use | Why |
|---|---|---|
| General purpose | type 7 | Linear interpolation, the common default |
| Match Minitab or SPSS | type 6 | $p(n+1)$ position |
| Value must be an observed value | type 1 or 3 | Type 2 averages two observations on a CDF step |
| Approximately median-unbiased | type 8 | Recommended by Hyndman and Fan |

## API reference

::: puremaths.statistics.descriptive.quantiles
