# Quantiles

Sample quantiles under the nine Hyndman-Fan definitions, with the definition chosen by a parameter.

## Theory

Sort the sample as $x_{(1)}\le\dots\le x_{(n)}$. For a probability $p$, Hyndman and Fan (1996) define the quantile through a position $np+m$, with $j=\lfloor np+m\rfloor$ and fraction $g=np+m-j$:

$$Q(p)=(1-\gamma)\,x_{(j)}+\gamma\,x_{(j+1)}.$$

Types 1-3 are discontinuous (inverse empirical CDF): $m=0,0,-\tfrac12$ and $\gamma$ is 0 or 1 (type 1), 0, 1/2 or 1 (type 2), or 0 or 1 by parity of $j$ (type 3). Types 4-9 interpolate with $\gamma=g$ and $m=0,\tfrac12,p,1-p,\tfrac{p+1}{3},\tfrac p4+\tfrac38$.

## From formula to code

- Only two order statistics are needed, so each is found by quickselect (O(n) on average) instead of sorting. Indices are clamped to $[1,n]$.
- A fuzz of $4\varepsilon$ guards the floor and the fraction, as in R, so $np+m$ that is an integer up to rounding does not land on the wrong side. The fuzz is absolute, as in R: it covers small positions, not large $n$, where one ulp of $np+m$ exceeds $4\varepsilon$.
- The two tables (offset $m$ and weight $\gamma$ by type) are dictionaries, so the valid types are exactly their keys.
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
