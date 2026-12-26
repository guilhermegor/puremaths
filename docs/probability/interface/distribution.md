# Distribution

The abstract base every univariate distribution implements. It fixes the SciPy-style method names (`cdf`, `ppf`, `sf`, `isf`, …) and writes every derived quantity once, so a concrete distribution supplies only its closed forms. It sits at the bottom of `probability`; consumers annotate against `Distribution`, never a concrete class.

## Theory

A random variable $X$ is described by its cumulative distribution function

$$F(x) = P(X \le x)$$

and, for $q \in (0, 1)$, by its quantile function $F^{-1}(q)$ (`ppf`). Everything else on the base class is derived from these two:

- survival function $S(x) = 1 - F(x)$ (`sf`) and its inverse $S^{-1}(q) = F^{-1}(1 - q)$ (`isf`);
- median $F^{-1}(1/2)$;
- central interval of probability $c$: $\left[F^{-1}\!\left(\tfrac{1-c}{2}\right),\ F^{-1}\!\left(\tfrac{1+c}{2}\right)\right]$;
- $\log F$, $\log S$ and the cumulative hazard $H(x) = -\log S(x)$.

Method names follow SciPy, not R's `d/p/q/r`, because SciPy is the test oracle and comparisons then read one to one. Source: Costa Neto & Cymbalista, *Probabilidades*, appendix II (reliability).

## From formula to code

The class uses the Template Method: `mean`, `var`, `cdf`, `support` and `_ppf` are abstract, and the rest are concrete defaults built from them, each $O(1)$ calls to the abstract methods. A subclass overrides a default when a stable closed form exists (the normal `logpdf` is $-z^2/2 - \log(\sigma\sqrt{2\pi})$, not $\log$ of the density).

- `std` is `sqrt(var)`.
- A zero probability gives `-inf` from the log methods; a negative one is a bug upstream and raises `ValueError`.
- A NaN point raises `ValueError` from `pdf`, `pmf`, `cdf`, `sf`, `hazard`, `cumhazard` and the log forms. The base class puts the check in front of whatever a subclass defines, so no law writes it. The infinities are accepted.
- `ppf` is itself a Template Method: the public `ppf` validates $q \in [0, 1]$ once for every distribution and calls the subclass's `_ppf`. `isf` does the same through `_isf`, whose default is $F^{-1}(1 - q)$, and `interval` rejects a confidence outside $(0, 1)$.
- `support` returns the two bounds `(lower, upper)` for every law, with `-inf` or `inf` where unbounded, as SciPy does.
- Arguments are plain `float`, since these values approximate real numbers rather than decimal quantities.

## Usage

```python
--8<-- "docs/examples/probability/interface/distribution.py"
```

## Use cases

Pricing, hypothesis tests and Monte Carlo take a `Distribution` injected, so the same code runs on any law: a confidence interval of a statistic, a value-at-risk read as `isf`, the survival probability of a contract as `sf`.

## API reference

::: puremaths.probability.interface.distribution
