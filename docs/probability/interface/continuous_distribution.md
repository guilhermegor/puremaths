# Continuous distribution

The base class for distributions defined by a probability density function. It adds `pdf` to the abstract surface and the log-density and hazard rate as defaults.

## Theory

With density $f$ and distribution function $F$ on a support $[a, b]$:

$$f(x) = F'(x), \qquad \log f(x), \qquad h(x) = \frac{f(x)}{S(x)} = \frac{f(x)}{1 - F(x)}$$

The hazard rate $h$ is the instantaneous failure rate of reliability theory, and $H(x) = \int_a^x h = -\log S(x)$ is the cumulative hazard. A constant hazard characterises the exponential law. Source: Costa Neto & Cymbalista, *Probabilidades*, appendix II.

## From formula to code

`hazard` is one `pdf` and one `sf` call, $O(1)$, and it returns `inf` where $S(x) = 0$ (beyond the upper bound). A cdf written as $1 - e^{-x}$ rounds $S$ to zero far out in the tail, and a closed-form `sf` only moves that point further out (`exp(-x)` is 0 from about $x = 746$), where `hazard` returns `inf`. A subclass with a closed-form hazard rate overrides `hazard`, as the exponential example does with its constant rate. `logpdf` returns `-inf` where the density is zero; a subclass overrides it when a closed form avoids the underflow of taking the log of a tiny density. `support` returns the `(lower, upper)` bounds, which a numerical `ppf` will later need to bracket its root; that numerical `ppf`, quadrature moments and sampling are out of scope here.

## Usage

```python
--8<-- "docs/examples/probability/interface/continuous_distribution.py"
```

## Use cases

Lifetimes and waiting times: the hazard rate shows whether failure risk is constant (exponential), rising (wear-out) or falling (infant mortality), and `cumhazard` feeds reliability and survival models.

## API reference

::: puremaths.probability.interface.continuous_distribution
