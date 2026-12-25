# Student t

Student's t law with $\nu$ degrees of freedom: symmetric about 0, with heavier tails than the
normal law it approaches as $\nu$ grows.

## Theory

$$f(x) = \frac{(1 + x^2/\nu)^{-(\nu+1)/2}}{\sqrt{\nu}\, B(\nu/2, 1/2)}, \qquad
P(|T| > t) = I_{\nu/(\nu + t^2)}(\nu/2, 1/2)$$

The mean is 0 for $\nu > 1$. The variance is $\nu / (\nu - 2)$ for $\nu > 2$ and infinite for
$1 < \nu \le 2$.

## From formula to code

`float_degrees_of_freedom` is $\nu$, SciPy's `df`, in $[10^{-3}, 10^8]$; outside it the class
raises `ValueError`. A small tail is computed from the incomplete beta directly; near the
centre of the law, where the other side converges faster, a value is its complement. $\ln B$ uses Stirling's series, so large $\nu$ does not cancel. Quantiles
bisect the floats of $[0, \infty]$ and use the symmetry.

Observed relative error, by random sampling and not a proof:

| $\nu$ | `pdf` | `cdf`, `sf` |
|---|---|---|
| up to $10^4$ | $10^{-11}$ | $10^{-10}$ |
| up to $10^6$ | $10^{-11}$ | $10^{-8}$ |
| up to $10^8$ | $10^{-11}$ | $10^{-7}$ |

The density was compared with mpmath and the rest with SciPy. A quantile inverts `cdf` or `sf`, so its relative error is theirs multiplied by
$F(x) / (x f(x))$, or $S(x) / (x f(x))$ on the upper side, which is large where the
law has little density for its mass (about $1/\nu$ in the far tails, where $S(x)$ falls like $x^{-\nu}$). It can
therefore exceed their error. A quantile beyond the `float64` range, as for tiny $\nu$, raises
`ArithmeticError`. The mean and variance are undefined for $\nu \le 1$ and raise `ValueError`.

## Usage

```python
--8<-- "docs/examples/probability/continuous/student_t.py"
```

## Use cases

Tests and confidence intervals for a mean with unknown variance, and heavy-tailed models.

## API reference

::: puremaths.probability.continuous.student_t
