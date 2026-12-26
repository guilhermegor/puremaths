# Error function

`erf` and `erfc`, the area under the bell curve $e^{-t^2}$. They are special functions: the normal distribution uses them, and so do heat and diffusion problems.

## Theory

### Definition

$$\operatorname{erf}(x) = \frac{2}{\sqrt\pi}\int_0^x e^{-t^2}\,dt, \qquad \operatorname{erfc}(x) = 1 - \operatorname{erf}(x)$$

`erf` is odd, $\operatorname{erf}(-x) = -\operatorname{erf}(x)$, goes from $-1$ to $1$, and has no formula in elementary functions, so it has to be summed.

### The link with the normal distribution

Put $t = u/\sqrt2$ in the integral. Then $e^{-t^2} = e^{-u^2/2}$ and

$$\operatorname{erf}(x) = 2\int_0^{x\sqrt2} \frac{e^{-u^2/2}}{\sqrt{2\pi}}\,du = 2\left[\Phi(x\sqrt2) - \tfrac12\right], \qquad \operatorname{erfc}(x) = 2\,Q(x\sqrt2)$$

where $\Phi(z)$ is the standard normal cdf and $Q(z) = 1 - \Phi(z)$ its upper tail. In the other direction $\Phi(z) = \tfrac12\left[1 + \operatorname{erf}(z/\sqrt2)\right]$. A classic slip is to write `erf(z)` where `erf(z / sqrt(2))` belongs.

So both functions come from one computation on $z = x\sqrt2$. It is derived step by step on the [normal distribution](../probability/continuous/normal.md) page: a series of positive terms for $|z| \le 3$ and a continued fraction beyond.

### The series in terms of x

$$\operatorname{erf}(x) = \frac{2}{\sqrt\pi}\,e^{-x^2}\sum_{n=0}^{\infty}\frac{2^n x^{2n+1}}{1\cdot3\cdots(2n+1)}$$

Each term is the previous one times $2x^2/(2n+1)$.

### Why not the Maclaurin series

Expanding $e^{-t^2}$ and integrating gives the shorter $\frac{2}{\sqrt\pi}\sum (-1)^n x^{2n+1} / (n!\,(2n+1))$. It is correct on paper and fails in `float64`: at $x = 5$ the terms reach about $10^9$ and alternate in sign, while the result is just below 1. Each term carries a rounding error of about $10^{-16}$ of its size, so about $10^{-7}$ of noise is left when the large terms cancel. A test in the suite shows the failure. The series above has one sign only, so nothing cancels.

Source: NIST, [*Digital Library of Mathematical Functions*](https://dlmf.nist.gov/7.6), sec. 7.6, eqs. 7.6.1 and 7.6.2; the continued fraction is in [sec. 7.9](https://dlmf.nist.gov/7.9), eq. 7.9.1.

### Worked example

$\operatorname{erf}(0.5)$ by hand. Here $2x^2 = 0.5$, so term $n$ is the previous one times $0.5/(2n+1)$:

| $n$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| term | 0.5 | 0.0833333 | 0.0083333 | 0.0005952 | 0.0000331 | 0.0000015 |

The six terms add to $0.592296$. Multiplying by $\frac{2}{\sqrt\pi}e^{-0.25}$ gives $0.520500$, the value of `erf(0.5)` to six places.

## From formula to code

- `erf` uses the series while $|x\sqrt2| \le 3$ and $1 - 2Q(|x|\sqrt2)$ beyond, where the result is near 1 and the subtraction costs no digits.
- `erfc` is $2Q(x\sqrt2)$. For large $x$ it comes straight from the continued fraction: `1 - erf(6)` is exactly 0 in `float64`, while `erfc(6)` is $2.1520 \times 10^{-17}$.
- **Cost:** $O(1)$ time and memory: at most a few dozen series terms, or 60 levels of the fraction.
- **Domain and error:** any real $x$; NaN raises `ValueError`. Within $10^{-12}$ relative of `math.erf` on $[-6, 6]$ and of `math.erfc` on $[-6, 26]$. `erfc` underflows to 0 near $x = 27$.

## Usage

```python
--8<-- "docs/examples/special/erf.py"
```

## Use cases

Probabilities of the normal law, signal-to-noise error rates, and solutions of the heat equation.

### When to use which

| Situation | Use | Why |
|---|---|---|
| Area within $\pm x$ of the centre | `erf` | Relative precision next to 0 |
| A small tail, large $x$ | `erfc` | `1 - erf(x)` rounds to 0 |

## API reference

::: puremaths.special.erf
