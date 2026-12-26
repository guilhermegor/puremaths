# Normal

The normal (Gaussian) law $N(\mu, \sigma^2)$: the bell curve centred on $\mu$ with standard deviation $\sigma$. It is what sums of many small independent effects look like.

## Theory

### The density

$$f(x) = \frac{1}{\sigma\sqrt{2\pi}}\,e^{-(x-\mu)^2/(2\sigma^2)}, \qquad -\infty < x < \infty$$

$E(X) = \mu$ and $\sigma^2(X) = \sigma^2$. Note that $\sigma$ is the standard deviation and $\sigma^2$ the variance; the code takes $\sigma$.

### The five functions, in plain words

The standard normal ($\mu = 0$, $\sigma = 1$) has its own symbols: $\varphi(z)$ for the density and $\Phi(z)$ for the cdf.

| Method | Question it answers | Symbol | R |
|---|---|---|---|
| `pdf` | How dense is probability at $x$? Its area over an interval is a probability; its height is not one. | $f(x)$, $\varphi(z)$ | `dnorm` |
| `cdf` | What is the chance of $X \le x$? | $F(x)$, $\Phi(z)$ | `pnorm` |
| `sf` | What is the chance of $X > x$? | $1 - \Phi(z)$ | `pnorm(..., lower.tail = FALSE)` |
| `ppf` | Which $x$ has probability $q$ below it? It undoes `cdf`. | $F^{-1}(q)$, $\Phi^{-1}(q)$ | `qnorm` |
| `isf` | Which $x$ has probability $\alpha$ above it? It undoes `sf`. | $z_\alpha$ (standard normal) | `qnorm(..., lower.tail = FALSE)` |

Books differ on $z_\alpha$: here it leaves $\alpha$ **above**, so $z_{0.05} = 1.6449$.

!!! warning "Some tables measure from 0"
    A printed table may give the area from $0$ to $z$, $P(0 \le Z \le z)$, instead of $\Phi(z)$, the area from $-\infty$. For $z = 1.31$ the first is $0.4049$ and $\Phi(1.31)$ is $0.5$ more. Read the figure above the table before using it.

### Why the density integrates to 1

Let $I = \int_{-\infty}^{\infty} e^{-z^2/2}\,dz$. It has no elementary antiderivative, but its square is a double integral over the plane, easy in polar coordinates ($x^2 + y^2 = r^2$, area element $r\,dr\,d\theta$):

$$I^2 = \int\!\!\int e^{-(x^2+y^2)/2}\,dx\,dy = \int_0^{2\pi}\!\!\int_0^\infty e^{-r^2/2}\,r\,dr\,d\theta = 2\pi\left[-e^{-r^2/2}\right]_0^\infty = 2\pi$$

So $I = \sqrt{2\pi}$: dividing by it gives $\varphi(z) = e^{-z^2/2}/\sqrt{2\pi}$ a total area of 1.

### Standardization

Put $z = (t - \mu)/\sigma$, so $dt = \sigma\,dz$, in the integral of $f$:

$$P(X \le x) = \int_{-\infty}^{x} f(t)\,dt = \int_{-\infty}^{(x-\mu)/\sigma} \varphi(z)\,dz = \Phi\!\left(\frac{x - \mu}{\sigma}\right)$$

One function, $\Phi$, therefore serves every $\mu$ and $\sigma$. $Z = (X - \mu)/\sigma$ is how many standard deviations $X$ is from the mean. In terms of the [error function](../../special/erf.md), $F(x) = \tfrac12\left[1 + \operatorname{erf}\left(\frac{x-\mu}{\sigma\sqrt2}\right)\right]$ and $P(-a \le Z \le a) = \operatorname{erf}(a/\sqrt2)$.

### The series near the centre

Define $S(z) = (\Phi(z) - \tfrac12)/\varphi(z)$. Since $\Phi' = \varphi$ and $\varphi' = -z\varphi$,

$$S'(z) = \frac{\varphi\cdot\varphi - (\Phi - \tfrac12)(-z\varphi)}{\varphi^2} = 1 + z\,S(z), \qquad S(0) = 0$$

Write $S(z) = \sum a_k z^k$ and compare powers on both sides: $a_1 = 1$ and $(k+1)\,a_{k+1} = a_{k-1}$. The even coefficients are zero and the odd ones are $1, \frac13, \frac{1}{3\cdot5}, \dots$, so

$$\Phi(z) = \frac12 + \varphi(z)\left(z + \frac{z^3}{3} + \frac{z^5}{3\cdot5} + \frac{z^7}{3\cdot5\cdot7} + \cdots\right)$$

All terms have the sign of $z$: the sum itself loses nothing to cancellation.

### The continued fraction in the tail

The series gives $\Phi - \tfrac12$, so the upper tail is $\tfrac12$ minus it. At $z = 8$ the tail is about $6.2\times10^{-16}$, only a few rounding steps of $\tfrac12$, so the subtraction keeps about one digit: `1 - cdf(8)` gives $6.6613\times10^{-16}$. At $z = 9$ the tail is $1.1286\times10^{-19}$, far below one step, and `1 - cdf(9)` is exactly 0. The tail has to be computed on its own.

In $Q(z) = \int_z^\infty \varphi(x)\,dx$ put $x = z + t$:

$$Q(z) = \varphi(z)\,I_0, \qquad I_n = \int_0^\infty t^n e^{-zt - t^2/2}\,dt$$

The exponent has derivative $-(z + t)$. Integrating by parts therefore gives

$$z I_0 + I_1 = 1, \qquad z I_n + I_{n+1} = n I_{n-1} \quad (n \ge 1)$$

Divide the first by $I_0$ and the second by $I_n$:

$$I_0 = \frac{1}{z + I_1/I_0}, \qquad \frac{I_n}{I_{n-1}} = \frac{n}{z + I_{n+1}/I_n}$$

Substituting each ratio into the one before gives Laplace's continued fraction:

$$Q(z) = \cfrac{\varphi(z)}{z + \cfrac{1}{z + \cfrac{2}{z + \cfrac{3}{z + \cdots}}}}$$

It converges fast for large $z$ and slowly near 0, which is why the code switches at $|z| = 3$. The lower tail is $\Phi(-z) = Q(z)$, never $1 - \Phi(z)$.

### How `ppf` works

$\Phi^{-1}$ has no formula either. Acklam's algorithm starts from a ratio of two polynomials, in $q - \tfrac12$ in the centre and in $\sqrt{-2\ln q}$ in the tail ($q < 0.02425$), with a relative error below $1.15\times10^{-9}$. One refinement step then takes it to full precision. With $u = (\Phi(x) - q)/\varphi(x)$, Newton's step would be $x - u$. Halley's also uses the curvature, which is free here because $\Phi'' / \Phi' = -x$:

$$x \leftarrow x - \frac{u}{1 + x u/2}$$

Halley's method triples the number of correct digits, so one step is enough.

### Linear combinations

For **independent** normals, $W = aX + bY + c$ is normal with

$$\mu_W = a\mu_X + b\mu_Y + c, \qquad \sigma_W^2 = a^2\sigma_X^2 + b^2\sigma_Y^2$$

The variances add even when $b$ is negative and the means subtract, because $b$ is squared.

### Why it appears everywhere

The sum of 2 independent, identically distributed uniform variables has a triangular density, the sum of 3 is made of three parabolic arcs, and from about 6 terms on the sum is practically normal. This is the central limit theorem at work (Costa Neto & Cymbalista, fig. 5.5).

Source: Costa Neto & Cymbalista, *Probabilidades*, 2nd ed., chap. 5, secs. 3 and 4, pp. 118–121, eqs. (5.7) and (5.8); NIST DLMF, [eq. 7.6.2](https://dlmf.nist.gov/7.6) (series) and [eq. 7.9.1](https://dlmf.nist.gov/7.9) (continued fraction); P. J. Acklam, [*An algorithm for computing the inverse normal cumulative distribution function*](https://web.archive.org/web/20151030215612/http://home.online.no/~pjacklam/notes/invnorm/), sections on the rational approximation and on refinement.

### Worked example

A daily result is $N(12.5,\ 7.5^2)$. What is the chance of a loss, $P(X < 0)$?

1. **Standardize:** $z = (0 - 12.5)/7.5 = -1.6667$.
2. **Series** at $|z|$: each term is the previous one times $z^2/(2n+1)$: $1.6667,\ 1.5432,\ 0.8573,\ 0.3402,\ 0.1050,\ 0.0265, \dots$ Ten terms add to $4.5459$.
3. **Area:** $\varphi(z) = 0.099477$, so $\Phi(z) = 0.5 - 0.099477 \times 4.5459 = 0.0478$.

The exact value is $0.047790$. A table with two decimals in $z$ reads $z = -1.67$ and gives $0.0475$: the difference is the rounding of $z$.

**A tail by the fraction.** For $Q(4)$, cut after four levels and work from the inside out: $4 + 4/4 = 5$, then $4 + 3/5 = 4.6$, then $4 + 2/4.6 = 4.4348$, then $4 + 1/4.4348 = 4.2255$. With $\varphi(4) = 1.338302\times10^{-4}$, $Q(4) \approx 3.1672\times10^{-5}$. The code's 60 levels give $3.1671\times10^{-5}$.

**Quantiles.** The 5% worst results are below `ppf(0.05)` $= 12.5 - 1.6449 \times 7.5 = 0.1636$, and the 5% best above `isf(0.05)` $= 24.8364$. The usual one-tailed points are $z_{0.05} = 1.6449$, $z_{0.025} = 1.9600$ and $z_{0.01} = 2.3263$. `interval(0.95)` is $(-2.20,\ 27.20)$.

**The rest.** The peak of the density is $f(12.5) = 0.053192$, and $P(X > 20) = 0.1587$. The bands $\mu \pm k\sigma$ for $k = 1, 2, 3$ hold $0.6827$, $0.9545$ and $0.9973$; tables that round each tail first give $0.6826$ and $0.9974$.

**A combination.** With $X \sim N(10, 3^2)$ and $Y \sim N(4, 4^2)$ independent, $W = 2X - 3Y + 1$ has mean $20 - 12 + 1 = 9$ and variance $4\cdot9 + 9\cdot16 = 180$, a standard deviation of $13.4164$.

## From formula to code

- `float_mean` is $\mu$ (SciPy's `loc`) and `float_std` is $\sigma$ (SciPy's `scale`). Both must be finite and $\sigma > 0$. A variance outside the `float64` range raises `ArithmeticError` (`OverflowError` above it); `std` still returns $\sigma$.
- `cdf` is $Q(-z)$ and `sf` is $Q(z)$, each computed on its own side. `1 - cdf(8)` gives $6.6613\times10^{-16}$, a relative error of about 7%; `sf(8)` gives $6.2210\times10^{-16}$.
- `logpdf` is $-z^2/2 - \ln\sigma - \tfrac12\ln 2\pi$. `logcdf` and `logsf` take the logarithm of the fraction's parts, so they stay finite where `cdf` and `sf` underflow to 0, and use `log1p` where the probability is near 1. `hazard` is the fraction's denominator over $\sigma$ for $z > 3$.
- `ppf` computes the lower half only and mirrors it. `isf(q)` is $\mu - \sigma\,\Phi^{-1}(q)$, so it never forms $1 - q$.
- **Cost:** every method is $O(1)$ time and memory: at most a few dozen series terms or 60 levels of the fraction.
- **Domain and error:** NaN points and `q` outside $[0, 1]$ raise `ValueError`; infinite points give the limits, and `ppf(0)`, `ppf(1)` are $\mp\infty$. For the standard normal, `cdf` and `sf` are within $10^{-12}$ relative of `math.erfc` on $[-37, 37]$, and `ppf(cdf(z))` returns $z$ within $10^{-9}$ on $[-8, 5]$. Far from the mean relative to $\sigma$, the subtraction $x - \mu$ itself rounds.

## Usage

```python
--8<-- "docs/examples/probability/continuous/normal.py"
```

## Use cases

Measurement errors, the value at risk of a portfolio, confidence intervals, tolerance limits, and $N(d_1)$, $N(d_2)$ in the Black-Scholes price. Financial returns have heavier tails than the normal, so it understates rare large losses.

## API reference

::: puremaths.probability.continuous.normal
