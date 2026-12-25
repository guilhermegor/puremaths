# Gamma and beta functions

Gamma, log-gamma, beta and the regularized incomplete gamma and beta functions, written by hand
in `float64`. They are the building blocks of the chi-squared, t, F, gamma and beta
distributions, so they sit in `special`, below `probability` and `statistics` in the layer graph.

## Theory

The gamma function extends the factorial to the reals:

$$\Gamma(x) = \int_0^\infty t^{x-1} e^{-t}\,dt, \qquad \Gamma(x+1) = x\,\Gamma(x), \qquad \Gamma(n) = (n-1)!$$

with $\Gamma(1/2) = \sqrt{\pi}$ and poles at $0, -1, -2, \dots$. The beta function is

$$B(a,b) = \frac{\Gamma(a)\,\Gamma(b)}{\Gamma(a+b)} = \int_0^1 t^{a-1}(1-t)^{b-1}\,dt .$$

The regularized incomplete functions are the distribution functions behind the gamma and beta
families:

$$P(a,x) = \frac{1}{\Gamma(a)}\int_0^x t^{a-1}e^{-t}\,dt, \qquad Q(a,x) = 1 - P(a,x),$$

$$I_x(a,b) = \frac{1}{B(a,b)}\int_0^x t^{a-1}(1-t)^{b-1}\,dt, \qquad I_x(a,b) = 1 - I_{1-x}(b,a).$$

Sources: Lanczos (1964) for the gamma approximation; Press et al., *Numerical Recipes*, 3rd ed., Chap. 6, for the series and continued fractions; Abramowitz & Stegun, Chap. 6, for the reflection formula and identities. Full references are in each function's docstring.

## From formula to code

All seven public functions return approximations, so they are `float64`, not `Decimal`.

- **Log-gamma**: the Lanczos approximation with $g=7$ and nine coefficients, valid for
  $x \ge 1/2$. For $x < 1/2$ the reflection formula
  $\Gamma(x)\Gamma(1-x) = \pi/\sin(\pi x)$ reduces to the valid range. The reflection uses the distance of $x$ to the nearest integer, so $\sin(\pi x)$ keeps its relative precision near the poles. Within $10^{-9}$ of an integer, $\sin(\pi x)/\pi$ is taken as the distance itself, which stays exact for subnormals. Cost is O(1).
  Accuracy: error about $10^{-14}$ relative to $\max(1, |\ln\Gamma|)$, measured against
  `math.lgamma` over $(0, 700)$.
- **Gamma**: $\exp$ of log-gamma, with the sign from the reflection formula for negative $x$.
  The exponential turns the absolute error of $\ln\Gamma$, which grows with $|\ln\Gamma|$,
  into a relative error of $\Gamma$, which grows to about
  $3\cdot 10^{-13}$ near $x = 171$ (measured against `math.gamma`); the tests assert $10^{-12}$.
  It raises `OverflowError` when the result exceeds float64: above 171.6, and within about $5.6\cdot 10^{-309}$ of zero; zero and negative integers raise `ValueError`. Underflow is not an error: for large negative $x$, such as $-200.5$, the result is $\pm 0.0$, and a subnormal result, near $x = -171.5$, holds fewer digits than that relative accuracy.
- **Precision degrades with argument size.** The figures on this page were measured for moderate
  arguments (gamma up to 171, $a$ and $b$ up to a few tens). `log_beta` and the prefactors of
  $P$, $Q$ and $I_x$ subtract large $\ln\Gamma$ values, so their absolute error grows with the
  shape parameters; for shapes near $10^{10}$ expect errors many orders above $10^{-14}$ in `log_beta`. They therefore raise `RuntimeError` above a shape limit: $10^8$ for $P$ and $Q$ (for $x > 0$), and $10^{10}$ for `log_beta`, `beta` and $I_x$ ($I_x$ still answers at $x = 0$ and $x = 1$). Below that limit these are observed bounds against mpmath on random shapes, not proofs. For $P$, $Q$ and $I_x$ (absolute): $10^{-12}$ for shapes up to $10^3$, $5\cdot 10^{-11}$ up to $10^4$, $10^{-8}$ up to $10^6$ and $10^{-6}$ up to $10^8$, and for $I_x$ also $10^{-4}$ up to $10^{10}$. For `log_beta` (absolute) and `beta` (relative): $10^{-11}$ up to $10^3$ and $3\cdot 10^{-4}$ up to $10^{10}$. Above the limit, with $a = 1$, the `log_beta` error would be $0.06$ at $b = 10^{13}$ and $1.5$ at $10^{15}$. Near $x \approx a$ the series needs a number of terms that grows like $\sqrt{a}$, and the continued fraction roughly like $a^{1/3}$; the iteration cap of $P$ and $Q$ grows with $\sqrt{a}$, so every $x$ converges up to their limit, in at most about 0.1 s. $I_x$ keeps a fixed cap of 10 000: at $x = 1/2$ it converges for $a = b = 5\cdot 10^{9}$ and raises at $10^{10}$.
- **Input types**: `float`, `int` and `np.float64` (a `float` subclass). Other NumPy
  scalars, such as `np.float32` and `np.int64`, raise `TypeError`; convert with `float()`.
- **Non-finite input**: NaN and infinities raise `ValueError` in every public function.
- **Beta**: $\exp(\ln\Gamma(a) + \ln\Gamma(b) - \ln\Gamma(a+b))$, taken in logs so the
  three gamma values need not fit in float64. It raises `OverflowError` when $B$ itself
  exceeds float64; a value below the float64 range returns $0.0$ without an error, as $B(1000, 1000)$ does, so use `log_beta` there. `log_gamma` raises it once $\ln\Gamma$ does (arguments above about
  $2.5\cdot 10^{305}$).
- **P(a, x)**: the power series $x^a e^{-x}/\Gamma(a)\cdot\sum_n x^n/(a)_{n+1}$ when
  $x < a+1$, where it converges fast. Otherwise the continued fraction for $Q$ is evaluated by
  the modified Lentz method and $P = 1 - Q$. Both need more iterations near $x \approx a$,
  O(1) memory, and stop at a relative step of the float64 machine epsilon ($2.2\cdot 10^{-16}$) (cap $10\,000 + 10\sqrt{a}$, then `RuntimeError`).
  $Q$ is computed directly from the fraction in its tail, so $Q(1, 30) = e^{-30}$ keeps its
  relative precision instead of cancelling against 1.
- **I_x(a, b)**: Lentz continued fraction, used directly when $x < (a+1)/(a+b+2)$ and through
  the symmetry $I_x(a,b) = 1 - I_{1-x}(b,a)$ otherwise, so the fraction converges fast for moderate shapes. On the swapped side the
  error is absolute only: for a tiny $b$ the subtraction cancels, and $I_{0.95}(0.5, 10^{-20})$,
  about $4.4\cdot 10^{-20}$, returns $0.0$.
  Absolute error is about $10^{-14}$ in the closed-form tests; the sweep bounds are listed above.

Every argument after the first is keyword-only (`beta(2.0, float_b=3.0)`), which is the
repository's one-positional-argument rule.

## Usage

```python
--8<-- "docs/examples/special/gamma_beta.py"
```

## Use cases

- The chi-squared CDF is $P(k/2, x/2)$, the gamma CDF is $P(a, x/\theta)$ and the Poisson CDF is
  $Q(k+1, \lambda)$.
- The beta CDF is $I_x(a,b)$; the Student t and F CDFs and the binomial CDF reduce to it, which is
  what hypothesis-test p-values need.
- Log-gamma and log-beta keep large factorials and binomial coefficients in range.

### When to use which

| Situation | Use | Why |
|---|---|---|
| $\Gamma(x)$ for $x$ below about 171, or $B$ within float64 | `gamma`, `beta` | Direct value |
| Larger arguments, or products and ratios of them | `log_gamma`, `log_beta` | No overflow; precision still falls as shapes grow, and `log_beta` stops at $10^{10}$ |
| Lower tail of a gamma-family CDF | `regularized_lower_incomplete_gamma` | Series converges fast |
| Tiny upper-tail probabilities with $x \ge a + 1$ | `regularized_upper_incomplete_gamma` | Avoids $1 - P$ cancellation |
| Upper tail with $x < a + 1$ and a tiny shape | `regularized_upper_incomplete_gamma` | Still computed as $1 - P$ from the series, so relative error grows as $Q$ shrinks (about $5\cdot 10^{-8}$ for $a = 10^{-8}$) |

## API reference

::: puremaths.special.gamma_beta
