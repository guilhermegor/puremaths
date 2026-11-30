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

Source: Abramowitz & Stegun, ch. 6 and 26; Press et al., *Numerical Recipes*, ch. 6.1 to 6.4.

## From formula to code

All five results are approximations, so they are `float64`, not `Decimal`.

- **Log-gamma**: the Lanczos approximation with $g=7$ and nine coefficients, valid for
  $x \ge 1/2$. For $x < 1/2$ the reflection formula
  $\Gamma(x)\Gamma(1-x) = \pi/\sin(\pi x)$ reduces to the valid range. Cost is O(1).
  Accuracy: about $10^{-14}$ absolute (relative to $\max(1, |\ln\Gamma|)$), measured against
  `math.lgamma` over $(0, 700)$.
- **Gamma**: $\exp$ of log-gamma, with the sign from the reflection formula for negative $x$.
  The exponential multiplies the log error by $x$, so relative error grows to about
  $3\cdot 10^{-13}$ near $x = 171$ (measured against `math.gamma`); the tests assert $10^{-12}$.
  Above 171.6 it raises `OverflowError`; zero and negative integers raise `ValueError`.
- **Beta**: $\exp(\ln\Gamma(a) + \ln\Gamma(b) - \ln\Gamma(a+b))$, which never overflows
  prematurely.
- **P(a, x)**: the power series $x^a e^{-x}/\Gamma(a)\cdot\sum_n x^n/(a)_{n+1}$ when
  $x < a+1$, where it converges fast. Otherwise the continued fraction for $Q$ is evaluated by
  the modified Lentz method and $P = 1 - Q$. Both need O($\sqrt{a}$) iterations near $x \approx a$,
  O(1) memory, and stop at a relative step of $10^{-16}$ (cap 10 000, then `RuntimeError`).
  $Q$ is computed directly from the fraction in its tail, so $Q(1, 30) = e^{-30}$ keeps its
  relative precision instead of cancelling against 1.
- **I_x(a, b)**: Lentz continued fraction, used directly when $x < (a+1)/(a+b+2)$ and through
  the symmetry $I_x(a,b) = 1 - I_{1-x}(b,a)$ otherwise, so the fraction always converges fast.
  Absolute error is about $10^{-14}$ in the tests.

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
| Value of $\Gamma$ or $B$ below about 171 | `gamma`, `beta` | Direct value |
| Larger arguments, or products and ratios of them | `log_gamma`, `log_beta` | No overflow |
| Lower tail of a gamma-family CDF | `regularized_lower_incomplete_gamma` | Series converges fast |
| Tiny upper-tail probabilities | `regularized_upper_incomplete_gamma` | Avoids $1 - P$ cancellation |

## API reference

::: puremaths.special.gamma_beta
