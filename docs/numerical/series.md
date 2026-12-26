# Series

Taylor polynomial coefficients of a scalar function, from the finite differences of
[Differentiation](differentiation.md). It replaces `numdifftools` for this use.

## Theory

The Taylor polynomial of degree $n$ around $x$ is $\sum_{k=0}^{n} c_k (t - x)^k$ with
$c_k = f^{(k)}(x) / k!$.

## From formula to code

- $f'$ is a central difference, $f''$ a second difference, $f'''$ a central difference of
  second differences and $f''''$ a second difference of second differences. All have error
  $O(h^2)$, and each order $k$ takes the step $\varepsilon^{1/(k+2)} \max(1, |x|)$.
- **Order limit.** Each order divides the rounding noise by one more factor of $h$, so only
  orders 0 to 4 are accepted. Worst relative error measured with the default step, over `exp`,
  `sin` and `1/(1-x)`:

| Points | $c_1$ | $c_2$ | $c_3$ | $c_4$ |
|---|---|---|---|---|
| up to 5, at least 0.5 from the pole | 2e-10 | 6e-8 | 2e-5 | 2e-4 |
| `1/(1-x)` at 0.9 | 4e-9 | 2e-6 | 3e-4 | 3e-3 |
| `exp` at 20 and 100, `sin` at 100 | 7e-8 | 2e-5 | 2e-3 | 2e-2 |
| `sin` at 1000, `1/(1-x)` at 0.99 | 7e-6 | 2e-3 | 2e-1 | 7e-1 |

- Without the limit, the error reaches 7e-3 at order 6 and 1e-1 at order 8, already at 0.5 from
  the pole.
- **The last row is why there is a check.** The step grows with $|x|$ and ignores
  singularities. With `h=None` each coefficient is computed again at $h/2$, and
  `ArithmeticError` is raised when the two differ by more than 2% and by more than a floor
  that lets true zeros through: $10^{-4}$ times the smaller of the largest coefficient past
  $c_0$ and $\max_j |c_j| h_j^j / h_k^k$. Without the second term, the slope of
  $10^4 t + \sin t$ at 1000 hid a 66% error of $c_4$. A large low order can still hide a
  smaller one: for the same function at order 3, $c_3$ passes while 13% off.
- On the points above, the relative difference was at most 8e-3 where the error was at most
  1e-2, and at least 3e-2 where the error passed 10%.
- **Limit of the check.** It is a heuristic: two steps can agree and both be wrong, for
  instance on a periodic function sampled near a multiple of its period. It can also refuse
  a usable result, such as a zero coefficient beside no larger one ($t^6$ at 0, or $t^3$
  at 0 asked for orders 1 or 2; orders 3 and 4 return, because $c_3 = 1$ sets the floor). An
  absolute floor would avoid that and would also switch the check off for small-valued
  functions. When you
  pass `h`, **no check is made**, and a bad step returns a wrong value silently.
- The step is not made independent of $|x|$: that would fix `sin` at 1000 (error of $c_4$
  1e-5) and break `log`, `sqrt` and `1/t` far from zero.
- Near a domain boundary the default step can leave the domain: `math.log` at $x = 0.001$
  raises its own `ValueError`, without the hint. Pass `h` there.
- A complex value of the function raises `TypeError`, even with a zero imaginary part.
- Cost: at most 41 evaluations (21 with `h`); memory $O(1)$.

## Usage

```python
--8<-- "docs/examples/numerical/series.py"
```

## Use cases

Local polynomial approximation of a pricing function, such as the yield sensitivity of a bond
up to the fourth order, when no derivative is available in closed form.

## API reference

::: puremaths.numerical.series
