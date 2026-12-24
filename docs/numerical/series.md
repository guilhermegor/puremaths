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
- **The last row is the warning.** The step grows with $|x|$ and ignores singularities. Pass
  `h` when the function varies on a scale shorter than that. A step that is too small returns
  noise, which cannot be detected.
- Cost: at most 21 evaluations; memory $O(1)$.

## Usage

```python
--8<-- "docs/examples/numerical/series.py"
```

## Use cases

Local polynomial approximation of a pricing function, such as the yield sensitivity of a bond
up to the fourth order, when no derivative is available in closed form.

## API reference

::: puremaths.numerical.series
