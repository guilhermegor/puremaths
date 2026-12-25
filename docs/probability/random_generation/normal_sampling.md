# Normal sampling

The alternative to inverse transform for the normal law, and correlated normals.

## Theory

With $U_1, U_2$ independent and uniform on $(0, 1)$, the Box–Muller transform gives two independent standard normals:

$$Z_0 = \sqrt{-2 \ln U_1} \cos 2\pi U_2, \qquad Z_1 = \sqrt{-2 \ln U_1} \sin 2\pi U_2$$

If $Z$ is a vector of independent standard normals, $\mu + A Z$ is normal with mean $\mu$ and covariance $A A^T$. The lower Cholesky factor of a covariance matrix is one such $A$.

Adding twelve uniforms and subtracting 6 is not offered: it is only approximately normal and never leaves $[-6, 6]$.

## From formula to code

**Domain.** A non-negative size; for `correlated_normals` a non-empty finite matrix, else `ValueError`. A product outside `float64` raises `OverflowError`.

**Error.** The transform is exact up to `float64` rounding. No uniform is below $2^{-53}$, so $|z| \le \sqrt{106 \ln 2} \approx 8.57$; a standard normal exceeds that with probability about $10^{-17}$. An odd size discards one value, so splitting a request changes the sequence.

The factor is taken as given: there is no Cholesky decomposition in `linear_algebra` yet.

**Cost.** `box_muller` is $O(n)$ time and space. `correlated_normals` with a $d \times k$ factor is $O(n d k)$ time and $O(n (d + k))$ space.

## Usage

```python
--8<-- "docs/examples/probability/random_generation/normal_sampling.py"
```

## Use cases

Correlated asset returns for Monte Carlo value at risk, and noise in simulations.

## API reference

::: puremaths.probability.random_generation.normal_sampling
