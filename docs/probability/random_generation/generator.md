# Random generator

A seedable pseudo-random generator written by hand, and the source of every sample in the package.

## Theory

PCG64 keeps a 128-bit state advanced by a linear congruential step, $s \leftarrow a s + c \pmod{2^{128}}$, and returns a permutation of it: the two halves are combined by exclusive or and rotated by the top six bits (XSL-RR). The odd increment $c$ selects one of $2^{127}$ sequences, each of period $2^{128}$. A uniform on $(0, 1)$ turns into a draw of any law by the inverse transform $x = F^{-1}(r)$.

## From formula to code

**Domain.** `int_seed` in $[0, 2^{128})$, `int_stream` in $[0, 2^{127})$, sizes non-negative; anything else raises `ValueError`. There is no global seed and `numpy.random` is not used.

**Error.** The output is exact: it matches the published `pcg-c` output for seed 42 and stream 54, and NumPy's `PCG64` from the same state. Seeds are not hashed, so `Generator(n)` and NumPy's `PCG64(n)` differ, and the first outputs of neighbouring seeds are not a test of independence: give parallel workers different `int_stream` values. It is not suitable for secrets.

**Uniforms** are $(k + \tfrac12) 2^{-52}$ for the top 52 bits $k$, so they lie in $[2^{-53}, 1 - 2^{-53}]$ and never equal 0 or 1.

**Cost.** `next_integer` is $O(1)$; `uniform` is $O(n)$ time and space. `Distribution.rvs` is $n$ calls of `ppf`, so $O(n)$ space and $n$ times the cost of the quantile. For a finite discrete law that default quantile is $O(m \log m)$ exact arithmetic per draw over $m$ points, which is slow for a large table.

## Usage

```python
--8<-- "docs/examples/probability/random_generation/generator.py"
```

## Use cases

Monte Carlo pricing and value at risk, simulation of any law with a quantile function, and reproducible tests.

## API reference

::: puremaths.probability.random_generation.generator
