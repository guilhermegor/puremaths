# Decompositions

Cholesky factor, symmetric eigendecomposition, matrix square root and condition number. They
replace `numpy.linalg.cholesky`, `eigh`, `cond` and `scipy.linalg.sqrtm` for real matrices.

## Theory

A symmetric positive definite matrix factors as $A = L L^T$ with $L$ lower triangular. Any
symmetric matrix factors as $A = V \Lambda V^T$ with orthonormal $V$; if it is positive
semi-definite, $A^{1/2} = V \Lambda^{1/2} V^T$. The 2-norm condition number is the ratio of the
largest to the smallest singular value, $\kappa = \sigma_{max} / \sigma_{min}$.

## From formula to code

- **Symmetry.** $|a_{ij} - a_{ji}|$ may be at most $10^{-10}$ of the larger of the two entries
  and $\sqrt{|a_{ii} a_{jj}|}$. The eigendecomposition and the square root also allow
  $4n\varepsilon\max|A|$, so rounding beside a zero diagonal passes; Cholesky does not, and stays
  independent of units. Beyond that the call raises; below it only the lower triangle is read.
  Nothing is averaged.
- **Cholesky** scales rows and columns by powers of two first, so the units do not matter. A
  pivot at most $n \varepsilon a_{jj}$ raises: a singular semi-definite matrix is refused.
- **Jacobi.** Cyclic sweeps rotate while
  $|a_{pq}| > \varepsilon \sqrt{|a_{pp} a_{qq}|}$ (floor $\varepsilon^2 \max|A|$), at most 30
  sweeps, then `RuntimeError`. Eigenvalues are ascending, and the largest entry of each
  eigenvector is positive. With a repeated eigenvalue any orthonormal basis of its space is
  valid, so compare projections, not vectors.
- **Square root.** An eigenvalue below $-n(4\varepsilon \max|\lambda| + \max|a_{ij} - a_{ji}|)$
  raises; smaller negatives, on the diagonal too, are taken as zero. The asymmetry the input
  arrived with measures its own noise.
- **Condition number** rotates the columns of $A$ (one-sided Jacobi). Forming $A^T A$ would
  square $\kappa$: measured on 5 x 5 matrices with known singular values, the worst relative
  error was:

| $\kappa$ | one-sided Jacobi | through $A^T A$ |
|---|---|---|
| 1e4 | 5e-13 | 5e-9 |
| 1e8 | 6e-9 | 2 |
| 1e12 | 7e-5 | 1 |
| 1e14 | 4e-3 | 1 |

- **`inf`.** It is returned when, with the columns made unit length (and also the rows, for a
  square matrix), $\sigma_{min} \le \max(m,n)\,\varepsilon\,\sigma_{max}$. That covers exactly
  singular matrices and those too close to it for any digit (from about $\kappa = 10^{15}$). It
  does not prove singularity: a matrix badly scaled in rows **and** columns at once, or a
  rectangular one badly scaled in rows, can also give `inf`. `diag(1, 1e-20)` gives `1e20`.
- **Errors elsewhere.** For $n \le 8$ the tests hold $LL^T$ to $10^{-14}\max|A|$, and
  $V\Lambda V^T$ and $S^2$ to $10^{-13}\max|A|$. Jacobi's eigenvalues are accurate to about
  $\varepsilon \max|A|$; a much smaller one may have few correct digits.
- **Range.** The data is scaled by its own largest entry, so the same matrix at another scale
  gets the same answer. Entries near 1e300 or 1e-300 work. An entry more than about
  $10^{385}$ times smaller than the largest cannot be kept beside it and raises
  `ArithmeticError` (Cholesky has no such limit); an overflowing result raises `OverflowError`.
- **Cost.** Cholesky $O(n^3)$, $O(n^2)$ memory. Jacobi $O(n^3)$ per sweep, about ten sweeps.
  The condition number is $O(m n^2)$ per sweep and decomposes twice, three times for a square
  matrix judged by its rows. Each sweep is applied in rounds of disjoint pairs, with array
  operations. On random matrices on a desktop CPU the eigendecomposition took 0.4 s at
  $n = 100$ and 5 s at $n = 200$, and the condition number 1 s and 6 s: meant for orders up to
  a few hundred.

## Usage

```python
--8<-- "docs/examples/linear_algebra/decompositions.py"
```

## Use cases

Correlated random samples from a covariance matrix (Cholesky), principal axes of a covariance
(eigendecomposition), and warning of an ill-conditioned system before solving it.

### When to use which

| Situation | Use | Why |
|---|---|---|
| Positive definite covariance, fastest factor | `cholesky_decomposition` | One pass |
| Semi-definite covariance, or a symmetric root | `matrix_square_root` | Accepts zero eigenvalues |
| Variances along principal directions | `symmetric_eigendecomposition` | Gives the axes |
| Is the system safe to solve? | `condition_number` | Digits lost are about $\log_{10}\kappa$ |

## API reference

::: puremaths.linear_algebra.decompositions
