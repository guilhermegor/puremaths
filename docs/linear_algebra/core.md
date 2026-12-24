# Core operations

The bottom layer of the package: matrix and vector operations written by hand over NumPy arrays,
replacing `numpy.linalg`. It imports no other subpackage, so solvers here serve `numerical` and
`statistics`.

## Theory

**LU decomposition with partial pivoting** factors a square matrix as $PA = LU$, with $P$ a row
permutation, $L$ unit lower triangular and $U$ upper triangular. Then:

- $Ax = b$ becomes $Ly = Pb$ (forward substitution) and $Ux = y$ (back substitution);
- $\det A = (-1)^s \prod_i u_{ii}$, with $s$ the number of row swaps;
- $A^{-1}$ solves $AX = I$.

The **rank** is the number of pivots Gaussian elimination finds above a tolerance. The **matrix
power** $A^k$ uses $A^{2m} = (A^m)^2$ and $A^{2m+1} = A \cdot A^{2m}$, and $A^{-k} = (A^{-1})^k$.

The **Minkowski distance** is $d_p(a,b) = \left(\sum_i |a_i - b_i|^p\right)^{1/p}$ ($p = 2$ is
Euclidean). The **angle** between vectors is
$\theta = 2\,\operatorname{atan2}(\|\hat a - \hat b\|, \|\hat a + \hat b\|)$, with $\hat a = a/\|a\|$.

## From formula to code

- **Complexity.** The factorisation is $O(n^3)$; each extra right-hand side costs $O(n^2)$.
  Matrix power needs $O(\log k)$ multiplications.
- **The `@` question.** The product is the algorithm here, so `matrix_multiply` builds it from
  rank-one outer products (one loop over the inner dimension, elementwise arithmetic only) and
  nothing in the module calls `@`, `numpy.dot` or `numpy.matmul`.
- **Stability.** Partial pivoting picks the largest entry in the column. A matrix whose smallest
  pivot is at most $\max(n)\cdot\varepsilon\cdot\max|a|$ is reported as singular by `solve` and
  `inverse`; `matrix_rank` uses the same default tolerance, overridable.
- **Limits of the singularity test.** It is relative to the largest entry, so a solvable but
  badly scaled system such as `diag(1e20, 1)` is rejected. Rescale rows and columns first:
  divide each equation (row of $A$ and of $b$) by its largest magnitude, then each column of $A$
  by its largest magnitude, and divide each computed unknown by its column's factor. Rows alone
  are not enough for `[[1e20, 1], [1e20, 2]]`. Pivots can also miss near rank deficiency (a 60x60
  unit upper triangular matrix with $-1$ above the diagonal has all pivots 1), so neither
  `solve` nor `matrix_rank` is a reliable test of near singularity.
- **Multiplier underflow.** Entries some $10^{308}$ apart can underflow an elimination
  multiplier to zero: `determinant([[1e300, 1e300], [1e-300, 0]])` returns 0 instead of $-1$.
- **Determinant.** It has no singularity guard, so do not test singularity with
  `determinant(A) == 0`.
- **False overflow.** `solve` can raise `OverflowError` for a tiny $b$ with an ill-conditioned
  $A$ although $x$ is representable.
- **Guards.** Non-square input, shape mismatches, zero vectors in `angle_between` and a
  Minkowski order below 1 raise `ValueError`, as do NaN, infinite or empty vector inputs.
- **Range.** `solve`, `determinant` and `matrix_rank` scale by a power of two where needed. If
  elimination still overflows they raise `OverflowError`. When a matrix is scaled down, entries
  some $10^{308}$ below the largest can lose precision or become zero. An `add`, `scalar_multiply`, `matrix_multiply`, `solve`,
  `inverse` or `matrix_power` result beyond float64 raises `OverflowError`; `determinant` returns
  `±inf`.

## Usage

```python
--8<-- "docs/examples/linear_algebra/core.py"
```

## Use cases

- Solving normal equations or the Newton step of a multivariate root finder.
- Spotting exactly dependent columns in a design matrix (`matrix_rank`).
- Similarity between feature vectors (`angle_between`, `euclidean_distance`).
- Iterating a transition matrix (`matrix_power`).

### When to use which

| Situation | Use | Why |
|---|---|---|
| Solve for one or more right-hand sides | `solve` | One factorisation, no explicit inverse |
| Need the full inverse | `inverse` | Solves against the identity |
| Count independent rows | `matrix_rank` | Works for non-square; not reliable near singularity |
| Volume scaling or sign | `determinant` | Falls out of the LU pivots |

## API reference

::: puremaths.linear_algebra.core
