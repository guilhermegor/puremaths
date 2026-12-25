# Sequences

Exact Fibonacci numbers with Python integers. The module sits in the `numerical` layer.

## Theory

$F_0 = 0$, $F_1 = 1$ and $F_n = F_{n-1} + F_{n-2}$. Two identities jump from index $k$ to $2k$:

$$F_{2k} = F_k (2 F_{k+1} - F_k), \qquad F_{2k+1} = F_k^2 + F_{k+1}^2$$

## From formula to code

- The bits of $n$ are read from the most significant one; each bit applies one doubling to the
  pair $(F_k, F_{k+1})$, and a 1 bit also advances by one. No recursion.
- **Time and space.** $F_n$ has about $0.694 n$ bits, so memory is $O(n)$ bits. There are
  $O(\log n)$ steps whose operands double in length, so the time is $O(M(n))$, the cost of one
  multiplication of $n$-bit numbers (Karatsuba in CPython, $O(n^{1.585})$). Adding term by term
  takes $O(n^2)$ bit operations.
- **No closed form.** Binet's $\varphi^n / \sqrt5$ in double precision is first wrong at
  $n = 71$ and overflows at $n = 1475$.
- Negative $n$ raises `ValueError`; `bool` and `float` raise `TypeError`. A NumPy integer is
  accepted.

## Usage

```python
--8<-- "docs/examples/numerical/sequences.py"
```

## Use cases

Exact large terms for tests of big-integer code, and step sizes for Fibonacci search.

## API reference

::: puremaths.numerical.sequences
