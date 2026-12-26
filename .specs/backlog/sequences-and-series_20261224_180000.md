# Work ledger — sequences and series (#31)

Branch `feat/31-sequences-and-series`.

## Done

- [x] `numerical/sequences.py`: Fibonacci by fast doubling.
- [x] `numerical/series.py`: Taylor coefficients up to order 4, with tests.
- [x] `origin/main` merged; the shared array-input tests cover both functions; a complex
      value of the function is refused.

- [x] Study pages, examples, index and nav.
- [x] PR #107 opened.

## Open

- [ ] Merge PR #107.

## Decisions

- Negative `n` raises `ValueError`; `bool` and `float` raise `TypeError`; NumPy integers are
  accepted since #84.
- Orders above 4 are refused: with the default step, the worst error of `c_4` over `exp`, `sin`
  and `1/(1-x)` (points up to 5, at least 0.5 from the pole) is 1.2e-4, order 6 reaches 7e-3.
- Richardson on the whole stencil was measured and left out: more accurate on smooth points,
  but its larger steps cross the pole of `1/(1-x)` near 0.9.
- With `h=None` every coefficient is checked against half the step (relative 2e-2; floor
  1e-4 of the smaller of the largest coefficient and the largest `|c_j| h_j^j / h_k^k`).
