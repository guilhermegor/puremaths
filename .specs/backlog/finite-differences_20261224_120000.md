# Work ledger — finite differences (#18)

Branch `feat/18-finite-differences`.

## Done

- [x] `numerical/differentiation.py`: forward, backward, central, second derivative,
      Richardson extrapolation and `optimal_step`, with tests, study page and example.

## Decisions

- The step follows each formula's own order, `eps**(1/(d+p))`; the cube root the issue names is
  the central-difference case and the default of `optimal_step`.
- Overflowing or underflowing quotients raise `ArithmeticError`. Cancellation (a step far below
  the optimum) cannot be detected and is documented.
