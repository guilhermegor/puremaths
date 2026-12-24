# Work ledger — reject complex callback values (#81)

Branch `fix/81-complex-callback-value`.

## Done

- [x] `_evaluate` raises `TypeError` for a complex callback value, Python or NumPy; tests,
      `Raises` sections and study page.

## Open

None here. The root finding, quadrature and least-squares modules check their own callbacks.

## Decisions

- A zero imaginary part is refused: the type decides, not the value.
