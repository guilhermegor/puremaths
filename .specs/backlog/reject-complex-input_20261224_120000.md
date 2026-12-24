# Work ledger — reject complex array input (#74)

Branch `fix/74-reject-complex-input`.

## Done

- [x] `as_float_array` raises `TypeError` for complex arrays, scalars, lists and object arrays.
- [x] Numeric strings keep converting; documented in the docstring and `AGENTS.md`.

## Open

None here. No module on `main` had a local complex check, so none was removed. The ones added
for the interpolation (#54) and quadrature (#19) work become redundant: remove them there.

## Decisions

- A zero imaginary part is still refused: the dtype decides, not the values.
- A list mixing bools and strings (`[True, "1"]`) now raises `ValueError`: the input is read
  once, so NumPy turns the bool into the string `"True"`.
