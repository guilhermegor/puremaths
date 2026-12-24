# Gamma and beta functions (#10)

Branch `feat/10-gamma-beta`.

## Done

- [x] `special/gamma_beta.py`: gamma, log_gamma, beta, log_beta, regularized lower and upper
      incomplete gamma, regularized incomplete beta.
- [x] Unit tests pinned against closed forms and stdlib `math.gamma` / `math.lgamma`.
- [x] Module page and executed example.

## Open

- [ ] Compare incomplete gamma/beta against `scipy.special.gammainc` / `betainc` once scipy is a
      dev dependency (none is declared yet).
- [ ] `P(a, a)` hits the 10 000 iteration cap near a = 1.74e6 (measured: a = 1.5e6 converges,
      a = 2e6 raises `RuntimeError`); an asymptotic expansion would lift it.
- [ ] Asymptotic `log_beta` for a huge shape: with a = 1 it is off by 1.5 at b = 1e15,
      so `beta` is wrong there and `I_x` refuses shapes above 1e10.

## Decisions

- `float64` with Lanczos g=7, 9 terms; no `Decimal` (approximating methods).
- Arguments after the first are keyword-only, to satisfy ruff `max-positional-args = 1`.
- Oracles are the stdlib and closed forms (binomial sums, `1 - e^-x`, `erf`); scipy is not
  installed.
- `regularized_upper_incomplete_gamma` is a separate function so the tail keeps precision.
