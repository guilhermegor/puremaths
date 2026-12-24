# AGENTS.md — `puremaths.numerical`

Rules for this section only. Layers, errors, the numerical contract and sharing are in the
[architecture page](../../../docs/architecture.md); parameter names are in
[Naming parameters](../../../docs/contributing.md#naming-parameters). Items marked **proposed**
await the owner (#75).

- One function per method. Methods that answer the same question share signature and result
  type, so one replaces another (**proposed** shapes).
- A solver that returns a result object reports `converged=False`; one that returns a bare value
  raises when it cannot reach its tolerance (**proposed**).
- Every iteration has a limit, and every tolerance is validated.
- A callable's NaN or wrongly shaped output raises; it is never read as a number.
- Solve linear systems with `puremaths.linear_algebra`, never a local copy. The solvers in review
  still carry their own.
- Helpers shared by several modules here (finite differences, option checks) go in a private
  module of this folder (**proposed**).
- `numerical` and `special` do not import each other.
