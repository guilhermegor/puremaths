# **API Reference**

Each module's reference is generated from its docstrings and sits at the end of that module's
page under **Modules**, next to the theory and examples it belongs with. [Reference](reference.md)
indexes every public name and holds the package-level reference.

> **See also:** [Usage](../usage.md)

## Subpackages

| Group | Contents |
|-------|----------|
| [Reference](reference.md) | Every public name, and the package-level reference |
| [Special functions](../special/index.md) | Gamma, beta, their incomplete forms, erf |
| [Numerical methods](../numerical/index.md) | Interpolation, root finding, quadrature, optimization |
| [Probability](../probability/index.md) | Distributions behind one SciPy-style interface |
| [Linear algebra](../linear_algebra/index.md) | Matrix operations over NumPy containers |
| [Statistics](../statistics/index.md) | Descriptive statistics, hypothesis tests, estimation |

## Growing this section

This is a **directory, not a single page**, on purpose. An API reference grows once per shipped
unit, so a single `api.md` becomes the largest page in the repo; splitting it later is trivial
effort but **rots every published deep link** — and permanently, once versioned docs are live,
because `/<version>/api/#anchor` exists forever. The premium for starting as a directory is one
extra file and one nav level, paid once.

When you add pages:

- **Group by the codebase's own top-level split — never invent a parallel taxonomy**
  (e.g. one page per public module, mirroring the package's own split). A reader who knows the package can then guess the URL, and the docs cannot drift from
  a structure they mirror.
- **Depth follows count, not taste.** The real axis picks the sections; volume alone decides
  whether a section needs a second level.
- Prose shared by one group lives once on that group's page, not restated per item.
- **Register every new page in `mkdocs.yml` `nav:` in the same commit.** MkDocs builds an
  unregistered page anyway — it just vanishes from navigation, which is how a page silently goes
  missing (and what the `check_docs_sections.py` gate exists to catch).
