# **Usage**

Examples for installing and using this library.

> **See also:** [API Reference](api/index.md)

---

## Installation

```bash
pip install puremaths
```

Or with Poetry:

```bash
poetry add puremaths
```

The only runtime dependency is `numpy`, used as an array container. Every algorithm is
written by hand in this package.

---

## Basic usage

The public modules land one roadmap issue at a time; until the first one ships, the
package exposes only its version:

```python
import puremaths

print(puremaths.__version__)
```

### Accepted inputs

Functions that take a vector accept a `list`, a `tuple`, nested lists, a `range` or a
`numpy.ndarray`, and return `numpy.ndarray` (scalars stay `float`). A `dict` or a `set` is
rejected with `TypeError`: a set has no order, and a dict is ambiguous between its keys and
its values, so pass `list(d.values())` explicitly.

---

## Running tests

```bash
poe unit_tests         # unit tests only
poe integration_tests  # integration tests only
poe test_cov           # unit tests + coverage report + badge
```

---

## Linting and formatting

```bash
poe lint          # ruff check + ruff format + codespell + pydocstyle
```

---

## Publishing to PyPI

Two GitHub Actions workflows handle releases (present when the repo has a GitHub remote):

- **`release-test-pypi.yaml`** — publish to [Test PyPI](https://test.pypi.org) first.
- **`release-pypi.yaml`** — publish to [PyPI](https://pypi.org) and cut a GitHub release.

Trigger either from the **Actions** tab (`workflow_dispatch`) with the version to release.
Both gate on the new version being greater than the latest already published, build with
Poetry, and publish through OIDC trusted publishing, so no token secrets are needed.

Configure once, on each index (pypi.org and test.pypi.org), a pending publisher:

- PyPI: workflow `release-pypi.yaml`, environment `release-pypi`.
- Test PyPI: workflow `release-test-pypi.yaml`, environment `release-test-pypi`.

After the first `release-pypi.yaml` run creates the `gh-pages` branch, run `poe enable_pages`
once to serve the docs.
