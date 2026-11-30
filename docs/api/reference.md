# **API Reference**

Public interface for this library.

> **See also:** [Usage](../usage.md)

---

## Adding new modules

Place new modules under `src/puremaths/`. Export public symbols from `src/puremaths/__init__.py` so callers can do:

```python
from puremaths import __version__
```

Follow the one-class-per-file convention: utility functions with no shared state belong at module level, not wrapped in a class.

---

## Conventions

| Convention | Rule |
|------------|------|
| Type hints | Required on all public functions, including `-> None` return types |
| Docstrings | NumPy style; explain *why*, not *what* |
| Variable names | Type-prefixed (`str_`, `list_`, `cls_`, `dict_`, …) |
| Testing | `unittest`; one assertion per test; name as `test_<unit>_<scenario>_<expected>` |
