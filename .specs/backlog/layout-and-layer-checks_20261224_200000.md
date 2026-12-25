# Ledger: layout, docs and layer checks (#52)

- [x] One definition of a public package (in `tests/unit/test_package_layout.py`)
- [x] A folder with `.py` files and no `__init__.py` fails
- [x] No test folder takes a standard-library name
- [x] Module pages are in `nav:`; in a subpackage that has code, a page without a module fails unless it is a planned placeholder
- [x] Layer order enforced from the table in `docs/architecture.md`

`import-linter` was not added: the split `statistics` rows plus "a new part in no row fails" need
less code as one test, with no new dependency. `bin/check_layer_imports.py` names layers only below
`_internal/`.
