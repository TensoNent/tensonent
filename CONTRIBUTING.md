# Contributing to TensoNent

To report a bug, [open an issue](https://github.com/TensoNent/tensonent/issues/new)
with a minimal example, the expected and actual output, and your Python and
NumPy versions.

## Local setup

Fork the project, create a branch from `master`, and work from the repository
root. Use Python 3.11 or newer.

```sh
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS and Linux
or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Install the project in
editable mode with the test, documentation and development tools.

```sh
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

For a test-only environment, use `python -m pip install -e ".[test]"`.

## Checks

Add a regression test for bug fixes. Compare the shape and numerical values
against an independent result. Use exact comparisons for integer arrays and
an explicit tolerance for floating-point approximations.

```sh
python -m pytest --cov
python -m ruff check .
python -m ruff format --check .
python -m pylint tensonent tests
```

The test suite checks line and branch coverage. Use `python -m ruff format .`
to format changed Python code.

## Documentation and packaging

Run the documentation examples and build the HTML reference. Open
`docs/build/html/index.html` to review the result.

```sh
python -m sphinx -W -b doctest docs/source docs/build/doctest
python -m sphinx -W -b html docs/source docs/build/html
python -m build
python -m twine check --strict dist/*
```

The version and dependencies live in `pyproject.toml`. Reinstall the editable
package after changing its metadata so Sphinx reads the updated version.
The build produces a source archive and a wheel in `dist/`. CI also tests
installation of the wheel in a fresh environment.

## Pull requests

Open a pull request against `master` with a summary and your test results.
Update examples when the public API changes. Contributions are licensed
under the [MIT license](LICENSE).
