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
python -m pylint tensonent tests tools/check_dist.py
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
python tools/check_dist.py
```

The version and dependencies live in `pyproject.toml`. Reinstall the editable
package after changing its metadata so Sphinx reads the updated version.
Start with an empty `dist/` directory. The build produces a source archive
and a wheel. The check rejects unexpected files and installs each archive
in its own temporary environment.

## Releases

1. Update the version in `pyproject.toml`, the changelog and compatibility
   notes. Merge the changes into `master` after the `ci` check succeeds.
2. Run [PyPI release](https://github.com/TensoNent/tensonent/actions/workflows/release.yml)
   manually on `master` to test the release process. Download the
   `python-distributions` artifact for inspection. Manual runs skip publication.
3. Before the first release, confirm the project's
   [PyPI Trusted Publisher](https://pypi.org/manage/project/tensonent/settings/publishing/)
   identifies owner `TensoNent`, repository `tensonent`, workflow `release.yml`
   and GitHub environment `pypi`. The environment accepts only version tags
   matching `*.*.*`. No PyPI API token is needed.
4. When ready to publish, create a stable GitHub Release from the verified
   commit on `master`. The tag must match the package version exactly, for
   example `0.2.0` without a prefix. Publishing the release runs CI again
   and uploads the verified distributions to PyPI. Drafts, pre-releases
   and standalone tag pushes do not publish packages.
5. Check the [PyPI release history](https://pypi.org/project/tensonent/#history)
   and install the new version in a clean environment.

## Pull requests

Open a pull request against `master` with a summary and your test results.
Update examples when the public API changes. Contributions are licensed
under the [MIT license](LICENSE).
