# Releasing

The version lives in one place: `__version__` in `src/visiometry/__init__.py`.

## Local check (nothing is uploaded)

```bash
pip install build twine
python -m build --outdir wheelhouse          # sdist + wheel
python -m twine check --strict wheelhouse/*  # metadata / README rendering

# install the wheel in a fresh venv and run the tests against it
python -m venv .venv-check
.venv-check/Scripts/python -m pip install "wheelhouse/visiometry-0.1.0-py3-none-any.whl[image,gui]" pytest
cd .. && <project>/.venv-check/Scripts/python -m pytest <project>/tests   # outside the source tree
```

`wheelhouse/` is used instead of `dist/` because `dist/` holds the PyInstaller exe,
which must never be uploaded.

## Before the first upload

1. Check that the name is free: https://pypi.org/project/visiometry
2. Push the code to GitHub; fill in `[project.urls]` in `pyproject.toml`.
3. Replace the relative links in `README.md` (`benchmarks/RESULTS.md`,
   `benchmarks/SPEED.md`) with absolute GitHub links; relative links are broken on
   the PyPI page.
4. Optional: add an e-mail to `authors` in `pyproject.toml` (it becomes public).

## Upload

Recommended: trusted publishing (no token). On pypi.org add a trusted publisher
for the repository, workflow `publish.yml`, environment `pypi`. Then:

1. Set `__version__`, move the CHANGELOG entry from "unreleased" to the date.
2. Commit, tag `v0.1.0`, publish a GitHub release → `.github/workflows/publish.yml`
   builds, checks and uploads.

Try it on TestPyPI first if unsure (`twine upload --repository testpypi wheelhouse/*`).
A version number can never be uploaded twice.

The Windows exe (`dist/visiometry-gui.exe`) goes to the GitHub release as an
attachment, not to PyPI.
