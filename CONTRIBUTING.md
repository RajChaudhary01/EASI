# Contributing

Development commands, from `README.md`:

```bash
pip install -e ".[all,dev]"
pytest
ruff check . && ruff format --check .
python scripts/make_pypi_readme.py --check
```

CI runs on Ubuntu, macOS and Windows for Python 3.10, 3.11, 3.12 and 3.13
(`.github/workflows/ci.yml`). Please make sure `pytest`, both `ruff` commands, and
`make_pypi_readme.py --check` pass before opening a pull request (if you edited `README.md`,
regenerate `README.pypi.md` with `python scripts/make_pypi_readme.py`).
