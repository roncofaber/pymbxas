# Contributing to PyMBXAS

## Setup

Use the conda environment `pymbxas` with PySCF, ASE and NumPy, and install the package in editable mode:

```bash
conda run -n pymbxas pip install -e ".[plot,test]"
```

## Tests

```bash
conda run -n pymbxas pytest tests/ -q
```

Run the whole suite before committing changes to `mbxas/`, `calculators/`, `build/` or `utils/orbitals.py`, and add a focused regression test for new behavior. GPU tests skip without CUDA; on a GPU host run `pytest -q tests/test_maxvol_occ.py -k gpu` as well.

## Method

The physics is described in `docs/method.md` and the invariants that keep spectra correct are listed in `.agents/skills/change-method/SKILL.md`. Breaking one gives a plausible but wrong spectrum, not an error.

## Changelog and versions

Add one line under `## [Unreleased]` in `CHANGELOG.md` with every change users can see, under `Added`, `Changed` or `Fixed`. Say what changed, not why or how, and name no internal files or functions. A change to computed numbers always goes under `Changed`.

The version lives in `pymbxas/__init__.py`; update `CITATION.cff` with it.
