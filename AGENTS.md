# PyMBXAS

Python package for molecular K-edge X-ray absorption spectra with the many-body determinant (MBXAS) method, built on PySCF and ASE. Conda env `pymbxas`; the package version lives in `pymbxas/__init__.py`.

## Rules

- Work on `dev` and reach `main` through a pull request that the user merges.
- A change that alters computed numbers is a physics change: load the `change-method` skill first and run the full test suite before committing.
- A change users can see gets one line under `## [Unreleased]` in `CHANGELOG.md`, saying what changed, not why. A change to computed numbers always gets a `### Changed` line.
- Change something `docs/` describes, update that page in the same change. Keep `docs/` concise and human-readable.
- `mbxas-qe` is private. Its MBXAS formulas, alignment and satellite logic may inform this code and be described; its DFT-routine changes, applications and calculations must not appear in tracked files.
- Plans, reviews and scratch notes go in `dev/` (ignored), never under `docs/`.

## Where things are

| Path | Holds |
|---|---|
| `pymbxas/calculators/pyscf.py` | `PySCFMBXAS`, the entry point; owns the ground state |
| `pymbxas/calculators/excitation.py` | `Excitation`: FCH, XCH and amplitudes for one site |
| `pymbxas/calculators/maxvol.py` | Occupation tracking for constrained SCF |
| `pymbxas/mbxas/` | Overlaps, determinant amplitudes, shake-up orders, broadening |
| `pymbxas/spectra.py`, `spectras.py` | Post-processing: spectra, decompositions, plots |
| `pymbxas/config.py` | Configuration classes |
| `pymbxas/io/h5.py` | HDF5 checkpoints; the only module that imports h5py |
| `tests/` | Physics, determinant-algebra, mbxas-qe parity and HDF5 tests |
| `docs/` | Architecture, method and spectra guides: start at `docs/README.md` |

## Skills

Workflows are in `.agents/skills/`, one folder per skill with its `SKILL.md`.

| Skill | Use when |
|---|---|
| `run-checks` | Running the tests, locally or on a GPU host |
| `change-method` | Touching `mbxas/`, `calculators/`, `build/`, `utils/orbitals.py` or the spectrum assembly in `spectra.py` |
| `release` | Preparing a release |
