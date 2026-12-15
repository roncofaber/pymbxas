---
name: release
description: Use when asked to release or bump the version of PyMBXAS - version, citation, changelog and the release pull request.
---

# Prepare a release

1. Set `__version__` and `__date__` in `pymbxas/__init__.py` (the single source; `setup.cfg` reads it) and the same version and date in `CITATION.cff`.
2. In `CHANGELOG.md`, turn `[Unreleased]` into `## [X.Y.Z] - YYYY-MM-DD` and start an empty `[Unreleased]`.
3. Run the full suite (skill `run-checks`).
4. Open a pull request from `dev` to `main`; its body is a `## Summary` of one-line bullets. The user merges and tags.
