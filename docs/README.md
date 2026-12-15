# PyMBXAS documentation

PyMBXAS computes molecular K-edge X-ray absorption spectra with the many-body determinant (MBXAS) method, using PySCF for the electronic structure and ASE for structures.

| Document | Read it to learn |
|---|---|
| [architecture.md](architecture.md) | How the package is organized, the main objects, how data flows from a structure to a spectrum, and what is saved to disk |
| [method.md](method.md) | What is calculated: the GS, FCH, and XCH states, the transition amplitude, energy alignment, units, and the main approximations |
| [spectra.md](spectra.md) | How to turn results into spectra: many-body orders, broadening, intensity conventions, decompositions, and comparison with `mbxas-qe` |

The [README](../README.md) has installation, a quick start, and the configuration classes.
