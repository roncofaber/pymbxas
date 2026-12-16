# PyMBXAS documentation

PyMBXAS computes molecular K-edge X-ray absorption spectra with the many-body determinant (MBXAS) method, using PySCF for the electronic structure and ASE for structures.

| Document | Read it to learn |
|---|---|
| [architecture.md](architecture.md) | How the package is organized, the main objects, how data flows from a structure to a spectrum, and what is saved to disk |
| [method.md](method.md) | What is calculated: the GS, FCH and XCH states, state tracking, the transition amplitude, energy alignment, intensity, and the main approximations |
| [many-body.md](many-body.md) | Shake-up and shake-down satellites, the spectator spin channel, how configurations are selected, and the captured-overlap check |
| [spectra.md](spectra.md) | How to turn results into spectra: many-body orders, broadening, intensity conventions, decompositions, comparison with `mbxas-qe`, a benchmark against experiment, and timings |

The [README](../README.md) has installation, a quick start, and the configuration classes.
