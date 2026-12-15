# Spectra and post-processing

A finished excitation becomes a `Spectra` object, through `calc.to_spectra(index)` or `Spectra.load(path)`. Several of them form a `Spectras` collection. Both rebuild spectra from stored data without rerunning any SCF.

## Getting a spectrum

```python
spectra = calc.to_spectra(index=0)
energy, intensity = spectra.get_mbxas_spectra(sigma=0.5, erange=(525, 560))
```

| Argument | Meaning |
|---|---|
| `sigma` | Gaussian standard deviation in eV; each peak has unit area times its stick intensity |
| `erange`, `npoints` | energy grid in eV, either `(min, max)` or explicit points |
| `f_order` | highest many-body order: 1 (default), 2, or 3; see [method.md](method.md#many-body-orders) |
| `axis` | `None` for the isotropic average, or 0, 1, 2 for one Cartesian polarization |
| `photon_energy_weighting` | `True` (default) returns `omega * |M|^2`; `False` returns `|M|^2` |
| `tol` | convergence threshold of the adaptive f2/f3 searches |

`PySCFMBXAS.get_mbxas_spectra(site, ...)` takes the same arguments and sums the spectra of every excitation at the selected atoms on a shared grid. `Spectras.get_mbxas_spectra(...)` averages over its members by default; pass `average=False` to sum.

Higher orders cost more: f2 grows with the number of occupied and virtual orbitals, and f3 much faster. Restrict `erange` to the region of interest, which also limits which configurations are searched.

## Decompositions

```python
data = spectra.get_mbxas_decomposition(f_order=3, sigma=0.5, erange=(525, 600))
spectra.print_mbxas_summary(data)
spectra.plot_mbxas_decomposition(f_order=3, sigma=0.5, erange=(525, 600))
```

The decomposition returns, on one energy grid, each order on its own (f1, f2, f3), their running sums, the shake-up and shake-down parts of each order above f1, and integrated values. Its `overlap` entry reports how much of the available determinant overlap the included orders capture; this is a convergence check for the order truncation, not a factor to rescale spectra by. `Spectras.get_mbxas_decomposition` aggregates the same fields over a collection.

## Other tools

- `Spectra.get_orbital_rearrangement()` matches GS and FCH orbitals one to one by overlap and `plot_orbital_rearrangement()` draws the result, to visualize how the valence orbitals relax around the core hole.
- `Spectras` supports selection by atom label, indexing and slicing, and structural alignment of the members (with the optional `sea_urchin` package).
- `save(path)` and `load(path)` store and restore `Spectra` and `Spectras` as HDF5.

## Comparing with mbxas-qe

`mbxas-qe` is the plane-wave implementation of the same method in Quantum ESPRESSO. PyMBXAS uses the same determinant formulas and the same organization of many-body orders; `tests/test_qe_order_parity.py` checks them term by term. To compare spectra:

- pass `photon_energy_weighting=False`, because `mbxas-qe` reports `|M|^2` sticks;
- QE broadens the excited and spectator channels separately with width `sigma` and convolves them, so its spectrum corresponds to a PyMBXAS `sigma` larger by `sqrt(2)`;
- for satellites, raise QE's `EHIGH` to at least 40 eV, since the default ends the spectral grid 10 eV above the highest band and truncates f2 and f3.

Remaining differences come from the representation: QE uses a pseudopotential core hole shared by both spins, periodic boxes, and plane waves, while PyMBXAS uses an all-electron core hole in one spin channel and a finite Gaussian basis.

An H2O oxygen K-edge comparison with PBE (QE in a 15 Å box; PyMBXAS with two Gaussian basis sets):

| Quantity | QE | aug-cc-pVTZ | def2-TZVPD |
|---|---|---|---|
| `|det(A)|^2`, both spins | 0.7672 | 0.7668 | 0.7669 |
| Second f1 peak above the first | 1.80 eV | 1.74 eV | 1.74 eV |
| First/second f1 peak height | 0.45 | 0.49 | 0.48 |
| f2/f1, 529.5-625 eV | 0.139 | 0.154 | 0.184 |
| f3/f1, 529.5-625 eV | 0.0053 | 0.0063 | 0.0040 |

The f2/f1 difference between the two Gaussian bases is as large as the difference from QE. Features more than about 5 eV above the edge lie in the continuum, which both codes represent with discrete states, and are not compared.
