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
| `f_order` | highest many-body order: 1 (default), 2, or 3; see [many-body.md](many-body.md#orders) |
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

## Benchmark against experiment

The first K-edge peak of 13 small molecules, compared with the experimental values compiled in Table 1 of Hait and Head-Gordon (J. Phys. Chem. Lett. 11, 775 (2020), https://doi.org/10.1021/acs.jpclett.9b03661). Each site is a single GS, FCH and XCH calculation with UKS in the beta channel, with aug-cc-pCVTZ on C, N, O and F and aug-cc-pVTZ on H (from the Basis Set Exchange), ASE's reference geometries, and density fitting. SCAN uses `grid_level=5`. The table lists the computed lowest transition minus experiment, in eV, for both XCH references.

| Molecule | Edge | Expt. (eV) | PBE lumo | PBE density | SCAN lumo | SCAN density |
|---|---|---|---|---|---|---|
| H2O | O | 534.0 | -1.64 | -2.19 | -0.59 | -1.20 |
| NH3 | N | 400.8 | -1.51 | -1.97 | -0.54 | -1.06 |
| CO | C | 287.4 | -1.93 | -2.44 | -1.11 | -1.63 |
| CO | O | 534.2 | -1.79 | -2.38 | -1.00 | -1.61 |
| N2 | N | 400.9 | -1.75 | -2.30 | -0.95 | -1.52 |
| HF | F | 687.4 | -1.92 | -2.75 | -0.78 | -1.50 |
| HCN | C | 286.4 | -1.34 | -1.85 | -0.59 | -1.11 |
| HCN | N | 399.7 | -1.48 | -2.02 | -0.73 | -1.33 |
| C2H4 | C | 284.7 | -0.97 | -1.38 | -0.35 | -0.78 |
| H2CO | C | 285.6 | -1.19 | -1.63 | -0.43 | -0.89 |
| H2CO | O | 530.8 | -1.40 | -1.86 | -0.70 | -1.18 |
| CO2 | C | 290.8 | -2.31 | -2.70 | -1.27 | -1.69 |
| CO2 | O | 535.4 | -1.69 | -2.15 | -0.78 | -1.22 |
| **Mean error** | | | -1.61 | -2.12 | -0.75 | -1.29 |
| **Standard deviation** | | | 0.35 | 0.40 | 0.27 | 0.29 |

- SCAN is about 0.9 eV closer to experiment than PBE and has a smaller spread.
- `xch_reference="lumo"` (the default) is closer to experiment. `"density"` lowers every transition by a further 0.4-0.8 eV and leaves the spread unchanged, so it does not improve relative positions between molecules either.
- Every value is below experiment. Two known contributions are missing: scalar relativistic effects, which would raise the values by about 0.1 eV (C) to 0.6 eV (F), and spin purification, since the unrestricted XCH determinant mixes the singlet with the triplet and lies lower. Spin-pure ROKS with SCAN and the same basis reaches a root-mean-square error of about 0.3 eV on a larger set that includes these molecules (same reference).
- In H2O and NH3 the lowest transition is weaker than the next one, so the peak assignment there is less certain.

## Performance

Wall time for one site (GS, FCH, XCH and MBXAS) on one workstation: AMD EPYC 7302P (16 cores, 16 threads used) and an NVIDIA RTX A5500 (24 GB). Totals include process start-up.

| System | Basis functions | CPU exact | CPU density fitting | GPU exact | GPU density fitting |
|---|---|---|---|---|---|
| 13 benchmark sites, PBE, total | 82-210 | 70 s | 78 s | 213 s | 40 s |
| 13 benchmark sites, SCAN, total | 82-210 | 314 s | | 412 s (1 site failed) | 135 s |
| Benzene, C K-edge, aug-cc-pCVTZ | 492 | | 97 s | 107 s | 19 s |
| (H2O)8 test cluster, O K-edge, def2-TZVPD | 464 | 166 s | 112 s | 97 s | 24 s |

- Use the GPU with density fitting (the default). It is 2-7 times faster than the CPU here.
- Without density fitting the GPU is slower than the CPU for small molecules: four-index integrals need double precision, which workstation GPUs such as the RTX A5500 run at a small fraction of their single-precision speed. Data-centre GPUs (A100, H100) do not have this limitation.
- Density fitting changes excitation energies by less than 1 meV with aug-cc-pCVTZ and by up to 4 meV with def2-SVPD; total energies change by a few meV, which cancels in the differences. On the CPU, density fitting saves less, because the exchange-correlation integration on the grid dominates.
- An SCF that does not converge costs the most: each FCH or XCH stage runs up to `diis_cycles` + `mixing_cycles` iterations (50 + 30 by default) before failing.
