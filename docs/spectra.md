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

`PySCFMBXAS.get_mbxas_spectra(site, ...)` takes the same arguments and sums the selected atoms on a shared grid. The excitations of one atom form one site spectrum covering both 1s electrons ([method](method.md#intensity-and-broadening)): the channels of a closed-shell site are averaged, and an open-shell site is the sum of its alpha and beta excitations, which must both be present. A single `Spectra` of an open-shell excitation holds one channel only. `Spectras.get_mbxas_spectra(...)` combines its members into sites the same way and averages over sites by default; pass `average=False` to sum.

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
- `Spectras` supports selection by atom label, indexing and slicing, and structural alignment of the members with congrust (`pip install pymbxas[align]`): `align_spectras_to_structure(reference)` and `align_labels_to_mean_structures()` move each member's structure, orbitals and amplitudes onto a reference or onto its label's mean structure. Atoms pair by element, or by `labels` to tell chemically different atoms of one element apart; `invert=True` (default) also matches mirror images.
- `pymbxas.explorer.clustering.cluster` clusters samples with HDBSCAN, optionally on a UMAP embedding (`umap-learn`), and `order_labels` numbers the clusters by mean energy.
- `Spectra.gs_energy`, `fch_energy` and `xch_energy` are the total energies (eV), and `ionization_energy` is the Delta-SCF core ionization energy $E_\text{FCH} - E_\text{GS}$; transitions above it lie in the continuum. Older files give None for the FCH and XCH energies.
- `save(path)` and `load(path)` store and restore `Spectra` and `Spectras` as HDF5.

## Comparing with mbxas-qe

`mbxas-qe` is the plane-wave implementation of the same method in Quantum ESPRESSO. PyMBXAS uses the same determinant formulas and the same organization of many-body orders; `tests/test_qe_order_parity.py` checks them term by term. To compare spectra:

- pass `photon_energy_weighting=False`, because `mbxas-qe` reports `|M|^2` sticks;
- QE broadens the excited and spectator channels separately with width `sigma` and convolves them, so its spectrum corresponds to a PyMBXAS `sigma` larger by `sqrt(2)`;
- for satellites, raise QE's `EHIGH` to at least 40 eV, since the default ends the spectral grid 10 eV above the highest band and truncates f2 and f3.

`mbxas-qe` represents the core hole with a pseudopotential, which has no exchange interaction with the excited electron, so `spin_purification` has no counterpart there; set it to `False` when comparing. Remaining differences come from the representation: QE uses a pseudopotential core hole shared by both spins, periodic boxes, and plane waves, while PyMBXAS uses an all-electron core hole in one spin channel and a finite Gaussian basis.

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

The first K-edge peak of 13 small molecules, compared with the experimental values compiled in Table 1 of Hait and Head-Gordon (J. Phys. Chem. Lett. 11, 775 (2020), https://doi.org/10.1021/acs.jpclett.9b03661). Each site is a single GS, FCH and XCH calculation in the beta channel, with aug-cc-pCVTZ on C, N, O and F and aug-cc-pVTZ on H (from the Basis Set Exchange), ASE's reference geometries, density fitting and default SCF settings. SCAN uses `grid_level=5`. The table lists the computed lowest transition minus experiment, in eV, for `xch_reference="lumo"` with `spin_purification=False`, the default (lumo with spin purification), and `xch_reference="density"` without purification.

| Molecule | Edge | Expt. (eV) | PBE lumo | PBE lumo, purified | PBE density | SCAN lumo | SCAN lumo, purified | SCAN density |
|---|---|---|---|---|---|---|---|---|
| H2O | O | 534.0 | -1.64 | -1.44 | -2.19 | -0.59 | -0.34 | -1.20 |
| NH3 | N | 400.8 | -1.51 | -1.34 | -1.97 | -0.54 | -0.33 | -1.06 |
| CO | C | 287.4 | -1.93 | -1.32 | -2.44 | -1.11 | -0.38 | -1.63 |
| CO | O | 534.2 | -1.79 | -1.61 | -2.38 | -1.00 | -0.76 | -1.61 |
| N2 | N | 400.9 | -1.75 | -1.39 | -2.30 | -0.95 | -0.48 | -1.52 |
| HF | F | 687.4 | -1.92 | -1.72 | -2.75 | -0.78 | -0.51 | -1.50 |
| HCN | C | 286.4 | -1.34 | -1.06 | -1.85 | -0.59 | -0.25 | -1.11 |
| HCN | N | 399.7 | -1.48 | -1.19 | -2.02 | -0.73 | -0.38 | -1.33 |
| C2H4 | C | 284.7 | -0.97 | -0.78 | -1.38 | -0.35 | -0.13 | -0.78 |
| H2CO | C | 285.6 | -1.19 | -0.82 | -1.63 | -0.43 | -0.01 | -0.89 |
| H2CO | O | 530.8 | -1.40 | -1.21 | -1.86 | -0.70 | -0.46 | -1.18 |
| CO2 | C | 290.8 | -2.31 | -1.77 | -2.70 | -1.27 | -0.58 | -1.69 |
| CO2 | O | 535.4 | -1.69 | -1.55 | -2.15 | -0.78 | -0.61 | -1.22 |
| **Mean error** | | | -1.61 | -1.32 | -2.12 | -0.75 | -0.40 | -1.29 |
| **Standard deviation** | | | 0.35 | 0.31 | 0.40 | 0.27 | 0.20 | 0.29 |

Other functionals and UHF on the same set, with the wall time for all 13 sites on the GPU (including the triplet XCH for spin purification):

| Method | Mean error | SD | Mean error, purified | SD, purified | Wall time |
|---|---|---|---|---|---|
| PBE | -1.61 | 0.35 | -1.32 | 0.31 | 44 s |
| B3LYP | -0.79 | 0.34 | -0.50 | 0.33 | 44 s |
| SCAN, `grid_level=5` | -0.75 | 0.27 | -0.40 | 0.20 | 148 s |
| r2SCAN, default grid | -0.77 | 0.28 | -0.43 | 0.22 | 72 s |
| r2SCAN, `grid_level=5` | -0.77 | 0.28 | -0.43 | 0.22 | 135 s |
| CAM-B3LYP | -0.79 | 0.30 | -0.49 | 0.28 | 49 s |
| ωB97X | -0.42 | 0.34 | -0.17 | 0.32 | 51 s |
| ωB97X-V | -0.37 | 0.32 | -0.11 | 0.30 | 141 s |
| UHF (11 sites) | -0.54 | 0.55 | -0.16 | 0.73 | 37 s; FCH failed for the CO and HCN carbon edges |

- r2SCAN and SCAN give the smallest spread, which matters most for comparing edges between molecules. ωB97X and ωB97X-V have smaller mean errors but a larger spread, and they describe the region above the first peak better ([Spectral shape](#spectral-shape)).
- SCAN and r2SCAN are the most accurate of the semilocal functionals. r2SCAN gives the same results with the default grid as with `grid_level=5` and runs twice as fast as SCAN, so it is the better choice of the two (r2SCAN: Furness et al., J. Phys. Chem. Lett. 11, 8208 (2020), https://doi.org/10.1021/acs.jpclett.0c02405).
- UKS is preferable to UHF: UHF errors spread over more than 2 eV (SD 0.55-0.73 eV), and the carbon-edge FCH of CO and HCN did not converge.
- Spin purification raises each site by 0.17-0.73 eV with SCAN (0.13-0.61 eV with PBE). The shift is largest for the carbon edges of CO and CO2 (about 0.7 eV) and about 0.2 eV for most oxygen edges. It reduces both the mean error and the spread for every functional, but not for UHF.
- `xch_reference="density"` lowers every transition by a further 0.4-0.8 eV and leaves the spread unchanged, so it does not improve relative positions between molecules either.
- Scalar relativity, off in these runs, raises the values by about 0.1 eV (C) to 0.6 eV (F). Spin-pure ROKS with SCAN and the same basis reaches a root-mean-square error of about 0.3 eV on a larger set that includes these molecules (same reference).

**Basis set and relativity.** The same 13 sites with r2SCAN, spin purification and the default grid, varying the basis on C, N, O and F (H in parentheses):

| Basis | Mean error (eV) | SD (eV) |
|---|---|---|
| def2-SVPD (the default) | +1.81 | 0.30 |
| def2-TZVPD | +0.04 | 0.23 |
| aug-cc-pCVDZ (aug-cc-pVDZ) | +0.79 | 0.21 |
| pcX-1 (pcseg-1) | -0.38 | 0.32 |
| aug-pcX-1 (aug-pcseg-1) | -0.43 | 0.22 |
| aug-pcX-2 (aug-pcseg-2) | -0.53 | 0.24 |
| aug-cc-pCVTZ (aug-cc-pVTZ) | -0.43 | 0.22 |
| aug-pcX-1 (aug-pcseg-1), `x2c=True` | -0.18 | 0.20 |
| aug-cc-pCVTZ (aug-cc-pVTZ), `x2c=True` | -0.20 | 0.19 |

- Bases without extra core functions underestimate core-hole relaxation and place edges too high: by 1.8 eV for def2-SVPD. The near-zero mean error of def2-TZVPD is likely a cancellation of errors and should not be relied on for other systems.
- aug-pcX-1 reproduces aug-cc-pCVTZ with about half the basis functions. `core_valence_basis(structure)` builds this choice.
- X2C raises the edges by 0.09-0.11 eV (C), 0.19-0.21 eV (N), 0.34-0.39 eV (O) and 0.58-0.64 eV (F), and adds no measurable cost.
- In H2O and NH3 the lowest transition is weaker than the next one, so the peak assignment there is less certain.

The same setup with r2SCAN, both spin channels and no spin purification was applied to the open-shell NO (N and O edges, doublet) and O2 (O edge, triplet), against gas-phase spectra from A. P. Hitchcock's Gas Phase Core Excitation Database (McMaster University). The first peak of the summed alpha and beta spectra lies 1.2 eV (NO, N), 1.1 eV (NO, O) and 0.3 eV (O2) below experiment with `xch_reference="lumo"`, comparable to closed-shell CO and N2 without purification (1.0-1.2 eV below). `"density"` lowers transitions into π* by 0.5-0.7 eV in open- and closed-shell molecules alike. The two references differ by 1.5 eV for the O2 alpha-hole spectrum, whose lowest empty alpha orbital is σ*.

## Spectral shape

The full K-edge spectra of CO, N2, H2O, C2H4, CO2 and H2CO were compared with the absolute oscillator strengths of the gas-phase electron energy-loss spectra of the Hitchcock group (0.7 eV resolution; Hitchcock and Mancini, J. Electron Spectrosc. Relat. Phenom. 67, 1 (1994), https://doi.org/10.1016/0368-2048(94)87001-2). Geometries are the unrelaxed G2 structures from `ase.build.molecule`. The calculations use aug-pcX-1 (aug-pcseg-1 on H) with two extra diffuse shells, spin purification, f1+f2, and Gaussians of 0.7 eV full width; each calculated spectrum is shifted onto the measured first peak and scaled to $df/dE$ ([method](method.md#intensity-and-broadening)).

![Calculated and measured K-edge spectra](figures/spectral_shape.png)

- The first (π*) peak has the right shape and an integrated intensity 1.0-1.5 times the measured one for every functional and basis tested. Measured peaks are broader because they contain vibrational structure, which a single geometry does not.
- Features between the first peak and the ionization threshold, mostly Rydberg states, appear 2-5 eV too high with r2SCAN. Every peak above the first takes its energy from an FCH orbital energy plus the rigid XCH shift ([method](method.md#energies)). The compact π* orbital is overbound in the FCH relative to diffuse orbitals: for N2, $-\varepsilon_\text{LUMO}$ is 15.2 eV, while $E_\text{FCH} - E_\text{XCH}$ is 9.6 eV and the measured ionization threshold lies 9.07 eV above π*. The shift that places π* correctly therefore pushes the Rydberg states up, above the ionization threshold in N2, where the first measured Rydberg state lies 5.28 eV above π* (Chen, Ma, and Sette, Phys. Rev. A 40, 6737 (1989), https://doi.org/10.1103/PhysRevA.40.6737). Extra diffuse functions, aug-pcX-2 and the plane-wave mbxas-qe give the same spacing. Exact exchange reduces the error by about 1 eV with B3LYP and 2 eV with CAM-B3LYP and ωB97X. With PBE, `delta_scf_states=8` ([method](method.md#energies)) places the first four N2 Rydberg states within 0.1-0.4 eV of experiment; two close-lying states of the eight do not converge and keep their orbital energies.
- Above the ionization threshold the measured continuum is smooth, while a finite Gaussian basis gives discrete states.
- f2 shake-up changes these spectra little within 20 eV of the edge.
- For positions of the first peak across molecules, use r2SCAN; for structure above it, a range-separated hybrid such as ωB97X is better.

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
- Spin purification, on by default for closed-shell molecules, adds one SCF per site, about 10-30% of the wall time.
- An SCF that does not converge costs the most: each FCH or XCH stage runs up to `max_cycles` iterations (100 by default) before failing.
