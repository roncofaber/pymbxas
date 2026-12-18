# Architecture

## Package layout

```
pymbxas/
  config.py            configuration classes (CalculationConfig, SCFConfig, ...)
  calculators/
    pyscf.py           PySCFMBXAS: entry point, owns the ground state
    excitation.py      Excitation: one core excitation (FCH, XCH, amplitudes)
    maxvol.py          maximum-volume occupation tracking for constrained SCF
    roks.py            restricted open-shell Kohn-Sham solver for the XCH energy
  mbxas/
    mbxas.py           overlap matrices, A and K, one-body amplitudes
    shakeup.py         higher-order (f2, f3) amplitudes and overlap sticks
    broaden.py         Gaussian broadening
  spectra.py           Spectra: post-processing for one excitation
  spectras.py          Spectras: a collection of Spectra
  plotting.py          optional Matplotlib helpers
  build/               ASE to PySCF conversion, calculator construction, relaxation, alignment
  utils/               core-orbital search, localization, basis helpers
  io/                  HDF5 persistence, logging, SCF snapshots
  cli/, drivers/       the `mbxas` command line tool
  explorer/            work-in-progress ML layer (not on the MBXAS path)
```

## From structure to spectrum

```
ase.Atoms
  -> PySCFMBXAS.run_gs()        ground state (GS), core orbitals localized if needed
  -> PySCFMBXAS.excite(site)    one Excitation per requested atom
       FCH  full core hole      final-state orbitals, energies, dipoles
       XCH  excited core hole   absolute energy alignment (optional)
       MBXAS                    determinant amplitudes for every final orbital
  -> PySCFMBXAS.to_spectra()    Spectra objects, independent of PySCF state
  -> Spectra.get_mbxas_spectra  broadened spectrum (energy in eV, intensity)
```

`run()` runs the ground state if it is missing and then the requested excitations.

## Main objects

**Configuration.** Settings are grouped by what they control. `CalculationConfig` is the electronic model shared by all states (functional, basis, charge, spin). `SCFConfig` holds solver controls and is given separately for GS, FCH, and XCH. `ExcitationConfig` describes the excitation (spin channel, XCH alignment, occupation tracking). `RuntimeConfig` and `LoggingConfig` apply to one execution only. Configurations are validated when created; `.set()` updates a template and `.copy()` makes a variant. A calculator stores its own frozen copy, so editing a template later does not change an existing calculation.

**`PySCFMBXAS`** owns one structure, one electronic model, one ground state, and a list of finished excitations. It can be created from a structure or reopened with `PySCFMBXAS.load(path)`.

**`Excitation`** is one core excitation of one atom in one spin channel. Creating it has no side effects; its `run()` performs FCH, optional XCH, and the amplitude calculation, and raises if anything fails. In a batch, a failed site is logged and skipped, so check `excite()`'s returned outcomes or `len(calc.excitations)`.

**SCF snapshots** (`pyscf_data`) hold only what later steps need: `mol`, `mo_coeff`, `mo_occ`, `mo_energy`, `e_tot`, `nelec`. They are what gets saved and moved between CPU and GPU.

**`Spectra`** carries everything needed to build spectra for one excitation: final-state orbitals and energies, amplitudes, overlaps for both spin channels, and the structure. It never reruns an SCF. **`Spectras`** is a collection with averaging, summation, labels, and structural alignment.

## Files on disk

Calculations and spectra are saved as HDF5 (`.h5`). A calculation file stores the configurations, the ground state, and one group per finished excitation. It is written incrementally: an excitation group is marked complete only after all of its data is written, so an interrupted run can be resumed with `PySCFMBXAS.load()`. The ground state uses PySCF's checkpoint layout, so `pyscf.scf.chkfile.load_scf(path)` also works. Orbital coefficients are read from disk only when first used. Files from version 0.5 and earlier (`.pkl`) cannot be read.

## CPU and GPU

With `RuntimeConfig(device="gpu")` the SCF runs through GPU4PySCF. The determinant and spectrum code always runs on the CPU with NumPy. Timings are in [spectra.md](spectra.md#performance). Importing `gpu4pyscf` does not guarantee that a usable CUDA device exists.

## Logging

PyMBXAS progress goes through Python's `logging` module under the `pymbxas` logger; raw PySCF output goes to a separate stream that can be written to a file. Each GS, FCH, and XCH block in the raw output starts with a header naming the site, stage, spin channel, charge, functional, basis, and device. Library code does not print; only the command line tool and `Spectra.print_mbxas_summary()` write to the terminal.
