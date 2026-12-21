# Changelog

Entries describe what changed for someone using the package. Conventions in `AGENTS.md`.

## [Unreleased]

### Upgrade notes
- Install the `align` extra and replace the sea_urchin `alignment` dictionary with the `invert` and `labels` arguments.
- Select one result with `to_spectra(index=...)` after resuming a checkpoint from 0.8.2 or earlier: its XCH sites are recomputed next to the old ones.

### Added
- `relax()` relaxes a structure in the ground state through `pyscf.geomopt`
- `pymbxas.explorer.clustering` clusters samples with HDBSCAN, optionally on a UMAP embedding
- `ExcitationConfig(xch_method="roks")` computes a spin-pure XCH energy with restricted open-shell Kohn-Sham
- `SCFConfig(level_shift=...)` adds a level-shifted DIIS stage to the constrained-SCF recovery
- `mbxas["xch_orbital_weights"]` records the FCH-orbital composition of the XCH excited electron
- `Spectra.fch_energy`, `Spectra.xch_energy` and `Spectra.ionization_energy` (Delta-SCF), stored in the HDF5 file

### Changed
- XCH and its triplet track the FCH occupied orbitals and place the added electron in the lowest empty orbital at self-consistency; XCH energies drop where relaxation reorders the lowest FCH virtuals
- Structural alignment of `Spectra` and `Spectras` uses congrust instead of sea_urchin
- The XCH SCF ends with a second-order stage by default (`XCH_SCF_DEFAULT`, 150 cycles), accepted only with the added electron in the lowest empty orbital; XCH states that failed to converge now converge

### Removed
- `pymbxas.md` and `pymbxas.tools`; use `relax()` for relaxation and `pyscf.md` for molecular dynamics
- `Spectra.align_to_reference`; use `align_to`

### Fixed
- `to_spectra()` raises a clear error when no excitation completed

## [0.8.2] - 2026-12-16

### Upgrade notes
- Halve closed-shell intensities when comparing with spectra from 0.8.1 or earlier.
- Excite open-shell sites in both spin channels (`channel="auto"`) before combining their spectra.

### Added
- `CalculationConfig.x2c` adds scalar relativity with spin-free X2C
- `CalculationConfig.basis` accepts a mapping of element to basis name
- `core_valence_basis()` returns aug-pcX-n with aug-pcseg-n for elements pcX does not define
- `basis-set-exchange` is a dependency
- `ExcitationConfig.delta_scf_states` recomputes bright bound final states by ΔSCF (experimental, off by default)

### Changed
- Spectra cover both 1s electrons of an atom: closed-shell intensities double and $df/dE$ is 2 times the spectrum
- `ExcitationConfig.channel` defaults to `"auto"`, which excites beta in closed-shell and both channels in open-shell molecules; `"both"` excites both
- `get_mbxas_spectra` and `Spectras` sum the alpha and beta excitations of an open-shell site and average the channels of a closed-shell site
- Spin purification is on by default for closed-shell XCH calculations; `ExcitationConfig.spin_purification` defaults to `None` (automatic)

### Fixed
- Exciting the alpha channel of a doublet no longer fails with a PySCF `magmom` error

## [0.8.1] - 2026-12-15

### Upgrade notes
- Remove `localization` from `CalculationConfig` calls; core orbitals are always localized with IBO.
- Remove `mixing_cycles` and `level_shift` from `SCFConfig` calls.
- Install PySCF 2.15.1 or later, and GPU4PySCF 1.9.3 or later for GPU runs.

### Added
- `ExcitationConfig.spin_purification` aligns spectra to the spin-purified singlet XCH energy
- `CalculationConfig.density_fit` selects density fitting or exact two-electron integrals

### Changed
- FCH and XCH converge to 1e-7 Ha by default instead of 1e-9 Ha; computed energies change by under 1 meV
- `max_cycles` bounds the total FCH and XCH iterations; the fallback stage restarts DIIS with damping and no level shift
- Density fitting is on by default for molecular calculations; excitation energies change by a few meV at most
- The `localization` setting and Boys localization were removed
- Only elements with several atoms have their core orbitals localized, each element separately with IBO

### Fixed
- Core orbitals are found by overlap with a minimal-basis 1s, so core-valence bases such as aug-cc-pCVTZ and pcX work

## [0.8.0] - 2026-12-15

### Upgrade notes
- Regenerate calculation checkpoints written by 0.7.x or earlier.
- Rerun results stored as `.pkl` files, which can no longer be loaded.
- Pass the electronic model as `CalculationConfig`, solver settings as `SCFConfig` and excitation settings as `ExcitationConfig`.

### Added
- Configuration classes for the electronic model, per-state SCF, excitation, runtime, logging and checkpoints, with validated `.set()` and `.copy()`
- The `mbxas` command line tool is installed with the package
- Optional install extras `pymbxas[plot]`, `pymbxas[gpu]` and `pymbxas[ml]`
- Saved calculations can be reopened with `.load()` and continued without repeating the ground state
- Saved calculations are readable by PySCF as chkfiles
- `f_order` requests cumulative f1, f2 or f3 spectra
- `get_mbxas_decomposition()` returns resolved, cumulative, shake-up and shake-down spectra with captured determinant overlap
- `Spectras` aggregates decompositions across sites as a mean or a sum
- `print_mbxas_summary()` prints integrated many-body contributions
- Decompositions can be plotted as cumulative and shake-up/shake-down panels
- `Spectra` can plot GS-to-FCH orbital rearrangement diagrams for both spins
- Spectra can omit the photon-energy prefactor with `photon_energy_weighting=False`
- XCH alignment can use the difference-density reference with `xch_reference="density"`
- New `Spectra` HDF5 files keep GS orbital energies; older files remain readable
- Maximum-volume occupation tracking for FCH and XCH on CPU and GPU, optionally after a MOM warm-up
- Constrained SCF recovers from DIIS stalls with damped, level-shifted DIIS; second-order SCF is opt-in
- Excitation requests return per-site success, failure and skip outcomes
- FCH summaries report spin contamination and occupied-subspace drift
- Logs give multiline summaries of convergence, validation and occupation tracking
- Raw PySCF logs label each GS, FCH and XCH block
- The 6fda example accepts any f order, PBE or B3LYP, and writes per-site orbital diagrams
- Documentation of the package structure, method and spectra in `docs/`

### Changed
- Calculations use `PySCFMBXAS` with configuration objects and explicit `run_gs()`, `excite()` and `run()` stages
- Checkpoints store the exact calculation, excitation and per-state SCF configurations; older calculation checkpoints must be regenerated
- Calculations and spectra are saved as HDF5, and `.pkl` files can no longer be loaded
- Loading a checkpoint accepts runtime and logging settings only
- A structure's own periodicity decides whether a calculation is periodic, and periodic calculations raise an error
- Checkpoint paths are accepted directly and `None` disables checkpointing
- Reloading a calculation reads orbital coefficients only when they are used
- Maxvol is the default occupation tracking; MOM and mixed tracking are explicit choices
- XCH adds its electron to the lowest-energy ordinary FCH virtual
- The default f1 spectrum includes the spectator channel's zero-order determinant; `f_order=2` adds `20+11` and `f_order=3` adds `30+21+12`
- Shake-up spectra use the explicit order-resolved determinant amplitudes and adaptive searches of `mbxas-qe`
- Many-body spectra keep determinant weights instead of being unit-normalized
- Physical spectra always include shake-up and shake-down configurations
- Order-2 overlap diagnostics use screened factors
- `order="auto"` was removed from overlap-stick helpers
- Intensities include the photon-energy prefactor, using the complete final energy for spectator-assisted transitions
- Broadened spectra are area-normalized, so integrated intensity no longer depends on `sigma`
- An unconverged SCF or a collapsed core hole stops the excitation instead of returning a spectrum
- `do_xch=False` skips the XCH step and returns unaligned energies
- Verbosity level 5 is the most detailed setting; routine maxvol and screening messages need debug verbosity
- Fresh calculation logs overwrite old runs, while HDF5 restarts append
- Run summaries identify partial failures
- Temporary file cleanup is limited to PySCF scratch files
- Minimum supported Python is 3.9
- GitHub is the canonical repository

### Fixed
- Core holes are identified by overlap with the selected ground-state core orbital
- Fixed invalid XCH states when the electron-count orbital was already occupied
- Fixed core orbital identification for non-aufbau occupations
- Fixed near-degenerate core orbitals being listed twice
- Fixed the highest core orbital being dropped with a `loc_type` ending in `m`
- Localization is decided from both spin channels, so alpha excitations no longer skip it
- Excitations with delocalized core orbitals are skipped instead of left unusable
- Fixed `gpu=True` having no effect
- Batch runs no longer request a GPU by default
- Unknown keywords to the calculator builder and molecule builder raise instead of being ignored
- Valid PySCF molecule arguments such as `magmom` are accepted
- Unsupported `loc_type` or `calc_type` raises a clear error
- Fixed the spectral search omitting valid configurations
- Full and shake-down spectra use the same screened configurations
- Fresh calculations no longer append to an older HDF5 file
- `Spectra.copy()` and `Spectras.copy()` return independent objects
- The shake-up probability plot no longer clips satellites at negative shifts
- Failed excitations keep their PySCF output and close their log file
- Batch and command line failures report the structure, target and full traceback
- Logger reconfiguration preserves the caller's handlers and closes replaced files
- Library utilities no longer print errors or discard requested log files
- Failed temporary-file cleanup logs a warning
- Invalid geometry metric inputs raise clear errors
