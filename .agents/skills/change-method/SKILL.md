---
name: change-method
description: Use before changing anything that affects computed numbers in PyMBXAS - SCF setup, core-hole identification, determinant amplitudes, energy alignment, intensities, shake-up orders or spectrum assembly. Lists the invariants whose violation gives a plausible but wrong spectrum.
---

# Change the method

Read `docs/method.md` first. Breaking one of these gives a wrong spectrum, not an error. Run the full suite (skill `run-checks`) before committing, and add a `### Changed` changelog line when numbers move.

## Invariants

- **Unrestricted only.** `calc_type` is `UKS` or `UHF`; `mo_occ` is 1.0/0.0 and comparisons against `== 1` are load-bearing.
- **Spin channel.** `channel=1` (beta) is the default excited channel and `channel=0` works. Index `mo_coeff[channel]`, `mo_occ[channel]`, `mo_energy[channel]`; never hardcode a channel.
- **Core hole by overlap.** The FCH core hole is the empty MO with maximum overlap with the selected GS core orbital, never the first zero or the electron count. The virtual manifold is every other empty FCH MO.
- **Index GS orbitals by MO number.** Remove the excited core with `np.setdiff1d`, not `np.delete`. `core_orbital_index` returns a global MO index.
- **Core orbitals by projection.** A 1s orbital is found by overlap with the atom's MINAO 1s (`utils/orbitals.py`), never by AO label: basis files order shells differently.
- **Localization** is IBO only, of each multi-atom element's 1s cores separately, in both spin channels, at the GS stage. Boys and Pipek-Mezey stay delocalized for symmetric two-centre cores.
- **Units.** Hartree internally; eV only in `Spectra` outputs and `get_mbxas_spectra`. Nothing in `mbxas/` returns eV.
- **Amplitude, not intensity.** `absorption` has shape `(3, n_transitions)`. Intensity is `E * mean_xyz(|M|^2)` with `E` in Hartree; the mean, not the sum. `photon_energy_weighting=False` drops `E`. Spectator-assisted sticks use the complete final energy for both position and weight.
- **XCH alignment** shifts FCH virtual energies by `E_XCH - E_GS - ref`. With the default `xch_reference="lumo"`, `ref` is the lowest ordinary FCH virtual and the electron added in XCH must be that orbital; `"density"` uses `Tr[dP F_FCH]/Tr[dP S]`. `spin_purification` (default `None`: on for closed-shell XCH) replaces `E_XCH` by `2 E_XCH - E_triplet`; the triplet keeps the core hole in the excited channel and adds the electron in the other one.
- **Bound-state ΔSCF** (`delta_scf_states`, off by default) replaces main-line energies of selected bound states, so `mbxas["energies"]` is then not FCH eigenvalues plus one constant. Satellites use `energies_rigid`, which is.
- **Origin independence.** Dipoles use orbitals from one FCH calculation only. Mixing orbitals from different SCF runs breaks it.
- **Many-body orders.** Default f1 = `10` includes the spectator zero-order determinant; `f_order=2` adds `20+11`, `3` adds `30+21+12`. `spectator_order=None` is a diagnostic. Do not unit-normalize kernels: determinant weights are physical.
- **Captured overlap** in decompositions is a convergence diagnostic; never normalize spectra by it.
- **Occupation tracking.** `maxvol` is the default; `mom` and `mixed` are for comparison. Neither maxvol utility feeds the spectral search or changes the spectral reference determinant.
- **One spectrum implementation.** `Spectra.get_mbxas_spectra` is it; `PySCFMBXAS.get_mbxas_spectra` and `Spectras` only sum or average its output.
- **No PBC.** The position operator is not periodic; `pbc=True` raises.

## Gotchas

- MOM or maxvol can still collapse to the ground state and converge cleanly. Check the core-hole overlap as well as `.converged`.
- K-edge and all-electron only: an atom with an ECP or a basis without core functions has no 1s orbital.
- `np.array(mol.ao_labels(fmt=False))` turns the atom index into a string; label matching relies on that.
- `mol.stdout` is closed after `run_gs`; FCH and XCH build their own `mol` with `append=True`.
- `make_pyscf_calculator` takes `is_gpu`, and both it and `ase_to_mole` raise on unknown keywords. Check every call site by name when adding a parameter.
- `pyscf_data` holds only `mol`, `mo_coeff`, `mo_occ`, `mo_energy`, `e_tot`, `nelec`. A new stored attribute needs an HDF5 schema change in `io/h5.py`.
- Library code logs or raises; it does not print and does not change the working directory.
