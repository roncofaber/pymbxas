# Method

PyMBXAS computes molecular K-edge X-ray absorption spectra with the many-body determinant formalism of Liang, Prendergast and coworkers [1-4], using all-electron Gaussian-basis ΔSCF calculations from PySCF [5]. This page covers the self-consistent states and the main (f1) spectrum. Shake-up satellites and the other many-body terms are in [many-body.md](many-body.md).

## Physical picture

In a one-electron picture, absorption promotes a core electron into an empty orbital. In reality, the remaining electrons relax around the core hole, so the final state is not a single determinant of ground-state orbitals. MBXAS writes the initial state as the ground-state Slater determinant and each final state as a Slater determinant of orbitals relaxed in the presence of the core hole. The transition amplitude is the dipole matrix element between these two non-orthogonal determinants. Relaxation enters through determinant overlaps. It moves intensity out of the main line into satellites, and it changes the relative heights of the main peaks.

## The self-consistent states

Every calculation is unrestricted (UKS or UHF) and all-electron. The default functional is B3LYP, the fastest of those benchmarked against experiment ([spectra.md](spectra.md#benchmark-against-experiment)); for the most consistent edge positions across molecules, use r2SCAN [13] with a core-valence basis. `ExcitationConfig(channel=...)` selects the excited spin channel. The default, `"auto"`, excites beta in a closed-shell molecule, where both channels give the same spectrum, and both channels in an open-shell one; `"alpha"`, `"beta"` and `"both"` force a choice. Each channel is one determinant, so the multiplets of an open-shell core-excited state are not resolved, and spin purification is not available for open shells. Two-electron integrals use density fitting with PySCF's default auxiliary basis (`CalculationConfig(density_fit=True)`, the default); `density_fit=False` uses exact four-index integrals. The default basis, def2-SVPD, has no extra core functions and cannot describe the contraction of the remaining orbitals around the core hole, which places edges about 1.8 eV too high; relative peak positions are much less affected. For absolute edge energies, use a core-valence basis: `CalculationConfig(basis=core_valence_basis(structure))` selects aug-pcX-1 for every element that has it (Li-Ar) and aug-pcseg-1 otherwise (`zeta=2` for aug-pcX-2). `basis` also accepts any mapping of element to basis name. `CalculationConfig(x2c=True)` adds scalar relativity to all three states through spin-free exact two-component (X2C) one-electron integrals; it is off by default.

| State | Charge | Spin | Occupation | Used for |
|---|---|---|---|---|
| GS, ground state | $q$ | $s$ | aufbau | initial determinant, shared by all excitations |
| FCH, full core hole | $q+1$ | $s \pm 1$ | GS with one 1s electron removed in the excited channel | final-state orbitals, orbital energies, transition dipoles |
| XCH, excited core hole | $q$ | $s$ | FCH plus one electron in the lowest empty orbital at self-consistency | absolute energy alignment [6] |

**Core orbitals.** The 1s orbital of an atom is the occupied orbital with the largest overlap with that atom's 1s function from a fixed minimal basis (PySCF's MINAO), so it does not depend on how the calculation's basis orders or labels its shells. An excitation requires this overlap to be at least 0.9. When an element has several atoms, its canonical 1s orbitals can be delocalized over them (fully, for symmetry-equivalent atoms). The ground-state 1s orbitals of each such element are therefore localized with intrinsic bond orbitals (IBO) [7] in both spin channels: they are rotated only among themselves, leaving valence orbitals and other elements' cores unchanged. This rotation within the occupied space does not change the ground-state determinant; it only defines which orbital receives the core hole.

**Keeping the core hole.** A core-hole state is an excited state, and an unconstrained SCF can relax back to the ground state while still converging cleanly. FCH therefore chooses its occupations at every SCF iteration by comparing the current orbitals with a fixed target, the GS orbitals with the core electron removed. Three trackers are available:

- `occupation="maxvol"` (default) chooses, among the current orbitals, the occupied set whose determinant overlap with the target occupied space is largest. It starts from the orbitals with the largest projection onto the target, then swaps orbitals in and out while the determinant grows, using the maximum-volume submatrix algorithm [8]. Selecting the subspace as a whole is robust when individual orbitals mix strongly.
- `occupation="mom"` uses PySCF's maximum overlap method [9], which ranks orbitals one at a time by their projection onto the target.
- `occupation="mixed"` applies MOM for the first `mom_warmup_calls` iterations and maxvol afterwards, against the same target. It is meant for comparisons.

The tracker is stored with the excitation. XCH tracks the converged FCH occupied orbitals with the same tracker and lets only the added electron follow aufbau: it takes the lowest empty orbital other than the core hole. The electron starts in the lowest FCH virtual and relaxes into the lowest orbital of the XCH Hamiltonian, which follows the XCH definition [6] and the core-level constraining schemes compared in [16]. Since XCH enters the spectrum only through its total energy, this is the lowest-energy state that keeps the core hole. Tracking the electron as well would hold it in the FCH LUMO even when relaxation makes another orbital lower, which happens when the lowest FCH virtuals lie close.

**Convergence and validation.** FCH and XCH converge to $10^{-7}$ Ha by default (`SCFConfig(convergence_tolerance=None)`; the GS uses PySCF's $10^{-9}$ Ha), because their energies are reproducible only to about $10^{-5}$ Ha for meta-GGAs on linear molecules, and a tighter target can stall DIIS without changing spectra. They first run ordinary DIIS for `diis_cycles` iterations. If that fails, a second attempt restarts from the lowest-gradient orbitals seen so far with damping and a fresh DIIS history, for the rest of `max_cycles`. `SCFConfig(level_shift=...)` (Ha, off by default) adds a third attempt with the empty orbitals shifted up, which damps flips between nearly degenerate orbitals [14]; the shift does not move the converged solution. All attempts keep applying the occupation tracker. Second-order (Newton) SCF holds the occupation fixed and can drift to another state, so it is off by default for FCH. The XCH default (`XCH_SCF_DEFAULT`, 150 cycles) ends with it, because the added electron can flip between nearly degenerate virtuals where the lowest FCH virtuals cross; a result from that stage is accepted only if the added electron (the occupied orbital least contained in the FCH occupied space) lies below every empty ordinary orbital. After convergence, PyMBXAS checks the electron counts, $\langle S^2\rangle$, the overlap of the core hole with the selected GS core orbital, and the determinant overlap and smallest singular value between the FCH occupied space and its target. An unconverged SCF or a lost core hole fails the excitation.

**Excited-orbital composition.** `mbxas["xch_orbital_weights"]` holds the weight of the XCH excited orbital on each FCH orbital. When the lowest FCH virtuals lie close, the relaxed orbital is often a mixture of them; the weights show this for each site.

**Finding the hole in the FCH solution.** The core hole is the empty FCH orbital with the largest overlap with the selected GS core orbital. The ordinary virtual orbitals are all other empty FCH orbitals. Positions in the orbital list are never used, because constrained occupations need not follow energy order.

## Transition amplitude

All overlaps and dipoles below are in the excited spin channel. Let $h$ be the FCH core hole, $i$ the occupied FCH orbitals, $f$ the ordinary empty FCH orbitals, and $n$ the occupied GS orbitals without the excited core orbital. With $S$ the overlap matrix between FCH and GS orbitals,

$$A = S_{in}, \qquad A' = S_{fn}, \qquad K = A' A^{-1}.$$

$A$ is square, because FCH has one electron fewer than GS in this channel. $\det A$ is the overlap of the relaxed valence determinant with the unrelaxed one. Each row of $K$ describes how an empty FCH orbital is represented in the GS occupied space. The one-body amplitude for a transition into orbital $f$ and Cartesian component $x$ is [4]

$$M_{x,f} = \det A \left( \langle f | x | h \rangle - \sum_i K_{f i} \langle i | x | h \rangle \right).$$

Every dipole matrix element involves two orbitals of the same FCH calculation, which are orthogonal. The amplitude therefore does not depend on the origin of coordinates.

The other spin channel has no hole. Its own overlap matrix $A_\text{s}$ (spectator) contributes the factor $|\det A_\text{s}|^2$ to every intensity of the main spectrum. Its excitations are described in [many-body.md](many-body.md).

## Energies

The transition energy into $f$ is the FCH orbital energy $\varepsilon_f$, shifted rigidly when XCH is enabled:

$$E_f = \varepsilon_f + (E_\text{XCH} - E_\text{GS}) - \min_{f'} \varepsilon_{f'}.$$

The lowest transition therefore sits exactly at the ΔSCF excitation energy $E_\text{XCH} - E_\text{GS}$, and the spacing of the others comes from the FCH orbital energies. Without XCH, the energies are the unshifted FCH orbital energies. Energies are kept in Hartree internally and converted to eV only in returned spectra.

`ExcitationConfig(xch_reference="density")` replaces the FCH LUMO energy $\min_{f'} \varepsilon_{f'}$ above by the FCH-Hamiltonian energy of the density change from FCH to XCH,

$$\varepsilon_\text{ref} = \frac{\mathrm{Tr}\left[(P_\text{XCH} - P_\text{FCH})\, F_\text{FCH}\right]}{\mathrm{Tr}\left[(P_\text{XCH} - P_\text{FCH})\, S\right]},$$

where $P$ are density matrices and $F_\text{FCH}$ is the FCH Fock matrix in the excited channel. If the XCH electron only filled the FCH LUMO, the two references would coincide. In practice the added electron's orbital and the other orbitals relax, and the reference sits higher: for H2O with PBE it is about 0.5 eV above the FCH LUMO, which moves the whole spectrum down by the same amount. The default remains `"lumo"`, which places the first transition exactly at the ΔSCF energy.

**Spin purification.** For a closed-shell molecule, the XCH determinant has two unpaired electrons of opposite spin, the remaining 1s electron and the excited electron. It is an equal mixture of the singlet, which the absorption reaches, and the triplet, and its energy lies about halfway between them, below the singlet. By default (`spin_purification=None`), a closed-shell calculation with XCH also computes the triplet XCH, with the same core hole and the excited electron in the other spin channel ($M_S = \pm 1$), and replaces $E_\text{XCH}$ in the alignment by the sum-method singlet energy [12]

$E_\text{XCH}^\text{singlet} = 2 E_\text{XCH} - E_\text{XCH}^\text{triplet}.$

The shift, $E_\text{XCH} - E_\text{XCH}^\text{triplet}$, is 0.1-0.7 eV for the C, N, O and F edges in the [benchmark](spectra.md#benchmark-against-experiment). It moves each site's spectrum rigidly and does not change intensities. It costs one more SCF per site. `spin_purification=True` requires a closed-shell ground state, `False` turns it off, and the default skips it for open-shell molecules.

The triplet is optimized separately, so it can relax into a different state than the XCH determinant when empty orbitals lie close; the purified energy is then wrong.

**ROKS (optional).** `ExcitationConfig(xch_method="roks")` replaces the XCH and triplet SCFs by restricted open-shell Kohn-Sham [15, 11]. The mixed and triplet determinants share one set of spin-restricted orbitals (doubly occupied orbitals, the 1s orbital $c$ and the excited orbital $a$), which are optimized for the singlet energy itself:

$E_\text{ROKS} = 2 E[\text{mixed}] - E[\text{triplet}].$

The optimization starts from the FCH orbitals of the excited channel with the electron in the FCH LUMO and minimizes $E_\text{ROKS}$ by quasi-Newton (L-BFGS) orbital rotations, preconditioned with a diagonal orbital Hessian from the spin orbital energies of both determinants, until the gradient norm is below the square root of the XCH energy tolerance (PySCF's default gradient criterion). Rotations between $c$ and the doubly occupied orbitals are frozen, because along them the core hole fills and the energy drops; the resulting error is estimated at second order from the residual gradient and logged. The excited orbital relaxes freely into the lowest state it reaches, so only loss of the core hole fails the excitation. The two determinants are stored as `xch` and `xch_triplet`, so the alignment uses $E_\text{ROKS}$. ROKS needs a closed-shell ground state and the `lumo` reference, and does not support `delta_scf_states` or solvent models. It costs about twice the default XCH plus triplet with B3LYP and 3-7 times with r2SCAN, whose singlet energy is flatter along the excited-orbital rotations. For H2O and HF with aug-cc-pCVTZ (aug-cc-pVTZ on H), exact integrals and ASE geometries, it gives 532.91 eV (PBE0) and 686.83 eV (SCAN), against 533.0 and 687.0 eV in [11].

**Bound-state ΔSCF (experimental).** The rigid shift places the first transition correctly but leaves higher bound states, mostly Rydberg states, too high ([spectral shape](spectra.md#spectral-shape)). `ExcitationConfig(delta_scf_states=n)` recomputes up to n bound final states by ΔSCF, in order of energy. A state is selected when its FCH orbital is bound ($\varepsilon_f < 0$) and its main-line intensity is at least 0.5% of the strongest; degenerate orbitals form one state. Each state is an XCH calculation with the electron held in orbital $f$ by the occupation tracker (and required to overlap it by at least 0.8), spin-purified like the main XCH, which is then held in the FCH LUMO in the same way, and its stick moves to $E_\text{first} + E_\text{XCH}(f) - E_\text{XCH}$. The first transition, the alignment reference and the intensities are unchanged, satellites keep the uncorrected energies. A state whose SCF fails, collapses, or lands outside the range from the first transition to the ionization energy keeps its orbital energy and is reported in the log. `mbxas["delta_scf_status"]` marks each stick (1 ΔSCF energy, including the first transition; 0 not selected; -1 failed), and `mbxas["energies_rigid"]` keeps the uncorrected energies. Each state costs one SCF, two with spin purification. Close-lying states in a dense Rydberg series may not converge. The result mixes ΔSCF energies for the selected states with shifted orbital energies for the rest, so use it to check the positions of bound states rather than as a spectrum on one consistent scale.

## Intensity and broadening

The isotropic stick intensity is the absorption cross section $\sigma(\omega) \propto \omega |M|^2$ [4], averaged over orientations:

$$I_f = E_f \cdot \tfrac{1}{3} \sum_{x} |M_{x,f}|^2 \cdot |\det A_\text{s}|^2,$$

with $E_f$ in Hartree. `photon_energy_weighting=False` omits the factor $E_f$. A spectrum is the sum of unit-area Gaussians of standard deviation `sigma` centered at each stick and scaled by its intensity, so the integrated intensity does not depend on `sigma`. Each Gaussian is truncated at six standard deviations.

A spectrum covers both 1s electrons of the atom, so closed- and open-shell molecules share one intensity scale. In a closed-shell molecule the two electrons give identical spectra, and the computed channel is counted twice. In an open-shell molecule the alpha-hole and beta-hole spectra differ, and the site spectrum is their sum. The oscillator strength density per atom is $df/dE = 2 \times$ the spectrum (in eV$^{-1}$, with the default `photon_energy_weighting=True`), from $f = \tfrac{2}{3} E_f \sum_x |M_{x,f}|^2$. On this scale the integrated π* intensities of the molecules in [Spectral shape](spectra.md#spectral-shape) are 1.0-1.5 times the measured ones.

## Scope and approximations

- **K-edges with all-electron bases.** Only 1s core holes are supported, and an atom described by an ECP has no 1s orbital to excite.
- **Molecules only.** The position operator is not periodic, so periodic structures raise an error.
- **Basis-limited final states.** The empty orbitals depend on the Gaussian basis. Diffuse functions matter near the edge, and states well above the ionization threshold are a discrete stand-in for the continuum.
- **Spin contamination.** The FCH and XCH states are single unrestricted determinants, so a singlet core excitation is mixed with its triplet partner. Spin purification, on by default for closed-shell molecules, corrects the XCH energy; set `spin_purification=False` to use the mixed state, or `xch_method="roks"` for a spin-pure singlet on one set of orbitals.
- **Scalar relativity is off by default.** It binds 1s electrons more tightly and raises K-edge energies by about 0.1 eV (C) to 0.6 eV (F) [11]; `x2c=True` includes it. The dipole operator is not picture-change corrected, which is negligible for light-element K-edges.
- **Rigid alignment.** XCH fixes the lowest transition; higher transitions inherit the functional's FCH orbital-energy errors. These are largest for compact orbitals, so diffuse Rydberg states come out too high relative to a π* first peak ([spectral shape](spectra.md#spectral-shape)).
- **Reference determinant.** The reference $A$ is built from the converged FCH occupations as they are. No reference reselection is done after SCF; for a molecule at a single k-point, the corresponding energy correction in [10] vanishes.
- **Truncated many-body expansion.** See [many-body.md](many-body.md).

## Validation

`tests/test_h2o_kedge.py` runs a complete H2O oxygen K-edge (LDA/def2-SVPD). It checks convergence, retention of the core hole (overlap 0.9999 with the GS 1s, 99% O 1s character), the conditioning of $A$ ($\det A \approx 0.949$, condition number $\approx 1.02$), an independent reconstruction of the amplitude, the alignment, and origin independence. `tests/test_shakeup.py` and `tests/test_qe_order_parity.py` check the many-body algebra. A comparison with the plane-wave implementation is in [spectra.md](spectra.md#comparing-with-mbxas-qe), and a comparison with experiment in [spectra.md](spectra.md#benchmark-against-experiment).

## References

1. Y. Liang, J. Vinson, S. Pemmaraju, W. S. Drisdell, E. L. Shirley, D. Prendergast, *Accurate x-ray spectral predictions: an advanced self-consistent-field approach inspired by many-body perturbation theory*, Phys. Rev. Lett. **118**, 096402 (2017). https://doi.org/10.1103/PhysRevLett.118.096402
2. Y. Liang, D. Prendergast, *Quantum many-body effects in x-ray spectra efficiently computed using a basic graph algorithm*, Phys. Rev. B **97**, 205127 (2018). https://doi.org/10.1103/PhysRevB.97.205127
3. Y. Liang, D. Prendergast, *Taming convergence in the determinant approach for x-ray excitation spectra*, Phys. Rev. B **100**, 075121 (2019). https://doi.org/10.1103/PhysRevB.100.075121
4. S. Roychoudhury, D. Prendergast, *Efficient core-excited state orbital perspective on calculating x-ray absorption transitions in determinant framework*, Phys. Rev. B **107**, 035146 (2023). https://doi.org/10.1103/PhysRevB.107.035146
5. Q. Sun et al., *Recent developments in the PySCF program package*, J. Chem. Phys. **153**, 024109 (2020). https://doi.org/10.1063/5.0006074
6. D. Prendergast, G. Galli, *X-ray absorption spectra of water from first principles calculations*, Phys. Rev. Lett. **96**, 215502 (2006). https://doi.org/10.1103/PhysRevLett.96.215502
7. G. Knizia, *Intrinsic atomic orbitals: an unbiased bridge between quantum theory and chemical concepts*, J. Chem. Theory Comput. **9**, 4834 (2013). https://doi.org/10.1021/ct400687b
8. S. A. Goreinov, I. V. Oseledets, D. V. Savostyanov, E. E. Tyrtyshnikov, N. L. Zamarashkin, *How to find a good submatrix*, in *Matrix Methods: Theory, Algorithms and Applications*, World Scientific (2010), pp. 247-256. https://doi.org/10.1142/9789812836021_0015
9. A. T. B. Gilbert, N. A. Besley, P. M. W. Gill, *Self-consistent field calculations of excited states using the maximum overlap method (MOM)*, J. Phys. Chem. A **112**, 13164 (2008). https://doi.org/10.1021/jp801738f
10. The MBXAS implementation in Quantum ESPRESSO (`mbxas-qe`), described in [1-3].
11. D. Hait, M. Head-Gordon, *Highly accurate prediction of core spectra of molecules at density functional theory cost: attaining sub-electronvolt error from a restricted open-shell Kohn-Sham approach*, J. Phys. Chem. Lett. **11**, 775 (2020). https://doi.org/10.1021/acs.jpclett.9b03661
12. T. Ziegler, A. Rauk, E. J. Baerends, *On the calculation of multiplet energies by the Hartree-Fock-Slater method*, Theor. Chim. Acta **43**, 261 (1977). https://doi.org/10.1007/BF00551551
13. J. W. Furness, A. D. Kaplan, J. Ning, J. P. Perdew, J. Sun, *Accurate and numerically efficient r2SCAN meta-generalized gradient approximation*, J. Phys. Chem. Lett. **11**, 8208 (2020). https://doi.org/10.1021/acs.jpclett.0c02405
14. K. Carter-Fenk, J. M. Herbert, *State-targeted energy projection: a simple and robust approach to orbital relaxation of non-aufbau self-consistent field solutions*, J. Chem. Theory Comput. **16**, 5067 (2020). https://doi.org/10.1021/acs.jctc.0c00502
15. T. Kowalczyk, T. Tsuchimochi, P.-T. Chen, L. Top, T. Van Voorhis, *Excitation energies and Stokes shifts from a restricted open-shell Kohn-Sham approach*, J. Chem. Phys. **138**, 164101 (2013). https://doi.org/10.1063/1.4801790
16. G. S. Michelitsch, K. Reuter, *Efficient simulation of near-edge x-ray absorption fine structure (NEXAFS) in density-functional theory: comparison of core-level constraining approaches*, J. Chem. Phys. **150**, 074104 (2019). https://doi.org/10.1063/1.5083618

The molecular amplitude follows the CleaRIXS code by S. Roychoudhury: https://github.com/subhayanroychoudhury/CleaRIXS
