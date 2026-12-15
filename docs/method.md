# Method

PyMBXAS follows the determinant approach of Liang and Prendergast (PRL 118, 096402, 2017; PRB 97, 205127, 2018; PRB 100, 075121, 2019) in the core-hole orbital basis of Roychoudhury and Prendergast (PRB 107, 035146, 2023). Removing a core electron changes the potential felt by every other electron, so the final state is not a single determinant of ground-state orbitals. MBXAS accounts for this valence relaxation through many-electron overlaps between the ground-state determinant and core-excited determinants.

## The three calculations

Every calculation is unrestricted (UKS or UHF) and all-electron.

| State | Charge | Occupation | Used for |
|---|---|---|---|
| GS, ground state | `q` | aufbau | the initial determinant, shared by all excitations |
| FCH, full core hole | `q + 1` | one core electron removed in the excited spin channel | final-state orbitals, orbital energies, transition dipoles |
| XCH, excited core hole | `q` | FCH plus one electron in the lowest ordinary empty orbital | absolute energy alignment only |

The excited spin channel defaults to beta (`channel=1`); alpha is also supported.

**Keeping the core hole.** A core-hole state is an excited state, and an unconstrained SCF can relax back to the ground state while still converging cleanly. FCH and XCH therefore track their occupations against a fixed target: the GS orbitals with the core electron removed for FCH, and the FCH orbitals with the added electron for XCH. The default tracker (`occupation="maxvol"`) chooses the occupied orbitals that together have the largest determinant overlap with the target. `"mom"` (maximum overlap method, orbital by orbital) and `"mixed"` (MOM first, then maxvol) are available for comparison. After convergence PyMBXAS checks that the core hole is still present and fails the excitation if it is not.

**Finding the core hole.** The empty FCH orbital with the largest overlap with the selected GS core orbital is the core hole. Its position in the orbital list is not used, because constrained occupations need not follow energy order.

**Equivalent atoms.** When several atoms of the same element have nearly degenerate 1s orbitals, those orbitals are delocalized over the atoms. The GS core orbitals are then localized (IBO by default, or Boys) before any excitation, so each excitation targets one atom.

## Transition amplitude

With `S` the overlap between FCH and GS orbitals:

```text
A = S[FCH occupied, GS occupied]     (GS core orbital and FCH core hole excluded)
A' = S[FCH empty, GS occupied]
K = A' A^-1
M_f = det(A) [ <f|r|h> - sum_i K[f,i] <i|r|h> ]
```

`h` is the core hole, `i` runs over occupied FCH orbitals, and `f` is a final empty FCH orbital. All dipole matrix elements use FCH orbitals only, which are mutually orthogonal, so the result does not depend on the choice of origin. `det(A)` measures how much the relaxed valence determinant overlaps the ground state; it scales the whole spectrum.

## Energies

Transition energies are FCH orbital energies of the final orbitals. When XCH is enabled they are shifted rigidly so that the lowest one equals `E_XCH - E_GS`, the total-energy difference for the lowest core excitation. Without XCH the energies are unaligned orbital energies.

Internally all energies are in Hartree and amplitudes in atomic units; conversion to eV happens only when spectra are returned.

## Intensity

The isotropic intensity of a transition is

```text
I_f = E_f * mean over x, y, z of |M_f|^2
```

which is the absorption cross section `sigma(omega) ~ omega |M|^2`. The Cartesian mean (not the sum) is the orientation average. When a valence excitation in the other spin channel accompanies the core excitation, `E_f` is the full final energy including that excitation. Pass `photon_energy_weighting=False` to any spectrum method to drop the `E_f` factor and obtain `|M|^2` sticks.

## Many-body orders

The spectrum is organized by the number of extra valence electron-hole pairs created alongside the core excitation, in either spin channel. Writing `ij` for `i` extra pairs in the excited channel and `j` in the other (spectator) channel:

- f1 = `10`: the main transitions, including the spectator channel's zero-order overlap `|det(A_spectator)|^2`;
- f2 = `20 + 11`: one extra pair (shake-up satellites);
- f3 = `30 + 21 + 12`: two extra pairs.

Configurations containing a promotion to a lower energy are labeled shake-down. They are part of the physical spectrum and are reported separately only in decompositions. f2 and f3 use energy-windowed adaptive searches over configurations; higher orders are possible but enumerated exhaustively, so keep them small. Shake-up support is experimental.

## Scope and approximations

- K-edges only, with all-electron basis sets; ECP bases and L-edges are not supported.
- Molecules only. Periodic systems raise an error because the position operator is not periodic.
- Final states are limited by the Gaussian basis. Diffuse functions matter near the edge, and states well above the ionization threshold are a discrete stand-in for the continuum.
- XCH fixes only the lowest transition; spacing between higher transitions comes from FCH orbital energies.
- Many-body orders are truncated at the requested `f_order`.

## Validation

`tests/test_h2o_kedge.py` runs a full H2O oxygen K-edge and checks convergence, core-hole retention, determinant conditioning, alignment, origin independence, and the many-body assembly. `tests/test_shakeup.py` checks the determinant expansions exhaustively on small synthetic cases, and `tests/test_qe_order_parity.py` checks every order-resolved term against an independent implementation of the `mbxas-qe` formulas. A numerical comparison with `mbxas-qe` is summarized in [spectra.md](spectra.md#comparing-with-mbxas-qe).
