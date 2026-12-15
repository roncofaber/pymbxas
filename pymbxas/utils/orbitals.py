#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Orbital matching, core-orbital identification and core localization.

Created on Thu Jul 13 15:55:09 2023

@author: roncoroni
"""

import numpy as np
# import cupy as cp

#%%

def match_orbitals_by_overlap(overlap):
    """Return the maximum-weight one-to-one GS/FCH orbital assignment.

    ``overlap`` follows the MBXAS convention ``(fch_orbital, gs_orbital)``.
    The assignment maximizes the total squared overlap, avoiding the duplicate
    FCH partners produced by independent per-orbital ``argmax`` matching.

    Returns
    -------
    gs_indices, fch_indices, weights
        One-dimensional arrays sorted by GS orbital index. ``weights`` are
        squared overlap magnitudes and lie between zero and one for normalized
        orbitals.
    """
    from scipy.optimize import linear_sum_assignment

    overlap = np.asarray(overlap)
    if overlap.ndim != 2:
        raise ValueError("overlap must be a two-dimensional matrix")
    weights = np.abs(overlap) ** 2
    if not np.all(np.isfinite(weights)):
        raise ValueError("overlap contains non-finite values")
    fch_indices, gs_indices = linear_sum_assignment(-weights)
    order = np.argsort(gs_indices)
    gs_indices = gs_indices[order]
    fch_indices = fch_indices[order]
    return gs_indices, fch_indices, weights[fch_indices, gs_indices]


def core_orbital_weights(mol, mo_coeff):
    """Squared overlap of every MO with every atom's minimal-basis 1s.

    Returns an ``(natm, nmo)`` array. The reference 1s functions come from
    PySCF's MINAO basis, so the result does not depend on how the
    calculation's basis labels or orders its shells.
    """
    from pyscf import gto

    reference = gto.M(atom=mol._atom, unit="Bohr", basis="minao",
                      charge=mol.charge, spin=mol.spin, verbose=0)
    labels = reference.ao_labels(fmt=False)
    first_s = [next(k for k, label in enumerate(labels)
                    if label[0] == atom and label[2] == "1s")
               for atom in range(reference.natm)]
    cross = gto.intor_cross("int1e_ovlp", mol, reference)[:, first_s]
    return (np.asarray(mo_coeff).T @ cross).T ** 2


def core_orbital_index(mol, mo_coeff, mo_occ, atom, min_weight=0.9):
    """Occupied MO with the largest weight on ``atom``'s 1s."""
    occupied = np.where(np.asarray(mo_occ) == 1)[0]
    weights = core_orbital_weights(mol, mo_coeff)[atom, occupied]
    best = int(np.argmax(weights))
    if weights[best] < min_weight:
        raise ValueError(
            f"No localized 1s orbital on atom {atom} ({mol.atom_symbol(atom)}): "
            f"largest weight {weights[best]:.3f}. The core orbitals are "
            "delocalized or the basis has no 1s core functions.")
    return int(occupied[best])


def element_core_orbitals(mol, mo_coeff, mo_occ, atoms):
    """Occupied MOs spanning the 1s cores of ``atoms``, one per atom."""
    occupied = np.where(np.asarray(mo_occ) == 1)[0]
    weights = core_orbital_weights(mol, mo_coeff)[np.asarray(atoms)]
    selected = occupied[weights[:, occupied].sum(axis=0) > 0.5]
    if len(selected) != len(atoms):
        raise ValueError(
            f"Found {len(selected)} core orbitals for {len(atoms)} "
            f"{mol.atom_symbol(atoms[0])} atoms")
    return selected


def localize_core_orbitals(mol, mo_coeff, mo_occ):
    """IBO-localize the 1s cores of every element with several atoms.

    Each element's core orbitals are rotated only among themselves; valence
    orbitals and other elements' cores are unchanged. Returns the new
    coefficients and the symbols of the localized elements.
    """
    from pyscf import lo

    mo_coeff = np.array(mo_coeff, copy=True)
    elements = {}
    for atom in range(mol.natm):
        if mol.atom_charge(atom) > 1 and mol.atom_nelec_core(atom) == 0:
            elements.setdefault(mol.atom_symbol(atom), []).append(atom)

    localized = []
    for symbol, atoms in elements.items():
        if len(atoms) < 2:
            continue
        for spin in range(mo_coeff.shape[0]):
            selected = element_core_orbitals(
                mol, mo_coeff[spin], mo_occ[spin], atoms)
            mo_coeff[spin][:, selected] = lo.ibo.ibo(
                mol, mo_coeff[spin][:, selected])
        localized.append(symbol)
    return mo_coeff, localized
