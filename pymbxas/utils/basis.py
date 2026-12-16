#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions to work with basis sets

Created on Thu Jul 13 15:57:59 2023

@author: roncoroni
"""

import numpy as np
from ase.data import atomic_numbers

#%%

# calculate AO permutation from structure permutation
def get_AO_permutation(mol, permutation):
    
    # permute AO according to the permutation
    aoslices = mol.aoslice_by_atom()
    
    AO_permutation = []
    for idx in permutation:
        tslice = list(range(aoslices[idx][2], aoslices[idx][3]))
        
        AO_permutation.append(tslice)
    
    return np.concatenate(AO_permutation)

def get_l_val(mol):
    
    l_values = {
        "s" : 0,
        "p" : 1,
        "d" : 2,
        "f" : 3,
        "g" : 4,
        }
    return np.array([l_values[ii[2][-1]] for ii in mol.ao_labels(fmt=False)])

def core_valence_basis(structure, zeta=1):
    """Return aug-pcX-n for each element that has it and aug-pcseg-n otherwise.

    The result is a mapping for ``CalculationConfig(basis=...)``. aug-pcX-n
    adds core functions to aug-pcseg-n and is defined for Li-Ar.
    """
    import basis_set_exchange as bse

    if isinstance(zeta, bool) or zeta not in (1, 2, 3, 4):
        raise ValueError("zeta must be 1, 2, 3 or 4")
    metadata = bse.get_metadata()

    def elements(name):
        entry = metadata[name.lower()]
        return set(entry["versions"][entry["latest_version"]]["elements"])

    core, valence = f"aug-pcX-{zeta}", f"aug-pcseg-{zeta}"
    core_elements, valence_elements = elements(core), elements(valence)
    basis = {}
    for symbol in sorted(set(structure.get_chemical_symbols()),
                         key=atomic_numbers.get):
        number = str(atomic_numbers[symbol])
        if number in core_elements:
            basis[symbol] = core
        elif number in valence_elements:
            basis[symbol] = valence
        else:
            raise ValueError(f"{core} and {valence} do not define {symbol}")
    return basis
