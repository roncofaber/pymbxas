"""Structural alignment through congrust.

An alignment moves a target onto a reference as
``aligned = inv * target[perm] @ rot.T + tr``, with ``rot`` a proper rotation
and ``inv`` -1 for a mirror image and 1 otherwise.
"""

import numpy as np


def _aligner(invert):
    try:
        import congrust
    except ImportError as err:
        raise ImportError(
            "Structural alignment needs congrust: pip install congrust") from err
    return congrust, congrust.BestOf([congrust.SphericalAlign(invert=invert),
                                      congrust.FrameAlign(invert=invert)])


def _as_structure(congrust, atoms, labels):
    if labels is None:
        labels = atoms.get_chemical_symbols()
    if len(labels) != len(atoms):
        raise ValueError("labels needs one entry per atom")
    return congrust.Structure(atoms.get_positions(), labels=np.asarray(labels))


def get_alignments(structures, reference, invert=True, labels=None):
    """Return (rot, tr, perm, inv, rmsd) aligning each structure onto reference.

    Atoms pair only with atoms of the same label, the chemical symbols unless
    ``labels`` (one per atom, the same order in every structure) separates
    chemically different atoms of one element. ``invert`` also searches
    mirror images.
    """
    congrust, aligner = _aligner(invert)
    ref = _as_structure(congrust, reference, labels)
    results = aligner.align_many(
        ref, [_as_structure(congrust, st, labels) for st in structures])
    inv = np.where(np.asarray(results.inverted), -1, 1)
    return (np.asarray(results.rotation), np.asarray(results.translation),
            np.asarray(results.permutation), inv, np.asarray(results.rmsd))


def transform_structure(structure, rot, tr, perm, inv):
    """Apply an alignment to an ase.Atoms and return the moved copy."""
    moved = structure[np.asarray(perm)]
    moved.set_positions(inv * moved.get_positions() @ np.asarray(rot).T + tr,
                        apply_constraint=False)
    return moved


def align_to_mean(structures, invert=True, labels=None, max_iter=30, tol=1e-5):
    """Align structures iteratively to their mean structure.

    Starts from the first structure and repeats until the mean moves by less
    than ``tol`` (RMSD, in Angstrom). Returns the mean structure and the
    alignments of the input structures onto it.
    """
    mean = structures[0].copy()
    for _ in range(max_iter):
        rot, tr, perm, inv, _ = get_alignments(structures, mean, invert, labels)
        positions = np.mean([
            transform_structure(st, *args).get_positions()
            for st, args in zip(structures, zip(rot, tr, perm, inv))], axis=0)
        shift = np.sqrt(np.mean(np.sum((positions - mean.get_positions())**2,
                                       axis=1)))
        mean.set_positions(positions)
        if shift < tol:
            break
    return mean, get_alignments(structures, mean, invert, labels)
