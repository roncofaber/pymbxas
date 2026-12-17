import numpy as np
import pytest
import ase.build
from scipy.spatial.transform import Rotation

from pymbxas.explorer.clustering import cluster, order_labels


def test_align_to_mean_recovers_the_rattled_molecule():
    pytest.importorskip("congrust")
    from pymbxas.build.align import align_to_mean, get_alignments

    rng = np.random.default_rng(0)
    molecule = ase.build.molecule("CH3CH2OH")
    frames = []
    for seed in range(20):
        frame = molecule.copy()
        frame.rattle(0.02, seed=seed)
        frame = frame[rng.permutation(len(frame))]
        frame.positions = frame.positions @ Rotation.random(
            random_state=seed).as_matrix().T + rng.normal(size=3)
        frames.append(frame)

    mean, (rot, tr, perm, inv, rmsd) = align_to_mean(frames, invert=False)
    reference = molecule.copy()
    reference.positions -= reference.positions.mean(axis=0)
    mean_centered = mean.copy()
    mean_centered.positions -= mean.positions.mean(axis=0)
    assert get_alignments([mean_centered], reference, invert=False)[4][0] < 0.02
    assert np.all(rmsd < 0.05)


def test_cluster_orders_components_by_energy():
    rng = np.random.default_rng(0)
    centers = np.array([[5.0, 0.0], [0.0, 5.0], [0.0, 0.0]])
    data = np.concatenate([c + 0.1 * rng.normal(size=(50, 2)) for c in centers])
    energies = np.repeat([3.0, 1.0, 2.0], 50)

    labels, _ = cluster(data, min_cluster_size=10)
    ordered = order_labels(labels, energies)

    assert np.array_equal(ordered, np.repeat([2, 0, 1], 50))
