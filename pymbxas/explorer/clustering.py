"""Unsupervised clustering of structures and transitions.

Ported from sea_urchin (Roncoroni et al., Phys. Chem. Chem. Phys. 25, 13741
(2023), doi:10.1039/D3CP00525A), with scikit-learn's HDBSCAN.
"""

import numpy as np
from sklearn.cluster import HDBSCAN

from pymbxas.utils.metrics import generate_scaler


def cluster(data, scaler="standard", umap=None, **hdbscan_kwargs):
    """Cluster the rows of data with HDBSCAN.

    Each row is one sample. The data are scaled (see
    ``utils.metrics.generate_scaler``) and, when ``umap`` is a dict of
    umap-learn settings, embedded with UMAP before clustering. Remaining
    keywords go to ``sklearn.cluster.HDBSCAN``. Returns the labels (-1 for
    noise) and the coordinates that were clustered.
    """
    data = np.reshape(np.asarray(data, dtype=float), (len(data), -1))
    coordinates = generate_scaler(scaler).fit_transform(data)
    if umap is not None:
        try:
            from umap import UMAP
        except ImportError as err:
            raise ImportError("umap needs umap-learn: pip install umap-learn") from err
        coordinates = UMAP(**umap).fit_transform(coordinates)
    labels = HDBSCAN(**hdbscan_kwargs).fit_predict(coordinates)
    return labels, coordinates


def order_labels(labels, values):
    """Renumber labels 0, 1, ... by increasing mean value; -1 stays noise."""
    labels = np.asarray(labels)
    values = np.asarray(values)
    present = np.unique(labels[labels != -1])
    means = [values[labels == lab].mean() for lab in present]
    ordered = labels.copy()
    for new, idx in enumerate(np.argsort(means)):
        ordered[labels == present[idx]] = new
    return ordered
