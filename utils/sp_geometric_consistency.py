"""Directed centroid compatibility and symmetric induced graphs."""
from dataclasses import dataclass

import numpy as np

from utils.sp_primitive_geometry import SLICES, gaussian, primitive_squared_residual


def centroid_residuals(centroids, kinds, decoded, valid_indices, *, block=32, debug=False):
    """Return squared distances with candidate columns in original node order."""
    points = np.asarray(centroids, dtype=np.float64)
    if points.shape != (len(kinds), 3) or not np.isfinite(points).all():
        raise ValueError("Invalid centroid array")
    rows = points if debug else points[valid_indices]
    q = np.empty((len(rows), len(valid_indices)), dtype=np.float64)
    for kind, sl in SLICES.items():
        positions = np.flatnonzero(kinds[valid_indices] == kind)
        for start in range(0, len(positions), block):
            cols = positions[start:start + block]
            q[:, cols] = primitive_squared_residual(rows, kind, decoded[valid_indices[cols], sl])
    return q


@dataclass
class InducedGraph:
    active: np.ndarray
    weights: np.ndarray
    normalized: np.ndarray
    degree: np.ndarray


def induced_graph(directed, valid_indices, degree_tol):
    """Symmetrize a V by V directed matrix and iteratively prune small degrees."""
    w = np.asarray(directed, dtype=np.float64)
    if w.shape != (len(valid_indices), len(valid_indices)) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Invalid directed affinity")
    a = (w + w.T) * 0.5
    np.fill_diagonal(a, 0)
    active = np.asarray(valid_indices)
    while True:
        degree = a.sum(axis=1)
        keep = degree > degree_tol
        if keep.all():
            break
        a, active = a[np.ix_(keep, keep)], active[keep]
    normalized = a / np.sqrt(degree[:, None] * degree[None, :])
    return InducedGraph(active, a, normalized, degree)


def centroid_affinity(q, sigma):
    if not np.isfinite(q).all() or (q < 0).any():
        raise ValueError("Invalid squared physical residual")
    with np.errstate(under="ignore"):
        return gaussian(q, sigma)
