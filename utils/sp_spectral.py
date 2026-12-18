"""Positive modes of symmetric degree-normalized adjacency."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Spectrum:
    values: np.ndarray
    vectors: np.ndarray
    residual: float | None = None
    status: str | None = None


def decompose(graph, eigenpair_tol):
    n = len(graph.active)
    empty = Spectrum(np.empty(0), np.empty((n, 0)))
    if n < 2:
        empty.status = "insufficient_active_nodes"
        return empty
    upper = graph.weights[np.triu_indices(n, k=1)]
    if np.all(upper == upper[0]):
        empty.status = "uniform_affinity"
        return empty
    a = graph.normalized
    if not np.isfinite(a).all() or not np.allclose(a, a.T, atol=eigenpair_tol, rtol=0):
        raise ValueError("Invalid symmetric normalized adjacency")
    values, vectors = np.linalg.eigh(a)
    if not np.isfinite(values).all() or not np.isfinite(vectors).all():
        empty.status = "nonfinite_spectral_output"
        return empty
    residual = float(np.max(np.abs(a @ vectors - vectors * values)))
    if max(abs(values[0]), abs(values[-1])) > 1 + eigenpair_tol or residual > eigenpair_tol:
        raise ValueError("Normalized spectrum failed bounds or eigenpair residual check")
    return Spectrum(values[::-1], vectors[:, ::-1], residual)


def spectral_features(spectrum, active, nodes, k, eigenvalue_tol, tie_tol):
    """Center positive weighted modes on active rows, and pad in original order."""
    u = np.zeros((nodes, k), dtype=np.float64)
    if spectrum.status:
        return u, 0, 0, spectrum.status
    values = spectrum.values[spectrum.values > eigenvalue_tol]
    rank = min(k, len(values))
    dropped = 0
    if rank and rank < len(values) and values[rank - 1] - values[rank] <= tie_tol:
        start, stop = rank - 1, rank + 1
        while start and values[start - 1] - values[start] <= tie_tol:
            start -= 1
        while stop < len(values) and values[stop - 1] - values[stop] <= tie_tol:
            stop += 1
        dropped, rank = stop - start, start
    if rank == 0:
        return u, rank, dropped, "no_positive_modes_after_cutoff"
    block = spectrum.vectors[:, :rank] * np.sqrt(values[:rank])
    u[active, :rank] = block - block.mean(axis=0)
    return u, rank, dropped, None
