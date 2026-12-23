"""Shared, full heat spectral descriptor for the two E3 edge-weight modes."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.spatial.distance import pdist

from utils.sp_boundary_graph import quantiles


@dataclass
class Smoothness:
    Us: np.ndarray | None
    active: np.ndarray
    eigenvalues: np.ndarray
    diagnostics: dict
    timings: dict


def smoothness_descriptor(graph, F, mode, config):
    start = perf_counter()
    policy = config["spectral"]
    f = np.asarray(F, dtype=np.float64)
    if f.ndim != 2 or f.shape[0] != graph.nodes or not f.shape[1] or not np.isfinite(f).all():
        raise ValueError("Invalid frozen semantic features")
    degree = graph.degree
    active = degree > 0
    j = int(active.sum())
    dmax = int(degree.max())
    diag = dict(mode=mode, J=j, dmax=dmax, s_F=None, constant_semantic=False, fallback="",
                min_eigenvalue=None, max_eigenvalue=None, eigenpair_residual=None,
                centered_norm=None, active_pair_distance=quantiles([]), dense_matrix_bytes=8*j*j)
    timing = dict(eigensolve_s=0., scaling_s=0.)
    # Validate mode even on structural fallback.
    if mode not in ("topology", "boundary_normal"):
        raise ValueError(f"Unknown smoothness mode: {mode}")
    if j < 2:
        diag["fallback"] = "insufficient_contacts"
        timing["spectral_total_s"] = perf_counter()-start
        return Smoothness(None, active, np.empty(0), diag, timing)
    a = graph.adjacency(mode)[np.ix_(active, active)]
    if not np.isfinite(a).all() or not np.array_equal(a, a.T) or (a < 0).any() or (a > 1).any():
        raise ValueError("Invalid weighted adjacency")
    laplacian = (np.diag(a.sum(axis=1))-a)/dmax
    eig_start = perf_counter()
    lam, q = np.linalg.eigh(laplacian)
    timing["eigensolve_s"] = perf_counter()-eig_start
    tol = policy["eig_tol"]
    residual = float(np.max(np.abs(laplacian @ q - q*lam)))
    if (not np.isfinite(lam).all() or not np.isfinite(q).all() or not np.isfinite(residual)
            or lam.min() < -tol or lam.max() > 2+tol or residual > tol):
        raise ValueError("Invalid heat Laplacian eigenpairs")
    diag.update(min_eigenvalue=float(lam.min()), max_eigenvalue=float(lam.max()), eigenpair_residual=residual)
    scale_start = perf_counter()
    lam = np.clip(lam, 0, 2)
    u = q*np.exp(-policy["diffusion_time"]*lam/2)
    u -= u.mean(axis=0)
    centered_norm = float(np.linalg.norm(u))
    centered = f[active] - f[active].mean(axis=0)
    s_f = float(np.sqrt(2*np.sum(centered**2)/(j-1)))
    if not np.isfinite(s_f) or not np.isfinite(centered_norm):
        raise ValueError("Nonfinite spectral or semantic scale")
    if s_f <= policy["rms_tol"]:
        s_f = policy["constant_semantic_scale"]
        diag["constant_semantic"] = True
    diag.update(s_F=s_f, centered_norm=centered_norm)
    if centered_norm <= policy["rms_tol"]:
        diag["fallback"] = "degenerate_spectrum"
        timing.update(scaling_s=perf_counter()-scale_start, spectral_total_s=perf_counter()-start)
        return Smoothness(None, active, lam, diag, timing)
    result = np.zeros((graph.nodes, j), dtype=np.float64)
    result[active] = u*s_f/np.sqrt(2)
    distances = pdist(result[active])
    if not np.isfinite(result).all() or not np.isfinite(distances).all() or distances.max() > s_f + tol*max(1., s_f):
        raise ValueError("Nonfinite or out-of-bound heat descriptor")
    diag["active_pair_distance"] = quantiles(distances)
    timing.update(scaling_s=perf_counter()-scale_start, spectral_total_s=perf_counter()-start)
    return Smoothness(result, active, lam, diag, timing)
