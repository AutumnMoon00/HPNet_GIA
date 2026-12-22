"""Exact plane mean squared residuals using original-member population moments."""

from time import perf_counter
import numpy as np

from utils.sp_member_rms import member_mean_squared_residuals
from utils.sp_primitive_geometry import SLICES


def population_moments(points, membership, counts):
    """Two-pass float64 centered population covariance, in source-node order."""
    points = np.asarray(points, dtype=np.float64)
    membership, counts = np.asarray(membership), np.asarray(counts)
    m = len(counts)
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or membership.shape != (len(points),) or counts.shape != (m,) or not m
            or counts.dtype.kind not in "iu" or membership.dtype.kind not in "iu"
            or (counts <= 0).any() or (membership < 0).any() or (membership >= m).any()
            or not np.array_equal(np.bincount(membership.astype(np.intp), minlength=m), counts)):
        raise ValueError("Invalid source geometry or membership")
    order = np.argsort(membership, kind="stable")
    grouped = points[order]
    offsets = np.r_[0, counts.cumsum()[:-1]].astype(np.intp)
    centers = np.add.reduceat(grouped, offsets, axis=0) / counts[:, None]
    centered = grouped - centers[membership[order]]
    outer = np.einsum("ni,nj->nij", centered, centered)
    cov = np.add.reduceat(outer, offsets, axis=0) / counts[:, None, None]
    return centers, cov


def plane_mean_squared(centers, cov, planes):
    """Compute one block of plane columns with normalized [n,d] parameters."""
    normals, offsets = planes[:, :3], planes[:, 3]
    projected = np.einsum("ja,iab,jb->ij", normals, cov, normals, optimize=True)
    scale = np.abs(cov).sum(axis=(1, 2))[:, None] * np.sum(normals**2, axis=1)[None, :]
    tolerance = 64 * np.finfo(np.float64).eps * scale
    if not np.isfinite(projected).all() or (projected < -tolerance).any():
        raise ValueError("Invalid normal-direction population variance")
    q = (centers @ normals.T - offsets)**2 + np.maximum(projected, 0)
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite plane moment residual")
    return q


def plane_moment_residuals(points, point2sp, counts, kinds, decoded, candidates, *,
                           point_chunk=2048, candidate_chunk=32, all_sources=False, timings=None):
    """Same ordered rows and columns as the E2-03 explicit RMS kernel."""
    before = perf_counter()
    points = np.asarray(points, dtype=np.float64)
    membership, counts, kinds, decoded, candidates = map(np.asarray, (point2sp, counts, kinds, decoded, candidates))
    m = len(kinds)
    if (kinds.shape != (m,) or decoded.shape != (m,22) or not m
            or points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or membership.shape != (len(points),) or membership.dtype.kind not in "iu"
            or counts.shape != (m,) or counts.dtype.kind not in "iu" or (counts <= 0).any()
            or (membership < 0).any() or (membership >= m).any()
            or not np.array_equal(np.bincount(membership.astype(np.intp), minlength=m), counts)):
        raise ValueError("Invalid original member geometry or membership")
    if (candidates.ndim != 1 or candidates.dtype.kind not in "iu" or (candidates < 0).any()
            or (candidates >= m).any() or len(np.unique(candidates)) != len(candidates)
            or not np.isin(kinds[candidates], tuple(SLICES)).all()):
        raise ValueError("Invalid ordered primitive candidates")
    if any(type(size) is not int or size < 1 for size in (point_chunk,candidate_chunk)):
        raise ValueError("Chunk sizes must be positive integers")

    sources = np.arange(m) if all_sources else candidates
    mapping = np.full(m, -1, dtype=np.intp)
    mapping[sources] = np.arange(len(sources))
    local = mapping[membership]
    use = local >= 0
    xyz, groups, sizes = points[use], local[use], counts[sources]
    plane_cols = np.flatnonzero(kinds[candidates] == 1)
    other_cols = np.flatnonzero(kinds[candidates] != 1)
    q = np.empty((len(sources),len(candidates)),dtype=np.float64)
    grouping_s = perf_counter()-before
    moment_s = plane_s = 0.
    if plane_cols.size:
        tick = perf_counter()
        centers,cov = population_moments(xyz,groups,sizes)
        moment_s = perf_counter()-tick
        tick = perf_counter()
        for start in range(0,len(plane_cols),candidate_chunk):
            cols=plane_cols[start:start+candidate_chunk]
            q[:,cols]=plane_mean_squared(centers,cov,decoded[candidates[cols],SLICES[1]])
        plane_s=perf_counter()-tick
    explicit = dict(member_group_s=0., residual_s=0., aggregation_s=0.)
    if other_cols.size:
        # Compact source view preserves the explicit kernel's stable group and row order.
        q[:,other_cols]=member_mean_squared_residuals(
            xyz,groups,sizes,kinds[sources],decoded[sources],mapping[candidates[other_cols]],
            point_chunk=point_chunk,candidate_chunk=candidate_chunk,all_sources=True,timings=explicit)
    if not np.isfinite(q).all() or (q < 0).any():
        raise ValueError("Invalid mean squared residual")
    if timings is not None:
        timings.update(member_group_s=grouping_s+explicit["member_group_s"],
                       residual_s=explicit["residual_s"]+plane_s, aggregation_s=explicit["aggregation_s"],
                       moment_s=moment_s, plane_contraction_s=plane_s,
                       candidate_point_pairs=len(xyz)*len(other_cols),
                       plane_point_pairs_avoided=len(xyz)*len(plane_cols),
                       plane_node_pairs=len(sources)*len(plane_cols))
    return q
