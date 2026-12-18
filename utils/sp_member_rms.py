"""Directed all-member mean squared residuals in original ABC coordinates."""

from time import perf_counter

import numpy as np

from utils.sp_geometric_consistency import centroid_affinity
from utils.sp_primitive_geometry import SLICES, primitive_squared_residual


def member_mean_squared_residuals(points, point2sp, counts, kinds, decoded, candidates, *,
                                  point_chunk=2048, candidate_chunk=32, all_sources=False, timings=None):
    """Return mean q with candidate-ordered columns and scored or all source rows."""
    grouping_start = perf_counter()
    points = np.asarray(points, dtype=np.float64)
    membership, counts, kinds, decoded, candidates = map(np.asarray, (point2sp, counts, kinds, decoded, candidates))
    m = len(kinds)
    if (kinds.shape != (m,) or decoded.shape != (m, 22) or not m
            or points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or membership.shape != (len(points),) or membership.dtype.kind not in "iu"
            or counts.shape != (m,) or counts.dtype.kind not in "iu"
            or (counts <= 0).any() or (membership < 0).any() or (membership >= m).any()
            or not np.array_equal(np.bincount(membership.astype(np.intp), minlength=m), counts)):
        raise ValueError("Invalid original member geometry or membership")
    if (candidates.ndim != 1 or candidates.dtype.kind not in "iu"
            or (candidates < 0).any() or (candidates >= m).any()
            or len(np.unique(candidates)) != len(candidates)
            or not np.isin(kinds[candidates], tuple(SLICES)).all()):
        raise ValueError("Invalid ordered primitive candidates")
    if any(type(n) is not int or n < 1 for n in (point_chunk, candidate_chunk)):
        raise ValueError("Chunk sizes must be positive integers")

    sources = np.arange(m) if all_sources else candidates
    mapping = np.full(m, -1, dtype=np.intp)
    mapping[sources] = np.arange(len(sources))
    groups = mapping[membership]
    rows = np.flatnonzero(groups >= 0)
    rows = rows[np.argsort(groups[rows], kind="stable")]
    grouped_points = points[rows]
    row_groups = groups[rows]
    blocks = []
    for offset in range(0, len(rows), point_chunk):
        stop = offset + point_chunk
        local = row_groups[offset:stop]
        boundaries = np.r_[0, np.flatnonzero(local[1:] != local[:-1]) + 1]
        blocks.append((grouped_points[offset:stop], boundaries, local[boundaries]))

    grouping_s = perf_counter() - grouping_start
    residual_s = aggregation_s = 0.
    mean_q = np.zeros((len(sources), len(candidates)), dtype=np.float64)
    for kind, parameter_slice in SLICES.items():
        positions = np.flatnonzero(kinds[candidates] == kind)
        for offset in range(0, len(positions), candidate_chunk):
            cols = positions[offset:offset + candidate_chunk]
            params = decoded[candidates[cols], parameter_slice]
            sums = np.zeros((len(sources), len(cols)), dtype=np.float64)
            for xyz, boundaries, source_ids in blocks:
                start = perf_counter()
                q = primitive_squared_residual(xyz, kind, params)
                if (q < 0).any() or not np.isfinite(q).all():
                    raise ValueError("Invalid squared member residual")
                reduced_at = perf_counter()
                sums[source_ids] += np.add.reduceat(q, boundaries, axis=0)
                residual_s += reduced_at - start
                aggregation_s += perf_counter() - reduced_at
            start = perf_counter()
            mean_q[:, cols] = sums / counts[sources, None]
            aggregation_s += perf_counter() - start
    if not np.isfinite(mean_q).all() or (mean_q < 0).any():
        raise ValueError("Invalid mean squared member residual")
    if timings is not None:
        timings.update(member_group_s=grouping_s, residual_s=residual_s, aggregation_s=aggregation_s,
                       candidate_point_pairs=len(rows) * len(candidates))
    return mean_q


def rms_affinity(mean_q, sigma):
    """Apply the shared Gaussian to mean squared distance, in squared ABC units."""
    weights = centroid_affinity(mean_q, sigma)
    if not np.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any():
        raise ValueError("Invalid RMS affinity")
    return weights
