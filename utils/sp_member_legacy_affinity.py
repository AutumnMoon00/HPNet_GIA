"""Directed all-member mean fourth-power affinity in original ABC coordinates."""

from time import perf_counter

import numpy as np

from utils.sp_primitive_geometry import SLICES, primitive_squared_residual


VERSION = "fourth_power_v1"


def physical_tau(sigma):
    """Convert the physical distance scale to a squared-distance scale."""
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid physical sigma")
    tau = sigma * sigma
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("Invalid squared-distance tau")
    return tau


def legacy_affinity(q, sigma):
    """Fourth-power kernel at the matched physical distance scale sigma."""
    q = np.asarray(q, dtype=np.float64)
    tau = physical_tau(sigma)
    if not np.isfinite(q).all() or (q < 0).any():
        raise ValueError("Invalid squared physical residual")
    with np.errstate(over="ignore", under="ignore"):
        return np.exp(-0.5 * np.square(q / tau))


def legacy_member_affinities(points, point2sp, counts, kinds, decoded, candidates, sigmas, *,
                             point_chunk=2048, candidate_chunk=32, all_sources=False, timings=None):
    """Return one float64 matrix per sigma, with columns in candidate order.

    Rows follow candidate order for scoring and original node order for exports.
    The stable grouping preserves original row order within each source group.
    """
    grouping_start = perf_counter()
    points = np.asarray(points, dtype=np.float64)
    membership, counts, candidates = map(np.asarray, (point2sp, counts, candidates))
    m = len(kinds)
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or membership.shape != (len(points),) or membership.dtype.kind not in "iu"
            or counts.shape != (m,) or counts.dtype.kind not in "iu" or not m
            or (counts <= 0).any() or (membership < 0).any() or (membership >= m).any()
            or not np.array_equal(np.bincount(membership.astype(np.intp), minlength=m), counts)):
        raise ValueError("Invalid original member geometry or membership")
    if (candidates.ndim != 1 or candidates.dtype.kind not in "iu"
            or (candidates < 0).any() or (candidates >= m).any()
            or len(np.unique(candidates)) != len(candidates)
            or not np.isin(kinds[candidates], tuple(SLICES)).all() or decoded.shape != (m, 22)):
        raise ValueError("Invalid ordered primitive candidates")
    if min(point_chunk, candidate_chunk) < 1:
        raise ValueError("Chunk sizes must be positive")
    sigmas = tuple(dict.fromkeys(sigmas))
    for sigma in sigmas:
        physical_tau(sigma)

    sources = np.arange(m) if all_sources else candidates
    mapping = np.full(m, -1, dtype=np.intp)
    mapping[sources] = np.arange(len(sources))
    groups = mapping[membership]
    rows = np.flatnonzero(groups >= 0)
    rows = rows[np.argsort(groups[rows], kind="stable")]
    grouped_points = points[rows]
    row_groups = groups[rows]
    blocks = []
    for start in range(0, len(rows), point_chunk):
        stop = min(start + point_chunk, len(rows))
        local = row_groups[start:stop]
        boundaries = np.r_[0, np.flatnonzero(local[1:] != local[:-1]) + 1]
        blocks.append((grouped_points[start:stop], boundaries, local[boundaries]))

    grouping_s = perf_counter() - grouping_start
    residual_s = kernel_s = aggregation_s = 0.
    weights = {s: np.zeros((len(sources), len(candidates)), dtype=np.float64) for s in sigmas}
    for kind, parameter_slice in SLICES.items():
        positions = np.flatnonzero(kinds[candidates] == kind)
        for start in range(0, len(positions), candidate_chunk):
            cols = positions[start:start + candidate_chunk]
            params = decoded[candidates[cols], parameter_slice]
            totals = {s: np.zeros((len(sources), len(cols))) for s in sigmas}
            for xyz, boundaries, source_ids in blocks:
                start = perf_counter()
                q = primitive_squared_residual(xyz, kind, params)
                if (q < 0).any():
                    raise ValueError("Negative squared residual")
                residual_s += perf_counter() - start
                for sigma in sigmas:
                    start = perf_counter()
                    affinity = legacy_affinity(q, sigma)
                    aggregated_at = perf_counter()
                    totals[sigma][source_ids] += np.add.reduceat(affinity, boundaries, axis=0)
                    kernel_s += aggregated_at - start
                    aggregation_s += perf_counter() - aggregated_at
            for sigma in sigmas:
                block = totals[sigma] / counts[sources, None]
                if not np.isfinite(block).all() or (block < 0).any() or (block > 1).any():
                    raise ValueError("Invalid member mean affinity")
                weights[sigma][:, cols] = block
    if timings is not None:
        timings.update(member_group_s=grouping_s, residual_s=residual_s, kernel_s=kernel_s,
                       aggregation_s=aggregation_s, candidate_point_pairs=len(rows) * len(candidates))
    return weights
