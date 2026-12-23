"""Sparse original-member contacts and unoriented boundary-normal affinities."""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def quantiles(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return dict.fromkeys(("min", "p25", "median", "p75", "p95", "max"))
    return dict(zip(("min", "p25", "median", "p75", "p95", "max"),
                    np.quantile(values, [0, .25, .5, .75, .95, 1]).tolist()))


def validate_membership(point2sp, counts, n):
    membership, counts = np.asarray(point2sp), np.asarray(counts)
    m = len(counts) if counts.ndim == 1 else 0
    if (n < 1 or m < 1 or membership.shape != (n,) or membership.dtype.kind not in "iu"
            or counts.dtype.kind not in "iu" or (counts <= 0).any()
            or (membership < 0).any() or (membership >= m).any()
            or not np.array_equal(np.bincount(membership.astype(np.int64), minlength=m), counts)):
        raise ValueError("Invalid original-point membership or node counts")
    return membership.astype(np.int64, copy=False), counts


@dataclass
class Contacts:
    point_pairs: np.ndarray
    distances: np.ndarray
    audit: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)


@dataclass
class BoundaryGraph:
    nodes: int
    edge_index: np.ndarray
    contact_count: np.ndarray
    valid_contact_count: np.ndarray
    mean_angle_rad: np.ndarray
    mean_smoothness: np.ndarray
    audit: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    contact_angles: np.ndarray | None = None

    def arrays(self):
        return {key: getattr(self, key) for key in ("edge_index", "contact_count",
                "valid_contact_count", "mean_angle_rad", "mean_smoothness")}

    @property
    def degree(self):
        return np.bincount(self.edge_index.ravel(), minlength=self.nodes)

    def adjacency(self, mode):
        if mode not in ("topology", "boundary_normal"):
            raise ValueError(f"Unknown smoothness mode: {mode}")
        matrix = np.zeros((self.nodes, self.nodes), dtype=np.float64)
        i, j = self.edge_index
        weights = 1.0 if mode == "topology" else self.mean_smoothness
        matrix[i, j] = matrix[j, i] = weights
        return matrix


def point_knn(points, k):
    """Query k distinct nonself rows, resolving boundary ties by original row ID."""
    n = len(points)
    start = perf_counter()
    tree = cKDTree(points)
    built = perf_counter()
    _, indices = tree.query(points, k=min(n, k + 2), eps=0, p=2, workers=1)
    distances = np.linalg.norm(points[indices] - points[:, None], axis=2)
    distances[indices == np.arange(n)[:, None]] = np.inf
    order = np.lexsort((indices, distances), axis=1)
    indices = np.take_along_axis(indices, order, axis=1)
    distances = np.take_along_axis(distances, order, axis=1)
    queried = perf_counter()
    # Expand only affected rows. A single unusually large tie uses O(N) space.
    ties = np.flatnonzero(distances[:, k] <= np.nextafter(distances[:, k - 1], np.inf))
    for p in ties:
        radius = np.nextafter(distances[p, k - 1], np.inf)
        candidates = np.asarray(tree.query_ball_point(points[p], radius, eps=0, p=2), dtype=np.int64)
        candidates = candidates[candidates != p]
        # Include the exact query results to guard rounding at the radius boundary.
        candidates = np.union1d(candidates, indices[p, :k])
        lengths = np.linalg.norm(points[candidates] - points[p], axis=1)
        chosen = np.lexsort((candidates, lengths))[:k]
        indices[p, :k], distances[p, :k] = candidates[chosen], lengths[chosen]
    neighbors, distances = indices[:, :k].copy(), distances[:, :k].copy()
    if not np.isfinite(distances).all() or (neighbors == np.arange(n)[:, None]).any():
        raise ValueError("Invalid kNN distances or self neighbor")
    return neighbors, distances, len(ties), dict(tree_s=built-start, query_s=queried-built,
                                               ties_s=perf_counter()-queried)


def local_spacing(distances):
    positive = distances > 0
    sizes = positive.sum(axis=1)
    ordered = np.sort(np.where(positive, distances, np.inf), axis=1)
    rows = np.flatnonzero(sizes)
    r = np.zeros(len(distances), dtype=np.float64)
    r[rows] = (ordered[rows, (sizes[rows]-1)//2] + ordered[rows, sizes[rows]//2]) / 2
    missing = sizes == 0
    if len(rows):
        r[missing] = np.median(r[rows])
    return r, int(missing.sum())


def build_contacts(points, point2sp, counts, config):
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite original XYZ [N,3]")
    n = len(xyz)
    membership, _ = validate_membership(point2sp, counts, n)
    k = min(config["graph"]["k"], n-1)
    gate = config["graph"]["distance_gate_factor"]
    if k < 0 or not np.isfinite(gate) or gate <= 0:
        raise ValueError("Invalid graph policy")
    audit = dict(k=k, directed_pairs=0, unique_pairs=0, gate_rejected=0,
                 within_sp_rejected=0, cross_contacts=0, spacing_fallbacks=0,
                 spacing=quantiles([]), tied_rows=0, reason="")
    timings = dict(tree_s=0., query_s=0., ties_s=0., group_gate_s=0.)
    empty = Contacts(np.empty((0, 2), dtype=np.int64), np.empty(0), audit, timings)
    if n == 1 or np.all(xyz == xyz[0]):
        audit["reason"] = "singleton" if n == 1 else "no_positive_local_scale"
        audit["spacing_fallbacks"] = n
        return empty
    if k == 0:
        raise ValueError("Nonempty cloud requires positive k")
    neighbors, distances, ties, measured = point_knn(xyz, k)
    timings.update(measured)
    start = perf_counter()
    r, missing = local_spacing(distances)
    audit.update(directed_pairs=n*k, spacing_fallbacks=missing, spacing=quantiles(r[r > 0]), tied_rows=ties)
    if not (r > 0).any():
        audit["reason"] = "no_positive_local_scale"
        timings["group_gate_s"] = perf_counter()-start
        return empty
    p, q = np.repeat(np.arange(n), k), neighbors.ravel()
    pairs = np.unique(np.column_stack((np.minimum(p, q), np.maximum(p, q))), axis=0)
    p, q = pairs.T
    lengths = np.linalg.norm(xyz[p]-xyz[q], axis=1)
    near = lengths <= gate*np.minimum(r[p], r[q])
    cross = membership[p] != membership[q]
    keep = near & cross
    audit.update(unique_pairs=len(pairs), gate_rejected=int((~near).sum()),
                 within_sp_rejected=int((near & ~cross).sum()), cross_contacts=int(keep.sum()),
                 reason="" if keep.any() else "no_cross_contacts")
    timings["group_gate_s"] = perf_counter()-start
    return Contacts(pairs[keep], lengths[keep], audit, timings)


def contact_angles(normals, pairs, eps):
    normals = np.asarray(normals, dtype=np.float64)
    # Scale first to avoid overflow in the norm of otherwise finite vectors.
    finite = np.isfinite(normals).all(axis=1)
    scale = np.max(np.abs(normals), axis=1)
    rows = np.flatnonzero(finite & (scale > 0))
    scaled = normals[rows] / scale[rows, None]
    lengths = np.linalg.norm(scaled, axis=1)
    good = scale[rows] > eps / lengths
    unit = np.zeros_like(normals)
    unit[rows[good]] = scaled[good] / lengths[good, None]
    valid = np.zeros(len(normals), dtype=bool)
    valid[rows[good]] = True
    p, q = pairs.T
    both = valid[p] & valid[q]
    angles = np.full(len(p), np.nan)
    dots = np.einsum("ij,ij->i", unit[p[both]], unit[q[both]])
    angles[both] = np.arccos(np.clip(np.abs(dots), 0, 1))
    return angles, valid


def aggregate_boundary_graph(contacts, normals, point2sp, counts, config):
    start = perf_counter()
    normals = np.asarray(normals)
    membership, counts = validate_membership(point2sp, counts, len(normals))
    m = len(counts)
    pairs = contacts.point_pairs
    if (normals.shape != (len(membership), 3) or pairs.ndim != 2 or pairs.shape[1] != 2
            or pairs.dtype.kind not in "iu" or (pairs < 0).any() or (pairs >= len(normals)).any()
            or (pairs[:, 0] >= pairs[:, 1]).any() or not np.array_equal(pairs, np.unique(pairs, axis=0))):
        raise ValueError("Expected aligned normals and canonical unique point pairs")
    p, q = pairs.T
    if (membership[p] == membership[q]).any():
        raise ValueError("Within-superpoint contact")
    angles, normal_valid = contact_angles(normals, pairs, config["edge"]["normal_eps"])
    valid = np.isfinite(angles)
    edges = np.sort(np.column_stack((membership[p], membership[q])), axis=1)
    edge_rows, inverse, total = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    e = len(edge_rows)
    valid_count = np.bincount(inverse[valid], minlength=e)
    mean_angle = np.full(e, np.nan)
    smoothness = np.ones(e)
    supported = valid_count > 0
    sigma = np.deg2rad(config["edge"]["angle_sigma_deg"])
    mean_angle[supported] = np.bincount(inverse[valid], weights=angles[valid], minlength=e)[supported] / valid_count[supported]
    weights = np.exp(-0.5*(angles[valid]/sigma)**2)
    smoothness[supported] = np.bincount(inverse[valid], weights=weights, minlength=e)[supported] / valid_count[supported]
    i, j = edge_rows.T
    adjacency = coo_matrix((np.ones(e), (i, j)), shape=(m, m)).tocsr()
    components, labels = connected_components(adjacency, directed=False)
    degree = np.bincount(edge_rows.ravel(), minlength=m)
    active = degree > 0
    audit = dict(contacts.audit, N=len(normals), M=m, E=e, cross_contacts=len(pairs), components=int(components),
                 component_sizes=np.bincount(labels).tolist(), degree=quantiles(degree),
                 active_nodes=int(active.sum()), isolated_nodes=int((~active).sum()),
                 active_points=int(counts[active].sum()), valid_normals=int(normal_valid.sum()),
                 valid_contacts=int(valid.sum()), invalid_contacts=int((~valid).sum()),
                 all_invalid_edges=int((~supported).sum()), one_contact_edges=int((total == 1).sum()),
                 contacts_per_edge=quantiles(total), angle_rad=quantiles(angles),
                 edge_angle_rad=quantiles(mean_angle), affinity=quantiles(smoothness))
    timings = dict(contacts.timings, normal_aggregate_s=perf_counter()-start)
    return BoundaryGraph(m, edge_rows.T, total.astype(np.int64), valid_count.astype(np.int64),
                         mean_angle, smoothness, audit, timings, angles)
