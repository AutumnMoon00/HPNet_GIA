"""Offline local PCA summaries on the original rows of each superpoint."""
import numpy as np
from scipy.spatial import cKDTree

from utils.sp_geometric_features import SCHEMA as BASE_SCHEMA

SCALES = (8, 24)
LOCAL_NAMES = [f"{stat}_sv_k{k}" for k in SCALES for stat in ("mean", "std")]
SCHEMA = dict(version="geom_v2_local_sv_8_24", base=BASE_SCHEMA,
              names=BASE_SCHEMA["names"] + LOCAL_NAMES, units=BASE_SCHEMA["units"] + ["1"] * 4,
              scales=list(SCALES), dtype="float32", compute_dtype="float64",
              support="query plus min(k,n-1) other member rows by Euclidean distance",
              ties="original member-row ID ascending", distinct="exact coordinate triple equality",
              valid="at least three distinct finite triples and covariance trace > tau",
              covariance="population", tau=BASE_SCHEMA["tau"], negative_eigenvalues="clip within tau, else fail",
              range_tolerance=1e-12, aggregation="mean and population std over valid query rows",
              missing="finite zero placeholders, neutralize both standardized channels",
              masks=dict(active=[1]*13, localoff=[1]*9+[0]*4))


def _variation(support, tau):
    """Batched population PCA. Two distinct triples cannot define valid support."""
    centered = support - support.mean(axis=1, keepdims=True)
    cov = centered.transpose(0, 2, 1) @ centered / support.shape[1]
    eig = np.linalg.eigvalsh(cov)
    if not np.isfinite(eig).all() or np.any(eig < -tau):
        raise ValueError("invalid local covariance eigenvalues")
    eig = np.maximum(eig, 0)
    trace = eig.sum(axis=1)
    different = (support != support[:, :1]).any(axis=2)
    second = support[np.arange(len(support)), different.argmax(axis=1)]
    third = (different & (support != second[:, None]).any(axis=2)).any(axis=1)
    valid = third & (trace > tau)
    values = eig[valid, 0] / trace[valid]
    if np.any(values > 1/3 + SCHEMA["range_tolerance"]):
        raise ValueError("surface variation outside bounds")
    return values


def _neighbors(tree, points, queries, k):
    # Members are in original ID order. Keep one extra candidate to detect a cutoff tie.
    _, idx = tree.query(points[queries], k=min(len(points), k+2))
    squared = ((points[idx] - points[queries, None])**2).sum(axis=2)
    squared[idx == queries[:, None]] = np.inf
    order = np.lexsort((idx, squared), axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    squared = np.take_along_axis(squared, order, axis=1)
    result = idx[:, :k].copy()
    for i in np.flatnonzero(squared[:, k-1] == squared[:, k]):
        # A tied point outside the tree result may have a smaller original row ID.
        dist = ((points - points[queries[i]])**2).sum(axis=1)
        dist[queries[i]] = np.inf
        result[i] = np.argsort(dist, kind="stable")[:k]
    return np.column_stack((queries, result))


def extract(points, membership, counts, row_ids=None, chunk_size=256):
    p = np.asarray(points, dtype=np.float64)
    membership, counts = np.asarray(membership), np.asarray(counts)
    ids = np.arange(len(p)) if row_ids is None else np.asarray(row_ids)
    if (chunk_size < 1 or p.shape != (len(p), 3) or not np.isfinite(p).all()
            or membership.shape != (len(p),) or membership.dtype.kind not in "iu"
            or counts.ndim != 1 or counts.dtype.kind not in "iu" or not len(counts)
            or np.any(counts <= 0) or not len(p) or membership.max() >= len(counts)
            or membership.min() < 0 or not np.array_equal(np.bincount(membership), counts)
            or ids.shape != (len(p),) or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(p)):
        raise ValueError("invalid coordinates, row IDs, or node membership")
    extent = np.ptp(p, axis=0)
    tau = 1e-12 * max(extent @ extent, 1e-12)
    ordered = p[np.lexsort((ids, membership))]
    total = np.repeat(counts.astype("i8")[:, None], 2, axis=1)
    valid = np.zeros_like(total)
    raw = np.zeros((len(counts), 4), dtype="f4")
    start = 0
    for node, n in enumerate(counts):
        members = ordered[start:start+n]
        start += n
        tree = cKDTree(members) if n > 9 else None
        for scale, k in enumerate(SCALES):
            if n <= k + 1:
                values = _variation(members[None], tau)
                if len(values):
                    raw[node, 2*scale] = values[0]
                    valid[node, scale] = n
            else:
                chunks = []
                for i in range(0, n, chunk_size):
                    queries = np.arange(i, min(i + chunk_size, n))
                    chunks.append(_variation(members[_neighbors(tree, members, queries, k)], tau))
                values = np.concatenate(chunks)
                valid[node, scale] = len(values)
                if len(values):
                    raw[node, 2*scale:2*scale+2] = values.mean(), values.std()
    return dict(raw=raw, valid=valid, total=total, fraction=(valid/total).astype("f4"), missing=valid == 0)
