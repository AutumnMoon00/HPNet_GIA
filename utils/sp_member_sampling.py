"""Stable, nested samples of original member rows for the E2-06 affinity."""

import hashlib
from dataclasses import dataclass

import numpy as np

from utils.sp_feature_cache import arrays_sha

VERSION = "member_hash_v1"


@dataclass(frozen=True)
class MemberSample:
    positions: np.ndarray
    row_ids: np.ndarray
    counts: np.ndarray

    @property
    def digest(self):
        return arrays_sha(dict(row_ids=self.row_ids.astype(np.int64), counts=self.counts.astype(np.int64)))


def sample_members(object_id, membership, counts, caps, seed, *, row_ids=None, node_ids=None):
    """Select once per group, preserving stable original row order in each result."""
    membership, counts = np.asarray(membership), np.asarray(counts)
    m, n = len(counts), len(membership)
    caps = tuple(dict.fromkeys(caps))
    if (type(object_id) is not str or not object_id or "|" in object_id or not object_id.isascii()
            or type(seed) is not int or seed < 0 or not caps
            or any(type(cap) is not int or cap <= 0 for cap in caps)):
        raise ValueError("Invalid deterministic member sampling policy")
    if (membership.shape != (n,) or counts.shape != (m,) or not m
            or membership.dtype.kind not in "iu" or counts.dtype.kind not in "iu"
            or (counts <= 0).any() or (membership < 0).any() or (membership >= m).any()
            or not np.array_equal(np.bincount(membership.astype(np.intp), minlength=m), counts)):
        raise ValueError("Invalid member mapping or counts")
    row_ids = np.arange(n, dtype=np.int64) if row_ids is None else np.asarray(row_ids)
    node_ids = np.arange(m, dtype=np.int64) if node_ids is None else np.asarray(node_ids)
    for ids, size in ((row_ids, n), (node_ids, m)):
        if (ids.shape != (size,) or ids.dtype.kind not in "iu" or (ids < 0).any()
                or len(np.unique(ids)) != size):
            raise ValueError("Invalid stable member or node IDs")

    groups = np.split(np.argsort(membership, kind="stable"), counts.cumsum()[:-1])
    selected = {cap: [] for cap in caps}
    for node, rows in zip(node_ids, groups):
        if len(rows) > min(caps):
            prefix = f"e2_06_{VERSION}|{seed}|{object_id}|{int(node)}|".encode("ascii")
            def key(position):
                rid = int(row_ids[position])
                return hashlib.sha256(prefix + str(rid).encode("ascii")).digest(), rid
            rows = np.asarray(sorted(rows, key=key), dtype=np.intp)
        for cap in caps:
            selected[cap].append(rows[:cap])
    result = {}
    for cap, groups in selected.items():
        positions = np.concatenate(groups)
        positions = positions[np.argsort(row_ids[positions], kind="stable")]
        sampled_counts = np.bincount(membership[positions].astype(np.intp), minlength=m)
        if not np.array_equal(sampled_counts, np.minimum(counts, cap)):
            raise ValueError("Sampled member counts do not match the cap")
        result[cap] = MemberSample(positions, row_ids[positions], sampled_counts)
    return result
