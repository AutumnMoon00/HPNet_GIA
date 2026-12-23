"""Verified immutable boundary_v1 HDF5 sidecars, independent of E2 caches."""
import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np

from utils.sp_boundary_graph import BoundaryGraph
from utils.sp_feature_cache import arrays_sha, encoded, file_sha, sha


SCHEMA = "boundary_v1"
FIELDS = dict(edge_index="int64", contact_count="int64", valid_contact_count="int64",
              mean_angle_rad="float64", mean_smoothness="float64")


def validate(graph, identity):
    m, n = identity["M"], identity["N"]
    if identity["schema"] != SCHEMA or m < 1 or n < m or graph.nodes != m:
        raise ValueError("Invalid boundary graph identity")
    arrays = graph.arrays()
    e = len(graph.contact_count)
    for key, dtype in FIELDS.items():
        expected = (2, e) if key == "edge_index" else (e,)
        if arrays[key].shape != expected or arrays[key].dtype != np.dtype(dtype):
            raise ValueError(f"Invalid boundary graph {key} shape or dtype")
    i, j = graph.edge_index
    if ((i < 0).any() or (j >= m).any() or (i >= j).any()
            or not np.array_equal(graph.edge_index.T, np.unique(graph.edge_index.T, axis=0))):
        raise ValueError("Invalid, duplicate or unordered boundary edges")
    total, valid = graph.contact_count, graph.valid_contact_count
    angle, weight = graph.mean_angle_rad, graph.mean_smoothness
    if ((total < 1).any() or (valid < 0).any() or (valid > total).any()
            or not np.isfinite(angle[valid > 0]).all() or not np.isnan(angle[valid == 0]).all()
            or ((angle[valid > 0] < 0) | (angle[valid > 0] > np.pi/2)).any()
            or not np.isfinite(weight).all() or ((weight < 0) | (weight > 1)).any()
            or (weight[valid == 0] != 1).any()):
        raise ValueError("Invalid contact counts, angles or affinities")
    audit = graph.audit
    expected = dict(N=n, M=m, E=e, cross_contacts=int(total.sum()),
                    valid_contacts=int(valid.sum()), invalid_contacts=int((total-valid).sum()),
                    all_invalid_edges=int((valid == 0).sum()), one_contact_edges=int((total == 1).sum()),
                    active_nodes=int((graph.degree > 0).sum()), isolated_nodes=int((graph.degree == 0).sum()))
    if any(audit.get(key) != value for key, value in expected.items()):
        raise ValueError("Boundary graph audit disagrees with payload")


def graph_digest(graph):
    """Deterministic graph identity; timings are protected separately."""
    return sha(encoded(dict(payload=arrays_sha(graph.arrays()), audit=graph.audit)))


def read(path, identity, checksum=None):
    if checksum is not None and file_sha(path) != checksum:
        raise ValueError(f"Boundary file checksum differs: {path}")
    with h5py.File(path, "r") as f:
        if json.loads(f.attrs["identity"]) != identity or set(f) != set(FIELDS):
            raise ValueError(f"Incompatible boundary identity or schema: {path}")
        arrays = {key: f[key][()] for key in FIELDS}
        metadata = json.loads(f.attrs["metadata"])
        if (sha(encoded(metadata)) != f.attrs["metadata_sha256"]
                or arrays_sha(arrays) != f.attrs["payload_sha256"]):
            raise ValueError(f"Corrupt boundary payload or metadata: {path}")
        graph = BoundaryGraph(identity["M"], **arrays, **metadata)
        validate(graph, identity)
        if graph_digest(graph) != f.attrs["graph_sha256"]:
            raise ValueError(f"Changed boundary graph digest: {path}")
    return graph


def publish(path, identity, graph):
    validate(graph, identity)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(audit=graph.audit, timings=graph.timings)
    digest = graph_digest(graph)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial") as temp:
        with h5py.File(temp.name, "w") as f:
            f.attrs["identity"] = encoded(identity).decode()
            f.attrs["metadata"] = encoded(metadata).decode()
            f.attrs["metadata_sha256"] = sha(encoded(metadata))
            f.attrs["payload_sha256"] = arrays_sha(graph.arrays())
            f.attrs["graph_sha256"] = digest
            for name, value in graph.arrays().items():
                f.create_dataset(name, data=value)
        read(temp.name, identity)
        try:
            os.link(temp.name, path)
        except FileExistsError:
            if graph_digest(read(path, identity)) != digest:
                raise ValueError(f"Conflicting immutable boundary sidecar: {path}")
    return read(path, identity)
