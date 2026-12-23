"""Read verified E2 cached predictions and aligned original member geometry for E3."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.sp_e2_data import object_record
from utils.sp_boundary_graph import validate_membership
from utils.sp_e2_prediction_cache import read
from utils.sp_feature_cache import arrays_sha


@dataclass
class ReferenceOutput:
    F: np.ndarray
    H_ref: np.ndarray
    raw_types: np.ndarray


@dataclass
class Record:
    object_id: str
    points: np.ndarray
    normals: np.ndarray
    point2sp: np.ndarray
    counts: np.ndarray
    reference: ReferenceOutput
    sample: dict
    identity: dict
    prediction_row: dict


def read_record(bundle, records, index):
    if records.dataset.split != "val":
        raise ValueError("E3-00 is restricted to validation records")
    _, members, identity, sample = object_record(records, index, bundle.producer)
    oid = identity["object_id"]
    row = bundle.inventory[oid]
    for key in ("mapping_sha256", "geometry_sha256"):
        if identity[key] != row[key]:
            raise ValueError(f"{oid}: changed {key}")
    counts, membership = members["counts"], members["point2sp"]
    m, n = int(row["M"]), int(row["N"])
    validate_membership(membership, counts, n)
    if (m != identity["nodes"] or n != identity["points"] or len(counts) != m
            or not np.array_equal(counts, sample["sp_size"])
            or not np.array_equal(membership, sample["point2sp"])
            or members["points"].shape != (n, 3) or members["unit_normals"].shape != (n, 3)
            or not np.isfinite(members["points"]).all()):
        raise ValueError(f"{oid}: invalid original member alignment")
    arrays = read(Path(row["path"]), identity, row["file_sha256"])
    if arrays_sha(arrays) != row["payload_sha256"]:
        raise ValueError(f"{oid}: changed prediction payload")
    f = arrays["embedding"]
    if f.dtype != np.float32 or not np.isfinite(f).all():
        raise ValueError(f"{oid}: invalid semantic embedding")
    return Record(oid, members["points"], members["unit_normals"], membership, counts,
                  ReferenceOutput(f, f, arrays["pred_type_raw"]), sample, identity, row)
