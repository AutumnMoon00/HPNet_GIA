"""Immutable, lossless pred_v1 sidecars. Publication is atomic across writers."""
import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np

from utils.sp_feature_cache import arrays_sha, encoded, file_sha
from utils.sp_primitive_geometry import geometry_types

WIDTHS = {"embedding": 128, "type_logits": 10, "param_pred": 22}


def validate(arrays, nodes):
    if nodes < 1 or set(arrays) != {*WIDTHS, "pred_type_raw", "pred_type_geom"}:
        raise ValueError("unexpected prediction schema")
    for key, width in WIDTHS.items():
        a = arrays[key]
        if a.shape != (nodes, width) or a.dtype != np.float32:
            raise ValueError(f"invalid {key} shape or dtype")
        if key != "param_pred" and not np.isfinite(a).all():
            raise ValueError(f"nonfinite {key}")
    raw = arrays["type_logits"].argmax(-1)
    for key, expected in (("pred_type_raw", raw), ("pred_type_geom", geometry_types(raw))):
        if arrays[key].dtype != np.int64 or not np.array_equal(arrays[key], expected):
            raise ValueError(f"inconsistent {key}")


def read(path, identity, checksum=None):
    if checksum and file_sha(path) != checksum:
        raise ValueError(f"file checksum differs: {path}")
    with h5py.File(path, "r") as f:
        if identity["split"] not in ("train", "val") or json.loads(f.attrs["identity"]) != identity:
            raise ValueError(f"incompatible prediction identity: {path}")
        arrays = {key: ds[()] for key, ds in f.items()}
        validate(arrays, identity["nodes"])
        if arrays_sha(arrays) != f.attrs["payload_sha256"]:
            raise ValueError(f"changed prediction payload: {path}")
    return arrays


def publish(path, identity, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial") as temp:
        with h5py.File(temp.name, "w") as f:
            f.attrs["identity"] = encoded(identity).decode()
            f.attrs["payload_sha256"] = arrays_sha(arrays)
            for key, value in arrays.items():
                f.create_dataset(key, data=value)
        read(temp.name, identity)
        try:
            os.link(temp.name, path)
        except FileExistsError:
            if arrays_sha(read(path, identity)) != arrays_sha(arrays):
                raise ValueError(f"conflicting immutable sidecar: {path}")
