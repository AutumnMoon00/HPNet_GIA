"""Integrity-checked local sidecars and valid-node population statistics."""
import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

from utils.sp_feature_cache import arrays_sha, encoded, sha
from utils.sp_local_surface_variation import LOCAL_NAMES, SCHEMA

SCHEMA_SHA = sha(encoded(SCHEMA))


def validate(payload, nodes):
    fields = dict(raw=(4, "f4"), valid=(2, "i8"), total=(2, "i8"), fraction=(2, "f4"), missing=(2, "?"))
    if fields.keys() != payload.keys():
        raise ValueError("unexpected local sidecar fields")
    for key, (width, dtype) in fields.items():
        arr = payload[key]
        if arr.shape != (nodes, width) or arr.dtype != dtype or not np.isfinite(arr).all():
            raise ValueError(f"invalid {key} shape, dtype or values")
    total, valid, missing = (payload[key] for key in ("total", "valid", "missing"))
    if (np.any(total <= 0) or not np.array_equal(total[:, 0], total[:, 1])
            or np.any(valid < 0) or np.any(valid > total) or not np.array_equal(missing, valid == 0)
            or not np.array_equal(payload["fraction"], (valid/total).astype("f4"))
            or np.any(payload["raw"][missing.repeat(2, axis=1)] != 0)
            or np.any(payload["raw"] < 0) or np.any(payload["raw"] > np.float32(1/3))):
        raise ValueError("inconsistent local diagnostics")


def read_cache(path, identity, checksum=None):
    with h5py.File(path, "r") as f:
        if identity["schema_sha256"] != SCHEMA_SHA or json.loads(f.attrs["identity"]) != identity:
            raise ValueError(f"{path}: local identity mismatch")
        payload = {key: ds[()] for key, ds in f.items()}
        digest = arrays_sha(payload)
        if digest != f.attrs["payload_sha256"] or checksum is not None and checksum != digest:
            raise ValueError(f"{path}: local checksum mismatch")
    validate(payload, identity["nodes"])
    if payload["total"][:, 0].sum() != identity["points"]:
        raise ValueError("total query count differs from object")
    return payload


def publish(path, identity, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checksum = arrays_sha(payload)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".partial")
    os.close(fd)
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs["identity"] = encoded(identity).decode()
            f.attrs["payload_sha256"] = checksum
            for key, arr in payload.items():
                f.create_dataset(key, data=arr)
        read_cache(tmp, identity, checksum)
        try:
            os.link(tmp, path)
        except FileExistsError:
            read_cache(path, identity, checksum)
    finally:
        os.unlink(tmp)


def fit_scaler(records, train_ids):
    train_ids = list(train_ids)
    if not train_ids or len(set(train_ids)) != len(train_ids):
        raise ValueError("invalid train manifest")
    count = np.zeros(4, dtype="i8")
    mean, m2 = np.zeros(4), np.zeros(4)
    seen = []
    for split, oid, payload in records:
        if split != "train" or len(seen) >= len(train_ids) or oid != train_ids[len(seen)]:
            raise ValueError("expected ordered training records")
        seen.append(oid)
        for j in range(4):
            x = payload["raw"][~payload["missing"][:, j//2], j].astype("f8")
            if len(x):
                total = count[j] + len(x)
                delta = x.mean() - mean[j]
                m2[j] += ((x-x.mean())**2).sum() + delta**2 * count[j] * len(x) / total
                mean[j] += delta * len(x) / total
                count[j] = total
    if seen != train_ids:
        raise ValueError("incomplete train manifest")
    std = np.sqrt(m2 / np.maximum(count, 1))
    return dict(schema_sha256=SCHEMA_SHA, names=LOCAL_NAMES, train_ids=seen,
                train_sha256=sha(("\n".join(seen)+"\n").encode()), fit_counts=count.tolist(),
                mean=mean.tolist(), std=std.tolist(), constant=(std <= 1e-12).tolist(),
                inactive=(count == 0).tolist(), threshold=1e-12)


def assemble(base, payload, scaler, mask):
    if (base.shape != (len(payload["raw"]), 9) or base.dtype != "f4"
            or scaler["schema_sha256"] != SCHEMA_SHA or scaler["names"] != LOCAL_NAMES
            or list(mask) not in SCHEMA["masks"].values()):
        raise ValueError("incompatible multiscale inputs")
    values = np.zeros_like(payload["raw"])
    for j in range(4):
        if not scaler["constant"][j] and not scaler["inactive"][j]:
            valid = ~payload["missing"][:, j//2]
            x = payload["raw"][valid, j].astype("f8")
            values[valid, j] = (x - scaler["mean"][j]) / scaler["std"][j]
    values[:, ~np.asarray(mask[9:], dtype=bool)] = 0
    if not np.isfinite(values).all():
        raise ValueError("nonfinite local inputs")
    return np.concatenate((base, values), axis=1)
