"""Atomic HDF5 sidecars and training-node population statistics."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np

from utils.sp_geometric_features import SCHEMA


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    checksum = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def arrays_sha(arrays):
    checksum = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        arr = np.ascontiguousarray(value, dtype=value.dtype.newbyteorder("<"))
        checksum.update(encoded([name, arr.dtype.str, arr.shape]))
        checksum.update(arr.tobytes())
    return checksum.hexdigest()


def read_cache(path, expected, payload_sha=None):
    with h5py.File(path, "r") as f:
        meta = json.loads(f.attrs["identity"])
        if meta != expected or meta["schema"] != SCHEMA:
            raise ValueError(f"{path}: incompatible source, partition, or schema")
        arrays = {name: ds[()] for name, ds in f.items()}
        digest = arrays_sha(arrays)
        if digest != f.attrs["payload_sha256"] or (payload_sha and digest != payload_sha):
            raise ValueError(f"{path}: payload digest mismatch")
    types = dict(sp_geom_raw="f4", sp_normal_valid_count="i8", sp_normal_fallback="?",
                 sp_pca_degenerate="?", sp_normal_resultant="f4", sp_normal_valid_fraction="f4")
    if arrays.keys() != types.keys():
        raise ValueError(f"{path}: unexpected fields")
    for name, arr in arrays.items():
        shape = (meta["nodes"], 9) if name == "sp_geom_raw" else (meta["nodes"],)
        if arr.shape != shape or arr.dtype != np.dtype(types[name]) or not np.isfinite(arr).all():
            raise ValueError(f"{path}: invalid {name}")
    return arrays


def publish(path, identity, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".partial")
    os.close(fd)
    try:
        with h5py.File(temporary, "w") as f:
            f.attrs["identity"] = encoded(identity).decode()
            f.attrs["payload_sha256"] = arrays_sha(arrays)
            for name, arr in arrays.items():
                f.create_dataset(name, data=arr)
        read_cache(temporary, identity)
        try:
            os.link(temporary, path)  # Atomic no-overwrite publication in the same directory.
        except FileExistsError:
            read_cache(path, identity, arrays_sha(arrays))
    finally:
        os.unlink(temporary)


def fit_scaler(records, train_ids, provenance):
    if not train_ids or len(set(train_ids)) != len(train_ids):
        raise ValueError("invalid training manifest")
    mean = np.zeros(9)
    m2 = np.zeros(9)
    count = 0
    seen = []
    for split, oid, values in records:
        if split != "train" or len(seen) >= len(train_ids) or oid != train_ids[len(seen)]:
            raise ValueError("scaler fit outside ordered training manifest")
        x = np.asarray(values, dtype="f8")
        if x.ndim != 2 or x.shape[1] != 9 or not len(x) or not np.isfinite(x).all():
            raise ValueError("invalid scaler input")
        batch_mean = x.mean(axis=0)
        delta = batch_mean - mean
        n = len(x)
        total = count + n
        m2 += ((x-batch_mean)**2).sum(axis=0) + delta**2 * count * n / total
        mean += delta * (n / total)
        count = total
        seen.append(oid)
    if list(train_ids) != seen:
        raise ValueError("incomplete scaler fit")
    std = np.sqrt(m2 / count)
    return dict(schema_sha256=sha(encoded(SCHEMA)), names=SCHEMA["names"], dtype="float64",
                threshold=1e-12, constant=(std <= 1e-12).tolist(), mean=mean.tolist(),
                std=std.tolist(), fit_nodes=count, train_ids=seen, provenance=provenance)


def transform(raw, scaler, mask=None):
    if scaler["schema_sha256"] != sha(encoded(SCHEMA)) or scaler["names"] != SCHEMA["names"]:
        raise ValueError("incompatible scaler schema")
    mask = np.ones(9) if mask is None else np.asarray(mask)
    if mask.shape != (9,) or not np.isin(mask, [0, 1]).all():
        raise ValueError("expected nine binary mask slots")
    active = ~np.asarray(scaler["constant"]) & mask.astype(bool)
    out = np.zeros_like(raw, dtype=np.float32)
    out[:, active] = (raw[:, active] - np.array(scaler["mean"])[active]) / np.array(scaler["std"])[active]
    if not np.isfinite(out).all():
        raise ValueError("nonfinite standardized features")
    return out


def load_scaler(path, expected_digest):
    data = Path(path).read_bytes()
    if sha(data) != expected_digest:
        raise ValueError("scaler digest mismatch")
    return json.loads(data)
