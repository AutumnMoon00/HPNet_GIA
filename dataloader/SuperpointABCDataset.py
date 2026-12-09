"""Read one E0 object in original point order, using the prepared GEON partition."""

from pathlib import Path

import numpy as np

from ABC_data_preparation.validate_superpoint_dataset import read_validated_file


PARAM_SLICES = {5: slice(0, 4), 1: slice(4, 8), 4: slice(8, 15), 3: slice(15, 22)}


def majority(values):
    """Smallest nonnegative ID wins a tie. Empty votes have no winner."""
    ids, counts = np.unique(values[values >= 0], return_counts=True)
    if not ids.size:
        return -1, 0
    winner = counts.argmax()
    return ids[winner], counts[winner]


def representative_normals(normal, mean_normal_length, membership, unit_normals):
    normal = normal.copy()
    fallback = mean_normal_length <= 1e-8
    valid = ~fallback
    for sp in np.flatnonzero(fallback):
        vectors = unit_normals[membership == sp].astype(np.float64)
        eigenvalues, axes = np.linalg.eigh(vectors.T @ vectors / len(vectors))
        if eigenvalues[-1] - eigenvalues[-2] > 1e-8:
            axis = axes[:, -1]
            normal[sp] = axis * np.sign(axis[np.abs(axis).argmax()])
            valid[sp] = True
    return normal, fallback, valid


def make_object(data):
    labels, types, params = data["labels"], data["types"], data["params"]
    if params.shape != (labels.size, 22) or params.dtype.kind != "f":
        raise ValueError("expected floating-point per-point T_param[N,22]")
    if np.any((types < -1) | (types > 9)):
        raise ValueError("source primitive type outside {-1,0,...,9}")
    membership, sizes = data["point2sp"], data["counts"]
    source_ids, frequency = np.unique(labels[labels >= 0], return_counts=True)
    valid_ids = source_ids[frequency > 100]
    touching = np.zeros(len(source_ids), dtype=np.int64)
    eligible = np.isin(labels, valid_ids)
    m = len(sizes)
    instances = np.full(m, -1, dtype=np.int64)
    primitive = np.full(m, -1, dtype=np.int64)
    parameters = np.zeros((m, 22), dtype=np.float32)
    param_valid = np.zeros(m, dtype=bool)
    raw_winners = np.full(m, -1, dtype=np.int64)
    raw_hits = np.zeros(m, dtype=np.int64)
    valid_hits = np.zeros(m, dtype=np.int64)
    mixed_types = np.zeros(m, dtype=bool)
    normal, fallback, normal_valid = representative_normals(
        data["normal"], data["mean_normal_length"], membership, data["unit_normals"])
    order = np.argsort(membership, kind="stable")
    for sp, ix in enumerate(np.split(order, sizes.cumsum()[:-1])):
        local = labels[ix]
        touching[np.searchsorted(source_ids, np.unique(local[local >= 0]))] += 1
        raw_winners[sp], raw_hits[sp] = majority(local)
        label, valid_hits[sp] = majority(local[eligible[ix]])
        if label >= 0:
            instances[sp] = np.searchsorted(valid_ids, label)
            members = ix[local == label]
            kind, _ = majority(types[members])
            primitive[sp] = kind
            mixed_types[sp] = np.any(types[members] != kind)
            if kind in PARAM_SLICES and not mixed_types[sp]:
                sl = PARAM_SLICES[kind]
                rows = params[members, sl]
                if (np.isfinite(rows).all() and np.any(rows[0] != 0)
                        and np.all(np.any(rows != 0, axis=1))
                        and np.allclose(rows, rows[0], rtol=1e-5, atol=1e-6)):
                    parameters[sp, sl] = rows[0]
                    param_valid[sp] = True

    winners = raw_winners[raw_winners >= 0]
    owned = np.bincount(np.searchsorted(source_ids, winners), minlength=len(source_ids))
    return dict(sp_centroid=data["centroid"], sp_normal=normal, sp_size=sizes,
                sp_normal_valid=normal_valid, sp_instance_gt=instances, sp_type_gt=primitive,
                sp_param_gt=parameters, sp_param_valid=param_valid, sp_label_valid=instances >= 0,
                sp_purity=(valid_hits / sizes).astype(np.float32), source_instance_ids=valid_ids,
                point2sp=membership.astype(np.int64), orig_instance_gt=labels, orig_type_gt=types,
                raw_hits=raw_hits, raw_purity=raw_hits / sizes, sps_per_instance=owned,
                intersecting_sps_per_instance=touching,
                eligible_points=int(eligible.sum()), valid_hits=valid_hits, mixed_types=mixed_types,
                normal_fallback=fallback, mean_normal_length=data["mean_normal_length"],
                source_normal_lengths=data["source_normal_lengths"],
                nonfinite_param_rows=int((~np.isfinite(params).all(axis=1)).sum()))


class SuperpointABCDataset:
    """Index a persisted split manifest. Samples contain separate features and GT arrays."""

    def __init__(self, root, original_root, split, object_ids):
        self.root = Path(root)
        self.original_root = Path(original_root)
        self.split = split
        self.object_ids = tuple(object_ids)

    def __len__(self):
        return len(self.object_ids)

    def paths(self, object_id):
        name = object_id + ".h5"
        path = self.root / self.split / name
        # Earlier prepared exports used flat files. Prefer the split layout.
        if not path.is_file():
            for candidate in (self.root / name, self.root / (object_id + "_superpoint_level.h5")):
                if candidate.is_file():
                    path = candidate
                    break
        return path, self.original_root / name

    def __getitem__(self, index):
        object_id = self.object_ids[index]
        path, original = self.paths(object_id)
        data = read_validated_file(path, original_path=original,
                                   allow_invalid_params=True)
        return {"object_id": object_id, **make_object(data)}
