"""Join E0 supervision and verified E1-00 geometry by original object and node identity."""
import csv
from functools import lru_cache
import json
from pathlib import Path

import torch

from ABC_data_preparation.validate_superpoint_dataset import read_validated_file
from dataloader.SuperpointABCDataset import make_object
from scripts.sp_e0_data import Records as E0Records
from utils.sp_feature_cache import arrays_sha, file_sha, load_scaler, read_cache, transform


@lru_cache(maxsize=1)
def inventory(audit, expected):
    path = audit/"cache_manifest.csv"
    if file_sha(path) != expected:
        raise ValueError("unexpected E1 cache manifest")
    with path.open() as stream:
        rows = {(r["split"], r["object_id"]): (r["path"], r["identity"], r["payload_sha256"])
                for r in csv.DictReader(stream)}
    ordered = [(s, oid) for s in ("train", "val", "test")
               for oid in (audit/"manifests"/(s+".txt")).read_text().splitlines()]
    if list(rows) != ordered:
        raise ValueError("cache coverage differs from audited manifests")
    return rows


class Records(E0Records):
    def __init__(self, cfg, split, ids):
        super().__init__(cfg, split, ids)
        audit = Path(cfg["audit"])
        self.index = inventory(audit, cfg["inventory_sha256"])
        self.scaler = load_scaler(audit/"train_scaler.json", cfg["scaler_sha256"])
        if self.scaler["train_ids"] != (audit/"manifests/train.txt").read_text().splitlines():
            raise ValueError("scaler fit IDs differ from train manifest")
        self.mask = cfg["mask"]

    def read(self, index):
        split, oid = self.dataset.split, self.dataset.object_ids[index]
        prepared, original = self.dataset.paths(oid)
        path, identity, checksum = self.index[split, oid]
        expected = json.loads(identity)
        data = read_validated_file(prepared, original_path=original, allow_invalid_params=True)
        record = make_object(data)
        mapping = arrays_sha(dict(point2sp=data["point2sp"], ids=data["source_superpoint_id"]))
        geometry = arrays_sha(dict(points=data["points"], units=data["unit_normals"],
                                   normal=record["sp_normal"], centroid=data["centroid"], counts=data["counts"]))
        live = dict(split=split, object_id=oid, prepared=str(prepared), original=str(original),
                    source=data["source_path"], nodes=len(data["counts"]), points=len(data["point2sp"]),
                    mapping_sha256=mapping, geometry_sha256=geometry)
        if not record["sp_normal_valid"].all() or any(expected[k] != v for k,v in live.items()):
            raise ValueError(f"{split}/{oid}: source geometry differs from audited partition")
        raw = read_cache(path, expected, checksum)["sp_geom_raw"]
        sample = {k:record[k] for k in self.fields}
        return dict(sample, object_id=oid, geom=transform(raw, self.scaler, self.mask))


def forward(model, sample, device):
    tensors = [torch.as_tensor(sample[k], dtype=torch.float32, device=device)[None]
               for k in ("sp_centroid", "sp_normal", "geom")]
    return model(*tensors)
