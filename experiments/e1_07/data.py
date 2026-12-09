"""Append local inputs to the verified all-active E1-04 sample in node order."""
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from experiments.e1.data import Records as BaseRecords
from experiments.e1_06.protocol import late_protocol
from scripts.prepare_sp_e1_07_features import binding
from utils.sp_feature_cache import file_sha, load_scaler
from utils.sp_local_feature_cache import assemble, read_cache


@lru_cache(maxsize=2)
def inventory(audit, checksum):
    path = audit/"cache_manifest.csv"
    if file_sha(path) != checksum:
        raise ValueError("local inventory digest differs")
    selected = json.loads((audit/"selected_ids.json").read_text())
    expected = [(s,o) for s in ("train","val","test") for o in selected.get(s, [])]
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    keys = [(r["split"],r["object_id"]) for r in rows]
    if keys != expected:
        raise ValueError("duplicate, missing or unordered local cache rows")
    return dict(zip(keys, rows))


class Records(BaseRecords):
    def __init__(self, cfg, split, ids):
        super().__init__(late_protocol(), split, ids)
        audit = Path(cfg["local_audit"])
        self.local_index = inventory(audit, cfg["local_inventory_sha256"])
        if any((split, oid) not in self.local_index for oid in self.dataset.object_ids):
            raise ValueError("requested split contains objects outside the local feature audit")
        self.local_scaler = load_scaler(audit/"local_scaler.json", cfg["local_scaler_sha256"])
        self.composite = load_scaler(audit/"composite_scaler.json", cfg["composite_sha256"])
        self.local_mask = cfg["mask"]

    def read(self, index):
        # BaseRecords verifies the live point geometry and membership against this exact base identity.
        sample = super().read(index)
        key = self.dataset.split, sample["object_id"]
        row = self.local_index[key]
        _, base, checksum = self.index[key]
        expected = binding(json.loads(base), checksum, self.composite["extractor"], self.composite["extraction_config"])
        if json.loads(row["identity"]) != expected:
            raise ValueError("local inventory does not match verified base geometry or node order")
        payload = read_cache(row["path"], expected, row["payload_sha256"])
        if not np.array_equal(payload["total"][:,0], sample["sp_size"]):
            raise ValueError("local node support differs")
        sample["geom"] = assemble(sample["geom"], payload, self.local_scaler, self.local_mask)
        return sample
