"""Read the E2-00 validation receipt and check each cached prediction against live geometry."""
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np

from experiments.e1_07.data import Records
from scripts.sp_e2_data import config, object_record, read_ids, table
from utils.sp_e2_prediction_cache import WIDTHS, read
from utils.sp_feature_cache import arrays_sha, encoded, file_sha, sha
from utils.sp_primitive_geometry import POLICY

CONFIG = Path("configs/e2/e2_01_centroid_consistency.yaml")


def load_json(path):
    return json.loads(Path(path).read_text())


@dataclass(frozen=True)
class Trial:
    bandwidth: float
    sigma: float | None = None
    k: int | None = None
    beta: float = 0

    def __post_init__(self):
        if not math.isfinite(self.bandwidth) or self.bandwidth <= 0 or not math.isfinite(self.beta) or self.beta < 0:
            raise ValueError("Invalid bandwidth or beta")
        if self.beta == 0:
            if self.k is not None or self.sigma is not None:
                raise ValueError("Semantic settings only take bandwidth")
        elif type(self.k) is not int or self.k <= 0 or self.sigma is None or not math.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("Geometry settings require positive finite sigma and positive integer K")

    @property
    def id(self):
        return sha(encoded(asdict(self)))[:16]


def index_inventory(rows, expected_ids):
    if [r["object_id"] for r in rows] != expected_ids or any(r["split"] != "val" for r in rows):
        raise ValueError("Validation prediction inventory differs from the frozen ordered manifest")
    return {r["object_id"]: r for r in rows}


class Validation:
    def __init__(self):
        self.settings = config(CONFIG)
        self.receipt = Path(self.settings["handoff"])
        handoff = load_json(self.receipt)
        if handoff["status"] != "PASS":
            raise ValueError("E2-00 handoff did not pass")
        self.artifacts = handoff["artifacts"]
        for artifact in self.artifacts.values():
            if file_sha(artifact["path"]) != artifact["sha256"]:
                raise ValueError(f"Changed handoff artifact: {artifact['path']}")
        self.lock = load_json(self.path("reference"))
        self.parent = Path(self.lock["parent"])
        if str(self.parent) != handoff["parent"]:
            raise ValueError("Incompatible frozen parent")
        for path, digest in {**self.lock["assets"], **self.lock["source_sha256"]}.items():
            if file_sha(path) != digest:
                raise ValueError(f"Changed locked reference: {path}")
        self.parent_protocol = self.lock["protocol"]
        if version("scikit-learn") != self.parent_protocol["sklearn_version"]:
            raise ValueError("Run evaluation in the frozen parent scikit-learn environment")
        self.bandwidth = self.lock["selection"]["bandwidth"]
        self.val_ids = read_ids(self.parent / "manifests/val.txt")
        self.selection_ids = read_ids(self.parent / "manifests/validation_subset.txt")
        if len(self.val_ids) != handoff["validation_objects"] or not set(self.selection_ids) <= set(self.val_ids):
            raise ValueError("Invalid validation coverage")
        self.inventory = index_inventory(table(self.path("validation_manifest")), self.val_ids)
        schema = load_json(self.path("schema"))
        calibration = load_json(self.path("calibration"))
        self.s0 = calibration["s0"]
        if (schema["format"] != "pred_v1" or schema["widths"] != WIDTHS or schema["native_dtype"] != "float32"
                or schema["derived_int64"] != ["pred_type_raw", "pred_type_geom"]
                or POLICY != load_json(self.path("decoder")) or POLICY != calibration["decoder"]
                or calibration["decoder_sha256"] != sha(encoded(POLICY))
                or self.s0 != handoff["s0"] or not math.isfinite(self.s0) or self.s0 <= 0):
            raise ValueError("Incompatible schema, decoder or training calibration")
        self.selection = config(self.path("selection_protocol"))
        if self.selection["selection_ids"] != "validation_subset" or not self.selection["test_locked"]:
            raise ValueError("Invalid validation selection protocol")
        self.producer = load_json(self.path("validation_manifest").parent / "provenance.json")["producer"]
        if (self.producer["reference"] != self.artifacts["reference"]["sha256"]
                or self.producer["checkpoint"] != self.lock["selection"]["checkpoint_sha256"]
                or self.producer["input_schema"] != self.parent_protocol["schema_sha256"]
                or self.producer["mask"] != self.parent_protocol["mask"]
                or self.producer["scaler"] != self.parent_protocol["composite_sha256"]):
            raise ValueError("Prediction producer differs from the locked reference")
        self.archived_objects = self.parent / "full_validation" / f"objects_{self.bandwidth}.csv"
        self.archived_instances = self.parent / "full_validation" / f"instances_{self.bandwidth}.csv"

    def path(self, key):
        return Path(self.artifacts[key]["path"])

    def records(self, ids):
        if len(set(ids)) != len(ids) or not set(ids) <= self.inventory.keys():
            raise ValueError("Scoring is restricted to unique frozen validation IDs")
        return Records(self.parent_protocol, "val", ids)

    def read(self, records, index):
        inputs, members, identity, sample = object_record(records, index, self.producer)
        row = self.inventory[identity["object_id"]]
        for key in ("mapping_sha256", "geometry_sha256"):
            if identity[key] != row[key]:
                raise ValueError(f"{row['object_id']}: changed {key}")
        counts = members["counts"]
        membership = sample["point2sp"]
        m, n = int(row["M"]), int(row["N"])
        if (m != identity["nodes"] or n != identity["points"] or m < 1 or len(counts) != m
                or len(membership) != n or (counts <= 0).any()
                or not np.array_equal(np.bincount(membership, minlength=m), counts)):
            raise ValueError(f"{row['object_id']}: invalid membership")
        arrays = read(Path(row["path"]), identity, row["file_sha256"])
        if arrays_sha(arrays) != row["payload_sha256"]:
            raise ValueError(f"{row['object_id']}: changed prediction payload")
        production = {key: arrays[key] for key in ("embedding", "pred_type_raw", "param_pred")}
        production["sp_centroid"] = inputs["sp_centroid"]
        return production, sample, members["points"]
