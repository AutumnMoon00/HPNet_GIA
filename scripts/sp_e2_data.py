"""Frozen E1 inputs and independently checked original members for E2-00."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from ABC_data_preparation.validate_superpoint_dataset import read_validated_file
from experiments.e1.data import forward
from experiments.e1_07.data import Records
from experiments.e1_07.protocol import load_selected, resolve
from models.sp_geom_multiscale_fusion import MultiscaleGeometryDGCNN
from utils.sp_e2_prediction_cache import WIDTHS
from utils.sp_feature_cache import arrays_sha, encoded, file_sha, sha
from utils.sp_primitive_geometry import geometry_types

SETTINGS = Path("configs/e2/e2_00_prediction_geometry_audit.yaml")
REFERENCE = Path("configs/e2/reference_lock.yaml")


def config(path):
    return yaml.safe_load(Path(path).read_text())


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def read_ids(path):
    ids = Path(path).read_text().splitlines()
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"empty or duplicate IDs in {path}")
    return ids


def calibration_ids(train, settings):
    def rank(oid):
        return sha((settings["calibration_prefix"] + oid).encode())
    chosen = set(sorted(train, key=rank)[:settings["calibration_objects"]])
    return [oid for oid in train if oid in chosen]


def load_parent(device):
    ref = config(REFERENCE)
    parent = Path(ref["parent"])
    cfg, _ = resolve(parent / "protocol.yaml")
    ckpt, selection = load_selected(parent, cfg, device)
    if selection["checkpoint_sha256"] != ref["checkpoint_sha256"] or selection["mode"] != "full":
        raise ValueError("unexpected parent checkpoint")
    model = MultiscaleGeometryDGCNN(cfg["k"]).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return parent, cfg, selection, model


def state_digest(model):
    return arrays_sha({k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


@torch.inference_mode()
def predict(model, inputs, device):
    if model.training:
        raise ValueError("parent must be in evaluation mode")
    heads = forward(model, inputs, device)
    arrays = {key: heads[key][0].cpu().numpy() for key in WIDTHS}
    arrays["pred_type_raw"] = arrays["type_logits"].argmax(-1)
    arrays["pred_type_geom"] = geometry_types(arrays["pred_type_raw"])
    return arrays


def object_record(records, index, producer):
    # Records verifies both multiscale inventories against the current source.
    sample = records.read(index)
    oid = sample["object_id"]
    split = records.dataset.split
    prepared, original = records.dataset.paths(oid)
    data = read_validated_file(prepared, original_path=original, allow_invalid_params=True)
    entry = json.loads(records.index[split, oid][1])
    mapping = arrays_sha(dict(point2sp=data["point2sp"], ids=data["source_superpoint_id"]))
    geometry = arrays_sha(dict(points=data["points"], units=data["unit_normals"],
                               normal=sample["sp_normal"], centroid=data["centroid"], counts=data["counts"]))
    if mapping != entry["mapping_sha256"] or geometry != entry["geometry_sha256"]:
        raise ValueError(f"{oid}: original member identity mismatch")
    np.testing.assert_array_equal(data["point2sp"], sample["point2sp"])
    inputs = {k: sample[k] for k in ("sp_centroid", "sp_normal", "geom")}
    members = {k: data[k] for k in ("points", "point2sp", "counts", "source_superpoint_id", "unit_normals")}
    identity = dict(schema="pred_v1", producer=producer, split=split, object_id=oid,
                    nodes=len(data["counts"]), points=len(data["points"]), prepared=str(prepared),
                    original=str(original), source=data["source_path"], mapping_sha256=mapping,
                    geometry_sha256=geometry, inputs_sha256=arrays_sha(inputs))
    return inputs, members, identity, sample
