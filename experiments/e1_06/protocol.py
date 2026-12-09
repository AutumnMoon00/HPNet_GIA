"""Resolve the early-fusion experiment against the frozen E0-02 and E1-04 protocols."""
import json
from pathlib import Path
import shutil
import tempfile

import torch
import yaml

from experiments.e1.protocol import INVENTORY, LOCK, SCALER, contract
from scripts.sp_e0_data import setup as base_setup
from utils.sp_feature_cache import encoded, file_sha, sha
from utils.sp_geometric_features import SCHEMA


EXPERIMENT = "e1_06_allgeom_early"
ARCHITECTURE = "early_edgeconv_15_v1"
CONFIG = Path("configs/e1") / f"{EXPERIMENT}.yaml"
REFERENCE_LOCK = Path("results/e1/reference_lock.json")
AUDIT = Path("results/e1/e1_00_geometry_audit/full-4938")
LATE_RUN = Path("results/e1/e1_04_allgeom_late/seed_42/full-6634")
LATE_PROTOCOL_SHA = "2603e9a64d005392a99718780fe831ee1c890ef1f4de0a91ee09f8b825945df5"
LATE_CHECKPOINT_SHA = "72a9e78db5e635aba56e5b898779325f92707d1dd560b00b43b5f887edb7f4b4"


def frozen_lock():
    if file_sha(REFERENCE_LOCK) != LOCK:
        raise ValueError("frozen E0 reference lock differs")
    return json.loads(REFERENCE_LOCK.read_text())


def late_protocol(run=LATE_RUN):
    path = run / "protocol.yaml"
    if file_sha(path) != LATE_PROTOCOL_SHA:
        raise ValueError("expected frozen E1-04 full protocol")
    return yaml.safe_load(path.read_text())


def resolve(path):
    spec = yaml.safe_load(path.read_text())
    lock = frozen_lock()
    schema_digest = sha(encoded(SCHEMA))
    expected = dict(lock["protocol"], experiment=EXPERIMENT, architecture=ARCHITECTURE,
                    group="ALL", mask=SCHEMA["masks"]["ALL"], reference_lock=str(REFERENCE_LOCK),
                    audit=str(AUDIT), schema_sha256=schema_digest, inventory_sha256=INVENTORY,
                    scaler_sha256=SCALER, lock_sha256=LOCK, parent_bandwidth=lock["selection"]["bandwidth"])
    config_keys = ("experiment", "architecture", "group", "mask", "reference_lock", "audit")
    if spec not in ({key: expected[key] for key in config_keys}, expected):
        raise ValueError("E1-06 configuration differs from the frozen protocol")
    if dict(late_protocol(), experiment=EXPERIMENT, architecture=ARCHITECTURE) != expected:
        raise ValueError("E1-06 and E1-04 protocols differ beyond architecture and identity")
    parent = Path(lock["parent"])
    for artifact, digest in (
        (parent / "protocol.yaml", lock["protocol_sha256"]),
        (AUDIT / "feature_schema.json", schema_digest),
        (AUDIT / "cache_manifest.csv", INVENTORY),
        (AUDIT / "train_scaler.json", SCALER),
    ):
        if file_sha(artifact) != digest:
            raise ValueError(f"{artifact}: incompatible artifact")
    if (AUDIT / "PASS").read_text().strip() != SCALER:
        raise ValueError("full audit pass marker differs")
    return expected, lock


def verify_manifests(directory, lock):
    expected = dict(lock["manifest_sha256"], SHA256SUMS=lock["manifest_bundle_sha256"])
    for name, digest in expected.items():
        if file_sha(directory / name) != digest:
            raise ValueError(f"{directory / name}: frozen manifest differs")


def setup(path, output, mode, device, manifest_root=None):
    cfg, lock = resolve(path)
    manifests = manifest_root if manifest_root is not None else Path(lock["parent"]) / "manifests"
    verify_manifests(manifests, lock)
    with tempfile.TemporaryDirectory() as tmp:
        resolved = Path(tmp) / "protocol.yaml"
        resolved.write_text(yaml.safe_dump(cfg, sort_keys=True))
        cfg, ids = base_setup(resolved, output, mode, device, manifests)
    sources = (
        *Path("experiments/e1_06").glob("*.py"),
        *Path("experiments/e1").glob("*.py"),
        *Path("experiments/e0_02").glob("*.py"),
        Path("models/sp_geom_early_fusion.py"), Path("models/sp_geom_fusion.py"), Path("models/dgcnn.py"),
        Path("ABC_data_preparation/validate_superpoint_dataset.py"),
        Path("ABC_data_preparation/create_superpoint_dataset.py"),
        Path("scripts/train_sp_e0.py"), Path("scripts/evaluate_sp_e0.py"),
        Path("run_e1_06.sh"), CONFIG, Path("tests/test_early_geom_fusion.py"),
    )
    for source in sources:
        target = output / "source" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return cfg, ids


def load_selected(run, cfg, device, checkpoint_path=None):
    path = checkpoint_path if checkpoint_path is not None else run / "best_checkpoint.pt"
    selection = json.loads((run / "selection.json").read_text())
    if file_sha(path) != selection["checkpoint_sha256"]:
        raise ValueError(f"{run}: selected checkpoint digest differs")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if (checkpoint["contract"] != contract(cfg)
            or checkpoint["protocol_sha256"] != file_sha(run / "protocol.yaml")
            or checkpoint["manifest_sha256"] != file_sha(run / "manifests/SHA256SUMS")
            or any(checkpoint[k] != selection[k] for k in ("mode", "epoch", "bandwidth"))
            or selection["selection_manifest"] != cfg["stages"][selection["mode"]]["validation"]):
        raise ValueError(f"{run}: checkpoint, selection or protocol identity differs")
    return checkpoint, selection
