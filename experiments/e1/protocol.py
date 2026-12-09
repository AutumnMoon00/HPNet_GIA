"""Compose the selected E0 protocol with the verified full E1-00 artifact identities."""
import json
from pathlib import Path
import shutil
import tempfile

import yaml

from scripts.sp_e0_data import setup as base_setup
from utils.sp_feature_cache import encoded, file_sha, sha
from utils.sp_geometric_features import SCHEMA


GROUPS = {"e1_01_pca_late": "P", "e1_04_allgeom_late": "ALL", "e1_05_fusion_control": "CONTROL"}
LOCK = "0aa2bb3885ce2dcd48aaf499fa67143972c87a4cde44ab11d1ecb3e13108a723"
INVENTORY = "dd825aac4b40e59715582d516d993e9cf32e5c0bde1ce7e6ceb3f7dd7e8f48b0"
SCALER = "6824834c28bba359f7a75c03583a34dad0fb51da19e1c3fc5f59dad2fb52ff30"


def contract(cfg):
    return {k: cfg[k] for k in ("experiment", "architecture", "mask", "schema_sha256",
                                "inventory_sha256", "scaler_sha256", "lock_sha256")}


def setup(path, output, mode, device, manifest_root=None):
    spec = yaml.safe_load(path.read_text())
    group = GROUPS[spec["experiment"]]
    if spec["group"] != group or file_sha(spec["reference_lock"]) != LOCK:
        raise ValueError("variant or reference lock differs")
    lock = json.loads(Path(spec["reference_lock"]).read_text())
    parent = Path(lock["parent"])
    root = manifest_root or parent / "manifests"
    audit = Path(spec["audit"])
    schema_digest = sha(encoded(SCHEMA))
    for file, expected in ((parent/"protocol.yaml", lock["protocol_sha256"]),
                           (root/"SHA256SUMS", lock["manifest_bundle_sha256"]),
                           (audit/"feature_schema.json", schema_digest),
                           (audit/"cache_manifest.csv", INVENTORY), (audit/"train_scaler.json", SCALER)):
        if file_sha(file) != expected:
            raise ValueError(f"{file}: incompatible artifact")
    if (audit/"PASS").read_text().strip() != SCALER:
        raise ValueError("full audit pass marker differs")
    cfg = dict(lock["protocol"], experiment=spec["experiment"], group=group, audit=str(audit),
               reference_lock=spec["reference_lock"], architecture="late_residual_9_32_256_v1",
               mask=SCHEMA["masks"][group], schema_sha256=schema_digest, lock_sha256=LOCK,
               inventory_sha256=INVENTORY, scaler_sha256=SCALER,
               parent_bandwidth=lock["selection"]["bandwidth"])
    if any(cfg.get(k) != v for k,v in spec.items()):
        raise ValueError("configuration differs from locked protocol")
    with tempfile.TemporaryDirectory() as tmp:
        resolved = Path(tmp)/"protocol.yaml"
        resolved.write_text(yaml.safe_dump(cfg, sort_keys=True))
        cfg, ids = base_setup(resolved, output, mode, device, root)
    for file in [*Path("experiments/e1").glob("*.py"), *Path("experiments/e0_02").glob("*.py"),
                 Path("models/sp_geom_fusion.py"), Path("models/dgcnn.py"), Path("run_e1.sh"),
                 Path("ABC_data_preparation/validate_superpoint_dataset.py"), Path("scripts/train_sp_e0.py"),
                 Path("scripts/evaluate_sp_e0.py")]:
        dest = output/"source"/file
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, dest)
    return cfg, ids
