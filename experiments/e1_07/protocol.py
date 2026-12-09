"""Frozen E1-07 identities, manifest coverage and checkpoint validation."""
import json
from pathlib import Path
import tempfile

import torch
import yaml

from experiments.e1.protocol import INVENTORY, LOCK, SCALER
from experiments.e1_06.protocol import AUDIT, verify_manifests
from experiments.e1_07.provenance import archive, base_reference
from scripts.sp_e0_data import setup as base_setup
from utils.sp_feature_cache import encoded, file_sha, sha
from utils.sp_local_feature_cache import SCHEMA_SHA
from utils.sp_local_surface_variation import SCHEMA

ACTIVE = "e1_07_allgeom_multiscale_late"
LOCALOFF = ACTIVE + "_localoff"
ROOT = Path("results/e1/e1_07_feature_audit")


def resolve(path, local_audit=None):
    spec = yaml.safe_load(Path(path).read_text())
    name = spec["experiment"]
    if name not in (ACTIVE, LOCALOFF):
        raise ValueError("unexpected E1-07 identity")
    cfg, lock = base_reference()
    fixed = dict(experiment=name, architecture="late_residual_13_32_256_v1", schema=SCHEMA["version"],
                 scales=SCHEMA["scales"], mask=SCHEMA["masks"]["active" if name == ACTIVE else "localoff"],
                 reference_lock="results/e1/reference_lock.json", audit=str(AUDIT), local_audit_root=str(ROOT))
    if local_audit is None and "local_audit" not in spec:
        raise ValueError("supply --local-audit pointing to a completed E1-07 feature audit")
    audit = Path(local_audit or spec["local_audit"])
    if audit.resolve().parent != ROOT.resolve():
        raise ValueError("unexpected local audit directory")
    audit = ROOT / audit.resolve().name
    manifest = audit/"composite_scaler.json"
    digest = file_sha(manifest)
    if (audit/"PASS").read_text().strip() != digest:
        raise ValueError("local audit pass marker differs")
    composite = json.loads(manifest.read_text())
    expected = dict(schema_sha256=SCHEMA_SHA, lock_sha256=LOCK, base_inventory_sha256=INVENTORY,
                    base_scaler_sha256=SCALER, local_scaler_sha256=file_sha(audit/"local_scaler.json"),
                    local_inventory_sha256=file_sha(audit/"cache_manifest.csv"), selected_sha256=file_sha(audit/"selected_ids.json"))
    if (any(composite.get(k) != v for k,v in expected.items()) or file_sha(audit/"feature_schema.json") != SCHEMA_SHA
            or composite["mode"] not in ("full","smoke")):
        raise ValueError("incompatible feature audit")
    verify_manifests(audit/"manifests", lock)
    selected = json.loads((audit/"selected_ids.json").read_text())
    splits = ("train","val","test") if composite["mode"] == "full" else ("train","val")
    if set(selected) != set(splits):
        raise ValueError("unexpected audit splits")
    for s in splits:
        frozen = (audit/"manifests"/(s+".txt")).read_text().splitlines()
        items = selected[s]
        if (len(items) != len(set(items)) or not set(items) <= set(frozen)
                or composite["mode"] == "full" and items != frozen):
            raise ValueError("audit coverage differs from frozen split")
    scaler = json.loads((audit/"local_scaler.json").read_text())
    if (scaler["train_ids"] != selected["train"] or scaler["train_sha256"] != sha(("\n".join(selected["train"])+"\n").encode())
            or scaler["schema_sha256"] != SCHEMA_SHA):
        raise ValueError("local scaler training identity differs")
    cfg.update(fixed, local_audit=str(audit), audit_mode=composite["mode"], schema_sha256=SCHEMA_SHA,
               composite_sha256=digest, local_scaler_sha256=expected["local_scaler_sha256"],
               local_inventory_sha256=expected["local_inventory_sha256"])
    if spec not in (fixed, cfg):
        raise ValueError("configuration differs from frozen multiscale protocol")
    return cfg, lock


def contract(cfg):
    return {k:cfg[k] for k in ("experiment","architecture","mask","schema","scales","schema_sha256",
            "inventory_sha256","scaler_sha256","local_inventory_sha256","local_scaler_sha256",
            "composite_sha256","lock_sha256","audit_mode")}


def setup(path, output, mode, device, manifest_root=None, local_audit=None):
    cfg, lock = resolve(path, local_audit)
    if mode in ("full","pilot") and cfg["audit_mode"] != "full":
        raise ValueError("pilot and full training require production features and scaler")
    manifests = manifest_root or Path(lock["parent"])/"manifests"
    verify_manifests(manifests, lock)
    with tempfile.TemporaryDirectory() as tmp:
        resolved = Path(tmp)/"protocol.yaml"
        resolved.write_text(yaml.safe_dump(cfg, sort_keys=True))
        cfg, ids = base_setup(resolved, output, mode, device, manifests)
    archive(output)
    (output/"feature_schema.json").write_bytes(encoded(SCHEMA))
    return cfg, ids


def load_selected(run, cfg, device, checkpoint_path=None):
    path = checkpoint_path or run/"best_checkpoint.pt"
    selection = json.loads((run/"selection.json").read_text())
    if file_sha(path) != selection["checkpoint_sha256"]:
        raise ValueError("selected checkpoint digest differs")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    ordered = {p.stem:p.read_text().splitlines() for p in (run/"manifests").glob("*.txt")}
    if (ckpt["ordered_manifests"] != ordered or ckpt["protocol"] != yaml.safe_load((run/"protocol.yaml").read_text())
            or ckpt["contract"] != contract(cfg) or ckpt["protocol_sha256"] != file_sha(run/"protocol.yaml")
            or ckpt["manifest_sha256"] != file_sha(run/"manifests/SHA256SUMS")
            or any(ckpt[k] != selection[k] for k in ("mode","epoch","bandwidth"))
            or cfg["stages"][ckpt["mode"]]["validation"] != selection["selection_manifest"]
            or ckpt["mode"] in ("pilot","full") and cfg["audit_mode"] != "full"):
        raise ValueError("checkpoint, protocol or selection differs")
    return ckpt, selection
