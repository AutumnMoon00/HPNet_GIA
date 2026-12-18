"""Collect verified E2-00 artifacts for subsequent affinity experiments."""
import json
from pathlib import Path

import numpy as np

from scripts.sp_e2_data import SETTINGS, calibration_ids, config, read_ids, table
from utils.sp_feature_cache import file_sha


def load(path):
    return json.loads(path.read_text())


def verified_stage(root, pattern, ids, producer, required):
    for folder in sorted(root.glob(pattern), key=lambda p:p.stat().st_mtime,reverse=True):
        if not (folder/"prediction_manifest.csv").is_file() or not (folder/required).is_file():
            continue
        if read_ids(folder/"selected_ids.txt") == ids and load(folder/"provenance.json")["producer"] == producer:
            return folder
    raise ValueError(f"missing verified {pattern} stage")


def collect(audit, reference):
    lock=load(reference)
    parent=Path(lock["parent"])
    root=audit.parent
    producer=load(audit/"provenance.json")["producer"]
    if producer["reference"]!=file_sha(reference):
        raise ValueError("handoff reference mismatch")
    selection_ids=read_ids(parent/"manifests/validation_subset.txt")
    val=read_ids(parent/"manifests/val.txt")
    settings=config(SETTINGS)
    train=calibration_ids(read_ids(parent/"manifests/train.txt"),settings)
    if read_ids(audit/"selected_ids.txt")!=val:
        raise ValueError("full validation coverage required")
    train_audit=verified_stage(root,"audit-*",train,producer,"sigma_calibration.json")
    replay=verified_stage(root,"replay-*",selection_ids,producer,"replay.csv")
    smoke=verified_stage(root,"smoke-*",selection_ids[:settings["smoke_objects"]],producer,"cache_parity.json")
    calibration=load(train_audit/"sigma_calibration.json")
    if calibration["train_ids"]!=train or not np.isfinite(calibration["s0"]) or calibration["s0"]<=0:
        raise ValueError("training calibration mismatch")
    coverage=load(audit/"summary.json")["coverage"]
    for folder,ids in ((smoke,selection_ids[:settings["smoke_objects"]]),(replay,selection_ids),
                       (train_audit,train),(audit,val)):
        state=load(folder/"frozen_state.json")
        if state["before"]!=state["after"] or state!=load(replay/"frozen_state.json"):
            raise ValueError("inconsistent frozen states")
        inventory=table(folder/"prediction_manifest.csv")
        if [r["object_id"] for r in inventory]!=ids:
            raise ValueError("incomplete prediction inventory")
    if [r["object_id"] for r in table(audit/"replay.csv")]!=val:
        raise ValueError("incomplete validation replay")
    paths=dict(reference=reference,validation_manifest=audit/"prediction_manifest.csv",
               validation=audit/"summary.json",calibration=train_audit/"sigma_calibration.json",
               training_manifest=train_audit/"prediction_manifest.csv",decoder=audit/"decoder_policy.json",
               schema=audit/"prediction_schema.json",selection_protocol=audit/"selection_protocol.yaml",
               replay=replay/"replay.csv",smoke=smoke/"cache_parity.json",validity=audit/"candidate_validity.csv")
    return dict(status="PASS",parent=str(parent),validation_objects=len(val),calibration_objects=len(train),
                s0=calibration["s0"],coverage=coverage,validation_metrics=load(audit/"summary.json"),
                artifacts={k:dict(path=str(p),sha256=file_sha(p)) for k,p in paths.items()})
