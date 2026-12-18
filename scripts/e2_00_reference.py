"""Publish the E2 reference only after checking a fresh parent selection replay."""
import argparse
import json
import os
from pathlib import Path

from scripts.sp_e2_data import REFERENCE, config, read_ids, table
from utils.sp_feature_cache import encoded, file_sha, sha


def freeze(replay):
    ref = config(REFERENCE)
    parent = Path(ref["parent"])
    selection = json.loads((parent/"selection.json").read_text())
    actual = json.loads((replay/"evaluation.json").read_text())
    cfg = config(parent/"protocol.yaml")
    provenance = json.loads((replay/"provenance.json").read_text())
    if (replay.resolve().parent != Path("results/e2").resolve() or actual["split"] != "selection"
            or Path(actual["checkpoint"]).resolve() != (parent/"best_checkpoint.pt").resolve()
            or actual["bandwidth"] != selection["bandwidth"] or actual["epoch"] != selection["epoch"]
            or abs(actual["miou"] - selection["miou"]) > 1e-8 or "L40S" not in provenance["gpu"]):
        raise ValueError("incompatible reference replay")
    bw = selection["bandwidth"]
    objects = f"objects_{bw}.csv"
    archive = table(parent / f"epoch_{selection['epoch']}" / objects)
    fresh = table(replay / objects)
    ids = read_ids(parent/"manifests/validation_subset.txt")
    if [r["object_id"] for r in fresh] != ids or len(archive) != len(ids):
        raise ValueError("selection coverage mismatch")
    for a,b in zip(archive,fresh):
        for key in ("object_id","partition_sha256","miou","type_points","type_correct"):
            if a[key] != b[key]:
                raise ValueError(f"selection replay differs: {key}")
    val = read_ids(parent/"manifests/val.txt")
    scores = {}
    inventory = {}
    for p in sorted(Path("results/e1").glob("*/seed_*/full-*/full_validation/evaluation.json")):
        result = json.loads(p.read_text())
        run = p.parent.parent
        selected = json.loads((run/"selection.json").read_text())
        archived_cfg = config(run/"protocol.yaml")
        checkpoint_sha = file_sha(run/"best_checkpoint.pt")
        if (selected["mode"] != "full" or checkpoint_sha != selected["checkpoint_sha256"]
                or any(result[k] != selected[k] for k in ("epoch","bandwidth"))
                or file_sha(run/"manifests/SHA256SUMS") != file_sha(parent/"manifests/SHA256SUMS")
                or file_sha(run/"source/utils/sp_metrics.py") != file_sha(parent/"source/utils/sp_metrics.py")
                or archived_cfg["coordinates"] != cfg["coordinates"]):
            raise ValueError(f"incompatible archived checkpoint or evaluator: {run}")
        rows = table(p.parent / f"objects_{result['bandwidth']}.csv")
        if [r["object_id"] for r in rows] != val or result["split"] != "val":
            raise ValueError(f"incompatible validation run: {p}")
        scores[str(p.parent.parent)] = result["miou"]
        inventory[str(run)] = dict(checkpoint=checkpoint_sha, protocol=file_sha(run/"protocol.yaml"),
                                   selection=file_sha(run/"selection.json"),validation=file_sha(p))
    if max(scores, key=scores.get) != str(parent):
        raise ValueError("validation inventory changed, review parent")
    assets = [parent/name for name in ("best_checkpoint.pt","protocol.yaml","selection.json","manifests/SHA256SUMS",
                                        "full_validation/evaluation.json","full_validation/"+objects)]
    assets += list((parent/"manifests").glob("*.txt"))
    assets += [Path(cfg["audit"])/name for name in ("train_scaler.json","cache_manifest.csv","feature_schema.json")]
    assets += [Path(cfg["local_audit"])/name for name in ("local_scaler.json","composite_scaler.json","cache_manifest.csv","feature_schema.json")]
    hashes = {str(p):file_sha(p) for p in assets}
    if hashes[str(parent/"best_checkpoint.pt")] != ref["checkpoint_sha256"]:
        raise ValueError("checkpoint checksum differs")
    # Bind the original training sources. The replay snapshot also includes new E2
    # files, whose later audit/report changes should not invalidate raw predictions.
    source = json.loads((parent/"source_hashes.json").read_text())
    current_source = json.loads((replay/"source_hashes.json").read_text())
    for path in source:
        if current_source.get(path)!=source[path]:
            raise ValueError(f"parent source drift at {path}")
    lock = dict(parent=str(parent), experiment=cfg["experiment"], seed=cfg["seed"], assets=hashes,
                selection=selection, validation_scores=scores, candidate_inventory=inventory,
                replay=str(replay), replay_score=actual,
                replay_provenance=provenance, protocol=cfg, source_sha256=source,
                training_provenance=json.loads((parent/"provenance.json").read_text()),
                heads=dict(embedding=128,type_logits=10,param_pred=22, type_head="raw logits"),
                type_map=[9,1,2,3,4,5,9,9,2,9], cone_policy="unverified_cone_layout",
                metric="utils.sp_metrics.score", replay_tolerance=1e-8)
    path = Path(ref["reference_lock"])
    tmp = replay/"verified_reference_lock.json"
    payload = encoded(lock)
    if tmp.exists():
        if tmp.read_bytes()!=payload:
            raise ValueError("replay lock changed")
    else:
        with tmp.open("xb") as stream:
            stream.write(payload)
    try:
        os.link(tmp,path)
    except FileExistsError:
        if path.read_bytes()!=payload:
            raise ValueError("immutable reference lock already exists")
    decision = path.with_name("REFERENCE_DECISION.md")
    if not decision.exists():
        decision.write_text(f"# E2 reference decision\n\n{parent} led the compatible full-validation runs with {scores[str(parent)]:.6%} mIoU on {len(val)} objects. The L40S replay reproduced {len(ids)} ordered partitions and {actual['miou']:.6%} selection mIoU. See {replay} and reference_lock.json for the inventory and hashes.\n")
    return sha(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    print(freeze(parser.parse_args().replay))
