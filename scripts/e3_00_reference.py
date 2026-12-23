"""Read-only validation evidence for the frozen E3 semantic reference."""
import json
import os
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

from scripts.sp_e2_data import config, read_ids, table
from scripts.sp_e2_validation import Validation, load_json
from utils.sp_feature_cache import encoded, file_sha, sha


CONFIG = Path("configs/e3/e3_00_boundary_graph_audit.yaml")
PRODUCTION_SOURCES = [CONFIG, Path("configs/e3/selection_protocol.yaml"), Path("run_e3.sh"),
                      *map(Path, ("utils/sp_boundary_graph.py", "utils/sp_boundary_graph_cache.py",
                                  "utils/sp_boundary_smoothness.py", "scripts/sp_e3_data.py",
                                  "scripts/evaluate_sp_e3.py", "scripts/e3_00_reference.py",
                                  "scripts/audit_sp_e3.py", "scripts/sp_e2_validation.py",
                                  "scripts/sp_e2_data.py", "utils/sp_e2_prediction_cache.py",
                                  "utils/sp_feature_cache.py", "utils/sp_clustering.py", "utils/sp_metrics.py"))]

# Each completed validation handoff is an immutable predecessor of this decision.
HANDOFFS = {
    "01": "fb1b58f4d64bbcc98a57b2c08973ff0e359c7233677dcd03cb62f91ccae8402f",
    "02": "a29950b1331eb29279913e9e9152b18b788a9434700f8a09f54e5434e700ba01",
    "03": "6fb06bad4326e76899cfa7b4cd28666b1528ac12fa19712bbb638f394b5ac3f3",
    "04": "ff151070a0219d15d903ecd3439092409e9d302ddd2df9d7d595c436796bbca2",
    "05": "427c3ca87a79a06523acf5ef69a27acec91260c4eff6b3ee898adb99076963b2",
    "06": "e7dc4f79d7ce75bd0b55921132fc3191e6ad99e3ab355c0cc36e0fb39b8383cd",
    "07": "dedae05e9f3b8d9b48dbe6f55b290b944ff36ab8e6a802d470baa991b552a0d1",
    "08": "2947aaa4f4c875786b7b39ff823edb16fcdf3d454a11a5ae5db14ce582492eba",
}


def bound(path, expected=None):
    actual = file_sha(path)
    if expected is not None and actual != expected:
        raise ValueError(f"Changed artifact: {path}")
    return dict(path=str(path), sha256=actual)


def verify_artifacts(artifacts):
    for entry in artifacts.values():
        bound(entry["path"], entry["sha256"])


def folder_artifacts(folder, hashes):
    return {str(Path(folder)/name): bound(Path(folder)/name, digest) for name, digest in hashes.items()}


def ids_digest(ids):
    return sha(("\n".join(ids)+"\n").encode())


def git_provenance():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()
    return dict(branch=git("branch", "--show-current"), git_sha=git("rev-parse", "HEAD"),
                dirty=git("status", "--short"))


def atomic_publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = encoded(value)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial") as f:
        f.write(payload)
        f.flush()
        try:
            os.link(f.name, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"Conflicting immutable receipt: {path}")


def validate_scored(folder, bundle, archived_objects, archived_instances):
    """Check full ordered coverage and metric equality with the fixed scoring protocol."""
    rows = table(folder/"objects.csv")
    instances = table(folder/"instances.csv")
    summary = load_json(folder/"summary.json")
    if [r["object_id"] for r in rows] != bundle.val_ids or summary["objects"] != len(rows):
        raise ValueError(f"Incomplete validation result: {folder}")
    for row, parent in zip(rows, archived_objects):
        for key in ("gt_instances", "type_points", "type_correct", "nodes", "points"):
            if key in parent and key in row and row[key] != parent[key]:
                raise ValueError(f"Incompatible validation coverage {folder}: {key}")
    keys = ("object_id", "gt_id", "type_id", "intersecting_sps", "support_bin")
    if [[r[k] for k in keys] for r in instances] != [[r[k] for k in keys] for r in archived_instances]:
        raise ValueError(f"Incompatible instance inventory: {folder}")
    if (abs(np.mean([float(r["miou"]) for r in rows])-summary["miou"]) > 1e-12
            or abs(sum(int(r["type_correct"]) for r in rows)/sum(int(r["type_points"]) for r in rows)
                   -summary["type_accuracy"]) > 1e-12):
        raise ValueError(f"Incompatible aggregate scores: {folder}")
    return summary["miou"]


def check_replay(original, replay):
    keys = ("object_id", "partition_sha256", "miou", "type_points", "type_correct")
    if ([[r[k] for k in keys] for r in table(original/"objects.csv")]
            != [[r[k] for k in keys] for r in table(replay/"objects.csv")]
            or table(original/"instances.csv") != table(replay/"instances.csv")):
        raise ValueError(f"Archived selection/replay mismatch: {replay}")


def check_binding(binding, bundle, settings):
    expected = dict(handoff=settings["e2_handoff_sha256"], validation_ids_sha256=settings["validation_ids_sha256"])
    if any(binding.get(k) != v for k, v in expected.items()):
        raise ValueError("E2 method used a different reference or split")
    if "selection_ids_sha256" in binding and binding["selection_ids_sha256"] != ids_digest(bundle.selection_ids):
        raise ValueError("E2 method used a different selection subset")
    if "artifacts" in binding and binding["artifacts"] != bundle.artifacts:
        raise ValueError("E2 method used a different prediction inventory")
    for path, digest in binding["sources"].items():
        bound(path, digest)


def validation_evidence(bundle, settings, archived_objects, archived_instances):
    result = []
    for number, digest in HANDOFFS.items():
        matches = list(Path("results/e2").glob(f"e2_{number}_*/**/E2_{number}_HANDOFF.json"))
        # Locate the pinned completed receipt even if additional runs are made later.
        matches = [p for p in matches if file_sha(p) == digest]
        if len(matches) != 1:
            raise ValueError(f"Cannot identify frozen E2-{number} handoff")
        path = matches[0]
        handoff = load_json(path)
        if handoff["status"] != "PASS":
            raise ValueError(f"Incomplete predecessor: {path}")
        evidence = dict(handoff=bound(path, digest))
        folder_artifacts(path.parent, handoff.get("artifacts", {}))
        if number in ("01", "02", "03", "04", "08"):
            selection_ref = (bound(handoff["selection"], handoff["selection_sha256"])
                             if number == "01" else handoff["selection"])
            verify_artifacts(dict(selection=selection_ref))
            evidence["selection"] = selection_ref
            selected = load_json(selection_ref["path"])
            check_binding(selected["binding"], bundle, settings)
            if selected["status"] != "SELECTED":
                raise ValueError("Expected a selected E2 configuration")
            original = Path(selection_ref["path"]).parent/selected["id"]
            if number == "01":
                bound(original/"objects.csv", selected["selected_objects_sha256"])
                bound(original/"instances.csv", selected["selected_instances_sha256"])
                replay = Path(handoff["result"]).parent
                bound(replay/"objects.csv", handoff["replay_objects_sha256"])
                evidence["replay"] = bound(path)
            else:
                folder_artifacts(original, selected["artifacts"])
                if number == "04":
                    replay = path.parent/selected["id"]
                    evidence["replay"] = bound(path)
                else:
                    evidence["replay"] = handoff["replay"]
                    verify_artifacts(dict(replay=handoff["replay"]))
                    receipt = load_json(handoff["replay"]["path"])
                    if (receipt["status"] != "PASS" or receipt["selection_sha256"] != selection_ref["sha256"]
                            or receipt["trial"] != selected["trial"] or handoff["settings"] != selected["trial"]):
                        raise ValueError("E2 replay settings changed")
                    replay = Path(receipt["folder"])
                    folder_artifacts(replay, receipt["artifacts"])
            check_replay(original, replay)
            scores = {f"E2-{number}": validate_scored(replay, bundle, archived_objects, archived_instances)}
            if abs(next(iter(scores.values()))-selected["miou"]) > 1e-12:
                raise ValueError("E2 selected score differs from replay")
            evidence["scores"] = {key: bound(replay/key) for key in ("summary.json", "objects.csv", "instances.csv")}
        else:
            check_binding(handoff["binding"], bundle, settings)
            evidence["evaluation"] = handoff["evaluation"]
            verify_artifacts(dict(evaluation=handoff["evaluation"]))
            evaluation = load_json(handoff["evaluation"]["path"])
            if evaluation["status"] != "PASS" or evaluation["binding"] != handoff["binding"]:
                raise ValueError("E2 diagnostic evaluation binding changed")
            original = Path(handoff["evaluation"]["path"]).parent
            folder_artifacts(original, evaluation["artifacts"])
            names = {"05": ["oracle"], "06": ["S8", "S16", "S32"], "07": ["moments"]}[number]
            scores = {}
            evidence["scores"] = {}
            for name in names:
                replay = path.parent/name
                check_replay(original/name, replay)
                scores[f"E2-{number}-{name}"] = validate_scored(replay, bundle, archived_objects, archived_instances)
                evidence["scores"][name] = {key: bound(replay/key) for key in ("summary.json", "objects.csv", "instances.csv")}
            evidence["replay"] = bound(path)
        if number == "05" and (not handoff["oracle"] or handoff["deployable"]):
            raise ValueError("Oracle eligibility changed")
        for method, miou in scores.items():
            result.append(dict(method=method, miou=miou, deployable=number != "05", evidence=evidence,
                               reason="GT oracle diagnostic" if number == "05" else "Below semantic reference"))
    return result


def build_binding(settings, bundle):
    if (str(bundle.receipt) != settings["e2_handoff"] or bundle.bandwidth != settings["b0"]
            or settings["reference_mode"] != "semantic" or not settings["test_locked"]):
        raise ValueError("Unexpected E3 reference policy")
    parent = bundle.parent
    protocol = config(settings["selection_protocol"])
    val, subset, test = (parent/"manifests"/name for name in ("val.txt", "validation_subset.txt", "test.txt"))
    assets = dict(e2_handoff=bound(bundle.receipt, settings["e2_handoff_sha256"]),
                  e2_reference=bound(bundle.path("reference"), settings["e2_reference_sha256"]),
                  checkpoint=bound(parent/"best_checkpoint.pt", settings["checkpoint_sha256"]),
                  validation_inventory=bound(bundle.path("validation_manifest"), settings["validation_inventory_sha256"]),
                  val_manifest=bound(val, settings["validation_ids_sha256"]),
                  selection_manifest=bound(subset, protocol["selection_ids_sha256"]),
                  test_manifest_identity=bound(test, settings["test_ids_sha256"]),
                  archived_objects=bound(bundle.archived_objects), archived_instances=bound(bundle.archived_instances),
                  archived_metrics=bound(parent/"full_validation/evaluation.json"),
                  analytic_coverage=bound(bundle.path("validation").parent/"coverage.csv"),
                  selection_protocol=bound(settings["selection_protocol"]))
    ids = settings["smoke_ids"]
    if (len(ids) != 17 or len(set(ids)) != len(ids) or not set(ids) <= set(bundle.val_ids)
            or ids_digest(ids) != settings["smoke_ids_sha256"] or len(bundle.selection_ids) != 100
            or str(subset) != protocol["selection_ids"] or protocol["b0"] != settings["b0"]
            or not protocol["test_locked"]):
        raise ValueError("Invalid E3 smoke or selection manifest")
    archived_objects, archived_instances = table(bundle.archived_objects), table(bundle.archived_instances)
    summary = load_json(assets["archived_metrics"]["path"])
    parent_score = summary["miou"]
    if (summary["split"] != "val" or summary["bandwidth"] != settings["b0"] or summary["epoch"] != 70
            or summary["objects"] != 3999 or [r["object_id"] for r in archived_objects] != bundle.val_ids
            or len(archived_instances) != 67738 or parent_score != 0.644181391521215
            or abs(np.mean([float(r["miou"]) for r in archived_objects])-parent_score) > 1e-12):
        raise ValueError("Frozen semantic reference metrics changed")
    evidence = validation_evidence(bundle, settings, archived_objects, archived_instances)
    if any(row["deployable"] and row["miou"] >= parent_score for row in evidence):
        raise ValueError("Completed E2 evidence requires reconsidering the reference choice")
    evidence.insert(0, dict(method="E2-00", miou=parent_score, deployable=True, reason="Highest deployable validation score",
                            evidence={k: assets[k] for k in ("e2_handoff", "archived_objects", "archived_instances", "archived_metrics")}))
    versions = {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "h5py", "torch", "PyYAML", "matplotlib")}
    sources = {str(p): file_sha(p) for p in PRODUCTION_SOURCES}
    graph_config_hash = sha(encoded(dict(graph=settings["graph"], edge=settings["edge"], scipy=versions["scipy"],
                                         numpy=versions["numpy"], schema=settings["graph_schema"],
                                         sources={p: h for p, h in sources.items() if p.startswith("utils/sp_boundary_graph")})))
    partition_digest = sha(encoded(dict(inventory=assets["validation_inventory"]["sha256"],
                                        source_revision=bundle.lock["source_sha256"], roots=[bundle.parent_protocol[k]
                                        for k in ("original_root", "prepared_root")])))
    return dict(reference_id=settings["reference_id"], parent=str(parent), reference_mode="semantic", beta=0,
                G=None, b0=settings["b0"], F="pred_v1/embedding float32 [M,128]", H_ref="F",
                reference_api="scripts.sp_e3_data.read_record", clustering="utils.sp_clustering.cluster",
                scorer="utils.sp_metrics.score", type_map=bundle.lock["type_map"], decoder=load_json(bundle.path("decoder")),
                seed=bundle.lock["seed"], replay_tolerance=settings["replay_tolerance"], assets=assets,
                protocol=bundle.parent_protocol, prediction_producer=bundle.producer, evidence=evidence,
                full_val_scores=summary, versions=versions, sources=sources, graph_config_hash=graph_config_hash,
                source_partition_digest=partition_digest, selection_protocol=protocol,
                smoke_ids=ids, smoke_ids_sha256=ids_digest(ids), test_locked=True)


def check_lock(lock, binding):
    if lock["binding"] != binding or lock["binding_sha256"] != sha(encoded(binding)):
        raise ValueError("E3 reference or implementation binding changed")
    if "reference_replay" in lock:
        verify_artifacts(dict(replay=lock["reference_replay"]))
        replay = load_json(lock["reference_replay"]["path"])
        if replay["status"] != "PASS" or replay["ids"] != binding["smoke_ids"]:
            raise ValueError("Frozen reference replay did not pass")
        verify_artifacts(replay["artifacts"])


def preflight(settings=None):
    settings = settings or config(CONFIG)
    bundle = Validation()
    return bundle, build_binding(settings, bundle)
