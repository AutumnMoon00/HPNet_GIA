"""Build and audit the E1-00 geometry cache from verified E0 manifests."""
import argparse
import csv
import fcntl
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml
import h5py

from ABC_data_preparation.validate_superpoint_dataset import read_validated_file
from dataloader.SuperpointABCDataset import SuperpointABCDataset, representative_normals
from utils.sp_geometric_features import SCHEMA, extract
from utils.sp_feature_cache import (arrays_sha, encoded, file_sha, fit_scaler, load_scaler,
                                    publish, read_cache, sha, transform)


def write_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def manifests(root, lock):
    if file_sha(root/"SHA256SUMS") != lock["manifest_bundle_sha256"]:
        raise ValueError("manifest bundle mismatch")
    ids = {}
    for name, digest in lock["manifest_sha256"].items():
        path = root/name
        if file_sha(path) != digest:
            raise ValueError(f"{path}: manifest hash mismatch")
        items = path.read_text().splitlines()
        if len(set(items)) != len(items):
            raise ValueError(f"{path}: duplicate IDs")
        ids[path.stem] = items
    seen = set()
    for split, count in lock["protocol"]["split_counts"].items():
        if len(ids[split]) != count or seen.intersection(ids[split]):
            raise ValueError(f"{split}: coverage or overlap")
        seen.update(ids[split])
    for key, split in (("one", "train"), ("ten", "train"), ("validation_subset", "val")):
        if not set(ids[key]).issubset(ids[split]):
            raise ValueError(f"{key}: outside frozen {split}")
    return ids


def process(task):
    split, oid, cfg = task
    dataset = SuperpointABCDataset(cfg["prepared_root"], cfg["original_root"], split, [oid])
    prepared, original = dataset.paths(oid)
    sidecar = Path(cfg["cache"])/(oid+".h5")
    row = dict(split=split, object_id=oid, prepared=str(prepared), original=str(original),
               path=str(sidecar), stage="validation")
    try:
        start = time.perf_counter()
        data = read_validated_file(prepared, original_path=original, allow_invalid_params=True)
        membership, counts = data["point2sp"], data["counts"]
        normal, fallback, valid = representative_normals(data["normal"], data["mean_normal_length"],
                                                        membership, data["unit_normals"])
        if not valid.all():
            raise ValueError("invalid E0 representative")
        row["nodes"], row["points"] = len(counts), len(membership)
        binding = dict(split=split, object_id=oid, nodes=len(counts), points=len(membership),
                       prepared=str(prepared), original=str(original), source=data["source_path"],
                       schema=SCHEMA, schema_sha256=sha(encoded(SCHEMA)), extractor=cfg["extractor"],
                       mapping_sha256=arrays_sha(dict(point2sp=membership, ids=data["source_superpoint_id"])),
                       geometry_sha256=arrays_sha(dict(points=data["points"], units=data["unit_normals"],
                           normal=normal, centroid=data["centroid"], counts=counts)))
        row["identity"] = encoded(binding).decode()
        row["stage"] = "cache"
        row["reused"] = int(sidecar.exists())
        if not row["reused"]:
            payload = extract(data["points"], data["unit_normals"], membership, counts, normal, fallback)
            publish(sidecar, binding, payload)
        payload = read_cache(sidecar, binding)
        row["payload_sha256"] = arrays_sha(payload)
        if oid in cfg["replay_ids"]:
            again = extract(data["points"], data["unit_normals"], membership, counts, normal, fallback)
            if arrays_sha(again) != row["payload_sha256"]:
                raise ValueError("independent extraction differs")
        row.update(singletons=int((counts == 1).sum()), degenerate=int(payload["sp_pca_degenerate"].sum()),
                   fallback=int(fallback.sum()), bytes=sidecar.stat().st_size,
                   seconds=time.perf_counter()-start, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception as exc:
        row["error"] = repr(exc)
    return row


def cached(row):
    return read_cache(row["path"], json.loads(row["identity"]), row["payload_sha256"])["sp_geom_raw"]


def smoke_hashes(cfg, selected):
    paths = set()
    for split, ids in selected.items():
        dataset = SuperpointABCDataset(cfg["prepared_root"], cfg["original_root"], split, ids)
        for oid in ids:
            prepared, original = dataset.paths(oid)
            with h5py.File(prepared, "r") as f:
                paths.update((prepared, original, Path(f["abcparts"].attrs["source_geon_file"])))
    return {str(p):file_sha(p) for p in sorted(paths)}


def run(args):
    start = time.perf_counter()
    cfg = yaml.safe_load(args.config.read_text())
    lock_path = Path(cfg["reference_lock"])
    lock = json.loads(lock_path.read_text())
    archive = Path(lock["parent"])
    cfg.update({k:lock["protocol"][k] for k in ("original_root", "prepared_root")})
    root = archive/"manifests"
    ids = manifests(root, lock)
    if file_sha(archive/"protocol.yaml") != lock["protocol_sha256"]:
        raise ValueError("reference protocol changed")
    with Path(cfg["historical_objects"]).open() as stream:
        historical = {(r["split"], r["object_id"]):r for r in csv.DictReader(stream)}
    selected = {s:ids[s] for s in ("train", "val", "test")}
    smoke = dict(train=ids["ten"].copy(), val=ids["validation_subset"][:cfg["smoke_validation_count"]])
    for split in smoke:
        rows = [historical[split, oid] for oid in selected[split]]
        ordered = sorted(rows, key=lambda r:int(r["superpoints"]))
        extras = [ordered[0], ordered[-1], *(r for r in rows if int(r["normal_fallback_sps"]))]
        smoke[split] = list(dict.fromkeys(smoke[split] + [r["object_id"] for r in extras]))
    if args.mode == "smoke":
        selected = smoke
    cfg["replay_ids"] = smoke["train"] + smoke["val"]
    files = [Path(p) for p in ("utils/sp_geometric_features.py", "utils/sp_feature_cache.py",
             "dataloader/SuperpointABCDataset.py", "ABC_data_preparation/validate_superpoint_dataset.py",
             "scripts/prepare_sp_e1_features.py", "scripts/sp_e1_audit_report.py", "run_e1_geometry_audit.sh")]
    cfg["extractor"] = sha(encoded({str(p):file_sha(p) for p in files[:5]}))
    cfg["audit_code_sha256"] = sha(encoded({str(p):file_sha(p) for p in files}))
    cfg["lock_sha256"] = file_sha(lock_path)
    cfg["mode"] = args.mode
    key = sha(encoded([lock["manifest_bundle_sha256"], cfg["extractor"], SCHEMA, args.mode]))
    cfg["cache"] = str(Path(cfg["cache_root"])/key)
    out = Path(cfg["results_root"])/(args.resume or args.run_id)
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    with (out/".run.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, cfg, out, ids, root, selected, smoke, files, historical, start)


def execute(args, cfg, out, ids, root, selected, smoke, files, historical, start):
    from scripts.sp_e1_audit_report import describe, benchmark
    if args.resume:
        if (out/"PASS").exists() or yaml.safe_load((out/"resolved_config.yaml").read_text()) != cfg:
            raise ValueError("completed or incompatible resume")
    else:
        (out/"resolved_config.yaml").write_text(yaml.safe_dump(cfg))
        shutil.copytree(root, out/"manifests")
        for path in files:
            target = out/"source"/path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        shutil.copyfile(args.config, out/"source"/"audit_config.yaml")
    provenance = dict(host=platform.node(), command=sys.argv, workers=args.workers,
                      job=os.environ.get("SLURM_JOB_ID"), versions={p:version(p) for p in
                      ("numpy","h5py","torch","scikit-learn","matplotlib","PyYAML")},
                      sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                      status=subprocess.check_output(["git","status","--short"],text=True))
    (out/"provenance.json").write_bytes(encoded(provenance))
    (out/"feature_schema.json").write_bytes(encoded(SCHEMA))
    (out/"selected_ids.json").write_bytes(encoded(selected))
    tasks = [(s,i,cfg) for s, items in selected.items() for i in items]
    original_hashes = smoke_hashes(cfg, smoke)
    records, failures = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(process, tasks, chunksize=8):
            ref = historical[row["split"], row["object_id"]]
            if "error" not in row and any(row[k] != int(ref[col]) for k,col in
                    (("nodes","superpoints"),("points","points"),("fallback","normal_fallback_sps"))):
                row.update(stage="alignment", error="historical E0 counts differ")
            (failures if "error" in row else records).append(row)
            processed = len(records) + len(failures)
            if processed % 1000 == 0:
                print(f"{processed}/{len(tasks)} processed, {len(failures)} failures", flush=True)
    failure_fields = ["split","object_id","stage","prepared","original","path","error"]
    write_csv(out/"failed_records.csv", failures, failure_fields)
    if failures:
        write_csv(out/f"failures-{time.time_ns()}.csv", failures, failure_fields)
    fields = ["split","object_id","nodes","points","path","identity","payload_sha256","reused",
              "singletons","degenerate","fallback","bytes","seconds","rss_kib"]
    write_csv(out/"cache_manifest.csv", records, fields)
    coverage = []
    for split, items in selected.items():
        rows = [r for r in records if r["split"] == split]
        coverage.append(dict(split=split, expected=len(items), verified=len(rows),
                failed=sum(r["split"] == split for r in failures), missing=len(items)-len(rows),
                **{k:sum(r[k] for r in rows) for k in
                ("points","nodes","reused","bytes","singletons","degenerate","fallback")}))
    write_csv(out/"coverage.csv", coverage, coverage[0].keys())
    if failures:
        raise ValueError(f"{len(failures)} failures, see {out}/failed_records.csv")
    train = [r for r in records if r["split"] == "train"]
    def fit():
        stream = (("train", r["object_id"], cached(r)) for r in train)
        source = dict(train_manifest=sha(("\n".join(selected["train"])+"\n").encode()),
                      training_inputs=sha(encoded([(r["identity"], r["payload_sha256"]) for r in train])),
                      extractor=cfg["extractor"], mode=args.mode)
        return fit_scaler(stream, selected["train"], source)
    scaler = fit()
    if scaler != fit() or scaler["fit_nodes"] != sum(r["nodes"] for r in train):
        raise ValueError("training scaler replay failed")
    scaler_path = out/"train_scaler.json"
    scaler_path.write_bytes(encoded(scaler))
    digest = file_sha(scaler_path)
    (out/"train_scaler.sha256").write_text(digest+"\n")
    scaler = load_scaler(scaler_path, digest)
    departures = np.zeros(9, dtype=np.int64)
    for row in records:
        raw = cached(row)
        transform(raw, scaler)
        departures += ((np.abs(raw - np.array(scaler["mean"])) > scaler["threshold"])
                       & scaler["constant"]).sum(axis=0)
    benchmark(out, cfg, records, scaler)
    describe(out, cfg, records)
    if smoke_hashes(cfg, smoke) != original_hashes:
        raise ValueError("source or prepared file changed during audit")
    (out/"checked_source_hashes.json").write_bytes(encoded(original_hashes))
    wall = time.perf_counter()-start
    total_bytes = sum(r["bytes"] for r in records)
    summary = dict(mode=args.mode, coverage=coverage, scaler_sha256=digest, lock_sha256=cfg["lock_sha256"],
                   cache=cfg["cache"], cache_bytes=total_bytes, objects=len(records), wall_s=wall,
                   peak_worker_rss_kib=max(r["rss_kib"] for r in records),
                   peak_driver_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   constant_departures=departures.tolist(), constant_channels=scaler["constant"],
                   invalid_normal_nodes=0, nonfinite_rows=0,
                   projected_sidecar_bytes=int(total_bytes/len(records)*sum(map(len,(ids["train"],ids["val"],ids["test"])))))
    (out/"summary.json").write_bytes(encoded(summary))
    corr = np.loadtxt(out/"figures/train_correlations.csv", delimiter=",", skiprows=1)
    pairs = [f"{SCHEMA['names'][i]} and {SCHEMA['names'][j]} ({corr[i,j]:.3f})"
             for i,j in zip(*np.triu_indices(9,1)) if abs(corr[i,j]) >= .9]
    included = ", ".join(sorted(p.stem for p in (out/"examples").glob("*.npz")))
    (out/"AUDIT.md").write_text(f"# E1-00 {args.mode} audit\n\nVerified {len(records):,} aligned objects in {wall:.1f} seconds. "
        f"The {args.mode} scaler fits {scaler['fit_nodes']:,} training nodes. Cache size is {total_bytes:,} bytes. "
        "See coverage.csv, timings.csv, figures/, examples/, and summary.json for denominators and costs. "
        "Category and purity summaries use eligible-majority E0 supervision after fitting.\n\n"
        f"Training channels at or below the scaler threshold: {sum(scaler['constant'])}. "
        f"Training pairs with absolute Pearson correlation at least 0.9: {', '.join(pairs) or 'none'}. "
        "Undefined correlations in the CSV indicate zero variance. Histograms use all split nodes. "
        "Scatter plots use at most 20,000 evenly spaced training rows in manifest order. "
        f"Example regions available in this run: {included}.\n\n"
        "Timing starts at first process-local dataset access and includes validation and I/O. "
        "The combined first read includes sidecar digest checks and scaler transform. "
        "Warm timings retrieve already materialized arrays. OS file-cache state is uncontrolled.\n")
    (out/"PASS").write_text(digest+"\n")
    print(out, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke","full"])
    parser.add_argument("--config", type=Path, default=Path("configs/e1/e1_00_geometry_audit.yaml"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--run-id", default=f"local-{time.time_ns()}")
    parser.add_argument("--resume")
    args = parser.parse_args()
    for name in (args.run_id, args.resume):
        if name and (Path(name).name != name or name in (".","..")):
            parser.error("run ID must be a directory name")
    run(args)
