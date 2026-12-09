"""Extract local surface variation and fit a train-only scaler on frozen object IDs."""
import argparse
import csv
import json
from importlib.metadata import version
import os
import platform
import resource
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from ABC_data_preparation.validate_superpoint_dataset import read_validated_file
from dataloader.SuperpointABCDataset import representative_normals
from experiments.e1.protocol import INVENTORY, SCALER
from experiments.e1_06.protocol import AUDIT
from experiments.e1_07.provenance import archive, base_reference
from scripts.prepare_sp_e1_features import manifests
from scripts.sp_e0_data import csv_rows
from utils.sp_feature_cache import read_cache as read_base_cache
from utils.sp_feature_cache import arrays_sha, encoded, file_sha, sha
from utils.sp_local_feature_cache import SCHEMA_SHA, fit_scaler, publish, read_cache
from utils.sp_local_surface_variation import SCHEMA, extract

CONFIG = Path("configs/e1/e1_07_feature_audit.yaml")
ROOT = Path("results/e1/e1_07_feature_audit")


def binding(base, base_checksum, extractor, config_digest):
    keys = ("split", "object_id", "nodes", "points", "geometry_sha256", "mapping_sha256")
    return dict({k: base[k] for k in keys}, base_identity_sha256=sha(encoded(base)),
                base_payload_sha256=base_checksum, extractor=extractor,
                extraction_config=config_digest, schema_sha256=SCHEMA_SHA)


def process(task):
    row, cache, extractor, config_digest, chunk = task
    start = time.perf_counter()
    base = json.loads(row["identity"])
    identity = binding(base, row["payload_sha256"], extractor, config_digest)
    data = read_validated_file(Path(base["prepared"]), original_path=Path(base["original"]), allow_invalid_params=True)
    counts, membership = data["counts"], data["point2sp"]
    normal, _, valid = representative_normals(data["normal"], data["mean_normal_length"], membership, data["unit_normals"])
    geometry = arrays_sha(dict(points=data["points"], units=data["unit_normals"], normal=normal,
                               centroid=data["centroid"], counts=counts))
    mapping = arrays_sha(dict(point2sp=membership, ids=data["source_superpoint_id"]))
    if (not valid.all() or geometry != base["geometry_sha256"] or mapping != base["mapping_sha256"]
            or data["source_path"] != base["source"] or len(counts) != base["nodes"]
            or (base["object_id"], base["split"]) != (row["object_id"], row["split"])):
        raise ValueError(f"{base['object_id']}: original mapping or geometry differs")
    read_base_cache(row["path"], base, row["payload_sha256"])
    path = cache/base["split"]/(base["object_id"]+".h5")
    reused = path.exists()
    if not reused:
        publish(path, identity, extract(data["points"], membership, counts, chunk_size=chunk))
    before = time.perf_counter()
    payload = read_cache(path, identity)
    read_s = time.perf_counter() - before
    return dict(split=base["split"], object_id=base["object_id"], nodes=len(counts), points=len(membership),
                path=str(path), identity=encoded(identity).decode(), payload_sha256=arrays_sha(payload),
                reused=int(reused), bytes=path.stat().st_size, read_s=read_s, seconds=time.perf_counter()-start,
                max_members=int(counts.max()), collapsed=int((counts<=9).sum()),
                missing8=int(payload["missing"][:,0].sum()), missing24=int(payload["missing"][:,1].sum()),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def cached(row):
    return read_cache(row["path"], json.loads(row["identity"]), row["payload_sha256"])


def diagnostics(rows, scaler, out):
    bins = {}
    departures = np.zeros(4, dtype=int)
    moments = {}
    for row in rows:
        p = cached(row)
        counts = p["total"][:, 0]
        for j, k in enumerate(SCHEMA["scales"]):
            for size, keep in (("1-2", counts<=2), ("3-9", (counts>2)&(counts<=9)),
                               ("10-25", (counts>9)&(counts<=25)), (">25", counts>25)):
                stats = bins.setdefault((row["split"], k, size), np.zeros(4, dtype="i8"))
                stats += [keep.sum(), p["missing"][keep,j].sum(), counts[keep].sum(), p["valid"][keep,j].sum()]
        raw = p["raw"].astype("f8")
        valid = ~p["missing"].repeat(2, axis=1)
        departures += (valid & np.asarray(scaler["constant"]) & (abs(raw-scaler["mean"]) > 1e-12)).sum(axis=0)
        # Pairwise-complete raw moments include diagonals for per-channel distributions.
        for i in range(4):
            for j in range(i, 4):
                x, y = raw[valid[:, i] & valid[:, j]][:, [i,j]].T
                stats = moments.setdefault((row["split"], i, j), np.zeros(6))
                stats += [len(x), x.sum(), y.sum(), x@x, y@y, x@y]
    csv_rows(out/"validity.csv", [dict(split=s,k=k,node_size=size,nodes=int(n),missing=int(m),
             missing_fraction=m/n if n else None, queries=int(q), valid_queries=int(v),valid_fraction=v/q if q else None)
             for (s,k,size),(n,m,q,v) in bins.items()])
    distributions = []
    for (s,i,j),(n,sx,sy,xx,yy,xy) in moments.items():
        vx = max(0, n*xx-sx*sx)
        vy = max(0, n*yy-sy*sy)
        distributions.append(dict(split=s, channel_x=SCHEMA["names"][9+i], channel_y=SCHEMA["names"][9+j],
                             count=int(n), mean_x=sx/n if n else None, std_x=np.sqrt(vx)/n if n else None,
                             correlation=(n*xy-sx*sy)/np.sqrt(vx*vy) if vx*vy else None))
    csv_rows(out/"feature_distributions.csv", distributions)
    return departures.tolist()


def run(mode, out, workers):
    start = time.perf_counter()
    cfg = yaml.safe_load(CONFIG.read_text())
    if (cfg["schema"], cfg["scales"], cfg["compute_dtype"], cfg["relative_tau"], cfg["covariance"],
        cfg["base_audit"], cfg["reference_lock"], cfg["results_root"]) != (
            SCHEMA["version"], SCHEMA["scales"], "float64", 1e-12, "population", str(AUDIT),
            "results/e1/reference_lock.json", str(ROOT)):
        raise ValueError("unexpected extraction protocol")
    _, lock = base_reference()
    root = Path(lock["parent"])/"manifests"
    ids = manifests(root, lock)
    with (AUDIT/"cache_manifest.csv").open() as stream:
        base = list(csv.DictReader(stream))
    selected = {s: ids[s] for s in ("train", "val", "test")}
    if [(r["split"], r["object_id"]) for r in base] != [(s,o) for s,items in selected.items() for o in items]:
        raise ValueError("base inventory differs from frozen manifests")
    if mode == "smoke":
        selected = dict(train=list(dict.fromkeys(ids["ten"]+ids["one"])), val=ids["validation_subset"][:3])
        for s in selected:
            selected[s].append(cfg["smoke_largest_nodes"][s])
            group = [r for r in base if r["split"] == s]
            for fn in (min, max):
                oid = fn(group, key=lambda r:int(r["nodes"]))["object_id"]
                if oid not in selected[s]:
                    selected[s].append(oid)
    out.mkdir(parents=True, exist_ok=False)
    archive(out)
    shutil.copytree(root, out/"manifests")
    (out/"selected_ids.json").write_bytes(encoded(selected))
    (out/"feature_schema.json").write_bytes(encoded(SCHEMA))
    sources = json.loads((out/"source_hashes.json").read_text())
    versions = {k:version(k) for k in ("numpy","scipy","h5py","torch","scikit-learn","PyYAML")}
    source_identity = {k:sources[k] for k in (
        "utils/sp_local_surface_variation.py", "utils/sp_local_feature_cache.py", "utils/sp_feature_cache.py",
        "utils/sp_geometric_features.py", "scripts/prepare_sp_e1_07_features.py",
        "ABC_data_preparation/validate_superpoint_dataset.py", "dataloader/SuperpointABCDataset.py")}
    extractor = sha(encoded(dict(sources=source_identity, numpy=versions["numpy"], scipy=versions["scipy"])))
    config_digest = file_sha(CONFIG)
    cache = Path(cfg["cache_root"])/sha(encoded([extractor,config_digest,SCHEMA_SHA]))
    index = {(r["split"], r["object_id"]):r for r in base}
    tasks = [(index[s,oid],cache,extractor,config_digest,cfg["chunk_size"]) for s,items in selected.items() for oid in items]
    with ProcessPoolExecutor(workers) as pool:
        rows = []
        for row in pool.map(process, tasks, chunksize=4):
            rows.append(row)
            if len(rows) % 1000 == 0:
                print(f"{len(rows)}/{len(tasks)} verified", flush=True)
    csv_rows(out/"cache_manifest.csv", rows)
    scaler = fit_scaler(((r["split"],r["object_id"],cached(r)) for r in rows if r["split"]=="train"), selected["train"])
    (out/"local_scaler.json").write_bytes(encoded(scaler))
    departures = diagnostics(rows, scaler, out)
    composite = dict(mode=mode, schema_sha256=SCHEMA_SHA, extractor=extractor, extraction_config=config_digest,
                     lock_sha256=file_sha(cfg["reference_lock"]), base_inventory_sha256=INVENTORY,
                     base_scaler_sha256=SCALER, local_scaler_sha256=file_sha(out/"local_scaler.json"),
                     local_inventory_sha256=file_sha(out/"cache_manifest.csv"), selected_sha256=file_sha(out/"selected_ids.json"))
    (out/"composite_scaler.json").write_bytes(encoded(composite))
    summary = dict(mode=mode, coverage={s:len(items) for s,items in selected.items()}, workers=workers,
                   wall_s=time.perf_counter()-start, cache_bytes=sum(r["bytes"] for r in rows),
                   peak_worker_rss_kib=max(r["rss_kib"] for r in rows), max_members=max(r["max_members"] for r in rows),
                   mean_local_read_s=np.mean([r["read_s"] for r in rows]), constant_departures=departures,
                   collapsed_fraction=sum(r["collapsed"] for r in rows)/sum(r["nodes"] for r in rows),
                   host=platform.node(), command=sys.argv, job=os.environ.get("SLURM_JOB_ID"))
    summary["versions"] = versions
    (out/"summary.json").write_bytes(encoded(summary))
    (out/"PASS").write_text(file_sha(out/"composite_scaler.json")+"\n")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["smoke","full"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in (".","..") or args.workers < 1:
        parser.error("expected a fresh run ID and positive worker count")
    run(args.mode, ROOT/args.run_id, args.workers)
