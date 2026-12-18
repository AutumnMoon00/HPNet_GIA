"""E2-04 validation-only bandwidth selection, controls, comparisons and replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import version
import multiprocessing as mp
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter
import uuid

import numpy as np

from scripts.evaluate_sp_e2_members import point_export
from scripts.evaluate_sp_e2_geometry_only import evaluate_geometry_only
from scripts.sp_e0_data import csv_rows, save_json
from scripts.sp_e2_validation import Trial, Validation, config, load_json, read_ids, table
from scripts.sweep_sp_e2 import mean_miou, paired, summarize_result
from scripts.sweep_sp_e2_members import check_rows, check_run_rows, ids_digest, setting_artifacts, verify_semantic
from scripts.sweep_sp_e2_rms import INSTANCE_KEYS, load_records
from utils.sp_feature_cache import encoded, file_sha, sha

CONFIG = Path("configs/e2/e2_04_consistency_only.yaml")
METHOD = "geometry_only_with_semantic_fallback"
SUPPORT = ("all_nodes", "partial_nodes", "fallback")


@dataclass(frozen=True)
class Reference:
    trial: Trial
    folder: Path


def checked_reference(bundle, settings):
    receipt_path = Path(settings["mean_handoff"])
    if (settings["method"] != METHOD or Path(settings["handoff"]) != bundle.receipt
            or file_sha(bundle.receipt) != settings["handoff_sha256"]
            or file_sha(receipt_path) != settings["mean_handoff_sha256"]
            or ids_digest(bundle.selection_ids) != settings["selection_ids_sha256"]
            or ids_digest(bundle.val_ids) != settings["validation_ids_sha256"]):
        raise ValueError("Frozen experiment inputs differ")
    receipt = load_json(receipt_path)
    selection_path = Path(receipt["selection"]["path"])
    replay_path = Path(receipt["replay"]["path"])
    selection, replay = load_json(selection_path), load_json(replay_path)
    resolved = load_json(selection_path.parent/"resolved_config.json")
    folder = Path(replay["folder"])
    binding = receipt["binding"]
    if (receipt["status"] != "PASS" or receipt["method"] != "member_mean_affinity"
            or selection["status"] != "SELECTED" or replay["status"] != "PASS"
            or file_sha(selection_path) != receipt["selection"]["sha256"]
            or file_sha(replay_path) != receipt["replay"]["sha256"]
            or replay["selection_sha256"] != file_sha(selection_path)
            or receipt["settings"] != selection["trial"] or replay["trial"] != selection["trial"]
            or replay["artifacts"] != setting_artifacts(folder)
            or selection["binding"] != binding or binding["handoff"] != file_sha(bundle.receipt)
            or binding["artifacts"] != bundle.artifacts
            or binding["selection_ids_sha256"] != settings["selection_ids_sha256"]
            or binding["validation_ids_sha256"] != settings["validation_ids_sha256"]
            or resolved["selection_protocol"] != bundle.selection
            or resolved["configuration"]["numeric_policy"] != settings["numeric_policy"]
            or any(file_sha(name) != h for name, h in binding["sources"].items())
            or any(version(package) != v for package, v in binding["dependencies"].items())
            or any(file_sha(receipt_path.parent/name) != h for name, h in receipt["artifacts"].items())
            or [r["object_id"] for r in table(folder/"objects.csv")] != bundle.val_ids):
        raise ValueError("Archived E2-02 binding differs")
    return Reference(Trial(**selection["trial"]), folder)


def bandwidth_id(bandwidth):
    return sha(encoded(dict(method=METHOD, bandwidth=bandwidth)))[:16]


def choose_bandwidth(scores, parent_bw, tolerance):
    best = max(scores.values())
    return min((bw for bw in scores if best - scores[bw] <= tolerance),
               key=lambda bw: (abs(bw - parent_bw), bandwidth_id(bw)))


_worker = None


def init_worker(bundle, ids, bandwidths, policy, trial, control, verify_hybrid, compact):
    global _worker
    _worker = bundle, bundle.records(ids), bandwidths, policy, trial, control, verify_hybrid, compact


def execute_object(index):
    bundle, records, bandwidths, policy, trial, control, verify_hybrid, compact = _worker
    start = perf_counter()
    production, sample, points = bundle.read(records, index)
    io_s = perf_counter() - start
    results, parent, hybrid, _ = evaluate_geometry_only(
        production, sample, points, bandwidths, policy, trial, bundle.bandwidth,
        control=control, verify_hybrid=verify_hybrid)
    if compact:
        results = {bw: r[0]["miou"] for bw, r in results.items()}
    for record in ([*results.values()] if not compact else []) + [r for r in (parent, hybrid) if r is not None]:
        record[0]["io_s"] = io_s
    return results, parent, hybrid, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def evaluate(bundle, ids, bandwidths, policy, trial, workers, *, control=False, verify_hybrid=False, compact=False):
    start = perf_counter()
    bandwidths = tuple(dict.fromkeys(bandwidths))
    data = {bw: [] for bw in bandwidths}
    semantic, hybrid = [], []
    peak = 0

    def consume(iterator):
        nonlocal peak
        for i, (results, parent, reference, rss) in enumerate(iterator, 1):
            peak = max(peak, rss)
            for bw, record in results.items():
                data[bw].append(record)
            if parent is not None:
                semantic.append(parent)
            if reference is not None:
                hybrid.append(reference)
            if i % 500 == 0:
                print(f"{i}/{len(ids)} objects [{len(bandwidths)} bandwidths]", flush=True)

    args = bundle, ids, bandwidths, policy, trial, control, verify_hybrid, compact
    if workers == 1:
        init_worker(*args)
        consume(map(execute_object, range(len(ids))))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                                 initializer=init_worker, initargs=args) as executor:
            consume(executor.map(execute_object, range(len(ids)), chunksize=4))
    return data, semantic, hybrid, dict(wall_s=perf_counter() - start, workers=workers, max_worker_rss_kib=peak,
                                       parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def report_setting(folder, bandwidth, records, *, method=METHOD):
    folder.mkdir()
    rows = [r[0] for r in records]
    instances = [i for r in records for i in r[1]]
    csv_rows(folder/"objects.csv", rows)
    csv_rows(folder/"instances.csv", instances)
    if records[0][2]:
        save_json(folder/"active_masks.json", {r[0]["object_id"]: r[2] for r in records})
    metrics = summarize_result(rows, instances)
    costs = ("io_s", "residual_s", "affinity_s", "aggregation_s", "kernel_s", "eigensolve_s",
             "spectral_features_s", "fusion_s", "cluster_s", "score_s", "trial_s")
    metrics["timing_p95_s"] = {key: float(np.quantile([r[key] for r in rows], .95)) for key in costs}
    if method == METHOD:
        metrics["geometry_support"] = {}
        for group in SUPPORT:
            group_rows = [r for r in rows if r["support"] == group]
            values = [r["miou"] for r in group_rows if r["miou"] is not None]
            metrics["geometry_support"][group] = dict(
                objects=len(group_rows), points=sum(r["points"] for r in group_rows),
                active_points=sum(r["active_points"] for r in group_rows),
                miou=float(np.mean(values)) if values else None,
                mixed_active_inactive_clusters=sum(r["inactive_active_clusters"] for r in group_rows))
    save_json(folder/"summary.json", dict(method=method, bandwidth=bandwidth, **metrics))
    return metrics


def subset_reference(ref, ids):
    all_ids = [r["object_id"] for r in table(ref.folder/"objects.csv")]
    by_id = {r[0]["object_id"]: r for r in load_records(ref.folder, all_ids)}
    return [by_id[oid] for oid in ids]


def verify_masks(records, archive):
    if (len(records) != len(archive) or any(
            r[0]["object_id"] != a[0]["object_id"] or r[2] != a[2]
            or any(r[0][key] != a[0][key] for key in ("nodes", "points", "active_points", "valid_points"))
            for r, a in zip(records, archive))):
        raise ValueError("Geometry-only graph masks or support differ from E2-02")


def report_pair(output, geometry, reference, name):
    _, stats = paired(output, geometry, reference, name)
    rows = table(output/name/"objects.csv")
    strata = {}
    for group in SUPPORT:
        matching = [float(row["delta_pp"]) for row, r in zip(rows, geometry)
                    if r[0]["support"] == group and row["delta_pp"]]
        strata[group] = dict(scored_objects=len(matching), mean_delta_pp=float(np.mean(matching)) if matching else None)
    stats["by_support"] = strata
    save_json(output/name/"summary.json", stats)
    return stats


def export_examples(folder, bundle, ids, bandwidth, ref, policy):
    folder.mkdir()
    records = bundle.records(ids)
    for i, oid in enumerate(ids):
        production, sample, points = bundle.read(records, i)
        _, _, _, preds = evaluate_geometry_only(production, sample, points, [bandwidth], policy,
                                                 ref.trial, bundle.bandwidth, control=True, export=True)
        for label, key in (("geometry", bandwidth), ("hybrid", "hybrid"), ("parent", "parent")):
            pred = preds[key]
            np.savez_compressed(folder/f"{oid}-{label}.npz", **point_export(pred, production, sample, points))


def smoke(output, bundle, settings, ref, workers):
    ids_path = Path(settings["mean_smoke"])/"smoke_ids.txt"
    ids = read_ids(ids_path)
    if len(ids) != 16 or file_sha(ids_path) != settings["smoke_ids_sha256"]:
        raise ValueError("Frozen E2-02 smoke fixture differs")
    (output/"smoke_ids.txt").write_text("\n".join(ids) + "\n")
    policy = settings["numeric_policy"]
    bandwidths = [bundle.bandwidth, ref.trial.bandwidth]
    data, parent, hybrid, timing = evaluate(bundle, ids, bandwidths, policy, ref.trial, workers,
                                            control=True, verify_hybrid=True)
    verify_semantic(bundle, parent)
    archive = subset_reference(ref, ids)
    check_run_rows([r[0] for r in hybrid], [r[0] for r in archive])
    check_rows([i for r in hybrid for i in r[1]], [i for r in archive for i in r[1]], INSTANCE_KEYS)
    report_setting(output/"parent_locked", bundle.bandwidth, parent, method="semantic")
    report_setting(output/"hybrid", ref.trial.bandwidth, hybrid, method="member_mean_affinity")
    for bw, records in data.items():
        verify_masks(records, archive)
        report_setting(output/f"geometry_bw_{bw:g}", bw, records)
        report_pair(output, records, hybrid, f"geometry_bw_{bw:g}_vs_hybrid")
        report_pair(output, records, parent, f"geometry_bw_{bw:g}_vs_parent")
    export_examples(output/"examples", bundle, ids, ref.trial.bandwidth, ref, policy)
    save_json(output/"smoke.json", dict(status="PASS", ids=ids, **timing))


def run_sweep(output, bundle, policy, workers, binding, ref):
    bandwidths = sorted(set(bundle.selection["bandwidths"] + [bundle.bandwidth]))
    subset, _, _, time_subset = evaluate(bundle, bundle.selection_ids, bandwidths, policy, ref.trial, workers,
                                         compact=True)
    scores = {bw: mean_miou(subset[bw]) for bw in bandwidths}
    winner = choose_bandwidth(scores, bundle.bandwidth, bundle.selection["tie_tolerance"])
    csv_rows(output/"bandwidth_sweep.csv", [dict(bandwidth=bw, id=bandwidth_id(bw), miou=scores[bw],
                                              selected=bw == winner) for bw in bandwidths])
    full_bws = [winner, bundle.bandwidth, ref.trial.bandwidth]
    full, parent, _, time_full = evaluate(bundle, bundle.val_ids, full_bws, policy, ref.trial, workers, control=True)
    verify_semantic(bundle, parent)
    reference = subset_reference(ref, bundle.val_ids)
    report_setting(output/"parent_locked", bundle.bandwidth, parent, method="semantic")
    comparisons, metrics = {}, {}
    for bw, records in full.items():
        verify_masks(records, reference)
        folder = output/bandwidth_id(bw)
        metrics[bw] = report_setting(folder, bw, records)
        for name, other in (("parent", parent), ("hybrid", reference)):
            comparisons[f"{bandwidth_id(bw)}_vs_{name}"] = report_pair(output, records, other,
                                                                      f"{bandwidth_id(bw)}_vs_{name}")
    save_json(output/"timings.json", dict(subset=time_subset, full=time_full))
    selected = output/bandwidth_id(winner)
    save_json(output/"selection.json", dict(status="SELECTED", method=METHOD, bandwidth=winner,
              id=bandwidth_id(winner), miou=metrics[winner]["miou"], settings=asdict(ref.trial),
              parent_bandwidth=bundle.bandwidth, binding=binding, artifacts=setting_artifacts(selected),
              evaluated_bandwidths=list(full), comparisons=comparisons, boundary=winner in (bandwidths[0], bandwidths[-1]),
              sweep_artifacts={str(p.relative_to(output)): file_sha(p) for p in sorted(output.rglob("*")) if p.is_file()}))
    print(f"Selected geometry bandwidth {winner:g} at mIoU {metrics[winner]['miou']:.8f}", flush=True)


def replay(output, bundle, policy, workers, path, binding, ref):
    s = load_json(path)
    bw = s["bandwidth"]
    selected = path.parent/bandwidth_id(bw)
    if (s["status"] != "SELECTED" or s["method"] != METHOD or s["binding"] != binding
            or s["settings"] != asdict(ref.trial) or s["parent_bandwidth"] != bundle.bandwidth
            or bandwidth_id(bw) != s["id"] or s["artifacts"] != setting_artifacts(selected)
            or any(file_sha(path.parent/name) != digest for name, digest in s["sweep_artifacts"].items())):
        raise ValueError("Invalid E2-04 selection binding")
    data, parent, _, timing = evaluate(bundle, bundle.val_ids, [bw], policy, ref.trial, workers, control=True)
    verify_semantic(bundle, parent)
    records = data[bw]
    reference = subset_reference(ref, bundle.val_ids)
    verify_masks(records, reference)
    folder = output/s["id"]
    metrics = report_setting(folder, bw, records)
    actual, expected = table(folder/"objects.csv"), table(selected/"objects.csv")
    check_run_rows(actual, expected)
    check_rows(actual, expected, ("object_id", "fallback", "source", "bandwidth_used", "support"))
    if (abs(metrics["miou"] - s["miou"]) > 1e-8
            or file_sha(folder/"instances.csv") != s["artifacts"]["instances.csv"]
            or file_sha(folder/"active_masks.json") != s["artifacts"]["active_masks.json"]):
        raise ValueError("Independent geometry-only replay differs")
    shared = report_pair(output, records, reference, "selected_vs_hybrid")
    semantic = report_pair(output, records, parent, "selected_vs_parent")
    deltas = [r for r in table(output/"selected_vs_hybrid"/"objects.csv") if r["delta_pp"]]
    ordered = sorted(deltas, key=lambda row: (float(row["delta_pp"]), row["object_id"]))
    stable = sorted(deltas, key=lambda row: (abs(float(row["delta_pp"])), row["object_id"]))
    examples = list(dict.fromkeys(r["object_id"] for r in ordered[:5] + ordered[-5:] + stable[:5]))
    export_examples(output/"examples", bundle, examples, bw, ref, policy)
    save_json(output/"E2_04_HANDOFF.json", dict(status="PASS", experiment="E2-04", method=METHOD, bandwidth=bw,
              geometry_sigma=ref.trial.sigma, geometry_k=ref.trial.k, fallback_bandwidth=bundle.bandwidth,
              binding=binding, selection=dict(path=str(path), sha256=file_sha(path)), validation_miou=metrics["miou"],
              geometry_support=metrics["geometry_support"], comparison_hybrid=shared, comparison_parent=semantic,
              timing=timing, artifacts={str(p.relative_to(output)): file_sha(p) for p in sorted(output.rglob("*"))
                                      if p.is_file()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "sweep", "replay"))
    parser.add_argument("--split", choices=("val",), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or bool(args.selection) != (args.stage == "replay"):
        parser.error("Use positive workers and --selection for replay only")
    bundle = Validation()
    settings = config(CONFIG)
    ref = checked_reference(bundle, settings)
    sources = (CONFIG, "run_e2_04.sh", "scripts/sweep_sp_e2_geometry_only.py",
               "scripts/evaluate_sp_e2_geometry_only.py", "scripts/sweep_sp_e2_rms.py")
    binding = dict(method=METHOD, handoff=file_sha(bundle.receipt),
                   mean_handoff=file_sha(settings["mean_handoff"]),
                   hybrid_reference={str(ref.folder/name): digest for name, digest in setting_artifacts(ref.folder).items()},
                   sources={str(p): file_sha(p) for p in sources}, artifacts=bundle.artifacts,
                   dependencies={p: version(p) for p in ("numpy", "scipy", "scikit-learn", "h5py", "torch")},
                   selection_ids_sha256=ids_digest(bundle.selection_ids), validation_ids_sha256=ids_digest(bundle.val_ids))
    tag = f"{args.stage}-{os.environ.get('SLURM_JOB_ID', 'local')}-{uuid.uuid4().hex[:8]}"
    output = Path("results/e2")/settings["run_prefix"]/bundle.lock["experiment"]/f"seed_{bundle.lock['seed']}"/tag
    output.mkdir(parents=True, exist_ok=False)
    print(output, flush=True)
    save_json(output/"provenance.json", dict(binding=binding, argv=sys.argv, python=sys.version,
              branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
              commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              working_tree=subprocess.check_output(["git", "status", "--short"], text=True),
              threads={name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}))
    save_json(output/"resolved_config.json", dict(configuration=settings, geometry_reference=asdict(ref.trial),
              fallback_bandwidth=bundle.bandwidth, selection_protocol=bundle.selection))
    (output/"selection_ids.txt").write_text("\n".join(bundle.selection_ids) + "\n")
    (output/"validation_ids.txt").write_text("\n".join(bundle.val_ids) + "\n")
    policy = settings["numeric_policy"]
    if args.stage == "smoke":
        smoke(output, bundle, settings, ref, args.workers)
    elif args.stage == "sweep":
        run_sweep(output, bundle, policy, args.workers, binding, ref)
    else:
        replay(output, bundle, policy, args.workers, args.selection, binding, ref)


if __name__ == "__main__":
    main()
