"""E2-05 fixed validation diagnostic, paired coverage reports and independent replay."""

import argparse
from collections import Counter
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
from scripts.evaluate_sp_e2_oracle import PATHS, evaluate_oracle_object
from scripts.sp_e0_data import csv_rows, save_json
from scripts.sp_e2_validation import Trial, Validation, config, load_json, read_ids, table
from scripts.sweep_sp_e2 import paired, report_setting as report_shared_setting
from scripts.sweep_sp_e2_members import check_rows, check_run_rows, ids_digest, setting_artifacts, verify_semantic
from scripts.sweep_sp_e2_rms import INSTANCE_KEYS, load_records
from utils.sp_feature_cache import file_sha

CONFIG = Path("configs/e2/e2_05_oracle_analytic.yaml")
METHOD = "oracle_analytic"
ALL_PATHS = (*PATHS, "parent_locked")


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
    folder = Path(replay["folder"])
    resolved = load_json(selection_path.parent/"resolved_config.json")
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
            or binding["selection_ids_sha256"] != ids_digest(bundle.selection_ids)
            or binding["validation_ids_sha256"] != ids_digest(bundle.val_ids)
            or resolved["selection_protocol"] != bundle.selection
            or resolved["configuration"]["numeric_policy"] != settings["numeric_policy"]
            or any(file_sha(name) != h for name, h in binding["sources"].items())
            or any(version(package) != v for package, v in binding["dependencies"].items())
            or any(file_sha(receipt_path.parent/name) != h for name, h in receipt["artifacts"].items())
            or [r["object_id"] for r in table(folder/"objects.csv")] != bundle.val_ids):
        raise ValueError("Archived E2-02 binding differs")
    return Reference(Trial(**selection["trial"]), folder)


_worker = None


def init_worker(bundle, ids, trial, policy):
    global _worker
    _worker = bundle, bundle.records(ids), trial, policy


def execute_object(index):
    bundle, records, trial, policy = _worker
    start = perf_counter()
    production, sample, points = bundle.read(records, index)
    io_s = perf_counter() - start
    results, coverage, validity, residuals, _ = evaluate_oracle_object(
        production, sample, points, trial, bundle.bandwidth, policy, oracle=True)
    for result in results.values():
        result[0]["io_s"] = io_s
    return results, coverage, validity, residuals, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def evaluate(bundle, ids, trial, policy, workers):
    start = perf_counter()
    data = {name: [] for name in ALL_PATHS}
    coverage, residuals, validity = [], [], Counter()
    peak = 0

    def consume(iterator):
        nonlocal peak
        for i, (results, diagnostic, reasons, distances, rss) in enumerate(iterator, 1):
            peak = max(peak, rss)
            for name in data:
                data[name].append(results[name])
            coverage.append(diagnostic)
            residuals.extend(dict(object_id=diagnostic["object_id"], **r) for r in distances)
            for key, counts in reasons.items():
                validity[key, "nodes"] += counts[0]
                validity[key, "points"] += counts[1]
            if i % 500 == 0:
                print(f"{i}/{len(ids)} paired oracle objects", flush=True)

    args = bundle, ids, trial, policy
    if workers == 1:
        init_worker(*args)
        consume(map(execute_object, range(len(ids))))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                                 initializer=init_worker, initargs=args) as executor:
            consume(executor.map(execute_object, range(len(ids)), chunksize=4))
    reasons = [dict(source_reason=key, nodes=validity[key, "nodes"], points=validity[key, "points"])
               for key in sorted({key for key, _ in validity})]
    timing = dict(wall_s=perf_counter() - start, workers=workers, max_worker_rss_kib=peak,
                  parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return data, coverage, reasons, residuals, timing


def verify_controls(bundle, ids, data, ref):
    verify_semantic(bundle, data["parent_locked"])
    archive = {r[0]["object_id"]: r for r in load_records(ref.folder, bundle.val_ids)}
    expected = [archive[oid] for oid in ids]
    predicted = data["predicted"]
    check_run_rows([r[0] for r in predicted], [r[0] for r in expected])
    check_rows([i for r in predicted for i in r[1]], [i for r in expected for i in r[1]], INSTANCE_KEYS)
    for actual, saved in zip(predicted, expected):
        if actual[2] != saved[2]:
            raise ValueError("Predicted E2-02 masks differ from frozen result")
    for a, b in zip(data["matched_predicted"], data["matched_oracle"]):
        if a[2]["valid_mask"] != b[2]["valid_mask"]:
            raise ValueError("Matched candidate masks differ")
    for name in ALL_PATHS:
        if [r[0]["object_id"] for r in data[name]] != ids:
            raise ValueError(f"{name}: incomplete or unordered validation results")


def report_setting(output, name, trial, records):
    metrics = report_shared_setting(output, trial, records)
    metrics["timing_p95_s"] = load_json(output/"summary.json")["timing_p95_s"]
    for key in ("member_group_s", "kernel_s", "aggregation_s", "graph_s"):
        metrics["timing_p95_s"][key] = float(np.quantile([r[0][key] for r in records], .95))
    metrics["candidate_point_pairs"] = sum(r[0]["candidate_point_pairs"] for r in records)
    save_json(output/"summary.json", dict(method=name, oracle_diagnostic=True, trial=asdict(trial), **metrics))
    return metrics


def export_examples(folder, bundle, ids, ref, policy):
    folder.mkdir()
    records = bundle.records(ids)
    for i, oid in enumerate(ids):
        production, sample, points = bundle.read(records, i)
        _, _, _, _, predictions = evaluate_oracle_object(production, sample, points, ref.trial, bundle.bandwidth,
                                                          policy, oracle=True, export=True)
        for name in ("predicted", "oracle", "matched_predicted", "matched_oracle", "parent_locked"):
            pred = predictions[name]
            payload = point_export(pred, production, sample, points)
            np.savez_compressed(folder/f"{oid}-{name}.npz", **payload)


def choose_examples(rows):
    scored = [r for r in rows if r["delta_pp"] is not None]
    ordered = sorted(scored, key=lambda r: (r["delta_pp"], r["object_id"]))
    stable = sorted(scored, key=lambda r: (abs(r["delta_pp"]), r["object_id"]))
    return list(dict.fromkeys(r["object_id"] for r in ordered[:5] + ordered[-5:] + stable[:5]))


def report_run(output, bundle, ids, ref, policy, workers, *, examples=False, smoke=False):
    data, coverage, reasons, residuals, timing = evaluate(bundle, ids, ref.trial, policy, workers)
    verify_controls(bundle, ids, data, ref)
    common_diff = sum(r["matched_active_diff_nodes"] > 0 for r in coverage)
    paths = ALL_PATHS if common_diff else (*PATHS[:4], "parent_locked")
    metrics = {}
    for name in paths:
        metrics[name] = report_setting(output/name, name,
                                       Trial(bundle.bandwidth) if name == "parent_locked" else ref.trial, data[name])
    comparisons = {}
    jobs = (
        ("oracle_vs_predicted", "oracle", "predicted"),
        ("matched_oracle_vs_predicted", "matched_oracle", "matched_predicted"),
        ("oracle_vs_parent", "oracle", "parent_locked"),
        ("predicted_vs_parent", "predicted", "parent_locked"),
        ("restricted_predicted_vs_full", "matched_predicted", "predicted"),
        ("restricted_oracle_vs_full", "matched_oracle", "oracle"),
    )
    if common_diff:
        jobs = (*jobs, ("common_active_oracle_vs_predicted", "common_active_oracle", "common_active_predicted"))
    chosen_examples = []
    for name, a, b in jobs:
        rows, stats = paired(output, data[a], data[b], name)
        comparisons[name] = stats
        if name in ("oracle_vs_predicted", "matched_oracle_vs_predicted"):
            chosen_examples.extend(choose_examples(rows))
    csv_rows(output/"candidate_coverage.csv", coverage)
    csv_rows(output/"candidate_validity.csv", reasons)
    csv_rows(output/"type_aligned_residuals.csv", residuals)
    residual_summary = {}
    for kind in (1, 4, 5):
        relevant = [row for row in residuals if row["kind"] == kind]
        n = sum(r["nodes"] for r in relevant)
        residual_summary[str(kind)] = dict(nodes=n, points=sum(r["points"] for r in relevant),
            predicted_mean_node_rms=sum(r["predicted_rms_sum"] for r in relevant)/n if n else None,
            oracle_mean_node_rms=sum(r["oracle_rms_sum"] for r in relevant)/n if n else None)
    if examples:
        export_examples(output/"examples", bundle, ids if smoke else list(dict.fromkeys(chosen_examples)), ref, policy)
    counts = {key: sum(row[key] for row in coverage)
              for key in ("nodes", "points", "both_valid_nodes", "both_valid_points", "predicted_only_nodes",
                          "predicted_only_points", "oracle_only_nodes", "oracle_only_points", "neither_valid_nodes",
                          "neither_valid_points", "matched_active_diff_nodes", "matched_active_diff_points",
                          "predicted_target_same_type_nodes")}
    if counts["nodes"] != sum(counts[k+"_nodes"] for k in ("both_valid","predicted_only","oracle_only","neither_valid")):
        raise ValueError("Candidate node coverage does not reconcile")
    if counts["points"] != sum(counts[k+"_points"] for k in ("both_valid","predicted_only","oracle_only","neither_valid")):
        raise ValueError("Candidate point coverage does not reconcile")
    save_json(output/"timings.json", timing)
    summary = dict(settings=asdict(ref.trial), parent_bandwidth=bundle.bandwidth, objects=len(ids),
                   scores={name: metric["miou"] for name, metric in metrics.items()},
                   comparisons=comparisons, candidate_coverage=counts, matched_active_diff_objects=common_diff,
                   common_active_reused_matched=not common_diff, type_aligned_residuals=residual_summary,
                   timing=timing)
    save_json(output/"diagnostic_summary.json", summary)
    return paths, summary


def artifact_hashes(output):
    return {str(p.relative_to(output)): file_sha(p) for p in sorted(output.rglob("*")) if p.is_file()}


def replay_matches(output, previous, paths, summary):
    original = load_json(previous/"diagnostic_summary.json")
    for key in ("settings", "objects", "scores", "comparisons", "candidate_coverage", "matched_active_diff_objects",
                "common_active_reused_matched", "type_aligned_residuals"):
        if original[key] != summary[key]:
            raise ValueError(f"Oracle replay summary differs at {key}")
    for name in paths:
        a, b = output/name, previous/name
        check_run_rows(table(a/"objects.csv"), table(b/"objects.csv"))
        check_rows(table(a/"objects.csv"), table(b/"objects.csv"), ("object_id", "fallback"))
        for filename in ("instances.csv", "active_masks.json"):
            if (a/filename).is_file() and file_sha(a/filename) != file_sha(b/filename):
                raise ValueError(f"Oracle replay differs for {name}/{filename}")
    a, b = table(output/"candidate_coverage.csv"), table(previous/"candidate_coverage.csv")
    comparison_keys = tuple(k for k in a[0] if k != "object_total_s")
    check_rows(a, b, comparison_keys)
    for name in ("candidate_validity.csv", "type_aligned_residuals.csv"):
        if file_sha(output/name) != file_sha(previous/name):
            raise ValueError(f"Oracle replay differs for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "evaluate", "replay"))
    parser.add_argument("--split", choices=("val",), required=True)
    parser.add_argument("--oracle", action="store_true", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--evaluation", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or bool(args.evaluation) != (args.stage == "replay"):
        parser.error("Use positive workers and --evaluation for replay only")
    bundle = Validation()
    settings = config(CONFIG)
    ref = checked_reference(bundle, settings)
    sources = (CONFIG, "run_e2_05.sh", "scripts/sweep_sp_e2_oracle.py", "scripts/evaluate_sp_e2_oracle.py",
               "dataloader/SuperpointABCDataset.py", "scripts/evaluate_sp_e2_rms.py", "scripts/sweep_sp_e2_rms.py")
    binding = dict(method=METHOD, oracle=True, split="val", handoff=file_sha(bundle.receipt),
                   mean_handoff=file_sha(settings["mean_handoff"]),
                   hybrid_reference={str(ref.folder/name): digest for name, digest in setting_artifacts(ref.folder).items()},
                   sources={str(p): file_sha(p) for p in sources}, artifacts=bundle.artifacts,
                   dependencies={p: version(p) for p in ("numpy", "scipy", "scikit-learn", "h5py", "torch")},
                   validation_ids_sha256=ids_digest(bundle.val_ids))
    if args.stage == "replay":
        saved = load_json(args.evaluation)
        if (saved["status"] != "PASS" or saved["binding"] != binding or saved["source"] != "validation_evaluation"
                or any(file_sha(args.evaluation.parent/name) != digest for name, digest in saved["artifacts"].items())):
            raise ValueError("Invalid E2-05 evaluation binding")
    ids = bundle.val_ids
    if args.stage == "smoke":
        smoke = Path(settings["mean_smoke"])/"smoke_ids.txt"
        ids = read_ids(smoke)
        if len(ids) != 16 or file_sha(smoke) != settings["smoke_ids_sha256"]:
            raise ValueError("Frozen smoke fixtures differ")
    tag = f"{args.stage}-{os.environ.get('SLURM_JOB_ID', 'local')}-{uuid.uuid4().hex[:8]}"
    output = Path("results/e2")/settings["run_prefix"]/bundle.lock["experiment"]/f"seed_{bundle.lock['seed']}"/tag
    output.mkdir(parents=True, exist_ok=False)
    print(output, flush=True)
    save_json(output/"provenance.json", dict(binding=binding, argv=sys.argv, python=sys.version,
              branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
              commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              working_tree=subprocess.check_output(["git", "status", "--short"], text=True)))
    save_json(output/"resolved_config.json", dict(configuration=settings, geometry_reference=asdict(ref.trial),
              parent_bandwidth=bundle.bandwidth, oracle=True, split="val"))
    (output/"scored_ids.txt").write_text("\n".join(ids) + "\n")
    paths, summary = report_run(output, bundle, ids, ref, settings["numeric_policy"], args.workers,
                                examples=args.stage != "replay", smoke=args.stage == "smoke")
    if args.stage == "replay":
        replay_matches(output, args.evaluation.parent, paths, summary)
        save_json(output/"E2_05_HANDOFF.json", dict(status="PASS", experiment="E2-05", oracle=True,
                  deployable=False, split="val", binding=binding,
                  evaluation=dict(path=str(args.evaluation), sha256=file_sha(args.evaluation)), summary=summary,
                  artifacts=artifact_hashes(output)))
    else:
        source = "smoke" if args.stage == "smoke" else "validation_evaluation"
        save_json(output/("smoke.json" if args.stage == "smoke" else "evaluation.json"),
                  dict(status="PASS", source=source, oracle=True, deployable=False, split="val",
                       binding=binding, summary=summary, artifacts=artifact_hashes(output)))
    print(summary["scores"], flush=True)


if __name__ == "__main__":
    main()
