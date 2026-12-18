"""Run E2-01 validation, reproducible selection, and independent cached replay."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
import multiprocessing as mp
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter
import uuid

import numpy as np

from scripts.evaluate_sp_e0 import summarize
from scripts.evaluate_sp_e2 import evaluate_object, verify_parent
from scripts.sp_e0_data import csv_rows, save_json
from scripts.sp_e2_validation import CONFIG, Trial, Validation, load_json, table
from utils.sp_feature_cache import file_sha, sha

# Workers inherit the checked bundle once and construct independent read-only adapters.
_bundle = None
_records = None
_trials = None
_compact = False


def _start_worker(bundle, ids, trials, compact):
    global _bundle, _records, _trials, _compact
    _bundle, _trials, _compact = bundle, trials, compact
    _records = bundle.records(ids)


def _one(index):
    start = perf_counter()
    production, sample, _ = _bundle.read(_records, index)
    io_s = perf_counter() - start
    results = evaluate_object(production, sample, _trials, _bundle.settings["numeric_policy"], scores_only=_compact)
    if not _compact:
        for row, *_ in results.values():
            row.update(io_s=io_s)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return results, rss


def mean_miou(scores):
    valid = [item for item in scores if item is not None]
    if not valid:
        raise ValueError("No validation object has a scored instance")
    return float(np.mean(valid))


def evaluate(bundle, ids, trials, workers, *, compact=False):
    """Keep ordered results and share I/O and decomposition across object-level trials."""
    start = perf_counter()
    trials = list(dict.fromkeys(trials))
    data = {t.id: [] for t in trials}
    peak_rss = 0

    def consume(iterator):
        nonlocal peak_rss
        for i, (result, rss) in enumerate(iterator, 1):
            peak_rss = max(peak_rss, rss)
            for tid, payload in result.items():
                data[tid].append(payload)
            if i % 500 == 0:
                print(f"{i}/{len(ids)} objects [{len(trials)} settings]", flush=True)

    args = bundle, ids, trials, compact
    if workers == 1:
        _start_worker(*args)
        consume(map(_one, range(len(ids))))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                                 initializer=_start_worker, initargs=args) as executor:
            consume(executor.map(_one, range(len(ids)), chunksize=4))
    return data, dict(wall_s=perf_counter() - start, workers=workers, max_worker_rss_kib=peak_rss,
                      parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def rank(scores, s0, parent_bw, tol):
    remaining = dict(scores)
    ordered = []
    while remaining:
        best = max(remaining.values())
        winner = min((t for t, score in remaining.items() if best - score <= tol),
                     key=lambda t: (t.beta, t.k or 0, abs((t.sigma or s0) - s0),
                                    abs(t.bandwidth - parent_bw), t.id))
        ordered.append(winner)
        del remaining[winner]
    return ordered


def configs(bundle):
    protocol = bundle.selection
    bandwidths = sorted(set(protocol["bandwidths"] + [bundle.bandwidth]))
    semantic = [Trial(bw) for bw in bandwidths]
    screen = [Trial(bundle.bandwidth, bundle.s0 * x, 8, 1.) for x in protocol["sigma_multipliers"]]
    return bandwidths, semantic, screen


def summarize_result(rows, instances):
    compatible = [dict(r, forward_s=0, end_to_end_s=r["io_s"] + r["trial_s"], peak_gpu_bytes=0) for r in rows]
    metrics = summarize(compatible, instances)
    del metrics["mean_forward_s"], metrics["peak_gpu_bytes"]
    for key in ("miou", "type_accuracy"):
        if metrics[key] is not None:
            metrics[key] = float(metrics[key])
    metrics["support_bin_iou"] = {}
    metrics["raw_type_recall"] = {}
    for group, key, field, target in (
        ("support_bin", "iou", "mean_iou", "support_bin_iou"),
        ("type_id", "recalled", "recall", "raw_type_recall"),
    ):
        for value in dict.fromkeys(r[group] for r in instances):
            scores = [r[key] for r in instances if r[group] == value]
            metrics[target][str(value)] = {"count": len(scores), field: float(np.mean(scores))}
    if "active_points" in rows[0]:
        metrics.update(
            fallback_counts=dict(Counter(r["fallback"] for r in rows)),
            retained_ranks=dict(Counter(str(r["rank"]) for r in rows)),
            coverage={key: sum(r[key] for r in rows) for key in
                      ("valid_nodes", "active_nodes", "nodes", "valid_points", "active_points", "points",
                       "zero_weights", "unit_weights", "directed_edges")},
            strata=coverage_strata(rows))
    return metrics


def coverage_strata(rows):
    groups = {}
    for r in rows:
        fraction = r["active_points"] / r["points"]
        support = "zero" if not fraction else "under_25pct" if fraction < .25 else "25_to_75pct" if fraction < .75 else "75pct_or_more"
        groups.setdefault(support, []).append(r["miou"])
        if r["spline_nodes"] * 2 > r["nodes"]:
            groups.setdefault("spline_majority_nodes", []).append(r["miou"])
    return {key: dict(objects=len(values), miou=mean_miou(values) if any(v is not None for v in values) else None)
            for key, values in groups.items()}


def report_setting(output, trial, records):
    output.mkdir()
    rows = [r[0] for r in records]
    instances = [i for r in records for i in r[1]]
    csv_rows(output/"objects.csv", rows)
    csv_rows(output/"instances.csv", instances)
    if records[0][2]:
        save_json(output/"active_masks.json", {r[0]["object_id"]: r[2] for r in records})
    metrics = summarize_result(rows, instances)
    metrics["timing_p95_s"] = {key: float(np.quantile([r[key] for r in rows], .95))
                              for key in ("io_s", "residual_s", "affinity_s", "eigensolve_s",
                                          "spectral_features_s", "fusion_s", "cluster_s", "score_s", "trial_s")}
    save_json(output/"summary.json", dict(trial=asdict(trial), **metrics))
    return metrics


def paired(output, candidate, reference, name):
    """Join original objects and GT instances, retaining type denominators."""
    refs = {r[0]["object_id"]: (r[0], r[1]) for r in reference}
    objects, instances = [], []
    for row, items, *_ in candidate:
        oid = row["object_id"]
        old, old_instances = refs.pop(oid)
        for key in ("type_correct", "type_points"):
            if row[key] != old[key]:
                raise ValueError(f"{oid}: raw type parity differs")
        delta = (row["miou"] - old["miou"]) * 100 if row["miou"] is not None else None
        objects.append(dict(object_id=oid, miou_e2=row["miou"], miou_parent=old["miou"], delta_pp=delta,
                            clusters_e2=row["predicted_clusters"], clusters_parent=old["predicted_clusters"],
                            splits_e2=row["splits"], splits_parent=old["splits"], merges_e2=row["merges"],
                            merges_parent=old["merges"], fallback=row["fallback"],
                            valid_points=row["valid_points"], active_points=row["active_points"]))
        previous = {r["gt_id"]: r for r in old_instances}
        for item in items:
            prior = previous.pop(item["gt_id"])
            if any(item[k] != prior[k] for k in ("type_id", "intersecting_sps", "support_bin")):
                raise ValueError(f"{oid}: mismatched paired instance")
            instances.append(dict(object_id=oid, gt_id=item["gt_id"], type_id=item["type_id"],
                                  support_bin=item["support_bin"], iou_e2=item["iou"], iou_parent=prior["iou"],
                                  delta_pp=(item["iou"] - prior["iou"])*100))
        if previous:
            raise ValueError(f"{oid}: unmatched reference instance identities")
    if refs:
        raise ValueError("Unmatched reference object identities")
    folder = output/name
    folder.mkdir()
    csv_rows(folder/"objects.csv", objects)
    csv_rows(folder/"instances.csv", instances)
    deltas = np.array([r["delta_pp"] for r in objects if r["delta_pp"] is not None])
    stats = dict(mean_delta_pp=float(deltas.mean()), wins=int((deltas > 1e-6).sum()),
                 ties=int((abs(deltas) <= 1e-6).sum()), losses=int((deltas < -1e-6).sum()))
    save_json(folder/"summary.json", stats)
    return objects, stats


def examples(output, bundle, ids, trials):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir()
    records = bundle.records(ids)
    for i, oid in enumerate(ids):
        production, sample, xyz = bundle.read(records, i)
        for tid, (row, _, _, payload) in evaluate_object(production, sample, trials,
                                                        bundle.settings["numeric_policy"], export=True).items():
            np.savez_compressed(output/f"{oid}-{tid}.npz", points=xyz, **payload)
            if "W" in payload:
                fig, axes = plt.subplots(1, 4, figsize=(13, 3))
                for ax, key in zip(axes, ("W", "A", "normalized")):
                    ax.imshow(payload[key], vmin=0, vmax=1, interpolation="none")
                    ax.set_title(key)
                axes[-1].plot(payload["eigenvalues"])
                axes[-1].set_ylim(-1.05, 1.05)
                axes[-1].set_title("Eigenvalues")
                fig.savefig(output/f"{oid}-{tid}.png", dpi=110)
                plt.close(fig)


def smoke(output, bundle, workers):
    ids = list(read_smoke_ids(bundle))
    hybrid = Trial(bundle.bandwidth, bundle.s0, 8, 1.)
    locked = Trial(bundle.bandwidth)
    data, timing = evaluate(bundle, ids, [locked, hybrid], workers)
    baseline = data[locked.id]
    verify_parent([r[0] for r in baseline], [i for r in baseline for i in r[1]],
                  table(bundle.archived_objects), table(bundle.archived_instances))
    report_setting(output/"parent_locked", locked, baseline)
    report_setting(output/"centroid", hybrid, data[hybrid.id])
    examples(output/"examples", bundle, ids, [locked, hybrid])
    save_json(output/"smoke.json", dict(status="PASS", ids=ids, **timing))


def read_smoke_ids(bundle):
    audit = bundle.path("smoke").parent
    core = (audit/"selected_ids.txt").read_text().splitlines()
    coverage = table(bundle.path("validation").parent/"coverage.csv")
    remaining = [r for r in coverage if r["object_id"] not in core]
    criteria = (lambda r: (int(r["valid_nodes"]), r["object_id"]),
                lambda r: (-int(r["M"]), r["object_id"]),
                lambda r: (abs(float(r["valid_point_fraction"]) - .50), r["object_id"]),
                lambda r: (abs(float(r["valid_point_fraction"]) - .10), r["object_id"]))
    for key in criteria:
        chosen = min(remaining, key=key)
        core.append(chosen["object_id"])
        remaining.remove(chosen)
    return core


def run_sweep(output, bundle, workers, binding):
    bws, semantic, first = configs(bundle)
    locked = Trial(bundle.bandwidth)
    tol = bundle.selection["tie_tolerance"]
    sort = lambda scores: rank(scores, bundle.s0, bundle.bandwidth, tol)

    def subset(trials):
        data, timing = evaluate(bundle, bundle.selection_ids, trials, workers, compact=True)
        return {t: mean_miou(data[t.id]) for t in trials}, timing

    def trials_csv(name, scores, carried=()):
        csv_rows(output/name, [dict(rank=i, trial=t.id, **asdict(t), miou=scores[t], reused=t in carried)
                              for i, t in enumerate(sort(scores), 1)])

    a, time_a = subset(first)
    trials_csv("stage_a.csv", a)
    sigmas = [t.sigma for t in sort(a)[:2]]
    grid = [Trial(bw, sigma, k, beta) for sigma, k, beta, bw in
            product(sigmas, bundle.selection["K"], bundle.selection["beta"], bws)]
    subset_scores, time_b = subset([t for t in grid if t not in a] + semantic)
    b = {t: a[t] if t in a else subset_scores[t] for t in grid}
    sem = {t: subset_scores[t] for t in semantic}
    trials_csv("stage_b.csv", b, a)
    trials_csv("semantic_bandwidths.csv", sem)
    top = sort(b)[:3]
    retuned = sort(sem)[0]
    full, time_c = evaluate(bundle, bundle.val_ids, [*top, locked, retuned], workers)
    archived = full[locked.id]
    verify_parent([r[0] for r in archived], [i for r in archived for i in r[1]],
                  table(bundle.archived_objects), table(bundle.archived_instances))
    c = {t: mean_miou([r[0]["miou"] for r in full[t.id]]) for t in top}
    trials_csv("stage_c.csv", c)
    winner = sort(c)[0]
    fixed = Trial(bundle.bandwidth, winner.sigma, winner.k, winner.beta)
    durations = dict(stage_a=time_a, stage_b=time_b, stage_c=time_c)
    if fixed.id not in full:
        extra, durations["fixed_bandwidth"] = evaluate(bundle, bundle.val_ids, [fixed], workers)
        full.update(extra)
    save_json(output/"timings.json", durations)
    metrics = {}
    for trial in dict.fromkeys([*top, locked, retuned, fixed]):
        metrics[trial.id] = report_setting(output/trial.id, trial, full[trial.id])
    pairs, locked_stats = paired(output, full[winner.id], archived, "vs_locked")
    _, retuned_stats = paired(output, full[winner.id], full[retuned.id], "vs_retuned")
    _, fixed_stats = paired(output, full[fixed.id], archived, "fixed_bandwidth_vs_locked")
    ordered = sorted((r for r in pairs if r["delta_pp"] is not None), key=lambda r: (r["delta_pp"], r["object_id"]))
    ties = sorted(ordered, key=lambda r: (abs(r["delta_pp"]), r["object_id"]))[:3]
    examples(output/"paired_examples", bundle, list(dict.fromkeys(r["object_id"] for r in ordered[:3] + ordered[-3:] + ties)),
             [locked, winner])
    selection = dict(status="SELECTED", trial=asdict(winner), id=winner.id, miou=c[winner],
                     sigma_multiplier=winner.sigma/bundle.s0, s0=bundle.s0, binding=binding,
                     controls=dict(locked=locked.id, retuned=retuned.id, fixed_parent_bandwidth=fixed.id),
                     comparisons=dict(locked=locked_stats, retuned=retuned_stats, fixed=fixed_stats),
                     selected_objects_sha256=file_sha(output/winner.id/"objects.csv"),
                     selected_instances_sha256=file_sha(output/winner.id/"instances.csv"),
                     boundaries=dict(sigma=winner.sigma in (first[0].sigma, first[-1].sigma),
                                     k=winner.k in (min(bundle.selection["K"]), max(bundle.selection["K"])),
                                     beta=winner.beta in (min(bundle.selection["beta"]), max(bundle.selection["beta"])),
                                     bandwidth=winner.bandwidth in (bws[0], bws[-1])))
    save_json(output/"selection.json", selection)
    print(f"Selected {winner.id} at mIoU {c[winner]:.8f}", flush=True)


def replay(output, bundle, workers, selection_path, binding):
    selected = load_json(selection_path)
    if selected["binding"] != binding or selected["status"] != "SELECTED":
        raise ValueError("Selection provenance differs")
    trial = Trial(**selected["trial"])
    saved = selection_path.parent/trial.id
    if (trial.id != selected["id"] or file_sha(saved/"objects.csv") != selected["selected_objects_sha256"]
            or file_sha(saved/"instances.csv") != selected["selected_instances_sha256"]):
        raise ValueError("Selected trial artifact differs")
    data, timing = evaluate(bundle, bundle.val_ids, [trial], workers)
    metrics = report_setting(output/trial.id, trial, data[trial.id])
    compared = [(r[0]["object_id"], r[0]["partition_sha256"]) for r in data[trial.id]]
    if (abs(metrics["miou"] - selected["miou"]) > 1e-8
            or compared != [(r["object_id"], r["partition_sha256"]) for r in table(saved/"objects.csv")]):
        raise ValueError("Independent replay differs")
    save_json(output/"E2_01_HANDOFF.json", dict(status="PASS", selection=str(selection_path),
              selection_sha256=file_sha(selection_path), result=str(output/trial.id/"summary.json"),
              replay_objects_sha256=file_sha(output/trial.id/"objects.csv"), settings=asdict(trial),
              shared_e2_02_comparison="pending_e2_02_selection", **timing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "sweep", "evaluate", "replay"))
    parser.add_argument("--split", choices=("val",), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--sigma", type=float)
    parser.add_argument("--k", type=int)
    parser.add_argument("--beta", type=float)
    parser.add_argument("--bandwidth", type=float)
    args = parser.parse_args()
    if args.workers < 1 or (args.stage == "replay") != bool(args.selection):
        parser.error("Use positive workers and supply --selection for replay only")
    values = (args.sigma, args.k, args.beta, args.bandwidth)
    if args.stage == "evaluate":
        if args.beta is None or args.bandwidth is None:
            parser.error("Evaluate requires explicit beta and bandwidth")
        try:
            trial = Trial(args.bandwidth, args.sigma, args.k, args.beta)
        except ValueError as exc:
            parser.error(str(exc))
    elif any(value is not None for value in values):
        parser.error("Explicit parameter flags are for evaluate only")
    bundle = Validation()
    prefix = bundle.settings["run_prefix"]
    tag = f"{args.stage}-{os.environ.get('SLURM_JOB_ID', 'local')}-{uuid.uuid4().hex[:8]}"
    output = Path("results/e2")/prefix/bundle.lock["experiment"]/f"seed_{bundle.lock['seed']}"/tag
    output.mkdir(parents=True, exist_ok=False)
    print(output, flush=True)
    sources = [CONFIG, Path("run_e2_01.sh"), *map(Path, ("scripts/sp_e2_validation.py",
               "scripts/evaluate_sp_e2.py", "scripts/sweep_sp_e2.py", "utils/sp_geometric_consistency.py",
               "utils/sp_spectral.py", "utils/sp_hybrid_features.py", "utils/sp_primitive_geometry.py",
               "scripts/sp_e2_data.py", "utils/sp_e2_prediction_cache.py"))]
    binding = dict(handoff=file_sha(bundle.receipt), sources={str(p): file_sha(p) for p in sources},
                   dependencies={p:version(p) for p in ("numpy", "scipy", "scikit-learn", "h5py", "torch")},
                   validation_ids_sha256=sha(("\n".join(bundle.val_ids)+"\n").encode()),
                   selection_ids_sha256=sha(("\n".join(bundle.selection_ids)+"\n").encode()))
    save_json(output/"provenance.json", dict(binding=binding, argv=sys.argv, host=platform.node(),
              python=sys.version, commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
              working_tree=subprocess.check_output(["git","status","--short"], text=True)))
    save_json(output/"resolved_config.json", dict(configuration=bundle.settings, artifacts=bundle.artifacts,
              selection_protocol=bundle.selection, calibration_s0=bundle.s0))
    (output/"validation_ids.txt").write_text("\n".join(bundle.val_ids)+"\n")
    (output/"selection_ids.txt").write_text("\n".join(bundle.selection_ids)+"\n")
    if args.stage == "smoke":
        smoke(output, bundle, args.workers)
    elif args.stage == "sweep":
        run_sweep(output, bundle, args.workers, binding)
    elif args.stage == "evaluate":
        data, timing = evaluate(bundle, bundle.val_ids, [trial], args.workers)
        report_setting(output/trial.id, trial, data[trial.id])
        save_json(output/"timings.json", timing)
    else:
        replay(output, bundle, args.workers, args.selection, binding)


if __name__ == "__main__":
    main()
