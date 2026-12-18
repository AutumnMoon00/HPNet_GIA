"""E2-03 validation smoke, staged RMS selection, replay and paired comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import version
from itertools import product
import multiprocessing as mp
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter
import uuid

import numpy as np

from scripts.evaluate_sp_e2_members import member_processor, point_export
from scripts.evaluate_sp_e2_rms import common_scores, compare_smoke_object, evaluate_rms, rms_processor
from scripts.sp_e0_data import csv_rows, save_json
from scripts.sp_e2_validation import Trial, Validation, config, load_json, read_ids, table
from scripts.sweep_sp_e2 import configs, mean_miou, paired, rank
from scripts.sweep_sp_e2_members import (
    check_centroid, check_rows, check_run_rows, ids_digest, read_scored, setting_artifacts, verify_semantic,
    report_setting as report_member_setting,
)
from utils.sp_feature_cache import encoded, file_sha, sha
from utils.sp_member_rms import rms_affinity

CONFIG = Path("configs/e2/e2_03_member_rms_residual.yaml")
METHOD = "member_rms_residual"
INSTANCE_KEYS = ("object_id", "gt_id", "type_id", "iou", "intersecting_sps", "support_bin", "recalled")


class RMSTrial(Trial):
    @property
    def id(self):
        return sha(encoded(dict(method=METHOD, **asdict(self))))[:16]


@dataclass(frozen=True)
class References:
    shared: RMSTrial
    mean: Path
    centroid: Path
    shared_mean: Path
    shared_centroid: Path


def checked_references(bundle, settings):
    mean_path = Path(settings["mean_handoff"])
    if (settings["method"] != METHOD or Path(settings["handoff"]) != bundle.receipt
            or file_sha(bundle.receipt) != settings["handoff_sha256"]
            or file_sha(mean_path) != settings["mean_handoff_sha256"]
            or ids_digest(bundle.selection_ids) != settings["selection_ids_sha256"]
            or ids_digest(bundle.val_ids) != settings["validation_ids_sha256"]):
        raise ValueError("Frozen experiment inputs differ")
    centroid_trial, centroid = check_centroid(bundle, settings)
    mean = load_json(mean_path)
    selection_path = Path(mean["selection"]["path"])
    replay_path = Path(mean["replay"]["path"])
    selection, receipt = load_json(selection_path), load_json(replay_path)
    saved = selection_path.parent/selection["id"]
    replayed = Path(receipt["folder"])
    resolved = load_json(selection_path.parent/"resolved_config.json")
    binding = mean["binding"]
    if (mean["status"] != "PASS" or mean["method"] != "member_mean_affinity"
            or selection["status"] != "SELECTED" or receipt["status"] != "PASS"
            or file_sha(selection_path) != mean["selection"]["sha256"]
            or file_sha(replay_path) != mean["replay"]["sha256"]
            or receipt["selection_sha256"] != file_sha(selection_path)
            or mean["settings"] != selection["trial"] or receipt["trial"] != selection["trial"]
            or selection["binding"] != binding or binding["handoff"] != file_sha(bundle.receipt)
            or binding["centroid_handoff"] != file_sha(settings["centroid_handoff"])
            or binding["artifacts"] != bundle.artifacts
            or binding["selection_ids_sha256"] != settings["selection_ids_sha256"]
            or binding["validation_ids_sha256"] != settings["validation_ids_sha256"]
            or resolved["selection_protocol"] != bundle.selection or resolved["s0"] != bundle.s0
            or resolved["configuration"]["numeric_policy"] != settings["numeric_policy"]
            or selection["artifacts"] != setting_artifacts(saved)
            or receipt["artifacts"] != setting_artifacts(replayed)
            or any(file_sha(name) != h for name, h in binding["sources"].items())
            or any(version(package) != v for package, v in binding["dependencies"].items())
            or any(file_sha(mean_path.parent/name) != h for name, h in mean["artifacts"].items())):
        raise ValueError("Archived E2-02 binding differs")
    shared_mean, shared_centroid = (mean_path.parent / name for name in ("shared_member", "shared_centroid"))
    for folder in (saved, replayed, centroid, shared_mean, shared_centroid):
        if [row["object_id"] for row in table(folder/"objects.csv")] != bundle.val_ids:
            raise ValueError("Reference comparison coverage differs")
    for folder in (shared_mean, shared_centroid):
        if load_json(folder/"summary.json")["trial"] != mean["settings"]:
            raise ValueError("Reference shared settings differ")
    for a, b in ((saved, replayed), (replayed, shared_mean)):
        check_run_rows(table(a/"objects.csv"), table(b/"objects.csv"))
        check_rows(table(a/"instances.csv"), table(b/"instances.csv"), INSTANCE_KEYS)
        if file_sha(a/"active_masks.json") != file_sha(b/"active_masks.json"):
            raise ValueError("Reference active masks differ")
    if asdict(centroid_trial) == mean["settings"]:
        check_run_rows(table(centroid/"objects.csv"), table(shared_centroid/"objects.csv"))
        check_rows(table(centroid/"instances.csv"), table(shared_centroid/"instances.csv"), INSTANCE_KEYS)
        if load_json(centroid/"active_masks.json") != load_json(shared_centroid/"active_masks.json"):
            raise ValueError("Centroid shared active masks differ")
    return References(RMSTrial(**mean["settings"]), replayed, centroid, shared_mean, shared_centroid)


def report_setting(output, trial, records, *, method=METHOD):
    metrics = report_member_setting(output, trial, records)
    summary = load_json(output/"summary.json")
    summary["method"] = method
    save_json(output/"summary.json", summary)
    return metrics


def load_records(folder, ids, *, masks=True):
    records = read_scored(folder)
    if [r[0]["object_id"] for r in records] != ids:
        raise ValueError("Comparison record order differs")
    if not masks:
        return records
    by_id = load_json(folder/"active_masks.json")
    if list(by_id) != ids:
        raise ValueError("Comparison mask order differs")
    output = []
    for row, instances, _, payload in records:
        for key in ("valid_points", "active_points", "nodes", "points"):
            row[key] = int(row[key])
        mark = by_id[row["object_id"]]
        for key in ("valid_mask", "active_mask"):
            if len(mark[key]) != row["nodes"] or any(type(v) is not bool for v in mark[key]):
                raise ValueError("Invalid comparison mask")
        output.append((row, instances, mark, payload))
    return output


_worker = None


def init_worker(bundle, ids, trials, policy, mode, compact):
    global _worker
    _worker = bundle, bundle.records(ids), trials, policy, mode, compact


def execute_object(index):
    bundle, records, trials, policy, mode, compact = _worker
    start = perf_counter()
    production, sample, points = bundle.read(records, index)
    io_s = perf_counter() - start
    if mode == "smoke":
        result = compare_smoke_object(production, sample, points, trials[0], policy)
        for row, *_ in result[:2]:
            row["io_s"] = io_s
    elif mode in ("mean", "centroid"):
        result = common_scores(production, sample, points, trials[0], policy, mode)
        for row, *_ in result:
            row["io_s"] = io_s
    else:
        result = evaluate_rms(production, sample, points, trials, policy, scores_only=compact)
        if not compact:
            for row, *_ in result.values():
                row["io_s"] = io_s
    return result, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def evaluate(bundle, ids, trials, policy, workers, *, compact=False, mode="rms"):
    start = perf_counter()
    trials = list(dict.fromkeys(trials))
    data = {t.id: [] for t in trials} if mode == "rms" else []
    peak = 0

    def consume(iterator):
        nonlocal peak
        for i, (result, rss) in enumerate(iterator, 1):
            peak = max(peak, rss)
            if mode == "rms":
                for key, value in result.items():
                    data[key].append(value)
            else:
                data.append(result)
            if i % 500 == 0:
                print(f"{i}/{len(ids)} objects [{len(trials)} settings, {mode}]", flush=True)

    args = bundle, ids, trials, policy, mode, compact
    if workers == 1:
        init_worker(*args)
        consume(map(execute_object, range(len(ids))))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                                 initializer=init_worker, initargs=args) as executor:
            consume(executor.map(execute_object, range(len(ids)), chunksize=4))
    return data, dict(wall_s=perf_counter() - start, workers=workers, max_worker_rss_kib=peak,
                      parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def export_examples(folder, bundle, ids, trial, policy):
    import matplotlib.pyplot as plt

    folder.mkdir()
    records = bundle.records(ids)
    for i, oid in enumerate(ids):
        production, sample, points = bundle.read(records, i)
        args = production, points, sample["point2sp"], sample["sp_size"], [trial], policy
        rms, q = rms_processor(*args, export=True)
        a = rms.predict(trial)
        a.debug = rms.debug_matrices(trial.sigma, rms_affinity(q, trial.sigma))
        a.debug.update(mean_q=q, mean_q_source_ids=np.arange(len(q)), mean_q_target_ids=rms.candidates)
        mean, full = member_processor(*args, export=True)
        b = mean.predict(trial)
        b.debug = mean.debug_matrices(trial.sigma, full[trial.sigma])
        fig, axes = plt.subplots(2, 4, figsize=(13, 6))
        for name, pred, plots in zip(("rms", "mean"), (a, b), axes):
            payload = point_export(pred, production, sample, points)
            np.savez_compressed(folder/f"{oid}-{name}.npz", **payload)
            for ax, key in zip(plots, ("W", "A", "normalized")):
                ax.imshow(payload[key], vmin=0, vmax=1, interpolation="none")
                ax.set_title(f"{name} {key}")
            plots[-1].plot(payload["eigenvalues"])
            plots[-1].set_ylim(-1.05, 1.05)
            plots[-1].set_title(f"{name} eigenvalues")
        fig.tight_layout()
        fig.savefig(folder/f"{oid}.png", dpi=110)
        plt.close(fig)


def smoke(output, bundle, settings, workers):
    archive = Path(settings["mean_smoke"])
    ids_path = archive/"smoke_ids.txt"
    ids = read_ids(ids_path)
    if file_sha(ids_path) != settings["smoke_ids_sha256"] or len(ids) != 16:
        raise ValueError("Frozen E2-02 smoke fixture differs")
    (output/"smoke_ids.txt").write_text("\n".join(ids) + "\n")
    policy = settings["numeric_policy"]
    locked, trial = RMSTrial(bundle.bandwidth), RMSTrial(bundle.bandwidth, bundle.s0, 8, 1.)
    data, semantic_timing = evaluate(bundle, ids, [locked], policy, workers)
    verify_semantic(bundle, data[locked.id])
    report_setting(output/"parent_locked", locked, data[locked.id], method="semantic")
    result, pair_timing = evaluate(bundle, ids, [trial], policy, workers, mode="smoke")
    rms, mean, diagnostics = zip(*result)
    check_run_rows([r[0] for r in mean], table(archive/"member"/"objects.csv"))
    check_rows([row for r in mean for row in r[1]], table(archive/"member"/"instances.csv"), INSTANCE_KEYS)
    if {r[0]["object_id"]: r[2] for r in mean} != load_json(archive/"member"/"active_masks.json"):
        raise ValueError("Archived E2-02 smoke masks differ")
    report_setting(output/"rms", trial, rms)
    report_setting(output/"mean", trial, mean, method="member_mean_affinity")
    paired(output, rms, mean, "rms_vs_mean")
    csv_rows(output/"jensen.csv", diagnostics)
    export_examples(output/"examples", bundle, ids, trial, policy)
    largest = max(rms, key=lambda r: r[0]["nodes"])[0]
    save_json(output/"smoke.json", dict(status="PASS", ids=ids, semantic=semantic_timing, comparison=pair_timing,
              max_nodes=largest["nodes"], max_node_object=largest["object_id"],
              max_candidate_point_pairs=max(r[0]["candidate_point_pairs"] for r in rms),
              point_chunk=policy["point_chunk"], candidate_chunk=policy["candidate_chunk"]))


def run_sweep(output, bundle, policy, workers, binding):
    bws, semantic, screen = configs(bundle)
    locked = RMSTrial(bundle.bandwidth)
    semantic = [RMSTrial(**asdict(t)) for t in semantic]
    first = [RMSTrial(**asdict(t)) for t in screen]

    def ordered(scores):
        return rank(scores, bundle.s0, bundle.bandwidth, bundle.selection["tie_tolerance"])

    def subset(trials):
        data, timing = evaluate(bundle, bundle.selection_ids, trials, policy, workers, compact=True)
        return {t: mean_miou(data[t.id]) for t in trials}, timing

    def write_trials(name, scores, carried=()):
        csv_rows(output/name, [dict(rank=i, trial=t.id, method=METHOD if t.beta else "semantic",
                                   **asdict(t), miou=scores[t], reused=t in carried)
                               for i, t in enumerate(ordered(scores), 1)])

    a, time_a = subset(first)
    write_trials("stage_a.csv", a)
    sigmas = [t.sigma for t in ordered(a)[:2]]
    grid = [RMSTrial(bw, sigma, k, beta) for sigma, k, beta, bw in
            product(sigmas, bundle.selection["K"], bundle.selection["beta"], bws)]
    subset_scores, time_b = subset([t for t in grid if t not in a] + semantic)
    b = {t: a[t] if t in a else subset_scores[t] for t in grid}
    sem = {t: subset_scores[t] for t in semantic}
    write_trials("stage_b.csv", b, a)
    write_trials("semantic_bandwidths.csv", sem)
    top = ordered(b)[:3]
    retuned = ordered(sem)[0]
    data, time_c = evaluate(bundle, bundle.val_ids, [*top, locked, retuned], policy, workers)
    verify_semantic(bundle, data[locked.id])
    c = {t: mean_miou([r[0]["miou"] for r in data[t.id]]) for t in top}
    write_trials("stage_c.csv", c)
    winner = ordered(c)[0]
    fixed = RMSTrial(bundle.bandwidth, winner.sigma, winner.k, winner.beta)
    timings = dict(stage_a=time_a, stage_b=time_b, stage_c=time_c)
    if fixed.id not in data:
        extra, timings["fixed_bandwidth"] = evaluate(bundle, bundle.val_ids, [fixed], policy, workers)
        data.update(extra)
    save_json(output/"timings.json", timings)
    for t in dict.fromkeys([*top, locked, retuned, fixed]):
        report_setting(output/t.id, t, data[t.id], method=METHOD if t.beta else "semantic")
    controls = dict(locked=locked.id, retuned=retuned.id, fixed_parent_bandwidth=fixed.id)
    comparisons = {}
    for name, candidate, reference in (("vs_locked", winner, locked), ("vs_retuned", winner, retuned),
                                       ("fixed_bandwidth_vs_locked", fixed, locked)):
        _, comparisons[name] = paired(output, data[candidate.id], data[reference.id], name)
    folder = output/winner.id
    selection = dict(status="SELECTED", method=METHOD, trial=asdict(winner), id=winner.id,
                     miou=c[winner], sigma_multiplier=winner.sigma/bundle.s0, s0=bundle.s0,
                     binding=binding, controls=controls, comparisons=comparisons,
                     artifacts=setting_artifacts(folder),
                     boundaries=dict(sigma=winner.sigma in (min(t.sigma for t in first), max(t.sigma for t in first)),
                                     k=winner.k in (min(bundle.selection["K"]), max(bundle.selection["K"])),
                                     beta=winner.beta in (min(bundle.selection["beta"]), max(bundle.selection["beta"])),
                                     bandwidth=winner.bandwidth in (bws[0], bws[-1])))
    save_json(output/"selection.json", selection)
    print(f"Selected {winner.id} at mIoU {c[winner]:.8f}", flush=True)


def load_selection(path, binding):
    selected = load_json(path)
    trial = RMSTrial(**selected["trial"])
    folder = path.parent/trial.id
    if (selected["status"] != "SELECTED" or selected["method"] != METHOD or selected["binding"] != binding
            or selected["id"] != trial.id or not trial.beta or selected["artifacts"] != setting_artifacts(folder)):
        raise ValueError("Invalid E2-03 selection binding")
    return selected, trial, folder


def replay(output, bundle, policy, workers, path, binding):
    selected, trial, saved = load_selection(path, binding)
    data, timing = evaluate(bundle, bundle.val_ids, [trial], policy, workers)
    folder = output/trial.id
    metrics = report_setting(folder, trial, data[trial.id])
    check_run_rows(table(folder/"objects.csv"), table(saved/"objects.csv"))
    if (abs(metrics["miou"] - selected["miou"]) > 1e-8
            or file_sha(folder/"instances.csv") != file_sha(saved/"instances.csv")
            or file_sha(folder/"active_masks.json") != file_sha(saved/"active_masks.json")):
        raise ValueError("Independent RMS replay differs")
    save_json(output/"replay.json", dict(status="PASS", method=METHOD, trial=asdict(trial),
              selection=str(path), selection_sha256=file_sha(path), folder=str(folder),
              artifacts=setting_artifacts(folder), **timing))


def paired_with_masks(output, bundle, model, reference, trial, policy, workers, comparator):
    ids = bundle.val_ids
    if len(model) != len(ids) or len(reference) != len(ids):
        raise ValueError("Incomplete shared validation coverage")
    # Read geometry only for differing masks; the pinned manifest applies to both methods.
    differing = {}
    rows = []
    for oid, a, b in zip(ids, model, reference):
        if (a[0]["object_id"] != oid or b[0]["object_id"] != oid
                or a[2]["valid_mask"] != b[2]["valid_mask"]
                or any(a[0][key] != b[0][key] for key in ("nodes", "points", "valid_points"))):
            raise ValueError(f"{oid}: incompatible paired source or candidate identity")
        delta = np.asarray(a[2]["active_mask"]) ^ np.asarray(b[2]["active_mask"])
        if delta.any():
            differing[oid] = delta
        rows.append(dict(object_id=oid, differing_nodes=int(delta.sum()), differing_points=0,
                         same_partition_hash=a[0]["partition_sha256"] == b[0]["partition_sha256"]))
    _, primary = paired(output, model, reference, f"shared_vs_{comparator}")

    common = primary
    timing = None
    if differing:
        changed = list(differing)
        data, timing = evaluate(bundle, changed, [trial], policy, workers, mode=comparator)
        records = bundle.records(changed)
        sizes = {}
        for i, oid in enumerate(changed):
            _, sample, _ = bundle.read(records, i)
            sizes[oid] = int(sample["sp_size"][differing[oid]].sum())
        replacements = dict(zip(changed, data))
        common_model, common_reference = [], []
        for row, a, b in zip(rows, model, reference):
            oid = row["object_id"]
            if oid in replacements:
                primary_a, primary_b, common_a, common_b = replacements[oid]
                for actual, saved in ((primary_a, a), (primary_b, b)):
                    check_run_rows([actual[0]], [saved[0]])
                    check_rows(actual[1], saved[1], INSTANCE_KEYS)
                    if actual[2] != saved[2]:
                        raise ValueError(f"{oid}: common-set input mask changed on recomputation")
                common_model.append(common_a)
                common_reference.append(common_b)
                row["differing_points"] = sizes[oid]
            else:
                common_model.append(a)
                common_reference.append(b)
        for name, data in (("rms", common_model), ("reference", common_reference)):
            # Use these rows for coverage evidence, while the paired tables bind every result.
            save_json(output/f"common_{comparator}_{name}_active_masks.json", {r[0]["object_id"]: r[2] for r in data})
        _, common = paired(output, common_model, common_reference, f"common_active_vs_{comparator}")
    csv_rows(output/f"active_set_vs_{comparator}.csv", rows)
    return dict(primary=primary, common_active=common, common_reused_shared=not differing,
                common_active_artifact=(f"common_active_vs_{comparator}/summary.json" if differing else
                                        f"shared_vs_{comparator}/summary.json"),
                differing_objects=len(differing), differing_nodes=sum(r["differing_nodes"] for r in rows),
                differing_points=sum(r["differing_points"] for r in rows),
                identical_partition_hashes=sum(r["same_partition_hash"] for r in rows), timing=timing)


def compare(output, bundle, policy, workers, path, replay_path, binding, refs):
    selected, trial, saved = load_selection(path, binding)
    receipt = load_json(replay_path)
    folder = Path(receipt["folder"])
    if (receipt["status"] != "PASS" or receipt["method"] != METHOD or receipt["trial"] != asdict(trial)
            or receipt["selection_sha256"] != file_sha(path) or receipt["artifacts"] != setting_artifacts(folder)
            or receipt["artifacts"]["instances.csv"] != selected["artifacts"]["instances.csv"]
            or receipt["artifacts"]["active_masks.json"] != selected["artifacts"]["active_masks.json"]):
        raise ValueError("Invalid E2-03 replay binding")
    check_run_rows(table(folder/"objects.csv"), table(saved/"objects.csv"))
    ids = bundle.val_ids
    tuned = load_records(folder, ids)
    independent = {}
    for name, source in (
            ("mean", refs.mean), ("centroid", refs.centroid),
            ("locked", path.parent/selected["controls"]["locked"]),
            ("retuned", path.parent/selected["controls"]["retuned"])):
        reference = load_records(source, ids, masks=False)
        _, independent[name] = paired(output, tuned, reference, f"independent_vs_{name}")
    shared_folder = folder
    timing = None
    if refs.shared != trial:
        data, timing = evaluate(bundle, ids, [refs.shared], policy, workers)
        shared_folder = output/"shared_rms"
        report_setting(shared_folder, refs.shared, data[refs.shared.id])
    shared = load_records(shared_folder, ids)
    comparisons = {}
    for name, source in (("mean", refs.shared_mean), ("centroid", refs.shared_centroid)):
        ref = load_records(source, ids)
        comparisons[name] = paired_with_masks(output, bundle, shared, ref, refs.shared, policy, workers, name)

    differences = [r for r in table(output/"shared_vs_mean"/"objects.csv") if r["delta_pp"]]
    ordered = sorted(differences, key=lambda r: (float(r["delta_pp"]), r["object_id"]))
    examples = list(dict.fromkeys(r["object_id"] for r in ordered[:3] + ordered[-3:]))
    export_examples(output/"examples", bundle, examples, refs.shared, policy)
    save_json(output/"E2_03_HANDOFF.json", dict(status="PASS", experiment="E2-03", method=METHOD,
              settings=asdict(trial), shared_settings=asdict(refs.shared), binding=binding,
              selection=dict(path=str(path), sha256=file_sha(path)),
              replay=dict(path=str(replay_path), sha256=file_sha(replay_path)),
              shared_rms=dict(path=str(shared_folder), artifacts=setting_artifacts(shared_folder)),
              independent=independent, shared=comparisons, shared_timing=timing,
              member_rms_api="utils.sp_member_rms.member_mean_squared_residuals",
              artifacts={str(p.relative_to(output)): file_sha(p) for p in sorted(output.rglob("*")) if p.is_file()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "sweep", "replay", "compare"))
    parser.add_argument("--split", choices=("val",), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if (args.workers < 1 or bool(args.selection) != (args.stage in ("replay", "compare"))
            or bool(args.replay) != (args.stage == "compare")):
        parser.error("Use positive workers, --selection for replay/compare and --replay for compare")

    bundle = Validation()
    settings = config(CONFIG)
    refs = checked_references(bundle, settings)
    sources = (CONFIG, "run_e2_03.sh", "scripts/sweep_sp_e2_rms.py",
               "scripts/evaluate_sp_e2_rms.py", "utils/sp_member_rms.py")
    binding = dict(method=METHOD, handoff=file_sha(bundle.receipt),
                   mean_handoff=file_sha(settings["mean_handoff"]),
                   centroid_handoff=file_sha(settings["centroid_handoff"]),
                   sources={str(p): file_sha(p) for p in sources}, artifacts=bundle.artifacts,
                   dependencies={p: version(p) for p in ("numpy", "scipy", "scikit-learn", "h5py", "torch", "matplotlib")},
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
    save_json(output/"resolved_config.json", dict(configuration=settings, selection_protocol=bundle.selection, s0=bundle.s0))
    (output/"selection_ids.txt").write_text("\n".join(bundle.selection_ids) + "\n")
    (output/"validation_ids.txt").write_text("\n".join(bundle.val_ids) + "\n")
    policy = settings["numeric_policy"]
    if args.stage == "smoke":
        smoke(output, bundle, settings, args.workers)
    elif args.stage == "sweep":
        run_sweep(output, bundle, policy, args.workers, binding)
    elif args.stage == "replay":
        replay(output, bundle, policy, args.workers, args.selection, binding)
    else:
        compare(output, bundle, policy, args.workers, args.selection, args.replay, binding, refs)


if __name__ == "__main__":
    main()
