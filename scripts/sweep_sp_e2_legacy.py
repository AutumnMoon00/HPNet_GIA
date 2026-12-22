"""E2-08 validation smoke, staged fourth-power kernel selection, replay and paired comparison."""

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

from scripts.evaluate_sp_e2_legacy import compare_object, evaluate_legacy, legacy_processor
from scripts.evaluate_sp_e2_members import member_processor, point_export
from scripts.sp_e0_data import csv_rows, save_json
from scripts.sp_e2_validation import Trial, Validation, config, load_json, read_ids, table
from scripts.sweep_sp_e2 import configs, mean_miou, paired, rank
from scripts.sweep_sp_e2_members import (
    check_rows, check_run_rows, ids_digest, setting_artifacts, verify_semantic,
    report_setting as report_member_setting,
)
from scripts.sweep_sp_e2_rms import load_records
from utils.sp_feature_cache import encoded, file_sha, sha
from utils.sp_member_legacy_affinity import VERSION, physical_tau

CONFIG = Path("configs/e2/e2_08_legacy_kernel.yaml")
METHOD = "legacy_kernel"
INSTANCE_KEYS = ("object_id", "gt_id", "type_id", "iou", "intersecting_sps", "support_bin", "recalled")


class LegacyTrial(Trial):
    @property
    def id(self):
        return sha(encoded(dict(method=METHOD, **asdict(self))))[:16]


@dataclass(frozen=True)
class Reference:
    trial: LegacyTrial
    folder: Path


def checked_reference(bundle, settings):
    receipt_path = Path(settings["mean_handoff"])
    if (settings["method"] != METHOD or settings["kernel_version"] != VERSION
            or Path(settings["handoff"]) != bundle.receipt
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
    selected_folder = selection_path.parent/selection["id"]
    resolved = load_json(selection_path.parent/"resolved_config.json")
    binding = receipt["binding"]
    if (receipt["status"] != "PASS" or receipt["method"] != "member_mean_affinity"
            or selection["status"] != "SELECTED" or replay["status"] != "PASS"
            or file_sha(selection_path) != receipt["selection"]["sha256"]
            or file_sha(replay_path) != receipt["replay"]["sha256"]
            or replay["selection_sha256"] != file_sha(selection_path)
            or receipt["settings"] != selection["trial"] or replay["trial"] != selection["trial"]
            or replay["artifacts"] != setting_artifacts(folder)
            or selection["artifacts"] != setting_artifacts(selected_folder)
            or any(selection["artifacts"][name] != replay["artifacts"][name]
                   for name in ("instances.csv", "active_masks.json"))
            or selection["binding"] != binding or binding["handoff"] != file_sha(bundle.receipt)
            or binding["artifacts"] != bundle.artifacts
            or binding["selection_ids_sha256"] != ids_digest(bundle.selection_ids)
            or binding["validation_ids_sha256"] != ids_digest(bundle.val_ids)
            or resolved["selection_protocol"] != bundle.selection or resolved["s0"] != bundle.s0
            or resolved["configuration"]["numeric_policy"] != settings["numeric_policy"]
            or any(file_sha(name) != h for name, h in binding["sources"].items())
            or any(version(package) != v for package, v in binding["dependencies"].items())
            or any(file_sha(receipt_path.parent/name) != h for name, h in receipt["artifacts"].items())
            or [r["object_id"] for r in table(folder/"objects.csv")] != bundle.val_ids):
        raise ValueError("Archived E2-02 binding differs")
    check_run_rows(table(selected_folder/"objects.csv"), table(folder/"objects.csv"))
    return Reference(LegacyTrial(**selection["trial"]), folder)


def report_setting(output, trial, records, *, method=METHOD):
    metrics = report_member_setting(output, trial, records)
    summary = load_json(output/"summary.json")
    summary["method"] = method
    if trial.beta:
        summary["physical_sigma"] = trial.sigma
        summary["tau"] = physical_tau(trial.sigma) if method == METHOD else None
        coverage = summary["coverage"]
        edges = coverage["directed_edges"]
        summary["saturation"] = {key: coverage[key] / edges if edges else None
                                   for key in ("zero_weights", "unit_weights")}
    save_json(output/"summary.json", summary)
    return metrics


_worker = None


def init_worker(bundle, ids, trials, policy, mode, compact):
    global _worker
    _worker = bundle, bundle.records(ids), trials, policy, mode, compact


def execute_object(index):
    bundle, records, trials, policy, mode, compact = _worker
    start = perf_counter()
    production, sample, points = bundle.read(records, index)
    io_s = perf_counter() - start
    if mode == "paired":
        result = compare_object(production, sample, points, trials[0], policy)
        for row, *_ in result[:4]:
            row["io_s"] = io_s
    else:
        result = evaluate_legacy(production, sample, points, trials, policy, scores_only=compact)
        if not compact:
            for row, *_ in result.values():
                row["io_s"] = io_s
    return result, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def evaluate(bundle, ids, trials, policy, workers, *, compact=False, mode="legacy"):
    start = perf_counter()
    trials = list(dict.fromkeys(trials))
    data = {t.id: [] for t in trials} if mode == "legacy" else []
    peak = 0

    def consume(iterator):
        nonlocal peak
        for i, (result, rss) in enumerate(iterator, 1):
            peak = max(peak, rss)
            if mode == "legacy":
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
        legacy, full = legacy_processor(*args, export=True)
        a = legacy.predict(trial)
        a.debug = legacy.debug_matrices(trial.sigma, full[trial.sigma])
        mean, full = member_processor(*args, export=True)
        b = mean.predict(trial)
        b.debug = mean.debug_matrices(trial.sigma, full[trial.sigma])
        fig, axes = plt.subplots(2, 4, figsize=(13, 6))
        for name, pred, plots in zip(("legacy", "mean"), (a, b), axes):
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


def run_sweep(output, bundle, policy, workers, binding):
    bws, semantic, screen = configs(bundle)
    locked = LegacyTrial(bundle.bandwidth)
    semantic = [LegacyTrial(**asdict(t)) for t in semantic]
    first = [LegacyTrial(**asdict(t)) for t in screen]

    def ordered(scores):
        return rank(scores, bundle.s0, bundle.bandwidth, bundle.selection["tie_tolerance"])

    def subset(trials):
        data, timing = evaluate(bundle, bundle.selection_ids, trials, policy, workers, compact=True)
        return {t: mean_miou(data[t.id]) for t in trials}, timing

    def write_trials(name, scores, carried=()):
        csv_rows(output/name, [dict(rank=i, trial=t.id, method=METHOD if t.beta else "semantic",
                                   **asdict(t), tau=physical_tau(t.sigma) if t.beta else None, miou=scores[t], reused=t in carried)
                               for i, t in enumerate(ordered(scores), 1)])

    a, time_a = subset(first)
    write_trials("stage_a.csv", a)
    sigmas = [t.sigma for t in ordered(a)[:2]]
    grid = [LegacyTrial(bw, sigma, k, beta) for sigma, k, beta, bw in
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
    fixed = LegacyTrial(bundle.bandwidth, winner.sigma, winner.k, winner.beta)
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
                     miou=c[winner], tau=physical_tau(winner.sigma), sigma_multiplier=winner.sigma/bundle.s0, s0=bundle.s0,
                     binding=binding, controls=controls, comparisons=comparisons,
                     control_artifacts={name: {file: file_sha(output/tid/file)
                                               for file in ("objects.csv", "instances.csv", "summary.json")}
                                        for name, tid in controls.items()},
                     artifacts=setting_artifacts(folder),
                     boundaries=dict(sigma=winner.sigma in (min(t.sigma for t in first), max(t.sigma for t in first)),
                                     k=winner.k in (min(bundle.selection["K"]), max(bundle.selection["K"])),
                                     beta=winner.beta in (min(bundle.selection["beta"]), max(bundle.selection["beta"])),
                                     bandwidth=winner.bandwidth in (bws[0], bws[-1])))
    save_json(output/"selection.json", selection)
    print(f"Selected {winner.id} at mIoU {c[winner]:.8f}", flush=True)


def load_selection(path, binding):
    selected = load_json(path)
    trial = LegacyTrial(**selected["trial"])
    folder = path.parent/trial.id
    if (selected["status"] != "SELECTED" or selected["method"] != METHOD or selected["binding"] != binding
            or selected["id"] != trial.id or not trial.beta or selected["tau"] != physical_tau(trial.sigma)
            or selected["artifacts"] != setting_artifacts(folder)):
        raise ValueError("Invalid E2-08 selection binding")
    for name, tid in selected["controls"].items():
        if any(file_sha(path.parent/tid/file) != digest
               for file, digest in selected["control_artifacts"][name].items()):
            raise ValueError(f"Changed E2-08 control: {name}")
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
        raise ValueError("Independent legacy replay differs")
    save_json(output/"replay.json", dict(status="PASS", method=METHOD, trial=asdict(trial), tau=physical_tau(trial.sigma),
              selection=str(path), selection_sha256=file_sha(path), folder=str(folder),
              artifacts=setting_artifacts(folder), **timing))


def check_archived(records, folder):
    ids = [r[0]["object_id"] for r in records]
    rows = {r["object_id"]: r for r in table(folder/"objects.csv")}
    check_run_rows([r[0] for r in records], [rows[oid] for oid in ids])
    by_id = {}
    for row in table(folder/"instances.csv"):
        by_id.setdefault(row["object_id"], []).append(row)
    check_rows([row for r in records for row in r[1]],
               [row for oid in ids for row in by_id.get(oid, [])], INSTANCE_KEYS)
    masks = load_json(folder/"active_masks.json")
    if {r[0]["object_id"]: r[2] for r in records} != {oid: masks[oid] for oid in ids}:
        raise ValueError("Recomputed partitions use different active masks")


def report_matched(output, bundle, ids, trial, policy, workers, reference_folder):
    output.mkdir()
    records, timing = evaluate(bundle, ids, [trial], policy, workers, mode="paired")
    legacy, mean, common_legacy, common_mean, diagnostics = zip(*records)
    check_archived(mean, reference_folder)
    report_setting(output/"legacy", trial, legacy)
    report_setting(output/"mean", trial, mean, method="member_mean_affinity")
    _, primary = paired(output, legacy, mean, "legacy_vs_mean")
    _, common = paired(output, common_legacy, common_mean, "common_active_vs_mean")
    save_json(output/"common_active_masks.json", {r[0]["object_id"]: r[2] for r in common_legacy})
    csv_rows(output/"diagnostics.csv", diagnostics)
    summary = dict(physical_sigma=trial.sigma, tau=physical_tau(trial.sigma), timing=timing,
                   primary=primary, common_active=common,
                   differing_objects=sum(r["differing_nodes"] > 0 for r in diagnostics),
                   differing_nodes=sum(r["differing_nodes"] for r in diagnostics),
                   differing_points=sum(r["differing_points"] for r in diagnostics),
                   identical_partition_hashes=sum(r["same_partition_hash"] for r in diagnostics),
                   mean_partition_ari=float(np.mean([r["partition_ari"] for r in diagnostics])))
    for prefix in ("affinity", "spectral_u", "scaled_g"):
        available = [r for r in diagnostics if r[f"{prefix}_pairs"]]
        count = sum(r[f"{prefix}_pairs"] for r in available)
        summary[prefix] = dict(pairs=count, objects=len(available),
                               mae=sum(r[f"{prefix}_pairs"] * r[f"{prefix}_mae"] for r in available)/count if count else None,
                               rmse=float(np.sqrt(sum(r[f"{prefix}_pairs"] * r[f"{prefix}_rmse"]**2 for r in available)/count)) if count else None,
                               max=max((r[f"{prefix}_max"] for r in available), default=None))
    edges = summary["affinity"]["pairs"]
    summary["saturation"] = {name: {key: sum(r[f"{name}_{key}"] for r in diagnostics)/edges if edges else None
                                    for key in ("zero_weights", "unit_weights", "near_zero_weights", "near_one_weights")}
                             for name in ("legacy", "mean")}
    summary["directed_edges"] = edges
    summary["saturation_denominator"] = "directed valid-candidate W entries including diagonal"
    summary["near_saturation_tolerance"] = 1e-12
    save_json(output/"matched_summary.json", summary)
    return summary


def smoke(output, bundle, settings, workers, refs):
    archive = Path(settings["mean_smoke"])
    ids_path = archive/"smoke_ids.txt"
    ids = read_ids(ids_path)
    if (file_sha(ids_path) != settings["smoke_ids_sha256"] or len(ids) != 16
            or not set(ids) <= set(bundle.val_ids)):
        raise ValueError("Frozen E2-02 smoke fixture differs")
    (output/"smoke_ids.txt").write_text("\n".join(ids) + "\n")
    policy = settings["numeric_policy"]
    locked = LegacyTrial(bundle.bandwidth)
    data, timing = evaluate(bundle, ids, [locked], policy, workers)
    verify_semantic(bundle, data[locked.id])
    report_setting(output/"parent_locked", locked, data[locked.id], method="semantic")
    trial = LegacyTrial(bundle.bandwidth, bundle.s0, 8, 1.)
    initial = report_matched(output/"original_smoke_settings", bundle, ids, trial, policy, workers, archive/"member")
    matched = report_matched(output/"selected_mean_settings", bundle, ids, refs.trial, policy, workers, refs.folder)
    export_examples(output/"examples", bundle, ids, refs.trial, policy)
    save_json(output/"smoke.json", dict(status="PASS", ids=ids, semantic=timing,
              original_smoke_settings=initial, selected_mean_settings=matched))


def compare(output, bundle, policy, workers, path, replay_path, binding, refs):
    selected, trial, saved = load_selection(path, binding)
    receipt = load_json(replay_path)
    folder = Path(receipt["folder"])
    if (receipt["status"] != "PASS" or receipt["method"] != METHOD or receipt["trial"] != asdict(trial)
            or receipt["tau"] != physical_tau(trial.sigma)
            or receipt["selection_sha256"] != file_sha(path) or receipt["artifacts"] != setting_artifacts(folder)
            or receipt["artifacts"]["instances.csv"] != selected["artifacts"]["instances.csv"]
            or receipt["artifacts"]["active_masks.json"] != selected["artifacts"]["active_masks.json"]):
        raise ValueError("Invalid E2-08 replay binding")
    ids = bundle.val_ids
    tuned = load_records(folder, ids)
    check_archived(tuned, saved)
    independent = {}
    for name, source in (("mean", refs.folder), ("locked", path.parent/selected["controls"]["locked"]),
                         ("retuned", path.parent/selected["controls"]["retuned"])):
        reference = load_records(source, ids, masks=False)
        _, independent[name] = paired(output, tuned, reference, f"independent_vs_{name}")
    shared_folder = output/"matched"
    shared = report_matched(shared_folder, bundle, ids, refs.trial, policy, workers, refs.folder)
    if refs.trial == trial:
        check_archived(load_records(shared_folder/"legacy", ids), folder)
    rows = [r for r in table(shared_folder/"legacy_vs_mean"/"objects.csv") if r["delta_pp"]]
    ordered = sorted(rows, key=lambda r: (float(r["delta_pp"]), r["object_id"]))
    examples = list(dict.fromkeys(r["object_id"] for r in ordered[:3] + ordered[-3:]))
    export_examples(output/"examples", bundle, examples, refs.trial, policy)
    save_json(output/"E2_08_HANDOFF.json", dict(status="PASS", experiment="E2-08", method=METHOD,
              settings=asdict(trial), tau=physical_tau(trial.sigma), shared_settings=asdict(refs.trial),
              shared_tau=physical_tau(refs.trial.sigma), binding=binding,
              selection=dict(path=str(path), sha256=file_sha(path)),
              replay=dict(path=str(replay_path), sha256=file_sha(replay_path)),
              independent=independent, shared=shared,
              member_legacy_api="utils.sp_member_legacy_affinity.legacy_member_affinities",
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
    refs = checked_reference(bundle, settings)
    sources = (CONFIG, "run_e2_08.sh", "scripts/sweep_sp_e2_legacy.py",
               "scripts/evaluate_sp_e2_legacy.py", "utils/sp_member_legacy_affinity.py", "scripts/sweep_sp_e2_rms.py",
               "scripts/evaluate_sp_e2_rms.py", "scripts/sweep_sp_e2_members.py",
               "scripts/evaluate_sp_e2_members.py", "utils/sp_member_affinity.py", "scripts/sweep_sp_e2.py",
               "utils/abc_utils.py")
    binding = dict(method=METHOD, handoff=file_sha(bundle.receipt),
                   mean_handoff=file_sha(settings["mean_handoff"]),
                   kernel_version=VERSION,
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
        smoke(output, bundle, settings, args.workers, refs)
    elif args.stage == "sweep":
        run_sweep(output, bundle, policy, args.workers, binding)
    elif args.stage == "replay":
        replay(output, bundle, policy, args.workers, args.selection, binding)
    else:
        compare(output, bundle, policy, args.workers, args.selection, args.replay, binding, refs)


if __name__ == "__main__":
    main()
