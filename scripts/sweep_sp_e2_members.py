"""E2-02 validation-only smoke, staged selection, replay and centroid comparisons."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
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

from scripts.evaluate_sp_e2 import ObjectPostprocessor, grouped_instances, verify_parent
from scripts.evaluate_sp_e2_members import compare_object, evaluate_members, member_processor, point_export
from scripts.sp_e0_data import csv_rows, save_json
from scripts.sp_e2_validation import Trial, Validation, config, load_json, read_ids, table
from scripts.sweep_sp_e2 import configs, mean_miou, paired, rank, report_setting as report_shared_setting
from utils.sp_feature_cache import encoded, file_sha, sha

CONFIG = Path("configs/e2/e2_02_member_mean_affinity.yaml")
METHOD = "member_mean_affinity"


class MemberTrial(Trial):
    @property
    def id(self):
        return sha(encoded(dict(method=METHOD, **asdict(self))))[:16]


def ids_digest(ids):
    return sha(("\n".join(ids) + "\n").encode())


def check_rows(actual, saved, keys):
    if [tuple(str(r[k]) if r[k] is not None else "" for k in keys) for r in actual] != [
            tuple(str(r[k]) if r[k] is not None else "" for k in keys) for r in saved]:
        raise ValueError(f"Ordered replay differs for {keys}")


def check_run_rows(actual, saved):
    check_rows(actual, saved, ("object_id", "partition_sha256", "type_points", "type_correct", "miou"))


def check_centroid(bundle, settings):
    receipt = Path(settings["centroid_handoff"])
    handoff = load_json(receipt)
    path = Path(handoff["selection"])
    selection = load_json(path)
    trial = Trial(**selection["trial"])
    saved = path.parent/trial.id
    replayed = Path(handoff["result"]).parent
    resolved = load_json(path.parent/"resolved_config.json")
    binding = selection["binding"]
    if (handoff["status"] != "PASS" or selection["status"] != "SELECTED"
            or handoff["settings"] != selection["trial"] or trial.id != selection["id"]
            or file_sha(path) != handoff["selection_sha256"]
            or file_sha(saved/"objects.csv") != selection["selected_objects_sha256"]
            or file_sha(saved/"instances.csv") != selection["selected_instances_sha256"]
            or file_sha(replayed/"objects.csv") != handoff["replay_objects_sha256"]
            or file_sha(replayed/"instances.csv") != selection["selected_instances_sha256"]
            or binding["handoff"] != file_sha(bundle.receipt)
            or binding["selection_ids_sha256"] != ids_digest(bundle.selection_ids)
            or binding["validation_ids_sha256"] != ids_digest(bundle.val_ids)
            or read_ids(path.parent/"selection_ids.txt") != bundle.selection_ids
            or read_ids(path.parent/"validation_ids.txt") != bundle.val_ids
            or resolved["artifacts"] != bundle.artifacts or resolved["selection_protocol"] != bundle.selection
            or resolved["calibration_s0"] != bundle.s0
            or any(settings["numeric_policy"][k] != v for k, v in resolved["configuration"]["numeric_policy"].items())
            or any(file_sha(source) != digest for source, digest in binding["sources"].items())
            or any(version(package) != v for package, v in binding["dependencies"].items())):
        raise ValueError("Archived E2-01 binding differs")
    rows = table(saved/"objects.csv")
    if [r["object_id"] for r in rows] != bundle.val_ids:
        raise ValueError("Archived E2-01 coverage differs")
    check_run_rows(rows, table(replayed/"objects.csv"))
    return trial, saved


def report_setting(output, trial, records):
    metrics = report_shared_setting(output, trial, records)
    metrics["timing_p95_s"] = load_json(output/"summary.json")["timing_p95_s"]
    for key in ("member_group_s", "kernel_s", "aggregation_s", "graph_s"):
        metrics["timing_p95_s"][key] = float(np.quantile([r[0][key] for r in records], .95))
    metrics["candidate_point_pairs"] = sum(r[0]["candidate_point_pairs"] for r in records)
    save_json(output/"summary.json", dict(method=METHOD if isinstance(trial, MemberTrial) else "centroid",
                                          trial=asdict(trial), **metrics))
    return metrics


def read_scored(folder):
    objects = table(folder/"objects.csv")
    instances = grouped_instances(table(folder/"instances.csv"))
    for row in objects:
        row["miou"] = float(row["miou"]) if row["miou"] else None
        for key in ("type_points", "type_correct", "predicted_clusters", "splits", "merges"):
            row[key] = int(row[key])
    for records in instances.values():
        for item in records:
            for key in ("gt_id", "type_id", "intersecting_sps", "recalled"):
                item[key] = int(item[key])
            item["iou"] = float(item["iou"])
    return [(row, instances[row["object_id"]], {}, {}) for row in objects]


_worker = None


def init_worker(bundle, ids, trials, policy, compact, compare):
    global _worker
    _worker = bundle, bundle.records(ids), trials, policy, compact, compare


def execute_object(index):
    bundle, records, trials, policy, compact, compare = _worker
    start = perf_counter()
    production, sample, points = bundle.read(records, index)
    io_s = perf_counter() - start
    if compare:
        result = compare_object(production, sample, points, trials[0], policy)
        for row, *_ in result[:4]:
            row["io_s"] = io_s
    else:
        result = evaluate_members(production, sample, points, trials, policy, scores_only=compact)
        if not compact:
            for row, *_ in result.values():
                row["io_s"] = io_s
    return result, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def evaluate(bundle, ids, trials, policy, workers, *, compact=False, compare=False):
    start = perf_counter()
    trials = list(dict.fromkeys(trials))
    data = [] if compare else {t.id: [] for t in trials}
    peak = 0

    def consume(iterator):
        nonlocal peak
        for i, (result, rss) in enumerate(iterator, 1):
            peak = max(peak, rss)
            if compare:
                data.append(result)
            else:
                for key, value in result.items():
                    data[key].append(value)
            if i % 500 == 0:
                print(f"{i}/{len(ids)} objects [{len(trials)} settings]", flush=True)

    args = bundle, ids, trials, policy, compact, compare
    if workers == 1:
        init_worker(*args)
        consume(map(execute_object, range(len(ids))))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                                 initializer=init_worker, initargs=args) as executor:
            consume(executor.map(execute_object, range(len(ids)), chunksize=4))
    return data, dict(wall_s=perf_counter() - start, workers=workers, max_worker_rss_kib=peak,
                      parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def verify_semantic(bundle, scored):
    verify_parent([r[0] for r in scored], [i for r in scored for i in r[1]],
                  table(bundle.archived_objects), table(bundle.archived_instances))


def export_examples(folder, bundle, ids, trial, policy):
    import matplotlib.pyplot as plt

    folder.mkdir()
    records = bundle.records(ids)
    for i, oid in enumerate(ids):
        production, sample, points = bundle.read(records, i)
        member, full = member_processor(production, points, sample["point2sp"], sample["sp_size"],
                                        [trial], policy, export=True)
        a = member.predict(trial)
        a.debug = member.debug_matrices(trial.sigma, full[trial.sigma])
        b = ObjectPostprocessor(production, policy, debug=True).predict(trial)
        fig, axes = plt.subplots(2, 4, figsize=(13, 6))
        for name, pred, plots in zip(("member", "centroid"), (a, b), axes):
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
    archive = Path(settings["centroid_smoke"])
    ids = load_json(archive/"smoke.json")["ids"]
    if len(ids) != 16 or len(set(ids)) != 16:
        raise ValueError("Expected the 16 archived E2-01 smoke objects")
    archive_rows = table(archive/"centroid"/"objects.csv")
    if [r["object_id"] for r in archive_rows] != ids:
        raise ValueError("Centroid smoke IDs differ from archived scores")
    (output/"smoke_ids.txt").write_text("\n".join(ids) + "\n")
    policy = settings["numeric_policy"]
    locked = MemberTrial(bundle.bandwidth)
    trial = MemberTrial(bundle.bandwidth, bundle.s0, 8, 1.)
    data, timing = evaluate(bundle, ids, [locked], policy, workers)
    verify_semantic(bundle, data[locked.id])
    report_setting(output/"parent_locked", locked, data[locked.id])
    results, comparison_timing = evaluate(bundle, ids, [trial], policy, workers, compare=True)
    members, centroid, _, _, diagnostics = zip(*results)
    check_run_rows([r[0] for r in centroid], archive_rows)
    report_setting(output/"member", trial, members)
    report_setting(output/"centroid", Trial(**asdict(trial)), centroid)
    paired(output, members, centroid, "member_vs_centroid")
    csv_rows(output/"active_set_differences.csv", diagnostics)
    max_nodes = max(members, key=lambda r: r[0]["nodes"])[0]
    max_work = max(r[0]["valid_points"] * r[0]["valid_nodes"] for r in members)
    export_examples(output/"examples", bundle, ids, trial, policy)
    save_json(output/"smoke.json", dict(status="PASS", ids=ids, semantic=timing, comparison=comparison_timing,
              max_nodes=max_nodes["nodes"], max_node_object=max_nodes["object_id"],
              max_candidate_point_pairs=max_work, point_chunk=policy["point_chunk"],
              candidate_chunk=policy["candidate_chunk"]))


def run_sweep(output, bundle, policy, workers, binding):
    bws, semantic, screen = configs(bundle)
    locked = MemberTrial(bundle.bandwidth)
    semantic = [MemberTrial(**asdict(t)) for t in semantic]
    first = [MemberTrial(**asdict(t)) for t in screen]

    def ordered(scores):
        return rank(scores, bundle.s0, bundle.bandwidth, bundle.selection["tie_tolerance"])

    def subset(trials):
        data, timing = evaluate(bundle, bundle.selection_ids, trials, policy, workers, compact=True)
        return {t: mean_miou(data[t.id]) for t in trials}, timing

    def write_trials(name, scores, carried=()):
        csv_rows(output/name, [dict(rank=i, trial=t.id, method=METHOD, **asdict(t),
                                   miou=scores[t], reused=t in carried)
                               for i, t in enumerate(ordered(scores), 1)])

    a, time_a = subset(first)
    write_trials("stage_a.csv", a)
    sigmas = [t.sigma for t in ordered(a)[:2]]
    grid = [MemberTrial(bw, sigma, k, beta) for sigma, k, beta, bw in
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
    fixed = MemberTrial(bundle.bandwidth, winner.sigma, winner.k, winner.beta)
    timings = dict(stage_a=time_a, stage_b=time_b, stage_c=time_c)
    if fixed.id not in data:
        extra, timings["fixed_bandwidth"] = evaluate(bundle, bundle.val_ids, [fixed], policy, workers)
        data.update(extra)
    save_json(output/"timings.json", timings)
    for t in dict.fromkeys([*top, locked, retuned, fixed]):
        report_setting(output/t.id, t, data[t.id])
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
                     boundaries=dict(sigma=winner.sigma in (first[0].sigma, first[-1].sigma),
                                     k=winner.k in (min(bundle.selection["K"]), max(bundle.selection["K"])),
                                     beta=winner.beta in (min(bundle.selection["beta"]), max(bundle.selection["beta"])),
                                     bandwidth=winner.bandwidth in (bws[0], bws[-1])))
    save_json(output/"selection.json", selection)
    print(f"Selected {winner.id} at mIoU {c[winner]:.8f}", flush=True)


def setting_artifacts(folder):
    return {name: file_sha(folder/name) for name in ("objects.csv", "instances.csv", "summary.json", "active_masks.json")}


def load_selection(path, binding):
    selected = load_json(path)
    trial = MemberTrial(**selected["trial"])
    folder = path.parent/trial.id
    if (selected["status"] != "SELECTED" or selected["method"] != METHOD or selected["binding"] != binding
            or selected["id"] != trial.id or selected["artifacts"] != setting_artifacts(folder)):
        raise ValueError("Invalid E2-02 selection binding")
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
        raise ValueError("Independent member replay differs")
    save_json(output/"replay.json", dict(status="PASS", method=METHOD, trial=asdict(trial),
              selection=str(path), selection_sha256=file_sha(path), folder=str(folder),
              artifacts=setting_artifacts(folder), **timing))


def compare(output, bundle, policy, workers, path, replay_path, binding, archived_trial, archived_folder):
    _, trial, _ = load_selection(path, binding)
    receipt = load_json(replay_path)
    folder = Path(receipt["folder"])
    if (receipt["status"] != "PASS" or receipt["method"] != METHOD or receipt["trial"] != asdict(trial)
            or receipt["selection_sha256"] != file_sha(path) or receipt["artifacts"] != setting_artifacts(folder)):
        raise ValueError("Invalid E2-02 replay binding")
    tuning = read_scored(folder)
    archived_centroid = read_scored(archived_folder)
    for row, *_ in tuning:
        row.update({key: int(row[key]) for key in ("valid_points", "active_points")})
    _, independent = paired(output, tuning, archived_centroid, "independently_selected")
    results, timing = evaluate(bundle, bundle.val_ids, [trial], policy, workers, compare=True)
    members, centroid, common_members, common_centroid, diagnostics = zip(*results)
    check_run_rows([r[0] for r in members], table(folder/"objects.csv"))
    replay_masks = load_json(folder/"active_masks.json")
    if ({r[0]["object_id"]: r[2] for r in members} != replay_masks
            or [{k: str(v) for k, v in item.items()} for r in members for item in r[1]] != table(folder/"instances.csv")):
        raise ValueError("Shared-settings member instance scores differ from replay")
    if asdict(archived_trial) == asdict(trial):
        check_run_rows([r[0] for r in centroid], table(archived_folder/"objects.csv"))
        check_rows([item for r in centroid for item in r[1]], table(archived_folder/"instances.csv"),
                   ("object_id", "gt_id", "type_id", "iou", "intersecting_sps", "support_bin", "recalled"))
    report_setting(output/"shared_member", trial, members)
    report_setting(output/"shared_centroid", Trial(**asdict(trial)), centroid)
    paired_rows, shared = paired(output, members, centroid, "shared_settings")
    csv_rows(output/"active_set_differences.csv", diagnostics)
    differences = dict(objects=sum(r["differing_nodes"] > 0 for r in diagnostics),
                       nodes=sum(r["differing_nodes"] for r in diagnostics),
                       points=sum(r["differing_points"] for r in diagnostics))
    common = None
    if differences["objects"]:
        report_setting(output/"common_member", trial, common_members)
        report_setting(output/"common_centroid", Trial(**asdict(trial)), common_centroid)
        _, common = paired(output, common_members, common_centroid, "common_active_set")
    ordered = sorted((r for r in paired_rows if r["delta_pp"] is not None), key=lambda r: r["delta_pp"])
    examples = list(dict.fromkeys(r["object_id"] for r in ordered[:3] + ordered[-3:]))
    export_examples(output/"examples", bundle, examples, trial, policy)
    save_json(output/"E2_02_HANDOFF.json", dict(status="PASS", experiment="E2-02", method=METHOD,
              settings=asdict(trial), binding=binding, selection=dict(path=str(path), sha256=file_sha(path)),
              replay=dict(path=str(replay_path), sha256=file_sha(replay_path)), independent=independent,
              shared=shared, active_set_differences=differences, common_active_set=common, timing=timing,
              member_affinity_api="utils.sp_member_affinity.member_affinities",
              artifacts={str(p.relative_to(output)): file_sha(p) for p in sorted(output.rglob("*"))
                         if p.is_file()}))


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
    if Path(settings["handoff"]) != bundle.receipt or settings["method"] != METHOD:
        raise ValueError("E2-02 requires the frozen E2-00 validation input and member affinity method")
    centroid_trial, centroid_folder = check_centroid(bundle, settings)
    sources = (CONFIG, "run_e2_02.sh", "scripts/sweep_sp_e2_members.py",
               "scripts/evaluate_sp_e2_members.py", "utils/sp_member_affinity.py")
    binding = dict(method=METHOD, handoff=file_sha(bundle.receipt),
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
              working_tree=subprocess.check_output(["git", "status", "--short"], text=True)))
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
        compare(output, bundle, policy, args.workers, args.selection, args.replay, binding,
                centroid_trial, centroid_folder)


if __name__ == "__main__":
    main()
