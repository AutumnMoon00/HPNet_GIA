"""E2-06 fixed-cap validation, standalone CPU measurements and replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from dataclasses import asdict, dataclass
from importlib.metadata import version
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

from scripts.evaluate_sp_e2_members import point_export
from scripts.evaluate_sp_e2_sampled import compare_object, score_mode
from scripts.sp_e0_data import csv_rows, save_json
from scripts.sp_e2_validation import Trial, Validation, config, load_json, read_ids, table
from scripts.sweep_sp_e2 import paired, report_setting as report_shared_setting
from scripts.sweep_sp_e2_members import check_rows, check_run_rows, ids_digest, setting_artifacts, verify_semantic
from scripts.sweep_sp_e2_rms import INSTANCE_KEYS, load_records
from utils.sp_feature_cache import file_sha, encoded, sha
from utils.sp_member_sampling import VERSION

CONFIG = Path("configs/e2/e2_06_member_sampled.yaml")
METHOD = "member_sampled"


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



def name_for_cap(cap):
    return "exact" if cap is None else "parent_locked" if cap == 0 else f"S{cap}"


def config_id(cap, trial, settings):
    return sha(encoded(dict(method=METHOD, cap=cap, seed=settings["sampling_seed"],
                            version=settings["sampling_version"], trial=asdict(trial))))[:16]


_worker = None


def init_worker(bundle, ids, trial, policy, seed, mode):
    global _worker
    _worker = bundle, bundle.records(ids), trial, policy, seed, mode
    # Warm one identical object per worker, excluded from per-object times.
    execute_object(0)


def execute_object(index):
    bundle, records, trial, policy, seed, mode = _worker
    start = perf_counter()
    production, sample, points = bundle.read(records, index)
    io_s = perf_counter() - start
    if mode == "paired":
        diagnostics, hashes, _ = compare_object(production, sample, points, trial, policy, (8,16,32), seed)
        result = diagnostics, hashes
    else:
        setting = Trial(bundle.bandwidth) if mode == 0 else trial
        result, _, _ = score_mode(production, sample, points, setting, policy, mode, seed)
        result[0]["io_s"] = io_s
        result[0]["end_to_end_s"] = perf_counter() - start
    return result, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def evaluate(bundle, ids, trial, policy, seed, mode, workers):
    start = perf_counter()
    results = []
    peak = 0

    def consume(iterator):
        nonlocal peak
        for i, (result, rss) in enumerate(iterator, 1):
            peak = max(peak, rss)
            results.append(result)
            if i % 500 == 0:
                print(f"{mode}: {i}/{len(ids)} objects", flush=True)

    args = bundle, ids, trial, policy, seed, mode
    if workers == 1:
        init_worker(*args)
        consume(map(execute_object, range(len(ids))))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                                 initializer=init_worker, initargs=args) as executor:
            consume(executor.map(execute_object, range(len(ids)), chunksize=4))
    return results, dict(wall_s=perf_counter()-start, workers=workers, max_worker_rss_kib=peak,
                          parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          warmup="first scored object per worker; wall includes worker initialization")


def report_setting(output, trial, name, data):
    metrics = report_shared_setting(output, trial, data)
    rows = [r[0] for r in data]
    costs = ("io_s", "sampling_s", "residual_s", "kernel_s", "aggregation_s", "graph_s",
             "eigensolve_s", "spectral_features_s", "fusion_s", "cluster_s", "score_s", "end_to_end_s")
    metrics["stage_timing_s"] = {}
    for key in costs:
        v = np.array([r[key] for r in rows])
        metrics["stage_timing_s"][key] = dict(mean=float(v.mean()), median=float(np.median(v)),
                                             p95=float(np.quantile(v,.95)), sum=float(v.sum()))
    metrics["candidate_point_pairs"] = sum(r["candidate_point_pairs"] for r in rows)
    if name != "parent_locked":
        metrics["retained_rows"] = sum(r["retained_rows"] for r in rows)
        metrics["truncated_nodes"] = sum(r["truncated_nodes"] for r in rows)
        metrics["retained_valid_rows"] = sum(r["retained_valid_rows"] for r in rows)
    save_json(output/"summary.json", dict(method=name, trial=asdict(trial), **metrics))
    return metrics


def verify_controls(bundle, ids, exact, parent, ref):
    verify_semantic(bundle, parent)
    archive = {r[0]["object_id"]: r for r in load_records(ref.folder, bundle.val_ids)}
    expected = [archive[oid] for oid in ids]
    check_run_rows([r[0] for r in exact], [r[0] for r in expected])
    check_rows([i for r in exact for i in r[1]], [i for r in expected for i in r[1]], INSTANCE_KEYS)
    if any(a[2] != b[2] for a, b in zip(exact, expected)):
        raise ValueError("Exact E2-02 masks differ from frozen result")


def summarize_errors(rows):
    out = {}
    for prefix in ("affinity", "spectral_u", "scaled_g"):
        usable = [r for r in rows if r[prefix+"_pairs"]]
        pairs = sum(r[prefix+"_pairs"] for r in usable)
        out[prefix] = dict(comparable_objects=len(usable), skipped_objects=len(rows)-len(usable), pairs=pairs,
            object_mean_mae=float(np.mean([r[prefix+"_mae"] for r in usable])) if usable else None,
            pair_weighted_mae=sum(r[prefix+"_mae"]*r[prefix+"_pairs"] for r in usable)/pairs if pairs else None,
            pair_weighted_rmse=float(np.sqrt(sum(r[prefix+"_rmse"]**2*r[prefix+"_pairs"] for r in usable)/pairs)) if pairs else None,
            max_error=max((r[prefix+"_max"] for r in usable), default=None),
            mean_object_p95=float(np.mean([r[prefix+"_p95"] for r in usable])) if usable else None)
    out.update(active_diff_objects=sum(r["active_diff_nodes"]>0 for r in rows),
               active_diff_nodes=sum(r["active_diff_nodes"] for r in rows),
               active_diff_points=sum(r["active_diff_points"] for r in rows),
               rank_diff_objects=sum(r["rank_diff"]!=0 for r in rows),
               fallback_changed_objects=sum(r["fallback_changed"] for r in rows),
               mean_original_point_ari=float(np.mean([r["partition_ari"] for r in rows])),
               identical_partition_hashes=sum(r["exact_partition_sha256"]==r["sampled_partition_sha256"] for r in rows))
    return out


def choose_examples(rows):
    scored = [r for r in rows if r["delta_pp"] is not None]
    ordered = sorted(scored, key=lambda r: (r["delta_pp"], r["object_id"]))
    stable = sorted(scored, key=lambda r: (abs(r["delta_pp"]), r["object_id"]))
    return list(dict.fromkeys(r["object_id"] for r in ordered[:5] + ordered[-5:] + stable[:5]))


def export_examples(folder, bundle, ids, ref, policy, caps, seed):
    import matplotlib.pyplot as plt

    folder.mkdir()
    records = bundle.records(ids)
    for i, oid in enumerate(ids):
        prod, sample, points = bundle.read(records, i)
        _, _, predictions = compare_object(prod, sample, points, ref.trial, policy, caps, seed, export=True)
        fig, axes = plt.subplots(1, len(predictions), figsize=(12,3))
        for ax, (name, pred) in zip(axes, predictions.items()):
            np.savez_compressed(folder/f"{oid}-{name}.npz", **point_export(pred, prod, sample, points))
            ax.imshow(pred.debug["W"], vmin=0, vmax=1, interpolation="none")
            ax.set_title(name)
        fig.tight_layout()
        fig.savefig(folder/f"{oid}-affinity.png", dpi=110)
        plt.close(fig)


def run(output, bundle, ids, ref, settings, workers, *, examples=False, smoke=False):
    policy, caps, seed = settings["numeric_policy"], settings["caps"], settings["sampling_seed"]
    data, timings, metrics = {}, {}, {}
    for mode in (None, *caps, 0):
        name = name_for_cap(mode)
        data[name], timings[name] = evaluate(bundle, ids, ref.trial, policy, seed, mode, workers)
        metrics[name] = report_setting(output/name, Trial(bundle.bandwidth) if mode==0 else ref.trial, name, data[name])
    verify_controls(bundle, ids, data["exact"], data["parent_locked"], ref)

    diagnostic, timings["paired_diagnostics"] = evaluate(bundle, ids, ref.trial, policy, seed, "paired", workers)
    comparisons, errors, chosen_examples, distributions = {}, {}, [], {}
    for cap in caps:
        name = name_for_cap(cap)
        current = data[name]
        rows = [r[0][cap] for r in diagnostic]
        hashes = [r[1][cap] for r in diagnostic]
        for oid, a, b, d, h in zip(ids, data["exact"], current, rows, hashes):
            if (a[0]["object_id"] != oid or b[0]["object_id"] != oid or d["object_id"] != oid
                    or a[2]["valid_mask"] != b[2]["valid_mask"]
                    or a[0]["points"] != b[0]["points"] or a[0]["nodes"] != b[0]["nodes"]
                    or a[0]["partition_sha256"] != d["exact_partition_sha256"]
                    or b[0]["partition_sha256"] != d["sampled_partition_sha256"]
                    or b[0]["sample_sha256"] != d["sample_sha256"] or h["sample_sha256"] != d["sample_sha256"]):
                raise ValueError("Standalone and paired runs disagree")
        csv_rows(output/f"{name}_approximation.csv", rows)
        save_json(output/f"{name}_samples.json", hashes)
        errors[name] = summarize_errors(rows)
        counts = Counter(n for h in hashes for n in h["sampled_counts"])
        distributions[name] = {str(n): counts[n] for n in sorted(counts)}
        paired_rows, comparisons[f"{name}_vs_exact"] = paired(output, current, data["exact"], f"{name}_vs_exact")
        _, comparisons[f"{name}_vs_parent"] = paired(output, current, data["parent_locked"], f"{name}_vs_parent")
        chosen_examples.extend(choose_examples(paired_rows))
    if examples:
        export_examples(output/"examples", bundle, ids if smoke else list(dict.fromkeys(chosen_examples)),
                        ref, policy, caps, seed)
    save_json(output/"timings.json", timings)
    summary = dict(settings=asdict(ref.trial), parent_bandwidth=bundle.bandwidth, objects=len(ids),
                   sampling=dict(version=VERSION, seed=seed, caps=caps),
                   scores={name: m["miou"] for name,m in metrics.items()},
                   comparisons=comparisons, approximation=errors, sample_count_distributions=distributions,
                   workload={name: {k:m[k] for k in ("candidate_point_pairs","retained_rows","truncated_nodes",
                                                   "retained_valid_rows") if k in m} for name,m in metrics.items()},
                   timing=timings)
    save_json(output/"diagnostic_summary.json", summary)
    return summary


def artifact_hashes(output):
    return {str(p.relative_to(output)): file_sha(p) for p in sorted(output.rglob("*")) if p.is_file()}


def replay_matches(output, previous, summary):
    original = load_json(previous/"diagnostic_summary.json")
    for key in ("settings","objects","sampling","scores","comparisons","approximation","workload","sample_count_distributions"):
        if original[key] != summary[key]:
            raise ValueError(f"Sampled replay summary differs at {key}")
    for name in summary["scores"]:
        a,b = output/name, previous/name
        check_run_rows(table(a/"objects.csv"), table(b/"objects.csv"))
        check_rows(table(a/"objects.csv"), table(b/"objects.csv"), ("object_id","fallback"))
        for filename in ("instances.csv","active_masks.json"):
            if (a/filename).is_file() and file_sha(a/filename) != file_sha(b/filename):
                raise ValueError(f"Sampled replay differs for {name}/{filename}")
    for cap in summary["sampling"]["caps"]:
        name = name_for_cap(cap)
        for filename in (f"{name}_samples.json", f"{name}_approximation.csv"):
            if file_sha(output/filename) != file_sha(previous/filename):
                raise ValueError(f"Sampled replay differs for {filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke","evaluate","replay"))
    parser.add_argument("--split", choices=("val",), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--evaluation", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or bool(args.evaluation) != (args.stage=="replay"):
        parser.error("Use positive workers and --evaluation for replay only")
    bundle = Validation()
    settings = config(CONFIG)
    if settings["sampling_version"]!=VERSION or settings["sampling_seed"]!=42 or settings["caps"]!=[8,16,32]:
        raise ValueError("Fixed E2-06 sampling policy differs")
    ref = checked_reference(bundle, settings)
    sources = (CONFIG, "run_e2_06.sh", "scripts/sweep_sp_e2_sampled.py", "scripts/evaluate_sp_e2_sampled.py",
               "utils/sp_member_sampling.py", "scripts/sweep_sp_e2_rms.py")
    binding = dict(method=METHOD, split="val", handoff=file_sha(bundle.receipt),
                   mean_handoff=file_sha(settings["mean_handoff"]),
                   hybrid_reference={str(ref.folder/name): digest for name,digest in setting_artifacts(ref.folder).items()},
                   sources={str(p):file_sha(p) for p in sources}, artifacts=bundle.artifacts,
                   dependencies={p:version(p) for p in ("numpy","scipy","scikit-learn","h5py","torch","matplotlib")},
                   validation_ids_sha256=ids_digest(bundle.val_ids))
    if args.stage=="replay":
        saved=load_json(args.evaluation)
        if (saved["status"]!="PASS" or saved["binding"]!=binding or saved["source"]!="validation_evaluation"
                or any(file_sha(args.evaluation.parent/name)!=digest for name,digest in saved["artifacts"].items())):
            raise ValueError("Invalid E2-06 evaluation binding")
    ids=bundle.val_ids
    if args.stage=="smoke":
        smoke=Path(settings["mean_smoke"])/"smoke_ids.txt"
        ids=read_ids(smoke)
        if len(ids)!=16 or file_sha(smoke)!=settings["smoke_ids_sha256"]:
            raise ValueError("Frozen smoke fixtures differ")
    tag=f"{args.stage}-{os.environ.get('SLURM_JOB_ID','local')}-{uuid.uuid4().hex[:8]}"
    output=Path("results/e2")/settings["run_prefix"]/bundle.lock["experiment"]/f"seed_{bundle.lock['seed']}"/tag
    output.mkdir(parents=True,exist_ok=False)
    print(output,flush=True)
    save_json(output/"provenance.json",dict(binding=binding, argv=sys.argv, python=sys.version, host=platform.node(),
              branch=subprocess.check_output(["git","branch","--show-current"],text=True).strip(),
              commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              working_tree=subprocess.check_output(["git","status","--short"],text=True),
              threads={name:os.environ.get(name) for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")}))
    save_json(output/"resolved_config.json",dict(configuration=settings, geometry_reference=asdict(ref.trial),
              parent_bandwidth=bundle.bandwidth, config_ids={name_for_cap(cap):config_id(cap,ref.trial,settings)
                                                            for cap in [None,*settings["caps"]]}))
    (output/"scored_ids.txt").write_text("\n".join(ids)+"\n")
    summary=run(output,bundle,ids,ref,settings,args.workers,examples=args.stage!="replay",smoke=args.stage=="smoke")
    if args.stage=="replay":
        replay_matches(output,args.evaluation.parent,summary)
        save_json(output/"E2_06_HANDOFF.json",dict(status="PASS",experiment="E2-06",split="val",binding=binding,
                  evaluation=dict(path=str(args.evaluation),sha256=file_sha(args.evaluation)),summary=summary,
                  artifacts=artifact_hashes(output)))
    else:
        save_json(output/("smoke.json" if args.stage=="smoke" else "evaluation.json"),
                  dict(status="PASS",source="smoke" if args.stage=="smoke" else "validation_evaluation",
                       binding=binding,summary=summary,artifacts=artifact_hashes(output)))
    print(summary["scores"],flush=True)


if __name__=="__main__":
    main()
