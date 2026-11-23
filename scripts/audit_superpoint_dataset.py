"""E0-00. Audit every object in the original ABCParts splits, or a seeded pilot."""

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import re
import subprocess
import time
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from dataloader.SuperpointABCDataset import PARAM_SLICES, SuperpointABCDataset
from ABC_data_preparation.create_superpoint_dataset import PRIMITIVE_NAMES


SPLITS = ("train", "val", "test")
BASE = Path("/data/users/wm-sharath/fib")
REPO = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows, columns):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def manifests(root, issues, source):
    owner = {}
    splits = {}
    for split in SPLITS:
        path = root / f"{split}_data.txt"
        splits[split] = []
        if not path.is_file():
            issues.append((split, "", source, "missing_manifest", str(path)))
            continue
        for value in path.read_text().splitlines():
            value = value.strip()
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
                issues.append((split, value, source, "invalid_id", str(path)))
            elif value in owner:
                issues.append((split, value, source, "duplicate_or_overlap", owner[value]))
            else:
                owner[value] = split
                splits[split].append(value)
        if not splits[split]:
            issues.append((split, "", source, "empty_manifest", str(path)))
    return splits


def split_plan(args, issues):
    original = manifests(args.original_root, issues, "original")
    prepared = manifests(args.prepared_root, issues, "prepared")
    for split in SPLITS:
        expected, present = set(original[split]), set(prepared[split])
        for oid in sorted(expected - present):
            issues.append((split, oid, "prepared", "absent_from_manifest", "expected by original split"))
        for oid in sorted(present - expected):
            issues.append((split, oid, "prepared", "unexpected_in_manifest", "absent from original split"))
    return original


def describe(values):
    if not len(values):
        return {"n": 0}
    p = np.percentile(values, [0, 25, 50, 75, 95, 100])
    return dict(n=len(values), mean=float(np.mean(values)),
                **dict(zip(("min", "p25", "median", "p75", "p95", "max"), p.tolist())))


def object_row(d):
    size, hits = d["sp_size"], d["raw_hits"]
    impure = hits < size
    analytic = np.isin(d["sp_type_gt"], list(PARAM_SLICES))
    return dict(object_id=d["object_id"], points=int(size.sum()), superpoints=len(size),
                accuracy_ceiling=float(hits.sum() / size.sum()), correct_points=int(hits.sum()),
                instances=len(d["sps_per_instance"]), valid_instances=len(d["source_instance_ids"]),
                eligible_points=d["eligible_points"], eligible_correct=int(d["valid_hits"].sum()),
                impure_sps=int(impure.sum()), points_in_impure_sps=int(size[impure].sum()),
                unlabelled_points=int((d["orig_instance_gt"] < 0).sum()),
                unknown_type_points=int((d["orig_type_gt"] == -1).sum()),
                no_supervision=int(not d["sp_label_valid"].any()),
                invalid_instance_sps=int((~d["sp_label_valid"]).sum()),
                mixed_type_sps=int(d["mixed_types"].sum()),
                invalid_analytic_param_sps=int((analytic & ~d["sp_param_valid"]).sum()),
                nonfinite_param_rows=d["nonfinite_param_rows"],
                weak_normal_sps=int((d["mean_normal_length"] < 0.1).sum()),
                normal_fallback_sps=int(d["normal_fallback"].sum()),
                invalid_normal_sps=int((~d["sp_normal_valid"]).sum()),
                source_normal_norm_min=float(d["source_normal_lengths"].min()),
                source_normal_norm_max=float(d["source_normal_lengths"].max()))


def ratio(a, b):
    return a / b if b else None


def audit_split(args, split, ids, selected, issues):
    data = SuperpointABCDataset(args.prepared_root, args.original_root, split, selected)
    rows, arrays = [], defaultdict(list)
    type_counts = Counter()
    start = time.monotonic()
    for i, oid in enumerate(selected):
        try:
            d = data[i]
        except (ValueError, KeyError, OSError, IndexError, TypeError, RuntimeError) as exc:
            issues.append((split, oid, "h5", "missing_file" if isinstance(exc, FileNotFoundError)
                           else "invalid_file", str(exc)))
        else:
            rows.append(object_row(d))
            for key in ("sp_size", "raw_purity", "sp_purity", "sps_per_instance",
                        "intersecting_sps_per_instance", "mean_normal_length"):
                arrays[key].append(d[key])
            types, counts = np.unique(d["orig_type_gt"], return_counts=True)
            type_counts.update(dict(zip(types.tolist(), counts.tolist())))
        if (i + 1) % 500 == 0:
            print(f"{split} {i + 1}/{len(selected)} checked", flush=True)

    counts = Counter()
    for row in rows:
        counts.update({k: v for k, v in row.items() if isinstance(v, int)})
    metrics = dict(expected_objects=len(ids), selected_objects=len(selected), audited_objects=len(rows),
                   failed_objects=len(selected) - len(rows), **counts)
    metrics.update(impure_fraction_by_sp=ratio(counts["impure_sps"], counts["superpoints"]),
                   impure_fraction_by_points=ratio(counts["points_in_impure_sps"], counts["points"]),
                   pooled_accuracy_ceiling=ratio(counts["correct_points"], counts["points"]),
                   eligible_accuracy_ceiling=ratio(counts["eligible_correct"], counts["eligible_points"]))
    arrays = {k: np.concatenate(v) for k, v in arrays.items()}
    for key in ("superpoints", "instances", "accuracy_ceiling", "source_normal_norm_min", "source_normal_norm_max"):
        arrays[key] = np.array([r[key] for r in rows])
    summary = dict(metrics=metrics, distributions={k: describe(v) for k, v in arrays.items()},
                   primitive_type_point_counts=dict(sorted(type_counts.items())),
                   lowest_ceilings=sorted(rows, key=lambda r: (r["accuracy_ceiling"], r["object_id"]))[:5],
                   audit_seconds=time.monotonic() - start)
    return rows, summary, arrays


def figures(arrays, split, axes):
    for ax, (key, label) in zip(axes, (
            ("superpoints", "Superpoints per object"), ("sp_size", "Points per superpoint"),
            ("accuracy_ceiling", "Point-label accuracy ceiling"))):
        values = arrays.get(key, [])
        if len(values):
            ax.hist(values, bins=40, range=(0, 1) if key == "accuracy_ceiling" else None)
            ax.set_yscale("log")
        ax.set_title(f"{split} · {label}")
        ax.set_ylabel("Count (log scale)")


def write_issues(out, issues):
    with (out / "manifest_issues.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("split", "object_id", "source", "issue", "detail"))
        writer.writerows(issues)


def run(args):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    (out / "manifests").mkdir()
    issues = []
    plan = split_plan(args, issues)
    write_issues(out, issues)
    if any(i[3] in {"duplicate_or_overlap", "empty_manifest", "invalid_id", "missing_manifest",
                     "unexpected_in_manifest"} for i in issues):
        raise ValueError(f"Split identity cannot be established. See {out}/manifest_issues.csv")
    rng = random.Random(args.seed)
    summary = {}
    all_rows, split_rows = [], []
    hashes = {}
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), constrained_layout=True)
    for split, plot_axes in zip(SPLITS, axes):
        ids = plan[split]
        selected = sorted(rng.sample(ids, min(len(ids), args.sample_per_split))) if args.sample_per_split else ids
        for name, entries in ((split, ids), (f"{split}_audited", selected)):
            path = out / "manifests" / f"{name}.txt"
            path.write_text("\n".join(entries) + "\n")
            hashes[path.name] = digest(path)
        rows, report, arrays = audit_split(args, split, ids, selected, issues)
        summary[split] = report
        all_rows.extend(dict(split=split, **row) for row in rows)
        split_rows.append(dict(split=split, **report["metrics"]))
        figures(arrays, split, plot_axes)
        write_issues(out, issues)
        print(f"{split} {len(rows)}/{len(selected)} passed", flush=True)
    (out / "figures").mkdir()
    fig.savefig(out / "figures" / "partition_distributions.png", dpi=150)
    plt.close(fig)
    write_csv(out / "objects.csv", all_rows, list(all_rows[0]) if all_rows else ["split", "object_id"])
    write_csv(out / "summary.csv", split_rows, list(dict.fromkeys(k for row in split_rows for k in row)))
    blockers = []
    for split, report in summary.items():
        m = report["metrics"]
        if m["failed_objects"]:
            blockers.append(f"{split} has {m['failed_objects']} unreadable or invalid objects")
        if m["audited_objects"] and (m.get("no_supervision", 0) / m["audited_objects"] >= 0.01
                or m.get("invalid_normal_sps", 0) / m["superpoints"] >= 0.01
                or m.get("normal_fallback_sps", 0) / m["superpoints"] >= 0.01):
            blockers.append(f"{split} exceeds the supervision or normal review threshold")
    if issues:
        blockers.append("Resolve manifest or HDF5 issues before training")
    config = {"experiment_id": "E0-00", "seed": args.seed, "sample_per_split": args.sample_per_split,
              "prepared_root": str(args.prepared_root.resolve()), "original_root": str(args.original_root.resolve()),
              "manifests_sha256": hashes}
    sources = ["scripts/audit_superpoint_dataset.py", "dataloader/SuperpointABCDataset.py",
               "ABC_data_preparation/validate_superpoint_dataset.py", "ABC_data_preparation/create_superpoint_dataset.py"]
    metadata = dict(config=config, config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                    git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                    code_sha256={s: digest(REPO / s) for s in sources},
                    python=platform.python_version(), packages={p: version(p) for p in ("h5py", "numpy", "matplotlib", "torch")},
                    slurm_job_id=os.getenv("SLURM_JOB_ID"), primitive_type_mapping=PRIMITIVE_NAMES,
                    run_kind="sample" if args.sample_per_split else "full", splits=summary,
                    issue_counts=dict(Counter(i[3] for i in issues)), training_blockers=blockers)
    (out / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    lines = [f"# E0-00 {metadata['run_kind']} audit", "",
             "| Split | Objects checked / selected | Mean object ceiling | Impure SPs | Points in impure SPs | Lowest-ceiling IDs |",
             "|---|---:|---:|---:|---:|---|"]
    def percent(v):
        return "n/a" if v is None else f"{v:.2%}"
    for split, report in summary.items():
        m = report["metrics"]
        worst = ", ".join(r["object_id"] for r in report["lowest_ceilings"])
        avg = report["distributions"]["accuracy_ceiling"].get("mean")
        lines.append(f"| {split} | {m['audited_objects']} / {m['selected_objects']} | {percent(avg)} | "
                     f"{percent(m['impure_fraction_by_sp'])} | {percent(m['impure_fraction_by_points'])} | {worst} |")
    lines += ["", "The ceiling counts the largest nonnegative source-instance vote per superpoint, divided by all "
              "original points. Impure-point fraction counts every point in a less-than-pure superpoint. "
              "Eligible ceiling restricts numerator and denominator to instances with more than 100 original points.",
              "", "## Target and feature checks", "",
              "| Split | Unsupervised objects | SPs without an eligible instance | Mixed-type targets | Masked analytic targets | Normal fallbacks | Invalid normals |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for split, report in summary.items():
        m = report["metrics"]
        keys = ("no_supervision", "invalid_instance_sps", "mixed_type_sps",
                "invalid_analytic_param_sps", "normal_fallback_sps", "invalid_normal_sps")
        lines.append("| " + " | ".join([split, *(str(m.get(k, 0)) for k in keys)]) + " |")
    lines += ["", "## Training readiness", ""]
    if args.sample_per_split:
        lines.append("Only the sampled files were checked. Whole-split validation is pending.")
    lines.extend(["", *["- " + b for b in blockers]] if blockers else ["No blockers detected in checked records."])
    lines += ["", "See [manifest issues](manifest_issues.csv), [per-object diagnostics](objects.csv), "
              "[split distributions and run metadata](summary.json), and [histograms](figures/partition_distributions.png)."]
    (out / "AUDIT.md").write_text("\n".join(lines) + "\n")
    print(f"Audit finished. Report: {out}/AUDIT.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", type=Path, default=BASE / "ABC_final")
    parser.add_argument("--prepared-root", type=Path, default=BASE / "ABC_superpoint_level_reg_0.025")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-per-split", type=int, help="Seeded pilot size per split. Default checks every ID.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.sample_per_split is not None and args.sample_per_split < 1:
        parser.error("--sample-per-split must be positive")
    run(args)
