"""Compare the two selected full runs on identical original objects and GT instances."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import yaml

from experiments.e0_02.protocol import BASELINE, EXPERIMENT
from models.sp_dgcnn import SuperpointDGCNN
from scripts.sp_e0_data import Records, csv_rows, digest, forward
from utils.sp_clustering import cluster


def read_json(path):
    return json.loads(path.read_text())


def keyed_rows(path, keys):
    rows = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in keys)
            if key in rows:
                raise ValueError(f"{path}: duplicate {key}")
            rows[key] = row
    return rows


def pair(directory_a, directory_b, selections, table, keys, fixed):
    tables = [keyed_rows(directory / f"{table}_{sel['bandwidth']}.csv", keys)
              for directory, sel in zip((directory_a, directory_b), selections)]
    a, b = tables
    if a.keys() != b.keys():
        raise ValueError(f"{table}: evaluated keys differ")
    for key in a:
        if any(a[key][field] != b[key][field] for field in fixed):
            raise ValueError(f"{table}: differing GT or partition for {key}")
    return [(a[k], b[k]) for k in sorted(a)]


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else np.nan


def delta_row(label, values, n, factor=100):
    a, b = np.asarray(values) * factor
    return f"| {label} | {n:,} | {a:.3f} | {b:.3f} | {b-a:+.3f} |"


def matched_labels(gt, predicted):
    valid = gt >= 0
    gt_ids, g = np.unique(gt[valid], return_inverse=True)
    pred_ids, p = np.unique(predicted[valid], return_inverse=True)
    overlap = np.bincount(g * len(pred_ids) + p, minlength=len(gt_ids)*len(pred_ids))
    overlap = overlap.reshape(len(gt_ids), len(pred_ids))
    union = overlap.sum(1)[:, None] + overlap.sum(0) - overlap
    iou = overlap / np.maximum(union, 1)
    rows, cols = linear_sum_assignment(-iou)
    labels = np.full_like(predicted, -1)
    for row, col in zip(rows, cols):
        if iou[row, col] > 0:
            labels[predicted == pred_ids[col]] = gt_ids[row]
    return labels


@torch.inference_mode()
def example(directory, split, objects, models, selections, cfg, device):
    oid = objects[0]["object_id"]
    sample = Records(cfg, split, [oid])[0]
    with h5py.File(Path(cfg["original_root"]) / (oid + ".h5")) as stream:
        xyz = stream["points"][()]
    gt = sample["orig_instance_gt"]
    fig = plt.figure(figsize=(12, 4))
    panels = [("Ground truth", gt)]
    for model, selection, row, name in zip(models, selections, objects, ("E0-01", "E0-02")):
        embedding = forward(model, sample, device)["embedding"][0].cpu().numpy()
        labels = cluster(embedding, selection["bandwidth"])
        if hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest() != row["partition_sha256"]:
            raise ValueError(f"{oid}: {name} example partition differs from scored run")
        panels.append((name, matched_labels(gt, labels[sample["point2sp"]])))
    for i, (title, labels) in enumerate(panels, 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        colors = plt.get_cmap("tab20")(labels % 20)
        colors[labels < 0] = [0.7, 0.7, 0.7, 1.]
        ax.scatter(*xyz.T, c=colors, s=1)
        ax.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), 1e-6))
        ax.set_title(title)
        ax.set_axis_off()
    fig.suptitle(f"{split} object {oid} · Predictions colored by matched GT")
    filename = f"{split}_{oid}.png"
    fig.savefig(directory / filename, dpi=120)
    plt.close(fig)
    return filename


def compare(run, device):
    selections = [read_json(path / "selection.json") for path in (BASELINE, run)]
    cfg = yaml.safe_load((run / "protocol.yaml").read_text())
    reference = yaml.safe_load((BASELINE / "protocol.yaml").read_text())
    if (cfg != dict(reference, experiment=EXPERIMENT, loss=dict(reference["loss"], node_weighting="point_count"))
            or any(s["mode"] != "full" for s in selections)):
        raise ValueError("Expected the frozen full protocols")
    share = read_json(run / "largest_node_share.json")
    if (share["objects"] != cfg["split_counts"]["train"] or
            share["train_sha256"] != digest(run / "manifests/train.txt")):
        raise ValueError("Training threshold does not match the frozen training set")
    threshold = share["threshold"]
    destination = run / "paired_comparison"
    destination.mkdir(exist_ok=True)
    models = []
    torch.backends.cudnn.deterministic = True
    for path, sel in zip((BASELINE, run), selections):
        checkpoint = path / "best_checkpoint.pt"
        if digest(checkpoint) != sel["checkpoint_sha256"]:
            raise ValueError(f"{path}: selected checkpoint digest changed")
        model = SuperpointDGCNN(cfg["k"]).to(device)
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device)["model"])
        models.append(model.eval())
    lines = ["# Paired E0-02 result", "",
             f"One seed (42). E0-01 selected epoch {selections[0]['epoch']} and bandwidth "
             f"{selections[0]['bandwidth']}. E0-02 selected epoch {selections[1]['epoch']} and "
             f"bandwidth {selections[1]['bandwidth']}. High share means the largest superpoint "
             f"contains at least {threshold:.4%} of the original points, the linearly interpolated "
             f"90th percentile across {share['objects']:,} frozen training objects.", ""]
    for split, subdir in (("val", "full_validation"), ("test", "held_out_test")):
        dirs = (BASELINE / subdir, run / subdir)
        objects = pair(*dirs, selections, "objects", ["object_id"],
                       ["gt_instances", "type_points", "ceiling", "nodes", "impure_points"])
        instances = pair(*dirs, selections, "instances", ["object_id", "gt_id"],
                         ["type_id", "support_bin", "intersecting_sps"])
        ids = {a["object_id"] for a, _ in objects}
        for path in (BASELINE, run):
            manifest = path / "manifests" / f"{split}.txt"
            if ids != set(manifest.read_text().splitlines()) or len(ids) != cfg["split_counts"][split]:
                raise ValueError(f"{path}: {split} evaluated IDs differ from manifest")
        counts = Counter(a["object_id"] for a, _ in instances)
        if set(counts) - ids or any(counts[a["object_id"]] != int(a["gt_instances"]) for a, _ in objects):
            raise ValueError(f"{split}: GT counts differ from instance records")

        def miou(group):
            return [mean(float(row[i]["miou"]) for row in group if row[i]["miou"]) for i in range(2)]

        known = sum(int(a["type_points"]) for a, _ in objects)
        accuracy = [sum(int(row[i]["type_correct"]) for row in objects) / known for i in range(2)]
        scored = [row for row in objects if row[0]["miou"]]
        overall = miou(scored)
        lines += [f"## {split}", "", "Percentages and signed percentage-point changes.", "",
                  "| Metric | Denominator | E0-01 | E0-02 | Δ pp |", "|---|---:|---:|---:|---:|",
                  delta_row("Matched object mIoU", overall, len(scored)),
                  delta_row("Known-type point accuracy", accuracy, known)]
        recalls = []
        for field, groups in (("support_bin", ("1", "2", "3-5", ">5")),
                              ("type_id", sorted({a["type_id"] for a, _ in instances}, key=int))):
            for value in groups:
                subset = [r for r in instances if r[0][field] == value]
                metric = "recalled" if field == "support_bin" else "iou"
                label = f"Recall, {value} touching superpoints" if metric == "recalled" else f"IoU, raw type {value}"
                values = [mean(float(row[i][metric]) for row in subset) for i in range(2)]
                lines.append(delta_row(label, values, len(subset)))
                if metric == "recalled":
                    recalls.append(100*(values[1]-values[0]))
        group_deltas = []
        for high, label in ((True, "High share"), (False, "Remaining")):
            subset = [row for row in scored if (float(row[1]["largest_node_share"]) >= threshold) == high]
            values = miou(subset)
            group_deltas.append(100*(values[1]-values[0]))
            lines.append(delta_row(f"{label} mIoU", values, len(subset)))
        lines += ["", f"Count weighting changed overall mIoU by {100*(overall[1]-overall[0]):+.3f} pp. "
                  f"Recall changed by {recalls[0]:+.3f} and {recalls[1]:+.3f} pp for instances "
                  f"touching one and two nodes. High-share and remaining objects changed by "
                  f"{group_deltas[0]:+.3f} and {group_deltas[1]:+.3f} pp.", "",
                  "| Timing or memory | Objects | E0-01 | E0-02 | Δ |", "|---|---:|---:|---:|---:|"]
        for field, label, factor in (("forward_s", "Mean synchronized forward (ms)", 1000),
                                     ("end_to_end_s", "Mean read-through-scoring (ms)", 1000),
                                     ("peak_gpu_bytes", "Peak GPU memory (MiB)", 2**-20)):
            reduce = max if field == "peak_gpu_bytes" else mean
            values = [reduce(float(row[i][field]) for row in objects) for i in range(2)]
            lines.append(delta_row(label, values, len(objects), factor))
        paired = [dict(object_id=a["object_id"], largest_node_share=b["largest_node_share"],
                       miou_uniform=float(a["miou"]), miou_point_count=float(b["miou"]),
                       delta_pp=100*(float(b["miou"])-float(a["miou"]))) for a, b in scored]
        csv_rows(destination / f"{split}_paired_objects.csv", paired)
        ranked = sorted(scored, key=lambda row: float(row[1]["miou"])-float(row[0]["miou"]))
        lines += ["", "| Paired example | mIoU (uniform → weighted) | Points in impure nodes | "
                  "Splits (uniform → weighted) | Merges (uniform → weighted) |",
                  "|---|---:|---:|---:|---:|"]
        for label, rows in (("Lowest change", ranked[0]), ("Highest change", ranked[-1])):
            a, b = rows
            image = example(destination, split, rows, models, selections, cfg, device)
            lines.append(f"| [{label}, {a['object_id']}]({image}) | {float(a['miou']):.2%} → "
                         f"{float(b['miou']):.2%} | {float(a['impure_points']):.2%} | "
                         f"{a['splits']} → {b['splits']} | {a['merges']} → {b['merges']} |")
        lines.append("")
    lines.append("The two full runs share a single initialization seed. Differences describe this pair.")
    (destination / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    compare(args.run, torch.device("cuda"))
