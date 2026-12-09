"""Pair a full early-fusion evaluation with the frozen E1-04 run."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.e0_02.compare import matched_labels, pair, read_json
from experiments.e1.data import Records, forward
from experiments.e1_06.protocol import (
    LATE_CHECKPOINT_SHA, LATE_RUN, frozen_lock, late_protocol, load_selected, resolve, verify_manifests,
)
from models.sp_dgcnn import neighbors
from models.sp_geom_early_fusion import EarlyGeometryDGCNN
from models.sp_geom_fusion import GeometryDGCNN
from scripts.sp_e0_data import csv_rows, digest
from utils.sp_clustering import cluster


@torch.inference_mode()
def export_examples(output, split, examples, configurations, models, selections, device):
    ids = [late["object_id"] for late, _ in examples]
    late_records, early_records = [Records(cfg, split, ids) for cfg in configurations]
    graph_rows = []
    for i, object_id in enumerate(ids):
        sample = early_records[i]
        mapping, gt = sample["point2sp"], sample["orig_instance_gt"]
        original = Path(configurations[1]["original_root"]) / f"{object_id}.h5"
        with h5py.File(original) as stream:
            points = stream["points"][()]
        payload = dict(points=points, point2sp=mapping, gt_instance=gt, gt_type=sample["orig_type_gt"])
        for model, records, selection, row, name in zip(
                models, (late_records, early_records), selections, examples[i], ("late", "early")):
            prediction = forward(model, records[i], device)
            labels = cluster(prediction["embedding"][0].cpu().numpy(), selection["bandwidth"])
            if hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest() != row["partition_sha256"]:
                raise ValueError(f"{object_id}: {name} example differs from its scored partition")
            payload[f"{name}_instance"] = labels[mapping]
            payload[f"{name}_matched_instance"] = matched_labels(gt, labels[mapping])
            payload[f"{name}_type"] = prediction["type_logits"][0].argmax(-1).cpu().numpy()[mapping]
        np.savez_compressed(output / f"{object_id}.npz", **payload)

        model = models[1]
        graphs = []
        def capture(_layer, _args, activations):
            learned = activations.amax(dim=-1).transpose(1, 2)
            graphs.append(neighbors(learned, model.k).sort(dim=-1).values)

        with ExitStack() as hooks:
            for block in model.edges[:2]:
                hooks.callback(block.register_forward_hook(capture).remove)
            forward(model, sample, device)
            forward(model, dict(sample, geom=np.zeros_like(sample["geom"])), device)
        graph_rows.append(dict(object_id=object_id, nodes=len(sample["geom"]),
                               graph2_changed_fraction=float((graphs[0] != graphs[2]).any(-1).float().mean()),
                               graph3_changed_fraction=float((graphs[1] != graphs[3]).any(-1).float().mean())))
    csv_rows(output / "example_graph_sensitivity.csv", graph_rows)


def paired_results(run, reference, split, configurations, selections, lock):
    manifests = Path("manifests")
    stage = "full_validation" if split == "val" else "held_out_test"
    directories = [folder / stage for folder in (reference, run)]
    for folder, scored, cfg, selected in zip((reference, run), directories, configurations, selections):
        if selected["mode"] != "full":
            raise ValueError("paired reporting requires full-run selections")
        verify_manifests(folder / manifests, lock)
        verify_manifests(scored / manifests, lock)
        if digest(scored / "protocol.yaml") != digest(folder / "protocol.yaml"):
            raise ValueError(f"{scored}: scored protocol differs")
        evaluation = read_json(scored / "evaluation.json")
        if (evaluation["experiment"], evaluation["split"], evaluation["epoch"], evaluation["bandwidth"],
                evaluation["objects"]) != (cfg["experiment"], split, selected["epoch"], selected["bandwidth"],
                                          cfg["split_counts"][split]):
            raise ValueError(f"{scored}: evaluation does not match the selected run and split")
    objects = pair(*directories, selections, "objects", ["object_id"],
                   ["gt_instances", "type_points", "ceiling", "nodes", "impure_points", "largest_node_share"])
    instances = pair(*directories, selections, "instances", ["object_id", "gt_id"],
                     ["type_id", "support_bin", "intersecting_sps"])
    ids = set((run / manifests / f"{split}.txt").read_text().splitlines())
    if {a["object_id"] for a, _ in objects} != ids or len(objects) != configurations[1]["split_counts"][split]:
        raise ValueError("incomplete paired split")
    if Counter(a["object_id"] for a, _ in instances) != Counter(
            {a["object_id"]: int(a["gt_instances"]) for a, _ in objects}):
        raise ValueError("instance counts differ from the paired object table")
    if any(bool(a["miou"]) != bool(b["miou"]) for a, b in objects):
        raise ValueError("mIoU support differs across paired objects")
    return objects, instances


def reports(output, objects, instances, threshold):
    paired = [dict(object_id=a["object_id"], nodes=int(a["nodes"]), impurity=float(a["impure_points"]),
                   high_share=float(a["largest_node_share"]) >= threshold, late=float(a["miou"]),
                   early=float(b["miou"]), delta_pp=100 * (float(b["miou"]) - float(a["miou"])))
              for a, b in objects if a["miou"]]
    if not paired:
        raise ValueError("no evaluable paired objects")
    csv_rows(output / "paired_objects.csv", paired)
    csv_rows(output / "paired_instances.csv", [
        dict(object_id=a["object_id"], gt_id=a["gt_id"], type_id=a["type_id"],
             support_bin=a["support_bin"], intersecting_sps=a["intersecting_sps"],
             late_iou=float(a["iou"]), early_iou=float(b["iou"]),
             delta_pp=100 * (float(b["iou"]) - float(a["iou"])),
             late_recalled=int(a["recalled"]), early_recalled=int(b["recalled"]))
        for a, b in instances
    ])
    stats = []

    def metric(name, count, values, percentage=False):
        late, early = values
        stats.append(dict(metric=name, count=count, late=late, early=early,
                          delta=(early - late) * (100 if percentage else 1)))

    metric("matched_miou_delta_pp", len(paired), [np.mean([r[key] for r in paired]) for key in ("late", "early")], True)
    known = sum(int(a["type_points"]) for a, _ in objects)
    if known:
        metric("known_type_accuracy_delta_pp", known,
               [sum(int(r[j]["type_correct"]) for r in objects) / known for j in (0, 1)], True)
    for high in (True, False):
        subset = [r for r in paired if r["high_share"] == high]
        if subset:
            metric(f"largest_share_high_{high}_miou_delta_pp", len(subset),
                   [np.mean([r[key] for r in subset]) for key in ("late", "early")], True)
    for field, score in (("type_id", "iou"), ("support_bin", "recalled")):
        for value in sorted({a[field] for a, _ in instances}):
            subset = [row for row in instances if row[0][field] == value]
            metric(f"{field}_{value}_{score}_delta_pp", len(subset),
                   [np.mean([float(r[j][score]) for r in subset]) for j in (0, 1)], True)
    for key in ("splits", "merges", "predicted_clusters", "pull", "push", "type_loss", "param_loss",
                "forward_s", "end_to_end_s", "peak_gpu_bytes"):
        reduce = max if key == "peak_gpu_bytes" else np.mean
        metric(key, len(objects), [reduce([float(r[j][key]) for r in objects]) for j in (0, 1)])
    csv_rows(output / "metrics.csv", stats)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    deltas = [r["delta_pp"] for r in paired]
    axes[0].hist(deltas, bins=40)
    axes[0].set(xlabel="Paired mIoU change (pp)", ylabel="Objects")
    for axis, key, label in zip(axes[1:], ("impurity", "nodes"), ("Share of points in impure nodes", "Superpoints")):
        axis.scatter([r[key] for r in paired], deltas, s=3)
        axis.set(xlabel=label, ylabel="Paired mIoU change (pp)")
    fig.savefig(output / "paired_changes.png")
    plt.close(fig)
    ranked = sorted(paired, key=lambda row: row["delta_pp"])
    sample_ids = {row["object_id"] for row in [*paired[:3], ranked[0], ranked[-1]]}
    return [row for row in objects if row[0]["object_id"] in sample_ids], stats[0]["delta"]


def compare(run, reference, split, output, device):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    early, lock = resolve(run / "protocol.yaml")
    configurations = (late_protocol(reference), early)
    if read_json(reference / "selection.json")["checkpoint_sha256"] != LATE_CHECKPOINT_SHA:
        raise ValueError("expected frozen E1-04 full checkpoint")
    loaded = [load_selected(folder, cfg, device) for folder, cfg in zip((reference, run), configurations)]
    selections = [selection for _, selection in loaded]
    objects, instances = paired_results(run, reference, split, configurations, selections, lock)
    threshold = read_json(Path(lock["parent"]) / "largest_node_share.json")["threshold"]
    models = [cls(cfg["k"]).to(device).eval() for cls, cfg in zip((GeometryDGCNN, EarlyGeometryDGCNN), configurations)]
    for model, (checkpoint, _) in zip(models, loaded):
        model.load_state_dict(checkpoint["model"])
    output.mkdir(parents=True, exist_ok=False)
    examples, delta = reports(output, objects, instances, threshold)
    export_examples(output, split, examples, configurations, models, selections, device)
    (output / "REPORT.md").write_text(
        f"# E1-06 early fusion vs E1-04 late fusion\n\n"
        f"Seed 42, {split}, {len(objects):,} paired objects. Matched mIoU changed by {delta:+.3f} percentage points.\n\n"
        f"Late selection epoch {selections[0]['epoch']} and bandwidth {selections[0]['bandwidth']}. "
        f"Early selection epoch {selections[1]['epoch']} and bandwidth {selections[1]['bandwidth']}. "
        f"Largest-node-share threshold {threshold:.6f}.\n\n"
        f"Trainable parameters {sum(p.numel() for p in models[0].parameters()):,} (late) and "
        f"{sum(p.numel() for p in models[1].parameters()):,} (early). "
        "Timing, memory, losses, per-type scores and support-bin recall are in metrics.csv.\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=LATE_RUN)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    compare(args.run, args.reference, args.split, args.output, torch.device(args.device))
