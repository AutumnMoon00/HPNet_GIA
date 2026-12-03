"""Score E0 predictions using the public HPNet ABCParts metric conventions."""

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import yaml

from models.sp_dgcnn import SuperpointDGCNN
from scripts.sp_e0_data import Records, csv_rows, digest, forward, save_json
from utils.sp_clustering import cluster


def majority(values):
    types, counts = np.unique(values, return_counts=True)
    return int(types[counts.argmax()])


def abcparts_scores(pred_instance, pred_type, gt_instance, gt_type):
    """Use HPNet's instance eligibility, sampling, and denominators."""
    eligible = [label for label, count in Counter(gt_instance).items()
                if label >= 0 and count > 100]
    indices = np.random.RandomState(1234).permutation(len(gt_instance))[:7000]
    if not eligible:
        return dict(sampled_points=len(indices), matched_patches=0,
                    hpnet_seg_iou=None, hpnet_type_iou=None)
    gt_lookup = {label: index for index, label in enumerate(eligible)}
    true = np.array([gt_lookup.get(label, -1) for label in gt_instance[indices]])
    pred = pred_instance[indices]
    # Preserve the ID ranges used by HPNet's one-hot matrices, including holes.
    valid = true >= 0
    if not valid.any():
        return dict(sampled_points=len(indices), matched_patches=0,
                    hpnet_seg_iou=None, hpnet_type_iou=None)
    pred_count, gt_count = int(pred.max()) + 1, int(true.max()) + 1
    intersection = np.bincount(pred[valid] * gt_count + true[valid],
                               minlength=pred_count * gt_count).reshape(pred_count, gt_count)
    # Background points still contribute to predicted cluster size.
    union = np.bincount(pred, minlength=pred_count)[:, None] + intersection.sum(0) - intersection
    iou = intersection / np.maximum(union, 1)
    pred_ids, gt_ids = linear_sum_assignment(iou, maximize=True)
    mapping = np.array([0, 1, 2, 3, 4, 5, 0, 0, 2, 0])
    pred_types = mapping[pred_type[indices]]
    gt_types = gt_type[indices].copy()
    known = gt_types >= 0
    gt_types[known] = mapping[gt_types[known]]
    votes = [majority(pred_types[pred == p]) == majority(gt_types[true == g])
             for p, g in zip(pred_ids, gt_ids)
             if (pred == p).any() and (true == g).any()]
    return dict(sampled_points=len(indices), matched_patches=len(votes),
                hpnet_seg_iou=float(iou[pred_ids, gt_ids].mean()),
                hpnet_type_iou=float(np.mean(votes)) if votes else None)


def checked_partitions(run, split, bandwidth):
    directory = "full_validation" if split == "val" else "held_out_test"
    with (run / directory / f"objects_{bandwidth}.csv").open() as stream:
        return {row["object_id"]: row["partition_sha256"] for row in csv.DictReader(stream)}


@torch.inference_mode()
def evaluate(run, split, output, exports_only=False):
    protocol = run / "protocol.yaml"
    cfg = yaml.safe_load(protocol.read_text())
    selection = json.loads((run / "selection.json").read_text())
    if selection["mode"] != "full":
        raise ValueError("Expected a selected full-run checkpoint")
    checkpoint_path = run / "best_checkpoint.pt"
    if digest(checkpoint_path) != selection["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the selected checkpoint")
    bw = selection["bandwidth"]
    partitions = checked_partitions(run, split, bw)
    manifest = run / "manifests" / f"{split}.txt"
    ids = manifest.read_text().splitlines()
    if len(ids) != len(set(ids)) or set(ids) != partitions.keys():
        raise ValueError("Archived evaluation IDs differ from the saved split")
    if version("scikit-learn") != cfg["sklearn_version"]:
        raise ValueError(f"Expected scikit-learn {cfg['sklearn_version']}")

    if exports_only:
        directory = "full_validation" if split == "val" else "held_out_test"
        exports = run / directory / f"predictions_{bw}"
        samples = []
        for path in sorted(exports.glob("*.npz")):
            with np.load(path) as sample:
                samples.append({key: sample[key] for key in
                                ("object_id", "point2sp", "orig_instance_gt", "orig_type_gt",
                                 "sp_pred_instance", "sp_pred_type")})
        if not samples:
            raise ValueError("No archived exports found")
    else:
        device = torch.device("cuda")
        torch.backends.cudnn.deterministic = True
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if (checkpoint["protocol_sha256"] != digest(protocol)
                or checkpoint["manifest_sha256"] != digest(run / "manifests/SHA256SUMS")
                or checkpoint["epoch"] != selection["epoch"] or checkpoint["bandwidth"] != bw):
            raise ValueError("Checkpoint metadata differs from saved protocol or selection")
        manifest_hashes = dict(reversed(line.split()) for line in
                               (run / "manifests/SHA256SUMS").read_text().splitlines())
        if digest(manifest) != manifest_hashes[manifest.name]:
            raise ValueError("Split manifest checksum differs")
        model = SuperpointDGCNN(cfg["k"]).to(device).eval()
        model.load_state_dict(checkpoint["model"])
        records = Records(cfg, split, ids)
        # Re-read validated samples without retaining the whole split in memory.
        samples = (records.read(i) for i in range(len(records)))

    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for sample in samples:
        oid = str(sample["object_id"])
        if exports_only:
            labels = sample["sp_pred_instance"]
            kinds = sample["sp_pred_type"]
        else:
            out = forward(model, sample, device)
            labels = cluster(out["embedding"][0].cpu().numpy(), bw)
            kinds = out["type_logits"][0].argmax(-1).cpu().numpy()
        partition = hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest()
        if partition != partitions[oid]:
            raise ValueError(f"{oid}: cluster partition differs from the published E0 run")
        membership = sample["point2sp"]
        rows.append(dict(object_id=oid, **abcparts_scores(
            labels[membership], kinds[membership], sample["orig_instance_gt"], sample["orig_type_gt"])))
        if len(rows) % 500 == 0:
            print(f"{cfg['experiment']} {split}: {len(rows)}/{len(ids)} verified", flush=True)

    csv_rows(output / "objects.csv", rows)
    summary = dict(experiment=cfg["experiment"], split=split, objects=len(rows),
                   exports_only=exports_only, epoch=selection["epoch"], bandwidth=bw,
                   checkpoint_sha256=selection["checkpoint_sha256"],
                   protocol_sha256=digest(protocol), split_sha256=digest(manifest),
                   matching_solver="scipy.optimize.linear_sum_assignment",
                   sampling_seed=1234, max_sampled_points=7000,
                   min_gt_patch_points=101, verified_partitions=len(rows))
    for metric in ("hpnet_seg_iou", "hpnet_type_iou"):
        values = [row[metric] for row in rows if row[metric] is not None]
        summary[metric] = float(np.mean(values)) if values else None
        summary[f"{metric}_objects"] = len(values)
    save_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exports-only", action="store_true", help="Score the fixed archived examples")
    args = parser.parse_args()
    evaluate(args.run, args.split, args.output, args.exports_only)
