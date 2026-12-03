"""Evaluate a frozen E0-01 checkpoint in original ABC point order."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.sp_dgcnn import SuperpointDGCNN
from scripts.sp_e0_data import CONFIG, Records, csv_rows, digest, forward, save_json, setup
from utils.sp_clustering import cluster
from utils.sp_losses import losses
from utils.sp_metrics import expand, score


def export(directory, sample, embeddings, labels, kinds, original_root):
    directory.mkdir(exist_ok=True, parents=True)
    oid = sample["object_id"]
    path = Path(original_root) / (oid + ".h5")
    with h5py.File(path) as f:
        xyz = f["points"][()]
    membership = sample["point2sp"]
    pred = expand(labels, membership)
    np.savez_compressed(directory / f"{oid}.npz", **sample, original_file=str(path),
                        embedding=embeddings, sp_pred_instance=labels, sp_pred_type=kinds,
                        point_pred_instance=pred, point_pred_type=expand(kinds, membership))
    fig = plt.figure(figsize=(10, 3.5))
    for index, (title, values) in enumerate([("Instance GT", sample["orig_instance_gt"]),
                                             ("Superpoints", membership), ("Prediction", pred)]):
        ax = fig.add_subplot(1, 3, index + 1, projection="3d")
        ax.scatter(*xyz.T, c=values % 20, cmap="tab20", s=1, vmin=0, vmax=19)
        ax.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), 1e-6))
        ax.set_title(title)
        ax.set_axis_off()
    fig.suptitle(oid)
    fig.savefig(directory / f"{oid}.png", dpi=120)
    plt.close(fig)


def summarize(rows, instances):
    evaluated = [r["miou"] for r in rows if r["miou"] is not None]
    known = sum(r["type_points"] for r in rows)
    per_type, recall = defaultdict(list), defaultdict(list)
    for r in instances:
        per_type[r["type_id"]].append(r["iou"])
        recall[r["support_bin"]].append(r["recalled"])
    return dict(objects=len(rows), empty_gt=len(rows)-len(evaluated),
                miou=float(np.mean(evaluated)) if evaluated else None,
                type_accuracy=sum(r["type_correct"] for r in rows)/known if known else None,
                mean_object_ceiling=float(np.mean([r["ceiling"] for r in rows])),
                mean_forward_s=float(np.mean([r["forward_s"] for r in rows])),
                mean_end_to_end_s=float(np.mean([r["end_to_end_s"] for r in rows])),
                peak_gpu_bytes=max(r["peak_gpu_bytes"] for r in rows),
                per_raw_type_iou={k: float(np.mean(v)) for k, v in per_type.items()},
                recall_by_intersecting_sps={k: dict(count=len(recall[k]),
                    recall=float(np.mean(recall[k])) if recall[k] else None) for k in ("1", "2", "3-5", ">5")})


def example_report(directory, ranked, instances, bw):
    """Link per-object errors to partition quality and to support of each GT instance."""
    by_object = defaultdict(list)
    for instance in instances:
        by_object[instance["object_id"]].append(instance)
    lines = ["# Full-point instance examples", "",
             "Instances supported by one superpoint count as recalled at matched IoU ≥ 0.5. "
             "Impure-point fraction includes all original points in mixed superpoints.", "",
             "| Group | Object | Nodes | mIoU | Impure points | Splits | Merges | One-SP GT recalled |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in ranked:
        one = [r for r in by_object[row["object_id"]] if r["intersecting_sps"] == 1]
        lines.append(f"| {row['group']} | {row['object_id']} | {row['nodes']} | {row['miou']:.3f} | "
                     f"{row['impure_points']:.1%} | {row['splits']} | {row['merges']} | "
                     f"{sum(r['recalled'] for r in one)}/{len(one)} |")
    (directory / f"examples_{bw}.md").write_text("\n".join(lines) + "\n")


def evaluation_report(directory, result):
    """Keep the split, frozen selection and scientific diagnostics together in the run."""
    bw = result["bandwidth"]
    def percent(value):
        return "n/a" if value is None else f"{value:.2%}"
    lines = [f"# E0-01 · {result['split']} evaluation", "",
             f"Epoch {result['epoch']} and bandwidth {bw} on {result['objects']:,} objects. "
             f"Objects with no evaluable instances: {result['empty_gt']}.", "",
             "| Full-point metric | Result |", "|---|---:|",
             f"| Mean object instance mIoU | {percent(result['miou'])} |",
             f"| Known-type point accuracy | {percent(result['type_accuracy'])} |",
             f"| Mean object partition accuracy ceiling | {percent(result['mean_object_ceiling'])} |",
             f"| Mean synchronized forward time | {1000*result['mean_forward_s']:.2f} ms |",
             f"| Mean read-through-scoring time | {1000*result['mean_end_to_end_s']:.2f} ms |",
             f"| Peak allocated GPU memory | {result['peak_gpu_bytes']/2**20:.1f} MiB |", "",
             "| Intersecting superpoints | GT instances | Recall at IoU ≥ 0.5 |",
             "|---|---:|---:|"]
    for group, stats in result["recall_by_intersecting_sps"].items():
        lines.append(f"| {group} | {stats['count']} | {percent(stats['recall'])} |")
    lines += ["", "| Raw primitive ID | Mean matched instance IoU |", "|---:|---:|"]
    for kind, value in sorted(result["per_raw_type_iou"].items()):
        lines.append(f"| {kind} | {percent(value)} |")
    lines += ["", f"[Ranked examples, impurity, splits and merges](examples_{bw}.md) · "
              f"[Cluster counts](clusters_{bw}.png) · [Fixed prediction exports](predictions_{bw}/) · "
              "[Type mapping and environment](provenance.json)"]
    (directory / "REPORT.md").write_text("\n".join(lines) + "\n")


@torch.inference_mode()
def evaluate(model, data, cfg, device, bandwidths, directory, debug=False):
    model.eval()
    directory.mkdir(parents=True, exist_ok=True)
    rows, details = defaultdict(list), defaultdict(list)
    for i in range(len(data)):
        start = perf_counter()
        sample = data[i]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        before = perf_counter()
        out = forward(model, sample, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        forward_s = perf_counter() - before
        embedding = out["embedding"][0].cpu().numpy()
        kinds = out["type_logits"][0].argmax(-1).cpu().numpy()
        base_s = perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        component = {k: float(v) for k, v in losses(out, sample, **cfg["loss"]).items()}
        valid = sample["sp_label_valid"]
        ids = sample["sp_instance_gt"][valid]
        groups = [embedding[valid][ids == val] for val in np.unique(ids)]
        means = np.array([group.mean(0) for group in groups])
        within = np.mean([np.linalg.norm(group-center, axis=1).mean() for group, center in zip(groups, means)]) if groups else None
        between = np.linalg.norm(means[:, None] - means, axis=-1)[np.triu_indices(len(means), 1)].mean() if len(means)>1 else None
        for bw in bandwidths:
            cluster_start = perf_counter()
            labels = cluster(embedding, bw)
            row, instances = score(sample, labels, kinds)
            end_s = base_s + perf_counter() - cluster_start
            oid = sample["object_id"]
            size = sample["sp_size"]
            row.update(object_id=oid, nodes=len(size), ceiling=float(sample["raw_hits"].sum()/size.sum()),
                       impure_points=float(size[sample["raw_hits"] < size].sum()/size.sum()),
                       forward_s=forward_s, end_to_end_s=end_s,
                       peak_gpu_bytes=peak,
                       partition_sha256=hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest(),
                       mean_within_distance=float(within) if within is not None else None,
                       mean_between_distance=float(between) if between is not None else None, **component)
            rows[bw].append(row)
            details[bw].extend(dict(object_id=oid, **r) for r in instances)
            if debug and i < 5:
                export(directory / f"predictions_{bw}", sample, embedding, labels, kinds, cfg["original_root"])
    summary = {}
    for bw in bandwidths:
        objects = rows[bw]
        summary[bw] = summarize(objects, details[bw])
        csv_rows(directory / f"objects_{bw}.csv", objects)
        if debug:
            csv_rows(directory / f"instances_{bw}.csv", details[bw])
            ranked = sorted((r for r in objects if r["miou"] is not None), key=lambda r: (r["miou"], r["object_id"]))
            groups = [("lowest", ranked[:5]), ("strong", ranked[-5:])] if len(ranked) >= 10 else [("sample", ranked)]
            examples = [dict(group=key, **r) for key, group in groups for r in group]
            csv_rows(directory / f"ranked_examples_{bw}.csv", examples)
            example_report(directory, examples, details[bw], bw)
            fig, ax = plt.subplots()
            ax.scatter([r["gt_instances"] for r in objects], [r["predicted_clusters"] for r in objects], s=6)
            ax.set(xlabel="Original GT instances", ylabel="Predicted clusters")
            fig.savefig(directory / f"clusters_{bw}.png")
            plt.close(fig)
    save_json(directory / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Defaults to the protocol saved alongside the checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["selection", "val", "test"], required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.backends.cudnn.deterministic = True
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    source = args.checkpoint.parent
    saved = source / "protocol.yaml"
    protocol = args.config or (saved if saved.is_file() else CONFIG)
    if checkpoint["protocol_sha256"] != digest(protocol):
        raise ValueError("checkpoint protocol checksum differs")
    cfg, ids = setup(protocol, args.output, "evaluate", device, source / "manifests")
    if ("manifest_sha256" in checkpoint
            and checkpoint["manifest_sha256"] != digest(args.output / "manifests/SHA256SUMS")):
        raise ValueError("checkpoint manifest checksum differs")
    selection = json.loads((source / "selection.json").read_text())
    if selection["checkpoint_sha256"] != digest(args.checkpoint):
        raise ValueError("checkpoint differs from completed selection")
    stage = cfg["stages"][checkpoint["mode"]]
    if args.split == "test" and checkpoint["mode"] != "full":
        raise ValueError("test requires the selected full-run checkpoint")
    split = args.split
    if split == "selection":
        name = stage["validation"]
        split = "train" if name in ("one", "ten") else "val"
        samples = ids[name][:stage.get("validation_limit")]
    else:
        samples = ids[split]
    model = SuperpointDGCNN(cfg["k"]).to(device)
    model.load_state_dict(checkpoint["model"])
    data = Records(cfg, split, samples)
    bw = checkpoint["bandwidth"]
    metrics = evaluate(model, data, cfg, device, [bw], args.output, debug=True)[bw]
    if args.split == "selection" and abs(metrics["miou"] - selection["miou"]) > 1e-8:
        raise RuntimeError("selection mIoU reproduction exceeded tolerance 1e-8")
    if args.split == "selection":
        def partitions(directory):
            with (directory / f"objects_{bw}.csv").open() as stream:
                return {r["object_id"]: r["partition_sha256"] for r in csv.DictReader(stream)}
        if partitions(args.output) != partitions(source / f"epoch_{checkpoint['epoch']}"):
            raise RuntimeError("selected checkpoint produced a different partition on replay")
    result = dict(checkpoint=str(args.checkpoint.resolve()), split=args.split, bandwidth=bw,
                  epoch=checkpoint["epoch"], **metrics)
    save_json(args.output / "evaluation.json", result)
    evaluation_report(args.output, result)
    print(args.split, metrics, flush=True)


if __name__ == "__main__":
    main()
