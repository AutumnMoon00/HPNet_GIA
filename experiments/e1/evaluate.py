"""Evaluate a frozen E1 superpoint checkpoint in original ABC point order."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from models.sp_geom_fusion import GeometryDGCNN
from scripts.sp_e0_data import csv_rows, digest, save_json
from experiments.e1.data import Records, forward
from utils.sp_clustering import cluster
from experiments.e1.protocol import setup, contract
from experiments.e0_02.losses import losses
from scripts.evaluate_sp_e0 import example_report, export, summarize
from utils.sp_metrics import score


from experiments.e0_02.evaluate import evaluation_report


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
            row.update(object_id=oid, nodes=len(size), largest_node_share=float(size.max()/size.sum()), ceiling=float(sample["raw_hits"].sum()/size.sum()),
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
    parser.add_argument("--expect-experiment", help="Check launcher's variant against the checkpoint")
    parser.add_argument("--parent-bandwidth", action="store_true", help="Secondary validation diagnostic")
    args = parser.parse_args()
    if args.parent_bandwidth and args.split != "val":
        parser.error("--parent-bandwidth requires val")
    device = torch.device(args.device)
    torch.backends.cudnn.deterministic = True
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    source = args.checkpoint.parent
    saved = source / "protocol.yaml"
    protocol = args.config or saved
    if checkpoint["protocol_sha256"] != digest(protocol):
        raise ValueError("checkpoint protocol checksum differs")
    cfg, ids = setup(protocol, args.output, "evaluate", device, source / "manifests")
    if checkpoint["manifest_sha256"] != digest(args.output / "manifests/SHA256SUMS"):
        raise ValueError("checkpoint manifest checksum differs")
    if checkpoint["contract"] != contract(cfg):
        raise ValueError("E1 checkpoint identity mismatch")
    if args.expect_experiment and args.expect_experiment != cfg["experiment"]:
        raise ValueError("checkpoint belongs to a different experiment")
    selection = json.loads((source / "selection.json").read_text())
    if selection["checkpoint_sha256"] != digest(args.checkpoint):
        raise ValueError("checkpoint differs from completed selection")
    if any(checkpoint[k] != selection[k] for k in ("mode", "epoch", "bandwidth")):
        raise ValueError("selection metadata differs from checkpoint")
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
    model = GeometryDGCNN(cfg["k"]).to(device)
    model.load_state_dict(checkpoint["model"])
    data = Records(cfg, split, samples)
    bw = cfg["parent_bandwidth"] if args.parent_bandwidth else checkpoint["bandwidth"]
    metrics = evaluate(model, data, cfg, device, [bw], args.output, debug=True)[bw]
    if args.split == "selection" and abs(metrics["miou"] - selection["miou"]) > 1e-8:
        raise RuntimeError("selection mIoU reproduction exceeded tolerance 1e-8")
    if args.split == "selection":
        def partitions(directory):
            with (directory / f"objects_{bw}.csv").open() as stream:
                return {r["object_id"]: r["partition_sha256"] for r in csv.DictReader(stream)}
        if partitions(args.output) != partitions(source / f"epoch_{checkpoint['epoch']}"):
            raise RuntimeError("selected checkpoint produced a different partition on replay")
    result = dict(experiment=cfg["experiment"], node_weighting=cfg["loss"].get("node_weighting", "uniform"),
                  checkpoint=str(args.checkpoint.resolve()), split=args.split, bandwidth=bw,
                  epoch=checkpoint["epoch"], **metrics)
    save_json(args.output / "evaluation.json", result)
    evaluation_report(args.output, result)
    print(args.split, metrics, flush=True)


if __name__ == "__main__":
    main()
