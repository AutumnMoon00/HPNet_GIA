"""Replay or score a selected E1-06 checkpoint using the shared E1 evaluator."""
import argparse
import csv
import math
from pathlib import Path

import torch

from dataloader.SuperpointABCDataset import PARAM_SLICES
from experiments.e1.data import Records
from experiments.e1.evaluate import evaluate, evaluation_report
from experiments.e1_06.protocol import load_selected, setup
from models.sp_geom_early_fusion import EarlyGeometryDGCNN
from scripts.sp_e0_data import csv_rows, save_json
from utils.sp_losses import supervision


def partition_rows(path):
    with path.open() as stream:
        return [(row["object_id"], row["partition_sha256"]) for row in csv.DictReader(stream)]


def parameter_support(records):
    support = {kind: [0, 0] for kind in PARAM_SLICES}
    for i in range(len(records)):
        sample = records[i]
        _, _, analytic = supervision(sample)
        for kind, counts in support.items():
            valid = analytic & (sample["sp_type_gt"] == kind)
            counts[0] += int(valid.sum())
            counts[1] += int(sample["sp_size"][valid].sum())
    return [dict(type_id=kind, valid_superpoints=nodes, represented_points=points)
            for kind, (nodes, points) in support.items()]


def score_checkpoint(path, split, output, device, parent_bandwidth=False):
    if parent_bandwidth and split != "val":
        raise ValueError("fixed parent bandwidth requires full validation")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    run = path.parent
    cfg, ids = setup(run / "protocol.yaml", output, "evaluate", device, run / "manifests")
    checkpoint, selection = load_selected(run, cfg, device, path)
    if split == "test" and selection["mode"] != "full":
        raise ValueError("test requires a full-run selection")

    record_split, object_ids = split, ids.get(split)
    if split == "selection":
        stage = cfg["stages"][selection["mode"]]
        manifest = stage["validation"]
        record_split = "train" if manifest in ("one", "ten") else "val"
        object_ids = ids[manifest][:stage.get("validation_limit")]
    model = EarlyGeometryDGCNN(cfg["k"]).to(device)
    model.load_state_dict(checkpoint["model"])
    records = Records(cfg, record_split, object_ids)
    bandwidth = cfg["parent_bandwidth"] if parent_bandwidth else selection["bandwidth"]
    metrics = evaluate(model, records, cfg, device, [bandwidth], output, debug=True)[bandwidth]
    filename = f"objects_{bandwidth}.csv"
    actual = partition_rows(output / filename)
    if [object_id for object_id, _ in actual] != object_ids:
        raise RuntimeError("evaluation object coverage differs from the frozen manifest")
    if split == "selection":
        selected_epoch = run / f"epoch_{selection['epoch']}"
        if not math.isclose(metrics["miou"], selection["miou"], abs_tol=1e-8, rel_tol=0):
            raise RuntimeError("selection mIoU replay exceeded tolerance 1e-8")
        if actual != partition_rows(selected_epoch / filename):
            raise RuntimeError("selected checkpoint produced different partition hashes")
    else:
        csv_rows(output / "parameter_support.csv", parameter_support(records))
    result = dict(experiment=cfg["experiment"], node_weighting=cfg["loss"]["node_weighting"],
                  checkpoint=str(path.resolve()), split=split, bandwidth=bandwidth,
                  epoch=selection["epoch"], **metrics)
    save_json(output / "evaluation.json", result)
    evaluation_report(output, result)
    print(split, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("selection", "val", "test"), required=True)
    parser.add_argument("--parent-bandwidth", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    score_checkpoint(args.checkpoint, args.split, args.output, torch.device(args.device), args.parent_bandwidth)
