"""Compare active, localoff and the frozen E1-04 on matched point-level evaluations."""
import argparse
from collections import Counter
import csv
import yaml
import hashlib
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.e0_02.compare import matched_labels, pair, read_json
from experiments.e1.data import Records as BaseRecords, forward
from experiments.e1_07.data import Records, inventory
from experiments.e1_07.protocol import ACTIVE, LOCALOFF, resolve, load_selected
from experiments.e1_06.protocol import (
    LATE_CHECKPOINT_SHA, LATE_RUN, late_protocol, load_selected as load_late, verify_manifests,
)
from models.sp_geom_multiscale_fusion import MultiscaleGeometryDGCNN
from models.sp_geom_fusion import GeometryDGCNN
from scripts.sp_e0_data import csv_rows, digest, save_json
from utils.sp_clustering import cluster


@torch.inference_mode()
def export_examples(output, split, examples, configurations, models, selections, device):
    ids = [reference["object_id"] for reference, _ in examples]
    records_by_model = [record_class(cfg)(cfg, split, ids) for cfg in configurations]
    for i, object_id in enumerate(ids):
        sample = records_by_model[1][i]
        mapping, gt = sample["point2sp"], sample["orig_instance_gt"]
        original = Path(configurations[1]["original_root"]) / f"{object_id}.h5"
        with h5py.File(original) as stream:
            points = stream["points"][()]
        payload = dict(points=points, point2sp=mapping, gt_instance=gt, gt_type=sample["orig_type_gt"])
        for model, records, selection, row, name in zip(
                models, records_by_model, selections, examples[i], ("reference", "candidate")):
            prediction = forward(model, records[i], device)
            labels = cluster(prediction["embedding"][0].cpu().numpy(), selection["bandwidth"])
            if hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest() != row["partition_sha256"]:
                raise ValueError(f"{object_id}: {name} example differs from its scored partition")
            payload[f"{name}_instance"] = labels[mapping]
            payload[f"{name}_matched_instance"] = matched_labels(gt, labels[mapping])
            payload[f"{name}_type"] = prediction["type_logits"][0].argmax(-1).cpu().numpy()[mapping]
        np.savez_compressed(output / f"{object_id}.npz", **payload)
        fig = plt.figure(figsize=(12, 4))
        for panel, (label, values) in enumerate((
                ("Ground truth", gt), (configurations[0]["experiment"], payload["reference_matched_instance"]),
                (configurations[1]["experiment"], payload["candidate_matched_instance"])), 1):
            axis = fig.add_subplot(1, 3, panel, projection="3d")
            colors = plt.get_cmap("tab20")(values % 20)
            colors[values < 0] = [.7, .7, .7, 1.]
            axis.scatter(*points.T, c=colors, s=1)
            axis.set_box_aspect(np.maximum(np.ptp(points, axis=0), 1e-6))
            axis.set_title(label, fontsize=9)
            axis.set_axis_off()
        fig.suptitle(f"{split} object {object_id}")
        fig.savefig(output / f"{object_id}.png")
        plt.close(fig)


def paired_results(run, reference, split, configurations, selections, lock, directories=None):
    manifests = Path("manifests")
    stage = "full_validation" if split == "val" else "held_out_test"
    directories = directories or [folder / stage for folder in (reference, run)]
    for folder, scored, cfg, selected in zip((reference, run), directories, configurations, selections):
        if selected["mode"] != "full":
            raise ValueError("paired reporting requires full-run selections")
        verify_manifests(folder / manifests, lock)
        verify_manifests(scored / manifests, lock)
        if digest(scored / "protocol.yaml") != digest(folder / "protocol.yaml"):
            raise ValueError(f"{scored}: scored protocol differs")
        evaluation = read_json(scored / "evaluation.json")
        if digest(Path(evaluation["checkpoint"])) != selected["checkpoint_sha256"]:
            raise ValueError(f"{scored}: evaluation checkpoint differs from the selected run")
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
                   high_share=float(a["largest_node_share"]) >= threshold, reference=float(a["miou"]),
                   candidate=float(b["miou"]), delta_pp=100 * (float(b["miou"]) - float(a["miou"])))
              for a, b in objects if a["miou"]]
    if not paired:
        raise ValueError("no evaluable paired objects")
    csv_rows(output / "paired_objects.csv", paired)
    csv_rows(output / "paired_instances.csv", [
        dict(object_id=a["object_id"], gt_id=a["gt_id"], type_id=a["type_id"],
             support_bin=a["support_bin"], intersecting_sps=a["intersecting_sps"],
             reference_iou=float(a["iou"]), candidate_iou=float(b["iou"]),
             delta_pp=100 * (float(b["iou"]) - float(a["iou"])),
             reference_recalled=int(a["recalled"]), candidate_recalled=int(b["recalled"]))
        for a, b in instances
    ])
    stats = []

    def metric(name, count, values, percentage=False):
        reference, candidate = values
        stats.append(dict(metric=name, count=count, reference=reference, candidate=candidate,
                          delta=(candidate - reference) * (100 if percentage else 1)))

    metric("matched_miou_delta_pp", len(paired), [np.mean([r[key] for r in paired]) for key in ("reference", "candidate")], True)
    known = sum(int(a["type_points"]) for a, _ in objects)
    if known:
        metric("known_type_accuracy_delta_pp", known,
               [sum(int(r[j]["type_correct"]) for r in objects) / known for j in (0, 1)], True)
    for high in (True, False):
        subset = [r for r in paired if r["high_share"] == high]
        if subset:
            metric(f"largest_share_high_{high}_miou_delta_pp", len(subset),
                   [np.mean([r[key] for r in subset]) for key in ("reference", "candidate")], True)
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



def record_class(cfg):
    return Records if cfg["experiment"] in (ACTIVE, LOCALOFF) else BaseRecords


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def validate_pair(cfgs):
    reference, candidate = cfgs
    if candidate["experiment"] not in (ACTIVE, LOCALOFF):
        raise ValueError("expected E1-07 candidate")
    if reference["experiment"] == LOCALOFF and candidate["experiment"] == ACTIVE:
        if dict(reference, experiment=ACTIVE, mask=candidate["mask"]) != candidate:
            raise ValueError("active and localoff protocols differ beyond identity and mask")
    else:
        if reference != late_protocol():
            raise ValueError("expected E1-04 or the matched localoff control")
        changed = {"experiment", "architecture", "mask", "schema_sha256"}
        if any(candidate.get(key) != value for key, value in reference.items() if key not in changed):
            raise ValueError("E1-07 differs from the E1-04 base protocol")


def grouped_report(output, objects, cfg, split):
    local = inventory(Path(cfg["local_audit"]), cfg["local_inventory_sha256"])
    groups = {}
    for a,b in objects:
        if not a["miou"]:
            continue
        r = local[split,a["object_id"]]
        nodes = int(r["nodes"])
        groups_for_object = {
            "node_count": str(np.searchsorted([25,100,250], nodes, side="left")),
            "impure_point_fraction": str(np.searchsorted([0,.1,.5], float(a["impure_points"]), side="left")),
            "local_support": "missing nodes" if int(r["missing8"])+int(r["missing24"]) else "all nodes valid",
            "scale_support": "some identical supports" if int(r["collapsed"]) else "distinct supports",
        }
        for field,value in groups_for_object.items():
            groups.setdefault((field,value), []).append([float(a["miou"]),float(b["miou"])])
    rows = []
    for (field, group), values in sorted(groups.items()):
        ref, cand = np.mean(values,axis=0)
        rows.append(dict(grouping=field, group=group, objects=len(values), reference=ref, candidate=cand, delta_pp=100*(cand-ref)))
    csv_rows(output/"grouped_miou.csv", rows)


def compare(run, reference, split, output, device, scored=None, reference_scored=None, expect_experiment=None):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg, lock = resolve(run/"protocol.yaml")
    if expect_experiment and cfg["experiment"] != expect_experiment:
        raise ValueError("candidate variant differs from launcher")
    historical = yaml.safe_load((reference/"protocol.yaml").read_text())["experiment"] == "e1_04_allgeom_late"
    ref = late_protocol(reference) if historical else resolve(reference/"protocol.yaml")[0]
    validate_pair((ref,cfg))
    if historical and read_json(reference/"selection.json")["checkpoint_sha256"] != LATE_CHECKPOINT_SHA:
        raise ValueError("historical checkpoint differs")
    folders, cfgs = (reference,run), (ref,cfg)
    loaded = [(load_late if historical else load_selected)(reference,ref,device), load_selected(run,cfg,device)]
    selections = [selection for _,selection in loaded]
    stage = "full_validation" if split=="val" else "held_out_test"
    dirs = (reference_scored or reference/stage, scored or run/stage)
    objects, instances = paired_results(run,reference,split,cfgs,selections,lock,dirs)
    if not historical and read_json(reference/"model.json")["initial_state_sha256"] != read_json(run/"model.json")["initial_state_sha256"]:
        raise ValueError("active and localoff initial model states differ")
    histories = [read_rows(f/"training.csv") for f in folders]
    for history, selection in zip(histories,selections):
        if not history or int(history[-1]["epoch"]) < selection["epoch"]:
            raise ValueError("incomplete training history")
        for epoch, row in enumerate(history,1):
            order = np.random.default_rng(cfg["seed"]+epoch).permutation(cfg["split_counts"]["train"])
            if int(row["epoch"]) != epoch or hashlib.sha256(order.astype("<i8").tobytes()).hexdigest() != row["order_sha256"]:
                raise ValueError("training order differs from frozen epoch order")
    models = [(GeometryDGCNN if historical else MultiscaleGeometryDGCNN)(cfg["k"]), MultiscaleGeometryDGCNN(cfg["k"])]
    for model,(ckpt,_) in zip(models,loaded):
        model.load_state_dict(ckpt["model"],strict=True)
        model.to(device).eval()
    output.mkdir(parents=True,exist_ok=False)
    threshold = read_json(Path(lock["parent"])/"largest_node_share.json")["threshold"]
    examples, delta = reports(output,objects,instances,threshold)
    grouped_report(output,objects,cfg,split)
    export_examples(output,split,examples,cfgs,models,selections,device)
    metrics = read_rows(output/"metrics.csv")
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax, prefix, label in zip(axes,("type_id_","support_bin_"),("Instance IoU change (pp)","Recall change (pp)")):
        subset = [r for r in metrics if r["metric"].startswith(prefix)]
        ax.bar([r["metric"][len(prefix):].split("_")[0] for r in subset], [float(r["delta"]) for r in subset])
        ax.set_ylabel(label)
    fig.savefig(output/"type_and_support.png")
    plt.close(fig)
    study = []
    for folder, directory, protocol, model, sel, history in zip(folders,dirs,cfgs,models,selections,histories):
        score = read_json(directory/"evaluation.json")
        item = dict(experiment=protocol["experiment"],epoch=sel["epoch"],bandwidth=sel["bandwidth"],
                    selection_miou=sel["miou"], split_miou=score["miou"], parameters=sum(p.numel() for p in model.parameters()),
                    selected_epoch_training=history[sel["epoch"]-1], curves=str(folder/"curves.png"),
                    read_benchmark=read_rows(folder/"read_benchmark.csv"))
        for label, src in (("train",folder),("evaluation",directory)):
            if (src/"parameter_support.csv").exists():
                item[label+"_parameter_support"] = read_rows(src/"parameter_support.csv")
        study.append(item)
    audit = Path(cfg["local_audit"])
    save_json(output/"study.json",dict(seed=42, split=split, runs=study, local_audit=read_json(audit/"summary.json"),
              feature_distributions=str(audit/"feature_distributions.csv"), validity=str(audit/"validity.csv")))
    ranked = sorted(read_rows(output/"paired_objects.csv"),key=lambda r:float(r["delta_pp"]))
    (output/"REPORT.md").write_text(
        f"# {cfg['experiment']} vs {ref['experiment']}\n\n"
        f"Seed 42, {split}, {len(objects):,} objects. Paired matched mIoU change {delta:+.3f} percentage points.\n\n"
        + "".join(f"- {r['experiment']} selected epoch {r['epoch']} at bandwidth {r['bandwidth']}. "
                  f"Selection {100*r['selection_miou']:.3f}%, {split} {100*r['split_miou']:.3f}%.\n" for r in study)
        + f"\nLargest gain {ranked[-1]['object_id']} ({float(ranked[-1]['delta_pp']):+.3f} pp). "
          f"Largest loss {ranked[0]['object_id']} ({float(ranked[0]['delta_pp']):+.3f} pp).\n\n"
          f"Largest-node-share threshold {threshold:.6f}. Node-count bins end at 25, 100 and 250. "
          "Impure-point fraction bins end at 0, 0.1 and 0.5. Local PCA summaries depend on sampling density "
          "and capped neighborhood support. See grouped_miou.csv and the audit validity table. "
          "E1-02 and E1-03 are tracked separately in EXPERIMENTS.md.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--reference",type=Path,default=LATE_RUN)
    parser.add_argument("--split",choices=("val","test"),default="val")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--scored",type=Path)
    parser.add_argument("--reference-scored",type=Path)
    parser.add_argument("--expect-experiment")
    parser.add_argument("--device",default="cuda")
    args = parser.parse_args()
    compare(args.run,args.reference,args.split,args.output,torch.device(args.device),
            args.scored,args.reference_scored,args.expect_experiment)
