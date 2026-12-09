"""Compare frozen full-run predictions on identical objects and GT instances."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from experiments.e0_02.compare import matched_labels, pair, read_json
from experiments.e1 import data
from experiments.e1.protocol import GROUPS, INVENTORY, LOCK, SCALER, contract
from models.sp_dgcnn import SuperpointDGCNN
from models.sp_geom_fusion import GeometryDGCNN
from scripts import sp_e0_data
from scripts.sp_e0_data import csv_rows, digest
from utils.sp_clustering import cluster
from utils.sp_feature_cache import encoded, sha
from utils.sp_geometric_features import SCHEMA


@torch.inference_mode()
def examples(dest, split, rows, runs, configs, selections, device):
    ids = [row[0]["object_id"] for row in rows]
    predictions = [{} for _ in ids]
    for j,(run,cfg,sel) in enumerate(zip(runs,configs,selections)):
        geometry = "architecture" in cfg
        adapter = data if geometry else sp_e0_data
        model = (GeometryDGCNN if geometry else SuperpointDGCNN)(cfg["k"]).to(device).eval()
        path = run/"best_checkpoint.pt"
        if digest(path) != sel["checkpoint_sha256"]:
            raise ValueError(f"{run}: selection checksum mismatch")
        ckpt = torch.load(path, map_location=device, weights_only=True)
        if (any(ckpt[key] != sel[key] for key in ("mode", "epoch", "bandwidth"))
                or ckpt["protocol_sha256"] != digest(run/"protocol.yaml")
                or ckpt["manifest_sha256"] != digest(run/"manifests/SHA256SUMS")):
            raise ValueError(f"{run}: selected checkpoint metadata mismatch")
        if geometry and ckpt["contract"] != contract(cfg):
            raise ValueError(f"{run}: geometry checkpoint mismatch")
        model.load_state_dict(ckpt["model"])
        records = adapter.Records(cfg, split, ids)
        for i,oid in enumerate(ids):
            sample = records[i]
            out = adapter.forward(model,sample,device)
            labels = cluster(out["embedding"][0].cpu().numpy(),sel["bandwidth"])
            if hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest() != rows[i][j]["partition_sha256"]:
                raise ValueError(f"{oid}: exported partition differs from scored run")
            p = predictions[i]
            mapping = sample["point2sp"]
            if j == 0:
                with h5py.File(Path(cfg["original_root"])/(oid+".h5")) as stream:
                    p["points"] = stream["points"][()]
                p.update(point2sp=mapping, gt_instance=sample["orig_instance_gt"],gt_type=sample["orig_type_gt"])
            p[cfg["experiment"]+"_instance"] = matched_labels(p["gt_instance"],labels[mapping])
            p[cfg["experiment"]+"_type"] = out["type_logits"][0].argmax(-1).cpu().numpy()[mapping]
    for oid,p in zip(ids,predictions):
        np.savez_compressed(dest/f"{oid}.npz",**p)


def comparison_protocol(reference, candidate, lock):
    pca, all_geom, control = "e1_01_pca_late", "e1_04_allgeom_late", "e1_05_fusion_control"
    parent = lock["protocol"]["experiment"]
    allowed = {pca: (parent, control), all_geom: (parent, control, pca)}
    if reference["experiment"] not in allowed.get(candidate["experiment"], ()):
        raise ValueError("unsupported candidate and reference")
    for cfg in (candidate, reference):
        name = cfg["experiment"]
        if name == parent:
            if cfg != lock["protocol"]:
                raise ValueError("frozen E0 protocol differs")
            continue
        group = GROUPS[name]
        expected = dict(lock["protocol"], experiment=name, group=group, mask=SCHEMA["masks"][group],
                        architecture="late_residual_9_32_256_v1", schema_sha256=sha(encoded(SCHEMA)),
                        scaler_sha256=SCALER, inventory_sha256=INVENTORY, lock_sha256=LOCK,
                        parent_bandwidth=lock["selection"]["bandwidth"],
                        reference_lock=candidate["reference_lock"], audit=candidate["audit"])
        if cfg != expected:
            raise ValueError(f"{name}: protocol differs from frozen settings")


def compare(run, reference, split, output, device):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    runs = [reference, run]
    configs = [yaml.safe_load((r/"protocol.yaml").read_text()) for r in runs]
    a,b = configs
    lock_path = Path(b["reference_lock"])
    if digest(lock_path) != LOCK:
        raise ValueError("E0 reference lock differs")
    lock = read_json(lock_path)
    comparison_protocol(a, b, lock)
    column = "pca" if b["group"] == "P" else b["experiment"]
    selections = [read_json(r/"selection.json") for r in runs]
    if any(s["mode"] != "full" for s in selections):
        raise ValueError("full-budget comparison required")
    if a["experiment"] == lock["protocol"]["experiment"] and (
            selections[0] != lock["selection"] or digest(reference/"protocol.yaml") != lock["protocol_sha256"]):
        raise ValueError("expected the frozen E0-02 selection")
    subdir = "full_validation" if split=="val" else "held_out_test"
    dirs = [r/subdir for r in runs]
    for r,d,s,cfg in zip(runs,dirs,selections,configs):
        scored = read_json(d/"evaluation.json")
        if digest(d/"protocol.yaml") != digest(r/"protocol.yaml"):
            raise ValueError(f"{d}: scored protocol differs from selected run")
        if (scored["experiment"], scored["epoch"], scored["bandwidth"], scored["split"], scored["objects"]) != (
                cfg["experiment"], s["epoch"], s["bandwidth"], split, cfg["split_counts"][split]):
            raise ValueError(f"{d}: invalid scored selection")
        for manifest, expected in lock["manifest_sha256"].items():
            if digest(r/"manifests"/manifest) != expected:
                raise ValueError(f"{r}: split identity mismatch for {manifest}")
    objects = pair(*dirs,selections,"objects",["object_id"],["gt_instances","type_points","ceiling","nodes","impure_points","largest_node_share"])
    instances = pair(*dirs,selections,"instances",["object_id","gt_id"],["type_id","support_bin","intersecting_sps"])
    if {r["object_id"] for r,_ in objects} != set((run/"manifests"/(split+".txt")).read_text().splitlines()):
        raise ValueError("incomplete scored split")
    counts = Counter(x["object_id"] for x,_ in instances)
    expected_counts = Counter({x["object_id"]: int(x["gt_instances"]) for x,_ in objects})
    if counts != expected_counts:
        raise ValueError("GT counts differ from paired instance records")
    output.mkdir(parents=True,exist_ok=False)
    threshold = read_json(Path(lock["parent"])/"largest_node_share.json")["threshold"]
    paired = [dict(object_id=x["object_id"], nodes=int(x["nodes"]), impurity=float(x["impure_points"]),
                   high_share=float(x["largest_node_share"])>=threshold, reference=float(x["miou"]),
                   **{column: float(y["miou"])}, delta_pp=100*(float(y["miou"])-float(x["miou"])))
              for x,y in objects if x["miou"] and y["miou"]]
    csv_rows(output/"paired_objects.csv",paired)
    stats=[]
    def metric(name, n, values, factor=1):
        stats.append(dict(metric=name,count=n,reference=values[0],**{column:values[1]},delta=factor*(values[1]-values[0])))
    metric("matched_miou_delta_pp",len(paired),[np.mean([r[k] for r in paired]) for k in ("reference",column)],100)
    for high in (True,False):
        subset=[r for r in paired if r["high_share"]==high]
        if subset:
            metric(f"largest_share_high_{high}_miou_delta_pp",len(subset),
                   [np.mean([r[k] for r in subset]) for k in ("reference",column)],100)
    denom=sum(int(x["type_points"]) for x,_ in objects)
    metric("known_type_accuracy_delta_pp",denom,[sum(int(r[j]["type_correct"]) for r in objects)/denom for j in (0,1)],100)
    for field,key in (("type_id","iou"),("support_bin","recalled")):
        for value in sorted({x[field] for x,_ in instances}):
            group=[r for r in instances if r[0][field]==value]
            metric(f"{field}_{value}_{key}_delta_pp",len(group),[np.mean([float(r[j][key]) for r in group]) for j in (0,1)],100)
    for key in ("splits","merges","predicted_clusters","pull","push","type_loss","param_loss","forward_s","end_to_end_s","peak_gpu_bytes"):
        reduce=max if key=="peak_gpu_bytes" else np.mean
        metric(key,len(objects),[reduce([float(r[j][key]) for r in objects]) for j in (0,1)])
    csv_rows(output/"metrics.csv",stats)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    delta=[r["delta_pp"] for r in paired]
    axes[0].hist(delta,bins=40)
    axes[0].set(xlabel="Paired mIoU change (pp)",ylabel="Objects")
    for ax,key in zip(axes[1:],("impurity","nodes")):
        ax.scatter([r[key] for r in paired],delta,s=3)
        ax.set(xlabel=key,ylabel="Paired mIoU change (pp)")
    fig.savefig(output/"paired_changes.png")
    plt.close(fig)
    for prefix in ("type_id","support_bin"):
        group=[r for r in stats if r["metric"].startswith(prefix)]
        fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
        ax.bar([r["metric"].removeprefix(prefix+"_").split("_")[0] for r in group],[r["delta"] for r in group])
        ax.set(xlabel=prefix,ylabel="Change (percentage points)")
        fig.savefig(output/f"{prefix}.png")
        plt.close(fig)
    ranked=sorted(paired,key=lambda r:r["delta_pp"])
    selected={r["object_id"] for r in [*paired[:3],ranked[0],ranked[-1]]}
    examples(output,split,[r for r in objects if r[0]["object_id"] in selected],runs,configs,selections,device)
    (output/"REPORT.md").write_text(f"# {b['experiment']} vs {a['experiment']}\n\nSeed 42, {split}, "
        f"{len(paired)} scored objects. Matched mIoU changed by {stats[0]['delta']:+.3f} percentage points. "
        f"Largest-node-share threshold {threshold:.6f}. See metrics.csv for type, support, loss and timing results.\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run","reference","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--split",choices=("val","test"),default="val")
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    compare(args.run,args.reference,args.split,args.output,torch.device(args.device))
