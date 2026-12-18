"""Build, replay and audit checked E2 prediction caches from a locked parent."""
import argparse
import csv
import json
import os
import resource
import shutil
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.e1_07.data import Records
from scripts.audit_sp_e2_geometry import GeometryAudit, evaluate_targets, quantiles
from scripts.e2_00_handoff import collect
from scripts.sp_e0_data import csv_rows, save_json
from scripts.sp_e2_data import (REFERENCE, SETTINGS, calibration_ids, config, load_parent, object_record,
                                predict, read_ids, state_digest, table)
from utils.sp_clustering import cluster
from utils.sp_e2_prediction_cache import WIDTHS, publish, read
from utils.sp_feature_cache import arrays_sha, encoded, file_sha, sha
from utils.sp_primitive_geometry import POLICY
from utils.sp_metrics import score


def verify_partition(parent, sample, arrays, expected, expected_instances, bw):
    labels = cluster(arrays["embedding"],bw)
    metric, instances = score(sample,labels,arrays["pred_type_raw"])
    digest = sha(labels.astype("<i8").tobytes())
    if digest != expected["partition_sha256"]:
        raise ValueError(f"{sample['object_id']}: partition differs")
    for key in ("miou","type_points","type_correct","gt_instances","splits","merges","predicted_clusters"):
        if metric[key] != float(expected[key]):
            raise ValueError(f"{sample['object_id']}: {key} differs")
    if len(instances) != len(expected_instances):
        raise ValueError("GT instance coverage differs")
    for row, saved in zip(instances, expected_instances):
        if any(str(value)!=saved[key] for key,value in row.items()):
            raise ValueError(f"{sample['object_id']}: GT instance {row['gt_id']} differs")
    prediction = parent/"full_validation"/f"predictions_{bw}"/(sample["object_id"]+".npz")
    if prediction.exists():
        with np.load(prediction) as saved:
            np.testing.assert_array_equal(arrays["pred_type_raw"][sample["point2sp"]],saved["point_pred_type"])
            np.testing.assert_allclose(arrays["embedding"],saved["embedding"],atol=1e-6,rtol=1e-6)
    return dict(object_id=sample["object_id"],partition_sha256=digest,**metric), instances


def run(args):
    settings = config(SETTINGS)
    lock = json.loads(args.reference.read_text())
    for path, digest in lock["assets"].items():
        if file_sha(path)!=digest:
            raise ValueError(f"reference asset differs: {path}")
    for path,digest in lock["source_sha256"].items():
        if not Path(path).exists() or file_sha(path)!=digest:
            raise ValueError(f"reference source differs: {path}")
    device = torch.device("cuda")
    parent,cfg,selection,model = load_parent(device)
    if str(parent)!=lock["parent"] or cfg["experiment"]!=lock["experiment"] or selection!=lock["selection"]:
        raise ValueError("reference mismatch")
    before = state_digest(model)
    if "L40S" not in torch.cuda.get_device_name(device):
        raise ValueError("reference parity requires L40S")
    train = read_ids(parent/"manifests/train.txt")
    val = read_ids(parent/"manifests/val.txt")
    calibration = calibration_ids(train,settings)
    split = args.split
    ids = calibration if split=="train" else val
    selection_ids = read_ids(parent/"manifests/validation_subset.txt")
    if args.stage in ("replay","smoke"):
        if split!="val":
            raise ValueError("validation fixture required")
        ids = selection_ids if args.stage=="replay" else selection_ids[:settings["smoke_objects"]]
    if args.ids and read_ids(args.ids)!=ids:
        raise ValueError("ID file differs from frozen stage")
    tag = f"{args.stage}-{os.environ.get('SLURM_JOB_ID','local')}-{uuid.uuid4().hex[:8]}"
    output = Path("results/e2")/settings["experiment"]/cfg["experiment"]/"seed_42"/tag
    output.mkdir(parents=True,exist_ok=False)
    print(output,flush=True)
    (output/"selected_ids.txt").write_text("\n".join(ids)+"\n")
    (output/"calibration_ids.txt").write_text("\n".join(calibration)+"\n")
    shutil.copytree(parent/"manifests",output/"manifests")
    for p in (SETTINGS,REFERENCE,Path("configs/e2/selection_protocol.yaml")):
        shutil.copy2(p,output/p.name)
    source_files = [Path(p) for p in ("scripts/sp_e2_data.py","utils/sp_e2_prediction_cache.py")]
    producer = dict(reference=file_sha(args.reference),checkpoint=selection["checkpoint_sha256"],
                    inference_source={str(p):file_sha(p) for p in source_files},
                    input_schema=cfg["schema_sha256"],mask=cfg["mask"],scaler=cfg["composite_sha256"],
                    torch=str(torch.__version__),gpu=torch.cuda.get_device_name(device))
    namespace = Path(settings["cache_root"])/sha(encoded(producer))/split
    index = {}
    previous = args.cache_run or args.resume
    if previous:
        filename = "prediction_manifest.csv" if args.cache_run else "progress.csv"
        rows = table(previous/filename)
        index = {r["object_id"]:r for r in rows}
        if (len(index)!=len(rows) or not set(index)<=set(ids) or
            read_ids(previous/"selected_ids.txt")!=ids or args.cache_run and list(index)!=ids):
            raise ValueError("invalid input inventory")
    if args.stage=="audit" and not args.cache_run:
        # Locate an unambiguous complete cache inventory for these exact IDs.
        candidates = [p.parent for p in output.parent.glob("cache-*/prediction_manifest.csv")
                      if read_ids(p.parent/"selected_ids.txt")==ids]
        if len(candidates)!=1:
            raise ValueError("supply --cache-run for a completed inventory")
        args.cache_run=candidates[0]
        rows=table(args.cache_run/"prediction_manifest.csv")
        index={r["object_id"]:r for r in rows}
        if list(index)!=ids or len(rows)!=len(ids):
            raise ValueError("invalid cache inventory")
    audit = GeometryAudit(settings)
    records = Records(cfg,split,ids)
    bw = selection["bandwidth"]
    archived = {r["object_id"]:r for r in table(parent/"full_validation"/f"objects_{bw}.csv")}
    saved_instances=defaultdict(list)
    if split=="val" and args.stage!="cache":
        wanted=set(ids)
        for r in table(parent/"full_validation"/f"instances_{bw}.csv"):
            if r["object_id"] in wanted:
                saved_instances[r["object_id"]].append(r)
    instance_rows=[]
    times, metrics, diagnostics, targets = [], [], [], []
    save_json(output/"provenance.json",dict(producer=producer,command=sys.argv,stage=args.stage,
            source={p:file_sha(p) for p in ("scripts/cache_sp_e2_predictions.py","scripts/audit_sp_e2_geometry.py",
                "utils/sp_primitive_geometry.py","run_e2.sh")},split=split))
    save_json(output/"prediction_schema.json",dict(format="pred_v1",native_dtype="float32",widths=WIDTHS,
                derived_int64=["pred_type_raw","pred_type_geom"]))
    fields = ["object_id","split","path","file_sha256","payload_sha256","mapping_sha256","geometry_sha256","N","M","bytes","reused"]
    oid = None
    warmed = False
    try:
        with (output/"progress.csv").open("x") as stream:
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            for i,oid in enumerate(ids):
                start=time.perf_counter()
                inputs,members,identity,sample=object_record(records,i,producer)
                loaded=time.perf_counter()
                path=namespace/(oid+".h5")
                prior=index.get(oid)
                if prior and Path(prior["path"])!=path:
                    raise ValueError("manifest path differs")
                reused=path.exists()
                online=None
                seconds=0.
                torch.cuda.reset_peak_memory_stats(device)
                if args.stage in ("replay","smoke") or not reused and args.stage!="audit":
                    if not warmed:
                        predict(model, inputs, device)
                        torch.cuda.synchronize()
                        warmed = True
                    torch.cuda.synchronize()
                    tick=time.perf_counter()
                    online=predict(model,inputs,device)
                    torch.cuda.synchronize()
                    seconds=time.perf_counter()-tick
                    if not reused and not prior:
                        publish(path,identity,online)
                arrays=read(path,identity,prior["file_sha256"] if prior else None)
                checksum=arrays_sha(arrays)
                if prior and checksum!=prior["payload_sha256"] or online is not None and checksum!=arrays_sha(online):
                    raise ValueError("cached output differs")
                checked=time.perf_counter()
                decoded_at=clustered_at=checked
                if args.stage!="cache":
                    audit.add(oid,members,arrays,output)
                    decoded_at=time.perf_counter()
                    if split=="val":
                        metric,instances=verify_partition(parent,sample,arrays,archived[oid],saved_instances[oid],bw)
                        metrics.append(metric)
                        instance_rows.extend(dict(object_id=oid,**row) for row in instances)
                        clustered_at=time.perf_counter()
                        targets.extend(evaluate_targets(members,sample,arrays))
                        for kind in range(10):
                            mask=sample["orig_type_gt"]==kind
                            diagnostics.append(dict(object_id=oid,raw_gt_type=kind,points=int(mask.sum()),
                                correct=int((arrays["pred_type_raw"][members["point2sp"]][mask]==kind).sum())))
                writer.writerow(dict(object_id=oid,split=split,path=path,file_sha256=file_sha(path),
                    payload_sha256=checksum,mapping_sha256=identity["mapping_sha256"],geometry_sha256=identity["geometry_sha256"],
                    N=identity["points"],M=identity["nodes"],bytes=path.stat().st_size,reused=reused))
                stream.flush()
                times.append(dict(object_id=oid,source_s=loaded-start,forward_s=seconds,
                    cache_s=checked-loaded-seconds,decode_and_residual_s=decoded_at-checked,
                    cluster_expand_score_s=max(0,clustered_at-decoded_at),audit_s=time.perf_counter()-checked,
                    total_s=time.perf_counter()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated()))
    except Exception as exc:
        csv_rows(output/"failed_records.csv",[dict(object_id=oid,error=str(exc))])
        raise
    after=state_digest(model)
    if after!=before:
        raise ValueError("model state changed")
    save_json(output/"frozen_state.json",dict(before=before,after=after))
    csv_rows(output/"timings.csv",times)
    if args.stage!="cache":
        audit.finish(output,split,ids,calibration)
    if diagnostics:
        (output/"evaluation").mkdir()
        csv_rows(output/"evaluation/raw_type_correctness.csv",diagnostics)
        csv_rows(output/"evaluation/target_surface_residuals.csv",targets)
    if metrics:
        csv_rows(output/"replay.csv",metrics)
        csv_rows(output/"instances.csv",instance_rows)
    save_json(output/"cache_parity.json",dict(online_roundtrip_objects=sum(t["forward_s"]>0 for t in times),
              verified_partitions=len(metrics)))
    summary=dict(split=split,objects=len(ids),cache_namespace=str(namespace),
        mean_miou=float(np.mean([r["miou"] for r in metrics])) if metrics else None,
        max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        total_s=sum(t["total_s"] for t in times),per_object_s=quantiles([t["total_s"] for t in times]),
        peak_gpu_bytes=max(t["peak_gpu_bytes"] for t in times),
        cache_bytes=sum(int(r["bytes"]) for r in table(output/"progress.csv")),
        forward_warmup="one extra first-object forward included only in total time" if warmed else None)
    if metrics:
        summary["raw_type_accuracy"]=sum(r["type_correct"] for r in metrics)/sum(r["type_points"] for r in metrics)
        if ids==val:
            expected=json.loads((parent/"full_validation/evaluation.json").read_text())
            for key,archived_key in (("raw_type_accuracy","type_accuracy"),("mean_miou","miou")):
                if abs(summary[key]-expected[archived_key])>1e-8:
                    raise ValueError(f"full validation {key} mismatch")
    if audit.coverage:
        summary["coverage"]={k:sum(r[k] for r in audit.coverage) for k in (
            "M","N","valid_nodes","valid_points","all_spline","all_invalid","low_coverage")}
    save_json(output/"resolved_config.json",dict(settings=settings, reference=file_sha(args.reference),
              decoder=POLICY, bandwidth=bw, parent_protocol=cfg,
              selected_ids_sha256=file_sha(output/"selected_ids.txt"), selection_protocol_sha256=file_sha(output/"selection_protocol.yaml")))
    save_json(output/"summary.json",summary)
    (output/"AUDIT.md").write_text(f"# E2-00 {args.stage}\n\nVerified {len(ids)} ordered {split} records and {len(metrics)} archived partitions. See summary.json, timings.csv and prediction_manifest.csv.\n")
    shutil.copyfile(output/"progress.csv",output/"prediction_manifest.csv")
    if args.stage=="audit" and split=="val" and ids==val:
        handoff=collect(output,args.reference)
        save_json(output/"E2_00_HANDOFF.json",handoff)
        receipt=Path("results/e2")/f"E2_00_HANDOFF-{tag}.json"
        os.link(output/"E2_00_HANDOFF.json",receipt)
        coverage=handoff["coverage"]
        (output/"AUDIT.md").write_text(
            "# E2-00 full validation audit\n\n"
            f"The frozen {lock['experiment']} predictions reproduced all {len(ids):,} archived partitions "
            f"and {len(instance_rows):,} matched instance records. Validation mIoU was "
            f"{summary['mean_miou']:.6%} and known-type point accuracy was {summary['raw_type_accuracy']:.6%}.\n\n"
            f"The decoder accepted {coverage['valid_nodes']:,} of {coverage['M']:,} nodes, representing "
            f"{coverage['valid_points']:,} of {coverage['N']:,} original points. "
            f"{coverage['low_coverage']:,} objects had less than 25% valid point coverage. "
            f"The training calibration used {len(calibration)} objects and produced s0 = {handoff['s0']:.9g} ABC units.\n\n"
            "The handoff binds the reference, training and validation inventories, decoder, calibration "
            "and selection protocol to their SHA256 digests. [Verified handoff](E2_00_HANDOFF.json) · "
            "[Candidate reasons](candidate_validity.csv) · [Timings](timings.csv)\n")
        print(f"Verified E2-00 handoff: {receipt}",flush=True)
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["replay","smoke","cache","audit"])
    parser.add_argument("--split",choices=["val","train"],default="val")
    parser.add_argument("--ids",type=Path)
    parser.add_argument("--reference",type=Path,default=config(REFERENCE)["reference_lock"])
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--cache-run",type=Path)
    parser.add_argument("--experiment",choices=["E2-00"],default="E2-00")
    run(parser.parse_args())
