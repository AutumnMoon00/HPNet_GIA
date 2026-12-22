"""Frozen E2 held-out evaluation. All validation entry points remain split-locked."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
import multiprocessing as mp
import os
from pathlib import Path
import platform
import resource
import subprocess
from time import perf_counter
import uuid
import json

import numpy as np
import torch

from experiments.e1_07.data import Records
from scripts.evaluate_sp_e2 import ObjectPostprocessor, verify_parent
from scripts.evaluate_sp_e2_members import member_processor, score_prediction
from scripts.evaluate_sp_e2_rms import rms_processor
from scripts.evaluate_sp_e2_geometry_only import geometry_features, predict_geometry
from scripts.evaluate_sp_e2_sampled import score_mode
from scripts.sp_e0_data import csv_rows, save_json
from scripts.sp_e2_data import object_record, load_parent, predict, state_digest
from scripts.sp_e2_validation import Trial, Validation, config, load_json, read_ids, table
from scripts.sweep_sp_e2 import paired, report_setting
from scripts.sweep_sp_e2_members import check_centroid
from scripts.sweep_sp_e2_sampled import checked_reference
from utils.sp_e2_prediction_cache import validate
from utils.sp_feature_cache import arrays_sha, encoded, file_sha, sha

RECEIPTS = {
    "E2-01": "e2_01_centroid_consistency/e1_07_allgeom_multiscale_late_localoff/seed_42/replay-7056-30e457c9/E2_01_HANDOFF.json",
    "E2-02": "e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/compare-7435-47a98e4a/E2_02_HANDOFF.json",
    "E2-03": "e2_03_member_rms_residual/e1_07_allgeom_multiscale_late_localoff/seed_42/compare-7438-8671158f/E2_03_HANDOFF.json",
    "E2-04": "e2_04_consistency_only/e1_07_allgeom_multiscale_late_localoff/seed_42/replay-7440-9048f8b7/E2_04_HANDOFF.json",
    "E2-06": "e2_06_member_sampled/e1_07_allgeom_multiscale_late_localoff/seed_42/replay-7490-4206f8e3/E2_06_HANDOFF.json",
}
DEPENDENCIES = ("numpy", "scipy", "scikit-learn", "h5py", "torch")
METHODS = ("parent", "E2-01", "E2-02", "E2-03", "E2-04", "E2-06-S8", "E2-06-S16", "E2-06-S32")


def verify_files(files):
    for name, digest in files.items():
        if file_sha(name) != digest:
            raise ValueError(f"Frozen file differs: {name}")


def verify_receipt(path):
    receipt = load_json(path)
    if receipt["status"] != "PASS":
        raise ValueError(f"Unverified receipt: {path}")
    for name, digest in receipt.get("artifacts", {}).items():
        verify_files({str(path.parent/name): digest})
    for key in ("selection", "replay", "evaluation"):
        if isinstance(receipt.get(key), dict):
            item = receipt[key]
            verify_files({item["path"]: item["sha256"]})
    return receipt


def freeze(output):
    bundle = Validation()
    sampling = config("configs/e2/e2_06_member_sampled.yaml")
    reference = checked_reference(bundle, sampling)
    centroid, _ = check_centroid(bundle, config("configs/e2/e2_02_member_mean_affinity.yaml"))
    paths = {name: Path("results/e2")/path for name,path in RECEIPTS.items()}
    receipts = {name: verify_receipt(path) for name,path in paths.items()}
    for name in ("E2-02", "E2-03", "E2-04", "E2-06"):
        binding = receipts[name]["binding"]
        if binding["handoff"] != file_sha(bundle.receipt) or binding["artifacts"] != bundle.artifacts:
            raise ValueError(f"{name}: incompatible validation input")
        verify_files(binding["sources"])
        for package, expected in binding["dependencies"].items():
            if version(package) != expected:
                raise ValueError(f"{name}: changed {package} version")
    mean = asdict(reference.trial)
    rms = receipts["E2-03"]["settings"]
    geometry = receipts["E2-04"]
    sampled = receipts["E2-06"]["summary"]
    if (sampled["settings"] != mean or sampled["sampling"] !=
            dict(version=sampling["sampling_version"],seed=sampling["sampling_seed"],caps=sampling["caps"])
            or geometry["geometry_sigma"] != mean["sigma"] or geometry["geometry_k"] != mean["k"]
            or geometry["fallback_bandwidth"] != bundle.bandwidth):
        raise ValueError("Method settings differ from frozen validation receipts")
    # Bind every prior selected configuration to its independent validation replay.
    for name in ("E2-03", "E2-04"):
        h = receipts[name]
        selection = load_json(h["selection"]["path"])
        if selection["binding"] != h["binding"]:
            raise ValueError(f"{name}: incompatible selection")
        if name == "E2-03":
            replay = load_json(h["replay"]["path"])
            if replay["status"] != "PASS" or replay["trial"] != rms or selection["trial"] != rms:
                raise ValueError("E2-03 frozen selection mismatch")
            verify_files({str(Path(replay["folder"])/key): value for key,value in replay["artifacts"].items()})
        elif selection["bandwidth"] != geometry["bandwidth"] or selection["settings"] != mean:
            raise ValueError("E2-04 frozen selection mismatch")
    evaluation = load_json(receipts["E2-06"]["evaluation"]["path"])
    if evaluation["status"] != "PASS" or evaluation["binding"] != receipts["E2-06"]["binding"]:
        raise ValueError("E2-06 evaluation binding mismatch")
    settings = {"parent": asdict(Trial(bundle.bandwidth)), "E2-01": asdict(centroid),
                "E2-02": mean, "E2-03": rms, "E2-04": {"geometry":mean,"bandwidth":geometry["bandwidth"],
                                                        "fallback_bandwidth":bundle.bandwidth}}
    for cap in sampling["caps"]:
        settings[f"E2-06-S{cap}"] = {"trial": mean, "cap":cap,
                                     "seed":sampling["sampling_seed"],"version":sampling["sampling_version"]}
    if tuple(settings) != METHODS:
        raise ValueError("Unexpected held-out roster")
    policy = sampling["numeric_policy"]
    manifest = bundle.parent/"manifests/test.txt"
    ids = read_ids(manifest)
    if len(ids) != 4111 or set(ids) & set(bundle.val_ids):
        raise ValueError("Unexpected test inventory")
    parent_test = bundle.parent/"held_out_test"
    archive = [parent_test/"evaluation.json", parent_test/f"objects_{bundle.bandwidth}.csv",
               parent_test/f"instances_{bundle.bandwidth}.csv"]
    sources = {"scripts/e2_heldout.py", "run_e2_heldout.sh"}
    for receipt in receipts.values():
        sources.update(receipt.get("binding", {}).get("sources", {}))
    sources.update(bundle.lock["source_sha256"])
    sources.update(("scripts/evaluate_sp_e2.py","scripts/evaluate_sp_e2_members.py",
                    "utils/sp_e2_prediction_cache.py","scripts/sp_e2_data.py",
                    "scripts/sweep_sp_e2.py","scripts/sp_e2_validation.py"))
    lock = dict(split="test", status="FROZEN", authorization="User requested held-out tests for completed E2 experiments before remaining experiments",
                test_manifest=str(manifest), test_manifest_sha256=file_sha(manifest), objects=len(ids),
                validation_handoff=dict(path=str(bundle.receipt),sha256=file_sha(bundle.receipt)),
                validation_receipts={name:dict(path=str(path),sha256=file_sha(path)) for name,path in paths.items()},
                parent_archives={str(p):file_sha(p) for p in archive}, settings=settings, policy=policy,
                code={p:file_sha(p) for p in sorted(sources)}, dependencies={p:version(p) for p in DEPENDENCIES},
                head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                worktree=subprocess.check_output(["git","status","--short"],text=True),
                phase="completed E2-00 to E2-06; E2-05 oracle is validation-only; all registered sampling caps are evaluated")
    output.mkdir(parents=True,exist_ok=False)
    save_json(output/"test_lock.json",lock)
    print(output,flush=True)


def open_locked(output):
    lock = load_json(output/"test_lock.json")
    if lock["status"] != "FROZEN" or lock["split"] != "test" or tuple(lock["settings"]) != METHODS:
        raise ValueError("Invalid held-out roster")
    verify_files(lock["code"])
    verify_files(lock["parent_archives"])
    verify_files({lock["test_manifest"]:lock["test_manifest_sha256"],
                  lock["validation_handoff"]["path"]:lock["validation_handoff"]["sha256"]})
    verify_files({v["path"]:v["sha256"] for v in lock["validation_receipts"].values()})
    for package, expected in lock["dependencies"].items():
        if version(package) != expected:
            raise ValueError(f"Changed dependency: {package}")
    bundle = Validation()
    ids = read_ids(Path(lock["test_manifest"]))
    if len(ids) != lock["objects"] or set(ids) & set(bundle.val_ids):
        raise ValueError("Invalid frozen test coverage")
    return lock,bundle,ids


def cache(output):
    lock,bundle,ids = open_locked(output)
    device=torch.device("cuda")
    if "L40S" not in torch.cuda.get_device_name(device):
        raise ValueError("Frozen reference requires L40S inference")
    parent,cfg,selection,model=load_parent(device)
    if parent!=bundle.parent or selection!=bundle.lock["selection"]:
        raise ValueError("Frozen checkpoint differs")
    before=state_digest(model)
    producer=dict(reference=bundle.artifacts["reference"]["sha256"],checkpoint=selection["checkpoint_sha256"],
                  input_schema=cfg["schema_sha256"],mask=cfg["mask"],scaler=cfg["composite_sha256"],
                  inference_source={p:file_sha(p) for p in ("scripts/sp_e2_data.py","utils/sp_e2_prediction_cache.py")},
                  torch=str(torch.__version__),gpu=torch.cuda.get_device_name(device),
                  heldout_lock=file_sha(output/"test_lock.json"))
    namespace=Path("data_cache/e2_heldout")/producer["heldout_lock"]
    namespace.mkdir(parents=True,exist_ok=True)
    records=Records(cfg,"test",ids)
    rows=[]
    for i,oid in enumerate(ids):
        inputs,members,identity,sample=object_record(records,i,producer)
        path=namespace/f"{oid}.npz"
        if path.exists():
            arrays=read_cache(path,identity)
        else:
            arrays=predict(model,inputs,device)
            validate(arrays,identity["nodes"])
            temp=path.with_suffix(".partial.npz")
            np.savez(temp,identity=np.array(encoded(identity).decode()),payload_sha256=np.array(arrays_sha(arrays)),**arrays)
            read_cache(temp,identity)
            os.replace(temp,path)
        rows.append(dict(object_id=oid,split="test",path=str(path),sha256=file_sha(path),
                         payload_sha256=arrays_sha(arrays),N=identity["points"],M=identity["nodes"]))
        if (i+1)%500==0:
            print(f"cache: {i+1}/{len(ids)}",flush=True)
    if state_digest(model)!=before:
        raise ValueError("Frozen model state changed")
    manifest=output/"test_prediction_manifest.csv"
    csv_rows(manifest,rows)
    save_json(output/"cache_receipt.json",dict(status="PASS",lock_sha256=producer["heldout_lock"],producer=producer,
              manifest_sha256=file_sha(manifest),state_sha256=before,objects=len(rows)))
    print("Test prediction cache complete",flush=True)


def read_cache(path,identity):
    with np.load(path,allow_pickle=False) as saved:
        if json.loads(str(saved["identity"]))!=identity or identity["split"]!="test":
            raise ValueError(f"Invalid test cache identity: {path}")
        arrays={key:saved[key] for key in saved.files if key not in ("identity","payload_sha256")}
        validate(arrays,identity["nodes"])
        if arrays_sha(arrays)!=str(saved["payload_sha256"]):
            raise ValueError(f"Changed test cache payload: {path}")
    return arrays


_worker=None


def init_worker(bundle,ids,lock,receipt,inventory):
    global _worker
    _worker=bundle,Records(bundle.parent_protocol,"test",ids),lock,receipt,inventory


def one(index):
    bundle,records,lock,receipt,inventory=_worker
    start=perf_counter()
    inputs,members,identity,sample=object_record(records,index,receipt["producer"])
    row=inventory[index]
    path=Path(row["path"])
    if row["object_id"]!=identity["object_id"] or file_sha(path)!=row["sha256"]:
        raise ValueError("Frozen test cache inventory differs")
    arrays=read_cache(path,identity)
    if arrays_sha(arrays)!=row["payload_sha256"]:
        raise ValueError("Test cache payload differs from inventory")
    production={k:arrays[k] for k in ("embedding","pred_type_raw","param_pred")}
    production["sp_centroid"]=inputs["sp_centroid"]
    points=members["points"]
    membership,counts=sample["point2sp"],sample["sp_size"]
    policy=lock["policy"]
    settings=lock["settings"]
    io_s=perf_counter()-start
    results={}
    def score(name,processor,trial,tick):
        results[name]=score_prediction(processor.predict(trial),production,sample,tick)
    tick=perf_counter()
    semantic=ObjectPostprocessor(production,policy)
    parent_trial=Trial(**settings["parent"])
    parent_pred=semantic.predict(parent_trial)
    results["parent"]=score_prediction(parent_pred,production,sample,tick)
    tick=perf_counter()
    score("E2-01",ObjectPostprocessor(production,policy),Trial(**settings["E2-01"]),tick)
    tick=perf_counter()
    mean_trial=Trial(**settings["E2-02"])
    mean,_=member_processor(production,points,membership,counts,[mean_trial],policy)
    score("E2-02",mean,mean_trial,tick)
    tick=perf_counter()
    rms_trial=Trial(**settings["E2-03"])
    rms,_=rms_processor(production,points,membership,counts,[rms_trial],policy)
    score("E2-03",rms,rms_trial,tick)
    tick=perf_counter()
    g_settings=settings["E2-04"]
    g=geometry_features(mean,Trial(**g_settings["geometry"]),policy)
    pred=predict_geometry(mean.f,g,g_settings["bandwidth"],g_settings["fallback_bandwidth"],lambda:parent_pred.labels)
    results["E2-04"]=score_prediction(pred,production,sample,tick)
    for name in METHODS[5:]:
        s=settings[name]
        results[name],_,_=score_mode(production,sample,points,Trial(**s["trial"]),policy,s["cap"],s["seed"])
    for name,result in results.items():
        result[0]["io_s"]=io_s
        if name!="parent" and result[2]["valid_mask"]!=results["E2-02"][2]["valid_mask"]:
            raise ValueError("Candidate eligibility differs")
        if name=="E2-04" and result[0]["source"]=="semantic_fallback" and result[0]["partition_sha256"]!=results["parent"][0]["partition_sha256"]:
            raise ValueError("Geometry-only fallback differs")
    return results,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def evaluate(output,workers):
    lock,bundle,ids=open_locked(output)
    receipt=load_json(output/"cache_receipt.json")
    manifest=output/"test_prediction_manifest.csv"
    inventory=table(manifest)
    if (receipt["status"]!="PASS" or receipt["lock_sha256"]!=file_sha(output/"test_lock.json")
            or receipt["manifest_sha256"]!=file_sha(manifest)
            or [r["object_id"] for r in inventory]!=ids or any(r["split"]!="test" for r in inventory)):
        raise ValueError("Incomplete frozen test cache")
    folder=output/"evaluation"
    folder.mkdir(exist_ok=False)
    start=perf_counter()
    data={name:[] for name in METHODS}
    peak=0
    args=bundle,ids,lock,receipt,inventory
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("fork"),
                             initializer=init_worker,initargs=args) as executor:
        for i,(results,rss) in enumerate(executor.map(one,range(len(ids)),chunksize=4),1):
            peak=max(peak,rss)
            for name in METHODS:
                data[name].append(results[name])
            if i%500==0:
                print(f"held-out: {i}/{len(ids)} objects",flush=True)
    for name,records in data.items():
        if [r[0]["object_id"] for r in records]!=ids:
            raise ValueError(f"Incomplete held-out scores: {name}")
    parent_test=bundle.parent/"held_out_test"
    verify_parent([r[0] for r in data["parent"]],[i for r in data["parent"] for i in r[1]],
                  table(parent_test/f"objects_{bundle.bandwidth}.csv"),table(parent_test/f"instances_{bundle.bandwidth}.csv"))
    scores,comparisons={},{}
    for name,records in data.items():
        s=lock["settings"][name]
        trial=Trial(**(s["trial"] if name.startswith("E2-06") else s["geometry"] if name=="E2-04" else s))
        if name=="E2-04":
            trial=Trial(s["bandwidth"],trial.sigma,trial.k,trial.beta)
        metrics=report_setting(folder/name,trial,records)
        scores[name]=dict(miou=metrics["miou"],type_accuracy=metrics["type_accuracy"],objects=len(records))
        save_json(folder/name/"locked_settings.json",s)
        if name!="parent":
            _,comparisons[name+"_vs_parent"]=paired(folder,records,data["parent"],name+"_vs_parent")
            if name!="E2-02":
                _,comparisons[name+"_vs_E2-02"]=paired(folder,records,data["E2-02"],name+"_vs_E2-02")
    summary=dict(status="PASS",split="test",objects=len(ids),settings=lock["settings"],scores=scores,comparisons=comparisons,
                 workers=workers,wall_s=perf_counter()-start,max_worker_rss_kib=peak,host=platform.node())
    save_json(folder/"summary.json",summary)
    save_json(output/"E2_HELDOUT_HANDOFF.json",dict(**summary,lock_sha256=file_sha(output/"test_lock.json"),
              cache_receipt_sha256=file_sha(output/"cache_receipt.json"),
              artifacts={str(p.relative_to(output)):file_sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}))
    print(scores,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","cache","evaluate"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    if args.stage=="freeze":
        freeze(args.output)
    elif args.stage=="cache":
        cache(args.output)
    else:
        evaluate(args.output,args.workers)


if __name__=="__main__":
    main()
