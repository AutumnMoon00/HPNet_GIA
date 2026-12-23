"""One locked E3 held-out evaluation on the verified E2 test prediction cache."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import sys
from time import perf_counter
import uuid

import numpy as np

from experiments.e1_07.data import Records
from scripts.audit_sp_e3 import graph_identity, graph_path, inventory, manifest_row, write_csv, write_json
from scripts.complete_sp_e3 import TOPOLOGY, check_replay, decide_method, open_topology
from scripts.e2_heldout import open_locked, read_cache, verify_receipt
from scripts.e3_00_reference import atomic_publish, bound, git_provenance, ids_digest, verify_artifacts
from scripts.evaluate_sp_e2 import verify_parent
from scripts.evaluate_sp_e3 import postprocess_e3, score_prediction
from scripts.sp_e2_data import config, object_record, table
from scripts.sp_e2_validation import load_json
from scripts.sp_e3_data import Record, ReferenceOutput
from scripts.sp_e3_validation import Trial, summarize_rows
from scripts.sweep_sp_e3 import load_evaluation, paired
from utils.sp_boundary_graph import aggregate_boundary_graph, build_contacts, quantiles, validate_membership
from utils.sp_boundary_graph_cache import publish, read
from utils.sp_boundary_smoothness import smoothness_descriptor
from utils.sp_feature_cache import arrays_sha, encoded, file_sha, sha


PHASE = Path("results/e2/held_out/phase1-20261218")
PHASE_HASHES = {"test_lock.json":"50bb62d9b3c5e9b3e881f65ba8e00ed2a51f7d1236797511762bcd67dd32dada",
                "cache_receipt.json":"5e5e0d6c058637d0ec93b1d31f882ef252d7157fed6529a087f35e3611b1d7aa",
                "test_prediction_manifest.csv":"59e1feb6c38494c7de4bc3206f76a54c04e684edef77f7d594ece1e439c30143",
                "E2_HELDOUT_HANDOFF.json":"5aca1ddfaa411c0685c31228faa8a2f58eff160b48cb56d4f107508fb205f6b2"}
SOURCES = ("scripts/e3_heldout.py","run_e3_heldout.sh","scripts/complete_sp_e3.py","run_e3_02.sh",
           "scripts/e2_heldout.py","scripts/sp_e2_data.py","utils/sp_e2_prediction_cache.py")


def roster(selection):
    reference=Trial("reference",0.,.5)
    locked=[reference,Trial(**selection["selected"]["reference"]["trial"]),
            Trial(**selection["selected"]["topology"]["trial"]),Trial(**selection["selected"]["boundary_normal"]["trial"])]
    if any(t.mode!=mode for mode,t in zip(("reference","reference","topology","boundary_normal"),locked)):
        raise ValueError("Invalid E3 held-out roster")
    return list(dict.fromkeys(locked))


def verified_decision(path):
    validation,topology,selection_path,selection,_=open_topology()
    h=load_json(path)
    if h["status"]!="PASS" or h["experiment"]!="E3-02" or h["split"]!="val":
        raise ValueError("E3-02 validation handoff is not complete")
    verify_artifacts(h["artifacts"])
    verify_artifacts({key:h[key] for key in ("reference","topology_handoff","common_selection","evaluation","replay",
                                             "comparison","validation_decision","graph_manifest")})
    if h["topology_handoff"]!=bound(TOPOLOGY) or h["common_selection"]!=bound(selection_path) or h["selected"]!=selection["selected"]["boundary_normal"]:
        raise ValueError("E3-02 validation selection changed")
    eval_path=Path(h["evaluation"]["path"])
    e=load_evaluation(validation,eval_path,selection,selection_path,"boundary_normal")
    check_replay(validation,selection,selection_path,eval_path,Path(h["replay"]["path"]),"boundary_normal")
    decision=load_json(h["validation_decision"]["path"])
    actual={t["trial"]["mode"]:t["miou"] for t in e["trials"] if t["id"] in {selection["selected"][m]["id"] for m in ("boundary_normal","reference")}}
    actual["topology"]=next(t["miou"] for t in topology["trials"] if t["id"]==selection["selected"]["topology"]["id"])
    if (decision["status"]!="FROZEN" or decision["split"]!="val" or decision["scores"]!=actual
            or decision["deployable"]!=decide_method(actual) or decision["selected"]!=selection["selected"]
            or decision["test_manifest"]!=validation.binding["assets"]["test_manifest_identity"]):
        raise ValueError("Final validation decision changed")
    return validation,selection,h,decision


def freeze(args):
    validation,selection,h,decision=verified_decision(args.handoff)
    # Bind the already existing cache metadata after the validation decision is frozen.
    phase={name:bound(PHASE/name,digest) for name,digest in PHASE_HASHES.items()}
    cache=load_json(PHASE/"cache_receipt.json")
    producer=cache["producer"]
    if (cache["status"]!="PASS" or cache["objects"]!=4111 or cache["manifest_sha256"]!=phase["test_prediction_manifest.csv"]["sha256"]
            or cache["lock_sha256"]!=phase["test_lock.json"]["sha256"] or producer["heldout_lock"]!=cache["lock_sha256"]
            or producer["reference"]!=validation.audit["e2_reference_sha256"] or producer["checkpoint"]!=validation.audit["checkpoint_sha256"]
            or producer["input_schema"]!=validation.bundle.parent_protocol["schema_sha256"]
            or producer["mask"]!=validation.bundle.parent_protocol["mask"] or producer["scaler"]!=validation.bundle.parent_protocol["composite_sha256"]):
        raise ValueError("Incompatible previously verified test prediction producer")
    phase_lock=load_json(PHASE/"test_lock.json")
    test_manifest=decision["test_manifest"]
    if phase_lock["test_manifest"]!=test_manifest["path"] or phase_lock["test_manifest_sha256"]!=test_manifest["sha256"]:
        raise ValueError("Test manifest differs from frozen validation decision")
    trials=roster(selection)
    lock=dict(status="FROZEN",split="test",objects=4111,points=41110000,
              reference=validation.artifacts["reference_lock"],e3_01_handoff=bound(TOPOLOGY),e3_02_handoff=bound(args.handoff),
              validation_decision=h["validation_decision"],deployable=decision["deployable"],validation_scores=decision["scores"],
              selected=selection["selected"],trials=[asdict(t) for t in trials],test_manifest=test_manifest,
              phase=phase,producer=producer,graph_config_hash=validation.binding["graph_config_hash"],
              source_partition_digest=sha(encoded(dict(split="test",manifest=test_manifest,producer=producer,cache_manifest=phase["test_prediction_manifest.csv"]))),
              code={p:file_sha(p) for p in SOURCES},common_binding=validation.common_binding,provenance=git_provenance())
    args.output.mkdir(parents=True,exist_ok=False)
    atomic_publish(args.output/"test_lock.json",lock)
    print(f"FROZEN held-out lock: {args.output/'test_lock.json'}; validation deployable: {decision['deployable']}",flush=True)


class TestBundle:
    def __init__(self, path):
        self.lock=load_json(path)
        lock=self.lock
        if lock["status"]!="FROZEN" or lock["split"]!="test" or lock["objects"]!=4111:
            raise ValueError("Invalid E3 held-out lock")
        for key,digest in lock["code"].items(): bound(key,digest)
        verify_artifacts(lock["phase"])
        verify_artifacts({k:lock[k] for k in ("reference","e3_01_handoff","e3_02_handoff","validation_decision","test_manifest")})
        validation,selection,_,decision=verified_decision(Path(lock["e3_02_handoff"]["path"]))
        if (lock["common_binding"]!=validation.common_binding or lock["selected"]!=selection["selected"]
                or lock["trials"]!=[asdict(t) for t in roster(selection)] or lock["deployable"]!=decision["deployable"]
                or lock["validation_scores"]!=decision["scores"] or lock["graph_config_hash"]!=validation.binding["graph_config_hash"]):
            raise ValueError("E3 held-out methods or validation decision changed")
        phase_lock,bundle,ids=open_locked(PHASE)
        prior=verify_receipt(PHASE/"E2_HELDOUT_HANDOFF.json")
        receipt=load_json(PHASE/"cache_receipt.json")
        manifest=table(PHASE/"test_prediction_manifest.csv")
        if (phase_lock["test_manifest_sha256"]!=lock["test_manifest"]["sha256"] or prior["objects"]!=len(ids)
                or receipt["producer"]!=lock["producer"] or prior["cache_receipt_sha256"]!=lock["phase"]["cache_receipt.json"]["sha256"]
                or [r["object_id"] for r in manifest]!=ids or any(r["split"]!="test" for r in manifest)
                or len(ids)!=4111 or ids_digest(ids)!=lock["test_manifest"]["sha256"]):
            raise ValueError("Test cache/manifest identity mismatch")
        self.bundle=bundle; self.audit=validation.audit; self.binding=validation.binding; self.ids=ids; self.inventory=manifest
        self.trials=[Trial(**t) for t in lock["trials"]]
        parent=bundle.parent/"held_out_test"
        self.archive_objects=table(parent/f"objects_{bundle.bandwidth}.csv")
        self.archive_instances=table(parent/f"instances_{bundle.bandwidth}.csv")
        self.archive_by_id={r["object_id"]:r for r in self.archive_objects}
        analytic=table(PHASE/"evaluation/E2-02/objects.csv")
        if [r["object_id"] for r in self.archive_objects]!=ids or [r["object_id"] for r in analytic]!=ids:
            raise ValueError("Archived test object order differs")
        self.analytic={r["object_id"]:r for r in analytic}


def read_test_record(test,records,index):
    if records.dataset.split!="test":
        raise ValueError("Expected the locked test split")
    _,members,identity,sample=object_record(records,index,test.lock["producer"])
    row=test.inventory[index]
    oid=identity["object_id"]
    path=Path(row["path"])
    if (oid!=row["object_id"] or oid!=test.ids[index] or identity["split"]!="test"
            or identity["points"]!=int(row["N"]) or identity["nodes"]!=int(row["M"]) or file_sha(path)!=row["sha256"]):
        raise ValueError(f"Changed test prediction identity: {oid}")
    arrays=read_cache(path,identity)
    if arrays_sha(arrays)!=row["payload_sha256"]:
        raise ValueError(f"Changed test prediction payload: {oid}")
    counts,membership=members["counts"],members["point2sp"]
    n,m=int(row["N"]),int(row["M"])
    validate_membership(membership,counts,n)
    if (len(counts)!=m or not np.array_equal(counts,sample["sp_size"]) or not np.array_equal(membership,sample["point2sp"])
            or members["points"].shape!=(n,3) or members["unit_normals"].shape!=(n,3) or not np.isfinite(members["points"]).all()):
        raise ValueError(f"Invalid test member alignment: {oid}")
    f=arrays["embedding"]
    if f.dtype!=np.float32 or not np.isfinite(f).all():
        raise ValueError("Invalid cached semantic features")
    return Record(oid,members["points"],members["unit_normals"],membership,counts,
                  ReferenceOutput(f,f,arrays["pred_type_raw"]),sample,identity,row)


def test_graph_identity(test,record):
    if record.identity["split"]!="test":
        raise ValueError("Test graph requires test geometry")
    identity=graph_identity(record,test.binding,test.audit)
    identity.update(split="test",source_partition_digest=test.lock["source_partition_digest"])
    return identity


def load_graph(test,record):
    identity=test_graph_identity(test,record)
    path=graph_path(identity,test.audit)
    start=perf_counter()
    reused=path.exists()
    if reused:
        graph=read(path,identity); timing=dict(graph_build_s=0.,cache_read_s=perf_counter()-start,cache_write_s=0.)
    else:
        contacts=build_contacts(record.points,record.point2sp,record.counts,test.audit)
        raw=aggregate_boundary_graph(contacts,record.normals,record.point2sp,record.counts,test.audit)
        built=perf_counter()
        graph=publish(path,identity,raw)
        timing=dict(graph_build_s=built-start,cache_read_s=0.,cache_write_s=perf_counter()-built,**raw.timings)
    return graph,manifest_row(path,identity,graph,reused),timing


def evaluate_object(test,record):
    graph,graph_row,timing=load_graph(test,record)
    descriptors={mode:smoothness_descriptor(graph,record.reference.F,mode,test.audit) for mode in ("topology","boundary_normal")}
    a,b=descriptors.values()
    np.testing.assert_array_equal(a.active,b.active)
    if any(a.diagnostics[k]!=b.diagnostics[k] for k in ("J","dmax","s_F")):
        raise ValueError("Test graph/descriptor common context differs")
    results={}; scores={}; archive=test.archive_by_id[record.object_id]
    for trial in test.trials:
        descriptor=descriptors.get(trial.mode)
        pred=postprocess_e3(record.reference,graph if trial.gamma else None,trial.mode if trial.gamma else "topology",
                            trial.gamma,trial.bandwidth,descriptor=descriptor)
        np.testing.assert_array_equal(pred.raw_types,record.reference.raw_types)
        labels=pred.labels.astype(np.int64,copy=False)
        digest=sha(labels.astype("<i8").tobytes())
        if len(labels)!=len(record.counts): raise ValueError("Incomplete held-out partition")
        reused=digest in scores
        if not reused:
            row,instances,_,_,score_timing=score_prediction(record,pred)
            if any(row[k]!=int(archive[k]) for k in ("type_correct","type_points","gt_instances")):
                raise ValueError("Held-out raw type or GT inventory differs")
            scores[digest]=(row,instances,score_timing)
        row,instances,score_timing=scores[digest]
        analytic=test.analytic[record.object_id]
        row=dict(row,trial_id=trial.id,**asdict(trial),feature_dtype=pred.feature_dtype,fallback=pred.fallback,
                 active_nodes=int(descriptor.active.sum()) if descriptor is not None else None,
                 active_points=int(record.counts[descriptor.active].sum()) if descriptor is not None else None,
                 e2_valid_points=int(analytic["valid_points"]),e2_valid_nodes=int(analytic["valid_nodes"]),
                 e2_all_spline=int(analytic["spline_nodes"])==len(record.counts),score_reused=reused,
                 graph_sha256=graph_row["graph_sha256"],prediction_sha256=record.prediction_row["payload_sha256"],
                 **pred.timings,**({k:0. for k in score_timing} if reused else score_timing))
        results[trial.id]=dict(row=row,instances=instances,labels=labels.tolist(),active=descriptor.active.tolist() if descriptor is not None else None)
    return dict(graph=graph_row,graph_audit=graph.audit,results=results,descriptors={mode:d.diagnostics for mode,d in descriptors.items()},
                timing=dict(timing,spectral={mode:d.timings for mode,d in descriptors.items()}))


_worker=None


def init_worker(test,output,lock_sha):
    global _worker
    _worker=test,Records(test.bundle.parent_protocol,"test",test.ids),output,lock_sha


def read_object_receipt(path):
    receipt=load_json(path)
    if sha(encoded(receipt["payload"]))!=receipt["payload_sha256"]:
        raise ValueError(f"Changed held-out object receipt: {path}")
    return receipt["payload"]


def verify_object(test,receipt,index,lock_sha,record=None):
    oid=test.ids[index]
    if (receipt["object_id"]!=oid or receipt["index"]!=index or receipt["status"]!="PASS" or receipt["lock_sha256"]!=lock_sha
            or receipt["prediction_sha256"]!=test.inventory[index]["payload_sha256"] or set(receipt["results"])!={t.id for t in test.trials}):
        raise ValueError(f"Invalid held-out object receipt: {oid}")
    bound(receipt["graph"]["path"],receipt["graph"]["file_sha256"])
    m=int(test.inventory[index]["M"]); n=int(test.inventory[index]["N"])
    if record is not None:
        identity=test_graph_identity(test,record)
        path=graph_path(identity,test.audit)
        g=read(path,identity,receipt["graph"]["file_sha256"])
        actual=manifest_row(path,identity,g,True)
        if any(str(actual[k])!=str(receipt["graph"][k]) for k in actual if k!="reused"):
            raise ValueError("Resumed held-out graph identity changed")
        if receipt["feature_sha256"]!=arrays_sha(dict(F=record.reference.F)) or receipt["raw_type_sha256"]!=arrays_sha(dict(raw=record.reference.raw_types)):
            raise ValueError("Resumed held-out prediction changed")
    for trial in test.trials:
        item=receipt["results"][trial.id]; row=item["row"]
        labels=np.asarray(item["labels"],dtype=np.int64)
        if (labels.shape!=(m,) or row["partition_sha256"]!=sha(labels.astype("<i8").tobytes()) or row["object_id"]!=oid
                or row["trial_id"]!=trial.id or row["nodes"]!=m or row["points"]!=n or len(item["instances"])!=row["gt_instances"]):
            raise ValueError("Incomplete held-out result")


def one(index):
    test,records,output,lock_sha=_worker
    oid=test.ids[index]
    try:
        start=perf_counter()
        record=read_test_record(test,records,index)
        read_s=perf_counter()-start
        path=output/"objects"/(oid+".json")
        if path.exists():
            receipt=read_object_receipt(path)
            verify_object(test,receipt,index,lock_sha,record)
        else:
            receipt=evaluate_object(test,record)
            receipt.update(status="PASS",object_id=oid,index=index,lock_sha256=lock_sha,
                           feature_sha256=arrays_sha(dict(F=record.reference.F)),raw_type_sha256=arrays_sha(dict(raw=record.reference.raw_types)),
                           prediction_sha256=record.prediction_row["payload_sha256"],read_s=read_s,wall_s=perf_counter()-start)
            atomic_publish(path,dict(payload=receipt,payload_sha256=sha(encoded(receipt))))
        return dict(object_id=oid,index=index,status="PASS",path=str(path),sha256=file_sha(path),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception as exc:
        return dict(object_id=oid,index=index,status="FAIL",error=repr(exc))


def evaluate(args):
    lock_path=args.output/"test_lock.json"
    test=TestBundle(lock_path)
    lock_sha=file_sha(lock_path)
    output=args.output/f"evaluate-{os.environ.get('SLURM_JOB_ID','local')}-{uuid.uuid4().hex[:8]}"
    output.mkdir(); (output/"objects").mkdir()
    print(f"Output: {output}",flush=True)
    write_json(output/"binding.json",dict(lock=bound(lock_path),ids=test.ids,trials=test.lock["trials"],workers=args.workers,provenance=git_provenance()))
    if args.resume:
        old=load_json(args.resume/"binding.json")
        if old["lock"]!=bound(lock_path) or old["ids"]!=test.ids or old["trials"]!=test.lock["trials"]:
            raise ValueError("Incompatible held-out resume")
        import shutil
        ids={oid:i for i,oid in enumerate(test.ids)}
        for p in (args.resume/"objects").glob("*.json"):
            receipt=read_object_receipt(p); verify_object(test,receipt,ids[p.stem],lock_sha)
            shutil.copyfile(p,output/"objects"/p.name)
    progress=[]; failures=[]; start=perf_counter()
    def consume(iterator):
        for result in iterator:
            (progress if result["status"]=="PASS" else failures).append(result)
            count=len(progress)+len(failures)
            if count%100==0 or count==len(test.ids) or result["status"]=="FAIL":
                write_csv(output/"progress.csv",progress,["object_id","index","status","path","sha256","rss"])
                write_csv(output/"failed_records.csv",failures,["object_id","index","status","error"])
                print(f"{count}/{len(test.ids)} test objects, failures={len(failures)}",flush=True)
    try:
        if args.workers==1:
            init_worker(test,output,lock_sha); consume(map(one,range(len(test.ids))))
        else:
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("fork"),initializer=init_worker,initargs=(test,output,lock_sha)) as executor:
                consume(executor.map(one,range(len(test.ids)),chunksize=1))
        if failures or [r["object_id"] for r in progress]!=test.ids:
            raise ValueError("Incomplete held-out evaluation")
        payloads=[]
        for index,row in enumerate(progress):
            bound(row["path"],row["sha256"]); p=read_object_receipt(row["path"]); verify_object(test,p,index,lock_sha); payloads.append(p)
        wall_s=perf_counter()-start
        graph_rows=[p["graph"] for p in payloads]
        write_csv(output/"graph_manifest.csv",graph_rows)
        coverage=[dict(object_id=p["object_id"],**{k:v for k,v in p["graph_audit"].items() if not isinstance(v,(list,dict))}) for p in payloads]
        write_csv(output/"coverage.csv",coverage)
        timing_rows=[]
        for p in payloads:
            row=dict(object_id=p["object_id"],read_s=p["read_s"],wall_s=p["wall_s"],**{k:v for k,v in p["timing"].items() if k!="spectral"})
            for mode,timing in p["timing"]["spectral"].items(): row.update({f"{mode}_{k}":v for k,v in timing.items()})
            timing_rows.append(row)
        write_csv(output/"timings.csv",timing_rows)
        resources=dict(wall_s=wall_s,workers=args.workers,cache_hits=sum(g["reused"] for g in graph_rows),cache_bytes=sum(g["bytes"] for g in graph_rows),
                       worker_rss_kib=max(r["rss"] for r in progress),parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,inference_calls=0,
                       timings={k:dict(total=float(sum(r[k] for r in timing_rows if k in r)),**quantiles([r[k] for r in timing_rows if k in r]))
                                for k in dict.fromkeys(k for r in timing_rows for k in r) if k.endswith("_s")})
        write_json(output/"resources.json",resources)
        summaries={}
        for trial in test.trials:
            items=[p["results"][trial.id] for p in payloads]; rows=[i["row"] for i in items]; instances=[r for i in items for r in i["instances"]]
            if trial==Trial("reference",0.,.5): verify_parent(rows,instances,test.archive_objects,test.archive_instances)
            summary=dict(trial=asdict(trial),id=trial.id,**summarize_rows(rows,instances))
            if summary["objects"]!=test.lock["objects"] or summary["points"]!=test.lock["points"] or summary["instances"]!=67394:
                raise ValueError("Incomplete held-out denominator")
            summaries[trial.id]=summary
            folder=output/trial.id; folder.mkdir()
            write_csv(folder/"objects.csv",rows); write_csv(folder/"instances.csv",instances)
            write_json(folder/"partitions.json",{oid:item["labels"] for oid,item in zip(test.ids,items)})
            write_json(folder/"active_masks.json",{oid:item["active"] for oid,item in zip(test.ids,items)})
            write_json(folder/"summary.json",summary)
        locked=Trial("reference",0.,.5); control=Trial(**test.lock["selected"]["reference"]["trial"])
        top,bnd=(Trial(**test.lock["selected"][m]["trial"]) for m in ("topology","boundary_normal"))
        comparisons={name:paired(output/"paired",output/a.id,output/b.id,name)[0] for name,a,b in
                     (("topology_vs_locked",top,locked),("topology_vs_bw_control",top,control),
                      ("boundary_vs_locked",bnd,locked),("boundary_vs_bw_control",bnd,control),("boundary_vs_topology",bnd,top))}
        handoff=dict(status="PASS",split="test",objects=len(test.ids),test_lock=bound(lock_path),validation_decision=test.lock["validation_decision"],
                     deployable_from_validation=test.lock["deployable"],trials=list(summaries.values()),comparisons=comparisons,
                     graph_manifest=bound(output/"graph_manifest.csv"),resources=resources,artifacts=inventory(output))
        atomic_publish(output/"E3_HELDOUT_HANDOFF.json",handoff)
        print(f"PASS E3 held-out: {output/'E3_HELDOUT_HANDOFF.json'}",flush=True)
        for t in test.trials: print(t.mode,t.gamma,t.bandwidth,f"{summaries[t.id]['miou']:.6%}",flush=True)
    except Exception as exc:
        write_json(output/"failure.json",dict(status="BLOCKED",error=repr(exc),completed=len(progress),failures=len(failures)))
        raise


def finalize(args):
    lock_path=args.output/"test_lock.json"
    test=TestBundle(lock_path)
    receipt=load_json(args.receipt)
    if (receipt["status"]!="PASS" or receipt["split"]!="test" or receipt["test_lock"]!=bound(lock_path)
            or receipt["objects"]!=len(test.ids) or receipt["deployable_from_validation"]!=test.lock["deployable"]
            or [t["trial"] for t in receipt["trials"]]!=test.lock["trials"]):
        raise ValueError("Invalid E3 held-out receipt")
    verify_artifacts(receipt["artifacts"])
    verify_artifacts(dict(graph_manifest=receipt["graph_manifest"],validation_decision=receipt["validation_decision"]))
    rows=table(Path(receipt["graph_manifest"]["path"]))
    if [r["object_id"] for r in rows]!=test.ids:
        raise ValueError("Held-out graph coverage differs")
    for row in rows:
        if row["split"]!="test" or row["source_partition_digest"]!=test.lock["source_partition_digest"] or row["graph_config_hash"]!=test.lock["graph_config_hash"]:
            raise ValueError("Held-out graph configuration differs")
        bound(row["path"],row["file_sha256"])
    top,bnd=(Trial(**test.lock["selected"][m]["trial"]) for m in ("topology","boundary_normal"))
    folder=args.receipt.parent
    if file_sha(folder/top.id/"active_masks.json")!=file_sha(folder/bnd.id/"active_masks.json"):
        raise ValueError("Held-out active masks differ")
    for trial in test.trials:
        summary=load_json(folder/trial.id/"summary.json")
        actual=next(t for t in receipt["trials"] if t["id"]==trial.id)
        if summary!=actual or summary["objects"]!=4111 or summary["points"]!=41110000 or summary["instances"]!=67394:
            raise ValueError("Incomplete held-out result")
    reference=Trial("reference",0.,.5)
    verify_parent(table(folder/reference.id/"objects.csv"),table(folder/reference.id/"instances.csv"),test.archive_objects,test.archive_instances)
    decision=load_json(test.lock["validation_decision"]["path"])
    # Keep the pre-test deployable choice and validation scores exactly as frozen.
    result=dict(status="PASS",experiment="E3",deployable_from_validation=decision["deployable"],
                reference=test.lock["reference"],e3_01_handoff=test.lock["e3_01_handoff"],e3_02_handoff=test.lock["e3_02_handoff"],
                validation_decision=test.lock["validation_decision"],validation_scores=decision["scores"],
                selected=test.lock["selected"],test_lock=bound(lock_path),heldout=bound(args.receipt),heldout_trials=receipt["trials"],
                heldout_comparisons=receipt["comparisons"],heldout_graph_manifest=receipt["graph_manifest"],
                graph_config_hash=test.lock["graph_config_hash"],graph_cache_root=test.audit["cache_root"],
                apis=["utils.sp_boundary_graph.build_contacts","utils.sp_boundary_graph.aggregate_boundary_graph",
                      "utils.sp_boundary_graph_cache.read","utils.sp_boundary_smoothness.smoothness_descriptor",
                      "scripts.evaluate_sp_e3.postprocess_e3"],pending=[])
    path=Path("results/e3/E3_HANDOFF.json")
    atomic_publish(path,result)
    print(f"PASS final E3 handoff: {path}; retained validation deployable: {decision['deployable']}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","evaluate","finalize"))
    parser.add_argument("--handoff",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--receipt",type=Path)
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    if (args.workers<1 or bool(args.handoff)!=(args.stage=="freeze") or (args.resume and args.stage!="evaluate")
            or bool(args.receipt)!=(args.stage=="finalize")):
        parser.error("Require E3-02 handoff for freeze or existing test lock for evaluation")
    if args.dry_run:
        print(json.dumps(dict(command=[sys.executable,"-m","scripts.e3_heldout",*sys.argv[1:]],cwd=os.getcwd())))
        return
    if args.stage=="freeze": freeze(args)
    elif args.stage=="evaluate": evaluate(args)
    else: finalize(args)


if __name__=="__main__": main()
