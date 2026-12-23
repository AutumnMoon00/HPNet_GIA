"""Shared paired E3 selection, selected full-validation evaluation and replay."""
import argparse
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from scripts.audit_sp_e3 import inventory, run_dir, write_csv, write_json
from scripts.e3_00_reference import atomic_publish, bound, git_provenance, verify_artifacts
from scripts.sp_e2_data import config, table
from scripts.sp_e2_validation import load_json
from scripts.sp_e3_data import read_record
from scripts.sp_e3_validation import (CONFIG, COMPANION, MODES, Trial, Validation, aggregate_stage,
                                      evaluate_stage, graph_for_record, read_object_receipt,
                                      select_trials, selected_trials, test_receipt, test_sources)
from utils.sp_feature_cache import encoded, sha
from utils.sp_metrics import expand


def run_tests(output):
    sources = test_sources()
    checks = {}
    for name,cmd in (("e3_01",[sys.executable,"-m","unittest","discover","-s","tests/e3_01","-v"]),
                     ("inherited",["bash","run_e3.sh","test"])):
        logfile=output/(name+".log")
        with logfile.open("w") as log:
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in proc.stdout:
                print(line,end="",flush=True); log.write(line)
            code=proc.wait()
        checks[name]=dict(exit_code=code,command=cmd,log=bound(logfile))
        if code:
            break
    passed=len(checks)==2 and all(r["exit_code"]==0 for r in checks.values()) and sources==test_sources()
    write_json(output/"tests.json",dict(status="PASS" if passed else "FAIL",sources=sources,checks=checks,provenance=git_provenance()))
    if not passed:
        raise ValueError("E3-01 or inherited tests failed")


def find_tests(settings):
    root=Path("results/e3")/settings["run_prefix"]/settings["reference_id"]
    for path in sorted(root.glob("test-*/tests.json"),key=lambda p:p.stat().st_mtime,reverse=True):
        receipt=load_json(path)
        if receipt["status"]=="PASS" and receipt["sources"]==test_sources():
            return test_receipt(path)
    raise ValueError("Run bash run_e3_01.sh test first")


def fixed_smoke(validation):
    return [Trial("reference",0.,validation.protocol["b0"]),*[Trial(mode,.5,validation.protocol["b0"]) for mode in MODES]]


def run_binding(output,binding,validation,args):
    write_json(output/"binding.json",binding)
    (output/"resolved_config.yaml").write_text(yaml.safe_dump(dict(topology=validation.settings,boundary_normal=config(COMPANION),
                    audit=validation.audit,selection=validation.protocol,resolved_trials=binding["trials"]),sort_keys=False))
    (output/"manifests").mkdir()
    (output/"manifests"/"requested_ids.txt").write_text("\n".join(binding["ids"])+"\n")
    write_json(output/"provenance.json",dict(**git_provenance(),host=platform.node(),machine=platform.machine(),
               python=sys.version,versions=validation.binding["versions"],workers=args.workers,command=sys.argv,
               job_id=os.environ.get("SLURM_JOB_ID"),threads={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")}))


def check_same_object(a,b):
    """Strict deterministic replay excluding measured timings and cache-hit flags."""
    for key in ("object_id","index","feature_sha256","raw_type_sha256","prediction_sha256","graph_audit","descriptors"):
        if a[key]!=b[key]:
            raise ValueError(f"Replay differs for {a['object_id']}: {key}")
    if any(str(a["graph"][k])!=str(b["graph"][k]) for k in a["graph"] if k!="reused"):
        raise ValueError(f"Graph replay differs: {a['object_id']}")
    if set(a["trials"])!=set(b["trials"]):
        raise ValueError("Replay settings differ")
    for tid,one in a["trials"].items():
        two=b["trials"][tid]
        for key in ("trial","labels","partition_sha256","instances","active","fallback"):
            if one[key]!=two[key]:
                raise ValueError(f"Replay differs for {a['object_id']}/{tid}: {key}")
        if one["row"] is None or two["row"] is None:
            if one["row"]!=two["row"]:
                raise ValueError("Replay score presence differs")
        elif any(one["row"][k]!=two["row"][k] for k in one["row"] if not k.endswith("_s")):
            raise ValueError(f"Replay metrics differ for {a['object_id']}/{tid}")


def compare_payloads(actual,previous_folder):
    for p in actual:
        old=read_object_receipt(Path(previous_folder)/"object_receipts"/(p["object_id"]+".json"))
        check_same_object(p,old)


def smoke(validation,output,args,tests):
    trials=fixed_smoke(validation)
    binding=validation.stage_binding("smoke",validation.smoke_ids,trials)
    run_binding(output,binding,validation,args)
    payloads,resources=evaluate_stage(validation,binding,output,1)
    summaries=aggregate_stage(validation,binding,payloads,output,resources)
    parallel=output/"parallel_check"; parallel.mkdir()
    write_json(parallel/"binding.json",binding)
    second,parallel_resources=evaluate_stage(validation,binding,parallel,2)
    compare_payloads(second,output)
    aggregate_stage(validation,binding,second,parallel,parallel_resources)
    receipt=dict(status="PASS",stage="smoke",binding=binding,tests=tests,objects=len(payloads),
                 reference=summaries[trials[0]],parallel_workers=2,parallel_parity=True,
                 resources=resources,parallel_resources=parallel_resources,artifacts=inventory(output))
    atomic_publish(output/"smoke.json",receipt)
    print(f"PASS smoke: {output/'smoke.json'}",flush=True)


def load_smoke(validation,path):
    receipt=load_json(path)
    if (receipt["status"]!="PASS" or receipt["binding"]!=validation.stage_binding("smoke",validation.smoke_ids,fixed_smoke(validation))
            or receipt["objects"]!=17 or not receipt["parallel_parity"]):
        raise ValueError("Incomplete or incompatible E3-01 smoke")
    verify_artifacts(receipt["artifacts"]); verify_artifacts(dict(tests=receipt["tests"]))
    test_receipt(receipt["tests"]["path"])
    return bound(path)


def typed_rows(folder):
    objects=table(folder/"objects.csv")
    instances=table(folder/"instances.csv")
    return objects,instances


def paired(output,candidate,reference,name):
    """Pair full ordered object and GT-instance rows and preserve denominators."""
    cand,ci=typed_rows(candidate); ref,ri=typed_rows(reference)
    if [r["object_id"] for r in cand]!=[r["object_id"] for r in ref]:
        raise ValueError("Paired object manifests differ")
    if [(r["object_id"],r["gt_id"]) for r in ci]!=[(r["object_id"],r["gt_id"]) for r in ri]:
        raise ValueError("Paired instance inventories differ")
    folder=output/name; folder.mkdir(parents=True)
    objects=[]; instances=[]
    for a,b in zip(cand,ref):
        for key in ("type_correct","type_points","gt_instances"):
            if a[key]!=b[key]:
                raise ValueError("Paired type/GT coverage differs")
        if bool(a["miou"])!=bool(b["miou"]):
            raise ValueError("Paired scored subset differs")
        objects.append(dict(object_id=a["object_id"],miou=float(a["miou"]) if a["miou"] else None,
                            reference_miou=float(b["miou"]) if b["miou"] else None,
                            delta_pp=(float(a["miou"])-float(b["miou"]))*100 if a["miou"] else None,
                            **{f"{key}_delta":int(a[key])-int(b[key]) for key in ("predicted_clusters","splits","merges","unmatched_gt","surplus_clusters")}))
    for a,b in zip(ci,ri):
        if any(a[k]!=b[k] for k in ("type_id","support_bin","intersecting_sps")):
            raise ValueError("Paired GT support differs")
        instances.append(dict(object_id=a["object_id"],gt_id=int(a["gt_id"]),type_id=int(a["type_id"]),support_bin=a["support_bin"],
                              iou=float(a["iou"]),reference_iou=float(b["iou"]),delta_pp=100*(float(a["iou"])-float(b["iou"]))))
    values=np.asarray([r["delta_pp"] for r in objects if r["delta_pp"] is not None])
    tolerance_pp=1e-10
    summary=dict(objects=len(objects),scored_objects=len(values),instance_rows=len(instances),mean_delta_pp=float(values.mean()),
                 wins=int((values>tolerance_pp).sum()),ties=int((np.abs(values)<=tolerance_pp).sum()),losses=int((values< -tolerance_pp).sum()),
                 tie_tolerance_pp=tolerance_pp)
    write_csv(folder/"objects.csv",objects); write_csv(folder/"instances.csv",instances); write_json(folder/"summary.json",summary)
    return summary,objects


def subset_comparisons(output,selected):
    topo,normal,ref=(Trial(**selected[m]["trial"]) for m in (*MODES,"reference"))
    locked=Trial("reference",0.,.5)
    comparisons={}
    pairs={"topology_vs_locked":(topo,locked),"topology_vs_bw_control":(topo,ref),
           "boundary_vs_locked":(normal,locked),"boundary_vs_bw_control":(normal,ref),
           "boundary_vs_topology_independent":(normal,topo),
           "boundary_vs_topology_common_b0":(Trial("boundary_normal",.5,.5),Trial("topology",.5,.5)),
           "boundary_vs_topology_common_boundary_selected":(normal,Trial("topology",normal.gamma,normal.bandwidth))}
    for name,(cand,control) in pairs.items():
        comparisons[name]=paired(output/"paired",output/cand.id,output/control.id,name)[0]
    write_json(output/"subset_comparisons.json",comparisons)
    return comparisons


def example(validation,output,oid,labels,*,include_weights=True):
    import matplotlib.pyplot as plt
    record=read_record(validation.bundle,validation.bundle.records([oid]),0)
    graph,_,_,_,_=graph_for_record(validation,record,required_cache=True)
    folder=output/"examples"; folder.mkdir(exist_ok=True)
    payload=dict(points=record.points,normals=record.normals,point2sp=record.point2sp,F=record.reference.F,
                 orig_instance_gt=record.sample["orig_instance_gt"],raw_types=record.reference.raw_types,**graph.arrays())
    display={"GT":record.sample["orig_instance_gt"],"Superpoints":record.point2sp}
    for name,sp_labels in labels.items():
        payload[f"sp_{name}"]=np.asarray(sp_labels,dtype=np.int64)
        display[name]=expand(sp_labels,record.point2sp)
        payload[f"point_{name}"]=display[name]
    np.savez_compressed(folder/(oid+".npz"),**payload)
    fig=plt.figure(figsize=(3.2*len(display),3.7))
    for idx,(title,values) in enumerate(display.items(),1):
        ax=fig.add_subplot(1,len(display),idx,projection="3d")
        ax.scatter(*record.points.T,c=np.asarray(values)%20,cmap="tab20",s=1,vmin=0,vmax=19)
        ax.set_box_aspect(np.maximum(np.ptp(record.points,axis=0),1e-6)); ax.set_title(title); ax.set_axis_off()
    fig.tight_layout(); fig.savefig(folder/(oid+".png"),dpi=120); plt.close(fig)
    if include_weights:
        fig,axes=plt.subplots(1,2,figsize=(8,4),layout="constrained")
        for ax,mode in zip(axes,MODES):
            im=ax.imshow(graph.adjacency(mode),vmin=0,vmax=1,cmap="viridis"); ax.set(title=mode,xlabel="Node row",ylabel="Node row")
        fig.colorbar(im,ax=axes); fig.savefig(folder/(oid+"_affinities.png"),dpi=140); plt.close(fig)


def sweep(validation,output,args,smoke_artifact):
    binding=validation.stage_binding("sweep",validation.selection_ids,validation.grid,smoke=smoke_artifact)
    run_binding(output,binding,validation,args)
    payloads,resources=evaluate_stage(validation,binding,output,args.workers,args.resume)
    summaries=aggregate_stage(validation,binding,payloads,output,resources)
    selected=select_trials({t:summaries[t]["miou"] for t in summaries},validation.protocol)
    write_csv(output/"trials.csv",[dict(id=t.id,**asdict(t),miou=summaries[t]["miou"],objects=summaries[t]["objects"],
                                      chosen=selected[t.mode]["id"]==t.id,tied=t.id in selected[t.mode]["tie_candidates"]) for t in validation.grid])
    comparisons=subset_comparisons(output,selected)
    oid=next((x for x in validation.smoke_ids if x in validation.selection_ids),validation.selection_ids[0])
    item=next(p for p in payloads if p["object_id"]==oid)
    example(validation,output,oid,{"reference":item["trials"][Trial("reference",0.,.5).id]["labels"],
             "topology":item["trials"][Trial("topology",.5,.5).id]["labels"],"boundary_normal":item["trials"][Trial("boundary_normal",.5,.5).id]["labels"]})
    receipt=dict(status="SELECTED",stage="shared_sweep",binding=binding,selected=selected,
                 trials=[summaries[t] for t in validation.grid],graph_manifest=bound(output/"graph_manifest.csv"),
                 comparisons=comparisons,resources=resources,artifacts=inventory(output))
    atomic_publish(output/"selection.json",receipt)
    atomic_publish(output/"E3_SELECTION_HANDOFF.json",dict(status="PASS",selection=bound(output/"selection.json"),
                   common_binding=validation.common_binding,selected=selected,graph_manifest=receipt["graph_manifest"],
                   artifacts=inventory(output)))
    for mode,value in selected.items():
        print(f"{mode} selected {value['trial']} at {value['miou']:.6%}",flush=True)
    print(f"SELECTED: {output/'selection.json'}",flush=True)


def load_evaluation(validation,path,selection,selection_path,mode):
    receipt=load_json(path)
    expected=validation.stage_binding("evaluate",validation.val_ids,selected_trials(selection,mode),selection=bound(selection_path))
    if receipt["status"]!="PASS" or receipt["binding"]!=expected or receipt["mode"]!=mode:
        raise ValueError("Evaluation is incompatible with locked selection")
    verify_artifacts(receipt["artifacts"])
    validation.add_graph_inventory(receipt["graph_manifest"],validation.val_ids)
    return receipt


def evaluate(validation,output,args,selection):
    trials=selected_trials(selection,args.mode)
    binding=validation.stage_binding("evaluate",validation.val_ids,trials,selection=bound(args.selection))
    run_binding(output,binding,validation,args)
    payloads,resources=evaluate_stage(validation,binding,output,args.workers,args.resume)
    summaries=aggregate_stage(validation,binding,payloads,output,resources)
    receipt=dict(status="PASS",mode=args.mode,binding=binding,selected=selection["selected"][args.mode],
                 trials=[summaries[t] for t in trials],graph_manifest=bound(output/"graph_manifest.csv"),
                 resources=resources,artifacts=inventory(output))
    atomic_publish(output/"evaluation.json",receipt)
    print(f"PASS evaluation: {output/'evaluation.json'} ({summaries[trials[0]]['miou']:.6%})",flush=True)


def replay(validation,output,args,selection,evaluation):
    trials=selected_trials(selection,args.mode)
    binding=validation.stage_binding("replay",validation.val_ids,trials,selection=bound(args.selection),evaluation=bound(args.evaluation))
    run_binding(output,binding,validation,args)
    payloads,resources=evaluate_stage(validation,binding,output,args.workers,args.resume)
    compare_payloads(payloads,args.evaluation.parent)
    summaries=aggregate_stage(validation,binding,payloads,output,resources)
    old={Trial(**r["trial"]):r for r in evaluation["trials"]}
    if any(abs(summaries[t]["miou"]-old[t]["miou"])>1e-8 for t in trials):
        raise ValueError("Full-validation replay mIoU differs")
    atomic_publish(output/"replay.json",dict(status="PASS",mode=args.mode,binding=binding,selected=selection["selected"][args.mode],
                   trials=[summaries[t] for t in trials],graph_manifest=bound(output/"graph_manifest.csv"),
                   resources=resources,artifacts=inventory(output)))
    print(f"PASS replay: {output/'replay.json'}",flush=True)


def compare(validation,output,args,selection,evaluation):
    receipt=load_json(args.replay)
    trials=selected_trials(selection,args.mode)
    expected=validation.stage_binding("replay",validation.val_ids,trials,selection=bound(args.selection),evaluation=bound(args.evaluation))
    if receipt["status"]!="PASS" or receipt["binding"]!=expected or receipt["mode"]!=args.mode:
        raise ValueError("Invalid full-validation replay receipt")
    verify_artifacts(receipt["artifacts"])
    selected,locked,control=trials[0],Trial("reference",0.,.5),Trial(**selection["selected"]["reference"]["trial"])
    binding=validation.stage_binding("compare",validation.val_ids,trials,selection=bound(args.selection),evaluation=bound(args.evaluation),replay=bound(args.replay))
    run_binding(output,binding,validation,args)
    folder=args.evaluation.parent
    locked_summary,rows=paired(output/"paired",folder/selected.id,folder/locked.id,"vs_locked")
    control_summary,_=paired(output/"paired",folder/selected.id,folder/control.id,"vs_bw_control")
    labels={t:load_json(folder/t.id/"partitions.json") for t in {selected,locked,control}}
    gains=sorted((r for r in rows if r["delta_pp"] is not None and r["delta_pp"]>0),key=lambda r:(-r["delta_pp"],r["object_id"]))[:3]
    losses=sorted((r for r in rows if r["delta_pp"] is not None and r["delta_pp"]<0),key=lambda r:(r["delta_pp"],r["object_id"]))[:3]
    chosen={r["object_id"] for r in gains+losses}
    spline=next((oid for oid in validation.smoke_ids if validation.analytic[oid]["all_spline"]=="True"),None)
    if spline: chosen.add(spline)
    for oid in sorted(chosen):
        example(validation,output,oid,{"reference":labels[locked][oid],args.mode:labels[selected][oid]},include_weights=True)
    comparisons=dict(vs_locked=locked_summary,vs_bw_control=control_summary,examples=sorted(chosen))
    atomic_publish(output/"comparison.json",dict(status="PASS",binding=binding,comparisons=comparisons,artifacts=inventory(output)))
    experiment="E3-01" if args.mode=="topology" else "E3-02"
    atomic_publish(output/(experiment.replace("-","_")+"_HANDOFF.json"),dict(status="PASS",experiment=experiment,split="val",
                   reference=validation.artifacts["reference_lock"],e3_00_handoff=validation.artifacts["handoff"],
                   common_selection=bound(args.selection),selection_handoff=bound(args.selection.parent/"E3_SELECTION_HANDOFF.json"),
                   evaluation=bound(args.evaluation),replay=bound(args.replay),comparison=bound(output/"comparison.json"),
                   graph_manifest=evaluation["graph_manifest"],selected=selection["selected"][args.mode],
                   trials=evaluation["trials"],comparisons=comparisons,artifacts=inventory(output),
                   pending=["E3-02 full validation and matched comparison","held-out"] if args.mode=="topology" else ["held-out"]))
    print(f"PASS comparison: {output/'comparison.json'}",flush=True)


def arguments():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("test","smoke","sweep","evaluate","replay","compare"))
    parser.add_argument("--split",choices=("val",),default="val")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--mode",choices=MODES,default="topology")
    parser.add_argument("--smoke",type=Path)
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--evaluation",type=Path)
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    if (args.workers<1 or (args.smoke and args.stage!="sweep") or (args.stage=="sweep" and not args.smoke and not args.dry_run)
            or bool(args.selection)!=(args.stage in ("evaluate","replay","compare"))
            or bool(args.evaluation)!=(args.stage in ("replay","compare")) or bool(args.replay)!=(args.stage=="compare")
            or (args.resume and args.stage not in ("sweep","evaluate","replay"))
            or (args.mode!="topology" and args.stage in ("test","smoke","sweep"))):
        parser.error("Require matching stage receipts, validation split, and positive workers")
    return args


def main():
    args=arguments()
    if args.dry_run:
        print(json.dumps(dict(command=[sys.executable,"-m","scripts.sweep_sp_e3",*sys.argv[1:]],cwd=os.getcwd())))
        return
    settings=config(CONFIG if args.mode=="topology" else COMPANION)
    output=run_dir(settings,"shared-sweep" if args.stage=="sweep" else args.stage)
    try:
        if args.stage=="test":
            run_tests(output); return
        validation=Validation()
        if args.stage=="smoke":
            smoke(validation,output,args,find_tests(settings)); return
        if args.stage=="sweep":
            sweep(validation,output,args,load_smoke(validation,args.smoke)); return
        selection=validation.load_selection(args.selection)
        if args.stage=="evaluate":
            evaluate(validation,output,args,selection); return
        evaluation=load_evaluation(validation,args.evaluation,selection,args.selection,args.mode)
        if args.stage=="replay":
            replay(validation,output,args,selection,evaluation)
        else:
            compare(validation,output,args,selection,evaluation)
    except Exception as exc:
        write_json(output/"failure.json",dict(status="BLOCKED",stage=args.stage,error=repr(exc)))
        raise


if __name__=="__main__":
    main()
