"""E2-07 exact plane moments, standalone timings and replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import version
import multiprocessing as mp
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter
import uuid

import numpy as np

from scripts.evaluate_sp_e2_members import point_export
from scripts.evaluate_sp_e2_plane_moments import compare_object, score_mode
from scripts.sp_e0_data import csv_rows, save_json
from scripts.sp_e2_validation import Trial, Validation, config, load_json, read_ids, table
from scripts.sweep_sp_e2 import paired, report_setting as report_shared_setting
from scripts.sweep_sp_e2_members import check_rows, check_run_rows, ids_digest, setting_artifacts, verify_semantic
from scripts.sweep_sp_e2_rms import INSTANCE_KEYS, load_records
from utils.sp_feature_cache import file_sha, encoded, sha

CONFIG = Path("configs/e2/e2_07_plane_moment_rms.yaml")
METHOD = "plane_moment_rms"


@dataclass(frozen=True)
class Reference:
    trial: Trial
    folder: Path


def checked_reference(bundle, settings):
    receipt_path = Path(settings["rms_handoff"])
    if (settings["method"] != METHOD or Path(settings["handoff"]) != bundle.receipt
            or file_sha(bundle.receipt) != settings["handoff_sha256"]
            or file_sha(receipt_path) != settings["rms_handoff_sha256"]
            or ids_digest(bundle.selection_ids) != settings["selection_ids_sha256"]
            or ids_digest(bundle.val_ids) != settings["validation_ids_sha256"]):
        raise ValueError("Frozen experiment inputs differ")
    receipt = load_json(receipt_path)
    selection_path = Path(receipt["selection"]["path"])
    replay_path = Path(receipt["replay"]["path"])
    selection, replay = load_json(selection_path), load_json(replay_path)
    folder = Path(replay["folder"])
    resolved = load_json(selection_path.parent/"resolved_config.json")
    binding = receipt["binding"]
    if (receipt["status"] != "PASS" or receipt["method"] != "member_rms_residual"
            or selection["status"] != "SELECTED" or replay["status"] != "PASS"
            or file_sha(selection_path) != receipt["selection"]["sha256"]
            or file_sha(replay_path) != receipt["replay"]["sha256"]
            or replay["selection_sha256"] != file_sha(selection_path)
            or receipt["settings"] != selection["trial"] or replay["trial"] != selection["trial"]
            or replay["artifacts"] != setting_artifacts(folder)
            or selection["binding"] != binding or binding["handoff"] != file_sha(bundle.receipt)
            or binding["artifacts"] != bundle.artifacts
            or binding["selection_ids_sha256"] != ids_digest(bundle.selection_ids)
            or binding["validation_ids_sha256"] != ids_digest(bundle.val_ids)
            or resolved["selection_protocol"] != bundle.selection
            or resolved["configuration"]["numeric_policy"] != settings["numeric_policy"]
            or any(file_sha(name) != h for name, h in binding["sources"].items())
            or any(version(package) != v for package, v in binding["dependencies"].items())
            or any(file_sha(receipt_path.parent/name) != h for name, h in receipt["artifacts"].items())
            or [r["object_id"] for r in table(folder/"objects.csv")] != bundle.val_ids):
        raise ValueError("Archived E2-03 binding differs")
    return Reference(Trial(**selection["trial"]), folder)



_worker=None


def init_worker(bundle,ids,trial,settings,mode):
    global _worker
    _worker=bundle,bundle.records(ids),trial,settings,mode
    execute_object(0)


def execute_object(index):
    bundle,records,trial,settings,mode=_worker
    start=perf_counter()
    production,sample,points=bundle.read(records,index)
    io_s=perf_counter()-start
    if mode=="paired":
        result,_=compare_object(production,sample,points,trial,settings)
    else:
        setting=Trial(bundle.bandwidth) if mode=="parent_locked" else trial
        result,*_=score_mode(production,sample,points,setting,settings["numeric_policy"],mode)
        result[0]["io_s"]=io_s
        result[0]["end_to_end_s"]=perf_counter()-start
    return result,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def evaluate(bundle,ids,trial,settings,mode,workers):
    start=perf_counter()
    results=[]
    peak=0

    def consume(iterator):
        nonlocal peak
        for i,(result,rss) in enumerate(iterator,1):
            results.append(result)
            peak=max(peak,rss)
            if i%500==0:
                print(f"{mode}: {i}/{len(ids)} objects",flush=True)

    args=bundle,ids,trial,settings,mode
    if workers==1:
        init_worker(*args)
        consume(map(execute_object,range(len(ids))))
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("fork"),
                                 initializer=init_worker,initargs=args) as executor:
            consume(executor.map(execute_object,range(len(ids)),chunksize=4))
    return results,dict(wall_s=perf_counter()-start,workers=workers,max_worker_rss_kib=peak,
                        parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        warmup="first scored object per worker; wall includes worker initialization")


def report_setting(output,trial,name,data):
    metrics=report_shared_setting(output,trial,data)
    rows=[r[0] for r in data]
    costs=("io_s","moment_s","plane_contraction_s","residual_s","kernel_s","aggregation_s","graph_s",
           "eigensolve_s","spectral_features_s","fusion_s","cluster_s","score_s","end_to_end_s")
    metrics["stage_timing_s"]={}
    for key in costs:
        v=np.array([r[key] for r in rows])
        metrics["stage_timing_s"][key]=dict(mean=float(v.mean()),median=float(np.median(v)),
                                           p95=float(np.quantile(v,.95)),sum=float(v.sum()))
    for key in ("candidate_point_pairs","plane_point_pairs_avoided","plane_node_pairs"):
        metrics[key]=sum(r[key] for r in rows)
    save_json(output/"summary.json",dict(method=name,trial=asdict(trial),**metrics))
    return metrics


def verify_controls(bundle,ids,exact,parent,ref):
    verify_semantic(bundle,parent)
    archive={r[0]["object_id"]:r for r in load_records(ref.folder,bundle.val_ids)}
    expected=[archive[oid] for oid in ids]
    check_run_rows([r[0] for r in exact],[r[0] for r in expected])
    check_rows([i for r in exact for i in r[1]],[i for r in expected for i in r[1]],INSTANCE_KEYS)
    if any(a[2]!=b[2] for a,b in zip(exact,expected)):
        raise ValueError("Explicit E2-03 masks differ from frozen result")


def summarize_errors(rows):
    out={}
    for prefix in ("mean_q","plane_q","nonplane_q","affinity","spectral_u","scaled_g"):
        usable=[r for r in rows if r[prefix+"_pairs"]]
        pairs=sum(r[prefix+"_pairs"] for r in usable)
        out[prefix]=dict(comparable_objects=len(usable),skipped_objects=len(rows)-len(usable),pairs=pairs,
            pair_weighted_mae=sum(r[prefix+"_mae"]*r[prefix+"_pairs"] for r in usable)/pairs if pairs else None,
            pair_weighted_rmse=float(np.sqrt(sum(r[prefix+"_rmse"]**2*r[prefix+"_pairs"] for r in usable)/pairs)) if pairs else None,
            max_error=max((r[prefix+"_max"] for r in usable),default=None))
    out.update(active_diff_objects=sum(r["active_diff_nodes"]>0 for r in rows),
               rank_diff_objects=sum(r["rank_diff"]!=0 for r in rows),
               fallback_changed_objects=sum(r["fallback_changed"] for r in rows),
               mean_original_point_ari=float(np.mean([r["partition_ari"] for r in rows])),
               identical_partition_hashes=sum(r["exact_partition_sha256"]==r["moment_partition_sha256"] for r in rows))
    return out


def export_examples(folder,bundle,ids,ref,settings):
    import matplotlib.pyplot as plt

    folder.mkdir()
    records=bundle.records(ids)
    for i,oid in enumerate(ids):
        prod,sample,points=bundle.read(records,i)
        _,predictions=compare_object(prod,sample,points,ref.trial,settings,export=True)
        fig,axes=plt.subplots(1,2,figsize=(7,3))
        for ax,name,pred in zip(axes,("exact","moments"),predictions):
            np.savez_compressed(folder/f"{oid}-{name}.npz",**point_export(pred,prod,sample,points))
            ax.imshow(pred.debug["W"],vmin=0,vmax=1,interpolation="none")
            ax.set_title(name)
        fig.tight_layout()
        fig.savefig(folder/f"{oid}-affinity.png",dpi=110)
        plt.close(fig)


def run(output,bundle,ids,ref,settings,workers,*,examples=False,smoke=False):
    data,timing,metrics={},{},{}
    for mode in ("exact","moments","parent_locked"):
        data[mode],timing[mode]=evaluate(bundle,ids,ref.trial,settings,mode,workers)
        metrics[mode]=report_setting(output/mode,Trial(bundle.bandwidth) if mode=="parent_locked" else ref.trial,mode,data[mode])
    verify_controls(bundle,ids,data["exact"],data["parent_locked"],ref)
    rows,timing["paired_diagnostics"]=evaluate(bundle,ids,ref.trial,settings,"paired",workers)
    for oid,a,b,d in zip(ids,data["exact"],data["moments"],rows):
        if (a[0]["object_id"]!=oid or b[0]["object_id"]!=oid or d["object_id"]!=oid
                or a[2]!=b[2] or a[0]["partition_sha256"]!=d["exact_partition_sha256"]
                or b[0]["partition_sha256"]!=d["moment_partition_sha256"]
                or a[1]!=b[1]):
            raise ValueError("Standalone and paired runs disagree")
        if a[0]["candidate_point_pairs"]!=b[0]["candidate_point_pairs"]+b[0]["plane_point_pairs_avoided"]:
            raise ValueError("Point residual workload does not reconcile")
    csv_rows(output/"equivalence.csv",rows)
    comparisons={}
    for name,reference in (("exact",data["exact"]),("parent",data["parent_locked"])):
        _,comparisons["moments_vs_"+name]=paired(output,data["moments"],reference,"moments_vs_"+name)
    if examples:
        largest=sorted(rows,key=lambda r:r["mean_q_max"] or 0,reverse=True)[:5]
        chosen=ids if smoke else [r["object_id"] for r in largest]
        export_examples(output/"examples",bundle,chosen,ref,settings)
    summary=dict(settings=asdict(ref.trial),objects=len(ids),scores={k:v["miou"] for k,v in metrics.items()},
                 comparisons=comparisons,equivalence=summarize_errors(rows),
                 workload={k:{field:v[field] for field in ("candidate_point_pairs","plane_point_pairs_avoided","plane_node_pairs")}
                           for k,v in metrics.items()},timing=timing)
    save_json(output/"diagnostic_summary.json",summary)
    return summary


def artifact_hashes(output):
    return {str(p.relative_to(output)):file_sha(p) for p in sorted(output.rglob("*")) if p.is_file()}


def replay_matches(output,previous,summary):
    original=load_json(previous/"diagnostic_summary.json")
    for key in ("settings","objects","scores","comparisons","equivalence","workload"):
        if original[key]!=summary[key]:
            raise ValueError(f"E2-07 replay summary differs at {key}")
    for name in summary["scores"]:
        a,b=output/name,previous/name
        check_run_rows(table(a/"objects.csv"),table(b/"objects.csv"))
        check_rows(table(a/"objects.csv"),table(b/"objects.csv"),("object_id","fallback"))
        for filename in ("instances.csv","active_masks.json"):
            if (a/filename).is_file() and file_sha(a/filename)!=file_sha(b/filename):
                raise ValueError(f"E2-07 replay differs for {name}/{filename}")
    if file_sha(output/"equivalence.csv")!=file_sha(previous/"equivalence.csv"):
        raise ValueError("E2-07 replay numerical comparison differs")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("smoke","evaluate","replay"))
    parser.add_argument("--split",choices=("val",),required=True)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--evaluation",type=Path)
    args=parser.parse_args()
    if args.workers<1 or bool(args.evaluation)!=(args.stage=="replay"):
        parser.error("Use positive workers and --evaluation for replay only")
    bundle=Validation()
    settings=config(CONFIG)
    ref=checked_reference(bundle,settings)
    sources=(CONFIG,"run_e2_07.sh","scripts/sweep_sp_e2_plane_moments.py","scripts/evaluate_sp_e2_plane_moments.py",
             "utils/sp_plane_moment_rms.py","scripts/evaluate_sp_e2_sampled.py","scripts/sweep_sp_e2_rms.py")
    binding=dict(method=METHOD,split="val",handoff=file_sha(bundle.receipt),
                 rms_handoff=file_sha(settings["rms_handoff"]),
                 rms_reference={str(ref.folder/name):digest for name,digest in setting_artifacts(ref.folder).items()},
                 sources={str(p):file_sha(p) for p in sources},artifacts=bundle.artifacts,
                 dependencies={p:version(p) for p in ("numpy","scipy","scikit-learn","h5py","torch","matplotlib")},
                 validation_ids_sha256=ids_digest(bundle.val_ids))
    if args.stage=="replay":
        saved=load_json(args.evaluation)
        if (saved["status"]!="PASS" or saved["binding"]!=binding or saved["source"]!="validation_evaluation"
                or any(file_sha(args.evaluation.parent/name)!=digest for name,digest in saved["artifacts"].items())):
            raise ValueError("Invalid E2-07 evaluation binding")
    ids=bundle.val_ids
    if args.stage=="smoke":
        smoke=Path(settings["mean_smoke"])/"smoke_ids.txt"
        ids=read_ids(smoke)
        if len(ids)!=16 or file_sha(smoke)!=settings["smoke_ids_sha256"]:
            raise ValueError("Frozen smoke fixtures differ")
    tag=f"{args.stage}-{os.environ.get('SLURM_JOB_ID','local')}-{uuid.uuid4().hex[:8]}"
    output=Path("results/e2")/settings["run_prefix"]/bundle.lock["experiment"]/f"seed_{bundle.lock['seed']}"/tag
    output.mkdir(parents=True,exist_ok=False)
    print(output,flush=True)
    save_json(output/"provenance.json",dict(binding=binding,argv=sys.argv,python=sys.version,host=platform.node(),
              branch=subprocess.check_output(["git","branch","--show-current"],text=True).strip(),
              commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              working_tree=subprocess.check_output(["git","status","--short"],text=True)))
    save_json(output/"resolved_config.json",dict(configuration=settings,geometry_reference=asdict(ref.trial),
              parent_bandwidth=bundle.bandwidth))
    (output/"scored_ids.txt").write_text("\n".join(ids)+"\n")
    summary=run(output,bundle,ids,ref,settings,args.workers,examples=args.stage!="replay",smoke=args.stage=="smoke")
    if args.stage=="replay":
        replay_matches(output,args.evaluation.parent,summary)
        save_json(output/"E2_07_HANDOFF.json",dict(status="PASS",experiment="E2-07",split="val",binding=binding,
                  evaluation=dict(path=str(args.evaluation),sha256=file_sha(args.evaluation)),summary=summary,
                  artifacts=artifact_hashes(output)))
    else:
        save_json(output/("smoke.json" if args.stage=="smoke" else "evaluation.json"),
                  dict(status="PASS",source="smoke" if args.stage=="smoke" else "validation_evaluation",
                       binding=binding,summary=summary,artifacts=artifact_hashes(output)))
    print(summary["scores"],flush=True)


if __name__=="__main__":
    main()
