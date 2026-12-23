"""Complete the selected E3-02 validation and pair it with the verified E3-01 run."""
import argparse
import json
import os
import sys
from pathlib import Path

from scripts.audit_sp_e3 import inventory, run_dir, write_json
from scripts.e3_00_reference import atomic_publish, bound, verify_artifacts
from scripts.sp_e2_data import config, table
from scripts.sp_e2_validation import load_json
from scripts.sp_e3_validation import COMPANION, Trial, Validation, selected_trials
from scripts.sweep_sp_e3 import evaluate, replay, load_evaluation, run_binding, paired, example
from utils.sp_feature_cache import file_sha


TOPOLOGY = Path("results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/compare-local-b057a1b3/E3_01_HANDOFF.json")
TOPOLOGY_SHA = "7587445844c96f7319af0ca4608f85a85e9df8d11ed60b884a63b3522815ac29"
SOURCES = (Path("scripts/complete_sp_e3.py"), Path("run_e3_02.sh"))


def completion_binding():
    return dict(topology_handoff=bound(TOPOLOGY, TOPOLOGY_SHA), sources={str(p):file_sha(p) for p in SOURCES})


def check_replay(validation, selection, selection_path, evaluation_path, replay_path, mode):
    expected=validation.stage_binding("replay",validation.val_ids,selected_trials(selection,mode),
                                      selection=bound(selection_path),evaluation=bound(evaluation_path))
    receipt=load_json(replay_path)
    if receipt["status"]!="PASS" or receipt["binding"]!=expected or receipt["mode"]!=mode:
        raise ValueError(f"Invalid {mode} validation replay")
    verify_artifacts(receipt["artifacts"])
    validation.add_graph_inventory(receipt["graph_manifest"],validation.val_ids)
    return receipt


def open_topology():
    binding=completion_binding()
    topology=load_json(TOPOLOGY)
    if topology["status"]!="PASS" or topology["experiment"]!="E3-01" or topology["split"]!="val":
        raise ValueError("Invalid E3-01 handoff")
    verify_artifacts(topology["artifacts"])
    verify_artifacts({key:topology[key] for key in ("reference","e3_00_handoff","common_selection","selection_handoff",
                                                     "evaluation","replay","comparison","graph_manifest")})
    validation=Validation()
    selection_path=Path(topology["common_selection"]["path"])
    selection=validation.load_selection(selection_path)
    if topology["selected"]!=selection["selected"]["topology"]:
        raise ValueError("E3-01 selection changed")
    top=Trial(**selection["selected"]["topology"]["trial"])
    boundary=Trial(**selection["selected"]["boundary_normal"]["trial"])
    if (top.gamma,top.bandwidth)!=(boundary.gamma,boundary.bandwidth):
        raise ValueError("The matched operating point requires an additional topology replay")
    evaluation_path=Path(topology["evaluation"]["path"])
    replay_path=Path(topology["replay"]["path"])
    evaluation=load_evaluation(validation,evaluation_path,selection,selection_path,"topology")
    check_replay(validation,selection,selection_path,evaluation_path,replay_path,"topology")
    if topology["graph_manifest"]!=evaluation["graph_manifest"] or len(validation.known_graphs)!=len(validation.val_ids):
        raise ValueError("Incomplete trusted E3-01 graph cache")
    # Every validation worker must now read the exact previously verified graph file.
    return validation,topology,selection_path,selection,binding


def same_graphs_and_masks(validation, topology, evaluation, args, selection):
    def graph_rows(receipt):
        return table(Path(receipt["graph_manifest"]["path"]))
    one,two=graph_rows(topology),graph_rows(evaluation)
    if [r["object_id"] for r in one]!=validation.val_ids or [r["object_id"] for r in two]!=validation.val_ids:
        raise ValueError("Graph manifest ordering changed")
    for a,b in zip(one,two):
        if any(a[k]!=b[k] for k in a if k!="reused") or b["reused"]!="True":
            raise ValueError(f"E3 modes used different graph sidecars: {a['object_id']}")
    top=Trial(**selection["selected"]["topology"]["trial"])
    boundary=Trial(**selection["selected"]["boundary_normal"]["trial"])
    top_folder=Path(topology["evaluation"]["path"]).parent
    bnd_folder=args.evaluation.parent
    if load_json(top_folder/top.id/"active_masks.json")!=load_json(bnd_folder/boundary.id/"active_masks.json"):
        raise ValueError("E3 active topology masks differ")
    for trial in selected_trials(selection,"boundary_normal")[1:]:
        for key in ("partitions.json","instances.csv","active_masks.json"):
            if file_sha(top_folder/trial.id/key)!=file_sha(bnd_folder/trial.id/key):
                raise ValueError("Reference predictions differ between E3 modes")
    for a,b in zip(table(top_folder/"spectral_diagnostics.csv"),table(bnd_folder/"spectral_diagnostics.csv")):
        if any(a[k]!=b[k] for k in ("object_id","J","dmax","s_F")):
            raise ValueError("Shared spectral context differs on full validation")
    return top_folder,bnd_folder


def decide_method(scores):
    """Full validation decides deployment; an exact tie favors the simpler reference."""
    if set(scores)!={"reference","topology","boundary_normal"}:
        raise ValueError("Incomplete E3 validation scores")
    order={"reference":0,"topology":1,"boundary_normal":2}
    return min(scores,key=lambda mode:(-scores[mode],order[mode]))


def compare_modes(validation,output,args,topology,selection,evaluation):
    rerun=check_replay(validation,selection,args.selection,args.evaluation,args.replay,"boundary_normal")
    top_folder,bnd_folder=same_graphs_and_masks(validation,topology,evaluation,args,selection)
    if any(str(g["reused"])!="True" for g in table(Path(rerun["graph_manifest"]["path"]))):
        raise ValueError("Independent replay unexpectedly rebuilt a graph")
    selected,locked,control=selected_trials(selection,"boundary_normal")[0],Trial("reference",0.,.5),Trial(**selection["selected"]["reference"]["trial"])
    top=Trial(**selection["selected"]["topology"]["trial"])
    binding=validation.stage_binding("compare",validation.val_ids,selected_trials(selection,"boundary_normal"),
                                     selection=bound(args.selection),evaluation=bound(args.evaluation),replay=bound(args.replay),topology=bound(TOPOLOGY))
    run_binding(output,binding,validation,args)
    vs_locked,rows=paired(output/"paired",bnd_folder/selected.id,bnd_folder/locked.id,"vs_locked")
    vs_control,_=paired(output/"paired",bnd_folder/selected.id,bnd_folder/control.id,"vs_bw_control")
    vs_top,top_rows=paired(output/"paired",bnd_folder/selected.id,top_folder/top.id,"vs_topology_matched_and_independent")
    labels={"reference":load_json(bnd_folder/locked.id/"partitions.json"),
            "topology":load_json(top_folder/top.id/"partitions.json"),
            "boundary_normal":load_json(bnd_folder/selected.id/"partitions.json")}
    gains=sorted((r for r in rows if r["delta_pp"] is not None and r["delta_pp"]>0),key=lambda r:(-r["delta_pp"],r["object_id"]))[:3]
    losses=sorted((r for r in rows if r["delta_pp"] is not None and r["delta_pp"]<0),key=lambda r:(r["delta_pp"],r["object_id"]))[:3]
    chosen={r["object_id"] for r in gains+losses}
    spline=next((oid for oid in validation.smoke_ids if validation.analytic[oid]["all_spline"]=="True"),None)
    if spline: chosen.add(spline)
    for oid in sorted(chosen):
        example(validation,output,oid,{name:values[oid] for name,values in labels.items()})
    comparisons=dict(vs_locked=vs_locked,vs_bw_control=vs_control,vs_topology_matched_and_independent=vs_top,
                     identical_graphs=len(validation.val_ids),identical_active_masks=len(validation.val_ids),examples=sorted(chosen))
    atomic_publish(output/"comparison.json",dict(status="PASS",binding=binding,comparisons=comparisons,artifacts=inventory(output)))
    scores={"reference":load_json(bnd_folder/control.id/"summary.json")["miou"],
            "topology":load_json(top_folder/top.id/"summary.json")["miou"],
            "boundary_normal":load_json(bnd_folder/selected.id/"summary.json")["miou"]}
    winner=decide_method(scores)
    decision=dict(status="FROZEN",split="val",objects=len(validation.val_ids),scores=scores,deployable=winner,
                  selection=bound(args.selection),topology_handoff=bound(TOPOLOGY),boundary_evaluation=bound(args.evaluation),
                  boundary_replay=bound(args.replay),comparison=bound(output/"comparison.json"),
                  reference=validation.artifacts["reference_lock"],selected=selection["selected"],
                  test_manifest=validation.binding["assets"]["test_manifest_identity"],
                  rationale="Maximum full-validation mean object mIoU; exact ties favor the simpler reference, then topology.")
    atomic_publish(output/"validation_decision.json",decision)
    handoff=dict(status="PASS",experiment="E3-02",split="val",reference=validation.artifacts["reference_lock"],
                 e3_00_handoff=validation.artifacts["handoff"],topology_handoff=bound(TOPOLOGY),common_selection=bound(args.selection),
                 evaluation=bound(args.evaluation),replay=bound(args.replay),comparison=bound(output/"comparison.json"),
                 graph_manifest=evaluation["graph_manifest"],selected=selection["selected"]["boundary_normal"],
                 trials=evaluation["trials"],comparisons=comparisons,validation_decision=bound(output/"validation_decision.json"),
                 artifacts=inventory(output),pending=["held-out"])
    atomic_publish(output/"E3_02_HANDOFF.json",handoff)
    print(f"PASS E3-02 handoff: {output/'E3_02_HANDOFF.json'}; validation decision: {winner}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("test","evaluate","replay","compare"))
    parser.add_argument("--split",choices=("val",),default="val")
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--evaluation",type=Path)
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    if (args.workers<1 or bool(args.evaluation)!=(args.stage in ("replay","compare"))
            or bool(args.replay)!=(args.stage=="compare") or (args.resume and args.stage not in ("evaluate","replay"))):
        parser.error("Require matching validation stage receipts and positive workers")
    if args.dry_run:
        print(json.dumps(dict(command=[sys.executable,"-m","scripts.complete_sp_e3",*sys.argv[1:]],cwd=os.getcwd())))
        return
    if args.stage=="test":
        open_topology()
        print("PASS verified E3-01 handoff, shared selection and complete graph cache inventory",flush=True)
        return
    validation,topology,args.selection,selection,completion=open_topology()
    args.mode="boundary_normal"
    output=run_dir(config(COMPANION),args.stage)
    try:
        atomic_publish(output/"completion_binding.json",completion)
        if args.stage=="evaluate":
            evaluate(validation,output,args,selection)
        else:
            if load_json(args.evaluation.parent/"completion_binding.json")!=completion:
                raise ValueError("Changed E3-02 completion binding")
            evaluation=load_evaluation(validation,args.evaluation,selection,args.selection,args.mode)
            if args.stage=="replay":
                replay(validation,output,args,selection,evaluation)
            else:
                if load_json(args.replay.parent/"completion_binding.json")!=completion:
                    raise ValueError("Changed E3-02 replay completion binding")
                compare_modes(validation,output,args,topology,selection,evaluation)
    except Exception as exc:
        write_json(output/"failure.json",dict(status="BLOCKED",stage=args.stage,error=repr(exc)))
        raise


if __name__=="__main__":
    main()
