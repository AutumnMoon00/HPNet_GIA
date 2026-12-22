"""E2-07 exact plane-moment RMS adapter and equivalence diagnostics."""

from time import perf_counter

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score

from scripts.evaluate_sp_e2 import ObjectPostprocessor
from scripts.evaluate_sp_e2_members import MatrixPostprocessor, score_prediction
from scripts.evaluate_sp_e2_sampled import error_summary
from utils.sp_member_rms import member_mean_squared_residuals, rms_affinity
from utils.sp_plane_moment_rms import plane_moment_residuals
from utils.sp_primitive_geometry import decode_candidates


def processor(production, points, membership, counts, trial, policy, mode, *, export=False):
    if not trial.beta:
        return ObjectPostprocessor(production,policy),None,None
    start=perf_counter()
    kinds,decoded,reasons=decode_candidates(production["pred_type_raw"],production["param_pred"])
    candidates=np.flatnonzero(reasons=="valid")
    if len(reasons)!=len(production["embedding"]):
        raise ValueError("Primitive and embedding rows differ")
    kernel=plane_moment_residuals if mode=="moments" else member_mean_squared_residuals
    args=points,membership,counts,kinds,decoded,candidates
    chunk=dict(point_chunk=policy["point_chunk"],candidate_chunk=policy["candidate_chunk"])
    timings={}
    q=kernel(*args,**chunk,timings=timings)
    tick=perf_counter()
    weights={trial.sigma:rms_affinity(q,trial.sigma)}
    timings["kernel_s"]=perf_counter()-tick
    for key in ("moment_s","plane_contraction_s","plane_point_pairs_avoided","plane_node_pairs"):
        timings.setdefault(key,0)
    proc=MatrixPostprocessor(production,policy,candidates,reasons,weights,perf_counter()-start,timings)
    full=None
    if export:
        full=kernel(*args,**chunk,all_sources=True)
        full[candidates]=q
    return proc,q,full


def score_mode(production,sample,points,trial,policy,mode,*,export=False):
    start=perf_counter()
    proc,q,full=processor(production,points,sample["point2sp"],sample["sp_size"],trial,policy,mode,export=export)
    pred=proc.predict(trial)
    record=score_prediction(pred,production,sample,start)
    for key in ("moment_s","plane_contraction_s","plane_point_pairs_avoided","plane_node_pairs"):
        record[0].setdefault(key,0)
    if export and trial.beta:
        pred.debug=proc.debug_matrices(trial.sigma,rms_affinity(full,trial.sigma))
        pred.debug.update(mean_q=full,mean_q_source_ids=np.arange(len(full)),mean_q_target_ids=proc.candidates)
    return record,pred,proc,q


def compare_object(production,sample,points,trial,settings,*,export=False):
    policy=settings["numeric_policy"]
    a,p,left,q_left=score_mode(production,sample,points,trial,policy,"exact",export=export)
    b,q,right,q_right=score_mode(production,sample,points,trial,policy,"moments",export=export)
    if not np.array_equal(p.valid,q.valid) or not np.array_equal(left.candidates,right.candidates):
        raise ValueError("Candidate eligibility differs")
    kinds,_,_=decode_candidates(production["pred_type_raw"],production["param_pred"])
    planes=kinds[left.candidates]==1
    w_left,w_right=left.weights[trial.sigma],right.weights[trial.sigma]
    oid=sample["object_id"]
    for first,second,what in ((q_left,q_right,"mean squared residual"),(w_left,w_right,"affinity")):
        if not np.allclose(first,second,atol=settings["matrix_atol"],rtol=settings["matrix_rtol"]):
            raise ValueError(f"{oid}: {what} differs beyond tolerance")
    d=dict(object_id=oid,exact_partition_sha256=a[0]["partition_sha256"],
           moment_partition_sha256=b[0]["partition_sha256"],
           active_diff_nodes=int((p.active^q.active).sum()),
           active_diff_points=int(sample["sp_size"][p.active^q.active].sum()),
           rank_diff=q.diagnostics["rank"]-p.diagnostics["rank"],
           fallback_changed=p.diagnostics["fallback"]!=q.diagnostics["fallback"],
           partition_ari=float(adjusted_rand_score(p.labels[sample["point2sp"]],q.labels[sample["point2sp"]])))
    for name,error in (("mean_q",abs(q_left-q_right)),("plane_q",abs(q_left[:,planes]-q_right[:,planes])),
                       ("nonplane_q",abs(q_left[:,~planes]-q_right[:,~planes])),("affinity",abs(w_left-w_right))):
        d.update(error_summary(error,name))
    common=p.active&q.active
    if p.geometry is None or q.geometry is None or common.sum()<2:
        u_error=g_error=np.empty(0)
        d["spectral_skip"]="degenerate_or_insufficient_common_support"
    else:
        u_left=pdist(left.embeddings[trial.sigma,trial.k][0][common])
        u_right=pdist(right.embeddings[trial.sigma,trial.k][0][common])
        g_left=pdist(p.geometry[common])
        g_right=pdist(q.geometry[common])
        for x,y,label in ((u_left,u_right,"spectral"),(g_left,g_right,"scaled geometry")):
            if not np.allclose(x,y,atol=settings["spectral_tol"],rtol=settings["spectral_tol"]):
                raise ValueError(f"{oid}: {label} distances differ beyond tolerance")
        u_error,g_error=abs(u_left-u_right),abs(g_left-g_right)
        d["spectral_skip"]=""
    d.update(error_summary(u_error,"spectral_u"))
    d.update(error_summary(g_error,"scaled_g"))
    if d["active_diff_nodes"] or d["rank_diff"] or d["fallback_changed"] or d["partition_ari"]!=1.:
        raise ValueError(f"{oid}: E2-07 changed graph or partition: {d}")
    if a[1]!=b[1]:
        raise ValueError(f"{oid}: matched instance scores differ")
    return d, (p,q) if export else None
