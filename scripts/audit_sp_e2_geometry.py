"""Geometry diagnostics on predictions and original members. Labels are joined separately."""
from collections import Counter, defaultdict

import numpy as np

from scripts.sp_e0_data import csv_rows, save_json
from utils.sp_feature_cache import encoded, sha
from utils.sp_primitive_geometry import POLICY, SLICES, decode_candidates, primitive_squared_residual


def evaluate_targets(members, sample, predictions):
    """Label-conditioned validation diagnostics, called after the production audit."""
    membership = members["point2sp"]
    groups = np.split(np.argsort(membership, kind="stable"), members["counts"].cumsum()[:-1])
    kinds, decoded, reasons = decode_candidates(sample["sp_type_gt"], sample["sp_param_gt"])
    predicted, predicted_params, validity = decode_candidates(predictions["pred_type_raw"], predictions["param_pred"])
    rows = []
    for kind in SLICES:
        target_rms, predicted_rms = [], []
        eligible = (kinds == kind) & sample["sp_param_valid"] & (reasons == "valid")
        for node in np.flatnonzero(eligible):
            points = members["points"][groups[node]]
            target_q = primitive_squared_residual(points, kind, decoded[node:node+1, SLICES[kind]])
            target_rms.append(float(np.sqrt(target_q.mean())))
            if predicted[node] == kind and validity[node] == "valid":
                pred_q = primitive_squared_residual(points, kind, predicted_params[node:node+1, SLICES[kind]])
                predicted_rms.append(float(np.sqrt(pred_q.mean())))
        rows.append(dict(object_id=sample["object_id"], geometry_type=kind, target_nodes=len(target_rms),
                         same_valid_predicted_type_nodes=len(predicted_rms),
                         target_median_self_rms=float(np.median(target_rms)) if target_rms else None,
                         correct_type_prediction_median_self_rms=float(np.median(predicted_rms)) if predicted_rms else None))
    return rows


def quantiles(values):
    if not len(values):
        return {}
    return dict(zip(("min","p25","median","p75","p95","max"),
                    np.quantile(values,[0,.25,.5,.75,.95,1]).tolist()))


class GeometryAudit:
    def __init__(self, settings):
        self.settings = settings
        self.values = defaultdict(list)
        self.reasons = Counter()
        self.node_types = Counter()
        self.point_types = Counter()
        self.coverage = []
        self.self_rms = []
        self.example_types = set()

    def add(self, oid, members, arrays, output):
        points, membership, counts = (members[k] for k in ("points","point2sp","counts"))
        raw = arrays["pred_type_raw"]
        kinds, params, reasons = decode_candidates(raw, arrays["param_pred"])
        valid = reasons == "valid"
        for i, reason in enumerate(reasons):
            self.reasons[reason, "nodes"] += 1
            self.reasons[reason, "points"] += int(counts[i])
            for group, kind in (("raw",raw[i]), ("mapped",kinds[i])):
                self.node_types[group,int(kind)] += 1
                self.point_types[group,int(kind)] += int(counts[i])
        order = np.argsort(membership, kind="stable")
        groups = np.split(order, counts.cumsum()[:-1])
        extent = np.ptp(points,axis=0)
        fraction = counts[valid].sum()/len(points)
        self.coverage.append(dict(object_id=oid,M=len(counts),N=len(points),valid_nodes=int(valid.sum()),
            valid_points=int(counts[valid].sum()), valid_point_fraction=fraction,
            all_spline=bool(np.isin(kinds,[2,9]).all()), all_invalid=bool(not valid.any()),
            low_coverage=bool(fraction<self.settings["low_coverage_point_fraction"]),
            extent_x=extent[0],extent_y=extent[1],extent_z=extent[2]))
        cross_rows = np.linspace(0,len(points)-1,min(len(points),self.settings["cross_points_per_object"]),dtype=int)
        for i,(kind,rows) in enumerate(zip(kinds,groups)):
            if kind in SLICES:
                original = arrays["param_pred"][i,SLICES[kind]]
                last_name = {1:"plane_offset",3:"cone_angle_rad",4:"cylinder_radius",5:"sphere_radius"}[kind]
                for key,val in ((last_name,original[-1]),("first_vector_norm",np.linalg.norm(original[:3]))):
                    if np.isfinite(val):
                        self.values[int(kind),key].append(float(val))
                if kind==3:
                    self.values[int(kind),"finite_axis_norm"].extend(
                        [float(np.linalg.norm(original[3:6]))] if np.isfinite(original[3:6]).all() else [])
            if valid[i]:
                q = primitive_squared_residual(points[rows],kind,params[i:i+1,SLICES[kind]])
                rms = float(np.sqrt(q.mean()))
                self.self_rms.append(rms)
                self.values[int(kind),"self_rms"].append(rms)
            if int(kind) not in self.example_types:
                directory = output/"examples"
                directory.mkdir(exist_ok=True)
                np.savez_compressed(directory/f"{oid}-{i}.npz",points=points[rows],original_rows=rows,
                    raw_type=raw[i],geom_type=kind,params=arrays["param_pred"][i],reason=reasons[i])
                self.example_types.add(int(kind))
        for kind in SLICES:
            indices = np.flatnonzero(valid & (kinds==kind))
            for start in range(0,len(indices),self.settings["candidate_chunk"]):
                cols = indices[start:start+self.settings["candidate_chunk"]]
                q = primitive_squared_residual(points[cross_rows],kind,params[cols,SLICES[kind]])
                # Bound reporting memory to 16 reproducible non-self pairs per block.
                distances = np.sqrt(q[membership[cross_rows,None]!=cols])
                if distances.size:
                    take = np.linspace(0,len(distances)-1,min(16,len(distances)),dtype=int)
                    self.values[kind,"sampled_cross_distance"].extend(distances[take].tolist())

    def finish(self, output, split, ids, expected_train):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        csv_rows(output/"coverage.csv",self.coverage)
        csv_rows(output/"candidate_validity.csv",[
            dict(reason=reason,nodes=self.reasons[reason,"nodes"],points=self.reasons[reason,"points"])
            for reason in sorted({k for k,_ in self.reasons} | {"valid","unsupported_spline","unknown_type",
                "unverified_cone_layout","nonfinite_slice","zero_direction","invalid_radius","invalid_angle"})])
        csv_rows(output/"type_histograms.csv",[
            dict(group=group,type_id=k,nodes=self.node_types[group,k],points=self.point_types[group,k])
            for group in ("raw","mapped") for k in range(10)])
        distributions = {f"{kind}/{name}":dict(count=len(values),**quantiles(values))
                         for (kind,name),values in self.values.items()}
        save_json(output/"residual_statistics.json",distributions)
        save_json(output/"decoder_policy.json",POLICY)
        fig, ax = plt.subplots()
        for kind in SLICES:
            values = self.values.get((kind,"self_rms"),[])
            if values:
                ax.hist(values,bins=32,histtype="step",label=str(kind))
        ax.set(xlabel="Member self-RMS (ABC coordinate units)",ylabel="Superpoints")
        if ax.has_data():
            ax.legend(title="Predicted type")
        fig.savefig(output/"self_rms.png")
        plt.close(fig)
        if split=="train" and ids==expected_train:
            positives = [v for v in self.self_rms if v>0 and np.isfinite(v)]
            floor = self.settings["sigma_floor"]
            s0=max(floor,float(np.median(positives)) if positives else floor)
            save_json(output/"sigma_calibration.json",dict(s0=s0,
                positive_nodes=len(positives),floor=floor,used_fixed_fallback=not positives,
                units="original ABC coordinate units",train_ids=ids,decoder=POLICY,
                train_ids_sha256=sha(("\n".join(ids)+"\n").encode()),decoder_sha256=sha(encoded(POLICY)),
                rule="median positive node self-RMS floored at sigma_floor"))
            saturation=[]
            for kind in SLICES:
                d=np.asarray(self.values.get((kind,"sampled_cross_distance"),[]))
                for factor in (.25,.5,1,2,4):
                    affinity=np.exp(-0.5*(d/(factor*s0))**2)
                    saturation.append(dict(type_id=kind,sigma=factor*s0,pairs=len(d),
                                           zero=int((affinity==0).sum()),one=int((affinity==1).sum())))
            csv_rows(output/"cross_affinity_saturation.csv",saturation)
