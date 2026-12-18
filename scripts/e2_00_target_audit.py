"""Check ABC target coordinate conventions using the frozen training calibration IDs."""
import argparse
from pathlib import Path

import h5py
import numpy as np

from scripts.sp_e0_data import csv_rows, save_json
from scripts.sp_e2_data import REFERENCE, SETTINGS, calibration_ids, config, read_ids
from utils.sp_primitive_geometry import SLICES, primitive_squared_residual


def audit(output):
    parent=Path(config(REFERENCE)["parent"])
    cfg=config(parent/"protocol.yaml")
    ids=calibration_ids(read_ids(parent/"manifests/train.txt"),config(SETTINGS))
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    extents=[]
    for oid in ids:
        with h5py.File(Path(cfg["original_root"])/(oid+".h5")) as f:
            points,labels,kinds,params=(f[k][()] for k in ("points","labels","prim","T_param"))
        extents.append(float(np.ptp(points,axis=0).max()))
        for label in np.unique(labels[labels>=0]):
            mask=labels==label
            kind=int(kinds[mask][0])
            if kind not in SLICES or not np.all(kinds[mask]==kind):
                continue
            targets=params[mask,SLICES[kind]]
            p=targets[0].astype(float)
            if not np.isfinite(targets).all() or not np.allclose(targets,p) or not np.any(p):
                continue
            first_norm=float(np.linalg.norm(p[:3]))
            alternate_cone_rms = None
            if kind == 3 and first_norm > 1e-8:
                # Diagnostic probe only. Never feed target parameters to the predictor.
                alternate = np.r_[p[3:6], p[:3]/first_norm, p[-1]]
                alternate_cone_rms = float(np.sqrt(primitive_squared_residual(
                    points[mask],kind,alternate[None]).mean()))
            direction=p[3:6] if kind==3 else p[:3]
            norm=float(np.linalg.norm(direction))
            if kind!=5:
                if norm<=1e-8:
                    continue
                direction/=norm
                if kind==1:
                    p[3]/=norm
            residual=primitive_squared_residual(points[mask],kind,p[None])
            rows.append(dict(object_id=oid,instance=int(label),type=kind,points=int(mask.sum()),
                first_norm=first_norm,direction_norm=norm,last_parameter=p[-1],
                member_rms=float(np.sqrt(residual.mean())),axis_first_cone_rms=alternate_cone_rms))
    csv_rows(output/"target_surfaces.csv",rows)
    summary={}
    for kind in SLICES:
        group=[r for r in rows if r["type"]==kind]
        summary[kind]=dict(instances=len(group), median_rms=float(np.median([r["member_rms"] for r in group])) if group else None)
        if kind == 3 and group:
            alternate = [r["axis_first_cone_rms"] for r in group if r["axis_first_cone_rms"] is not None]
            summary[kind]["median_axis_first_cone_rms"] = float(np.median(alternate)) if alternate else None
    save_json(output/"summary.json",dict(train_ids=ids,coordinate_extent_range=[min(extents),max(extents)],target_surfaces=summary))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    audit(parser.parse_args().output)
