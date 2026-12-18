"""Exercise the frozen adapter, member audit and sidecars on real CPU records."""
import argparse
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.e1_07.data import Records
from scripts.audit_sp_e2_geometry import GeometryAudit
from scripts.sp_e0_data import save_json
from scripts.sp_e2_data import SETTINGS, config, load_parent, object_record, predict, read_ids, state_digest
from utils.sp_e2_prediction_cache import publish, read
from utils.sp_feature_cache import arrays_sha


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    settings=config(SETTINGS)
    parent,cfg,selection,model=load_parent(torch.device("cpu"))
    ids=read_ids(parent/"manifests/validation_subset.txt")[:settings["smoke_objects"]]
    records=Records(cfg,"val",ids)
    before=state_digest(model)
    audit=GeometryAudit(settings)
    stored=0
    count=0
    start=perf_counter()
    with tempfile.TemporaryDirectory(dir=output) as temp:
        for i,oid in enumerate(ids):
            inputs,members,identity,sample=object_record(records,i,{"checkpoint":selection["checkpoint_sha256"],"device":"cpu"})
            outputs=predict(model,inputs,"cpu")
            path=Path(temp)/(oid+".h5")
            publish(path,identity,outputs)
            cached=read(path,identity)
            if arrays_sha(outputs)!=arrays_sha(cached):
                raise ValueError(f"{oid}: CPU round trip differs")
            np.testing.assert_array_equal(cached["pred_type_raw"][members["point2sp"]],
                                          outputs["type_logits"].argmax(-1)[sample["point2sp"]])
            audit.add(oid,members,cached,output)
            stored+=path.stat().st_size
            count+=len(outputs["embedding"])
    elapsed=perf_counter()-start
    audit.finish(output,"val",ids,[])
    after=state_digest(model)
    if before!=after:
        raise ValueError("state changed across CPU fixture")
    save_json(output/"cpu_smoke.json",dict(objects=len(ids),ids=ids,nodes=count,
              bytes=stored,wall_s=elapsed,before=before,after=after,device="cpu"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
