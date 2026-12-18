import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from models.sp_geom_multiscale_fusion import MultiscaleGeometryDGCNN
from scripts.audit_sp_e2_geometry import GeometryAudit
from scripts.sp_e2_data import SETTINGS, config, predict, state_digest
from utils.sp_e2_prediction_cache import publish, read
from utils.sp_clustering import cluster


class Integration(unittest.TestCase):
    def test_roundtrip_permutation_and_label_isolation(self):
        rng=np.random.default_rng(42)
        model=MultiscaleGeometryDGCNN(8).eval()
        before=state_digest(model)
        for n in (1,2,5,20,100):
            inputs = {k:rng.normal(size=(n,d)).astype("f4") for k,d in
                      (("sp_centroid",3),("sp_normal",3),("geom",13))}
            inputs["geom"][:,9:]=0
            outputs=predict(model,inputs,"cpu")
            for key, width in (("embedding",128),("type_logits",10),("param_pred",22)):
                self.assertEqual(outputs[key].shape,(n,width))
            altered=dict(inputs,orig_type_gt=np.full(n,-1),sp_param_gt=rng.normal(size=(n,22)),
                         sp_purity=rng.random(n))
            for key, a in predict(model,altered,"cpu").items():
                np.testing.assert_array_equal(a,outputs[key])
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)
                path=folder/"pred.h5"
                identity=dict(nodes=n,split="val")
                publish(path,identity,outputs)
                reread=read(path,identity)
                counts=np.arange(1,n+1)
                membership=np.repeat(np.arange(n),counts)
                points=inputs["sp_centroid"][membership]
                members=dict(points=points,point2sp=membership,counts=counts)
                a=GeometryAudit(config(SETTINGS))
                a.add("fixture",members,reread,folder)
                order=rng.permutation(n)
                row_order=rng.permutation(len(points))
                permuted=dict(points=points[row_order],counts=counts[order],
                              point2sp=np.argsort(order)[membership[row_order]])
                b=GeometryAudit(config(SETTINGS))
                b.add("permuted",permuted,{k:v[order] for k,v in reread.items()},folder)
                self.assertEqual(a.reasons,b.reasons)
                np.testing.assert_allclose(sorted(a.self_rms),sorted(b.self_rms))
                labels=cluster(outputs["embedding"],.5)
                np.testing.assert_array_equal(labels[membership],cluster(reread["embedding"],.5)[membership])
        self.assertEqual(before,state_digest(model))
