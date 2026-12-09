import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import yaml

from experiments.e0_02.losses import losses
from experiments.e1.data import Records, forward
from experiments.e1.protocol import setup
from models.sp_dgcnn import SuperpointDGCNN
from models.sp_geom_fusion import GeometryDGCNN
from scripts.sp_e0_data import Records as E0Records, forward as e0_forward
from utils.sp_clustering import cluster
from utils.sp_feature_cache import read_cache, transform


class LockedIntegration(unittest.TestCase):
    def test_incompatible_protocol(self):
        config = Path("configs/e1/e1_01_pca_late.yaml")
        spec = yaml.safe_load(config.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"altered.yaml"
            for key, value in (("mask", [1]*9), ("group", "ALL"), ("schema_sha256", "bad"),
                               ("inventory_sha256", "bad"), ("scaler_sha256", "bad"),
                               ("lock_sha256", "bad")):
                path.write_text(yaml.safe_dump(dict(spec, **{key:value})))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    setup(path,Path(tmp)/"run","test",torch.device("cpu"))

    def test_real_cache_masks_checkpoint_and_gradient(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, ids = setup(Path("configs/e1/e1_01_pca_late.yaml"),Path(tmp)/"run","test",torch.device("cpu"))
            objects = [ids["one"][0],"00441"]
            records = Records(cfg,"train",objects)
            old = E0Records(cfg,"train",objects)
            sample = records[0]
            for k,value in old[0].items():
                np.testing.assert_array_equal(sample[k],value)
            parent = Path(json.loads(Path(cfg["reference_lock"]).read_text())["parent"])
            state = torch.load(parent/"best_checkpoint.pt",map_location="cpu",weights_only=True)["model"]
            base = SuperpointDGCNN()
            base.load_state_dict(state,strict=True)
            model = GeometryDGCNN()
            model.load_state_dict({**model.state_dict(),**state},strict=True)
            a = e0_forward(base.eval(),sample,"cpu")
            xyz,normal = [torch.as_tensor(sample[k])[None] for k in ("sp_centroid","sp_normal")]
            b = model.predict_heads(model.encode_nodes(xyz,normal))
            for key in a:
                torch.testing.assert_close(b[key],a[key],rtol=0,atol=0)
            for key,value in losses(a,sample,**cfg["loss"]).items():
                torch.testing.assert_close(value,losses(b,sample,**cfg["loss"])[key])
            np.testing.assert_array_equal(cluster(a["embedding"][0].detach().numpy(),.5),
                                          cluster(b["embedding"][0].detach().numpy(),.5))
            path,identity,digest = records.index["train",sample["object_id"]]
            raw = read_cache(path,json.loads(identity),digest)["sp_geom_raw"]
            for mask in (cfg["mask"],[0]*9):
                altered = raw.copy()
                altered[:,np.array(mask)==0] += 100
                x,y = [transform(r,records.scaler,mask) for r in (raw,altered)]
                np.testing.assert_array_equal(x,y)
                self.assertFalse(x[:,np.array(mask)==0].any())
                first = model(xyz,normal,torch.from_numpy(x)[None])
                other = model(xyz,normal,torch.from_numpy(y)[None])
                self.assertTrue(all(torch.equal(first[k],other[k]) for k in first))
            large = records[1]
            torch.manual_seed(42)
            model = GeometryDGCNN().train()
            loss = sum(losses(forward(model,r,"cpu"),r,**cfg["loss"])["total"]
                       for r in (sample,large))
            loss.backward()
            for layer in (model.geometry,model.delta,model.edges, *model.heads.values()):
                grads = [p.grad for p in layer.parameters()]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
                self.assertGreater(sum(float(g.abs().sum()) for g in grads),0)
