import csv
import json
import tempfile
from pathlib import Path
import unittest

import numpy as np
import yaml
from unittest.mock import patch

import torch

from models.sp_dgcnn import SuperpointDGCNN, neighbors
from models.sp_geom_fusion import GeometryDGCNN
from models.sp_geom_multiscale_fusion import MultiscaleGeometryDGCNN


class FusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = MultiscaleGeometryDGCNN()

    def test_graphs_and_shared_features(self):
        xyz, normal = torch.randn(1,37,3), torch.randn(1,37,3)
        normal = torch.nn.functional.normalize(normal, dim=-1)
        traces = []
        def capture(*args):
            idx = neighbors(*args)
            traces.append(idx.clone())
            return idx
        shared = []
        hook = self.model.trunk.register_forward_hook(lambda m, args, out: shared.append(out.detach().clone()))
        try:
            with patch("models.sp_geom_fusion.neighbors", side_effect=capture):
                geometry = torch.randn(1,37,13)
                baseline = self.model(xyz,normal,geometry)
                for channel in range(9,13):
                    with self.subTest(channel=channel):
                        changed = geometry.clone()
                        changed[..., channel] += 1
                        out = self.model(xyz, normal, changed)
                        for original, current in zip(traces[:3], traces[-3:]):
                            self.assertTrue(torch.equal(original, current))
                        self.assertTrue(torch.equal(shared[0], shared[-1]))
                        delta = (baseline["embedding"] - out["embedding"]).abs().max()
                        self.assertGreater(delta.item(), 1e-6)
        finally:
            hook.remove()
        self.assertEqual(len(traces),15)

    def test_dimensions_order_and_gradients(self):
        base = SuperpointDGCNN()
        self.assertEqual(sum(p.numel() for p in self.model.parameters()) -
                         sum(p.numel() for p in base.parameters()), 141280)
        for n in (1,2,5,20,37,100):
            xyz = torch.randn(1,n,3)
            normal = torch.nn.functional.normalize(torch.randn_like(xyz),dim=-1)
            geom = torch.randn(1,n,13)
            out = self.model(xyz,normal,geom)
            for key,w in (("embedding",128),("type_logits",10),("param_pred",22)):
                self.assertEqual(tuple(out[key].shape),(1,n,w))
                self.assertTrue(torch.isfinite(out[key]).all())
            self.model.zero_grad()
            sum(x.square().mean() for x in out.values()).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters()))
            order = torch.randperm(n)
            permuted = self.model(xyz[:,order],normal[:,order],geom[:,order])
            for key in out:
                torch.testing.assert_close(permuted[key],out[key][:,order],rtol=3e-4,atol=2e-5)

    def test_seed_and_localoff(self):
        from utils.sp_local_feature_cache import SCHEMA_SHA, assemble
        from utils.sp_local_surface_variation import LOCAL_NAMES, SCHEMA
        torch.manual_seed(42)
        other = MultiscaleGeometryDGCNN()
        self.assertEqual(sum(p.numel() for p in other.parameters()),1461120)
        for key, tensor in self.model.state_dict().items():
            self.assertTrue(torch.equal(tensor,other.state_dict()[key]))
        xyz = torch.randn(1,20,3)
        normal = torch.nn.functional.normalize(torch.randn_like(xyz),dim=-1)
        scaler = dict(names=LOCAL_NAMES,schema_sha256=SCHEMA_SHA,constant=[False]*4,
                      inactive=[False]*4,mean=[.1]*4,std=[.2]*4)
        outputs = []
        for val,missing in ((0,True),(.25,False)):
            p = dict(raw=np.full((20,4),val,"f4"),missing=np.full((20,2),missing))
            geom = assemble(np.zeros((20,9),"f4"),p,scaler,SCHEMA["masks"]["localoff"])
            outputs.append(self.model(xyz,normal,torch.from_numpy(geom)[None]))
        for key in outputs[0]:
            self.assertTrue(torch.equal(outputs[0][key],outputs[1][key]))

    def test_e1_04_parity_and_real_backward(self):
        from experiments.e1.data import Records, forward
        from experiments.e1_06.protocol import LATE_RUN, late_protocol
        from experiments.e0_02.losses import losses
        from utils.sp_clustering import cluster
        cfg = late_protocol()
        base = GeometryDGCNN()
        state = torch.load(LATE_RUN/"best_checkpoint.pt",map_location="cpu",weights_only=True)["model"]
        base.load_state_dict(state)
        weight = torch.zeros(32,13)
        weight[:,:9] = state["geometry.0.weight"]
        self.model.load_state_dict(dict(state, **{"geometry.0.weight":weight}))
        sample = Records(cfg,"train",["00441"])[0]
        self.assertGreater(len(sample["geom"]),500)
        rng = np.random.default_rng(42)
        local = rng.normal(size=(len(sample["geom"]),4)).astype("f4")
        extended = dict(sample, geom=np.column_stack((sample["geom"],local)))
        base_out, new_out = forward(base,sample,"cpu"), forward(self.model,extended,"cpu")
        for key in base_out:
            torch.testing.assert_close(base_out[key],new_out[key],atol=2e-5,rtol=3e-4)
        old_loss, new_loss = (losses(o,sample,**cfg["loss"]) for o in (base_out,new_out))
        for key in old_loss:
            torch.testing.assert_close(old_loss[key],new_loss[key],atol=2e-5,rtol=3e-4)
        new_loss["total"].backward()
        self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in self.model.parameters()))
        partitions = [cluster(o["embedding"][0].detach().numpy(),.5) for o in (base_out,new_out)]
        np.testing.assert_array_equal(*partitions)

    def test_paired_report_fixture(self):
        from experiments.e1_06.protocol import LATE_RUN, late_protocol, frozen_lock
        from experiments.e1_07.compare import paired_results, reports
        cfg = late_protocol()
        sel = json.loads((LATE_RUN/"selection.json").read_text())
        args = (LATE_RUN,LATE_RUN,"val",[cfg,cfg],[sel,sel],frozen_lock())
        objects, instances = paired_results(*args)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            examples, delta = reports(out,objects,instances,.1)
            self.assertEqual(delta,0)
            self.assertTrue(examples)
            self.assertTrue((out/"paired_changes.png").exists())
        with self.assertRaisesRegex(ValueError,"full-run"):
            paired_results(*args[:4],[sel,dict(sel,mode="pilot")],args[-1])
        with self.assertRaisesRegex(ValueError,"split"):
            paired_results(*args[:2],"test",*args[3:],directories=[LATE_RUN/"full_validation"]*2)

    def test_adapter_and_saved_identity(self):
        from experiments.e1 import data as base
        from experiments.e1_06.protocol import late_protocol
        from experiments.e1_07.data import Records
        from experiments.e1_07.protocol import ACTIVE, LOCALOFF, ROOT, resolve
        audits = sorted(ROOT.glob("smoke-*/PASS"))
        if not audits:
            self.skipTest("requires completed real-object extraction smoke")
        audit = audits[-1].parent
        configs = [resolve(Path(f"configs/e1/{name}.yaml"),audit)[0] for name in (ACTIVE,LOCALOFF)]
        oid = json.loads((audit/"selected_ids.json").read_text())["val"][0]
        records = [Records(cfg,"val",[oid])[0] for cfg in configs]
        nine = base.Records(late_protocol(),"val",[oid])[0]["geom"]
        for sample in records:
            np.testing.assert_array_equal(sample["geom"][:,:9],nine)
        np.testing.assert_array_equal(records[1]["geom"][:,9:],0)
        self.assertTrue(np.any(records[0]["geom"][:,9:]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"bad.yaml"
            for change in (dict(mask=[1]*9),dict(scales=[8,16]),dict(local_scaler_sha256="bad"),
                           dict(architecture="wrong"),dict(inventory_sha256="bad")):
                path.write_text(yaml.safe_dump(dict(configs[0],**change)))
                with self.assertRaises(ValueError):
                    resolve(path)

    def test_checkpoint_contract_rejections(self):
        from experiments.e1_07.protocol import load_selected, contract
        from utils.sp_feature_cache import file_sha
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run/"manifests").mkdir()
            (run/"manifests/SHA256SUMS").write_text("manifest bundle")
            (run/"manifests/ten.txt").write_text("a\nb\n")
            cfg = {key:"digest" for key in ("inventory_sha256","local_inventory_sha256","schema_sha256",
                   "composite_sha256","lock_sha256","local_scaler_sha256","scaler_sha256")}
            cfg.update(experiment="example",schema="schema",architecture="architecture",mask=[1]*13,
                       scales=[8,24],audit_mode="smoke",stages={"smoke":{"validation":"ten"}})
            (run/"protocol.yaml").write_text(yaml.safe_dump(cfg))
            sel = dict(mode="smoke",bandwidth=.5,epoch=1,selection_manifest="ten")
            ckpt = dict(sel,contract=contract(cfg),protocol=cfg,ordered_manifests={"ten":["a","b"]},
                        protocol_sha256=file_sha(run/"protocol.yaml"),
                        manifest_sha256=file_sha(run/"manifests/SHA256SUMS"))
            path = run/"best_checkpoint.pt"
            for change in ({},{"ordered_manifests":{"ten":["b","a"]}},{"protocol_sha256":"bad"},
                           {"contract":dict(contract(cfg),mask=[0]*13)},{"manifest_sha256":"bad"},
                           {"contract":dict(contract(cfg),local_scaler_sha256="changed")}):
                torch.save(dict(ckpt,**change),path)
                (run/"selection.json").write_text(json.dumps(dict(sel,checkpoint_sha256=file_sha(path))))
                if change:
                    with self.assertRaises(ValueError):
                        load_selected(run,cfg,"cpu")
                else:
                    load_selected(run,cfg,"cpu")

    def test_allowed_comparisons(self):
        from experiments.e1_06.protocol import late_protocol
        from experiments.e1_07.compare import validate_pair
        from experiments.e1_07.protocol import ACTIVE, LOCALOFF
        ref = late_protocol()
        active = dict(ref, experiment=ACTIVE, architecture="wider", mask=[1]*13,
                      schema_sha256="local", local_inventory_sha256="same")
        off = dict(active, experiment=LOCALOFF, mask=[1]*9+[0]*4)
        for cfgs in ((off,active),(ref,active),(ref,off)):
            validate_pair(cfgs)
        for cfgs in ((active,off),(active,active),(dict(off,local_inventory_sha256="wrong"),active),
                     (ref,dict(active,scaler_sha256="wrong")),(ref,dict(active,adam={})),(ref,dict(off,loss={}))):
            with self.assertRaises(ValueError):
                validate_pair(cfgs)
