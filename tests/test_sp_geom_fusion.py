import unittest
from unittest.mock import patch

import torch

from models.sp_dgcnn import SuperpointDGCNN, neighbors
from models.sp_geom_fusion import GeometryDGCNN


class FusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = GeometryDGCNN()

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
                geometry = torch.randn(1,37,9)
                baseline = self.model(xyz,normal,geometry)
                for channel in (7, 8):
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
        self.assertEqual(len(traces),9)

    def test_dimensions_order_and_gradients(self):
        base = SuperpointDGCNN()
        self.assertEqual(sum(p.numel() for p in self.model.parameters()) -
                         sum(p.numel() for p in base.parameters()), 141152)
        for n in (1,2,5,20,37,100):
            xyz = torch.randn(1,n,3)
            normal = torch.nn.functional.normalize(torch.randn_like(xyz),dim=-1)
            geom = torch.randn(1,n,9)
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
