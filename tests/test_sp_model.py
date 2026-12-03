import unittest

import torch

from models.sp_dgcnn import SuperpointDGCNN, neighbors


class GraphTests(unittest.TestCase):
    def test_normal_aware_first_graph(self):
        xyz = torch.tensor([[[0., 0, 0], [1., 0, 0], [1.5, 0, 0]]])
        normals = torch.tensor([[[0., 0, 1], [0., 0, -1], [0., 0, 1]]])
        self.assertEqual(neighbors(xyz, 1)[0, 0].item(), 1)
        self.assertEqual(neighbors(xyz, 1, normals)[0, 0].item(), 2)

    def test_variable_graph(self):
        model = SuperpointDGCNN().train()
        for m in (1, 2, 5, 20, 100):
            xyz = torch.zeros(1, m, 3)
            ids = neighbors(xyz, 8, xyz)
            self.assertEqual(ids.shape, (1, m, max(1, min(m-1, 8))))
            self.assertTrue(((ids >= 0) & (ids < m)).all())
            if m > 1:
                self.assertFalse((ids == torch.arange(m)[None, :, None]).any())
            out = model(xyz, xyz)
            for name, width in [("embedding", 128), ("type_logits", 10), ("param_pred", 22)]:
                self.assertEqual(out[name].shape, (1, m, width))
                self.assertTrue(out[name].isfinite().all())
            sum(t.square().mean() for t in out.values()).backward()

    def test_order_and_feature_only_forward(self):
        torch.manual_seed(42)
        model = SuperpointDGCNN()
        xyz = torch.randn(1, 37, 3)
        normal = torch.nn.functional.normalize(torch.randn_like(xyz), dim=-1)
        order = torch.randperm(37)
        sample = dict(xyz=xyz, normal=normal, gt=torch.arange(37), purity=0.1, size=9)
        ref = model(sample["xyz"], sample["normal"])
        sample.update(gt=torch.zeros(37), purity=1, size=1)
        repeat = model(sample["xyz"], sample["normal"])
        permuted = model(xyz[:, order], normal[:, order])
        for key in ref:
            torch.testing.assert_close(ref[key], repeat[key], rtol=0, atol=0)
            torch.testing.assert_close(ref[key][:, order], permuted[key], atol=2e-5, rtol=2e-5)
