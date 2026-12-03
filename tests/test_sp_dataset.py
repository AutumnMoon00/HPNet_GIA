import unittest

import numpy as np
import torch
import yaml

from models.sp_dgcnn import SuperpointDGCNN
from scripts.sp_e0_data import CONFIG, Records, forward
from utils.sp_losses import losses


class RealObjects(unittest.TestCase):
    def test_source_order_cache_and_real_step(self):
        cfg = yaml.safe_load(CONFIG.read_text())
        data = Records(cfg, "train", ["07954", "19124", "00441"])
        self.assertEqual(len(data.benchmark(range(3))), 3)
        model = SuperpointDGCNN()
        optimizer = torch.optim.Adam(model.parameters())
        for i, m in enumerate((6, 102, 562)):
            s = data[i]
            self.assertEqual(s["sp_centroid"].shape, (m, 3))
            self.assertEqual(s["sp_normal"].dtype, np.float32)
            self.assertTrue(np.isfinite(s["sp_centroid"]).all() and np.isfinite(s["sp_normal"]).all())
            np.testing.assert_array_equal(np.bincount(s["point2sp"]), s["sp_size"])
            self.assertEqual(np.arange(m)[s["point2sp"]].shape, s["orig_instance_gt"].shape)
            out = forward(model, s, torch.device("cpu"))
            saved = model.edges[0][0].weight.detach().clone()
            optimizer.zero_grad()
            losses(out, s)["total"].backward()
            grad = model.edges[0][0].weight.grad
            self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)
            optimizer.step()
            self.assertFalse(torch.equal(saved, model.edges[0][0].weight))
