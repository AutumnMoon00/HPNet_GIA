from pathlib import Path
import unittest

import numpy as np
import torch
import yaml

from experiments.e0_02.losses import losses
from experiments.e0_02.protocol import BASELINE, CONFIG, EXPERIMENT
from models.sp_dgcnn import SuperpointDGCNN
from scripts.sp_e0_data import Records, digest, forward
from utils.sp_losses import losses as uniform_losses


def weighted(out, sample):
    return losses(out, sample, node_weighting="point_count")


class CountWeighting(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.out = {key: torch.randn(1, 5, width, dtype=torch.float64, requires_grad=True)
                    for key, width in (("embedding", 2), ("type_logits", 10), ("param_pred", 22))}
        params = np.full((5, 22), np.nan)
        params[0, :4], params[1, 8:15] = 2., 4.
        self.sample = dict(sp_size=np.array([1, 100, 8, 13, 30]),
                           sp_label_valid=np.array([True, True, True, True, False]),
                           sp_instance_gt=np.array([1, 1, 2, 2, 3]),
                           sp_type_gt=np.array([5, 4, -1, 1, 3]),
                           sp_param_valid=np.array([True, True, False, False, True]),
                           sp_param_gt=params)

    def test_numeric_embedding(self):
        self.sample["sp_label_valid"][:] = [True, True, True, False, False]
        self.sample["sp_size"][:2] = [1, 3]
        self.out["embedding"] = torch.tensor([[[0.], [2.], [2.5], [0.], [0.]]])
        for policy, pull, push in (("uniform", .25, 0.), ("point_count", .125, .5)):
            result = losses(self.out, self.sample, node_weighting=policy)
            self.assertAlmostEqual(result["pull"].item(), pull)
            self.assertAlmostEqual(result["push"].item(), push)

    def test_head_weights_and_masks(self):
        s, out = self.sample, self.out
        # Initially only the first two nodes have eligible type and parameter targets.
        s["sp_type_gt"][3] = -1
        result = weighted(out, s)
        ce = -out["type_logits"][0].log_softmax(-1)
        torch.testing.assert_close(result["type_loss"], (ce[0, 5] + 100 * ce[1, 4]) / 101)
        p = out["param_pred"][0]
        expected = ((p[0, :4]-2).square().mean() + 100*(p[1, 8:15]-4).square().mean()) / 101
        torch.testing.assert_close(result["param_loss"], expected)
        s["sp_type_gt"][3] = 1
        result = weighted(out, s)
        torch.testing.assert_close(result["type_loss"],
                                   (ce[0, 5] + 100*ce[1, 4] + 13*ce[3, 1]) / 114)
        torch.testing.assert_close(result["param_loss"], expected)
        result["total"].backward()
        active = torch.zeros_like(p, dtype=torch.bool)
        active[0, :4] = active[1, 8:15] = True
        torch.testing.assert_close(out["param_pred"].grad[0] != 0, active)
        self.assertEqual(out["type_logits"].grad[0, [2, 4]].abs().sum(), 0)
        self.assertEqual(out["embedding"].grad[0, 4].abs().sum(), 0)

    def test_repeated_row_reference_and_gradients(self):
        out, s = self.out, self.sample
        index = np.repeat(np.arange(len(s["sp_size"])), s["sp_size"])
        repeated = uniform_losses({k: v[:, index] for k, v in out.items()},
                                  {k: v[index] for k, v in s.items()})
        actual = weighted(out, s)
        for key in actual:
            torch.testing.assert_close(actual[key], repeated[key], rtol=1e-10, atol=1e-10)
            def grads(value):
                return torch.autograd.grad(value, tuple(out.values()), retain_graph=True, allow_unused=True)
            for a, b in zip(grads(actual[key]), grads(repeated[key])):
                torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)
        s["sp_size"] *= 7
        torch.testing.assert_close(weighted(out, s), actual)
        s["sp_size"][:] = 7
        torch.testing.assert_close(weighted(out, s), uniform_losses(out, s))
        torch.testing.assert_close(losses(out, s), uniform_losses(out, s), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "node_weighting"):
            losses(out, s, node_weighting="other")

    def test_empty_and_singleton(self):
        self.sample["sp_label_valid"][:] = False
        for value in weighted(self.out, self.sample).values():
            self.assertTrue(value.requires_grad and value.item() == 0)
        self.sample["sp_label_valid"][2] = True
        result = weighted(self.out, self.sample)
        self.assertTrue(all(v.requires_grad and v.item() == 0 for v in result.values()))
        result["total"].backward()

    def test_frozen_protocol(self):
        cfg = yaml.safe_load(CONFIG.read_text())
        ref = yaml.safe_load((BASELINE / "protocol.yaml").read_text())
        self.assertEqual(cfg.pop("experiment"), EXPERIMENT)
        self.assertEqual(ref.pop("experiment"), "e0_01_xyz_n_k8_uniform")
        self.assertEqual(cfg["loss"].pop("node_weighting"), "point_count")
        self.assertEqual(ref["loss"].pop("node_weighting", "uniform"), "uniform")
        self.assertEqual(cfg, ref)
        root = Path(cfg["manifests"])
        archive = BASELINE / "manifests"
        self.assertEqual((root / "SHA256SUMS").read_bytes(), (archive / "SHA256SUMS").read_bytes())
        for line in (archive / "SHA256SUMS").read_text().splitlines():
            expected, name = line.split()
            self.assertEqual(digest(root / name), expected)
            self.assertEqual(digest(archive / name), expected)

    def test_real_object_step(self):
        cfg = yaml.safe_load(CONFIG.read_text())
        data = Records(cfg, "train", ["07954", "19124", "00441"])
        for i in range(len(data)):
            sample = data[i]
            counts = sample["sp_size"]
            self.assertTrue(counts.dtype.kind in "iu" and (counts > 0).all())
            self.assertEqual(counts.shape, (len(sample["sp_centroid"]),))
            np.testing.assert_array_equal(np.bincount(sample["point2sp"]), counts)
        model = SuperpointDGCNN(cfg["k"])
        opt = torch.optim.Adam(model.parameters(), **cfg["adam"])
        out = forward(model, sample, "cpu")
        torch.testing.assert_close(out, forward(model, dict(sample, sp_size=counts[::-1]), "cpu"),
                                   rtol=0, atol=0)
        values = weighted(out, sample)
        self.assertTrue(all(v.isfinite() for v in values.values()))
        values["total"].backward()
        param = model.edges[0][0].weight
        self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in model.parameters()))
        self.assertGreater(param.grad.abs().sum().item(), 0)
        before = param.detach().clone()
        opt.step()
        self.assertFalse(torch.equal(before, param))
