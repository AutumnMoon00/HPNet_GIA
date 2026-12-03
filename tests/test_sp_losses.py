import unittest

import numpy as np
import torch

from utils.loss_utils import compute_embedding_loss
from utils.sp_losses import losses
from scripts.train_sp_e0 import update


class LossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.out = {k: torch.randn(1, 6, d, requires_grad=True)
                    for k, d in [("embedding", 3), ("type_logits", 10), ("param_pred", 22)]}
        self.sample = dict(sp_instance_gt=np.array([0,0,1,1,2,2]), sp_label_valid=np.ones(6, bool),
                           sp_type_gt=np.array([5,1,4,3,8,-1]), sp_param_valid=np.ones(6, bool),
                           sp_param_gt=np.ones((6,22), np.float32))

    def test_reference_and_uniform(self):
        s = self.sample
        _, pull, push = compute_embedding_loss(self.out["embedding"], torch.tensor(s["sp_instance_gt"])[None])
        current = losses(self.out, s)
        torch.testing.assert_close(current["pull"], pull.squeeze())
        torch.testing.assert_close(current["push"], push.squeeze())
        s.update(sp_size=np.arange(6)+100, sp_purity=np.zeros(6))
        self.assertEqual(current["total"], losses(self.out, s)["total"])

    def test_active_gradients_and_ignore(self):
        self.sample["sp_label_valid"][1] = False
        result = losses(self.out, self.sample)
        result["total"].backward()
        gradients = self.out["param_pred"].grad[0].ne(0)
        expected = torch.zeros_like(gradients)
        expected[0,:4] = expected[2,8:15] = expected[3,15:] = True
        torch.testing.assert_close(gradients, expected)
        for key in self.out:
            self.assertEqual(self.out[key].grad[0,1].abs().sum(), 0)
        self.assertEqual(self.out["type_logits"].grad[0,-1].abs().sum(), 0)

    def test_empty_and_singletons(self):
        s = self.sample
        s["sp_label_valid"][:] = False
        values = losses(self.out, s)
        self.assertTrue(all(v.requires_grad and v.item()==0 for v in values.values()))
        values["total"].backward()
        s["sp_label_valid"][-1] = True
        self.assertTrue(all(v.item()==0 for v in losses(self.out, s).values()))
        s["sp_label_valid"][-2] = True
        self.assertEqual(losses(self.out, s)["push"], 0)

    def test_node_average_over_active_slices(self):
        s = self.sample
        s["sp_type_gt"][:] = [5, 5, 5, 1, 4, 3]
        s["sp_param_gt"][:] = np.nan
        s["sp_param_gt"][:3, :4] = 1
        s["sp_param_gt"][3, 4:8] = 2
        s["sp_param_gt"][4, 8:15] = 3
        s["sp_param_gt"][5, 15:22] = 4
        self.out["param_pred"] = torch.zeros(1, 6, 22, requires_grad=True)
        param = losses(self.out, s)["param_loss"]
        torch.testing.assert_close(param, torch.tensor((3 + 4 + 9 + 16) / 6))
        param.backward()
        grad = self.out["param_pred"].grad[0, 3]
        self.assertTrue(grad[4:8].ne(0).all() and grad.ne(0).sum() == 4)
        s["sp_param_valid"][:] = False
        empty = losses(self.out, s)["param_loss"]
        self.assertTrue(empty.requires_grad and empty.item() == 0)

    def test_accumulation_tail_and_empty_window(self):
        p = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.SGD([p], lr=1, momentum=0.9)
        p.grad = torch.tensor([6.])
        update(opt, 2)
        self.assertEqual(p.item(), -2)
        update(opt, 0)
        self.assertEqual(p.item(), -2)
