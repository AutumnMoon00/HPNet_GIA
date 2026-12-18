import unittest
from unittest.mock import patch

import numpy as np

from scripts.evaluate_sp_e2 import evaluate_object
from scripts.sp_e2_validation import Trial, index_inventory
from scripts.sweep_sp_e2 import rank


class EvaluationTests(unittest.TestCase):
    def test_beta_zero_and_unsupported_objects(self):
        f = np.array([[0.], [1.]], dtype=np.float32)
        production = dict(embedding=f, sp_centroid=np.zeros((2, 3)), pred_type_raw=np.array([9, 9]),
                          param_pred=np.zeros((2, 22)))
        sample = dict(sp_size=np.array([2, 1]), point2sp=np.array([0, 0, 1]), raw_hits=np.array([2, 1]),
                      orig_instance_gt=np.array([0, -1, 1]), orig_type_gt=np.array([9, -1, 9]), object_id="001")
        locked, hybrid = Trial(.7), Trial(.7, 1., 4, 1.)
        policy = dict(candidate_block=32, degree_tol=1e-12, eigenpair_tol=1e-6, eigenvalue_tol=1e-8,
                      tie_tol=1e-7, rms_tol=1e-12, constant_f_scale=1.)
        with patch("scripts.evaluate_sp_e2.decode_candidates", side_effect=AssertionError):
            evaluate_object(production, sample, [locked], policy)
        result = evaluate_object(production, sample, [locked, hybrid], policy, export=True)
        self.assertEqual(result[hybrid.id][0]["fallback"], "insufficient_active_nodes")
        np.testing.assert_array_equal(result[hybrid.id][-1]["point_pred_instance"],
                                      result[locked.id][-1]["point_pred_instance"])
        self.assertEqual(result[hybrid.id][0]["type_points"], 2)
        changed = dict(sample, orig_instance_gt=np.full(3, -1), sp_purity=np.array([.3, .5]))
        new = evaluate_object(production, changed, [hybrid], policy, export=True)[hybrid.id]
        self.assertIsNone(new[0]["miou"])
        for field in ("W", "A", "normalized", "point_pred_instance", "point_pred_type"):
            np.testing.assert_array_equal(new[-1][field], result[hybrid.id][-1][field])

    def test_trial_validation_and_epsilon_ranking(self):
        for args in [(float("nan"),), (.5, 0., 4, 1.), (.5, .1, 4.5, 1.), (.5, .1, 4, -.1)]:
            with self.assertRaises(ValueError):
                Trial(*args)
        a, b, c = Trial(.5, .1, 4, 1.), Trial(.5, .1, 8, .25), Trial(.5, .2, 4, .25)
        self.assertEqual(rank({a: .51, b: .51 - 1e-9, c: .50}, .1, .5, 1e-8), [b, a, c])

    def test_inventory_order_and_split(self):
        rows = [dict(object_id="001", split="val"), dict(object_id="002", split="val")]
        self.assertEqual(list(index_inventory(rows, ["001", "002"])), ["001", "002"])
        for changed in (rows[::-1], rows[:1], [rows[0], rows[0]], [rows[0], dict(rows[1], split="test")]):
            with self.assertRaises(ValueError):
                index_inventory(changed, ["001", "002"])
