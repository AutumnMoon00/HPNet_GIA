from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.evaluate_sp_e2_oracle import evaluate_oracle_object, oracle_candidates
from scripts.sp_e2_validation import Trial, Validation, config
from scripts.sweep_sp_e2_oracle import CONFIG, checked_reference, replay_matches, report_run
from utils.sp_primitive_geometry import decode_candidates


def fixture():
    # Five source nodes: matched planes, a GT-only cylinder, a predicted-only plane and a cone.
    raw = np.array([1, 1, 2, 1, 3])
    target = np.array([1, 1, 4, 1, 3])
    params = np.zeros((5, 22), dtype=np.float32)
    params[:4, 4] = 1.
    gt = params.copy()
    gt[1, 7] = .25
    gt[2, 8:15] = [0, 0, 1, 0, 0, 0, 1.]
    gt[3, 4] = 0.
    p = dict(embedding=np.random.default_rng(42).normal(size=(5, 128)).astype("float32"),
             pred_type_raw=raw, param_pred=params)
    xyz = np.array([[0, 0, 0], [.2, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                    [.1, 0, 0], [.25, 0, 0], [0, 2, 1]], dtype=float)
    membership = np.array([0, 1, 2, 3, 4, 0, 1, 3])
    counts = np.bincount(membership)
    sample = dict(point2sp=membership, sp_size=counts, object_id="fixture", raw_hits=counts,
                  orig_instance_gt=membership.copy(), orig_type_gt=target[membership],
                  sp_type_gt=target, sp_param_gt=gt, sp_param_valid=np.array([True, True, True, False, True]),
                  sp_label_valid=np.ones(len(counts), dtype=bool))
    return p, sample, xyz


class OracleTests(unittest.TestCase):
    def test_target_policy_and_eligibility(self):
        p, sample, _ = fixture()
        kinds, _, reasons = oracle_candidates(sample)
        np.testing.assert_array_equal(kinds, [1, 1, 4, 1, 3])
        self.assertEqual(list(reasons), ["valid", "valid", "valid", "invalid_gt_target",
                                         "unverified_cone_layout"])
        changed = dict(sample, sp_label_valid=np.array([False, True, True, True, True]))
        self.assertEqual(oracle_candidates(changed)[2][0], "no_eligible_gt_instance")
        changed = dict(sample, sp_type_gt=np.array([2, 1, 4, 1, 3]))
        self.assertEqual(oracle_candidates(changed)[2][0], "unsupported_spline")
        changed = dict(sample, sp_param_gt=sample["sp_param_gt"].copy())
        changed["sp_param_gt"][2, 14] = -1.
        self.assertEqual(oracle_candidates(changed)[2][2], "invalid_radius")
        self.assertEqual(decode_candidates(p["pred_type_raw"], p["param_pred"])[2][2], "unsupported_spline")

    def test_matching_ground_truth_isolation_and_raw_type_scores(self):
        p, sample, points = fixture()
        trial, policy = Trial(.7, .33, 8, .25), config(CONFIG)["numeric_policy"]
        with self.assertRaises(ValueError):
            evaluate_oracle_object(p, sample, points, trial, .5, policy)
        a, coverage, _, _, preds = evaluate_oracle_object(p, sample, points, trial, .5, policy, oracle=True, export=True)
        self.assertEqual(a["matched_predicted"][2]["valid_mask"], [True, True, False, False, False])
        self.assertEqual(a["matched_predicted"][2]["valid_mask"], a["matched_oracle"][2]["valid_mask"])
        self.assertEqual(coverage["both_valid_nodes"], 2)
        self.assertEqual(coverage["predicted_only_nodes"], 1)
        self.assertEqual(coverage["oracle_only_nodes"], 1)
        self.assertEqual(coverage["neither_valid_nodes"], 1)
        for full, matched in (("predicted", "matched_predicted"), ("oracle", "matched_oracle")):
            ids = np.array([0, 1])
            ix = np.ix_(ids, ids)
            np.testing.assert_array_equal(preds[full].debug["W"][ix], preds[matched].debug["W"][ix])
        self.assertTrue(all(r[0]["points"] == len(points) for r in a.values()))
        self.assertTrue(all(r[0]["type_correct"] == a["predicted"][0]["type_correct"] for r in a.values()))
        changed = dict(sample, sp_param_gt=sample["sp_param_gt"].copy())
        changed["sp_param_gt"][0, 7] = 3.
        b, _, _, _, new = evaluate_oracle_object(p, changed, points, trial, .5, policy, oracle=True, export=True)
        self.assertEqual(a["predicted"][0]["partition_sha256"], b["predicted"][0]["partition_sha256"])
        np.testing.assert_array_equal(preds["predicted"].debug["W"], new["predicted"].debug["W"])
        self.assertFalse(np.array_equal(preds["oracle"].debug["W"], new["oracle"].debug["W"]))
        renumbered = dict(sample, orig_instance_gt=sample["orig_instance_gt"] + 100)
        _, _, _, _, new = evaluate_oracle_object(p, renumbered, points, trial, .5, policy, oracle=True, export=True)
        np.testing.assert_array_equal(preds["oracle"].debug["W"], new["oracle"].debug["W"])

    def test_empty_matched_set_preserves_points_and_fallback(self):
        p, sample, points = fixture()
        sample = dict(sample, sp_param_valid=np.zeros(5, dtype=bool))
        a, coverage, *_ = evaluate_oracle_object(p, sample, points, Trial(.7, .33, 8, .25), .5,
                                               config(CONFIG)["numeric_policy"], oracle=True)
        self.assertEqual(coverage["both_valid_nodes"], 0)
        self.assertEqual(a["matched_predicted"][0]["partition_sha256"], a["matched_oracle"][0]["partition_sha256"])
        self.assertEqual(a["matched_oracle"][0]["fallback"], "insufficient_active_nodes")
        self.assertEqual(a["matched_oracle"][0]["points"], len(points))

    def test_reduced_real_data_and_replay(self):
        bundle, settings = Validation(), config(CONFIG)
        ref = checked_reference(bundle, settings)
        self.assertEqual(ref.trial, Trial(.7, .3336180698571568, 8, .25))
        with self.assertRaises(ValueError):
            checked_reference(bundle, dict(settings, selection_ids_sha256="changed"))
        ids = bundle.selection_ids[:4]
        with tempfile.TemporaryDirectory() as temp:
            a = Path(temp)/"first"
            b = Path(temp)/"second"
            a.mkdir()
            b.mkdir()
            paths, first = report_run(a, bundle, ids, ref, settings["numeric_policy"], 1)
            _, second = report_run(b, bundle, ids, ref, settings["numeric_policy"], 1)
            self.assertEqual(first["objects"], 4)
            self.assertEqual(set(first["scores"]), set(paths))
            replay_matches(b, a, paths, second)
