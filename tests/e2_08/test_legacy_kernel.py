import unittest
from unittest.mock import patch

import numpy as np

from scripts.evaluate_sp_e2 import ObjectPostprocessor
from scripts.evaluate_sp_e2_legacy import compare_object, legacy_processor
from scripts.sp_e2_validation import Trial, config
from scripts.sweep_sp_e2_legacy import CONFIG
from utils.sp_geometric_consistency import centroid_affinity
from utils.sp_member_legacy_affinity import legacy_affinity, legacy_member_affinities, physical_tau
from utils.sp_primitive_geometry import SLICES, decode_candidates, primitive_squared_residual

POLICY = config(CONFIG)["numeric_policy"]


def fixture():
    raw = np.array([1, 5, 2, 4, 5])
    params = np.zeros((len(raw), 22))
    params[0, 4:8] = [1, 0, 0, 0]
    params[1, :4] = [0, 0, 0, 1]
    params[3, 8:15] = [0, 0, 1, 0, 0, 0, 1]
    params[4, 3] = -1
    xyz = np.array([[0, -1, 0], [1, 0, 0], [5, 1, 1], [1, 0, 4], [2, -1, 0],
                    [-1, 0, 0], [1, 0, 4], [0, 0, 0], [5, 1, 1], [0, 0, 0]], dtype=float)
    membership = np.array([0, 1, 2, 3, 0, 1, 3, 4, 2, 2])
    counts = np.bincount(membership)
    centroids = np.array([xyz[membership == i].mean(axis=0) for i in range(len(counts))])
    features = np.random.default_rng(42).normal(size=(len(raw), 128)).astype("float32")
    return dict(embedding=features, pred_type_raw=raw, param_pred=params, sp_centroid=centroids), xyz, membership, counts


class LegacyKernelTests(unittest.TestCase):
    def test_physical_calibration_and_limits(self):
        q = np.array([0., 1., 4.])
        np.testing.assert_allclose(legacy_affinity(q, 1.), [1., np.exp(-.5), np.exp(-8)])
        np.testing.assert_allclose(centroid_affinity(q, 1.), [1., np.exp(-.5), np.exp(-2)])
        for sigma in (.01, .5, 2.):
            self.assertEqual(physical_tau(sigma), sigma**2)
            self.assertAlmostEqual(legacy_affinity(np.array([sigma**2]), sigma)[0], np.exp(-.5))
        self.assertEqual(legacy_affinity(np.array([1e300]), 1.)[0], 0.)
        for sigma in (0., -1., np.inf, np.nan, 1e-300, 1e300):
            with self.assertRaises(ValueError):
                legacy_affinity(q, sigma)
        for bad in (-1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                legacy_affinity(np.array([bad]), 1.)

    def test_grouped_mean_matches_naive_point_kernel(self):
        pred, xyz, membership, counts = fixture()
        kinds, params, reason = decode_candidates(pred["pred_type_raw"], pred["param_pred"])
        self.assertEqual(list(reason), ["valid", "valid", "unsupported_spline", "valid", "invalid_radius"])
        candidates = np.array([3, 0, 1])
        args = xyz, membership, counts, kinds, params, candidates
        scales = (.01, .5, 1., 2.)
        full = legacy_member_affinities(*args, scales, point_chunk=2, candidate_chunk=1, all_sources=True)
        compact = legacy_member_affinities(*args, scales, point_chunk=7, candidate_chunk=2)
        for sigma in scales:
            expected = np.empty((len(counts), len(candidates)))
            for i in range(len(counts)):
                for j, target in enumerate(candidates):
                    kind = kinds[target]
                    q = primitive_squared_residual(xyz[membership == i], kind, params[[target], SLICES[kind]])
                    expected[i, j] = np.mean(np.exp(-q**2/(2*sigma**4)))
            np.testing.assert_allclose(full[sigma], expected, atol=1e-12)
            np.testing.assert_allclose(compact[sigma], expected[candidates], atol=1e-12)
        self.assertAlmostEqual(full[1.][0, 1], (1 + np.exp(-8))/2)
        order = np.array([4, 1, 2, 0, 3])
        remap = np.argsort(order)
        permuted = legacy_member_affinities(xyz[::-1], remap[membership[::-1]], counts[order],
                                           kinds[order], params[order], remap[candidates], scales)
        for sigma in scales:
            np.testing.assert_allclose(permuted[sigma], compact[sigma], atol=1e-12)
        empty = legacy_member_affinities(*args[:-1], np.array([], dtype=int), scales)
        self.assertEqual(empty[1.].shape, (0, 0))
        with self.assertRaises(ValueError):
            legacy_member_affinities(xyz, membership, counts+1, kinds, params, candidates, scales)

    def test_beta_zero_and_gt_isolation(self):
        pred, xyz, membership, counts = fixture()
        semantic = Trial(.7)
        with patch("scripts.evaluate_sp_e2_legacy.decode_candidates", side_effect=AssertionError):
            processor, _ = legacy_processor(pred, xyz, membership, counts, [semantic], POLICY)
        np.testing.assert_array_equal(processor.predict(semantic).labels,
                                      ObjectPostprocessor(pred, POLICY).predict(semantic).labels)
        trial = Trial(.7, .5, 4, .25)
        args = xyz, membership, counts, [trial], POLICY
        processor, _ = legacy_processor(pred, *args)
        changed = dict(pred, orig_instance_gt=np.arange(len(xyz)), gt_param=np.full((len(counts), 22), np.nan))
        other, _ = legacy_processor(changed, *args)
        np.testing.assert_array_equal(processor.weights[trial.sigma], other.weights[trial.sigma])
        np.testing.assert_array_equal(processor.predict(trial).labels, other.predict(trial).labels)
        unsupported = dict(pred, pred_type_raw=np.full(len(counts), 2))
        processor, _ = legacy_processor(unsupported, *args)
        result = processor.predict(trial)
        self.assertEqual(result.diagnostics["fallback"], "insufficient_active_nodes")
        np.testing.assert_array_equal(result.labels, ObjectPostprocessor(pred, POLICY).predict(semantic).labels)

    def test_paired_candidate_and_common_active_contract(self):
        pred, xyz, membership, counts = fixture()
        trial = Trial(.5, .15, 2, .25)
        sample = dict(point2sp=membership, sp_size=counts, object_id="fixture", raw_hits=counts,
                      orig_instance_gt=membership.copy(), orig_type_gt=pred["pred_type_raw"][membership])
        a, b, common_a, common_b, diagnostics = compare_object(pred, sample, xyz, trial, POLICY)
        self.assertEqual(a[2]["valid_mask"], b[2]["valid_mask"])
        self.assertEqual(common_a[2]["active_mask"], common_b[2]["active_mask"])
        self.assertEqual(diagnostics["affinity_pairs"], 9)
        self.assertEqual(a[0]["type_correct"], b[0]["type_correct"])
        self.assertEqual(a[0]["points"], len(xyz))
