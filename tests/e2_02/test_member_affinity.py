import unittest
from unittest.mock import patch

import numpy as np

from scripts.evaluate_sp_e2 import ObjectPostprocessor
from scripts.evaluate_sp_e2_members import compare_object, member_processor
from scripts.sp_e2_validation import Trial
from scripts.sweep_sp_e2_members import CONFIG
from scripts.sp_e2_data import config
from utils.sp_member_affinity import member_affinities
from utils.sp_primitive_geometry import SLICES, decode_candidates, gaussian, primitive_squared_residual

POLICY = config(CONFIG)["numeric_policy"]


def fixture():
    raw = np.array([1, 5, 2, 4, 5])
    params = np.zeros((len(raw), 22))
    params[0, 4:8] = [1, 0, 0, 0]
    params[1, :4] = [0, 0, 0, 1]
    params[3, 8:15] = [0, 0, 1, 0, 0, 0, 1]
    params[4, 3] = -1
    xyz = np.array([[0, -1, 0], [1, 0, 0], [5, 1, 1], [1, 0, 4], [2, -1, 0],
                    [-1, 0, 0], [1, 0, 4], [0, 0, 0], [5, 1, 1]], dtype=float)
    membership = np.array([0, 1, 2, 3, 0, 1, 3, 4, 2])
    counts = np.bincount(membership)
    centroids = np.array([xyz[membership == i].mean(axis=0) for i in range(len(counts))])
    f = np.random.default_rng(42).normal(size=(len(raw), 128)).astype("float32")
    production = dict(embedding=f, pred_type_raw=raw, param_pred=params, sp_centroid=centroids)
    return production, xyz, membership, counts


class MemberAffinityTests(unittest.TestCase):
    def test_exact_member_mean_and_blocking(self):
        production, points, membership, counts = fixture()
        kinds, params, reasons = decode_candidates(production["pred_type_raw"], production["param_pred"])
        self.assertEqual(list(reasons), ["valid", "valid", "unsupported_spline", "valid", "invalid_radius"])
        candidates = np.array([3, 0, 1])
        sigmas = (.01, .5, 1.)
        full = member_affinities(points, membership, counts, kinds, params, candidates, sigmas,
                                 point_chunk=2, candidate_chunk=1, all_sources=True)
        compact = member_affinities(points, membership, counts, kinds, params, candidates, sigmas,
                                    point_chunk=7, candidate_chunk=2)
        for sigma in sigmas:
            expected = np.empty((len(counts), len(candidates)))
            for source in range(len(counts)):
                for column, target in enumerate(candidates):
                    kind = kinds[target]
                    q = [primitive_squared_residual(point[None], kind, params[[target], SLICES[kind]])[0, 0]
                         for point in points[membership == source]]
                    expected[source, column] = np.mean(gaussian(np.array(q), sigma))
            np.testing.assert_allclose(full[sigma], expected, atol=1e-14)
            np.testing.assert_allclose(compact[sigma], expected[candidates], atol=1e-14)
        self.assertAlmostEqual(full[1.][0, 1], (1 + np.exp(-2))/2)
        self.assertNotAlmostEqual(full[1.][0, 1], np.exp(-1))
        self.assertEqual(full[1.][1, 2], 1)
        self.assertGreater(full[1.][1, 2], np.exp(-.5))
        self.assertFalse(np.allclose(compact[1.], compact[1.].T))
        order = np.array([4, 1, 2, 0, 3])
        permuted = member_affinities(points[::-1], np.argsort(order)[membership[::-1]], counts[order],
                                    kinds[order], params[order], np.argsort(order)[candidates], sigmas)
        for sigma in sigmas:
            np.testing.assert_allclose(permuted[sigma], compact[sigma], atol=1e-14)

    def test_support_and_invalid_membership(self):
        p, xyz, membership, counts = fixture()
        kinds, params, _ = decode_candidates(p["pred_type_raw"], p["param_pred"])
        for c, shape in ((np.array([], dtype=int), (0, 0)), (np.array([3]), (1, 1))):
            self.assertEqual(member_affinities(xyz, membership, counts, kinds, params, c, [1.])[1.].shape, shape)
        for broken in (membership + 1, membership.astype(float), membership[:-1], np.zeros_like(membership)):
            with self.assertRaises(ValueError):
                member_affinities(xyz, broken, counts, kinds, params, np.array([3]), [1.])
        altered = counts.copy()
        altered[0] += 1
        with self.assertRaises(ValueError):
            member_affinities(xyz, membership, altered, kinds, params, np.array([3]), [1.])

    def test_semantic_bypass_and_single_member_centroid_parity(self):
        p, _, _, counts = fixture()
        membership = np.arange(len(counts))
        counts = np.ones(len(counts), dtype=int)
        xyz = p["sp_centroid"]
        control, hybrid = Trial(.7), Trial(.6, .9, 2, .5)
        with patch("scripts.evaluate_sp_e2_members.member_affinities", side_effect=AssertionError):
            proc, _ = member_processor(p, xyz, membership, counts, [control], POLICY)
            semantic = proc.predict(control)
        np.testing.assert_array_equal(semantic.labels, ObjectPostprocessor(p, POLICY).predict(control).labels)
        member, full = member_processor(p, xyz, membership, counts, [hybrid], POLICY, export=True)
        a = member.predict(hybrid)
        a.debug = member.debug_matrices(hybrid.sigma, full[hybrid.sigma])
        b = ObjectPostprocessor(p, POLICY, debug=True).predict(hybrid)
        for key in ("W", "A", "normalized", "eigenvalues"):
            np.testing.assert_allclose(a.debug[key], b.debug[key], atol=1e-12)
        np.testing.assert_array_equal(a.labels, b.labels)
        if a.geometry is not None:
            np.testing.assert_allclose(a.geometry, b.geometry, atol=1e-12)

    def test_fallback_and_label_isolation(self):
        p, xyz, membership, counts = fixture()
        trial = Trial(.71, 1., 2, .5)
        missing = dict(p, pred_type_raw=np.full(len(counts), 2))
        processor, _ = member_processor(missing, xyz, membership, counts, [trial], POLICY)
        out = processor.predict(trial)
        self.assertEqual(out.diagnostics["fallback"], "insufficient_active_nodes")
        np.testing.assert_array_equal(out.labels, ObjectPostprocessor(p, POLICY).predict(Trial(.71)).labels)
        changed = dict(p, orig_instance_gt=np.arange(len(xyz)), gt_param=np.full((len(counts), 22), np.nan))
        one, _ = member_processor(p, xyz, membership, counts, [trial], POLICY)
        two, _ = member_processor(changed, xyz, membership, counts, [trial], POLICY)
        np.testing.assert_array_equal(one.weights[trial.sigma], two.weights[trial.sigma])
        np.testing.assert_array_equal(one.predict(trial).labels, two.predict(trial).labels)

    def test_common_active_comparison_keeps_all_original_points(self):
        p, xyz, membership, counts = fixture()
        # A tiny sigma makes some point-level edges survive that vanish at the centroid.
        trial = Trial(.5, .01, 2, .25)
        sample = dict(point2sp=membership, sp_size=counts, object_id="fixture", raw_hits=counts,
                      orig_instance_gt=membership.copy(), orig_type_gt=p["pred_type_raw"][membership])
        *records, diagnostics = compare_object(p, sample, xyz, trial, POLICY)
        self.assertGreater(diagnostics["differing_nodes"], 0)
        self.assertEqual(records[2][2]["active_mask"], records[3][2]["active_mask"])
        self.assertTrue(all(r[0]["points"] == len(xyz) for r in records))
