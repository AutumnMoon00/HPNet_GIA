import unittest
from unittest.mock import patch

import numpy as np

from scripts.evaluate_sp_e2 import ObjectPostprocessor
from scripts.evaluate_sp_e2_members import member_processor
from scripts.evaluate_sp_e2_rms import common_scores, restrict_to_common_active, rms_processor
from scripts.sp_e2_validation import Trial, config
from scripts.sweep_sp_e2_rms import CONFIG
from utils.sp_member_affinity import member_affinities
from utils.sp_member_rms import member_mean_squared_residuals, rms_affinity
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
    f = np.random.default_rng(42).normal(size=(len(raw), 128)).astype("float32")
    return dict(embedding=f, pred_type_raw=raw, param_pred=params, sp_centroid=centroids), xyz, membership, counts


class RMSAffinityTests(unittest.TestCase):
    def test_exact_rms_and_jensen(self):
        p, xyz, membership, counts = fixture()
        kinds, params, reason = decode_candidates(p["pred_type_raw"], p["param_pred"])
        self.assertEqual(list(reason), ["valid", "valid", "unsupported_spline", "valid", "invalid_radius"])
        candidates = np.array([3, 0, 1])
        args = xyz, membership, counts, kinds, params, candidates
        sigmas = (.01, .5, 1., 2.)
        full = member_mean_squared_residuals(*args, point_chunk=2, candidate_chunk=1, all_sources=True)
        compact = member_mean_squared_residuals(*args, point_chunk=7, candidate_chunk=2)
        mean = member_affinities(*args, sigmas, point_chunk=3, candidate_chunk=1, all_sources=True)
        expected = np.empty((len(counts), len(candidates)))
        for source in range(len(counts)):
            for column, target in enumerate(candidates):
                kind = kinds[target]
                q = [primitive_squared_residual(point[None], kind, params[[target], SLICES[kind]])[0, 0]
                     for point in xyz[membership == source]]
                expected[source, column] = np.mean(q)
        np.testing.assert_allclose(full, expected, atol=1e-12)
        np.testing.assert_allclose(compact, expected[candidates], atol=1e-12)
        self.assertFalse(np.allclose(compact, compact.T))
        for sigma in sigmas:
            np.testing.assert_allclose(rms_affinity(full, sigma), np.exp(-expected/(2*sigma**2)), atol=1e-12)
            self.assertTrue((mean[sigma] + 1e-12 >= rms_affinity(full, sigma)).all())
        self.assertAlmostEqual(rms_affinity(full, 1.)[0, 1], np.exp(-1))
        self.assertAlmostEqual(mean[1.][0, 1], (1 + np.exp(-2))/2)
        self.assertEqual(full[1, 2], 0.)
        self.assertEqual(rms_affinity(full, 1.)[1, 2], mean[1.][1, 2])
        # These sphere members lie on the surface, and their centroid lies inside it.
        self.assertEqual(primitive_squared_residual(p["sp_centroid"][[1]], 5, params[[1], :4])[0, 0], 1.)
        np.testing.assert_allclose(rms_affinity(np.array([0., 1., 4.]), 1.), [1., np.exp(-.5), np.exp(-2)])
        order = np.array([4, 1, 2, 0, 3])
        remap = np.argsort(order)
        changed = member_mean_squared_residuals(xyz[::-1], remap[membership[::-1]], counts[order],
                                                kinds[order], params[order], remap[candidates])
        np.testing.assert_allclose(changed, compact, atol=1e-12)

    def test_empty_and_malformed_inputs(self):
        p, xyz, membership, counts = fixture()
        kinds, params, _ = decode_candidates(p["pred_type_raw"], p["param_pred"])
        for c, shape in ((np.array([], dtype=int), (0, 0)), (np.array([3]), (1, 1))):
            self.assertEqual(member_mean_squared_residuals(xyz, membership, counts, kinds, params, c).shape, shape)
        for broken in (membership + 1, membership.astype(float), membership[:-1], np.zeros_like(membership)):
            with self.assertRaises(ValueError):
                member_mean_squared_residuals(xyz, broken, counts, kinds, params, np.array([3]))
        for bad in (-1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                rms_affinity(np.array([[bad]]), 1.)
            with patch("utils.sp_member_rms.primitive_squared_residual", return_value=np.array([[bad]])):
                with self.assertRaises(ValueError):
                    member_mean_squared_residuals(xyz, membership, counts, kinds, params, np.array([3]))
        with self.assertRaises(ValueError):
            member_mean_squared_residuals(xyz, membership, counts + 1, kinds, params, np.array([3]))

    def test_reuses_q_and_bypasses_semantic_control(self):
        p, xyz, membership, counts = fixture()
        with patch("scripts.evaluate_sp_e2_rms.member_mean_squared_residuals",
                   wraps=member_mean_squared_residuals) as kernel:
            mixed = [Trial(.5, 1., 4, .25), Trial(.6, 1., 8, 1.), Trial(.5, 2., 4, .25), Trial(.5)]
            processor, _ = rms_processor(p, xyz, membership, counts, mixed, POLICY)
            self.assertEqual(kernel.call_count, 1)
            self.assertEqual(set(processor.weights), {1., 2.})
            processor.predict(mixed[0])
            processor.predict(mixed[1])
            self.assertEqual(list(processor.spectra), [1.])
        trial = Trial(.7)
        with patch("scripts.evaluate_sp_e2_rms.decode_candidates", side_effect=AssertionError):
            processor, _ = rms_processor(p, xyz, membership, counts, [trial], POLICY)
            a = processor.predict(trial)
        np.testing.assert_array_equal(a.labels, ObjectPostprocessor(p, POLICY).predict(trial).labels)
        self.assertIs(a.semantic, p["embedding"])

    def test_single_member_and_gt_isolation(self):
        p, _, _, counts = fixture()
        xyz = p["sp_centroid"]
        membership = np.arange(len(counts))
        counts = np.ones_like(counts)
        trial = Trial(.7, 1.1, 4, .25)
        args = xyz, membership, counts, [trial], POLICY
        rms, full = rms_processor(p, *args, export=True)
        mean, _ = member_processor(p, *args)
        a = rms.predict(trial)
        b = ObjectPostprocessor(p, POLICY, debug=True).predict(trial)
        np.testing.assert_array_equal(a.labels, b.labels)
        np.testing.assert_allclose(rms.weights[trial.sigma], mean.weights[trial.sigma], atol=1e-12)
        exported = rms.debug_matrices(trial.sigma, rms_affinity(full, trial.sigma))
        for key in ("W", "A", "normalized", "eigenvalues"):
            np.testing.assert_allclose(exported[key], b.debug[key], atol=1e-12)
        changed = dict(p, orig_instance_gt=np.arange(len(xyz)), gt_param=np.full((len(counts), 22), np.nan),
                       purity=np.linspace(0, 1, len(counts)))
        processor, _ = rms_processor(changed, *args)
        c = processor.predict(trial)
        np.testing.assert_array_equal(a.valid, c.valid)
        np.testing.assert_array_equal(a.labels, c.labels)
        np.testing.assert_array_equal(rms.weights[trial.sigma], processor.weights[trial.sigma])
        np.testing.assert_array_equal(rms.spectra[trial.sigma][0].weights, processor.spectra[trial.sigma][0].weights)
        np.testing.assert_array_equal(a.geometry, c.geometry)
        unsupported = dict(p, pred_type_raw=np.full(len(counts), 2))
        processor, _ = rms_processor(unsupported, *args)
        out = processor.predict(trial)
        self.assertEqual(out.diagnostics["fallback"], "insufficient_active_nodes")
        np.testing.assert_array_equal(out.labels, ObjectPostprocessor(p, POLICY).predict(Trial(.7)).labels)

    def test_common_active_prunes_to_stable_intersection(self):
        candidates = np.array([1, 3, 5, 7])
        w = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, .5], [0, 0, .5, 0]])
        v = np.array([[0, 0, 1, 0], [0, 0, 0, 0], [1, 0, 0, .5], [0, 0, .5, 0]])
        common, a, b = restrict_to_common_active(w, v, candidates, np.array([1, 5, 7]), 1e-12)
        np.testing.assert_array_equal(common, [5, 7])
        np.testing.assert_array_equal(a, b)
        p, xyz, membership, counts = fixture()
        trial = Trial(.5, .01, 2, .25)
        sample = dict(point2sp=membership, sp_size=counts, object_id="fixture", raw_hits=counts,
                      orig_instance_gt=membership.copy(), orig_type_gt=p["pred_type_raw"][membership])
        primary, reference, common_rms, common_mean = common_scores(p, sample, xyz, trial, POLICY, "mean")
        self.assertNotEqual(primary[2]["active_mask"], reference[2]["active_mask"])
        self.assertEqual(common_rms[2]["active_mask"], common_mean[2]["active_mask"])
        self.assertTrue(all(r[0]["points"] == len(xyz) for r in (primary, reference, common_rms, common_mean)))
