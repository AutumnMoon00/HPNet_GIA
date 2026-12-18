import unittest

import numpy as np

from utils.sp_geometric_consistency import centroid_affinity, centroid_residuals, induced_graph
from utils.sp_hybrid_features import fuse, pairwise_rms
from utils.sp_primitive_geometry import SLICES, decode_candidates, primitive_squared_residual
from utils.sp_spectral import decompose, spectral_features


class GeometryTests(unittest.TestCase):
    def test_grouped_directed_residual_matches_loop(self):
        points = np.array([[0, 0, 0], [0, 0, 1], [4, 0, 0], [0, 0, 2], [0, 0, 5.]])
        params = np.zeros((5, 22))
        params[[0, 2, 3], 6] = 1
        params[3, 7] = 2
        params[1, :4] = [0, 0, 0, 1]
        kinds, decoded, reasons = decode_candidates(np.array([1, 5, 1, 1, 9]), params)
        valid = np.flatnonzero(reasons == "valid")
        q = centroid_residuals(points, kinds, decoded, valid, block=1, debug=True)
        for i, point in enumerate(points):
            for ix, j in enumerate(valid):
                direct = primitive_squared_residual(point[None], kinds[j], decoded[j:j+1, SLICES[kinds[j]]])
                self.assertAlmostEqual(q[i, ix], direct.item(), places=9)
        w = centroid_affinity(q, 1)
        self.assertAlmostEqual(w[0, 1], np.exp(-.5))
        self.assertAlmostEqual(w[0, 3], np.exp(-2))
        self.assertEqual(w[2, 0], 1)
        self.assertNotEqual(w[2, 1], w[1, 2])
        self.assertEqual(w[1, 1], 1)

    def test_iterative_pruning_and_uniform(self):
        w = np.array([[0, .9, .8, 0], [.9, 0, 0, 0], [.8, 0, 0, .25], [0, 0, .25, 0]]) * 1e-12
        self.assertEqual(len(induced_graph(w, np.arange(4), 1e-12).active), 0)
        for n in (1, 2, 5, 20, 100):
            empty = induced_graph(np.zeros((n, n)), np.arange(n), 1e-12)
            self.assertEqual(decompose(empty, 1e-6).status, "insufficient_active_nodes")
            graph = induced_graph(np.ones((n, n)), np.arange(n), 1e-12)
            self.assertEqual(decompose(graph, 1e-6).status,
                             "uniform_affinity" if n > 1 else "insufficient_active_nodes")

    def test_tied_cutoff_and_permutation(self):
        w = np.array([[0, 2, 0, 0], [2, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0.]])
        active = np.array([0, 1, 3, 4])
        graph = induced_graph(w, active, 1e-12)
        spectrum = decompose(graph, 1e-6)
        np.testing.assert_allclose(spectrum.values, [1, 1, -1, -1])
        self.assertEqual(spectral_features(spectrum, active, 5, 1, 1e-8, 1e-7)[1:3], (0, 2))
        u, rank, _, reason = spectral_features(spectrum, active, 5, 4, 1e-8, 1e-7)
        self.assertIsNone(reason)
        self.assertEqual(rank, 2)
        np.testing.assert_allclose(u[2], 0)
        order = np.array([3, 1, 0, 2])
        p = induced_graph(w[np.ix_(order, order)], active[order], 1e-12)
        v, *_ = spectral_features(decompose(p, 1e-6), p.active, 5, 4, 1e-8, 1e-7)
        np.testing.assert_allclose(u @ u.T, v @ v.T, atol=1e-6)

    def test_fusion_and_degeneracy(self):
        u = np.array([[-1.], [1.], [0]])
        f = np.full((3, 2), 3., dtype=np.float32)
        active = np.array([0, 1])
        self.assertEqual(pairwise_rms(u[active]), 2)
        self.assertIs(fuse(f, u, active, 0, 1e-12, 1.)[0], f)
        self.assertIs(fuse(f, np.zeros_like(u), active, 1, 1e-12, 1.)[0], f)
        h, g, reason, constant = fuse(f, u, active, 2, 1e-12, 1.)
        self.assertTrue(constant)
        self.assertIsNone(reason)
        np.testing.assert_array_equal(g[:, 0], [-.5, .5, 0])
        np.testing.assert_array_equal(h[:, :2], f)
