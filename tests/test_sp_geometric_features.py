import itertools
import unittest

import numpy as np

from dataloader.SuperpointABCDataset import representative_normals
from utils.sp_geometric_features import extract


class GeometryTests(unittest.TestCase):
    def geometry(self, points, normals=None, ids=None):
        p = np.asarray(points, dtype=float)
        unit = np.tile([1.,0.,0.], (len(p),1)) if normals is None else np.asarray(normals, dtype=float)
        ids = np.zeros(len(p),dtype=int) if ids is None else np.asarray(ids)
        counts = np.bincount(ids)
        means = np.stack([unit[ids == k].mean(axis=0) for k in range(len(counts))])
        lengths = np.linalg.norm(means,axis=1)
        means /= np.where(lengths > 1e-8,lengths,1)[:,None]
        u, fall, valid = representative_normals(means,lengths,ids,unit)
        if not valid.all():
            raise ValueError("ambiguous normal")
        return extract(p,unit,ids,counts,u,fall)

    def test_population_covariance(self):
        for dimensions in (0,1,2,3):
            p = np.zeros((2**dimensions,3))
            if dimensions:
                p[:,:dimensions] = list(itertools.product([-1,1],repeat=dimensions))
            row = self.geometry(p)["sp_geom_raw"][0]
            np.testing.assert_array_equal(row[:3], [1]*dimensions + [0]*(3-dimensions))
            self.assertAlmostEqual(row[3:6].sum(), float(dimensions > 0))
            if dimensions:
                self.assertEqual(row[2+dimensions],1.)
            self.assertAlmostEqual(row[6], 1/3 if dimensions == 3 else 0)
            self.assertAlmostEqual(row[8],np.log1p(len(p)),places=6)
        self.assertTrue(self.geometry([[1,2,3]]*4)["sp_pca_degenerate"][0])
        self.assertFalse(self.geometry([[0,0,0],[1e-8,0,0]])["sp_pca_degenerate"][0])

    def test_normals(self):
        p = [[0,0,0],[1,1,1]]
        pair = [[.5,np.sqrt(.75),0],[.5,-np.sqrt(.75),0]]
        self.assertAlmostEqual(self.geometry(p,pair)["sp_geom_raw"][0,7],np.pi/3,places=6)
        out = self.geometry(p,[[1,0,0],[-1,0,0]])
        self.assertTrue(out["sp_normal_fallback"][0])
        self.assertAlmostEqual(out["sp_geom_raw"][0,7],np.pi/2,places=6)
        with self.assertRaises(ValueError):
            self.geometry(p,[[0,0,0]]*2)
        with self.assertRaises(ValueError):
            self.geometry(p*2,[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]])

    def test_invariances(self):
        rng = np.random.default_rng(42)
        p = rng.normal(size=(27,3))
        v = rng.normal(size=p.shape)
        v /= np.linalg.norm(v,axis=1)[:,None]
        ids = np.arange(len(p))%3
        original = self.geometry(p,v,ids)["sp_geom_raw"]
        rot, _ = np.linalg.qr(rng.normal(size=(3,3)))
        shuffled = rng.permutation(len(p))
        out = self.geometry((p@rot)[shuffled]+4,(v@rot)[shuffled],(2-ids)[shuffled])
        np.testing.assert_allclose(out["sp_geom_raw"][::-1],original,atol=2e-6)
        scaled = self.geometry(2*p,v,ids)["sp_geom_raw"]
        np.testing.assert_allclose(scaled[:,:3],4*original[:,:3])
        np.testing.assert_allclose(scaled[:,3:],original[:,3:])
