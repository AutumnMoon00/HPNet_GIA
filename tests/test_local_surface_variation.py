import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from utils.sp_feature_cache import arrays_sha
from utils.sp_local_feature_cache import SCHEMA_SHA, assemble, fit_scaler, publish, read_cache
from utils.sp_local_surface_variation import SCHEMA, _neighbors, extract


def single(points, **kwargs):
    n = len(points)
    return extract(points, np.zeros(n, int), np.array([n]), **kwargs)


class LocalSurface(unittest.TestCase):
    def test_support(self):
        for x in ([0], [1]*30, [0,1]*16, [0,1,2], [0]*16+[1,2]):
            points = np.column_stack((x, np.zeros((len(x),2))))
            p = single(points)
            np.testing.assert_array_equal(p["raw"], 0)
            if len(set(x)) < 3:
                self.assertTrue(p["missing"].all())
            elif len(x) == 3:
                np.testing.assert_array_equal(p["valid"], [[3,3]])
            else:
                self.assertLess(p["valid"][0,0], len(x))
                self.assertGreater(p["valid"][0,0], 0)
                self.assertEqual(p["valid"][0,1], len(x))
        with self.assertRaises(ValueError):
            single([[np.nan, 0, 0]])

    def test_neighbors_and_oracle(self):
        rng = np.random.default_rng(42)
        points = rng.integers(-2,3,(50,3)).astype("f8")
        queries = np.arange(len(points))
        tree = cKDTree(points)
        for k in (8,24):
            idx = _neighbors(tree, points, queries, k)
            values = []
            for i, support in enumerate(idx):
                d = np.linalg.norm(points-points[i], axis=1)
                d[i] = np.inf
                expected = np.r_[i,np.argsort(d, kind="stable")[:k]]
                np.testing.assert_array_equal(support, expected)
                eig = np.linalg.eigvalsh(np.cov(points[expected].T, bias=True))
                values.append(eig[0]/eig.sum())
            start = 0 if k==8 else 2
            np.testing.assert_allclose(single(points)["raw"][0,start:start+2], [np.mean(values),np.std(values)], rtol=1e-6)
        order = rng.permutation(len(points))
        self.assertEqual(arrays_sha(single(points)), arrays_sha(single(points[order], row_ids=order, chunk_size=3)))

    def test_frames_and_membership(self):
        rng = np.random.default_rng(17)
        xy = rng.uniform(-1,1,(70,2))
        plane = np.column_stack((xy,np.zeros(70)))
        curved = np.column_stack((xy,(xy**2).sum(axis=1)/3))
        points = np.concatenate((curved,plane))
        members = np.repeat([0,1],70)
        raw = extract(points,members,[70,70])["raw"]
        np.testing.assert_array_equal(raw[0], single(curved)["raw"][0])
        np.testing.assert_array_equal(raw[1], 0)
        self.assertTrue((raw[0] > 0).all())
        rot = np.linalg.qr(rng.normal(size=(3,3)))[0]
        np.testing.assert_allclose(extract(points@rot+7,1-members,[70,70])["raw"][::-1], raw, atol=1e-8)

    def test_publication_and_restart(self):
        payload = single(np.eye(3))
        identity = dict(nodes=1,points=3,schema_sha256=SCHEMA_SHA, mapping="a",geometry="b")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"local.h5"
            (Path(tmp)/"abandoned.partial").write_bytes(b"partial")
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(lambda _:publish(path, identity, single(np.eye(3))), range(8)))
            self.assertEqual(arrays_sha(read_cache(path,identity)), arrays_sha(payload))
            for key in identity:
                with self.assertRaises(ValueError):
                    read_cache(path,dict(identity, **{key:"changed"}))
            with h5py.File(path,"r+") as f:
                f["raw"][0,0] = 0.1
            with self.assertRaises(ValueError):
                publish(path,identity,payload)
            with self.assertRaises(ValueError):
                read_cache(path,identity)

    def test_valid_only_populations(self):
        raw = np.array([[0, .1, 0, 0],[.2,.1,0,0],[.3,.3,0,0]],"f4")
        missing = np.array([[0,1],[0,1],[1,1]],bool)
        payload = dict(raw=raw, missing=missing)
        scaler = fit_scaler([("train","a",payload)], ["a"])
        self.assertEqual(scaler["fit_counts"],[2,2,0,0])
        self.assertEqual(scaler["inactive"],[False,False,True,True])
        self.assertEqual(scaler["constant"],[False,True,True,True])
        np.testing.assert_allclose(scaler["mean"],[.1,.1,0,0])
        np.testing.assert_allclose(scaler["std"],[.1,0,0,0])
        base = np.ones((3,9),"f4")
        a = assemble(base,payload,scaler,SCHEMA["masks"]["active"])
        np.testing.assert_array_equal(a[:,:9],base)
        np.testing.assert_array_equal(a[:,9],[-1,1,0])
        np.testing.assert_array_equal(a[:,10:],0)
        np.testing.assert_array_equal(assemble(base,payload,scaler,SCHEMA["masks"]["localoff"])[:,9:],0)
        for records in ([("val","a",payload)], [], [("train","b",payload)]):
            with self.assertRaises(ValueError):
                fit_scaler(records,["a"])

    def test_target_independence_and_partial_fit(self):
        points = np.random.default_rng(42).normal(size=(30, 3))
        record = dict(points=points, membership=np.zeros(30, int), counts=np.array([30]),
                      label=np.arange(30), purity=1., target=0)
        def features(record):
            return extract(record["points"], record["membership"], record["counts"])
        raw = features(record)
        record.update(label=-1, purity=0, target=-99)
        self.assertEqual(arrays_sha(raw), arrays_sha(features(record)))
        train = [("train","a",raw), ("train","b",single(points**2))]
        other = [("val","c",single(points/4)), ("test","d",single(points/2))]
        def fit(items):
            return fit_scaler((r for r in items if r[0] == "train"),["a","b"])
        expected = fit(train + other)
        self.assertEqual(expected,fit(train + [(s,i,single(np.eye(3))) for s,i,_ in other]))
        oracle = np.row_stack([r[2]["raw"] for r in train]).astype("f8")
        np.testing.assert_allclose(expected["mean"], oracle.mean(axis=0))
        np.testing.assert_allclose(expected["std"], oracle.std(axis=0))
