import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from utils.sp_geometric_features import SCHEMA, extract
from utils.sp_feature_cache import arrays_sha, fit_scaler, publish, read_cache, transform
from scripts.prepare_sp_e1_features import cached, process


class CacheTests(unittest.TestCase):
    def test_feature_cache_ignores_supervision_and_resumes(self):
        p = np.eye(3, dtype="f4")
        geometry = dict(points=p, unit_normals=p, point2sp=np.array([0,1,1]), counts=np.array([1,2]),
                        normal=np.array([[1.,0,0],[0,2**-.5,2**-.5]]), mean_normal_length=np.array([1.,2**-.5]),
                        centroid=np.stack([p[0],p[1:].mean(axis=0)]), source_path="geon",
                        source_superpoint_id=np.array([11,60]))
        with tempfile.TemporaryDirectory() as temp:
            cfg = dict(original_root=temp, prepared_root=temp, extractor="test", replay_ids=["001"])
            rows = []
            for label in (1, 2):
                data = dict(geometry, labels=np.full(3,label), types=np.full(3,label),
                            params=np.full((3,22),label), stored_purity=np.full(2,1./label),
                            sp_label_valid=np.full(2,label == 1))
                cfg["cache"] = str(Path(temp)/str(label))
                with patch("scripts.prepare_sp_e1_features.read_validated_file",return_value=data):
                    row = process(("train","001",cfg))
                    self.assertNotIn("error",row)
                    resumed = process(("train","001",cfg))
                    self.assertEqual(resumed["reused"],1)
                    self.assertEqual(row["payload_sha256"], resumed["payload_sha256"])
                rows.append(row)
            a,b = rows
            self.assertEqual(a["identity"],b["identity"])
            self.assertEqual(a["payload_sha256"],b["payload_sha256"])
            self.assertEqual(fit_scaler([("train","001",cached(a))],["001"],{}),
                             fit_scaler([("train","001",cached(b))],["001"],{}))

    def test_population_and_split(self):
        a,b = np.ones((1,9),"f4"), np.full((3,9),5,"f4")
        b[:,0] = 1
        records = [("train","a",a),("train","b",b)]
        fit = fit_scaler(records,["a","b"],{})
        allrows = np.vstack((a,b))
        np.testing.assert_allclose(fit["mean"],allrows.mean(axis=0))
        np.testing.assert_allclose(fit["std"],allrows.std(axis=0))
        self.assertEqual(fit["fit_nodes"],4)
        for mask in SCHEMA["masks"].values():
            transformed = transform(allrows+10,fit,mask)
            self.assertTrue((transformed[:,0] == 0).all())
            self.assertTrue((transformed[:,np.array(mask)==0] == 0).all())
        transform(allrows*99,fit)
        self.assertEqual(fit,fit_scaler(records,["a","b"],{}))
        for bad in ([("val","a",a)], records[::-1], records[:1], records+[("test","x",b)]):
            with self.assertRaises(ValueError):
                fit_scaler(bad,["a","b"],{})

    def test_sidecar_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"id.h5"
            meta = dict(nodes=2,schema=SCHEMA,geometry="abc",membership="123")
            p = np.eye(3)
            payload = extract(p,p,np.array([0,1,1]),np.array([1,2]),p[:2],np.zeros(2,dtype=bool))
            with self.assertRaises(FileNotFoundError):
                read_cache(path,meta)
            (path.parent/"abandoned.partial").write_bytes(b"incomplete")
            publish(path,meta,payload)
            publish(path,meta,payload)
            self.assertEqual(arrays_sha(payload),arrays_sha(read_cache(path,meta)))
            for key in meta:
                with self.assertRaises(ValueError):
                    read_cache(path,{**meta,key:"changed"})
            with h5py.File(path,"r+") as stream:
                stream["sp_geom_raw"][:] = stream["sp_geom_raw"][()][::-1]
            with self.assertRaises(ValueError):
                read_cache(path,meta)
