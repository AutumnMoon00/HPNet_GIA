import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from scripts.audit_sp_e3 import resume_inventory, write_csv, write_json
from test_boundary_graph import graph_for
from utils.sp_boundary_graph_cache import graph_digest, publish, read
from utils.sp_feature_cache import file_sha


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"graph.h5"
        self.identity=dict(schema="boundary_v1",N=2,M=2,xyz_sha256="xyz",normals_sha256="normals",
                           mapping_sha256="map",graph_config_hash="config",e2_reference_sha256="ref",
                           source_partition_digest="source",source="source-path")
        _,self.graph=graph_for(np.array([[0,0,0],[1,0,0]]),np.zeros((2,3)),np.arange(2))

    def test_roundtrip_invalid_angle_and_stale_identity(self):
        published=publish(self.path,self.identity,self.graph)
        self.assertEqual(graph_digest(published),graph_digest(self.graph))
        self.assertTrue(np.isnan(published.mean_angle_rad[0])); self.assertEqual(published.mean_smoothness[0],1)
        digest=file_sha(self.path)
        for key in ("xyz_sha256","normals_sha256","mapping_sha256","graph_config_hash","e2_reference_sha256","source_partition_digest","source"):
            with self.assertRaises(ValueError): read(self.path,dict(self.identity,**{key:"changed"}))
        publish(self.path,self.identity,self.graph)
        self.assertEqual(file_sha(self.path),digest)
        with self.assertRaises(ValueError): read(self.path,self.identity,"bad-checksum")

    def test_corruption_and_conflict(self):
        publish(self.path,self.identity,self.graph)
        _,other=graph_for(np.array([[0,0,0],[1,0,0]]),np.array([[0,0,1.],[1,0,0.]]),np.arange(2))
        with self.assertRaises(ValueError): publish(self.path,self.identity,other)
        with h5py.File(self.path,"r+") as f: f["mean_smoothness"][0]=.5
        with self.assertRaises(ValueError): read(self.path,self.identity)
        self.path.write_bytes(b"truncated")
        with self.assertRaises(OSError): read(self.path,self.identity)

    def test_empty_graph_and_resume(self):
        _,graph=graph_for(np.zeros((2,3)),np.ones((2,3)),np.arange(2))
        publish(self.path,self.identity,graph)
        self.assertEqual(read(self.path,self.identity).edge_index.shape,(2,0))
        binding=dict(smoke_ids=["a","b"],reference="frozen")
        folder=self.path.parent
        write_json(folder/"binding.json",binding)
        row=dict(object_id="a",status="PASS",path=str(self.path),file_sha256=file_sha(self.path))
        write_csv(folder/"progress.csv",[row])
        self.assertEqual(resume_inventory(folder,binding),{"a":row})
        with self.assertRaises(ValueError): resume_inventory(folder,dict(binding,reference="different"))
        write_csv(folder/"progress.csv",[dict(row,object_id="b")])
        with self.assertRaises(ValueError): resume_inventory(folder,binding)
        write_csv(folder/"progress.csv",[row]); self.path.write_bytes(b"partial")
        with self.assertRaises(ValueError): resume_inventory(folder,binding)
