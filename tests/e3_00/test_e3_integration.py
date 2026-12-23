import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.audit_sp_e3 import compare_descriptors
from scripts.evaluate_sp_e3 import postprocess_e3, score_prediction
from scripts.sp_e3_data import Record, ReferenceOutput
from test_boundary_graph import CFG, graph_for
from utils.sp_boundary_graph_cache import publish, read
from utils.sp_boundary_smoothness import smoothness_descriptor
from utils.sp_clustering import cluster
from utils.sp_metrics import expand


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.f=np.array([[0,0],[.1,0],[2,0]],dtype=np.float32)
        self.raw=np.array([9,1,2],dtype=np.int64)
        self.ref=ReferenceOutput(self.f,self.f,self.raw)
        self.points=np.arange(18,dtype=float).reshape(6,3)
        self.membership=np.repeat(np.arange(3),2)
        self.normals=np.tile([0,0,1.],(6,1))
        self.counts=np.bincount(self.membership)
        _,self.graph=graph_for(self.points,self.normals,self.membership)

    def test_gamma_zero_bypass_and_dtype(self):
        with patch("scripts.evaluate_sp_e3.smoothness_descriptor",side_effect=AssertionError("spectrum called")), \
             patch("scripts.evaluate_sp_e3.cluster",wraps=cluster) as clustered:
            result=postprocess_e3(self.ref,None,"topology",0,.5)
            self.assertIs(clustered.call_args.args[0],self.f)
        np.testing.assert_array_equal(result.labels,cluster(self.f,.5))
        np.testing.assert_array_equal(expand(result.raw_types,self.membership),self.raw[self.membership])
        self.assertEqual(result.feature_dtype,"float32")

    def test_positive_gamma_common_fusion_and_fallback(self):
        for mode in ("topology","boundary_normal"):
            desc=smoothness_descriptor(self.graph,self.f,mode,CFG)
            with patch("scripts.evaluate_sp_e3.cluster",wraps=cluster) as clustered:
                result=postprocess_e3(self.ref,self.graph,mode,.5,.65,descriptor=desc)
                x,bw=clustered.call_args.args
                np.testing.assert_array_equal(x,np.concatenate((self.f,.5*desc.Us),axis=1)); self.assertEqual(bw,.65)
                self.assertEqual(result.feature_dtype,"float64")
        _,empty=graph_for(np.zeros_like(self.points),self.normals,self.membership)
        result=postprocess_e3(self.ref,empty,"topology",.5,.65,CFG)
        np.testing.assert_array_equal(result.labels,cluster(self.f,.65)); self.assertEqual(result.feature_dtype,"float32")
        # Singleton with a different feature width is still a valid reference.
        singleton=ReferenceOutput(np.ones((1,5),np.float32),np.ones((1,5),np.float32),np.array([2]))
        np.testing.assert_array_equal(postprocess_e3(singleton,None,"topology",0,.5).labels,[0])

    def test_ground_truth_type_and_analytic_isolation(self):
        original=postprocess_e3(self.ref,self.graph,"boundary_normal",.5,.5,CFG)
        sample=dict(point2sp=self.membership,orig_instance_gt=np.array([0,0,0,0,1,1]),orig_type_gt=self.raw[self.membership],
                    purity=np.ones(3),analytic_active=np.zeros(3,dtype=bool),param_pred=np.ones((3,22)))
        record=Record("x",self.points,self.normals,self.membership,self.counts,self.ref,sample,{}, {})
        row,_,_,_,_=score_prediction(record,original)
        self.assertEqual(row["type_correct"],6)
        # GT and diagnostic arrays have no route into the graph or descriptor.
        sample.update(orig_instance_gt=np.arange(6),purity=np.zeros(3),analytic_active=np.ones(3,dtype=bool),param_pred=np.zeros((3,22)))
        altered=ReferenceOutput(self.f,self.f,np.array([0,0,0]))
        _,new_graph=graph_for(self.points,self.normals,self.membership)
        np.testing.assert_array_equal(self.graph.edge_index,new_graph.edge_index)
        np.testing.assert_array_equal(self.graph.mean_smoothness,new_graph.mean_smoothness)
        one=smoothness_descriptor(self.graph,self.f,"boundary_normal",CFG)
        two=smoothness_descriptor(new_graph,altered.F,"boundary_normal",CFG)
        compare_descriptors(one,two,1e-9)
        np.testing.assert_array_equal(original.labels,postprocess_e3(altered,new_graph,"boundary_normal",.5,.5,CFG).labels)
        self.assertNotEqual(score_prediction(record,original)[0]["miou"],row["miou"])

    def test_cache_descriptor_and_partition_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"graph.h5"; identity=dict(schema="boundary_v1",M=3,N=6)
            publish(path,identity,self.graph); cached=read(path,identity)
            for mode in ("topology","boundary_normal"):
                one=smoothness_descriptor(self.graph,self.f,mode,CFG)
                two=smoothness_descriptor(cached,self.f,mode,CFG)
                compare_descriptors(one,two,1e-9)
                a=postprocess_e3(self.ref,self.graph,mode,.5,.5,descriptor=one)
                b=postprocess_e3(self.ref,cached,mode,.5,.5,descriptor=two)
                np.testing.assert_array_equal(a.labels,b.labels)
