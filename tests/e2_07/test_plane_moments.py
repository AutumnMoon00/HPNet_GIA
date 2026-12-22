from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.evaluate_sp_e2_plane_moments import processor
from scripts.sp_e2_validation import Trial, Validation, config
from scripts.sweep_sp_e2_plane_moments import CONFIG, checked_reference, run, replay_matches
from utils.sp_member_rms import member_mean_squared_residuals
from utils.sp_plane_moment_rms import population_moments, plane_moment_residuals
from utils.sp_primitive_geometry import decode_candidates


class PlaneMomentTests(unittest.TestCase):
    def fixture(self):
        points=np.array([[1.,2.,3.],[2.,4.,5.],[-1.,-2.,-3.],[0.,0.,0.],
                         [2.,4.,5.],[3.,-2.,1.],[2.,1.,1.]])
        mem=np.array([0,1,0,2,1,1,3])
        counts=np.bincount(mem)
        raw=np.array([1,4,5,2])
        params=np.zeros((4,22))
        params[0,4:8]=[1,2,-1,.3]
        params[1,8:15]=[0,0,1,0,0,0,2]
        params[2,:4]=[0,0,0,1]
        kinds,decoded,_=decode_candidates(raw,params)
        return points,mem,counts,kinds,decoded

    def test_population_covariance_with_singletons_and_correlation(self):
        points,mem,counts,*_=self.fixture()
        centers,cov=population_moments(points,mem,counts)
        for i in range(len(counts)):
            xyz=points[mem==i]
            delta=xyz-xyz.mean(axis=0)
            np.testing.assert_allclose(centers[i],xyz.mean(axis=0),atol=1e-14)
            np.testing.assert_allclose(cov[i],delta.T@delta/len(xyz),atol=1e-14)
        self.assertNotEqual(cov[0,0,1],0.)
        np.testing.assert_array_equal(cov[2],np.zeros((3,3)))

    def test_exact_mixed_planes_and_nonplanes_in_reordered_blocks(self):
        points,mem,counts,kinds,decoded=self.fixture()
        for candidates in (np.array([2,0,1]),np.array([2,1]),np.array([0]),np.array([],dtype=int)):
            for all_sources in (False,True):
                args=points,mem,counts,kinds,decoded,candidates
                exact=member_mean_squared_residuals(*args,point_chunk=2,candidate_chunk=1,all_sources=all_sources)
                stats={}
                moments=plane_moment_residuals(*args,point_chunk=2,candidate_chunk=1,all_sources=all_sources,timings=stats)
                np.testing.assert_allclose(moments,exact,atol=1e-12,rtol=1e-10)
                nonplane=kinds[candidates]!=1
                np.testing.assert_array_equal(moments[:,nonplane],exact[:,nonplane])
                n=len(points) if all_sources else counts[candidates].sum()
                self.assertEqual(stats["candidate_point_pairs"]+stats["plane_point_pairs_avoided"],n*len(candidates))
        shift=np.array([100.,-40.,9.])
        translated=decoded.copy()
        translated[0,7]+=translated[0,4:7]@shift
        a=plane_moment_residuals(points,mem,counts,kinds,decoded,np.array([0]),all_sources=True)
        b=plane_moment_residuals(points+shift,mem,counts,kinds,translated,np.array([0]),all_sources=True)
        np.testing.assert_allclose(a,b,atol=1e-12)
        with self.assertRaises(ValueError):
            plane_moment_residuals(points,mem,counts+1,kinds,decoded,np.array([0]))

    def test_beta_zero_bypasses_moments(self):
        with patch("scripts.evaluate_sp_e2_plane_moments.plane_moment_residuals",side_effect=AssertionError):
            proc,q,_=processor(dict(embedding=np.zeros((1,128))),None,None,None,Trial(.5),
                               config(CONFIG)["numeric_policy"],"moments")
        self.assertIsNone(q)
        self.assertEqual(proc.predict(Trial(.5)).diagnostics["fallback"],"semantic_control")

    def test_reduced_real_data_and_replay(self):
        bundle=Validation()
        settings=config(CONFIG)
        ref=checked_reference(bundle,settings)
        ids=bundle.selection_ids[:3]
        with tempfile.TemporaryDirectory() as temp:
            a,b=Path(temp)/"first",Path(temp)/"second"
            a.mkdir()
            b.mkdir()
            s=run(a,bundle,ids,ref,settings,1)
            r=run(b,bundle,ids,ref,settings,1)
            replay_matches(b,a,r)
            self.assertEqual(s["scores"]["exact"],s["scores"]["moments"])
            self.assertEqual(s["equivalence"]["mean_original_point_ari"],1.)
