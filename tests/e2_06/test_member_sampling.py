from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.evaluate_sp_e2_sampled import compare_object, score_mode
from scripts.sp_e2_validation import Trial, Validation, config
from scripts.sweep_sp_e2_sampled import CONFIG, checked_reference, run, replay_matches
from utils.sp_member_sampling import sample_members
from utils.sp_primitive_geometry import decode_candidates, primitive_squared_residual, gaussian


class SamplingTests(unittest.TestCase):
    def test_sizes_nested_ids_and_reordering(self):
        counts = np.array([1, 2, 8, 9, 16, 17, 32, 33, 100])
        membership = np.repeat(np.arange(len(counts)), counts)
        ids = np.arange(len(membership))
        samples = sample_members("00042", membership, counts, (8,16,32), 42)
        for cap, sample in samples.items():
            np.testing.assert_array_equal(sample.counts, np.minimum(cap, counts))
            self.assertEqual(len(np.unique(sample.row_ids)), len(sample.row_ids))
            for node in np.flatnonzero(counts <= cap):
                np.testing.assert_array_equal(np.intersect1d(sample.row_ids, ids[membership==node]), ids[membership==node])
            np.testing.assert_array_equal(sample.row_ids, sample_members("00042",membership,counts,[cap],42)[cap].row_ids)
        self.assertTrue(set(samples[8].row_ids)<=set(samples[16].row_ids)<=set(samples[32].row_ids))
        order=np.random.default_rng(42).permutation(len(ids))
        nodes=np.arange(len(counts))[::-1]
        perm=sample_members("00042",np.argsort(nodes)[membership[order]],counts[nodes],(8,16,32),42,
                            row_ids=ids[order],node_ids=nodes)
        for cap in samples:
            np.testing.assert_array_equal(samples[cap].row_ids,perm[cap].row_ids)
        self.assertNotEqual(samples[8].digest,sample_members("00042",membership,counts,[8],43)[8].digest)
        self.assertNotEqual(samples[8].digest,sample_members("42",membership,counts,[8],42)[8].digest)

    def test_fixed_digest_across_python_hash_seeds(self):
        expected = "c6ec51292eba36bba3a614fb2230c79b6698900645f1b237fb0ede0dda19e97b"
        code = ("import numpy as np; from utils.sp_member_sampling import sample_members; "
                "c=np.array([9,17]); m=np.repeat(np.arange(2),c); "
                "print(sample_members('00042',m,c,[8],42)[8].digest)")
        for seed in ("1", "99"):
            env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
            out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
            self.assertEqual(out.strip(), expected)

    def test_invalid_inputs(self):
        for membership, counts, caps, seed in (
            (np.array([0,2]),np.array([1,1]),[8],42),
            (np.array([0,0]),np.array([1,1]),[8],42),
            (np.array([0,1]),np.array([1,1]),[0],42),
            (np.array([0,1]),np.array([1,1]),[8],-1)):
            with self.assertRaises(ValueError):
                sample_members("001",membership,counts,caps,seed)

    def test_mean_sample_denominator_and_all_members(self):
        counts=np.array([9,2,1])
        membership=np.repeat(np.arange(3),counts)
        points=np.column_stack((np.linspace(-1,1,len(membership)),np.zeros((len(membership),2))))
        raw=np.array([1,5,2])
        params=np.zeros((3,22))
        params[0,4]=1
        params[1,3]=1
        production=dict(embedding=np.random.default_rng(42).normal(size=(3,128)).astype("float32"),
                        pred_type_raw=raw,param_pred=params)
        sample=dict(object_id="001",point2sp=membership,sp_size=counts,raw_hits=counts,
                    orig_instance_gt=membership.copy(),orig_type_gt=raw[membership])
        trial=Trial(.7,.33,8,.25)
        policy=config(CONFIG)["numeric_policy"]
        exact=score_mode(production,sample,points,trial,policy,None,42,export=True)
        sampled=score_mode(production,sample,points,trial,policy,8,42,export=True)
        retained=sample_members("001",membership,counts,[8],42)[8]
        kinds,decoded,_=decode_candidates(raw,params)
        from utils.sp_primitive_geometry import SLICES
        expected=np.empty((2,2))
        for i in range(2):
            rows=retained.positions[membership[retained.positions]==i]
            for j in range(2):
                expected[i,j]=gaussian(primitive_squared_residual(points[rows],kinds[j],
                                                decoded[j:j+1,SLICES[kinds[j]]]),trial.sigma).mean()
        np.testing.assert_allclose(sampled[2].weights[trial.sigma],expected,atol=1e-12)
        full=score_mode(production,sample,points,trial,policy,32,42)
        np.testing.assert_array_equal(full[2].weights[trial.sigma],exact[2].weights[trial.sigma])
        self.assertEqual(full[0][0]["partition_sha256"],exact[0][0]["partition_sha256"])
        self.assertEqual(sampled[0][0]["points"],len(membership))
        altered=dict(sample,orig_instance_gt=np.zeros(len(membership),dtype=int),orig_type_gt=np.zeros(len(membership),dtype=int))
        same=score_mode(production,altered,points,trial,policy,8,42)
        np.testing.assert_array_equal(same[2].weights[trial.sigma],sampled[2].weights[trial.sigma])
        self.assertEqual(same[0][0]["partition_sha256"],sampled[0][0]["partition_sha256"])
        with patch("scripts.evaluate_sp_e2_sampled.sample_members",side_effect=AssertionError):
            direct=score_mode(production,sample,points,Trial(.5),policy,8,42)
        self.assertEqual(direct[0][0]["fallback"],"semantic_control")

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
            self.assertEqual(set(s["scores"]),{"exact","S8","S16","S32","parent_locked"})
