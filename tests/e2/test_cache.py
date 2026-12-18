import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from utils.sp_e2_prediction_cache import WIDTHS, publish, read
from utils.sp_feature_cache import file_sha


class CacheTests(unittest.TestCase):
    def test_validation_resume_and_mutation(self):
        identity=dict(split="val",nodes=1,producer="parent",geometry_sha256="g",mapping_sha256="m")
        arrays={k:np.zeros((1,w),np.float32) for k,w in WIDTHS.items()}
        arrays.update(pred_type_raw=np.array([0]),pred_type_geom=np.array([9]))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"object.h5"
            path.with_suffix(".partial").write_bytes(b"interrupted")
            publish(path,identity,arrays)
            digest=file_sha(path)
            publish(path,identity,arrays)
            for k,v in read(path,identity,digest).items():
                np.testing.assert_array_equal(v,arrays[k])
            for key in identity:
                with self.assertRaises(ValueError):
                    read(path,{**identity,key:"changed"})
            arrays["embedding"][0,0]=1
            with self.assertRaises(ValueError):
                publish(path,identity,arrays)
            with h5py.File(path,"r+") as f:
                f["embedding"][0,0]=2
            with self.assertRaises(ValueError):
                read(path,identity)
            with self.assertRaises(ValueError):
                read(path,identity,digest)
