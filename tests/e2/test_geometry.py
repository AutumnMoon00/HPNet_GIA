import unittest

import numpy as np

from utils.sp_primitive_geometry import decode_candidates, gaussian, geometry_types, primitive_squared_residual


class GeometryTests(unittest.TestCase):
    def test_exact_surfaces_and_transforms(self):
        rotation = np.array([[0,1,0],[0,0,1],[1,0,0]])
        translation = np.array([3,-2,7])
        fixtures = [(1,[1,0,0,2],[[2,1,0],[4,2,0]],[0,4]),
                    (5,[1,2,3,2],[[3,2,3],[5,2,3]],[0,4]),
                    (4,[0,0,1,0,0,3,2],[[0,2,8],[4,0,2]],[0,4]),
                    (3,[0,0,0,0,0,1,np.pi/4],[[0,0,0],[2,0,2],[0,0,-2]],[0,0,4])]
        for kind,params,points,expected in fixtures:
            p=np.array(params,dtype=float)
            x=np.array(points,dtype=float)
            for transform in (False,True):
                if transform:
                    x=x@rotation+translation
                    p[:3]=p[:3]@rotation
                    if kind in (3,5):
                        p[:3]+=translation
                    elif kind==1:
                        p[3]+=p[:3]@translation
                    if kind in (3,4):
                        p[3:6]=p[3:6]@rotation
                    if kind==4:
                        p[3:6]+=translation+8*p[:3]
                q=primitive_squared_residual(x,kind,p[None])
                np.testing.assert_allclose(q[:,0],expected,atol=1e-9)
                self.assertEqual(primitive_squared_residual(x,kind,p[None][:0]).shape,(len(x),0))

    def test_policy_and_scaling(self):
        raw=np.array([1,1,4,5,4,1,3,9,-1])
        params=np.full((len(raw),22),np.nan)
        params[:2,4:8]=[[0,0,2,8],[0,0,-3,-12]]
        params[2,8:15]=[0,0,2,1,2,3,-1]
        params[3,:4]=[0,0,0,2]
        params[4,8:15]=[0,0,0,1,2,3,1]
        kinds,decoded,reasons=decode_candidates(raw,params)
        self.assertEqual(reasons.tolist(),["valid","valid","invalid_radius","valid","zero_direction","nonfinite_slice","unverified_cone_layout","unsupported_spline","unknown_type"])
        q=primitive_squared_residual([[2,1,6]],1,decoded[:2,4:8])
        np.testing.assert_allclose(q,[[4,4]])
        np.testing.assert_allclose(gaussian(q,1),np.exp(-2))
        np.testing.assert_allclose(gaussian(np.array([1]),1),np.exp(-.5))
        np.testing.assert_array_equal(geometry_types(np.arange(10)),[9,1,2,3,4,5,9,9,2,9])
        self.assertEqual(params[0,6],2)
        with self.assertRaises(ValueError):
            gaussian(q,0)
