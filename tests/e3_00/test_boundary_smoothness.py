import unittest

import numpy as np
from scipy.spatial.distance import pdist

from test_boundary_graph import CFG
from utils.sp_boundary_graph import BoundaryGraph
from utils.sp_boundary_smoothness import smoothness_descriptor


def graph(nodes, edges, weights):
    return BoundaryGraph(nodes,np.asarray(edges,dtype=np.int64).reshape(-1,2).T,np.ones(len(edges),dtype=np.int64),
                         np.ones(len(edges),dtype=np.int64),np.zeros(len(edges)),np.asarray(weights,dtype=float))


class SpectrumTests(unittest.TestCase):
    def test_two_node_formula_and_shared_scaling(self):
        f=np.array([[0.],[2.]],dtype=np.float32)
        g=graph(2,[(0,1)],[np.exp(-10.125)])
        for mode,w in (("topology",1.),("boundary_normal",g.mean_smoothness[0])):
            d=smoothness_descriptor(g,f,mode,CFG)
            self.assertEqual(d.diagnostics["s_F"],2.)
            self.assertEqual(d.diagnostics["dmax"],1)
            unscaled=d.Us*np.sqrt(2)/d.diagnostics["s_F"]
            np.testing.assert_allclose(pdist(unscaled,"sqeuclidean"),2*np.exp(-4*w),atol=1e-9)

    def test_disconnected_repeated_modes_isolates_and_constant(self):
        for n in (5,20):
            g=graph(n,[(0,1),(2,3)],[1.,1.]); f=np.ones((n,3))
            top=smoothness_descriptor(g,f,"topology",CFG)
            bnd=smoothness_descriptor(g,f,"boundary_normal",CFG)
            self.assertTrue(top.diagnostics["constant_semantic"])
            self.assertEqual(top.diagnostics["s_F"],1.); self.assertEqual(top.Us.shape,(n,4))
            np.testing.assert_array_equal(top.Us[4:],0)
            np.testing.assert_allclose(top.Us@top.Us.T,bnd.Us@bnd.Us.T,atol=1e-9)
            self.assertLessEqual(pdist(top.Us[:4]).max(),1+1e-9)
            np.testing.assert_allclose(top.eigenvalues,[0,0,2,2],atol=1e-9)

    def test_shared_degree_and_permutation_equivariance(self):
        g=graph(5,[(0,1),(0,2),(2,3)],[.2,.3,.4]); f=np.arange(15).reshape(5,3)
        top=smoothness_descriptor(g,f,"topology",CFG); bnd=smoothness_descriptor(g,f,"boundary_normal",CFG)
        self.assertEqual(top.diagnostics["dmax"],2); self.assertEqual(bnd.diagnostics["dmax"],2)
        self.assertEqual(top.diagnostics["s_F"],bnd.diagnostics["s_F"])
        permutation=np.array([2,0,4,1,3]); g2=graph(5,np.sort(permutation[g.edge_index.T],axis=1),g.mean_smoothness)
        f2=np.empty_like(f); f2[permutation]=f
        d=smoothness_descriptor(g2,f2,"boundary_normal",CFG)
        np.testing.assert_allclose(bnd.Us@bnd.Us.T,(d.Us@d.Us.T)[np.ix_(permutation,permutation)],atol=1e-9)

    def test_no_contact_and_nonfinite_semantic(self):
        for n in (1,5):
            g=graph(n,[],[]); f=np.ones((n,2))
            d=smoothness_descriptor(g,f,"topology",CFG)
            self.assertIsNone(d.Us); self.assertEqual(d.diagnostics["fallback"],"insufficient_contacts")
            f[0,0]=np.nan
            with self.assertRaises(ValueError): smoothness_descriptor(g,f,"topology",CFG)
