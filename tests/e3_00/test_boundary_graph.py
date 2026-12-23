import unittest

import numpy as np
from scipy.spatial.distance import cdist

from scripts.sp_e2_data import config
from utils.sp_boundary_graph import Contacts, aggregate_boundary_graph, build_contacts, local_spacing, point_knn


CFG = config("configs/e3/e3_00_boundary_graph_audit.yaml")


def brute(points, membership):
    n = len(points)
    k = min(8, n-1)
    if not k:
        return np.empty((0,2), dtype=np.int64)
    d = cdist(points, points)
    np.fill_diagonal(d, np.inf)
    ids = np.argsort(d, axis=1, kind="stable")[:, :k]
    distances = np.take_along_axis(d, ids, axis=1)
    r = np.array([np.median(x[x > 0]) if (x > 0).any() else 0 for x in distances])
    if not r.any():
        return np.empty((0,2), dtype=np.int64)
    r[r == 0] = np.median(r[r > 0])
    pairs = sorted({tuple(sorted((p, q))) for p, line in enumerate(ids) for q in line
                    if membership[p] != membership[q] and d[p,q] <= 2*min(r[p],r[q])})
    return np.array(pairs, dtype=np.int64).reshape(-1,2)


def graph_for(points, normals, membership):
    counts = np.bincount(membership)
    contacts = build_contacts(points, membership, counts, CFG)
    return contacts, aggregate_boundary_graph(contacts, normals, membership, counts, CFG)


class GraphTests(unittest.TestCase):
    def test_exact_neighbors_ties_duplicates_and_oracle(self):
        # More than k equal-distance candidates, with duplicate coordinates.
        points = np.vstack(([0,0,0], np.repeat(np.eye(3), 4, axis=0), [[0,0,0],[-1,0,0]]))
        d = cdist(points, points); np.fill_diagonal(d, np.inf)
        expected = np.argsort(d, axis=1, kind="stable")[:, :8]
        for _ in range(2):
            neighbors, distances, ties, _ = point_knn(points.astype(float), 8)
            np.testing.assert_array_equal(neighbors, expected)
            np.testing.assert_allclose(distances, np.take_along_axis(d, expected, axis=1))
            self.assertGreater(ties, 0)
        membership = np.arange(len(points))%3
        contacts, graph = graph_for(points, np.tile([0,0,1.], (len(points),1)), membership)
        np.testing.assert_array_equal(contacts.point_pairs, brute(points, membership))
        self.assertIn((0,13), set(map(tuple, contacts.point_pairs)))
        self.assertEqual(graph.contact_count.sum(), len(contacts.point_pairs))
        self.assertLessEqual(contacts.audit["unique_pairs"], len(points)*8)

    def test_local_scale_fallback(self):
        spacing, missing = local_spacing(np.array([[0,0,0],[0,2,4],[1,2,3]], dtype=float))
        np.testing.assert_array_equal(spacing,[2.5,3,2]); self.assertEqual(missing,1)
        points = np.vstack((np.zeros((10,3)), [[1,0,0],[2,0,0]]))
        membership = np.arange(len(points))%2
        contacts, _ = graph_for(points, np.ones_like(points), membership)
        np.testing.assert_array_equal(contacts.point_pairs, brute(points,membership))
        self.assertGreater(contacts.audit["spacing_fallbacks"],0)

    def test_singleton_coincident_and_disconnected(self):
        for points, membership in [(np.zeros((1,3)), np.array([0])), (np.zeros((30,3)),np.arange(30)%2),
                                   (np.arange(15).reshape(5,3), np.zeros(5,dtype=int)),
                                   (np.vstack((np.arange(9)[:,None]*[1,0,0], 100+np.arange(9)[:,None]*[1,0,0])),np.repeat([0,1],9))]:
            contacts, graph = graph_for(points, np.ones_like(points), membership)
            self.assertEqual(contacts.point_pairs.shape,(0,2)); self.assertEqual(graph.edge_index.shape,(2,0))
            self.assertEqual(graph.audit["components"],len(np.unique(membership)))
        contacts, graph = graph_for(np.array([[0,0,0],[1,0,0]]), np.array([[0,0,1],[1,0,0]]),np.array([0,1]))
        self.assertEqual(graph.contact_count.tolist(),[1]); self.assertEqual(contacts.audit["directed_pairs"],2)

    def test_random_oracle_rigid_scale_and_permuted_nodes(self):
        rng = np.random.default_rng(42)
        points = rng.normal(size=(56,3)); membership = np.arange(56)%4
        normals = rng.normal(size=(56,3))
        a,g = graph_for(points,normals,membership)
        np.testing.assert_array_equal(a.point_pairs,brute(points,membership))
        rotation,_ = np.linalg.qr(rng.normal(size=(3,3))); permutation=np.array([2,0,3,1])
        b,h = graph_for(3*points@rotation+[4,3,2],normals@rotation,permutation[membership])
        np.testing.assert_array_equal(a.point_pairs,b.point_pairs)
        for mode in ("topology","boundary_normal"):
            np.testing.assert_allclose(g.adjacency(mode),h.adjacency(mode)[np.ix_(permutation,permutation)],atol=1e-9)

    def test_angles_mean_of_affinities_and_invalid_fallback(self):
        angles = np.deg2rad([0,180,20,90])
        normals = np.vstack((np.tile([2.,0,0],(6,1)),np.column_stack((np.cos(angles),np.sin(angles),np.zeros(4))),
                             [[np.nan,1,0],[0,0,0]],[[np.inf,0,0],[0,0,1.]]))
        pairs = np.array([[0,6],[1,7],[2,8],[3,9],[4,10],[5,11],[12,13]],dtype=np.int64)
        membership = np.array([0]*6+[1]*6+[1,2]); counts=np.bincount(membership)
        graph=aggregate_boundary_graph(Contacts(pairs,np.ones(7)),normals,membership,counts,CFG)
        expected = np.exp(-.5*np.array([0,0,1,4.5])**2)
        np.testing.assert_allclose(graph.mean_smoothness,[expected.mean(),1],atol=1e-9)
        np.testing.assert_allclose(graph.valid_contact_count,[4,0]); np.testing.assert_allclose(graph.contact_count,[6,1])
        self.assertTrue(np.isnan(graph.mean_angle_rad[1])); self.assertEqual(graph.audit["all_invalid_edges"],1)
        np.testing.assert_allclose(graph.contact_angles[:4],np.deg2rad([0,0,20,90]),atol=1e-9)
        top, bnd = graph.adjacency("topology"),graph.adjacency("boundary_normal")
        self.assertTrue((bnd<=top).all()); np.testing.assert_array_equal(bnd,bnd.T)

    def test_contact_geometry(self):
        # Same flat patch split between two nodes. Perpendicular normals on the
        # identical point topology yield a smaller edge weight.
        xyz=np.array([[x,y,0] for x in range(4) for y in range(4)],dtype=float)
        membership=(xyz[:,0]>=2).astype(int); normals=np.tile([0.,0,1],(len(xyz),1))
        contacts, coplanar=graph_for(xyz,normals,membership)
        np.testing.assert_allclose(coplanar.mean_smoothness,1)
        normals[membership==1]=[1,0,0]; _,sharp=graph_for(xyz,normals,membership)
        np.testing.assert_array_equal(coplanar.edge_index,sharp.edge_index)
        np.testing.assert_allclose(sharp.mean_smoothness,np.exp(-10.125),atol=1e-9)
        # Curved-strip neighboring normals vary less than the full-node means.
        theta=np.linspace(0,2.4,40); xyz=np.column_stack((np.cos(theta),np.sin(theta),theta*0))
        membership=np.repeat([0,1],20); _,curved=graph_for(xyz,xyz,membership)
        self.assertGreater(curved.mean_smoothness[0],np.exp(-.5*(1.2/(np.pi/9))**2))
        self.assertGreater(len(contacts.point_pairs),0)

    def test_invalid_inputs(self):
        xyz=np.zeros((2,3))
        for membership,counts in (([0,2],[1,1]),([0,0],[1,1]),([0.,1.],[1,1]),([0,1],[2,0])):
            with self.assertRaises(ValueError): build_contacts(xyz,np.array(membership),np.array(counts),CFG)
        xyz[0,0]=np.inf
        with self.assertRaises(ValueError): build_contacts(xyz,np.array([0,1]),np.array([1,1]),CFG)
