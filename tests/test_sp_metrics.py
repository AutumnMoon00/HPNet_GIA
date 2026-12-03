import unittest

import numpy as np

from utils.sp_metrics import expand, score
from utils.sp_clustering import cluster


class MetricTests(unittest.TestCase):
    def test_expansion_and_mean_shift(self):
        np.testing.assert_array_equal(expand([9,2,4],[0,0,1,2,2]), [9,9,2,4,4])
        for n in (1, 10):
            np.testing.assert_array_equal(cluster(np.ones((n,128)), 0.85), np.zeros(n))

    def test_matches_and_masks(self):
        s = dict(point2sp=np.arange(5), orig_instance_gt=np.array([7,7,8,8,-1]),
                 orig_type_gt=np.array([9,-1,3,3,8]))
        kinds = np.array([9,0,3,4,8])
        perfect, instances = score(s, [2,2,0,0,4], kinds)
        self.assertEqual(perfect["miou"], 1)
        self.assertEqual((perfect["type_correct"], perfect["type_points"]), (2,3))
        self.assertEqual([r["support_bin"] for r in instances], ["2","2"])
        merged, _ = score(s, [2]*5, kinds)
        self.assertEqual((merged["miou"], merged["merges"], merged["unmatched_gt"]), (0.25,1,1))
        split, _ = score(s, [1,2,0,0,4], kinds)
        self.assertEqual((split["miou"], split["splits"], split["surplus_clusters"]), (0.75,1,1))
        s["orig_instance_gt"][:] = -1
        empty, instances = score(s, [2]*5, kinds)
        self.assertIsNone(empty["miou"])
        self.assertFalse(instances)
