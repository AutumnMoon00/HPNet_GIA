import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.evaluate_sp_e2_geometry_only import evaluate_geometry_only, predict_geometry
from scripts.sp_e2_validation import Trial, Validation, config, load_json, table
from scripts.sweep_sp_e2_geometry_only import (CONFIG, checked_reference, choose_bandwidth, replay, run_sweep)
from utils.sp_clustering import cluster


class GeometryOnlyTests(unittest.TestCase):
    def test_clusters_g_without_semantic_columns_or_beta(self):
        f = np.full((4, 128), 99., dtype=np.float32)
        g = np.array([[-2., 0.], [2., 0.], [0., 0.], [0., 0.]])
        valid = active = np.array([True, True, False, False])
        with patch("scripts.evaluate_sp_e2_geometry_only.cluster", wraps=cluster) as clustered:
            p = predict_geometry(f, (g, valid, active, {}), 0.3, 0.5,
                                 lambda: self.fail("Usable geometry called fallback"))
        self.assertIs(clustered.call_args.args[0], g)
        self.assertEqual(clustered.call_args.args[1], 0.3)
        self.assertEqual(len(p.labels), 4)
        self.assertEqual(p.labels[2], p.labels[3])
        self.assertEqual(p.diagnostics["support"], "partial_nodes")

    def test_fallback_is_cached_at_parent_bandwidth(self):
        f = np.array([[0.], [0.25], [0.65]], dtype=np.float32)
        production = dict(embedding=f, pred_type_raw=np.full(3, 2), param_pred=np.zeros((3, 22)))
        membership = np.array([0, 1, 1, 2])
        points = np.zeros((4, 3))
        counts = np.bincount(membership)
        sample = dict(point2sp=membership, sp_size=counts, object_id="unsupported", raw_hits=counts,
                      orig_instance_gt=membership.copy(), orig_type_gt=np.full(len(membership), 2))
        policy = config(CONFIG)["numeric_policy"]
        with patch("scripts.evaluate_sp_e2.cluster", wraps=cluster) as clustered:
            results, parent, _, _ = evaluate_geometry_only(production, sample, points, [0.3, 1.3], policy,
                                                           Trial(.7, .33, 8, .25), 0.5, control=True)
        self.assertEqual(clustered.call_count, 1)
        self.assertIs(clustered.call_args.args[0], f)
        self.assertEqual(clustered.call_args.args[1], 0.5)
        for row, instances, masks, _ in results.values():
            self.assertEqual(row["partition_sha256"], parent[0]["partition_sha256"])
            self.assertEqual(instances, parent[1])
            self.assertEqual(row["bandwidth_used"], 0.5)
            self.assertEqual(row["support"], "fallback")
            self.assertFalse(any(masks["active_mask"]))
        changed = dict(sample, orig_instance_gt=np.zeros(len(membership), dtype=int),
                       orig_type_gt=np.full(len(membership), 4), purity=np.linspace(0, 1, 3))
        again, *_ = evaluate_geometry_only(production, changed, points, [0.3], policy, Trial(.7, .33, 8, .25), .5)
        self.assertEqual(again[0.3][0]["partition_sha256"], parent[0]["partition_sha256"])

    def test_uniform_graph_falls_back_even_with_full_support(self):
        params = np.zeros((2, 22))
        params[:, 4] = 1.
        f = np.array([[0.], [1.]], dtype=np.float32)
        production = dict(embedding=f, pred_type_raw=np.ones(2, dtype=int), param_pred=params)
        sample = dict(point2sp=np.arange(2), sp_size=np.ones(2, dtype=int), object_id="uniform",
                      raw_hits=np.ones(2), orig_instance_gt=np.arange(2), orig_type_gt=np.ones(2, dtype=int))
        policy = config(CONFIG)["numeric_policy"]
        outcome, parent, _, _ = evaluate_geometry_only(production, sample, np.zeros((2, 3)),
                                                       [1.3], policy, Trial(.7, .33, 8, .25), .5, control=True)
        row, _, masks, _ = outcome[1.3]
        self.assertTrue(all(masks["active_mask"]))
        self.assertEqual(row["support"], "fallback")
        self.assertEqual(row["fallback"], "uniform_affinity")
        self.assertEqual(row["bandwidth_used"], 0.5)
        self.assertEqual(row["partition_sha256"], parent[0]["partition_sha256"])

    def test_rank_and_dry_run(self):
        self.assertEqual(choose_bandwidth({.3: .7, .5: .7 - 1e-10, .7: .68}, .5, 1e-8), .5)
        self.assertEqual(choose_bandwidth({.3: .7, .5: .7 - 1e-6}, .5, 1e-8), .3)
        env = os.environ.copy()
        env.pop("SLURM_JOB_ID", None)
        cmd = shlex.split(subprocess.check_output(
            ["bash", "run_e2_04.sh", "sweep", "--split", "val", "--dry-run"], text=True, env=env))
        self.assertEqual(cmd[0], "sbatch")
        self.assertEqual(Path(cmd[-4]).name, "run_e2_04.sh")
        self.assertEqual(cmd[-3:], ["sweep", "--split", "val"])

    def test_reduced_real_data_sweep_replay_and_comparisons(self):
        bundle = Validation()
        settings = config(CONFIG)
        ref = checked_reference(bundle, settings)
        self.assertEqual((ref.trial.sigma, ref.trial.k, ref.trial.bandwidth), (0.3336180698571568, 8, 0.7))
        with self.assertRaises(ValueError):
            checked_reference(bundle, dict(settings, selection_ids_sha256="changed"))
        with self.assertRaises(ValueError):
            bundle.records(["held-out-id"])
        bundle.val_ids = bundle.selection_ids[:4]
        bundle.selection_ids = bundle.val_ids[:2]
        policy = settings["numeric_policy"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run_sweep(root, bundle, policy, 1, {"fixture": True}, ref)
            self.assertEqual(len(table(root/"bandwidth_sweep.csv")), 6)
            selection = load_json(root/"selection.json")
            self.assertIn(.5, selection["evaluated_bandwidths"])
            self.assertIn(.7, selection["evaluated_bandwidths"])
            folder = root/"replay"
            folder.mkdir()
            replay(folder, bundle, policy, 1, root/"selection.json", {"fixture": True}, ref)
            handoff = load_json(folder/"E2_04_HANDOFF.json")
            self.assertEqual(handoff["status"], "PASS")
            self.assertEqual(sum(r["objects"] for r in handoff["geometry_support"].values()), 4)
            self.assertEqual(len(table(folder/"selected_vs_hybrid"/"objects.csv")), 4)
            with self.assertRaises(ValueError):
                replay(folder, bundle, policy, 1, root/"selection.json", {"fixture": False}, ref)
