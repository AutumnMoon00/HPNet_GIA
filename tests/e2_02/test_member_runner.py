from pathlib import Path
import tempfile
import unittest

from scripts.sp_e2_data import config, table
from scripts.sp_e0_data import csv_rows
from scripts.sp_e2_validation import Trial, Validation, load_json
from scripts.sweep_sp_e2_members import (CONFIG, MemberTrial, check_centroid, compare, replay, run_sweep)


class MemberRunnerTests(unittest.TestCase):
    def test_reduced_real_data_selection_and_replay(self):
        settings = config(CONFIG)
        bundle = Validation()
        centroid_trial, centroid_folder = check_centroid(bundle, settings)
        bundle.val_ids = bundle.selection_ids[:4]
        bundle.selection_ids = bundle.selection_ids[:2]
        bundle.selection = dict(bundle.selection, sigma_multipliers=[1., 2.], K=[4, 8],
                                beta=[.25, 1.], bandwidths=[.5, .7])
        policy = settings["numeric_policy"]
        self.assertNotEqual(MemberTrial(.5, bundle.s0, 8, 1.).id, Trial(.5, bundle.s0, 8, 1.).id)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run_sweep(root, bundle, policy, 1, {"fixture": True})
            self.assertEqual(len(table(root/"stage_a.csv")), 2)
            self.assertEqual(len(table(root/"stage_b.csv")), 16)
            self.assertEqual(len(table(root/"stage_c.csv")), 3)
            self.assertEqual(sum(r["reused"] == "True" for r in table(root/"stage_b.csv")), 2)
            replay_folder = root/"replay"
            replay_folder.mkdir()
            replay(replay_folder, bundle, policy, 1, root/"selection.json", {"fixture": True})
            self.assertEqual(load_json(replay_folder/"replay.json")["status"], "PASS")
            archived = root/"archived"
            archived.mkdir()
            for filename in ("objects.csv", "instances.csv"):
                csv_rows(archived/filename, [row for row in table(centroid_folder/filename)
                                           if row["object_id"] in bundle.val_ids])
            comparison = root/"compare"
            comparison.mkdir()
            compare(comparison, bundle, policy, 1, root/"selection.json", replay_folder/"replay.json",
                    {"fixture": True}, centroid_trial, archived)
            self.assertEqual(load_json(comparison/"E2_02_HANDOFF.json")["status"], "PASS")
            with self.assertRaises(ValueError):
                replay(replay_folder, bundle, policy, 1, root/"selection.json", {"fixture": False})
