import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from scripts.sp_e0_data import csv_rows, save_json
from scripts.sp_e2_validation import Trial, Validation, config, load_json, table
from scripts.sweep_sp_e2_members import MemberTrial
from scripts.sweep_sp_e2_rms import (CONFIG, RMSTrial, References, checked_references, compare, replay, run_sweep)


class RMSRunnerTests(unittest.TestCase):
    def test_sweep_dry_run_dispatches_e2_03(self):
        env = os.environ.copy()
        env.pop("SLURM_JOB_ID", None)
        command = shlex.split(subprocess.check_output(
            ["bash", "run_e2_03.sh", "sweep", "--split", "val", "--dry-run"], text=True, env=env))
        self.assertEqual(command[0], "sbatch")
        self.assertEqual(Path(command[-4]).name, "run_e2_03.sh")
        self.assertEqual(command[-3:], ["sweep", "--split", "val"])

    def test_frozen_sources_and_reduced_end_to_end(self):
        bundle = Validation()
        settings = config(CONFIG)
        refs = checked_references(bundle, settings)
        self.assertEqual(len(bundle.val_ids), 3999)
        self.assertEqual(len(bundle.selection_ids), 100)
        bad = dict(settings, selection_ids_sha256="changed")
        with self.assertRaises(ValueError):
            checked_references(bundle, bad)
        with self.assertRaises(ValueError):
            bundle.records(["held-out-id"])
        self.assertNotEqual(refs.shared.id, MemberTrial(**load_json(refs.mean/"summary.json")["trial"]).id)
        self.assertNotEqual(refs.shared.id, Trial(**load_json(refs.mean/"summary.json")["trial"]).id)

        bundle.val_ids = bundle.selection_ids[:4]
        bundle.selection_ids = bundle.val_ids[:2]
        bundle.selection = dict(bundle.selection, sigma_multipliers=[1., 2.], K=[4, 8],
                                beta=[.25, 1.], bandwidths=[.5, .7])
        policy = settings["numeric_policy"]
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
            with self.assertRaises(ValueError):
                replay(replay_folder, bundle, policy, 1, root/"selection.json", {"fixture": False})
            subset = {}
            for name in ("mean", "centroid", "shared_mean", "shared_centroid"):
                original = getattr(refs, name)
                folder = root/name
                folder.mkdir()
                obj = {r["object_id"]: r for r in table(original/"objects.csv")}
                inst = table(original/"instances.csv")
                csv_rows(folder/"objects.csv", [obj[oid] for oid in bundle.val_ids])
                csv_rows(folder/"instances.csv", [r for oid in bundle.val_ids for r in inst if r["object_id"] == oid])
                masks = load_json(original/"active_masks.json")
                save_json(folder/"active_masks.json", {oid: masks[oid] for oid in bundle.val_ids})
                subset[name] = folder
            comparison = root/"compare"
            comparison.mkdir()
            compare(comparison, bundle, policy, 1, root/"selection.json", replay_folder/"replay.json",
                    {"fixture": True}, References(refs.shared, **subset))
            handoff = load_json(comparison/"E2_03_HANDOFF.json")
            self.assertEqual(handoff["status"], "PASS")
            self.assertEqual(set(handoff["shared"]), {"mean", "centroid"})
            self.assertEqual(len(table(comparison/"shared_vs_mean"/"objects.csv")), 4)
            self.assertNotEqual(RMSTrial(.5, 1., 8, 1.).id, MemberTrial(.5, 1., 8, 1.).id)
