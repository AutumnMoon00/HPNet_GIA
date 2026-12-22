import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from scripts.sp_e0_data import csv_rows, save_json
from scripts.sp_e2_validation import Trial, Validation, config, load_json, table
from scripts.sweep_sp_e2_members import MemberTrial
from scripts.sweep_sp_e2_legacy import CONFIG, LegacyTrial, Reference, checked_reference, compare, replay, run_sweep


class LegacyRunnerTests(unittest.TestCase):
    def test_launcher_and_trial_namespace(self):
        env = os.environ.copy()
        env.pop("SLURM_JOB_ID", None)
        command = shlex.split(subprocess.check_output(
            ["bash", "run_e2_08.sh", "sweep", "--split", "val", "--dry-run"], text=True, env=env))
        self.assertEqual(command[0], "sbatch")
        self.assertEqual(Path(command[-4]).name, "run_e2_08.sh")
        self.assertEqual(command[-3:], ["sweep", "--split", "val"])
        trial = LegacyTrial(.5, 1., 8, 1.)
        self.assertNotEqual(trial.id, MemberTrial(.5, 1., 8, 1.).id)
        self.assertNotEqual(trial.id, Trial(.5, 1., 8, 1.).id)

    def test_frozen_sources_and_reduced_end_to_end(self):
        bundle = Validation()
        settings = config(CONFIG)
        refs = checked_reference(bundle, settings)
        self.assertEqual(len(bundle.val_ids), 3999)
        self.assertEqual(len(bundle.selection_ids), 100)
        with self.assertRaises(ValueError):
            checked_reference(bundle, dict(settings, selection_ids_sha256="changed"))
        with self.assertRaises(ValueError):
            bundle.records(["held-out-id"])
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
            for row in table(root/"stage_b.csv"):
                self.assertAlmostEqual(float(row["tau"]), float(row["sigma"])**2)
            replay_folder = root/"replay"
            replay_folder.mkdir()
            replay(replay_folder, bundle, policy, 1, root/"selection.json", {"fixture": True})
            self.assertEqual(load_json(replay_folder/"replay.json")["status"], "PASS")
            with self.assertRaises(ValueError):
                replay(replay_folder, bundle, policy, 1, root/"selection.json", {"fixture": False})
            # Keep archive records in exactly the reduced fixture order for independent pairing.
            archive = root/"mean_archive"
            archive.mkdir()
            objects = {r["object_id"]: r for r in table(refs.folder/"objects.csv")}
            instances = table(refs.folder/"instances.csv")
            masks = load_json(refs.folder/"active_masks.json")
            csv_rows(archive/"objects.csv", [objects[oid] for oid in bundle.val_ids])
            csv_rows(archive/"instances.csv", [r for oid in bundle.val_ids for r in instances if r["object_id"] == oid])
            save_json(archive/"active_masks.json", {oid: masks[oid] for oid in bundle.val_ids})
            result = root/"compare"
            result.mkdir()
            compare(result, bundle, policy, 1, root/"selection.json", replay_folder/"replay.json",
                    {"fixture": True}, Reference(refs.trial, archive))
            handoff = load_json(result/"E2_08_HANDOFF.json")
            self.assertEqual(handoff["status"], "PASS")
            self.assertEqual(handoff["shared_tau"], refs.trial.sigma**2)
            self.assertEqual(len(table(result/"matched"/"diagnostics.csv")), 4)
