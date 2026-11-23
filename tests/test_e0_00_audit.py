"""Synthetic E0-00 contract tests using the repository's GEON file writer."""

from pathlib import Path
from argparse import Namespace
from tempfile import TemporaryDirectory
import csv
import json
import shutil
import subprocess
import sys
import unittest

import h5py
import numpy as np

from ABC_data_preparation.validate_superpoint_dataset import read_validated_file
from dataloader.SuperpointABCDataset import SuperpointABCDataset, make_object
from scripts.audit_superpoint_dataset import manifests, object_row, run


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        root = Path(cls.tmp.name)
        source = root / "geon"
        source.mkdir()
        cls.prepared = root / "prepared"
        cls.original = root / "00001.h5"
        # SP 0 ties two eligible instances, SP 3 has only a 100-point instance,
        # SP 4 has two ignored points. SP 1 and 2 complete the eligible instances.
        labels = np.repeat([3, 7, 3, 7, 9, -1], [2, 2, 100, 100, 100, 2]).astype("int16")
        n = len(labels)
        params = np.zeros((n, 22))
        params[labels == 3, 4] = 1
        params[labels == 7, 0] = 2
        types = np.where(labels == 7, 5, 1).astype("int16")
        xyz = np.column_stack((np.arange(n), np.zeros(n), np.zeros(n))).astype("float32")
        normals = np.tile(np.array([1, 0, 0], dtype="float32"), (n, 1))
        normals[2:4] *= -1
        fields = dict(normals=normals, labels=labels, prim=types, T_param=params)
        with h5py.File(cls.original, "w") as f:
            for k, v in dict(points=xyz, **fields).items():
                f[k] = v
        with h5py.File(source / "00001_geon_superpoints.h5", "w") as f:
            f.attrs["source_abc_file"] = str(cls.original)
            cloud = f.create_group("document/cloud")
            cloud.attrs["type_id"] = "PointCloudData"
            cloud["points"] = xyz
            for k, v in fields.items():
                cloud[f"fields/{k}/data"] = v
            ids = cloud.create_group("fields/superpoints_reg_0.025")
            ids.attrs["regularization"] = 0.025
            ids["data"] = np.repeat([3, 9, 12, 60, 80], [4, 100, 100, 100, 2]).astype("int32")
        subprocess.run([sys.executable, "ABC_data_preparation/create_superpoint_dataset.py",
                        "--input-dir", str(source), "--output-dir", str(cls.prepared)], check=True)
        cls.path = cls.prepared / "00001_superpoint_level.h5"
        cls.obj = SuperpointABCDataset(cls.prepared, root, "train", ["00001"])[0]

    def test_point2sp_integrity_and_centroids(self):
        d = self.obj
        np.testing.assert_array_equal(np.bincount(d["point2sp"]), [4, 100, 100, 100, 2])
        np.testing.assert_array_equal(d["sp_size"], np.bincount(d["point2sp"]))
        np.testing.assert_allclose(d["sp_centroid"][:, 0], [1.5, 53.5, 153.5, 253.5, 304.5])

    def test_normal_aggregation(self):
        np.testing.assert_array_equal(self.obj["normal_fallback"], [True, False, False, False, False])
        np.testing.assert_allclose(self.obj["sp_normal"], np.tile([1, 0, 0], (5, 1)))
        self.assertTrue(self.obj["sp_normal_valid"].all())

    def test_majority_label_and_ceiling(self):
        d = self.obj
        np.testing.assert_array_equal(d["sp_instance_gt"], [0, 0, 1, -1, -1])
        np.testing.assert_array_equal(d["source_instance_ids"], [3, 7])
        np.testing.assert_array_equal(d["sp_label_valid"], [True, True, True, False, False])
        np.testing.assert_allclose(d["sp_purity"], [.5, 1, 1, 0, 0])
        np.testing.assert_array_equal(d["sps_per_instance"], [2, 1, 1])
        np.testing.assert_array_equal(d["intersecting_sps_per_instance"], [2, 2, 1])
        r = object_row(d)
        self.assertAlmostEqual(r["accuracy_ceiling"], 302 / 306)
        self.assertEqual(r["points_in_impure_sps"], 6)
        self.assertEqual(r["eligible_correct"], 202)

    def test_param_target(self):
        d = self.obj
        np.testing.assert_array_equal(d["sp_type_gt"], [1, 1, 5, -1, -1])
        np.testing.assert_array_equal(d["sp_param_valid"], [True, True, True, False, False])
        self.assertEqual(d["sp_param_gt"][0, 4], 1)
        self.assertEqual(d["sp_param_gt"][0, 0], 0)
        raw = read_validated_file(self.path)
        raw["params"][0, 4] = 2
        raw["params"][4, 4] = np.nan
        changed = make_object(raw)
        np.testing.assert_array_equal(changed["sp_param_valid"], [False, False, True, False, False])
        np.testing.assert_array_equal(changed["sp_label_valid"], d["sp_label_valid"])

    def test_reject_reordered_original_and_corrupt_map(self):
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / "bad.h5"
            shutil.copyfile(self.original, copy)
            with h5py.File(copy, "r+") as f:
                f["points"][:] = f["points"][:][::-1]
            with self.assertRaisesRegex(ValueError, "point order"):
                read_validated_file(self.path, original_path=copy)
            shutil.copyfile(self.path, copy)
            with h5py.File(copy, "r+") as f:
                f["abcparts/point2sp"][0] = -1
            with self.assertRaisesRegex(ValueError, "out-of-range"):
                read_validated_file(copy)

    def test_split_leakage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, ids in (("train", "01\n02\n"), ("val", "02\n03\n"), ("test", "04\n")):
                (root / f"{split}_data.txt").write_text(ids)
            issues = []
            manifests(root, issues, "original")
            self.assertEqual(issues, [("val", "02", "original", "duplicate_or_overlap", "train")])

    def test_full_audit_accounts_for_missing_file(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = root / "prepared"
            prepared.mkdir()
            for split, ids in (("train", ["00001", "absent"]), ("val", ["00002"]), ("test", ["00003"])):
                (prepared / split).mkdir()
                for path in (root, prepared):
                    (path / f"{split}_data.txt").write_text("\n".join(ids) + "\n")
                shutil.copyfile(self.original, root / (ids[0] + ".h5"))
                shutil.copyfile(self.path, prepared / split / (ids[0] + ".h5"))
            out = root / "results"
            run(Namespace(original_root=root, prepared_root=prepared, output_dir=out,
                          sample_per_split=None, seed=42))
            report = json.loads((out / "summary.json").read_text())
            self.assertEqual(report["run_kind"], "full")
            self.assertEqual(report["splits"]["train"]["metrics"]["failed_objects"], 1)
            self.assertEqual(report["splits"]["test"]["metrics"]["audited_objects"], 1)
            self.assertTrue(report["training_blockers"])
            with (out / "manifest_issues.csv").open() as f:
                issues = list(csv.DictReader(f))
            self.assertEqual([(r["object_id"], r["issue"]) for r in issues], [("absent", "missing_file")])
