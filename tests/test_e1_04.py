import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from experiments.e1.compare import compare
from experiments.e1.data import Records
from experiments.e1.protocol import setup
from ABC_data_preparation.validate_superpoint_dataset import read_validated_file
from dataloader.SuperpointABCDataset import make_object
from utils.sp_geometric_features import extract


class PairedReporting(unittest.TestCase):
    pca = Path("results/e1/e1_01_pca_late/seed_42/full-4972")
    control = Path("results/e1/e1_05_fusion_control/seed_42/full-4973")
    parent = Path("results/e0/e0_02_xyz_n_k8_countweighted/seed_42/full-4845")
    pilot = Path("results/e1/e1_04_allgeom_late/seed_42/pilot-4960")

    def test_all_channels_on_frozen_selection_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, ids = setup(Path("configs/e1/e1_04_allgeom_late.yaml"), Path(tmp)/"run",
                             "full", torch.device("cpu"))
            records = Records(cfg, "val", ids["validation_subset"][:1])
            sample = records[0]
            prepared, original = records.dataset.paths(sample["object_id"])
            source = read_validated_file(prepared, original_path=original, allow_invalid_params=True)
            node = make_object(source)
            raw = extract(source["points"], source["unit_normals"], source["point2sp"],
                          source["counts"], node["sp_normal"], node["normal_fallback"])
            self.assertEqual(cfg["mask"], [1]*9)
            expected = (raw["sp_geom_raw"] - np.array(records.scaler["mean"])) / records.scaler["std"]
            np.testing.assert_array_equal(sample["geom"], expected.astype(np.float32))

    def test_allowed_pairs_and_rejections(self):
        # Exercise full-size report joins before a real full E1-04 checkpoint exists.
        # Stand-in scores live only in the temporary directory. GPU replay is separate.
        with tempfile.TemporaryDirectory() as tmp, patch("experiments.e1.compare.examples"):
            root = Path(tmp)
            fixture = root / "candidate"
            scored = fixture / "full_validation"
            scored.mkdir(parents=True)
            for name in ("selection.json", "manifests"):
                (fixture / name).symlink_to((self.pca / name).resolve())
            config = yaml.safe_load((self.pilot / "protocol.yaml").read_text())
            (fixture / "protocol.yaml").write_text(yaml.safe_dump(config))
            (scored / "protocol.yaml").symlink_to(fixture / "protocol.yaml")
            for name in ("objects_0.5.csv", "instances_0.5.csv"):
                (scored / name).symlink_to((self.pca / "full_validation" / name).resolve())
            metadata = json.loads((self.pca / "full_validation/evaluation.json").read_text())
            metadata["experiment"] = config["experiment"]
            (scored / "evaluation.json").write_text(json.dumps(metadata))
            for candidate, refs, column in (
                (fixture, (self.parent, self.control, self.pca), config["experiment"]),
                (self.pca, (self.parent, self.control), "pca"),
            ):
                for ref in refs:
                    with self.subTest(candidate=candidate, reference=ref):
                        output = root / f"{candidate.parent.name}-{ref.name}"
                        compare(candidate, ref, "val", output, torch.device("cpu"))
                        with (output / "paired_objects.csv").open() as stream:
                            rows = list(csv.DictReader(stream))
                        self.assertEqual(len(rows), 3999)
                        self.assertIn(column, rows[0])
                        with (output / "metrics.csv").open() as stream:
                            result = next(csv.DictReader(stream))
                        self.assertAlmostEqual(float(result["delta"]),
                            100 * (metadata["miou"] - json.loads(
                                (ref / "full_validation/evaluation.json").read_text())["miou"]))
                        if candidate == self.pca:
                            archive = "vs_e0_val" if ref == self.parent else "vs_control_val"
                            for name in ("metrics.csv", "paired_objects.csv"):
                                self.assertEqual((output / name).read_bytes(), (candidate / archive / name).read_bytes())

            def reject(candidate, message):
                with self.assertRaisesRegex(ValueError, message):
                    compare(candidate, self.parent, "val", root / "invalid", torch.device("cpu"))

            reject(self.pilot, "full-budget")
            (scored / "evaluation.json").write_text(json.dumps(dict(metadata, split="test")))
            reject(fixture, "invalid scored selection")
            (fixture / "protocol.yaml").write_text(yaml.safe_dump(dict(config, mask=[0] * 9)))
            reject(fixture, "protocol differs")
