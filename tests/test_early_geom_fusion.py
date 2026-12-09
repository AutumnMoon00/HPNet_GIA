import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from ABC_data_preparation.validate_superpoint_dataset import read_validated_file
from dataloader.SuperpointABCDataset import make_object
from experiments.e0_02.losses import losses
from experiments.e1.data import Records, forward
from experiments.e1_06.compare import paired_results, reports
from experiments.e1_06.protocol import CONFIG, LATE_RUN, contract, late_protocol, load_selected, resolve
from models.dgcnn import get_graph_feature
from models.sp_dgcnn import SuperpointDGCNN, neighbors
from models.sp_geom_early_fusion import EarlyGeometryDGCNN
from scripts.sp_e0_data import digest
from utils.sp_clustering import cluster
from utils.sp_geometric_features import extract


CPU = torch.device("cpu")


def fixture(size):
    xyz = torch.randn(1, size, 3)
    normal = torch.nn.functional.normalize(torch.randn_like(xyz), dim=-1)
    return xyz, normal, torch.randn(1, size, 9)


class EarlyFusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.early = EarlyGeometryDGCNN()

    def test_graph_indices_and_edge_features(self):
        for size in (1, 5, 37):
            with self.subTest(nodes=size):
                xyz, normal, geometry = fixture(size)
                base = SuperpointDGCNN()
                with patch("models.sp_dgcnn.neighbors", wraps=neighbors) as frozen:
                    base(xyz, normal)
                with patch("models.sp_geom_early_fusion.neighbors", wraps=neighbors) as graph, \
                        patch("models.sp_geom_early_fusion.get_graph_feature", wraps=get_graph_feature) as edges:
                    first = self.early(xyz, normal, geometry)
                    altered = geometry.clone()
                    altered[..., 7] += torch.arange(size)
                    second = self.early(xyz, normal, altered)
                expected = neighbors(*frozen.call_args_list[0].args)
                self.assertEqual(expected.shape[-1], max(1, min(8, size-1)))
                for call in (edges.call_args_list[0], edges.call_args_list[3]):
                    torch.testing.assert_close(call.args[3], expected, atol=0, rtol=0)
                first_edge = get_graph_feature(*edges.call_args_list[0].args)
                torch.testing.assert_close(first_edge[:, 21:, :, 0], geometry.transpose(1, 2))
                self.assertEqual(first_edge.shape, (1, 30, size, expected.shape[-1]))
                for call in graph.call_args_list[1:3]:
                    self.assertEqual(call.args[0].shape, (1, size, 64))
                    self.assertEqual(len(call.args), 2)
                if size > 1:
                    altered_edge = get_graph_feature(*edges.call_args_list[3].args)
                    self.assertGreater((altered_edge - first_edge).abs().max().item(), 0)
                    self.assertGreater((second["embedding"] - first["embedding"]).abs().max().item(), 1e-6)

    def test_shapes_permutation_gradients_and_parameter_count(self):
        self.assertEqual(sum(p.numel() for p in self.early.parameters()), 1320992)
        for size in (1, 2, 5, 20, 37, 100):
            with self.subTest(nodes=size):
                tensors = fixture(size)
                self.early.zero_grad()
                prediction = self.early(*tensors)
                for name, width in (("embedding", 128), ("type_logits", 10), ("param_pred", 22)):
                    self.assertEqual(prediction[name].shape, (1, size, width))
                    self.assertTrue(torch.isfinite(prediction[name]).all())
                sum(value.square().mean() for value in prediction.values()).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in self.early.parameters()))
                order = torch.randperm(size)
                permuted = self.early(*(tensor[:, order] for tensor in tensors))
                for name in prediction:
                    torch.testing.assert_close(permuted[name], prediction[name][:, order], atol=2e-5, rtol=3e-4)

    def test_verified_cache_supervised_gradients_and_e0_parity(self):
        cfg, lock = resolve(CONFIG)
        records = Records(cfg, "val", lock["selection_ids"][:1])
        sample = records[0]
        prepared, original = records.dataset.paths(sample["object_id"])
        source = read_validated_file(prepared, original_path=original, allow_invalid_params=True)
        node = make_object(source)
        raw = extract(source["points"], source["unit_normals"], source["point2sp"],
                      source["counts"], node["sp_normal"], node["normal_fallback"])["sp_geom_raw"]
        expected = (raw - np.array(records.scaler["mean"])) / records.scaler["std"]
        np.testing.assert_array_equal(sample["geom"], expected.astype(np.float32))
        loss = losses(forward(self.early, sample, CPU), sample, **cfg["loss"])["total"]
        loss.backward()
        first = self.early.edges[0][0].weight.grad
        self.assertGreater(float(first[:, 6:15].abs().sum() + first[:, 21:30].abs().sum()), 0)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.early.parameters()))

        base = SuperpointDGCNN(cfg["k"]).eval()
        parent = Path(lock["parent"]) / "best_checkpoint.pt"
        state = torch.load(parent, map_location=CPU, weights_only=True)["model"]
        base.load_state_dict(state)
        first_key = "edges.0.0.weight"
        widened = torch.zeros_like(self.early.state_dict()[first_key])
        widened[:, :6] = state[first_key][:, :6]
        widened[:, 15:21] = state[first_key][:, 6:12]
        self.early.load_state_dict(dict(state, **{first_key: widened}))
        xyz, normal, geometry = (torch.from_numpy(sample[name])[None] for name in ("sp_centroid", "sp_normal", "geom"))
        with torch.no_grad():
            frozen = base(xyz, normal)
            actual = self.early.eval()(xyz, normal, geometry)
        for name in frozen:
            torch.testing.assert_close(actual[name], frozen[name], atol=2e-5, rtol=3e-4)
        a = losses(actual, sample, **cfg["loss"])
        b = losses(frozen, sample, **cfg["loss"])
        for name in a:
            torch.testing.assert_close(a[name], b[name], atol=2e-5, rtol=3e-4)
        np.testing.assert_array_equal(cluster(actual["embedding"][0].numpy(), 0.5),
                                      cluster(frozen["embedding"][0].numpy(), 0.5))

    def test_protocol_and_checkpoint_identity(self):
        cfg, _ = resolve(CONFIG)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            protocol = path / "protocol.yaml"
            for key, value in (("architecture", "late"), ("mask", [0]*9), ("scaler_sha256", "bad"),
                               ("inventory_sha256", "bad"), ("lock_sha256", "bad")):
                protocol.write_text(yaml.safe_dump(dict(cfg, **{key: value})))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    resolve(protocol)
            protocol.write_text(yaml.safe_dump(cfg))
            (path / "manifests").symlink_to((LATE_RUN / "manifests").resolve())
            mode = dict(mode="full", epoch=80, bandwidth=0.5)
            checkpoint = path / "best_checkpoint.pt"
            payload = dict(model=self.early.state_dict(), contract=contract(cfg), **mode,
                           protocol_sha256=digest(protocol), manifest_sha256=digest(path/"manifests/SHA256SUMS"))
            for compatible in (True, False):
                config = cfg if compatible else dict(cfg, architecture=late_protocol()["architecture"])
                torch.save(dict(payload, contract=contract(config)), checkpoint)
                (path/"selection.json").write_text(json.dumps(
                    dict(**mode, checkpoint_sha256=digest(checkpoint), selection_manifest="validation_subset")))
                if compatible:
                    state, _ = load_selected(path, cfg, CPU)
                    self.early.load_state_dict(state["model"])
                else:
                    with self.assertRaisesRegex(ValueError, "identity differs"):
                        load_selected(path, cfg, CPU)

    def test_pairing_full_validation_and_rejections(self):
        cfg, lock = resolve(CONFIG)
        late = late_protocol()
        selection = json.loads((LATE_RUN / "selection.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            scored = path / "full_validation"
            scored.mkdir()
            manifests = (LATE_RUN / "manifests").resolve()
            (path / "manifests").symlink_to(manifests)
            (scored / "manifests").symlink_to(manifests)
            protocol = path / "protocol.yaml"
            protocol.write_text(yaml.safe_dump(cfg))
            (scored / "protocol.yaml").symlink_to(protocol)
            for name in ("objects_0.5.csv", "instances_0.5.csv"):
                (scored / name).symlink_to((LATE_RUN / "full_validation" / name).resolve())
            metadata = json.loads((LATE_RUN / "full_validation/evaluation.json").read_text())
            metadata["experiment"] = cfg["experiment"]
            (scored / "evaluation.json").write_text(json.dumps(metadata))
            args = (path, LATE_RUN, "val", (late, cfg))
            objects, instances = paired_results(*args, (selection, selection), lock)
            self.assertEqual(len(objects), 3999)
            self.assertEqual(reports(path, objects, instances, 0.08145)[1], 0)
            self.assertTrue((path / "paired_instances.csv").is_file())
            with self.assertRaisesRegex(ValueError, "requires full"):
                paired_results(*args, (selection, dict(selection, mode="pilot")), lock)
            (scored / "evaluation.json").write_text(json.dumps(dict(metadata, split="test")))
            with self.assertRaisesRegex(ValueError, "does not match"):
                paired_results(*args, (selection, selection), lock)
