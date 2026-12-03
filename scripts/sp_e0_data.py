"""Frozen experiment inputs and per-run provenance."""
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from ABC_data_preparation.create_superpoint_dataset import PRIMITIVE_NAMES
from dataloader.SuperpointABCDataset import SuperpointABCDataset

CONFIG = Path("configs/e0/e0_01_xyz_n_k8_uniform.yaml")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def csv_rows(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def setup(path, output, mode, device, manifest_root=None):
    cfg = yaml.safe_load(path.read_text())
    if (cfg["features"] != ["sp_centroid", "sp_normal"] or cfg["augmentation"]
            or cfg["batch_objects"] != 1):
        raise ValueError("E0-01 requires centroid/normal inputs, batch one, and disabled augmentation")
    if version("scikit-learn") != cfg["sklearn_version"]:
        raise ValueError(f"expected scikit-learn {cfg['sklearn_version']}")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(path, output / "protocol.yaml")
    cfg.update(mode=mode, device=str(device))
    (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    directory = manifest_root if manifest_root is not None else Path(cfg["manifests"])
    shutil.copytree(directory, output / "manifests")
    ids = {}
    for line in (output / "manifests" / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        manifest = output / "manifests" / name
        if digest(manifest) != expected:
            raise ValueError(f"manifest checksum changed: {name}")
        values = manifest.read_text().splitlines()
        if len(set(values)) != len(values):
            raise ValueError(f"duplicate ID in {name}")
        ids[manifest.stem] = values
    owners = set()
    for split, count in cfg["split_counts"].items():
        values = set(ids[split])
        if len(values) != count or owners & values:
            raise ValueError(f"{split}: wrong split length or overlap {owners & values}")
        owners.update(values)
        for root in (Path(cfg["prepared_root"]) / split, Path(cfg["original_root"])):
            missing = values.difference(p.stem for p in root.glob("*.h5"))
            if missing:
                raise FileNotFoundError(f"{split}: missing {sorted(missing)} under {root}")
    for key, split in (("one", "train"), ("ten", "train"), ("validation_subset", "val")):
        if not set(ids[key]).issubset(ids[split]):
            raise ValueError(f"{key}: ID outside {split}")
    files = [*Path("scripts").glob("*sp_e0*.py"), *Path("utils").glob("sp_*.py"),
             Path("models/sp_dgcnn.py"), Path("run_e0_01_xyz_n_k8_uniform.sh"),
             Path("dataloader/SuperpointABCDataset.py")]
    for file in files:
        target = output / "source" / file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
    def git(*args):
        return subprocess.check_output(["git", *args], text=True)
    (output / "working-tree.diff").write_text(git("diff", "HEAD"))
    save_json(output / "provenance.json", dict(git_sha=git("rev-parse", "HEAD").strip(),
              status=git("status", "--short"), config_sha256=digest(output / "config.yaml"),
              python=sys.version, host=platform.node(), cuda=torch.version.cuda,
              gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              versions={p: version(p) for p in ["numpy", "scipy", "torch", "scikit-learn", "h5py", "PyYAML"]},
              raw_types=PRIMITIVE_NAMES))
    return cfg, ids


class Records:
    """Process-local projection of E0-00 records. Each cache fill runs full source validation."""
    fields = ("sp_centroid", "sp_normal", "sp_size", "sp_label_valid", "sp_instance_gt",
              "sp_type_gt", "sp_param_gt", "sp_param_valid", "sp_purity", "raw_hits",
              "point2sp", "orig_instance_gt", "orig_type_gt")

    def __init__(self, cfg, split, ids):
        self.dataset = SuperpointABCDataset(cfg["prepared_root"], cfg["original_root"], split, ids)
        self.cache = {}

    def __len__(self):
        return len(self.dataset)

    def read(self, index):
        try:
            sample = self.dataset[index]
            if not sample["sp_normal_valid"].all():
                raise ValueError("invalid aggregated normal")
            return {k: sample[k] for k in ("object_id", *self.fields)}
        except Exception as exc:
            raise ValueError(f"{self.dataset.split}/{self.dataset.object_ids[index]}: {exc}") from exc

    def __getitem__(self, index):
        if index not in self.cache:
            self.cache[index] = self.read(index)
        return self.cache[index]

    def preflight(self):
        for i in range(len(self)):
            self[i]
            if (i + 1) % 2000 == 0:
                print(f"{self.dataset.split} preflight: {i + 1}/{len(self)}", flush=True)

    def benchmark(self, indices):
        rows = []
        for i in indices:
            start = perf_counter()
            original = self.read(i)
            read_s = perf_counter() - start
            cached = self[i]
            start = perf_counter()
            self[i]
            cache_s = perf_counter() - start
            for key in original:
                np.testing.assert_array_equal(original[key], cached[key])
            rows.append(dict(object_id=original["object_id"], nodes=len(original["sp_size"]),
                             validated_read_s=read_s, cached_read_s=cache_s))
        return rows


def forward(model, sample, device):
    xyz, normals = (torch.as_tensor(sample[k], dtype=torch.float32, device=device)[None]
                    for k in ("sp_centroid", "sp_normal"))
    return model(xyz, normals)
