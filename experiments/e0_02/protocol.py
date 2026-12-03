"""E0-02 run identity, with the original manifest checks and file format."""
import json
from pathlib import Path
import shutil

import yaml

from scripts.sp_e0_data import digest, save_json, setup as baseline_setup

EXPERIMENT = "e0_02_xyz_n_k8_countweighted"
CONFIG = Path("configs/e0") / f"{EXPERIMENT}.yaml"
BASELINE = Path("results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372")


def setup(path, output, mode, device, manifest_root=None):
    protocol = yaml.safe_load(path.read_text())
    policy = protocol["loss"].get("node_weighting", "uniform")
    baseline = protocol["experiment"] == "e0_01_xyz_n_k8_uniform" and policy == "uniform"
    weighted = protocol["experiment"] == EXPERIMENT and policy == "point_count"
    if not (weighted or (mode == "evaluate" and baseline)):
        raise ValueError(f"Unexpected experiment and node_weighting for {mode}: "
                         f"{protocol['experiment']}, {policy}")
    cfg, ids = baseline_setup(path, output, mode, device, manifest_root)
    launcher = Path(f"run_{EXPERIMENT}.sh")
    files = [launcher, *Path("experiments/e0_02").glob("*.py"), Path("tests/test_e0_02.py"),
             Path("models/dgcnn.py"), Path("ABC_data_preparation/validate_superpoint_dataset.py"),
             Path("ABC_data_preparation/create_superpoint_dataset.py")]
    for source in files:
        dest = output / "source" / source
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    provenance = output / "provenance.json"
    info = json.loads(provenance.read_text())
    info.update(experiment=cfg["experiment"], node_weighting=policy, launcher=str(launcher),
                protocol_sha256=digest(output / "protocol.yaml"),
                manifest_sha256=digest(output / "manifests/SHA256SUMS"))
    save_json(provenance, info)
    return cfg, ids
