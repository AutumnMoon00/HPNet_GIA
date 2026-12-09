"""Independently verify valid-node statistics and the composed adapter after extraction."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.e1.data import Records as BaseRecords
from experiments.e1_06.protocol import late_protocol
from experiments.e1_07.data import Records, inventory
from experiments.e1_07.provenance import archive
from experiments.e1_07.protocol import ACTIVE, LOCALOFF, resolve
from scripts.prepare_sp_e1_07_features import cached
from scripts.sp_e0_data import csv_rows, save_json
from utils.sp_local_surface_variation import LOCAL_NAMES


def verify(audit, output):
    start_time = perf_counter()
    configs = [resolve(Path("configs/e1") / f"{name}.yaml", audit)[0] for name in (ACTIVE, LOCALOFF)]
    cfg = configs[0]
    scaler = json.loads((audit / "local_scaler.json").read_text())
    selected = json.loads((audit / "selected_ids.json").read_text())
    rows = inventory(audit, cfg["local_inventory_sha256"])
    output.mkdir(parents=True, exist_ok=False)
    archive(output)
    distributions, times = [], []
    for split in ("train", "val", "test"):
        if split not in selected:
            continue
        chunks = []
        for oid in selected[split]:
            payload = cached(rows[split, oid])
            raw = payload["raw"].copy()
            raw[payload["missing"].repeat(2, axis=1)] = np.nan
            chunks.append(raw)
        raw = np.concatenate(chunks)
        del chunks
        for channel, name in enumerate(LOCAL_NAMES):
            values = raw[:, channel]
            values = values[np.isfinite(values)].astype("f8")
            mean = float(values.mean()) if len(values) else 0.
            std = float(values.std()) if len(values) else 0.
            if split == "train":
                if len(values) != scaler["fit_counts"][channel]:
                    raise ValueError(f"{name}: train fit count differs")
                if (bool(len(values) == 0) != scaler["inactive"][channel]
                        or bool(std <= 1e-12) != scaler["constant"][channel]):
                    raise ValueError(f"{name}: inactive or constant flag differs")
                np.testing.assert_allclose([mean, std], [scaler["mean"][channel], scaler["std"][channel]],
                                           rtol=1e-11, atol=1e-15)
            quantiles = np.quantile(values, [0,.05,.5,.95,1]).tolist() if len(values) else [None]*5
            distributions.append(dict(split=split, feature=name, nodes=len(raw), valid=len(values),
                                      mean=mean if len(values) else None, std=std if len(values) else None,
                                      **dict(zip(("min","p05","median","p95","max"),quantiles))))
        # Verify the regular first-access path on split endpoints and its largest member support.
        largest = max(selected[split], key=lambda oid: int(rows[split, oid]["max_members"]))
        ids = list(dict.fromkeys([selected[split][0], selected[split][-1], largest]))
        readers = [BaseRecords(late_protocol(),split,ids), *(Records(c,split,ids) for c in configs)]
        for idx, oid in enumerate(ids):
            features, elapsed = [], []
            for records in readers:
                start = perf_counter()
                features.append(records[idx]["geom"])
                elapsed.append(perf_counter()-start)
            base, active, off = features
            np.testing.assert_array_equal(base, active[:, :9])
            np.testing.assert_array_equal(base, off[:, :9])
            np.testing.assert_array_equal(off[:, 9:], 0)
            times.append(dict(split=split, object_id=oid, nodes=len(base), base_s=elapsed[0],
                              active_s=elapsed[1], localoff_s=elapsed[2]))
    csv_rows(output/"distributions.csv", distributions)
    csv_rows(output/"adapter_parity.csv", times)
    save_json(output/"verification.json", dict(composite_sha256=cfg["composite_sha256"],
              mode=cfg["audit_mode"], objects=len(rows), fit_counts=scaler["fit_counts"],
              wall_s=perf_counter()-start_time, job=os.environ.get("SLURM_JOB_ID"),
              max_relative_fit_tolerance=1e-11, absolute_fit_tolerance=1e-15, adapter_objects=len(times)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.audit, args.output)
