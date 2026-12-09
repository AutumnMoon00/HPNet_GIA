"""Train E1-07 multiscale late fusion, select on the frozen validation protocol, and record learning curves."""
import argparse
import csv
import hashlib
import random
from pathlib import Path

from experiments.e0_02.train import curves
import numpy as np
import torch
import yaml

from models.sp_geom_multiscale_fusion import MultiscaleGeometryDGCNN
from experiments.e1.evaluate import evaluate
from scripts.sp_e0_data import csv_rows, digest, save_json
from experiments.e1_07.data import Records
from experiments.e1_07.protocol import setup, contract
from experiments.e1.train import train_epoch
from experiments.e1_06.evaluate import parameter_support
from utils.sp_feature_cache import arrays_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("overfit-one", "overfit-ten", "smoke", "pilot", "full"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-audit", type=Path)
    args = parser.parse_args()
    output, mode, device = args.output, args.mode, torch.device(args.device)
    cfg, ids = setup(args.config, output, mode, device, local_audit=args.local_audit)
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    stage = cfg["stages"][mode]
    overfit = mode.startswith("overfit")
    train = Records(cfg, "train", ids[stage["train"]])
    val = train if overfit else Records(cfg, "val", ids[stage["validation"]][:stage.get("validation_limit")])
    csv_rows(output / "read_benchmark.csv", train.benchmark(range(min(len(train), 5))))
    train.preflight()
    val.preflight()
    if mode == "full":
        shares = [s["sp_size"].max() / s["sp_size"].sum() for s in
                  (train[i] for i in range(len(train)))]
        save_json(output / "largest_node_share.json",
                  dict(split="train", objects=len(shares), percentile=90, method="linear",
                       high_if=">=", threshold=float(np.percentile(shares, 90, method="linear")),
                       train_sha256=digest(output / "manifests/train.txt")))
    csv_rows(output / "parameter_support.csv", parameter_support(train))
    model = MultiscaleGeometryDGCNN(cfg["k"]).to(device)
    initial_state = arrays_sha({k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
    save_json(output / "model.json", dict(initial_state_sha256=initial_state, parameters=sum(p.numel() for p in model.parameters()),
              fusion_parameters=sum(p.numel() for layer in (model.geometry, model.delta) for p in layer.parameters()),
              initialization="PyTorch defaults, base initialized first", seed=seed))
    optimizer = torch.optim.Adam(model.parameters(), **cfg["adam"])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, **cfg["schedule"])
    diagnostic = cfg["diagnostic_bandwidth"]
    bandwidths = [diagnostic] if overfit else sorted(cfg["bandwidths"])
    initial = evaluate(model, val, cfg, device, [diagnostic], output / "initialization", debug=overfit)
    print("Initialization", initial, flush=True)
    history, sweep = [], []
    best, stale = None, 0
    checkpoint = output / "best_checkpoint.pt"
    protocol = yaml.safe_load((output / "protocol.yaml").read_text())
    for epoch in range(1, stage["epochs"] + 1):
        order = np.random.default_rng(seed + epoch).permutation(len(train))
        row = dict(epoch=epoch, order_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
                   lr=optimizer.param_groups[0]["lr"],
                   **train_epoch(model, train, order, optimizer, cfg, device))
        history.append(row)
        scheduler.step()
        csv_rows(output / "training.csv", history)
        if epoch % stage["validate_every"] and epoch != stage["epochs"]:
            continue
        result = evaluate(model, val, cfg, device, bandwidths, output / f"epoch_{epoch}")
        before = best
        for bw in bandwidths:
            score = result[bw]["miou"]
            if score is None:
                raise ValueError("validation manifest has no evaluable instances")
            sweep.append(dict(epoch=epoch, bandwidth=bw, miou=score))
            if best is None or score > best["miou"]:
                best = sweep[-1]
                pending = checkpoint.with_suffix(".tmp")
                torch.save(dict(model=model.state_dict(), epoch=epoch, bandwidth=bw, mode=mode,
                                contract=contract(cfg), protocol=protocol, ordered_manifests=ids, protocol_sha256=digest(output / "protocol.yaml"),
                                manifest_sha256=digest(output / "manifests/SHA256SUMS")), pending)
                pending.replace(checkpoint)
        csv_rows(output / "validation_sweep.csv", sweep)
        curves(output, history, sweep, cfg["loss"]["node_weighting"])
        print(f"epoch {epoch}: loss {row['total']:.5f}, best {best}", flush=True)
        stale = stale + 1 if best is before else 0
        if stale >= cfg["patience_checks"]:
            break
    if overfit:
        final = evaluate(model, val, cfg, device, [diagnostic], output / "final", debug=True)
        start = initial[diagnostic]["miou"]
        end = final[diagnostic]["miou"]
        def separation(directory):
            with (directory / f"objects_{diagnostic}.csv").open() as stream:
                rows = [r for r in csv.DictReader(stream) if r["mean_between_distance"]]
            if not rows:
                return None
            return float(np.mean([float(r["mean_between_distance"]) - float(r["mean_within_distance"]) for r in rows]))
        initial_gap, final_gap = (separation(output / d) for d in ("initialization", "final"))
        save_json(output / "separation.json", dict(initial=initial_gap, final=final_gap))
        if initial_gap is not None and final_gap <= initial_gap:
            raise RuntimeError("overfit embedding separation did not improve")
        if end <= start or history[-1]["total"] >= history[0]["total"]:
            raise RuntimeError(f"overfit gate failed: mIoU {start} -> {end}; see final diagnostics")
    save_json(output / "selection.json", dict(**best, mode=mode,
              selection_manifest=stage["validation"], checksum_tolerance=1e-8,
              checkpoint_sha256=digest(checkpoint)))


if __name__ == "__main__":
    main()
