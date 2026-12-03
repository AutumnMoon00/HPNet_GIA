"""Train E0-02, select on the frozen validation protocol, and record learning curves."""
import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from models.sp_dgcnn import SuperpointDGCNN
from experiments.e0_02.evaluate import evaluate
from scripts.sp_e0_data import Records, csv_rows, digest, forward, save_json
from experiments.e0_02.protocol import CONFIG, setup
from experiments.e0_02.losses import losses
from utils.sp_losses import supervision
from scripts.train_sp_e0 import update


def train_epoch(model, data, order, optimizer, cfg, device):
    model.train()
    totals = []
    diagnostics = np.zeros((3, 2), np.int64)
    nodes = points = contributing = steps = 0
    optimizer.zero_grad(set_to_none=True)
    for position, index in enumerate(order, 1):
        sample = data[index]
        mask = supervision(sample)
        size = sample["sp_size"]
        nodes += len(size)
        points += size.sum()
        diagnostics += [(m.sum(), size[m].sum()) for m in mask]
        out = forward(model, sample, device)
        components = losses(out, sample, **cfg["loss"])
        values = torch.stack(list(components.values())).detach().cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError(f"nonfinite losses for {sample['object_id']}: {values}")
        totals.append(values)
        if mask[0].any():
            components["total"].backward()
            contributing += 1
        if position % cfg["accumulation"] == 0 or position == len(order):
            steps += int(contributing > 0)
            update(optimizer, contributing)
            contributing = 0
    metrics = dict(zip(components, np.mean(totals, axis=0, dtype=np.float64)))
    for name, (n, p) in zip(("instance", "type", "param"), diagnostics):
        metrics[f"{name}_node_fraction"] = n/nodes
        metrics[f"{name}_point_fraction"] = p/points
    return dict(optimizer_steps=steps, **metrics)


def curves(output, history, sweep, policy):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(f"Node weighting: {policy}")
    for key in ("total", "pull", "push", "type_loss", "param_loss"):
        axes[0].plot([r["epoch"] for r in history], [r[key] for r in history], label=key)
    axes[0].set(xlabel="Epoch", ylabel="Training loss")
    axes[0].legend()
    for bw in sorted({r["bandwidth"] for r in sweep}):
        rows = [r for r in sweep if r["bandwidth"] == bw]
        axes[1].plot([r["epoch"] for r in rows], [r["miou"] for r in rows], ".-", label=str(bw))
    axes[1].set(xlabel="Epoch", ylabel="Matched full-point mIoU")
    axes[1].legend(title="Bandwidth")
    fig.tight_layout()
    fig.savefig(output / "curves.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--mode", choices=("overfit-one", "overfit-ten", "smoke", "pilot", "full"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    output, mode, device = args.output, args.mode, torch.device(args.device)
    cfg, ids = setup(args.config, output, mode, device)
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
    model = SuperpointDGCNN(cfg["k"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), **cfg["adam"])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, **cfg["schedule"])
    diagnostic = cfg["diagnostic_bandwidth"]
    bandwidths = [diagnostic] if overfit else sorted(cfg["bandwidths"])
    initial = evaluate(model, val, cfg, device, [diagnostic], output / "initialization", debug=overfit)
    print("Initialization", initial, flush=True)
    history, sweep = [], []
    best, stale = None, 0
    checkpoint = output / "best_checkpoint.pt"
    for epoch in range(1, stage["epochs"] + 1):
        order = np.random.default_rng(seed + epoch).permutation(len(train))
        row = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"],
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
                                protocol_sha256=digest(output / "protocol.yaml"),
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
        if end <= start or history[-1]["total"] >= history[0]["total"]:
            raise RuntimeError(f"overfit gate failed: mIoU {start} -> {end}; see final diagnostics")
    save_json(output / "selection.json", dict(**best, mode=mode,
              selection_manifest=stage["validation"], checksum_tolerance=1e-8,
              checkpoint_sha256=digest(checkpoint)))


if __name__ == "__main__":
    main()
