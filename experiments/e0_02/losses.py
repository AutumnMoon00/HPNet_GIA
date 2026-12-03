"""Object-local supervision using the number of original points in each node."""
import numpy as np
import torch
from torch.nn import functional as F

from dataloader.SuperpointABCDataset import PARAM_SLICES
from utils.sp_losses import losses as uniform_losses, supervision


def losses(out, sample, pull_margin=0.5, push_margin=1.5, type_weight=1.,
           param_weight=0.1, node_weighting="uniform"):
    if node_weighting == "uniform":
        return uniform_losses(out, sample, pull_margin, push_margin, type_weight, param_weight)
    if node_weighting != "point_count":
        raise ValueError(f"Unknown node_weighting: {node_weighting!r}")

    emb, logits, params = (out[key][0] for key in ("embedding", "type_logits", "param_pred"))
    counts = np.asarray(sample["sp_size"])
    if counts.shape != (len(emb),) or counts.dtype.kind not in "iu" or np.any(counts <= 0):
        raise ValueError("sp_size must contain one positive integer per node")
    valid, typed, analytic = supervision(sample)
    weights = torch.as_tensor(counts, dtype=emb.dtype, device=emb.device)
    pull = push = emb.sum() * 0
    labels = sample["sp_instance_gt"][valid]
    if labels.size:
        ids, inverse = np.unique(labels, return_inverse=True)
        # Each row sums to one within an instance, keeping the outer instance mean equal.
        membership = (ids[:, None] == labels) * counts[valid]
        membership = torch.as_tensor(membership / membership.sum(axis=1, keepdims=True),
                                     dtype=emb.dtype, device=emb.device)
        vectors = emb[torch.as_tensor(valid, device=emb.device)]
        centers = membership @ vectors
        offsets = vectors - centers[torch.as_tensor(inverse, device=emb.device)]
        pull = (membership @ (offsets.norm(dim=-1) - pull_margin).relu()).mean()
        if len(ids) > 1:
            push = (push_margin - torch.pdist(centers)).relu().mean()

    kinds = sample["sp_type_gt"]
    type_loss = logits.sum() * 0
    if typed.any():
        mask = torch.as_tensor(typed, device=emb.device)
        targets = torch.as_tensor(kinds[typed], dtype=torch.long, device=emb.device)
        ce = F.cross_entropy(logits[mask], targets, reduction="none")
        type_loss = (weights[mask] * ce).sum() / weights[mask].sum()

    param_loss = params.sum() * 0
    if analytic.any():
        for kind, sl in PARAM_SLICES.items():
            selected = analytic & (kinds == kind)
            if selected.any():
                mask = torch.as_tensor(selected, device=emb.device)
                target = torch.as_tensor(sample["sp_param_gt"][selected, sl], device=emb.device)
                mse = (params[mask, sl] - target).square().mean(dim=-1)
                param_loss = param_loss + (weights[mask] * mse).sum()
        param_loss = param_loss / weights[torch.as_tensor(analytic, device=emb.device)].sum()

    total = pull + push + type_weight * type_loss + param_weight * param_loss
    return dict(total=total, pull=pull, push=push, type_loss=type_loss, param_loss=param_loss)
