"""Uniform object-local reductions, with E0-00 masks and HPNet margins."""
import numpy as np
import torch
from torch.nn import functional as F

from dataloader.SuperpointABCDataset import PARAM_SLICES


def supervision(sample):
    labels = sample["sp_instance_gt"]
    kinds = sample["sp_type_gt"]
    valid = sample["sp_label_valid"] & (labels >= 0)
    typed = valid & (kinds >= 0) & (kinds < 10)
    analytic = typed & sample["sp_param_valid"] & np.isin(kinds, list(PARAM_SLICES))
    return valid, typed, analytic


def losses(out, sample, pull_margin=0.5, push_margin=1.5, type_weight=1., param_weight=0.1):
    emb, logits, params = (out[key][0] for key in ("embedding", "type_logits", "param_pred"))
    valid, typed, analytic = supervision(sample)
    device = emb.device
    labels = sample["sp_instance_gt"][valid]
    pull = push = emb.sum() * 0
    if labels.size:
        ids, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
        membership = torch.as_tensor((ids[:, None] == labels) / counts[:, None],
                                     dtype=emb.dtype, device=device)
        vectors = emb[torch.as_tensor(valid, device=device)]
        centers = membership @ vectors
        residual = vectors - centers[torch.as_tensor(inverse, device=device)]
        pull = (membership @ (residual.norm(dim=-1) - pull_margin).relu()).mean()
        if len(ids) > 1:
            push = (push_margin - torch.pdist(centers)).relu().mean()
    kinds = sample["sp_type_gt"]
    type_loss = logits.sum() * 0
    if typed.any():
        type_loss = F.cross_entropy(logits[torch.as_tensor(typed, device=device)],
                                    torch.as_tensor(kinds[typed], dtype=torch.long, device=device))
    param_loss = params.sum() * 0
    if analytic.any():
        # Only read active target slices. An inactive NaN cannot enter the reduction.
        for kind, sl in PARAM_SLICES.items():
            mask = analytic & (kinds == kind)
            if mask.any():
                target = torch.as_tensor(sample["sp_param_gt"][mask, sl], device=device)
                delta = params[torch.as_tensor(mask, device=device), sl] - target
                param_loss = param_loss + delta.square().mean(dim=-1).sum()
        param_loss = param_loss / int(analytic.sum())
    total = pull + push + type_weight * type_loss + param_weight * param_loss
    return dict(total=total, pull=pull, push=push, type_loss=type_loss, param_loss=param_loss)
