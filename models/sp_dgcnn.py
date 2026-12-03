"""Batch-one dynamic EdgeConv on every superpoint, in input order."""
import torch
from torch import nn
from torch.nn import functional as F

from models.dgcnn import get_graph_feature


@torch.no_grad()
def neighbors(x, k, normals=None):
    """x is [1,M,C]. Candidate and retained neighborhoods both use k_eff."""
    m = x.shape[1]
    if m == 1:
        return torch.zeros((1, 1, 1), dtype=torch.long, device=x.device)
    square = x.square().sum(-1, keepdim=True)
    distance = (square + square.transpose(1, 2) - 2 * (x @ x.transpose(1, 2))).clamp_min_(0)
    if normals is not None:
        distance *= 3 - 2 * (normals @ normals.transpose(1, 2))
    distance.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    return distance.topk(min(k, m - 1), largest=False).indices


def point_layer(inputs, outputs, groups):
    return nn.Sequential(nn.Conv1d(inputs, outputs, 1), nn.GroupNorm(groups, outputs), nn.ReLU())


class SuperpointDGCNN(nn.Module):
    def __init__(self, k=8):
        super().__init__()
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k
        self.edges = nn.ModuleList(
            nn.Sequential(nn.Conv2d(2 * inputs, outputs, 1, bias=False),
                          nn.GroupNorm(2, outputs), nn.LeakyReLU(0.2))
            for inputs, outputs in [(6, 64), (64, 64), (64, 128)]
        )
        self.global_feature = point_layer(256, 1024, 8)
        self.trunk = nn.Sequential(point_layer(1280, 512, 8), point_layer(512, 256, 4))
        self.heads = nn.ModuleDict({
            name: nn.Sequential(point_layer(256, 256, 4), nn.Conv1d(256, width, 1))
            for name, width in [("embedding", 128), ("type_logits", 10), ("param_pred", 22)]
        })

    def forward(self, xyz, normal):
        if xyz.ndim != 3 or xyz.shape != normal.shape or xyz.shape[0] != 1 or xyz.shape[2] != 3 or not xyz.shape[1]:
            raise ValueError("expected two [1,M,3] tensors with M >= 1")
        features = torch.cat((xyz, normal), dim=-1).transpose(1, 2).contiguous()
        local = []
        for i, conv in enumerate(self.edges):
            idx = neighbors(xyz, self.k, normal) if i == 0 else neighbors(features.transpose(1, 2), self.k)
            edge = get_graph_feature(features, idx.shape[-1], idx.shape[-1], idx)
            features = conv(edge).amax(dim=-1)
            local.append(features)
        local = torch.cat(local, dim=1)
        pooled = self.global_feature(local).amax(dim=-1, keepdim=True)
        features = self.trunk(torch.cat((local, pooled.expand(-1, -1, xyz.shape[1])), dim=1))
        out = {name: head(features).transpose(1, 2) for name, head in self.heads.items()}
        p = out["param_pred"]
        out["param_pred"] = torch.cat((p[..., :4], F.normalize(p[..., 4:7], dim=-1), p[..., 7:8],
                                       F.normalize(p[..., 8:11], dim=-1), p[..., 11:15],
                                       F.normalize(p[..., 15:18], dim=-1), p[..., 18:]), dim=-1)
        return out
