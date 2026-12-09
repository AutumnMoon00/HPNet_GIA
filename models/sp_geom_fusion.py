"""Late residual fusion after the frozen E0 encoder topology."""
import torch
from torch import nn
from torch.nn import functional as F

from models.dgcnn import get_graph_feature
from models.sp_dgcnn import SuperpointDGCNN, neighbors


class GeometryDGCNN(SuperpointDGCNN):
    def __init__(self, k=8):
        super().__init__(k)
        self.geometry = nn.Sequential(nn.Linear(9, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.delta = nn.Sequential(nn.Linear(288, 256), nn.ReLU(), nn.Linear(256, 256))

    def forward(self, xyz, normal, geom):
        if geom.shape != (*xyz.shape[:2], 9):
            raise ValueError("expected nine standardized geometry slots per node")
        h = self.encode_nodes(xyz, normal)
        g = self.geometry(geom)
        return self.predict_heads(h + self.delta(torch.cat((h, g), dim=-1)))

    def encode_nodes(self, xyz, normal):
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
        return features.transpose(1, 2)

    def predict_heads(self, h):
        features = h.transpose(1, 2).contiguous()
        out = {name: head(features).transpose(1, 2) for name, head in self.heads.items()}
        p = out["param_pred"]
        out["param_pred"] = torch.cat((p[..., :4], F.normalize(p[..., 4:7], dim=-1), p[..., 7:8],
                                       F.normalize(p[..., 8:11], dim=-1), p[..., 11:15],
                                       F.normalize(p[..., 15:18], dim=-1), p[..., 18:]), dim=-1)
        return out
