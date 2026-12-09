"""Use internal geometry in the first EdgeConv, with the frozen first graph."""
import torch
from torch import nn
from torch.nn import functional as F

from models.dgcnn import get_graph_feature
from models.sp_dgcnn import SuperpointDGCNN, neighbors


class EarlyGeometryDGCNN(SuperpointDGCNN):
    def __init__(self, k=8):
        super().__init__(k)
        self.edges[0][0] = nn.Conv2d(30, 64, 1, bias=False)

    def forward(self, xyz, normal, geom):
        if (xyz.ndim != 3 or xyz.shape != normal.shape or xyz.shape[0] != 1
                or xyz.shape[2] != 3 or not xyz.shape[1]):
            raise ValueError("expected XYZ and normal tensors shaped [1,M,3] with M >= 1")
        if geom.shape != (*xyz.shape[:2], 9):
            raise ValueError("expected nine standardized geometry slots per node")

        features = torch.cat((xyz, normal, geom), dim=-1).transpose(1, 2).contiguous()
        local = []
        for i, convolution in enumerate(self.edges):
            indices = neighbors(xyz, self.k, normal) if i == 0 else neighbors(features.transpose(1, 2), self.k)
            width = indices.shape[-1]
            edges = get_graph_feature(features, width, width, indices)
            features = convolution(edges).amax(dim=-1)
            local.append(features)
        local = torch.cat(local, dim=1)
        pooled = self.global_feature(local).amax(dim=-1, keepdim=True)
        shared = self.trunk(torch.cat((local, pooled.expand(-1, -1, xyz.shape[1])), dim=1))
        outputs = {name: head(shared).transpose(1, 2) for name, head in self.heads.items()}
        parameters = outputs["param_pred"]
        outputs["param_pred"] = torch.cat((
            parameters[..., :4], F.normalize(parameters[..., 4:7], dim=-1), parameters[..., 7:8],
            F.normalize(parameters[..., 8:11], dim=-1), parameters[..., 11:15],
            F.normalize(parameters[..., 15:18], dim=-1), parameters[..., 18:],
        ), dim=-1)
        return outputs
