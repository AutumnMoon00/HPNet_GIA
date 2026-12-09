"""Thirteen-slot late residual fusion with the original encoder and prediction heads."""
import torch
from torch import nn

from models.sp_geom_fusion import GeometryDGCNN


class MultiscaleGeometryDGCNN(GeometryDGCNN):
    def __init__(self, k=8):
        super().__init__(k)
        self.geometry[0] = nn.Linear(13, 32)

    def forward(self, xyz, normal, geom):
        if geom.shape != (*xyz.shape[:2], 13):
            raise ValueError("expected thirteen standardized geometry slots per node")
        h = self.encode_nodes(xyz, normal)
        return self.predict_heads(h + self.delta(torch.cat((h, self.geometry(geom)), dim=-1)))
