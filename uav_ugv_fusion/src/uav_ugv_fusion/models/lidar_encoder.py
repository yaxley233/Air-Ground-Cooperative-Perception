"""Deployment baseline: XYZ-preserving 3D voxel statistics + point MLP.

CPU voxelization is explicit and outside ONNX; no unverified sparse-conv plugin.
"""
import numpy as np
from torch import nn
from ..geometry import voxel_keys


def voxel_statistics(points_sensor, voxel_size=.2):
    points = np.asarray(points_sensor, dtype=np.float64)
    keys = voxel_keys(points, voxel_size)
    if len(points) == 0:
        return np.empty((0, 10), np.float32)
    _, inverse, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(count), 3))
    np.add.at(sums, inverse, points)
    means = sums/count[:, None]
    residual = points-means[inverse]
    squares = np.zeros_like(sums)
    np.add.at(squares, inverse, residual**2)
    std = np.sqrt(squares/count[:, None])
    # Retain XYZ; normalize scale only. Do not flatten Z into a BEV cell.
    return np.c_[points/80., residual/voxel_size, std[inverse]/voxel_size,
                 np.log1p(count[inverse])].astype(np.float32)


class LidarEncoder(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 64),
                                     nn.ReLU(), nn.Linear(64, 96), nn.ReLU(), nn.Linear(96, 64))
        self.semantic = nn.Linear(64, classes)

    def forward(self, statistics):
        x = self.encoder(statistics)
        return x, self.semantic(x)
