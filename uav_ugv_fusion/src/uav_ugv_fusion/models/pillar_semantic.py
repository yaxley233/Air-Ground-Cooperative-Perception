"""PointPillars-style point semantics; native height and point order are retained.

This is a semantic adaptation, not the original detection architecture. No point
or pillar cap is applied. CPU grouping is label-free and explicit.
"""
import numpy as np
import torch
from torch import nn
from .lidar_encoder import LidarEncoder


def pillar_inputs(points, pillar_size=.5, max_grid_cells=262144, *, packed=False):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Expected finite native XYZ [N,3]')
    if pillar_size <= 0 or not np.isfinite(pillar_size):
        raise ValueError('Invalid pillar size')
    if not len(points):
        return dict(decorated=np.empty((0,9),np.float32), order=np.empty(0,np.int64),
                    counts=np.empty(0,np.int64), inverse=np.empty(0,np.int64),
                    flat=np.empty(0,np.int64), height=2, width=2)
    keys = np.floor(points[:,:2]/pillar_size).astype(np.int64)
    if packed:
        # Sorted scalar keys preserve np.unique(axis=0)'s lexicographic order.
        lower=keys.min(0);span=keys.max(0)-lower+1
        if (span<=0).any() or int(span[0])*int(span[1])>max_grid_cells:
            raise ValueError('Pillar grid exceeds explicit resource bound; no truncation')
        encoded=(keys[:,0]-lower[0])*span[1]+keys[:,1]-lower[1]
        histogram=np.bincount(encoded,minlength=int(span[0]*span[1]))
        values=np.flatnonzero(histogram);counts=histogram[values]
        lookup=np.empty(len(histogram),np.int64);lookup[values]=np.arange(len(values))
        inverse=lookup[encoded]
        unique=np.column_stack([values//span[1]+lower[0],values%span[1]+lower[1]])
    else:
        unique, inverse, counts = np.unique(keys,axis=0,return_inverse=True,return_counts=True)
    xy = unique-unique.min(0)
    width,height = ((xy.max(0)+2)//2*2).tolist()
    if height*width > max_grid_cells:
        raise ValueError('Pillar grid exceeds explicit resource bound; no truncation')
    means=np.zeros((len(unique),3),np.float64)
    if packed:
        for axis in range(3):means[:,axis]=np.bincount(inverse,weights=points[:,axis],minlength=len(unique))
    else:np.add.at(means,inverse,points)
    means/=counts[:,None]
    decorated=np.c_[points/80.,(points-means[inverse])/pillar_size,
        (points[:,:2]-(unique[inverse]+.5)*pillar_size)/pillar_size,
        np.log1p(counts[inverse])].astype(np.float32)
    return dict(decorated=decorated,order=np.argsort(inverse,kind='stable'),
        counts=counts.astype(np.int64),inverse=inverse,flat=xy[:,1]*width+xy[:,0],
        height=height,width=width)


class PillarContextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pfn=nn.Sequential(nn.Linear(9,64),nn.LayerNorm(64),nn.GELU())
        self.high=nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.GELU())
        self.low=nn.Sequential(nn.Conv2d(64,64,3,stride=2,padding=1),nn.GELU(),
                               nn.Conv2d(64,64,3,padding=1),nn.GELU())
        self.merge=nn.Sequential(nn.Conv2d(128,64,1),nn.GELU())
        self.point=nn.Sequential(nn.Linear(131,64),nn.ReLU())

    def forward(self, points, grouping):
        if not len(points): return points.new_empty((0,64))
        local=self.pfn(grouping['decorated'])
        pooled=torch.segment_reduce(local[grouping['order']], 'max', lengths=grouping['counts'])
        h,w=grouping['height'],grouping['width']
        canvas=local.new_zeros((h*w,64)).index_copy(0,grouping['flat'],pooled)
        image=canvas.T.reshape(1,64,h,w)
        high=self.high(image);low=self.low(image)
        # Integer nearest expansion has an explicit deterministic backward.
        up=low.repeat_interleave(2,2).repeat_interleave(2,3)[:,:,:h,:w]
        context=self.merge(torch.cat([high,up],1))[0].permute(1,2,0).reshape(-1,64)
        recovered=context[grouping['flat']][grouping['inverse']]
        return self.point(torch.cat([local,recovered,points/80.],1))


class LayeredPillarContextEncoder(PillarContextEncoder):
    """Inherited parameter shapes with strictly separate height contexts."""
    def __init__(self, config=None):
        super().__init__()
        from .layered_pillar import validate_layer_config
        self.config = validate_layer_config(config)

    def forward(self, points, grouping):
        from .layered_pillar import sparse_convolution
        if grouping.get('layered_schema') != 1 or any(
                grouping.get(k) != v for k, v in self.config.items()):
            raise ValueError('Matching explicit own-gravity layer grouping required')
        if not len(points):
            return points.new_empty((0, 64))
        local = self.pfn(grouping['decorated'])
        pooled = torch.segment_reduce(local[grouping['order']], 'max', lengths=grouping['counts'])
        high = self.high[1](sparse_convolution(pooled, grouping['high_neighbors'], self.high[0]))
        low = self.low[1](sparse_convolution(pooled, grouping['down_neighbors'], self.low[0]))
        low = self.low[3](sparse_convolution(low, grouping['low_neighbors'], self.low[2]))
        joined = torch.cat([high, low[grouping['low_inverse']]], 1)
        context = self.merge[1](torch.nn.functional.linear(
            joined, self.merge[0].weight[:, :, 0, 0], self.merge[0].bias))
        return self.point(torch.cat([local, context[grouping['inverse']], points / 80.], 1))


class MatchedSemanticModel(nn.Module):
    """Both controls construct shared layers before the differing LiDAR branch."""
    def __init__(self, kind, classes=24, layer_config=None):
        super().__init__()
        self.rgb=nn.Linear(768,128)
        self.semantic=nn.Sequential(nn.Linear(201,128),nn.ReLU(),nn.Linear(128,64),
                                    nn.ReLU(),nn.Linear(64,classes))
        if kind not in ('stat','pillar','layered_pillar'): raise ValueError('Unknown LiDAR architecture')
        self.kind=kind
        if kind == 'layered_pillar':
            self.lidar = LayeredPillarContextEncoder(layer_config)
            self.layer_config = self.lidar.config
        else:
            self.lidar=LidarEncoder(classes).encoder if kind=='stat' else PillarContextEncoder()

    def forward(self, points, statistics, grouping, rgb, visible, quality):
        return self.forward_projected(points, statistics, grouping, self.rgb(rgb), visible, quality)

    def forward_projected(self, points, statistics, grouping, image, visible, quality):
        lidar=self.lidar(statistics) if self.kind=='stat' else self.lidar(points,grouping)
        image=image*visible[:,None]
        return self.semantic(torch.cat([image,lidar,quality,visible[:,None]],1))
