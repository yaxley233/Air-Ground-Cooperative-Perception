"""Project registered air/car surfaces in place into one compact navigation cloud."""
import ctypes as ct
import weakref
from time import perf_counter

import numpy as np

from .cloud_prior import CloudPriorReceiver, RIGID
from .surface_batch import BatchSurfaceReceiver


class SurfaceBlend:
    """Reference rule for single-cloud fusion without a calibration table."""
    def __init__(self, params, mode):
        if mode not in ('equal', 'entropy'):
            raise ValueError('Expected equal or entropy weighting')
        self.params = params
        self.mode = mode

    @staticmethod
    def confidence(p):
        h = -(p * np.log(np.maximum(p, np.finfo(float).tiny))).sum(axis=1)
        return np.maximum(.05, 1. - h / np.log(24.))

    def air_weight(self, ground, air):
        if self.mode == 'equal':
            return np.full(len(air), .5)
        a = self.confidence(air)
        return a / (a + self.confidence(ground))

    def update(self, original, matches):
        result = original.copy()
        car = original[matches.ground]
        w = self.air_weight(car, matches.aerial)[:, None]
        result[matches.ground] = (1. - w) * car + w * matches.aerial
        return result


def reliability_table(prior):
    """Precompute the fixed part of ViewPrior.update for all confidence bins."""
    car, air, other = np.moveaxis(prior.counts, -1, 0)
    rule = prior.params
    g, a = np.ogrid[:24, :24]
    eligible = (g != a) & ~np.isin(g, RIGID) & (a != 0) & (a != 20)
    weight = (air+1.)/(car+air+4.)
    valid = (eligible[...,None,None] & (car+air >= rule['min_samples'])
             & (air / np.maximum(1, car+air+other) >= rule['min_air_share'])
             & (weight >= rule['min_air_reliability']))
    return np.ascontiguousarray(np.where(valid, np.minimum(weight, rule['max_air_weight']), 0.))


def ego_volume(pose, rule, error):
    if pose is None or not rule:
        return None
    return np.array([*pose['xyz'],np.cos(pose['yaw']),np.sin(pose['yaw']),
                     rule['half_length_m']+error, rule['half_width_m']+error,
                     rule['roof_m']+error, rule['below_origin_m']+error],dtype=np.float64)


class ReusingCloudReceiver(CloudPriorReceiver):
    """A new sweep replaces the cached votes. A new car scan updates only car evidence."""
    def __init__(self, mapping, fusion, ground_cfg, prior, pose_at, *, mode, library):
        if mode not in ('equal','prior','entropy') or not ground_cfg.get('world_aligned_grid'):
            raise ValueError('Expected equal, entropy or prior fusion and a world grid')
        if isinstance(prior, SurfaceBlend) and prior.mode != mode:
            raise ValueError('Inconsistent blend and native fusion mode')
        super().__init__(mapping,dict(fusion,library=str(library)),ground_cfg,prior,pose_at)
        self.mode = mode
        self.weights = reliability_table(prior) if mode=='prior' else None
        self.rigid = np.isin(np.arange(24),RIGID).astype(np.uint8)
        cfg = prior.params['association']
        self.rules = np.array([cfg['radius_m'],cfg['height_m'],cfg['merge_m'],
                               prior.params['min_neighbors']],dtype=np.float64)
        if not 0 < self.rules[0] <= .2 or not np.isfinite(self.rules).all():
            raise ValueError('The native query radius must fit one 20 cm voxel')
        void = ct.c_void_p
        constructor = self.lib.reuse_new_entropy if mode == 'entropy' else self.lib.reuse_new
        constructor.argtypes = []
        constructor.restype = void
        self.lib.reuse_delete.argtypes = [void]
        self.lib.reuse_delete.restype = None
        self.lib.reuse_snapshot.argtypes = [void,void,void,ct.c_int,ct.c_double,ct.c_double,
                                             *([void]*6),ct.c_int64,*([void]*5)]
        self.lib.reuse_snapshot.restype = ct.c_int64
        self.cache = constructor()
        if not self.cache:
            raise MemoryError('Could not allocate the surface cache')
        self._release = weakref.finalize(self,self.lib.reuse_delete,self.cache)
        self._cached = None
        self._signature = None

    def navigation_snapshot(self, now, xy_bounds, class_cost):
        started = perf_counter()
        if self.sweep is None or not 0 <= now-self.stamp <= self.prior.params['max_age_s']:
            return BatchSurfaceReceiver.navigation_snapshot(self,now,xy_bounds,class_cost)
        bounds = np.ascontiguousarray(xy_bounds,np.float64).reshape(2,2)
        costs = np.ascontiguousarray(class_cost,np.float64)
        if (costs.shape!=(24,) or not np.isfinite(costs).all() or
                not np.isfinite(bounds).all() or (bounds[0]>=bounds[1]).any()):
            raise ValueError('Invalid class costs or window')
        pose = self.pose_at(self.stamp) if self.rule else None
        ego = ego_volume(pose,self.rule,self.error_m)
        signature = costs.tobytes(), None if ego is None else ego.tobytes()
        fresh = self._cached is not self.sweep or signature!=self._signature
        capacity = self._window_capacity(now,bounds)+self.sweep._window_capacity(now,bounds)
        xyz = np.empty((capacity,3),np.float64)
        cost = np.empty(capacity,np.float64)
        label = np.empty(capacity,np.int64)
        active = np.empty((capacity,2),np.bool_)
        stats = np.empty(10 if self.mode == 'entropy' else 8,np.int64)
        n = self.lib.reuse_snapshot(self.cache,self.ptr,self.sweep.ptr,fresh,now,self.stamp,
                bounds.ctypes.data,costs.ctypes.data,self.rules.ctypes.data,self.rigid.ctypes.data,
                None if self.weights is None else self.weights.ctypes.data,
                None if ego is None else ego.ctypes.data,capacity,xyz.ctypes.data,cost.ctypes.data,
                label.ctypes.data,active.ctypes.data,stats.ctypes.data)
        if n == -2:
            return BatchSurfaceReceiver.navigation_snapshot(self,now,bounds,costs)
        if not 0<=n<=capacity:
            raise RuntimeError(f'Invalid native cloud result {n}')
        self._cached,self._signature = self.sweep,signature
        self.builds += int(fresh)
        self.reuses += int(not fresh)
        car,added,matched,changed,hits,edge,removed,remote = map(int,stats[:8])
        counts = dict(car=car,added=added,matched=matched,corrected_candidates=changed)
        receipt = dict(identity=self.identity,stamp_s=self.stamp,age_s=now-self.stamp,snapshot_s=now,
                       fusion='cloud_'+self.mode,builds=self.builds,reuses=self.reuses,
                       reused=hits,searched=car-hits,edge=edge,air_points=remote,ego_removed=removed,
                       new_index=fresh,cloud_ms=(perf_counter()-started)*1000,**counts)
        if self.mode == 'entropy':
            receipt.update(favored_air=int(stats[8]),air_weight_sum=float(stats[9])/1.e6)
        return dict(points_world=xyz[:n],label=label[:n],point_cost=cost[:n],
                    active_sources=active[:n],cloud_counts=counts,navigation_bounds=bounds,
                    query_time=np.array(now),aerial_projection_receipt=receipt)
