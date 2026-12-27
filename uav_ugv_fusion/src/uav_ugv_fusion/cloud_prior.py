"""Optional single-grid navigation from registered car and aircraft surfaces.

The native car history is never changed by an aircraft. Every query starts with
fresh car evidence and at most one accepted air sweep, even on repeated reads.
"""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from scipy.spatial import cKDTree

from .evidence_fusion import RIGID
from .navigation_layers import ProjectedTerrainReceiver
from .surface_batch import BatchSurfaceReceiver


def surface_shift(registration, world_from_ground, bound):
    """Convert the registration residual from the bound UGV frame to world NED."""
    if not registration['accepted'] or registration.get('method') != 'partial_cloud_surface_rotation':
        raise ValueError('A successful surface fit is required')
    offset = np.asarray(registration['fitted_offset_m'], dtype=float)
    if (offset.shape != (3,) or not np.isfinite(offset).all() or
            not 0 < bound <= .5 or np.linalg.norm(offset) > bound + .120001):
        raise ValueError('Invalid surface offset')
    return np.asarray(world_from_ground)[:3, :3] @ offset * min(1., bound / max(1e-9, np.linalg.norm(offset)))


def remove_vehicle(air, pose, rule, error):
    """Only vehicle-class returns inside the exposure-time ego volume are self hits."""
    xyz, prob = air
    if pose is None or not rule:
        return air
    ids = np.flatnonzero(prob.argmax(1) == 20)
    x, y, z = (xyz[ids] - pose['xyz']).T
    c, s = np.cos(pose['yaw']), np.sin(pose['yaw'])
    own = ((abs(c*x+s*y) <= rule['half_length_m']+error)
           & (abs(c*y-s*x) <= rule['half_width_m']+error)
           & (z >= -rule['roof_m']-error) & (z <= rule['below_origin_m']+error))
    if not own.any():
        return air
    keep = np.ones(len(xyz), bool)
    keep[ids[own]] = False
    return xyz[keep], prob[keep]


@dataclass
class Matches:
    ground: np.ndarray
    aerial: np.ndarray
    support: np.ndarray
    retained_air: np.ndarray

    def bins(self, car):
        p, q = car[self.ground], self.aerial
        edges = [.5, .75, .9]
        return (p.argmax(1), q.argmax(1), np.digitize(p.max(1), edges),
                np.digitize(q.max(1), edges))


def associate(ground, air, params):
    """One normalized aerial vote per surface. Keep new geometry outside shared support."""
    xyz, p = ground
    remote, q = air
    keep = np.ones(len(remote), bool)
    radius = params['radius_m']
    if not len(xyz) or not len(remote):
        return Matches(np.empty(0, int), q[:0], np.empty(0, int), keep)
    distance, near = cKDTree(remote).query(xyz, k=4, distance_upper_bound=radius)
    rows = np.flatnonzero(distance[:, 0] < radius)
    ids, d = near[rows], distance[rows]
    # scipy's missing-neighbor index is one past the end.
    ids = np.minimum(ids, len(remote)-1)
    valid = (d < radius) & (abs(xyz[rows, 2, None] - remote[ids, 2]) <= params['height_m'])
    use = valid.any(1)
    rows, ids, d, valid = rows[use], ids[use], d[use], valid[use]
    weights = np.where(valid, np.maximum(0., 1.-d/radius)**2, 0.)
    vote = np.einsum('ij,ijk->ik', weights/weights.sum(1, keepdims=True), q[ids])
    # Collapse coincident hits only. Never absorb an extra rigid return into a soft one.
    same = valid & (d <= params['merge_m'])
    pairs, cols = np.nonzero(same)
    hits = ids[pairs, cols]
    protect = np.isin(q[hits].argmax(1), RIGID) & ~np.isin(p[rows[pairs]].argmax(1), RIGID)
    keep[hits[~protect]] = False
    return Matches(rows, vote, valid.sum(1), keep)


class ViewPrior:
    """Empirical reliability in disagreements, conditional on both confidence bins."""
    def __init__(self, table, params):
        self.params = params
        self.counts = np.zeros((24, 24, 4, 4, 3), dtype=np.int64)
        for g, a, i, j, ground, air, other in table:
            if not (0<=g<24 and 0<=a<24 and 0<=i<4 and 0<=j<4):
                raise ValueError('Invalid calibration key')
            self.counts[g, a, i, j] = ground, air, other
        if (self.counts < 0).any():
            raise ValueError('Invalid calibration counts')

    @classmethod
    def read(cls, file, params):
        doc = json.loads(Path(file).read_text())
        if doc['schema'] != 'air-car-disagreements-v1' or doc['association'] != params['association']:
            raise ValueError('Incompatible surface calibration')
        return cls(doc['counts'], params)

    def update(self, original, matches):
        out = original.copy()
        g, a, i, j = matches.bins(original)
        car, air, neither = self.counts[g, a, i, j].T
        # Given one winner, estimate which view wins with a Beta(1,3) prior.
        # A separate absolute floor rejects cases where both views usually fail.
        weight = (air + 1.) / (car + air + 4.)
        share = air / np.maximum(1, car + air + neither)
        use = ((g != a) & ~np.isin(g, RIGID) & (a != 0) & (a != 20)
               & (matches.support >= self.params['min_neighbors'])
               & (car+air >= self.params['min_samples'])
               & (share >= self.params['min_air_share'])
               & (weight >= self.params['min_air_reliability']))
        k = matches.ground[use]
        w = np.minimum(self.params['max_air_weight'], weight[use, None])
        candidate = original[k]*(1.-w) + matches.aerial[use]*w
        # A blend can move an unrelated third class to the top.
        valid = candidate.argmax(1) == a[use]
        out[k[valid]] = candidate[valid]
        return out


def navigation_cloud(ground, air, costs, matches=None, prior=None):
    """Return a single point set in the existing native terrain ABI; no air tile."""
    xyz, p = ground
    aerial, q = air
    if matches is None and prior is not None:
        raise ValueError('Correction needs surface correspondences')
    if matches is not None:
        aerial, q = aerial[matches.retained_air], q[matches.retained_air]
    fused = prior.update(p, matches) if prior is not None else p
    points = np.concatenate([xyz, aerial])
    prob = np.concatenate([fused, q])
    active = np.zeros((len(points), 2), bool)
    active[:len(xyz), 0] = True
    active[len(xyz):, 1] = True
    changed = fused.argmax(1) != p.argmax(1)
    active[:len(xyz), 1] = changed
    return dict(points_world=points, probability=prob, active_sources=active,
                point_cost=prob @ np.asarray(costs, float), label=prob.argmax(1),
                cloud_counts=dict(car=len(xyz), added=len(aerial), corrected_candidates=int(changed.sum()),
                                  matched=0 if matches is None else len(matches.ground)))


class CloudPriorReceiver(ProjectedTerrainReceiver):
    """Reuse packet validation, TTL, car history and air-sweep replacement only."""
    def __init__(self, mapping, fusion, ground_cfg, prior, pose_at):
        super().__init__(mapping, fusion, ground_cfg)
        if not 0 < prior.params['max_age_s'] <= 30.:
            raise ValueError('Air lifetime must fit the live map window')
        self.prior = prior
        self.pose_at = pose_at
        self.rule = fusion.get('aerial_ego_echo')

    def surfaces(self, now, bounds):
        car = BatchSurfaceReceiver.snapshot(self, now, bounds)
        ground = (car['points_world'], car['probability'])
        if self.sweep is None or not 0 <= now-self.stamp <= self.prior.params['max_age_s']:
            return ground, None
        air = self.sweep.snapshot(now, bounds)
        return ground, (air['points_world'], air['probability'])

    def navigation_snapshot(self, now, xy_bounds, class_cost, *, inspect=None):
        ground, air = self.surfaces(now, xy_bounds)
        if air is None or not len(air[0]):
            return BatchSurfaceReceiver.navigation_snapshot(self, now, xy_bounds, class_cost)
        pose = self.pose_at(self.stamp) if self.rule else None
        filtered = remove_vehicle(air, pose, self.rule, self.error_m)
        matches = associate(ground, filtered, self.prior.params['association'])
        if inspect is not None:
            inspect(ground, filtered, matches)
        snap = navigation_cloud(ground, filtered, class_cost, matches, self.prior)
        self.builds += 1
        snap.update(query_time=np.array(now), navigation_bounds=np.asarray(xy_bounds).copy(),
                    aerial_projection_receipt=dict(identity=self.identity, stamp_s=self.stamp,
                        age_s=now-self.stamp, snapshot_s=now, builds=self.builds, reuses=0,
                        fusion='cloud_prior', ego_removed=len(air[0])-len(filtered[0]),
                        **snap['cloud_counts']))
        return snap
