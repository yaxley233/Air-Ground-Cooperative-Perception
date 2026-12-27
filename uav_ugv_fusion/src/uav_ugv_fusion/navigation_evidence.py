"""Causal ray consistency and an empirical, symmetric navigation conflict gate.

Uses native ray origins, never rendered depth. This is an auditable evidence
rule, not a calibrated probability of collision. Latest per-source map evidence
is kept; correlated repeated frames never add Dirichlet evidence.
"""
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt
from .evidence_fusion import EvidenceSurfaceReceiver
from .surface_batch import BatchSurfaceReceiver
from .escort_navigation import GroundGrid


def native_ray_groups(observation, geometry, origin_ue_cm):
    from .lidar_projection import pose_matrix_ned
    origin = np.asarray(origin_ue_cm)/100*np.array([1., 1., -1.])
    groups = []
    for i, chunk in enumerate(observation['lidar_acquisition']['chunks']):
        ids = np.flatnonzero(geometry['chunk_index'] == i)
        if not len(ids):
            continue
        body = pose_matrix_ned(chunk['body_pose_local_ned_gt'])
        body[:3, 3] += origin
        sensor = body @ pose_matrix_ned(chunk['sensor_mount_pose'])
        groups.append(dict(origin=sensor[:3, 3], indices=ids,
                           age_s=float(np.max(geometry['geometric_quality'][ids, 1]))))
    return groups


class RayEvidence:
    def __init__(self, ground, config):
        self.config = config
        self.groups = []
        xyz = np.asarray(ground['world'])
        for item in ground.get('ray_groups', []):
            if not 0 <= item['age_s'] <= config.get('max_ray_age_s', .5):
                continue
            delta = xyz[item['indices']]-item['origin']
            distance = np.linalg.norm(delta, axis=1)
            valid = distance > .3
            direction = delta[valid]/distance[valid, None]
            if len(direction):
                self.groups.append((item['origin'], direction, distance[valid], cKDTree(direction)))

    def classify(self, xyz):
        # 0=unsupported, 1=same range, 2=behind measured return, 3=in measured
        # free ray. Conflicting groups prefer an actual surface over free space.
        status = np.zeros(len(xyz), np.uint8)
        free = np.zeros(len(xyz), bool)
        margin = self.config.get('ray_range_margin_m', .25)
        radius = self.config.get('ray_radius_m', .05)
        angle = self.config.get('ray_angle_rad', .005)
        for origin, directions, ranges, tree in self.groups:
            delta = xyz-origin
            distance = np.linalg.norm(delta, axis=1)
            unit = delta/np.maximum(distance[:, None], 1e-8)
            chord, ids = tree.query(unit, workers=1)
            along = np.sum(delta*directions[ids], axis=1)
            perpendicular = np.sqrt(np.maximum(0., distance**2-along**2))
            matched = (distance > .3) & (chord <= angle) & (perpendicular <= radius)
            same = matched & (np.abs(along-ranges[ids]) <= margin)
            behind = matched & (along > ranges[ids]+margin)
            free |= matched & (along < ranges[ids]-margin)
            status[behind & (status == 0)] = 2
            status[same] = 1
        status[free & (status != 1)] = 3
        return status


class NavigationEvidenceReceiver(EvidenceSurfaceReceiver):
    def __new__(cls,mapping,fusion):
        if fusion.get('navigation_evidence',{}).get('layered_enabled'):
            from .layered_evidence import LayeredEvidenceReceiver
            return LayeredEvidenceReceiver(mapping,fusion)
        return super().__new__(cls)

    def __init__(self, mapping, fusion):
        super().__init__(fusion['library'], mapping['map_capacity'], mode='current')
        self.local = BatchSurfaceReceiver(fusion['library'], mapping['map_capacity'])
        self.config = dict(fusion['navigation_evidence'])
        self.ground = None
        self.rays = None
        self.visibility = {}

    def bind_ground(self, ground, stamp):
        self.ground = ground
        self.ground_stamp = float(stamp)
        self.rays = None  # Lazy: build only when an aerial packet is consumed.

    def ingest(self, points, probability, source, identity, stamp, now=None, registered=True, context=None):
        now = stamp if now is None else now
        if source == 0:
            start = time.perf_counter()
            self.local.ingest(points, probability, source, identity, stamp, now, registered)
            self.local_ingest_ms = (time.perf_counter()-start)*1000
        elif (registered and self.ground is not None and
              0 <= now-stamp <= self.config.get('max_packet_age_s', 2.) and
              0 <= now-self.ground_stamp <= self.config.get('max_ground_age_s', .5)):
            begin = time.perf_counter()
            if self.rays is None:
                self.rays = RayEvidence(self.ground, self.config)
            state = self.rays.classify(np.asarray(points))
            keep = state != 3
            self.visibility = dict(total=len(points), retained=int(keep.sum()),
                states=np.bincount(state, minlength=4).tolist(),
                elapsed_ms=(time.perf_counter()-begin)*1000)
            points, probability = np.asarray(points)[keep], np.asarray(probability)[keep]
            context = None if context is None else np.asarray(context)[keep]
        event = super().ingest(points, probability, source, identity, stamp, now, registered, context)
        if source == 1:
            event['visibility'] = dict(self.visibility)
        return event

    def navigation_snapshot(self, now, xy_bounds, class_cost):
        result = super().navigation_snapshot(now, xy_bounds, class_cost)
        result['local_snapshot'] = self.local.navigation_snapshot(now, xy_bounds, class_cost)
        result['local_observation'] = self.ground
        result['evidence_config'] = self.config
        return result


def evidence_grid(snapshot, center, cfg):
    """Evaluate the final inflated footprint after resolving surface conflicts.

No cell is opened because of missing local returns. A remote-induced hard
surface can become caution-cost only with a close, confident, flexible local
surface; other hard surfaces in the same cell and local hard decisions survive.
"""
    if snapshot.get('layered_evidence'):
        from .footprint_review import layered_grid
        return layered_grid(snapshot,center,cfg)
    if 'local_snapshot' not in snapshot:
        return GroundGrid(snapshot, center, cfg)
    settings = snapshot['evidence_config']
    local_cfg = dict(cfg, ground_anchored_terrain=True)
    local = GroundGrid(snapshot['local_snapshot'], center, local_cfg)
    if not settings.get('decision_gate', True):
        grid = GroundGrid(snapshot, center, local_cfg)
        grid.stages['fusion_new_blocked_footprint'] = ~np.isfinite(grid.cost) & np.isfinite(local.cost)
        return grid
    grid = GroundGrid(snapshot, center, dict(local_cfg, retain_point_evidence=True))
    if not hasattr(grid, 'point_evidence'):
        return grid
    point = grid.point_evidence
    hard = point['hard'].copy()
    prior = ~np.isfinite(grid.cost)
    g = snapshot['local_observation']
    removed = np.zeros(len(hard), bool)
    if g is not None and hard.any() and len(g['world']):
        ids = np.flatnonzero(hard)
        distance, nearest = cKDTree(g['world']).query(point['xyz'][ids], workers=cfg.get('surface_workers', 1))
        p = g['probability'][nearest]
        # Confidence is empirical model evidence, not a safety certificate.
        # Compare probabilities of explicit flexible/passable classes, not all
        # non-rigid classes (soil/foliage etc. have different physical meaning).
        flex = sorted(set(cfg['flexible_classes']) | set(cfg.get('passable_object_classes', [])))
        strong = p[:, flex].sum(1) >= settings.get('local_flexible_probability', .8)
        opposed = strong & (distance <= settings.get('same_surface_m', .1))
        removed[ids[opposed]] = True
    hard[removed] = False
    shape = grid.cost.shape
    remaining = np.zeros(shape, bool)
    remaining[tuple(point['ij'][hard].T)] = True
    # Preserve every local hard decision, plus measured terrain slope. This
    # constraint is checked again after footprint inflation below.
    remaining |= local.blocked | grid.stages['steep']
    footprint = grid.stages['footprint']
    remaining[footprint] = False
    cautious = np.zeros(shape, bool)
    cautious[tuple(point['ij'][removed].T)] = True
    grid.blocked = remaining
    grid.hard_counts[:] = 0
    np.add.at(grid.hard_counts, (point['label'][hard], point['ij'][hard, 0], point['ij'][hard, 1]), 1)
    grid.hard_counts = np.maximum(grid.hard_counts, local.hard_counts)
    grid.cost = grid.stages['ground_cost'].copy()
    grid.cost[cautious] = np.maximum(grid.cost[cautious], cfg.get('uncertain_obstacle_cost', 6.))
    grid.clearance = distance_transform_edt(~remaining)*grid.cell
    grid.cost += np.maximum(0., cfg.get('obstacle_soft_margin_m', 1.2)-grid.clearance)*2
    grid.cost[remaining | (grid.clearance < cfg.get('obstacle_inflation_m', cfg['car_radius_m']))] = np.inf
    grid.cost[~np.isfinite(local.cost)] = np.inf
    grid.cost[footprint] = 1.
    final = ~np.isfinite(grid.cost)
    grid.stages.update(raw_blocked=remaining.copy(), inflated=final,
        conflicting_surface_caution=cautious, fusion_new_blocked_footprint=final & np.isfinite(local.cost),
        conflict_reopened_footprint=prior & ~final, local_hard_lost_footprint=~np.isfinite(local.cost) & ~final)
    if grid.stages['local_hard_lost_footprint'].any():
        raise RuntimeError('Final footprint violated local hard-obstacle constraint')
    grid.evidence_diagnostics = dict(conflicting_hard_surfaces=int(removed.sum()),
        reopened_footprints=int((prior & ~final).sum()), newly_blocked_footprints=int(grid.stages['fusion_new_blocked_footprint'].sum()))
    return grid


def review_path_cut(grid,start,goal,path,tolerance=0.):
    """Post-path candidate review; returns path, scout regions and diagnostics."""
    from .footprint_review import review_path_cut as review
    return review(grid,start,goal,path,tolerance)
