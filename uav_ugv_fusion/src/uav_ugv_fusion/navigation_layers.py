"""Navigation-only projection of independently sensed terrain on a shared world grid."""
from types import SimpleNamespace

import numpy as np

from .escort_navigation import GroundGrid
from .observation_terrain import bounded_ground_support
from .surface_batch import BatchSurfaceReceiver


def add_tracking_clearance_cost(grid, cfg):
    """Charge a finite tracking cost just outside the physical hard radius."""
    margin = cfg['obstacle_soft_margin_m']
    reserve = grid.clearance - cfg['obstacle_inflation_m']
    penalty = cfg['clearance_cost_per_m'] * np.clip(margin - reserve, 0., margin)
    # Replace the legacy distance-to-obstacle soft cost, including when r < margin.
    legacy_penalty = 2. * np.maximum(0., margin - grid.clearance)
    grid.cost += penalty - legacy_penalty
    grid.cost[grid.stages['footprint']] = 1.


class ProjectedTerrainReceiver(BatchSurfaceReceiver):
    """Car history and the latest accepted air sweep, the two navigation inputs.

    A tile contains predicted terrain before the current car footprint is cleared.
    Its origin is a world-cell boundary. No previous flight pose or vehicle path is
    used to translate it when a new car window is requested.
    """
    def __init__(self, mapping, fusion, ground_cfg):
        if not ground_cfg.get('world_aligned_grid') or fusion['mode'] != 'current':
            raise ValueError('Projected terrain needs fixed world cells and independent current observations')
        self.library = fusion['library']
        self.capacity = mapping['map_capacity']
        super().__init__(self.library, self.capacity)
        self.cfg = ground_cfg
        self.error_m = fusion['support_error_m']
        self.previous_max_age_s = float(fusion.get('previous_hazard_max_age_s', 0.))
        self.previous_tile = self.previous_stamp = self.previous_identity = None
        self.sweep = self.tile = None
        self.stamp = None
        self.identity = None
        self.seen = {}
        self.builds = self.reuses = 0

    def ingest(self, points, probability, source, identity, stamp, now=None, registered=True, context=None):
        if source != 1:
            return super().ingest(points, probability, source, identity, stamp, now, registered)
        now = stamp if now is None else now
        self.seen = {i:t for i,t in self.seen.items() if now-t <= 30.}
        if identity in self.seen and stamp <= now and now-stamp <= 30.:
            return dict(action='duplicate', points=len(points), writes=0,
                        point_actions=dict(inserted=0, updated=0, duplicate_or_out_of_order=0, map_capacity=0))
        sweep = BatchSurfaceReceiver(self.library, self.capacity)
        event = sweep.ingest(points, probability, source, identity, stamp, now, registered)
        if event['action'] == 'consumed':
            self.seen[identity] = stamp
            if event['writes'] and (self.stamp is None or stamp >= self.stamp):
                if self.previous_max_age_s > 0:
                    self.previous_tile, self.previous_stamp, self.previous_identity = self.tile, self.stamp, self.identity
                self.sweep, self.tile = sweep, None
                if self.cfg.get('subcell_obstacle_clearance'):
                    self.sweep_hits = (np.asarray(points), np.asarray(probability).argmax(axis=1))
                self.stamp, self.identity = stamp, identity
        return event

    def navigation_snapshot(self, now, xy_bounds, class_cost):
        local = super().navigation_snapshot(now, xy_bounds, class_cost)
        if self.sweep is None or not 0 <= now-self.stamp <= 30.:
            return local
        start, end = np.asarray(xy_bounds)
        n = int(round((end[0]-start[0])/self.cfg['grid_m']))
        tile = self.tile
        if tile is not None:
            i,j = np.rint((start-tile.origin)/tile.cell).astype(int)
        if tile is None or min(i,j) < 0 or max(i,j)+n > tile.n:
            # A four-metre apron allows the car window to move between packets.
            r = self.cfg['grid_radius_m']+4.
            cfg = dict(self.cfg, grid_radius_m=r)
            center = np.r_[(start+end)/2, 0.]
            bounds = GroundGrid.bounds(center,cfg)
            snapshot = self.sweep.navigation_snapshot(now,bounds,class_cost)
            if not len(snapshot['points_world']):return local
            if hasattr(self, 'sweep_hits'):
                snapshot['recent_navigation_hits'] = self.sweep_hits
            tile = GroundGrid(snapshot,center,cfg)
            if not tile.has_local_surfaces:return local
            self.tile = tile
            tile.support_cost = (bounded_ground_support(tile, self.error_m) if tile.observed_ground.any()
                                 else np.full(tile.cost.shape,np.inf))
            self.builds += 1
            i,j = np.rint((start-tile.origin)/tile.cell).astype(int)
        else:
            self.reuses += 1
        if min(i,j)<0 or max(i,j)+n>tile.n:raise ValueError('Requested navigation window is outside the tile')
        region = np.s_[i:i+n,j:j+n]
        local['projected_air'] = SimpleNamespace(
            observed_ground=tile.observed_ground[region], support_cost=tile.support_cost[region],
            stages={k:v[region] for k,v in tile.stages.items()},
            hard_counts=tile.hard_counts[:,region[0],region[1]],
            hard_source_counts=tile.hard_source_counts[:,region[0],region[1]])
        if hasattr(tile, 'contact_xy'):
            xy = tile.contact_xy
            air = local['projected_air']
            air.contact_xy = xy[((xy >= start) & (xy < end)).all(axis=1)]
            points = tile.contact_xyz
            inside = ((points[:,:2] >= start) & (points[:,:2] < end)).all(axis=1)
            air.contact_xyz = points[inside]
        local['aerial_support_error_m'] = self.error_m
        local['aerial_projection_receipt'] = dict(identity=self.identity,stamp_s=self.stamp,snapshot_s=now,age_s=now-self.stamp,
                                                  builds=self.builds,reuses=self.reuses)
        if self.previous_tile is not None and 0 <= now-self.previous_stamp <= self.previous_max_age_s:
            local['projected_air'].previous_tile = self.previous_tile
            local['projected_air'].previous_expires_at_s = self.previous_stamp + self.previous_max_age_s
            local['aerial_projection_receipt'].update(previous_identity=self.previous_identity,
                                                      previous_stamp_s=self.previous_stamp,
                                                      previous_expires_at_s=local['projected_air'].previous_expires_at_s,
                                                      previous_age_s=now-self.previous_stamp)
        return local
