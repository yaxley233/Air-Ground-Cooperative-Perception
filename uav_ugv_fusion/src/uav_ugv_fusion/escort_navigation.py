"""Small map-based ground planner and LiDAR-based aerial escort controller.

All coordinates are world NED metres. This module has no simulator or GT-label
interface. Formation is a soft objective; collision clearance is checked first.
"""
import heapq
import math
import time
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from .understory_inputs import lower_surface


class GroundGrid:
    @staticmethod
    def bounds(center, cfg):
        cell, radius = cfg['grid_m'], cfg['grid_radius_m']
        origin = np.asarray(center[:2])-radius
        if cfg.get('world_aligned_grid', False):
            origin = np.floor(np.asarray(center[:2])/cell)*cell-radius
        return origin, origin+int(np.ceil(2*radius/cell))*cell

    def __init__(self, snapshot, center, cfg):
        self.obstacle_inflation_m = cfg.get('obstacle_inflation_m', cfg['car_radius_m'])
        self._build(snapshot, center, cfg)
        self.vegetation_route = (self.origin, np.asarray(center[:2]), snapshot.get('vegetation_route'))
        sweep = snapshot.get('aerial_sweep')
        if self.has_local_surfaces and sweep is not None and len(sweep['points_world']):
            from .observation_terrain import merge_obstacle_grids
            if 'ramp_observation' in snapshot:
                sweep=dict(sweep,ramp_observation=snapshot['ramp_observation'])
            air = GroundGrid(sweep, center, cfg)
            if air.has_local_surfaces:
                merge_obstacle_grids(self, air, cfg, snapshot.get('aerial_support_error_m'))
        if self.has_local_surfaces and 'projected_air' in snapshot:
            from .observation_terrain import merge_obstacle_grids
            air = snapshot['projected_air']
            if 'air_ego_exposure' in snapshot:
                from .observation_terrain import remove_ego_echo
                pose,rule=snapshot['air_ego_exposure']
                air=remove_ego_echo(self,air,pose,rule,snapshot['aerial_support_error_m'])
            if cfg.get('verify_aerial_hard_with_car') and 'ramp_observation' in snapshot:
                from .observation_terrain import check_aerial_contacts
                air = check_aerial_contacts(self, air, snapshot['ramp_observation'], cfg)
            merge_obstacle_grids(self, air, cfg, snapshot['aerial_support_error_m'])
        self._finish_cost(cfg)

    def _finish_cost(self, cfg):
        if self.has_local_surfaces and cfg.get('clearance_cost_per_m'):
            from .navigation_layers import add_tracking_clearance_cost
            add_tracking_clearance_cost(self,cfg)
        if cfg.get('passable_blocked_only'):
            # Collapse the final fused driving costs, after hard inflation.
            # Underlying sensor evidence is still needed for merging and visibility.
            traversable = np.isfinite(self.cost)
            self.stages['binary_reclassified'] = traversable & (self.cost != 1.)
            self.cost[traversable] = 1.
            self.stages.pop('manual_slow', None)

        if hasattr(self, 'contact_tree'):
            # Only pure clearance inflation can be evaluated at a different XY.
            # Current costs still own every other exclusion (contacts, unknown, slope).
            mask = (~np.isfinite(self.cost) & ~self.blocked & (self.clearance < self.hard_radius)
                    & np.isfinite(self.stages['ground_cost']))
            for key in ('geometry_unobserved','unobserved_forbidden','remembered_contact','sparse_aerial_guard'):
                if key in self.stages:
                    mask &= ~self.stages[key]
            self.point_inflation_only = mask
            self.point_cost_owner = self.cost
            self.point_boundary_penalty = (cfg.get('clearance_cost_per_m',2.) *
                                           cfg.get('obstacle_soft_margin_m',1.2))

    def _build(self, snapshot, center, cfg):
        if cfg.get('manual_policy_file'):
            cfg=dict(cfg,layered_materials=True)
        self.cell = cfg['grid_m']; self.radius = cfg['grid_radius_m']
        self.planner_library = cfg.get('planner_library')
        self.mppi = cfg.get('_mppi')
        self.travel_time_config = cfg.get('_travel_time')
        self.planning_yaw = None
        self.car_center = np.asarray(center[:2], dtype=float).copy()
        self.bounded_goal_frontier = bool(cfg.get('bounded_goal_frontier',False))
        self.precise_goal_region = cfg.get('precise_goal_region', False)
        self.origin = np.asarray(center[:2])-self.radius
        if cfg.get('world_aligned_grid',False):
            self.origin=np.floor(np.asarray(center[:2])/self.cell)*self.cell-self.radius
        self.n = int(np.ceil(2*self.radius/self.cell))
        self.cost = np.full((self.n, self.n), cfg['unknown_cost'], np.float32)
        self.blocked = np.zeros_like(self.cost, bool)
        self.observed_ground = np.zeros_like(self.cost, bool)
        self.hard_counts = np.zeros((24, self.n, self.n), np.uint32)
        self.hard_source_counts = np.zeros((3, self.n, self.n), np.uint32)
        self.stages = {}
        xyz = snapshot['points_world']
        self.has_local_surfaces = True
        if len(xyz) and cfg.get('terrain_anchor_classes'):
            labels = snapshot.get('label')
            if labels is None:
                labels = snapshot['probability'].argmax(1)
            anchors = np.isin(labels, cfg['terrain_anchor_classes'])
            cfg = dict(cfg, _terrain_anchor_xyz=xyz[anchors])
        if len(xyz) and cfg.get('continuous_ramp_ground') and not cfg.get('geometry_only'):
            labels = snapshot.get('label')
            if labels is None:
                labels = snapshot['probability'].argmax(1)
            ground = np.isin(labels, [1,3,15])
            if cfg.get('strict_local_terrain') or cfg.get('ground_anchored_terrain'):
                if 'active_sources' in snapshot:
                    ground &= snapshot['active_sources'][:,0].astype(bool)
                elif cfg.get('strict_local_terrain'):
                    ground[:] = False
            cfg = dict(cfg, _ramp_ground_xyz=xyz[ground])
        if len(xyz) and self._native_grid(snapshot, center, cfg):
            return
        ij = self.indices(xyz[:, :2]); inside = self.inside(ij)
        # Local exports have already applied exactly these bounds. Avoid
        # copying hundreds of thousands of points and 24 probabilities again.
        subset = slice(None) if inside.all() else inside
        xyz, ij = xyz[subset], ij[subset]
        if not len(xyz):
            self.has_local_surfaces = False
            self.cost.fill(np.inf)
            self.clearance = np.zeros_like(self.cost)
            self.stages.update(raw_blocked=self.blocked.copy(), steep=self.blocked.copy(),
                terrain_support=self.observed_ground.copy(), terrain_height=np.full_like(self.cost, np.nan),
                terrain_slope=np.full_like(self.cost, np.nan), ground_cost=self.cost.copy(),
                footprint=self.blocked.copy(), inflated=~np.isfinite(self.cost))
            if cfg.get('material_confirmation',{}).get('enabled',False):
                self.stages['manual_slow']=np.zeros_like(self.cost,bool)
            return
        ground_center=np.asarray(center).copy()
        if cfg.get('world_aligned_grid',False):ground_center[:2]=0.
        if 'point_cost' in snapshot:
            label=snapshot['label'][subset]
            point_cost=snapshot['point_cost'][subset]
        else:
            probs=snapshot['probability'][subset]
            label=probs.argmax(1)
            point_cost=probs@np.asarray(cfg['class_cost'],float)
        if cfg.get('geometry_only'):
            point_cost = np.zeros(len(xyz), dtype=np.float32)
        flexible = np.isin(label, cfg['flexible_classes'])
        if cfg.get('traversability_rule', 'legacy') in ['terrain_v2', 'contact_v3', 'design_v4']:
            from .navigation_terrain import terrain_obstacles
            fit_xyz=xyz
            if cfg.get('ground_anchored_terrain') and 'active_sources' in snapshot:
                local=snapshot['active_sources'][subset,0].astype(bool)
                if local.any() or cfg.get('strict_local_terrain'):fit_xyz=xyz[local]
            elif cfg.get('strict_local_terrain'):
                fit_xyz=np.empty((0,3))
            groups=None;surface_ids=None
            if cfg.get('material_confirmation',{}).get('enabled',False):
                from .navigation_materials import navigation_probability_groups,ground_surface_review_enabled
                if 'probability_groups' in snapshot:groups=snapshot['probability_groups'][subset]
                elif 'probability' in snapshot:
                    groups=navigation_probability_groups(snapshot['probability'][subset],cfg.get('terrain_local_classes'),
                        include_ground_surface=ground_surface_review_enabled(cfg))
                else:raise ValueError('Material confirmation requires full snapshot probabilities or compact groups')
                if 'evidence_ids' in snapshot:surface_ids=snapshot['evidence_ids'][subset,:2]
            hag, supported, low, hard, self.stages = terrain_obstacles(
                xyz,ij,self,label,cfg,fit_xyz,probability_groups=groups,surface_ids=surface_ids)
        else:
            hag, supported = lower_surface(xyz-ground_center, workers=cfg.get('surface_workers', 1))
            low = supported & (hag >= -.35) & (hag <= .3)
            hard = supported & (hag > cfg['step_m']) & (hag < cfg['car_height_m']) & ~flexible
        sums = np.zeros_like(self.cost); counts = np.zeros_like(self.cost)
        # These are declared navigation costs, not learned traversability truth.
        np.add.at(sums, (ij[low, 0], ij[low, 1]), point_cost[low])
        np.add.at(counts, (ij[low, 0], ij[low, 1]), 1)
        self.cost[counts > 0] = 1+sums[counts > 0]/counts[counts > 0]
        self.observed_ground = counts > 0
        if cfg.get('ground_support_radius_m') and low.any():
            gridxy=self.origin+(np.indices(self.cost.shape).transpose(1,2,0)+.5)*self.cell
            distance,nearest=cKDTree(xyz[low,:2]).query(gridxy.reshape(-1,2),workers=cfg.get('surface_workers',1))
            interpolated=(distance.reshape(self.cost.shape)<=cfg['ground_support_radius_m']) & ~self.observed_ground
            if self.stages:interpolated &= self.stages['terrain_support']
            self.cost[interpolated]=1+point_cost[low][nearest].reshape(self.cost.shape)[interpolated]
            self.stages['interpolated_ground']=interpolated
        self.blocked[ij[hard, 0], ij[hard, 1]] = True
        np.add.at(self.hard_counts, (label[hard], ij[hard, 0], ij[hard, 1]), 1)
        if 'active_sources' in snapshot:
            active = snapshot['active_sources'][subset]
            source = np.where(active[:, 0] & active[:, 1], 2, np.where(active[:, 1], 1, 0))
            np.add.at(self.hard_source_counts, (source[hard], ij[hard, 0], ij[hard, 1]), 1)
        if self.stages:
            self.cost += np.nan_to_num(self.stages['terrain_slope'], nan=0.)*2
            uncertain = self.stages['uncertain_obstacle']
            self.cost[uncertain] = np.maximum(self.cost[uncertain], cfg.get('uncertain_obstacle_cost', 6.))
            if 'manual_slow' in self.stages:
                slow=self.stages['manual_slow']
                self.cost[slow]=np.maximum(self.cost[slow],cfg.get('uncertain_obstacle_cost',6.))
            self.blocked |= self.stages['steep']
        if 'ramp_supported' in self.stages:
            from .ramp_surface import classify_ramp_edges
            classify_ramp_edges(self,snapshot,self.stages['ramp_supported'],cfg)
        if cfg.get('body_obstacle_geometry'):
            self._body_obstacle_geometry(snapshot,cfg)
        else:
            self._classify_debris(snapshot,cfg)
        self.stages.update(ground_cost=self.cost.copy(), raw_blocked=self.blocked.copy())
        # Retain the existing start-footprint convention for a controlled
        # comparison. It is reported separately, never called observed free.
        gridxy = self.origin+(np.indices(self.cost.shape).transpose(1, 2, 0)+.5)*self.cell
        footprint = np.linalg.norm(gridxy-np.asarray(center[:2]), axis=2) < cfg['car_radius_m']
        self.blocked[footprint] = False
        if cfg.get('subcell_obstacle_clearance'):
            from .subcell_clearance import set_contacts, measured_clearance
            self.contact_xyz, self.contact_labels, self.contact_heights = xyz[hard], label[hard], hag[hard]
            set_contacts(self, self.contact_xyz[:, :2])
            self.stages['footprint'] = footprint
            self.clearance = measured_clearance(self, center, cfg)
        elif cfg.get('native_obstacle_clearance',False):
            obstacle_xy=xyz[hard,:2]
            # Preserve the separately reported existing start-footprint rule.
            obstacle_xy=obstacle_xy[np.linalg.norm(obstacle_xy-np.asarray(center[:2]),axis=1)>=cfg['car_radius_m']]
            if self.stages:
                obstacle_xy=np.vstack([obstacle_xy,gridxy[self.stages['steep'] & ~footprint]])
            if len(obstacle_xy):
                self.clearance=cKDTree(obstacle_xy).query(gridxy.reshape(-1,2),workers=cfg.get('surface_workers',1))[0].reshape(self.cost.shape)
                # A cost cell represents its entire square, not just its centre.
                self.clearance=np.maximum(0.,self.clearance-self.cell/math.sqrt(2))
            else:self.clearance=np.full_like(self.cost,np.inf)
        else:
            self.clearance = distance_transform_edt(~self.blocked)*self.cell
        inflation = cfg.get('obstacle_inflation_m', cfg['car_radius_m'])
        self.cost += np.maximum(0, cfg.get('obstacle_soft_margin_m', 1.2)-self.clearance)*2
        self.cost[self.blocked | (self.clearance < inflation)] = np.inf
        if cfg.get('geometry_only') and cfg.get('geometry_unknown_guard',True):
            # Small interpolation between measured low returns, never over an
            # unsupported plane or a completely unseen area.
            nearby = distance_transform_edt(~self.observed_ground)*self.cell <= cfg.get('geometry_support_gap_m', .5)
            unsupported = ~nearby | ~self.stages['terrain_support']
            self.cost[unsupported] = np.inf
            self.stages['geometry_unobserved'] = unsupported
        self._observed_ground_policy(cfg)
        self.cost[footprint] = 1.
        self._remembered_contacts(cfg,gridxy)
        self.stages.update(footprint=footprint, inflated=~np.isfinite(self.cost))
        if cfg.get('retain_point_evidence', False):
            self.point_evidence = dict(xyz=xyz, ij=ij, hag=hag, supported=supported,
                                       low=low, hard=hard, label=label)

    def _native_grid(self, snapshot, center, cfg):
        # The explicit v2 native ABI accelerates only the supported terrain
        # path. Reference configurations and optional point-level rules retain
        # the original implementation below.
        if cfg.get('geometry_only') or cfg.get('binary_traversability') or cfg.get('manual_policy_file') or cfg.get('layered_materials'): return False
        if cfg.get('subcell_obstacle_clearance') and cfg.get('traversability_rule') != 'design_v4':
            return False
        path = cfg.get('terrain_library')
        if not path or cfg.get('traversability_rule') not in ['terrain_v2', 'contact_v3', 'design_v4']:
            return False
        if 'point_cost' not in snapshot or any(cfg.get(k) for k in [
                'ground_support_radius_m', 'obstacle_support_cell_m',
                'native_obstacle_clearance', 'retain_point_evidence']):
            return False
        bounds = snapshot.get('navigation_bounds')
        if bounds is None or not np.array_equal(bounds, self.bounds(center, cfg)):
            return False
        from .navigation_terrain_native import aggregate_available, aggregate
        if not aggregate_available(path):
            return False
        from .navigation_terrain import grid_planes
        fit_xyz=snapshot['points_world']
        if cfg.get('ground_anchored_terrain') and 'active_sources' in snapshot:
            local=snapshot['active_sources'][:,0].astype(bool)
            if local.any() or cfg.get('strict_local_terrain'):fit_xyz=fit_xyz[local]
        elif cfg.get('strict_local_terrain'):
            fit_xyz=np.empty((0,3))
        gridxy, planes = grid_planes(fit_xyz, self, cfg)
        sums, counts, candidates, maximum, self.hard_counts, self.hard_source_counts, self.blocked = aggregate(
            path, snapshot['points_world'], snapshot['point_cost'], snapshot['label'],
            snapshot.get('active_sources'), self.origin, self.cell, self.n, planes, cfg)
        self.observed_ground = counts > 0
        self.cost[self.observed_ground] = 1+sums[self.observed_ground]/counts[self.observed_ground]
        shape = self.cost.shape
        self.stages = {f'terrain_{key}': planes[key].reshape(shape) for key in
            ['height', 'slope', 'residual', 'support', 'anchors']}
        if 'ramp_supported' in planes:
            self.stages['ramp_supported']=planes['ramp_supported'].reshape(shape)
        confirmed = (candidates >= cfg.get('obstacle_min_surfaces', 2)) | (maximum >= cfg.get('single_surface_hard_m', .5))
        uncertain = (candidates > 0) & ~confirmed
        steep = self.stages['terrain_support'] & (self.stages['terrain_slope'] > cfg.get('max_terrain_grade', .7))
        self.stages.update(candidate_count=candidates, candidate_max_height=maximum,
                           uncertain_obstacle=uncertain, steep=steep)
        self.cost += np.nan_to_num(self.stages['terrain_slope'], nan=0.)*2
        self.cost[uncertain] = np.maximum(self.cost[uncertain], cfg.get('uncertain_obstacle_cost', 6.))
        self.blocked |= steep
        if 'ramp_supported' in self.stages:
            from .ramp_surface import classify_ramp_edges
            classify_ramp_edges(self,snapshot,self.stages['ramp_supported'],cfg)
        if cfg.get('body_obstacle_geometry'):
            self._body_obstacle_geometry(snapshot,cfg)
        else:
            self._classify_debris(snapshot,cfg)
        self.stages.update(ground_cost=self.cost.copy(), raw_blocked=self.blocked.copy())
        footprint = np.linalg.norm(gridxy-np.asarray(center[:2]), axis=2) < cfg['car_radius_m']
        self.blocked[footprint] = False
        if cfg.get('subcell_obstacle_clearance'):
            from .subcell_clearance import native_contacts, set_contacts, measured_clearance
            self.contact_xyz, self.contact_labels, self.contact_heights = native_contacts(self,snapshot,planes,cfg)
            set_contacts(self, self.contact_xyz[:,:2])
            self.stages['footprint'] = footprint
            self.clearance = measured_clearance(self, center, cfg)
        else:
            self.clearance = distance_transform_edt(~self.blocked)*self.cell
        self.cost += np.maximum(0, cfg.get('obstacle_soft_margin_m', 1.2)-self.clearance)*2
        self.cost[self.blocked | (self.clearance < cfg.get('obstacle_inflation_m', cfg['car_radius_m']))] = np.inf
        self._observed_ground_policy(cfg)
        self.cost[footprint] = 1.
        self._remembered_contacts(cfg,gridxy)
        self.stages.update(footprint=footprint, inflated=~np.isfinite(self.cost))
        return True

    def _remembered_contacts(self, cfg, centers):
        prior = cfg.get('remembered_contacts')
        if not prior:
            return
        banned = np.zeros(self.cost.shape,bool)
        radius = prior['avoid_radius_m']
        for xy in prior['xy']:
            delta = centers-xy
            distance = np.hypot(delta[:,:,0],delta[:,:,1])
            banned |= distance < radius
            self.cost += 3*np.maximum(0.,radius+prior['caution_margin_m']-distance)
        self.cost[banned] = np.inf
        self.stages['remembered_contact'] = banned

    def _body_obstacle_geometry(self, snapshot, cfg):
        """Resolve visually thin clutter separately from thick body-height returns."""
        from scipy.ndimage import maximum_filter, convolve
        policy = cfg['body_obstacle_geometry']
        if 'terrain_height' not in self.stages:
            return
        points = snapshot['points_world']
        indices = self.indices(points[:,:2])
        valid = self.inside(indices)
        indices = indices[valid]
        pos = tuple(indices.T)
        labels = snapshot.get('label')
        if labels is None:
            labels = snapshot['probability'].argmax(axis=1)
        labels = labels[valid]
        h = -points[valid,2]-self.stages['terrain_height'][pos]
        contact = (h > .11) & (h < cfg['car_height_m']) & self.stages['terrain_support'][pos]
        # Cross-sections use measured returns from the car-height band. Bare
        # ground and foliage outside the chassis do not add thickness.
        lower = np.full(self.cost.shape,np.inf,dtype=np.float32)
        upper = np.zeros(self.cost.shape,dtype=np.float32)
        rigid = contact & ~np.isin(labels,[1,2,6,8,15,18,21,23])
        where = tuple(indices[rigid].T)
        np.minimum.at(lower,where,h[rigid])
        np.maximum.at(upper,where,h[rigid])
        bins = np.zeros(self.cost.shape,np.uint16)
        np.bitwise_or.at(bins,where,(1<<np.floor(h[rigid]/.12).astype(np.uint16)))
        # Lookup avoids a dependency on a specific NumPy bit-count version.
        band_count = np.unpackbits(bins.view(np.uint8).reshape(*bins.shape,2),axis=-1).sum(axis=-1)
        trunk = np.zeros(self.cost.shape,bool)
        tree = contact & (labels==5) & (h>.32)
        trunk[tuple(indices[tree].T)] = True
        tall = upper >= policy['core_top_m']
        section = (upper-lower >= policy['section_m']) & (band_count>=3)
        raised = upper>.28
        context = convolve(raised.astype(np.uint8),np.ones((3,3),np.uint8),mode='constant')
        core = (section & tall & (context>=3)) | (trunk & (band_count>=2))
        # Keep squat solid objects if adjacent columns also contain raised
        # surfaces. A single plane on top of a rock can have low vertical span.
        core |= (upper>=policy['solid_top_m']) & (context>=6) & (self.hard_counts[4]>=2)
        cluster = policy.get('dense_sections')
        if cluster:
            counts = self.stages['candidate_count']
            elevation = self.stages['candidate_max_height']
            # A rigid canopy edge can look vertically thick in a single
            # column. Keep the connected, repeatedly sampled body-height core
            # hard, and charge low-speed caution for the surrounding returns.
            dense = (counts >= cluster['min_returns']) & (elevation >= cluster['min_height_m'])
            neighborhood = convolve(dense.astype(np.uint8), np.ones((3,3),np.uint8), mode='constant')
            supported_core = (neighborhood >= cluster['min_neighbors']) & (section | dense)
            trunk_core = trunk & (band_count >= 3)
            rock_core = ((self.hard_counts[4] >= cluster['rock_returns']) &
                         (upper >= .32) & (band_count >= 2))
            core = supported_core | trunk_core | rock_core
        core |= self.stages['steep']
        original = self.blocked.copy()
        caution = (original | raised) & ~core
        self.blocked = core
        slow = maximum_filter(caution,size=3)
        self.cost[slow] = np.maximum(self.cost[slow],policy['caution_cost'])
        self.stages.update(manual_slow=slow,thin_debris_caution=caution,
                           body_core_added=core & ~original,body_core_removed=original & ~core)

    def _classify_debris(self, snapshot, cfg):
        if cfg.get('low_vegetation'):
            self._low_vegetation(snapshot, cfg)
        policy = cfg.get('debris_geometry')
        if not policy or 'candidate_max_height' not in self.stages:
            return
        from scipy.ndimage import maximum_filter
        height = self.stages['candidate_max_height']
        supported = self.stages['terrain_support']
        steep = self.stages['steep']
        # Locally project the measured surface thickness. A narrow twig next to
        # bare soil and the attached solid body of a log have different support.
        hard = self.hard_counts
        eligible = policy.get('eligible_classes')
        woody_classes = eligible or [3,7,12]
        woody_count = hard[woody_classes].sum(axis=0)
        woody = woody_count > 0
        protected = (hard.sum(axis=0)>woody_count) if eligible else np.any(hard[[4,5,14,20,22]]>0,axis=0)
        xy = snapshot['points_world']
        ij = self.indices(xy[:,:2])
        valid = self.inside(ij)
        ij = ij[valid]
        pos = tuple(ij.T)
        above = -xy[valid,2]-self.stages['terrain_height'][pos]
        classes = snapshot.get('label')
        if classes is None:
            classes = snapshot['probability'].argmax(axis=1)
        woody_point = np.isin(classes[valid], woody_classes) & (above>(0. if eligible else .10)) & (above<cfg['car_height_m'])
        low = np.full(height.shape,np.inf,dtype=np.float32)
        np.minimum.at(low,tuple(ij[woody_point].T),above[woody_point])
        thickness = height-low
        # Broad clusters and the vicinity of raised rigid cores keep their
        # obstacle clearance even if their edge returns are sparse.
        if eligible:
            low_or_thin = np.isfinite(low) & (height <= policy['thin_top_m']) & (thickness <= policy['thin_section_m'])
            core = protected | steep | (self.blocked & ~low_or_thin)
        else:
            wheel = policy['wheel_height_m']
            low_or_thin = (height<=wheel) | ((thickness<=policy['thin_section_m']) & (height<=policy['thin_top_m']))
            core = protected | (self.blocked & (height>wheel) & (thickness>policy['thin_section_m']))
        beside_core = maximum_filter(core,size=3)
        nearby_ground = distance_transform_edt(~self.observed_ground)*self.cell <= .4
        slender = (distance_transform_edt(self.blocked)*self.cell <= self.cell+.001)
        caution = self.blocked & woody & supported & nearby_ground & slender & low_or_thin & ~beside_core & ~steep
        self.blocked[caution] = False
        slow = maximum_filter(caution,size=3)
        self.cost[slow] = np.maximum(self.cost[slow],policy['caution_cost'])
        self.stages['manual_slow'] = self.stages.get('manual_slow',False) | slow
        self.stages['thin_debris_caution'] = caution

    def _low_vegetation(self, snapshot, cfg):
        """Resolve mixed low plant returns before applying the chassis clearance."""
        from scipy.ndimage import maximum_filter
        rule = cfg['low_vegetation']
        xyz = snapshot['points_world']
        ij = self.indices(xyz[:, :2])
        valid = self.inside(ij)
        xy = tuple(ij[valid].T)
        labels = snapshot.get('label')
        if labels is None:
            labels = snapshot['probability'].argmax(axis=1)
        labels = labels[valid]
        hag = -xyz[valid, 2] - self.stages['terrain_height'][xy]
        supported = self.stages['terrain_support'][xy]
        soil = np.zeros_like(self.blocked)
        on_soil = supported & (np.abs(hag) <= .10) & np.isin(labels, [1, 3, 15, 21])
        soil[tuple(index[on_soil] for index in xy)] = True
        plant = np.zeros_like(self.blocked)
        soft = supported & (hag > .04) & (hag <= rule['thin_top_m']) & np.isin(labels, [2, 8, 16, 17, 18])
        plant[tuple(index[soft] for index in xy)] = True

        # Keep rock, trunk, fence and other non-plant hard returns in mixed cells.
        eligible = [1, 3, 6, 7, 12, 21, 23]
        mixed = self.hard_counts[eligible].sum(axis=0)
        protected = (self.hard_counts.sum(axis=0) > mixed) | self.stages['steep']
        top = self.stages['candidate_max_height']
        bottom = np.full(self.cost.shape, np.inf, np.float32)
        woody = supported & (hag > cfg['rigid_contact_height_m']) & np.isin(labels, eligible)
        np.minimum.at(bottom, tuple(index[woody] for index in xy), hag[woody])
        thin = np.isfinite(bottom) & (top - bottom <= rule['thin_section_m'])
        narrow = distance_transform_edt(self.blocked) * self.cell <= self.cell + 1e-6
        vegetation = maximum_filter(plant, size=3)
        soil_near = maximum_filter(soil, size=3)
        low = (top <= rule['wheel_diameter_m']) & (thin | vegetation)
        twig = (top < rule['thin_top_m']) & thin & vegetation
        core = protected | (self.blocked & (mixed > 0) & ~(low | twig))
        caution = (self.blocked & (mixed > 0) & self.stages['terrain_support'] & soil_near
                   & narrow & (low | twig) & ~maximum_filter(core, size=3))
        if rule.get('leaf_and_stem'):
            # Leaf returns may cover a large area without touching the body.
            # A mixed column still has to account for every hard material.
            leaf = self.hard_counts[[6, 23]].sum(axis=0)
            leaf_only = (leaf > 0) & (leaf == mixed)
            plant_or_wood = self.hard_counts[[7, 12]].sum(axis=0) > 0
            # Protect a solid section of wood and the base of a standing shrub.
            basal = np.zeros_like(self.blocked)
            stem = woody & np.isin(labels, [7, 12]) & (hag <= rule['wheel_diameter_m'])
            basal[tuple(index[stem] for index in xy)] = True
            thick = np.isfinite(bottom) & (top-bottom >= rule['stem_section_m'])
            substantial = plant_or_wood & thick & (top >= rule['wheel_diameter_m'])
            root = basal & substantial
            short_section = thin & (top <= rule['wheel_diameter_m'])
            supported_leaf = (leaf_only | (vegetation & plant_or_wood & (short_section |
                              (~maximum_filter(basal, size=3) & ~thick & (top < rule['thin_top_m'])))))
            caution |= (self.blocked & soil_near & self.stages['terrain_support'] & supported_leaf
                        & ~maximum_filter(protected | root, size=3))
            cross = rule.get('other_view_ground')
            if cross:
                wood = self.hard_counts[7] > 0
                brush = (self.hard_counts[[6,12,23]].sum(axis=0)>0) | (vegetation & (mixed>0))
                thin_wood = thin & (top < cross['wood_top_m'])
                self.stages['plant_review_candidate'] = (self.blocked & soil_near & self.stages['terrain_support']
                    & ~protected & ~root & (top < cross['plant_top_m']) & (brush | wood) & (~wood | thin_wood))
        sections = rule.get('woody_sections')
        if sections:
            from .vegetation_clearance import woody_evidence
            remaining = self.blocked & ~caution
            source_labels = snapshot.get('label')
            if source_labels is None:
                source_labels = snapshot['probability'].argmax(axis=1)
            proposed, confirmed, clear = woody_evidence(
                xyz, source_labels, self.origin, self.cell, self.stages['terrain_height'],
                self.stages['steep'], remaining, self.hard_counts, sections)
            self.stages.update(section_candidate=proposed, section_confirmed=confirmed, section_clear=clear)
        self.blocked[caution] = False
        self.hard_counts[:, caution] = 0
        self.hard_source_counts[:, caution] = 0
        self.stages['low_vegetation_caution'] = caution
        self.stages['manual_slow'] = self.stages.get('manual_slow', False) | caution
        self.cost[caution] = np.maximum(self.cost[caution], rule['caution_cost'])

    def _observed_ground_policy(self,cfg):
        if not cfg.get('require_observed_ground',False):return
        nearby=distance_transform_edt(~self.observed_ground)*self.cell<=cfg.get('observed_ground_gap_m',.5)
        supported=self.stages.get('terrain_support',np.zeros_like(nearby))
        unknown=~(nearby&supported)
        self.cost[unknown]=np.inf
        self.stages['unobserved_forbidden']=unknown

    def supported_frontier(self, start, goal, tolerance=1.):
        """A reachable observed subgoal during image failure; never unlock cells."""
        from scipy.ndimage import label
        components,_=label(np.isfinite(self.cost))  # 4-connected, no corner cut
        ij=self.indices(np.asarray(start[:2]))
        if not self.inside(ij):return np.empty((0,2))
        component=components[tuple(ij)]
        if not component:return np.empty((0,2))
        cells=np.argwhere((components==component) & ~self.stages['footprint'])
        if not len(cells):return np.empty((0,2))
        xy=self.origin+(cells+.5)*self.cell
        distance=np.linalg.norm(xy-np.asarray(goal[:2]),axis=1)
        selected=int(np.argmin(distance))
        if np.linalg.norm(np.asarray(start[:2])-goal[:2])-distance[selected]<.75:return np.empty((0,2))
        path=self.path(start,xy[selected],0.)
        self.path_diagnostics.update(geometry_frontier=True,subgoal=xy[selected].tolist(),final_goal_reached=False)
        return path

    def indices(self, xy):
        return np.floor((np.asarray(xy)-self.origin)/self.cell).astype(int)

    def inside(self, ij):
        return (ij >= 0).all(axis=-1) & (ij < self.n).all(axis=-1)

    def query(self, xy):
        ij = self.indices(xy); inside = self.inside(ij)
        result = np.full(ij.shape[:-1], np.inf)
        result[inside] = self.cost[ij[inside, 0], ij[inside, 1]]
        if hasattr(self, 'contact_tree'):
            from .subcell_clearance import unsafe_positions
            if self.point_cost_owner is self.cost:
                cells = tuple(ij[inside].T)
                restore = self.point_inflation_only[cells]
                if restore.any():
                    local = result[inside]
                    local[restore] = self.stages['ground_cost'][cells][restore] + self.point_boundary_penalty
                    result[inside] = local
            check = inside & np.isfinite(result)
            if check.any():
                values = result[check]
                values[unsafe_positions(self, np.asarray(xy)[check])] = np.inf
                result[check] = values
        return result

    def path(self, start, goal, tolerance=0.):
        if not self.has_local_surfaces:
            self.path_diagnostics = dict(target_cells=0, exact_goal_free=False, reachable=False,
                                         route_reason='no_local_surfaces')
            if getattr(self, 'mppi', None) is not None:
                self.path_diagnostics.update(planner='mppi', mppi_reason='no_local_surfaces')
            return np.empty((0, 2))
        s = tuple(self.indices(np.asarray(start[:2]))); g = tuple(self.indices(np.asarray(goal[:2])))
        if self.bounded_goal_frontier and not self.inside(np.asarray(g)):
            path=self.supported_frontier(start,goal,tolerance)
            self.path_diagnostics=dict(getattr(self,'path_diagnostics',{}),
                mission_goal_outside_local_grid=True,mission_goal=np.asarray(goal[:2]).tolist(),
                local_frontier_path=True,final_goal_reached=False,reachable=bool(len(path)))
            return path
        centers=self.origin+(np.indices(self.cost.shape).transpose(1,2,0)+.5)*self.cell
        distance=np.linalg.norm(centers-np.asarray(goal[:2]),axis=2)
        # A start cell centre can be inside tolerance while the actual vehicle
        # is still outside. Require the complete final cell to fit the circle.
        targets=(distance<=max(tolerance-self.cell*.71,self.cell*.71)) & np.isfinite(self.cost)
        if self.precise_goal_region and tolerance > 0:
            # Use the part of each finite square that actually lies inside the
            # arrival circle. Guidance gets an interior endpoint, and only the
            # measured vehicle position can complete the mission goal.
            delta = np.maximum(np.abs(centers-np.asarray(goal[:2]))-self.cell*.48, 0.)
            targets = (np.linalg.norm(delta,axis=2) <= tolerance-.025) & np.isfinite(self.cost)
        self.path_diagnostics=dict(target_cells=int(targets.sum()),exact_goal_free=bool(self.inside(np.asarray(g)) and np.isfinite(self.cost[g])),reachable=False)
        if not self.inside(np.asarray(s)) or not targets.any():
            if getattr(self, 'mppi', None) is not None:
                self.path_diagnostics.update(planner='mppi', mppi_reason='invalid_start_or_empty_target')
            return np.empty((0, 2))
        if getattr(self, 'mppi', None) is not None:
            from .mppi import plan
            return plan(self, start, goal, targets, self.planning_yaw, self.mppi)
        if self.planner_library:
            from .navigation_batch import ground_path
            path,expanded=ground_path(self.planner_library,self.cost,targets,s,g)
            self.path_diagnostics.update(reachable=bool(len(path)),expanded=expanded)
            base = self._endpoint(self.origin+(path+.5)*self.cell, goal, tolerance)
            if self.travel_time_config:
                from .travel_time import choose_path
                return choose_path(self,start,goal,tolerance,targets,base)
            return base
        heap = [(0., s)]; costs = {s: 0.}; parents = {}
        while heap:
            _, a = heapq.heappop(heap)
            if targets[a]:
                self.path_diagnostics['reachable']=True
                path = [a]
                while path[-1] != s: path.append(parents[path[-1]])
                base = self._endpoint(self.origin+(np.asarray(path[::-1])+.5)*self.cell, goal, tolerance)
                if self.travel_time_config:
                    from .travel_time import choose_path
                    return choose_path(self,start,goal,tolerance,targets,base)
                return base
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
                b = (a[0]+dx, a[1]+dy)
                if not (0 <= b[0] < self.n and 0 <= b[1] < self.n) or not np.isfinite(self.cost[b]): continue
                if dx and dy and (not np.isfinite(self.cost[a[0]+dx, a[1]]) or not np.isfinite(self.cost[a[0], a[1]+dy])): continue
                v = costs[a]+math.hypot(dx, dy)*float(self.cost[b])
                if v < costs.get(b, np.inf):
                    costs[b] = v; parents[b] = a
                    heapq.heappush(heap, (v+math.hypot(b[0]-g[0], b[1]-g[1]), b))
        return np.empty((0, 2))


    def _endpoint(self, path, goal, tolerance):
        if self.precise_goal_region and tolerance > 0 and len(path):
            endpoint = path[-1]+np.clip(np.asarray(goal[:2])-path[-1],-self.cell*.48,self.cell*.48)
            if np.linalg.norm(endpoint-path[-1]) > 1e-6:
                path = np.vstack([path,endpoint])
        return path


def segment_clear(grid,a,b):
    length=float(np.linalg.norm(np.asarray(b)-a))
    xy=np.asarray(a)+(np.asarray(b)-a)*np.linspace(0,1,max(2,int(math.ceil(length/(grid.cell*.25)))+1))[:,None]
    return bool(np.isfinite(grid.query(xy)).all())


class GoalObservation:
    """View a disconnected in-window target from reachable ground and replan."""
    def __init__(self, config):
        self.config = config
        self.goal = self.waypoint = None
        self.visited = []
        self.best_distance = np.inf
        self.last_progress = 0.

    def plan(self, grid, start, goal, direct):
        from scipy.ndimage import label
        start, goal = np.asarray(start[:2]), np.asarray(goal[:2])
        if self.goal is None or not np.array_equal(self.goal, goal):
            self.goal, self.waypoint, self.visited = goal.copy(), None, []
        if len(direct) or not grid.inside(grid.indices(goal)):
            return direct
        now = time.monotonic()
        direct_diag = dict(grid.path_diagnostics)
        if self.waypoint is not None:
            dist = np.linalg.norm(start-self.waypoint)
            if dist < self.best_distance-.25:
                self.best_distance, self.last_progress = dist, now
            if dist > .55 and now-self.last_progress < self.config.get('stall_s',8.):
                path = grid.path(start,self.waypoint,0.)
                if len(path):
                    grid.path_diagnostics.update(mission_goal_reachable=False, observation_waypoint=self.waypoint.tolist())
                    return path
            self.visited = (self.visited + [self.waypoint])[-8:]
            self.waypoint = None
        ij = grid.indices(start)
        if not grid.inside(ij) or not np.isfinite(grid.cost[tuple(ij)]):
            return direct
        components,_ = label(np.isfinite(grid.cost))
        # All candidates share the vehicle's four-connected component.
        # Replanning uses ordinary A* with its full diagonal corner checks.
        cells = np.argwhere((components == components[tuple(ij)]) &
                            (grid.clearance >= self.config.get('clearance_m',.65)))
        if not len(cells):
            return direct
        xy = grid.origin+(cells+.5)*grid.cell
        goal_distance = np.linalg.norm(xy-goal,axis=1)
        travel = np.linalg.norm(xy-start,axis=1)
        cost = goal_distance+.13*travel + .12*grid.cost[tuple(cells.T)]
        for visited in self.visited:
            cost += np.maximum(0.,3.-np.linalg.norm(xy-visited,axis=1))*2.
        cost[(travel<1.) | (goal_distance>min(goal_distance.min()+5.,grid.radius))] = np.inf
        if not np.isfinite(cost).any():
            grid.path_diagnostics=direct_diag
            return direct
        i = int(cost.argmin())
        self.waypoint = xy[i].copy()
        self.best_distance, self.last_progress = travel[i], now
        path = grid.path(start,self.waypoint,0.)
        grid.path_diagnostics.update(mission_goal_reachable=False, observation_waypoint=self.waypoint.tolist(),
                                     disconnected_target_cells=direct_diag.get('target_cells',0))
        return path


class GroundRoute:
    """Retain a safe near-optimal path suffix to suppress side-switch chatter."""
    def __init__(self,relative_slack=.15, config=None):
        self.path=np.empty((0,2));self.goal=None;self.relative_slack=relative_slack
        self.config = config or {}
        self.observe = GoalObservation(self.config['goal_observation']) if self.config.get('goal_observation') else None

    def plan(self,grid,start,goal,tolerance):
        fresh=grid.path(start,goal,tolerance)
        if not grid.has_local_surfaces:
            self.path = fresh
            return fresh
        if self.observe:
            fresh = self.observe.plan(grid,start,goal,fresh)
        if getattr(grid, 'mppi', None) is not None:
            # A local rollout starts at the measured heading on this publication.
            # Its endpoint can be anywhere along the way to the mission goal.
            grid.path_diagnostics.update(planner='mppi', retained_safe_suffix=False,
                                         route_reason='mppi_replan')
            return fresh
        retained=False;old_cost=None;new_cost=None
        route_reason='new_goal_or_empty_history'
        if len(self.path)>1 and self.goal is not None and np.array_equal(goal,self.goal):
            nearest=int(np.argmin(np.linalg.norm(self.path-np.asarray(start[:2]),axis=1)))
            tail=self.path[nearest:]
            old=np.vstack([start[:2],tail])
            def cost(line):
                if grid.travel_time_config:
                    from .travel_time import path_score
                    return path_score(grid,line,grid.planning_yaw)
                if len(line)<2:return 0.
                total=0.
                for a,b in zip(line[:-1],line[1:]):
                    if not segment_clear(grid,a,b):return np.inf
                    length=np.linalg.norm(b-a)
                    total+=length*float(grid.query(((a+b)/2)[None])[0])
                return total
            old_cost=cost(old);new_cost=cost(np.vstack([start[:2],fresh])) if len(fresh) else np.inf
            slack = self.config.get('relative_slack', self.relative_slack)
            absolute = self.config.get('absolute_slack_m', 0.)
            if grid.travel_time_config:
                absolute = self.config.get('absolute_slack_s', 0.)
                slack = self.config.get('time_relative_slack', .04)
            viable = np.linalg.norm(old[-1]-goal)<=tolerance and np.isfinite(old_cost)
            route_reason='old_path_blocked' if not np.isfinite(old_cost) else 'fresh_path_cheaper'
            retained = bool(viable and old_cost<=new_cost*(1+slack)+absolute)
            if retained:
                route_reason='safe_suffix_within_slack'
            elif self.config.get('corridor_bias', 0.) and len(tail)>1:
                # Repair a locally blocked suffix with a preference for the
                # same corridor. Hard cells and the unbiased cost bound stay.
                import copy
                biased=copy.copy(grid);biased.cost=grid.cost.copy()
                mask=np.ones_like(grid.blocked,bool);ij=grid.indices(tail);ij=ij[grid.inside(ij)]
                mask[tuple(ij.T)]=False
                penalty=np.minimum(distance_transform_edt(mask)*grid.cell,2.)*self.config['corridor_bias']
                biased.cost+=penalty
                repair=biased.path(start,goal,tolerance)
                repair_cost=cost(np.vstack([start[:2],repair])) if len(repair) else np.inf
                if np.isfinite(repair_cost) and repair_cost<=new_cost*(1+slack)+absolute:
                    fresh=repair;route_reason='safe_corridor_repair'
            if retained:
                # Keep the checked suffix, dropping only consecutive identical points.
                moved = np.any(old[1:] != old[:-1], axis=1)
                fresh = old[np.r_[True, moved]]
        self.path=fresh.copy();self.goal=np.asarray(goal).copy()
        grid.path_diagnostics.update(retained_safe_suffix=retained,
            route_reason=route_reason,
            retained_cost=None if old_cost is None or not np.isfinite(old_cost) else old_cost,
            fresh_cost=None if new_cost is None or not np.isfinite(new_cost) else new_cost)
        return fresh



def observed_footprint(supported, cell, radius):
    """Require ground support under every map-cell centre within the vehicle radius."""
    if radius <= 0 or cell <= 0 or not math.isfinite(radius):
        raise ValueError('Expected a positive vehicle radius and grid resolution')
    padded = np.pad(supported, 1, constant_values=False)
    clearance = distance_transform_edt(padded)[1:-1, 1:-1] * cell
    return clearance > radius


class GroundPathFollower:
    """Geometric tracking of the selected path with a short collision prediction."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.fallback_lookahead = None

    def command(self, position, yaw, path, grid, measured_speed=0., measured_yaw_rate=0., map_age_s=None):
        self.measured_speed=float(measured_speed)
        self.measured_yaw_rate=float(measured_yaw_rate)
        self.map_age_s = map_age_s
        lookahead=self.cfg['lookahead_m']
        adaptive=self.cfg.get('adaptive_lookahead',{})
        if adaptive.get('enabled'):
            lookahead=float(np.clip(adaptive.get('minimum_m',1.2)+abs(measured_speed)*adaptive.get('time_s',1.2),
                adaptive.get('minimum_m',1.2),adaptive.get('maximum_m',4.5)))
        original = self._track(position, yaw, path, grid, lookahead)
        v, w, detail = original
        hold = self.cfg.get('hold_fallback_until_forward', False)
        if hold and (v >= .04 or detail['reason'] == 'no_path'):
            self.fallback_lookahead = None
            return original
        # A blocked long target and a safe short target can request opposite
        # turns. Keep the selected length until the long target can advance.
        # Re-evaluate every candidate against the current path and collision
        # grid; neither a previous target nor a previous command is reused.
        held = hold and self.fallback_lookahead is not None
        blocked = hold and detail['reason'] in ['turn_or_hold', 'no_clear_command']
        rolling = self.cfg.get('rolling_turn_m_s', 0.) > 0
        if rolling and v < .04 and abs(w) >= .05:
            blocked = hold
        if held or blocked or (v < .04 and abs(w) < .05):
            lookaheads = list(self.cfg.get('fallback_lookahead_m', []))
            if held:
                lookaheads = [self.fallback_lookahead] + [
                    x for x in lookaheads if x != self.fallback_lookahead]
            for lookahead in lookaheads:
                alternative = self._track(position, yaw, path, grid, lookahead)
                av, aw, ad = alternative
                if rolling and abs(w) >= .05 and av < .04:
                    continue
                if av >= .04 or abs(aw) >= .05:
                    if hold:
                        self.fallback_lookahead = lookahead
                    return av, aw, dict(ad, fallback_from=detail['reason'],
                                        fallback_held=bool(held),
                                        original_v=v, original_w=w)
        return original

    def _wheel_braking_limits(self, position, yaw, destination, grid, rule, reaction, margin):
        """Limit speed on the straight strip the moving chassis needs before it can turn."""
        from .ground_speed import speed_for_distance
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        left = np.array([-forward[1], forward[0]])
        step = grid.cell / 2
        distances = np.arange(rule['self_clearance_m'], rule['lookahead_m'] + step, step)
        offsets = np.array([-rule['wheel_half_track_m'], 0., rule['wheel_half_track_m']])
        centres = position[:2] + distances[:, None] * forward
        ij = grid.indices((centres[:, None, :] + offsets[None, :, None] * left).reshape(-1, 2))
        inside = grid.inside(ij)
        xy = tuple(ij[inside].T)
        observed = getattr(self, '_speed_support_mask', None) if getattr(self, '_speed_support_grid', None) is grid else None
        safe = np.zeros(len(ij), dtype=bool)
        if observed is not None:
            safe[inside] = observed[xy]
            if not rule.get('use_command_sweep_for_hard_clearance'):
                safe[inside] &= np.isfinite(grid.cost[xy])
            grade = grid.stages.get('terrain_slope')
            if grade is not None:
                safe[inside] &= np.isfinite(grade[xy]) & (grade[xy] <= rule['caution_grade'])
        risk = np.flatnonzero(~safe.reshape(len(distances), len(offsets)).all(axis=1))
        clear = distances[risk[0]] - step if len(risk) else rule['lookahead_m']
        brake = self.cfg['braking_acceleration_m_s2']
        # The pre-existing command sweep still rejects every colliding trajectory.
        # Slow turning and short exploratory movements can proceed on a clear arc.
        limits = {'wheel_braking_strip': max(rule['crawl_m_s'], speed_for_distance(clear, brake, reaction, margin))}
        goal_vector = destination[:2] - position[:2]
        if np.dot(goal_vector, forward) < 0:
            limits['detour_away_from_goal'] = rule['retreat_speed_m_s']
        return limits, float(clear)

    def _research_speed_limit(self, position, tail, curvature, grid, requested, yaw=None):
        """Bound research speed by observed stopping corridor and map age."""
        from .ground_speed import speed_for_distance, stopping_distance
        p = self.cfg['speed_envelope']
        brake = self.cfg['braking_acceleration_m_s2']
        age = self.map_age_s
        timing_valid = age is not None and math.isfinite(float(age)) and age >= 0.
        reaction = self.cfg.get('actuation_delay_s', .15) + self.cfg.get('execution_horizon_s', 1.)
        if timing_valid:
            reaction += float(age)
        margin = p.get('stop_margin_m', 1.)
        # Inspect the actual polyline to the local goal. Sparse low returns may
        # bridge only the declared small support gap, with terrain support.
        line = np.vstack([np.asarray(position[:2]), tail])
        segments = np.linalg.norm(np.diff(line, axis=0), axis=1)
        lengths = np.r_[0., np.cumsum(segments)]
        positive = np.r_[True, np.diff(lengths) > 1e-8]
        line, lengths = line[positive], lengths[positive]
        sample_step = max(.05, min(grid.cell*.5, .2))
        samples = np.r_[np.arange(0., lengths[-1], sample_step), lengths[-1]]
        points = np.column_stack([np.interp(samples, lengths, line[:, i]) for i in range(2)])
        finite = np.isfinite(grid.query(points))
        ij = grid.indices(points); inside = grid.inside(ij)
        supported = np.zeros(len(points), bool)
        observed = getattr(grid, 'observed_ground', None)
        if observed is not None and observed.any():
            # Cache only within one immutable grid instance. Arrays are not
            # mutated by this follower, and mapping publishes a fresh grid.
            if getattr(self, '_speed_support_grid', None) is not grid:
                nearby = distance_transform_edt(~observed)*grid.cell <= p.get('support_gap_m', .5)
                terrain = grid.stages.get('terrain_support')
                if terrain is not None:
                    nearby &= terrain
                footprint_radius = p.get('support_footprint_radius_m', 0.)
                if footprint_radius:
                    nearby = observed_footprint(nearby, grid.cell, footprint_radius)
                self._speed_support_grid = grid
                self._speed_support_mask = nearby
            supported[inside] = self._speed_support_mask[ij[inside, 0], ij[inside, 1]]
        # The current footprint has no sensor returns after self-exclusion.
        supported[samples <= p.get('self_footprint_m', .6)] = True
        clear = finite & supported
        bad = np.flatnonzero(~clear)
        available = float(samples[max(0, int(bad[0])-1)]) if len(bad) else float(samples[-1])
        visibility_cap = speed_for_distance(available, brake, reaction, margin)
        crawl = float(p.get('unobserved_speed_m_s', .35))
        # A finite unknown cell keeps the established low-speed exploration
        # policy. It never licenses a high-speed stopping trajectory.
        visibility_cap = max(crawl, visibility_cap) if finite.all() else visibility_cap
        lateral_cap = math.sqrt(p.get('lateral_acceleration_m_s2', 1.)/max(abs(curvature), 1e-8))
        goal_cap = speed_for_distance(float(lengths[-1]), brake, reaction, p.get('goal_stop_margin_m', 0.))
        caps = dict(requested=float(requested), configured=min(5., self.cfg['max_speed_m_s']),
                    observed_corridor=visibility_cap, lateral_acceleration=lateral_cap, goal_braking=goal_cap)
        strip_m = None
        rule = p.get('wheel_braking_strip')
        if rule and yaw is not None:
            wheel_limits, strip_m = self._wheel_braking_limits(position, yaw, tail[-1], grid, rule, reaction, margin)
            caps.update(wheel_limits)
        manual_slow = grid.stages.get('manual_slow')
        if manual_slow is not None and bool(np.asarray(manual_slow, dtype=bool)[ij[inside, 0], ij[inside, 1]].any()):
            caps['material_slow'] = float(p.get('material_slow_speed_m_s', .5))
        if not timing_valid:
            caps['missing_map_age'] = crawl
        elif age > p.get('max_map_age_s', 2.):
            caps['stale_map'] = 0.
        # Prevent a step from standstill to a 5 m/s request; downward changes
        # remain immediate so the actuator applies its footbrake.
        caps['acceleration'] = max(0., self.measured_speed) + self.cfg.get('acceleration_m_s2', 1.)*p.get('control_period_s', .1)
        speed = max(0., min(caps.values()))
        detail = dict(limits_m_s={k:float(v) for k,v in caps.items()},
                      limiting_reason=min(caps, key=caps.get), supported_distance_m=available,
                      map_age_s=float(age) if timing_valid else None,
                      reaction_s=reaction, braking_acceleration_m_s2=brake,
                      requested_stop_distance_m=stopping_distance(requested, brake, reaction, margin),
                      model_status='declared_deceleration_pending_vehicle_acceptance')
        if strip_m is not None:
            detail['wheel_braking_strip_m'] = strip_m
        return speed, detail

    def _motion_clear(self, position, yaw, speed, turn, grid):
        """Check commanded motion and subsequent braking from measured motion.

        Acceleration bounds are explicit model assumptions, not an identified
        chassis guarantee. An unsafe zero command is reported as such.
        """
        c=self.cfg;dt=.05
        v=self.measured_speed;w=self.measured_yaw_rate
        if c.get('speed_envelope', {}).get('enabled'):
            dt = min(dt, grid.cell*.5/max(abs(v), abs(speed), .1))
        xy=np.asarray(position[:2],float).copy();theta=float(yaw);points=[xy.copy()]
        delay=c.get('actuation_delay_s',.15)
        execution=c.get('execution_horizon_s',1.)
        brake=c.get('braking_acceleration_m_s2',.8)
        accel=c.get('acceleration_m_s2',.6)
        duration=delay+execution+max(abs(v),abs(speed))/brake+.2
        for i in range(int(math.ceil(duration/dt))):
            t=i*dt
            if t>=delay:
                target=speed if t<delay+execution else 0.
                rate=accel if abs(target)>abs(v) else brake
                v+=float(np.clip(target-v,-rate*dt,rate*dt))
                desired_w=turn if t<delay+execution else 0.
                w+=float(np.clip(desired_w-w,-dt,dt))
            theta+=w*dt
            xy+=v*np.array([math.cos(theta),math.sin(theta)])*dt
            points.append(xy.copy())
        points=np.asarray(points)
        clear = bool(np.isfinite(grid.query(points)).all())
        envelope = c.get('speed_envelope', {})
        if clear and envelope.get('enabled') and max(abs(self.measured_speed), abs(speed)) > envelope.get('unobserved_speed_m_s', .35):
            ij = grid.indices(points); inside = grid.inside(ij)
            supported = np.zeros(len(points), bool)
            mask = getattr(self, '_speed_support_mask', None)
            if mask is not None and getattr(self, '_speed_support_grid', None) is grid:
                supported[inside] = mask[ij[inside, 0], ij[inside, 1]]
            supported[np.linalg.norm(points-np.asarray(position[:2]), axis=1) <= envelope.get('self_footprint_m', .6)] = True
            clear = bool(supported.all())
        return clear

    def _track(self, position, yaw, path, grid, lookahead):
        c = self.cfg
        if not len(path): return 0., 0., dict(reason='no_path')
        nearest = int(np.argmin(np.linalg.norm(path-position[:2], axis=1)))
        tail = path[nearest:]
        lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(tail, axis=0), axis=1))]
        target_index=min(len(tail)-1,int(np.searchsorted(lengths,lookahead)))
        if c.get('visible_lookahead',False):
            while target_index>0 and not segment_clear(grid,position[:2],tail[target_index]):
                target_index-=1
            if not segment_clear(grid,position[:2],tail[target_index]):
                return 0.,0.,dict(reason='no_clear_command')
        target = tail[target_index]
        delta = target-position[:2]; distance = float(np.linalg.norm(delta))
        heading = math.atan2(math.sin(math.atan2(delta[1],delta[0])-yaw),
                             math.cos(math.atan2(delta[1],delta[0])-yaw))
        curvature = 2*math.sin(heading)/max(distance,.3)
        yaw_limit=c['max_yaw_rate']
        identified=c.get('identified_yaw',{})
        if identified.get('enabled'):
            yaw_limit=min(yaw_limit,identified.get('maximum_rad_s',.6)*
                min(1.,identified.get('steering_speed_product',2.)/max(1.,abs(self.measured_speed))))
        speed = min(.35 if 'camera_degraded' in grid.stages else c['max_speed_m_s'], .8*float(np.linalg.norm(path[-1]-position[:2])),
                    yaw_limit/max(abs(curvature),1e-6))
        speed_detail = {}
        if c.get('speed_envelope', {}).get('enabled'):
            speed, speed_detail = self._research_speed_limit(position, tail, curvature, grid, speed, yaw=yaw)
        pivot = abs(heading) > c.get('pivot_heading_rad',.65)
        if pivot:
            turn = float(np.clip(c.get('pivot_heading_gain',1.)*heading, -yaw_limit, yaw_limit))
            # Move toward a visible forward target only as fast as its forward
            # projection permits. A target behind the axle requires a pivot.
            forward = max(0., math.cos(heading))
            speed = min(speed, c.get('rolling_turn_m_s', 0.) * forward, distance * forward)
        else:
            if c.get('continuous_turning',False):
                speed*=max(.15,math.cos(heading))
            turn = float(np.clip(speed*curvature, -yaw_limit, yaw_limit))
        # The same inflated map constrains the actual outgoing command. Try
        # slower motion before holding position; no obstacle cells are cleared.
        for scale in [1., .5, .25, 0.]:
            v = speed*scale; xy = np.asarray(position[:2]).copy(); theta=yaw
            candidate_turn=turn*scale if c.get('continuous_turning',False) and speed>0. and not pivot else turn
            if c.get('motion_aware',False):
                if self._motion_clear(position,yaw,v,candidate_turn,grid):
                    return float(v),candidate_turn,dict(reason='path_tracking' if scale else 'turn_or_hold',
                        heading_error=heading,target=target.tolist(),speed_scale=scale,lookahead_m=float(lookahead),
                        motion_checked=True,measured_speed_m_s=self.measured_speed,
                        measured_yaw_rate=self.measured_yaw_rate,
                        **({'speed_envelope':speed_detail} if speed_detail else {}))
                continue
            clear = True
            steps=max(10,int(math.ceil(abs(v)*2/max(grid.cell*.5,.05)))) if c.get('adaptive_collision_steps',False) else 10
            dt=2./steps
            for _ in range(steps):
                theta += turn*dt; xy += v*np.array([math.cos(theta),math.sin(theta)])*dt
                if not np.isfinite(grid.query(xy[None])[0]):
                    clear=False;break
            if clear:
                return float(v), turn, dict(reason='path_tracking' if scale else 'turn_or_hold',
                    heading_error=heading, target=target.tolist(), speed_scale=scale, lookahead_m=float(lookahead),
                    **({'speed_envelope':speed_detail} if speed_detail else {}))
        return 0., 0., dict(reason='unsafe_braking_path' if c.get('motion_aware',False) else 'no_clear_command',
                           motion_checked=bool(c.get('motion_aware',False)),
                           measured_speed_m_s=getattr(self,'measured_speed',0.),
                           **({'speed_envelope':speed_detail} if speed_detail else {}))


def aerial_velocity(position, target, obstacle_points, cfg, previous=None, feedforward=None,
                    measured_velocity=None):
    """3-D candidate velocities; a fixed-height soft escort without view planning."""
    position = np.asarray(position); delta = np.asarray(target)-position
    drift = np.zeros(3) if feedforward is None else np.asarray(feedforward)
    desired = np.clip(delta*cfg['gain']+drift, -cfg['max_speed_m_s'], cfg['max_speed_m_s'])
    if np.linalg.norm(desired[:2]) > cfg['max_speed_m_s']:
        desired[:2] *= cfg['max_speed_m_s']/np.linalg.norm(desired[:2])
    desired[2] = np.clip(desired[2], -cfg['max_vertical_m_s'], cfg['max_vertical_m_s'])
    acceleration_step = cfg.get('velocity_step_m_s')
    if acceleration_step is not None and previous is not None:
        change=desired-np.asarray(previous)
        change[:2]*=min(1.,acceleration_step/max(np.linalg.norm(change[:2]),1e-9))
        desired[:2]=np.asarray(previous)[:2]+change[:2]
    angles = np.linspace(0, 2*np.pi, 16, endpoint=False)
    candidates = [np.zeros(3), desired]
    for speed in [.3, .65, cfg['max_speed_m_s']]:
        for angle in angles:
            for z in [desired[2], -.25, 0., .25]:
                candidates.append(np.array([speed*np.cos(angle), speed*np.sin(angle), z]))
    candidates.extend([np.array([0., 0., z]) for z in [-.3, -.15, .15, .3]])
    velocities = np.asarray(candidates)
    motion_aware=cfg.get('motion_aware',False)
    measured=np.zeros(3) if measured_velocity is None else np.asarray(measured_velocity,float)
    if motion_aware:
        # Sample the reachable velocity neighbourhood, not just fixed absolute
        # speeds. The former lattice had holes below 0.3 m/s and while turning.
        dt=cfg.get('control_step_s',.1)
        step=cfg.get('max_acceleration_m_s2',1.)*dt
        center=measured.copy()
        lead=cfg.get('command_velocity_lead_m_s',0.)
        if previous is not None and lead>0:
            difference=np.asarray(previous)[:2]-measured[:2]
            center[:2]+=difference*min(1.,lead/max(np.linalg.norm(difference),1e-9))
        extra=[center,np.zeros(3)]
        for angle in np.linspace(0,2*np.pi,24,endpoint=False):
            for radius in [step*.5,step]:
                extra.append(center+np.array([radius*math.cos(angle),radius*math.sin(angle),0.]))
        velocities=np.vstack([velocities,extra])
    steps=max(12,int(math.ceil(cfg['max_speed_m_s']*cfg['horizon_s']/(cfg['radius_m']*.5)))) if cfg.get('adaptive_collision_steps',False) else 12
    horizon = np.linspace(cfg['horizon_s']/steps if cfg.get('adaptive_collision_steps',False) else .15, cfg['horizon_s'], steps)
    trajectories = position+velocities[:, None]*horizon[None, :, None]
    endpoints=trajectories[:,-1].copy()
    collision_radius=cfg['radius_m']+cfg.get('obstacle_margin_m',0.)
    if motion_aware:
        # Roll out measured motion -> candidate -> complete braking. A zero
        # command is also checked with the same nonzero initial velocity.
        dt=.05; acceleration=cfg.get('max_acceleration_m_s2',1.)
        braking=cfg.get('braking_acceleration_m_s2',acceleration)
        delay=cfg.get('actuation_delay_s',.15)
        reachable=(np.linalg.norm(velocities[:,:2]-center[:2],axis=1)<=step+1e-6)
        reachable &= np.linalg.norm(velocities[:,:2],axis=1)<=cfg['max_speed_m_s']+1e-6
        reachable &= np.abs(velocities[:,2])<=cfg['max_vertical_m_s']+1e-6
        # Vertical commands also need braking time (e.g. takeoff settling at
        # zero horizontal speed). Bound the complete 3-D candidate velocity.
        reachable_speed=max(float(np.linalg.norm(measured)),float(np.linalg.norm(velocities[reachable],axis=1).max(initial=0.)))
        total=cfg['horizon_s']+reachable_speed/braking+delay
        xyz=np.broadcast_to(position,(len(velocities),3)).copy()
        speed=np.broadcast_to(measured,xyz.shape).copy();traces=[xyz.copy()]
        for k in range(int(math.ceil(total/dt))):
            t=k*dt
            commanded=np.broadcast_to(measured,xyz.shape) if t<delay else (velocities if t<cfg['horizon_s'] else np.zeros_like(velocities))
            change=commanded-speed
            norm=np.linalg.norm(change,axis=1)
            limit=(acceleration if t<cfg['horizon_s'] else braking)*dt
            speed+=change*np.minimum(1.,limit/np.maximum(norm,1e-12))[:,None]
            xyz+=speed*dt;traces.append(xyz.copy())
            if t<cfg['horizon_s']:endpoints=xyz.copy()
        trajectories=np.stack(traces,axis=1)
        # Inflate by half a sample's travel to cover gaps between sampled poses.
        collision_radius+=.5*dt*reachable_speed
    obstacles = np.asarray(obstacle_points)
    if not len(obstacles): return np.zeros(3), dict(reason='no_lidar', feasible=0)
    # Raw LiDAR near the sensor can include the vehicle itself.
    if not motion_aware:
        obstacles = obstacles[np.linalg.norm(obstacles-position, axis=1) > .3]
    # In the motion-aware controller, no near-body return is silently removed:
    # a nearby leaf is not a certified self-return.
    tree = cKDTree(obstacles)
    if cfg.get('free_3d') and np.linalg.norm(delta)<.1:
        from .free_flight import clearance_escape_velocity
        recovery=clearance_escape_velocity(position,tree,cfg,measured)
        if recovery is not None:return recovery
    feasible = np.ones(len(velocities), bool)
    if 'launch_floor_limit_z' in cfg:
        feasible &= trajectories[:,:,2].max(axis=1)<=cfg['launch_floor_limit_z']
    if motion_aware:
        step=cfg.get('max_acceleration_m_s2',1.)*cfg.get('control_step_s',.1)
        feasible &= np.linalg.norm(velocities[:,:2]-center[:2],axis=1)<=step+1e-6
        feasible &= np.linalg.norm(velocities[:,:2],axis=1)<=cfg['max_speed_m_s']+1e-6
        feasible &= np.abs(velocities[:,2])<=cfg['max_vertical_m_s']+1e-6
        # A full stop is a braking action, allowed independently of comfort slew.
        feasible[0]=('launch_floor_limit_z' not in cfg or trajectories[0,:,2].max()<=cfg['launch_floor_limit_z'])
    elif acceleration_step is not None and previous is not None:
        feasible &= np.linalg.norm(velocities[:,:2]-np.asarray(previous)[:2],axis=1) <= acceleration_step+1e-6
    # Stay within the declared vertical neighbourhood of local ground.
    band = max(cfg['altitude_band_m'], abs(position[2]-target[2])+.01)
    if not cfg.get('free_3d'):
        feasible &= (np.abs(trajectories[:, :, 2]-target[2]).max(1) <= band)
    scores = np.linalg.norm(endpoints[:, :2]-(target[:2]+drift[:2]*cfg['horizon_s']), axis=1)**2
    scores += 3*(endpoints[:, 2]-target[2])**2
    if cfg.get('free_3d') and cfg.get('cooperative_anchor') is not None:
        anchor=np.asarray(cfg['cooperative_anchor'])
        axes = slice(0,2) if cfg.get('horizontal_escort_bounds') else slice(None)
        bound=max(cfg.get('cooperative_braking_radius_m',16.),float(np.linalg.norm((position-anchor)[axes]))+.05)
        feasible &= np.linalg.norm((trajectories-anchor)[:,:,axes],axis=2).max(axis=1)<=bound
        scores += np.maximum(0.,np.linalg.norm((endpoints-anchor)[:,axes],axis=1)-cfg.get('cooperative_route_radius_m',10.))**2
    if previous is not None: scores += .15*np.linalg.norm(velocities-previous, axis=1)**2
    # Collision is a radius predicate, not an unrestricted nearest-neighbour
    # search through all of empty space. The exact clearance penalty is needed
    # only for candidates that can beat the incumbent score (a lower bound).
    ids=np.flatnonzero(feasible)
    if len(ids):
        near=tree.query(trajectories[ids].reshape(-1,3),distance_upper_bound=collision_radius)[0]
        feasible[ids] &= ~np.isfinite(near.reshape(len(ids),-1)).any(1)
    if not feasible.any():
        clearance=float(tree.query(trajectories[0])[0].min())
        if cfg.get('free_3d'):
            from .free_flight import clearance_escape_velocity
            recovery=clearance_escape_velocity(position,tree,cfg,measured)
            if recovery is not None:return recovery
        return np.zeros(3),dict(reason='no_clear_velocity',feasible=0,clearance_m=clearance,
                               braking_checked=motion_aware,braking_safe=False)
    best=None;best_score=np.inf;best_clearance=0.
    for idx in sorted(np.flatnonzero(feasible),key=lambda i:(scores[i],i)):
        if scores[idx]>best_score:break
        clearance=float(tree.query(trajectories[idx])[0].min())
        score=scores[idx]+.15/max(clearance,.05)
        if score<best_score or (score==best_score and (best is None or idx<best)):
            best=int(idx);best_score=score;best_clearance=clearance
    return velocities[best], dict(reason='escort_avoidance', feasible=int(feasible.sum()), clearance_m=best_clearance,
                                 braking_checked=motion_aware,braking_safe=True)
