"""Receding local subgoals for a mission goal outside the cost-grid window.

Only current predicted costs determine reachability. Sparse visitation memory
penalizes repeated exits; it cannot open an obstacle or certify an old route.
Mission arrival remains the caller's distance check against the original goal.
"""
import copy
import time
import numpy as np
from scipy.ndimage import distance_transform_edt, label, uniform_filter
from .escort_navigation import GroundRoute


def departure_grid(grid, start, goal, policy):
    """Price tight surroundings and the initial turn on a goal-connected search."""
    yaw = getattr(grid, 'planning_yaw', None)
    if not policy or yaw is None or not grid.has_local_surfaces or not grid.inside(grid.indices(goal)):
        return grid
    search = copy.copy(grid)
    radius = policy['turn_distance_m']
    cells = int(np.ceil(policy['surrounding_radius_m'] / grid.cell))
    occupied = ~np.isfinite(grid.cost)
    density = uniform_filter(occupied.astype(np.float32), size=2*cells+1, mode='nearest')
    x, y = (grid.origin-np.asarray(start[:2]))[:,None] + (np.arange(grid.n)+.5)*grid.cell
    distance = np.hypot(x[:,None], y[None,:])
    forward = x[:,None]*np.cos(yaw) + y[None,:]*np.sin(yaw)
    heading = 1 - forward / np.maximum(distance,grid.cell*.5)
    cost = policy['surrounding_weight']*density + policy['turn_weight']*heading*np.maximum(0.,1-distance/radius)
    search.cost = grid.cost + cost.astype(grid.cost.dtype)
    return search


def open_side_path(search, physical, start, goal, tolerance, path, policy):
    """Try the clearer flank of a near obstruction if it also leads to the station."""
    if not policy or len(path)<2 or np.linalg.norm(path[-1]-goal)>tolerance:
        return path
    start=np.asarray(start[:2])
    axis=goal-start
    gap=np.linalg.norm(axis)
    look=policy['look_m']
    if gap<=look:
        return path
    axis=axis/gap
    centreline=start+np.arange(physical.cell,look+physical.cell,physical.cell)[:,None]*axis
    if np.isfinite(physical.query(centreline)).all():
        return path
    width=policy['half_width_m']
    x,y=(physical.origin-start)[:,None]+(np.arange(physical.n)+.5)*physical.cell
    along=x[:,None]*axis[0]+y[None,:]*axis[1]
    across=-x[:,None]*axis[1]+y[None,:]*axis[0]
    ahead=(along>=0)&(along<look)&(np.abs(across)<width)
    left=ahead&(across<0)
    right=ahead&(across>=0)
    if not left.any() or not right.any():
        return path
    hard=~np.isfinite(physical.cost)
    left_hard=float(hard[left].mean())
    right_hard=float(hard[right].mean())
    side=1 if left_hard>right_hard else -1
    available=right if side==1 else left
    observed=(physical.observed_ground&~hard)[available].mean()
    def departure(line):
        points=np.vstack((start,line))
        lengths=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        delta=np.array([np.interp(look,lengths,points[:,i]) for i in range(2)])-start
        return lengths[-1],float(axis[0]*delta[1]-axis[1]*delta[0])
    length,lateral=departure(path)
    detail=dict(left_blocked_fraction=left_hard,right_blocked_fraction=right_hard,
                clear_side_observed_free_fraction=float(observed),initial_side_offset_m=lateral,
                initial_length_m=float(length),selected=False)
    search.path_diagnostics['open_side']=detail
    if (abs(left_hard-right_hard)<policy['minimum_difference'] or
            observed<policy['minimum_observed_free'] or side*lateral>=0):
        return path
    other=copy.copy(search)
    other.cost=search.cost.copy()
    near=np.hypot(x[:,None],y[None,:])<=look
    other.cost[near&(side*across < -physical.obstacle_inflation_m)]=np.inf
    alternate=other.path(start,goal,tolerance)
    if len(alternate)<2 or np.linalg.norm(alternate[-1]-goal)>tolerance:
        return path
    alt_length,alt_lateral=departure(alternate)
    detail.update(alternate_length_m=float(alt_length),alternate_side_offset_m=alt_lateral)
    if side*alt_lateral<physical.obstacle_inflation_m or alt_length>length+look:
        return path
    detail['selected']=True
    return alternate


class LongRoute:
    def __init__(self, cfg=None):
        self.cfg = {} if cfg is None else cfg
        self.local = GroundRoute(config=self.cfg.get('route_memory'))
        self.goal = None
        self.subgoal = None
        self.visits = {}
        self.last_cell = None
        self.events = 0
        self.previous_xy = None
        self.recovery_until = -np.inf
        self.memory = None
        self.viewpoint = None
        if self.cfg.get('observation_memory'):
            from .route_observation_memory import RouteObservationMemory
            self.memory = RouteObservationMemory(self.cfg['observation_memory'])

    def _key(self, xy):
        return tuple(np.floor(np.asarray(xy)[:2]/self.cfg.get('memory_cell_m', 3.)).astype(int))

    def _remember(self, start, now):
        ttl = self.cfg.get('memory_ttl_s', 180.)
        self.visits = {k:v for k,v in self.visits.items() if 0 <= now-v[1] <= ttl}
        key = self._key(start)
        if key != self.last_cell:
            count, _ = self.visits.get(key, (0, now))
            self.visits[key] = (count+1, now)
            self.last_cell = key
        limit = int(self.cfg.get('max_memory_cells', 5000))
        if len(self.visits) > limit:
            self.visits = dict(sorted(self.visits.items(), key=lambda item:item[1][1], reverse=True)[:limit])

    def _finish(self, grid, path, goal, subgoal, reason, retained=False):
        grid.path_diagnostics.update(long_route=True, mission_goal_xy=np.asarray(goal).tolist(),
            local_subgoal_xy=None if subgoal is None else np.asarray(subgoal).tolist(),
            local_subgoal_only=bool(subgoal is not None and not np.array_equal(subgoal, goal)),
            long_route_reason=reason, retained_local_subgoal=retained, memory_cells=len(self.visits),
            subgoal_events=self.events, final_arrival_checked=False)
        return path

    def plan(self, grid, start, goal, tolerance, *, now=None):
        now = time.monotonic() if now is None else float(now)
        start, goal = np.asarray(start, float), np.asarray(goal, float)[:2]
        if not np.isfinite(start).all() or not np.isfinite(goal).all() or not np.isfinite(now):
            raise ValueError('Finite route position, goal and time required')
        if self.goal is None or not np.array_equal(self.goal, goal):
            self.goal, self.subgoal = goal.copy(), None
            self.viewpoint = None
            self.leg_origin = start[:2].copy()
            self.boundary_side = 0
            self.boundary_start_gap = None
            self.boundary_retry_at = -np.inf
            self.boundary_encounter = None
            self.boundary_missing_since = None
            self.boundary_view = None
            self.local = GroundRoute(config=self.cfg.get('route_memory'))
            self.best_distance = np.linalg.norm(start[:2] - goal)
            self.progress_time, self.travel = now, 0.
            self.previous_xy, self.recovery_until = None, -np.inf
            if self.cfg.get('progress_recovery'):
                self.visits.clear()
                self.last_cell = None
        self._remember(start, now)
        policy = self.cfg.get('progress_recovery')
        if policy and grid.has_local_surfaces:
            distance = np.linalg.norm(start[:2] - goal)
            if self.previous_xy is not None:
                self.travel += np.linalg.norm(start[:2] - self.previous_xy)
            self.previous_xy = start[:2].copy()
            if self.best_distance - distance >= policy['progress_m']:
                self.best_distance, self.progress_time, self.travel = distance, now, 0.
                self.recovery_until = -np.inf
            if now >= self.recovery_until and now - self.progress_time >= policy['stall_s'] and self.travel >= policy['travel_m']:
                self.recovery_until = now + policy['recovery_s']
                self.progress_time, self.travel, self.subgoal = now, 0., None
                self.local = GroundRoute(config=self.cfg.get('route_memory'))
            if now < self.recovery_until:
                # Costs are added only in the route search. Physical checks still
                # use this cycle's original clearance, obstacle mask and cost.
                search = copy.copy(grid)
                search.cost = grid.cost.copy()
                width = self.cfg.get('memory_cell_m', 3.)
                penalty = np.zeros_like(grid.cost)
                for key, (count, _) in self.visits.items():
                    world = np.asarray(key) * width
                    lo = np.maximum(0, np.ceil((world-grid.origin)/grid.cell-.5).astype(int))
                    hi = np.minimum(grid.n, np.ceil((world+width-grid.origin)/grid.cell-.5).astype(int))
                    if np.all(lo < hi):
                        penalty[lo[0]:hi[0],lo[1]:hi[1]] = policy['revisit_cost'] * min(count, 3)
                search.cost += penalty
                path = self._window_plan(search, grid, start, goal, tolerance, now)
                grid.path_diagnostics = dict(search.path_diagnostics, progress_recovery=True)
                grid.stages['route_revisit_penalty'] = penalty
                return path
        return self._window_plan(grid, grid, start, goal, tolerance, now)

    def _window_plan(self, search, physical, start, goal, tolerance, now):
        adjusted = departure_grid(search, start, goal, self.cfg.get('departure_cost'))
        path = self._choose_window_path(adjusted, physical, start, goal, tolerance, now)
        chosen = open_side_path(adjusted, physical, start, goal, tolerance, path, self.cfg.get('open_side'))
        if chosen is not path:
            self.local.path=chosen.copy()
            self.local.goal=np.asarray(goal).copy()
            path=chosen
        if adjusted is not search:
            search.path_diagnostics = dict(adjusted.path_diagnostics, departure_cost_applied=True)
        return path

    def _choose_window_path(self, search, physical, start, goal, tolerance, now):
        if self.memory is not None:
            path = self.memory.plan(search, physical, start, goal, tolerance, now)
            if path is not None:
                subgoal = np.asarray(search.path_diagnostics['memory_waypoint'])
                return self._finish(search, path, goal, subgoal, 'observation_memory')
        path = self._plan(search, start, goal, tolerance)
        boundary = self.cfg.get('boundary_viewpoint')
        if boundary and physical.has_local_surfaces and physical.inside(physical.indices(goal)):
            if boundary.get('connect_to_station'):
                return self._connected_bypass(search, physical, start, goal, tolerance, path, boundary, now)
            return self._follow_boundary(search, physical, start, goal, path, boundary, now)
        policy = self.cfg.get('vegetation_viewpoint')
        if policy and physical.has_local_surfaces and physical.inside(physical.indices(goal)):
            path = self._plan_viewpoint(search, physical, start, goal, tolerance, path, policy, now)
        if (not len(path) and self.cfg.get('partial_frontier') and search.bounded_goal_frontier
                and search.has_local_surfaces and not search.inside(search.indices(goal))):
            previous = search.path_diagnostics.copy()
            nearby = search.supported_frontier(start, goal, tolerance)
            if len(nearby) > 1:
                self.subgoal = nearby[-1].copy()
                self.events += 1
                return self._finish(search, nearby, goal, self.subgoal, 'partial_window_frontier')
            search.path_diagnostics = previous
        return path

    def _connected_bypass(self, search, physical, start, goal, tolerance, direct, policy, now):
        """Keep a boundary departure only when a non-retracing path reaches the station."""
        complete = len(direct) > 0 and np.linalg.norm(direct[-1] - goal) <= tolerance
        length = np.linalg.norm(np.diff(direct, axis=0), axis=1).sum()
        gap = np.linalg.norm(start[:2] - goal)
        radius = policy['radius_m']
        recovering = now < self.recovery_until
        if recovering:
            policy = dict(policy, enter_ratio=policy['stalled_ratio'])
        ordinary_tracking = policy.get('repair_only_on_stall', False) and not recovering
        if complete and (ordinary_tracking or length <= max(gap + 2 * radius, policy['enter_ratio'] * gap)):
            self.boundary_start_gap, self.boundary_view, self.boundary_side = None, None, 0
            if self.boundary_encounter is not None:
                entry, direction, _ = self.boundary_encounter
                if (start[:2] - entry) @ direction >= radius:
                    self.boundary_encounter = None
            return direct

        original = dict(search.path_diagnostics)
        initial = direct if complete else np.empty((0, 2))
        prefix = self._follow_boundary(search, physical, start, goal, initial, policy, now)
        if not complete and len(prefix):
            search.path_diagnostics['mission_goal_reachable'] = False
            return prefix
        if not complete or len(prefix) < 2 or np.linalg.norm(prefix[-1] - goal) <= tolerance:
            search.path_diagnostics = original
            return direct

        lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(prefix, axis=0), axis=1))]
        ends = np.unique(np.searchsorted(lengths, lengths[-1] * np.array([.35, .65, 1.])))
        for end in reversed(ends):
            if end < 2 or lengths[end] < 2 * physical.obstacle_inflation_m:
                continue
            via = prefix[:end + 1]
            suffix_grid = copy.copy(search)
            suffix_grid.cost = search.cost.copy()
            prior = via[lengths[:end + 1] < lengths[end] - physical.cell * 1.5]
            suffix_grid.cost[tuple(physical.indices(prior).T)] = np.inf
            suffix = suffix_grid.path(via[-1], goal, tolerance)
            if len(suffix) < 2 or np.linalg.norm(suffix[-1] - goal) > tolerance:
                continue
            path = np.vstack((via, suffix))
            cells = physical.indices(path)
            moved = np.r_[True, np.any(np.diff(cells, axis=0) != 0, axis=1)]
            if len(np.unique(cells[moved], axis=0)) != np.count_nonzero(moved):
                continue
            distance = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            if distance <= length + 2 * radius:
                search.path_diagnostics = dict(original, connected_bypass=True,
                    direct_length_m=float(length), bypass_length_m=float(distance),
                    checked_departure_m=float(lengths[end]), boundary_side=self.boundary_side)
                return self._finish(search, path, goal, goal, 'connected_boundary_to_station')
        search.path_diagnostics = dict(original, connected_bypass=False)
        return direct

    def _follow_boundary(self, search, physical, start, goal, path, policy, now):
        from .boundary_viewpoint import reachable_prefix
        from .escort_navigation import segment_clear
        gap = float(np.linalg.norm(start[:2]-goal))
        length = float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum())
        full_guard = policy.get('respect_full_path')
        radius = policy['radius_m']
        remember_side = policy.get('retain_encounter_side', False)
        if remember_side and self.boundary_encounter is not None and len(path):
            entry, direction, _ = self.boundary_encounter
            advanced = float((start[:2]-entry) @ direction)
            if advanced >= radius and length <= policy['enter_ratio']*gap:
                self.boundary_encounter = None
        if full_guard:
            if len(path):
                self.boundary_missing_since = None
            elif self.boundary_missing_since is None:
                self.boundary_missing_since = now
            if self.boundary_start_gap is None:
                if len(path) and (now < self.boundary_retry_at or length-gap <= 2*radius):
                    return path
                if not len(path) and now-self.boundary_missing_since < full_guard['missing_wait_s']:
                    return path
            elif len(path) and gap > self.boundary_start_gap+radius:
                self.boundary_start_gap, self.boundary_view, self.boundary_side = None, None, 0
                self.boundary_retry_at = now+2*policy['hold_s']
                if remember_side and self.boundary_encounter is not None:
                    entry = self.boundary_encounter[0]
                    if gap > np.linalg.norm(goal-entry)+radius:
                        self.boundary_encounter = None
                return path
        if self.boundary_start_gap is None:
            if gap < 2 or (len(path) and length <= policy['enter_ratio']*gap):
                return path
            self.boundary_start_gap = gap
            # A route which reconnects nearby already identifies a viable side.
            # A far detour is outside the local view and has no such guarantee.
            if remember_side and self.boundary_encounter is not None:
                self.boundary_side = self.boundary_encounter[2]
            elif full_guard and len(path)>1 and length-gap <= 4*radius:
                distances = np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))
                near = path[1+min(np.searchsorted(distances,radius),len(distances)-1)]-start[:2]
                axis = goal-start[:2]
                lateral = (axis[0]*near[1]-axis[1]*near[0])/max(gap,1.e-8)
                if remember_side:
                    leg_axis = goal-self.leg_origin
                    offset = start[:2]-self.leg_origin
                    on_side = (leg_axis[0]*offset[1]-leg_axis[1]*offset[0])/max(np.linalg.norm(leg_axis),1.e-8)
                    if abs(on_side) > 1.2:
                        lateral = on_side
                if abs(lateral) >= 2*physical.cell:
                    self.boundary_side = 1 if lateral>0 else -1
        elif len(path) and (gap <= 2 or length <= policy['clear_ratio']*gap or
                             (gap < self.boundary_start_gap-2.5 and length <= policy['enter_ratio']*gap)):
            self.boundary_start_gap, self.boundary_view, self.boundary_side = None, None, 0
            return path
        if self.boundary_view is not None:
            previous, since = self.boundary_view
            if np.linalg.norm(previous-start[:2]) > .85 and now-since < policy['hold_s']:
                route = physical.path(start,previous,.30)
                if (len(route) and np.linalg.norm(np.diff(route,axis=0),axis=1).sum() <= 1.65*policy['radius_m']
                        and all(segment_clear(physical,a,b) for a,b in zip(route,route[1:]))):
                    search.path_diagnostics = dict(physical.path_diagnostics, boundary_side=self.boundary_side)
                    return self._finish(search,route,goal,previous,'following_observed_boundary',True)
        choice = reachable_prefix(physical,start,goal,self.leg_origin,self.visits,self._key,self.boundary_side,policy)
        if choice is None:
            self.boundary_view = None
            return path
        route, self.boundary_side = choice
        if not all(segment_clear(physical,a,b) for a,b in zip(route,route[1:])):
            self.boundary_view = None
            return path
        self.boundary_view = (route[-1].copy(),now)
        if remember_side and self.boundary_encounter is None:
            direction = (goal-start[:2])/max(gap,1.e-8)
            self.boundary_encounter = (start[:2].copy(),direction,self.boundary_side)
        search.path_diagnostics.update(boundary_side=self.boundary_side, original_path_length_m=length)
        return self._finish(search,route,goal,route[-1],'new_observed_boundary_view')

    def _plan_viewpoint(self, search, physical, start, goal, tolerance, direct, policy, now):
        """Approach uncertain distant vegetation along a prefix that is clear on the current physical grid."""
        from .escort_navigation import segment_clear
        gap = np.linalg.norm(start[:2] - goal)
        length = np.linalg.norm(np.diff(direct, axis=0), axis=1).sum()
        if gap < policy['near_m'] or (len(direct) and length <= policy['detour_ratio'] * gap):
            self.viewpoint = None
            return direct
        if self.viewpoint is not None:
            target, since = self.viewpoint
            if now - since < policy['hold_s'] and np.linalg.norm(start[:2] - target) > .85:
                route = physical.path(start, target, .35)
                if len(route) and np.linalg.norm(np.diff(route, axis=0), axis=1).sum() <= 1.5 * policy['horizon_m']:
                    search.path_diagnostics = dict(physical.path_diagnostics)
                    return self._finish(search, route, goal, target, 'confirmed_viewpoint_approach', True)
            self.viewpoint = None
        raw = physical.stages['raw_blocked'] & ~physical.stages['footprint']
        eligible_ids = [1,3,6,7,12,21,23]
        counts = physical.hard_counts[eligible_ids].sum(axis=0)
        weak = raw & (counts > 0) & (counts == physical.hard_counts.sum(axis=0)) & ~physical.stages['steep']
        weak &= physical.stages['candidate_max_height'] <= policy['distant_top_m']
        if not weak.any():
            return direct
        x = physical.origin[0] + (np.arange(physical.n) + .5)*physical.cell - start[0]
        y = physical.origin[1] + (np.arange(physical.n) + .5)*physical.cell - start[1]
        far = x[:,None]**2 + y[None,:]**2 > policy['near_m']**2
        reliable = raw & ~(weak & far)
        radius = physical.obstacle_inflation_m
        clear = distance_transform_edt(~reliable)*physical.cell >= radius if reliable.any() else np.ones_like(raw)
        plant_band = weak | (distance_transform_edt(~weak)*physical.cell < radius)
        candidates = far & clear & plant_band & ~np.isfinite(physical.cost)
        if not candidates.any():
            return direct
        guide = copy.copy(search)
        guide.cost = search.cost.copy()
        guide.cost[candidates] = np.maximum(physical.stages['ground_cost'][candidates], policy['possible_plant_cost'])
        plan = guide.path(start, goal, tolerance)
        if len(plan)<2:
            return direct
        points = np.vstack((start[:2],plan))
        lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        last = int(np.searchsorted(lengths,policy['horizon_m'],side='right'))-1
        # The guide is confined to the present window. No part crossing a
        # physical hard cell is published to the driver, even on this frame.
        for i in range(1,last+1):
            if not segment_clear(physical,points[i-1],points[i]):
                last=i-1
                break
        if last < 1 or lengths[last]<policy['minimum_advance_m']:
            return direct
        target=points[last].copy()
        self.viewpoint=(target,now)
        search.path_diagnostics=dict(guide.path_diagnostics,viewpoint_direct_length_m=float(length),viewpoint_physical_prefix_m=float(lengths[last]))
        return self._finish(search,points[:last+1],goal,target,'vegetation_viewpoint')

    def _plan(self, grid, start, goal, tolerance):
        if not grid.has_local_surfaces:
            self.subgoal = None
            path = self.local.plan(grid, start, goal, tolerance)
            return self._finish(grid, path, goal, None, 'no_local_surfaces')
        if grid.inside(grid.indices(goal)):
            self.subgoal = None
            path = self.local.plan(grid, start, goal, tolerance)
            return self._finish(grid, path, goal, goal, 'mission_goal_in_local_window')
        local_tolerance = float(self.cfg.get('subgoal_tolerance_m', 1.))
        if self.subgoal is not None and np.linalg.norm(self.subgoal-start[:2]) > self.cfg.get('advance_distance_m', 18.):
            if grid.inside(grid.indices(self.subgoal)):
                path = self.local.plan(grid, start, self.subgoal, local_tolerance)
                if len(path):
                    return self._finish(grid, path, goal, self.subgoal, 'following_local_subgoal', True)
            self.subgoal = None
        start_ij = grid.indices(start[:2])
        grid.path_diagnostics = dict(target_cells=0, reachable=False)
        if not grid.inside(start_ij) or not np.isfinite(grid.cost[tuple(start_ij)]):
            return self._finish(grid, np.empty((0, 2)), goal, None, 'start_not_traversable')
        # Four-connected labels cannot cross a blocked diagonal corner.
        component, _ = label(np.isfinite(grid.cost))
        own_component = component[tuple(start_ij)]
        margin = max(1, int(np.ceil(self.cfg.get('boundary_margin_m', 2.)/grid.cell)))
        ii, jj = np.indices(grid.cost.shape)
        edge_distance = np.minimum.reduce([ii, jj, grid.n-1-ii, grid.n-1-jj])
        shell = (edge_distance >= margin) & (edge_distance <= margin+max(1, int(1./grid.cell)))
        candidates = np.argwhere(shell & (component == own_component))
        xy = grid.origin+(candidates+.5)*grid.cell
        keep = np.linalg.norm(xy-start[:2], axis=1) >= self.cfg.get('minimum_progress_m', 2.)
        candidates, xy = candidates[keep], xy[keep]
        if not len(xy):
            return self._finish(grid, np.empty((0, 2)), goal, None, 'no_reachable_window_frontier')
        penalty = np.array([self.visits.get(self._key(p), (0, 0.))[0] for p in xy], float)
        score = (np.linalg.norm(xy-goal, axis=1)+.1*np.linalg.norm(xy-start[:2], axis=1)
                 +self.cfg.get('revisit_penalty_m', 4.)*penalty)
        if hasattr(grid, 'observed_ground'):
            score -= .5*grid.observed_ground[tuple(candidates.T)]
        selected = []
        for i in np.argsort(score, kind='stable'):
            if any(np.linalg.norm(xy[i]-xy[j]) < self.cfg.get('memory_cell_m', 3.) for j in selected):
                continue
            selected.append(int(i))
            if len(selected) >= int(self.cfg.get('candidate_limit', 12)):
                break
        for i in selected:
            path = self.local.plan(grid, start, xy[i], local_tolerance)
            if len(path):
                self.subgoal = xy[i].copy()
                self.events += 1
                return self._finish(grid, path, goal, self.subgoal, 'new_reachable_window_frontier')
        return self._finish(grid, np.empty((0, 2)), goal, None, 'frontier_path_search_failed')
