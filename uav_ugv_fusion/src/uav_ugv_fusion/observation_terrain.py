"""Build ground hazards in each sensor's terrain reference before combining them."""
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter

from .evidence_fusion import EvidenceSurfaceReceiver
from .surface_batch import BatchSurfaceReceiver


class ObservationTerrainReceiver(EvidenceSurfaceReceiver):
    """The semantic map retains both sources. Navigation gets an independent car history
    and the most recent accepted aerial sweep, with its original measured placement.
    """
    def __init__(self, mapping, fusion):
        self.library = fusion['library']
        self.capacity = mapping['map_capacity']
        super().__init__(self.library, self.capacity, mode=fusion['mode'], calibration=fusion.get('calibration'))
        self.ground_history = BatchSurfaceReceiver(self.library, self.capacity)
        self.aerial_sweep = None
        self.aerial_stamp = None
        self.support_error_m = fusion.get('support_error_m')

    def ingest(self, points, probability, source, identity, stamp, now=None, registered=True, context=None):
        event = super().ingest(points, probability, source, identity, stamp, now, registered, context)
        if event['action'] != 'consumed':
            return event
        if source == 0:
            self.ground_history.ingest(points, probability, source, identity, stamp, now, registered)
        elif event['writes'] and (self.aerial_stamp is None or stamp >= self.aerial_stamp):
            sweep = BatchSurfaceReceiver(self.library, self.capacity)
            sweep.ingest(points, probability, source, identity, stamp, now, registered)
            self.aerial_sweep = sweep
            self.aerial_stamp = stamp
        return event

    def set_working_window(self, now, xy_bounds, prune_step_m=2.):
        self.ground_history.set_working_window(now, xy_bounds, prune_step_m)
        return super().set_working_window(now, xy_bounds, prune_step_m)

    def navigation_snapshot(self, now, xy_bounds, class_cost):
        ground = self.ground_history.navigation_snapshot(now, xy_bounds, class_cost)
        if self.aerial_sweep is not None:
            # Both projections use the native map's timestamp and expiry contract.
            ground['aerial_sweep'] = self.aerial_sweep.navigation_snapshot(now, xy_bounds, class_cost)
            if self.support_error_m is not None:
                ground['aerial_support_error_m'] = self.support_error_m
        return ground


def bounded_ground_support(air, error_m):
    """Worst predicted ground cost over horizontal translations within the error bound."""
    distance, nearest = distance_transform_edt(~air.observed_ground, return_indices=True)
    supported = (distance * air.cell <= .5) & air.stages['terrain_support']
    supported &= ~(air.stages['raw_blocked'] | air.stages['uncertain_obstacle']
                   | air.stages.get('ramp_edge_caution', False))
    # Use the worse of the measured material cost and the local fitted slope.
    cost = np.maximum(air.stages['ground_cost'][tuple(nearest)],
                      1 + 2 * np.nan_to_num(air.stages['terrain_slope']))
    cells = int(np.ceil(error_m / air.cell))
    return maximum_filter(np.where(supported, cost, np.inf), size=2*cells+1,
                          mode='constant', cval=np.inf)


def retain_unobserved_hazards(ground, air, previous):
    """Keep a previous rigid return only where neither current sensor witnesses terrain or an obstacle."""
    origin = np.rint((ground.origin - previous.origin) / ground.cell).astype(int)
    start = np.maximum(0, origin)
    end = np.minimum(previous.n, origin + ground.n)
    retain = np.zeros_like(ground.observed_ground)
    if np.any(end <= start):
        return air, retain
    old = tuple(slice(a,b) for a,b in zip(start,end))
    new = tuple(slice(a,b) for a,b in zip(start-origin,end-origin))
    witnessed = previous.stages['raw_blocked'][old] & (previous.stages['candidate_max_height'][old] >= .25)
    rigid_classes = (4,5,7,14,20,22)
    witnessed &= np.any(previous.hard_counts[(list(rigid_classes),)+old] > 0, axis=0)
    for source in (ground,air):
        witnessed &= ~(source.observed_ground[new] | source.stages['raw_blocked'][new]
                       | source.stages['uncertain_obstacle'][new])
    retain[new] = witnessed
    if not witnessed.any():
        return air, retain
    from types import SimpleNamespace
    projected = SimpleNamespace(**vars(air))
    projected.stages = dict(air.stages)
    for key in ('raw_blocked','candidate_count','candidate_max_height','hard_subcells'):
        if key in air.stages:
            values = air.stages[key].copy()
            values[new][witnessed] = previous.stages[key][old][witnessed]
            projected.stages[key] = values
    for key in ('hard_counts','hard_source_counts'):
        values = getattr(air,key).copy()
        values[(...,)+new][:,witnessed] = getattr(previous,key)[(...,)+old][:,witnessed]
        setattr(projected,key,values)
    if hasattr(air, 'contact_xy') and hasattr(previous, 'contact_xy'):
        xy = previous.contact_xy
        ij = ground.indices(xy)
        inside = ground.inside(ij)
        kept = xy[inside][retain[tuple(ij[inside].T)]]
        projected.contact_xy = np.vstack((air.contact_xy, kept))
    if hasattr(projected, 'support_cost'):
        from scipy.ndimage import maximum_filter
        error = getattr(air, 'support_error_m', 0.)
        radius = int(np.ceil(error / ground.cell))
        withdrawn = maximum_filter(retain, size=2*radius+1)
        projected.support_cost = np.where(withdrawn, np.inf, projected.support_cost)
    return projected, retain


def ego_at_exposure(records, stamp, max_interval):
    """Interpolate the receiving vehicle's own odometry at the transmitted exposure."""
    from bisect import bisect_left
    end=bisect_left(records,stamp,key=lambda row:row['simulation_s'])
    if end==0 or end>=len(records):
        return None
    a,b=records[end-1:end+1]
    interval=b['simulation_s']-a['simulation_s']
    if not 0<interval<=max_interval:
        return None
    t=(stamp-a['simulation_s'])/interval
    xyza=np.asarray(a['ground']);xyz=xyza+t*(np.asarray(b['ground'])-xyza)
    delta=b['ground_yaw']-a['ground_yaw']
    yaw=a['ground_yaw']+t*np.arctan2(np.sin(delta),np.cos(delta))
    return dict(xyz=xyz.tolist(),yaw=float(yaw),stamp=stamp,bracket_s=interval)


def remove_ego_echo(ground, air, pose, rule, error):
    """Withhold aerial vehicle-only columns on the known chassis at scan exposure."""
    from types import SimpleNamespace
    xyz=np.asarray(pose['xyz'])
    i,j=ground.indices(xyz[:2])
    radius=int(np.ceil((np.hypot(rule['half_length_m'],rule['half_width_m'])+2*error)/ground.cell))
    region=np.s_[max(0,i-radius):max(0,min(ground.n,i+radius+1)),
                 max(0,j-radius):max(0,min(ground.n,j+radius+1))]
    hard=air.hard_counts[(slice(None),)+region]
    only=(hard[20]>0)&(hard.sum(axis=0)==hard[20])&air.stages['raw_blocked'][region]&~air.stages['steep'][region]
    if not only.any():
        return air
    x=(np.arange(ground.n)[region[0]]+.5)*ground.cell+ground.origin[0]-xyz[0]
    y=(np.arange(ground.n)[region[1]]+.5)*ground.cell+ground.origin[1]-xyz[1]
    cs,sn=np.cos(pose['yaw']),np.sin(pose['yaw'])
    forward=cs*x[:,None]+sn*y[None,:];right=-sn*x[:,None]+cs*y[None,:]
    top=air.stages['terrain_height'][region]+air.stages['candidate_max_height'][region]+xyz[2]
    only&=(np.abs(forward)<=rule['half_length_m']+error)&(np.abs(right)<=rule['half_width_m']+error)
    only&=(top>=-rule['below_origin_m']-error)&(top<=rule['roof_m']+error)
    if not only.any():
        return air
    mask=np.zeros_like(ground.blocked)
    mask[region]=only
    ground.stages['aerial_ego_echo']=mask
    result=SimpleNamespace(**vars(air))
    result.stages=dict(air.stages, raw_blocked=air.stages['raw_blocked']&~mask,
                       uncertain_obstacle=air.stages['uncertain_obstacle']|mask)
    result.hard_counts=air.hard_counts.copy();result.hard_counts[:,mask]=0
    result.hard_source_counts=air.hard_source_counts.copy();result.hard_source_counts[:,mask]=0
    result.observed_ground=air.observed_ground&~mask
    if hasattr(air,'support_cost'):
        result.support_cost=np.where(mask,np.inf,air.support_cost)
    return result


def merge_obstacle_grids(ground, air, cfg, support_error_m=None):
    """Union raw hazards, fill newly observed ground costs, inflate exactly once."""
    if getattr(air, 'previous_tile', None) is not None:
        from types import SimpleNamespace
        import copy
        current_air = SimpleNamespace(**vars(air))
        del current_air.previous_tile
        current_air.support_error_m = support_error_m or 0.
        air, retained = retain_unobserved_hazards(ground, current_air, air.previous_tile)
        if retained.any() and hasattr(current_air, 'previous_expires_at_s'):
            fallback = copy.copy(ground)
            fallback.stages = dict(ground.stages)
            merge_obstacle_grids(fallback, current_air, cfg, support_error_m)
            fallback._finish_cost(cfg)
            ground.without_previous = fallback
            ground.previous_expires_at_s = current_air.previous_expires_at_s
        ground.stages['aerial_remembered'] = retained
    car_raw = ground.stages['raw_blocked']
    raw = car_raw | air.stages['raw_blocked']
    air_observed = air.observed_ground
    air_cost = air.stages['ground_cost']
    if support_error_m is not None:
        if air_observed.any():
            air_cost = getattr(air, 'support_cost', None)
            if air_cost is None:
                air_cost = bounded_ground_support(air, support_error_m)
            air_observed = np.isfinite(air_cost)
        ground.stages['aerial_support_interpolated'] = air_observed & ~air.observed_ground
        ground.stages['aerial_support_withheld'] = air.observed_ground & ~air_observed
    added = air_observed & ~ground.observed_ground
    base = ground.stages['ground_cost'].copy()
    base[added] = air_cost[added]
    for source in (ground, air):
        caution = source.stages['uncertain_obstacle'] | source.stages.get('ramp_edge_caution', False)
        base[caution] = np.maximum(base[caution], cfg.get('uncertain_obstacle_cost', 6.))

    debris = cfg.get('debris_geometry', {})
    if debris.get('eligible_classes'):
        slow = ground.stages.get('manual_slow', False) | air.stages.get('manual_slow', False)
        ground.stages['manual_slow'] = slow
        ground.stages['thin_debris_caution'] = (ground.stages.get('thin_debris_caution', False) |
                                                air.stages.get('thin_debris_caution', False)) & ~raw
        base[slow] = np.maximum(base[slow], debris['caution_cost'])
    if cfg.get('low_vegetation'):
        caution = (ground.stages.get('low_vegetation_caution', False)
                   | air.stages.get('low_vegetation_caution', False)) & ~raw
        cross = cfg['low_vegetation'].get('other_view_ground')
        if cross and support_error_m is not None:
            car_support = np.isfinite(bounded_ground_support(ground, support_error_m)) if ground.observed_ground.any() else np.zeros_like(raw)
            aligned = (ground.stages['terrain_support'] & air.stages['terrain_support'] &
                       (np.abs(ground.stages['terrain_height'] - air.stages['terrain_height']) <= cross['ground_agreement_m']))
            reviewed_car = car_raw & ground.stages.get('plant_review_candidate', False) & ~air.stages['raw_blocked'] & air_observed & aligned
            reviewed_air = air.stages['raw_blocked'] & air.stages.get('plant_review_candidate', False) & ~car_raw & car_support & aligned
            reviewed = reviewed_car | reviewed_air
            raw = raw & ~reviewed
            caution |= reviewed
            ground.stages.update(cross_view_caution=reviewed,car_plant_reviewed=reviewed_car,air_plant_reviewed=reviewed_air)
        if cfg['low_vegetation'].get('woody_sections'):
            from .vegetation_clearance import merge_woody_sections
            raw, reviewed = merge_woody_sections(
                car_raw & raw, air.stages['raw_blocked'] & raw,
                ground.stages, air.stages, ground.cell, cfg['low_vegetation']['woody_sections'],
                getattr(ground, 'vegetation_route', None))
            ground.stages['fine_branch_caution'] = reviewed
            caution |= reviewed
        ground.stages['low_vegetation_caution'] = caution
        ground.stages['manual_slow'] = ground.stages.get('manual_slow', False) | caution
        base[caution] = np.maximum(base[caution], cfg['low_vegetation']['caution_cost'])
    foot = ground.stages['footprint']
    ground.blocked = raw & ~foot
    if cfg.get('subcell_obstacle_clearance'):
        from .subcell_clearance import measured_clearance
        ground.stages['hard_subcells'] = ground.stages['hard_subcells'] | air.stages['hard_subcells']
        ground.stages['raw_blocked'] = raw
        ground.stages['steep'] = ground.stages['steep'] | air.stages['steep']
        ground.contact_xy = np.vstack((ground.contact_xy, getattr(air, 'contact_xy', np.empty((0,2)))))
        if 'cross_view_caution' in ground.stages or 'fine_branch_caution' in ground.stages:
            reviewed = ground.stages.get('cross_view_caution', False) | ground.stages.get('fine_branch_caution', False)
            ground.stages['hard_subcells'] = np.where(reviewed, 0, ground.stages['hard_subcells'])
            ground.contact_xy = ground.contact_xy[~reviewed[tuple(ground.indices(ground.contact_xy).T)]]
        ground.clearance = measured_clearance(ground, ground.car_center, cfg)
    elif ground.blocked.any():
        ground.clearance = distance_transform_edt(~ground.blocked) * ground.cell
    else:
        ground.clearance = np.full(base.shape, np.inf)
    ground.cost = base + 2 * np.maximum(0., cfg.get('obstacle_soft_margin_m', 1.2) - ground.clearance)
    ground.cost[ground.blocked | (ground.clearance < cfg.get('obstacle_inflation_m', cfg['car_radius_m']))] = np.inf
    if cfg.get('guard_single_aerial_surface'):
        # A lone tall aerial surface establishes a hazard but samples only one
        # part of it. Preserve its original planning band as well as the exact hit.
        sparse = (air.stages['raw_blocked'] & ~car_raw & ~foot
                  & (air.stages['candidate_count'] == 1)
                  & (air.stages['candidate_max_height'] >= cfg.get('single_surface_hard_m', .5)))
        if sparse.any():
            band = distance_transform_edt(~sparse)*ground.cell < cfg.get('obstacle_inflation_m',cfg['car_radius_m'])
            ground.stages['sparse_aerial_guard'] = band & ~foot
            ground.cost[band & ~foot] = np.inf
    ground.observed_ground = ground.observed_ground | air_observed
    supplement = ~ground.stages['terrain_support'] & air.stages['terrain_support']
    for key in ('height', 'slope', 'residual', 'anchors'):
        field = 'terrain_' + key
        ground.stages[field] = np.where(supplement, air.stages[field], ground.stages[field])
    ground.stages['terrain_support'] = ground.stages['terrain_support'] | air.stages['terrain_support']
    ground.stages['steep'] = ground.stages['steep'] | air.stages['steep']
    ground.stages['uncertain_obstacle'] = ground.stages['uncertain_obstacle'] | air.stages['uncertain_obstacle']
    ground.stages['candidate_count'] = ground.stages['candidate_count'] + air.stages['candidate_count']
    ground.stages['candidate_max_height'] = np.maximum(ground.stages['candidate_max_height'], air.stages['candidate_max_height'])
    ground.hard_counts = ground.hard_counts + air.hard_counts
    ground.hard_source_counts = ground.hard_source_counts + air.hard_source_counts
    if 'cross_view_caution' in ground.stages or 'fine_branch_caution' in ground.stages:
        resolved = ground.stages.get('cross_view_caution', False) | ground.stages.get('fine_branch_caution', False)
        ground.hard_counts[:,resolved] = 0
        ground.hard_source_counts[:,resolved] = 0
    ground._observed_ground_policy(cfg)
    ground.cost[foot] = 1.
    if cfg.get('remembered_contacts'):
        xy = ground.origin + (np.indices(raw.shape).transpose(1, 2, 0) + .5) * ground.cell
        ground._remembered_contacts(cfg, xy)
    ground.stages.update(aerial_newly_observed=added, aerial_only_hard=raw & air.stages['raw_blocked'] & ~car_raw,
                         ground_cost=base, raw_blocked=raw, inflated=~np.isfinite(ground.cost))


def check_aerial_contacts(ground, air, observation, cfg):
    """Recheck aerial-only columns observed from below by the current car scan."""
    from types import SimpleNamespace
    from .navigation_evidence import RayEvidence
    if not hasattr(air,'contact_xyz'):
        return air
    height = ground.stages['terrain_height']
    current = observation['world']
    ij = ground.indices(current[:,:2])
    valid = ground.inside(ij)
    local = tuple(ij[valid].T)
    at_ground = np.abs(-current[valid,2] - height[local]) <= .10
    seen = np.zeros_like(ground.blocked)
    seen[tuple(ij[valid][at_ground].T)] = True
    eligible = (seen & ground.observed_ground & ground.stages['terrain_support']
                & ~ground.stages['raw_blocked'] & ~ground.stages['uncertain_obstacle']
                & air.stages['raw_blocked'] & ~air.stages['steep']
                & (air.stages['candidate_max_height'] < cfg.get('single_surface_hard_m', .5)))
    contact = air.contact_xyz
    indices = ground.indices(contact[:,:2])
    select = eligible[tuple(indices.T)]
    if not select.any():
        return air
    xyz, indices = contact[select], indices[select]
    cells = tuple(indices.T)
    hag = -xyz[:,2] - height[cells]
    outside = (hag < .06) | (hag > cfg['car_height_m']+.10)
    if not outside.all():
        rays = RayEvidence(observation, dict(ray_range_margin_m=.32, ray_radius_m=.05, ray_angle_rad=.005))
        outside[~outside] = rays.classify(xyz[~outside]) == 3
    reviewed = np.zeros_like(eligible)
    reviewed[cells] = True
    reviewed[tuple(indices[~outside].T)] = False
    if not reviewed.any():
        return air
    revised = SimpleNamespace(**vars(air))
    revised.stages = dict(air.stages)
    revised.stages['raw_blocked'] = air.stages['raw_blocked'] & ~reviewed
    revised.stages['uncertain_obstacle'] = air.stages['uncertain_obstacle'] | reviewed
    revised.stages['hard_subcells'] = np.where(reviewed,0,air.stages['hard_subcells'])
    revised.hard_counts = np.where(reviewed[None],0,air.hard_counts)
    revised.hard_source_counts = np.where(reviewed[None],0,air.hard_source_counts)
    revised.contact_xy = air.contact_xy[~reviewed[tuple(ground.indices(air.contact_xy).T)]]
    ground.stages['aerial_hard_to_caution'] = reviewed
    return revised
