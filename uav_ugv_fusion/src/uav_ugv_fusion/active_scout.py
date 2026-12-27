"""Mission-conditioned aerial sensing with optional intermittent ground belief.

The autonomous Scout input is its OWN observed geometry/probabilities plus a
small task message. It predicts ground visibility, not the ground robot's true
knowledge. Request generation is deliberately a separate ground-side function.
All coordinates are gravity-aligned NED metres in the declared shared frame.
"""
import hashlib
import json
import math
import struct
import zlib
import numpy as np
from scipy.spatial import cKDTree
from .understory_inputs import lower_surface


def json_bytes(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False).encode()


def entropy(p):
    return -np.sum(p*np.log(np.maximum(p, 1e-12)), axis=-1)/np.log(24)


def polyline_distance(xy, line):
    xy, line = np.asarray(xy), np.asarray(line)
    if len(line) == 1:
        return np.linalg.norm(xy-line[0], axis=-1)
    result = np.full(len(xy), np.inf)
    for a, b in zip(line[:-1], line[1:]):
        d = b-a
        t = np.clip((xy-a)@d/max(float(d@d), 1e-10), 0, 1)
        result = np.minimum(result, np.linalg.norm(xy-a-t[:, None]*d, axis=1))
    return result


def corridor_samples(message, cfg):
    g = np.asarray(message['position'])
    line = np.asarray(message['path_xy'])
    if cfg.get('no_path_scout_enabled', False) or cfg.get('task_axis_scout_enabled', False):
        line, _ = scout_reference(message, g, cfg, message['stamp'])
        if len(line) < 2:
            return np.empty((0, 2)), np.empty(0)
    step = cfg['planning_cell_m']
    lo = np.floor((line.min(0)-cfg['corridor_m'])/step)
    hi = np.ceil((line.max(0)+cfg['corridor_m'])/step)
    xx, yy = np.meshgrid(np.arange(lo[0], hi[0]+1), np.arange(lo[1], hi[1]+1))
    xy = (np.c_[xx.ravel(), yy.ravel()]+.5)*step
    distance = polyline_distance(xy, line)
    keep = (distance <= cfg['corridor_m']) & (np.linalg.norm(xy-g[:2], axis=1) <= cfg['lookahead_m'])
    return xy[keep], distance[keep]


def task_message(position, yaw, goal, path, now, goal_index, cfg):
    position = np.asarray(position)
    line = np.asarray(path).reshape(-1, 2)
    no_path_mode = cfg.get('no_path_scout_enabled', False) or cfg.get('task_axis_scout_enabled', False)
    if no_path_mode:
        line = clean_path(line)
        ground_path_available = len(line) >= 2
        extra = dict(mission_goal_xy=np.asarray(goal).tolist(), ground_path_available=ground_path_available,
            goal_tolerance_m=cfg.get('no_path_goal_tolerance_m', cfg.get('decision_goal_tolerance_m', 1.)),
            path_contract='ground_planner_only')
        if not ground_path_available:
            # An aircraft mission/reference must never masquerade as an
            # executable ground planner path at the message boundary.
            return dict(version=2, stamp=float(now), goal_index=int(goal_index), position=position.tolist(),
                yaw=float(yaw), goal_xy=np.asarray(goal).tolist(), path_xy=line.tolist(), **extra)
    # Never send the full planner path or any dense map. Clip by path length.
    if not len(line):
        delta = np.asarray(goal)-position[:2]
        end = position[:2]+delta*min(1., cfg['lookahead_m']/max(np.linalg.norm(delta), 1e-6))
        line = np.array([position[:2], end])
    else:
        length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        endpoint = None
        if cfg.get('forward_scout_enabled', False) and length[-1] > cfg['lookahead_m']:
            endpoint, _ = path_at_distance(line, cfg['lookahead_m'])
        line = line[length <= cfg['lookahead_m']+1e-6]
        if endpoint is not None:
            line = np.vstack([line, endpoint])
        line = np.vstack([position[:2], line])
    if cfg.get('forward_scout_enabled', False):
        # Keep bends for a path-ahead target. Eight uniformly indexed points
        # can turn a safe winding route into a straight shortcut.
        line = clean_path(line)
    elif len(line) > 8:
        line = line[np.linspace(0, len(line)-1, 8).astype(int)]
    message = dict(version=1, stamp=float(now), goal_index=int(goal_index),
                position=position.tolist(), yaw=float(yaw), goal_xy=np.asarray(goal).tolist(), path_xy=line.tolist())
    if no_path_mode:
        message.update(version=2, **extra)
    return message


def request_regions(snapshot, message, cfg):
    """Ground-side request: unknown/entropy near the current planned corridor."""
    xy, distance = corridor_samples(message, cfg)
    xyz, p = snapshot['points_world'], snapshot['probability']
    hag, support = lower_surface(xyz-np.asarray(message['position']))
    low = support & (hag >= -.35) & (hag <= .4)
    uncertainty = np.ones(len(xy))
    observed = np.zeros(len(xy), bool)
    if low.any():
        d, index = cKDTree(xyz[low, :2]).query(xy)
        observed = d <= cfg['planning_cell_m']*.75
        uncertainty[observed] = entropy(p[low][index[observed]])
    weight = uncertainty*np.exp(-distance/cfg['corridor_m'])
    weight /= 1+np.linalg.norm(xy-np.asarray(message['position'])[:2], axis=1)/cfg['lookahead_m']
    selected = []
    for i in np.argsort(-weight, kind='stable'):
        if weight[i] < .08: break
        if any(np.linalg.norm(xy[i]-np.asarray(r['xy'])) < cfg['request_region_radius_m']*1.5 for r in selected): continue
        selected.append(dict(xy=xy[i].tolist(), radius=cfg['request_region_radius_m'],
                             weight=float(weight[i]), unknown=bool(not observed[i])))
        if len(selected) >= cfg['request_max_regions']: break
    return selected


def receiver_belief(snapshot, message, cfg):
    """Ground-side observation summary, sampled only when a message is sent.

    These are observations, not requested targets. Missing support remains
    unknown; a confident semantic prediction is never treated as ground truth.
    """
    xy, _ = corridor_samples(message, cfg)
    xyz, p = snapshot['points_world'], snapshot['probability']
    hag, support = lower_surface(xyz-np.asarray(message['position']))
    low = support & (hag >= -.35) & (hag <= .4)
    known = np.zeros(len(xy), bool)
    probability = np.full((len(xy), 24), 1/24.)
    age = np.full(len(xy), cfg.get('receiver_ttl_s', 30.))
    if low.any():
        d, index = cKDTree(xyz[low, :2]).query(xy)
        known = d <= cfg['planning_cell_m']*.75
        probability[known] = p[low][index[known]]
        times = np.nanmax(snapshot['source_times'][low], axis=1)
        age[known] = message['stamp']-times[index[known]]
    return dict(xy=xy.tolist(), observed=known.tolist(), probability=probability.tolist(),
                age_s=age.tolist(), stamp=message['stamp'], source='received_prediction_map_low_surface')


def path_position(message, seconds, speed):
    """Prediction from the last received path only, capped at its endpoint."""
    line = np.asarray(message['path_xy'])
    remaining = max(0., seconds)*max(0., speed)
    for a, b in zip(line[:-1], line[1:]):
        length = np.linalg.norm(b-a)
        if remaining <= length:
            return a+(b-a)*remaining/max(length, 1e-9)
        remaining -= length
    return line[-1].copy()


def clean_path(line):
    """Finite ordered XY polyline, with only consecutive duplicates removed."""
    line = np.asarray(line, dtype=float).reshape(-1, 2)
    if not np.isfinite(line).all():
        raise ValueError('Nonfinite scout path')
    if len(line) > 1:
        line = line[np.r_[True, np.linalg.norm(np.diff(line, axis=0), axis=1) > 1e-6]]
    return line


def scout_reference(message, anchor, cfg, now):
    """Read-only aircraft reference; an empty ground path stays empty.

    The no-path line expresses a sensing objective. Only own-LiDAR support and
    routing can turn it into an aircraft target. It grants no ground clearance.
    """
    if cfg.get('task_axis_scout_enabled', False):
        return task_axis_reference(message, anchor, cfg, now)
    line = clean_path(message['path_xy'])
    available = bool(len(line) >= 2 and message.get('ground_path_available', True))
    detail = dict(ground_path_available=available, aircraft_only_scout_line=False,
        reference_source='ground_path', reference_reason='planned_ground_path', scout_review_id=None)
    if not cfg.get('no_path_scout_enabled', False):
        return line, detail
    try:
        age = float(now-message['stamp'])
        anchor = np.asarray(anchor, float)[:2]
        if anchor.shape != (2,) or not np.isfinite(anchor).all() or not np.isfinite(age):
            raise ValueError('Invalid task reference')
    except (KeyError, TypeError, ValueError):
        return np.empty((0, 2)), dict(detail, reference_reason='invalid_task_reference_hold')
    if not -cfg.get('future_tolerance_s', .02) <= age <= cfg.get('forward_path_ttl_s', 2.5):
        return np.empty((0, 2)), dict(detail, reference_reason='stale_or_future_path_brake')
    if available:
        return line, detail
    try:
        goal = np.asarray(message.get('mission_goal_xy', message.get('goal_xy')), float)
        tolerance = float(message.get('goal_tolerance_m', cfg.get('no_path_goal_tolerance_m', 1.)))
        if goal.shape != (2,) or not np.isfinite(goal).all() or not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('Invalid mission goal')
    except (TypeError, ValueError):
        return np.empty((0, 2)), dict(detail, reference_reason='invalid_mission_goal_hold')
    mission = goal-anchor
    distance = float(np.linalg.norm(mission))
    detail.update(mission_goal_xy=goal.tolist(), mission_goal_distance_m=distance,
        goal_tolerance_m=tolerance, reference_stamp=float(message['stamp']))
    if distance <= tolerance:
        return np.empty((0, 2)), dict(detail, reference_reason='mission_goal_reached_hold')
    direction = mission/distance
    reviews = []
    for region in message.get('review_regions', []):
        try:
            xy = np.asarray(region['xy'], float)
            stamp = float(region.get('stamp', region.get('review_stamp', message['stamp']-region.get('review_age_s', 0.))))
            value = float(region.get('value_s', region.get('weight', 1.)))
            review_age = float(now-stamp)
            if (xy.shape != (2,) or not np.isfinite(xy).all() or not np.isfinite([review_age, value]).all()
                    or region.get('goal_index', message.get('goal_index')) != message.get('goal_index')
                    or not -cfg.get('future_tolerance_s', .02) <= review_age <= cfg.get('review_region_ttl_s', 4.)):
                continue
            delta = xy-anchor; radius = float(np.linalg.norm(delta))
            if radius <= 1e-6 or float(delta@direction) <= 0 or radius > cfg.get('lookahead_m', 35.)+cfg.get('corridor_m', 3.):
                continue
            reviews.append((value, radius, str(region.get('review_id', region.get('id', 'cut'))), xy))
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
    source = 'no_path_mission_direction'
    if reviews:
        _, radius, identity, xy = min(reviews, key=lambda r:(-r[0], r[1], r[2]))
        direction = (xy-anchor)/radius
        source = 'no_path_cut_review'
        detail.update(scout_review_id=identity, scout_review_xy=xy.tolist())
    length = min(distance, float(cfg.get('lookahead_m', 35.)))
    line = np.array([anchor, anchor+length*direction])
    detail.update(reference_source=source, reference_reason=source,
        aircraft_only_scout_line=True, scout_line_xy=line.tolist())
    return line, detail


def task_axis_reference(message, anchor, cfg, now):
    """Keep the ground path/mission axis; a cut is a bounded side-view demand."""
    line = clean_path(message['path_xy'])
    available = bool(len(line) >= 2 and message.get('ground_path_available', True))
    detail = dict(ground_path_available=available, aircraft_only_scout_line=False,
        reference_source='ground_path', reference_reason='planned_ground_path',
        scout_review_id=None, cut_target_xy=None, task_axis_scout_enabled=True)
    empty = np.empty((0, 2))
    try:
        age = float(now-message['stamp']); anchor = np.asarray(anchor, float)[:2]
        goal_value = message.get('mission_goal_xy', message.get('goal_xy'))
        if goal_value is None and available:
            goal_value = line[-1]
            detail['mission_axis_goal_source'] = 'ground_path_endpoint_fallback'
        else:
            detail['mission_axis_goal_source'] = 'task_mission_goal'
        goal = np.asarray(goal_value, float)
        tolerance = float(message.get('goal_tolerance_m', cfg.get('no_path_goal_tolerance_m', 1.)))
        if anchor.shape != (2,) or not np.isfinite(anchor).all() or not np.isfinite(age):
            raise ValueError('Invalid task reference')
        if goal.shape != (2,) or not np.isfinite(goal).all() or not np.isfinite(tolerance) or tolerance <= 0:
            return empty, dict(detail, reference_reason='invalid_mission_goal_hold')
    except (KeyError, TypeError, ValueError):
        return empty, dict(detail, reference_reason='invalid_task_reference_hold')
    if not -cfg.get('future_tolerance_s', .02) <= age <= cfg.get('forward_path_ttl_s', 2.5):
        return empty, dict(detail, reference_reason='stale_or_future_path_brake')
    mission = goal-anchor; distance = float(np.linalg.norm(mission))
    detail.update(mission_goal_xy=goal.tolist(), mission_goal_distance_m=distance,
        goal_tolerance_m=tolerance, reference_stamp=float(message['stamp']))
    if distance <= tolerance:
        return empty, dict(detail, reference_reason='mission_goal_reached_hold')
    direction = mission/distance
    if not available:
        if not cfg.get('no_path_scout_enabled', False):
            return empty, dict(detail, reference_reason='path_endpoint_hold')
        length = min(distance, float(cfg.get('lookahead_m', 35.)))
        line = np.array([anchor, anchor+length*direction])
        detail.update(aircraft_only_scout_line=True, reference_source='no_path_mission_direction',
            reference_reason='no_path_mission_direction', scout_line_xy=line.tolist())
    reviews = []
    anchor_s = path_coordinates(anchor, line)[0]
    for region in message.get('review_regions', []) or []:
        try:
            xy = np.asarray(region['xy'], float)
            stamp = float(region.get('stamp', region.get('review_stamp', message['stamp']-region.get('review_age_s', 0.))))
            value = float(region.get('value_s', region.get('weight', 1.)))
            age = float(now-stamp)
            if (xy.shape != (2,) or not np.isfinite(xy).all() or not np.isfinite([age, value]).all()
                    or region.get('goal_index', message.get('goal_index')) != message.get('goal_index')
                    or not -cfg.get('future_tolerance_s', .02) <= age <= cfg.get('review_region_ttl_s', 4.)):
                continue
            delta = xy-anchor; radius = float(np.linalg.norm(delta))
            if (radius <= 1e-6 or float(delta@direction) <= 0
                    or radius > cfg.get('lookahead_m', 35.)+cfg.get('corridor_m', 3.)
                    or (available and path_coordinates(xy, line)[0] <= anchor_s)):
                continue
            reviews.append((value, radius, str(region.get('review_id', region.get('id', 'cut'))), xy))
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
    if reviews:
        _, _, identity, xy = min(reviews, key=lambda r:(-r[0], r[1], r[2]))
        detail.update(scout_review_id=identity, scout_review_xy=xy.tolist(), cut_target_xy=xy.tolist())
    return line, detail


def task_axis_target(anchor, center, tangent, lead, reference, cfg):
    """Move only sideways from the canonical ahead center; clamp short ends."""
    goal = np.asarray(reference['mission_goal_xy'], float)
    axis = goal-np.asarray(anchor)[:2]; axis /= max(float(np.linalg.norm(axis)), 1e-9)
    side = np.array([-tangent[1], tangent[0]])
    cut = reference.get('cut_target_xy')
    requested = 0. if cut is None else float((np.asarray(cut)-center)@side)
    limit = max(0., float(cfg.get('task_axis_max_cut_lateral_m', 3.)))
    clamped = bool(lead['endpoint_limited'])
    lateral = 0. if clamped else float(np.clip(requested, -limit, limit))
    return center+lateral*side, dict(
        mission_axis_direction_xy=axis.tolist(), mission_axis_origin_xy=np.asarray(anchor)[:2].tolist(),
        reference_target_xy=np.asarray(center).tolist(),
        forward_lead_basis='path_arclength' if reference['ground_path_available'] else 'mission_goal_projection',
        effective_lead_m=lead['available_lead_m'], endpoint_clamped=clamped,
        remaining_reference_m=max(0., lead['total_path_m']-lead['path_anchor_s_m']),
        cut_lateral_requested_m=requested, cut_lateral_applied_m=lateral,
        avoidance_unreachable_reason=None)


def task_axis_outcome(anchor, position, final, waypoint, line, route, detail):
    """Separate actual aircraft, final objective and temporary detour geometry."""
    axis = np.asarray(detail['mission_axis_direction_xy'])
    side = np.array([-axis[1], axis[0]])
    anchor = np.asarray(anchor)[:2]; final = np.asarray(final); waypoint = np.asarray(waypoint)
    lead = float((final[:2]-anchor)@axis)
    path_ahead = path_coordinates(final, line)[0]-path_coordinates(anchor, line)[0]
    attained = path_ahead if detail['forward_lead_basis'] == 'path_arclength' else lead
    shortfall = max(0., detail['effective_lead_m']-attained)
    detour = bool(len(route) > 2)
    return dict(mission_axis_lead_m=lead, mission_axis_lateral_m=float((final[:2]-anchor)@side),
        mission_axis_air_lead_m=float((np.asarray(position)[:2]-anchor)@axis),
        mission_axis_waypoint_lead_m=float((waypoint[:2]-anchor)@axis), path_ahead_m=float(path_ahead),
        detour_active=detour, intermediate_waypoint_backtracks=bool(detour and float((waypoint[:2]-np.asarray(position)[:2])@axis)<-.05),
        forward_lead_shortfall_m=shortfall,
        avoidance_unreachable_reason='requested_forward_lead_unreachable' if shortfall > .1 else None)


def path_coordinates(xy, line):
    """Nearest path arclength, lateral distance, and tangent in world XY."""
    line = clean_path(line)
    if len(line) < 2:
        raise ValueError('A route needs two distinct points')
    delta = np.diff(line, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    starts = np.r_[0., np.cumsum(lengths)[:-1]]
    fraction = np.clip(np.sum((np.asarray(xy)[:2]-line[:-1])*delta, axis=1)/lengths**2, 0., 1.)
    closest = line[:-1]+fraction[:, None]*delta
    i = int(np.argmin(np.linalg.norm(closest-np.asarray(xy)[:2], axis=1)))
    tangent = delta[i]/lengths[i]
    offset = np.asarray(xy)[:2]-closest[i]
    along = float(starts[i]+fraction[i]*lengths[i])
    if (i == 0 and fraction[i] == 0.) or (i == len(lengths)-1 and fraction[i] == 1.):
        along += float(offset@tangent)
    return along, float(offset@np.array([-tangent[1], tangent[0]])), tangent


def path_progress(xy, line):
    """Batch arclength for bounded ground demand; avoid per-cell Python fits."""
    line = clean_path(line)
    delta = np.diff(line, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if not len(lengths):
        return np.zeros(len(xy))
    starts = np.r_[0., np.cumsum(lengths)[:-1]]
    result = []
    for chunk in np.array_split(np.asarray(xy), max(1, int(np.ceil(len(xy)/256)))):
        offset = chunk[:, None, :]-line[:-1]
        fraction = np.clip(np.sum(offset*delta, axis=2)/lengths**2, 0., 1.)
        residual = offset-fraction[:, :, None]*delta
        nearest = np.argmin(np.sum(residual**2, axis=2), axis=1)
        result.append(starts[nearest]+fraction[np.arange(len(chunk)), nearest]*lengths[nearest])
    return np.concatenate(result)


def path_at_distance(line, distance):
    line = clean_path(line)
    if len(line) < 2:
        raise ValueError('A route needs two distinct points')
    lengths = np.linalg.norm(np.diff(line, axis=0), axis=1)
    ends = np.cumsum(lengths)
    distance = float(np.clip(distance, 0., ends[-1]))
    i = min(int(np.searchsorted(ends, distance, side='right')), len(lengths)-1)
    start = 0. if i == 0 else ends[i-1]
    tangent = (line[i+1]-line[i])/lengths[i]
    return line[i]+(distance-start)*tangent, tangent


def forward_path_target(message, anchor, speed, cfg):
    """Lead accounts for total delivery delay; never extends beyond a path end."""
    line = clean_path(message['path_xy'])
    along, lateral, _ = path_coordinates(anchor, line)
    total = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    delay = max(0., float(cfg.get('forward_delay_s', cfg.get('pipeline_allowance_s', 2.5))))
    requested = max(float(cfg.get('forward_min_lead_m', 8.)),
                    max(0., speed)*delay+float(cfg.get('forward_lead_margin_m', 2.)))
    requested = min(requested, float(cfg.get('forward_max_lead_m', 18.)))
    target_s = min(total, along+requested)
    target, tangent = path_at_distance(line, target_s)
    return target, tangent, dict(path_anchor_s_m=along, path_target_s_m=target_s,
        requested_lead_m=requested, available_lead_m=max(0., target_s-along),
        total_path_m=total, anchor_lateral_m=lateral, delivery_allowance_s=delay,
        delivery_distance_m=max(0., speed)*delay,
        delivery_lead_sufficient=bool(target_s-along+1e-6 >= max(0., speed)*delay),
        endpoint_limited=bool(total-along < requested))


class FormationChannel:
    """Intermittent position-only safety exchange, separate from view planning."""
    def __init__(self, cfg):
        self.cfg, self.message = cfg, None
        self.events = []

    def update(self, ground, air, now, yaw=None):
        size = 0
        if self.message is None or now-self.message['stamp'] >= self.cfg['formation_period_s']:
            velocity = np.zeros(3)
            if self.message is not None:
                dt = max(now-self.message['stamp'], 1e-6)
                velocity[:2] = (np.asarray(ground)[:2]-np.asarray(self.message['ground'])[:2])/dt
                speed = np.linalg.norm(velocity[:2])
                velocity *= min(1., self.cfg['ground_speed_bound_m_s']/max(speed, 1e-9))
            wire = json_bytes(dict(stamp=now, ground=np.asarray(ground).tolist(), air=np.asarray(air).tolist(),
                                   ground_velocity=velocity.tolist(), yaw=0. if yaw is None else float(yaw)))
            self.message = json.loads(wire)
            size = len(wire)
            self.events.append(dict(bytes=size, **self.message))
        return self.message, size

    def constrain(self, ground, air, target, now):
        msg = self.message
        age = max(0., now-msg['stamp'])
        ground_anchor, air_anchor = np.asarray(msg['ground']), np.asarray(msg['air'])
        if self.cfg.get('forward_formation', False):
            heading = np.array([math.cos(msg['yaw']), math.sin(msg['yaw'])])
            # Each vehicle uses its own position and the received counterpart.
            # Forward separation is allowed. Stale aircraft position is bounded
            # by the declared speed; no live counterpart position is used here.
            lag_bound = float((np.asarray(ground)[:2]-air_anchor[:2])@heading
                              + age*self.cfg['air_speed_bound_m_s'])
            predicted_ground = ground_anchor[:2]+np.asarray(msg['ground_velocity'])[:2]*age
            corrected = np.asarray(target).copy()
            lead = float((corrected[:2]-predicted_ground)@heading)
            minimum = self.cfg.get('minimum_lead_m', 3.)
            if not self.cfg.get('preserve_safe_waypoint',False):
                corrected[:2] += max(0., minimum-lead)*heading
            return corrected, lag_bound >= self.cfg.get('lag_hold_m', 1.), dict(
                stamp=msg['stamp'], message_age_s=age, longitudinal_lag_bound_m=lag_bound,
                recovering=bool(lag_bound >= self.cfg.get('lag_hold_m', 1.)),
                policy='forward separation permitted; conservative stale-position lag bound')
        # Each side uses its own live position and the OTHER side's stale message.
        air_bound = np.linalg.norm(air[:2]-ground_anchor[:2])+age*self.cfg['ground_speed_bound_m_s']
        ground_bound = np.linalg.norm(ground[:2]-air_anchor[:2])+age*self.cfg['air_speed_bound_m_s']
        corrected = np.asarray(target).copy()
        offset = corrected[:2]-ground_anchor[:2]
        permitted = max(0., self.cfg['formation_soft_m']-self.cfg['formation_margin_m']
                        -(age+self.cfg['formation_horizon_s'])*self.cfg['ground_speed_bound_m_s'])
        norm = np.linalg.norm(offset)
        if norm > permitted:
            corrected[:2] = ground_anchor[:2]+offset*permitted/max(norm, 1e-9)
        recovering = air_bound >= self.cfg['formation_soft_m']
        if recovering: corrected[:2] = ground_anchor[:2]
        return corrected, ground_bound >= self.cfg['formation_soft_m'], dict(
            stamp=msg['stamp'], message_age_s=age, aircraft_separation_bound_m=float(air_bound),
            ground_separation_bound_m=float(ground_bound), recovering=bool(recovering),
            permitted_target_radius_m=float(permitted))


class CatchUpMode:
    """Aircraft-only hysteresis using received ground telemetry and own pose."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.active = False
        self.recovered_since = None
        self.transition = 0

    def update(self, message, air, now):
        c = self.cfg
        if message is None:
            return None, dict(active=self.active, reason='missing_formation_message', valid=False)
        age = max(0., now-message['stamp'])
        velocity = np.asarray(message['ground_velocity'], float)
        anchor = np.asarray(message['ground'], float).copy()
        anchor[:2] += velocity[:2]*age
        heading = np.array([math.cos(message['yaw']), math.sin(message['yaw'])])
        lag = float((anchor[:2]-np.asarray(air)[:2])@heading)
        separation = float(np.linalg.norm(anchor[:2]-np.asarray(air)[:2]))
        before = self.active
        valid = age <= c.get('catchup_message_ttl_s', .5)
        if c.get('forward_scout_enabled', False):
            valid &= now-message['stamp'] >= -c.get('future_tolerance_s', .02)
        if valid and not self.active and (lag > c.get('catchup_enter_lag_m', 3.) or
                (lag > 0 and separation > c.get('catchup_enter_distance_m', 8.))):
            self.active = True
        recovered = valid and lag <= c.get('catchup_exit_lag_m', .5) and separation <= c.get('catchup_exit_distance_m', 3.)
        if c.get('forward_scout_enabled', False):
            lateral = abs(float((np.asarray(air)[:2]-anchor[:2])@np.array([-heading[1], heading[0]])))
            recovered = valid and lag <= -c.get('forward_recovered_lead_m', .5) and lateral <= c.get('forward_recovered_lateral_m', 5.)
        if self.active and recovered:
            if self.recovered_since is None: self.recovered_since = now
            if now-self.recovered_since >= c.get('catchup_recovery_dwell_s', 1.): self.active = False
        else:
            self.recovered_since = None
        if before != self.active: self.transition += 1
        anchor[:2] += velocity[:2]*c.get('catchup_prediction_s', .8)
        anchor[:2] += heading*c.get('catchup_lead_m', 1.5)
        return anchor, dict(active=self.active, valid=valid, lag_m=lag, separation_m=separation,
            message_age_s=age, transition=self.transition, reason='catchup' if self.active else 'scout',
            ground_control_affected=False)


def catchup_waypoint(position, target, obstacles, radius):
    """Short own-LiDAR detour graph; every outgoing velocity is checked again."""
    from .flight_views import reachable_views
    position, target = np.asarray(position), np.asarray(target).copy()
    delta = target-position
    target[:2] = position[:2]+delta[:2]*min(1., 6./max(np.linalg.norm(delta[:2]), 1e-9))
    nodes = [target]
    for distance in [2., 4.]:
        for angle in np.linspace(0, 2*np.pi, 16, endpoint=False):
            nodes.append(np.array([position[0]+distance*np.cos(angle), position[1]+distance*np.sin(angle), target[2]]))
    nodes = np.asarray(nodes)
    routes, length = reachable_views(position, nodes, cKDTree(obstacles), radius)
    # A fallback must make progress toward the intercept; never retain an old
    # sensing waypoint merely because it is geometrically safe.
    feasible = [i for i,r in enumerate(routes) if r is not None and
                np.linalg.norm(nodes[i,:2]-target[:2]) < np.linalg.norm(position[:2]-target[:2])]
    if not feasible: return position.copy(), dict(reason='no_reachable_intercept', route=None)
    best = min(feasible, key=lambda i:np.linalg.norm(nodes[i]-target)+.15*length[i])
    route = routes[best]
    waypoint = next((p for p in route[1:] if np.linalg.norm(p-position)>.5), route[-1])
    return waypoint, dict(reason='reachable_intercept', route=route.tolist())


class ForwardScoutTarget:
    """Fast path-ahead objective from serialized telemetry and OWN LiDAR.

    The returned point is still an objective. The caller must run its existing
    measured-motion aerial_velocity, scan-age and altitude guards afterwards.
    A view contributes a bounded lateral preference, never an old world route.
    """
    def __init__(self, cfg, flight):
        self.cfg, self.flight = cfg, flight
        self.catchup = CatchUpMode(dict(cfg, forward_scout_enabled=True))
        self.free_flight = None
        if flight.get('free_3d'):
            from .free_flight import FreeFlightPlanner
            self.free_flight = FreeFlightPlanner(flight)
        self.terrain = None
        self.terrain_stamp = -np.inf
        self.terrain_position = None
        self.goal_index = None

    def _hold(self, position, yaw, reason, status, **detail):
        if self.cfg.get('task_axis_scout_enabled', False):
            for key in ('mission_axis_lead_m', 'mission_axis_lateral_m', 'mission_axis_air_lead_m',
                        'mission_axis_waypoint_lead_m', 'path_ahead_m', 'cut_target_xy', 'avoidance_unreachable_reason'):
                detail.setdefault(key, None)
            detail.update(detour_active=False, intermediate_waypoint_backtracks=False)
            if 'mission_axis_direction_xy' in detail and 'mission_axis_origin_xy' in detail:
                axis = np.asarray(detail['mission_axis_direction_xy'])
                delta = np.asarray(position)[:2]-detail['mission_axis_origin_xy']
                lead = float(delta@axis)
                detail.update(mission_axis_lead_m=lead, mission_axis_air_lead_m=lead,
                    mission_axis_waypoint_lead_m=lead,
                    mission_axis_lateral_m=float(delta@np.array([-axis[1], axis[0]])))
        return np.asarray(position, float).copy(), float(yaw), np.zeros(3), dict(
            reason=reason, valid=False, catchup=status, target_source='own_position',
            forward_target=None, ground_control_affected=False, **detail)

    def _terrain(self, points, position, now):
        points = np.asarray(points, float).reshape(-1, 3)
        if not len(points) or not np.isfinite(points).all():
            self.terrain = None
            return None
        period = self.cfg.get('forward_terrain_period_s', .5)
        if (self.terrain is not None and 0 <= now-self.terrain_stamp < period
                and np.linalg.norm(position-self.terrain_position) < 2.):
            return self.terrain
        radius = self.cfg.get('forward_terrain_radius_m', 40.)
        local = points[np.linalg.norm(points[:, :2]-position[:2], axis=1) <= radius]
        hag, supported = lower_surface(local-position, workers=self.cfg.get('geometry_workers', 1))
        low = supported & (hag >= -.35) & (hag <= .4)
        if not low.any():
            self.terrain = None
            return None
        self.terrain = (cKDTree(local[low, :2]), local[low, 2]+hag[low], cKDTree(points))
        self.terrain_stamp, self.terrain_position = float(now), position.copy()
        return self.terrain

    def command(self, task, formation, air_xyz, obstacle_xyz, now, view=None):
        from .flight_views import reachable_views
        position = np.asarray(air_xyz, float)
        if position.shape != (3,) or not np.isfinite(position).all() or not np.isfinite(now):
            raise ValueError('Finite own aircraft pose and timestamp required')
        status = dict(active=self.catchup.active, valid=False, reason='missing_formation_message')
        yaw = 0.
        if formation is None:
            return self._hold(position, yaw, 'missing_formation_brake', status)
        try:
            ground = np.asarray(formation['ground'], float)
            velocity = np.asarray(formation['ground_velocity'], float).copy()
            yaw = float(formation['yaw']); age = float(now-formation['stamp'])
            good = (ground.shape == velocity.shape == (3,) and np.isfinite(ground).all()
                    and np.isfinite(velocity).all() and np.isfinite([yaw, age]).all())
        except (KeyError, TypeError, ValueError):
            good = False
        if not good:
            return self._hold(position, 0., 'invalid_formation_brake', status)
        if age < -self.cfg.get('future_tolerance_s', .02) or age > self.cfg.get('catchup_message_ttl_s', .5):
            return self._hold(position, yaw, 'stale_or_future_formation_brake', status, formation_age_s=age)
        speed = float(np.linalg.norm(velocity[:2]))
        velocity *= min(1., self.cfg.get('ground_speed_bound_m_s', 6.)/max(speed, 1e-9))
        speed = float(np.linalg.norm(velocity[:2]))
        anchor = ground+velocity*max(0., age)
        initial_fallback = task is None
        task_axis_mode = self.cfg.get('task_axis_scout_enabled', False)
        if task is None:
            # The first map can precede the first task publication. Patrol uses
            # a fresh heading until a real path arrives, with own clear routing.
            heading = np.array([math.cos(yaw), math.sin(yaw)])
            task = dict(stamp=now, goal_index=-1, yaw=yaw,
                path_xy=[anchor[:2].tolist(), (anchor[:2]+self.cfg.get('forward_max_lead_m', 18.)*heading).tolist()])
            if task_axis_mode:
                task.update(goal_xy=task['path_xy'][-1], ground_path_available=False)
        try:
            task_age = float(now-task['stamp'])
            line = clean_path(task['path_xy'])
            if not np.isfinite(task_age):
                raise ValueError('Nonfinite task time')
        except (KeyError, TypeError, ValueError):
            return self._hold(position, yaw, 'invalid_task_brake', status)
        if task_age < -self.cfg.get('future_tolerance_s', .02) or task_age > self.cfg.get('forward_path_ttl_s', 2.5):
            return self._hold(position, yaw, 'stale_or_future_path_brake', status, task_age_s=task_age)
        reference_detail = {}
        if self.cfg.get('no_path_scout_enabled', False) or task_axis_mode:
            line, reference_detail = scout_reference(task, anchor, self.cfg, now)
        if len(line) < 2:
            return self._hold(position, yaw, reference_detail.get('reference_reason', 'path_endpoint_hold'),
                dict(status, valid=True), **reference_detail)
        motion_task = dict(task, path_xy=line.tolist()) if reference_detail else task
        final_xy, tangent, detail = forward_path_target(motion_task, anchor, speed, self.cfg)
        detail.update(reference_detail)
        if task_axis_mode:
            final_xy, axis_detail = task_axis_target(anchor, final_xy, tangent, detail, reference_detail, self.cfg)
            detail.update(axis_detail)
        # Catchup uses the local route direction, so a turning ground vehicle
        # does not relabel an aircraft on the next route segment as behind.
        anchor_s, _, anchor_tangent = path_coordinates(anchor, line)
        air_s, lateral, _ = path_coordinates(position, line)
        status_message = dict(formation, yaw=math.atan2(anchor_tangent[1], anchor_tangent[0]))
        _, status = self.catchup.update(status_message, position, now)
        if not status['valid']:
            return self._hold(position, yaw, 'stale_catchup_message_brake', status)
        yaw = math.atan2(tangent[1], tangent[0])
        if reference_detail.get('scout_review_xy') is not None:
            aim = np.asarray(reference_detail['scout_review_xy'])-final_xy
            if np.linalg.norm(aim) > 1.:
                yaw = math.atan2(aim[1], aim[0])
        if self.free_flight is not None:
            if task_axis_mode:
                mission=np.asarray(detail['mission_goal_xy'])-anchor[:2]
                distance=float(np.linalg.norm(mission));axis=mission/max(distance,1e-9)
                lead=min(distance,float(detail['requested_lead_m']))
                final_xy=anchor[:2]+lead*axis
                yaw=math.atan2(axis[1],axis[0])
                detail.update(reference_target_xy=final_xy.tolist(),forward_lead_basis='mission_goal_projection',
                    effective_lead_m=lead,endpoint_limited=distance<float(detail['requested_lead_m']),
                    endpoint_clamped=distance<float(detail['requested_lead_m']),air_objective_independent_of_ground_detour=True)
            preferred=np.r_[final_xy,anchor[2]-self.flight.get('nominal_relative_height_m',2.5)]
            request=task.get('rescue_request',{})
            rescue=False
            if view and view.get('target') is not None:
                view_target=np.asarray(view['target'],float);view_age=now-view.get('stamp',-np.inf)
                rescue=(self.cfg.get('no_path_rescue_enabled') and request.get('active')
                    and view.get('goal_index')==task.get('goal_index') and view.get('rescue_request_id')==request.get('id')
                    and view_target.shape==(3,) and np.isfinite(view_target).all()
                    and -self.cfg.get('future_tolerance_s',.02)<=view_age<=self.cfg.get('forward_view_ttl_s',2.5))
                if rescue:
                    preferred=view_target.copy();yaw=float(view.get('yaw',yaw))
                    detail.update(rescue_request_id=request['id'],rescue_view_selected=True)
            waypoint,flight_detail=self.free_flight.command(position,preferred,obstacle_xyz,now,
                key=(task.get('goal_index'),request.get('id') if rescue else None),anchor=anchor)
            route=flight_detail.get('route')
            detail['free_flight']=flight_detail
            if route is None:
                detail['avoidance_unreachable_reason']=flight_detail['reason']
                return self._hold(position,yaw,flight_detail['reason'],status,**detail)
            route=np.asarray(route);final=route[-1]
            feedforward=np.r_[velocity[:2],0.] if len(route)==2 and not detail['endpoint_limited'] and not rescue else np.zeros(3)
            if task_axis_mode:detail.update(task_axis_outcome(anchor,position,final,waypoint,line,route,detail))
            detail.update(reason='no_path_3d_inspection' if rescue else ('forward_3d_catchup' if status['active'] else 'forward_3d_patrol'),
                valid=True,catchup=status,initial_heading_fallback=initial_fallback,
                target_source='own_lidar_free_3d_route',forward_target=final.tolist(),route=route.tolist(),
                route_waypoint=waypoint.tolist(),air_path_lead_m=air_s-anchor_s,air_path_lateral_m=lateral,
                ground_anchor=anchor.tolist(),ground_speed_m_s=speed,feedforward=feedforward.tolist(),
                task_age_s=task_age,formation_age_s=age,ground_control_affected=False,
                fixed_height_constraint=False,ground_support_constraint=False,
                clearance_scope='All own-LiDAR returns; fresh scan and complete measured-motion braking checked again')
            self.goal_index=task.get('goal_index')
            return waypoint.copy(),yaw,feedforward,detail
        terrain = self._terrain(obstacle_xyz, position, now)
        if terrain is None:
            if task_axis_mode:
                detail['avoidance_unreachable_reason'] = 'no_own_ground_support'
            return self._hold(position, yaw, 'no_own_ground_support', status, **detail)
        low_tree, ground_heights, obstacle_tree = terrain
        lateral_preference = detail['cut_lateral_applied_m'] if task_axis_mode else 0.
        view_valid = False
        if view and view.get('target') is not None:
            try:
                view_age = float(now-view.get('stamp', -np.inf))
                view_target = np.asarray(view['target'], float)
                view_valid = (view_target.shape == (3,) and np.isfinite(view_target).all()
                    and -self.cfg.get('future_tolerance_s', .02) <= view_age <= self.cfg.get('forward_view_ttl_s', 2.5))
            except (TypeError, ValueError):
                view_valid = False
        if view_valid and not reference_detail.get('aircraft_only_scout_line', False):
            if ('goal_index' in view and view.get('goal_index') == task.get('goal_index')
                    and view.get('stamp', -np.inf) >= task['stamp']-self.cfg.get('forward_view_ttl_s', 2.5)
                    and self.goal_index in (None, task.get('goal_index'))):
                if not task_axis_mode:
                    _, offset, _ = path_coordinates(view_target[:2], line)
                    lateral_preference = float(np.clip(offset, -self.cfg.get('forward_side_m', 3.), self.cfg.get('forward_side_m', 3.)))
                elif detail.get('cut_target_xy') is None and not detail['endpoint_clamped']:
                    _, offset, _ = path_coordinates(view_target[:2], line)
                    limit = self.cfg.get('task_axis_max_cut_lateral_m', 3.)
                    lateral_preference = float(np.clip(offset, -limit, limit))
                    final_xy = np.asarray(detail['reference_target_xy'])+lateral_preference*np.array([-tangent[1], tangent[0]])
                    detail['view_lateral_applied_m'] = lateral_preference
                if isinstance(view.get('yaw'), (int, float)) and np.isfinite(view['yaw']):
                    yaw = float(view['yaw'])
        rescue_view=(self.cfg.get('no_path_rescue_enabled') and view_valid
            and task.get('rescue_request',{}).get('active')
            and view.get('rescue_request_id')==task['rescue_request']['id']
            and view.get('goal_index')==task.get('goal_index'))
        if rescue_view:
            final_xy=view_target[:2].copy()
            lateral_preference=0.
            if isinstance(view.get('yaw'),(int,float)) and np.isfinite(view['yaw']):yaw=float(view['yaw'])
            detail.update(rescue_request_id=task['rescue_request']['id'],rescue_view_selected=True)
        self.goal_index = task.get('goal_index')
        if not task_axis_mode:
            final_xy = final_xy+lateral_preference*np.array([-tangent[1], tangent[0]])
        agl = float(self.flight.get('agl_m', 3.))
        support_radius = self.cfg.get('forward_ground_support_m', 1.5)

        def supported_target(xy):
            if task_axis_mode and detail['endpoint_clamped'] and not rescue_view:
                terminal_tangent = (line[-1]-line[-2])/np.linalg.norm(line[-1]-line[-2])
                if float((np.asarray(xy)-line[-1])@terminal_tangent) > 1e-6:
                    return None
            distance, nearest = low_tree.query(np.asarray(xy))
            return np.r_[xy, ground_heights[nearest]-agl] if distance <= support_radius else None

        final = supported_target(final_xy)
        route = None
        if final is not None:
            distance = float(np.linalg.norm(final-position))
            probe = position+(final-position)*np.linspace(0., 1., max(2, int(math.ceil(distance/.2))+1))[:, None]
            if not np.isfinite(obstacle_tree.query(probe, distance_upper_bound=self.flight['radius_m']+.1)[0]).any():
                route = np.array([position, final])
        if route is None:
            # Route nodes are geometry checked; intermediate detours may be
            # lateral or behind. Endpoints must advance the ground route.
            nodes, progress = [], []
            distances = np.unique(np.r_[np.arange(min(air_s, anchor_s), detail['path_target_s_m'], 3.), detail['path_target_s_m']])
            for along in distances:
                center, direction = path_at_distance(line, along)
                side = np.array([-direction[1], direction[0]])
                side_limit = self.cfg.get('task_axis_max_cut_lateral_m', 3.) if task_axis_mode else 3.
                for offset in [lateral_preference, -side_limit, 0., side_limit]:
                    candidate = supported_target(center+offset*side)
                    if candidate is not None:
                        nodes.append(candidate);progress.append(float(along))
            # A local ring lets a vehicle initially off the route regain it.
            for radius in ([3., 6.] if task_axis_mode else [3.]):
                for angle in np.linspace(0., 2*np.pi, 12, endpoint=False):
                    candidate = supported_target(position[:2]+radius*np.array([math.cos(angle), math.sin(angle)]))
                    if candidate is not None:
                        nodes.append(candidate);progress.append(-np.inf)
            if nodes:
                routes, length = reachable_views(position, nodes, obstacle_tree, self.flight['radius_m'])
                possible = [i for i, r in enumerate(routes) if r is not None and
                    progress[i]-anchor_s >= min(1., detail['available_lead_m']) and progress[i]-anchor_s > .05]
                if task_axis_mode and detail['endpoint_clamped']:
                    possible = [i for i in possible if abs(path_coordinates(nodes[i], line)[1]) <= .05]
                if possible:
                    best = min(possible, key=lambda i: np.linalg.norm(nodes[i][:2]-final_xy)+.1*length[i])
                    final, route = nodes[best], routes[best]
        if route is None:
            if task_axis_mode:
                detail['avoidance_unreachable_reason'] = 'no_observed_clear_forward_route'
            return self._hold(position, yaw, 'no_observed_clear_forward_route', status,
                              requested_forward_xy=final_xy.tolist(), **detail)
        waypoint = next((p for p in route[1:] if np.linalg.norm(p-position) > .6), route[-1])
        selected_s, _, selected_tangent = path_coordinates(final, line)
        feedforward = np.r_[speed*selected_tangent, 0.]
        # Fixed intermediate bends and a terminal endpoint have no translational
        # feedforward. Moving the waypoint's horizon would cut their corner.
        if len(route) > 2 or detail['endpoint_limited'] or rescue_view:
            feedforward[:] = 0.
        if task_axis_mode:
            detail.update(task_axis_outcome(anchor, position, final, waypoint, line, route, detail))
        detail.update(reason='forward_catchup' if status['active'] else 'forward_path_patrol',
            valid=True, catchup=status, initial_heading_fallback=initial_fallback,
            target_source='own_lidar_supported_route_ahead', forward_target=final.tolist(),
            route=route.tolist(), route_waypoint=waypoint.tolist(), selected_lead_m=selected_s-anchor_s,
            air_path_lead_m=air_s-anchor_s, air_path_lateral_m=lateral,
            ground_anchor=anchor.tolist(), ground_speed_m_s=speed, feedforward=feedforward.tolist(),
            task_age_s=task_age, formation_age_s=age, terrain_age_s=now-self.terrain_stamp,
            requested_agl_m=agl, lateral_preference_m=lateral_preference, ground_control_affected=False,
            clearance_scope='own observed point cloud; fresh scan and braking rechecked by aerial_velocity')
        if rescue_view:detail.update(reason='no_path_cut_inspection',target_source='requested_cut_view_rechecked_by_own_lidar')
        return waypoint.copy(), yaw, feedforward, detail


class TaskChannel:
    def __init__(self, cfg):
        self.cfg = cfg
        self.message = None
        self.bytes = 0
        self.events = []
        self.rescue_count=0
        self.rescue_request=None

    def update(self, position, yaw, goal, path, now, goal_index, snapshot=None, *, measured_speed=None):
        old = self.message
        due = old is None or old['goal_index'] != goal_index or now-old['stamp'] >= self.cfg['metadata_period_s']
        if self.cfg.get('forward_scout_enabled', False):
            # A new ground publication owns a new path, including cut-review
            # demand. It does not wait for the low-rate observation sender.
            due = old is None or now > old['stamp'] or old['goal_index'] != goal_index
        if not due: return self.message
        if self.cfg['mode'] == 'decision':
            from .decision_scout import build_message
            if snapshot is None or 'navigation_grid' not in snapshot:
                raise ValueError('Decision policy needs a ground-side local grid')
            speed = 0. if old is None else np.linalg.norm(np.asarray(position)[:2]-np.asarray(old['position'])[:2])/max(now-old['stamp'], 1e-6)
            if measured_speed is not None:
                speed = abs(float(measured_speed))
            msg = build_message(snapshot['navigation_grid'], np.asarray(position), yaw, goal, path,
                now, goal_index, self.cfg, float(np.clip(speed,0.,self.cfg['ground_speed_bound_m_s'])))
            if self.cfg.get('no_path_rescue_enabled'):
                active=not bool(len(path)) and np.linalg.norm(np.asarray(goal)-np.asarray(position)[:2])>self.cfg.get('decision_goal_tolerance_m',1.)
                if active:
                    if self.rescue_request is None or self.rescue_request['goal_index']!=goal_index:
                        self.rescue_count+=1
                        self.rescue_request=dict(id=f'{goal_index}:{self.rescue_count}',goal_index=int(goal_index),
                            started_simulation_s=float(now),start_position=np.asarray(position).tolist(),active=True)
                    msg['rescue_request']=dict(self.rescue_request,age_s=float(now-self.rescue_request['started_simulation_s']))
                else:self.rescue_request=None
            wire = json_bytes(msg)
            self.message = json.loads(wire); self.bytes += len(wire)
            self.events.append(dict(stamp=now,bytes=len(wire),sha256=hashlib.sha256(wire).hexdigest(),message=self.message))
            return self.message
        msg = task_message(position, yaw, goal, path, now, goal_index, self.cfg)
        if self.cfg.get('arrival_aware', False):
            speed = 0. if old is None else np.linalg.norm(np.asarray(position)[:2]-np.asarray(old['position'])[:2])/max(now-old['stamp'], 1e-6)
            if measured_speed is not None:
                speed = abs(float(measured_speed))
            msg['speed_m_s'] = float(np.clip(speed, 0., self.cfg['ground_speed_bound_m_s']))
        if self.cfg['mode'] == 'request':
            if snapshot is None: raise ValueError('Request mode needs a ground-side map')
            msg['requests'] = request_regions(snapshot, msg, self.cfg)
        if self.cfg.get('receiver_feedback', False):
            if snapshot is None: raise ValueError('Observation feedback needs a ground-side snapshot')
            msg['receiver_belief'] = receiver_belief(snapshot, msg, self.cfg)
        wire = json_bytes(msg)
        self.message = json.loads(wire)
        self.bytes += len(wire)
        self.events.append(dict(stamp=now, bytes=len(wire), sha256=hashlib.sha256(wire).hexdigest(), message=self.message))
        return self.message


def ray_visible(origin, targets, tree, cfg, mask=None):
    """Observed-point occlusion approximation; absent points do NOT prove free space."""
    delta = targets-origin
    length = np.linalg.norm(delta, axis=1)
    steps = max(2, int(np.ceil(min(float(length.max(initial=0)), 40)/cfg['ray_step_m'])))
    fractions = np.arange(1, steps+1)/(steps+1)
    # Keep the original sampling fractions (including masked-out target lengths).
    # Only valid ray samples can occlude; a bounded exact query answers precisely
    # the same < radius predicate without searching for distant nearest points.
    chosen = np.arange(len(targets)) if mask is None else np.flatnonzero(mask)
    rays = origin+delta[chosen, None]*fractions[None, :, None]
    valid = (length[chosen, None]*fractions > .6) & (length[chosen, None]*(1-fractions) > cfg['endpoint_margin_m'])
    blocked = np.zeros(valid.shape, bool)
    if valid.any():
        distances = tree.query(rays[valid], workers=1, distance_upper_bound=cfg['occlusion_radius_m'])[0]
        blocked[valid] = distances < cfg['occlusion_radius_m']
    result = np.ones(len(targets), bool); result[chosen] = ~blocked.any(1)
    return result


def camera_visible(targets, body_position, yaw_delta, camera_offset, camera_rotation, k, size=(1504, 960)):
    c, s = math.cos(yaw_delta), math.sin(yaw_delta)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    center = body_position+rz@camera_offset
    pc = (targets-center)@(rz@camera_rotation)
    z = pc[:, 2]
    uv = pc[:, :2]/np.maximum(z[:, None], 1e-8)
    uv = uv@k[:2, :2].T+k[:2, 2]
    return (z > .3) & (uv >= 0).all(1) & (uv < np.asarray(size)-1).all(1), center


def candidate_constraints(target, task_position, clearance, cfg, flight):
    separation = float(np.linalg.norm(np.asarray(target)[:2]-np.asarray(task_position)[:2]))
    in_task = not cfg.get('enforce_task_envelope', False) or separation <= cfg['candidate_max_separation_m']+1e-6
    return dict(task_separation_m=separation, inside_task_envelope=in_task,
                clearance_ok=clearance >= flight['radius_m'],
                feasible=bool(in_task and clearance >= flight['radius_m']))


class Scout:
    def __init__(self, cfg, flight):
        self.cfg, self.flight = cfg, flight
        self.last_target = None
        self.last_choice_s = -np.inf
        self.delivered = {}  # confirmed cells only; no access to a receiver map
        self.last_send_s = -np.inf
        self.last_ack_s = -np.inf
        self.last_attempt_position = None
        self.tokens = float(cfg['byte_budget_burst'])
        self.token_time = None
        self.surface_memory = {}
        self.pending_surfaces = None
        self.observation_count = 0
        self.local_gate = None
        if cfg.get('packet_selection') == 'local_observation':
            from .scout_value import LocalObservationGate
            self.local_gate = LocalObservationGate(cfg)

    def select_local_packet(self, own, acquisition, image_s):
        scan_ns = max((int(chunk['stamp_end_ns']) for chunk in acquisition['chunks']), default=0)
        value, signature = self.local_gate.evaluate(
            own['decoded_rgb'], own['image_health']['healthy'], own['geometry']['points_sensor_m'],
            own['probability'], scan_ns, image_s)
        ids = np.arange(len(own['body'])) if value['useful'] else np.empty(0, int)
        return ids, value, signature

    def _ground(self, own, xy):
        xyz = own['world']
        hag, supported = lower_surface(xyz-own['body_pose'][:3, 3], workers=self.cfg.get('geometry_workers', 1))
        low = supported & (hag >= -.35) & (hag <= .4)
        if not low.any(): return None
        d, index = cKDTree(xyz[low, :2]).query(xy)
        # Far extrapolation is explicitly an unknown hypothesis used ONLY for gain.
        z = xyz[low, 2][index]+hag[low][index]
        return z, d, own['probability'][low][index], hag, supported

    def plan(self, own, message, now):
        cfg = self.cfg
        position = own['body_pose'][:3, 3]
        if message is None or now-message['stamp'] > cfg['metadata_ttl_s']:
            return position.copy(), dict(reason='stale_task_hover', yaw=None, candidate_count=0)
        if cfg.get('forward_scout_enabled', False) and not (-cfg.get('future_tolerance_s', .02) <= now-message['stamp'] <= cfg.get('forward_path_ttl_s', 2.5)):
            return position.copy(), dict(reason='stale_or_future_task_hover', yaw=None, candidate_count=0)
        if cfg['mode'] == 'decision':
            from .decision_scout import plan_view
            return plan_view(self, own, message, now)
        if cfg['mode'] != 'request' and 'requests' in message:
            raise ValueError('Autonomous policy must not receive ground demands')
        if not cfg.get('receiver_feedback', False) and 'receiver_belief' in message:
            raise ValueError('Own-observation autonomy must not receive receiver belief')
        g = np.asarray(message['position'])
        yaw = message['yaw']
        heading = np.array([math.cos(yaw), math.sin(yaw)])
        side = np.array([-heading[1], heading[0]])
        xy, distance = corridor_samples(message, cfg)
        ground = self._ground(own, np.vstack([xy, position[:2], g[:2]]))
        if ground is None:
            return position.copy(), dict(reason='no_own_ground_support', yaw=yaw, candidate_count=0)
        z, support_distance, prob, _, _ = ground
        mode=cfg['mode']
        if mode in ['full','sparse_follow','fixed_side']:
            # A fixed formation does not consume visibility, novelty or view
            # utility. Keep its exact own-ground height and task prediction,
            # without constructing scores which this branch would discard.
            base_target=np.r_[g[:2],z[-1]-self.flight['agl_m']]
            if cfg.get('arrival_aware',False):
                lead=max(0.,now-message['stamp'])+cfg['planning_lead_s']
                base_target[:2]=path_position(message,lead,message.get('speed_m_s',0.))
            base_target[:2]+=cfg.get('follow_lead_m',0.)*heading
            if mode=='fixed_side':base_target[:2]+=cfg['fixed_side_m']*side
            return base_target,dict(reason=mode,yaw=yaw,candidate_count=1,
                ground_height_source='own_lidar',ground_support_distance_m=float(support_distance[-1]))
        surface = np.c_[xy, z[:-2]-.1]
        unknown = support_distance[:-2] > 1.5
        uncertainty = np.where(unknown, 1., entropy(prob[:-2]))
        tree = cKDTree(own['world'])
        virtual_ground = np.r_[g[:2], z[-1]-cfg['ground_sensor_height_m']]
        visible_g = ray_visible(virtual_ground, surface, tree, cfg)
        directions = surface[:, :2]-g[:2]
        front = (directions@heading)/np.maximum(np.linalg.norm(directions, axis=1), 1e-6) > math.cos(math.radians(50))
        blind_proxy = ~visible_g | ~front
        novelty = np.array([tuple(k) not in self.delivered or now-self.delivered[tuple(k)][0] > cfg['send_refresh_s']
                            for k in np.floor(surface/.5).astype(int)])
        priority = np.exp(-distance/cfg['corridor_m'])/(1+np.linalg.norm(directions, axis=1)/cfg['lookahead_m'])
        demand = priority*(.2+.8*blind_proxy)*(.3+.7*uncertainty)*(.15+.85*novelty)
        belief = message.get('receiver_belief')
        if belief is not None:
            if not np.allclose(xy, np.asarray(belief['xy'])):
                raise ValueError('Receiver belief and task corridor disagree')
            receiver_p = np.asarray(belief['probability'])
            observed = np.asarray(belief['observed'], bool)
            age = np.asarray(belief['age_s'])+max(0., now-belief['stamp'])
        else:
            receiver_p = np.full_like(prob[:-2], 1/24.)
            observed = ~blind_proxy & ~unknown
            age = np.full(len(xy), cfg.get('receiver_ttl_s', 30.))
        if cfg.get('arrival_aware', False):
            # Unseen aircraft surfaces have an uncertain, deliberately discounted
            # quality prior. Entropy reduction is a proxy, not expected accuracy.
            own_quality = np.where(unknown, .25, np.maximum(.1, 1-entropy(prob[:-2])))
            speed = max(cfg['ground_speed_floor_m_s'], message.get('speed_m_s', 0.))
            along = np.maximum(0., directions@heading)
            needed_in = along/speed
            expiry = np.maximum(0., cfg['receiver_ttl_s']-age)
            deadline = np.minimum(needed_in, np.where(observed, expiry, needed_in))
        if cfg['mode'] == 'request':
            weights = np.zeros(len(surface))
            for r in message.get('requests', []):
                weights = np.maximum(weights, r['weight']*np.exp(-np.sum((xy-r['xy'])**2, axis=1)/(2*r['radius']**2)))
            demand = weights*(.15+.85*novelty)
        own_yaw = math.atan2(own['body_pose'][1, 0], own['body_pose'][0, 0])
        camera_offset = own['camera_pose'][:3, 3]-position
        camera_rotation = own['camera_pose'][:3, :3]
        # Ground height is derived exclusively from the aircraft's native scan.
        base_target = np.r_[g[:2], z[-1]-self.flight['agl_m']]
        if cfg.get('arrival_aware', False):
            lead = max(0., now-message['stamp'])+cfg['planning_lead_s']
            base_target[:2] = path_position(message, lead, message.get('speed_m_s', 0.))
        mode = cfg['mode']
        candidates = [np.r_[position[:2], z[-2]-self.flight['agl_m']]]
        dense=cfg.get('dense_reachable_views',False)
        if dense:
            for radius in cfg.get('candidate_radii_m',[2.,4.,6.,8.,10.,12.]):
                for angle in np.linspace(0,2*np.pi,cfg.get('candidate_directions',24),endpoint=False):
                    delta=radius*(math.cos(angle)*heading+math.sin(angle)*side)
                    for dz in cfg.get('candidate_height_offsets_m',[0.,-.4,.4]):
                        candidates.append(base_target+np.r_[delta,dz])
            if self.last_target is not None:
                for dx in [-.5,0.,.5]:
                    for dy in [-.5,0.,.5]:candidates.append(self.last_target+np.array([dx,dy,0.]))
            # Candidate heights follow the locally observed terrain, keeping
            # the same AGL band. No above-canopy escape is introduced.
            hag,supported=ground[-2:];low=supported&(hag>=-.35)&(hag<=.4)
            points=own['world'][low];heights=points[:,2]+hag[low]
            support_d,support_i=cKDTree(points[:,:2]).query(np.asarray(candidates)[:,:2])
            for j in range(len(candidates)):
                dz=candidates[j][2]-base_target[2]
                candidates[j][2]=heights[support_i[j]]-self.flight['agl_m']+np.clip(dz,-.4,.4)
            candidates=[p for p,d in zip(candidates,support_d) if d<=1.5 and np.linalg.norm(p[:2]-g[:2])<=cfg['candidate_max_separation_m']]
        else:
            for forward in cfg['candidate_forward_m']:
                for lateral in cfg['candidate_side_m']:
                    delta = forward*heading+lateral*side
                    if np.linalg.norm(delta) <= cfg['candidate_max_separation_m']:
                        candidates.append(base_target+np.r_[delta, 0.])
        if self.last_target is not None and np.linalg.norm(self.last_target[:2]-g[:2]) <= cfg['candidate_max_separation_m']:
            candidates.append(self.last_target.copy())
        routes=None
        if dense and candidates:
            from .flight_views import reachable_views
            routes,route_distance=reachable_views(position,candidates,tree,self.flight['radius_m'])
        rows = []
        for candidate_index,target in enumerate(candidates):
            travel = float(np.linalg.norm(target-position))
            route=None if routes is None else routes[candidate_index]
            if routes is not None and route is None:
                rows.append(dict(target=target.tolist(),feasible=False,score=None,reason='no_clear_route'))
                continue
            if route is not None:
                travel=float(route_distance[candidate_index]);clearance=self.flight['radius_m']
            else:
                trajectory = position+(target-position)*np.linspace(0, 1, max(2, int(travel/.2)+1))[:, None]
                clearance = float(tree.query(trajectory)[0].min())
            fov, camera = camera_visible(surface, target, yaw-own_yaw, camera_offset, camera_rotation, own['k'])
            visible = fov & ray_visible(camera, surface, tree, cfg, mask=fov)
            gain = float(np.sum(demand[visible])/max(np.sum(priority), 1e-6))
            switch = 0. if self.last_target is None else float(np.linalg.norm(target-self.last_target))
            score = gain-cfg['travel_penalty']*travel-cfg['switch_penalty']*min(switch, 2.)
            timing = {}
            constraint_center = g
            if cfg.get('arrival_aware', False):
                turn = abs(math.atan2(math.sin(yaw-own_yaw), math.cos(yaw-own_yaw)))/cfg['yaw_speed_rad_s']
                flight_eta = max((travel if dense else np.linalg.norm(target[:2]-position[:2]))/cfg['arrival_speed_m_s'],
                                 abs(target[2]-position[2])/self.flight['max_vertical_m_s'], turn)
                delivery_eta = flight_eta+cfg['pipeline_allowance_s']
                decay = 2.**(-delivery_eta/10.)
                predicted_receiver = receiver_p*decay+(1-decay)/24.
                future_known = observed & (age+delivery_eta < cfg['receiver_ttl_s'])
                fused = .5*(predicted_receiver+prob[:-2])
                reduction = np.maximum(0., entropy(predicted_receiver)-entropy(fused))
                information = np.where(future_known, reduction+.1*own_quality, own_quality)
                timely = np.where(delivery_eta <= deadline+cfg['deadline_slack_s'], 1., .15)
                demand_at_arrival = priority*information*timely*np.exp(-delivery_eta/cfg['value_horizon_s'])
                gain = float(demand_at_arrival[visible].sum()/max(priority.sum(), 1e-6))
                score = gain-cfg['switch_penalty']*min(switch, 2.)
                future_g = path_position(message, max(0., now-message['stamp'])+flight_eta, message.get('speed_m_s', 0.))
                constraint_center = np.r_[future_g, g[2]]
                timing = dict(flight_eta_s=float(flight_eta), delivery_eta_s=float(delivery_eta),
                    timely_visible_cells=int((visible & (delivery_eta<=deadline+cfg['deadline_slack_s'])).sum()),
                    late_visible_cells=int((visible & (delivery_eta>deadline+cfg['deadline_slack_s'])).sum()),
                    predicted_ground_xy=future_g.tolist())
            constraints = candidate_constraints(target, constraint_center, clearance, cfg, self.flight)
            if cfg.get('forward_formation', False):
                lead = float((target[:2]-g[:2])@heading)
                constraints['candidate_lead_m'] = lead
                constraints['feasible'] &= lead >= cfg.get('minimum_lead_m', 3.)
            feasible = constraints['feasible']
            rows.append(dict(target=target.tolist(), gain=gain, score=score if feasible else None,
                             clearance_m=clearance, visible_cells=int(visible.sum()), travel_m=travel,
                             route=None if route is None else route.tolist(), **constraints, **timing))
        feasible = [r for r in rows if r['feasible']]
        if not feasible:
            return position.copy(), dict(reason='no_feasible_task_view', yaw=yaw, candidates=rows, candidate_count=len(rows))
        selected = max(feasible, key=lambda r:r['score'])
        if self.last_target is not None and now-self.last_choice_s < cfg['min_dwell_s']:
            previous = [r for r in feasible if np.linalg.norm(np.asarray(r['target'])-self.last_target) < .01]
            if previous: selected = previous[0]
        target = np.asarray(selected['target'])
        if self.last_target is None or np.linalg.norm(target-self.last_target) > .1: self.last_choice_s = now
        self.last_target = target.copy()
        next_target=target
        if selected.get('route'):
            route=np.asarray(selected['route'])
            next_target=route[-1]
            for point in route[1:]:
                if np.linalg.norm(point-position)>.5:next_target=point;break
        return next_target, dict(reason=mode+'_view', yaw=yaw, selected=selected, candidates=rows,
                            candidate_count=len(rows), blind_proxy_cells=int(blind_proxy.sum()),
                            unknown_hypothesis_cells=int(unknown.sum()), demand_sum=float(demand.sum()),
                            own_ground_support_cells=int((~unknown).sum()),
                            feedback_used=belief is not None, feedback_stamp=None if belief is None else belief['stamp'],
                            input_contract='own_RGB_LiDAR + serialized_task/optional_belief + ACK; no_live_UGV_map_no_GT')

    def select(self, own, message, now):
        """Choose actual observed returns for sending, separately from view gain."""
        self.observation_count += 1
        if self.cfg['mode'] == 'full':
            return np.arange(len(own['body'])), dict(reason='all_returns', eligible=len(own['body']))
        stride = max(1, int(self.cfg.get('send_every_observations', 1)))
        if (self.observation_count-1) % stride:
            return np.empty(0, int), dict(reason='local_update_stride', observation=self.observation_count,
                                         stride=stride, selected=0)
        if message is None or now-message['stamp'] > self.cfg['metadata_ttl_s']:
            return np.empty(0, int), dict(reason='stale_task')
        xyz, p = own['world'], own['probability']
        transport = self.cfg.get('transport_policy', 'legacy')
        if transport == 'compact':
            return np.arange(len(xyz)), dict(reason='compact_all_returns', selected=len(xyz))
        if transport == 'temporal_only':
            ids = np.arange(len(xyz)) if now-self.last_send_s >= self.cfg['send_min_interval_s'] else np.empty(0, int)
            return ids, dict(reason='temporal_only', selected=len(ids))
        if transport in ['surface_refresh', 'delta']:
            # Select whole 0.2m cells, retaining ALL returns and native order.
            # No approximate representative replaces the receiver's 0.1m surfaces.
            keys, inv = np.unique(np.floor(xyz/.2).astype(np.int64), axis=0, return_inverse=True)
            counts = np.bincount(inv)
            means = np.zeros((len(keys), 24)); np.add.at(means, inv, p)
            means /= counts[:, None]
            chosen = np.ones(len(keys), bool)
            for i, key in enumerate(keys):
                old = self.surface_memory.get(tuple(key))
                if old is not None:
                    stamp, old_count, old_p = old
                    chosen[i] = (now-stamp >= self.cfg['surface_refresh_s'] or (transport == 'surface_refresh' and counts[i] != old_count)
                        or np.max(np.abs(means[i]-old_p)) >= self.cfg['surface_probability_change'])
            ids = np.flatnonzero(chosen[inv])
            self.pending_surfaces = (now, keys[chosen], counts[chosen], means[chosen])
            return ids, dict(reason='whole_cells_short_refresh', selected=len(ids), observed_cells=len(keys),
                selected_cells=int(chosen.sum()), suppressed_points=int(len(xyz)-len(ids)))
        distance = polyline_distance(xyz[:, :2], message['path_xy'])
        g = np.asarray(message['position'])
        hag, supported = lower_surface(xyz-own['body_pose'][:3, 3])
        relevant = (distance <= self.cfg['corridor_m']+1.) & (np.linalg.norm(xyz[:, :2]-g[:2], axis=1) <= self.cfg['lookahead_m']+2)
        relevant &= supported & (hag >= -.35) & (hag <= 3.)
        ids = np.flatnonzero(relevant)
        if transport == 'spatial_only':
            return ids, dict(reason='spatial_only_all_surface_returns', selected=len(ids))
        keys = np.floor(xyz[ids]/.2).astype(int)
        _, first = np.unique(keys, axis=0, return_index=True)
        ids = ids[first]
        memory_keys = np.floor(xyz[ids]/.5).astype(int)
        novel = np.array([tuple(k) not in self.delivered or now-self.delivered[tuple(k)][0] >= self.cfg['send_refresh_s']
                          or np.max(np.abs(p[j]-self.delivered[tuple(k)][1])) >= self.cfg['send_probability_change']
                          for k, j in zip(memory_keys, ids)], dtype=bool)
        ids = ids[novel]
        elapsed = now-self.last_send_s
        if elapsed < self.cfg['send_min_interval_s']:
            return np.empty(0, int), dict(reason='minimum_interval', eligible=len(ids))
        if len(ids) < self.cfg['send_min_new_cells'] and elapsed < self.cfg['send_max_interval_s']:
            return np.empty(0, int), dict(reason='little_new_information', eligible=len(ids))
        score = (1-.5*entropy(p[ids]))*np.exp(-distance[ids]/self.cfg['corridor_m'])
        if self.cfg['mode'] == 'request':
            value = np.zeros(len(ids))
            for r in message.get('requests', []):
                value = np.maximum(value, r['weight']*np.exp(-np.sum((xyz[ids, :2]-r['xy'])**2, axis=1)/(2*r['radius']**2)))
            score *= .1+value
        budget = min(self.cfg['send_max_points'], self.cfg['semantic_byte_budget']//108)
        ids = ids[np.argsort(-score, kind='stable')[:budget]]
        return ids, dict(reason='novel_task_surfaces', eligible=int(novel.sum()), selected=len(ids))

    def allow_packet(self, size, now):
        if self.cfg['mode'] == 'full' or self.cfg.get('ignore_byte_budget', False): return True
        if self.token_time is not None:
            self.tokens = min(self.cfg['byte_budget_burst'], self.tokens+max(0, now-self.token_time)*self.cfg['byte_budget_per_s'])
        self.token_time = now
        if size > self.cfg['max_packet_bytes'] or size > self.tokens: return False
        self.tokens -= size
        return True

    def acknowledge(self, own, ids, now, accepted):
        self.last_send_s = now
        if not accepted: return
        self.last_ack_s = now
        if self.local_gate is not None:
            return
        if self.cfg.get('transport_policy') in ['surface_refresh', 'delta'] and self.pending_surfaces is not None:
            stamp, keys, counts, means = self.pending_surfaces
            if stamp != now: raise ValueError('ACK does not match the pending observation')
            for k, count, p in zip(keys, counts, means):
                self.surface_memory[tuple(k)] = (now, int(count), p.copy())
            self.surface_memory = {k:v for k,v in self.surface_memory.items() if now-v[0] <= 30}
            self.pending_surfaces = None
            return
        for k, j in zip(np.floor(own['world'][ids]/.5).astype(int), ids):
            self.delivered[tuple(k)] = (now, own['probability'][j].copy())
        # Bound transient mission memory; receiver surfaces expire after 30 s.
        self.delivered = {k:v for k,v in self.delivered.items() if now-v[0] < 60}


def encode_observation(own, ids, rgb, now, sequence, codec='raw', *, executor=None):
    from .registration_observation import camera_in_body
    arrays = dict(body=np.asarray(own['body'][ids], '<f4'), probability=np.asarray(own['probability'][ids], '<f4'),
                  camera_in_body=camera_in_body(own), k=own['k'])
    arrays.update({'reg_'+k:np.asarray(v) for k,v in own['reg'].items()})
    if 'fusion_context' in own:
        context=np.asarray(own['fusion_context'])
        if context.shape!=(len(own['body']),) or np.any(context>5) or np.any(context<0):
            raise ValueError('Invalid fusion context')
        arrays['fusion_context']=np.asarray(context[ids],np.uint8)
    if own.get('send_gravity'):
        arrays['gravity_body'] = np.asarray(own['gravity_body'])
    zstd = codec in ('quant8_zstd', 'quant8_zstd_columns')
    if codec not in ('raw', 'quant8_zlib') and not zstd:
        raise ValueError('Unsupported observation codec')
    compressor = zlib.compress
    if zstd:
        from .observation_compression import compress
        compressor = compress
    if codec != 'raw':
        # Largest-remainder quantization: exactly 255 total, error < 1/255.
        scaled = arrays['probability'].astype(np.float64)
        scaled = scaled/scaled.sum(1, keepdims=True)*255
        quantized = np.floor(scaled).astype(np.uint8)
        remainder = 255-quantized.sum(1).astype(int)
        order = np.argsort(-(scaled-quantized), axis=1, kind='stable')
        rows, ranks = np.nonzero(np.arange(24)[None, :] < remainder[:, None])
        quantized[rows, order[rows, ranks]] += 1
        arrays['probability'] = quantized
    def encode_array(value):
        value = np.ascontiguousarray(value)
        if codec == 'quant8_zstd_columns' and value.ndim == 2 and len(value) >= 256:
            width = value.shape[1] * value.dtype.itemsize
            value = value.view(np.uint8).reshape(len(value), width).T
        raw = value.tobytes()
        return raw if codec == 'raw' else compressor(raw, 1)

    pending = {}
    if executor is not None and codec != 'raw':
        pending = {k:executor.submit(encode_array, v)
                   for k,v in arrays.items()}
    if not isinstance(rgb, bytes): rgb = rgb.result()
    if zstd:
        rgb = executor.submit(compressor,rgb,1) if executor else compressor(rgb,1)
    sections, parts, offset = {}, [], 0
    for key, value in arrays.items():
        value = np.ascontiguousarray(value)
        raw = pending[key].result() if key in pending else encode_array(value)
        sections[key] = dict(dtype=value.dtype.str, shape=list(value.shape), offset=offset, bytes=len(raw))
        parts.append(raw); offset += len(raw)
    if not isinstance(rgb, bytes): rgb = rgb.result()
    version = {'raw':1, 'quant8_zlib':2, 'quant8_zstd':3, 'quant8_zstd_columns':4}[codec]
    header = json_bytes(dict(version=version, stamp=float(now), sequence=int(sequence), arrays=sections, rgb_bytes=len(rgb)))
    blob = struct.pack('<I', len(header))+header+b''.join(parts)+rgb
    parts_count = dict(header=4+len(header), geometry_probability=sections['body']['bytes']+sections['probability']['bytes'],
                       registration_support=sum(v['bytes'] for k,v in sections.items() if k.startswith('reg_')),
                       calibration=sections['camera_in_body']['bytes']+sections['k']['bytes']+sections.get('gravity_body',{}).get('bytes',0), rgb=len(rgb))
    if 'fusion_context' in sections:parts_count['fusion_context']=sections['fusion_context']['bytes']
    assert sum(parts_count.values()) == len(blob)
    return blob, parts_count


def decode_observation(blob):
    if len(blob) < 4: raise ValueError('Truncated observation header')
    size = struct.unpack('<I', blob[:4])[0]
    if size > min(len(blob)-4, 65536): raise ValueError('Invalid observation header length')
    header = json.loads(blob[4:4+size])
    if header['version'] not in [1, 2, 3, 4]: raise ValueError('Unsupported message version')
    zstd = header['version'] in (3, 4)
    if zstd:
        from .observation_compression import decompress
    start = 4+size
    arrays = {}
    end = start
    for key, info in header['arrays'].items():
        a = start+info['offset']; b = a+info['bytes']
        dtype = np.dtype(info['dtype'])
        if dtype.hasobject or a != end or b < a or b > len(blob): raise ValueError('Invalid array section')
        if zstd:
            shape=info['shape']
            if not shape or len(shape)>3 or any(not isinstance(n,int) or n<0 for n in shape):
                raise ValueError('Invalid array shape')
            raw = decompress(blob[a:b], expected=math.prod(shape)*dtype.itemsize)
        else: raw = blob[a:b] if header['version'] == 1 else zlib.decompress(blob[a:b])
        shape = info['shape']
        if header['version'] == 4 and len(shape) == 2 and shape[0] >= 256:
            columns = np.frombuffer(raw, np.uint8).reshape(shape[1] * dtype.itemsize, shape[0])
            arrays[key] = columns.T.copy().view(dtype).reshape(shape)
        else:
            arrays[key] = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
        end = max(end, b)
    if len(blob)-end != header['rgb_bytes']: raise ValueError('Invalid RGB length')
    if header['version'] != 1:
        arrays['probability'] = arrays['probability'].astype(np.float32)/255.
    result = dict(body=arrays['body'], probability=arrays['probability'], camera_in_body=arrays['camera_in_body'],
                  k=arrays['k'], reg={k[4:]:v for k,v in arrays.items() if k.startswith('reg_')},
                  stamp=header['stamp'], sequence=header['sequence'])
    if result['body'].shape != (len(result['probability']), 3) or result['probability'].shape[1:] != (24,):
        raise ValueError('Invalid semantic packet dimensions')
    if not all(np.isfinite(v).all() for v in arrays.values()): raise ValueError('Nonfinite packet')
    if 'gravity_body' in arrays: result['gravity_body']=arrays['gravity_body']
    if 'fusion_context' in arrays:
        context=arrays['fusion_context']
        if context.dtype!=np.uint8 or context.shape!=(len(result['body']),) or np.any(context>5):
            raise ValueError('Invalid received fusion context')
        result['fusion_context']=context
    rgb=decompress(blob[end:], limit=16*1024*1024) if zstd else blob[end:]
    return result, rgb
