"""Bounded navigation demand and timely aerial-view utility, using predictions.

The score is a declared delay-avoidance heuristic, not a learned or calibrated
estimate of success. Simulator geometry and labels never enter this module.
"""
import copy
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree


def merge_review_regions(message, grid, stamp, cfg):
    """Send final-footprint cut surfaces as bounded, explicit review demand."""
    from .active_scout import clean_path, path_coordinates
    regions = getattr(grid, 'review_regions', []) or []
    additions, discarded = [], 0
    line = clean_path(message['path_xy'])
    anchor = np.asarray(message['position'])[:2]
    for region in regions:
        try:
            if (cfg.get('no_path_scout_enabled', False) or cfg.get('task_axis_scout_enabled', False)) and region.get('goal_index', message['goal_index']) != message['goal_index']:
                discarded += 1; continue
            xy = np.asarray(region.get('xy', region.get('center_xy')), float)
            age = float(stamp-region.get('stamp', stamp))
            if (xy.shape != (2,) or not np.isfinite(xy).all() or not np.isfinite(age)
                    or age < -cfg.get('future_tolerance_s', .02) or age > cfg.get('review_region_ttl_s', 4.)):
                discarded += 1; continue
            if np.linalg.norm(xy-anchor) > cfg.get('lookahead_m', 30.)+cfg.get('corridor_m', 3.):
                discarded += 1; continue
            along = path_coordinates(xy, line)[0] if len(line) > 1 else float(np.linalg.norm(xy-anchor))
            # A cut is unresolved while the vehicle waits. Give the review a
            # bounded revisit window instead of a near-zero arrival deadline.
            deadline = max(cfg.get('review_min_deadline_s', 8.), along/max(message.get('speed_m_s', 0.), .5))
            identity = str(region.get('review_id', region.get('id', 'cut:'+','.join(str(int(round(v/.25))) for v in xy))))
            radius = float(region.get('radius_m', region.get('radius', 1.5)))
            if not np.isfinite(radius) or radius <= 0:
                discarded += 1; continue
            additions.append(dict(xy=xy.tolist(), weight=2., value_s=cfg.get('decision_interruption_cost_s', 6.),
                deadline_s=float(deadline), unknown=False, uncertain_obstacle=True, near_hard=True,
                source='final_footprint_cut_review', review_id=identity, review_age_s=age,
                review_context=','.join(str(int(round(v))) for v in xy), radius_m=radius,
                evidence_ids=region.get('evidence_ids', [])[:128],
                review_reason=region.get('reason', 'path_cut'),
                requires_observation=bool(region.get('requires_observation', True))))
            if cfg.get('no_path_scout_enabled', False) or cfg.get('task_axis_scout_enabled', False):
                additions[-1].update(review_stamp=float(stamp-age), goal_index=message['goal_index'])
        except (AttributeError, TypeError, ValueError):
            discarded += 1
    unique = {}
    for region in additions:
        unique.setdefault(region['review_id'], region)
    additions = list(unique.values())[:int(cfg.get('review_max_regions', 8))]
    normal = message.get('decision_targets', [])
    normal = [r for r in normal if not any(np.linalg.norm(np.asarray(r['xy'])-a['xy']) < .75 for a in additions)]
    message['decision_targets'] = (additions+normal)[:int(cfg.get('decision_max_regions', 40))]
    message['review_regions'] = additions
    summary = message.setdefault('demand_summary', {})
    summary.update(review_region_count=len(additions), rejected_review_regions=discarded,
                   region_count=len(message['decision_targets']))
    if cfg.get('no_path_scout_enabled', False) or cfg.get('task_axis_scout_enabled', False):
        from .active_scout import scout_reference
        line, reference = scout_reference(message, anchor, cfg, stamp)
        message['scout_line_xy'] = line.tolist() if reference['aircraft_only_scout_line'] else []
        message['scout_reference'] = reference
    return message


def build_message(grid, position, yaw, goal, path, stamp, goal_index, cfg, speed=0.):
    from .active_scout import task_message, polyline_distance, json_bytes
    message = task_message(position, yaw, goal, path, stamp, goal_index, cfg)
    message['speed_m_s'] = float(max(0., speed))
    if cfg.get('no_path_rescue_enabled') and not len(path):
        from .rescue_scout import cut_regions
        grid=copy.copy(grid)
        regions,probe=cut_regions(grid,position,goal,stamp,goal_index,cfg)
        grid.review_regions=list(getattr(grid,'review_regions',[]))+regions
        message['rescue_probe']=probe
    # Probe only a change in the treatment of unknown cells. Both paths use
    # identical measured obstacles. No optimistic path is sent to control.
    unknown = ~grid.observed_ground & np.isfinite(grid.cost)
    optimistic = copy.copy(grid)
    optimistic.cost = grid.cost.copy()
    optimistic.cost[unknown] = np.minimum(optimistic.cost[unknown], 1.1)
    actual = np.asarray(path).reshape(-1, 2)
    alternative_goal = goal
    if cfg.get('forward_scout_enabled', False) and len(actual):
        alternative_goal = actual[-1]
    alternative = optimistic.path(position, alternative_goal, cfg.get('decision_goal_tolerance_m', 1.))
    direction = np.asarray(goal)-np.asarray(position[:2])
    limit = cfg.get('lookahead_m', 25.)
    endpoint = np.asarray(position[:2])+direction*min(1., limit/max(np.linalg.norm(direction), 1e-9))
    direct = np.array([position[:2], endpoint])
    routes = [r for r in (actual, alternative, direct) if len(r)]
    spacing = cfg.get('planning_cell_m', 1.5)
    lo, hi = grid.origin, grid.origin+grid.n*grid.cell
    axes = [np.arange(math.ceil(a/spacing), math.floor(b/spacing))*spacing+spacing/2 for a, b in zip(lo, hi)]
    xx, yy = np.meshgrid(*axes, indexing='ij')
    xy = np.c_[xx.ravel(), yy.ravel()]
    ij = grid.indices(xy)
    valid = grid.inside(ij)
    xy, ij = xy[valid], ij[valid]
    distances = np.linalg.norm(xy-position[:2], axis=1)
    corridor = np.minimum.reduce([polyline_distance(xy, r) for r in routes])
    ahead = (xy-position[:2])@(direction/max(np.linalg.norm(direction), 1e-9))
    if cfg.get('forward_scout_enabled', False) and len(message['path_xy']) > 1:
        from .active_scout import path_progress
        ahead = path_progress(xy, message['path_xy'])
    select = (distances >= 2.) & (distances <= limit) & (corridor <= cfg.get('corridor_m', 3.)) & (ahead > 0)
    xy, ij, distances, corridor, ahead = (v[select] for v in (xy, ij, distances, corridor, ahead))
    if not len(xy):
        message.update(decision_targets=[], demand_summary={'reason':'no_forward_region'})
        return merge_review_regions(message, grid, stamp, cfg)
    index = tuple(ij.T)
    unknown_here = unknown[index]
    uncertain = grid.stages.get('uncertain_obstacle', np.zeros_like(grid.blocked))[index]
    raw = grid.stages.get('raw_blocked', grid.blocked)
    near_hard = distance_transform_edt(~raw)[index]*grid.cell <= spacing
    # High cost near a potential alternative is relevant; already clear
    # observed ground has no demand merely because more labels are available.
    weight = np.where(unknown_here, 1., 0.) + .65*uncertain + .35*near_hard
    weight *= np.exp(-corridor/max(cfg.get('corridor_m', 3.), .1))
    path_length = lambda r: float(np.linalg.norm(np.diff(r, axis=0), axis=1).sum()) if len(r)>1 else 0.
    normal_length, optimistic_length = path_length(actual), path_length(alternative)
    detour = max(0., normal_length-optimistic_length) if len(actual) and len(alternative) else 0.
    delay_budget = cfg.get('decision_interruption_cost_s', 6.)+detour/max(speed, cfg.get('ground_speed_floor_m_s', .5))
    chosen = []
    for k in np.argsort(-weight, kind='stable'):
        if weight[k] < cfg.get('decision_min_region_weight', .12):break
        if any(np.linalg.norm(xy[k]-xy[j]) < spacing*1.25 for j in chosen):continue
        chosen.append(int(k))
        if len(chosen) >= cfg.get('decision_max_regions', 40):break
    total = max(float(weight[chosen].sum()), 1e-12)
    ground_speed = max(float(speed), cfg.get('ground_speed_floor_m_s', .5))
    message['decision_targets'] = [dict(xy=xy[k].tolist(), weight=float(weight[k]),
        value_s=float(delay_budget*weight[k]/total), deadline_s=float(ahead[k]/ground_speed),
        unknown=bool(unknown_here[k]), uncertain_obstacle=bool(uncertain[k]),near_hard=bool(near_hard[k])) for k in chosen]
    message['demand_summary'] = dict(region_count=len(chosen), potential_detour_m=detour,
        delay_budget_s=delay_budget, actual_path_m=normal_length, optimistic_path_m=optimistic_length,
        source='predicted_local_grid_and_unknown_cost_counterfactual', calibrated=False)
    message = merge_review_regions(message, grid, stamp, cfg)
    # Round-trip here is the explicit ground-to-air task boundary.
    import json
    return json.loads(json_bytes(message))


def plan_view(scout, own, message, now):
    if scout.cfg.get('forward_scout_enabled', False):
        return plan_forward_view(scout, own, message, now)
    from .active_scout import camera_visible, ray_visible, entropy
    from .flight_views import reachable_views
    cfg, flight = scout.cfg, scout.flight
    position = own['body_pose'][:3, 3]
    yaw = float(message['yaw'])
    regions = message.get('decision_targets', [])
    if not regions:
        return position.copy(), dict(reason='no_decision_demand', yaw=yaw, selected=None, useful=False, candidates=[])
    xy = np.asarray([r['xy'] for r in regions])
    ground = scout._ground(own, np.vstack([xy, position[:2]]))
    if ground is None:
        return position.copy(), dict(reason='no_observed_ground_for_view', yaw=yaw, selected=None, useful=False,candidates=[])
    z, support_distance, probability, hag, supported = ground
    own['_decision_observation_support'] = (support_distance[:-1], probability[:-1])
    targets = np.c_[xy, z[:-1]-.15]
    quality = np.where(support_distance[:-1] <= 1.5, np.maximum(.1, 1-entropy(probability[:-1])), .2)
    deadlines = np.asarray([r['deadline_s'] for r in regions])-max(0., now-message['stamp'])
    values = np.asarray([r['value_s'] for r in regions])
    heading = np.array([math.cos(yaw), math.sin(yaw)])
    side = np.array([-heading[1], heading[0]])
    anchor = np.asarray(message['position'])
    # A fixed bounded lattice covers forward and lateral alternatives. The
    # previous useful view remains available; no 433-candidate dense search.
    candidates = [position.copy()]
    for forward in cfg.get('decision_forward_m', [3., 6., 9.]):
        for lateral in cfg.get('decision_side_m', [-4., -2., 0., 2., 4.]):
            candidates.append(np.r_[anchor[:2]+forward*heading+lateral*side, position[2]])
    if scout.last_target is not None:candidates.append(scout.last_target.copy())
    candidates = np.asarray(candidates)
    low = supported & (hag >= -.35) & (hag <= .4)
    low_xyz = own['world'][low]
    low_ground = low_xyz[:, 2]+hag[low]
    distance, nearest = cKDTree(low_xyz[:, :2]).query(candidates[:, :2])
    terrain_z = low_ground[nearest]-flight['agl_m']
    # Ground estimates choose feasible heights; a discontinuous ground return
    # must not become an instantaneous multi-metre altitude command.
    candidates[:, 2] = np.clip(terrain_z, position[2]-.4, position[2]+.4)
    keep = (distance <= 1.5) & (np.linalg.norm(candidates[:, :2]-anchor[:2], axis=1) <= cfg['candidate_max_separation_m'])
    candidates = candidates[keep]
    if not len(candidates):
        return position.copy(), dict(reason='no_supported_view',yaw=yaw,selected=None,useful=False,candidates=[])
    tree = cKDTree(own['world'])
    routes, route_distances = reachable_views(position,candidates,tree,flight['radius_m'])
    own_yaw = math.atan2(own['body_pose'][1,0],own['body_pose'][0,0])
    camera_offset = own['camera_pose'][:3,3]-position
    camera_rotation = own['camera_pose'][:3,:3]
    pipeline = max(.05, float(cfg.get('pipeline_allowance_s', 1.5)))
    transmission = cfg.get('expected_packet_bytes',5000000.)/max(cfg.get('byte_budget_per_s',3000000.),1.)
    communication_cost = cfg.get('decision_communication_cost_scale',.15)*transmission
    rows = []
    for target, route, travel in zip(candidates, routes, route_distances):
        if route is None:
            rows.append(dict(target=target.tolist(),feasible=False,reason='no_observed_clear_route',score=None));continue
        yaw_eta = abs(math.atan2(math.sin(yaw-own_yaw),math.cos(yaw-own_yaw)))/cfg.get('yaw_speed_rad_s',1.)
        flight_eta = max(float(travel)/cfg.get('arrival_speed_m_s', 2.), abs(target[2]-position[2])/flight['max_vertical_m_s'],yaw_eta)
        # Budget-equivalent transmission time is a declared link model. The
        # in-process experiment does not measure a real wireless link.
        delivery = flight_eta+pipeline+transmission
        fov, camera = camera_visible(targets,target,yaw-own_yaw,camera_offset,camera_rotation,own['k'])
        visible = fov & ray_visible(camera,targets,tree,cfg,mask=fov)
        timely = delivery <= deadlines+cfg.get('deadline_slack_s', 0.)
        benefit = float((values*quality*visible*timely).sum())
        # Flying is concurrent with ground motion, so charge only the declared
        # resource-equivalent fraction; processing cost is not hidden.
        resource_cost = cfg.get('decision_flight_cost_scale', .15)*flight_eta + cfg.get('decision_compute_cost_scale', .4)*pipeline+communication_cost
        switch = 0. if scout.last_target is None else min(2.,np.linalg.norm(target-scout.last_target))*cfg.get('switch_penalty',.02)
        score = benefit-resource_cost-switch
        rows.append(dict(target=target.tolist(),feasible=True,gain=benefit,score=score,
            predicted_benefit_s=benefit,resource_cost_s=resource_cost,switch_cost_s=float(switch),
            estimated_pipeline_s=pipeline,estimated_packet_bytes=cfg.get('expected_packet_bytes',5000000.),
            modeled_transmission_s=transmission,communication_cost_s=communication_cost,
            flight_eta_s=flight_eta,delivery_eta_s=delivery,visible_cells=int(visible.sum()),
            timely_visible_cells=int((visible&timely).sum()),late_visible_cells=int((visible&~timely).sum()),
            travel_m=float(travel),route=route.tolist(),clearance_m=flight['radius_m']))
    feasible = [r for r in rows if r['feasible']]
    selected = max(feasible,key=lambda r:r['score']) if feasible else None
    useful = selected is not None and selected['score'] > cfg.get('decision_min_net_value_s', .05)
    if useful:
        scout.last_target = np.asarray(selected['target']);scout.last_choice_s=now
        target = scout.last_target.copy()
    else:
        target = position.copy()
    return target,dict(reason='decision_value_view' if useful else 'cost_exceeds_timely_benefit',
        yaw=yaw,selected=selected if useful else None,best_rejected=selected if not useful else None,
        useful=bool(useful),candidate_count=len(rows),candidates=rows,decision_targets=regions,
        demand_summary=message.get('demand_summary'),score_is_calibrated=False,
        input_contract='serialized_predicted_ground_demand + own_RGB_LiDAR; no_GT')


def observation_value(own, message, now, cfg):
    """Check whether this *current* scan supports demanded regions before RoMa.

    This admits full-return packets only; the budget is spent on observations,
    never on selecting a favourable subset of predicted points.
    """
    from .active_scout import entropy
    if cfg.get('forward_scout_enabled', False) and not (-cfg.get('future_tolerance_s', .02) <= now-message['stamp'] <= cfg.get('forward_path_ttl_s', 2.5)):
        return dict(useful=False, reason='stale_or_future_demand', value_s=0., supported_regions=0)
    regions = message.get('decision_targets', [])
    if not regions:return dict(useful=False,reason='no_demand',value_s=0.,supported_regions=0)
    xy = np.asarray([r['xy'] for r in regions])
    support = own.get('_decision_observation_support')
    if support is None:
        return dict(useful=False,reason='no_ground_support_for_demand',value_s=0.,supported_regions=0)
    d, probability = support
    supported = d <= cfg.get('planning_cell_m',1.5)
    quality = np.maximum(.1,1-entropy(probability))
    remaining = np.asarray([r['deadline_s'] for r in regions])-max(0.,now-message['stamp'])
    transmission=cfg.get('expected_packet_bytes',5000000.)/max(cfg.get('byte_budget_per_s',3000000.),1.)
    delay = cfg.get('pipeline_allowance_s',1.5)+transmission
    if cfg.get('forward_scout_enabled', False):
        delay = cfg.get('forward_delay_s', cfg.get('pipeline_allowance_s', 2.5))
    timely = remaining >= delay
    if cfg.get('no_path_rescue_enabled') and message.get('rescue_request',{}).get('active'):
        useful=bool((supported&timely).any())
        return dict(useful=useful,reason='requested_no_path_observation',
            rescue_request_id=message['rescue_request']['id'],
            supported_regions=int(supported.sum()),timely_supported_regions=int((supported&timely).sum()),
            value_s=float(np.sum(supported&timely)),bounded_by_same_packet_and_cadence_budget=True)
    value = float(np.sum(np.asarray([r['value_s'] for r in regions])*supported*quality*timely))
    compute_cost=cfg.get('decision_compute_cost_scale',.4)*cfg.get('pipeline_allowance_s',1.5)
    communication_cost=cfg.get('decision_communication_cost_scale',.15)*transmission
    cost = compute_cost+communication_cost
    return dict(useful=bool(value-cost>cfg.get('decision_min_net_value_s',.05)),
        reason='current_observation_value',value_s=value,processing_cost_s=compute_cost,
        communication_cost_s=communication_cost,modeled_transmission_s=transmission,net_value_s=value-cost,
        supported_regions=int(supported.sum()),timely_supported_regions=int((supported&timely).sum()))


def plan_forward_view(scout, own, message, now):
    """Choose a supported ahead view; keep patrolling when transfer has no gain."""
    from .active_scout import (clean_path, scout_reference, path_at_distance, forward_path_target,
                               task_axis_target, task_axis_outcome,
                               camera_visible, ray_visible, entropy)
    from .flight_views import reachable_views
    cfg, flight = scout.cfg, scout.flight
    task_axis_mode = cfg.get('task_axis_scout_enabled', False)
    if cfg.get('no_path_rescue_enabled') and message.get('rescue_request',{}).get('active'):
        from .rescue_scout import plan_rescue_view
        return plan_rescue_view(scout,own,message,now)
    position = own['body_pose'][:3, 3]
    line = clean_path(message['path_xy'])
    reference = {}
    if cfg.get('no_path_scout_enabled', False) or task_axis_mode:
        line, reference = scout_reference(message, message['position'], cfg, now)
    if len(line) < 2:
        return position.copy(), dict(reason=reference.get('reference_reason', 'path_endpoint_hold'),
            yaw=message['yaw'], selected=None, useful=False, **reference)
    speed = max(0., float(message.get('speed_m_s', 0.)))
    anchor, _ = path_at_distance(line, max(0., now-message['stamp'])*speed)
    motion_message = dict(message, path_xy=line.tolist()) if reference else message
    ideal, tangent, lead = forward_path_target(motion_message, anchor, speed, cfg)
    if task_axis_mode:
        ideal, axis_detail = task_axis_target(anchor, ideal, tangent, lead, reference, cfg)
        reference.update(axis_detail)
    candidates, directions = [], []
    ahead_choices = [cfg.get('forward_min_lead_m', 8.), lead['requested_lead_m'], cfg.get('forward_max_lead_m', 18.)]
    if task_axis_mode:
        ahead_choices = [lead['available_lead_m']] if lead['endpoint_limited'] else [lead['requested_lead_m'], cfg.get('forward_max_lead_m', 18.)]
    for ahead in np.unique(ahead_choices):
        center, direction = path_at_distance(line, lead['path_anchor_s_m']+ahead)
        laterals = [-cfg.get('forward_side_m', 3.), 0., cfg.get('forward_side_m', 3.)]
        if task_axis_mode:
            limit = cfg.get('task_axis_max_cut_lateral_m', 3.)
            laterals = [0.] if lead['endpoint_limited'] else sorted(set([-limit, 0., limit, reference['cut_lateral_applied_m']]))
        for lateral in laterals:
            candidates.append(center+lateral*np.array([-direction[1], direction[0]]));directions.append(direction)
    candidates = np.asarray(candidates)
    regions = message.get('decision_targets', [])
    xy = np.asarray([r['xy'] for r in regions], float).reshape(-1, 2)
    ground = scout._ground(own, np.vstack([candidates, xy]))
    if ground is None:
        if task_axis_mode: reference['avoidance_unreachable_reason'] = 'no_own_ground_support'
        return position.copy(), dict(reason='no_observed_ground_for_view', yaw=message['yaw'], selected=None, useful=False, **reference)
    z, distances, probabilities, _, _ = ground
    n = len(candidates)
    own['_decision_observation_support'] = (distances[n:], probabilities[n:])
    support = distances[:n] <= cfg.get('forward_ground_support_m', 1.5)
    candidates = np.c_[candidates, z[:n]-flight.get('agl_m', 3.)][support]
    directions = np.asarray(directions)[support]
    if not len(candidates):
        if task_axis_mode: reference['avoidance_unreachable_reason'] = 'no_supported_forward_view'
        return position.copy(), dict(reason='no_supported_forward_view', yaw=message['yaw'], selected=None, useful=False, **reference)
    tree = cKDTree(own['world'])
    routes, travels = reachable_views(position, candidates, tree, flight['radius_m'])
    own_yaw = math.atan2(own['body_pose'][1, 0], own['body_pose'][0, 0])
    surface = np.c_[xy, z[n:]-.15]
    values = np.asarray([r['value_s'] for r in regions])
    deadlines = np.asarray([r['deadline_s'] for r in regions])-max(0., now-message['stamp'])
    quality = np.where(distances[n:] <= 1.5, np.maximum(.1, 1-entropy(probabilities[n:])), .2)
    delay = cfg.get('forward_delay_s', cfg.get('pipeline_allowance_s', 2.5))
    rows = []
    for target, tangent, route, travel in zip(candidates, directions, routes, travels):
        if route is None:
            continue
        yaw = math.atan2(tangent[1], tangent[0])
        review = [r for r in regions if r.get('source') == 'final_footprint_cut_review']
        if reference.get('aircraft_only_scout_line') or task_axis_mode:
            review = [r for r in review if r.get('review_id') == reference.get('scout_review_id')]
        if review:
            aim = np.mean([r['xy'] for r in review], axis=0)-target[:2]
            if np.linalg.norm(aim) > 1.:
                yaw = math.atan2(aim[1], aim[0])
        eta = max(float(travel)/max(.1, cfg.get('arrival_speed_m_s', 5.)),
                  abs(target[2]-position[2])/flight['max_vertical_m_s'])
        visible = np.zeros(len(xy), bool)
        if len(xy):
            fov, camera = camera_visible(surface, target, yaw-own_yaw,
                own['camera_pose'][:3, 3]-position, own['camera_pose'][:3, :3], own['k'])
            visible = fov & ray_visible(camera, surface, tree, cfg, mask=fov)
        benefit = float((values*quality*visible*(deadlines >= eta+delay)).sum())
        cost = cfg.get('decision_flight_cost_scale', .15)*eta+cfg.get('decision_compute_cost_scale', .4)*delay
        score = benefit-cost-.08*float(np.linalg.norm(target[:2]-ideal))
        rows.append(dict(target=target.tolist(), route=route.tolist(), yaw=yaw, score=score,
            feasible=True, gain=benefit, resource_cost_s=cost, travel_m=float(travel),
            flight_eta_s=eta, delivery_eta_s=eta+delay, timely_visible_cells=int((visible & (deadlines >= eta+delay)).sum())))
    if not rows:
        if task_axis_mode: reference['avoidance_unreachable_reason'] = 'no_observed_clear_forward_view'
        return position.copy(), dict(reason='no_observed_clear_forward_view', yaw=message['yaw'], selected=None, useful=False, **reference)
    useful = max(r['gain']-r['resource_cost_s'] for r in rows) > cfg.get('decision_min_net_value_s', .05)
    selected = max(rows, key=lambda r:r['score']) if useful else min(rows, key=lambda r:np.linalg.norm(np.asarray(r['target'])[:2]-ideal)+.05*r['travel_m'])
    scout.last_target = np.asarray(selected['target']);scout.last_choice_s = now
    if task_axis_mode:
        route = np.asarray(selected['route'])
        waypoint = next((p for p in route[1:] if np.linalg.norm(p-position) > .6), route[-1])
        reference.update(task_axis_outcome(anchor, position, scout.last_target, waypoint, line, route, reference))
    return scout.last_target.copy(), dict(reason='forward_review_view' if useful else 'forward_patrol_without_transfer_gain',
        yaw=selected['yaw'], selected=selected, useful=bool(useful), forward_patrol=True,
        candidates=rows, candidate_count=len(rows), goal_index=message['goal_index'],
        decision_targets=regions, requested_lead_m=lead['requested_lead_m'], score_is_calibrated=False, **reference)
