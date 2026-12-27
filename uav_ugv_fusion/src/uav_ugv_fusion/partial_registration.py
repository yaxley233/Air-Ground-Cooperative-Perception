"""Estimate relative heading from a small ground scan and a larger aerial scan.

The translation sensor is read at the two bound exposures. Each cloud supplies
its own gravity. Scoring queries ground returns against the aerial cloud, so
unseen parts of the aerial scan do not dilute the overlap of the ground scan.
"""
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .semantic_registration import DEFAULTS, _unpack, prepare_cloud


def prepare_partial_pair(ground, air, translation, bound, config):
    """Select an azimuth-independent search volume before voxelizing the full wire points."""
    cfg = {**(config or {}), 'voxel_m': .12, 'max_points': 35000}
    g = prepare_cloud(ground['body'], ground['probability'], ground['gravity_body'], cfg)
    delta = ground['body']-translation
    air_down = air['reg']['cloud_gravity']
    air_xyz = air['body']
    keep = np.zeros(len(air_xyz), bool)
    if len(delta):
        ground_height = delta @ ground['gravity_body']
        height = air_xyz @ air_down
        margin = bound+.5
        extent = np.linalg.norm(delta, axis=1).max()+margin
        keep = ((height >= ground_height.min()-margin) & (height <= ground_height.max()+margin) &
                ((air_xyz*air_xyz).sum(axis=1) <= extent**2))
    a = prepare_cloud(air_xyz[keep], air['probability'][keep], air_down, cfg)
    return g, a, cfg


def register_partial_clouds(ground_pack, air_pack, translation, error_bound_m, config=None):
    started = time.perf_counter()
    cfg = {**DEFAULTS, **(config or {})}
    ground, air = (_unpack(pack, cfg) for pack in (ground_pack, air_pack))
    anchor = np.asarray(translation, dtype=float)
    if anchor.shape != (3,) or not np.isfinite(anchor).all() or not 0 < error_bound_m <= .5:
        raise ValueError('Partial-cloud registration requires a bounded relative-position observation')
    record = dict(method='relative_position_partial_cloud_yaw', accepted=False, rejection_reasons=[],
                  execution_site='ground_receiver', runtime_mode='semantic_cloud', rgb_forward_calls=0,
                  inliers=0, support=dict(ground_points=len(ground['x']), air_points=len(air['x'])))

    def finish():
        return record, dict(registration_compute_ms=(time.perf_counter()-started)*1000)

    if min(len(ground['x']), len(air['x'])) < cfg['min_points']:
        record['rejection_reasons'].append('insufficient_cloud_points')
        return finish()

    down = ground['r'][2]
    # Vertical surfaces carry heading information even when the terrain is flat.
    cross_slope = np.sqrt(np.maximum(0., 1.-(ground['n'] @ down).clip(-1., 1.)**2))
    weights = .15 + cross_slope**2
    ids = np.linspace(0, len(weights)-1, min(900, len(weights)), dtype=int)
    ground_delta = ground['x'] - anchor
    radius = cfg['inlier_m'] + error_bound_m

    def rotation(yaw_deg):
        return ground['r'].T @ Rotation.from_euler('z', yaw_deg, degrees=True).as_matrix() @ air['r']

    def evaluate(yaw_deg, indices, offset):
        matrix = rotation(yaw_deg)
        target = (ground_delta[indices]-offset) @ matrix
        distance, near = air['tree'].query(target, distance_upper_bound=radius)
        valid = np.isfinite(distance)
        matched = indices[valid]
        near = near[valid]
        normals = air['n'][near] @ matrix.T
        agreement = np.abs((normals * ground['n'][matched]).sum(axis=1))
        semantic = (ground['p'][matched] * air['p'][near]).sum(axis=1)
        merit = (1.-(distance[valid]/radius)**2) * agreement**2 * (.7+.3*semantic)
        score = float(weights[matched] @ merit / weights[indices].sum())
        return score, matched, near, normals, distance[valid], agreement

    indices = np.arange(len(weights))
    zero = np.zeros(3)
    angles = np.arange(-180., 180., 6.)
    scores = np.array([evaluate(angle, ids, zero)[0] for angle in angles])
    peaks = np.flatnonzero((scores >= np.roll(scores, 1)) & (scores >= np.roll(scores, -1)))
    trials = []
    for peak in peaks[np.argsort(-scores[peaks], kind='stable')[:3]]:
        yaw = float(angles[peak])
        offset = zero.copy()
        # Refine only heading and a bounded nuisance translation. The published
        # transform retains the sensor's measured translation for map placement.
        for _ in range(16):
            _, matched, near, normals, distance, agreement = evaluate(yaw, indices, offset)
            use = (agreement > .65) & (distance < radius)
            if use.sum() < cfg['min_points']:
                break
            point = air['x'][near[use]] @ rotation(yaw).T
            normal = normals[use]
            residual = np.sum((point+offset-ground_delta[matched[use]])*normal, axis=1)
            jac = np.column_stack([np.sum(np.cross(down, point)*normal, axis=1), normal])
            robust = np.sqrt(weights[matched[use]] * np.minimum(1., .08/np.maximum(np.abs(residual), 1e-9)))
            step = np.linalg.lstsq(jac*robust[:, None], -residual*robust, rcond=1e-6)[0]
            yaw += np.rad2deg(np.clip(step[0], -.05, .05))
            prior = offset.copy()
            offset += step[1:]
            offset *= min(1., error_bound_m/max(np.linalg.norm(offset), 1e-12))
            if abs(step[0]) < 1e-5 and np.linalg.norm(offset-prior) < 1e-4:
                break
        score, matched, near, normals, distance, agreement = evaluate(yaw, indices, offset)
        use = (agreement > .65) & (distance <= cfg['inlier_m'])
        supported = matched[use]
        structure = int((cross_slope[supported] > .55).sum())
        residual = np.sum((air['x'][near[use]] @ rotation(yaw).T + offset - ground_delta[supported]) * normals[use], axis=1)
        median = float(np.median(np.abs(residual))) if len(supported) else None
        trials.append(dict(yaw_deg=float(yaw), score=score, inliers=len(supported),
                           inlier_ratio=len(supported)/len(indices), structural_inliers=structure,
                           plane_median_m=median, fitted_offset_m=offset.tolist()))

    trials.sort(key=lambda row: row['score'], reverse=True)
    best = trials[0]
    reasons = record['rejection_reasons']
    if best['inliers'] < cfg['min_inliers'] or best['inlier_ratio'] < .18 or best['structural_inliers'] < cfg['min_inliers']:
        reasons.append('insufficient_partial_surface_support')
    if best['plane_median_m'] is None or best['plane_median_m'] > cfg['max_plane_median_m']:
        reasons.append('large_plane_residual')
    for other in trials[1:]:
        separation = abs((other['yaw_deg']-best['yaw_deg']+180) % 360-180)
        if separation > 4 and other['score'] >= .88*best['score']:
            reasons.append('ambiguous_relative_heading')
            break
    fit = np.eye(4)
    fit[:3, :3] = rotation(best['yaw_deg'])
    fit[:3, 3] = anchor
    record.update(best, accepted=not reasons, candidate_t_ugv_body_uav_body=fit.tolist(), hypotheses=trials)
    return finish()
