"""Recover full relative rotation from partially overlapping aerial and ground scans."""
from importlib.machinery import PathFinder
from importlib.util import module_from_spec
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .semantic_registration import gravity_rotation

try:
    import small_gicp
except ModuleNotFoundError as exc:
    # The navigation environment also supports the project's existing local wheel.
    bundle = Path(__file__).resolve().parents[2] / 'runtime/registration_baselines_20261210'
    spec = PathFinder.find_spec('small_gicp', [str(bundle)])
    if exc.name != 'small_gicp' or spec is None:
        raise
    small_gicp = module_from_spec(spec)
    spec.loader.exec_module(small_gicp)


def _points(values):
    points = np.asarray(values, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Registration requires finite local XYZ coordinates')
    return points


def _yaw_seeds(ground, normals, tree, ground_level, air_level):
    """Search the circle on a small sample. Vertical faces help discriminate headings."""
    ids = np.linspace(0, len(ground) - 1, min(900, len(ground)), dtype=int)
    leveled = ground[ids] @ ground_level.T
    weights = .15 + 1 - (normals[ids] @ ground_level[2])**2

    def score(angle):
        yaw = Rotation.from_euler('z', angle, degrees=True).as_matrix()
        dist, _ = tree.query(leveled @ yaw @ air_level, distance_upper_bound=.75)
        merit = 1 - np.minimum(dist / .75, 1)**2
        return float((merit @ weights) / weights.sum())

    angles = np.arange(-180., 180., 6.)
    scores = np.array([score(angle) for angle in angles])
    peaks = np.flatnonzero((scores >= np.roll(scores, 1)) & (scores >= np.roll(scores, -1)))
    trials = []
    for peak in peaks[np.argsort(-scores[peaks], kind='stable')[:3]]:
        yaw = angles[peak]
        scores_near = [(score(yaw+d), yaw+d) for d in (-3., -1.5, 1.5, 3.)]
        trials.append(max([(scores[peak], yaw), *scores_near]))
    return sorted(trials, reverse=True)


def _assess(ground, normals, aerial, air_normals, tree, fit, ground_down, air_down):
    rotation = fit[:3, :3]
    moved = ground @ rotation.T + fit[:3, 3]
    distance, near = tree.query(moved, distance_upper_bound=.32)
    ids = np.flatnonzero(np.isfinite(distance))
    normal = air_normals[near[ids]]
    agreement = np.abs(np.sum((normals[ids] @ rotation.T) * normal, axis=1))
    use = agreement > .65
    pts, n = moved[ids[use]], normal[use]
    residual = np.abs(np.sum((pts-aerial[near[ids[use]]]) * n, axis=1))
    count = len(pts)
    info = 0.
    if count >= 6:
        centered = pts - pts.mean(0)
        scale = max(1., np.sqrt(np.mean(centered**2)))
        jacobian = np.column_stack((np.cross(centered/scale, n), n))
        eigen = np.linalg.eigvalsh(jacobian.T @ jacobian)
        info = float(eigen[0] / max(eigen[-1], 1e-10))
    slope = 1 - (n @ air_down)**2
    structural = int(np.count_nonzero(slope > .30))
    tilt = float(np.degrees(np.arccos(np.clip((rotation @ ground_down) @ air_down, -1., 1.))))
    median = float(np.median(residual)) if count else None
    reasons = []
    if count < 120 or count < .15 * len(ground) or structural < 60:
        reasons.append('insufficient_partial_surface_support')
    if info < 1e-4:
        reasons.append('degenerate_geometry')
    if median is None or median > .065:
        reasons.append('large_plane_residual')
    if tilt > 8:
        reasons.append('excessive_tilt_correction')
    score = np.sum((.15 + slope) * agreement[use]**2 / (1 + (residual/.05)**2)) / len(ground)
    return dict(inliers=count, structural_inliers=structural, inlier_ratio=count / len(ground),
                plane_median_m=median, information_ratio=info, tilt_correction_deg=tilt,
                score=float(score), rejection_reasons=reasons)


def register_surface_rotation(ground_xyz, ground_down, aerial_xyz, aerial_down, translation, error_bound_m):
    """Estimate air-to-ground rotation. The returned transform keeps the measured translation."""
    started = perf_counter()
    anchor = np.asarray(translation, dtype=float)
    if anchor.shape != (3,) or not np.isfinite(anchor).all() or not 0 < error_bound_m <= .5:
        raise ValueError('Registration requires a finite bounded relative translation')
    ground_level, air_level = map(gravity_rotation, (ground_down, aerial_down))
    g, a = map(_points, (ground_xyz, aerial_xyz))
    record = dict(method='partial_cloud_surface_rotation', execution_site='ground_receiver',
                  runtime_mode='semantic_cloud', rgb_forward_calls=0, accepted=False, inliers=0,
                  rejection_reasons=[], support=dict(ground_points=len(g), air_points=len(a)))

    def finish():
        return record, dict(ground_registration_prepare_ms=(prepared - started)*1000,
                            registration_compute_ms=(perf_counter() - prepared)*1000)

    prepared = started
    if min(len(g), len(a)) < 120:
        record['rejection_reasons'] = ['insufficient_cloud_points']
        return finish()
    # A spherical bound remains valid for tilted scans. Centre the partial scan
    # at the measured aircraft origin so that any fitted shift is directly testable.
    relative = g - anchor
    extent = np.linalg.norm(relative, axis=1).max() + error_bound_m + .70
    aerial = a[np.einsum('ij,ij->i', a, a) <= extent**2]
    if len(aerial) < 120:
        record['rejection_reasons'] = ['insufficient_cloud_points']
        return finish()
    target, target_tree = small_gicp.preprocess_points(aerial, .12, 12, 2)
    source, _ = small_gicp.preprocess_points(relative, .12, 12, 2)
    if min(len(source), len(target)) < 120:
        record['rejection_reasons'] = ['insufficient_voxel_support']
        return finish()
    ground, aerial = source.points()[:, :3], target.points()[:, :3]
    normals, air_normals = source.normals()[:, :3], target.normals()[:, :3]
    tree = cKDTree(aerial)
    prepared = perf_counter()
    seeds = _yaw_seeds(ground, normals, tree, ground_level, air_level)
    trials = []
    for score, yaw in seeds:
        if trials and not trials[0]['rejection_reasons'] and score < .8 * seeds[0][0]:
            break
        fit = np.eye(4)
        fit[:3, :3] = air_level.T @ Rotation.from_euler('z', -yaw, degrees=True).as_matrix() @ ground_level
        for radius in (.70, .20):
            result = small_gicp.align(target, source, target_tree, init_T_target_source=fit,
                                      max_correspondence_distance=radius, num_threads=2, max_iterations=24,
                                      rotation_epsilon=1e-4, translation_epsilon=.0007)
            fit = result.T_target_source
            if result.num_inliers < 120 or not np.isfinite(fit).all():
                break
        if result.num_inliers < 120 or not np.isfinite(fit).all():
            continue
        trial = _assess(ground, normals, aerial, air_normals, tree, fit, ground_level[2], air_level[2])
        # Permit one fine voxel of surface sampling error around the sensor bound.
        if np.linalg.norm(fit[:3, 3]) > error_bound_m + .12:
            trial['rejection_reasons'].append('relative_translation_inconsistent')
        if not result.converged:
            trial['rejection_reasons'].append('fine_alignment_not_converged')
        transform = np.eye(4)
        transform[:3, :3] = fit[:3, :3].T
        transform[:3, 3] = anchor
        trials.append(dict(**trial, seed_yaw_deg=float(yaw),
                           fitted_offset_m=(-fit[:3, :3].T @ fit[:3, 3]).tolist(),
                           candidate_t_ugv_body_uav_body=transform.tolist()))
    if not trials:
        record['rejection_reasons'] = ['insufficient_correspondences']
        return finish()
    trials.sort(key=lambda row: (not row['rejection_reasons'], row['score']), reverse=True)
    best = trials[0]
    rotation = np.array(best['candidate_t_ugv_body_uav_body'])[:3, :3]
    for other in trials[1:]:
        alternative = np.array(other['candidate_t_ugv_body_uav_body'])[:3, :3]
        angle = Rotation.from_matrix(alternative @ rotation.T).magnitude()
        if not other['rejection_reasons'] and angle > np.deg2rad(4) and other['score'] >= .88*best['score']:
            best['rejection_reasons'].append('ambiguous_relative_heading')
            break
    record.update(best, accepted=not best['rejection_reasons'], hypotheses_evaluated=len(trials))
    return finish()
