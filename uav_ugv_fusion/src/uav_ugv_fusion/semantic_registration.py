"""Global registration of predicted semantic LiDAR clouds, without RGB.

Each cloud is in its own body frame. Only its own gravity direction is supplied;
no world position, heading, labels, pose seed or image enters the solver. A
semantic BEV correlation supplies global yaw/translation hypotheses, followed by
robust six-DOF point-to-plane refinement. Inspired by semantic ICP, semantic scan
context and frequency-domain registration; this is an independent implementation.
"""
from time import perf_counter
import numpy as np
from scipy.fft import rfft2, irfft2
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .geometry import transform_points

DEFAULTS = dict(voxel_m=.25, max_points=10000, normal_neighbors=20,
                grid_size=128, grid_m=.75, yaw_step_deg=6, yaw_refine_deg=1,
                hypotheses=3, seed_score_ratio=.9, workers=1,
                min_points=120, min_overlap=.08, inlier_m=.3,
                min_inliers=120, max_plane_median_m=.09,
                min_information_ratio=1e-5, max_gravity_error_deg=3.,
                semantic_weight=True, yaw_batch=0, bounded_refinement=False)


def voxel_indices(xyz, size, maximum):
    cells = np.floor(xyz / size).astype(np.int32)
    order = np.lexsort((cells[:, 2], cells[:, 1], cells[:, 0]))
    first = np.r_[True, np.any(np.diff(cells[order], axis=0), axis=1)] if len(order) else np.empty(0, bool)
    ids = order[first]
    if len(ids) > maximum:
        ids = ids[np.linspace(0, len(ids)-1, maximum).astype(int)]
    return ids


def gravity_rotation(gravity):
    gravity = np.asarray(gravity, float)
    if gravity.shape != (3,) or not np.isfinite(gravity).all() or not .9 < np.linalg.norm(gravity) < 1.1:
        raise ValueError('A finite unit gravity vector in the local body frame is required')
    gravity = gravity / np.linalg.norm(gravity)
    v = np.cross(gravity, [0., 0., 1.]); c = gravity[2]
    if c < -1 + 1e-8:
        return np.diag([1., -1., -1.])
    k = np.array([[0., -v[2], v[1]], [v[2], 0., -v[0]], [-v[1], v[0], 0.]])
    return np.eye(3) + k + k @ k / (1 + c)


def prepare_cloud(body, probability, gravity, config=None):
    """Point/ray order is preserved when selecting probability and geometry."""
    cfg = {**DEFAULTS, **(config or {})}
    x, p = np.asarray(body), np.asarray(probability)
    gravity_rotation(gravity)
    if x.shape != (len(p), 3) or p.shape[1:] != (24,):
        raise ValueError('Semantic cloud dimensions disagree')
    if not np.isfinite(x).all() or not np.isfinite(p).all() or np.any(p < 0) or np.any(p.sum(1) <= 0):
        raise ValueError('Invalid semantic cloud measurements')
    ids = voxel_indices(x, cfg['voxel_m'], cfg['max_points'])
    points = np.asarray(x[ids], np.float32)
    probs = np.asarray(p[ids], np.float32)
    probs /= probs.sum(1, keepdims=True).clip(1e-12)
    normals = np.zeros_like(points)
    if len(points) >= 3:
        tree = cKDTree(points)
        _, nn = tree.query(points, k=min(cfg['normal_neighbors'], len(points)), workers=cfg['workers'])
        d = points[nn] - points[:, None]
        _, vec = np.linalg.eigh(d.transpose(0, 2, 1) @ d)
        normals = vec[:, :, 0].astype(np.float32)
    return dict(cloud_xyz=points, cloud_probability=probs, cloud_normal=normals,
                cloud_gravity=np.asarray(gravity, np.float64), cloud_schema=np.array([1], np.int32))


def _unpack(pack, cfg):
    if np.asarray(pack.get('cloud_schema')).tolist() != [1]:
        raise ValueError('Unsupported semantic registration cloud schema')
    x = np.asarray(pack['cloud_xyz'], float)
    p = np.asarray(pack['cloud_probability'], np.float32)
    n = np.asarray(pack['cloud_normal'], float)
    if x.shape != (len(p), 3) or p.shape[1:] != (24,) or n.shape != x.shape:
        raise ValueError('Invalid registration cloud shape')
    if len(x) > cfg['max_points'] or not all(np.isfinite(a).all() for a in (x, p, n)):
        raise ValueError('Invalid registration cloud size or values')
    if np.any(p < 0) or np.any(p.sum(1) <= 0):
        raise ValueError('Invalid registration class probabilities')
    r = gravity_rotation(pack['cloud_gravity'])
    y = x @ r.T
    terrain = p[:, [1, 2, 3, 8, 15, 18, 21]].sum(1) > .6
    z = float(np.median(y[terrain, 2])) if terrain.any() else (float(np.percentile(y[:, 2], 85)) if len(x) else 0.)
    height = z - y[:, 2]
    geometry = ((height > .6) & (height < 12)).astype(np.float32)
    if cfg['semantic_weight']:
        weights = np.stack([geometry, p[:, 5]+p[:, 4]+p[:, 7]+p[:, 14],
                            p[:, 6]+p[:, 12]+p[:, 23]])
    else:
        weights = geometry[None]
    return dict(x=x, p=p, n=n, r=r, y=y, z=z, weights=weights, tree=cKDTree(x))


def _rasters(cloud, angles, cfg):
    size, cell = cfg['grid_size'], cfg['grid_m']
    result = []
    for angle in angles:
        rad = np.deg2rad(angle); c, s = np.cos(rad), np.sin(rad)
        xy = cloud['y'][:, :2] @ np.array([[c, s], [-s, c]])
        ij = np.floor(xy/cell + size//2).astype(np.int32)
        valid = (ij >= 0).all(1) & (ij < size).all(1)
        key = ij[valid, 1]*size + ij[valid, 0]
        channels = []
        for weight in cloud['weights']:
            grid = np.bincount(key, weights=weight[valid], minlength=size*size).reshape(size, size)
            channels.append(np.minimum(grid, 1.).astype(np.float32))
        result.append(channels)
    return gaussian_filter(np.asarray(result), sigma=(0, 0, .7, .7))


def _peaks(ground_fft, air, angles, cfg):
    # Zero padding makes this linear cross-correlation: no wrapped observations.
    size = cfg['grid_size']*2
    b = _rasters(air, angles, cfg)
    f = rfft2(b, s=(size, size), workers=cfg['workers'])
    correlation = irfft2(np.sum(ground_fft[None]*np.conj(f), axis=1),
                        s=(size, size), workers=cfg['workers'])
    cell = cfg['grid_m']
    peaks = []
    for angle, plane in zip(angles, correlation):
        # Signed FFT shifts straddle the array boundary at zero translation.
        local = plane == maximum_filter(plane, size=3, mode='wrap')
        iy, ix = np.nonzero(local & (plane > 0) & (plane >= plane.max()*cfg['seed_score_ratio']))
        order = np.argsort(-plane[iy, ix], kind='stable')
        placements = []
        for j in order:
            x, y = int(ix[j]), int(iy[j])
            dx = (x if x < size//2 else x-size)*cell
            dy = (y if y < size//2 else y-size)*cell
            if any(np.hypot(dx-p[2], dy-p[3]) <= 2*cell for p in placements):
                continue
            placements.append((float(plane[y, x]), float(angle), dx, dy))
            if len(placements) >= cfg['hypotheses']:
                break
        peaks.extend(placements)
    return peaks


def global_seeds(ground, air, cfg):
    size = cfg['grid_size']*2
    a = _rasters(ground, [0.], cfg)[0]
    f = rfft2(a, s=(size, size), workers=cfg['workers'])
    angles = np.arange(-180, 180, cfg['yaw_step_deg'])
    batch = cfg['yaw_batch'] or len(angles)
    if type(batch) is not int or batch < 1:
        raise ValueError('Yaw batch must be a nonnegative integer')
    coarse = sorted((seed for start in range(0,len(angles),batch)
                     for seed in _peaks(f,air,angles[start:start+batch],cfg)), reverse=True)
    modes = []
    for candidate in coarse:
        if any(abs((candidate[1]-v[1]+180)%360-180) < 12
               and np.hypot(candidate[2]-v[2], candidate[3]-v[3]) <= 2*cfg['grid_m'] for v in modes):
            continue
        modes.append(candidate)
        if len(modes) >= cfg['hypotheses']:
            break
    refined = []
    fine_by_angle = {}
    for mode in modes:
        _, angle, dx, dy = mode
        half = cfg['yaw_step_deg']/2
        if angle not in fine_by_angle:
            fine_by_angle[angle] = _peaks(f, air, np.arange(angle-half, angle+half+.1,
                                                           cfg['yaw_refine_deg']), cfg)
        # Keep the refinement in this XY basin, even when another copy has
        # exactly the same score at every fine yaw.
        siblings = [other for other in modes if other[1] == angle and other != mode]
        reach = cfg['grid_m']*(2 + cfg['grid_size']*np.deg2rad(half))
        nearby = []
        for peak in fine_by_angle[angle]:
            distance = np.hypot(peak[2]-dx, peak[3]-dy)
            if distance <= reach and all(distance <= np.hypot(peak[2]-p[2], peak[3]-p[3]) for p in siblings):
                nearby.append(peak)
        refined.append(max([mode, *nearby]))
    refined.sort(reverse=True)
    seeds = []
    for score, angle, dx, dy in refined:
        if seeds and score < cfg['seed_score_ratio']*refined[0][0]:
            continue
        m = np.eye(4)
        m[:3, :3] = ground['r'].T @ Rotation.from_euler('z', angle, degrees=True).as_matrix() @ air['r']
        m[:3, 3] = ground['r'].T @ np.array([dx, dy, ground['z']-air['z']])
        seeds.append((m, dict(score=score, yaw_deg=angle, xy_m=[dx, dy])))
    return seeds


def refine(ground, air, matrix, cfg):
    iterations = 0
    for radius, limit in [(1., 8), (.4, 8), (.2, 10)]:
        for _ in range(limit):
            y = transform_points(air['x'], matrix)
            bound = radius if cfg['bounded_refinement'] else np.inf
            distance, idx = ground['tree'].query(y, workers=cfg['workers'],distance_upper_bound=bound)
            if cfg['bounded_refinement']:
                # A query without a neighbour has distance inf and index len(tree).
                # It must be removed by the existing radius mask before fitting.
                idx[~np.isfinite(distance)] = 0
            normals = ground['n'][idx]
            agreement = np.abs(np.sum((air['n']@matrix[:3, :3].T)*normals, axis=1))
            use = (distance < radius) & (agreement > .5)
            if use.sum() < cfg['min_points']:
                break
            yy, nn = y[use], normals[use]
            residual = np.sum((yy-ground['x'][idx[use]])*nn, axis=1)
            weight = (1-np.minimum(np.abs(residual)/radius, 1)**2)**2
            if cfg['semantic_weight']:
                semantic = np.sum(air['p'][use]*ground['p'][idx[use]], axis=1)
                weight *= np.sqrt(.05+semantic)
            j = np.c_[np.cross(yy, nn), nn]
            step = np.linalg.lstsq(j.T@(weight[:, None]*j), -j.T@(weight*residual), rcond=1e-8)[0]
            if not np.isfinite(step).all() or np.linalg.norm(step[:3]) > .25 or np.linalg.norm(step[3:]) > 2.:
                break
            delta = np.eye(4); delta[:3, :3] = Rotation.from_rotvec(step[:3]).as_matrix(); delta[:3, 3] = step[3:]
            matrix = delta @ matrix; iterations += 1
            if np.linalg.norm(step) < 1e-5:
                break
    return matrix, iterations


def assess(ground, air, matrix, cfg):
    moved = transform_points(air['x'], matrix)
    distance, idx = ground['tree'].query(moved, workers=cfg['workers'])
    normal = ground['n'][idx]
    use = (distance <= cfg['inlier_m']) & (np.abs(np.sum((air['n']@matrix[:3, :3].T)*normal, axis=1)) > .5)
    count = int(use.sum()); ratio = count/max(len(moved), 1)
    reasons = []
    if count < cfg['min_inliers']: reasons.append('insufficient_geometric_support')
    if ratio < cfg['min_overlap']: reasons.append('low_geometric_overlap')
    median = None; information_ratio = 0.
    if count >= 6:
        residual = np.sum((moved[use]-ground['x'][idx[use]])*normal[use], axis=1)
        median = float(np.median(np.abs(residual)))
        centered = moved[use]-moved[use].mean(0)
        scale = max(float(np.sqrt(np.mean(centered**2))), 1.)
        j = np.c_[np.cross(centered/scale, normal[use]), normal[use]]
        eigen = np.linalg.eigvalsh(j.T@j)
        information_ratio = float(eigen[0]/max(eigen[-1], 1e-12))
    if median is None or median > cfg['max_plane_median_m']: reasons.append('large_plane_residual')
    if information_ratio < cfg['min_information_ratio']: reasons.append('degenerate_geometry')
    gravity_error = np.degrees(np.arccos(np.clip((matrix[:3, :3]@air['r'][2])@ground['r'][2], -1., 1.)))
    if gravity_error > cfg['max_gravity_error_deg']: reasons.append('gravity_inconsistent')
    return dict(accepted=not reasons, rejection_reasons=reasons, inliers=count,
                inlier_ratio=ratio, plane_median_m=median, information_ratio=information_ratio,
                gravity_error_deg=float(gravity_error),
                geometric_score=float(np.sum(np.maximum(0, 1-distance/cfg['inlier_m'])*use)/max(len(moved), 1)))


def register_semantic_clouds(ground_pack, air_pack, config=None):
    """Strict local-input interface, canonical output maps air body to ground body."""
    cfg = {**DEFAULTS, **(config or {})}; start = perf_counter()
    ground, air = _unpack(ground_pack, cfg), _unpack(air_pack, cfg)
    timing = dict(cloud_unpack_ms=1000*(perf_counter()-start))
    record = dict(method='semantic_bev_point_plane', accepted=False, rejection_reasons=[],
                  inliers=0, execution_site='ground_receiver', runtime_mode='semantic_cloud',
                  rgb_forward_calls=0, precise_fallback=False,
                  support=dict(ground_points=len(ground['x']), air_points=len(air['x'])))
    if min(len(ground['x']), len(air['x'])) < cfg['min_points']:
        record['rejection_reasons'] = ['insufficient_cloud_points']
        timing['registration_compute_ms'] = 1000*(perf_counter()-start)
        return record, timing
    tick = perf_counter(); seeds = global_seeds(ground, air, cfg)
    timing['cloud_global_ms'] = 1000*(perf_counter()-tick)
    trials = []; tick = perf_counter()
    for seed, coarse in seeds:
        matrix, iterations = refine(ground, air, seed.copy(), cfg)
        quality = assess(ground, air, matrix, cfg)
        trials.append(dict(**quality, coarse=coarse, iterations=iterations,
                           candidate_t_ugv_body_uav_body=matrix.tolist()))
    timing['cloud_refinement_ms'] = 1000*(perf_counter()-tick)
    if trials:
        selected = max(trials, key=lambda item: (item['accepted'], item['geometric_score']))
        selected_points = transform_points(air['x'], np.asarray(selected['candidate_t_ugv_body_uav_body']))
        for trial in trials:
            points = transform_points(air['x'], np.asarray(trial['candidate_t_ugv_body_uav_body']))
            displacement = float(np.max(np.linalg.norm(points-selected_points, axis=1)))
            trial['max_displacement_from_selected_m'] = displacement
            trial['equivalent_to_selected'] = displacement <= cfg['inlier_m']
        record.update(selected)
        # Distinct coarse yaw seeds can converge to the same fine alignment.
        # Ambiguity concerns geometrically different placements, not seed count.
        alternatives = [r for r in trials if r['accepted'] and not r['equivalent_to_selected']]
        record['equivalent_hypotheses'] = sum(r['accepted'] and r['equivalent_to_selected'] for r in trials)
        if any(r['geometric_score'] >= .98*selected['geometric_score'] for r in alternatives):
            record['accepted'] = False; record['rejection_reasons'] = ['ambiguous_global_alignment']
        record['hypotheses'] = [{k: v for k, v in r.items() if k != 'candidate_t_ugv_body_uav_body'} for r in trials]
    else:
        record['rejection_reasons'] = ['no_global_hypothesis']
    timing['registration_compute_ms'] = 1000*(perf_counter()-start)
    return record, timing
