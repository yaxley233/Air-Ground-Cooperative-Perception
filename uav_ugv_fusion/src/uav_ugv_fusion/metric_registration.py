"""RGB warp + native depth registration in separate optical camera frames.

This module consumes no world pose, semantic/instance label or rendered depth.
Every transform maps source column vectors into target coordinates, in metres.
"""
import time
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from .geometry import project, transform_points, rigid_transform
from .models.region_matcher import register_anchors, fit_rigid


def sample_field(field, uv, image_size):
    field = np.asarray(field)[0]
    uv = np.asarray(uv, float)
    coords = (uv + .5) * np.array([field.shape[1], field.shape[0]]) / image_size - .5
    return np.stack([map_coordinates(field[..., i], [coords[:, 1], coords[:, 0]],
                                    order=1, mode='grid-constant', cval=0., prefilter=False)
                     for i in range(field.shape[2])], axis=1)


def visible_native(points, rays, chunks, ages, k, size, config):
    """Native-only nearest return per image cell. Missing rays stay missing."""
    uv, front = project(points, k)
    mask = (front & (np.linalg.norm(points, axis=1) >= .5)
            & (np.linalg.norm(points, axis=1) <= config['max_range_m'])
            & (uv[:, 0] >= 0) & (uv[:, 0] <= size[0]-1)
            & (uv[:, 1] >= 0) & (uv[:, 1] <= size[1]-1))
    ids = np.flatnonzero(mask)
    cell = np.floor(uv[ids] / config['zbuffer_cell_px']).astype(np.int64)
    flat = cell[:, 1] * int(np.ceil(size[0] / config['zbuffer_cell_px'])) + cell[:, 0]
    order = np.lexsort((rays[ids], points[ids, 2], flat))
    first = np.r_[True, np.diff(flat[order]) != 0] if len(ids) else np.empty(0, bool)
    ids = ids[order[first]]
    out = dict(points_camera=points[ids], uv=uv[ids], ray_index=rays[ids],
               chunk_index=chunks[ids], age_s=ages[ids], k=k, image_size=size)
    tile = np.floor(uv[ids] / config['sample_tile_px']).astype(np.int64)
    key = tile[:, 1] * int(np.ceil(size[0] / config['sample_tile_px'])) + tile[:, 0]
    dist = np.sum((uv[ids]/config['sample_tile_px']-(tile+.5))**2, axis=1)
    order = np.lexsort((rays[ids], dist, key))
    first = np.r_[True, np.diff(key[order]) != 0] if len(ids) else np.empty(0, bool)
    chosen = order[first]
    budget = config['max_source_points']
    if len(chosen) > budget:
        chosen = chosen[np.linspace(0, len(chosen)-1, budget).astype(int)]
    elif len(chosen) < min(budget, len(ids)):
        remaining = np.setdiff1d(np.arange(len(ids)), chosen)
        count = min(budget-len(chosen), len(remaining))
        chosen = np.r_[chosen, remaining[np.linspace(0, len(remaining)-1, count).astype(int)]]
    out['sample_index'] = np.sort(chosen)
    return out, dict(native_finite_returns=len(points), front_range_image=int(mask.sum()),
                     native_visible=len(ids), sampled=len(chosen))


def correspondences(own, other, pred, direction, config):
    ids = own['sample_index']
    source_uv = own['uv'][ids]
    reverse = 'BA' if direction == 'AB' else 'AB'
    warp = sample_field(pred['warp_'+direction], source_uv, own['image_size'])
    target_uv = (warp+1)*other['image_size']/2-.5
    confidence = sample_field(pred['overlap_'+direction], source_uv, own['image_size'])[:, 0]
    backward = sample_field(pred['warp_'+reverse], target_uv, other['image_size'])
    back_uv = (backward+1)*own['image_size']/2-.5
    back_conf = sample_field(pred['overlap_'+reverse], target_uv, other['image_size'])[:, 0]
    cycle = np.linalg.norm(back_uv-source_uv, axis=1)
    inside = (np.isfinite(target_uv).all(1) & (target_uv >= 0).all(1)
              & (target_uv <= other['image_size']-1).all(1))
    confident = inside & (confidence >= config['overlap_threshold']) & (back_conf >= config['overlap_threshold'])
    good = confident & (cycle <= config['cycle_threshold_px'])
    chosen = np.flatnonzero(good)
    result = dict(source_index=ids[chosen], source_uv=source_uv[chosen], target_uv=target_uv[chosen],
                  source_xyz=own['points_camera'][ids[chosen]], confidence=confidence[chosen],
                  cycle_px=cycle[chosen], ray_source=own['ray_index'][ids[chosen]])
    counts = dict(sampled=len(ids), target_inside=int(inside.sum()),
                  bidirectional_confident=int(confident.sum()), cycle_consistent=len(chosen))
    if not len(chosen) or not len(other['uv']):
        distances = np.full(len(chosen), np.inf); nearest = np.zeros(len(chosen), int)
        depth_ok = np.zeros(len(chosen), bool); edge = depth_ok.copy()
    else:
        tree = cKDTree(other['uv'])
        distances, nearest = tree.query(result['target_uv'])
        ds, ns = tree.query(result['target_uv'], k=min(8, len(other['uv'])),
                            distance_upper_bound=config['depth_neighbour_radius_px'])
        ds, ns = np.asarray(ds).reshape(len(chosen), -1), np.asarray(ns).reshape(len(chosen), -1)
        zs = other['points_camera'][ns.clip(max=len(other['uv'])-1), 2]
        zmin = np.min(np.where(np.isfinite(ds), zs, np.inf), axis=1)
        zmax = np.max(np.where(np.isfinite(ds), zs, -np.inf), axis=1)
        edge = (zmax-zmin) > (config['depth_edge_abs_m']+config['depth_edge_rel']*zmin)
        depth_ok = (distances <= config['depth_lookup_radius_px']) & ~edge
        # One target ray must not manufacture several independent 3D anchors.
        take = np.flatnonzero(depth_ok)
        order = np.lexsort((take, distances[take], -result['confidence'][take], nearest[take]))
        ordered = take[order]
        unique = np.r_[True, np.diff(nearest[ordered]) != 0] if len(take) else np.empty(0, bool)
        depth_ok[:] = False; depth_ok[ordered[unique]] = True
    target_xyz = np.full((len(chosen), 3), np.nan)
    target_ray = np.full(len(chosen), -1, np.int64)
    if len(other['uv']) and len(chosen):
        target_xyz[depth_ok] = other['points_camera'][nearest[depth_ok]]
        target_ray[depth_ok] = other['ray_index'][nearest[depth_ok]]
    result.update(target_xyz=target_xyz, target_ray=target_ray, depth_ok=depth_ok,
                  depth_pixel_distance=distances, depth_edge=edge)
    counts.update(target_depth_near=int((distances <= config['depth_lookup_radius_px']).sum()),
                  target_depth_edge=int(((distances <= config['depth_lookup_radius_px']) & edge).sum()),
                  unique_depth_pairs=int(depth_ok.sum()))
    return result, counts


def gate_fit(matrix, inliers, xyz, source_uv, target_uv, config):
    reasons = []
    n = int(inliers.sum()); ratio = n / max(len(inliers), 1)
    if n < config['min_inliers']: reasons.append('insufficient_inliers')
    if ratio < config['min_inlier_ratio']: reasons.append('low_inlier_ratio')
    singular, coverage = [], {}
    if n >= 3:
        singular = np.linalg.svd(xyz[inliers]-xyz[inliers].mean(0), compute_uv=False)
        if singular[1] / max(singular[0], 1e-12) < config['min_singular_ratio']:
            reasons.append('near_collinear')
        for name, uv in [('source', source_uv), ('target', target_uv)]:
            span = np.ptp(uv[inliers], axis=0)
            tiles = len(np.unique(np.floor(uv[inliers]/config['coverage_tile_px']), axis=0))
            coverage[name] = dict(span_px=span.tolist(), tiles=tiles)
            if tiles < config['min_tiles'] or np.min(span) < config['min_span_px']:
                reasons.append(name+'_limited_spatial_support')
    rigid_transform(matrix)
    return dict(accepted=not reasons, rejection_reasons=reasons, inliers=n,
                inlier_ratio=ratio, singular_values_m=np.asarray(singular).tolist(), coverage=coverage)


def sparse_validated_fit(own, other, pred, config, budget=1024):
    """Spatially spread fitting rays, then disjoint rays validate the pose.

    Validation never refits the candidate or uses world coordinates/labels.
    All aerial semantic returns are retained independently of this fit budget.
    """
    ids=own['sample_index']
    if budget < config['min_inliers']: raise ValueError('Source budget below minimum inliers')
    # visible_native sorts by image cells; evenly spaced entries span the image.
    take=np.unique(np.linspace(0,len(ids)-1,min(budget,len(ids))).astype(int)) if len(ids) else np.empty(0,int)
    fitting=dict(own,sample_index=ids[take])
    matches,counts=correspondences(fitting,other,pred,'AB',config)
    rec,_=estimate_one(matches,other['k'],'rigid_ransac',config)
    remaining=np.delete(ids,take)
    rec['fit_source_points']=len(take);rec['heldout_source_points']=len(remaining)
    if not rec['accepted']:return rec,counts
    check,check_counts=correspondences(dict(own,sample_index=remaining),other,pred,'AB',config)
    valid=check['depth_ok'];source=check['source_xyz'][valid];target=check['target_xyz'][valid]
    matrix=np.asarray(rec['candidate_t_target_source'])
    residual=np.linalg.norm(transform_points(source,matrix)-target,axis=1)
    inliers=residual<=config['rigid_inlier_m']
    gate=gate_fit(matrix,inliers,source,check['source_uv'][valid],check['target_uv'][valid],config)
    rec['heldout_validation']=dict(gate,correspondences=check_counts,
        residual_median_m=float(np.median(residual)) if len(residual) else None)
    if not gate['accepted']:
        rec['accepted']=False;rec['rejection_reasons']=['heldout_'+r for r in gate['rejection_reasons']]
    return rec,counts


def estimate_one(matches, other_k, method, config):
    start = time.perf_counter()
    use = matches['depth_ok'] if method.startswith('rigid') else np.ones(len(matches['source_xyz']), bool)
    source, target = matches['source_xyz'][use], matches['target_uv'][use]
    record = dict(method=method, candidates=len(source), accepted=False,
                  rejection_reasons=['insufficient_candidates'], inliers=0)
    arrays = dict(candidate_indices=np.flatnonzero(use), inlier_mask=np.zeros(len(source), bool))
    if len(source) < config['min_inliers']:
        record['seconds'] = time.perf_counter()-start
        return record, arrays
    matrix = None
    try:
        if method == 'pnp':
            cv2.setRNGSeed(config['seed'])
            ok, rv, tv, ii = cv2.solvePnPRansac(np.ascontiguousarray(source), np.ascontiguousarray(target),
                other_k, None, iterationsCount=config['ransac_iterations'],
                reprojectionError=config['pnp_reprojection_px'], confidence=.999, flags=cv2.SOLVEPNP_EPNP)
            if ok and ii is not None and len(ii) >= 6:
                idx = ii.ravel()
                rv, tv = cv2.solvePnPRefineLM(source[idx], target[idx], other_k, None, rv, tv)
                matrix = np.eye(4); matrix[:3, :3] = cv2.Rodrigues(rv)[0]; matrix[:3, 3] = tv.ravel()
                moved = transform_points(source, matrix); projected, front = project(moved, other_k)
                residual = np.linalg.norm(projected-target, axis=1)
                residual[~front] = np.inf
                inliers = residual <= config['pnp_reprojection_px']
                record['residual_unit'] = 'pixel'
        else:
            dest = matches['target_xyz'][use]
            if method == 'rigid_ransac':
                fit = register_anchors(source, dest, threshold=config['rigid_inlier_m'],
                    iterations=config['ransac_iterations'], min_inliers=config['min_inliers'], seed=config['seed'])
                if fit is not None: matrix = fit['t_target_source']
            elif method == 'rigid_all': matrix = fit_rigid(source, dest)
            else: raise ValueError('Unknown method')
            if matrix is not None:
                residual = np.linalg.norm(transform_points(source, matrix)-dest, axis=1)
                inliers = residual <= config['rigid_inlier_m']
                record['residual_unit'] = 'metre'
        if matrix is None:
            record['rejection_reasons'] = ['robust_estimation_failed']
        else:
            record.update(gate_fit(matrix, inliers, source, matches['source_uv'][use], target, config))
            record['candidate_t_target_source'] = matrix.tolist()
            record['residual_inlier_median'] = float(np.median(residual[inliers])) if inliers.any() else None
            arrays.update(inlier_mask=inliers, residual=residual)
    except (cv2.error, ValueError, np.linalg.LinAlgError) as error:
        record['rejection_reasons'] = ['solver_error']; record['error'] = str(error)
    record['seconds'] = time.perf_counter()-start
    return record, arrays


def estimate_pair(ugv, uav, pred, config, *, shuffled=False):
    start = time.perf_counter(); records, arrays, counts = {}, {}, {}
    for direction, own, other in [('AB', ugv, uav), ('BA', uav, ugv)]:
        matches, counts[direction] = correspondences(own, other, pred, direction, config)
        if shuffled:
            rng = np.random.default_rng(config['seed'])
            order = rng.permutation(len(matches['source_xyz']))
            for name in ['target_uv', 'target_xyz', 'target_ray', 'depth_ok']:
                matches[name] = matches[name][order]
        methods = ['pnp', 'rigid_ransac', 'rigid_all'] if direction == 'AB' else ['pnp']
        for method in methods:
            key = method+'_'+direction
            record, fit_arrays = estimate_one(matches, other['k'], method, config)
            record['direction'] = direction
            if 'candidate_t_target_source' in record:
                matrix = np.asarray(record['candidate_t_target_source'])
                canonical = np.linalg.inv(matrix) if direction == 'AB' else matrix
                record['candidate_t_ugv_camera_uav_camera'] = canonical.tolist()
                body = ugv['t_body_camera'] @ canonical @ np.linalg.inv(uav['t_body_camera'])
                record['candidate_t_ugv_body_uav_body'] = body.tolist()
            records[key] = record
            arrays.update({key+'_'+k: v for k, v in fit_arrays.items()})
        arrays.update({direction+'_'+k: v for k, v in matches.items()})
    return dict(methods=records, support_counts=counts, processing_seconds=time.perf_counter()-start,
                covariance_status='not_estimated', fault_injected=shuffled), arrays
