"""Heading-aware task inputs; historical symmetric samplers are unchanged."""
import hashlib
import numpy as np

DEFAULT_POINTS = 16384

def coordinates(points_world, body_world, body_rotation_world):
    points = np.asarray(points_world, dtype=np.float64)
    body = np.asarray(body_world, dtype=np.float64)
    rotation = np.asarray(body_rotation_world, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 3 or body.shape != (3,) or
            rotation.shape != (3, 3) or not np.isfinite(points).all() or
            not np.isfinite(body).all() or not np.isfinite(rotation).all() or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or
            not np.isclose(np.linalg.det(rotation), 1., atol=1e-6)):
        raise ValueError('Finite points, body position and proper rotation are required')
    forward = rotation[:2, 0]
    norm = np.linalg.norm(forward)
    if norm < 1e-6:
        raise ValueError('Vehicle heading has no horizontal projection')
    forward = forward / norm
    side = np.array([-forward[1], forward[0]])
    delta = points-body
    return np.c_[delta[:, :2]@forward, delta[:, :2]@side, delta[:, 2]]

def task_mask(points_world, body_world, body_rotation_world, *, front_m=30., rear_m=6., radius_m=30., vertical_m=5.):
    if not all(np.isfinite(x) and x > 0 for x in (front_m, rear_m, radius_m, vertical_m)):
        raise ValueError('Task extents must be finite and positive')
    local = coordinates(points_world, body_world, body_rotation_world)
    return ((local[:, 0] >= -rear_m) & (local[:, 0] <= front_m) &
            (np.linalg.norm(local[:, :2], axis=1) <= radius_m) & (np.abs(local[:, 2]) <= vertical_m))

def select_task_points(points_world, body_world, body_rotation_world, identity, *,
                       budget=DEFAULT_POINTS, seed=20260927, voxel_m=.5, **extents):
    """Nested fixed point order; labels never enter selection. Return real indices."""
    if isinstance(budget, bool) or not isinstance(budget, (int, np.integer)) or budget < 1:
        raise ValueError('Positive integer point budget required')
    if not np.isfinite(voxel_m) or voxel_m <= 0:
        raise ValueError('Positive voxel size required')
    local = coordinates(points_world, body_world, body_rotation_world)
    ids = np.flatnonzero(task_mask(points_world, body_world, body_rotation_world, **extents))
    if not len(ids):return ids
    cells = np.floor(local[ids]/voxel_m).astype(np.int64)
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    distance = np.sum((local[ids]/voxel_m-(cells+.5))**2, axis=1)
    order = np.lexsort((ids, distance, inverse))
    first = np.r_[True, inverse[order][1:] != inverse[order][:-1]]
    representatives = ids[order[first]]
    remaining = np.setdiff1d(ids, representatives, assume_unique=True)
    key = int.from_bytes(hashlib.sha256((identity+str(seed)).encode()).digest()[:8], 'little')
    rng = np.random.default_rng(key)
    ranked = np.r_[rng.permutation(representatives), rng.permutation(remaining)]
    return np.sort(ranked[:budget])
