"""Metric geometry. T_target_source maps column vectors source -> target.

Camera coordinates: optical X right, Y down, Z forward. World coordinates are
explicitly supplied by the adapter; all computations here use float64 metres.
"""
from enum import IntEnum
import numpy as np


class Visibility(IntEnum):
    UNKNOWN = 0
    VISIBLE = 1
    OCCLUDED = 2
    OUTSIDE = 3
    INCONSISTENT = 4


def rigid_transform(value):
    t = np.asarray(value, dtype=np.float64)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-6)):
        raise ValueError('Expected a proper SE(3) transform')
    return t


def transform_points(points, t_target_source):
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError('Expected Nx3 points')
    t = rigid_transform(t_target_source)
    return p @ t[:3, :3].T + t[:3, 3]


def camera_intrinsics(width, height, horizontal_fov_degrees):
    if width <= 0 or height <= 0 or not 0 < horizontal_fov_degrees < 180:
        raise ValueError('Invalid pinhole camera')
    f = width / (2 * np.tan(np.deg2rad(horizontal_fov_degrees) / 2))
    return np.array([[f, 0, (width-1)/2], [0, f, (height-1)/2], [0, 0, 1.]])


def validate_intrinsics(k):
    k = np.asarray(k, dtype=np.float64)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0
            or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError('Invalid intrinsics')
    return k


def project(points_camera, k):
    k = validate_intrinsics(k)
    p = np.asarray(points_camera, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError('Expected Nx3 points')
    front = np.isfinite(p).all(1) & (p[:, 2] > 1e-6)
    uv = np.full((len(p), 2), np.nan)
    homogeneous = p[front] @ k.T
    uv[front] = homogeneous[:, :2] / homogeneous[:, 2:3]
    return uv, front


def classify_visibility(points_camera, depth_planar_m, k, absolute_tolerance=.1,
                        relative_tolerance=.002, max_depth=650.):
    """Nearest-pixel depth test; missing depth stays unknown, never free.

    Depth must belong to this camera at the image capture time. For sparse
    LiDAR z-buffers, unobserved pixels MUST be NaN (no depth interpolation).
    """
    d = np.asarray(depth_planar_m)
    if (d.ndim != 2 or not np.isfinite([absolute_tolerance, relative_tolerance, max_depth]).all()
            or min(absolute_tolerance, relative_tolerance) < 0 or max_depth <= 0):
        raise ValueError('Invalid depth or visibility tolerance')
    p = np.asarray(points_camera, dtype=np.float64)
    uv, front = project(p, k)
    h, w = d.shape
    inside = front & (uv[:, 0] >= 0) & (uv[:, 0] <= w-1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h-1)
    status = np.full(len(p), Visibility.OUTSIDE, dtype=np.uint8)
    ids = np.flatnonzero(inside)
    pix = np.rint(uv[ids]).astype(np.int64)
    observed = d[pix[:, 1], pix[:, 0]]
    valid = np.isfinite(observed) & (observed > 0) & (observed < max_depth)
    delta = p[ids, 2] - observed
    tolerance = absolute_tolerance + relative_tolerance * observed
    status[ids] = Visibility.UNKNOWN
    status[ids[valid & (np.abs(delta) <= tolerance)]] = Visibility.VISIBLE
    status[ids[valid & (delta > tolerance)]] = Visibility.OCCLUDED
    status[ids[valid & (delta < -tolerance)]] = Visibility.INCONSISTENT
    return status, uv


def backproject(depth_planar_m, k, stride=1, max_range=80.):
    if stride < 1 or int(stride) != stride or not np.isfinite(max_range) or max_range <= 0:
        raise ValueError('Invalid sampling/range')
    d = np.asarray(depth_planar_m)
    if d.ndim != 2:
        raise ValueError('Expected HxW planar depth')
    y, x = np.mgrid[0:d.shape[0]:stride, 0:d.shape[1]:stride]
    pixels = np.stack((x.ravel(), y.ravel()), axis=1)
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(validate_intrinsics(k)).T
    z = d[y, x].ravel()
    points = rays * z[:, None]
    valid = np.isfinite(points).all(1) & (z > 0) & (np.linalg.norm(points, axis=1) <= max_range)
    return points[valid], pixels[valid]


def sensor_to_camera(t_world_body_image, t_body_camera, t_world_body_scan, t_body_lidar):
    """Two-time motion compensation; caller must provide poses in one clock/frame."""
    return (np.linalg.inv(rigid_transform(t_world_body_image) @ rigid_transform(t_body_camera))
            @ rigid_transform(t_world_body_scan) @ rigid_transform(t_body_lidar))


def point_covariance(point, pose_covariance, measurement_covariance=None):
    """Left perturbation [translation(m), rotation(rad)] in the point's world frame."""
    p = np.asarray(point, dtype=np.float64)
    c = np.asarray(pose_covariance, dtype=np.float64)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError('Invalid point')
    validate_covariance(c, 6)
    x, y, z = p
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    j = np.c_[np.eye(3), -skew]
    out = j @ c @ j.T
    if measurement_covariance is not None:
        m = np.asarray(measurement_covariance, dtype=np.float64)
        validate_covariance(m, 3)
        out += m
    return out


def validate_covariance(covariance, dimensions):
    c = np.asarray(covariance)
    if (c.shape != (dimensions, dimensions) or not np.isfinite(c).all()
            or not np.allclose(c, c.T, atol=1e-10) or np.linalg.eigvalsh(c).min() < -1e-10):
        raise ValueError('Covariance must be finite, symmetric and positive semidefinite')


def support_probability(mean, covariance, lower, upper):
    """Conservative Gaussian box probability lower bound via union bound.

    Uses marginal CDFs, valid with correlated axes; does not pretend a product
    of marginals is the exact full-covariance box integral.
    """
    from scipy.special import ndtr
    mean, lower, upper = (np.asarray(x, dtype=np.float64) for x in (mean, lower, upper))
    c = np.asarray(covariance, dtype=np.float64)
    validate_covariance(c, 3)
    if any(x.shape != (3,) for x in (mean, lower, upper)) or not np.isfinite([mean, lower, upper]).all() or np.any(lower >= upper):
        raise ValueError('Invalid support bounds')
    sd = np.sqrt(np.maximum(np.diag(c), 0))
    marginal = ((mean >= lower) & (mean < upper)).astype(float)
    active = sd > 1e-12
    marginal[active] = ndtr((upper[active]-mean[active])/sd[active]) - ndtr((lower[active]-mean[active])/sd[active])
    return float(np.clip(1 - np.sum(1-marginal), 0, 1))


def voxel_keys(points, size=.2, origin=(0., 0., 0.)):
    p, o = np.asarray(points, dtype=np.float64), np.asarray(origin, dtype=np.float64)
    if (p.ndim != 2 or p.shape[1] != 3 or o.shape != (3,) or not np.isfinite(p).all()
            or not np.isfinite(o).all() or not np.isfinite(size) or size <= 0):
        raise ValueError('Invalid voxel geometry')
    return np.floor((p-o)/size).astype(np.int64)
