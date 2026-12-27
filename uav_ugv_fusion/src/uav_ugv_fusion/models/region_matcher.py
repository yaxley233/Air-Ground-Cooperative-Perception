"""Many-to-many surface association plus a separate rigid-anchor baseline.

This is not CLIPPER: no global combinatorial solver is implied or vendored.
"""
import numpy as np
from scipy.spatial import cKDTree
from ..geometry import transform_points


def surface_matches(a, b, tolerance=.1, normals_a=None, normals_b=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != 3 or b.shape[1] != 3
            or not np.isfinite(a).all() or not np.isfinite(b).all() or tolerance <= 0):
        raise ValueError('Invalid support geometry')
    if len(a) == 0 or len(b) == 0:
        return np.empty((0, 2), np.int64)
    edges = [(i, j) for i, js in enumerate(cKDTree(b).query_ball_point(a, tolerance)) for j in js]
    if normals_a is not None and normals_b is not None:
        edges = [(i,j) for i,j in edges if abs(np.dot(normals_a[i], normals_b[j])) >= .9]
    return np.asarray(edges, dtype=np.int64).reshape(-1, 2)


def fit_rigid(source, target):
    a, b = np.asarray(source, float), np.asarray(target, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a) < 3 or not np.isfinite([a, b]).all():
        raise ValueError('At least three finite paired anchors are required')
    ac, bc = a-a.mean(0), b-b.mean(0)
    if min(np.linalg.matrix_rank(ac), np.linalg.matrix_rank(bc)) < 2:
        raise ValueError('Collinear anchors cannot constrain SE(3)')
    u, _, vt = np.linalg.svd(ac.T @ bc)
    correction = np.diag([1., 1., np.linalg.det(vt.T @ u.T)])
    r = vt.T @ correction @ u.T
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, b.mean(0)-r @ a.mean(0)
    return t


def register_anchors(source, target, threshold=.2, iterations=128, min_inliers=4, seed=0):
    """RANSAC over caller-supplied static anchor pairs; returns no pose on failure."""
    a, b = np.asarray(source, float), np.asarray(target, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or not np.isfinite([a, b]).all():
        raise ValueError('Invalid anchors')
    if threshold <= 0 or iterations < 1 or min_inliers < 3:
        raise ValueError('Invalid registration thresholds')
    if len(a) < min_inliers:
        return None
    rng, best = np.random.default_rng(seed), np.zeros(len(a), bool)
    # Preserve the exact random sample sequence and the first maximum consensus.
    # Batched 3x3 SVD avoids thousands of Python calls and repeated validation of
    # internally constructed transforms. Memory is bounded independently of N.
    batch = max(1, min(128, 1000000 // max(len(a), 1)))
    best_count = 0
    for first in range(0, iterations, batch):
        ids = np.array([rng.choice(len(a), 3, replace=False)
                        for _ in range(min(batch, iterations-first))])
        aa, bb = a[ids], b[ids]
        am, bm = aa.mean(1), bb.mean(1)
        ac, bc = aa-am[:, None], bb-bm[:, None]
        valid = (np.linalg.matrix_rank(ac) >= 2) & (np.linalg.matrix_rank(bc) >= 2)
        if not valid.any(): continue
        u, _, vt = np.linalg.svd(ac[valid].transpose(0, 2, 1) @ bc[valid])
        v, ut = vt.transpose(0, 2, 1), u.transpose(0, 2, 1)
        correction = np.broadcast_to(np.eye(3), u.shape).copy()
        correction[:, 2, 2] = np.linalg.det(v @ ut)
        rotation = v @ correction @ ut
        translation = bm[valid]-(rotation @ am[valid, :, None])[..., 0]
        moved = a[None] @ rotation.transpose(0, 2, 1)+translation[:, None]
        inliers = np.linalg.norm(moved-b, axis=2) <= threshold
        counts = inliers.sum(1)
        chosen = int(np.argmax(counts))
        if counts[chosen] > best_count:
            best = inliers[chosen].copy(); best_count = int(counts[chosen])
    if best.sum() < min_inliers:
        return None
    t = fit_rigid(a[best], b[best])
    residual = np.linalg.norm(transform_points(a, t)-b, axis=1)
    inliers = residual <= threshold
    if inliers.sum() < min_inliers:
        return None
    return dict(t_target_source=t, inliers=inliers, rmse=float(np.sqrt(np.mean(residual[inliers]**2))),
                covariance=None, covariance_status='not_estimated')
