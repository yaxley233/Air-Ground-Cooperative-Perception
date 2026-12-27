"""Input-only image health and geometric registration checks, without labels."""
import numpy as np
from scipy.spatial import cKDTree


def image_health(image, cfg=None):
    cfg = cfg or {}
    # Bounded sampling is a quality diagnostic, not model input subsampling.
    rgb = np.asarray(image)[::8, ::8, :3].astype(np.float32)/255.
    gray = rgb @ np.array([.2126, .7152, .0722], np.float32)
    lo, hi = np.percentile(gray, [10, 90])
    dark = float((gray < .04).mean()); bright = float((gray > .98).mean())
    reasons = []
    if hi < cfg.get('image_dark_p90', .08): reasons.append('insufficient_light')
    if bright > .95: reasons.append('saturated')
    if hi-lo < .015: reasons.append('no_image_contrast')
    return dict(healthy=not reasons, reasons=reasons, mean=float(gray.mean()),
                p10=float(lo), p90=float(hi), dark_fraction=dark, saturated_fraction=bright)


def registration_guard(ground, air, registration, cfg):
    """Validate RoMa with transmitted gravity and independent LiDAR overlap.

    Gravity comes from each sensor's own orientation, not a shared position or
    a simulator obstacle query. The candidate transform is never corrected with
    an oracle pose. Low overlap is rejection, not permission to fuse.
    """
    if not registration.get('accepted'): return registration
    from .geometry import transform_points
    reg = dict(registration); reasons = list(reg.get('rejection_reasons', []))
    t = np.asarray(reg['candidate_t_ugv_body_uav_body'])
    expected = np.asarray(ground['gravity_body'])
    measured = t[:3, :3] @ np.asarray(air['gravity_body'])
    angle = float(np.degrees(np.arccos(np.clip(expected @ measured, -1., 1.))))
    if angle > cfg.get('registration_gravity_deg', 3.): reasons.append('gravity_inconsistent')
    if reg.get('inliers', 0) < cfg.get('registration_min_inliers', 40): reasons.append('weak_metric_support')
    # Regular deterministic validation subset; all accepted returns are fused.
    placed = transform_points(air['body'][::8], t)
    distance = cKDTree(ground['body']).query(placed, workers=1)[0]
    close = distance < .5
    overlap = float(close.mean()) if len(close) else 0.
    median = float(np.median(distance[close])) if close.any() else None
    if overlap < cfg.get('registration_min_overlap', .08): reasons.append('insufficient_lidar_overlap')
    if median is None or median > cfg.get('registration_overlap_median_m', .18): reasons.append('inconsistent_lidar_overlap')
    reg.update(accepted=not reasons, rejection_reasons=reasons,
               independent_geometry=dict(gravity_error_deg=angle, overlap_fraction=overlap, overlap_median_m=median,
                 validation_points=len(distance), scope='gravity + own native LiDAR; no shared position'))
    return reg
