"""Native-only, terrain-relative point priority for the 0--3 m task.

The lower surface is a geometric estimate, never a ground-truth terrain model.
Unknown support remains eligible for the context reserve. No labels or camera
depth enter this module; returned indices always identify original returns.
"""
import hashlib
import numpy as np
from scipy.ndimage import distance_transform_edt, grey_opening
from scipy.spatial import cKDTree


def lower_surface(points_local, cell_m=1., support_radius_m=2., *, workers=1):
    """Estimate a local lower envelope in gravity-aligned NED coordinates.

    A 5 m morphological opening removes narrow elevated components from the
    cell minima. Only observed cells within 0.35 m of the opened surface become
    anchors; missing support is NaN, not assumed flat ground. Low vegetation or
    broad raised surfaces can still bias this estimate.
    """
    p = np.asarray(points_local, np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError('Finite gravity-aligned Nx3 native points required')
    if not len(p):
        return np.empty(0), np.empty(0, bool)
    if cell_m <= 0 or support_radius_m <= 0:
        raise ValueError('Positive ground grid and support radius required')
    cells = np.floor(p[:, :2] / cell_m).astype(np.int64)
    origin = cells.min(0); ij = cells-origin; shape = ij.max(0)+1
    if np.prod(shape) > 1000000:
        raise ValueError('Ground grid too large; apply the declared task ROI first')
    height = -p[:, 2]
    surface = np.full(tuple(shape), np.inf)
    np.minimum.at(surface, (ij[:, 0], ij[:, 1]), height)
    observed = np.isfinite(surface)
    nearest = distance_transform_edt(~observed, return_distances=False, return_indices=True)
    filled = surface[tuple(nearest)]
    opened = grey_opening(filled, size=(5, 5), mode='nearest')
    anchors = observed & ((surface-opened) <= .35)
    anchor_ij = np.argwhere(anchors)
    if not len(anchor_ij):
        return np.full(len(p), np.nan), np.zeros(len(p), bool)
    anchor_xy = (anchor_ij+origin+.5)*cell_m
    anchor_z = surface[anchors]
    distances, index = cKDTree(anchor_xy).query(p[:, :2], k=min(4, len(anchor_xy)), workers=workers)
    if distances.ndim == 1:
        distances, index = distances[:, None], index[:, None]
    used = distances <= support_radius_m
    weights = np.where(used, 1/np.maximum(distances, .1)**2, 0.)
    total = weights.sum(1); known = total > 0
    ground = np.full(len(p), np.nan)
    ground[known] = (weights[known]*anchor_z[index[known]]).sum(1)/total[known]
    return height-ground, known


def select_understory_points(points_local, rgb_visible, identity, *, budget=16384,
                             seed=20261010, task_height_m=3., priority_fraction=.8,
                             detail_voxel_m=.1):
    """80% supported low layer; 20% unrestricted context, at fixed budget.

    Low-layer quotas: 40/40/20% at 0--10/10--30/30+ horizontal metres;
    half of each quota first seeks camera-supported returns. Within each pool,
    half uses 10 cm representatives and half native-return density. Shortages
    spill to other low points, then context. All choices are label-independent.
    """
    p = np.asarray(points_local, np.float64)
    visible = np.asarray(rgb_visible, bool)
    if isinstance(budget, bool) or not isinstance(budget, (int, np.integer)) or budget < 1:
        raise ValueError('Positive integer point budget required')
    if visible.shape != (len(p),) or not 0 <= priority_fraction <= 1 or task_height_m <= 0 or detail_voxel_m <= 0:
        raise ValueError('Invalid understory selection parameters')
    hag, known = lower_surface(p)
    low = known & (hag >= -.35) & (hag <= task_height_m)
    radius = np.linalg.norm(p[:, :2], axis=1)
    key = int.from_bytes(hashlib.sha256((identity+str(seed)).encode()).digest()[:8], 'little')
    rng = np.random.default_rng(key)
    selected = np.zeros(len(p), bool)
    limit = min(budget, len(p))

    def take(mask, count):
        ids = np.flatnonzero(mask & ~selected)
        count = min(max(0, count), len(ids), limit-int(selected.sum()))
        if not count:
            return
        cells = np.floor(p[ids]/detail_voxel_m).astype(np.int64)
        # Randomize within cells rather than always deleting edge returns.
        order = rng.permutation(len(ids))
        _, first = np.unique(cells[order], axis=0, return_index=True)
        representatives = ids[order[first]]
        chosen = rng.choice(representatives, min((count+1)//2, len(representatives)), replace=False)
        selected[chosen] = True
        rest = ids[~selected[ids]]
        selected[rng.choice(rest, count-len(chosen), replace=False)] = True

    priority_count = int(round(limit*priority_fraction))
    quotas = [int(priority_count*.4), int(priority_count*.4)]
    quotas.append(priority_count-sum(quotas))
    for (lo, hi), count in zip([(0, 10), (10, 30), (30, np.inf)], quotas):
        band = low & (radius >= lo) & (radius < hi)
        before = int(selected.sum())
        take(band & visible, (count+1)//2)
        take(band, count-(int(selected.sum())-before))
    take(low, priority_count-int(selected.sum()))
    take(np.ones(len(p), bool), limit-int(selected.sum()))
    indices = np.flatnonzero(selected)
    return indices, dict(height_above_estimated_surface_m=hag, ground_supported=known,
                         low_priority=low)
