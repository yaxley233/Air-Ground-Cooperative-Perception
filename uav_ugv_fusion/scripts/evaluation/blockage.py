"""Scoring primitives. NED positions are in metres. Cell masks index x then y."""

import numpy as np


def point_sets(points, applied, estimate, g, a, measured):
    """Change translation once in the world frame. Keep the accepted rotation."""
    raw = points - applied
    offset = a[:3, 3] - (g[:3, :3] @ measured + g[:3, 3])
    return dict(
        no_shift=raw,
        equal=points if np.array_equal(applied, estimate) else raw + estimate,
        ref=raw + offset,
        fix_z=raw + offset * [0, 0, 1],
        fix_xy=raw + offset * [1, 1, 0],
    )


def reference_masks(ref):
    observed = (
        ref.observed_ground & ref.stages["terrain_support"] & ~ref.stages["footprint"]
    )
    return observed & np.isfinite(ref.cost), observed & ~np.isfinite(ref.cost)


def compare(allowed, banned, grid):
    closed = ~np.isfinite(grid.cost)
    raw = grid.stages["raw_blocked"] & allowed
    assert not np.any(raw & ~closed)
    return dict(
        blocked=int((allowed & closed).sum()),
        raw=int(raw.sum()),
        opened=int((banned & ~closed).sum()),
        unknown=int((allowed & ~closed & ~grid.observed_ground).sum()),
    )


def visited(grid, points):
    mask = np.zeros_like(grid.cost, bool)
    xy = np.asarray(points).reshape(-1, 2)
    ij = np.floor((xy - grid.origin) / grid.cell).astype(int)
    good = np.all((ij >= 0) & (ij < np.array(mask.shape)), axis=1)
    mask[tuple(ij[good].T)] = True
    return mask


def pooled(pairs):
    hits, total = map(sum, zip(*pairs))
    return hits / total if total else None
