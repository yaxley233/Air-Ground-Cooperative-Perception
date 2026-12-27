"""Reach a new viewpoint on one side of a blocking stand using only the current driving grid."""

import math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def reachable_prefix(grid, position, mission, leg_origin, visits, key, side, policy):
    cell = grid.cell
    n = int(math.ceil(policy["radius_m"] / cell))
    centre = grid.indices(position[:2])
    low = np.maximum(centre - n, 0)
    high = np.minimum(centre + n + 1, grid.n)
    if np.any(high - low < 3):
        return None
    area = grid.cost[low[0] : high[0], low[1] : high[1]]
    ok = np.isfinite(area)
    start = tuple(centre - low)
    if not ok[start]:
        return None
    cells = np.indices(area.shape).transpose(1, 2, 0)
    ids = np.arange(area.size).reshape(area.shape)
    rows = []
    cols = []
    weights = []
    # The local graph uses the same corner rule and costs as the driving grid.
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        ix = cells[:, :, 0]
        iy = cells[:, :, 1]
        valid = (
            ok & (ix + dx < area.shape[0]) & (iy + dy < area.shape[1]) & (iy + dy >= 0)
        )
        x, y = np.nonzero(valid)
        xx = x + dx
        yy = y + dy
        safe = ok[xx, yy]
        if dx and dy:
            safe &= ok[xx, y] & ok[x, yy]
        x, y, xx, yy = x[safe], y[safe], xx[safe], yy[safe]
        u, v = ids[x, y], ids[xx, yy]
        w = (
            math.hypot(dx, dy)
            * cell
            * (1 + 0.12 * (np.minimum((area[x, y] + area[xx, yy]) * 0.5, 8) - 1))
        )
        rows.extend([u, v])
        cols.extend([v, u])
        weights.extend([w, w])
    graph = coo_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
        shape=(area.size, area.size),
    ).tocsr()
    root = int(ids[start])
    dist, prev = dijkstra(
        graph, indices=root, limit=1.55 * policy["radius_m"], return_predecessors=True
    )
    reachable = np.isfinite(dist) & (dist >= 1.1)
    end = np.flatnonzero(reachable)
    if not len(end):
        return None
    world = grid.origin + (low + cells.reshape(-1, 2)[end] + 0.5) * cell
    axis = mission - leg_origin
    axis = axis / max(np.linalg.norm(axis), 1e-8)
    left = np.array([-axis[1], axis[0]])
    offset = world - position[:2]
    advance = offset @ axis
    sideways = offset @ left
    old = (position[:2] - leg_origin) @ left
    visited = np.array([visits.get(key(p), (0, None))[0] for p in world], float)
    reward = advance - 0.15 * dist[end] - 1.35 * np.minimum(visited, 4)
    if not side:
        if abs(old) > 1.2:
            side = 1 if old > 0 else -1
        else:
            side = (
                1
                if (reward + 0.8 * sideways).max() >= (reward - 0.8 * sideways).max()
                else -1
            )
    # At a dead end, following one side until the next opening prevents a
    # reversal on each scan. Favour longitudinal progress when it is available.
    score = reward + policy["lateral_weight"] * side * sideways
    chosen = int(end[np.argmax(score)])
    indices = [chosen]
    while indices[-1] != root:
        prev_id = int(prev[indices[-1]])
        if prev_id < 0:
            return None
        indices.append(prev_id)
    points = grid.origin + (low + cells.reshape(-1, 2)[indices[::-1]] + 0.5) * cell
    return np.vstack([position[:2], points]), side
