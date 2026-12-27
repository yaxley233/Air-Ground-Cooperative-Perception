"""Ground MPPI on the published semantic cost grid, in world NED metres.

A reverse grid distance field supplies the terminal cost and a proposal mean.
Only a collision-checked differential-drive rollout is returned to the follower.
"""
from functools import lru_cache
import math
import time

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


LEGACY_ASTAR = 'A* semantic cost grid + geometric path tracking; CPHusky yaw torque feedforward and rate feedback'
DEFAULTS = dict(samples=160, steps=16, dt_s=.4, iterations=2, temperature=.55, seed=20261125)


def configure(cfg):
    """Resolve the user-facing switch before the simulator starts."""
    name = cfg.get('ground_planner', 'astar')
    ground = cfg['ground']
    ground.pop('_mppi', None)
    if name in ('astar', LEGACY_ASTAR):
        return
    if name != 'mppi':
        raise ValueError('ground_planner must be astar or mppi')
    overrides = cfg.get('mppi', {})
    if not isinstance(overrides, dict) or overrides.keys() - DEFAULTS.keys():
        raise ValueError(f'mppi accepts only {", ".join(DEFAULTS)}')
    opts = dict(DEFAULTS, **overrides)
    for key, lo, hi in [('samples', 2, 4096), ('steps', 2, 128), ('iterations', 1, 8), ('seed', 0, 2**32-1)]:
        if type(opts[key]) is not int or not lo <= opts[key] <= hi:
            raise ValueError(f'mppi.{key} must be an integer in [{lo}, {hi}]')
    for key in ('dt_s', 'temperature'):
        if type(opts[key]) not in (int, float) or not math.isfinite(opts[key]) or opts[key] <= 0:
            raise ValueError(f'mppi.{key} must be finite and positive')
    if opts['dt_s'] > 1:
        raise ValueError('mppi.dt_s must be at most one second')
    track = cfg['tracking']
    opts.update(v_max=float(track['max_speed_m_s']), w_max=float(track['max_yaw_rate']))
    if not all(math.isfinite(opts[k]) and opts[k] > 0 for k in ('v_max', 'w_max')):
        raise ValueError('MPPI needs positive finite tracking speed and yaw bounds')
    ground['_mppi'] = opts


@lru_cache(maxsize=4)
def _edges(size):
    nodes = np.arange(size*size, dtype=np.int32).reshape(size, size)
    # Store an undirected edge only once. Diagonals also depend on both side cells.
    a = np.concatenate([nodes[:-1].ravel(), nodes[:, :-1].ravel(),
                        nodes[:-1, :-1].ravel(), nodes[:-1, 1:].ravel()])
    b = np.concatenate([nodes[1:].ravel(), nodes[:, 1:].ravel(),
                        nodes[1:, 1:].ravel(), nodes[1:, :-1].ravel()])
    side_x = np.concatenate([nodes[1:, :-1].ravel(), nodes[1:, 1:].ravel()])
    side_y = np.concatenate([nodes[:-1, 1:].ravel(), nodes[:-1, :-1].ravel()])
    return a, b, side_x, side_y


def _cost_to_go(grid, targets, travel_cost):
    a, b, side_x, side_y = _edges(grid.n)
    cost = travel_cost.ravel()
    weights = (cost[a] + cost[b]) * (.5 * grid.cell)
    diagonals = weights[len(weights)-len(side_x):] if len(side_x) else weights[:0]
    diagonals *= math.sqrt(2)
    diagonals[~(np.isfinite(cost[side_x]) & np.isfinite(cost[side_y]))] = np.inf
    usable = np.isfinite(weights)
    graph = csr_matrix((weights[usable], (a[usable], b[usable])), shape=(cost.size, cost.size))
    distance, parent, _ = dijkstra(graph, indices=np.flatnonzero(targets), directed=False,
                                   min_only=True, return_predecessors=True)
    return distance.reshape(grid.cost.shape), parent


def _guide(grid, start, goal, parent, budget):
    node = np.ravel_multi_index(grid.indices(start), grid.cost.shape)
    points = [start]
    while parent[node] >= 0 and len(points) <= budget:
        node = parent[node]
        points.append(grid.origin + (np.array(divmod(int(node), grid.n)) + .5)*grid.cell)
    if parent[node] < 0:
        # Aim inside the circle, including when the start is already in a target cell.
        center = grid.origin + (np.array(divmod(int(node), grid.n)) + .5)*grid.cell
        endpoint = center + np.clip(goal-center, -.48*grid.cell, .48*grid.cell)
        count = max(2, int(math.ceil(np.linalg.norm(goal-endpoint)/(.4*grid.cell)))+1)
        direct = np.linspace(endpoint, goal, count)
        if _segment_costs(grid, direct[None])[1][0]:
            endpoint = goal
        points.append(endpoint)
    return np.asarray(points)


def _proposal(start, yaw, guide, cfg):
    pos = start.copy()
    line_s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(guide, axis=0), axis=1))]
    controls = np.empty((cfg['steps'], 2))
    for i in range(len(controls)):
        closest = np.argmin(np.linalg.norm(guide-pos, axis=1))
        aim_s = min(line_s[-1], line_s[closest] + .85)
        aim = np.array([np.interp(aim_s, line_s, guide[:, k]) for k in (0, 1)])
        delta = aim-pos
        error = math.remainder(math.atan2(delta[1], delta[0])-yaw, 2*math.pi)
        v = min(cfg['v_max'], 1.4*np.linalg.norm(guide[-1]-pos)) * max(0., 1.-abs(error)/.95)
        w = np.clip(2.2*error, -cfg['w_max'], cfg['w_max'])
        controls[i] = (v, w)
        mid = yaw+.5*cfg['dt_s']*w
        pos += v*cfg['dt_s']*np.array([math.cos(mid), math.sin(mid)])
        yaw += cfg['dt_s']*w
    return controls


def _segment_costs(grid, paths, travel_cost=None):
    """Check every short segment, including blocked sides at diagonal vertices.

    Adjacent evaluation points must be less than one cell apart. At diagonal
    cell transitions both orthogonal cells must be open, as in the grid search.
    """
    lattice = (paths-grid.origin)/grid.cell
    cells = np.floor(lattice).astype(np.int32)
    inside = ((cells >= 0) & (cells < grid.n)).all(axis=(1, 2))
    x, y = np.moveaxis(np.clip(cells, 0, grid.n-1), -1, 0)
    cost = (grid.cost if travel_cost is None else travel_cost)[x, y]
    clear = inside & np.isfinite(cost).all(axis=1)
    # The bounding rectangle has one, two or four cells at this sampling distance.
    clear &= (np.isfinite(grid.cost[x[:, :-1], y[:, 1:]]) &
              np.isfinite(grid.cost[x[:, 1:], y[:, :-1]])).all(axis=1)
    diagonal = (np.abs(np.diff(lattice, axis=1)) > 1e-10).all(axis=2)
    vertex = (np.abs(lattice-np.rint(lattice)) < 1e-9).all(axis=2)
    vertex[:, 1:-1] &= (diagonal[:, :-1] | diagonal[:, 1:])
    vertex[:, 0] &= diagonal[:, 0]
    vertex[:, -1] &= diagonal[:, -1]
    rows, times = np.nonzero(vertex)
    if len(rows):
        corner = np.rint(lattice[rows, times]).astype(int)
        near = corner[:, None] + np.array([[0, 0], [-1, 0], [0, -1], [-1, -1]])
        valid = ((near >= 0) & (near < grid.n)).all(axis=(1, 2))
        ax, ay = np.moveaxis(np.clip(near, 0, grid.n-1), -1, 0)
        clear[rows[~(valid & np.isfinite(grid.cost[ax, ay]).all(axis=1))]] = False
    return cost, clear


@lru_cache(maxsize=2)
def _noise(seed, iterations, samples, steps):
    # Common random numbers reduce map-to-map jitter and pair both review versions.
    noise = np.random.default_rng(seed).standard_normal((iterations, samples, steps, 2))
    noise[:, 0] = 0.
    return noise


def _evaluate(grid, start, yaw, goal, field, travel_cost, controls, cfg):
    substeps = max(1, math.ceil(cfg['v_max']*cfg['dt_s'] / (.48*grid.cell)))
    dt = cfg['dt_s']/substeps
    v = np.repeat(controls[:, :, 0], substeps, axis=1)
    turn = np.repeat(controls[:, :, 1], substeps, axis=1)*dt
    mid = yaw + np.cumsum(turn, axis=1) - .5*turn
    ds = v*dt
    increments = ds[:, :, None]*np.stack([np.cos(mid), np.sin(mid)], axis=-1)
    paths = np.empty((len(controls), ds.shape[1]+1, 2))
    paths[:, 0] = start
    paths[:, 1:] = start + np.cumsum(increments, axis=1)
    cost, clear = _segment_costs(grid, paths, travel_cost)
    ij = np.clip(grid.indices(paths[:, substeps::substeps]), 0, grid.n-1)
    end = np.clip(grid.indices(paths[:, -1]), 0, grid.n-1)
    remaining = field[ij[:, :, 0], ij[:, :, 1]]
    terminal = field[end[:, 0], end[:, 1]]
    dist = np.linalg.norm(paths[:, -1]-goal, axis=1)
    # The continuous near-goal term removes the flat cost inside target cells.
    energy = ((np.where(np.isfinite(cost[:, 1:]), cost[:, 1:], 0.)*ds).sum(axis=1)
              + 3.8*terminal + .8*remaining.mean(axis=1) + .8*dist
              + .10*np.square(controls[:, :, 1]).sum(axis=1)*cfg['dt_s'])
    return paths, np.where(clear, energy, np.inf)


def plan(grid, start, goal, targets, yaw, cfg):
    begin = time.perf_counter()
    start, goal = np.array(start[:2], dtype=float), np.asarray(goal[:2], dtype=float)
    detail = dict(planner='mppi', planning_yaw_rad=yaw, samples_per_iteration=cfg['samples'],
                  iterations_run=0, feasible_samples=0, rollout_selection='none')

    def finish(path, reason):
        detail.update(mppi_reason=reason, mppi_ms=(time.perf_counter()-begin)*1000,
                      reachable=bool(len(path)))
        grid.path_diagnostics.update(detail)
        return path

    empty = np.empty((0, 2))
    if yaw is None or not np.isfinite(yaw):
        return finish(empty, 'missing_vehicle_heading')
    if not np.isfinite(grid.cost[tuple(grid.indices(start))]):
        return finish(empty, 'blocked_start')
    free = np.isfinite(grid.cost)
    travel_cost = grid.cost
    if not free.all():
        # Leave room for the follower to steer around the inside of a bend.
        # This continuous preference never changes which cells are traversable.
        separation_cells = np.maximum(1., distance_transform_edt(free))
        travel_cost = grid.cost + 18./np.square(separation_cells)
    field, parent = _cost_to_go(grid, targets, travel_cost)
    if not np.isfinite(field[tuple(grid.indices(start))]):
        return finish(empty, 'disconnected_goal_region')
    budget = math.ceil(cfg['v_max']*cfg['dt_s']*cfg['steps']/grid.cell)+12
    guide = _guide(grid, start, goal, parent, budget)
    prior = _proposal(start, yaw, guide, cfg)
    mean = prior.copy()
    low = np.array([0., -cfg['w_max']])
    high = np.array([cfg['v_max'], cfg['w_max']])
    sigma = np.array([.38*cfg['v_max'], .60*cfg['w_max']])
    best_path, best_energy = empty, np.inf
    try_pivots = False
    for normal in _noise(cfg['seed'], cfg['iterations'], cfg['samples'], cfg['steps']):
        delta = normal*sigma
        centers = np.broadcast_to(mean, delta.shape)
        if try_pivots:
            # Sample both directions when a bend requires turning first. Update
            # controls within the feasible turn family to avoid averaging across a wall.
            centers = centers.copy()
            turn_steps = min(cfg['steps'], max(1, math.ceil(1./cfg['dt_s'])))
            split = len(centers)//2
            centers[:, :turn_steps, 0] = 0.
            centers[:split, :turn_steps, 1] = -cfg['w_max']
            centers[split:, :turn_steps, 1] = cfg['w_max']
            detail['pivot_proposal'] = True
        controls = np.clip(centers+delta, low, high)
        paths, energy = _evaluate(grid, start, yaw, goal, field, travel_cost, controls, cfg)
        feasible = np.isfinite(energy)
        detail['iterations_run'] += 1
        detail['feasible_samples'] += int(feasible.sum())
        if not feasible.any():
            if len(best_path):
                break
            try_pivots = True
            continue
        idx = int(np.argmin(energy))
        if energy[idx] < best_energy:
            best_path, best_energy = paths[idx], energy[idx]
        if try_pivots:
            feasible &= (np.arange(len(energy)) < split) == (idx < split)
            mean = centers[idx]
            try_pivots = False
        # Likelihood ratio for sampling about mean with a Gaussian guidance prior.
        scores = energy[feasible] + cfg['temperature']*(normal[feasible]*((mean-prior)/sigma)).sum(axis=(1, 2))
        weights = np.exp(-(scores-scores.min())/cfg['temperature'])
        weights /= weights.sum()
        mean = np.clip(mean+np.einsum('i,ijk->jk', weights, delta[feasible]), low, high)
        detail['effective_samples'] = float(1./(weights@weights))
    if not len(best_path):
        return finish(empty, 'no_feasible_rollout')
    average_path, average_cost = _evaluate(grid, start, yaw, goal, field, travel_cost, mean[None], cfg)
    if np.isfinite(average_cost[0]):
        path, detail['rollout_selection'] = average_path[0], 'weighted_controls'
    else:
        path, detail['rollout_selection'] = best_path, 'feasible_sample'
    moved = np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-9
    path = path[np.r_[True, moved]]
    if len(path) < 2:
        return finish(empty, 'stationary_rollout')
    return finish(path, 'receding_horizon')
