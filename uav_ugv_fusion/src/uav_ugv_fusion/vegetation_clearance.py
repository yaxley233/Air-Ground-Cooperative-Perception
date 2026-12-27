"""Check woody-only cells against nearby herbaceous returns and rigid structure."""
import numpy as np
from scipy.ndimage import convolve, distance_transform_edt, maximum_filter
from scipy.spatial import cKDTree


def woody_evidence(xyz, labels, origin, cell, terrain, steep, blocked, hard_counts, policy):
    woody_classes = [6, 7, 12, 23]
    woody_counts = hard_counts[woody_classes].sum(axis=0)
    eligible = blocked & (woody_counts > 0) & (woody_counts == hard_counts.sum(axis=0)) & ~steep

    indices = np.floor((xyz[:, :2] - origin) / cell).astype(int)
    inside = np.all((indices >= 0) & (indices < len(blocked)), axis=1)
    points, materials, indices = xyz[inside], labels[inside], indices[inside]
    x, y = indices.T
    heights = -points[:, 2] - terrain[x, y]
    basal = (np.abs(heights) <= .15) & np.isin(materials, [1, 2, 3, 8, 15, 16, 18, 21])
    base = np.zeros(blocked.shape, dtype=np.int16)
    base[x[basal], y[basal]] = 1
    reach = policy['support_radius_m'] / cell
    offsets = np.arange(-np.ceil(reach), np.ceil(reach) + 1)
    disk = (offsets[:, None]**2 + offsets[None, :]**2 <= reach**2).astype(np.int16)
    supported = convolve(base, disk, mode='constant', cval=0) >= policy['support_cells']

    wood = np.isin(materials, woody_classes) & (heights > .10) & (heights < 1.6)
    bottom = np.full(blocked.shape, np.inf)
    top = np.full(blocked.shape, -np.inf)
    np.minimum.at(bottom, (x[wood], y[wood]), heights[wood])
    np.maximum.at(top, (x[wood], y[wood]), heights[wood])
    thickness = top - bottom
    rooted = eligible & (bottom < .30) & (top > .40) & (thickness > policy['max_section_m'])
    rigid = (blocked & ~eligible) | steep
    tall = ((heights > policy['rigid_height_m']) & (heights < 3.) &
            np.isin(materials, [4, 5, 7, 9, 10, 11, 12, 14, 19, 20, 22]))
    obstacle = rigid.copy()
    obstacle[x[tall], y[tall]] = True
    clear = (distance_transform_edt(~obstacle) * cell > policy['rigid_guard_m']
             if obstacle.any() else np.ones_like(obstacle))

    def within(rows, radius):
        hits = np.zeros_like(blocked)
        hits[x[rows], y[rows]] = True
        if not hits.any():
            return hits
        return distance_transform_edt(~hits) * cell <= radius

    herbs = np.isin(materials, [2, 8, 16, 17, 18])
    support_floor = (np.abs(heights) <= .15) & (herbs | np.isin(materials, [1, 3, 15, 21]))
    standing_herbs = (heights > .12) & (heights < 1.) & herbs
    fine = (heights > .10) & (heights < 1.05) & np.isin(materials, [17, 18])
    confirms = (within(support_floor, policy['opposite_ground_m']) &
                within(standing_herbs, policy['opposite_herb_m']) &
                within(fine, policy['opposite_fine_m']))
    candidate = eligible & supported & clear & ~maximum_filter(rigid | rooted, size=3)
    candidate &= (thickness <= policy['max_section_m']) & (top <= policy['max_top_m'])
    branch = wood & candidate[x, y]
    flexible = (heights > .03) & (heights < 1.15) & np.isin(materials, [2, 8, 16, 17, 18])
    if not branch.any() or np.count_nonzero(flexible) < 2:
        return np.zeros_like(blocked), confirms, clear
    distances, _ = cKDTree(points[flexible]).query(points[branch], k=2)
    anchored = ((distances[:, 0] <= policy['nearest_herb_m']) &
                (distances[:, 1] <= policy['second_herb_m']))
    result = np.zeros_like(blocked)
    accepted = indices[branch][anchored]
    rejected = indices[branch][~anchored]
    result[tuple(accepted.T)] = True
    result[tuple(rejected.T)] = False
    return result, confirms, clear

def route_section(raw_candidates, origin, cell, path, center, rule):
    """Limit additional clearances to the remaining part of the car's recent path."""
    result = np.zeros_like(raw_candidates)
    if path is None or len(path) < 2 or not raw_candidates.any():
        return result
    line = np.asarray(path)[:, :2]
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    if distance[-1] < .05:
        return result
    ticks = np.arange(0., distance[-1] + .1, cell / 2)
    samples = np.column_stack([np.interp(ticks, distance, line[:, i]) for i in (0, 1)])
    closest = int(np.argmin(np.linalg.norm(samples - center, axis=1)))
    if np.linalg.norm(samples[closest] - center) > rule['max_path_offset_m']:
        return result
    ahead = samples[closest:]
    beyond = np.flatnonzero(np.linalg.norm(ahead - center, axis=1) > rule['observation_radius_m'])
    if len(beyond):
        ahead = ahead[:beyond[0]]
    if not len(ahead):
        return result
    indices = np.argwhere(raw_candidates)
    near = cKDTree(ahead).query(origin + (indices + .5) * cell)[0] <= rule['half_width_m']
    result[tuple(indices[near].T)] = True
    return result


def merge_woody_sections(car_raw, air_raw, car, air, cell, policy, route=None):
    """Each woody source needs independent visual support before losing hard clearance."""
    if 'section_candidate' not in car or 'section_candidate' not in air:
        return car_raw | air_raw, np.zeros_like(car_raw)
    n = len(car_raw)
    axis = (np.arange(n) + .5 - .5 * n) * cell
    near = axis[:, None]**2 + axis[None, :]**2 < policy['range_m']**2
    common = (near & car['section_clear'] & air['section_clear'] &
              car['terrain_support'] & air['terrain_support'] &
              (np.abs(car['terrain_height'] - air['terrain_height']) <= policy['terrain_agreement_m']))
    corridor = policy.get('route_corridor')
    if corridor:
        if route is None:
            return car_raw | air_raw, np.zeros_like(car_raw)
        origin, center, path = route
        common &= route_section(common & (car['section_candidate'] | air['section_candidate']),
                                origin, cell, path, center, corridor)
    release_car = common & car['section_candidate'] & air['section_confirmed']
    release_air = common & air['section_candidate'] & car['section_confirmed']
    combined = (car_raw & ~release_car) | (air_raw & ~release_air)
    reviewed = (car_raw | air_raw) & ~combined
    return combined, reviewed
