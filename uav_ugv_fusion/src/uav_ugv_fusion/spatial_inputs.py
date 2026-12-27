"""Input-only native geometry and reproducible ROI sampling (no target-file access)."""
import hashlib
import numpy as np
from .geometry import project, transform_points
from .lidar_projection import compensate_scan
from .recording import snapshot_camera

METHODS = ('uniform_4096', 'roi_voxel_4096', 'roi_voxel_16384', 'roi_all')


def native_geometry(observation, camera, origin_ue_cm, body_world, *, width=376, height=240):
    # Explicit whitelist: native groundtruth, render labels/depth and instance IDs
    # are never extracted or passed to the geometric operations.
    lidar = {'point_cloud': observation['lidar']['point_cloud']}
    metadata = observation['lidar_acquisition']
    channels, columns = int(metadata['channels']), int(metadata['columns_per_sweep'])
    chunks = [{k: c[k] for k in ('body_pose_local_ned_gt', 'sensor_mount_pose',
                                'columns', 'stamp_end_ns')} for c in metadata['chunks']]
    used_columns = np.concatenate([np.asarray(c['columns'], np.int64) for c in chunks]) if chunks else np.empty(0, np.int64)
    if (len(np.unique(used_columns)) != len(used_columns) or
            np.any(used_columns < 0) or np.any(used_columns >= columns)):
        raise ValueError('Duplicated or invalid native chunk columns')
    raw = np.asarray(lidar['point_cloud'], np.float64).reshape(-1, 3)
    if len(raw) != channels * columns:
        raise ValueError('Native ray layout mismatch')
    # Reuse the validated array: avoid a second list-to-float64 scan conversion.
    lidar['point_cloud'] = raw
    clean = dict(lidar=lidar, lidar_acquisition=dict(channels=channels, columns_per_sweep=columns, chunks=chunks))
    scan = compensate_scan(clean, camera, origin_ue_cm)
    pc, rays = scan['points_camera'], scan['ray_index']
    if len(rays) and (np.any(rays < 0) or np.any(rays >= len(raw)) or
                      np.any(np.bincount(rays, minlength=len(raw)) > 1)):
        raise ValueError('Repeated native ray identity')
    transform, _ = snapshot_camera(camera)
    world = transform_points(pc, transform)
    uv, front = project(pc, scan['k'])
    uv_small = (uv + .5) * np.array([width / camera['width'], height / camera['height']]) - .5
    visible = front & np.isfinite(uv_small).all(1) & (uv_small[:, 0] >= 0) & (uv_small[:, 0] <= width-1) & (uv_small[:, 1] >= 0) & (uv_small[:, 1] <= height-1)
    ids = np.flatnonzero(visible)
    pixels = np.rint(uv_small[ids]).astype(int)
    flat = pixels[:, 1] * width + pixels[:, 0]
    zbuffer = np.full(width * height, np.inf)
    np.minimum.at(zbuffer, flat, pc[ids, 2])
    visible[ids] = pc[ids, 2] <= zbuffer[flat] + .2
    camera_ns = int(observation['camera_capture']['pose_airlib_ns'])
    ages = np.asarray([(camera_ns - int(c['stamp_end_ns'])) / 1e9 for c in chunks])[scan['chunk_index']]
    quality = np.zeros((len(rays), 8), np.float32)
    quality[:, 0] = np.linalg.norm(raw[rays], axis=1) / 80
    quality[:, 1], quality[:, 2] = ages, 1
    return dict(points_sensor_m=raw[rays].astype(np.float32), points_world_ned_m=world.astype(np.float32),
                points_camera=pc, uv_native=uv, uv=uv_small.astype(np.float32),
                rgb_visible=visible, geometric_quality=quality, ray_index=rays,
                chunk_index=scan['chunk_index'], body_world_ned_m=np.asarray(body_world),
                total_ray_slots=len(raw), covered_columns=len(used_columns))


def select_points(world, body_world, method, identity, *, seed=20260927,
                  voxel_m=.5, radius_m=30., z_min_m=-5., z_max_m=5.):
    """Return scan-array indices. Identity seeds are metadata, never GT labels.

    One real point nearest each cell's centre is preferred. Oversubscribed cells
    are randomly subsampled with a fixed identity seed; leftover capacity samples
    remaining ROI returns. Output indices stay in native chunk/ray order.
    """
    world = np.asarray(world)
    if world.ndim != 2 or world.shape[1] != 3 or not np.isfinite(world).all():
        raise ValueError('Expected finite Nx3 points')
    if method not in METHODS:
        raise ValueError('Unknown spatial input method: ' + method)
    key = int.from_bytes(hashlib.sha256((identity + str(seed)).encode()).digest()[:8], 'little')
    rng = np.random.default_rng(key)
    if method == 'uniform_4096':
        return np.sort(rng.choice(len(world), min(len(world), 4096), replace=False))
    delta = world - np.asarray(body_world)
    roi = (np.linalg.norm(delta[:, :2], axis=1) <= radius_m) & (delta[:, 2] >= z_min_m) & (delta[:, 2] <= z_max_m)
    ids = np.flatnonzero(roi)
    if method == 'roi_all' or not len(ids):
        return ids
    budget = int(method.rsplit('_', 1)[1])
    cells = np.floor(world[ids] / voxel_m).astype(np.int64)
    _, inv = np.unique(cells, axis=0, return_inverse=True)
    distance = np.sum((world[ids] / voxel_m - (cells + .5)) ** 2, axis=1)
    order = np.lexsort((ids, distance, inv))
    first = np.r_[True, inv[order][1:] != inv[order][:-1]]
    representatives = ids[order[first]]
    if len(representatives) > budget:
        chosen = rng.choice(representatives, budget, replace=False)
    else:
        rest = np.setdiff1d(ids, representatives, assume_unique=True)
        extra = rng.choice(rest, min(budget - len(representatives), len(rest)), replace=False)
        chosen = np.r_[representatives, extra]
    return np.sort(chosen)


def input_arrays(geometry, chosen, rgb, voxel_m=.5):
    fields = ('points_sensor_m', 'points_world_ned_m', 'uv', 'rgb_visible',
              'geometric_quality', 'ray_index', 'chunk_index')
    output = {key: geometry[key][chosen] for key in fields}
    # Queries exist before any labels are loaded; evaluation intersects afterwards.
    output['query_keys'] = np.unique(np.floor(output['points_world_ned_m'] / voxel_m).astype(np.int64), axis=0)
    output['rgb'] = rgb
    output['body_world_ned_m'] = geometry['body_world_ned_m']
    return output
