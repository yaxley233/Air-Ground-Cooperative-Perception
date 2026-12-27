"""Versioned input-only geometry: float64 world coordinates own voxel identity.

Float32 network tensors must never be re-quantized to recover these keys.
The v1 module and all historical references retain their original behavior.
"""
import numpy as np
from .spatial_inputs import native_geometry as native_geometry_v1, select_points
from .geometry import transform_points
from .recording import snapshot_camera


def voxel_keys(points, voxel_m=.5):
    points = np.asarray(points)
    if points.dtype != np.float64 or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('v2 quantization requires original float64 Nx3 world coordinates')
    if not np.isfinite(points).all() or not np.isfinite(voxel_m) or voxel_m <= 0:
        raise ValueError('Non-finite geometry or invalid voxel size')
    return np.floor(points / voxel_m).astype(np.int64)


def native_geometry(observation, camera, origin_ue_cm, body_world):
    geometry = native_geometry_v1(observation, camera, origin_ue_cm, body_world)
    transform, _ = snapshot_camera(camera)
    geometry['points_world_ned_m'] = transform_points(geometry['points_camera'], transform).astype(np.float64)
    geometry['voxel_keys'] = voxel_keys(geometry['points_world_ned_m'])
    return geometry


def input_arrays(geometry, chosen, rgb):
    fields = ('points_sensor_m', 'points_world_ned_m', 'uv', 'rgb_visible',
              'geometric_quality', 'ray_index', 'chunk_index', 'voxel_keys')
    output = {key: geometry[key][chosen] for key in fields}
    output['query_keys'] = np.unique(output['voxel_keys'], axis=0)
    output['rgb'] = rgb
    output['body_world_ned_m'] = geometry['body_world_ned_m']
    return output
