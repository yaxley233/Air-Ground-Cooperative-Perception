"""Ground observation models applied before prediction, registration and mapping."""
import numpy as np


def camera_visible_returns(geometry, observation):
    """Use the existing deskewed RGB projection and pixel-depth visibility mask."""
    keep = geometry['rgb_visible']
    ray_fields = ('points_sensor_m', 'points_world_ned_m', 'points_camera', 'uv_native',
                  'uv', 'rgb_visible', 'geometric_quality', 'ray_index', 'chunk_index')
    selected = dict(geometry)
    for key in ray_fields:
        selected[key] = geometry[key][keep]
    observation['ground_sensor_response'] = dict(
        model='camera_visible_lidar', native_slots=geometry['total_ray_slots'],
        native_nonzero=len(keep), retained=len(selected['ray_index']))
    return selected


def limit_ground_returns(observation):
    if 'ground_sensor_response' in observation:
        return
    lidar = observation['lidar']
    meta = observation['lidar_acquisition']
    cols, channels = meta['columns_per_sweep'], meta['channels']
    elevations = np.linspace(meta['vertical_fov_deg'][1], meta['vertical_fov_deg'][0], channels)
    beam = int(np.argmin(np.abs(elevations)))
    if abs(elevations[beam]) > 1:
        raise ValueError('The native scan has no channel within one degree of horizontal')
    xyz = np.asarray(lidar['point_cloud']).reshape(cols, channels, 3)
    x, y, z = xyz.transpose(2, 0, 1)
    tan_h, tan_v = np.tan(np.deg2rad([43.5, 29.]))
    depth = (x >= .3) & (x <= 3.) & (np.abs(y) <= x*tan_h) & (np.abs(z) <= x*tan_v)
    line = xyz[:, beam]
    r2 = (line*line).sum(axis=1)
    mask = (r2 >= .05**2) & (r2 <= 25**2) & (np.abs(np.arctan2(line[:, 1], line[:, 0])) <= np.deg2rad(135.))
    keep = depth.copy()
    keep[:, beam] |= mask
    observation['ground_sensor_response'] = dict(
        model='front_depth_planar_v1', native_nonzero=int(np.any(xyz!=0., axis=2).sum()),
        front_depth=int(depth.sum()), planar=int(mask.sum()), shared=int((mask & depth[:, beam]).sum()),
        retained=int(keep.sum()), beam=beam, beam_elevation_deg=float(elevations[beam]),
        farthest_depth_axis_m=float(x[depth].max()) if depth.any() else None,
        farthest_planar_m=float(np.sqrt(r2[mask].max())) if mask.any() else None)
    # A zero is a native no-return slot; it conveys no traversable space.
    filtered = np.where(keep[:, :, None], xyz, 0)
    observation['lidar'] = dict(lidar, point_cloud=filtered.reshape(-1))


def verify_model_rays(geometry, response, channels):
    xyz = geometry['points_sensor_m']
    x, y, z = xyz.T
    tol = 1e-5
    depth = ((x>=.3-tol)&(x<=3.+tol)&(np.abs(y)<=x*np.tan(np.deg2rad(43.5))+tol)&
             (np.abs(z)<=x*np.tan(np.deg2rad(29.))+tol))
    r2 = (xyz*xyz).sum(axis=1)
    plane = ((geometry['ray_index'] % channels == response['beam']) &
             (np.abs(np.arctan2(y,x))<=np.deg2rad(135.)+tol) & (r2 >= .05**2-tol) & (r2 <= 25.**2+.001))
    if len(xyz)!=response['retained'] or not (depth|plane).all():
        raise ValueError('Model inputs violate the front depth and planar scan visibility profile')
