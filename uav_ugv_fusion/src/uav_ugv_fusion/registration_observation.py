"""Local sensor contract for cross-robot registration, without world poses.

The acquisition adapter owns deskew/odometry. A calibrated camera-to-body
transform is not a localization measurement. Map placement is receiver-owned.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import rigid_transform


def calibrated_camera_in_body(camera):
    """Fixed UE camera mount to optical (+right, +down, +forward) in body NED."""
    pitch, yaw, roll = camera['mount_pitch_yaw_roll']
    mount = Rotation.from_euler('ZYX', [yaw, -pitch, -roll], degrees=True).as_matrix()
    ned_from_ue = np.diag([1., 1., -1.])
    ue_from_optical = np.array([[0., 0., 1.], [1., 0., 0.], [0., -1., 0.]])
    transform = np.eye(4)
    transform[:3, :3] = ned_from_ue @ mount @ ue_from_optical
    transform[:3, 3] = ned_from_ue @ np.asarray(camera['mount_position_cm']) / 100
    return rigid_transform(transform)


def camera_in_body(observation):
    matrix = np.asarray(observation['camera_in_body'], dtype=float)
    rigid_transform(matrix)
    return matrix


def local_registration_observation(observation, *, deferred_depth=False):
    """Whitelist only the fields consumed by prepared registration/encoding."""
    result = {key: observation[key] for key in (
        'body', 'probability', 'reg', 'k', 'decoded_rgb', 'gravity_body',
        'fusion_context', 'send_gravity') if key in observation}
    result['camera_in_body'] = camera_in_body(observation)
    if result.get('reg') is None:
        if not deferred_depth:
            raise ValueError('Prepare local registration geometry before crossing the interface')
        # The receiver can prepare its bound camera-frame depths lazily.
        result['geometry'] = {key: observation['geometry'][key]
                              for key in ('points_camera', 'ray_index', 'chunk_index')}
    return result
