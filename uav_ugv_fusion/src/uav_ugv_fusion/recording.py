"""Read-only adapter for continuous HERCULES recordings. GT stays oracle-only."""
from pathlib import Path
import hashlib
import json
import numpy as np
from .geometry import camera_intrinsics, backproject, transform_points
from .scene_labels import quaternion_matrix
from .render_labels import validate_manifest


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def snapshot_camera(camera):
    """UE cm/X-forward/Y-right/Z-up -> world NED metres + optical camera."""
    x, y, z, w = camera['quaternion_xyzw']
    r = quaternion_matrix(dict(x_val=x, y_val=y, z_val=z, w_val=w))
    ned_from_ue = np.diag([1., 1., -1.])
    ue_camera_from_optical = np.array([[0., 0., 1.], [1., 0., 0.], [0., -1., 0.]])
    t = np.eye(4)
    t[:3, :3] = ned_from_ue @ r @ ue_camera_from_optical
    t[:3, 3] = ned_from_ue @ np.asarray(camera['position_cm'])/100
    k = camera_intrinsics(camera['width'], camera['height'], camera['fov'])
    return t, k


class ContinuousRecording:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.session = read_json(self.path/'session.json')
        if self.session.get('schema') != 'hercules-continuous-render-v1':
            raise ValueError('Only continuous-render-v1 is supported; no inferred legacy geometry')
        self.frames = sorted(self.path.glob('[0-9][0-9][0-9][0-9][0-9][0-9].msgpack'))

    def packet(self, frame):
        import msgpack
        return msgpack.unpackb((self.path/(frame+'.msgpack')).read_bytes(), raw=False)

    def rgb_path(self, frame, name):
        """New recordings store one native RGB; historical sessions had a copy."""
        native = self.path/'render'/frame/(name+'_rgb.png')
        legacy = self.path/'labels'/frame/(name+'_rgb.png')
        return native if native.is_file() else legacy

    def manifest(self, frame):
        m = read_json(self.path/'render'/frame/'snapshot.json')
        validate_manifest(m)
        if m['world_package'] != self.session['map_user_label']:
            raise ValueError('Snapshot and session map differ')
        return m

    def oracle_camera(self, frame, name, stride=4, max_range=80.):
        m = self.manifest(frame)
        cameras = [c for c in m['request']['cameras'] if c['name'] == name]
        if len(cameras) != 1:
            raise ValueError('Missing or duplicate snapshot camera')
        c = cameras[0]
        report = read_json(self.path/'labels'/frame/'report.json')
        if report.get('accepted') is not True:
            raise ValueError('Label frame rejected by render quality gate')
        t, k = snapshot_camera(c)
        with np.load(self.path/'labels'/frame/(name+'.npz'), allow_pickle=False) as f:
            depth = f['depth_planar_m']
            labels, valid = f['semantic_class'], f['valid_mask']
            if depth.shape != (c['height'], c['width']) or labels.shape != depth.shape or valid.shape != depth.shape:
                raise ValueError('Camera/label dimensions differ')
            points, pixels = backproject(depth, k, stride, max_range)
            y, x = pixels[:, 1], pixels[:, 0]
            semantic = labels[y, x].copy()
            semantic[~valid[y, x]] = 0
        return dict(points_world=transform_points(points, t), pixels=pixels, labels=semantic,
            depth=depth, k=k, t_world_camera=t, timestamp=m['world_time_before'],
            geometry_source='simulation_depth_oracle', frame_id='simulation_world_ned_m')

    def audit(self):
        """Reopen actual files and derive capabilities from validated evidence."""
        from .recording_audit import audit_session
        return audit_session(self)
