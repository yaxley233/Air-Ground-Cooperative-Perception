#!/usr/bin/env python3
"""Input-only v2 entry point; target/actor data is never used for sampling."""
import json
from pathlib import Path
import msgpack
import numpy as np
from PIL import Image
from uav_ugv_fusion.spatial_inputs_v2 import native_geometry, select_points, input_arrays
from uav_ugv_fusion.recording import sha256_file


def load_pair(recording, frame):
    paths = [recording/(frame+'.msgpack'), recording/'calibration.json',
             recording/'render'/frame/'snapshot.json']
    packet = msgpack.unpackb(paths[0].read_bytes(), raw=False)
    calibration = json.loads(paths[1].read_text())
    snapshot = json.loads(paths[2].read_text())
    cameras = {c['name']:c for c in snapshot['request']['cameras']}
    body = np.asarray(cameras['Husky1']['vehicle_position_cm'])/100*[1,1,-1]
    return packet, calibration, cameras, body, paths


def prepare(recording, frame, agent, method):
    recording = Path(recording)
    packet, calibration, cameras, body, paths = load_pair(recording, frame)
    geo = native_geometry(packet[agent], cameras[agent], calibration['local_ned_origins_ue_cm'][agent], body)
    chosen = select_points(geo['points_world_ned_m'], body, method, recording.name+'/'+frame+agent)
    path = recording/'render'/frame/(agent+'_rgb.png'); paths.append(path)
    with Image.open(path) as im:
        rgb = np.asarray(im.convert('RGB').resize((376,240), Image.Resampling.BILINEAR))
    return input_arrays(geo, chosen, rgb), {str(p.resolve()):sha256_file(p) for p in paths}
