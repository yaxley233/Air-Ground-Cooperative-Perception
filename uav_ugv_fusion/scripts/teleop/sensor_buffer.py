"""Local atomic latest-scan transport. Sensor generation/metadata stay native."""
from pathlib import Path
import json
import struct
import time
import numpy as np

HEADER = struct.Struct('<QQQQ')
MAGIC = 0x31303052444c5348


def read_lidar(directory, name, max_age_s=5.):
    if name not in ('Husky1', 'Drone1'):
        raise ValueError('Unsupported local sensor name')
    path = Path(directory)/(name+'.lidar')
    # The descriptor refers to one immutable inode even during atomic replacement.
    with path.open('rb') as stream:
        import os
        age = time.time()-os.fstat(stream.fileno()).st_mtime
        if age < -1 or age > max_age_s:
            raise ValueError('Stale local LiDAR publication')
        blob = stream.read()
    if len(blob) < HEADER.size:
        raise ValueError('Truncated LiDAR header')
    magic, meta_bytes, count, width = HEADER.unpack_from(blob)
    if magic != MAGIC or width not in (4, 8) or meta_bytes > 1024*1024 or count > 12*1024*1024:
        raise ValueError('Invalid LiDAR binary contract')
    offset = HEADER.size+meta_bytes
    if len(blob) != offset+count*width:
        raise ValueError('Truncated LiDAR payload')
    raw = blob[HEADER.size:offset].decode('utf-8')
    metadata = json.loads(raw)
    if metadata.get('schema') != 'hercules-lidar-acquisition-v1' or count != metadata['channels']*metadata['columns_per_sweep']*3:
        raise ValueError('LiDAR dimensions/metadata mismatch')
    # Widen the same native real_T values as the MessagePack float array, without
    # constructing hundreds of thousands of Python numeric objects.
    xyz = np.frombuffer(blob, dtype='<f'+str(width), offset=offset, count=count).astype(np.float64, copy=False)
    return dict(point_cloud=xyz, recording_metadata=raw,
                time_stamp=int(metadata['chunks'][-1]['stamp_end_ns']),
                local_transport='atomic_native_scan_v1', transport_age_s=age)
