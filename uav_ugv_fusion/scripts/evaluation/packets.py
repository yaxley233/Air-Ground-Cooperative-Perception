"""Compare two packet formats on exactly the same complete UAV scan."""

import numpy as np

from uav_ugv_fusion.active_scout import decode_observation
from uav_ugv_fusion.ground_registration import (
    encode_aerial_observation,
    receiver_support_header,
)
from uav_ugv_fusion.semantic_registration import prepare_cloud


def compare_packets(u, stamp, seq, cloud, codec="quant8_zstd_columns"):
    """Return total and registration bytes including the 24-byte translation."""
    ids = np.arange(len(u["body"]))
    old_header = prepare_cloud(u["body"], u["probability"], u["gravity_body"], cloud)
    short_header = receiver_support_header(u["gravity_body"])
    records = {}
    decoded = []
    for label, header in (("explicit", old_header), ("derived", short_header)):
        own = dict(u, reg=header, send_gravity=bool(u["send_gravity"]))
        blob, counts = encode_aerial_observation(own, ids, stamp, seq, codec)
        remote, rgb = decode_observation(blob)
        assert not rgb
        decoded.append(remote)
        records[label] = (len(blob) + 24, counts["registration_support"])
    left, right = decoded
    for key in (
        "body",
        "probability",
        "camera_in_body",
        "k",
        "fusion_context",
        "gravity_body",
    ):
        if key in left or key in right:
            assert np.array_equal(left[key], right[key])
    assert np.array_equal(left["reg"]["cloud_gravity"], right["reg"]["cloud_gravity"])
    return records
