"""Receiver-owned registration: serialized aerial observations + local frame.

The sender has no access to the local RGB, local points or relative transform.
Only this receiver places an aerial measurement in the local map frame.
"""
import hashlib
import io
import time
import numpy as np
from PIL import Image
from .active_scout import encode_observation, decode_observation
from .geometry import transform_points


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG', compress_level=1)
    return buffer.getvalue()


def ppm_bytes(image):
    image = image.convert('RGB')
    return f'P6\n{image.width} {image.height}\n255\n'.encode('ascii') + image.tobytes()


def receiver_support_header(gravity):
    """The measured-translation receiver derives its clouds from the decoded native points."""
    gravity = np.asarray(gravity, np.float64)
    if gravity.shape != (3,) or not np.isfinite(gravity).all() or abs(np.linalg.norm(gravity) - 1.) > .01:
        raise ValueError('Relative registration requires a unit gravity vector')
    return dict(cloud_schema=np.array([2], np.int32), cloud_gravity=gravity)


def encode_aerial_observation(own, ids, stamp, sequence, codec, executor=None, *, include_evidence=False):
    if include_evidence and own.get('ray_groups'):
        origins=np.full((len(own['body']),3),np.nan,np.float32)
        ages=np.full(len(own['body']),np.nan,np.float32)
        inverse=np.linalg.inv(own['body_pose'])
        for group in own['ray_groups']:
            origins[group['indices']]=transform_points(np.asarray(group['origin'])[None],inverse)[0]
            ages[group['indices']]=group['age_s']
        if not np.isfinite(origins[ids]).all() or not np.isfinite(ages[ids]).all():
            raise ValueError('Incomplete native aerial ray provenance')
        # Only local-body origins are sent. World placement remains receiver-owned.
        own=dict(own,reg=dict(own['reg'],evidence_ray_origins_body=origins[ids],evidence_ray_age_s=ages[ids]))
    if 'cloud_schema' in (own.get('reg') or {}):
        # The semantic registration schema is self-contained; no RGB payload.
        return encode_observation(own, ids, b'', stamp, sequence, codec, executor=executor)
    encode_rgb = ppm_bytes if codec in ('quant8_zstd', 'quant8_zstd_columns') else png_bytes
    rgb = (executor.submit(encode_rgb, own['decoded_rgb']) if executor
           else encode_rgb(own['decoded_rgb']))
    return encode_observation(own, ids, rgb, stamp, sequence, codec, executor=executor)


def receive_observation(perception, ground, wire, identity, stamp, cfg, *, relative_translation=None):
    """Complete receiving operation, callable by the async worker and replay."""
    tick = time.perf_counter()
    received, rgb = decode_observation(wire)
    ray_origins=received['reg'].pop('evidence_ray_origins_body',None)
    ray_ages=received['reg'].pop('evidence_ray_age_s',None)
    if (ray_origins is None)!=(ray_ages is None):raise ValueError('Incomplete ray evidence packet')
    if ray_origins is not None and (ray_origins.shape!=received['body'].shape or ray_ages.shape!=(len(received['body']),) or np.any(ray_ages<0)):
        raise ValueError('Misaligned aerial ray evidence')
    if received['sequence'] != identity or received['stamp'] != stamp:
        raise ValueError('Observation identity or timestamp mismatch')
    cloud_mode = perception.registration_runtime.get('mode') == 'semantic_cloud'
    if cloud_mode:
        if rgb or 'cloud_schema' not in received['reg']:
            raise ValueError('Semantic registration requires a point-cloud-only packet')
        schema = np.asarray(received['reg']['cloud_schema']).tolist()
        if schema == [2]:
            if not perception.registration_runtime.get('relative_position_yaw') or relative_translation is None:
                raise ValueError('Receiver-derived support requires the measured-translation registration mode')
            receiver_support_header(received['reg']['cloud_gravity'])
        elif schema != [1]:
            raise ValueError('Unknown semantic cloud packet schema')
        aerial_rgb = None
        reference = {key: ground[key] for key in ('body', 'probability', 'reg', 'gravity_body')
                     if key in ground}
    else:
        from .registration_observation import local_registration_observation
        reference = local_registration_observation(ground, deferred_depth=True)
        with Image.open(io.BytesIO(rgb)) as image:
            aerial_rgb = image.convert('RGB')
    timing = dict(decode_ms=(time.perf_counter()-tick)*1000)
    if perception.registration_runtime.get('relative_position_yaw'):
        sensor = cfg['simulation_constraints']['relative_position']
        if not (cloud_mode and sensor['enabled'] and relative_translation is not None):
            raise ValueError('Relative heading requires a semantic cloud and matching relative position')
        if perception.registration_runtime.get('planar_heading'):
            from .planar_registration import register_planar_scan
            reg, rt = register_planar_scan(ground['planar_body'], ground['gravity_body'], received['body'],
                                           received['reg']['cloud_gravity'], relative_translation, sensor['max_error_m'])
        else:
            reg, rt = perception.register(reference, received,
                                          translation_prior=(relative_translation, sensor['max_error_m']))
    else:
        reg, rt = perception.register(reference, received, None if cloud_mode else reference['decoded_rgb'], aerial_rgb)
    timing.update(rt)
    if cfg.get('registration_guard'):
        from .observation_health import registration_guard
        tick = time.perf_counter()
        reg = registration_guard(reference, received, reg, cfg.get('health', {}))
        timing['registration_guard_ms'] = (time.perf_counter()-tick)*1000
    tick = time.perf_counter()
    placed = None
    if reg['accepted']:
        fit = np.asarray(reg['candidate_t_ugv_body_uav_body'])
        if relative_translation is not None:
            fit = fit.copy()
            fit[:3, 3] = relative_translation
            reg['applied_t_ugv_body_uav_body'] = fit.tolist()
        world_from_air = ground['body_pose'] @ fit
        placed = transform_points(received['body'], world_from_air)
    timing['receiver_placement_ms'] = (time.perf_counter()-tick)*1000
    observation=None
    if placed is not None and ray_origins is not None:
        observation=dict(world=placed,ray_origins_world=transform_points(ray_origins,world_from_air),ray_age_s=ray_ages)
    audit = {}
    if identity < cfg.get('audit_packet_classes', 0):
        audit['decoded_body_sha256'] = hashlib.sha256(np.ascontiguousarray(received['body'], dtype='<f4')).hexdigest()
    return dict(**audit, placed=placed, probability=received['probability'], fusion_context=received.get('fusion_context'), registration=reg,observation=observation,
                stamp=received['stamp'], timing=timing, sha256=hashlib.sha256(wire).hexdigest())
