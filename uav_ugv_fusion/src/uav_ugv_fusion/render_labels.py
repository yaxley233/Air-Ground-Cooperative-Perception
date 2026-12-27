"""Decode engine material IDs with explicit provenance and fail-closed quality gates."""
import numpy as np
from pathlib import Path


def read_depth(snapshot, name, kind, height, width, manifest):
    """Read exact float32 depth; old RGBA snapshots remain supported."""
    fmt = manifest.get('depth_storage', 'rgba32f')
    if fmt not in ('r32f', 'rgba32f'):
        raise ValueError('Unsupported depth storage: '+str(fmt))
    channels = 1 if fmt == 'r32f' else 4
    data = np.fromfile(Path(snapshot)/(name+'_'+kind+'.'+fmt), dtype='<f4')
    if data.size != height*width*channels:
        raise ValueError('Incorrect depth payload size')
    return data.reshape(height, width, channels)[..., 0]


def validate_manifest(manifest):
    if not manifest.get('complete'):
        raise ValueError('Incomplete native snapshot: '+str(manifest.get('error', 'unknown error')))
    if (manifest.get('schema') != 'hercules-render-labels-v3'
            or manifest.get('encoding') not in ('srgb-gbuffer-r-class-gb-source','srgb-gbuffer-stride4-r-class-gb-source')):
        raise ValueError('Unsupported native snapshot schema or encoding')
    request = manifest['request']
    if (manifest.get('world_package') != request['map']
            or request['rules']['map'] != request['map']):
        raise ValueError('Actual engine world does not match requested map and semantic rules')
    if request.get('allow_live_capture'):
        if not manifest.get('live_capture') or manifest.get('world_paused') is not False:
            raise ValueError('Continuous snapshot must come from an unpaused live callback')
    before, after = manifest['world_time_before'], manifest['world_time_after']
    if not np.isfinite([before, after]).all() or before != after:
        raise ValueError('Non-static native snapshot')


def distance_from_planar(depth, fov):
    if depth.ndim != 2 or not np.isfinite(fov) or not 0 < fov < 180:
        raise ValueError('Invalid camera')
    h, w = depth.shape
    y, x = np.mgrid[:h, :w]
    f = w/(2*np.tan(np.deg2rad(fov)/2))
    return depth*np.sqrt(1+((x-(w-1)/2)/f)**2+((y-(h-1)/2)/f)**2)


def decode_basecolor_ids(color, label_depth_cm, stride=4):
    """Undo the engine's sRGB GBuffer encoding without accepting blended codes."""
    if color.ndim != 3 or color.shape[2] != 4 or color.shape[:2] != label_depth_cm.shape:
        raise ValueError('Misaligned BaseColor and label depth')
    linear = np.clip(np.nan_to_num(color[..., :3], nan=-1), 0, 1)
    srgb = np.where(linear <= .0031308, linear*12.92, 1.055*linear**(1/2.4)-.055)
    if stride not in (1, 4):
        raise ValueError('Unsupported semantic code spacing')
    values = srgb*255/stride
    codes = np.rint(values).astype(np.int32)
    exact = (np.isfinite(color[..., :3]).all(-1)
             & ((color[..., :3] >= 0) & (color[..., :3] <= 1)).all(-1)
             & (np.abs(values-codes) < .1).all(-1))
    exact &= (codes < 256//stride).all(-1)
    return np.stack([codes[...,0], codes[...,1]+(256//stride)*codes[...,2], exact,
                     label_depth_cm], axis=-1).astype(np.float32)


def decode_snapshot(render, reference_depth_cm, sources, rules, fov, reference_checks=()):
    """RGBA = class ID, source ID, encoding validity, planar depth in UE centimetres.

    Reference depth is captured with the original materials. Pixels whose
    silhouette/depth changed during material substitution are rejected.
    Terrain labels represent dominant paint substrate, with separate evidence.
    """
    if render.ndim != 3 or render.shape[2] != 4 or reference_depth_cm.shape != render.shape[:2]:
        raise ValueError('Misaligned native render buffers')
    gate = rules['quality_gate']
    depth = reference_depth_cm.astype(np.float32)/100
    distance = distance_from_planar(depth, fov)
    valid_depth = np.isfinite(depth) & (depth > 0) & (depth < 650)
    code = np.nan_to_num(render[..., :2], nan=-1, posinf=-1, neginf=-1)
    rounded = np.rint(code)
    integer = (np.abs(code-rounded) <= .02).all(axis=-1)
    semantic = np.clip(rounded[..., 0], 0, 255).astype(np.uint8)
    source = np.clip(rounded[..., 1], 0, 2147483647).astype(np.int32)
    table = {s['id']: s for s in sources}
    if len(table) != len(sources) or any(k <= 0 or k > 65535 for k in table):
        raise ValueError('Duplicate or invalid material source IDs')
    # One table lookup per pixel instead of a full image scan per material.
    # Out-of-range/malformed codes must not alias a known source.
    bound = max(table, default=0)+1
    known_table = np.zeros(bound, bool)
    terrain_table = np.zeros(bound, bool)
    class_table = np.full(bound, -1, np.int32)
    for item in sources:
        known_table[item['id']] = True
        terrain_table[item['id']] = item['terrain']
        class_table[item['id']] = item['class_id']
    in_table = (source >= 0) & (source < bound)
    lookup = np.where(in_table, source, 0)
    known_source = in_table & known_table[lookup]
    mapped = integer & known_source & (semantic > 0) & (semantic < len(rules['classes']))
    terrain = in_table & terrain_table[lookup]
    terrain_ids = [rules['classes'].index(v) for v in rules['landscape_layers'].values()]
    source_agrees = terrain & np.isin(semantic, terrain_ids)
    source_agrees |= known_source & ~terrain & (semantic == class_table[lookup])
    mapped &= source_agrees & np.isfinite(render[..., 2]) & (render[..., 2] > 0) & (render[..., 2] <= 1.001)
    residual = np.abs(render[..., 3]/100-depth)
    depth_match = np.isfinite(residual) & (residual <= gate['depth_absolute_tolerance_m']+gate['depth_relative_tolerance']*depth)
    stable = np.ones(depth.shape, bool)
    for check in reference_checks:
        if check.shape != depth.shape:
            raise ValueError('Misaligned repeated/restored reference depth')
        delta = np.abs(check/100-depth)
        stable &= np.isfinite(delta) & (delta <= gate['depth_absolute_tolerance_m']+gate['depth_relative_tolerance']*depth)
    accepted = mapped & valid_depth & depth_match & stable
    reason = np.zeros(depth.shape, np.uint8)
    reason[~valid_depth] = 1  # no finite surface in sensor range
    reason[valid_depth & ~mapped] = 2  # missing/invalid semantic source
    reason[valid_depth & mapped & ~depth_match] = 3  # changed silhouette or geometry
    reason[valid_depth & ~stable] = 4  # original-material repeat/restore changed
    semantic[~accepted] = 0
    evidence = np.where(accepted, np.where(terrain, 5, 4), 0).astype(np.uint8)
    bins = []
    for lo, hi in [(0, 5), (5, 10), (10, 20), (20, 40), (40, 60), (60, 650)]:
        mask = valid_depth & (distance > lo) & (distance <= hi)
        count = int(mask.sum())
        bins.append(dict(range_m=[lo, hi], pixels=count, unknown_pixels=int((mask & ~accepted).sum()),
                         unknown_fraction=float((mask & ~accepted).sum()/count) if count else None))
    near = valid_depth & (distance <= gate['near_range_m'])
    count = int(near.sum())
    unknown_fraction = float((near & ~accepted).sum()/count) if count else None
    mismatch_fraction = float((near & ~depth_match).sum()/count) if count else None
    # No near samples is not evidence that a near-field gate passed.
    passed = count > 0 and unknown_fraction <= gate['max_near_unknown_fraction'] and mismatch_fraction <= gate['max_near_depth_mismatch_fraction']
    metrics = dict(near_pixels=count, near_unknown_fraction=unknown_fraction,
                   near_depth_mismatch_fraction=mismatch_fraction, near_gate_passed=passed,
                   near_reference_instability_fraction=float((near & ~stable).sum()/count) if count else None,
                   range_bins=bins, unknown_reason_counts={str(i): int((reason == i).sum()) for i in range(5)},
                   supported_pixels=int(accepted.sum()), pixels=int(accepted.size),
                   class_pixels={c: int((semantic == i).sum()) for i,c in enumerate(rules['classes'])},
                   rejected_source_ids={str(int(i)): int(((source == i) & valid_depth & ~accepted).sum())
                                        for i in np.unique(source[valid_depth & ~accepted])},
                   depth_residual_quantiles_m=np.quantile(residual[valid_depth & np.isfinite(residual)], [.5,.95,.99]).tolist()
                       if np.any(valid_depth & np.isfinite(residual)) else [])
    arrays = dict(semantic_class=semantic, valid_mask=accepted, evidence=evidence,
                  material_source_id=source, terrain_substrate_mask=terrain & accepted,
                  source_code_valid_mask=render[..., 2] > 0, depth_planar_m=depth,
                  range_m=distance.astype(np.float32), depth_residual_m=residual,
                  unknown_reason=reason)
    return arrays, metrics
