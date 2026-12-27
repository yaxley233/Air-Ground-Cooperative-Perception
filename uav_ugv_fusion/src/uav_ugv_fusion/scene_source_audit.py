"""Validate sampled native Hero-map sources, without certifying risk geometry."""
import math

SCHEMA = 'native-scene-frame-sources-v1'
SPLINE_FIELDS = {
    'start_position_cm': 3, 'end_position_cm': 3,
    'start_tangent_cm': 3, 'end_tangent_cm': 3,
    'start_scale': 2, 'end_scale': 2,
    'start_offset_cm': 2, 'end_offset_cm': 2, 'spline_up_dir': 3,
}


def validate_scene_sources(state, world_seconds):
    """Raise on absent/invalid actual values; static defaults are not substitutes."""
    if state.get('schema') != SCHEMA or not state.get('complete'):
        raise ValueError('Required native scene frame sources absent/incomplete')
    if state.get('world_seconds') != world_seconds:
        raise ValueError('Scene sources differ from image callback world state')

    def finite(value):
        if isinstance(value, dict):
            return all(finite(v) for v in value.values())
        if isinstance(value, list):
            return all(finite(v) for v in value)
        return not isinstance(value, float) or math.isfinite(value)

    if not finite(state):
        raise ValueError('Nonfinite native scene sources')
    wind = state.get('wind', {})
    if wind.get('collection') != '/Game/RuralAustralia/Presets/MPC_GlobalWind.MPC_GlobalWind':
        raise ValueError('Runtime wind collection identity absent/different')
    strength = wind.get('scalars', {}).get('Global Wind Strength')
    if not isinstance(strength, (int, float)) or isinstance(strength, bool):
        raise ValueError('Actual runtime Global Wind Strength absent')
    if not state.get('splines'):
        raise ValueError('Hero map spline sources absent')
    names = set()
    for kind in ('splines', 'movable_mesh_components'):
        for row in state[kind]:
            name = row.get('component')
            if not name or name in names or not row.get('mesh') or not row.get('actor'):
                raise ValueError('Scene component identity missing/duplicated')
            names.add(name)
            pose = row['world_transform']
            for field, n in (('position_cm', 3), ('quaternion_xyzw', 4), ('scale', 3)):
                if len(pose[field]) != n or not all(isinstance(v, (int, float)) for v in pose[field]):
                    raise ValueError('Invalid scene transform: '+name)
            if abs(sum(v*v for v in pose['quaternion_xyzw'])-1) > 1e-5:
                raise ValueError('Invalid scene rotation: '+name)
            if kind == 'splines':
                for field, n in SPLINE_FIELDS.items():
                    if len(row[field]) != n or not all(isinstance(v, (int, float)) for v in row[field]):
                        raise ValueError('Incomplete native spline '+field)
                for field in ('start_roll_rad', 'end_roll_rad', 'boundary_min', 'boundary_max'):
                    if not isinstance(row[field], (int, float)):
                        raise ValueError('Invalid native spline '+field)
                if row['forward_axis'] not in (0, 1, 2) or not isinstance(row['smooth_interp_roll_scale'], bool):
                    raise ValueError('Invalid spline interpolation parameters')
    return dict(splines=len(state['splines']), movable_mesh_components=len(state['movable_mesh_components']),
                global_wind_strength=strength)
