"""Exact scope and native body checks for the user-selected small-stone policy."""
SMALL_ROCK_MESHES = frozenset({
    '/Game/RuralAustralia/StaticMeshes/Rocks/Rock_S_01/SM_Rock_S_01.SM_Rock_S_01',
    '/Game/RuralAustralia/StaticMeshes/Rocks/Rock_S_02/SM_Rock_S_02.SM_Rock_S_02',
})
FALLEN_BRANCH_MESHES = frozenset({
    '/Game/RuralAustralia/Scatter/SM_Scatter_02_B.SM_Scatter_02_B',
    '/Game/RuralAustralia/Scatter/SM_Scatter_02_C.SM_Scatter_02_C',
})


def sensor_only_source(item, state, rock_policy):
    branch = state.get('fallen_branch_collision_policy', 'rigid') == 'sensor_only'
    return ((rock_policy == 'sensor_only' and item.get('mesh') in SMALL_ROCK_MESHES)
            or (branch and item.get('mesh') in FALLEN_BRANCH_MESHES))


def validate_streamed_policy(state, expected='rigid'):
    if expected not in ('rigid', 'sensor_only') or state.get('small_rock_collision_policy', 'rigid') != expected:
        raise ValueError('Native small-rock policy differs from the recording intent')
    branch_policy = state.get('fallen_branch_collision_policy', 'rigid')
    if branch_policy not in ('rigid', 'sensor_only'):
        raise ValueError('Unknown fallen-branch policy')
    for item in state.get('states', []):
        sensor_only = sensor_only_source(item, state, expected)
        branch = branch_policy == 'sensor_only' and item.get('mesh') in FALLEN_BRANCH_MESHES
        rule = 'fallen_branch_sensor_only' if branch else 'small_rock_sensor_only'
        if sensor_only and (item.get('collision_rule') != rule or item.get('blocking_bodies') != 0):
            raise ValueError('Approved small stone/fallen branch regained vehicle collision')
        if not sensor_only and item.get('collision_rule') in ('small_rock_sensor_only','fallen_branch_sensor_only'):
            raise ValueError('Pass-through policy applied outside exact approved mesh scope')
        fields = ('proxy_instances', 'valid_bodies', 'sensor_only_bodies' if sensor_only else 'blocking_bodies')
        if not all(item.get(key) == item['source_render_instances'] for key in fields):
            raise ValueError('Native body counts differ from the selected interaction policy')
