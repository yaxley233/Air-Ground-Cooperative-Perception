"""Resolve the shared vehicle, route and sensor configuration before launching UE."""
from copy import deepcopy
from pathlib import Path


SCHEMA = 'offroad-short-navigation-v1'


def resolve_profile(document, project, output, *, route=None, mode=None, profile=None, assistance=None):
    selection = dict(document['default_selection'])
    selection.update({k: v for k, v in dict(route=route, mode=mode, profile=profile,
                                            assistance=assistance).items() if v is not None})
    if selection['mode'] == 'ground' and assistance is None:
        selection['assistance'] = 'periodic'
    try:
        route = document['routes'][selection['route']]
        mode_settings = document['modes'][selection['mode']]
        speed_profile = document['profiles'][selection['profile']]
        speed = speed_profile['max_speed_m_s']
        requests = document['assistance'][selection['assistance']]
    except KeyError as error:
        raise ValueError(f'Unknown navigation configuration selection {error}') from error
    ground_only = selection['mode'] == 'ground'
    if ground_only and requests:
        raise ValueError('Aerial assistance requires cooperative mode')
    sender_payload = requests.get('sender_payload')
    if sender_payload is not None and sender_payload not in ('full', 'local_navigation'):
        raise ValueError('Invalid aircraft observation payload')
    if not 0 < speed or (requests and sender_payload is None and not (requests['horizon_m'] > 0 and
            0 < requests['unknown_fraction'] <= 1 and requests['refresh_s'] > 0)):
        raise ValueError('Invalid speed or path-support request configuration')

    cfg = deepcopy(document['navigation'])
    cfg.update(deepcopy(mode_settings))
    cfg.update({key: deepcopy(route[key]) for key in
                ('goals_world_xyz_m', 'goal_offsets_body_xy_m', 'mission_contract')})
    cfg.update(ground_only=ground_only, selection=selection,
               run_label='_'.join(selection.values()), engine_settings=str(output/'engine_settings.json'),
               map_config=str(output/'mapping.json'))
    cfg['tracking']['max_speed_m_s'] = cfg['ground_speed_control']['max_speed_m_s'] = speed
    if 'repair_only_on_stall' in speed_profile:
        cfg['long_route']['boundary_viewpoint']['repair_only_on_stall'] = speed_profile['repair_only_on_stall']
    if sender_payload:
        cfg['aircraft_assistance'] = dict(document['aircraft_assistance'], payload=sender_payload)
    elif requests:
        cfg['path_support_request'] = deepcopy(requests)
    engine = deepcopy(document['engine_settings'])
    for name, vehicle in engine['Vehicles'].items():
        vehicle.update(route['spawn'][name])
        vehicle['AutoCreate'] = name != 'Drone1' or not ground_only
    if ground_only:
        for window in engine['SubWindows']:
            window.update(VehicleName='Husky1', CameraName='front_center')
    mapping = deepcopy(document['mapping'])
    for section, keys in ((cfg, ('semantic_baseline', 'registration_config')),
                          (cfg['ground'], ('planner_library', 'terrain_library')),
                          (cfg['fusion'], ('library',)),
                          (mapping, ('semantic_root', 'semantic_config', 'surface_library'))):
        for key in keys:
            section[key] = str((Path(project)/section[key]).resolve())
    return cfg, mapping, engine
