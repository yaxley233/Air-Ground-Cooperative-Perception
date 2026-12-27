"""Find a slow exit from an already occupied planning margin using all LiDAR returns."""
import numpy as np

# The angular lattice chooses candidate rays. Distances to the final segment
# and braking trajectory are checked against the original return coordinates.
_azimuth = np.arange(32) * np.pi / 16
_elevation = np.arange(-5, 6) * np.pi / 12
_az, _el = np.meshgrid(_azimuth, _elevation)
_DIRECTIONS = np.vstack((np.column_stack((np.cos(_el.ravel()) * np.cos(_az.ravel()),
                                         np.cos(_el.ravel()) * np.sin(_az.ravel()),
                                         np.sin(_el.ravel()))), [0., 0., -1.], [0., 0., 1.]))


def corridor_exit(position, tree, cfg, measured):
    p = np.asarray(position, float)
    start = float(tree.query(p)[0])
    body = cfg['radius_m']
    normal = body + cfg['obstacle_margin_m']
    tangent = cfg.get('tangent_escort_recovery',False)
    if not body + .06 < start < normal or np.linalg.norm(measured) > (.45 if tangent else .18):
        return None
    # No segment may come within 5 cm of the body envelope. Within the
    # pre-existing margin deficit a corridor permits at most 2.5 cm of loss.
    floor = max(body + .05, start - .025)
    lengths = np.arange(0., 1.801, .05)
    rays = p + _DIRECTIONS[:, None, :] * lengths[None, :, None]
    distances = tree.query(rays.reshape(-1, 3), distance_upper_bound=normal+.08)[0].reshape(rays.shape[:2])
    anchor = np.asarray(cfg['cooperative_anchor'])
    bound = max(cfg['cooperative_braking_radius_m'], np.linalg.norm((p-anchor)[:2]))
    within = np.linalg.norm((rays-anchor)[:, :, :2], axis=2) <= bound + 1e-8
    if 'launch_floor_limit_z' in cfg:
        within &= rays[:,:,2]<=cfg['launch_floor_limit_z']
    passable = np.logical_and.accumulate((distances >= floor) & within, axis=1)
    options = (distances >= normal+.04) & passable
    ids = np.flatnonzero(options.any(axis=1))
    mode = 'clearance_corridor_recovery'
    if tangent and not len(ids):
        # A bend can lie beyond the first clear pocket. Take a witnessed
        # partial exit before trying to move parallel to an obstruction.
        best = np.where(passable,distances,0.).max()
        if best>=start+.025:
            options = passable & (distances>=best-.006) & (lengths>=.30)
            ids = np.flatnonzero(options.any(axis=1))
            mode = 'clearance_pocket_recovery'
    if tangent and not len(ids):
        # Along an extended wall or underneath a canopy the normal margin
        # need not reopen on a straight ray. Advance a short distance toward
        # the car only along a measured tube with the same endpoint clearance.
        separation = np.linalg.norm((rays-anchor)[:,:,:2],axis=2)
        gain = separation[:,0,None]-separation
        options = passable & (distances>=start-.005) & (lengths>=.5) & (gain>=.25)
        ids = np.flatnonzero(options.any(axis=1))
        mode = 'clearance_tangent_return'
    if not len(ids):
        return None
    ends = options[ids].argmax(axis=1)
    # Prefer nearby exits that also close the horizontal gap with the car.
    score = lengths[ends] + .20 * np.linalg.norm((rays[ids, ends]-anchor)[:, :2], axis=1)
    neighbours = tree.data[tree.query_ball_point(p, lengths[-1]+normal+.1)] - p
    for n in np.argsort(score, kind='stable'):
        direction = _DIRECTIONS[ids[n]]
        length = lengths[ends[n]]
        along = np.clip(neighbours @ direction, 0., length)
        minimum = float(np.linalg.norm(neighbours-along[:, None]*direction, axis=1).min())
        if minimum < floor:
            continue
        velocity = .25 * direction
        # Roll out delay, bounded acceleration, and a complete stop. Check the
        # swept inter-sample distance as well as the measured positions.
        xyz = p.copy()
        speed = np.asarray(measured, float).copy()
        path = [xyz.copy()]
        for k in range(58):
            t = k*.05
            desired = measured if t < cfg.get('actuation_delay_s', .15) else (velocity if t < 1.4 else np.zeros(3))
            step = desired-speed
            speed += step*min(1., .4*.05/max(np.linalg.norm(step), 1e-12))
            xyz += speed*.05
            path.append(xyz.copy())
        path = np.asarray(path)
        if 'launch_floor_limit_z' in cfg and path[:,2].max()>cfg['launch_floor_limit_z']:
            continue
        d = tree.query(path)[0]
        # Distance to a fixed point set is 1-Lipschitz.
        steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
        braking_clearance = float(np.min(np.minimum(d[:-1], d[1:]) - .5*steps))
        if braking_clearance < floor or np.linalg.norm((path-anchor)[:, :2], axis=1).max() > bound+1e-8:
            continue
        return velocity, dict(reason=mode, braking_checked=True, braking_safe=False,
            braking_body_clear=True, initial_full_radius_already_violated=True, normal_clearance_m=normal,
            clearance_m=braking_clearance, initial_clearance_m=start, minimum_permitted_m=floor,
            corridor_clearance_m=minimum, exit_clearance_m=float(tree.query(p+length*direction)[0]),
            exit_distance_m=float(length), exit_direction=direction.tolist(), return_count=len(tree.data))
    return None
