"""Start an escort using its own fresh LiDAR, with altitude as a preference."""
import time
import numpy as np
from .escort_navigation import aerial_velocity
from .local_survey import ground_below


def departure_velocity(position, velocity, points, target_z, flight):
    """Leave an occupied floor margin only along a clear upward braking tube."""
    if target_z >= position[2]-.1 or np.linalg.norm(velocity[:2])>.3:
        return None
    radius = flight['radius_m'] + flight.get('obstacle_margin_m',0.)
    relative = points-position
    near = np.linalg.norm(relative,axis=1)<radius
    if not near.any():
        return None
    speed = min(.8,flight['max_vertical_m_s'])
    delay = flight.get('actuation_delay_s',.15)
    brake = flight.get('braking_acceleration_m_s2',1.)
    # Account for the measured motion during latency and stopping. For
    # existing close floor returns, moving up must increase separation.
    if velocity[2]>.25:
        return None
    drift = np.linalg.norm(velocity[:2])*(delay+.2)+np.dot(velocity[:2],velocity[:2])/(2*brake)
    length = max(speed,-velocity[2])*(delay+.8)+max(speed,-velocity[2])**2/(2*brake)
    dz = relative[:,2]+np.clip(-relative[:,2],0.,length)
    distance_sq = (relative[:,:2]**2).sum(axis=1)+dz**2
    start_range = np.linalg.norm(relative,axis=1)
    swept_range = np.sqrt(distance_sq)-drift
    body = flight['radius_m']+.08
    # The floor already intersects the conservative body sphere at rest.
    # Its close samples must never approach the hub, and must end farther
    # away. In the surrounding margin allow a tangential grazing path,
    # still outside the body and checked to a complete vertical stop.
    in_body = start_range<body
    minimum = np.where(in_body,start_range-.012,np.maximum(body,np.minimum(start_range,radius)-.025))
    endpoint = np.linalg.norm(relative+[0.,0.,length],axis=1)-drift
    if np.any(swept_range<minimum) or np.any(endpoint[in_body]<=start_range[in_body]):
        return None
    return np.array([0.,0.,-speed]),dict(reason='clear_vertical_departure',returns=len(points),
            braking_tube_m=float(length),initial_floor_range_m=float(np.linalg.norm(relative[near],axis=1).min()))


def local_command(position, velocity, points, reference, flight, previous):
    departure = departure_velocity(position,velocity,points,reference[2],flight)
    if departure is not None:
        return departure
    local = dict(flight,max_speed_m_s=.65,max_vertical_m_s=.8,cooperative_anchor=reference,
                 horizontal_escort_bounds=True,clearance_corridor_recovery=True,control_step_s=.12)
    if flight.get('remember_launch_floor') and np.linalg.norm((position-reference)[:2])<1.5:
        local['launch_floor_limit_z']=max(position[2]+.012,reference[2]+flight['agl_m']-flight['radius_m']-.12)
    return aerial_velocity(position,reference,points,local,previous,measured_velocity=velocity)


def on_launch_support(contact, baseline, position, initial_position):
    """Recognize the same upward terrain support while the parked skids unload."""
    if not baseline or not baseline['object_name'].startswith('Landscape'):
        return False
    def vector(value):
        return np.array([value[k] for k in ('x_val','y_val','z_val')])
    delta=vector(contact['impact_point'])-vector(baseline['impact_point'])
    normal=vector(baseline['normal'])
    impact=vector(contact['impact_point'])
    other_skid=(np.linalg.norm((position-initial_position)[:2])<=.13
                and abs(position[2]-initial_position[2])<=.055
                and np.linalg.norm((impact-initial_position)[:2])<=.55
                and impact[2]-position[2]>=.10
                and abs(delta@normal)<=.018 and vector(contact['normal'])@normal>=.998)
    return (contact['object_name']==baseline['object_name']
            and contact['normal']['z_val']<-.8 and baseline['normal']['z_val']<-.8
            and np.linalg.norm(position-initial_position)<=.23
            and (np.linalg.norm(delta)<=.18 or other_skid)
            and contact['penetration_depth']<=min(.03,baseline['penetration_depth']+.008))


def launch_control(client, flight, stop, state, publisher=None):
    from run_escort_navigation import native_world, vec, yaw_of

    reference = None
    previous = np.zeros(3)
    initial_contact = client.call('simGetCollisionInfo','Drone1')
    contact_stamp = initial_contact['time_stamp']
    state['initial_contact'] = initial_contact
    initial_position = None
    first_command = False
    touching_spawn = bool(initial_contact['has_collided'])
    while not stop.is_set():
        tick = time.monotonic()
        scan = client.call('getLidarData','LidarSensor1','Drone1')
        data = client.call('getMultirotorState','Drone1')
        hit = client.call('simGetCollisionInfo','Drone1')
        kin = data['kinematics_estimated']
        position = vec(kin['position'])
        velocity = vec(kin['linear_velocity'])
        if initial_position is None:
            initial_position = position.copy()
        if not first_command:
            # Read the pre-command baseline after the first scan. The parked
            # vehicle can publish more contacts while the scan is being read.
            state['pre_command_contact'] = hit
            if hit['has_collided'] or hit['time_stamp']!=initial_contact['time_stamp']:
                initial_contact = hit
            touching_spawn = bool(initial_contact['object_name'])
            state['support_baseline'] = initial_contact
            state['initial_position'] = initial_position.tolist()
            contact_stamp = hit['time_stamp']
        elif hit['has_collided'] and hit['time_stamp'] > contact_stamp:
            same_patch = touching_spawn and on_launch_support(hit,initial_contact,position,initial_position)
            if not same_patch:
                state['new_contact'] = hit
                raise RuntimeError('Aircraft contact during launch: '+hit['object_name'])
            state['spawn_contact_updates'] = state.get('spawn_contact_updates',0)+1
            contact_stamp = hit['time_stamp']
        if np.linalg.norm(position-initial_position)>.23 or initial_position[2]-position[2]>.10:
            touching_spawn = False
            state['departed_spawn']=True
        points, meta = native_world(scan,np.zeros(3),True)
        age = (int(data['timestamp']) - max(int(c['stamp_end_ns']) for c in meta['chunks']))/1e9
        command = np.zeros(3)
        detail = dict(reason='waiting_for_fresh_lidar')
        if len(points) and 0. <= age <= flight['max_scan_age_s']:
            if reference is None:
                relative=points-position
                d=np.linalg.norm(relative,axis=1)
                close=relative[d < flight['radius_m']+flight.get('obstacle_margin_m',0.)]
                state['initial_clearance']=dict(nearest_m=float(d.min()),nearest_vector=relative[d.argmin()].tolist(),
                    returns_inside_margin=len(close),above_or_level_inside=int((close[:,2]<=.08).sum()),above_hub=int((close[:,2]<-.02).sum()),
                    closest_dz_m=float(close[:,2].min()) if len(close) else None)
                floor = ground_below(points,position[:2],position[2])
                reference = position.copy()
                reference[2] = (position[2] if floor is None else floor) - flight['agl_m']
                state.update(initial_own_z_m=float(position[2]),target_local_ned_z_m=float(reference[2]),reference_ned=reference.tolist())
            command, detail = local_command(position,velocity,points,reference,flight,previous)
            state['last_valid_monotonic'] = time.monotonic()
        if stop.is_set():
            break
        if publisher is None:
            client.call('moveByVelocity',*map(float,command),.15,0,dict(is_rate=True,yaw_or_rate=0.),'Drone1')
        else:
            publisher.publish(command,yaw_of(kin['orientation']))
        first_command = True
        previous = command
        row=dict(wall_ns=time.time_ns(),own_ned=position.tolist(),velocity=command.tolist(),scan_age_s=age,returns=len(points),decision=detail['reason'])
        if flight.get('remember_launch_floor') and len(points):
            relative=points-position
            i=np.argmin(np.einsum('ij,ij->i',relative,relative))
            row['nearest_vector']=relative[i].tolist()
            row['measured_velocity']=velocity.tolist()
            row['scan_body_pose']=meta['chunks'][-1]['body_pose_local_ned_gt']
        state['rows'].append(row)
        stop.wait(max(0., .12-(time.monotonic()-tick)))
