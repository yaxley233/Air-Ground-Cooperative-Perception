"""Send vehicle-relative guidance using a registered exposure and each robot's own odometry."""
from collections import OrderedDict, deque
import math
import struct
import threading
import time

import numpy as np
from scipy.spatial import cKDTree

from .escort_navigation import aerial_velocity
from .free_flight import FreeFlightPlanner, segment_clear

# Both vectors are expressed in the aircraft body frame of the identified exposure.
GUIDE = struct.Struct('!Qd6d')
# Aircraft clock sample time, horizontal range and signed distance along the car heading.
FEEDBACK = struct.Struct('!3d')


class EscortExchange(threading.Thread):
    def __init__(self, policy, controller, channel):
        super().__init__(daemon=True, name='escort_messages')
        self.policy = policy
        self.controller = controller
        self.channel = channel
        self.lock = threading.Lock()
        self.ground_reference = None
        self.own_exposures = OrderedDict()
        self.active_air_reference = None
        self.beacon = None
        self.feedback = None
        clock = channel.settings['clock_sync']
        self.clock_bound_s = clock['max_abs_ms'] / 1000 if clock['enabled'] else 0.

    def message_age(self, now, stamp):
        """Upper bound on age when subtracting timestamps from different clocks."""
        difference = now - stamp
        if not math.isfinite(difference) or difference < -self.clock_bound_s:
            return math.inf
        return difference + self.clock_bound_s

    def remember_air(self, frame, own_pose):
        with self.lock:
            self.own_exposures[frame] = own_pose
            if len(self.own_exposures) > 8:
                self.own_exposures.popitem(last=False)

    def register_ground(self, frame, ground_from_air):
        with self.lock:
            self.ground_reference = frame, np.linalg.inv(ground_from_air)

    def _ground_message(self, ground):
        with self.lock:
            reference = self.ground_reference
        if reference is None or ground is None:
            return None
        frame, body_from_ground = reference
        position, yaw, stamp = ground
        rotation = body_from_ground[:3, :3]
        local_car = rotation @ position + body_from_ground[:3, 3]
        forward = rotation @ [math.cos(yaw), math.sin(yaw), 0.]
        return frame, GUIDE.pack(frame, stamp, *local_car, *forward)

    def _receive_air(self, payload, air):
        frame, stamp, *coordinates = GUIDE.unpack(payload)
        with self.lock:
            if frame in self.own_exposures:
                self.active_air_reference = frame, self.own_exposures[frame]
            if self.active_air_reference is None or self.active_air_reference[0] != frame:
                return None
            own_pose = self.active_air_reference[1]
        car = own_pose[:3,:3] @ coordinates[:3] + own_pose[:3,3]
        forward = (own_pose[:3,:3] @ coordinates[3:])[:2]
        forward /= max(np.linalg.norm(forward), 1e-9)
        with self.lock:
            self.beacon = (car, forward, stamp, frame)
        if air is None:
            return None
        delta = np.asarray(air['air'][:2]) - car[:2]
        air_time = self.channel.air_timestamp(round(air['simulation_s'] * 1e9))
        return FEEDBACK.pack(air_time, np.linalg.norm(delta), delta @ forward)

    def run(self):
        c, stop = self.controller, self.controller.stop_event
        try:
            while not stop.is_set():
                tick = time.monotonic()
                with c.lock:
                    ground = c.ground_sample
                message = self._ground_message(ground)
                if message is not None:
                    frame, payload = message
                    if not self.channel.transfer(payload, 'ground_to_air', frame, stop, kind='escort_guidance'):
                        break
                    with c.lock:
                        air = c.air_sample
                    reply = self._receive_air(payload, air)
                    if reply is not None:
                        if not self.channel.transfer(reply, 'air_to_ground', frame, stop, kind='escort_feedback'):
                            break
                        with self.lock:
                            self.feedback = FEEDBACK.unpack(reply)
                        with c.lock:
                            c.formation_bytes += len(reply) + len(payload)
                stop.wait(max(0., self.policy['message_period_s'] - (time.monotonic()-tick)))
        except Exception as exc:
            c.error = 'escort exchange: ' + repr(exc)
            stop.set()

    def ground_limit(self, now, measured_speed):
        with self.lock:
            feedback = self.feedback
        age = math.inf if feedback is None else self.message_age(now, feedback[0])
        if age > self.policy['max_message_age_s']:
            return 0., 'escort_wait_for_contact'
        _, separation, ahead = feedback
        if separation >= self.policy['recall_at_m']:
            return 0., 'escort_recall'
        if ahead < 0.:
            # Allow radio age and braking distance when the aircraft is behind.
            room = self.policy['recall_at_m'] - separation
            room -= max(0., measured_speed) * (age + .25)
            return math.sqrt(2 * .8 * max(0., room)), 'escort_close_gap'
        return math.inf, None


class EscortFlight:
    def __init__(self, flight, exchange, launch_reference=None):
        self.launch_reference = launch_reference
        self.launch_floor_reference = launch_reference if flight.get('remember_launch_floor') else None
        self.policy, self.exchange = exchange.policy, exchange
        self.flight = dict(flight, max_speed_m_s=min(flight['max_speed_m_s'],self.policy['flight_max_speed_m_s']),
                           cooperative_route_radius_m=self.policy['recall_at_m'],
                           cooperative_braking_radius_m=self.policy['limit_m']-.4)
        if self.policy.get('obstacle_routing') in ('all_returns_3d_v2', 'all_returns_3d_v3', 'all_returns_3d_v4'):
            from .escort_geometry import EscortGeometryRoute
            self.flight['horizontal_escort_bounds'] = True
            self.flight['clearance_corridor_recovery'] = self.policy['obstacle_routing'] in ('all_returns_3d_v3','all_returns_3d_v4')
            self.flight['tangent_escort_recovery'] = self.policy['obstacle_routing']=='all_returns_3d_v4'
            self.route = EscortGeometryRoute(self.flight)
        else:
            self.route = FreeFlightPlanner(self.flight)
        self.last = np.zeros(3)
        self.returning = False
        self.view_offset = (0.,0.)
        self.car_history = deque()

    def observation_lead(self, car, forward, stamp):
        """Use the delivered car motion to avoid orbiting a turning vehicle."""
        rule = self.policy.get('motion_lead')
        nominal = self.policy['return_lead_m'] if self.returning else self.policy['lead_m']
        if not rule:
            return nominal
        history = self.car_history
        window = rule['history_s']
        if history and (stamp < history[-1][0] or stamp - history[-1][0] > window):
            history.clear()
        if not history or stamp > history[-1][0]:
            history.append((stamp, car[:2].copy(), forward.copy()))
        while len(history) > 1 and stamp - history[1][0] >= window:
            history.popleft()
        old_stamp, old_xy, old_forward = history[0]
        dt = stamp - old_stamp
        short = min(nominal, rule['near_lead_m'])
        if self.returning or dt < window * .5:
            return short
        alignment = np.clip(old_forward @ forward, -1., 1.)
        if math.acos(alignment) > math.radians(rule['turn_deg']):
            return short
        speed = (car[:2] - old_xy) @ forward / dt
        fraction = np.clip((speed - rule['slow_m_s']) / (rule['forward_m_s'] - rule['slow_m_s']), 0., 1.)
        return float(short + fraction * (nominal - short))

    def front_view(self, position, desired, forward, points):
        """Keep the requested forward distance while checking side and height alternatives."""
        tree = cKDTree(points)
        lateral = np.array([-forward[1],forward[0],0.])
        hard = self.flight['radius_m'] + self.flight.get('obstacle_margin_m',0.)
        radius = min(hard + self.flight.get('route_clearance_margin_m',.25), max(hard,float(tree.query(position)[0])-.12))
        # A small switching cost keeps a clear view when neighbouring scans flicker.
        options = ((side,height) for side in (0.,-1.5,1.5,-3.,3.) for height in (0.,-.8,.5,-1.6,-2.4))
        def cost(offset):
            return math.hypot(*offset) + (.6 if offset != self.view_offset else 0.)
        for side,height in sorted(options,key=cost):
            candidate = desired + side*lateral + [0.,0.,height]
            if segment_clear(tree,position,candidate,radius):
                self.view_offset = (side,height)
                return candidate
        return desired

    def command(self, position, velocity, points, sim_time, scan_age, dt, own_yaw):
        with self.exchange.lock:
            beacon = self.exchange.beacon
        on_air_clock = self.exchange.channel.air_timestamp(round(sim_time*1e9))
        if (self.launch_reference is not None and beacon is None and len(points)
                and 0 <= scan_age <= self.flight['max_scan_age_s']):
            from .escort_launch import local_command
            self.last, detail = local_command(position,velocity,points,self.launch_reference,self.flight,self.last)
            return self.last,self.launch_reference.copy(),own_yaw,dict(detail,view='escort_launch')
        if (beacon is None or self.exchange.message_age(on_air_clock, beacon[2]) > self.policy['max_message_age_s']
                or not 0 <= scan_age <= self.flight['max_scan_age_s'] or not len(points)):
            self.last = np.zeros(3)
            return self.last, position.copy(), own_yaw, dict(view='escort_hold',reason='waiting_for_fresh_beacon_or_lidar')
        car, forward, stamp, frame = beacon
        distance = float(np.linalg.norm(position[:2]-car[:2]))
        if distance >= self.policy['recall_at_m']:
            self.returning = True
        elif distance <= self.policy['resume_at_m']:
            self.returning = False
        lead = self.observation_lead(car, forward, stamp)
        anchor = car.copy()
        anchor[2] -= self.flight['nominal_relative_height_m']
        desired = anchor.copy()
        desired[:2] += forward * lead
        if self.policy.get('obstacle_routing') == 'all_returns_3d_v4':
            # First choose a clear approach to the car's horizontal view. A
            # blocked nominal height can be regained after the horizontal gap closes.
            tree = cKDTree(points)
            radius = self.flight['radius_m'] + self.flight.get('obstacle_margin_m', 0.)
            radius = min(radius+self.flight.get('route_clearance_margin_m',.25),
                         max(radius,float(tree.query(position)[0])-.12))
            offsets = [0., position[2]-desired[2], -.75, .75, -1.5, 1.5, -2.5, 2.5]
            view = desired.copy()
            for dz in offsets:
                alternate = desired + [0., 0., dz]
                if segment_clear(tree, position, alternate, radius):
                    view = alternate
                    break
        else:
            view = desired if self.returning else self.front_view(position,desired,forward,points)
        target, route = self.route.command(position,view,points,sim_time,key=(self.returning,self.view_offset),anchor=anchor)
        flight = dict(self.flight,control_step_s=dt,velocity_step_m_s=self.flight['max_acceleration_m_s2']*dt,
                      cooperative_anchor=anchor)
        if self.launch_floor_reference is not None:
            if np.linalg.norm((position-self.launch_floor_reference)[:2])<1.5:
                floor=self.launch_floor_reference[2]+flight['agl_m']
                flight['launch_floor_limit_z']=max(position[2]+.012,floor-flight['radius_m']-.12)
            else:
                self.launch_floor_reference=None
        departure = None
        if self.launch_reference is not None:
            from .escort_launch import departure_velocity
            departure = departure_velocity(position,velocity,points,self.launch_reference[2],flight)
            if departure is None:
                self.launch_reference = None
        if departure is None:
            v, detail = aerial_velocity(position,target,points,flight,self.last,measured_velocity=velocity)
        else:
            v, detail = departure
            target = self.launch_reference.copy()
        self.last = v
        if self.flight.get('horizontal_escort_bounds'):
            detail['geometry'] = route
        detail.update(view='escort_return' if self.returning else 'escort_front',estimated_car=car.tolist(),
                      heading_xy=forward.tolist(),desired_view=desired.tolist(),lead_m=lead,range_m=distance,
                      selected_view_height_m=float(car[2]-view[2]),anchor_frame=frame,beacon_age_s=on_air_clock-stamp,flight_route=route['reason'])
        return v,target,math.atan2(forward[1],forward[0]),detail
