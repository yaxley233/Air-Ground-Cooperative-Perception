"""Application link, residual aircraft clock offset and virtual relative-position sensor."""
import json
import math
import struct
import threading
import time

import numpy as np


# A sampling request binds the two exposures. Flight receives no ground coordinates.
REFERENCE = struct.Struct('!Qd')
TRANSLATION = struct.Struct('!3d')


def validate_constraints(config):
    settings = config.get('simulation_constraints')
    escort = config.get('escort')
    if escort is not None:
        keys = {'return_lead_m','lead_m','resume_at_m','recall_at_m','limit_m','message_period_s','max_message_age_s','flight_max_speed_m_s'}
        if settings is None or config.get('scout',{}).get('mode') != 'local_survey' or config.get('ground_only'):
            raise ValueError('Escorted flight requires the cooperative local survey profile and a configured link')
        if set(escort)-{'obstacle_routing', 'motion_lead'} != keys or not all(type(escort[k]) in (float,int) and math.isfinite(escort[k]) and escort[k]>0 for k in keys):
            raise ValueError('Invalid escort flight settings')
        if 'motion_lead' in escort:
            rule = escort['motion_lead']
            fields = {'history_s', 'near_lead_m', 'slow_m_s', 'forward_m_s', 'turn_deg'}
            if (not isinstance(rule, dict) or set(rule) != fields
                    or not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in rule.values())
                    or rule['near_lead_m'] > escort['return_lead_m'] or rule['turn_deg'] >= 180
                    or rule['slow_m_s'] >= rule['forward_m_s']):
                raise ValueError('Invalid motion-dependent escort lead')
        if 'obstacle_routing' in escort and escort['obstacle_routing'] not in ('all_returns_3d_v2', 'all_returns_3d_v3', 'all_returns_3d_v4'):
            raise ValueError('Unknown escort obstacle routing')
        if not (escort['return_lead_m'] < escort['lead_m'] < escort['resume_at_m'] < escort['recall_at_m'] < escort['limit_m']
                and escort['message_period_s'] < escort['max_message_age_s']):
            raise ValueError('Invalid escort distances or timing')
    if settings is None:
        return
    fields = {'bandwidth': {'bytes_per_second'}, 'clock_sync': {'min_abs_ms', 'max_abs_ms'},
              'relative_position': {'max_error_m'}}
    if not isinstance(settings, dict) or set(settings) != set(fields) | {'seed'}:
        raise ValueError('simulation_constraints requires seed, bandwidth, clock_sync and relative_position')
    if type(settings['seed']) is not int or settings['seed'] < 0:
        raise ValueError('simulation_constraints.seed must be a nonnegative integer')
    for name, parameters in fields.items():
        part = settings[name]
        if name == 'relative_position' and isinstance(part, dict) and 'inject_error' in part:
            if type(part['inject_error']) is not bool:
                raise ValueError('relative_position.inject_error must be a boolean')
            part = {key: value for key, value in part.items() if key != 'inject_error'}
        if name == 'relative_position' and isinstance(part, dict) and 'min_error_m' in part:
            parameters = parameters | {'min_error_m'}
        if not isinstance(part, dict) or set(part) != parameters | {'enabled'} or type(part['enabled']) is not bool:
            raise ValueError(f'Invalid simulation_constraints.{name} fields or enabled switch')
        for key in parameters:
            value = part[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name}.{key} must be finite and positive')
    if type(settings['bandwidth']['bytes_per_second']) is not int:
        raise ValueError('bandwidth.bytes_per_second must be an integer')
    if settings['clock_sync']['min_abs_ms'] > settings['clock_sync']['max_abs_ms']:
        raise ValueError('clock_sync minimum exceeds maximum')
    if settings['relative_position'].get('min_error_m',0.) > settings['relative_position']['max_error_m']:
        raise ValueError('relative_position minimum exceeds maximum')
    active = any(settings[name]['enabled'] for name in fields)
    if active and not config.get('ground_only') and (
            not config.get('online_navigation') or config.get('scout', {}).get('mode') != 'local_survey'):
        raise ValueError('Constraint simulation requires online local survey. Other flight modes use extra task channels.')


class CooperationChannel:
    def __init__(self, settings, directory):
        self.settings = settings
        self.trace = directory / 'link_transfers.jsonl'
        self.lock = threading.Lock()
        self.reference = None
        self.clock_origin_ns = None
        clock_rng = np.random.default_rng([settings['seed'], 0])
        self.clock_phase = clock_rng.uniform(0, 2 * math.pi)
        self.clock_sign = clock_rng.choice([-1, 1]).item()

    def air_timestamp(self, exposure_ns):
        """Timestamp on the wire. Offset varies smoothly over a 60-second clock cycle."""
        clock = self.settings['clock_sync']
        if not clock['enabled']:
            return exposure_ns / 1e9
        if self.clock_origin_ns is None:
            self.clock_origin_ns = exposure_ns
        phase = self.clock_phase + 2 * math.pi * ((exposure_ns - self.clock_origin_ns) / 60e9)
        fraction = (1. + math.sin(phase)) / 2.
        delay_ms = clock['min_abs_ms'] + fraction * (clock['max_abs_ms'] - clock['min_abs_ms'])
        # An epoch in binary64 seconds is quantized. Leave two float steps at
        # the endpoints so the encoded stamp and the receiver's clock difference
        # both stay inside the configured interval after integer-ns conversion.
        half_width_ms = (clock['max_abs_ms'] - clock['min_abs_ms']) / 2.
        margin_ms = min(half_width_ms, 2_000. * math.ulp(exposure_ns / 1e9) + 1e-6)
        delay_ms = min(clock['max_abs_ms'] - margin_ms, max(clock['min_abs_ms'] + margin_ms, delay_ms))
        return (exposure_ns + self.clock_sign * round(delay_ms * 1e6)) / 1e9

    def bind_ground_exposure(self, identity, pose):
        if self.settings['relative_position']['enabled']:
            # The virtual sensor alone uses the two simulator exposures.
            self.reference = identity, pose.copy()

    def observation_packet(self, payload, identity, air_pose):
        sensor = self.settings['relative_position']
        if not sensor['enabled']:
            return payload
        if self.reference is None or self.reference[0] != identity:
            raise ValueError('Relative-position sensor has no matching ground exposure')
        ground_pose = self.reference[1]
        relative = ground_pose[:3, :3].T @ (air_pose[:3, 3] - ground_pose[:3, 3])
        if not sensor.get('inject_error', True):
            return TRANSLATION.pack(*relative) + payload
        rng = np.random.default_rng([self.settings['seed'], 1, identity])
        direction = rng.normal(size=3)
        inner, outer = sensor.get('min_error_m',0.), sensor['max_error_m']
        radius = np.cbrt(inner**3 + rng.random() * (outer**3 - inner**3))
        error = direction / np.linalg.norm(direction) * radius
        return TRANSLATION.pack(*(relative + error)) + payload

    def split_observation(self, packet):
        if not self.settings['relative_position']['enabled']:
            return packet, None
        translation = TRANSLATION.unpack_from(packet)
        if not np.isfinite(translation).all():
            raise ValueError('Invalid relative-position measurement')
        return packet[TRANSLATION.size:], translation

    def transfer(self, packet, direction, identity, stop, *, kind=None):
        """Both directions share one serial channel. Only the network workers wait."""
        bandwidth = self.settings['bandwidth']
        rate = bandwidth['bytes_per_second']
        duration_ns = (len(packet) * 1_000_000_000 + rate - 1) // rate if bandwidth['enabled'] else 0
        with self.lock:
            start = time.monotonic_ns()
            deadline = start + duration_ns
            remaining = duration_ns
            while remaining > 0 and not stop.is_set():
                stop.wait(min(1., remaining / 1e9))
                remaining = deadline - time.monotonic_ns()
            end = time.monotonic_ns()
            complete = end >= deadline
            row = dict(frame=identity, direction=direction, kind=kind or ('observation' if direction=='air_to_ground' else 'reference'),
                       bytes=len(packet), start_ns=start,
                       end_ns=end, required_ns=duration_ns, complete=complete)
            with self.trace.open('a') as output:
                output.write(json.dumps(row) + '\n')
            return complete
