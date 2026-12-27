"""Opt-in Husky speed control and auditable body-speed acceptance.

The stock Blueprint has one forward gear. RPM changes are applied at rest by
the existing native husky_dynamics operation; this module keeps explicit manual
gear and footbrake semantics. Deceleration is a declared model assumption until
the complete vehicle run measures it.
"""
import math
import time


class YawRateController:
    """Identified skid-yaw feedforward plus feedback, with bounded integral."""
    def __init__(self, cfg):
        self.cfg=cfg.get('ground_turn_control', {})
        self.integral=0.
        self.last=0.

    def command(self, target, measured, speed, dt, stopped=False):
        if not self.cfg.get('enabled'):
            return max(-1.,min(1.,4.*target-measured)), dict(mode='legacy_3ff_1feedback')
        p=self.cfg
        if not all(math.isfinite(float(x)) for x in (target,measured,speed,dt)):
            raise ValueError('Nonfinite yaw control input')
        moving_gain=float(p.get('yaw_gain_rad_s',.65))
        stationary_gain=float(p.get('stationary_yaw_gain_rad_s',moving_gain))
        blend=max(0.,min(1.,abs(speed)/float(p.get('yaw_gain_blend_speed_m_s',.3))))
        gain=stationary_gain+(moving_gain-stationary_gain)*blend
        if gain<=0:raise ValueError('Positive identified yaw gain required')
        if stopped:
            self.integral=self.last=0.
            return 0.,dict(mode='stopped',yaw_gain_rad_s=gain)
        dt=max(.001,min(.5,dt));error=target-measured
        cap=min(1.,float(p.get('steering_speed_product',2.))/max(1.,abs(speed)))
        if abs(target)<.02:self.integral=0.
        candidate=max(-.2,min(.2,self.integral+p.get('integral_gain',.25)*error*dt))
        raw=target/gain+p.get('feedback_gain',.7)*error+candidate
        if abs(raw)<cap or raw*error<0:self.integral=candidate
        raw=target/gain+p.get('feedback_gain',.7)*error+self.integral
        desired=max(-cap,min(cap,raw));slew=p.get('steering_slew_per_s',4.)*dt
        steering=max(self.last-slew,min(self.last+slew,desired))
        self.last=steering
        return steering,dict(mode='identified_yaw_rate',yaw_gain_rad_s=gain,error_rad_s=error,
            integral=self.integral,unclipped=raw,cap=cap,saturated=abs(raw)>cap,steering=steering)


def validate_speed_profile(cfg):
    p = cfg.get('ground_speed_control', {})
    if not p.get('enabled'):
        raise ValueError('Research speed control is not enabled')
    if p.get('manual_gear', 1) != 1:
        raise ValueError('Current native Husky supports only forward gear 1')
    ranges = {
        'max_speed_m_s': (5., 0., 5.), 'max_throttle': (.35, 0., 1.),
        'max_brake': (.25, 0., 1.), 'min_brake': (.01, 0., 1.),
        'stop_speed_m_s': (.03, 0., .1), 'stop_timeout_s': (20., 0., 60.),
        'control_period_s': (.1, 0., .5), 'speed_gain': (.1, 0., 2.),
        'brake_gain': (.15, 0., 2.), 'steering_speed_product': (1.5, 0., 10.),
    }
    for key, (default, low, high) in ranges.items():
        value = float(p.get(key, default))
        if not math.isfinite(value) or not low < value <= high:
            raise ValueError('Invalid ground_speed_control.'+key)
    for key, default in [('throttle_static', .04), ('throttle_feedforward_per_m_s', .015)]:
        value = float(p.get(key, default))
        if not math.isfinite(value) or not 0. <= value <= 1.:
            raise ValueError('Invalid ground_speed_control.'+key)
    if p.get('min_brake', .01) > p.get('max_brake', .25):
        raise ValueError('Minimum footbrake exceeds maximum')
    return p


def stopping_distance(speed, deceleration, delay=0., margin=0.):
    if not all(math.isfinite(float(x)) for x in (speed, deceleration, delay, margin)):
        raise ValueError('Stopping model requires finite values')
    if deceleration <= 0 or delay < 0 or margin < 0:
        raise ValueError('Invalid stopping model')
    return abs(speed)*delay + speed*speed/(2*deceleration) + margin


def speed_for_distance(distance, deceleration, delay=0., margin=0.):
    stopping_distance(0., deceleration, delay, margin)
    if not math.isfinite(float(distance)):
        raise ValueError('Available distance must be finite')
    available = max(0., distance-margin)
    return max(0., math.sqrt((deceleration*delay)**2 + 2*deceleration*available)-deceleration*delay)


def ground_speed_controls(speed, target, steering, cfg, integral=0., stopped=False):
    """Emit manual first-gear controls; requires the explicit research opt-in.

    Existing callers retain their legacy actuator branch when disabled. Steering
    is attenuated at speed to bound abrupt skid yaw requests. This is an actuator
    slew/limit, not a chassis lateral-acceleration certificate.
    """
    p = validate_speed_profile(cfg)
    values = (speed, target, steering, integral)
    if not all(math.isfinite(float(x)) for x in values):
        raise ValueError('Non-finite speed/actuator input')
    cap = float(p.get('max_speed_m_s', 5.))
    if not 0 < cap <= 5.:
        raise ValueError('Research target speed must be in (0, 5] m/s')
    target = 0. if stopped else min(cap, max(0., float(target)))
    near_rest = abs(speed) < float(p.get('stop_speed_m_s', .03))
    error = target-speed
    # A forward-only planner first arrests rollback; it never changes gear while
    # moving or uses negative throttle as a direction command.
    rollback = speed < -float(p.get('stop_speed_m_s', .03))
    braking = not near_rest and (stopped or rollback or error < 0.)
    brake = 0.
    throttle = 0.
    if braking:
        amount = abs(speed) if stopped or rollback else -error
        brake = min(float(p.get('max_brake', .25)),
                    max(float(p.get('min_brake', .01)), float(p.get('brake_gain', .15))*amount))
    elif not stopped and target > 0.:
        feedforward = (float(p.get('throttle_static', .04)) if target > 0. else 0.) + float(p.get('throttle_feedforward_per_m_s', .015))*target
        effort = feedforward + float(p.get('speed_gain', .10))*error + max(-.04, min(.04, integral))
        throttle = max(0., min(float(p.get('max_throttle', .35)), effort))
    steering_cap = min(1., float(p.get('steering_speed_product', 1.5))/max(1., abs(speed)))
    steering = max(-steering_cap, min(steering_cap, steering))
    return dict(throttle=throttle, steering=0. if stopped else steering, brake=brake,
                handbrake=bool(stopped and near_rest), is_manual_gear=True,
                manual_gear=1, gear_immediate=True)


def stop_ground_vehicle(client, cfg, *, on_sample=None):
    """Footbrake to measured rest and then latch the handbrake.

    Raises on timeout or RPC failure. Footbrake is sent before an observation
    callback so an observer failure cannot suppress the stop command. Callbacks
    should preserve their own errors without interrupting subsequent braking.
    """
    p = validate_speed_profile(cfg)
    deadline = time.monotonic() + float(p.get('stop_timeout_s', 20.))
    rows = []
    while True:
        state = client.call('getCarState', 'Husky1')
        controls = ground_speed_controls(float(state['speed']), 0., 0., cfg, stopped=True)
        row = dict(stamp=state['timestamp'], speed_m_s=float(state['speed']),
                   controls=controls, gear=state.get('gear'), rpm=state.get('rpm'),
                   maxrpm=state.get('maxrpm'), wall_ns=time.time_ns())
        rows.append(row)
        client.call('setCarControls', controls, 'Husky1')
        row['command_applied'] = True
        if on_sample is not None:
            on_sample(state, controls)
        if controls['handbrake']:
            row['stop_confirmed'] = True
            return rows
        if time.monotonic() >= deadline:
            raise TimeoutError('Husky did not reach rest before the research stop deadline')
        time.sleep(float(p.get('control_period_s', .1)))


def sustained_body_speed(rows, *, threshold_m_s=4.5, required_s=3., max_gap_s=.5,
                         phase='capture_load'):
    """Find contiguous body-motion intervals, separately on both time bases.

    Every interval requires two valid states, real XY displacement, a command
    within 5 m/s, and bounded wall/simulation gaps. A phase mean or wheel RPM can
    never satisfy this criterion. The wall-clock criterion is the acceptance
    value; the simulator-clock result explains slow real-time factors.
    """
    result = {}
    for clock_key, name in [('wall_s', 'wall'), ('simulation_s', 'simulation')]:
        elapsed = 0.; longest = 0.; start = None; interval = None
        for a, b in zip(rows, rows[1:]):
            dt = float(b[clock_key])-float(a[clock_key])
            wall_dt = float(b['wall_s'])-float(a['wall_s'])
            sim_dt = float(b['simulation_s'])-float(a['simulation_s'])
            ds = math.hypot(b['position'][0]-a['position'][0], b['position'][1]-a['position'][1])
            displacement_speed = ds/dt if dt > 0. else 0.
            valid = (a.get('phase') == phase and b.get('phase') == phase and
                     0 < wall_dt <= max_gap_s and 0 < sim_dt <= max_gap_s and
                     math.isfinite(displacement_speed) and displacement_speed >= threshold_m_s and
                     min(a['speed_m_s'], b['speed_m_s']) >= threshold_m_s and
                     0 < min(a.get('target_m_s', 0.), b.get('target_m_s', 0.)) and
                     max(a.get('target_m_s', 0.), b.get('target_m_s', 0.)) <= 5.)
            if valid:
                if start is None:
                    start = float(a['wall_s'])
                elapsed += dt
                if elapsed > longest:
                    longest = elapsed
                    interval = dict(start_wall_s=start, end_wall_s=float(b['wall_s']), duration_s=elapsed)
            else:
                elapsed = 0.; start = None
        result[name] = dict(longest_s=longest, passed=longest >= required_s, interval=interval)
    return dict(threshold_m_s=threshold_m_s, required_s=required_s, max_gap_s=max_gap_s,
                phase=phase, clocks=result, passed=result['wall']['passed'])
