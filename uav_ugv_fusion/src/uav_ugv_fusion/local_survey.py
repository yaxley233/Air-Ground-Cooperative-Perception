"""Aircraft survey in a frame fixed to its own takeoff heading."""
import math
import numpy as np
from scipy.spatial import cKDTree

from .free_flight import segment_clear
from .escort_navigation import aerial_velocity


def ground_below(points, xy, body_z):
    """Local downward returns near the proposed view, in NED metres."""
    delta = points[:, :2] - xy
    samples = points[(np.einsum('ij,ij->i', delta, delta) < 2.25)
                     & (points[:, 2] > body_z + .15), 2]
    if len(samples) < 6:
        return None
    return float(np.percentile(samples, 85))


class LocalSurvey:
    def __init__(self, flight, policy, position, yaw):
        self.flight = flight
        self.origin = np.array(position, dtype=float)
        self.yaw = yaw
        c, s = math.cos(yaw), math.sin(yaw)
        self.axes = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        self.length = float(policy.get('length_m', 48.))
        self.speed = float(policy.get('speed_m_s', 1.))
        if not np.isfinite([self.length,self.speed]).all() or self.length <= 3 or not 0 < self.speed <= flight['max_speed_m_s']:
            raise ValueError('Invalid local survey length or speed')
        self.visits = []
        self.direction = 1.
        self.next_plan = -np.inf
        self.target = np.zeros(3)
        self.previous = np.zeros(3)
        self.reason = 'initializing'
        self.has_view = False

    def _view(self, p, points, now):
        if p[0] >= self.length-1.: self.direction = -1.
        elif p[0] <= 1.: self.direction = 1.
        tree = cKDTree(points)
        # A visited pose represents an actual scan, including scans made while
        # waiting. All distances and the survey axis belong to this aircraft.
        self.visits = [v for v in self.visits if now-v[0] < 45.]
        if not self.visits or np.linalg.norm(p-self.visits[-1][1]) > .8:
            self.visits.append((now, p.copy()))
        ahead = float(np.clip(p[0] + 5.*self.direction, 0., self.length))
        best = None
        clearance = self.flight['radius_m'] + self.flight.get('obstacle_margin_m', 0.)
        for forward in (ahead, .5*(p[0]+ahead), p[0]):
            for side in (0., -2., 2., -4., 4.):
                xy = np.array([forward, side])
                ground = ground_below(points, xy, p[2])
                if ground is None:
                    continue
                z = ground - self.flight['agl_m']
                for dz in (0., .45, -.35):
                    candidate = np.r_[xy, z+dz]
                    if abs(candidate[2]-p[2]) > 1.6 or not segment_clear(tree, p, candidate, clearance):
                        continue
                    novelty = min(4., min(np.linalg.norm(candidate-v[1]) for v in self.visits))
                    score = self.direction*(forward-p[0]) + .35*novelty - .15*abs(side) - abs(dz) - .18*np.linalg.norm(candidate-p)
                    if best is None or score > best[0]:
                        best = score, candidate
        self.next_plan = now + 1.5
        self.has_view = best is not None
        self.reason = 'own_scan_view' if self.has_view else 'no_clear_local_view'
        return best[1] if self.has_view else p.copy()

    def command(self, position, velocity, obstacles, now, scan_age, dt):
        p = (position-self.origin) @ self.axes
        points = (obstacles-self.origin) @ self.axes
        measured = velocity @ self.axes
        age_ok = np.isfinite(scan_age) and -.02 <= scan_age <= self.flight.get('max_scan_age_s', .5)
        if len(points) and age_ok:
            if now >= self.next_plan or (self.has_view and np.linalg.norm(self.target-p)<.6):
                self.target = self._view(p, points, now)
            flight = dict(self.flight, max_speed_m_s=self.speed, control_step_s=dt,
                          velocity_step_m_s=self.flight['max_acceleration_m_s2']*dt)
            target = self.target if self.has_view else p
            v, detail = aerial_velocity(p, target, points, flight, self.previous, measured_velocity=measured)
        else:
            v = np.zeros(3)
            self.has_view = False
            self.next_plan = -np.inf
            self.reason = 'unusable_local_scan'
            self.target = p.copy()
            detail = dict(reason=self.reason)
        self.previous = v
        # Keep looking along the current sweep. Steering the airframe and scoring
        # the fresh observations use the same locally initialized yaw reference.
        heading = self.yaw + (0. if self.direction>0 else math.pi)
        detail.update(view=self.reason, visited_views=len(self.visits), scan_age_s=scan_age,
                      target_takeoff_frame_m=self.target.tolist(), survey_direction=self.direction)
        return self.axes @ v, self.origin+self.axes @ self.target, heading, detail
