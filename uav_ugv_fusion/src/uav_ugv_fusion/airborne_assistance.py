"""Decide on the aircraft whether to send a full or local semantic observation."""
import math
import numpy as np


class AirborneAssistance:
    def __init__(self, settings, map_radius, payload):
        limits = ('window_margin_m', 'lookahead_m', 'half_width_m', 'cell_m', 'height_change_m',
                  'min_changed_cells', 'advance_m', 'turn_deg', 'max_silence_s', 'keyframe_s',
                  'max_scan_age_s', 'future_tolerance_s')
        if (any(not math.isfinite(settings[k]) or settings[k] <= 0 for k in limits)
                or not 0 < settings['changed_fraction'] <= 1
                or settings['keyframe_s'] < settings['max_silence_s']):
            raise ValueError('Invalid aircraft assistance thresholds')
        self.settings = settings
        self.payload = payload
        self.radius = math.sqrt(2) * map_radius + settings['window_margin_m']
        self.last_scan_ns = None
        self.sent = None
        self.confirmed = None

    def terrain(self, xyz, probabilities, car, heading):
        cfg = self.settings
        delta = xyz - car
        along = delta[:, :2] @ heading
        across = delta[:, 1] * heading[0] - delta[:, 0] * heading[1]
        near = ((along >= -1.) & (along <= cfg['lookahead_m']) &
                (np.abs(across) <= cfg['half_width_m']) &
                (np.abs(delta[:, 2]) <= 1.5 + .25 * np.maximum(along, 0.)))
        ids = np.flatnonzero(near)
        if not len(ids):
            return {}
        points = xyz[ids]
        cells, groups, counts = np.unique(np.floor(points[:, :2]/cfg['cell_m']).astype(np.int32),
                                         axis=0, return_inverse=True, return_counts=True)
        low = np.full(len(cells), np.inf)
        high = np.full(len(cells), -np.inf)
        np.minimum.at(low, groups, points[:, 2])
        np.maximum.at(high, groups, points[:, 2])
        classes = probabilities[ids].argmax(axis=1)
        hist = np.bincount(groups * probabilities.shape[1] + classes,
                           minlength=len(cells)*probabilities.shape[1]).reshape(len(cells), -1)
        dominant = np.argmax(hist, axis=1)
        return {tuple(cells[i]): (high[i], min(1.5, high[i]-low[i]), dominant[i])
                for i in np.flatnonzero(counts >= 3)}

    def select(self, own, scan_ns, now, frame, pose, beacon):
        cfg = self.settings
        age = now - scan_ns/1e9
        n = len(own['body'])
        info = dict(policy='airborne_terrain', useful=False, scan_end_ns=scan_ns, scan_age_s=age,
                    returns=n, decision_site='aircraft', receipt=None if beacon is None else beacon[3])
        def skip(reason):
            return np.empty(0, dtype=np.intp), dict(info, reason=reason), None

        if not -cfg['future_tolerance_s'] <= age <= cfg['max_scan_age_s']:
            return skip('stale_or_future_local_scan')
        if self.last_scan_ns is not None and scan_ns <= self.last_scan_ns:
            return skip('repeated_or_older_local_scan')
        self.last_scan_ns = scan_ns
        if not own['image_health']['healthy'] or n < 64:
            return skip('insufficient_image_or_lidar_support')

        if self.sent is not None and beacon is not None and beacon[3] == self.sent['frame']:
            self.confirmed = self.sent
        prior = self.confirmed
        xyz = own['body'] @ pose[:3, :3].T + pose[:3, 3]
        car, heading, terrain = None, None, {}
        if beacon is not None:
            car, heading = beacon[:2]
            terrain = self.terrain(xyz, own['probability'], car, heading)
        full = True
        if beacon is None or prior is None:
            reason = 'establish_contact'
        elif self.sent is not prior:
            reason = 'registration_unconfirmed'
        elif now - prior['full_stamp'] >= cfg['keyframe_s']:
            reason = 'full_refresh'
        else:
            full = False
            old = prior['terrain']
            changed = int(sum(k not in old or abs(a-old[k][0]) >= cfg['height_change_m']
                          or abs(b-old[k][1]) >= cfg['height_change_m'] or c != old[k][2]
                          for k, (a,b,c) in terrain.items()))
            moved = None if prior['car'] is None else float(np.linalg.norm(car[:2]-prior['car'][:2]))
            turn = None if prior['heading'] is None else math.degrees(math.acos(float(np.clip(heading @ prior['heading'], -1., 1.))))
            info.update(corridor_cells=len(terrain), changed_cells=changed, car_motion_m=moved,
                        heading_change_deg=turn, since_confirmed_s=now-prior['stamp'])
            if moved is None:
                reason = 'first_registered_corridor'
            elif turn >= cfg['turn_deg']:
                reason = 'car_turn'
            elif moved >= cfg['advance_m']:
                reason = 'car_advance'
            elif changed >= cfg['min_changed_cells'] and changed >= cfg['changed_fraction']*len(terrain):
                reason = 'terrain_changed'
            elif now-prior['stamp'] >= cfg['max_silence_s']:
                reason = 'bounded_wait'
            else:
                return skip('corridor_stable')
        select_local = self.payload == 'local_navigation' and not full
        if select_local:
            delta = xyz[:, :2]-car[:2]
            ids = np.flatnonzero(np.einsum('ij,ij->i', delta, delta) <= self.radius**2)
            if not len(ids):
                return skip('no_local_evidence')
        else:
            ids = np.arange(n)
        info.update(useful=True, reason=reason, payload='local_navigation' if select_local else 'full',
                    logical_keyframe=full, payload_points=len(ids), window_radius_m=self.radius)
        state = dict(frame=frame, stamp=now, full_stamp=now if full else prior['full_stamp'],
                     car=car, heading=heading, terrain=terrain)
        return ids, info, state
