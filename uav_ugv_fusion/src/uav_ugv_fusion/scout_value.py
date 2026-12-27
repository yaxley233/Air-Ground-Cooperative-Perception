"""Causal feedback and bounded acquisition gate for navigation assistance.

Measured path savings are a prediction-space proxy, NOT task success or energy.
A failed/irrelevant packet consumes the same budget as a useful one. Exploration
is named and bounded separately from exploitation, with explicit abstention.
"""
import numpy as np
from PIL import Image


class LocalObservationGate:
    """Choose a packet using one aircraft's RGB, native LiDAR and local clock."""

    def __init__(self, cfg):
        self.refresh_s = cfg['send_max_interval_s']
        self.max_scan_age_s = cfg.get('local_max_scan_age_s', 1.5)
        self.future_tolerance_s = cfg.get('future_tolerance_s', .02)
        self.gray_change = cfg.get('local_gray_change', .04)
        self.distribution_change = cfg.get('local_distribution_change', .08)
        self.last_scan_ns = None
        self.last_sent = None

    def evaluate(self, rgb, healthy, sensor_xyz, probabilities, scan_end_ns, image_s):
        age = image_s - scan_end_ns / 1e9
        detail = dict(policy='local_observation', useful=False, scan_end_ns=scan_end_ns,
                      scan_age_s=age, returns=len(sensor_xyz))
        if not -self.future_tolerance_s <= age <= self.max_scan_age_s:
            return dict(detail, reason='stale_or_future_local_scan'), None
        if self.last_scan_ns is not None and scan_end_ns <= self.last_scan_ns:
            return dict(detail, reason='repeated_or_older_local_scan'), None
        self.last_scan_ns = scan_end_ns
        if not healthy or len(sensor_xyz) < 64:
            return dict(detail, reason='insufficient_image_or_lidar_support'), None

        # Compare views in sensor axes. Direction, range and predicted class
        # distinguish a changed terrain view even under similar lighting.
        thumb = np.asarray(rgb.resize((32, 18), Image.Resampling.BOX).convert('L'), np.float32) / 255.
        stride = (len(sensor_xyz) + 4095) // 4096
        xyz = sensor_xyz[::stride]
        sector = np.floor((np.arctan2(xyz[:, 1], xyz[:, 0]) + np.pi) * (8 / np.pi)).astype(int) % 16
        band = np.searchsorted([2., 5., 10., 20., 40.], np.linalg.norm(xyz, axis=1))
        classes = probabilities[::stride].argmax(axis=1)
        distribution = np.bincount((sector * 6 + band) * 24 + classes, minlength=16*6*24) / len(xyz)
        reason = 'first_local_observation'
        if self.last_sent is not None:
            last_s, previous_thumb, previous_distribution = self.last_sent
            gray_delta = float(np.abs(thumb - previous_thumb).mean())
            distribution_delta = float(.5 * np.abs(distribution - previous_distribution).sum())
            detail.update(gray_delta=gray_delta, distribution_delta=distribution_delta,
                          since_sent_s=image_s-last_s)
            if image_s-last_s >= self.refresh_s:
                reason = 'local_refresh_due'
            elif gray_delta >= self.gray_change or distribution_delta >= self.distribution_change:
                reason = 'changed_local_observation'
            else:
                return dict(detail, reason='similar_to_last_transmission'), None
        return dict(detail, useful=True, reason=reason), (image_s, thumb, distribution)


class ValueLedger:
    def __init__(self, cfg):
        self.cfg=cfg; self.anchor=None; self.goal=None; self.attempts=0
        self.failures=0; self.pending=None; self.seen=set(); self.observations=[]
        self.pipeline_s=float(cfg.get('pipeline_allowance_s',2.5))
        self.packet_bytes=float(cfg.get('expected_packet_bytes',6200000))
        self.last_attempt=-np.inf; self.epoch=0; self.total_explorations=0
        self.review_attempts={}

    def _context(self, message):
        xy=np.asarray(message['position'][:2])
        if self.anchor is None or self.goal!=message['goal_index'] or np.linalg.norm(xy-self.anchor)>=self.cfg.get('value_reset_distance_m',4.):
            self.anchor=xy;self.goal=message['goal_index'];self.attempts=0;self.failures=0;self.epoch+=1

    def completed(self, event):
        # Full work includes rejected registrations, never estimates them free.
        self.pipeline_s=.75*self.pipeline_s+.25*event['wall_ms']/1000
        if event['bytes']:self.packet_bytes=.75*self.packet_bytes+.25*event['bytes']
        if not event['accepted']:
            self.feedback(dict(identity=event['frame'],before_reachable=False,after_reachable=False,
                               path_length_change_m=None,navigation_effect='registration_rejected'))

    def feedback(self, effect):
        identity=effect['identity']
        if identity in self.seen:return
        self.seen.add(identity)
        if self.pending is None or self.pending['identity']!=identity:return
        pending=self.pending;self.pending=None
        before,after=effect['before_reachable'],effect['after_reachable']
        delta=effect.get('path_length_change_m')
        saving=max(0.,-delta)/max(pending['speed'],.5) if before and after and delta is not None else 0.
        # Opening an uncertain path is an information event, no invented time gain.
        opened=not before and after
        adverse=before and not after
        useful=not adverse and (saving>pending['cost_s'] or opened)
        same_epoch=pending['epoch']==self.epoch
        if same_epoch:self.failures=0 if useful else self.failures+1
        self.observations.append(dict(identity=identity,epoch=pending['epoch'],same_context=same_epoch,
            map_version=effect.get('map_version'),path_saving_proxy_s=saving,opened_path=opened,
            adverse=adverse,useful_information=useful,cost_equivalent_s=pending['cost_s'],
            proxy_net_s=saving-pending['cost_s'],consecutive_no_gain=self.failures,
            effect=effect['navigation_effect'],physical_benefit_verified=False))

    def decide(self, message, now):
        self._context(message)
        demand=message.get('decision_targets',[])
        summary=message.get('demand_summary',{})
        bound=float(summary.get('potential_detour_m',0))/max(message.get('speed_m_s',0),.5)
        compute=self.pipeline_s*self.cfg.get('decision_compute_cost_scale',.4)
        comm=self.packet_bytes/max(self.cfg.get('byte_budget_per_s',3000000),1)*self.cfg.get('decision_communication_cost_scale',.15)
        cost=compute+comm
        unresolved=bool(demand)
        global_learning=self.cfg.get('value_global_learning',False)
        successes=sum(x['proxy_net_s']>0 for x in self.observations)
        discount=(1.+successes)/(2.+len(self.observations)) if global_learning else 1.
        expected=bound*discount
        exploration=self.attempts < self.cfg.get('value_exploration_attempts',2)
        if global_learning:exploration &= self.total_explorations < self.cfg.get('value_global_exploration_budget',4)
        reviews=[r for r in demand if r.get('source')=='final_footprint_cut_review']
        review_key=None
        if reviews:
            review_key=str(message['goal_index'])+':'+'|'.join(sorted(str(r['review_id'])+'@'+r.get('review_context','') for r in reviews))
        review_count,review_stamp=self.review_attempts.get(review_key,(0,-np.inf))
        if now-review_stamp>self.cfg.get('review_retry_reset_s',30.):review_count=0
        review_due=bool(review_key and review_count<self.cfg.get('review_acquisition_attempts',2)
            and now-self.last_attempt>=self.cfg.get('review_acquisition_interval_s',2.))
        if not unresolved:reason='no_navigation_demand';allow=False
        elif self.pending is not None:reason='awaiting_receiver_feedback';allow=False
        elif review_due:reason='bounded_path_cut_review';allow=True
        elif self.failures>=self.cfg.get('value_max_no_gain',2):reason='repeated_no_navigation_gain';allow=False
        elif now-self.last_attempt<self.cfg.get('value_min_interval_s',4.):reason='acquisition_cooldown';allow=False
        elif expected>cost+self.cfg.get('decision_min_net_value_s',.05):reason='potential_route_saving_exceeds_cost';allow=True
        elif exploration:reason='bounded_information_exploration';allow=True
        else:reason='opportunity_below_cost';allow=False
        return dict(allow=allow,reason=reason,exploration=bool(allow and reason in ['bounded_information_exploration','bounded_path_cut_review']),
            flight_allowed=bool(self.cfg.get('forward_scout_enabled',False)),
            review_key=review_key,review_attempts=review_count,
            opportunity_upper_bound_s=bound,empirical_success_discount=discount,discounted_opportunity_s=expected,
            completed_observations=len(self.observations),positive_proxy_observations=successes,
            total_explorations=self.total_explorations,cost_equivalent_s=cost,pipeline_estimate_s=self.pipeline_s,
            packet_estimate_bytes=self.packet_bytes,attempts_in_context=self.attempts,no_gain_count=self.failures,
            context_epoch=self.epoch,score_calibrated=False,physical_net_benefit_verified=False)

    def started(self, identity, message, decision, now):
        self.pending=dict(identity=identity,epoch=self.epoch,cost_s=decision['cost_equivalent_s'],speed=message.get('speed_m_s',0))
        self.attempts+=1;self.last_attempt=now
        self.total_explorations+=int(decision['exploration'])
        if decision.get('review_key'):
            self.review_attempts[decision['review_key']]=(decision['review_attempts']+1,now)
            self.review_attempts={k:v for k,v in self.review_attempts.items() if now-v[1]<=self.cfg.get('review_retry_reset_s',30.)}
