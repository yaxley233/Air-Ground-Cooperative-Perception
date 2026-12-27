"""Same-pose ground-history counterfactual, evaluated after map publication."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import time
import numpy as np
from .escort_navigation import GroundGrid
from .evidence_fusion import create_receiver


class NavigationValueAudit:
    def __init__(self,cfg,mc,out):
        self.cfg=cfg;self.out=out
        fusion = dict(cfg['fusion']) if cfg.get('fusion') else None
        if fusion:
            fusion.pop('terrain_projection', None)
        self.receiver=create_receiver(mc,fusion)
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='navigation_value')
        self.job=None;self.last=-np.inf;self.dropped=0;self.count=0;self.known=set()
        self.pending = deque()
        self.submitted = self.processed = self.max_pending = 0
        self.ingest_seconds = 0.

    def ingest(self,g,index,stamp,now):
        kw={'context':g.get('fusion_context')} if self.cfg.get('fusion') else {}
        if hasattr(self.receiver,'bind_ground'):self.receiver.bind_ground(g,stamp)
        self.receiver.ingest(g['world'],g['probability'],0,index,stamp,now=now,**kw)

    def submit(self, g, identity, stamp, now, grid, path, goal, goal_index, publication):
        """Queue every scan in publication order, including frames between score samples."""
        while self.pending and (self.pending[0].done() or len(self.pending) >= 2):
            self.pending.popleft().result()
        observation = {key: g[key] for key in ('world', 'probability', 'body_pose', 'ray_groups', 'fusion_context')
                       if key in g}
        score = None
        if now - self.last >= self.cfg.get('navigation_value_period_s', 1.):
            current = copy.copy(grid)
            current.cost = grid.cost.copy()
            reference = {key: publication[key] for key in ('version', 'published_wall_ns')}
            score = (current, path.copy(), goal.copy(), goal_index, reference)
            self.last = now
        self.pending.append(self.pool.submit(self._process, observation, identity, stamp, now, score))
        self.submitted += 1
        self.max_pending = max(self.max_pending, len(self.pending))

    def _process(self, observation, identity, stamp, now, score):
        start = time.perf_counter()
        self.ingest(observation, identity, stamp, now)
        self.ingest_seconds += time.perf_counter() - start
        self.processed += 1
        if score is not None:
            grid, path, goal, goal_index, reference = score
            center = observation['body_pose'][:3, 3]
            cfg = self.cfg['ground']
            snap = self.receiver.navigation_snapshot(now, GroundGrid.bounds(center, cfg), cfg['class_cost'])
            self._score(snap, center, grid, path, goal, goal_index, now, reference)

    def offer(self,g,now,grid,path,goal,goal_index,publication):
        if self.job is not None and self.job.done():self.job.result();self.job=None
        if now-self.last<self.cfg.get('navigation_value_period_s',1.):return
        if self.job is not None:self.dropped+=1;return
        cfg=self.cfg['ground'];center=g['body_pose'][:3,3].copy()
        snap=self.receiver.navigation_snapshot(now,GroundGrid.bounds(center,cfg),cfg['class_cost'])
        current=copy.copy(grid);current.cost=grid.cost.copy()
        self.job=self.pool.submit(self._score,snap,center,current,path.copy(),goal.copy(),goal_index,now,publication)
        self.last=now

    def _score(self,snap,center,current,path,goal,goal_index,now,publication):
        start=time.perf_counter();ground=GroundGrid(snap,center,self.cfg['ground'])
        a=ground.path(center,goal,self.cfg['goal_tolerance_m']);b=current.path(center,goal,self.cfg['goal_tolerance_m'])
        finite_a=np.isfinite(ground.cost);finite_b=np.isfinite(current.cost)
        opened=(~finite_a)&finite_b;closed=finite_a&(~finite_b)
        extra=current.observed_ground&(~ground.observed_ground)
        xy=current.origin+(np.argwhere(extra)+.5)*current.cell
        keys={tuple(v) for v in np.rint(xy/current.cell-.5).astype(int)}
        new=len(keys-self.known);self.known|=keys
        ij=current.indices(path) if len(path) else np.empty((0,2),int);ij=ij[current.inside(ij)]
        used=ij[opened[tuple(ij.T)]] if len(ij) else ij
        length=lambda p:float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()) if len(p)>1 else 0.
        row=dict(map_version=publication['version'],published_wall_ns=publication['published_wall_ns'],
            simulation_s=float(now),goal_index=int(goal_index),center=center.tolist(),goal=goal.tolist(),
            ground_reachable=bool(len(a)),fusion_reachable=bool(len(b)),published_reachable=bool(len(path)),
            ground_path_m=length(a),fusion_path_m=length(b),ground_path=a.tolist(),fusion_path=b.tolist(),
            opened_cells=int(opened.sum()),closed_cells=int(closed.sum()),
            newly_opened_path_xy=(current.origin+(used+.5)*current.cell).tolist(),
            additional_supported_cells=int(extra.sum()),new_unique_supported_cells=new,
            unique_extra_support_m2=len(self.known)*current.cell**2,
            cell_m=float(current.cell),evaluation_wall_ms=(time.perf_counter()-start)*1000,
            scope='Same pose, goal, UGV history and timestamp; shadow map never ingests UAV. Predictions only; separate closed-loop trials measure physical outcome.')
        with (self.out/'navigation_value.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        self.count+=1

    def finish(self):
        self.pool.shutdown(wait=True)
        if self.job is not None:self.job.result()
        while self.pending:
            self.pending.popleft().result()
        result=dict(samples=self.count,dropped=self.dropped,period_s=self.cfg.get('navigation_value_period_s',1.))
        if self.submitted:
            result.update(submitted_scans=self.submitted, processed_scans=self.processed,
                          max_pending=self.max_pending, ingest_wall_s=self.ingest_seconds)
        (self.out/'navigation_value_worker.json').write_text(json.dumps(result,indent=2)+'\n')
