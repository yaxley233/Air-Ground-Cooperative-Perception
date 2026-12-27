"""Local 3-D aircraft routing using every own-LiDAR return as an obstacle."""
import math
import numpy as np
from scipy.spatial import cKDTree
from .flight_views import reachable_views


def segment_clear(tree,a,b,radius,step=.2):
    length=float(np.linalg.norm(b-a));n=max(2,int(math.ceil(length/step))+1)
    points=a+(b-a)*np.linspace(0.,1.,n)[:,None]
    return not np.isfinite(tree.query(points,distance_upper_bound=radius+.5*length/(n-1))[0]).any()


def view_routes(position,candidates,tree,radius):
    """Connect view endpoints through shared 3-D transit nodes."""
    p=np.asarray(position,float);candidates=np.asarray(candidates,float)
    if not len(candidates):return [],np.empty(0)
    center=np.mean(candidates[:,:2],axis=0);delta=center-p[:2];distance=np.linalg.norm(delta)
    direction=delta/max(distance,1e-9);side=np.array([-direction[1],direction[0]])
    transit=np.asarray([np.r_[p[:2]+s*direction+o*side,p[2]+z]
        for s in np.linspace(0.,min(distance,30.),max(2,int(math.ceil(min(distance,30.)/4.))+1))
        for o in [0.,-3.,3.] for z in [0.,-2.,2.,-4.,4.,-6.,6.]])
    transit=np.unique(np.round(transit,5),axis=0)
    nodes=np.vstack([candidates,transit]);routes,lengths=reachable_views(p,nodes,tree,radius)
    return routes[:len(candidates)],lengths[:len(candidates)]


class FreeFlightPlanner:
    def __init__(self,cfg):
        self.cfg=cfg;self.route=None;self.goal=None;self.key=None;self.last=-np.inf
        self.last_detail={}

    def command(self,position,preferred,points,now,key=None,anchor=None):
        p=np.asarray(position,float);goal=np.asarray(preferred,float);points=np.asarray(points,float).reshape(-1,3)
        if not np.isfinite(np.r_[p,goal,now]).all() or not len(points) or not np.isfinite(points).all():
            return p.copy(),dict(reason='invalid_own_geometry',route=None,free_3d=True)
        tree=cKDTree(points);hard=float(self.cfg['radius_m'])+self.cfg.get('obstacle_margin_m',0.);clearance=float(tree.query(p)[0])
        radius=min(hard+self.cfg.get('route_clearance_margin_m',.25),max(hard,clearance-.12))
        # Every candidate edge includes its starting point in the clearance test.
        if self.cfg.get('reject_blocked_route_start', True) and clearance < radius:
            self.route = None
            return p.copy(), dict(reason='no_observed_3d_route', route=None, free_3d=True, candidates=0,
                                  current_clearance_m=clearance, routing_radius_m=radius,
                                  start_inside_route_radius=True, obstacle_policy='all own-LiDAR returns')
        anchor=p.copy() if anchor is None else np.asarray(anchor,float)
        envelope=float(self.cfg.get('cooperative_route_radius_m',10.))
        current_separation=float(np.linalg.norm(p-anchor))
        limit=max(envelope,current_separation-.25)
        offset=goal-anchor
        if np.linalg.norm(offset)>envelope:goal=anchor+offset*(envelope/np.linalg.norm(offset))
        # Cached geometry never authorizes a velocity: the current scan checks
        # this edge here and the complete measured-motion stop in the caller.
        if (self.route is not None and self.key==key and np.linalg.norm(goal-self.goal)<2.
                and now-self.last<self.cfg.get('route_replan_s',.6)
                and (np.linalg.norm(self.route[1:]-anchor,axis=1)<=limit).all()):
            self.route=self._remaining(p,self.route)
            if len(self.route)>1 and segment_clear(tree,p,self.route[1],radius):
                return self.route[1].copy(),dict(self.last_detail,route=self.route.tolist(),cached=True,current_clearance_m=clearance)
        delta=goal[:2]-p[:2];distance=float(np.linalg.norm(delta));direction=delta/max(distance,1e-9)
        if distance<1e-6:direction=np.array([1.,0.])
        side=np.array([-direction[1],direction[0]])
        local=goal.copy();local[:2]=p[:2]+direction*min(distance,self.cfg.get('route_horizon_m',24.))
        local[2]=p[2]+np.clip(goal[2]-p[2],-6.,6.)
        route=None;selected=local.copy();count=0
        if np.linalg.norm(local-anchor)<=limit and segment_clear(tree,p,local,radius):route=np.vstack([p,local])
        else:
            length=float(np.linalg.norm(local[:2]-p[:2]));steps=max(1,int(math.ceil(length/4.)))
            along=np.linspace(0.,length,steps+1)
            levels=np.unique(np.r_[p[2]+np.array([0.,-2.,2.,-4.,4.,-6.,6.]),local[2]])
            nodes=np.asarray([np.r_[p[:2]+s*direction+lateral*side,z]
                for s in along for lateral in [0.,-3.,3.,-6.,6.,-9.,9.] for z in levels])
            nodes=np.unique(np.round(np.vstack([nodes,local]),5),axis=0)
            nodes=nodes[np.linalg.norm(nodes-anchor,axis=1)<=limit]
            distances=tree.query(nodes)[0];nodes=nodes[(distances>radius+.1)&(np.linalg.norm(nodes-p,axis=1)>.5)]
            count=len(nodes)
            if count:
                routes,lengths=reachable_views(p,nodes,tree,radius)
                candidates=[i for i,r in enumerate(routes) if r is not None]
                if candidates:
                    # Endpoints may be beside, above or below the ground goal.
                    # The ground path is an observation objective, not an air lane.
                    best=min(candidates,key=lambda i:float(np.linalg.norm(nodes[i,:2]-local[:2]))+
                        .15*float(lengths[i])+abs(float(nodes[i,2]-goal[2]))+
                        .6*abs(float(nodes[i,2]-p[2]))+.1/max(float(tree.query(nodes[i])[0]),.1))
                    route=routes[best];selected=nodes[best]
        if route is None:
            self.route=None
            return p.copy(),dict(reason='no_observed_3d_route',route=None,free_3d=True,candidates=count,
                current_clearance_m=clearance,routing_radius_m=radius,obstacle_policy='all own-LiDAR returns')
        route=self._remaining(p,route)
        # Remove unnecessary graph bends only after testing the actual tube.
        for j in range(len(route)-1,1,-1):
            if segment_clear(tree,p,route[j],radius):route=np.vstack([p,route[j:]]);break
        self.route=route;self.goal=goal.copy();self.key=key;self.last=float(now)
        self.last_detail=dict(reason='free_3d_route',route=route.tolist(),free_3d=True,candidates=count,cached=False,
            preferred=preferred.tolist() if hasattr(preferred,'tolist') else list(preferred),selected=selected.tolist(),
            current_clearance_m=clearance,routing_radius_m=radius,height_change_m=float(selected[2]-p[2]),
            cooperative_anchor=anchor.tolist(),cooperative_route_radius_m=envelope,
            lateral_change_m=float((selected[:2]-p[:2])@side),obstacle_policy='all own-LiDAR returns',
            fixed_height_constraint=False,ground_support_constraint=False,ground_path_lateral_constraint=False)
        return route[min(1,len(route)-1)].copy(),self.last_detail

    @staticmethod
    def _remaining(position,route):
        route=np.asarray(route,float)
        while len(route)>2 and np.linalg.norm(route[1]-position)<.8:route=route[1:]
        return np.vstack([position,route[1:]])


def clearance_escape_velocity(position,tree,cfg,measured):
    """At rest, move slowly only when the entire trajectory increases clearance.

    This handles a new near return inside the planning margin without removing
    it. The actual collision monitor remains active. No fast escape is allowed.
    """
    if np.linalg.norm(measured)>.18:
        if cfg.get('tangent_escort_recovery'):
            from .escort_egress import corridor_exit
            return corridor_exit(position,tree,cfg,measured)
        return None
    p=np.asarray(position,float);initial=float(tree.query(p)[0])
    if not .01<initial<cfg['radius_m']+cfg.get('obstacle_margin_m',0.)+cfg.get('route_clearance_margin_m',.25):return None
    speed_limit=.1 if initial<=.15 else .3
    candidates=[]
    for z in [-.25,0.,.25]:
        for angle in np.linspace(0,2*np.pi,16,endpoint=False):
            v=np.array([.25*math.cos(angle),.25*math.sin(angle),z]);v*=min(1.,.3/np.linalg.norm(v));candidates.append(v)
    candidates.extend([np.array([0.,0.,-.3]),np.array([0.,0.,.3])])
    candidates=[v*min(1.,speed_limit/max(np.linalg.norm(v),1e-9)) for v in candidates]
    best=None
    for v in candidates:
        # Conservative measured -> commanded -> full stop, including delay.
        xyz=p.copy();speed=np.asarray(measured,float).copy();path=[]
        for k in range(60):
            t=k*.05;target=measured if t<cfg.get('actuation_delay_s',.15) else (v if t<1.5 else np.zeros(3))
            change=np.asarray(target)-speed;limit=.4*.05;speed+=change*min(1.,limit/max(np.linalg.norm(change),1e-9));xyz+=speed*.05;path.append(xyz.copy())
        if 'launch_floor_limit_z' in cfg and np.max(np.asarray(path)[:,2])>cfg['launch_floor_limit_z']:
            continue
        distances=tree.query(np.asarray(path))[0]
        if cfg.get('cooperative_anchor') is not None:
            anchor=np.asarray(cfg['cooperative_anchor'])
            axes = slice(0,2) if cfg.get('horizontal_escort_bounds') else slice(None)
            initial_separation=float(np.linalg.norm((p-anchor)[axes]))
            envelope = cfg['cooperative_braking_radius_m'] if cfg.get('horizontal_escort_bounds') else cfg.get('cooperative_route_radius_m',10.)
            bound=max(envelope,initial_separation+.01)
            if np.linalg.norm((np.asarray(path)-anchor)[:,axes],axis=1).max()>bound:continue
        if distances.min()<initial-.005 or np.diff(distances).min(initial=0.)<-.002 or distances[-1]<initial+min(.1,.4*speed_limit):continue
        if best is None or distances[-1]>best[0]:best=(float(distances[-1]),v.copy(),float(distances.min()))
    if best is None:
        if cfg.get('clearance_corridor_recovery'):
            from .escort_egress import corridor_exit
            return corridor_exit(p, tree, cfg, measured)
        return None
    return best[1],dict(reason='slow_clearance_recovery',braking_checked=True,braking_safe=False,
        initial_clearance_m=initial,minimum_predicted_clearance_m=best[2],final_predicted_clearance_m=best[0],
        speed_limit_m_s=speed_limit,obstacle_returns_removed=0,clearance_monotone_required=True,
        recovery_clearance_improving=True,initial_full_radius_already_violated=True)
