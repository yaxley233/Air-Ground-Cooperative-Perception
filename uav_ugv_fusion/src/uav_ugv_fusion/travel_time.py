"""Estimate translation and turn times on the published car map in SI units."""
import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

NATIVE = Path(__file__).resolve().parents[2]/'runtime/navigation/libtravel_time_v1.so'


def configure(cfg):
    ground = cfg['ground']
    ground.pop('_travel_time', None)
    if not ground.get('time_aware_routing'):
        return
    tracking = cfg['tracking']
    limits = tracking.get('speed_envelope', {})
    yaw = tracking['max_yaw_rate']
    identified = tracking.get('identified_yaw', {})
    if identified.get('enabled'):
        yaw = min(yaw, identified['maximum_rad_s'])
    vmax = float(tracking['max_speed_m_s'])
    if not 0 < vmax or not 0 < yaw or not np.isfinite([vmax,yaw]).all():
        raise ValueError('Time-aware routing needs positive speed and yaw limits')
    ground['_travel_time'] = dict(vmax=vmax, yaw=float(yaw),
        crawl=min(vmax, float(limits.get('unobserved_speed_m_s', vmax))),
        slow=min(vmax, float(limits.get('material_slow_speed_m_s', vmax))),
        gap=float(limits.get('support_gap_m', .5)), soft=ground['obstacle_soft_margin_m'],
        hard=ground['obstacle_inflation_m'])
    if ground.get('actuation_aware_path_score'):
        ground['_travel_time']['actuation'] = dict(
            accelerate=float(tracking['acceleration_m_s2']),brake=float(tracking['braking_acceleration_m_s2']),
            reaction=float(tracking['actuation_delay_s']+tracking['execution_horizon_s']),
            margin=float(limits['stop_margin_m']),lateral=float(limits['lateral_acceleration_m_s2']),
            steering_product=float(identified['steering_speed_product']) if identified.get('enabled') else np.inf,
            preview=float(tracking.get('adaptive_lookahead',{}).get('minimum_m',1.2)))
        depth=float(ground.get('goal_approach_depth_m',0.))
        if depth>0:ground['_travel_time']['goal_approach_depth_m']=depth
    _native()


@lru_cache(maxsize=1)
def _native():
    fun = ctypes.CDLL(str(NATIVE)).search_time_path
    array = np.ctypeslib.ndpointer
    fun.argtypes = [array(np.float32,2,flags='C_CONTIGUOUS'),
                    array(np.uint8,2,flags='C_CONTIGUOUS'),array(np.uint8,2,flags='C_CONTIGUOUS'),
                    *([ctypes.c_int]*5),*([ctypes.c_double]*5),array(np.int32,2,flags='C_CONTIGUOUS')]
    fun.restype = ctypes.c_int
    return fun


def time_field(grid):
    cached = getattr(grid,'_time_field',None)
    if cached is not None and cached[0] is grid.cost:
        return cached[1]
    p = grid.travel_time_config
    observed = grid.observed_ground
    support = (distance_transform_edt(~observed)*grid.cell <= p['gap']) if observed.any() else observed.copy()
    support &= grid.stages['terrain_support']
    if 'actuation' in p:
        grid._driving_support = support | grid.stages['footprint']
    vmax = np.where(support | grid.stages['footprint'], p['vmax'], p['crawl'])
    slow = grid.stages.get('manual_slow')
    if slow is not None:
        vmax[slow] = np.minimum(vmax[slow], p['slow'])
    # In the existing soft band a corridor has little tracking reserve.
    # Charge the same slow approach used for unobserved terrain at its inner edge.
    if p['soft'] > 0:
        reserve = np.clip((grid.clearance-p['hard'])/p['soft'], 0., 1.)
        vmax = np.minimum(vmax, p['crawl']+(p['vmax']-p['crawl'])*reserve)
    seconds = 1/np.maximum(vmax,.01)
    # Preserve a finite preference for lower observed material/terrain costs.
    seconds += .12 * np.maximum(grid.cost-1., 0.) / p['vmax']
    seconds = np.ascontiguousarray(seconds,np.float32)
    grid._time_field = (grid.cost,seconds)
    return seconds


def driving_time(grid, line, lengths, start_yaw):
    """Trackable speed profile along the continuous path, including a stop at its end."""
    p=grid.travel_time_config
    car=p['actuation']
    cumulative=np.r_[0.,np.cumsum(lengths)]
    count=max(3,int(np.ceil(cumulative[-1]/grid.cell))+1)
    stations=np.linspace(0.,cumulative[-1],count)
    ds=stations[1]
    def positions(s):
        return np.column_stack([np.interp(s,cumulative,line[:,i]) for i in (0,1)])
    xy=positions(stations)
    half_preview=car['preview']*.5
    before=xy-positions(stations-half_preview)
    after=positions(stations+half_preview)-xy
    angles=np.arctan2(before[:,0]*after[:,1]-before[:,1]*after[:,0],np.sum(before*after,axis=1))
    lever=(np.linalg.norm(before,axis=1)+np.linalg.norm(after,axis=1))*.5
    curvature=np.maximum(np.abs(angles)/np.maximum(lever,.01),1e-8)
    yaw_cap=np.minimum(p['yaw']/curvature,np.sqrt(p['yaw']*car['steering_product']/curvature))
    speed=np.minimum.reduce([np.full(count,p['vmax']),yaw_cap,np.sqrt(car['lateral']/curvature)])
    time_field(grid)
    indices=tuple(grid.indices(xy).T)
    supported=grid._driving_support[indices]
    next_gap=np.minimum.accumulate(np.where(supported,count-1,np.arange(count))[::-1])[::-1]
    available=np.maximum(0.,stations[next_gap]-stations-ds-car['margin'])
    reaction=car['reaction']+max(0.,getattr(grid,'planning_map_age_s',0.))
    delayed=car['brake']*reaction
    visibility=np.sqrt(delayed**2+2*car['brake']*available)-delayed
    speed=np.minimum(speed,np.maximum(visibility,p['crawl']))
    if p['soft']>0:
        reserve=np.clip((grid.clearance[indices]-p['hard'])/p['soft'],0.,1.)
        speed=np.minimum(speed,p['crawl']+(p['vmax']-p['crawl'])*reserve)
    slow=grid.stages.get('manual_slow')
    if slow is not None:speed[slow[indices]]=np.minimum(speed[slow[indices]],p['slow'])
    # Forward and reverse passes impose the two inequalities on squared speed.
    # Cumulative minima give the exact constant-acceleration solution in O(n).
    speed[0]=min(speed[0],abs(getattr(grid,'planning_speed_m_s',0.)))
    speed[-1]=0.
    acc=2*car['accelerate']*stations
    v2=acc+np.minimum.accumulate(speed**2-acc)
    brake=2*car['brake']*stations
    v2=np.minimum.accumulate((v2+brake)[::-1])[::-1]-brake
    actual=np.sqrt(np.maximum(v2,0.))
    seconds=float(np.sum(2*ds/np.maximum(actual[:-1]+actual[1:],.02)))
    if start_yaw is not None:
        heading=np.arctan2(after[0,1],after[0,0])-start_yaw
        seconds+=abs(np.arctan2(np.sin(heading),np.cos(heading)))/p['yaw']
    cost=grid.query(xy)
    if not np.isfinite(cost).all():return np.inf
    return seconds+.12*ds*np.maximum(cost[:-1]-1.,0.).sum()/p['vmax']


def straighten(grid, path):
    """Remove grid zigzags only along a clear chord inside the original corridor."""
    if len(path)<3:return path
    keep={0,len(path)-1}
    segments=[(0,len(path)-1)]
    while segments:
        left,right=segments.pop()
        if right-left<2:continue
        a,b=path[left],path[right]
        delta=b-a
        length=np.linalg.norm(delta)
        if length<1e-6:
            split=(left+right)//2
        else:
            interior=path[left+1:right]-a
            along=np.clip(interior@(delta/length),0.,length)
            offsets=np.linalg.norm(interior-along[:,None]*(delta/length),axis=1)
            farthest=int(np.argmax(offsets))
            split=left+1+farthest
            if offsets[farthest]<=grid.cell*1.5:
                axis=np.arange(max(2,int(np.ceil(length/(grid.cell*.25)))+1))
                chord=a+axis[:,None]/axis[-1]*delta
                side=np.array([-delta[1],delta[0]])/length*grid.cell*.35
                if np.isfinite(grid.query(np.concatenate((chord,chord+side,chord-side)))).all():
                    continue
                split=(left+right)//2
        keep.add(split)
        segments.extend(((left,split),(split,right)))
    return path[sorted(keep)]


def approach_inside_goal(grid,path,goal,tolerance,depth):
    """Aim into the existing arrival circle along verified, supported ground."""
    if not len(path) or tolerance<=0 or depth<=0:return path
    delta=np.asarray(goal[:2])-path[-1]
    distance=np.linalg.norm(delta)
    advance=distance-max(0.,tolerance-depth)
    if advance<=1e-5 or distance>tolerance:return path
    direction=delta/distance
    points=path[-1]+np.linspace(0.,advance,max(2,int(np.ceil(advance/(grid.cell*.2)))+1))[:,None]*direction
    side=np.array([-direction[1],direction[0]])*grid.cell*.35
    band=points[:,None,:]+np.array([np.zeros(2),side,-side])
    inside=grid.inside(grid.indices(band))
    indices=np.clip(grid.indices(band),0,grid.n-1)
    good=(inside & np.isfinite(grid.query(band)) & grid._driving_support[indices[:,:,0],indices[:,:,1]]).all(1)
    first_bad=np.flatnonzero(~good)
    last=int(first_bad[0])-1 if len(first_bad) else len(points)-1
    if last<=0:return path
    end=points[last]
    count=max(1,int(np.ceil(np.linalg.norm(end-path[-1])/grid.cell)))
    return np.vstack((path,np.linspace(path[-1],end,count+1)[1:]))


def path_score(grid, line, start_yaw):
    line = np.asarray(line)
    if not len(line):return np.inf
    if len(line)<2:return 0. if np.isfinite(grid.query(line)).all() else np.inf
    line = line[np.r_[True,np.linalg.norm(np.diff(line,axis=0),axis=1)>1e-6]]
    if len(line)<2:return 0. if np.isfinite(grid.query(line)).all() else np.inf
    delta = np.diff(line,axis=0)
    lengths = np.linalg.norm(delta,axis=1)
    n = np.maximum(1,np.ceil(lengths/(grid.cell*.25)).astype(int))
    owners = np.repeat(np.arange(len(n)),n)
    offsets = np.arange(len(owners))-np.repeat(np.cumsum(n)-n,n)
    points = line[owners]+delta[owners]*(offsets/n[owners])[:,None]
    if not np.isfinite(grid.query(np.vstack((points,line[-1])))).all():
        return np.inf
    if 'actuation' in grid.travel_time_config:
        return driving_time(grid,line,lengths,start_yaw)
    field = time_field(grid)
    samples = field[tuple(grid.indices(points).T)]
    if not np.isfinite(samples).all():
        # Off-centre points can clear an obstacle whose planning cell centre is closed.
        samples = np.where(np.isfinite(samples), samples, 1/grid.travel_time_config['crawl'] +
                           .12*np.maximum(grid.query(points)-1.,0.)/grid.travel_time_config['vmax'])
    translation = lengths * np.add.reduceat(samples,np.r_[0,np.cumsum(n)[:-1]])/n
    angles = np.arctan2(delta[:,1],delta[:,0])
    first = angles[0] if start_yaw is None else start_yaw
    angle_change = np.diff(np.r_[first, angles])
    rotation = np.abs(np.arctan2(np.sin(angle_change),np.cos(angle_change)))/grid.travel_time_config['yaw']
    return float(np.maximum(translation,rotation).sum())


def choose_path(grid, start, goal, tolerance, targets, legacy):
    p = grid.travel_time_config
    origin_xy = np.asarray(start[:2])
    yaw = grid.planning_yaw
    s, g = grid.indices(origin_xy),grid.indices(goal[:2])
    radius = float(np.linalg.norm(np.argwhere(targets)-g,axis=1).max())
    result = np.empty((grid.n**2,2),np.int32)
    forbidden = np.zeros_like(targets,dtype=np.uint8)
    dir_x = (1,1,0,-1,-1,-1,0,1)
    dir_y = (0,1,1,1,0,-1,-1,-1)
    directions = {(x,y):i for i,(x,y) in enumerate(zip(dir_x,dir_y))}
    field = time_field(grid)

    def anchored(path):
        if not len(path):return path
        line=np.vstack((origin_xy,path if len(path)<2 else path[1:]))
        return approach_inside_goal(grid,line,goal,tolerance,p.get('goal_approach_depth_m',0.))

    original = anchored(legacy)
    original_time = path_score(grid,original,yaw)
    best, best_time = original,original_time
    candidate_time = np.inf
    candidate_path = None
    for _ in range(4):
        count = _native()(field,targets.astype(np.uint8),forbidden,grid.n,*s,*g,grid.cell,p['vmax'],
                          p['yaw'], np.nan if yaw is None else yaw, radius, result)
        if not count:break
        cells = result[:count]
        path = anchored(grid._endpoint(grid.origin+(cells+.5)*grid.cell,goal,tolerance))
        candidate_time = path_score(grid,path,yaw)
        if np.isfinite(candidate_time):
            candidate_path = path
            margin = max(.75,.06*best_time) if 'actuation' in p and np.isfinite(best_time) else 0.
            if candidate_time + margin < best_time:
                best,best_time = path,candidate_time
            break
        # Block only links that cross a measured boundary between finite centres.
        # A different heading may still enter the same grid square safely.
        if count<2:break
        steps=path[1:count]-path[:count-1]
        samples=path[:count-1,None,:]+steps[:,None,:]*np.linspace(0.,1.,9)[None,:,None]
        bad=~np.isfinite(grid.query(samples)).all(1)
        if not bad.any():break
        for a,b in zip(cells[:-1][bad],cells[1:][bad]):
            k=directions[tuple(b-a)]
            forbidden[tuple(a)] |= 1<<k
            forbidden[tuple(b)] |= 1<<((k+4)%8)
    route_kind='heading_search' if best is not original else 'original'
    if 'actuation' in p:
        # Test visible straight segments from both proposals using the same
        # chassis limits. The original retains priority for small differences.
        margin=max(.75,.06*original_time) if np.isfinite(original_time) else 0.
        for kind,source in (('original_straight',original),('heading_straight',candidate_path)):
            if source is None or len(source)<3:continue
            line=straighten(grid,source)
            if len(line)==len(source):continue
            estimate=path_score(grid,line,yaw)
            if estimate<best_time and estimate+margin<original_time:
                best,best_time,route_kind=line,estimate,kind
    valid = np.isfinite(best_time)
    def finite(value):
        return float(value) if np.isfinite(value) else None
    grid.path_diagnostics.update(time_aware=True, reachable=bool(valid),
        time_route_changed=bool(valid and not np.array_equal(best,original)),
        legacy_estimate_s=finite(original_time),heading_search_estimate_s=finite(candidate_time),
        selected_estimate_s=finite(best_time))
    if 'actuation' in p:
        grid.path_diagnostics.update(actuation_profile=True,selected_route_kind=route_kind,planning_speed_m_s=getattr(grid,'planning_speed_m_s',0.),
            planning_map_age_s=getattr(grid,'planning_map_age_s',0.))
        if p.get('goal_approach_depth_m') and valid:
            grid.path_diagnostics['planned_endpoint_to_goal_m']=float(np.linalg.norm(best[-1]-goal[:2]))
        if valid and route_kind.endswith('_straight'):
            # The follower and retained suffix use the nearest path vertex.
            # Keep their original waypoint spacing along each accepted chord.
            delta=np.diff(best,axis=0)
            steps=np.maximum(1,np.ceil(np.linalg.norm(delta,axis=1)/grid.cell).astype(int))
            best=np.vstack([a+d*np.arange(n)[:,None]/n for a,d,n in zip(best,delta,steps)]+[best[-1:]])
    return best if valid else np.empty((0,2))
