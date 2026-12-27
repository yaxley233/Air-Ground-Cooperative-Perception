"""Choose a shorter complete route only where the current observations support both wheel tracks."""
import copy
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from .escort_navigation import segment_clear


def sample_path(path, position, cell, nearest=False):
    if nearest:
        index=int(np.argmin(np.linalg.norm(path-position,axis=1)))
        path=path[index:]
    chain=np.vstack((position,path))
    distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(chain,axis=0),axis=1))]
    ticks=np.r_[np.arange(0.,distance[-1],cell/4),distance[-1]]
    points=np.stack([np.interp(ticks,distance,chain[:,k]) for k in range(2)],axis=1)
    return distance[-1],points,ticks


def inspect_route(grid, path, start, yaw, vmax, yaw_rate, nearest):
    length,points,along=sample_path(path,start,grid.cell,nearest)
    target=points[min(len(points)-1,int(np.searchsorted(along,3.)))]-start
    angle=abs(math.remainder(math.atan2(target[1],target[0])-yaw,2*math.pi))
    cost=grid.query(points)
    integral=float(np.sum((cost[1:]+cost[:-1])*.5*np.diff(along))) if len(points)>1 else 0.
    return dict(length_m=float(length),turn_deg=math.degrees(angle),integral_cost=integral,
                estimated_s=float(length/vmax+angle/yaw_rate)),points


def invalid_body_centres(grid,points,narrow,car_plane,heights_grid,throat):
    if not narrow.any():return np.empty((0,2))
    indices=np.flatnonzero(narrow)
    span=max(1,round(throat['body_half_length_m']/(grid.cell/4)))
    tangent=points[np.minimum(indices+span,len(points)-1)]-points[np.maximum(indices-span,0)]
    headings=np.arctan2(tangent[:,1],tangent[:,0])
    headings=headings[:,None]+np.radians([-throat['heading_margin_deg'],0.,throat['heading_margin_deg']])
    forward=np.stack((np.cos(headings),np.sin(headings)),axis=-1)
    lateral=np.stack((-np.sin(headings),np.cos(headings)),axis=-1)
    length=throat['body_half_length_m'];width=throat['body_half_width_m']
    along,across=np.meshgrid(np.linspace(-length,length,5),np.linspace(-width,width,5),indexing='ij')
    footprint=(points[indices,None,None,:]+forward[:,:,None,:]*along.reshape(1,1,-1,1)
               +lateral[:,:,None,:]*across.reshape(1,1,-1,1))
    cells=grid.indices(footprint.reshape(-1,2))
    if not grid.inside(cells).all():return points[indices]
    key=tuple(cells.T)
    valid=car_plane[key].reshape(len(indices),3,-1).all(axis=(1,2))
    heights=heights_grid[key].reshape(len(indices),3,-1)
    valid &= np.isfinite(heights).all(axis=(1,2)) & (np.ptp(heights,axis=-1)<=throat['height_spread_m']).all(axis=1)
    return points[indices[~valid]]


def certified_prefix(grid,path,start,safe,wide,car_plane,throat):
    _,points,_=sample_path(path,start,grid.cell)
    ij=grid.indices(points)
    if not grid.inside(ij).all() or not safe[tuple(ij.T)].all():return None
    narrow=~wide[tuple(ij.T)]
    transitions=np.diff(np.r_[False,narrow,False].astype(int))
    sizes=(np.flatnonzero(transitions<0)-np.flatnonzero(transitions>0))*grid.cell/4
    longest=float(max(sizes,default=0.))
    if longest>throat['max_length_m'] or narrow.mean()>throat['max_fraction']:return None
    if len(invalid_body_centres(grid,points,narrow,car_plane,grid.stages['terrain_height'],throat)):return None
    return dict(longest_throat_m=longest,throat_fraction=float(narrow.mean()),
                prefix_clearance_m=float(grid.clearance[tuple(ij.T)].min()))


def offer(grid, start, yaw, goal, path, config):
    rule=config['long_route']['supported_shortcut'];tol=config['goal_tolerance_m']
    start=np.asarray(start[:2]);goal=np.asarray(goal);path=np.asarray(path)
    if len(path)<2 or np.linalg.norm(path[-1]-goal)>tol or not grid.inside(grid.indices(goal)):
        return path,None
    speed=config['tracking']['max_speed_m_s'];rate=config['tracking']['max_yaw_rate']
    old,_=inspect_route(grid,path,start,yaw,speed,rate,True)
    gap=np.linalg.norm(goal-start)
    if old['length_m']<max(gap+rule['minimum_m'],gap*rule['minimum_ratio']):return path,None
    stages=grid.stages
    required=('terrain_support','terrain_slope','terrain_residual','terrain_anchors','terrain_height')
    if any(k not in stages for k in required):return path,None
    usable=grid.observed_ground & stages['terrain_support'] & np.isfinite(stages['terrain_slope'])
    usable &= (stages['terrain_slope']<=rule['grade']) & np.logical_not(stages.get('manual_slow',False)) & np.logical_not(stages.get('uncertain_obstacle',False))
    radius=rule['wheel_half_width_m']
    ground_margin=distance_transform_edt(np.pad(usable,1,constant_values=False))[1:-1,1:-1]*grid.cell
    support=ground_margin>radius
    wide=grid.clearance>=grid.obstacle_inflation_m+rule['extra_clearance_m']
    throat=rule['short_throat']
    added=stages.get('aerial_newly_observed',np.zeros_like(usable))
    car_plane=usable & ~added & (stages['terrain_slope']<=throat['grade'])
    car_plane &= (stages['terrain_anchors']>=throat['anchors']) & (stages['terrain_residual']<=throat['rms_m'])
    car_margin=distance_transform_edt(np.pad(car_plane,1,constant_values=False))[1:-1,1:-1]*grid.cell
    safe=support & np.isfinite(grid.cost) & (wide | (car_margin>throat['body_half_width_m']))
    ij=grid.indices(start)
    if not grid.inside(ij) or not safe[tuple(ij)]:return path,None
    search=copy.copy(grid)
    search.cost=np.where(safe,1+rule['finite_weight']*np.maximum(0.,grid.cost-1),np.inf).astype(grid.cost.dtype)
    search.blocked=~safe
    nearest=int(np.argmin(np.linalg.norm(path-start,axis=1)))
    tail=path[nearest:]
    distances=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(tail,axis=0),axis=1))]
    options=[(goal,tol,len(tail))]
    for fraction in rule['join_at_fractions']:
        k=int(np.searchsorted(distances,distances[-1]*fraction))
        if k<len(tail)-1 and np.linalg.norm(tail[k]-start)>3.:
            options.append((tail[k],0.,k))
    best=None
    for target,radius,k in options:
        prefix=search.path(start,target,radius)
        if len(prefix)<2:continue
        if k<len(tail):
            if np.linalg.norm(prefix[-1]-target)>grid.cell:continue
            prefix=np.vstack((prefix,target))
            alternate=np.vstack((prefix,tail[k+1:]))
        else:
            if np.linalg.norm(prefix[-1]-goal)>tol:continue
            alternate=prefix
        new,_=inspect_route(grid,alternate,start,yaw,speed,rate,False)
        if not np.isfinite(new['integral_cost']) or not np.isfinite(old['integral_cost']):continue
        if new['length_m']+rule['minimum_m']>old['length_m'] or new['length_m']*rule['minimum_ratio']>old['length_m']:continue
        if new['estimated_s']+rule['estimated_gain_s']>old['estimated_s'] or new['integral_cost']>rule['cost_ratio']*old['integral_cost']:continue
        guard=certified_prefix(grid,prefix,start,safe,wide,car_plane,throat)
        if guard is None:continue
        chain=np.vstack((start,alternate))
        if not all(segment_clear(grid,a,b) for a,b in zip(chain[:-1],chain[1:])):continue
        if best is None or new['estimated_s']<best[1]['new']['estimated_s']:
            best=(alternate,dict(old=old,new=new,rejoins_existing_route=k<len(tail),join_xy=prefix[-1].tolist(),
                       minimum_clearance_m=guard['prefix_clearance_m'],**guard))
    return best if best is not None else (path,None)
