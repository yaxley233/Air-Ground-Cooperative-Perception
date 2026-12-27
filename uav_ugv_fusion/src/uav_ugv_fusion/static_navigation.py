"""World-cell memory for a static scene; only prediction evidence is consumed.

Failure/acceptance contract: static_navigation_20261115_v1 plan, written before
implementation. New occupied cells are immediate. Removal needs supported low
returns in consecutive maps, or expiry. A caller must pass each new map once.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt


class StaticGridMemory:
    def __init__(self, config):
        self.config = config
        self.previous = None

    def apply(self, grid, stamp, cfg):
        p=self.config
        if not p.get('enabled'):
            return grid
        if not cfg.get('world_aligned_grid'):
            raise ValueError('Static map memory requires a world-aligned grid')
        if any(k not in grid.stages for k in ['raw_blocked','ground_cost','terrain_support','footprint']):
            grid.static_diagnostics=dict(reason='no_supported_grid_stages',history_applied=False)
            return grid
        key=np.rint(grid.origin/grid.cell).astype(np.int64)
        shape=grid.cost.shape
        raw=grid.stages['raw_blocked'].copy()
        base=grid.stages['ground_cost'].copy()
        occupied=raw.copy();last=np.full(shape,-np.inf);clears=np.zeros(shape,np.uint16)
        overlap=np.zeros(shape,bool);old_raw=np.zeros(shape,bool)
        old=self.previous
        if old is not None and old['cell']==grid.cell and stamp>=old['stamp']:
            shift=key-old['key'];a=np.maximum(0,-shift);b=np.minimum(shape,np.array(old['occupied'].shape)-shift)
            if np.all(b>a):
                dst=tuple(slice(int(x),int(y)) for x,y in zip(a,b))
                src=tuple(slice(int(x),int(y)) for x,y in zip(a+shift,b+shift))
                overlap[dst]=True;old_raw[dst]=old['raw'][src]
                last[dst]=old['last'][src];clears[dst]=old['clears'][src]
                occupied[dst]|=old['occupied'][src]
                supported=grid.observed_ground[dst]&grid.stages['terrain_support'][dst]&~raw[dst]
                clears[dst]=np.where(supported,np.minimum(clears[dst]+1,65534),0)
                expired=stamp-last[dst]>p.get('max_age_s',30.)
                cleared=clears[dst]>=p.get('clear_observations',3)
                occupied[dst]&=~(expired|cleared)|raw[dst]
                alpha=p.get('cost_alpha',.3)
                base[dst]=alpha*base[dst]+(1-alpha)*old['base'][src]
        last[raw]=stamp;clears[raw]=0
        grid.blocked=occupied&~grid.stages['footprint']
        grid.clearance=distance_transform_edt(~grid.blocked)*grid.cell
        grid.cost=base+np.maximum(0,cfg.get('obstacle_soft_margin_m',1.2)-grid.clearance)*2
        grid.cost[grid.blocked | (grid.clearance<cfg.get('obstacle_inflation_m',cfg['car_radius_m']))]=np.inf
        grid.cost[grid.stages['footprint']]=1.
        grid.stages['static_retained']=occupied&~raw
        grid.stages['inflated']=~np.isfinite(grid.cost)
        grid.static_diagnostics=dict(overlap_cells=int(overlap.sum()),raw_flips=int(((raw!=old_raw)&overlap).sum()),
            retained_cells=int((occupied&~raw).sum()),raw_blocked=int(raw.sum()),memory_blocked=int(occupied.sum()))
        self.previous=dict(key=key,cell=grid.cell,stamp=stamp,occupied=occupied.copy(),raw=raw,last=last,clears=clears,base=base.copy())
        return grid
