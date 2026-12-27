"""Sparse columns with a separate set of returns used only for registration."""
import numpy as np
from uav_ugv_fusion.evidence_fusion import RIGID

CELL = .25
WIDTH = 200
CAP = 65_536
STRIDE = 1 << 20
XYZ = np.array([STRIDE**2,STRIDE,1], np.int64)


def grid_key(xy):
    v = np.floor(xy/CELL).astype(np.int64)
    return v[...,0]*STRIDE+v[...,1]


def basis(heading):
    x,y = heading
    return np.array([[x,-y],[y,x]])


def request_indices(xy, center, heading):
    ij = np.floor((xy-center)@basis(heading)/CELL).astype(np.int32)+WIDTH//2
    ok = (ij.min(1)>=0)&(ij.max(1)<WIDTH)
    return ok, ij[ok,0]*WIDTH+ij[ok,1]


def car_request(xy, conf, position, yaw):
    ok,idx = request_indices(xy,position[:2],[np.cos(yaw),np.sin(yaw)])
    c = np.zeros(WIDTH**2,np.float32)
    np.maximum.at(c,idx,conf[ok])
    return np.rint((1.-np.clip(c,0,1))*255).astype(np.uint8)


def waypoints(current, position, yaw):
    grid = current['grid']
    # Keep the order and the exact plan that was published to the controller.
    p = np.asarray(current['path']).reshape(-1,2)
    if not len(p):
        return 0.,np.empty((0,2),'<f4')
    ij = grid.indices(p)
    inside = (ij.min(1)>=0)&(ij.max(1)<grid.n)
    unknown = np.ones(len(p),bool)
    unknown[inside] = ~grid.observed_ground[tuple(ij[inside].T)]
    # The local path may start with the car itself. m = 3 along that path.
    first = 3 if np.linalg.norm(p[0]-position[:2])<CELL else 2
    q = p[first::3][unknown[first::3]]
    return float(unknown.mean()),np.asarray((q-position[:2])@basis([np.cos(yaw),np.sin(yaw)]),'<f4')


class Map:
    """Aircraft odometry coordinates. The only ground inputs are delivered requests."""
    def __init__(self):
        self.transfer = {}
        self.observed = set()
        self.pending = None

    def commit(self, admitted):
        # Admission is recorded only after the token bucket accepts the encoded packet.
        if self.pending is not None and admitted and self.pending[0]==admitted['frame']:
            self.transfer.update(self.pending[1])
        self.pending = None

    def score(self, keys, xy, group, prob, request, meta):
        self.observed.update(keys.tolist())
        p = np.zeros(len(keys),np.float32)
        np.maximum.at(p,group,prob[:,RIGID].sum(1))
        occ = np.rint(p.clip(0.,1.)*100).astype(np.int16)
        prev = np.fromiter((self.transfer.get(int(k),50) for k in keys),np.int16,len(keys))
        interest = np.ones(len(keys))
        req = request['data'] if request else np.empty((0,2))
        known = [q for q,k in zip(req,grid_key(req)) if k in self.observed]
        # Eq. 13 uses the Euclidean distance and emphasizes earlier waypoints.
        # sigma = 1 m in the local implementation. Eq. 14 is ranked by magnitude.
        for k,q in enumerate(known,1):
            interest += (1000./k)*np.exp(-np.hypot(xy[:,0]-q[0],xy[:,1]-q[1])/2.)
        delta = np.abs(prev-occ)
        meta.update(history_cells=len(self.transfer),history_equal=int(np.sum((prev!=50)&(delta==0))),
                    roi_waypoints=len(known),requested_waypoints=len(req),
                    unknown_fraction=request['fraction'] if request else 0.)
        return delta*interest,delta,occ

    def flight_target(self, request, position, car):
        if not request:
            return None
        q = request['data']
        if not len(q):
            return None
        unknown = [p for p,k in zip(q,grid_key(q)) if k not in self.observed]
        if not unknown:
            return None
        # One seeker, so utility has no competing seeker. Visit far end first.
        last = unknown[-1]
        u = .4*request['fraction']+.6*np.linalg.norm(last-unknown[0])/max(.01,np.linalg.norm(last-position[:2]))
        delta = last-car[:2]
        target = car[:2]+delta*min(1.,4./max(.01,np.linalg.norm(delta)))
        return target,dict(utility=float(u),unexplored=len(unknown),waypoint=last.tolist(),
                           requested_xy=target.tolist(),request_sha256=request['sha256'])


class Communication:
    def __init__(self):
        from table2_baselines.reference import modules
        self.mask,self.attention = modules()

    def score(self, keys, xy, group, prob, request, meta):
        import torch
        ij = np.floor(xy/CELL).astype(np.int32)
        ij -= ij.min(0)
        shape = tuple(ij.max(0)+1)
        idx = np.ravel_multi_index(ij.T,shape)
        c = np.zeros(len(keys),np.float32)
        np.maximum.at(c,group,prob.max(1))
        need = np.ones_like(c)
        if request:
            ok,sub = request_indices(xy,request['car'][:2],request['heading'])
            need[ok] = request['data'][sub]/255.
        # Put ego at index 0. Agent 1 is the aircraft. Both channels below
        # are computed from the aircraft's input, for the request ablation.
        tensor = np.zeros((2,1,*shape),dtype=np.float32)
        tensor[0,0].flat[idx] = c
        tensor[1,0].flat[idx] = c*need
        with torch.inference_mode():
            x = torch.from_numpy(tensor).clamp_(1e-6,1-1e-6).logit_()
            _,mask,_ = self.mask([x],[2],torch.eye(4)[None,None,None].expand(1,2,2,4,4))
            smoothed = self.mask.gaussian_filter(x.sigmoid()).numpy().reshape(2,-1)[:,idx]
            active = mask[1,0].numpy().ravel()[idx]>0
        meta.update(request_attenuated=int((need<1.).sum()),mask_cells=int(active.sum()))
        return np.where(active,smoothed[1],0.),np.where(smoothed[0]>.01,smoothed[0],0.),None

    def fuse(self, ground, xyz, prob):
        """Use the original ego-query attention in occupied height bins after registration."""
        import torch
        g = np.floor(ground['world']/CELL).astype(np.int64)@XYZ
        a = np.floor(xyz/CELL).astype(np.int64)@XYZ
        keys,group = np.unique(np.concatenate([g,a]),return_inverse=True)
        gi,ai = group[:len(g)],group[len(g):]
        shared = np.flatnonzero((np.bincount(gi,minlength=len(keys))>0)&(np.bincount(ai,minlength=len(keys))>0))
        stats = dict(shared_voxels=len(shared),attended_points=0,changed_labels=0)
        if not len(shared):
            return prob,stats
        ref = np.full(len(keys),-1,np.int64)
        ref[shared] = np.arange(len(shared))
        def pool(indices,features):
            use = ref[indices]>=0
            ids = ref[indices[use]]
            sums = np.zeros((len(shared),24),np.float32)
            np.add.at(sums,ids,features[use])
            return sums/np.bincount(ids).astype(np.float32)[:,None]
        both = np.stack([pool(gi,ground['probability']),pool(ai,prob)])
        with torch.inference_mode():
            fused = self.attention(torch.from_numpy(both.transpose(0,2,1).copy()).unsqueeze(-1))
            values = fused.squeeze(-1).T.contiguous().numpy()
        use = ref[ai]>=0
        result = prob.copy()
        result[use] = values[ref[ai[use]]]
        stats.update(attended_points=int(use.sum()),changed_labels=int((prob.argmax(1)!=result.argmax(1)).sum()))
        return result,stats


def budget(xyz,group,ncells):
    # Reserve one return per 30 cm voxel, spatially thinning only if necessary.
    # A covered column buys back its registration samples. Do not count twice.
    vox = np.floor(xyz/.30).astype(np.int64)@XYZ
    _,support = np.unique(vox,return_index=True)
    if len(support)>CAP//2:
        support = support[np.linspace(0,len(support)-1,CAP//2,dtype=np.int64)]
    extra = np.bincount(group,minlength=ncells)-np.bincount(group[support],minlength=ncells)
    def top(score):
        order = np.argsort(-score.astype(float),kind='stable')
        order = order[(score[order]>0)&(extra[order].cumsum()<=CAP-len(support))]
        mask = np.zeros(ncells,bool)
        mask[order] = True
        return mask
    return support,top


def select(strategy, own, ids, pose, request, frame, meta):
    xyz = own['body'][ids]@pose[:3,:3].T+pose[:3,3]
    keys,index,group = np.unique(grid_key(xyz[:,:2]),return_index=True,return_inverse=True)
    centers = (np.floor(xyz[index,:2]/CELL)+.5)*CELL
    score,base,occ = strategy.score(keys,centers,group,own['probability'][ids],request,meta)
    support,top = budget(xyz,group,len(keys))
    chosen = top(score)
    nav = chosen[group]
    extra = support[~nav[support]]
    if occ is not None:
        strategy.pending = (frame,dict(zip(keys[chosen].tolist(),occ[chosen].tolist())))
    # A shadow mask on these very same cells measures actual request influence.
    meta.update(request_sha256=request['sha256'] if request else None,
                available_cells=len(keys),selected_cells=int(chosen.sum()),
                different_from_no_request=int((chosen!=top(base)).sum()),candidate_points=len(ids),
                nav_points=int(nav.sum()),registration_only=len(extra) if nav.any() else 0)
    if not nav.any():
        return ids[:0]
    out = np.concatenate([ids[nav],ids[extra]])
    assert len(out)<=CAP and len(out)<=len(ids)
    return out
