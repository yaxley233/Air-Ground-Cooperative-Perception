"""Three-dimensional aircraft routes through raw LiDAR returns with a horizontal escort radius."""
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .free_flight import FreeFlightPlanner, segment_clear


class EscortGeometryRoute:
    def __init__(self, flight):
        self.flight = flight
        self.route = None
        self.goal = None
        self.key = None
        self.last_search = -math.inf

    def command(self, position, preferred, points, now, key=None, anchor=None):
        p = np.asarray(position, float)
        goal = np.asarray(preferred, float)
        points = np.asarray(points, float).reshape(-1, 3)
        anchor = p if anchor is None else np.asarray(anchor, float)
        if not len(points) or not np.isfinite(points).all() or not np.isfinite(np.r_[p, goal, anchor, now]).all():
            self.route = None
            return p.copy(), dict(reason='invalid_own_geometry', return_count=len(points))
        tree = cKDTree(points)
        nearest = float(tree.query(p)[0])
        hard = self.flight['radius_m'] + self.flight.get('obstacle_margin_m', 0.)
        radius = min(hard + self.flight.get('route_clearance_margin_m', .25), max(hard, nearest-.12))
        returning = isinstance(key,tuple) and bool(key[0])
        horizontal = self.flight['cooperative_braking_radius_m'] if returning else self.flight['cooperative_route_radius_m']
        limit = max(horizontal, np.linalg.norm(p[:2]-anchor[:2]))
        info = dict(return_count=len(points), current_clearance_m=nearest, routing_radius_m=radius,
                    horizontal_bound_m=float(limit))
        if nearest <= hard:
            self.route = None
            return p.copy(), dict(info, reason='inside_clearance_margin')
        if np.linalg.norm(goal[:2]-anchor[:2]) <= limit and segment_clear(tree, p, goal, radius):
            self.route = None
            return goal.copy(), dict(info, reason='direct_clear_tube')
        if (self.route is not None and self.key == key and now-self.last_search < 1.
                and np.linalg.norm(goal-self.goal) < 1.5):
            self.route = FreeFlightPlanner._remaining(p, self.route)
            if (np.linalg.norm(self.route[1:,:2]-anchor[:2], axis=1) <= limit+.001).all():
                if segment_clear(tree, p, self.route[1], radius):
                    return self.route[1].copy(), dict(info, reason='connected_lidar_route', cached=True)
        route = self._search(p, goal, anchor, limit, tree, radius)
        self.last_search, self.goal, self.key, self.route = now, goal.copy(), key, route
        if route is None:
            return p.copy(), dict(info, reason='no_connected_lidar_route')
        # Prefer a distant visible bend. The original returns check the entire swept tube.
        for j in range(len(route)-1, 1, -1):
            if segment_clear(tree, p, route[j], radius):
                self.route = np.vstack((p, route[j:]))
                break
        return self.route[1].copy(), dict(info, reason='connected_lidar_route', cached=False,
            selected_end=route[-1].tolist(), route_length_m=float(np.linalg.norm(np.diff(self.route,axis=0),axis=1).sum()))

    @staticmethod
    def _search(p, goal, anchor, limit, tree, radius):
        step = .5
        # Centre a half-metre grid on the aircraft. Altitude can change at any horizontal gap.
        lo = np.ceil((anchor[:2]-limit-p[:2])/step).astype(int)
        hi = np.floor((anchor[:2]+limit-p[:2])/step).astype(int)
        axes = [np.arange(lo[i], hi[i]+1) for i in range(2)]
        axes.append(np.arange(-16,17))
        offsets = np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1)
        coords = p + offsets*step
        shape = offsets.shape[:3]
        within = np.linalg.norm(coords[:,:,:,:2]-anchor[:2],axis=-1) <= limit+1e-9
        free = np.zeros(shape, bool)
        # For each axis-aligned edge, every point lies within half a step of one endpoint.
        # Its endpoint clearance therefore certifies the whole edge.
        free[within] = ~np.isfinite(tree.query(coords[within],distance_upper_bound=radius+step/2)[0])
        idx = np.arange(free.size).reshape(shape)
        root = int(idx[-lo[0],-lo[1],16])
        starts, ends, lengths = [], [], []
        for axis in range(3):
            a, b = [slice(None)]*3, [slice(None)]*3
            a[axis], b[axis] = slice(None,-1), slice(1,None)
            a, b = tuple(a), tuple(b)
            ok = free[a] & free[b]
            starts.append(idx[a][ok]); ends.append(idx[b][ok])
            lengths.append(np.full(int(ok.sum()), step))
        if not free.ravel()[root]:
            near = free & (np.linalg.norm(coords-p,axis=-1)<=1.6)
            for cell in np.argwhere(near):
                cell = tuple(cell)
                if segment_clear(tree, p, coords[cell], radius):
                    starts.append([root]); ends.append([idx[cell]])
                    lengths.append([float(np.linalg.norm(coords[cell]-p))])
        src=np.concatenate(starts); dst=np.concatenate(ends); weights=np.concatenate(lengths)
        graph=coo_matrix((weights,(src,dst)),shape=(free.size,free.size)).tocsr()
        distance, predecessor=dijkstra(graph,directed=False,indices=root,return_predecessors=True)
        candidates=np.flatnonzero(np.isfinite(distance)&(distance>0))
        if not len(candidates):
            return None
        xyz=coords.reshape(-1,3)
        # Aircraft may pass above or beside an occupied view. Keep the chosen endpoint near it.
        deviation=xyz[candidates]-goal
        cost=np.linalg.norm(deviation[:,:2],axis=1)+.45*np.abs(deviation[:,2])+.09*distance[candidates]
        best=int(candidates[np.argmin(cost)])
        if cost.min()>=np.linalg.norm(p[:2]-goal[:2])+.45*abs(p[2]-goal[2])-.05:
            return None
        indices=[best]
        while indices[-1]!=root:
            indices.append(int(predecessor[indices[-1]]))
        return xyz[indices[::-1]]
