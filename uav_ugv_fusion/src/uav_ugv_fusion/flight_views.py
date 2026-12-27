"""Local point-cloud visibility graph for executable three-dimensional routes."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def reachable_views(position,candidates,tree,radius,step=.2,neighbours=16):
    """Certify sampled edge tubes before scoring any view.

    Point returns alone are not complete free-space evidence. The half-step
    margin does bound gaps along each edge relative to the observed cloud.
    """
    nodes=np.vstack([position,candidates]);count=len(nodes)
    distances,nearest=cKDTree(nodes).query(nodes,k=min(neighbours+1,count))
    edges=set()
    for i,(dd,jj) in enumerate(zip(distances,nearest)):
        for d,j in zip(np.atleast_1d(dd),np.atleast_1d(jj)):
            if j!=i and d<=4.5:edges.add(tuple(sorted((i,int(j)))))
    # The direct line remains available even when a candidate has many closer
    # graph neighbours. Detours are additional options, not weaker clearance.
    edges.update((0,j) for j in range(1,count))
    ii=[];jj=[];ww=[]
    for i,j in sorted(edges):
        length=float(np.linalg.norm(nodes[j]-nodes[i]))
        fractions=np.linspace(0,1,max(2,int(np.ceil(length/step))+1))
        path=nodes[i]+(nodes[j]-nodes[i])*fractions[:,None]
        bound=radius+.5*length/(len(path)-1)
        if np.isfinite(tree.query(path,distance_upper_bound=bound)[0]).any():continue
        ii.extend([i,j]);jj.extend([j,i]);ww.extend([max(length,1e-9)]*2)
    graph=coo_matrix((ww,(ii,jj)),shape=(count,count)).tocsr()
    distance,previous=dijkstra(graph,indices=0,return_predecessors=True)
    routes=[]
    for end in range(1,count):
        if not np.isfinite(distance[end]):routes.append(None);continue
        ids=[end]
        while ids[-1]!=0:ids.append(int(previous[ids[-1]]))
        routes.append(nodes[ids[::-1]])
    return routes,distance[1:]
