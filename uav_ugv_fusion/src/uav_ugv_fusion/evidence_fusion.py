"""Observed-surface fusion adapters and view-conditioned evidence pooling.

MEM temporal rules and the S-BKI sparse kernel are adapted to the shared 3-D
surface association. These adapters do not reproduce their full ROS systems.
The learned table uses training observations only; inference accepts no labels.
"""
import ctypes
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .surface_batch import BatchSurfaceReceiver

MODES=dict(current=0,mem_average=1,mem_dirichlet=2,entropy=3,
           reliability=4,calibration_only=5,risk_calibrated=6,sbki=7,risk_bounded=8,
           sbki_default=7,sbki_hard=7)
RIGID=[4,5,7,14,20,22]

def observation_context(body,visible):
    distance=np.linalg.norm(np.asarray(body),axis=1)
    return (np.asarray(visible,dtype=np.uint8)*3+np.digitize(distance,[10.,25.])).astype(np.uint8)

def sparse_kernel(distance,length=.3,scale=.1):
    x=np.minimum(np.asarray(distance)/length,1.)
    return scale*np.maximum(0.,(2.+np.cos(2*np.pi*x))*(1.-x)/3.+np.sin(2*np.pi*x)/(2*np.pi))

def smooth_observed(points,probability,scale=.1):
    """S-BKI Eq.9/10 on occupied observations; no invented free-space class.

    0.1 m representatives bound the density, all original points receive the
    resulting opinion and retain their unchanged geometric association.
    """
    keys,first,inv=np.unique(np.floor(np.asarray(points)/.1).astype(np.int64),axis=0,return_index=True,return_inverse=True)
    xyz=np.asarray(points)[first];prob=np.asarray(probability)[first]
    tree=cKDTree(xyz);sparse=tree.sparse_distance_matrix(tree,.3,output_type='coo_matrix')
    sparse.data=sparse_kernel(sparse.data,scale=scale)
    values=sparse.tocsr()@prob
    strength=values.sum(1)
    values/=strength[:,None]
    return values[inv].astype(np.float32),strength[inv]

class EvidenceSurfaceReceiver(BatchSurfaceReceiver):
    def __init__(self,library,capacity=None,*,mode='current',calibration=None):
        super().__init__(library,capacity)
        self.mode=mode
        if mode not in MODES:raise ValueError('Unknown fusion method '+str(mode))
        d=ctypes.POINTER(ctypes.c_double);u=ctypes.POINTER(ctypes.c_uint8)
        self.lib.surface_set_fusion.argtypes=[ctypes.c_void_p,ctypes.c_int,d,u]
        self.lib.surface_input_context.argtypes=[ctypes.c_void_p,u]
        self.lib.surface_input_strength.argtypes=[ctypes.c_void_p,d]
        table=None
        if calibration is not None:
            obj=json.loads(Path(calibration).read_text()) if isinstance(calibration,(str,Path)) else calibration
            table=np.ascontiguousarray(obj['posterior'],np.float64)
            if table.shape!=(2,6,24,8,24) or not np.isfinite(table).all() or np.any(table<0) or not np.allclose(table.sum(-1),1.):
                raise ValueError('Invalid calibration posterior')
        if mode in ['reliability','calibration_only','risk_calibrated','risk_bounded'] and table is None:
            raise ValueError('Frozen training calibration required')
        rigid=np.zeros(24,np.uint8);rigid[RIGID]=1
        if self.lib.surface_set_fusion(self.ptr,MODES[mode],None if table is None else table.ctypes.data_as(d),rigid.ctypes.data_as(u)):
            raise ValueError('Fusion configuration rejected')

    def ingest(self,points,probability,source,identity,stamp,now=None,registered=True,context=None):
        ctx=np.zeros(len(points),np.uint8) if context is None else np.asarray(context)
        if ctx.shape!=(len(points),) or not np.isfinite(ctx).all() or np.any((ctx<0)|(ctx>5)) or np.any(ctx!=np.floor(ctx)):
            raise ValueError('Context must contain aligned integers in [0,5]')
        ctx=np.ascontiguousarray(ctx,np.uint8)
        strength=None
        if self.mode in ['sbki','sbki_default','sbki_hard'] and registered and len(points):
            if self.mode=='sbki_hard':
                p=np.asarray(probability)
                if p.shape!=(len(points),24) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1.):
                    raise ValueError('Invalid probability before hard-label conversion')
                probability=np.eye(24,dtype=np.float32)[p.argmax(1)]
            probability,strength=smooth_observed(points,probability,scale=.1 if self.mode=='sbki' else 10.)
            strength=np.ascontiguousarray(strength,np.float64)
        self.lib.surface_input_strength(self.ptr,None if strength is None else strength.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        self.lib.surface_input_context(self.ptr,ctx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        try:return super().ingest(points,probability,source,identity,stamp,now,registered)
        finally:
            self.lib.surface_input_context(self.ptr,None)
            self.lib.surface_input_strength(self.ptr,None)

def create_receiver(mapping,fusion=None):
    if not fusion:return BatchSurfaceReceiver(mapping['surface_library'],mapping['map_capacity'])
    if fusion.get('terrain_projection') == 'independent_sweeps':
        from .observation_terrain import ObservationTerrainReceiver
        return ObservationTerrainReceiver(mapping, fusion)
    if fusion.get('navigation_evidence'):
        from .navigation_evidence import NavigationEvidenceReceiver
        return NavigationEvidenceReceiver(mapping, fusion)
    return EvidenceSurfaceReceiver(fusion['library'],mapping['map_capacity'],mode=fusion['mode'],calibration=fusion.get('calibration'))
