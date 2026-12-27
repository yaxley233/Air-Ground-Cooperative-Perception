"""ABI adapter for batch execution of the existing SurfaceMap average policy."""
import ctypes
from pathlib import Path
import numpy as np


class BatchSurfaceReceiver:
    def __init__(self, library, capacity=None, archive=False):
        self.lib=ctypes.CDLL(str(Path(library).resolve()))
        double=ctypes.POINTER(ctypes.c_double); integer=ctypes.POINTER(ctypes.c_int64)
        self.lib.surface_new.restype=ctypes.c_void_p
        self.lib.surface_delete.argtypes=[ctypes.c_void_p]
        self.lib.surface_ingest.argtypes=[ctypes.c_void_p,double,double,ctypes.c_int64,ctypes.c_int,
            ctypes.c_int64,ctypes.c_double,ctypes.c_double,ctypes.c_int,integer]
        self.lib.surface_count.argtypes=[ctypes.c_void_p,ctypes.c_double];self.lib.surface_count.restype=ctypes.c_int64
        self.lib.surface_peak.argtypes=[ctypes.c_void_p];self.lib.surface_peak.restype=ctypes.c_int64
        self.lib.surface_snapshot.argtypes=[ctypes.c_void_p,ctypes.c_double,double,double,double,integer,
            ctypes.POINTER(ctypes.c_uint64)];self.lib.surface_snapshot.restype=ctypes.c_int64
        self.ptr=self.lib.surface_new();self.last=-np.inf
        if archive:
            self.lib.surface_set_archive.argtypes=[ctypes.c_void_p,ctypes.c_int]
            self.lib.surface_set_archive(self.ptr,1)
        if capacity is not None:
            if not isinstance(capacity,int) or capacity<1:raise ValueError('Positive map capacity required')
            self.lib.surface_set_capacity.argtypes=[ctypes.c_void_p,ctypes.c_int64]
            self.lib.surface_set_capacity(self.ptr,capacity)

    def __del__(self):
        if getattr(self,'ptr',None):self.lib.surface_delete(self.ptr);self.ptr=None

    def ingest(self,points,probability,source,identity,stamp,now=None,registered=True):
        if now is None:now=stamp
        xyz=np.ascontiguousarray(points,dtype=np.float64)
        fast=np.asarray(probability).dtype==np.float32 and hasattr(self.lib,'surface_ingest_float')
        p=np.ascontiguousarray(probability,dtype=np.float32 if fast else np.float64)
        if xyz.shape!=(len(xyz),3) or p.shape!=(len(xyz),24) or (not fast and (not np.isfinite(xyz).all() or not np.isfinite(p).all())):
            raise ValueError('Invalid sensor packet')
        if not fast and ((p<0).any() or not np.allclose(p.sum(1),1.)):raise ValueError('Invalid probabilities')
        if source not in [0,1] or identity<0 or not np.isfinite([stamp,now]).all():raise ValueError('Invalid provenance')
        result=np.zeros(4,np.int64);d=ctypes.POINTER(ctypes.c_double)
        ingest=self.lib.surface_ingest
        probability_type=d
        if fast:
            ingest=self.lib.surface_ingest_float;probability_type=ctypes.POINTER(ctypes.c_float)
            ingest.argtypes=[ctypes.c_void_p,d,probability_type,ctypes.c_int64,ctypes.c_int,
                ctypes.c_int64,ctypes.c_double,ctypes.c_double,ctypes.c_int,ctypes.POINTER(ctypes.c_int64)]
        action=ingest(self.ptr,xyz.ctypes.data_as(d),p.ctypes.data_as(probability_type),len(xyz),source,identity,
            stamp,now,int(registered),result.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
        if action==-2:raise ValueError('Invalid sensor packet or probabilities')
        if action<0:raise ValueError('Nonmonotonic map clock')
        if result[3]:raise ValueError('Map capacity truncation')
        return dict(action=['consumed','future','stale','duplicate','unregistered'][action],points=len(xyz),
            writes=int(result[:2].sum()),point_actions=dict(zip(['inserted','updated','duplicate_or_out_of_order','map_capacity'],map(int,result))))

    def last_timing_ms(self):
        if not hasattr(self.lib,'surface_profile'):return {}
        values=np.zeros(5,np.float64)
        self.lib.surface_profile.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_double)]
        self.lib.surface_profile(self.ptr,values.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return dict(zip(('validate_ms','associate_ms','normalize_cache_ms','select_ms','project_ms'),map(float,values)))

    def enable_layered(self, layer_tolerance_m=.05):
        """Opt in on an empty live map; the original archive ABI stays intact."""
        if not hasattr(self.lib, 'surface_layered_enable'):
            raise RuntimeError('Build runtime/navigation/libsurface_layered_v1.so')
        self.lib.surface_layered_enable.argtypes=[ctypes.c_void_p,ctypes.c_double]
        if self.lib.surface_layered_enable(self.ptr,float(layer_tolerance_m)):
            raise ValueError('Layered mode requires an empty live map and tolerance in (0,.1]')

    def source_snapshot(self, now, xy_bounds=None):
        """Export actual per-source measurements, never the associated first XYZ.

        Raw probabilities stay latest-only. Age/reliability are separate fields.
        evidence_ids are CAS handles, not persistent array indices.
        """
        d=ctypes.POINTER(ctypes.c_double);i=ctypes.POINTER(ctypes.c_int64)
        bounds=None
        if xy_bounds is not None:
            bounds=np.ascontiguousarray(xy_bounds,np.float64).reshape(4)
            if not np.isfinite(bounds).all() or np.any(bounds[:2]>=bounds[2:]):
                raise ValueError('Invalid source snapshot bounds')
            n=self._window_capacity(now,bounds+np.array([-.11,-.11,.11,.11]))
        else:n=int(self.lib.surface_count(self.ptr,now))
        if n<0:raise ValueError('Nonmonotonic source snapshot clock')
        detail=np.empty((2*n,11),np.float64);prob=np.empty((2*n,24),np.float32)
        ids=np.empty((2*n,4),np.int64)
        fn=self.lib.surface_layered_snapshot
        fn.argtypes=[ctypes.c_void_p,ctypes.c_double,d,d,ctypes.POINTER(ctypes.c_float),i]
        fn.restype=ctypes.c_int64
        count=fn(self.ptr,float(now),None if bounds is None else bounds.ctypes.data_as(d),
                 detail.ctypes.data_as(d),prob.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),ids.ctypes.data_as(i))
        if not 0<=count<=2*n:raise RuntimeError('Layered source export failed')
        detail,prob,ids=detail[:count],prob[:count],ids[:count]
        return dict(points_world=detail[:,:3],probability=prob,source_stamp=detail[:,3],
                    normal=detail[:,4:7],incidence_cos=detail[:,7],normal_quality=detail[:,8],
                    registration_residual_m=detail[:,9],reliability=detail[:,10],
                    source=ids[:,2],observation_ids=ids[:,3],evidence_ids=ids,
                    query_time=float(now),age_s=float(now)-detail[:,3])

    def navigation_source_snapshot(self,now,xy_bounds,class_cost,terrain_local_classes=None,*,include_ground_surface=False):
        """Actual source metadata + five (v2) or six (v3) probability groups.

        Full source_snapshot remains available for semantic query/diagnostics.
        Group layout and float32 accumulation are shared with the Python path.
        """
        from .navigation_materials import navigation_group_classes,NAVIGATION_GROUP_NAMES,NAVIGATION_GROUP_NAMES_V3
        symbol='surface_layered_navigation_v3' if include_ground_surface else 'surface_layered_navigation'
        if not hasattr(self.lib,symbol):
            required='v3' if include_ground_surface else 'v2'
            raise RuntimeError(f'Compact source groups require runtime/navigation/libsurface_layered_{required}.so')
        weights=np.ascontiguousarray(class_cost,np.float64)
        if weights.shape!=(24,) or not np.isfinite(weights).all():raise ValueError('Invalid navigation class costs')
        classes=navigation_group_classes(terrain_local_classes,include_ground_surface)
        names=NAVIGATION_GROUP_NAMES_V3 if include_ground_surface else NAVIGATION_GROUP_NAMES
        mask=np.zeros((len(classes),24),np.uint8)
        for g,ids in enumerate(classes):mask[g,list(ids)]=1
        d=ctypes.POINTER(ctypes.c_double);f=ctypes.POINTER(ctypes.c_float)
        i=ctypes.POINTER(ctypes.c_int64);b=ctypes.POINTER(ctypes.c_uint8);j=ctypes.POINTER(ctypes.c_int32)
        bounds=None
        if xy_bounds is not None:
            bounds=np.ascontiguousarray(xy_bounds,np.float64).reshape(4)
            if not np.isfinite(bounds).all() or np.any(bounds[:2]>=bounds[2:]):raise ValueError('Invalid source snapshot bounds')
            n=self._window_capacity(now,bounds+np.array([-.11,-.11,.11,.11]))
        else:n=int(self.lib.surface_count(self.ptr,now))
        if n<0:raise ValueError('Nonmonotonic source snapshot clock')
        detail=np.empty((2*n,11),np.float64);groups=np.empty((2*n,len(classes)),np.float32)
        cost=np.empty(2*n,np.float64);labels=np.empty(2*n,np.int32);ids=np.empty((2*n,4),np.int64)
        fn=getattr(self.lib,symbol)
        fn.argtypes=[ctypes.c_void_p,ctypes.c_double,d,d,b,d,f,d,j,i];fn.restype=ctypes.c_int64
        count=fn(self.ptr,float(now),None if bounds is None else bounds.ctypes.data_as(d),weights.ctypes.data_as(d),
                 mask.ctypes.data_as(b),detail.ctypes.data_as(d),groups.ctypes.data_as(f),cost.ctypes.data_as(d),
                 labels.ctypes.data_as(j),ids.ctypes.data_as(i))
        if not 0<=count<=2*n:raise RuntimeError('Compact layered source export failed')
        detail,ids=detail[:count],ids[:count]
        return dict(points_world=detail[:,:3],probability_groups=groups[:count],raw_point_cost=cost[:count],
                    label=labels[:count],probability_group_names=names,
                    probability_group_classes=classes,source_stamp=detail[:,3],normal=detail[:,4:7],
                    incidence_cos=detail[:,7],normal_quality=detail[:,8],registration_residual_m=detail[:,9],
                    reliability=detail[:,10],source=ids[:,2],observation_ids=ids[:,3],evidence_ids=ids,
                    query_time=float(now),age_s=float(now)-detail[:,3],compact_navigation=True)

    def retract_remote(self, evidence_ids, expected_stamp, now):
        """Compare-and-remove only the specified remote observation/region/time."""
        ids=np.ascontiguousarray(evidence_ids,np.int64)
        stamp=np.ascontiguousarray(expected_stamp,np.float64)
        if ids.shape!=(len(ids),4) or stamp.shape!=(len(ids),) or not np.isfinite(stamp).all():
            raise ValueError('Invalid exact evidence handles')
        fn=self.lib.surface_layered_retract_remote
        fn.argtypes=[ctypes.c_void_p,ctypes.c_double,ctypes.POINTER(ctypes.c_int64),
                     ctypes.POINTER(ctypes.c_double),ctypes.c_int64]
        fn.restype=ctypes.c_int64
        count=fn(self.ptr,float(now),ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                 stamp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),len(ids))
        if count<0:raise ValueError('Nonmonotonic evidence retraction clock')
        return int(count)

    def remote_candidates(self,now,xy_bounds):
        """Compact remote-only candidate export inside the current ray window."""
        bounds=np.ascontiguousarray(xy_bounds,np.float64).reshape(4)
        if not np.isfinite(bounds).all() or np.any(bounds[:2]>=bounds[2:]):raise ValueError('Invalid ray window')
        n=self._window_capacity(now,bounds+np.array([-.11,-.11,.11,.11]))
        detail=np.empty((n,5),np.float64);ids=np.empty((n,4),np.int64)
        d=ctypes.POINTER(ctypes.c_double);i=ctypes.POINTER(ctypes.c_int64)
        fn=self.lib.surface_layered_remote_candidates
        fn.argtypes=[ctypes.c_void_p,ctypes.c_double,d,d,i];fn.restype=ctypes.c_int64
        count=fn(self.ptr,float(now),bounds.ctypes.data_as(d),detail.ctypes.data_as(d),ids.ctypes.data_as(i))
        if not 0<=count<=n:raise RuntimeError('Remote candidate export failed')
        return dict(points_world=detail[:count,:3],source_stamp=detail[:count,3],
                    registration_residual_m=detail[:count,4],evidence_ids=ids[:count])

    def write_state(self,path):
        self.lib.surface_write.argtypes=[ctypes.c_void_p,ctypes.c_char_p]
        if self.lib.surface_write(self.ptr,str(path).encode())!=0:raise OSError('Archive tile write failed: '+str(path))

    def read_state(self,path):
        self.lib.surface_read.argtypes=[ctypes.c_void_p,ctypes.c_char_p]
        if self.lib.surface_read(self.ptr,str(path).encode())!=0:raise OSError('Archive tile read failed: '+str(path))

    def storage(self,now):
        count=int(self.lib.surface_count(self.ptr,now))
        if count<0:raise ValueError('Nonmonotonic storage clock')
        self.lib.surface_storage_bytes.argtypes=[ctypes.c_void_p]
        self.lib.surface_storage_bytes.restype=ctypes.c_int64
        result=dict(surfaces=count,cell_array_bytes=int(self.lib.surface_storage_bytes(self.ptr)),
                    excludes_hash_index_and_allocator=True)
        if hasattr(self.lib,'surface_working_stats'):
            values=np.empty(8,np.int64)
            self.lib.surface_working_stats.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_int64)]
            self.lib.surface_working_stats(self.ptr,values.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
            result.update(zip(('surfaces','allocated_slots','cell_array_bytes','expiry_references',
                'window_filtered_points','window_retired_surfaces','spatial_strips','expiry_batches'),map(int,values)))
        if hasattr(self.lib,'surface_navigation_stats'):
            values=np.empty(3,np.int64)
            self.lib.surface_navigation_stats.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_int64)]
            self.lib.surface_navigation_stats(self.ptr,values.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
            result.update(zip(('navigation_cache_bytes','navigation_cache_rebuilds','navigation_cache_hits'),map(int,values)))
        return result

    def set_working_window(self,now,xy_bounds,prune_step_m=2.):
        """Bound the live navigation working set, without changing its 30s TTL.

        Incoming points outside this box are not stored. Old border cells are
        retired after the box moves by prune_step_m. Use a box larger than the
        complete navigation/terrain query, including the intended UAV lookahead.
        Archives cannot use this policy and remain unchanged.
        """
        bounds=np.ascontiguousarray(xy_bounds,dtype=np.float64).reshape(4)
        if not np.isfinite(bounds).all() or np.any(bounds[:2]>=bounds[2:]) or not np.isfinite(prune_step_m) or prune_step_m<=0:
            raise ValueError('Finite increasing window and positive prune step required')
        d=ctypes.POINTER(ctypes.c_double)
        self.lib.surface_set_window.argtypes=[ctypes.c_void_p,ctypes.c_double,d,ctypes.c_double]
        self.lib.surface_set_window.restype=ctypes.c_int64
        removed=self.lib.surface_set_window(self.ptr,now,bounds.ctypes.data_as(d),prune_step_m)
        if removed<0:raise ValueError('Working window requires a monotonic live map')
        return dict(retired_surfaces=int(removed),xy_bounds=bounds.reshape(2,2).tolist(),prune_step_m=prune_step_m)

    def _window_capacity(self,now,bounds):
        d=ctypes.POINTER(ctypes.c_double)
        self.lib.surface_window_capacity.argtypes=[ctypes.c_void_p,ctypes.c_double,d]
        self.lib.surface_window_capacity.restype=ctypes.c_int64
        result=self.lib.surface_window_capacity(self.ptr,now,bounds.ctypes.data_as(d))
        if result<0:raise ValueError('Nonmonotonic window export clock')
        return result

    def snapshot(self,now,xy_bounds=None):
        n=self.lib.surface_count(self.ptr,now)
        if n<0:raise ValueError('Nonmonotonic snapshot clock')
        if xy_bounds is not None:
            bounds=np.ascontiguousarray(xy_bounds,dtype=np.float64).reshape(4)
            if not np.isfinite(bounds).all() or np.any(bounds[:2]>=bounds[2:]):
                raise ValueError('Finite increasing XY bounds required')
            if hasattr(self.lib,'surface_window_capacity'):n=self._window_capacity(now,bounds)
        xyz=np.empty((n,3));p=np.empty((n,24));times=np.empty((n,2));obs=np.empty((n,2),np.int64);region=np.empty(n,np.uint64)
        d=ctypes.POINTER(ctypes.c_double)
        args=[self.ptr,now,xyz.ctypes.data_as(d),p.ctypes.data_as(d),times.ctypes.data_as(d),
              obs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),region.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))]
        if xy_bounds is None:
            count=self.lib.surface_snapshot(*args)
            assert count==n
        else:
            if not hasattr(self.lib,'surface_snapshot_xy'):
                raise RuntimeError('Build the local snapshot ABI before enabling local navigation export')
            self.lib.surface_snapshot_xy.argtypes=self.lib.surface_snapshot.argtypes+[d]
            self.lib.surface_snapshot_xy.restype=ctypes.c_int64
            count=self.lib.surface_snapshot_xy(*args,bounds.ctypes.data_as(d))
            assert 0<=count<=n
            xyz,p,times,obs,region=(a[:count] for a in (xyz,p,times,obs,region))
        return dict(points_world=xyz,probability=p,keys=np.floor(xyz/.2).astype(np.int64),source_times=times,
            source_ids=obs,active_sources=obs>=0,region_ids=region,query_time=np.array(now),
            peak_surfaces=np.array(self.lib.surface_peak(self.ptr)))

    def query(self,keys,now):
        """Look up requested cells without exporting or sorting the full map."""
        keys=np.ascontiguousarray(keys,dtype=np.int64)
        if keys.shape!=(len(keys),3):raise ValueError('Expected Nx3 cell keys')
        p=np.zeros((len(keys),24));counts=np.zeros(len(keys),np.int64)
        d=ctypes.POINTER(ctypes.c_double);i=ctypes.POINTER(ctypes.c_int64)
        self.lib.surface_query.argtypes=[ctypes.c_void_p,ctypes.c_double,i,ctypes.c_int64,d,i]
        result=self.lib.surface_query(self.ptr,now,keys.ctypes.data_as(i),len(keys),p.ctypes.data_as(d),counts.ctypes.data_as(i))
        if result<0:raise ValueError('Nonmonotonic map query clock')
        return p,counts>0

    def navigation_snapshot(self,now,xy_bounds,class_cost):
        """Exact navigation projection of every surface in the original window.

        The full 24-class map is retained. This only avoids exporting probability
        arrays to a consumer which immediately reduces them to cost and argmax.
        """
        bounds=np.ascontiguousarray(xy_bounds,dtype=np.float64).reshape(4)
        weights=np.ascontiguousarray(class_cost,dtype=np.float64)
        if weights.shape!=(24,) or not np.isfinite(weights).all() or not np.isfinite(bounds).all() or np.any(bounds[:2]>=bounds[2:]):
            raise ValueError('Invalid navigation projection')
        n=self._window_capacity(now,bounds) if hasattr(self.lib,'surface_window_capacity') else self.lib.surface_count(self.ptr,now)
        if n<0:raise ValueError('Nonmonotonic navigation clock')
        xyz=np.empty((n,3));cost=np.empty(n);label=np.empty(n,np.int64);active=np.empty((n,2),np.uint8)
        d=ctypes.POINTER(ctypes.c_double)
        project=getattr(self.lib,'surface_navigation_cached',self.lib.surface_navigation)
        project.argtypes=[ctypes.c_void_p,ctypes.c_double,d,d,d,d,
            ctypes.POINTER(ctypes.c_int64),ctypes.POINTER(ctypes.c_uint8)]
        project.restype=ctypes.c_int64
        count=project(self.ptr,now,bounds.ctypes.data_as(d),weights.ctypes.data_as(d),
            xyz.ctypes.data_as(d),cost.ctypes.data_as(d),label.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            active.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        assert 0<=count<=n
        return dict(points_world=xyz[:count],point_cost=cost[:count],label=label[:count],
                    active_sources=active[:count].astype(bool),query_time=np.array(now),
                    navigation_bounds=bounds.reshape(2,2).copy())

    @staticmethod
    def query_archive_file(library,path,keys,now):
        """Exact archive lookup without loading a mutable tile/index into RAM."""
        lib=ctypes.CDLL(str(Path(library).resolve()))
        keys=np.ascontiguousarray(keys,dtype=np.int64)
        if keys.shape!=(len(keys),3):raise ValueError('Expected Nx3 cell keys')
        p=np.zeros((len(keys),24));counts=np.zeros(len(keys),np.int64)
        d=ctypes.POINTER(ctypes.c_double);i=ctypes.POINTER(ctypes.c_int64)
        lib.surface_query_archive_file.argtypes=[ctypes.c_char_p,ctypes.c_double,i,ctypes.c_int64,d,i]
        code=lib.surface_query_archive_file(str(path).encode(),now,keys.ctypes.data_as(i),len(keys),p.ctypes.data_as(d),counts.ctypes.data_as(i))
        if code:raise OSError(f'Archive query failed ({code}): {path}')
        return p,counts>0
