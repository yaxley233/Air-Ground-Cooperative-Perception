"""Exact XY voxel-aligned paging for the static last-observation archive.

Current navigation uses a separate expiring map. Tiles are temporary,
version-bound runtime state, never copied into observation messages.
"""
from collections import OrderedDict
from pathlib import Path
import numpy as np
from .surface_batch import BatchSurfaceReceiver


class TiledSurfaceArchive:
    def __init__(self, library, directory, cache_tiles=256, capacity=4000000, cache_bytes=2147483648):
        self.library, self.capacity = library, capacity
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.cache_tiles = cache_tiles
        self.cache_bytes = cache_bytes
        self.cache = OrderedDict()
        self.stats = {}
        self.dirty = set()
        self.last = -np.inf
        self.io_bytes = 0
        self.evictions = 0
        self.file_queries = 0

    def _clock(self, now):
        if not np.isfinite(now) or now < self.last:raise ValueError('Nonmonotonic archive clock')
        self.last = now

    def _path(self, key):
        return self.directory / ('%d_%d.bin' % key)

    def _spill(self, key, receiver):
        if key in self.dirty:
            target=self._path(key);temporary=target.with_suffix('.partial')
            receiver.write_state(temporary);temporary.replace(target)
            self.io_bytes += target.stat().st_size
            self.dirty.remove(key)
        self.stats[key]=receiver.storage(self.last)

    def _trim(self):
        while len(self.cache)>1 and (len(self.cache)>self.cache_tiles or
                sum(self.stats.get(k,{}).get('cell_array_bytes',0) for k in self.cache)>self.cache_bytes):
            old,receiver=self.cache.popitem(last=False)
            self._spill(old,receiver);self.evictions+=1

    def _get(self, key):
        if key in self.cache:
            self.cache.move_to_end(key);return self.cache[key]
        if len(self.cache)>=self.cache_tiles:
            old, receiver=self.cache.popitem(last=False)
            self._spill(old, receiver);self.evictions+=1
        receiver=BatchSurfaceReceiver(self.library,self.capacity,archive=True)
        if self._path(key).exists():
            receiver.read_state(self._path(key));self.io_bytes+=self._path(key).stat().st_size
        self.cache[key]=receiver
        self.stats[key]=receiver.storage(self.last)
        self._trim()
        return receiver

    @staticmethod
    def _groups(keys):
        tiles=keys[:,:2]//64
        # lexsort is stable: preserve original point order inside each tile.
        # Structured np.unique(axis=0) repeatedly compares full two-int records.
        if not len(tiles): return
        order=np.lexsort((tiles[:,1],tiles[:,0]));ordered=tiles[order]
        starts=np.r_[0,np.flatnonzero(np.any(ordered[1:]!=ordered[:-1],axis=1))+1]
        for tile,ids in zip(ordered[starts],np.split(order,starts[1:])):
            yield tuple(map(int,tile)),ids

    def ingest(self,points,probability,source,identity,stamp,now=None,registered=True):
        now=stamp if now is None else now;self._clock(now)
        xyz=np.asarray(points);p=np.asarray(probability)
        if not registered:return dict(action='unregistered',points=len(xyz),writes=0)
        total=0
        for key,ids in self._groups(np.floor(xyz/.2).astype(np.int64)):
            receiver=self._get(key)
            event=receiver.ingest(xyz[ids],p[ids],source,identity,stamp,now)
            self.dirty.add(key);total+=event['writes']
            self.stats[key]=receiver.storage(now)
            self._trim()
        return dict(action='consumed',points=len(xyz),writes=total)

    def query(self,keys,now):
        self._clock(now);keys=np.asarray(keys,np.int64)
        p=np.zeros((len(keys),24));found=np.zeros(len(keys),bool)
        for key,ids in self._groups(keys):
            if key not in self.stats:continue
            if key in self.cache:
                p[ids],found[ids]=self._get(key).query(keys[ids],now)
            else:
                path=self._path(key)
                p[ids],found[ids]=BatchSurfaceReceiver.query_archive_file(self.library,path,keys[ids],now)
                self.file_queries+=1
                # Logical mapped bytes, not a measurement of physical disk IO.
                self.io_bytes+=path.stat().st_size
        return p,found

    def ingest_many(self,observations,now):
        """Visit each tile once for same-time, ordered source observations.

        Tiles are independent. Source order and original point order inside a
        tile remain unchanged, including duplicate and observation-ID rules.
        """
        self._clock(now);groups={};total=[0]*len(observations)
        for j,(xyz,probability,source,identity,stamp) in enumerate(observations):
            xyz=np.asarray(xyz);probability=np.asarray(probability)
            for key,ids in self._groups(np.floor(xyz/.2).astype(np.int64)):
                groups.setdefault(key,[]).append((j,xyz,probability,ids,source,identity,stamp))
        for key,items in sorted(groups.items()):
            receiver=self._get(key)
            for j,xyz,probability,ids,source,identity,stamp in items:
                event=receiver.ingest(xyz[ids],probability[ids],source,identity,stamp,now)
                total[j]+=event['writes'];self.dirty.add(key)
            self.stats[key]=receiver.storage(now);self._trim()
        return total

    def storage(self,now):
        self._clock(now)
        resident={k:m.storage(now) for k,m in self.cache.items()};self.stats.update(resident)
        return dict(surfaces=sum(x['surfaces'] for x in self.stats.values()),tiles=len(self.stats),
            resident_tiles=len(self.cache),cache_limit_bytes=self.cache_bytes,cache_limit_tiles=self.cache_tiles,resident_cell_array_bytes=sum(x['cell_array_bytes'] for x in resident.values()),
            disk_bytes=sum(p.stat().st_size for p in self.directory.glob('*.bin')),
            io_bytes=self.io_bytes,file_queries=self.file_queries,evictions=self.evictions,excludes_hash_index_and_allocator=True)

    def flush(self):
        for key,receiver in self.cache.items():self._spill(key,receiver)
        self.cache.clear()
