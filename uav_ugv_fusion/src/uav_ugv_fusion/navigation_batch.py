"""Optional native execution of the unchanged eight-neighbour search."""
import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np


@lru_cache(maxsize=4)
def library(path):
    lib=ctypes.CDLL(str(Path(path).resolve()))
    lib.ground_path.argtypes=[ctypes.POINTER(ctypes.c_float),ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),ctypes.POINTER(ctypes.c_int64)]
    lib.ground_path.restype=ctypes.c_int64
    return lib


def ground_path(path,cost,targets,start,goal):
    cost=np.ascontiguousarray(cost,np.float32);targets=np.ascontiguousarray(targets,np.uint8)
    if cost.ndim!=2 or cost.shape[0]!=cost.shape[1] or targets.shape!=cost.shape:
        raise ValueError('Square cost and target grids required')
    result=np.empty((cost.size,2),np.int64);expanded=ctypes.c_int64()
    count=library(path).ground_path(cost.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        targets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),cost.shape[0],*map(int,start),*map(int,goal),
        result.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),ctypes.byref(expanded))
    return result[:count],expanded.value
