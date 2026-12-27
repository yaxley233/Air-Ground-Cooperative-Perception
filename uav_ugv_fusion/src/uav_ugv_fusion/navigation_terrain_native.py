"""Native execution of the existing navigation plane fit, using identical neighbours."""
import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np


@lru_cache(maxsize=4)
def library(path):
    lib = ctypes.CDLL(str(Path(path).resolve()))
    d = ctypes.POINTER(ctypes.c_double)
    lib.terrain_fit.argtypes = [d, d, d, ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_int, d, d, d,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32), d]
    lib.terrain_fit.restype = ctypes.c_int
    return lib


def fit(path, points, query, distance, ids, cfg):
    points = np.ascontiguousarray(points, np.float64)
    query = np.ascontiguousarray(query, np.float64)
    distance = np.ascontiguousarray(distance, np.float64)
    ids = np.ascontiguousarray(ids, np.int64)
    n, k = ids.shape
    if query.shape != (n, 2) or distance.shape != (n, k) or not 1 <= k <= 16:
        raise ValueError('Invalid plane neighbourhood shape')
    height = np.empty(n); slope = np.empty(n); residual = np.empty(n)
    support = np.empty(n, np.uint8); anchors = np.empty(n, np.int32)
    coefficients = np.empty((n, 3))
    d = ctypes.POINTER(ctypes.c_double)
    code = library(path).terrain_fit(points.ctypes.data_as(d), query.ctypes.data_as(d),
        distance.ctypes.data_as(d), ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        n, k, cfg.get('terrain_support_radius_m', 1.5), cfg.get('terrain_inlier_m', .15),
        cfg.get('terrain_rms_m', .12), max(1, int(cfg.get('surface_workers', 1))),
        height.ctypes.data_as(d), slope.ctypes.data_as(d), residual.ctypes.data_as(d),
        support.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        anchors.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), coefficients.ctypes.data_as(d))
    if code:
        raise ValueError('Native terrain fit rejected neighbourhoods')
    return dict(height=height, slope=slope, residual=residual, support=support.astype(bool),
                anchors=anchors, coefficients=coefficients)


def aggregate_available(path):
    return bool(path) and hasattr(library(path), 'terrain_grid')


def lower(path, xyz, cell):
    lib = library(path)
    if not hasattr(lib, 'terrain_lower'):
        return None
    xyz = np.ascontiguousarray(xyz, np.float64)
    bounds = np.empty(4, np.int64)
    lib.terrain_bounds.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double, ctypes.c_void_p]
    lib.terrain_lower.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
                                 ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    code = lib.terrain_bounds(xyz.ctypes.data, len(xyz), cell, bounds.ctypes.data)
    if code:
        raise ValueError('Native terrain bounds rejected input')
    shape = tuple(bounds[2:]-bounds[:2]+1)
    surface = np.full(shape, np.inf)
    first = np.full(shape, len(xyz), np.int64)
    code = lib.terrain_lower(xyz.ctypes.data, len(xyz), cell, bounds.ctypes.data,
                            surface.ctypes.data, first.ctypes.data)
    if code:
        raise ValueError('Native terrain lower rejected input')
    return surface, first


def aggregate(path, xyz, point_cost, label, active, origin, cell, n, planes, cfg):
    lib = library(path)
    lib.terrain_grid.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int64, ctypes.c_void_p,
        ctypes.c_double, ctypes.c_int] + [ctypes.c_void_p]*4 + [ctypes.c_int,
        ctypes.c_uint32] + [ctypes.c_void_p]*7
    xyz = np.ascontiguousarray(xyz, np.float64)
    point_cost = np.ascontiguousarray(point_cost, np.float64)
    label = np.ascontiguousarray(label, np.int32)
    active = None if active is None else np.ascontiguousarray(active, np.uint8)
    origin = np.ascontiguousarray(origin, np.float64)
    coeff = np.ascontiguousarray(planes['coefficients'], np.float64)
    support = np.ascontiguousarray(planes['support'], np.uint8)
    classes = np.zeros((3, 24), np.uint8)
    classes[0, cfg['flexible_classes']] = 1
    classes[1, cfg.get('rigid_contact_classes', [4,5,7,14,20,22])] = 1
    classes[2, cfg.get('passable_object_classes', [13,16,17])] = 1
    parameters = np.asarray([cfg['step_m'], cfg['car_height_m'],
        cfg.get('rigid_contact_height_m', .12), cfg.get('soft_object_max_height_m', cfg['step_m']),
        cfg.get('single_surface_hard_m', .5)], np.float64)
    shape = (n, n)
    sums = np.zeros(shape, np.float32); counts = np.zeros(shape, np.float32)
    candidates = np.zeros(shape, np.uint32); maximum = np.zeros(shape, np.float32)
    hard = np.zeros((24, n, n), np.uint32); source = np.zeros((3, n, n), np.uint32)
    blocked = np.zeros(shape, np.uint8)
    rule = {'terrain_v2': 0, 'contact_v3': 1, 'design_v4': 2}[cfg['traversability_rule']]
    code = lib.terrain_grid(xyz.ctypes.data, point_cost.ctypes.data, label.ctypes.data,
        None if active is None else active.ctypes.data, len(xyz), origin.ctypes.data, cell, n,
        coeff.ctypes.data, support.ctypes.data, classes.ctypes.data, parameters.ctypes.data,
        rule, cfg.get('obstacle_min_surfaces', 2), sums.ctypes.data, counts.ctypes.data,
        candidates.ctypes.data, maximum.ctypes.data, hard.ctypes.data, source.ctypes.data, blocked.ctypes.data)
    if code:
        raise ValueError('Native terrain aggregate rejected input: '+str(code))
    return sums, counts, candidates, maximum, hard, source, blocked.astype(bool)
